"""Part 2: train the model on its own grades.
usage: python rl.py MODEL OUTDIR STEPS LR arm:seed [arm:seed[:lr] ...]     arms: written, odds, odds4, pairs, choice
All runs move forward together, one step at a time, on one GPU. One vLLM engine draws with each run's current adapter and grades with the untouched
base model. A second copy of the model holds one adapter per run and is trained. With SWAP=1 the two take turns on the GPU, so that a 9B model fits in 40 GB. Runs with the same seed get the same requests in the same order,
start from the same adapter and draw with the same random seeds; only the reading of the grades differs."""
import json, multiprocessing as mp, os, random, shutil, sys, time, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from svgtools import clean, png, blank
from prompts import TRAIN, HELD, ASK
from grader import Grader, CRIT, VAL, engine

E = os.environ.get; SWAP = bool(E('SWAP'))
GROUPS, SIZE, MAXTOK, RANK = int(E('GROUPS', 8)), 5, 1100, 16
EVAL_GAP, EVAL_N = int(E('EVAL_GAP', 8)), 4             # held-out drawings every 8 steps: 2 for each of the 48 requests, and 4 at the start and the end
C = list(CRIT)

def _go(text, c):
    try: s = clean(text); im = png(s, 448) if s else None; c.send((None, None) if im is None or blank(im) else (s, im))
    except BaseException: c.send((None, None))
def draw(text):
    """reply -> (svg, picture) or (None, None). In a process of its own: a number that is too large can crash the renderer or keep it busy for ever."""
    a, b = mp.Pipe(False); p = mp.get_context('fork').Process(target=_go, args=(text, b)); p.start(); b.close()
    try: return a.recv() if a.poll(10) else (None, None)
    except EOFError: return None, None
    finally: p.kill(); p.join()

def reward(valid, n_chars, score): return .05 * valid + .05 * (300 <= n_chars <= 4000) + .9 * score
def advantage(r):
    """r: groups x drawings -> how far each drawing is above its own group, in units of that group's spread"""
    return ((r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-4)).ravel()
def ties(x): return round(float(np.mean([(g >= g.max() - 1e-9).sum() > 1 for g in x.reshape(-1, SIZE)])), 3)
def spread(x, v): return round(float(np.mean([x[i:i + SIZE][v[i:i + SIZE]].std() for i in range(0, len(x), SIZE) if v[i:i + SIZE].sum() > 1] or [0])), 4)

COST = {}                                                                                   # seconds, calls and pictures per kind of grading
def timed(kind, calls, pics, f):
    t = time.time(); r = f(); c = COST.setdefault(kind, [0, 0, 0]); c[0] += time.time() - t; c[1] += calls; c[2] += pics; return r

def grade(g, runs, req, im, rngs):
    """runs: names of the arms; req, im: per run, one step's drawings, group after group. -> per run (score of its arm, written, odds)"""
    n = len(req[0]); ok = [(r, i) for r in range(len(runs)) for i in range(n) if im[r][i] is not None]; W, O = np.zeros((len(runs), n)), np.zeros((len(runs), n)); S = np.zeros((len(runs), n))
    if ok:
        p = timed('single', len(ok) * 3, len(ok) * 3, lambda: g.singles([(req[r][i], im[r][i], c, 0) for r, i in ok for c in C])).reshape(len(ok), len(C), -1)
        for (r, i), q in zip(ok, p): O[r, i] = (q @ VAL).mean(); W[r, i] = VAL[(q.cumsum(-1) > rngs[r].random(len(C))[:, None]).argmax(-1)].mean()
    o4 = [(r, i) for r, i in ok if runs[r] == 'odds4']                                      # the same single question in four wordings
    if o4:
        for (r, i), q in zip(o4, timed('four wordings', len(o4) * 12, len(o4) * 12, lambda: g.singles([(req[r][i], im[r][i], c, w) for r, i in o4 for c in C for w in range(4)])).reshape(len(o4), 12, -1)): S[r, i] = (q @ VAL).mean()
    T, N = np.zeros_like(S), np.zeros_like(S)
    for kind in ('pairs', 'choice'):                                                        # every pair of a group in both orders, three questions each
        J = [(r, a, b) for r, arm in enumerate(runs) if arm == kind for k in range(0, n, SIZE) for a in range(k, k + SIZE) for b in range(k, k + SIZE) if a != b and im[r][a] is not None and im[r][b] is not None]
        if not J: continue
        Q = [(req[r][a], im[r][a], im[r][b], c, 0) for r, a, b in J for c in C]
        if kind == 'pairs': X = (timed(kind, len(Q), 2 * len(Q), lambda: g.pairs(Q, rngs[J[0][0]]))[0] @ VAL).reshape(len(J), len(C), 2).mean(1)
        else: X = timed(kind, len(Q), 2 * len(Q), lambda: g.choices(Q)).reshape(len(J), len(C)).mean(1); X = np.stack([X, 1 - X], 1)
        for (r, a, b), x in zip(J, X): T[r, a] += x[0]; T[r, b] += x[1]; N[r, a] += 1; N[r, b] += 1
    for r, arm in enumerate(runs):
        if arm == 'odds4': continue
        if arm in ('written', 'odds'): S[r] = {'written': W, 'odds': O}[arm][r]; continue
        S[r] = [.5 if v is not None else 0 for v in im[r]]                                  # .5 for the only drawing of its group that renders
        m = N[r] > 0; S[r][m] = T[r][m] / N[r][m]
    return S, W, O

def update(net, tok, par, S, adv, opt, budget=12000):
    """One plain policy-gradient step: raise the odds of the group's better drawings, lower those of the worse ones."""
    import torch; from torch.utils.checkpoint import checkpoint; dev = par[0].device
    order = sorted((i for i in range(len(S)) if abs(adv[i]) > 1e-8), key=lambda i: len(S[i][0]) + len(S[i][1])); total = sum(len(x[1]) for x in S); lp_all = {}
    opt.zero_grad(); b = 0
    while b < len(order):
        m = b + 1
        while m < len(order) and (m + 1 - b) * (len(S[order[m]][0]) + len(S[order[m]][1])) <= budget: m += 1
        idx = order[b:m]; L = max(len(S[i][0]) + len(S[i][1]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id or 0); att = torch.zeros((len(idx), L), dtype=torch.long); mk = torch.zeros((len(idx), L))
        for j, i in enumerate(idx): x = S[i][0] + S[i][1]; ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1; mk[j, len(S[i][0]):len(x)] = 1
        ids, att, mk = ids.to(dev), att.to(dev), mk.to(dev)[:, 1:] > 0; base = net.get_base_model()
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            h, y = base.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1][mk], ids[:, 1:][mk]     # only the places where the answer is written
            ce = lambda a, b: torch.nn.functional.cross_entropy(base.lm_head(a).float(), b, reduction='none')
            lp = -torch.cat([checkpoint(ce, h[k:k + 2048], y[k:k + 2048], use_reentrant=False) for k in range(0, len(h), 2048)])    # in pieces: the odds of 150,000 tokens at every place would not fit
        t = torch.zeros(len(idx), device=dev).index_add(0, mk.nonzero()[:, 0], lp)
        (-(t * torch.tensor([adv[i] for i in idx], dtype=torch.float32, device=dev)).sum() / total).backward()
        for i, v in zip(idx, t.tolist()): lp_all[i] = v
        b = m
    gn = float(torch.nn.utils.clip_grad_norm_(par, 1.0))
    if np.isfinite(gn): opt.step()
    opt.zero_grad(); return gn, lp_all

def wrap(net, runs):
    """one adapter per run; runs with the same seed start from the same numbers -> (model, {run: parameters})"""
    import torch; from peft import LoraConfig, get_peft_model
    cfg = lambda: LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0., target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)')
    net = get_peft_model(net, cfg(), adapter_name=runs[0][0])
    for k, *_ in runs[1:]: net.add_adapter(k, cfg())
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); net.enable_input_require_grads(); net.config.use_cache = False; net.train(); par = {}
    for k, _, seed, _ in runs:
        torch.manual_seed(seed); par[k] = []
        for n, p in net.named_parameters():
            if f'.{k}.' not in n: continue
            p.data = p.data.float(); par[k].append(p)
            if 'lora_A' in n: torch.nn.init.kaiming_uniform_(p, a=5 ** .5)
            else: torch.nn.init.zeros_(p)
    return net, par

def main():
    import torch
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    MODEL, OUT, STEPS, LR = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); RUNS = []                # (name, arm, seed, learning rate)
    for a in sys.argv[5:]: arm, seed, lr = (a.split(':') + [str(LR)])[:3]; RUNS.append((arm + (f'-{lr.replace(".", "p")}' if a.count(':') > 1 else '') + f'_{seed}', arm, int(seed), float(lr)))
    os.makedirs(OUT, exist_ok=True); tok = AutoTokenizer.from_pretrained(MODEL); R = range(len(RUNS)); ARMS = [r[1] for r in RUNS]
    old = {':'.join(json.loads(l)['run'].split(':')[:2]) for l in open(f'{OUT}/eval.jsonl')} if os.path.exists(f'{OUT}/eval.jsonl') else set(); back = os.path.exists(f'{OUT}/state.pt'); assert back or not old & {k.replace('_', ':', 1) for k, *_ in RUNS}, 'this folder already holds one of these runs'
    pool = ProcessPoolExecutor(int(E('POOL', 10))); list(pool.map(draw, [''] * 200))             # started while this process is still small
    llm = engine(MODEL, gpu_memory_utilization=float(E('VLLM_SHARE', '.42')), enable_sleep_mode=SWAP, max_num_seqs=int(E('SEQS', 512)), enable_lora=True, max_lora_rank=RANK, max_loras=len(RUNS), max_cpu_loras=2 * len(RUNS))
    g = Grader(llm, tok, think=json.loads(E('THINK', '""')))
    net = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='cpu' if SWAP else {'': 0}, attn_implementation='sdpa'); net, par = wrap(net, RUNS)
    opt = {k: torch.optim.AdamW(par[k], lr=lr, betas=(.9, .95), weight_decay=0.) for k, _, _, lr in RUNS}
    print('trainable per run', sum(p.numel() for p in par[RUNS[0][0]]), 'runs', [r[0] for r in RUNS], flush=True)
    chat = lambda r: tok.apply_chat_template([{'role': 'user', 'content': ASK.format(r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    lid = [0]
    frozen = [(p, p.data.pin_memory()) for n, p in net.named_parameters() if 'lora_' not in n] if SWAP else []
    moving = [p for n, p in net.named_parameters() if 'lora_' in n] + list(net.buffers())
    for p, c in frozen: p.data = c

    def turn(train):
        """hands the GPU to the trainer, or back to vLLM"""
        if not SWAP: return
        dev = 'cuda' if train else 'cpu'
        if train: llm.sleep(level=1)
        for p, c in frozen: p.data = c.to('cuda', non_blocking=True) if train else c        # the model itself never changes, so nothing has to be copied back
        for x in moving: x.data = x.data.to(dev)
        for o in opt.values():
            for st in o.state.values():
                for n, v in st.items():
                    if n != 'step': st[n] = v.to(dev)
        if not train: torch.cuda.empty_cache(); llm.wake_up()
    def adapters(tag):
        """saves every run's adapter under a new name, so that vLLM can't serve an old one"""
        d = f'/dev/shm/lora/{tag}'; shutil.rmtree('/dev/shm/lora', ignore_errors=True); L = []
        net.save_pretrained(d)
        for k, *_ in RUNS: lid[0] += 1; L.append(LoRARequest(f'{k}-{tag}', lid[0], f'{d}/{k}'))
        return L
    def sample(reqs, loras, seeds):
        """reqs: per run a list -> per run (prompt ids, answer ids, text, finished, log-probability)"""
        flat = [(chat(q), SamplingParams(temperature=1.0, max_tokens=MAXTOK, seed=s, logprobs=0), loras and loras[r]) for r in range(len(reqs)) for q, s in zip(reqs[r], seeds[r])]
        o = llm.generate([f[0] for f in flat], [f[1] for f in flat], lora_request=[f[2] for f in flat] if loras else None, use_tqdm=False)
        o = [(list(x.prompt_token_ids), list(x.outputs[0].token_ids), x.outputs[0].text, x.outputs[0].finish_reason == 'stop', sum(next(iter(q.values())).logprob for q in x.outputs[0].logprobs)) for x in o]
        n = len(reqs[0]); return [o[r * n:(r + 1) * n] for r in range(len(reqs))]
    def paint(S): f = list(pool.map(draw, [x[2] for s in S for x in s], chunksize=4)); n = len(S[0]); return [f[r * n:(r + 1) * n] for r in range(len(S))]
    def evaluate(names, loras, many=EVAL_N):
        ix = [i for i in range(len(HELD) * EVAL_N) if i % EVAL_N < many]; q = [HELD[i // EVAL_N] for i in ix]; S = sample([q] * len(names), loras, [[zlib.crc32(f'eval{i}'.encode()) for i in ix]] * len(names)); D = paint(S)
        own = grade(g, ['odds'] * len(names), [q] * len(names), [[x for _, x in d] for d in D], [np.random.default_rng(0) for _ in names])[0]
        with open(f'{OUT}/eval.jsonl', 'a') as f:
            for r, name in enumerate(names):
                for i, (s, _) in enumerate(D[r]): f.write(json.dumps(dict(run=name, i=ix[i], req=q[i], svg=s, n=len(S[r][i][1]), own=round(float(own[r, i]), 4))) + '\n')
        print('EVAL', {n: round(float(np.mean([s is not None for s, _ in d])), 3) for n, d in zip(names, D)}, flush=True)

    chk = [('a red ball', png('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><circle cx="128" cy="128" r="80" fill="red"/></svg>'), c, 0) for c in C]; ref = g.singles(chk)
    if not back: evaluate(['base:0'], None)
    order = {}
    for seed in {r[2] for r in RUNS}:
        o, r0 = [], random.Random(1000 + seed)
        while len(o) < STEPS * GROUPS: x = TRAIN[:]; r0.shuffle(x); o += x
        order[seed] = o
    rngs = [np.random.default_rng([seed, ['written', 'odds', 'pairs', 'choice', 'odds4'].index(arm)]) for _, arm, seed, _ in RUNS]; bad = {k: 0 for k, *_ in RUNS}
    log = {k: open(f'{OUT}/log_{k}.jsonl', 'a') for k, *_ in RUNS}; keep = open(f'{OUT}/train.jsonl', 'a'); t0 = time.time(); first = 0
    if back:                                                                                # carry on after a crash, from the last held-out test
        z = torch.load(f'{OUT}/state.pt', weights_only=False, map_location='cpu'); first, bad = z['step'], z['bad']; print('carrying on from step', first, flush=True)
        for k, *_ in RUNS:
            for p, v in zip(par[k], z['par'][k], strict=True): p.data.copy_(v)
            opt[k].load_state_dict(z['opt'][k])
        for r, v in zip(rngs, z['rngs']): r.bit_generator.state = v
    for step in range(first, STEPS):
        T = [time.time()]; loras = adapters(f's{step}') if step else None; T.append(time.time())
        req = [[q for q in order[seed][step * GROUPS:(step + 1) * GROUPS] for _ in range(SIZE)] for _, _, seed, _ in RUNS]
        S = sample(req, loras, [[zlib.crc32(f'{seed}-{step}-{i}'.encode()) for i in range(GROUPS * SIZE)] for _, _, seed, _ in RUNS]); T.append(time.time())
        D = paint(S); T.append(time.time()); im = [[x for _, x in d] for d in D]
        sc, W, O = grade(g, ARMS, req, im, rngs); T.append(time.time())
        turn(True)
        for r, (k, arm, seed, lr) in enumerate(RUNS):
            v = np.array([x is not None for x in im[r]]); rew = np.array([reward(v[i], len(S[r][i][2]), sc[r][i]) for i in range(len(v))]).reshape(GROUPS, SIZE); adv = advantage(rew); gn, lp = 0., {}
            if bad[k] < 3:
                net.set_adapter(k)
                for q in opt[k].param_groups: q['lr'] = lr * min(1, (step + 1) / 5)
                gn, lp = update(net, tok, par[k], S[r], adv, opt[k], int(E('BUDGET', 12000)))
                if not np.isfinite(gn): bad[k] += 1; print('SKIPPED a step: broken numbers in', k, step, flush=True)
            m = lambda x: round(float(x[v].mean()), 4) if v.any() else 0
            sig = [advantage(np.array([reward(v[i], len(S[r][i][2]), y[r][i]) for i in range(len(v))]).reshape(GROUPS, SIZE)) for y in (W, O)]
            row = dict(step=step, all_render=round(float(v.reshape(GROUPS, SIZE).all(1).mean()), 3), same_signal=round(float(np.corrcoef(*sig)[0, 1]), 3), valid=round(float(v.mean()), 3), odds=m(O[r]), written=m(W[r]), arm=m(sc[r]), tie_written=ties(W[r]), tie_arm=ties(sc[r]), sd_odds=spread(O[r], v), sd_written=spread(W[r], v), sd_arm=spread(sc[r], v),
                       tok=round(float(np.mean([len(s[1]) for s in S[r]])), 1), done=round(float(np.mean([s[3] for s in S[r]])), 3), gn=round(gn, 4), lpgap=round(float(np.mean([abs(lp[i] - S[r][i][4]) / max(1, len(S[r][i][1])) for i in lp])), 4) if lp else 0)
            log[k].write(json.dumps(row) + '\n'); log[k].flush()
            for i in range(len(v)): keep.write(json.dumps(dict(run=k, step=step, req=req[r][i], svg=D[r][i][0], s=round(float(sc[r][i]), 4), w=round(float(W[r][i]), 4), e=round(float(O[r][i]), 4))) + '\n')
            if step % 5 == 0 or step == STEPS - 1: print(k, json.dumps(row), flush=True)
        turn(False); T.append(time.time()); keep.flush()
        if step % 5 == 0 or step < 3: print('step', step, 'seconds: save, draw, render, grade, train', [round(b - a, 1) for a, b in zip(T, T[1:])], 'total min', round((time.time() - t0) / 60, 1), 'GPU GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        if (step + 1) % EVAL_GAP == 0 or step == STEPS - 1:
            evaluate([f'{k.replace("_", ":", 1)}:{step + 1}' for k, *_ in RUNS], adapters(f'e{step}'), EVAL_N if step == STEPS - 1 else 2)
            torch.save(dict(step=step + 1, par={k: [p.data for p in v] for k, v in par.items()}, opt={k: o.state_dict() for k, o in opt.items()}, rngs=[r.bit_generator.state for r in rngs], bad=bad), f'{OUT}/state.new'); os.replace(f'{OUT}/state.new', f'{OUT}/state.pt')
    print('grader moved by', float(np.abs(g.singles(chk) - ref).max())); net.save_pretrained(f'{OUT}/adapters'); print('cost: seconds, calls, pictures', {k: [round(v[0]), v[1], v[2]] for k, v in COST.items()}); print('RL_DONE', round((time.time() - t0) / 60, 1), 'min')

if __name__ == '__main__': main()
