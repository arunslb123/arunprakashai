"""Part 2: train the model on its own grades.
usage: python rl.py MODEL OUTDIR STEPS LR arm:seed [arm:seed ...]     arms: written, odds, pairs
One vLLM engine draws with the current adapter and grades with the untouched base model. A second copy of the model on the same GPU is trained."""
import json, os, random, shutil, sys, time, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from svgtools import clean, png, blank
from prompts import TRAIN, HELD, ASK
from grader import Grader, CRIT, VAL, LET

GROUPS, SIZE, MAXTOK, RANK = 8, 5, 1100, 16
EVAL_LAST = 3; EVAL_GAP = 10; EVAL_N = 4

def draw(text):
    """reply -> (svg, picture) or (None, None)"""
    try:
        s = clean(text)
        if s is None: return None, None
        im = png(s, 448); return (None, None) if blank(im) else (s, im)
    except Exception: return None, None

def reward(valid, n_chars, score): return .05 * valid + .05 * (300 <= n_chars <= 4000) + .9 * score

def main():
    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
    MODEL, OUT, STEPS, LR = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); RUNS = [a.split(':') for a in sys.argv[5:]]
    os.makedirs(OUT, exist_ok=True); tok = AutoTokenizer.from_pretrained(MODEL); C = list(CRIT)
    llm = LLM(model=MODEL, max_model_len=4096, gpu_memory_utilization=float(os.environ.get('VLLM_SHARE', '.42')), limit_mm_per_prompt={'image': 2}, max_num_seqs=256,
              enable_lora=True, max_lora_rank=RANK, max_loras=1, max_cpu_loras=2, enable_prefix_caching=True)
    g = Grader(llm, tok, think=json.loads(os.environ.get('THINK', '""')))
    net = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
    net = get_peft_model(net, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0., target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'))
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); net.enable_input_require_grads(); net.config.use_cache = False
    par = [p for p in net.parameters() if p.requires_grad]
    for p in par: p.data = p.data.float()
    print('trainable', sum(p.numel() for p in par), flush=True)
    chat = lambda r: tok.apply_chat_template([{'role': 'user', 'content': ASK.format(r)}], tokenize=False, add_generation_prompt=True, **({'enable_thinking': False} if os.environ.get('NOTHINK') else {}))
    lid = [0]; pool = ProcessPoolExecutor(8)

    def adapter(tag):
        d = f'/dev/shm/lora/{tag}'; shutil.rmtree(d, ignore_errors=True); net.save_pretrained(d); lid[0] += 1; return LoRARequest(f'{tag}-{lid[0]}', lid[0], d), d
    def sample(reqs, lora, seeds, n_tok=MAXTOK):
        R = llm.generate([chat(r) for r in reqs], [SamplingParams(temperature=1.0, max_tokens=n_tok, seed=s, logprobs=0) for s in seeds], lora_request=lora, use_tqdm=False)
        return [(list(r.prompt_token_ids), list(r.outputs[0].token_ids), r.outputs[0].text, r.outputs[0].finish_reason == 'stop', sum(next(iter(q.values())).logprob for q in r.outputs[0].logprobs)) for r in R]

    def grade(arm, req, im, rng):
        """req, im: one step's drawings, group after group. Returns the arm's scores and, for every arm, both readings of the same single grades."""
        ok = [i for i in range(len(im)) if im[i] is not None]; n = len(im)
        w, e, s = np.zeros(n), np.zeros(n), np.zeros(n)
        if ok:
            p = g.singles([(req[i], im[i], c, 0) for i in ok for c in C]).reshape(len(ok), len(C), -1)
            e[ok] = (p @ VAL).mean(1); k = (p.cumsum(-1) > rng.random(p.shape[:2])[..., None]).argmax(-1); w[ok] = VAL[k].mean(1)
        if arm == 'pairs':
            J = [(a, b) for q in range(0, n, SIZE) for a in range(q, q + SIZE) for b in range(q, q + SIZE) if a != b and im[a] is not None and im[b] is not None]
            s[ok] = .5
            if J:
                P, _ = g.pairs([(req[a], im[a], im[b], c, 0) for a, b in J for c in C], rng); X = (P @ VAL).reshape(len(J), len(C), 2).mean(1); tot, cnt = np.zeros(n), np.zeros(n)
                for (a, b), x in zip(J, X): tot[a] += x[0]; tot[b] += x[1]; cnt[a] += 1; cnt[b] += 1
                s[cnt > 0] = tot[cnt > 0] / cnt[cnt > 0]
        else: s = {'written': w, 'odds': e}[arm].copy()
        return s, w, e

    def update(S, adv, opt):
        """One plain policy-gradient step: raise the odds of the group's better drawings, lower those of the worse ones."""
        order = sorted((i for i in range(len(S)) if abs(adv[i]) > 1e-8), key=lambda i: len(S[i][0]) + len(S[i][1])); total = sum(len(x[1]) for x in S); lp_all = {}
        opt.zero_grad(); b = 0
        while b < len(order):
            m = b + 1
            while m < len(order) and (m + 1 - b) * (len(S[order[m]][0]) + len(S[order[m]][1])) <= 12000: m += 1
            idx = order[b:m]; L = max(len(S[i][0]) + len(S[i][1]) for i in idx)
            ids = torch.full((len(idx), L), tok.pad_token_id or 0); att = torch.zeros((len(idx), L), dtype=torch.long); mk = torch.zeros((len(idx), L))
            for j, i in enumerate(idx): x = S[i][0] + S[i][1]; ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1; mk[j, len(S[i][0]):len(x)] = 1
            ids, att, mk = ids.cuda(), att.cuda(), mk.cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16): h = net(input_ids=ids, attention_mask=att, logits_to_keep=int(L - min(len(S[i][0]) for i in idx) + 1)).logits
            K = h.shape[1]; y = ids[:, L - K + 1:]; lp = -torch.nn.functional.cross_entropy(h[:, :-1].float().transpose(1, 2), y, reduction='none') * mk[:, L - K + 1:]
            t = lp.sum(1); (-(t * torch.tensor([adv[i] for i in idx], dtype=torch.float32).cuda()).sum() / total).backward()
            for i, v in zip(idx, t.tolist()): lp_all[i] = v
            b = m
        gn = float(torch.nn.utils.clip_grad_norm_(par, 1.0)); opt.step(); return gn, lp_all

    def evaluate(name, lora):
        reqs = [r for r in HELD for _ in range(EVAL_N)]; R = sample(reqs, lora, [zlib.crc32(f'eval{i}'.encode()) for i in range(len(reqs))])
        D = list(pool.map(draw, [r[2] for r in R])); f = open(f'{OUT}/eval.jsonl', 'a')
        for i, (q, (s, _)) in enumerate(zip(reqs, D)): f.write(json.dumps(dict(run=name, i=i, req=q, svg=s, n=len(R[i][1]))) + '\n')
        f.close(); print('EVAL', name, 'valid', np.mean([s is not None for s, _ in D]), flush=True)

    done = {json.loads(l)['run'] for l in open(f'{OUT}/eval.jsonl')} if os.path.exists(f'{OUT}/eval.jsonl') else set()
    if 'base:0' not in done: evaluate('base:0', None)
    chk = [('a red ball', png('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><circle cx="128" cy="128" r="80" fill="red"/></svg>'), c, 0) for c in C]; ref = g.singles(chk)
    for arm, seed in RUNS:
        run = f'{arm}:{seed}'; seed = int(seed)
        if f'{run}:{STEPS}' in done: print('skip', run); continue
        torch.manual_seed(seed)
        for n, p in net.named_parameters():
            if 'lora_A' in n: torch.nn.init.kaiming_uniform_(p, a=5 ** .5)
            elif 'lora_B' in n: torch.nn.init.zeros_(p)
        opt = torch.optim.AdamW(par, lr=LR, betas=(.9, .95), weight_decay=0.); order = []; r0 = random.Random(1000 + seed)
        while len(order) < STEPS * GROUPS: x = TRAIN[:]; r0.shuffle(x); order += x
        rng = np.random.default_rng([seed, 5]); log = open(f'{OUT}/log_{arm}_{seed}.jsonl', 'w'); keep = open(f'{OUT}/train_{arm}_{seed}.jsonl', 'w'); t_run = time.time()
        for step in range(STEPS):
            T = [time.time()]; lora, d = (None, None) if step == 0 else adapter(f'{arm}{seed}')
            req = [r for r in order[step * GROUPS:(step + 1) * GROUPS] for _ in range(SIZE)]
            S = sample(req, lora, [zlib.crc32(f'{seed}-{step}-{i}'.encode()) for i in range(len(req))]); T.append(time.time())
            D = list(pool.map(draw, [s[2] for s in S])); T.append(time.time())
            sc, w, e = grade(arm, req, [im for _, im in D], rng); T.append(time.time())
            r = np.array([reward(D[i][0] is not None, len(S[i][2]), sc[i]) for i in range(len(S))]).reshape(GROUPS, SIZE)
            adv = ((r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-4)).ravel()
            for q in opt.param_groups: q['lr'] = LR * min(1, (step + 1) / 5)
            gn, lp = update(S, adv, opt); T.append(time.time())
            v = np.array([s is not None for s, _ in D]); W, E = w.reshape(GROUPS, SIZE), e.reshape(GROUPS, SIZE); gap = [abs(lp[i] - S[i][4]) / max(1, len(S[i][1])) for i in lp]
            row = dict(step=step, valid=round(float(v.mean()), 3), odds=round(float(e[v].mean()), 4) if v.any() else 0, written=round(float(w[v].mean()), 4) if v.any() else 0, arm=round(float(sc[v].mean()), 4) if v.any() else 0,
                       tie=round(float(np.mean([(x >= x.max() - 1e-9).sum() > 1 for x in W])), 3), tie_arm=round(float(np.mean([(x >= x.max() - 1e-9).sum() > 1 for x in sc.reshape(GROUPS, SIZE)])), 3),
                       sd_odds=round(float(np.mean([e[i:i + SIZE][v[i:i + SIZE]].std() for i in range(0, len(e), SIZE) if v[i:i + SIZE].sum() > 1] or [0])), 4), sd_written=round(float(np.mean([w[i:i + SIZE][v[i:i + SIZE]].std() for i in range(0, len(e), SIZE) if v[i:i + SIZE].sum() > 1] or [0])), 4),
                       tok=round(float(np.mean([len(s[1]) for s in S])), 1), done=round(float(np.mean([s[3] for s in S])), 3), gn=round(gn, 4), lpgap=round(float(np.mean(gap)) if gap else 0, 4), t=[round(b - a, 1) for a, b in zip(T, T[1:])])
            log.write(json.dumps(row) + '\n'); log.flush()
            for i in range(len(S)): keep.write(json.dumps(dict(step=step, req=req[i], svg=D[i][0], s=round(float(sc[i]), 4), w=round(float(w[i]), 4), e=round(float(e[i]), 4))) + '\n')
            if step % 5 == 0 or step == STEPS - 1: print(run, json.dumps(row), flush=True)
            if d and step % 40 != 0: shutil.rmtree(d, ignore_errors=True)
            if not np.isfinite(gn): print('STOP: broken numbers in', run, flush=True); break
            k = step + 1
            if k in [STEPS - EVAL_GAP * j for j in range(EVAL_LAST)]: evaluate(f'{run}:{k}', adapter(f'{arm}{seed}e')[0])
        keep.close(); drift = float(np.abs(g.singles(chk) - ref).max()); net.save_pretrained(f'{OUT}/adapter_{arm}_{seed}')
        print('RUN_DONE', run, round(time.time() - t_run), 's; grader moved by', round(drift, 5), flush=True)
    print('ALL_DONE')

if __name__ == '__main__': main()
