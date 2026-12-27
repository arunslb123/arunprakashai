"""GLM-5.4's loop: is it the extra pass that helps, or keeping more of the pass it already has? And how good is one pass with a better gate?

python run.py                    everything, on the G4. Finished parts are kept in out/ and skipped after a restart
python run.py --tiny             the same code on a tiny random model, on the CPU (the numbers mean nothing)
python run.py --tiny-gguf FILE   the same code on a tiny random model that is read by the real loader (setup.sh does this on the GPU)
python run.py --summary          only print the summary of what is in out/

published/ holds the files of the public notebook, unchanged: loop_runner.py runs the model with its loop changed, glm54_unsloth.py loads it,
make_data.py makes the texts and questions (build_data.py calls it). Lines marked "as published" are copied from the notebook's study.py and extra.py.
"""
import argparse, glob, hashlib, json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
P = argparse.ArgumentParser()
P.add_argument("--tiny", action="store_true"); P.add_argument("--tiny-gguf"); P.add_argument("--summary", action="store_true")
P.add_argument("--minutes", type=float, default=95, help="start no new part when this many minutes have passed since the model was loaded")
P.add_argument("--room", type=int, default=110_000, help="most token states in one batch, over all settings together; lower it if the GPU runs out of memory")
P.add_argument("--glm", default="/content/glm54", help="folder with the GGUF files")
P.add_argument("--env", default="/content/lora_env", help="folder with the pinned packages")
A = P.parse_args(); TINY = bool(A.tiny or A.tiny_gguf)
if os.path.isdir(A.env) and A.env not in os.environ.get("PYTHONPATH", "").split(":"):        # as published: PYTHONPATH=/content/lora_env python3 -u ...
    os.environ["PYTHONPATH"] = ":".join(x for x in (A.env, os.environ.get("PYTHONPATH")) if x)
    os.execv(sys.executable, [sys.executable, "-u", *sys.argv])
sys.path.insert(0, HERE + "/published"); sys.path.insert(0, HERE)
OUT = HERE + ("/out_tiny" if A.tiny else "/out_tiny_gguf" if A.tiny_gguf else "/out"); DATA = os.environ.setdefault("LOOP_OUT", HERE + "/data"); os.makedirs(OUT, exist_ok=True)
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
have = lambda name: os.path.exists(f"{OUT}/{name}")


def put(name, obj):
    with open(f"{OUT}/{name}.tmp", "w") as f: json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(f"{OUT}/{name}.tmp", f"{OUT}/{name}")


# ---------------------------------------------------------------- the questions
def questions():
    import make_data as M
    path = DATA + "/data.json"; D = json.load(open(path)) if os.path.exists(path) else {}
    old = M.pointers(120) + M.sums(120)                                    # as published, from the same seeds
    if D: assert D["tasks"][:len(old)] == old, "the sums and trails in data.json aren't the published ones"
    else: say("WARNING: no data/data.json. The facts and the texts are left out, and the check can't use the published batches")
    intro, _, ask = next(q["prompt"] for q in old if q["task"] == "sums").split("\n\n"); do = dict(Add=lambda x, v: x + v, Subtract=lambda x, v: x - v, **{"Multiply by": lambda x, v: x * v})
    asked = lambda p: sum(q["prompt"] == p for q in old)                   # how often the published run asked it
    one = [dict(task="sums", k=1, op=op, x=x, v=v, prompt=f"{intro}\n\nStart with {x}. {op} {v}.\n\n{ask}", answer=str(do[op](x, v) % 10), options=[str(d) for d in range(10)])
           for op in do for v in ((3, 7, 9) if op == "Multiply by" else range(1, 10)) for x in range(10)]      # every one-step sum there is
    for q in one: q["pub"] = asked(q["prompt"])
    at = {q["prompt"]: q["answer"] for q in one}; seen = {q["prompt"] for q in old}
    assert len(at) == 210 and all(at[q["prompt"]] == q["answer"] for q in old if q["task"] == "sums" and q["k"] == 1)
    more = [dict(q, ctx=1000 + q["ctx"]) for q in M.pointers(120, seed=11) if q["k"] in (2, 3)]; two = {}
    for q in M.sums(300, depth=2, seed=12):
        if q["k"] == 2 and q["prompt"] not in seen: two.setdefault(q["prompt"], q)
    new = more + list(two.values())[:120]; assert not seen & {q["prompt"] for q in new} and len(new) == 360
    pick = lambda t, *ks: [q for q in old if q["task"] == t and q["k"] in ks]
    facts = [q for q in D.get("tasks", []) if q["task"] == "facts"]
    S = dict(one_step=one, one_step_again=one, trails_and_two_steps=pick("pointers", 2, 3) + pick("sums", 2), facts=facts, new_trails_and_two_steps=new, one_link=pick("pointers", 1))
    return D, old, S


# ---------------------------------------------------------------- the model
class TinyTokens:
    """One number per character. Only for --tiny."""
    def __call__(self, s, add_special_tokens=False): return type("E", (), dict(input_ids=[8 + ord(c) % 480 for c in s]))()
    def apply_chat_template(self, m, **kw): return "<|user|>" + m[0]["content"] + "<|assistant|><think>"


def tiny_model():
    """A random model with the same layout as GLM-5.4 (the one from the published tests): 4 layers, a loop of 3, 1 layer after it."""
    import torch
    from transformers.models.glm_loop.configuration_glm_loop import GlmLoopTextConfig
    from transformers.models.glm_loop.modeling_glm_loop import GlmLoopForCausalLM
    torch.set_num_threads(1); torch.manual_seed(0)
    m = GlmLoopForCausalLM(GlmLoopTextConfig(hidden_size=256, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=4, intermediate_size=512, moe_intermediate_size=256, n_routed_experts=8, num_experts_per_tok=2, q_lora_rank=256, kv_lora_rank=256,
        qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256, index_head_dim=128, index_n_heads=32, index_topk=16, first_k_dense_replace=3, loop_prelude_layers=4, loop_layers=3, loop_cycles=2, loop_coda_layers=1, loop_swa_window=8,
        indexer_types=["full", "full", "full", "shared", "shared", "shared", "full", "shared"], vocab_size=512, max_position_embeddings=1048576, pad_token_id=0, eos_token_id=[1], num_nextn_predict_layers=0,
        rope_parameters={"rope_type": "default", "rope_theta": 8000000.0, "mrope_section": [8, 12, 12], "partial_rotary_factor": 1.0})).float().eval()
    m.config._attn_implementation = "sdpa"
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.ndim >= 2: p.normal_(0, 0.06 if "embed" not in n else 1.0)
            if "damp" in n and n.endswith("bias"): p.fill_(0.3)
        for n, b in m.named_buffers():
            if "e_score_correction_bias" in n: b.normal_(0, 0.05)
    m.requires_grad_(False)
    return m.to("cuda" if torch.cuda.is_available() else "cpu"), TinyTokens()


def real_model():
    """As published: the 28 looped layers stay on the GPU, the other expert layers are copied over from RAM when needed."""
    os.environ["UNSLOTH_COMPILE_DISABLE"], os.environ["UNSLOTH_OFFLOAD_DISK"] = "1", "0"
    from unsloth import FastLanguageModel
    import torch, glm54_unsloth
    if A.tiny_gguf: first = A.tiny_gguf
    else:
        found = sorted(glob.glob(A.glm + "/**/*-00001-of-00005.gguf", recursive=True)); assert found, f"no GGUF files under {A.glm}: run setup.sh first"
        first = found[0]; parts = glob.glob(first.replace("-00001-of-", "-0000?-of-")); assert len(parts) == 5, f"only {len(parts)} of the 5 GGUF files are there"
        gpu = torch.cuda.get_device_properties(0).total_memory / 2**30; assert gpu > 90, f"this GPU has {gpu:.0f} GiB, the model needs the 96 GB of a G4"
    HOST = [3, 7] if TINY else [i for i in range(3, 78) if not 26 <= i < 54]
    if torch.cuda.is_available(): glm54_unsloth.strict_kernels()
    else: torch.set_num_threads(1)                  # only the tiny file gets here
    kw = {"offload_layers": glm54_unsloth.swap_only(HOST)} if torch.cuda.is_available() else {}
    model, tok = FastLanguageModel.from_pretrained(os.path.dirname(os.path.abspath(first)), gguf_file=os.path.basename(first), gguf_packed=True, dtype=torch.bfloat16, max_seq_length=512 if TINY else 8192, load_in_4bit=False, attn_implementation="sdpa", **kw)
    if kw:                                          # the RAM-to-GPU copying is set up here; the added LoRA is all zeros and switched off
        model = FastLanguageModel.get_peft_model(model, r=1, lora_alpha=1, target_modules=["o_proj"], use_gradient_checkpointing="unsloth", random_state=0)
        model.disable_adapter_layers()
    model.eval(); model.requires_grad_(False)
    return (model.get_base_model() if hasattr(model, "get_base_model") else model), tok


def score(lp, q, one):
    """lp: log-probabilities of all tokens. The option with the highest one, as published, and ten times the log-probability of the right option among the options."""
    import torch
    o = lp[torch.tensor([one[x] for x in q["options"]], device=lp.device)]
    return q["options"][int(o.argmax())], max(-99, round(10 * o.log_softmax(-1)[q["options"].index(q["answer"])].item()))


# ---------------------------------------------------------------- the settings
SWEEP2, SWEEP1, ONE = (0.5, 0.6, 0.8, 1.0), (0.05, 0.2, 0.3), (0.2, 0.4, 0.6, 0.8)
WAYS = ["2 passes", "1 pass", "1 pass, gate 100%", "3 passes", "4 passes", "2 passes, both gates fixed", "2 passes, gate 1 fixed", "2 passes, gate 2 fixed",
        *[f"2 passes, gate 2 {g:.0%}" for g in SWEEP2], *[f"2 passes, gate 1 fixed, gate 2 {g:.0%}" for g in SWEEP2[1:]], *[f"2 passes, gate 1 {g:.0%}" for g in SWEEP1],
        *[f"1 pass, gate {g:.0%}" for g in ONE], "3 passes, all gates fixed", "4 passes, all gates fixed"]


def make_runner(lm):
    from loop_runner import LoopRunner
    import torch

    class Runner(LoopRunner):
        """The published runner with one more switch. shares: a fixed share for each pass. The published beta2 is one number for all passes after the
        first, but the model itself keeps 53% of the second pass, 20% of the third and 19% of the fourth."""
        shares = None
        def gate(self, k, h, fine=False): return super().gate(k, h, fine) if self.shares is None else torch.full((*h.shape[:2], 1), float(self.shares[k]), device=h.device)
    return Runner(lm)


def all_ways(R, s, m, info=None):
    """The state after the loop for every setting, in the order of WAYS. 'fixed' = the same share for every token: the average m[p] of that pass."""
    own, fix = [] if info is None else info, []; m1, m2 = m[:2]; after = lambda i, p: i[p - 1]["after"]
    R.loop(s, passes=4, info=own); R.shares = m
    try: R.loop(s, passes=4, info=fix)
    finally: R.shares = None
    st = [after(own, 2), after(own, 1), R.loop(s, passes=1, beta1=1.0), after(own, 3), after(own, 4), after(fix, 2), R.loop(s, beta1=m1), R.loop(s, beta2=m2)]
    st += [R.loop(s, beta2=g) for g in SWEEP2] + [R.loop(s, beta1=m1, beta2=g) for g in SWEEP2[1:]] + [R.loop(s, beta1=g) for g in SWEEP1] + [R.loop(s, passes=1, beta1=g) for g in ONE]
    return st + [after(fix, 3), after(fix, 4)]


PUBLISHED = {"2 passes (normal)": {}, "1 pass": dict(passes=1), "1 pass, gate fully open": dict(passes=1, beta1=1.0), "3 passes": dict(passes=3), "4 passes": dict(passes=4), "both gates fixed at their average": None}


def main():
    import report
    D, old, SETS = questions()
    parts = ["check", "one_step", "one_step_again", "trails_and_two_steps", "texts_1", "facts", "texts_2", "new_trails_and_two_steps", "one_link"]      # most valuable first
    if not SETS["facts"]: parts.remove("facts")
    if not D.get("texts"): parts = [p for p in parts if not p.startswith("texts")]
    left = [p for p in parts if not have(p + ".json")]; say("to do:", left or "nothing")
    if not left: return
    t0 = time.time(); lm, tok = tiny_model() if A.tiny else real_model()
    import numpy as np, torch
    from loop_runner import compare
    R = make_runner(lm); T = 64 if TINY else 512; cuda = lambda rows: torch.tensor(rows, device=R.dev); enc = lambda s: tok(s, add_special_tokens=False).input_ids
    say(f"loaded in {time.time() - t0:.0f} s; GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB; loop is layers {R.a} to {R.b - 1}, window {R.w}, {len(lm.model.loop_damp_gates)} gates"); t0 = time.time()
    if not TINY: assert (R.a, R.b, R.n, R.w, len(lm.model.loop_damp_gates)) == (26, 54, 78, 128, 2), "not the published model"
    num = json.load(open(HERE + "/published/numbers.json"))

    # ---- texts, as published: the first 512 tokens of each, the first 20 of each kind, five kinds in every batch
    raw = {k: v[:4] for k, v in D.get("texts", {}).items()} if TINY else D.get("texts", {})
    docs = [(k, ids[:T]) for k, v in raw.items() for ids in map(enc, v) if len(ids) >= T]; kinds = [k for k in raw if any(d[0] == k for d in docs)]; per = 2 if TINY else 20
    use = [i for k in kinds for i in [i for i, d in enumerate(docs) if d[0] == k][:per]]; order = [use[j] for j in sorted(range(len(use)), key=lambda j: j % per)]
    if docs: say("texts of", T, "tokens:", {k: sum(docs[i][0] == k for i in use) for k in kinds})

    def text(user):                                     # as published
        if A.tiny_gguf and not getattr(tok, "chat_template", None): return user                    # the tiny file has no chat format
        s = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, reasoning_effort="low", enable_thinking=False, tokenize=False)
        return s + "</think>" if s.endswith("<think>") else s                # answer at once, no written reasoning
    prompt = lambda user: enc(text(user))[-T if TINY else 0:]
    firsts = {t: next((q for q in (D.get("tasks") or old) if q["task"] == t), None) for t in num["prompt_sha256"]}
    same = {t: hashlib.sha256(text(q["prompt"]).encode()).hexdigest() == num["prompt_sha256"][t] for t, q in firsts.items() if q}
    say("the first question of each kind is written exactly as in the published run:", same)
    one = {o: enc(o)[0] for o in "0123456789ABCDEFGHIJ"}; assert TINY or all(len(enc(o)) == 1 for o in one)

    # ---- the forward pass and the average gates, as published
    ids4 = cuda([d for _, d in docs[:4]]) if docs else cuda([prompt(old[0]["prompt"])]); own = R.check(ids4)
    say("this forward pass against the model's own: relative difference, same top token:", own); assert own[1] > 0.98
    if not have("means.json"):
        b = [[], [], [], []]; known = num["gates"] + num["later_gates"]       # passes 1 and 2, as fixed in the published run; passes 3 and 4 from its 200 texts
        for k in kinds:
            s = R.prelude(cuda([d for n, d in docs if n == k][:4])); info = []; R.loop(s, passes=4, info=info)
            for x, i in zip(b, info): x.append(i["beta"].mean())
        got = [float(torch.stack(x).mean()) for x in b] if docs else known
        keep = TINY or [round(x, 4) for x in got[:2]] == num["gates"]         # the same texts give the same averages; otherwise use the published ones
        put("means.json", dict(measured=got, used=got if keep else known, same_prompt=same, forward=own, published_texts=D.get("published_texts"), missing=D.get("missing")))
        say("average gates of the four passes:", [round(x, 4) for x in got], "published:", known, "" if keep else "-> not the same texts, so the published averages are used")
    MEANS = json.load(open(OUT + "/means.json"))["used"]; M1, M2 = MEANS[:2]

    # ---- questions
    def read(fin, items, at, picks, lps):
        """items: (number, question) for each row of the batch. at: where each question ends. fin: the final states, one tensor for each setting."""
        r = torch.arange(len(items), device=R.dev)
        for v, f in enumerate(fin):
            lp = torch.log_softmax(lm.lm_head(f[r, at]).float(), -1)
            for j, (i, q) in enumerate(items): picks[i][v], lps[i][v] = score(lp[j], q, one)

    def check():
        """The published one-step sums, in the published batches, with six of the published settings."""
        items = D.get("tasks") or old; worst = 0.0
        if TINY: items = items[::120]
        ids = [prompt(q["prompt"]) for q in items]; ordr = sorted(range(len(items)), key=lambda i: len(ids[i])); a, batches = 0, []
        while a < len(ordr):
            L = len(ids[ordr[min(a + 15, len(ordr) - 1)]]); B = max(4, min(96, 12288 // L)); batches.append(ordr[a:a + B]); a += B          # as published
        batches = [b for b in batches if any(items[i]["task"] == "sums" and items[i]["k"] == 1 for i in b)]; W = len(PUBLISHED); got = {}
        for b in batches:
            L = max(len(ids[i]) for i in b); s = R.prelude(cuda([ids[i] + [0] * (L - len(ids[i])) for i in b])); at = torch.tensor([len(ids[i]) - 1 for i in b], device=R.dev)
            st = [R.loop(s, **(dict(beta1=M1, beta2=M2) if kw is None else kw)) for kw in PUBLISHED.values()]
            if b is batches[0]:                        # the other parts take several settings from one run through the loop
                al = dict(zip(WAYS, all_ways(R, s, MEANS))); off = [((x - al[n]).float().norm() / x.float().norm()).item() for x, n in zip(st, ("2 passes", "1 pass", "1 pass, gate 100%", "3 passes", "4 passes", "2 passes, both gates fixed"))]
                worst = max(off); del al; say("states used in the other parts against the published way to get them, relative difference (0 = the same):", worst)
            p, l = {i: [""] * W for i in b}, {i: [0] * W for i in b}; read(R.coda(s, st), [(i, items[i]) for i in b], at, p, l); got.update(p)
        pub = json.load(open(HERE + "/published/answers.json")); known = [(i, at) for i in got if 0 <= (at := i * (120 if TINY else 1) - pub["first"]) < 240]      # the published answers to all one- and two-step sums
        num1 = [i for i in got if items[i]["task"] == "sums" and items[i]["k"] == 1]
        res = {n: dict(right=sum(got[i][v] == items[i]["answer"] for i in num1), of=len(num1), published=num["right"]["one-step sums"][n], same=sum(got[i][v] == pub[n][at] for i, at in known), same_of=len(known)) for v, n in enumerate(PUBLISHED)}
        for n, r in res.items(): say(f"check, {n}: {r['right']} of {r['of']} one-step sums right, published {r['published']}; same answer as published for {r['same']} of {r['same_of']} sums")
        return dict(ways=res, batches=[len(b) for b in batches], states=worst, picks={i: "".join(p) for i, p in got.items()})

    def ask(items, shuffled=None):
        """All settings on a list of questions. shuffled: a seed for another order, so that every question meets other company."""
        ids = [prompt(q["prompt"]) for q in items]; V = len(WAYS); n = len(items); picks, lps, gates = [[""] * V for _ in items], [[0] * V for _ in items], [None] * n
        ordr = sorted(range(n), key=lambda i: len(ids[i])); most = 96
        if shuffled is not None: random.Random(shuffled).shuffle(ordr); most = 53
        a, t1, tell = 0, time.time(), 0
        while a < n:
            b = [ordr[a]]; L = len(ids[ordr[a]])
            while a + len(b) < n and len(b) < most and (len(b) + 1) * max(L, len(ids[ordr[a + len(b)]])) * V <= A.room: b.append(ordr[a + len(b)]); L = max(L, len(ids[b[-1]]))
            s = R.prelude(cuda([ids[i] + [0] * (L - len(ids[i])) for i in b])); at = torch.tensor([len(ids[i]) - 1 for i in b], device=R.dev); info = []      # padding comes last and nothing looks forward
            read(R.coda(s, all_ways(R, s, MEANS, info)), [(i, items[i]) for i in b], at, picks, lps)
            for j, i in enumerate(b): gates[i] = [round(info[p]["beta"][j, at[j]].item(), 3) for p in (0, 1)]
            a += len(b)
            if a == n or time.time() - tell > 60: tell = time.time(); say(f"  {a}/{n} questions, {time.time() - t1:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        meta = [dict(task=q["task"], k=q["k"], ctx=q.get("ctx"), n=len(x), **{f: q[f] for f in ("op", "x", "v", "pub") if f in q}) if q["task"] != "facts" else dict(task="facts", n=len(x)) for q, x in zip(items, ids)]
        return dict(ways=WAYS, picks=["".join(p) for p in picks], answers="".join(q["answer"] for q in items), lp10=lps, gates=gates, meta=meta, minutes=round((time.time() - t1) / 60, 1), means=MEANS)

    def read_texts(which):
        B = 5; rows, t1 = [], time.time(); half = (len(order) + 1) // 2 // B * B or B; mine = order[:half] if which == 1 else order[half:]
        for a in range(0, len(mine), B):
            idx = mine[a:a + B]; ids = cuda([docs[i][1] for i in idx]); s = R.prelude(ids); info = []; res = compare(lm, R.coda(s, all_ways(R, s, MEANS, info)), ids); gold = ids[:, 1:].cpu()      # one column per setting; the first is the reference
            for j, i in enumerate(idx):
                rows.append(dict(kind=docs[i][0], sha=hashlib.sha256(json.dumps(docs[i][1]).encode()).hexdigest()[:8], right=[int((r["top"][j] == gold[j]).sum()) for r in res], nll=[round(r["nll"][j].mean().item(), 4) for r in res],
                                 same=[int((r["top"][j] == res[0]["top"][j]).sum()) for r in res], gates=[round(info[p]["beta"][j, 1:].mean().item(), 4) for p in (0, 1)]))
            say(f"  {a + len(idx)}/{len(mine)} texts, {time.time() - t1:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        return dict(ways=WAYS, guesses=T - 1, rows=rows, minutes=round((time.time() - t1) / 60, 1), means=MEANS)

    for p in left:
        if (time.time() - t0) / 60 > A.minutes: say(f"{A.minutes:.0f} minutes have passed: not starting {p}"); break
        say("part", p); t1 = time.time()
        with torch.no_grad():
            if p == "check": r = check()
            elif p.startswith("texts"): r = read_texts(int(p[-1]))
            else:
                items = SETS[p][:: 41 if p == "facts" else 13] if TINY else SETS[p]
                r = ask(items, shuffled=7 if p == "one_step_again" else None)
                say("  right:", {w: sum(x[v] == g for x, g in zip(r["picks"], r["answers"])) for v, w in enumerate(WAYS) if w in ("1 pass", "2 passes", "3 passes", "4 passes", "2 passes, both gates fixed", "2 passes, gate 2 80%", "4 passes, all gates fixed")}, "of", len(items))
        put(p + ".json", r); report.pack(OUT, quiet=True); torch.cuda.empty_cache(); say(f"--- {p} done in {(time.time() - t1) / 60:.1f} min, {(time.time() - t0) / 60:.0f} min since loading")
    if "unsloth_zoo.gguf_kernels.ops" in sys.modules: say("slow fallbacks used (should be empty):", sys.modules["unsloth_zoo.gguf_kernels.ops"]._WARNED)


if __name__ == "__main__":
    try:
        if not A.summary: main()
    finally:                                            # also after a crash: a summary of the finished parts
        import report
        report.make(OUT, HERE)
