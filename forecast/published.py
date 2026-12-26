"""Cells 1 to 4 of the published notebook forecast-own-learning.ipynb, copied without a change:
settings, model with side-by-side adapters, data, measuring, scoring. run.py builds on them."""

# ---------- Settings
import os
MODE = os.environ.get("FORECAST_MODE", "full")   # "pilot", "rehearsal" or "full"
SAVE_TO_DRIVE = False                              # True asks for access to your Google Drive

import json, math, time, gc, hashlib, random
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SMOKE = MODE == "smoke"
if not SMOKE:
    assert DEV == "cuda", "No GPU found. Runtime > Change runtime type > pick a GPU, then run again."
DTYPE, MEM = torch.float32, 0
if DEV == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    DTYPE = torch.bfloat16
    MEM = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB")

CFG = dict(
    model_a="Qwen/Qwen3-1.7B-Base",          # the model being studied
    model_b="HuggingFaceTB/SmolLM2-1.7B",    # the control: a different model of similar size
    seed=0,
    n_questions=200, cand_per_relation=150, max_q_per_relation=15,
    n_updates_max=5000,                       # the update list is always built at this size, pilot = its first 50
    test_frac=0.22, val_frac=0.09,            # share of topics (relations) held out
    steps=8, rank=8, lr_grid=[3e-4, 4.5e-4, 6.5e-4, 1e-3, 2e-3], learned_target=0.8,
    update_batch=25,                          # updates trained side by side, each with its own adapter
    max_tokens=60_000,
    # forecaster
    f_rank=16, f_dim=256, f_epochs=8, f_batch=32, f_questions=64, f_lr=2e-4, f_seeds=3, curve=[400, 800, 1600],
    # stage 2 and 3
    n_seq=48, depth=50, episodes=40, pool=30, pick=10,
    repeats_test=100,
)
if MEM > 35: CFG["max_tokens"] = 200_000
N_RUN = {"pilot": 50, "rehearsal": 250, "full": 5000}.get(MODE, 0)
if MODE == "rehearsal": CFG.update(f_epochs=1, n_seq=48, depth=10, episodes=4, f_seeds=2)   # every stage, tiny: checks the code, not the idea
if SMOKE:
    CFG.update(json.loads(os.environ["FORECAST_SMOKE_CFG"])); N_RUN = CFG["n_updates_max"]

# Pass marks, fixed before any results come in
GATES = dict(pilot_reliability=0.50, stage1_margin=0.10, stage2_keep=0.50, stage3_learned_slack=0.05)

ROOT = Path(os.environ.get("FORECAST_OUT", "/content/forecast"))
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive"); ROOT = Path("/content/drive/MyDrive/forecast")
KEY = {k: CFG[k] for k in ["model_a","model_b","seed","n_questions","cand_per_relation","max_q_per_relation",
                            "n_updates_max","test_frac","val_frac","steps","rank","lr_grid","update_batch"]}
OUT = ROOT / hashlib.md5(json.dumps(KEY, sort_keys=True).encode()).hexdigest()[:8]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "config.json").write_text(json.dumps({**CFG, "gates": GATES}, indent=1))
RESULTS = {"mode": MODE}
def save_results(): (OUT / f"results_{MODE}.json").write_text(json.dumps(RESULTS, indent=1, default=float))
print("Mode:", MODE, "| saving to", OUT)

# ---------- 1. Model and side-by-side adapters
class BatchedLoRA(nn.Module):
    """A frozen linear layer plus K independent adapters. Rows of the batch are grouped by adapter."""
    def __init__(self, base):
        super().__init__(); self.base = base; self.A = self.B = None
    def forward(self, x):
        y = self.base(x)
        if self.A is None: return y
        K, (n, T, d) = self.A.shape[0], x.shape
        h = x.reshape(K, -1, d).to(self.A.dtype)
        h = torch.bmm(torch.bmm(h, self.A.transpose(1, 2)), self.B.transpose(1, 2))
        return y + (2.0 * h).reshape(n, T, -1).to(y.dtype)

def sync():
    if DEV == "cuda": torch.cuda.synchronize()

class Lab:
    """A frozen language model with swappable adapters on the query and value projections."""
    def __init__(self, name):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPE).to(DEV).eval()
        self.model.requires_grad_(False)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self.slots = []
        for mod in list(self.model.modules()):
            for attr in ("q_proj", "v_proj"):
                if isinstance(getattr(mod, attr, None), nn.Linear):
                    w = BatchedLoRA(getattr(mod, attr)); setattr(mod, attr, w); self.slots.append(w)
        self.head = self.model.get_output_embeddings()

    def set_adapters(self, K, seed=0, rank=None):
        """K fresh adapters that all start from identical weights (B = 0, so the model is unchanged)."""
        rank = rank or CFG["rank"]; g = torch.Generator().manual_seed(seed)
        for s in self.slots:
            d_in, d_out = s.base.in_features, s.base.out_features
            a = (torch.rand(rank, d_in, generator=g) * 2 - 1) / math.sqrt(d_in)
            s.A = nn.Parameter(a.to(DEV).unsqueeze(0).repeat(K, 1, 1))
            s.B = nn.Parameter(torch.zeros(K, d_out, rank, device=DEV))
    def clear(self):
        for s in self.slots: s.A = s.B = None
    def params(self): return [p for s in self.slots for p in (s.A, s.B)]

    # --- text in, tensors out
    def ids(self, s): return self.tok(s, add_special_tokens=False)["input_ids"]
    def pad_batch(self, rows, marks=None):
        T = max(map(len, rows)); N = len(rows)
        ids = torch.full((N, T), self.pad); mask = torch.zeros(N, T, dtype=torch.long); ans = torch.zeros(N, T, dtype=torch.bool)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r); mask[i, :len(r)] = 1
            if marks is not None: ans[i, marks[i]:len(r)] = True
        return ids.to(DEV), mask.to(DEV), ans.to(DEV)
    def qa_batch(self, prompts, answers):
        p = [self.ids(x) for x in prompts]; a = [self.ids(" " + x.strip()) for x in answers]
        return self.pad_batch([x + y for x, y in zip(p, a)], [len(x) for x in p])

    def hidden(self, ids, mask): return self.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

    def answer_logp(self, ids, mask, ans):
        """Average log-probability per answer token, and whether the first answer token is the top guess."""
        h = self.hidden(ids, mask)[:, :-1]; am = ans[:, 1:]; tgt = ids[:, 1:][am]
        row = torch.arange(len(ids), device=DEV).unsqueeze(1).expand_as(am)[am]
        first = (am.cumsum(1) == 1)[am]; h = h[am]; lps, tops = [], []
        for i in range(0, len(h), 2048):
            lg = self.head(h[i:i+2048]).float(); t = tgt[i:i+2048]
            lps.append(lg.log_softmax(-1).gather(1, t[:, None])[:, 0]); tops.append(lg.argmax(-1) == t)
        lp, top = torch.cat(lps), torch.cat(tops)
        out = torch.zeros(len(ids), device=DEV).index_add(0, row, lp) / am.sum(1)
        t1 = torch.zeros(len(ids), dtype=torch.bool, device=DEV); t1[row[first]] = top[first]
        return out, t1

    @torch.no_grad()
    def score(self, batch, K=1, shared=True):
        """Score questions under each of K adapters. shared: same questions for all. Returns arrays [K, n]."""
        ids, mask, ans = batch
        if not shared: ids, mask, ans = (x.reshape(K, -1, x.shape[1]) for x in (ids, mask, ans))
        n = ids.shape[0] if shared else ids.shape[1]; T = ids.shape[-1]
        c = max(1, min(n, CFG["max_tokens"] // (K * T))); L, P = [], []
        for j in range(0, n, c):
            b = [(x[j:j+c].repeat(K, 1) if shared else x[:, j:j+c].reshape(-1, T)) for x in (ids, mask, ans)]
            t = int(b[1].sum(1).max()); l, p = self.answer_logp(*(x[:, :t] for x in b))
            L.append(l.reshape(K, -1)); P.append(p.reshape(K, -1))
        return torch.cat(L, 1).cpu().numpy().astype("float32"), torch.cat(P, 1).cpu().numpy()

    def text_loss(self, ids, mask):
        lg = self.head(self.hidden(ids, mask)[:, :-1]).float(); m = mask[:, 1:].float()
        ce = F.cross_entropy(lg.transpose(1, 2), ids[:, 1:], reduction="none")
        return (ce * m).sum(1) / m.sum(1)

    def learn(self, texts, lr, steps=None):
        """Train adapter k on texts[k] only. Continues from whatever the adapters already hold."""
        ids, mask, _ = self.pad_batch([self.ids(t) for t in texts])
        opt = torch.optim.Adam(self.params(), lr=lr)
        for _ in range(steps or CFG["steps"]):
            opt.zero_grad(set_to_none=True); self.text_loss(ids, mask).sum().backward(); opt.step()

    # --- the gradient baseline: how each text and each question would like to move the weights
    def _grads(self, per_row):
        per_row.sum().backward()
        g = torch.cat([s.B.grad.flatten(1) for s in self.slots], 1).float(); return g
    def text_grads(self, texts):
        self.set_adapters(len(texts)); ids, mask, _ = self.pad_batch([self.ids(t) for t in texts])
        loss = self.text_loss(ids, mask); return self._grads(-loss), loss.detach().cpu().numpy()
    def question_grads(self, batch, bs=20):
        G = []
        for i in range(0, len(batch[0]), bs):
            b = [x[i:i+bs] for x in batch]; self.set_adapters(len(b[0])); G.append(self._grads(self.answer_logp(*b)[0]))
        return torch.cat(G)
    @torch.no_grad()
    def mean_state(self, strings, bs=64):
        out = []
        for i in range(0, len(strings), bs):
            ids, mask, _ = self.pad_batch([self.ids(s) for s in strings[i:i+bs]])
            h = self.hidden(ids, mask).float(); m = mask.unsqueeze(-1).float(); out.append((h * m).sum(1) / m.sum(1))
        h = torch.cat(out); return h
    def free(self):
        self.clear(); self.model = self.head = None; self.slots = []; gc.collect()
        if DEV == "cuda": torch.cuda.empty_cache()

# ---------- 2. Data
def load_records():
    p = os.environ.get("FORECAST_DATA")
    if p: return json.loads(Path(p).read_text())
    from datasets import load_dataset
    return list(load_dataset("azhx/counterfact", split="train"))

def build_data():
    path = OUT / "data.json"
    if path.exists(): return json.loads(path.read_text())
    rng = random.Random(CFG["seed"]); recs, seen = [], set()
    for r in load_records():
        w = r["requested_rewrite"]
        if "{}" in w["prompt"] and w["subject"] not in seen:
            seen.add(w["subject"])
            recs.append(dict(relation=w["relation_id"], subject=w["subject"], prompt=w["prompt"].format(w["subject"]),
                             true=w["target_true"]["str"].strip(), new=w["target_new"]["str"].strip(), para=r["paraphrase_prompts"][0]))
    rng.shuffle(recs); by = defaultdict(list)
    for r in recs: by[r["relation"]].append(r)
    cands, rest = [], []
    for rel in sorted(by): cands += by[rel][:CFG["cand_per_relation"]]; rest += by[rel][CFG["cand_per_relation"]:]
    known = np.ones(len(cands), bool); strength = np.zeros(len(cands))
    for name in (CFG["model_a"], CFG["model_b"]):
        lab = Lab(name); lp, top = lab.score(lab.qa_batch([c["prompt"] for c in cands], [c["true"] for c in cands]))
        print(f"{name}: knows {top.mean():.0%} of {len(cands)} candidate questions"); known &= top[0]; strength += lp[0]; lab.free()
    # take questions topic by topic so no topic dominates; top up with the best-known rest if needed
    pool = defaultdict(list)
    for i in np.argsort(-strength):
        if known[i]: pool[cands[i]["relation"]].append(i)
    for v in pool.values(): rng.shuffle(v)
    pick = [v[k] for k in range(CFG["max_q_per_relation"]) for _, v in sorted(pool.items()) if k < len(v)][:CFG["n_questions"]]
    if len(pick) < CFG["n_questions"]:
        print(f"Only {len(pick)} questions known by both; topping up with the next best"); have = set(pick)
        pick += [i for i in np.argsort(-strength) if i not in have][:CFG["n_questions"] - len(pick)]
    questions = [dict(cands[i], answer=cands[i]["true"]) for i in pick]
    rng.shuffle(rest); rest = rest[:CFG["n_updates_max"]]; updates = []
    for i, r in enumerate(rest):
        kind = "new" if rng.random() < 0.7 else "true"; a = r[kind]
        updates.append(dict(id=i, relation=r["relation"], kind=kind, answer=a, prompt=r["prompt"], para=r["para"], text=f"{r['prompt']} {a}."))
    rels = sorted({u["relation"] for u in updates}); rng.shuffle(rels)
    nt, nv = max(1, round(CFG["test_frac"]*len(rels))), max(1, round(CFG["val_frac"]*len(rels)))
    split = {r: ("test" if i < nt else "val" if i < nt+nv else "train") for i, r in enumerate(rels)}
    for u in updates: u["split"] = "seen" if split[u["relation"]] == "train" and u["id"] % 10 == 7 else split[u["relation"]]
    d = dict(questions=questions, updates=updates, split=split); path.write_text(json.dumps(d)); return d

DATA = build_data(); QS, UPS = DATA["questions"], DATA["updates"]
Q_REL = np.array([q["relation"] for q in QS]); U_REL = np.array([u["relation"] for u in UPS]); SPLIT = np.array([u["split"] for u in UPS])
print(f"{len(QS)} questions over {len(set(Q_REL))} topics | {len(UPS)} updates:", pd.Series(SPLIT).value_counts().to_dict())
for u in UPS[:4]: print("  ", u["kind"], "|", u["text"])

# ---------- 3. Make updates and measure what changed
def calibrate(lab):
    path = OUT / f"lr_{lab.name.split('/')[-1]}.json"
    if path.exists(): return json.loads(path.read_text())["lr"]
    us = [u for u in UPS if u["split"] == "train" and u["kind"] == "new"][-CFG["update_batch"]:]; K = len(us); rows = []
    qa = lab.qa_batch([u["prompt"] for u in us], [u["answer"] for u in us]); pa = lab.qa_batch([u["para"] for u in us], [u["answer"] for u in us])
    qb = lab.qa_batch([q["prompt"] for q in QS], [q["answer"] for q in QS]); lab.set_adapters(K); base, kn = lab.score(qb, K)
    for lr in CFG["lr_grid"]:
        lab.set_adapters(K); lab.learn([u["text"] for u in us], lr)
        lp, top = lab.score(qb, K)
        rows.append(dict(lr=lr, learned=float(lab.score(qa, K, False)[1].mean()), learned_reworded=float(lab.score(pa, K, False)[1].mean()),
                         side_effect_size=float(np.abs(lp - base).mean()), questions_kept=float(top[:, kn[0]].mean())))
    ok = [r["lr"] for r in rows if r["learned"] >= CFG["learned_target"]]; lr = ok[0] if ok else CFG["lr_grid"][-1]
    print(pd.DataFrame(rows).round(5).to_string(index=False)); print("Chosen learning rate:", lr, "" if ok else "(none reached the target)")
    path.write_text(json.dumps(dict(lr=lr, rows=rows))); return lr

def shard_dir(name): d = OUT / name.split("/")[-1]; d.mkdir(exist_ok=True); return d

def collect(lab, ids, lr, tag="main", seed=0):
    """Run updates in batches and save each batch. Finished batches are skipped, so this resumes."""
    d, UB = shard_dir(lab.name), CFG["update_batch"]; chunks = [ids[i:i+UB] for i in range(0, len(ids), UB)]
    todo = [c for c in chunks if not (d / f"{tag}_{c[0]:05d}_{len(c)}.npz").exists()]
    if not todo: return
    qb = lab.qa_batch([q["prompt"] for q in QS], [q["answer"] for q in QS])
    qg = lab.question_grads(qb); qn = qg.norm(dim=1); lab.clear()
    qs = lab.mean_state([f"{q['prompt']} {q['answer']}" for q in QS])
    mu = qs.mean(0); qs = F.normalize(qs - mu, dim=1); bases, t_all = {}, time.time()
    for n, c in enumerate(todo):
        us = [UPS[i] for i in c]; K = len(us); texts = [u["text"] for u in us]
        if K not in bases: lab.set_adapters(K); b_ = lab.score(qb, K); bases[K] = b_[0].mean(0); known = b_[1][0]
        own = lab.qa_batch([p for u in us for p in (u["prompt"], u["para"])], [u["answer"] for u in us for _ in "ab"])
        lab.set_adapters(K, seed); own0, _ = lab.score(own, K, False)
        sync(); t0 = time.time(); lab.learn(texts, lr); sync(); t1 = time.time()
        after, top = lab.score(qb, K); sync(); t2 = time.time(); own1, ownt = lab.score(own, K, False)
        sync(); t3 = time.time(); g, loss = lab.text_grads(texts)
        dot, sgn = (g @ qg.T), (g.sign() @ qg.T); cos = dot / (g.norm(dim=1)[:, None] * qn[None] + 1e-9); sync(); t4 = time.time()
        lab.clear(); sim = F.normalize(lab.mean_state(texts) - mu, dim=1) @ qs.T
        np.savez(d / f"{tag}_{c[0]:05d}_{K}.npz", ids=np.array(c), delta=after - bases[K], top=top, base=bases[K], known=known,
                 own_delta=own1 - own0, own_top=ownt, dot=dot.cpu().numpy(), sgn=sgn.cpu().numpy(), cos=cos.cpu().numpy(), sim=sim.cpu().numpy(),
                 loss=loss, gnorm=g.norm(dim=1).cpu().numpy(), t_learn=(t1-t0)/K, t_score=(t2-t1)/K, t_grad=(t4-t3)/K)
        if n % 20 == 0 or n == len(todo) - 1:
            el = time.time() - t_all; print(f"  {tag}: {n+1}/{len(todo)} batches, {el/60:.1f} min, about {el/(n+1)*(len(todo)-n-1)/60:.0f} min left")

def load(name, tag="main", n=None):
    f = sorted(shard_dir(name).glob(f"{tag}_*.npz")); z = [dict(np.load(x)) for x in f]
    o = np.unique(np.concatenate([s["ids"] for s in z]), return_index=True)[1]; R = {}
    for k in z[0]: R[k] = z[0][k] if k in ("base", "known") else np.array([s[k] for s in z]) if z[0][k].ndim == 0 else np.concatenate([s[k] for s in z])[o]
    keep = R["ids"] < (n or N_RUN); return {k: (v if k in ("base", "known") or k.startswith("t_") else v[keep]) for k, v in R.items()}

# ---------- 4. How forecasts are scored
def center(X, train): return X - np.median(X[train], 0, keepdims=True)

def side_scores(y, preds, mask=None, n=2000, seed=0, min_rows=10):
    """y and each prediction: [updates, questions]. Average within-question rank correlation, 95% range, bootstrap draws."""
    M = np.ones(y.shape, bool) if mask is None else mask; U = len(y); keep = M.sum(0) >= min(min_rows, U); out, draws = {}, {}
    if not keep.any(): return {k: dict(score=np.nan, lo=np.nan, hi=np.nan) for k in preds}, {}
    W = np.vstack([np.ones(U), np.random.default_rng(seed).multinomial(U, np.ones(U)/U, size=n)]).astype("float64")
    def ranks(X):
        X = X[:, keep]; R = np.zeros(X.shape)
        if mask is None: R = rankdata(X, axis=0)
        else:
            for c in range(X.shape[1]): m = M[:, keep][:, c]; R[m, c] = rankdata(X[m, c])
        mk = M[:, keep]; return (R - (R*mk).sum(0)/mk.sum(0)) * mk
    N = np.maximum(W @ M[:, keep], 1); ry = ranks(y); Sy, Syy = W @ ry, W @ ry**2
    for k, p in preds.items():
        rp = ranks(p); Sx, Sxx, Sxy = W @ rp, W @ rp**2, W @ (rp*ry)
        r = ((Sxy - Sx*Sy/N) / np.sqrt(np.maximum((Sxx - Sx**2/N) * (Syy - Sy**2/N), 1e-9))).mean(1)
        draws[k] = r; out[k] = dict(score=r[0], lo=np.quantile(r[1:], .025) if n else r[0], hi=np.quantile(r[1:], .975) if n else r[0])
    return out, draws
def qrho(a, b): return float(side_scores(a, {"x": b}, n=0)[0]["x"]["score"])

def rho(a, b): return float(np.corrcoef(rankdata(a.ravel()), rankdata(b.ravel()))[0, 1])

def bars(res, title, agree=None):
    k = sorted(res, key=lambda x: res[x]["score"]); v = [res[x]["score"] for x in k]
    e = [[res[x]["score"]-res[x]["lo"] for x in k], [res[x]["hi"]-res[x]["score"] for x in k]]
    fig, ax = plt.subplots(figsize=(7, .45*len(k)+1.3)); ax.barh(k, v, xerr=e, color=["#2a6fbb" if "Forecaster" in x else "#b8c4d0" for x in k], ecolor="#555", capsize=3)
    if agree: ax.axvline(agree, color="#555", ls="--", lw=1.2); ax.text(agree, len(k)-.45, "same update, new random start", color="#555", fontsize=8, ha="right", va="bottom")
    ax.set_xlabel("Rank correlation with measured side effects"); ax.set_title(title, loc="left", pad=14); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(OUT / f"{MODE}_{title.split(':')[0].replace(' ','_').lower()}.png", dpi=150); plt.show()
