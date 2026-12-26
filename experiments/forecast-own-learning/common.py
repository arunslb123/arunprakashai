"""Shared pieces: the lab with a few extra readings, one condition at a time saved to disk, ranges, and the small result file."""
import json, math, os, time, zipfile, io
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from scipy.stats import rankdata
from transformers.utils import logging as quiet
quiet.disable_progress_bar(); quiet.set_verbosity_error()
import published as P

WORK = P.OUT; OUT = Path(os.environ["FORECAST_SMALL"]); OUT.mkdir(parents=True, exist_ok=True)
T0 = float(os.environ.get("FORECAST_T0", time.time())); LIMIT = float(os.environ.get("FORECAST_MINUTES", "85")) * 60
def say(*a): print(f"[{(time.time()-T0)/60:5.1f} min]", *a, flush=True)
class OutOfTime(Exception): pass


class Lab(P.Lab):
    """The published lab. look() does what score() did and also says what the first guess was."""
    def _look(self, ids, mask, ans):
        h = self.hidden(ids, mask)[:, :-1]; am = ans[:, 1:]; tgt = ids[:, 1:][am]
        row = torch.arange(len(ids), device=P.DEV).unsqueeze(1).expand_as(am)[am]
        first = (am.cumsum(1) == 1)[am]; h = h[am]; lps, F_ = [], []
        for i in range(0, len(h), 2048):
            lg = self.head(h[i:i+2048]).float(); t = tgt[i:i+2048]; f = first[i:i+2048]
            lps.append(lg.log_softmax(-1).gather(1, t[:, None])[:, 0])
            lg, t = lg[f], t[f]; right = lg.gather(1, t[:, None])[:, 0]; guess = lg.argmax(-1); v, k = lg.topk(2)
            lead = torch.where(guess == t, right - v[:, 1], right - v[:, 0])       # how far the right answer is ahead of the best other word
            F_.append(torch.stack([(guess == t).double(), guess.double(), (lg > right[:, None]).sum(1).double(), lead.double(),
                                   torch.where(k[:, 0] == guess, k[:, 1], k[:, 0]).double()]))
        lp = torch.zeros(len(ids), device=P.DEV).index_add(0, row, torch.cat(lps)) / am.sum(1)
        return torch.cat([lp.double()[None], torch.cat(F_, 1)])

    @torch.no_grad()
    def look(self, batch, K=1, shared=True):
        """As the published score(), same chunks. dict of [K, n]: lp, top, guess, place (0 = first), lead, runner (second guess)."""
        ids, mask, ans = batch
        if not shared: ids, mask, ans = (x.reshape(K, -1, x.shape[1]) for x in (ids, mask, ans))
        n = ids.shape[0] if shared else ids.shape[1]; T = ids.shape[-1]
        c = max(1, min(n, P.CFG["max_tokens"] // (K * T))); R = []
        for j in range(0, n, c):
            b = [(x[j:j+c].repeat(K, 1) if shared else x[:, j:j+c].reshape(-1, T)) for x in (ids, mask, ans)]
            t = int(b[1].sum(1).max()); R.append(self._look(*(x[:, :t] for x in b)).reshape(6, K, -1))
        r = torch.cat(R, 2).cpu().numpy()
        return dict(lp=r[0].astype("float32"), top=r[1] > 0, guess=r[2].astype("int32"), place=r[3].astype("int32"), lead=r[4].astype("float32"), runner=r[5].astype("int32"))

    # --- gradients at another random start (the published code always used start 0)
    def text_grads_at(self, texts, start):
        self.set_adapters(len(texts), start); ids, mask, _ = self.pad_batch([self.ids(t) for t in texts]); return self._grads(-self.text_loss(ids, mask))
    def question_grads_at(self, batch, start, bs=20):
        G = []
        for i in range(0, len(batch[0]), bs):
            b = [x[i:i+bs] for x in batch]; self.set_adapters(len(b[0]), start); G.append(self._grads(self.answer_logp(*b)[0]))
        return torch.cat(G)

    # --- gradients at the weights the copies have now
    def here(self): return [(s.A, s.B) for s in self.slots]
    def put(self, state):
        for s, (a, b) in zip(self.slots, state): s.A, s.B = a, b
    def both_grads(self, per_row):
        for p in self.params(): p.grad = None                                      # learn() leaves the gradient of its last step behind
        per_row.sum().backward()
        g = [torch.cat([getattr(s, x).grad.flatten(1) for s in self.slots], 1).float() for x in "BA"]
        for p in self.params(): p.grad = None
        return g
    def copies(self, state, k, n): self.put([(nn.Parameter(A[k:k+1].detach().repeat(n, 1, 1)), nn.Parameter(B[k:k+1].detach().repeat(n, 1, 1))) for A, B in state])
    def question_slopes(self, state, k, qb, bs=100):
        """Gradient of every question's answer at the weights of copy k in state. [questions, weights], B and A parts."""
        G = []
        for i in range(0, len(qb[0]), bs): b = [x[i:i+bs] for x in qb]; self.copies(state, k, len(b[0])); G.append(self.both_grads(self.answer_logp(*b)[0]))
        return [torch.cat(g) for g in zip(*G)]
    def slopes(self, state, moves, qb, bs=100):
        """For each copy k in state: how much would each question change if the weights went the way moves[k]? In straight lines. [2 (B, A), K, questions]."""
        live = self.here(); out = np.zeros((2, len(moves[0]), len(qb[0])), "float64")
        for k in range(len(moves[0])):
            for x, (q, m) in enumerate(zip(self.question_slopes(state, k, qb, bs), moves)): out[x, k] = (q @ m[k]).cpu().numpy()
        self.put(live); return out
    def text_signs(self, texts):
        """The way Adam's first step would go for texts[k], at the weights copy k has now. B and A parts."""
        ids, mask, _ = self.pad_batch([self.ids(t) for t in texts]); return [g.sign() for g in self.both_grads(-self.text_loss(ids, mask))]
    def fresh(self, texts, qb, bs=100):
        """Optimiser-aware forecast at the weights each copy has now. The B part is all that the published forecast had, because A gets no gradient while B is 0."""
        return self.slopes(self.here(), self.text_signs(texts), qb, bs)
    def go(self, texts, opt, steps):
        """The published training loop, but with an optimiser that is kept between calls."""
        ids, mask, _ = self.pad_batch([self.ids(t) for t in texts])
        for _ in range(steps):
            opt.zero_grad(set_to_none=True); self.text_loss(ids, mask).sum().backward(); opt.step()


# ---------------------------------------------------------------- the model in use, and one condition at a time
_LAB = {}
def get_lab(name, full=False):
    key = (name, full)
    if key not in _LAB:
        drop_lab(); P.DTYPE = torch.float32 if full or P.DEV == "cpu" else torch.bfloat16
        say(f"loading {name.split('/')[-1]}", "in full precision" if full else ""); _LAB[key] = Lab(name)
    return _LAB[key]
def drop_lab():
    while _LAB: _LAB.popitem()[1].free()

def keep(name, fn):
    """Run one condition, save all its numbers in the work folder, skip it on a restart. Halves the scoring batch if memory runs out."""
    p = WORK / f"{name}.npz"
    if not p.exists():
        if time.time() - T0 > LIMIT: raise OutOfTime(name)
        t = time.time()
        for attempt in range(4):
            try: r = fn(); break
            except torch.cuda.OutOfMemoryError:
                if attempt == 3: raise
            drop_lab(); torch.cuda.empty_cache(); P.CFG["max_tokens"] //= 2; say("out of memory, scoring in smaller parts:", P.CFG["max_tokens"])      # out here, because the error itself keeps the big arrays alive
        tmp = WORK / f"unfinished_{name}.npz"; np.savez_compressed(tmp, took=time.time() - t, **r); tmp.replace(p)
        say(f"  {name}: {time.time()-t:.0f} s")
    with np.load(p) as z: return {k: z[k] for k in z.files}
def have(name): return (WORK / f"{name}.npz").exists()
def write(name, d): (OUT / f"{name}.json").write_text(json.dumps(tidy(d), indent=1))

def tidy(x):
    if isinstance(x, dict): return {str(k): tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [tidy(v) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (float, np.floating)): return None if not np.isfinite(x) else round(float(x), 4)
    return int(x) if isinstance(x, np.integer) else x


# ---------------------------------------------------------------- the published measuring loop
def questions(lab): return lab.qa_batch([q["prompt"] for q in P.QS], [q["answer"] for q in P.QS])

def forecasts(lab, ids, start=0):
    """The four published forecasts, on the untouched model with adapters from the given start."""
    qb = questions(lab); qg = lab.question_grads_at(qb, start); qn = qg.norm(dim=1); lab.clear(); UB = P.CFG["update_batch"]; R = defaultdict(list)
    qs = lab.mean_state([f"{q['prompt']} {q['answer']}" for q in P.QS]); mu = qs.mean(0); qs = P.F.normalize(qs - mu, dim=1)
    for i in range(0, len(ids), UB):
        texts = [P.UPS[j]["text"] for j in ids[i:i+UB]]; g = lab.text_grads_at(texts, start); dot = g @ qg.T
        R["dot"].append(dot); R["sgn"].append(g.sign() @ qg.T); R["cos"].append(dot / (g.norm(dim=1)[:, None] * qn[None] + 1e-9)); lab.clear()
        R["sim"].append(P.F.normalize(lab.mean_state(texts) - mu, dim=1) @ qs.T)
    return {k: torch.cat(v).float().cpu().numpy() for k, v in R.items()}

def untouched(lab, qb, K):
    lab.set_adapters(K); b = lab.look(qb, K)
    return dict(base=b["lp"].mean(0), known=b["top"][0], lead0=b["lead"][0], first0=b["guess"][0], runner0=b["runner"][0])

def own_batch(lab, us): return lab.qa_batch([p for u in us for p in (u["prompt"], u["para"])], [u["answer"] for u in us for _ in "ab"])

def snapshot(lab): return [(x.detach().clone(), y.detach().clone()) for x, y in lab.here()]
def column(state, i): return [x[i] for x in state]
def moved(lab, state0):
    """How far the adapter weights travelled, for each copy."""
    return torch.sqrt(sum(((s.A - a) ** 2).sum((1, 2)) + ((s.B - b) ** 2).sum((1, 2)) for s, (a, b) in zip(lab.slots, state0))).detach().cpu().numpy()

def teach(lab, ids, lr, start=0, steps=None, more=None, line=False, renew=None):
    """The published loop: a fresh copy per sentence, train, ask the questions again. ids: which sentences.
    more: a second batch of questions. line: also forecast with the true end point of training (straight-line guess).
    renew: the same with new question gradients every so many steps, each used for the stretch that training really went next."""
    qb = questions(lab); UB = P.CFG["update_batch"]; R = defaultdict(list); start_of = {}; steps = steps or P.CFG["steps"]
    if line: qg = lab.question_grads_at(qb, start)
    for i in range(0, len(ids), UB):
        us = [P.UPS[j] for j in ids[i:i+UB]]; K = len(us); texts = [u["text"] for u in us]
        if K not in start_of: start_of[K] = untouched(lab, qb, K); more0, more1 = (lab.look(more, K), lab.look(more, 1)) if more else (None, None)
        b = start_of[K]; own = own_batch(lab, us); lab.set_adapters(K, start); o0 = lab.look(own, K, False); s0 = snapshot(lab)
        if renew:
            opt = torch.optim.Adam(lab.params(), lr=lr); f = 0
            for _ in range(0, steps, renew):
                was = snapshot(lab); lab.go(texts, opt, renew); f = f + lab.slopes(was, [torch.cat([(y - x).detach().flatten(1) for x, y in zip(*z)], 1).float() for z in ((column(was, 1), column(lab.here(), 1)), (column(was, 0), column(lab.here(), 0)))], qb).sum(0)
            R["renewed"].append(f)
        else: lab.learn(texts, lr, steps)
        a = lab.look(qb, K); o1 = lab.look(own, K, False)
        R["delta"].append(a["lp"] - b["base"]); R["moved"].append(moved(lab, s0))
        for k in ("top", "guess", "place"): R[k].append(a[k])
        R["own_delta"].append(o1["lp"] - o0["lp"]); R["own_top"].append(o1["top"]); R["own_top0"].append(o0["top"])
        if line: R["line"].append((torch.cat([(s.B - y).detach().flatten(1) for s, (_, y) in zip(lab.slots, s0)], 1).float() @ qg.T).cpu().numpy())
        if more: m = lab.look(more, K); R["more_top"].append(m["top"]); R["more_delta"].append((m["lp"] - more0["lp"].mean(0)).astype("float16"))
    b = next(iter(start_of.values())); out = {k: np.concatenate(v) for k, v in R.items()}
    if more: out["more_top0"], out["more_noise"] = more0["top"][0], (more0["top"][0] != more1["top"][0]).mean()
    lab.clear(); return dict(out, ids=np.array(ids), lr=lr, **b)

def teach_two(lab, first, second, lr, start=0, fresh=False):
    """Teach first[k], look, then teach second[k] to the same copy with a new optimiser, as the published stage 2 did."""
    qb = questions(lab); UB = P.CFG["update_batch"]; R = defaultdict(list); b = None
    for i in range(0, len(first), UB):
        ua, uc = ([P.UPS[j] for j in x[i:i+UB]] for x in (first, second)); K = len(ua); own = own_batch(lab, [u for p in zip(ua, uc) for u in p])
        if b is None or len(b["lp0"]) != K: b = untouched(lab, qb, K); b["lp0"] = np.repeat(b["base"][None], K, 0)
        lab.set_adapters(K, start); s0 = snapshot(lab)
        lab.learn([u["text"] for u in ua], lr); a1 = lab.look(qb, K); m1 = moved(lab, s0)
        if fresh: f = lab.fresh([u["text"] for u in uc], qb); R["fresh_b"].append(f[0]); R["fresh_a"].append(f[1])
        lab.learn([u["text"] for u in uc], lr); a2 = lab.look(qb, K); o = lab.look(own, K, False)
        R["after1"].append(a1["lp"] - b["base"]); R["after2"].append(a2["lp"] - b["base"]); R["top1"].append(a1["top"]); R["top2"].append(a2["top"])
        R["own_top"].append(o["top"]); R["moved1"].append(m1); R["moved2"].append(moved(lab, s0))
    b.pop("lp0"); lab.clear(); return dict({k: np.concatenate(v) for k, v in R.items()}, first=np.array(first), second=np.array(second), lr=lr, **b)


class WithPast(nn.Module):
    """A frozen layer together with an adapter that is finished and frozen too, so that the next sentence can start with a new adapter."""
    def __init__(self, base, A, B): super().__init__(); self.base, self.A, self.B, self.in_features, self.out_features = base, A[0], B[0], base.in_features, base.out_features
    def forward(self, x): y = self.base(x); return y + (2.0 * (x.to(self.A.dtype) @ self.A.T) @ self.B.T).to(y.dtype)

def after_one(lab, firsts, ids, lr, new_adapter=False, lr_first=None):
    """Teach one first sentence, then try every sentence of ids as the second, each on its own copy of that model.
    The second goes on with the same adapter, as in the published stage 2, or gets a new one from start 0 on top of the finished first.
    fresh: the forecast worked out on the model as it is after the first sentence. Everything is [first, second, questions]."""
    qb = questions(lab); UB = P.CFG["update_batch"]; R = defaultdict(list)
    for a in firsts:
        lab.set_adapters(1, 0); b = lab.look(qb, 1); lab.learn([P.UPS[a]["text"]], lr if lr_first is None else lr_first); one = lab.look(qb, 1); state = snapshot(lab); r = defaultdict(list); base = {}
        if new_adapter:
            plain = [s.base for s in lab.slots]
            for s, (x, y) in zip(lab.slots, state): s.base = WithPast(s.base, x, y)
            q = [lab.question_grads_at(qb, 0)]
        else: q = lab.question_slopes(state, 0, qb)
        for i in range(0, len(ids), UB):
            us = [P.UPS[j] for j in ids[i:i+UB]]; K = len(us); texts = [u["text"] for u in us]; lab.set_adapters(K, 0) if new_adapter else lab.copies(state, 0, K)
            if K not in base: base[K] = lab.look(qb, K)
            f = [(g @ x.T).cpu().numpy() for g, x in zip(lab.text_signs(texts), q)]; r["fresh_b"].append(f[0]); r["fresh_a"].append(f[1] if len(f) > 1 else 0 * f[0])
            lab.learn(texts, lr); x = lab.look(qb, K); r["change"].append(x["lp"] - base[K]["lp"].mean(0)); r["top"].append(x["top"]); r["own_top"].append(lab.look(own_batch(lab, us), K, False)["top"])
        if new_adapter:
            for s, x in zip(lab.slots, plain): s.base = x
        for k, v in r.items(): R[k].append(np.concatenate(v))
        R["lost_by_first"].append((b["top"][0] & ~one["top"][0]).sum())
    lab.clear(); return dict({k: np.stack(v) for k, v in R.items()}, first_ids=np.array(firsts), second_ids=np.array(ids), lr=lr)


# ---------------------------------------------------------------- scores and ranges
N_DRAWS = 2000
def draws(U, seed=0):
    """Row 0 counts every sentence once. The others resample whole sentences, exactly as the published side_scores does."""
    return np.vstack([np.ones(U), np.random.default_rng(seed).multinomial(U, np.ones(U)/U, size=N_DRAWS)]).astype("float64")
def ci(d): d = np.asarray(d, float); return [d[0], *np.nanquantile(d[1:], [.025, .975])] if np.isfinite(d[1:]).any() else [d[0], np.nan, np.nan]
def mean_draws(x, W, rows=None):
    """Average of one number per sentence, for every resample. rows: only these sentences."""
    x = np.asarray(x, float); r = np.ones(len(x), bool) if rows is None else rows; w = W[:, r]; return w @ x[r] / np.maximum(w.sum(1), 1e-9)
def score_draws(y, forecasts_): return P.side_scores(y, forecasts_, n=N_DRAWS)[1]
def score(y, x): return ci(score_draws(y, {"x": x})["x"])
def by_row(y, x): return np.array([P.rho(a, b) if np.std(b) > 0 and np.std(a) > 0 else 0. for a, b in zip(y, x)])
def named(y, x, k):
    """For each sentence: how many of the k facts it hurt most were among the k that x put lowest."""
    return np.array([len(set(np.argsort(a, kind="stable")[:k]) & set(np.argsort(b, kind="stable")[:k])) for a, b in zip(y, x)], float)
def spotted(lost, x):
    """For each sentence: chance that a lost fact stands lower in x than a kept one (0.5 = guessing). nan if nothing or everything was lost."""
    out = np.full(len(lost), np.nan)
    for i, (l, v) in enumerate(zip(lost, x)):
        n, m = l.sum(), (~l).sum()
        if n and m: out[i] = 1 - (rankdata(v)[l].sum() - n*(n+1)/2) / (n*m)
    return out
def nan_draws(x, W): r = np.isfinite(x); return mean_draws(np.where(r, x, 0), W, r)
def missing(x): return x is None or not np.isfinite(x)
def ranged(v, d=2, times=1, unit="", to=" to "):
    """value (low to high). n/a where there is no value, ? where there is no range."""
    return "n/a" if v is None or missing(v[0]) else f"{times*v[0]:.{d}f}{unit} (" + to.join("?" if missing(x) else f"{times*x:.{d}f}" for x in v[1:]) + ")"
f2 = lambda v, d=2: ranged(v, d); pc = lambda v, d=1: ranged(v, d, 100, "%")

def at_share(stuck, strength, values, target):
    """stuck, values: [draws, strengths], strengths rising. Reads each value where the share that stuck reaches the target,
    going in straight lines over log strength. nan where the target lies outside the measured strengths."""
    x = np.log(np.asarray(strength, float)); s = np.maximum.accumulate(stuck, 1); out = np.full(len(s), np.nan)
    for i in range(len(s)):
        if s[i, 0] > target or s[i, -1] < target: continue
        j = max(1, int(np.searchsorted(s[i], target))); lo, hi = s[i, j-1], s[i, j]; at = x[j] if hi <= lo else x[j-1] + (x[j]-x[j-1])*(target-lo)/(hi-lo)
        out[i] = np.interp(at, x, values[i])
    return out


def where_cost_is(lost, scores, target):
    """lost, scores: [draws, ways of teaching one sentence]. The score where the share of lost facts equals target, in straight lines between the ways, ordered by cost. nan outside them."""
    out = np.full(len(target), np.nan)
    for i in range(len(target)):
        o = np.argsort(lost[i])
        if lost[i][o[0]] <= target[i] <= lost[i][o[-1]]: out[i] = np.interp(target[i], lost[i][o], scores[i][o])
    return out


# ---------------------------------------------------------------- what replaced a lost answer, and the pool of facts
SMALL_WORDS = {"the", "a", "an", "in", "on", "at", "of", "to", "not", "now", "one", "and", "also", "both", "still", "currently", "located", "based", "by", "from", "that", "known", "called"}
KINDS = ("the answer just taught", "another answer on the fact's topic", "a small word such as the or a", "some other word")
def kind_of_guess(token, text, taught, on_topic):
    """token: the new first guess, and its text. taught: first token of the taught answer. on_topic: first tokens of all answers on the fact's topic.
    Small words come before the topic list, because a few answers in the dataset begin with one ("the ..."). Only lower case counts: "In" may begin "Indiana"."""
    w = text.strip()
    return KINDS[0] if token == taught else KINDS[2] if w in SMALL_WORDS or not any(c.isalnum() for c in w) else KINDS[1] if token in on_topic else KINDS[3]

def words(s): return set("".join(c if c.isalnum() else " " for c in s.lower()).split())
def candidates():
    """All facts that the published draw chose its 200 from (150 a topic), and the whole dataset."""
    rng = P.random.Random(P.CFG["seed"]); recs, seen, by = [], set(), defaultdict(list)
    for r in P.load_records():
        w = r["requested_rewrite"]
        if "{}" in w["prompt"] and w["subject"] not in seen: seen.add(w["subject"]); recs.append(dict(relation=w["relation_id"], prompt=w["prompt"].format(w["subject"]), true=w["target_true"]["str"].strip(), new=w["target_new"]["str"].strip()))
    rng.shuffle(recs)
    for r in recs: by[r["relation"]].append(r)
    return [c for rel in sorted(by) for c in by[rel][:P.CFG["cand_per_relation"]]], recs


# ---------------------------------------------------------------- the small file with per-question results
def squeeze(y): return np.clip(np.round(np.arcsinh(y / .1) * 4), -127, 127).astype("int8")             # undo: sinh(v/4)*0.1
def levels(x): return np.floor((rankdata(x, axis=0) - .5) / len(x) * 16).astype("uint8")                # place among the sentences, for each fact, in 16 steps
def pack(items, limit=250_000):
    """items: (name, array) in order of value. Written until the file would pass the limit; names what was left out."""
    left, buf = [], io.BytesIO()
    def dump(names):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w", zipfile.ZIP_LZMA) as z:
            for n, a in names: x = io.BytesIO(); np.save(x, a); z.writestr(n + ".npy", x.getvalue())
        return b.getvalue()
    size, ok = 0, []
    for n, a in items:
        s = len(dump([(n, a)]))
        if size + s > limit: left.append(n)
        else: size += s; ok.append((n, a))
    data = dump(ok); (OUT / "per_question.npz").write_bytes(data); return len(data), left
