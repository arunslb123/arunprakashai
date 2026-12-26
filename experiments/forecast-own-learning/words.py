"""Is a lost fact really gone? Teaches the same 200 copies again and lets each one go on writing. See plan_words.md.
python words.py          about 5 minutes on an A100, after run.py has finished its part `start` (it reuses its data and learning rate)
python words.py --tiny   the same path on the small test models, after run.py --tiny"""
import json, os, sys, time
TINY = "--tiny" in sys.argv; tail = "_tiny" if TINY else ""
os.environ.update(MPLBACKEND="Agg", FORECAST_OUT=os.path.abspath("work" + tail), FORECAST_SMALL=os.path.abspath("out" + tail), FORECAST_MINUTES="60", FORECAST_T0=str(time.time()), TOKENIZERS_PARALLELISM="false")
if TINY: import tiny; tiny.prepare(os.environ["FORECAST_OUT"])
from common import *
A = P.CFG["model_a"]; N = min(200, P.N_RUN - 8); MORE = 40 if TINY else 1000; NEW = 12; UB = P.CFG["update_batch"]
note = WORK / "data_note.json"; first = WORK / "data_first_draw.json"
r0 = dict(np.load(WORK / "one_start0.npz")); lr = float(r0["lr"]); cand, recs = candidates(); pick = np.random.default_rng(0)
some = sorted((cand[i] for i in pick.permutation(len(cand))[:MORE]), key=lambda c: len(c["prompt"]))       # as in part 1g
F_ = [(q["prompt"], q["answer"], q["relation"]) for q in P.QS] + [(c["prompt"], c["true"], c["relation"]) for c in some]; nq = len(P.QS)
lab = get_lab(A); tok = lab.tok; norm = lambda s: " " + " ".join("".join(c if c.isalnum() else " " for c in s.lower()).split()) + " "
rng = np.random.default_rng(1); by = defaultdict(list)
for j, (_, a, rel) in enumerate(F_): by[rel].append(j)
other = np.array([rng.choice(o) if (o := [k for k in by[rel] if norm(F_[k][1]) != norm(a)]) else -1 for _, a, rel in F_])            # another fact's answer on the same topic, for luck
right = [norm(a) for _, a, _ in F_]; wrong = [right[k] if k >= 0 else None for k in other]

@torch.no_grad()
def write_on(K):
    """[K, facts, NEW] tokens, greedy."""
    out = []; rows = [lab.ids(p) for p, _, _ in F_]; step = 4 if TINY else 40
    order = np.argsort([len(r) for r in rows], kind="stable")
    for i in range(0, len(rows), step):
        b = [rows[j] for j in order[i:i+step]]; T = max(map(len, b)); ids = torch.full((len(b), T), lab.pad); mask = torch.zeros_like(ids)
        for k, r in enumerate(b): ids[k, T-len(r):] = torch.tensor(r); mask[k, T-len(r):] = 1
        ids, mask = ids.repeat(K, 1).to(P.DEV), mask.repeat(K, 1).to(P.DEV)
        g = lab.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, use_cache=True, pad_token_id=lab.pad)[:, T:]
        out.append(g.reshape(K, len(b), NEW).cpu().numpy())
    x = np.concatenate(out, 1); y = np.empty_like(x); y[:, order] = x; return y
def read(g):
    t = [[norm(x) for x in tok.batch_decode(row, skip_special_tokens=True)] for row in g]
    return np.array([[a in x for a, x in zip(right, row)] for row in t]), np.array([[w is not None and w in x for w, x in zip(wrong, row)] for row in t])

lab.set_adapters(1, 0); g0 = write_on(1); said0, luck0 = read(g0); said0, luck0 = said0[0], luck0[0]
answer1 = np.array([lab.ids(" " + a.strip())[0] for _, a, _ in F_]); top0 = g0[0, :, 0] == answer1; say(f"untouched: first word right {top0[:nq].mean():.1%} and {top0[nq:].mean():.1%}, said {said0[:nq].mean():.1%} and {said0[nq:].mean():.1%}, luck {luck0.mean():.1%}")
G, S, L_ = [], [], []
for i in range(0, N, UB):
    us = P.UPS[i:i+UB]; lab.set_adapters(len(us), 0); lab.learn([u["text"] for u in us], lr); g = write_on(len(us)); s, l = read(g); G.append(g); S.append(s); L_.append(l); say(f"{i+len(us)} sentences")
G, S, L_ = np.concatenate(G), np.concatenate(S), np.concatenate(L_); np.savez_compressed(WORK / "words.npz", first=g0, after=G, said=S, luck=L_)

W = draws(N); top = G[:, :, 0] == answer1[None]; A_, B_ = np.arange(nq), np.arange(nq, len(F_)); d = dict(first_token_as_measured=float((G[:, :nq, 0] == r0["guess"]).mean()), new_tokens=NEW)
def both_ways(before, after, which):
    b, a = before[which], after[:, which]; gone, came = (b & ~a).sum(1), (~b & a).sum(1)
    return dict(n=len(which), before=int(b.sum()), after=ci(mean_draws(a.sum(1), W)), lost=ci(mean_draws(gone, W)), gained=ci(mean_draws(came, W)), gained_minus_lost=ci(mean_draws(came - gone, W)), lost_share=ci(mean_draws(gone / max(1, b.sum()), W)), sentences_that_gain_more=int((came > gone).sum()), sentences_that_lose_more=int((came < gone).sum()))
for name, w in (("the_200", A_), ("the_1000", B_)): d[name] = dict(first_word=both_ways(top0, top, w), said=both_ways(said0, S, w), luck_before=float(luck0[w].mean()), luck_after=ci(mean_draws(L_[:, w].mean(1), W)))
u, q = np.where(top0[None, :nq] & ~top[:, :nq]); g1 = G[u, q, 0]; place = r0["place"][u, q]; small = np.array([(t := tok.decode([x]).strip()) in SMALL_WORDS or not any(c.isalnum() for c in t) for x in g1])
sh = lambda m: ci((W @ np.bincount(u[m], minlength=N)) / np.maximum(W @ np.bincount(u, minlength=N), 1e-9))
d["lost_first_place"] = dict(n=len(u), small_word=sh(small), still_said=sh(S[u, q]), still_said_after_a_small_word=float(S[u, q][small].mean()), still_said_after_another_word=float(S[u, q][~small].mean()), luck=float(L_[u, q].mean()), still_said_when_a_tie=float(S[u, q][place == 0].mean()) if (place == 0).any() else None)
u2, q2 = np.where(~top0[None, nq:] & top[:, nq:]); before = g0[0, nq:, 0][q2]; txt = [tok.decode([x]) for x in before]; v, n = np.unique(txt, return_counts=True); o = np.argsort(-n)[:20]
d["gained_first_place"] = dict(n=len(u2), first_guess_before_small_word=float(np.mean([t.strip() in SMALL_WORDS or not any(c.isalnum() for c in t) for t in txt])) if txt else None, said_before=float(said0[nq:][q2].mean()) if len(q2) else None, most_common=[[str(v[i]), int(n[i])] for i in o])
f = np.array([x["kind"] == "new" for x in P.UPS[:N]]); d["said_200_lost_share_false_true"] = [float((said0[None, :nq] & ~S[:, :nq])[m].sum(1).mean() / said0[:nq].sum()) for m in (f, ~f)]
text = lambda i, j: tok.decode(G[i, j]); pickr = np.random.default_rng(2).permutation(len(u))[:36]
d["examples_lost"] = [[P.UPS[u[k]]["text"], F_[q[k]][0], F_[q[k]][1], text(u[k], q[k]), bool(S[u[k], q[k]])] for k in pickr]
gone = np.argwhere(said0[None, :nq] & ~S[:, :nq]); d["examples_not_said"] = [[P.UPS[i]["text"], F_[j][0], F_[j][1], tok.decode(g0[0, j]), text(i, j)] for i, j in gone[np.random.default_rng(3).permutation(len(gone))[:16]]]
write("words", d); print(json.dumps(tidy(d), ensure_ascii=False))
