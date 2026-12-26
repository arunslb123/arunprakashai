"""Looks taken after the run, not planned before it. Reads the saved numbers in work/, needs no GPU. Writes out/after.json."""
import os, sys, json
from pathlib import Path
HERE = Path(__file__).parent; W_ = next((HERE / "work").glob("*/one_start0.npz")).parent
import numpy as np
from scipy.stats import rankdata
z = lambda n: np.load(W_ / f"{n}.npz")
r, f = z("one_start0"), z("forecast_start0"); d = {}
small = np.load(HERE / "out" / "per_question.npz"); T = json.loads(bytes(small["texts_json"]).decode()); facts, sents = T["facts"], T["sentences"]
kn = r["known"]; lost = ~r["top"]; lead = r["lead0"]; S = f["sgn"]; Y = r["delta"]; N, Q = lost.shape
rng = np.random.default_rng(0); draw = np.vstack([np.ones(N), rng.multinomial(N, np.ones(N) / N, size=2000)])
ci = lambda v: [round(float(x), 4) for x in (lambda b: (b[0], *np.quantile(b[1:], [.025, .975])))((draw[:, np.isfinite(v)] @ v[np.isfinite(v)]) / draw[:, np.isfinite(v)].sum(1))]
def auc(l, v):
    n, m = l.sum(), (~l).sum(); return np.nan if not n or not m else 1 - (rankdata(v)[l].sum() - n * (n + 1) / 2) / (n * m)
def caught(l, v, k): return l[np.argsort(v, kind="stable")[:k]].sum() / l.sum() if l.any() else np.nan
# 1. which facts get lost: the sum, how sure the model was, and both. Both = place in one list + place in the other (nothing fitted)
R = lambda v: rankdata(v) / Q
rules = dict(the_sum=lambda i: S[i], how_sure=lambda i: lead, both_places_added=lambda i: R(S[i]) + R(lead))
# fitted: new lead = lead + c * sum, c chosen on the other half of the sentences
half = np.arange(N) % 2
def with_c(c): return np.array([auc(lost[i], lead + c * S[i] / S.std()) for i in range(N)])
C = [0, .05, .1, .2, .3, .5, .75, 1, 1.5, 2, 3, 5]; A = {c: with_c(c) for c in C}; best = {h: max(C, key=lambda c: np.nanmean(A[c][half != h])) for h in (0, 1)}
fit = np.where(half == 0, A[best[0]], A[best[1]])
d["who_gets_lost"] = {k: dict(told_apart=ci(np.array([auc(lost[i], g(i)) for i in range(N)])), share_of_lost_in_the_first_20=ci(np.array([caught(lost[i], g(i), 20) for i in range(N)])), share_of_lost_in_the_first_40=ci(np.array([caught(lost[i], g(i), 40) for i in range(N)]))) for k, g in rules.items()}
d["who_gets_lost"]["lead_plus_c_times_sum"] = dict(told_apart=ci(fit), c=best, share_of_lost_in_the_first_20=ci(np.array([caught(lost[i], lead + best[half[i]] * S[i] / S.std(), 20) for i in range(N)])), share_of_lost_in_the_first_40=ci(np.array([caught(lost[i], lead + best[half[i]] * S[i] / S.std(), 40) for i in range(N)])))
# 2. lost by how far the right answer was ahead, in five groups of 40
o = np.argsort(lead); d["lost_by_lead"] = [dict(lead_from=round(float(lead[g].min()), 2), lead_to=round(float(lead[g].max()), 2), lost=round(float(lost[:, g].mean()), 4), mean_abs_change=round(float(np.abs(Y[:, g]).mean()), 3)) for g in np.array_split(o, 5)]
c = lost.mean(0); d["facts_never_lost"] = int((c == 0).sum()); d["share_of_losses_in_the_20_worst_facts"] = round(float(np.sort(c)[::-1][:20].sum() / c.sum()), 3); d["worst_facts"] = [[facts[j][0], round(float(c[j]), 3), round(float(lead[j]), 2)] for j in np.argsort(-c)[:12]]
per = lost.sum(1); d["lost_by_sentence"] = dict(median=float(np.median(per)), quartiles=[float(x) for x in np.quantile(per, [.25, .75])], most=int(per.max()), least=int(per.min()))
# 3. what replaced them
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base"); u, q = np.where(lost); g = r["guess"][u, q]; tie = r["place"][u, q] == 0
v, n = np.unique(g, return_counts=True); k = np.argsort(-n)[:70]; d["new_first_guess"] = [[tok.decode([int(v[i])]), int(n[i]), int((tie & (g == v[i])).sum())] for i in k]; d["lost_answers"] = len(u); d["ties"] = int(tie.sum())
d["new_first_guess_kinds"] = len(v)
# 4. the five sentences of the post: every kind of loss, with the words
five = [i for i, s in enumerate(sents) if any(s[0].startswith(x) for x in ("Lost", "Vantaa", "The Aeronauts", "Biberach", "Warsaw"))]
d["five"] = [dict(sentence=sents[i][0], lost=int(lost[i].sum()), facts=[[facts[j][0], tok.decode([int(r["guess"][i, j])]), int(r["place"][i, j]), round(float(lead[j]), 2), round(float(Y[i, j]), 2)] for j in np.argsort(Y[i]) if lost[i, j]][:14]) for i in five]
# 5. the 1,000 facts: by topic
m = z("one_1000facts"); b0, b1 = m["more_top0"], m["more_top"]; gone, came = (~b1[:, b0]).sum(1), b1[:, ~b0].sum(1)
d["thousand"] = dict(right_before=int(b0.sum()), lost=ci(gone.astype(float)), gained=ci(came.astype(float)), more_gained_than_lost=int((came > gone).sum()), sentences=N, for_false=[round(float(gone[[s[2] == "new" for s in sents]].mean()), 1), round(float(came[[s[2] == "new" for s in sents]].mean()), 1)], for_true=[round(float(gone[[s[2] != "new" for s in sents]].mean()), 1), round(float(came[[s[2] != "new" for s in sents]].mean()), 1)],
                     facts_ever_gained=int((b1[:, ~b0].any(0)).sum()), gains_in_the_50_most_gained=round(float(np.sort(b1[:, ~b0].sum(0))[::-1][:50].sum() / b1[:, ~b0].sum()), 3), mean_change_known=round(float(m["more_delta"][:, b0].mean()), 3), mean_change_unknown=round(float(m["more_delta"][:, ~b0].mean()), 3), five={sents[i][0]: [int(gone[i]), int(came[i])] for i in five})
d["mean_change_200"] = round(float(Y.mean()), 3); d["share_of_the_200_that_got_likelier"] = round(float((Y > 0).mean()), 3)
(HERE / "out" / "after.json").write_text(json.dumps(d, ensure_ascii=False)); print(json.dumps(d, ensure_ascii=False))
