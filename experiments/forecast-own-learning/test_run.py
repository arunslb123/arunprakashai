"""python test_run.py   hand-made cases for every scoring function, and the new measuring code against the published one on the tiny model. Runs on the CPU."""
import os, sys
os.environ.update(CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", FORECAST_OUT=os.path.abspath("work_test"), FORECAST_SMALL=os.path.abspath("out_test"), TOKENIZERS_PARALLELISM="false")
import tiny; tiny.prepare(os.environ["FORECAST_OUT"])
from common import *
ok = lambda n, c: (print(("ok   " if c else "WRONG"), n, flush=True), BAD.append(n) if not c else None); BAD = []; near = lambda a, b, t=1e-6: np.allclose(a, b, atol=t, rtol=0)

# --- scoring, by hand
rng = np.random.default_rng(0); Y = rng.normal(size=(40, 7))
ok("score: same order is 1, reversed is -1", near(score(Y, np.exp(Y))[0], 1) and near(score(Y, -Y)[0], -1))
ok("score: a constant added to a fact changes nothing", near(score(Y, Y + np.arange(7) * 100)[0], 1))
ok("score: 3 sentences by hand (ranks 1 2 3 against 1 3 2 give 0.5)", near(P.side_scores(np.array([[1.], [2.], [3.]]), {"x": np.array([[1.], [3.], [2.]])}, n=0)[0]["x"]["score"], .5))
W = draws(4); ok("mean_draws: plain mean first, only the chosen rows", near(mean_draws([1, 2, 3, 6], W)[0], 3) and near(mean_draws([1, 2, 3, 6], W, np.array([1, 0, 0, 1], bool))[0], 3.5) and near(W.sum(1), 4))
ok("draws: the same resamples as the published side_scores", near(P.side_scores(Y, {"x": Y + rng.normal(size=Y.shape)}, n=5)[1]["x"].shape[0], 6) and near(draws(40)[1:6], np.random.default_rng(0).multinomial(40, np.ones(40)/40, size=5)))
y = np.array([[-5., -4, 1, 2, 3], [3, 2, 1, -4, -5]]); ok("named: hits among the k hurt most", near(named(y, np.array([[-9., 0, -8, 1, 2], [5, 4, 3, 2, 1]]), 2), [1, 2]))
ok("spotted: all, none, half, nothing lost", near(np.nan_to_num(spotted(np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]], bool), np.array([[1, 2, 3, 4], [4, 3, 2, 1], [1, 2, 3, 4], [1, 2, 3, 4]])), nan=-1), [1, 0, .5, -1]))
ok("by_row: one row up, one row down", near(by_row(np.array([[1., 2, 3], [1, 2, 3]]), np.array([[2., 4, 9], [3, 2, 1]])), [1, -1]))
S = np.array([[.5, .7, .9, 1.], [.95, .96, .97, 1.], [.1, .2, .3, .4]]); V = np.array([[1., 2, 4, 9]] * 3); m = [.5, 1, 2, 4]
ok("at_share: on a point, half way, outside", near(at_share(S, m, V, .9)[0], 4) and near(at_share(S, m, V, .8)[0], 3) and np.isnan(at_share(S, m, V, .9)[1:]).all())
ok("where_cost_is: half way between two ways, in any order, and nothing outside", near(where_cost_is(np.array([[.3, .1], [.1, .3], [.1, .2]]), np.array([[.4, .8], [.8, .4], [.8, .4]]), np.array([.2, .2, .5]))[:2], .6) and np.isnan(where_cost_is(np.array([[.1, .2]]), np.array([[.8, .4]]), np.array([.5]))[0]))
ok("ranged: no value, no range, a normal one", (ranged([float("nan"), 1, 2]), ranged([.5, None, None]), ranged(None), f2([.5, .4, .6]), pc([.091, .08, .1])) == ("n/a", "0.50 (? to ?)", "n/a", "0.50 (0.40 to 0.60)", "9.1% (8.0 to 10.0)"))
K_ = [kind_of_guess(*x) for x in ((5, " Asia", 5, {5, 6}), (6, " Africa", 5, {6}), (7, " the", 5, {7}), (8, " “", 5, set()), (9, " In", 5, {9}), (10, " Bob", 5, {9}), (11, " St.", 5, {9}))]
ok("kind_of_guess: taught, on the topic, small word even if an answer begins with it, a quote mark, 'In' as in Indiana, others", K_ == [KINDS[i] for i in (0, 1, 2, 2, 1, 3, 3)])
cand, recs = candidates(); have_ = {(c["prompt"], c["true"]) for c in cand}; ok("candidates: the pool holds all chosen facts and none of the sentences", all((q["prompt"], q["answer"]) in have_ for q in P.QS) and not any(u["prompt"] in {c["prompt"] for c in cand} for u in P.UPS))
v = np.array([-3.79, -.2, 0, .05, 1.7]); ok("squeeze keeps the size within 13%", (np.abs(np.sinh(squeeze(v) / 4.) * .1 - v) < .13 * np.abs(v) + .013).all())
Z = rng.normal(size=(200, 50)); X = Z + rng.normal(size=Z.shape); ok("16 levels change a score by less than 0.005", abs(P.qrho(Z, X) - P.qrho(squeeze(Z).astype(float), levels(X).astype(float))) < .005)
n, left = pack([("a", np.arange(10)), ("big", rng.integers(0, 255, 90_000).astype("uint8")), ("c", np.ones(5))], limit=50_000)
with np.load(OUT / "per_question.npz") as z: ok("pack: leaves out what does not fit, the rest can be read back", left == ["big"] and near(z["a"], np.arange(10)) and near(z["c"], 1) and n < 50_000)

# --- the lab, against the published code
A = P.CFG["model_a"]; lab = get_lab(A); qb = questions(lab); K = 5; ids = list(range(12)); lr = P.calibrate(lab)
lab.set_adapters(K); l, p = lab.score(qb, K); a = lab.look(qb, K); ok("look = published score", near(a["lp"], l) and (a["top"] == p).all())
ok("place 0 exactly where the right answer is first, lead above 0 there", ((a["place"] == 0) == a["top"]).all() and ((a["lead"] > 0) == a["top"]).all() and (a["runner"] != a["guess"]).all())
lg = lab.model(input_ids=qb[0], attention_mask=qb[1]).logits; first = qb[2].float().argmax(1); at = lg[torch.arange(len(lg)), first - 1]; right = qb[0][torch.arange(len(lg)), first]
ok("first guess, place and lead against the model's plain output", (at.argmax(-1).numpy() == a["guess"][0]).all() and ((at > at.gather(1, right[:, None])).sum(1).numpy() == a["place"][0]).all() and near((at.gather(1, right[:, None])[:, 0] - at.scatter(1, right[:, None], -1e9).max(1).values).detach().numpy(), a["lead"][0], 1e-3))
lab.clear(); size = P.CFG["update_batch"]; P.collect(lab, ids, lr, tag="cmp", seed=1); pub = P.load(A, "cmp", 10**9); mine = teach(lab, ids, lr, 1); f = forecasts(lab, ids, 0)
ok("teach = published collect (change, first guess, own answers)", near(mine["delta"], pub["delta"], 1e-4) and (mine["top"] == pub["top"]).all() and (mine["own_top"] == pub["own_top"]).all() and near(mine["own_delta"], pub["own_delta"], 1e-4) and (mine["known"] == pub["known"]).all())
ok("forecasts = published collect (all four)", all(np.allclose(f[k], pub[k], rtol=1e-3, atol=1e-4 * np.abs(pub[k]).max()) for k in ("dot", "sgn", "cos", "sim")))
ok("another start gives another forecast", not np.allclose(f["sgn"], forecasts(lab, ids, 1)["sgn"], rtol=1e-2))
texts = [P.UPS[i]["text"] for i in ids[:K]]; lab.set_adapters(K, 0); fb, fa = lab.fresh(texts, qb, 7); ok("fresh on the untouched model = published forecast, nothing from the A weights", np.allclose(fb, f["sgn"][:K], rtol=1e-3, atol=1e-4 * np.abs(fb).max()) and (fa == 0).all())

# --- a fresh gradient in the middle of training: is it the real slope?
lab.model.double(); tiny_step = teach(lab, ids, 1e-5, 0, 1); s0 = score(tiny_step["delta"], forecasts(lab, ids)["sgn"])[0]; ok(f"after one very small step the forecast is nearly perfect ({s0:.4f})", s0 > .99)
x = teach(lab, ids, 1e-5, 0, 1, line=True); s0 = score(x["delta"], x["line"])[0]; ok(f"so is the straight line to the true end ({s0:.4f})", s0 > .99)
lab.set_adapters(K, 0); lab.learn(texts, lr, 6); ids2, mask, _ = lab.pad_batch([lab.ids(P.UPS[i]["text"]) for i in range(20, 20 + K)]); second = [P.UPS[i]["text"] for i in range(20, 20 + K)]
fb, fa = lab.fresh(second, qb); gb, ga = lab.both_grads(-lab.text_loss(ids2, mask)); e = 1e-6; st = [(a.detach().clone(), b.detach().clone()) for a, b in lab.here()]
def step(e):
    i = j = 0; new = []
    for a, b in st:
        na, nb = a[0].numel(), b[0].numel(); new.append((nn.Parameter(a + e * ga[:, i:i+na].sign().reshape(a.shape)), nn.Parameter(b + e * gb[:, j:j+nb].sign().reshape(b.shape)))); i += na; j += nb
    lab.put(new)
    with torch.no_grad(): return lab.answer_logp(*(x.repeat(K, 1) for x in qb))[0].reshape(K, -1).numpy()
up, down = step(3e-4), step(-3e-4); slope = (up - down) / 6e-4; ok(f"fresh = slope of a small real move (agreement {np.corrcoef(slope.ravel(), (fa+fb).ravel())[0,1]:.5f}, size {np.polyfit((fa+fb).ravel(), slope.ravel(), 1)[0]:.3f})", np.corrcoef(slope.ravel(), (fa + fb).ravel())[0, 1] > .999 and abs(np.polyfit((fa + fb).ravel(), slope.ravel(), 1)[0] - 1) < .02)
drop_lab(); lab = get_lab(A); qb = questions(lab)

# --- stopping for a fresh gradient must not change the training; two in a row must start like one
x = teach(lab, ids, lr, 0, 8, line=True); y = teach(lab, ids, lr, 0, 8, line=True, renew=2); ok("training with new gradients every 2 steps ends in the same place", near(x["delta"], y["delta"], 1e-3) and near(x["moved"], y["moved"], 1e-3))
z = teach(lab, ids, lr, 0, 8, renew=1); e = [np.abs(v - x["delta"]).mean() / np.abs(x["delta"]).mean() for v in (x["line"], y["renewed"], z["renewed"])]; ok(f"more new gradients on the way come closer to the true change (miss {e[0]:.2f}, {e[1]:.2f}, {e[2]:.2f})", e[0] > e[1] > e[2])
o = after_one(lab, [20], ids, lr); w = teach_two(lab, [20] * len(ids), ids, lr, 0, fresh=True); ok("after_one = the same pairs taught one by one (change and fresh forecast)", near(o["change"][0], w["after2"] - w["after1"], 2e-3) and all(np.allclose(o[k][0], w[k], rtol=1e-2, atol=2e-3 * np.abs(w[k]).max()) for k in ("fresh_a", "fresh_b")))
n = after_one(lab, [20], ids, lr, new_adapter=True); lab.set_adapters(1, 0); lab.learn([P.UPS[20]["text"]], lr); st = snapshot(lab); same = lab.look(qb, 1); plain = [s.base for s in lab.slots]
for s, (a_, b_) in zip(lab.slots, st): s.base = WithPast(s.base, a_, b_)
lab.set_adapters(3, 0); past = lab.look(qb, 3); ok("a finished adapter under a new empty one answers like the adapter itself", near(past["lp"], same["lp"], 1e-3) and (past["top"] == same["top"]).all())
for s, x_ in zip(lab.slots, plain): s.base = x_
lab.clear(); ok("the new adapter's forecast is another one, and the layers are put back", not np.allclose(n["fresh_b"], o["fresh_b"], rtol=1e-2) and near(teach(lab, ids[:K], lr, 0, 8)["delta"], x["delta"][:K], 1e-3) and np.isfinite(n["change"]).all())
t = teach_two(lab, ids, ids[::-1], lr, 0, fresh=True); ok("two in a row: after the first = one sentence alone", near(t["after1"], x["delta"], 1e-3) and (t["top1"] == x["top"]).all())
lab.set_adapters(K, 0); lab.learn(texts, lr); lab.learn(second, lr); w = lab.look(qb, K)["lp"]; u = teach_two(lab, ids[:K], list(range(20, 20 + K)), lr, 0); ok("two in a row = learn() twice, as in the published stage 2", near(u["after2"], w - u["base"], 1e-3))
none = [after_one(lab, [20], ids, lr, new_adapter=w, lr_first=0.) for w in (False, True)]; f0 = forecasts(lab, ids)["sgn"]
ok("a first sentence taught with no strength: both ways give the numbers of the untouched model", all(near(z["change"][0], x["delta"], 1e-3) and np.allclose((z["fresh_a"] + z["fresh_b"])[0], f0, rtol=1e-2, atol=2e-3 * np.abs(f0).max()) and z["lost_by_first"][0] == 0 for z in none))
tries = []
def short_of_memory():
    tries.append(P.CFG["max_tokens"])
    if len(tries) < 3: raise torch.cuda.OutOfMemoryError("made up")
    return dict(a=np.arange(3))
r = keep("memory", short_of_memory); ok("out of memory: tries again with half the batch, saves, and skips it the next time", tries[1] == tries[0] // 2 and tries[2] == tries[0] // 4 and near(r["a"], [0, 1, 2]) and near(keep("memory", None)["a"], [0, 1, 2]))
import shutil; shutil.rmtree("work_test", ignore_errors=True); shutil.rmtree("out_test", ignore_errors=True)
print("ALL GOOD" if not BAD else f"FAILED: {BAD}"); sys.exit(bool(BAD))
