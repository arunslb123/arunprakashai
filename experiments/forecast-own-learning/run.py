#!/usr/bin/env python3
"""Forecasting what training breaks: three like-for-like tests on Qwen3 base models.
python run.py            everything, about 55 to 65 minutes on an A100; safe to stop and start again
python run.py --tiny     the whole path on a CPU with very small models, a few minutes
python run.py --summary  only read the saved results again and print the summary"""
import argparse, json, os, re, subprocess, sys, time, traceback
ap = argparse.ArgumentParser(); ap.add_argument("--tiny", action="store_true"); ap.add_argument("--summary", action="store_true")
ap.add_argument("--minutes", default="85", help="start no new condition after this many minutes")
ap.add_argument("--parts", default="check,start,second,sizes"); args = ap.parse_args(); tail = "_tiny" if args.tiny else ""
os.environ.update(MPLBACKEND="Agg", FORECAST_OUT=os.path.abspath("work" + tail), FORECAST_SMALL=os.path.abspath("out" + tail), FORECAST_MINUTES=args.minutes, FORECAST_T0=str(time.time()))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false"); os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
if args.tiny:
    import tiny; tiny.prepare(os.environ["FORECAST_OUT"])          # small random models taught a made-up world, and settings to match
print("reading the data; on the first start this downloads two models (7 GB) and asks both which facts they know", flush=True)
from common import *

CFG, A = P.CFG, P.CFG["model_a"]; short = lambda n: n.split("/")[-1].replace("Qwen3-", "").replace("-Base", "")
SIZES = json.loads(os.environ["FORECAST_SIZES"]) if args.tiny else ["Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-4B-Base"]
STRENGTHS = [1.0, 0.65, 1.4, 0.8, 0.5]                              # times each model's own learning rate, in the order they are run
N = min(200, P.N_RUN - 8); IDS = list(range(N)); N_MORE = min(1000, 40 if args.tiny else 1000); NQ = len(P.QS)
SHARES = [0.90, 0.75]                                               # share of false sentences that stuck at which sizes are compared; the first is the main one

# ---------------------------------------------------------------- published numbers, to compare with
PUB = dict(score=[.741, .720, .762], plain=[.667, .641, .692], text=.04, twice=.96, lost=.091, stuck=.955, eighth=dict(score=.985, stuck=.08, lost=.002),
           stack=dict(score1=.738, score2=.437, lost1=.086, lost2=.290), double=dict(score=.436, lost=.368),
           sizes={"0.6B": [.985, .143, .726], "1.7B": [.955, .091, .741], "4B": [.940, .055, .781], "8B": [.885, .037, .780]})
FIVE = json.loads((P.Path(__file__).parent / "published_five.json").read_text())      # five sentences from the post: score, facts lost, and the measured change of the eight facts shown for each

def matches(): return sum(u["text"] in FIVE for u in P.UPS[:N])
def set_data(d):
    P.DATA, P.QS, P.UPS = d, d["questions"], d["updates"]; P.Q_REL = np.array([q["relation"] for q in P.QS]); P.U_REL = np.array([u["relation"] for u in P.UPS]); P.SPLIT = np.array([u["split"] for u in P.UPS])
def same_data():
    """The draw of facts and sentences hangs on which facts the two models knew, and near ties can flip with another scoring kernel.
    If the five sentences shown in the post are missing, score the candidates again in other ways until they are back."""
    path, note = P.OUT / "data.json", P.OUT / "data_note.json"
    if note.exists(): return json.loads(note.read_text())
    how, n = "as published", matches()
    if n < 5 and not args.tiny:
        first, size = P.DATA, CFG["max_tokens"]
        for tokens, flash, eff in ((60_000, True, True), (size, False, True), (size, False, False), (60_000, False, False)):
            say(f"only {n} of the 5 published sentences found; scoring the candidates again ({tokens} tokens, flash {flash}, memory-efficient {eff})")
            path.unlink(); CFG["max_tokens"] = tokens; torch.backends.cuda.enable_flash_sdp(flash); torch.backends.cuda.enable_mem_efficient_sdp(eff)
            try: set_data(P.build_data())
            finally: CFG["max_tokens"] = size; torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_mem_efficient_sdp(True)
            if matches() == 5: how = f"candidates scored with {tokens} tokens, flash {flash}, memory-efficient {eff}"; break
        else: how = "another draw of facts and sentences, same recipe"; set_data(first); path.write_text(json.dumps(first))
    d = dict(sentences_found=matches(), how=how); note.write_text(json.dumps(d)); return d

def versions():
    import transformers; v = dict(torch=torch.__version__, transformers=transformers.__version__, device=torch.cuda.get_device_name(0) if P.DEV == "cuda" else "cpu"); names = [A, CFG["model_b"]] + SIZES
    try:
        from huggingface_hub import HfApi
        if not args.tiny: api = HfApi(); v["revisions"] = {n: api.model_info(n).sha for n in dict.fromkeys(names)} | {"azhx/counterfact": api.dataset_info("azhx/counterfact").sha}
    except Exception as e: v["revisions"] = f"not read ({type(e).__name__})"
    return v

def steps(name, d, *fns):
    """The pieces of a part, one after the other. The numbers are written after each one, and an error in one doesn't stop the others."""
    bad = []
    for fn in fns:
        try: fn()
        except OutOfTime: raise
        except Exception: traceback.print_exc(); bad.append(fn.__name__); drop_lab()
        finally: write(name, d)
    if bad: raise RuntimeError(f"part {name}, stopped with an error: {', '.join(bad)}")

def rate(name):
    """The published way to choose a learning rate: the lowest of five that teaches 80% of 25 other sentences."""
    p = P.OUT / f"lr_{name.split('/')[-1]}.json"
    return json.loads(p.read_text())["lr"] if p.exists() else P.calibrate(get_lab(name))

false = lambda ids: np.array([P.UPS[i]["kind"] == "new" for i in ids])

# ---------------------------------------------------------------- 1. the published number again
def main_run(start): return keep(f"one_start{start}", lambda: teach(get_lab(A), IDS, rate(A), start, line=start == 0))
def main_forecast(start): return keep(f"forecast_start{start}", lambda: forecasts(get_lab(A), IDS, start))

def part_check():
    r0, r1, f = main_run(0), main_run(1), main_forecast(0); kn = r0["known"]; W = draws(N); Y = r0["delta"][:, kn]
    s = score_draws(Y, {k: f[k][:, kn] for k in ("sgn", "dot", "sim")}); five = {}; place = {(q["prompt"], q["answer"]): j for j, q in enumerate(P.QS)}; then, now = [], []
    for i, u in enumerate(P.UPS[:N]):
        if u["text"] in FIVE:
            e = FIVE[u["text"]]; five[u["text"]] = dict(score=P.rho(Y[i], f["sgn"][i, kn]), lost=int((~r0["top"][i, kn]).sum()), published=[e["score"], e["lost"]])
            for prompt, answer, change in e["facts"]:
                if (prompt, answer) in place: then.append(change); now.append(float(r0["delta"][i, place[prompt, answer]]))
    shown = {(a, b) for e in FIVE.values() for a, b, _ in e["facts"]}
    d = dict(data=json.loads((P.OUT / "data_note.json").read_text()), versions=versions(), learning_rate=float(r0["lr"]), known=int(kn.sum()), score=ci(s["sgn"]), plain=ci(s["dot"]), text=ci(s["sim"]),
             twice=score(Y, r1["delta"][:, kn]), lost=ci(mean_draws(1 - r0["top"][:, kn].mean(1), W)), stuck=ci(mean_draws(r0["own_top"][:, 0], W)), reworded=ci(mean_draws(r0["own_top"][:, 1], W)), five=five, published=PUB,
             facts_shown_in_the_post=dict(found=sum(x in place for x in shown), of=len(shown), compared=len(then), typical_difference=float(np.median(np.abs(np.subtract(now, then)))) if then else None, typical_published_change=float(np.median(np.abs(then))) if then else None, now_and_published=list(zip(now, then))))
    d["same_numbers"] = bool(abs(d["score"][0] - PUB["score"][0]) < .03 and abs(d["lost"][0] - PUB["lost"]) < .02); d["same_draw"] = d["data"]["sentences_found"] == 5; d["same_setup"] = d["same_numbers"] and d["same_draw"]
    d["verdict"] = "SAME SETUP" if d["same_setup"] else "SAME RECIPE, ANOTHER DRAW" if d["same_numbers"] else "NOT THE PUBLISHED SETUP"; write("check", d); g = d["facts_shown_in_the_post"]
    say(f"CHECK  gradient score {f2(d['score'], 3)}, published 0.741 (0.720 to 0.762) | facts lost {d['lost'][0]:.1%}, published 9.1% | sentences that stuck {d['stuck'][0]:.1%}, published 95.5% | trained twice {d['twice'][0]:.2f}, published 0.96")
    say(f"       facts shown in the post: {g['found']} of {g['of']} are in this draw; change in log-probability differs by {g['typical_difference']:.2f}, where the change itself is {g['typical_published_change']:.2f} (medians)" if then else "       none of the results shown in the post can be compared fact by fact")
    say("      ", d["verdict"], "" if d["same_setup"] else "- compare averages with the published ones, not single facts" if d["same_numbers"] else "- WARNING: compare the new numbers only with each other", "|", d["data"]["how"])

# ---------------------------------------------------------------- 2. another start, true and false, similarity, what replaced the lost answers
def part_start():
    lr = rate(A); r = {j: main_run(j) for j in (0, 1)}; f = {i: main_forecast(i) for i in (0, 1)}; r[2], f[2] = main_run(2), main_forecast(2); d = {}
    kn = r[0]["known"]; W = draws(N); Y = {j: r[j]["delta"][:, kn] for j in r}; S = {i: f[i]["sgn"][:, kn] for i in f}; lost = ~r[0]["top"][:, kn]; F_ = false(IDS); near = (P.U_REL[IDS][:, None] == P.Q_REL[None])[:, kn]

    def another_start():
        D = {(i, j): score_draws(Y[j], {"x": S[i]})["x"] for i in S for j in Y}; same = np.mean([D[i, i] for i in S], 0); other = np.mean([D[i, j] for i in S for j in Y if i != j], 0)
        two = np.mean([score_draws(Y[j], {"x": sum(S[i] / S[i].std() for i in S if i != j)})["x"] for j in Y], 0)
        d["another_start"] = dict(start0_on_start1=ci(D[0, 1]), same_start=ci(same), other_start=ci(other), head_start=ci(same - other), two_other_starts_added=ci(two), trained_twice=ci(np.mean([score_draws(Y[i], {"x": Y[j]})["x"] for i, j in ((0, 1), (0, 2), (1, 2))], 0)),
                                  straight_line_to_the_true_end=score(Y[0], r[0]["line"][:, kn]), all_pairs={f"{i}->{j}": float(v[0]) for (i, j), v in D.items()})
        a = d["another_start"]; say(f"START  gradient against the same start {f2(a['same_start'])}, against another start {f2(a['other_start'])}")

    def true_and_false():
        was = r[0]["own_top0"][:, 0]; now = r[0]["own_top"][:, 0]; L = lost.mean(1); groups = dict(false=F_, true=~F_, true_already_known=~F_ & was, true_not_known=~F_ & ~was)
        t = {k: dict(n=int(g.sum()), first_guess_before=float(was[g].mean()), first_guess_after=ci(mean_draws(now, W, g)), reworded=ci(mean_draws(r[0]["own_top"][:, 1], W, g)), lost=ci(mean_draws(L, W, g)),
                     size_of_change=ci(mean_draws(np.abs(Y[0]).mean(1), W, g)), score=score(Y[0][g], S[0][g]) if g.sum() >= 20 else None) for k, g in groups.items() if g.any()}
        t["lost_false_minus_true"] = ci(mean_draws(L, W, F_) - mean_draws(L, W, ~F_)); d["true_false"] = t

    tq = [words(q["prompt"] + " " + q["answer"]) for q, k in zip(P.QS, kn) if k]; tu = [words(P.UPS[i]["text"]) for i in IDS]
    sig = {"gradient": S[0], "similar states": f[0]["sim"][:, kn], "shared words": np.array([[len(a & b) / len(a | b) for b in tq] for a in tu]), "same topic": near.astype(float)}
    def similarity():                                                   # which way, and how far
        way = score_draws(Y[0], sig); far = score_draws(np.abs(Y[0]), {**sig, "gradient": np.abs(S[0])})
        t = {k: dict(direction=ci(way[k]), size=ci(far[k]), size_within_a_sentence=ci(mean_draws(by_row(np.abs(Y[0]), np.abs(v) if k == "gradient" else v), W))) for k, v in sig.items()}
        t["own_topic_moves_times_as_far"] = float(np.abs(Y[0])[near].mean() / np.abs(Y[0])[~near].mean()) if near.any() else None; d["similarity"] = t

    def which_facts():                                                  # for one sentence
        usual = (Y[0].sum(0) - Y[0]) / (N - 1); sure = np.repeat(r[0]["lead0"][kn][None], N, 0); rivals = dict(gradient=S[0], usual_change_of_the_fact=usual, how_sure_before=sure, similar_states=-sig["similar states"]); k40 = min(40, int(kn.sum()) // 5)
        t = {k: dict(order=ci(mean_draws(by_row(Y[0], v), W)), of_40_hurt_most=ci(mean_draws(named(Y[0], v, k40), W)), lost_facts_spotted=ci(nan_draws(spotted(lost, v), W))) for k, v in rivals.items()}
        t["gradient_minus_usual_change"] = ci(mean_draws(by_row(Y[0], S[0]) - by_row(Y[0], usual), W)); t["gradient_minus_how_sure"] = ci(mean_draws(by_row(Y[0], S[0]) - by_row(Y[0], sure), W))
        t["guessing"] = dict(order=0, of_40_hurt_most=k40 ** 2 / int(kn.sum()), lost_facts_spotted=.5); t["facts_named"] = k40; d["which_facts"] = t

    cand, recs = candidates()
    def replaced_by():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(A); first = lambda a: tok(" " + a.strip(), add_special_tokens=False)["input_ids"][0]; Q = np.where(kn)[0]; topic = defaultdict(set)
        for c in recs: topic[c["relation"]].update((first(c["true"]), first(c["new"])))
        u_, q_ = np.where(lost); g = r[0]["guess"][:, kn][u_, q_]; taught = {u: first(P.UPS[IDS[u]]["answer"]) for u in set(u_.tolist())}; text = {t: tok.decode([t]) for t in set(g.tolist())}
        kind = np.array([kind_of_guess(t, text[t], taught[u], topic[P.QS[Q[q]]["relation"]]) for u, q, t in zip(u_.tolist(), q_.tolist(), g.tolist())], dtype=object)
        share = lambda m: (W @ np.bincount(u_[m], minlength=N)) / np.maximum(W @ np.bincount(u_, minlength=N), 1e-9); place = r[0]["place"][:, kn][u_, q_]; run = r[0]["runner0"][Q[q_]]
        vals, cnt = np.unique(g, return_counts=True); o = np.argsort(-cnt)[:15]
        d["replaced_by"] = dict(lost_answers=len(u_), **{k: ci(share(kind == k)) for k in KINDS}, was_the_second_guess_before=ci(share(g == run)), right_answer_now_second=ci(share(place <= 1)), right_answer_still_in_top_5=ci(share(place <= 4)),
                                only_a_tie=ci(share(place == 0)), lead_before_lost=float(np.median(r[0]["lead0"][Q[q_]])) if len(q_) else None, lead_before_all=float(np.median(r[0]["lead0"][kn])), most_common=[[text[int(vals[i])], int(cnt[i])] for i in o])

    def random_facts():                                                 # from the pool that the 200 came from, known or not
        pick = np.random.default_rng(0); some = sorted((cand[i] for i in pick.permutation(len(cand))[:N_MORE]), key=lambda c: len(c["prompt"]))
        big = keep("one_1000facts", lambda: teach(get_lab(A), IDS, lr, 0, more=get_lab(A).qa_batch([c["prompt"] for c in some], [c["true"] for c in some]))); b0 = big["more_top0"]; b1 = big["more_top"]; k0 = b0.sum(); gone = mean_draws((~b1[:, b0]).sum(1), W); came = mean_draws(b1[:, ~b0].sum(1), W)
        d["random_facts"] = dict(n=len(b0), right_before=int(k0), right_after=ci(mean_draws(b1.sum(1), W)), lost_of_known=ci(mean_draws((~b1[:, b0]).mean(1), W)) if k0 else None, gained_of_unknown=ci(mean_draws(b1[:, ~b0].mean(1), W)) if k0 < len(b0) else None,
                                 lost=ci(gone), gained=ci(came), gained_for_each_lost=ci(came / np.maximum(gone, 1e-9)), flips_without_training=float(big["more_noise"]))

    def an_eighth():                                                    # full precision and the first 100 sentences, as published
        ids8 = IDS[:min(100, N)]; e = keep("one_eighth", lambda: teach(get_lab(A, True), ids8, lr / 8, 0)); fe = keep("forecast_full", lambda: forecasts(get_lab(A, True), ids8, 0)); k8 = e["known"]; b8, a8 = e["own_top0"][:, 0], e["own_top"][:, 0]
        d["eighth"] = dict(n=len(ids8), score=score(e["delta"][:, k8], fe["sgn"][:, k8]), lost=float((~e["top"][:, k8]).mean()), first_guess_before=float(b8.mean()), first_guess_after=float(a8.mean()), already_right_among_those=int((a8 & b8).sum()), newly_right=int((a8 & ~b8).sum()),
                           newly_right_false=int((a8 & ~b8 & false(ids8)).sum()), published=PUB["eighth"])
    steps("start", d, another_start, true_and_false, similarity, which_facts, replaced_by, random_facts, an_eighth)

# ---------------------------------------------------------------- 3. the second sentence
def part_second():
    lr = rate(A); r0, f0 = main_run(0), main_forecast(0); W = draws(N); kn = r0["known"]; first = f0["sgn"][:, kn]; Y0 = r0["delta"][:, kn]; one = score_draws(Y0, {"x": first})["x"]; d = {}

    def published_test():                                               # two sentences in a row, 48 sequences
        all_ids = np.arange(P.N_RUN); te = all_ids[P.SPLIT[:P.N_RUN] == "test"]; size = CFG["update_batch"]
        rng = np.random.default_rng(1); deep = min(CFG["depth"], len(te)); order = np.stack([rng.permutation(te)[:deep] for _ in range(CFG["n_seq"])])[:, :2]; uniq = np.unique(order)
        fs = keep("stack_forecast", lambda: forecasts(get_lab(A), uniq.tolist())); X = fs["sgn"][np.searchsorted(uniq, order)]
        def go():
            CFG["update_batch"] = len(order)
            try: return teach_two(get_lab(A), order[:, 0], order[:, 1], lr)
            finally: CFG["update_batch"] = size
        st = keep("stack", go); k = st["known"]
        d["published_test"] = dict(n=len(order), score1=score(st["after1"], X[:, 0]), score2=score(st["after2"], X.sum(1)), lost1=float((~st["top1"][:, k]).mean()), lost2=float((~st["top2"][:, k]).mean()), published=PUB["stack"])

    # the main test: 8 first sentences from outside the 200; after each, all 200 as the second one
    firsts = list(range(N, N + 8)); pick = np.vstack([np.arange(8), np.random.default_rng(1).integers(0, 8, (N_DRAWS, 8))])       # the ranges redraw first and second sentences
    def eight(t):
        z = [score_draws(c[:, kn], {"old": first, "fresh": (x + y)[:, kn], "fresh_b": x[:, kn], "alone": Y0}) for c, x, y in zip(t["change"], t["fresh_b"], t["fresh_a"])]
        D = {k: np.stack([x[k] for x in z], 1)[np.arange(N_DRAWS + 1)[:, None], pick].mean(1) for k in z[0]}
        return dict(firsts=len(firsts), seconds=N, facts_lost_by_the_first=t["lost_by_first"].tolist(), old=ci(D["old"]), fresh=ci(D["fresh"]), fresh_minus_old=ci(D["fresh"] - D["old"]), fresh_b_weights_only=ci(D["fresh_b"]), measured_on_the_untouched_model=ci(D["alone"]), untouched_model_same_sentences=ci(one),
                    fresh_minus_untouched=ci(D["fresh"] - one), old_minus_untouched=ci(D["old"] - one), old_for_each_first=[x["old"][0] for x in z], fresh_for_each_first=[x["fresh"][0] for x in z], second_sentence_stuck=float(t["own_top"][:, :, 0].mean()))
    def same_adapter(): d["second_sentence"] = eight(keep("after_one", lambda: after_one(get_lab(A), firsts, IDS, lr))); x = d["second_sentence"]; say(f"SECOND old forecast {f2(x['old'])}, fresh {f2(x['fresh'])}, difference {f2(x['fresh_minus_old'])}")
    def new_adapter(): d["second_sentence_new_adapter"] = eight(keep("after_one_new", lambda: after_one(get_lab(A), firsts, IDS, lr, new_adapter=True))); x = d["second_sentence_new_adapter"]; say(f"       with a new adapter: old {f2(x['old'])}, fresh {f2(x['fresh'])}, difference {f2(x['fresh_minus_old'])}")

    both = {}
    def both_sentences():                                               # 200 different pairs, each sentence once first and once second: what both together changed
        rng = np.random.default_rng(5); perm = rng.permutation(N)
        while (perm == np.arange(N)).any(): perm = rng.permutation(N)
        p = keep("two", lambda: teach_two(get_lab(A), IDS, perm.tolist(), lr, 0, fresh=True)); T2 = p["after2"][:, kn]; old = f0["sgn"][perm][:, kn]; new = (p["fresh_a"] + p["fresh_b"])[:, kn]; c = score_draws(T2, {"old": first + old, "fresh": first + new, "measured": Y0 + r0["delta"][perm][:, kn]})
        both.update(lost=mean_draws((~p["top2"][:, kn]).mean(1), W), score=c["old"])
        d["both_sentences"] = dict(n=N, lost1=ci(mean_draws((~p["top1"][:, kn]).mean(1), W)), lost2=ci(both["lost"]), old_added=ci(c["old"]), old_plus_fresh=ci(c["fresh"]), gain=ci(c["fresh"] - c["old"]), single_effects_added=ci(c["measured"]),
                                   same_topic_pairs=int((P.U_REL[IDS] == P.U_REL[perm]).sum()), first_sentence_still_right=float(p["own_top"][:, 0].mean()), second_sentence_right=float(p["own_top"][:, 2].mean()), moved=float(p["moved2"].mean()), change=float(np.abs(T2).mean()))

    def one_sentence():                                                 # taught for longer, harder, or gently
        runs = {"8 steps": r0, "16 steps": keep("one_16steps", lambda: teach(get_lab(A), IDS, lr, 0, 16)), "double strength": keep("one_double", lambda: teach(get_lab(A), IDS, lr * 2, 0)), "16 gentle steps": keep("one_gentle", lambda: teach(get_lab(A), IDS, lr / 2, 0, 16, line=True, renew=4))}
        runs["8 steps again"] = keep("one_renewed", lambda: teach(get_lab(A), IDS, lr, 0, line=True, renew=2)); F_ = false(IDS); L, Z, t = [], [], {}
        for n, r in runs.items():
            y = r["delta"][:, kn]; z = score_draws(y, {"old": first, **({k: r[k][:, kn] for k in ("line", "renewed")} if "renewed" in r else {})}); l = mean_draws((~r["top"][:, kn]).mean(1), W)
            if n != "8 steps again": L.append(l); Z.append(z["old"])
            t[n] = dict(lost=ci(l), stuck_false=ci(mean_draws(r["own_top"][:, 0], W, F_)), old=ci(z["old"]), moved=float(r["moved"].mean()), change=float(np.abs(y).mean()), **(dict(straight_line_to_the_true_end=ci(z["line"]), with_four_new_gradients=ci(z["renewed"]), gain=ci(z["renewed"] - z["line"])) if "renewed" in r else {}))
        d["one_sentence"] = t
        if not both: return                                             # the pairs stopped with an error: nothing to compare with
        L, Z = np.stack(L, 1), np.stack(Z, 1); at_ = where_cost_is(L, Z, both["lost"])       # one sentence, read where it costs as much as two did
        d["same_cost"] = dict(lost=ci(both["lost"]), one_sentence_score=ci(at_), two_sentence_score=ci(both["score"]), one_minus_two=ci(at_ - both["score"]), draws_that_reach_it=float(np.isfinite(at_[1:]).mean()))
    steps("second", d, published_test, same_adapter, new_adapter, both_sentences, one_sentence)

# ---------------------------------------------------------------- 4. four sizes, five strengths
def size_runs(run=True):
    R, bad = {}, []
    for name in SIZES:
        s = short(name)
        if run:
            try:
                keep(f"size_{s}_forecast", lambda: forecasts(get_lab(name), IDS)); lr = rate(name)
                for m in STRENGTHS: keep(f"size_{s}_x{m}", lambda: teach(get_lab(name), IDS, lr * m))
            except OutOfTime: raise
            except Exception: traceback.print_exc(); bad.append(s); drop_lab()       # the other sizes still run
            write("sizes", size_numbers(size_runs(False)))
        got = {m: keep(f"size_{s}_x{m}", None) for m in STRENGTHS if have(f"size_{s}_x{m}")}
        if got: R[s] = (keep(f"size_{s}_forecast", None), dict(sorted(got.items())))
    if bad: raise RuntimeError(f"sizes that stopped with an error: {', '.join(bad)}")
    return R

def size_numbers(R):
    if not R: return {}
    W = draws(N); F_ = false(IDS); known = {s: next(iter(r.values()))["known"] for s, (_, r) in R.items()}; shared = np.logical_and.reduce(list(known.values())); d = dict(facts_shared=int(shared.sum()), models={}, equal_share={}); C = {}
    lead = {s: next(iter(r.values()))["lead0"] for s, (_, r) in R.items()}; pair = [s for s in ("1.7B", "8B") if s in R] or list(R)[:2]
    alike = shared & (np.abs(lead[pair[0]] - lead[pair[1]]) < .75) if len(pair) == 2 else shared
    for s, (f, r) in R.items():
        kn = known[s]; T = []
        for m, x in r.items():
            z = score_draws(x["delta"][:, shared], {"g": f["sgn"][:, shared]})["g"]
            T.append(dict(m=m, false=mean_draws(x["own_top"][:, 0], W, F_), rew=mean_draws(x["own_top"][:, 1], W, F_), lost=mean_draws((~x["top"][:, shared]).mean(1), W), alike=mean_draws((~x["top"][:, alike]).mean(1), W) if alike.any() else np.full(len(W), np.nan), score=z))
        C[s] = T; o = r.get(1.0)
        d["models"][s] = dict(learning_rate=float(o["lr"]) if o else None, facts_known=int(kn.sum()), lead_before=float(np.median(lead[s][shared])), strengths={str(t["m"]): dict(stuck_false=ci(t["false"]), reworded_false=ci(t["rew"]), lost=ci(t["lost"]), score=ci(t["score"])) for t in T},
                              as_published=dict(stuck=float(o["own_top"][:, 0].mean()), lost=float((~o["top"][:, kn]).mean()), score=score(o["delta"][:, kn], f["sgn"][:, kn]), published=PUB["sizes"].get(s)) if o else None)
    base = C.get("1.7B"); word_target = next((float(t["rew"][0]) for t in base if t["m"] == 1.0), None) if base else None
    for target, by in [(t, "false") for t in SHARES] + ([(word_target, "rew")] if word_target else []):
        V = {s: {v: at_share(np.stack([t[by] for t in T], 1), [t["m"] for t in T], np.stack([t[v] for t in T], 1), target) for v in ("lost", "score", "alike")} for s, T in C.items() if len(T) > 1}
        e = {s: dict({k: ci(x) for k, x in v.items()}, inside_the_measured_strengths=bool(np.isfinite(v["lost"][0])), draws_that_reach_it=float(np.isfinite(v["lost"][1:]).mean())) for s, v in V.items()}
        for a, b in ([pair] if len(pair) == 2 else []):
            if a in V and b in V: e[f"{a} minus {b}"] = {k: ci(V[a][k] - V[b][k]) for k in ("lost", "score", "alike")}; e[f"{b} as a share of {a}"] = dict(lost=ci(V[b]["lost"] / V[a]["lost"]))
        d["equal_share"][f"{target:.0%} of false " + ("stuck" if by == "false" else "right when reworded")] = e
    d["facts_alike"] = int(alike.sum()); return d

def part_sizes():
    if not args.tiny:                                               # fetch the other models while the first one is working
        for p in FETCH:
            if p.poll() is None: say("waiting for the other models to arrive")
            try: p.wait(900)
            except subprocess.TimeoutExpired: p.kill()              # from_pretrained goes on with the download itself
    try: size_runs()
    finally: R = size_runs(False); d = size_numbers(R); write("sizes", d)
    main = next(iter(d.get("equal_share", {}).values()), {}); say("SIZES  facts lost where 90% of false sentences stick:", " | ".join(f"{s} {pc(v['lost'])}" for s, v in main.items() if s in R))

# ---------------------------------------------------------------- the summary and the small file
def read(n): p = OUT / f"{n}.json"; return json.loads(p.read_text()) if p.exists() else None
def summary():
    n2 = lambda v, d=2: ranged(v, d, to=".."); np_ = lambda v, d=1: ranged(v, d, 100, "%", ".."); one = lambda v, d=2: "n/a" if v is None or missing(v[0]) else f"{v[0]:.{d}f}"
    L = ["value (95% range) [published]"]; c, a, b, s = (read(n) or {} for n in ("check", "start", "second", "sizes"))
    if c:
        g = c["facts_shown_in_the_post"]; L += [f"CHECK 1.7B, {N} sentences, {c['known']} facts, lr {c['learning_rate']:g}: score {n2(c['score'])} [0.74], lost {np_(c['lost'])} [9.1], stuck {c['stuck'][0]:.1%} [95.5], trained twice {one(c['twice'])} [0.96], similarity {one(c['text'])} [0.04]. {c['verdict']}: {c['data']['sentences_found']} of 5 published sentences, {g['found']} of {g['of']} published facts"
                                                    + (f", their changes differ by {g['typical_difference']:.2f} (typical change {g['typical_published_change']:.2f})" if g["compared"] else "")]
        if c["five"]: L += [" score/lost: " + "; ".join(f"{t.split()[0] if not t.startswith('The') else 'Aeronauts'} {v['score']:.2f}/{v['lost']} [{v['published'][0]:.2f}/{v['published'][1]}]" for t, v in c["five"].items())]
    if "another_start" in a: x = a["another_start"]; L += [f"START same {n2(x['same_start'])}, another {n2(x['other_start'])}, difference {n2(x['head_start'], 3)}; to the true end {n2(x['straight_line_to_the_true_end'])}"]
    if "true_false" in a:
        t = a["true_false"]; L += ["KIND " + "; ".join(f"{k.replace('_', ' ')} (n={v['n']}): lost {np_(v['lost'])}" + ("" if "known" in k else f", right before {v['first_guess_before']:.0%}, after {v['first_guess_after'][0]:.0%}, score {one(v['score'])}") for k, v in t.items() if k in ("false", "true", "true_already_known")) + f"; false minus true {np_(t['lost_false_minus_true'])}"]
    if "similarity" in a: x = a["similarity"]; L += ["SIMILARITY direction/size: " + "; ".join(f"{k} {one(v['direction'])}/{n2(v['size'])}" for k, v in x.items() if isinstance(v, dict)) + f"; own topic moves {x['own_topic_moves_times_as_far'] or 0:.1f}x"]
    if "which_facts" in a:
        w = a["which_facts"]; L += [f"WHICH FACTS, one sentence (order/hits in {w['facts_named']}/lost ones spotted; guess 0/{w['guessing']['of_40_hurt_most']:.0f}/0.5): " + "; ".join(f"{k.replace('_', ' ')} {one(v['order'])}/{one(v['of_40_hurt_most'], 1)}/{one(v['lost_facts_spotted'])}" for k, v in w.items() if isinstance(v, dict) and k not in ("guessing", "similar_states")) + f"; order, gradient minus usual {n2(w['gradient_minus_usual_change'])}, minus how sure {n2(w['gradient_minus_how_sure'])}"]
    if "replaced_by" in a:
        r = a["replaced_by"]; L += [f"REPLACED BY: " + "; ".join(f"{t} {np_(r[k], 0)}" for t, k in (("taught answer", KINDS[0]), ("another on the topic", KINDS[1]), ("small word", KINDS[2]), ("other", KINDS[3]))) + "; " + ", ".join(f"{t} {100*(r[k][0] or 0):.0f}%" for t, k in (("old second guess", "was_the_second_guess_before"), ("right answer now 2nd", "right_answer_now_second"), ("in top 5", "right_answer_still_in_top_5"), ("a tie", "only_a_tie"))) + "; top: " + ", ".join(f"{k.strip()} {n}" for k, n in r["most_common"][:5])]
    if "random_facts" in a: g = a["random_facts"]; L += [f"{g['n']} FACTS FROM THE POOL: right before {g['right_before']}, after {n2(g['right_after'], 0)}; a sentence costs {n2(g['lost'], 1)} and gains {n2(g['gained'], 1)}, gains per loss {n2(g['gained_for_each_lost'])}; lost {np_(g['lost_of_known'])} of known; noise {g['flips_without_training']:.1%}"]
    if "eighth" in a: e = a["eighth"]; L += [f"1/8 STRENGTH score {one(e['score'], 3)} [0.985], right {e['first_guess_after']:.0%} [8%], right before training {e['first_guess_before']:.0%}, newly right {e['newly_right']}"]
    if "published_test" in b: p = b["published_test"]; L += [f"TWO IN A ROW, as published: {n2(p['score1'])} [0.74], then {n2(p['score2'])} [0.44]; lost {p['lost1']:.1%} [8.6], {p['lost2']:.1%} [29.0]"]
    for k, t in (("second_sentence", "SECOND SENTENCE ALONE:"), ("second_sentence_new_adapter", " with a new adapter:")):
        if k in b: x = b[k]; L += [f"{t} old {n2(x['old'])}, fresh {n2(x['fresh'])}, fresh minus old {n2(x['fresh_minus_old'])}; measured before {one(x['measured_on_the_untouched_model'])}" + ("" if "new" in k else f"; on the untouched model {one(x['untouched_model_same_sentences'])}")]
    if "both_sentences" in b: y = b["both_sentences"]; L += [f" both together: lost {np_(y['lost2'])}, old added {n2(y['old_added'])}, old+fresh {n2(y['old_plus_fresh'])}"]
    if "one_sentence" in b: L += ["ONE SENTENCE lost/false stuck/score: " + "; ".join(k + ("" if "again" in k else f" {v['lost'][0]:.1%}/{v['stuck_false'][0]:.0%}/{n2(v['old'])}") + (f", to the true end {one(v['straight_line_to_the_true_end'])}, renewed on the way {one(v['with_four_new_gradients'])}" if "gain" in v else "") for k, v in b["one_sentence"].items())]
    if "same_cost" in b: x = b["same_cost"]; L += [f" where one costs as much as two: {n2(x['one_sentence_score'])}, minus two {n2(x['one_minus_two'])}"]
    if s.get("models"):
        L += [f"SIZES, on {s['facts_shared']} facts all know"]
        for i, (t, e) in enumerate(s["equal_share"].items()):
            few = [f"{n} only in {v['draws_that_reach_it']:.0%} of redraws" for n, v in e.items() if v.get("inside_the_measured_strengths") and v["draws_that_reach_it"] < .95 and (i == 0 or any(n in k.split(" minus ") for k in e if "minus" in k))]
            L += [f" at {t}: " + "; ".join(f"{n} " + ("n/a" if missing(v["lost"][0]) else f"lost {np_(v['lost'])}, score {n2(v['score'])}") for n, v in e.items() if "score" in v and (i == 0 or "minus" in n)) + (f" (shaky: {', '.join(few)})" if few else "")]
            if i == 0: L += [f"  on {s['facts_alike']} facts both were equally sure of, lost: " + "; ".join(f"{n} {np_(v['alike'])}" for n, v in e.items() if "alike" in v and ("minus" in n or n in next((k for k in e if "minus" in k), "").split(" minus ")))]
        L += [" own facts, as published, all stuck/lost/score: " + "; ".join(f"{n} {100*v['stuck']:.1f}/{100*v['lost']:.1f}/{one(v['score'])}" + (" [{:.1f}/{:.1f}/{:.2f}]".format(100*v["published"][0], 100*v["published"][1], v["published"][2]) if v["published"] else "") for n, x in s["models"].items() for v in [x["as_published"]] if v)]
        L += [" by strength, false stuck %/lost %/score:"] + [f" {n}: " + "; ".join(f"{m}: {100*v['stuck_false'][0]:.0f}/{100*v['lost'][0]:.1f}/{v['score'][0]:.2f}" for m, v in x["strengths"].items()) for n, x in s["models"].items()]
    text = "\n".join(L); (OUT / "summary.txt").write_text(text)
    return text if len(text) <= 3950 else text[:3880] + "\n... cut; all of it is in summary.txt"

def small_file():
    z = lambda n: keep(n, None) if have(n) else None; items = []; show = lambda t: t; add = lambda n, x: items.append((n, x)); bits = lambda r: np.packbits(~r)
    texts = dict(facts=[[show(q["prompt"] + " | " + q["answer"]), q["relation"]] for q in P.QS], sentences=[[show(u["text"]), u["relation"], u["kind"]] for u in P.UPS[:N]]); add("texts_json", np.frombuffer(json.dumps(texts).encode(), "uint8"))
    r, f, r1, t, a = z("one_start0"), z("forecast_start0"), z("one_start1"), z("two"), z("after_one")
    if r:
        u, q = np.where(~r["top"]); add("lost_start0", np.stack([u, q]).astype("uint8")); add("lost_start0_new_guess", r["guess"][u, q]); add("lost_start0_place", np.minimum(r["place"][u, q], 255).astype("uint8")); add("known", r["known"]); add("lead_before", r["lead0"].astype("float16"))
        for k in ("own_top0", "own_top"): add(k + "_start0", r[k])
        add("change_start0", squeeze(r["delta"]))
    if f: add("gradient_start0", levels(f["sgn"]))
    for n in sorted(p.stem for p in P.OUT.glob("size_*_x*.npz")): x = z(n); add(n + "_lost", bits(x["top"])); add(n + "_own_top", x["own_top"]); add(n + "_known", x["known"])
    if t: add("second", t["second"].astype("uint8")); add("two_lost", bits(t["top2"])); add("two_lost_after_first", bits(t["top1"]))
    if a:
        add("after_first0_change", squeeze(a["change"][0])); add("after_first0_fresh", levels(a["fresh_a"][0] + a["fresh_b"][0]))      # one of the eight; all are in the work folder
    if r1: add("change_start1", squeeze(r1["delta"]))
    for n in ("one_start1", "one_start2", "one_16steps", "one_double", "one_gentle", "one_eighth"):
        if have(n): add(n + "_lost", bits(z(n)["top"])); add(n + "_own_top", z(n)["own_top"])
    m = z("one_1000facts")
    if m: b0 = m["more_top0"]; add("random_facts_right_before", b0); add("random_facts_lost_gained_by_sentence", np.stack([(~m["more_top"][:, b0]).sum(1), m["more_top"][:, ~b0].sum(1)]).astype("uint16"))
    if f: add("similar_states", levels(f["sim"]))
    size, left = pack(items); say(f"small result file: {size/1000:.0f} KB" + (f", left out (they are in the work folder): {', '.join(left)}" if left else ""))

if __name__ == "__main__":
    FETCH = []; note = same_data(); say(f"{NQ} facts, {N} sentences, {note['sentences_found']} of the 5 published sentences are among them ({note['how']})")
    if not args.tiny and not args.summary and "sizes" in args.parts:
        log = open(P.OUT / "download.log", "w"); FETCH = [subprocess.Popen([sys.executable, "-c", "import sys\nfrom huggingface_hub import snapshot_download\nfor n in sys.argv[1:]: snapshot_download(n, allow_patterns=['*.json', '*.safetensors', '*.txt'])"] + [n for n in SIZES if n != A], stdout=log, stderr=log)]
    parts = dict(check=part_check, start=part_start, second=part_second, sizes=part_sizes); failed, STOP = [], False
    for n in ([] if args.summary else args.parts.split(",")):
        if STOP: break
        say("---", n)
        try: parts[n]()
        except OutOfTime as e: say(f"time limit reached before {e}; the finished parts are saved"); STOP = True
        except Exception: traceback.print_exc(); failed.append(n); drop_lab()
        finally:
            try: summary(); small_file()
            except Exception: traceback.print_exc()
    text = summary(); small_file(); print("\n" + "=" * 20, "SUMMARY", "=" * 20); print(text); print("=" * 49, f"{len(text)} characters")
    if failed: print("PARTS THAT STOPPED WITH AN ERROR:", ", ".join(failed), "- run the same command again to repeat only what is missing")
    sys.stdout.flush(); [p.kill() for p in FETCH if p.poll() is None]
