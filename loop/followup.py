"""Follow-up to run.py: how small may the first gate be, and do four passes still win when both sides get the better gate?

python followup.py             after run.py, on the same machine. Results go to out_followup/, finished parts are skipped after a restart
python followup.py --tiny      the same code on a tiny random model (the numbers mean nothing)
python followup.py --summary   only print the summary

Everything is run.py's: model, forward pass, prompts, batches, scoring. Only the list of settings and the new questions are different.
plan-followup.md was written before this ran.
"""
import json, os, random, sys
import run, report
import numpy as np

run.OUT = run.HERE + ("/out_followup_tiny" if run.TINY else "/out_followup"); os.makedirs(run.OUT, exist_ok=True)
SMALL = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)                        # shares of the first pass, with the model's own second gate
g1 = lambda g: f"2 passes, gate 1 {g:.0%}"
run.WAYS = ["2 passes", "1 pass", "1 pass, gate 100%", "3 passes", "4 passes", "2 passes, both gates fixed", "2 passes, gate 1 fixed", *map(g1, SMALL), "2 passes, own gate 1 halved",
            "2 passes, gate 1 5%, gate 2 fixed", "2 passes, gate 1 5%, gate 2 80%", "3 passes, gate 1 5%", "4 passes, gate 1 5%", "4 passes, all gates fixed", "4 passes, all gates fixed, gate 1 5%"]


def all_ways(R, s, m, info=None):
    """The state after the loop for every setting, in the order of WAYS."""
    own, five, fix, fix5 = [] if info is None else info, [], [], []; after = lambda i, p: i[p - 1]["after"]
    R.loop(s, passes=4, info=own); R.loop(s, passes=4, beta1=0.05, info=five)
    try:
        R.shares = m; R.loop(s, passes=4, info=fix)
        R.shares = [0.05, *m[1:]]; R.loop(s, passes=4, info=fix5)
    finally: R.shares = None
    st = [after(own, 2), after(own, 1), R.loop(s, passes=1, beta1=1.0), after(own, 3), after(own, 4), after(fix, 2), R.loop(s, beta1=m[0])]
    st += [after(five, 2) if g == 0.05 else R.loop(s, beta1=g) for g in SMALL] + [R.loop(s, beta1=0.5 * R.gate(0, s["h"]))]
    return st + [after(fix5, 2), R.loop(s, beta1=0.05, beta2=0.8), after(five, 3), after(five, 4), after(fix, 4), after(fix5, 4)]


run.all_ways = all_ways; first_questions, exists = run.questions, run.have
run.have = lambda name: name in ("trails_and_two_steps.json", "texts_2.json", "one_link.json") or exists(name)       # the parts that this run leaves out


def questions():
    """The same 210 sums and 500 facts, but trails and two-step sums that no earlier run has seen."""
    import make_data as M
    D, old, S = first_questions(); seen = {q["prompt"] for q in old + S["new_trails_and_two_steps"]}
    trails = [dict(q, ctx=2000 + q["ctx"]) for q in M.pointers(120, seed=21) if q["k"] in (2, 3)]; two = {}
    for q in M.sums(300, depth=2, seed=22):
        if q["k"] == 2 and q["prompt"] not in seen: two.setdefault(q["prompt"], q)
    new = trails + list(two.values())[:120]; assert len(new) == 360 and not seen & {q["prompt"] for q in new}
    S["new_trails_and_two_steps"] = new; return D, old, S


run.questions = questions


def summary():
    P, S, T, ways, guesses = report.load(run.OUT)
    if not ways: print("nothing to report yet"); return
    col = {w: i for i, w in enumerate(ways)}; L = []; say = L.append; J = {}
    pt = lambda r, sign=False: f"{r[0]:+.1f} ({r[1]:+.1f} to {r[2]:+.1f})" if sign else f"{r[0]:.1f}% ({r[1]:.1f} to {r[2]:.1f})"
    vs = lambda d: f"{pt(d['points'], True)}, +{d['won']} -{d['lost']}, p={d['p']:.1g}"
    page = lambda s: [f"{m['task']}{m['ctx']}" if m["task"] == "pointers" else f"{m['task']}{i}" for i, m in enumerate(s["meta"])]
    if "check" in P: say("CHECK, published one-step sums, now/published: " + "; ".join(f"{n} {r['right']}/{r['published']}, same answers {r['same']}/{r['same_of']}" for n, r in P["check"]["ways"].items()))
    A = {}                                                       # name -> (right: questions x settings, unit)
    if "one-step" in S and "one-step again" in S: A["one-step sums"] = ((S["one-step"]["right"] + S["one-step again"]["right"]) / 2, None)
    if "2 links" in S: A["new trails, 2 and 3 links"] = (np.concatenate([S["2 links"]["right"], S["3 links"]["right"]]), page(S["2 links"]) + page(S["3 links"])); A["new trails, 2 links"] = (S["2 links"]["right"], None); A["new trails, 3 links"] = (S["3 links"]["right"], None)
    if "two-step" in S: A["new two-step sums"] = (S["two-step"]["right"], None)
    if "facts" in S: A["facts"] = (S["facts"]["right"], None)
    if T: A["texts"] = (np.array([r["right"] for r in T], float) / guesses, None)
    say("\nRIGHT, %, with 95% range")
    for n, (R, u) in A.items():
        say(f"{n} ({len(R)})"); J[n] = {}
        for w, c in col.items(): r = report.mean_range(R[:, c], u); d = report.mean_range(R[:, c] - R[:, 0], u); J[n][w] = dict(share=r, diff=d); say(f"  {w:36s} {pt(r)}" + ("" if c == 0 else f"   against as built {pt(d, True)}"))
    if "one-step sums" in A:
        a, b = S["one-step"]["right"], S["one-step again"]["right"]; cand = [col[g1(g)] for g in SMALL] + [col["2 passes, gate 1 fixed"]]; i, j = report.choose(a, cand), report.choose(b, cand); got = (b[:, i] + a[:, j]) / 2; R = A["one-step sums"][0]
        say(f"\nF1 best first gate on one reading, scored on the other: {ways[i]} / {ways[j]}: {pt(report.mean_range(got))}; against 5%: {vs(report.against(got, R[:, col[g1(0.05)]]))}")
    pairs = [("F2 two passes, gate 1 5% - as built", g1(0.05), "2 passes"), ("F3 four passes as built - two passes, gate 1 5%", "4 passes", g1(0.05)), ("F3 both with gate 1 5%: four passes - two", "4 passes, gate 1 5%", g1(0.05)), ("F3 both with gate 1 5%: three passes - two", "3 passes, gate 1 5%", g1(0.05)),
             ("F3 all gates fixed, gate 1 5%: four passes - two", "4 passes, all gates fixed, gate 1 5%", "2 passes, gate 1 5%, gate 2 fixed"), ("four passes: gate 1 5% - as built", "4 passes, gate 1 5%", "4 passes"), ("F4 own gate 1 halved - gate 1 5% for all", "2 passes, own gate 1 halved", g1(0.05))]
    for n, (R, u) in A.items():
        if n == "texts": continue
        say(f"\n{n}"); J[n]["compare"] = {}
        for t, x, y in pairs: d = report.against(R[:, col[x]], R[:, col[y]], u); J[n]["compare"][t] = d; say(f"  {t}: {vs(d)}")
    text = "\n".join(L); print("\n=== FOLLOW-UP ===\n" + text + "\n=== END ==="); open(run.OUT + "/summary.txt", "w").write(text + "\n"); json.dump(J, open(run.OUT + "/summary.json", "w"), separators=(",", ":")); report.pack(run.OUT)


if __name__ == "__main__":
    try:
        if not run.A.summary: run.main()
    finally: summary()
