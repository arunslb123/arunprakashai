"""Turns out/*.json into the numbers that plan.md names. Needs only numpy: python report.py out

Ranges are 95%, from redrawing the questions (for trails: whole pages, for texts: whole texts) 10,000 times.
"""
import base64, functools, json, lzma, os, sys
import numpy as np
from math import comb

BASE = "2 passes"; TWO = lambda ways: [w for w in ways if w.startswith("2 passes,")]; ONE = lambda ways: [w for w in ways if w.startswith("1 pass,")]
SHORT = {" passes": "", " pass": "", ", both gates fixed": ": both avg", ", all gates fixed": ": all avg", ", gate 1 fixed": ": g1 avg", ", gate 2 fixed": ": g2 avg", ", gate 1 ": ": g1 ", ", gate 2 ": ": g2 ", "avg: g2": "avg, g2", ", gate ": ": g1 "}


@functools.lru_cache(maxsize=8)
def redraw(groups, n=10000, seed=0): return np.random.default_rng(seed).multinomial(groups, np.full(groups, 1 / groups), n).astype(np.float32)


@functools.lru_cache(maxsize=4)
def flips(groups): return np.random.default_rng(1).choice(np.array([-1, 1], np.float32), (20000, groups))


def pile(x, unit):
    """Sums per page (unit), so that whole pages are redrawn. One row per page."""
    _, at = np.unique(unit, return_inverse=True); out = np.zeros((at.max() + 1, *np.shape(x)[1:])); np.add.at(out, at, x); return out


def mean_range(x, unit=None, weight=None):
    """Mean of x and its 95% range, in percent."""
    x = np.asarray(x, float); w = np.ones(len(x)) if weight is None else np.asarray(weight, float); unit = np.arange(len(x)) if unit is None else np.asarray(unit)
    top, low = pile(x * w, unit), pile(w, unit); N = redraw(len(top)); m = (N @ top) / (N @ low)
    return [round(float(100 * v), 1) for v in (top.sum() / low.sum(), *np.percentile(m, [2.5, 97.5]))]


def share_range(a, b, c, unit=None):
    """How much of the way from a to c does b go? In percent, with its range."""
    unit = np.arange(len(a)) if unit is None else np.asarray(unit); up, all_ = pile(np.asarray(b, float) - a, unit), pile(np.asarray(c, float) - a, unit); N = redraw(len(up)); d = N @ all_
    if all_.sum() <= 0: return None
    return [round(float(100 * v)) for v in (up.sum() / all_.sum(), *np.percentile((N @ up)[d > 0] / d[d > 0], [2.5, 97.5]))]


def p_value(a, b, unit=None):
    """Could the difference be luck? Exact two-sided sign test; for pages with several questions, whole pages are flipped 20,000 times."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if unit is not None and len(set(unit)) < len(d):
        s = pile(d, np.asarray(unit)); f = flips(len(s)) @ s; return ((np.abs(f) >= abs(s.sum()) - 1e-9).sum() + 1) / 20001
    up, down = int((d > 0).sum()), int((d < 0).sum()); n = up + down
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(up, down) + 1)) / 2**n) if n else 1.0


def against(a, b, unit=None):
    a, b = np.asarray(a, float), np.asarray(b, float); return dict(points=mean_range(a - b, unit), won=int((a > b).sum()), lost=int((a < b).sum()), p=float(f"{p_value(a, b, unit):.2g}"))


def choose(right, cols):
    """The setting with the most right answers. A tie goes to the one that comes first in the list."""
    return max(cols, key=lambda c: (right[:, c].sum(), -c))


def cross(right, cols, half):
    """Pick the best setting on one half, score it on the other, and the other way round. Returns its score for each question, and the two picks."""
    out, picks = np.zeros(len(right)), []
    for h in (0, 1): c = choose(right[half != h], cols); out[half == h] = right[half == h, c]; picks.append(c)
    return out, picks[::-1]


def verdict(got, base, goal, unit=None):
    """The rule in plan.md. got: the best gate; base: as built; goal: more passes."""
    gap = against(goal, got, unit); s = share_range(np.asarray(base, float), got, goal, unit)
    if s is None or against(goal, base, unit)["points"][1] <= 0: return "E, no clear gain", gap, None
    if gap["points"][1] > 0: return ("B, mostly pass" if s[0] < 50 else "C, mostly gate"), gap, s
    return ("A, gate does as well" if s[0] >= 80 else "D, can't tell"), gap, s


def short(w):
    for a, b in SHORT.items(): w = w.replace(a, b)
    return w


def load(out):
    P = {f[:-5]: json.load(open(f"{out}/{f}")) for f in sorted(os.listdir(out)) if f.endswith(".json") and f not in ("summary.json",)}
    def rows(name, keep=lambda m: True):
        if name not in P: return None
        d = P[name]; at = [i for i, m in enumerate(d["meta"]) if keep(m)]
        return dict(right=np.array([[c == d["answers"][i] for c in d["picks"][i]] for i in at], float), lp=np.array([d["lp10"][i] if "lp10" in d else [0] * len(d["ways"]) for i in at]) / 10, meta=[d["meta"][i] for i in at], picks=[d["picks"][i] for i in at], gates=np.array([d["gates"][i] for i in at]))
    def join(*xs):
        xs = [x for x in xs if x is not None and len(x["meta"])]
        return None if not xs else {k: sum((x[k] for x in xs), []) if isinstance(xs[0][k], list) else np.concatenate([x[k] for x in xs]) for k in xs[0]}
    of = lambda t, k: lambda m: m["task"] == t and m["k"] == k
    S = {"one-step": rows("one_step"), "one-step again": rows("one_step_again"), "two-step": join(rows("trails_and_two_steps", of("sums", 2)), rows("new_trails_and_two_steps", of("sums", 2)))}
    for k, n in ((1, "1 link"), (2, "2 links"), (3, "3 links")): S[n] = join(*[rows(f, of("pointers", k)) for f in ("one_link", "trails_and_two_steps", "new_trails_and_two_steps")])
    S["facts"] = rows("facts"); T = [r for n in ("texts_1", "texts_2") if n in P for r in P[n]["rows"]]
    ways = next((d["ways"] for n, d in P.items() if n != "check" and "ways" in d), None); n = next((P[f]["guesses"] for f in ("texts_1", "texts_2") if f in P), 1)
    return P, {k: v for k, v in S.items() if v is not None}, T, ways, n


def make(out, here=None):
    P, S, T, ways, guesses = load(out); here = here or os.path.dirname(os.path.abspath(__file__)); num = json.load(open(here + "/published/numbers.json"))
    col = {w: i for i, w in enumerate(ways or [])}; J = dict(sets={}, compare={}); L = []; say = L.append
    pt = lambda r, sign=False: f"{r[0]:+.1f} ({r[1]:+.1f} to {r[2]:+.1f})" if sign else f"{r[0]:.1f}% ({r[1]:.1f} to {r[2]:.1f})"
    vs = lambda d: f"{pt(d['points'], True)}, +{d['won']} -{d['lost']}, p={d['p']:.1g}"
    page = lambda s: [f"{m['task']}{m['ctx']}" if m["task"] == "pointers" else f"{m['task']}{i}" for i, m in enumerate(s["meta"])]
    if "check" in P:
        c = P["check"]; w = c["ways"]; one = w["2 passes (normal)"]; least = min(r["same"] for r in w.values()); same = 70 <= one["right"] <= 84 and least >= 0.9 * one["same_of"]; J["check"] = dict(same_setup=bool(same), **c)
        say("CHECK, one-step sums, now/published: " + "; ".join(f"{n.replace(' (normal)', '').replace(' at their average', '')} {r['right']}/{r['published']}" for n, r in w.items()) + f". Same answers: {least} to {max(r['same'] for r in w.values())} of {one['same_of']} -> " + ("SAME SETUP" if same else "NOT THE SAME: compare only inside this run"))
        if c.get("states", 0) > 0.001: say(f"WARNING: the short cut to the states isn't the published way: {c['states']:.2g} apart")
    m = P.get("means", {}); J["means"] = m
    if m:
        bad = [k for k, v in (m.get("same_prompt") or {}).items() if not v]; new = [k for k, v in (m.get("published_texts") or {}).items() if not v]
        say(f"average gates used: {', '.join(f'{100 * x:.1f}%' for x in m['used'])}" + (f". WARNING, prompts not written as published: {', '.join(bad)}" if bad else "") + (f". Not the published texts: {', '.join(new)}" if new else "") + (f". Missing: {', '.join(m['missing'])}" if m.get("missing") else ""))
    if not ways: print("\n".join(L) or "nothing to report yet"); return
    X = np.array([r["right"] for r in T], float) / guesses if T else None; NLL = np.array([r["nll"] for r in T]) if T else None
    # ---- every setting on every set, with ranges
    for n, s in S.items(): J["sets"][n] = dict(n=len(s["meta"]), pages=len(set(page(s))), gates=s["gates"].mean(0).round(3).tolist(), ways={w: dict(right=int(s["right"][:, c].sum()), share=mean_range(s["right"][:, c], page(s)), lp=round(float(s["lp"][:, c].mean()), 2), **({} if w == BASE else dict(diff=against(s["right"][:, c], s["right"][:, 0], page(s))))) for w, c in col.items()})
    if T: J["sets"]["texts"] = dict(n=len(T), kinds={k: sum(r["kind"] == k for r in T) for k in dict.fromkeys(r["kind"] for r in T)}, ways={w: dict(share=mean_range(X[:, c]), diff=mean_range(X[:, c] - X[:, 0]), nll=[round(float(v), 4) for v in (NLL[:, c].mean(), (NLL[:, c] - NLL[:, 0]).mean())], same=round(float(np.mean([r["same"][c] for r in T])) / guesses, 4)) for w, c in col.items()})
    for n in ("one-step", "one-step again"):                     # the 210 weighted as the published 120 were drawn, and the published 120 themselves
        if n not in S: continue
        m = S[n]["meta"]; w = np.array([1 / 9 / 10 if q["op"] == "Multiply by" else 1 / 27 / 10 for q in m]); pub = np.array([q["pub"] for q in m]); r = {"Add": lambda q: q["x"] + q["v"], "Subtract": lambda q: q["x"] - q["v"], "Multiply by": lambda q: q["x"] * q["v"]}
        plain = np.array([0 <= r[q["op"]](q) <= 9 for q in m]); start = np.array([str(q["x"]) for q in m]); R = S[n]["right"]
        J["sets"][n].update({"drawn as published": {k: mean_range(R[:, c], weight=w) for k, c in col.items()}, "the published 120": {k: int((R[:, c] * pub).sum()) for k, c in col.items()},
                             "result stays one digit": {k: [int(R[plain, c].sum()), int(plain.sum())] for k, c in col.items()}, "result must be cut or raised": {k: [int(R[~plain, c].sum()), int((~plain).sum())] for k, c in col.items()},
                             "gave back the starting number": {k: int(sum(p[c] == a and not R[i, c] for i, (p, a) in enumerate(zip(S[n]["picks"], start)))) for k, c in col.items()}})
    cols = [n for n in ("one-step", "one-step again", "two-step", "1 link", "2 links", "3 links", "facts") if n in S]; label = {"one-step": "sum1", "one-step again": "2nd", "two-step": "sum2", "1 link": "lnk1", "2 links": "lnk2", "3 links": "lnk3", "facts": "fact"}
    say(f"\nRIGHT, % ({', '.join(label[n] + ' ' + str(len(S[n]['meta'])) for n in cols)}{f', texts {len(T)}' if T else ''}). '2: g1 avg, g2 80%' = 2 passes, gate 1 at its average, gate 2 at 80%"); say(" " * 18 + "".join(f"{label[n]:>5s}" for n in cols) + (" texts" if T else ""))
    for w, c in col.items():
        say(f"{short(w):18s}" + "".join(f"{100 * S[n]['right'][:, c].mean():5.0f}" for n in cols) + (f"{100 * X[:, c].mean():6.1f}" if T else ""))
    # ---- run 2: gate or pass
    C = J["compare"]; two = [col[w] for w in TWO(ways)]; f2, f3, f4 = col["2 passes, both gates fixed"], col["3 passes, all gates fixed"], col["4 passes, all gates fixed"]; c3, c4 = col["3 passes"], col["4 passes"]; say("\nGATE OR PASS (points, 95% range)"); star = None
    if "one-step" in S:
        a = S["one-step"]; star = choose(a["right"], two)
        if "one-step again" in S:                                # choose on one reading, score on the other
            b = S["one-step again"]; other = choose(b["right"], two); pair = lambda c: (a["right"][:, c] + b["right"][:, c]) / 2; got = (b["right"][:, star] + a["right"][:, other]) / 2
            name = short(ways[star]) if star == other else f"{short(ways[star])} / {short(ways[other])}"
        else: pair = lambda c: a["right"][:, c]; got = pair(star); name = short(ways[star]) + " (not cross-checked)"
        say(f"sum1: best two-pass gate = {name}"); C["one-step"] = dict(best=name, share=mean_range(got), against_as_built=against(got, pair(0)))
        say(f"  it: {pt(C['one-step']['share'])}; as built {pt(mean_range(pair(0)))}; 3 passes {pt(mean_range(pair(c3)))}; 4 passes {pt(mean_range(pair(c4)))}")
        for n, c in (("3 passes", c3), ("4 passes", c4)):
            v, gap, s = verdict(got, pair(0), pair(c)); C["one-step"][n] = dict(verdict=v, gap=gap, share=s); say(f"  {n} beat it by {vs(gap)}; it has {s[0]}% ({s[1]} to {s[2]}) of the gain -> {v}" if s else f"  {n} beat it by {vs(gap)} -> {v}")
        C["one-step"]["fixed gates"] = {"4 against 2 passes": against(pair(f4), pair(f2)), "3 against 2 passes": against(pair(f3), pair(f2)), "4 passes, own against fixed": against(pair(c4), pair(f4))}
        say(f"  all gates fixed: 4 passes beat 2 by {vs(C['one-step']['fixed gates']['4 against 2 passes'])}")
        if "one-step again" in S:
            same = {w: sum(x[col[w]] == y[col[w]] for x, y in zip(a["picks"], b["picks"])) for w in (BASE, "3 passes", "4 passes")}; C["same answer in both readings"] = same; say(f"  same answer twice: {', '.join(f'{w} {v}' for w, v in same.items())} of {len(a['picks'])}")
    links = {k: (sum((S[n][k] for n in ("2 links", "3 links")), []) if isinstance(S["2 links"][k], list) else np.concatenate([S[n][k] for n in ("2 links", "3 links")])) for k in S["2 links"]} if "2 links" in S and "3 links" in S else None
    for n, s in (("2+3 links", links), ("two-step", S.get("two-step")), ("facts", S.get("facts"))):
        if s is None: continue
        u = page(s); ids = {x: i for i, x in enumerate(dict.fromkeys(u))}; half = np.random.default_rng(3).permutation(len(ids))[[ids[x] for x in u]] % 2; R = s["right"]; got, picks = cross(R, two, half); C[n] = dict(best=[ways[c] for c in picks], share=mean_range(got, u), against_as_built=against(got, R[:, 0], u))
        say(f"{n} ({len(R)}): best gate {' / '.join(dict.fromkeys(short(ways[c]) for c in picks))}, against as built {vs(C[n]['against_as_built'])}")
        for q, c in (("3 passes", c3), ("4 passes", c4)): C[n][q] = dict(against_as_built=against(R[:, c], R[:, 0], u)); C[n][q]["verdict"], C[n][q]["gap"], C[n][q]["share"] = verdict(got, R[:, 0], R[:, c], u)
        if n != "facts":
            C[n]["fixed gates"] = {"4 against 2 passes": against(R[:, f4], R[:, f2], u), "3 against 2 passes": against(R[:, f3], R[:, f2], u)}
            for q in ("3 passes", "4 passes"): d = C[n][q]; say(f"  {q} beat it by {vs(d['gap'])}" + (f"; it has {d['share'][0]}% of the gain" if d["share"] else "") + f" -> {d['verdict']}")
            if n != "two-step": say(f"  all gates fixed: 4 passes beat 2 by {vs(C[n]['fixed gates']['4 against 2 passes'])}")
        else: say(f"  4 passes against as built {vs(C[n]['4 passes']['against_as_built'])}")
        if star is not None: C[n]["the gate that was best on one-step sums"] = dict(name=ways[star], against_as_built=against(R[:, star], R[:, 0], u))
    if T and star is not None: C["texts"] = {ways[star]: mean_range(X[:, star] - X[:, 0])}; say(f"texts: {short(ways[star])} against as built {pt(C['texts'][ways[star]], True)}")
    # ---- run 3: one pass with a better gate
    one = [col[w] for w in ONE(ways)]; c1 = col["1 pass"]
    if T:
        half = np.arange(len(T)) // 5 % 2 if len(T) >= 10 else np.arange(len(T)) % 2; got, picks = cross(X, one, half); g = choose(X, one); v = share_range(X[:, c1], got, X[:, 0]); C["one pass"] = dict(best=[ways[c] for c in picks], share=mean_range(got), regained=v, below_two=mean_range(X[:, 0] - got))
        say(f"\nONE PASS (texts {len(T)}): best gate {' / '.join(dict.fromkeys(ways[c][13:] for c in picks))}: {pt(C['one pass']['share'])}; as built {pt(mean_range(X[:, c1]))}; two passes {pt(mean_range(X[:, 0]))}")
        if v: say(f"  it regains {v[0]}% ({v[1]} to {v[2]}) of the loss: {'half or more' if v[0] >= 50 else 'less than half'}. Questions at {ways[g][13:]} [as built, two passes]:")
        for n in ("facts", "1 link", "2 links", "3 links", "one-step"):              # the gate that is best on all the texts, for the questions
            if n in S: R = S[n]["right"]; u = page(S[n]); C["one pass"][n] = dict(gate=ways[g], share=mean_range(R[:, g], u), regained=share_range(R[:, c1], R[:, g], R[:, 0], u)); say(f"  {n} {pt(C['one pass'][n]['share'])} [{100 * R[:, c1].mean():.0f}%, {100 * R[:, 0].mean():.0f}%]")
    if "one-step" in S:
        R = (S["one-step"]["right"] + S["one-step again"]["right"]) / 2 if "one-step again" in S else S["one-step"]["right"]; top = max([c1, *one], key=lambda c: R[:, c].mean()); C["one pass, one-step sums"] = dict(best=ways[top], share=mean_range(R[:, top]))
        say(f"  one-step sums at the best of all one-pass gates ({short(ways[top])}): {pt(C['one pass, one-step sums']['share'])} -> {'below 20% at every gate' if R[:, top].mean() < 0.2 else '20% or more'}")
    text = "\n".join(L); print("\n=== SUMMARY ===\n" + text + "\n=== END ===")
    # ---- against the published totals, part by part (only in the long file)
    M = ["", "The published questions again, now/published:"]; pubname = {"2 passes": "2 passes (normal)", "1 pass": "1 pass", "1 pass, gate 100%": "1 pass, gate fully open", "3 passes": "3 passes", "4 passes": "4 passes", "2 passes, both gates fixed": "both gates fixed at their average"}
    if J["means"]: M.append("average gates, now/published: " + ", ".join(f"{a:.4f}/{b}" for a, b in zip(J["means"]["measured"], num["gates"] + num["later_gates"])))
    for n, name in (("two-step", "two-step sums"), ("1 link", "one link"), ("2 links", "two links"), ("3 links", "three links"), ("facts", "facts")):
        if n in S: m = S[n]["meta"]; old = np.array([(q.get("ctx") or 0) < 1000 for q in m]) if "links" in n or "link" in n else np.arange(len(m)) < (120 if n == "two-step" else 10**9); J["sets"][n]["published questions"] = {w: [int(S[n]["right"][old, col[w]].sum()), num["right"][name][p]] for w, p in pubname.items()}; M.append(f"{n} ({int(old.sum())}): " + ", ".join(f"{w} {a}/{b}" for w, (a, b) in J["sets"][n]["published questions"].items()))
    if "one-step" in S: M.append("one-step, the published 120: " + ", ".join(f"{w} {J['sets']['one-step']['the published 120'][w]}/{num['right']['one-step sums'][p]}" for w, p in pubname.items()))
    if T: q = num["texts100"]["right"]; M.append(f"texts: loss {NLL[:, 0].mean():.4f}/{num['texts100']['loss']}, " + ", ".join(f"{w} {X[:, col[w]].mean():.4f}/{q[p]}" for w, p in {"2 passes": "2 passes (normal)", "1 pass": "1 pass", "3 passes": "3 passes", "4 passes": "4 passes", "2 passes, gate 2 80%": "gate 2 = 0.8", "2 passes, gate 1 20%": "gate 1 = 0.2"}.items()))
    M.append("\nEvery setting with its range")
    for n, s in J["sets"].items():
        M.append(f"\n{n} ({s['n']})"); M += [f"  {w:36s} {pt(d['share'])}" + (f"   {vs(d['diff'])}" if isinstance(d.get("diff"), dict) else f"   {pt(d['diff'], True)}" if "diff" in d else "") for w, d in s["ways"].items()]
        for k in ("drawn as published", "result stays one digit", "result must be cut or raised", "gave back the starting number"):
            if k in s: M.append(f"  {k}: " + "; ".join(f"{w} {v}" for w, v in s[k].items()))
    open(out + "/summary.txt", "w").write(text + "\n" + "\n".join(M) + "\n"); json.dump(J, open(out + "/summary.json", "w"), separators=(",", ":"))
    pack(out); return J


def pack(out, quiet=False):
    """The results in two text files that can be copied out of a browser: xz, then base64 with - and _ and no = signs. pack.txt has all that the
    summary needs, for each question; pack_lp.txt has the log-probabilities."""
    P = {f: json.load(open(f"{out}/{f}")) for f in sorted(os.listdir(out)) if f.endswith(".json") and f != "summary.json"}; lp = {f: d.pop("lp10") for f, d in P.items() if "lp10" in d}
    for name, obj in (("pack.txt", P), ("pack_lp.txt", lp)):
        b = base64.urlsafe_b64encode(lzma.compress(json.dumps(obj, separators=(",", ":")).encode(), preset=9)).decode().rstrip("="); open(f"{out}/{name}", "w").write(b); quiet or print(f"{out}/{name}: {len(b) / 1000:.0f} KB")


def unpack(path, to):
    """python report.py --unpack pack.txt folder, then python report.py folder gives the summary again."""
    b = "".join(open(path).read().split()); P = json.loads(lzma.decompress(base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)))); os.makedirs(to, exist_ok=True)
    for f, v in P.items(): json.dump(v, open(os.path.join(to, os.path.basename(f)), "w"), separators=(",", ":"))
    print("files:", list(P))


if __name__ == "__main__":
    unpack(*sys.argv[2:4]) if sys.argv[1] == "--unpack" else make(sys.argv[1])
