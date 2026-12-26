#!/usr/bin/env python3
"""How long does Surprise hold a code in Wikipedia, and why was the published place so bad? See plan_far.md.

    python far.py          about 10 minutes on an A100 (needs work/wiki.npy, which run.py makes)
    python far.py --tiny   the whole path on a small random model
Results: out/far.json, out/far.txt
"""
import json, random, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import run as R
from run import CFG, T, ask, code, fact, hay, plant, show

TINY = "--tiny" in sys.argv; R.TINY = TINY; HERE = Path(__file__).resolve().parent
R.OUT = HERE / ("out_tiny" if TINY else "out"); R.OUT.mkdir(exist_ok=True)
if TINY: CFG.update(R.TINY_CFG)
OFFS, NEAR = CFG["offs"], [512, 1024, 2048]; FAR = NEAR if TINY else NEAR + [4096, 8192, 16384, 32768]

published = R.Engine.keep
def keep(s, c, kn, vn, stat, nll):
    """The published rule for what stays, with one change in how Surprise averages. c.mode: as, seam (no edges), cut (blind to what comes after token c.cut)."""
    mode = getattr(c, "mode", "as")
    if c.m == "novel":                                 # one row per text: the surprise of every token, for the profile
        full = torch.cat([nll[:, :1], nll], 1); T_ = full.shape[1]; start = c.seen - T_
        if getattr(c, "log", None) is not None: c.log[:, start:start + T_] = full
    if mode == "as": return published(s, c, kn, vn, stat, nll)
    n, S, z = c.n, c.S, CFG["sinks"]; N = n + T_; pool = lambda x: F.avg_pool1d(x[:, None], 13, 1, 6, count_include_pad=False)[:, 0]
    K, V = torch.cat([c.K[..., :n, :], kn], 3), torch.cat([c.V[..., :n, :], vn], 3); sc = F.pad(c.sc[..., :n], (0, T_))
    P = torch.cat([c.pos[..., :n], torch.arange(start, c.seen, dtype=torch.int32, device=R.DEV).expand(*c.pos.shape[:3], T_)], 3)
    if mode == "seam":
        tail = getattr(c, "tail", None)
        if tail is None: u = pool(full)
        else:
            w = pool(torch.cat([tail, full], 1)); u = w[:, 12:]
            assert bool((P[..., n-6:n] == torch.arange(start - 6, start, device=R.DEV)).all()), "the last six tokens of the step before must still be there"
            sc[..., n-6:n] = w[:, 6:12][None, :, None]         # the last six of the step before, now with both sides in view
        c.tail = full[:, -12:]
    else:
        u = pool(full); e = c.cut - start                      # e: tokens of this step up to the end of the code
        for i in range(max(0, e - 6), min(e, T_)): u[:, i] = full[:, max(0, i - 6):e].mean(1)
    sc[..., n:] = u[None, :, None]
    if N <= S: idx = torch.arange(N, device=R.DEV).expand(*sc.shape[:3], N)
    else: p = sc.clone(); p[..., :z] = torch.inf; p[..., N - c.R:] = torch.inf; idx = p.topk(S, -1).indices.sort(-1).values
    g = idx[..., None].expand(-1, -1, -1, -1, s.d); c.n = idx.shape[-1]
    c.K[..., :c.n, :] = K.gather(3, g); c.V[..., :c.n, :] = V.gather(3, g); c.sc[..., :c.n] = sc.gather(3, idx); c.pos[..., :c.n] = P.gather(3, idx)
R.Engine.keep = keep

def go(mode, ds):
    """run.part_3 for Surprise, with other distances."""
    B, LF, KA = CFG["bs3"], R.LF, R.KA; hits = {d: np.zeros((len(OFFS), CFG["rows3"]), int) for d in ds}; stay = np.zeros((len(OFFS), LF)); prof = np.zeros((len(OFFS), LF + 16)); t0 = time.time(); R.FIN.clear()
    for i, o in enumerate(OFFS):
        for s in range(0, CFG["rows3"], B):
            g = random.Random(100 + s); X = hay("wiki", B, 512 + max(ds) + 512, 100 + s); fs = [(g.choice(R.NAMES), code(g)) for _ in range(B)]; end = 512 + o
            for b, f in enumerate(fs): plant(X, b, end - LF, fact(*f))
            X = X.to(R.DEV); Q = T([R.enc(ask(*f)) for f in fs]); c = R.Cache(R.E, B, "novel", cap=X.shape[1] + 300); at = 0
            c.mode, c.cut, c.log = mode, end, torch.zeros(B, X.shape[1], device=R.DEV)
            for d in ds:
                P = end + d; k = P // 256 * 256
                if k > at: R.E.read(X[:, at:k], c); at = k
                hits[d][i, s:s+B] = [int(v == KA) for v in R.E.lead(c, torch.cat([X[:, at:P], Q], 1), KA)]
                if d == 512:
                    stay[i] += R.held(c, [list(range(end - LF, end))] * B).sum(0) / CFG["rows3"]
                    prof[i] += c.log[:, end - LF - 8:end + 8].sum(0).cpu().numpy() / CFG["rows3"]
        if i % 4 == 0: R.say(f"{mode}: place {o}, {[int(hits[d][i].sum()) for d in ds]} of {CFG['rows3']} ({time.time() - t0:.0f} s)")
    return dict(ds=ds, offs=OFFS, by_place={str(d): h.sum(1).tolist() for d, h in hits.items()}, by_text={str(d): h[1:].sum(0).tolist() for d, h in hits.items()},
                stay=stay.round(3).tolist(), surprise=prof.round(3).tolist(), finite=all(R.FIN), secs=round(time.time() - t0, 1))

def main():
    torch.manual_seed(0); R.load_text(HERE / "work"); R.use(R.SMALL); f = R.OUT / "far.json"; r = json.loads(f.read_text()) if f.exists() else {}
    for mode, ds in (("as", FAR), ("seam", NEAR), ("cut", NEAR)):
        if mode not in r: r[mode] = go(mode, ds); f.write_text(json.dumps(r, separators=(",", ":")))
    r["words"] = [R.BACK.get(i, "?") for i in enc_fact()] if TINY else words(); f.write_text(json.dumps(r, separators=(",", ":")))
    lines, n = [], len(OFFS) - 1; old = R.load("r3_novel")
    if old:
        gap = max(abs(int(R.bits3(old, d)[i].sum()) - r["as"]["by_place"][str(d)][i]) for d in (512, 1024) if str(d) in old["hits"] for i in range(len(OFFS)))
        lines.append(f"CHECK against run 3 after 512 and 1,024: largest gap {gap} of {CFG['rows3']} at one place. " + ("Same." if gap <= 2 else "NOT THE SAME."))
    for mode, what in (("as", "As published"), ("seam", "Without edges"), ("cut", "Cut after the code")):
        q = r[mode]; lines.append(f"{what}: " + ", ".join(f"{d:,}: {show([(k, n) for k in q['by_text'][str(d)]])}" for d in q["ds"]))
        lines.append("  at the published place, of " + str(CFG["rows3"]) + ": " + " ".join(str(q["by_place"][str(d)][0]) for d in q["ds"]) + "; by place after 512: " + " ".join(map(str, q["by_place"]["512"])))
    mid = [i for i, o in enumerate(OFFS) if o >= 24 and o <= 248 - 8]; r0 = r["as"]; w = r["words"]
    lines.append("Average surprise, places well inside a step: 8 before " + " ".join(f"{np.mean([r0['surprise'][i][j] for i in mid]):.1f}" for j in range(8)) + " | " + " ".join(f"{w[j]}={np.mean([r0['surprise'][i][8 + j] for i in mid]):.1f}" for j in range(len(w))) + " | after " + " ".join(f"{np.mean([r0['surprise'][i][8 + len(w) + j] for i in mid]):.1f}" for j in range(8)))
    lines.append("Still in the cache after 512, same places: " + " ".join(f"{w[j]}={np.mean([r0['stay'][i][j] for i in mid]):.0%}" for j in range(len(w))))
    lines.append("Still in the cache after 512, published place: " + " ".join(f"{w[j]}={r0['stay'][0][j]:.0%}" for j in range(len(w))))
    if not all(r[m]["finite"] for m in ("as", "seam", "cut")): lines.append("INVALID NUMBERS")
    (R.OUT / "far.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines)); print("FAR DONE")
def enc_fact(): return R.enc(fact(R.NAMES[0], "123456"))
def words():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(R.SMALL); return ["[" + tok.decode([i]) + "]" for i in enc_fact()]
if __name__ == "__main__": main()
