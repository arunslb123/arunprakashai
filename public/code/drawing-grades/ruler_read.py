"""Numbers from the ruler test.   usage: python ruler_read.py TAG [ITEMS.json] [DIR]"""
import json, os, sys, numpy as np
from itertools import product
LET = 20; VAL = 1 - np.arange(LET) / (LET - 1)

def beats(p, q):
    """p, q: [n, m, 20] odds for m independent letters each. Chance that p's mean written grade is higher / equal, letters drawn from the odds."""
    def total(x):
        d = x[:, 0]
        for j in range(1, x.shape[1]): d = np.stack([np.convolve(a, b) for a, b in zip(d, x[:, j])])
        return d                                                                       # index = sum of letter numbers, 0 is best
    a, b = total(p), total(q); cb = np.cumsum(b[:, ::-1], 1)[:, ::-1]                    # cb[k] = P(b index >= k)
    tie = (a * b).sum(1); win = (a[:, :-1] * cb[:, 1:]).sum(1); return win, tie
half = lambda a, b, e=1e-9: (a > b + e) + .5 * (np.abs(a - b) <= e)

def scores(z):
    S, H, Q = z['S'], z['H'], z['Q']; good, bad = Q[:, 0], Q[:, 1]; R = {}; T = {}
    E = S @ VAL; top = VAL[S.argmax(-1)]
    w, t = beats(S[good, :, 0], S[bad, :, 0]); R['written'] = w + t / 2; T['written'] = t
    for n in (2, 4):
        if S.shape[2] >= n: f = lambda m: S[m, :, :n].reshape(len(m), -1, LET); w, t = beats(f(good), f(bad)); R[f'written, {n} wordings'] = w + t / 2
    a, b = top[good, :, 0].mean(1), top[bad, :, 0].mean(1); R['top'] = half(a, b); T['top'] = np.abs(a - b) < 1e-9
    a, b = E[good, :, 0].mean(1), E[bad, :, 0].mean(1); R['odds'] = half(a, b); T['odds'] = np.abs(a - b) < 1e-9
    a, b = E[good, :, :2].mean((1, 2)), E[bad, :, :2].mean((1, 2)); R['odds, 2 wordings'] = half(a, b)
    if S.shape[2] > 2: a, b = E[good].mean((1, 2)), E[bad].mean((1, 2)); R['odds, 4 wordings'] = half(a, b)
    for w in range(S.shape[2]):                                                          # each wording alone
        R[f'odds, wording {w + 1}'] = half(E[good, :, w].mean(1), E[bad, :, w].mean(1)); x, t = beats(S[good, :, w], S[bad, :, w]); R[f'written, wording {w + 1}'] = x + t / 2
    if 'H4' in z:                                                                       # [wording, pair, order, question], from WORDS_TOO=1
        c = (z['H4'][:, :, 0] + 1 - z['H4'][:, :, 1]).mean(-1) / 2
        for w in range(len(c)): R[f'choice, wording {w + 1}'] = half(c[w], .5 + 0 * c[w])
        R['choice, 4 wordings'] = half(c.mean(0), .5 + 0 * c[0])
    for c, n in enumerate(('match', 'craft', 'look')): R['odds, only ' + n] = half(E[good, c, 0], E[bad, c, 0])
    if 'P' in z:
        P, pick = z['P'], z['pick']; X = P @ VAL; a = (X[:, 0, :, 0] + X[:, 1, :, 1]).mean(1); b = (X[:, 0, :, 1] + X[:, 1, :, 0]).mean(1); R['pair odds'] = half(a, b)
        a1, b1 = X[:, 0, :, 0].mean(1), X[:, 0, :, 1].mean(1); a2, b2 = X[:, 1, :, 1].mean(1), X[:, 1, :, 0].mean(1); R['pair odds, one order'] = (half(a1, b1) + half(a2, b2)) / 2
        # written pair grades: first letter as drawn, second drawn from its odds given the first
        rng = np.random.default_rng(1); k2 = (P[..., 1, :].cumsum(-1) > rng.random(P.shape[:3])[..., None]).argmax(-1)
        v1, v2 = VAL[pick], VAL[k2]; a = (v1[:, 0] + v2[:, 1]).mean(1); b = (v2[:, 0] + v1[:, 1]).mean(1); R['pair written'] = half(a, b); T['pair written'] = np.abs(a - b) < 1e-9
    c = (H[:, 0] + 1 - H[:, 1]).mean(1) / 2; R['choice odds'] = half(c, .5 + 0 * c); 
    p = np.concatenate([H[:, 0], 1 - H[:, 1]], 1).astype(float); d = np.ones((len(p), 1))      # six written answers, drawn from the odds: how many name the good drawing
    for j in range(p.shape[1]): d = np.stack([np.convolve(a, [1 - x, x]) for a, x in zip(d, p[:, j])])
    h = p.shape[1] // 2; R['choice written'] = d[:, h + 1:].sum(1) + d[:, h] / 2; T['choice written'] = d[:, h]
    R['first picture favoured'] = H.mean((1, 2))
    return R, T, E, S

def main():
    tag = sys.argv[1]; D = json.load(open(sys.argv[2] if len(sys.argv) > 2 else '/content/items.json')); dr = sys.argv[3] if len(sys.argv) > 3 else '/content'
    z = dict(np.load(f'{dr}/ruler_{tag}.npz')); more = f'{dr}/ruler_{tag}_words.npz'; z.update(np.load(more) if os.path.exists(more) else {}); R, T, E, S = scores(z); I, Q = z['I'], z['Q']
    item = I[Q[:, 1], 0]; k = I[Q[:, 1], 1]; band = np.array([-1 if b == -2 else D[i]['bad'][b]['band'] for i, b in zip(item, k)]); kind = np.array(['nudge' if b == -2 else D[i]['bad'][b]['kind'] for i, b in zip(item, k)])
    rng = np.random.default_rng(0); B = [rng.integers(0, len(D), len(D)) for _ in range(1000)]; rows = {i: np.where(item == i)[0] for i in range(len(D))}
    main_ = band >= 1; out = dict(n={int(b): int((band == b).sum()) for b in range(-1, 6)}, ways={}, kind_n={q: [int(((kind == q) & (band == b)).sum()) for b in range(1, 6)] for q in sorted(set(kind) - {'nudge'})})
    avg = lambda v, m: float(np.mean([v[m & (band == b)].mean() for b in range(1, 6)]))
    cnt = np.array([np.bincount(b, minlength=len(D)) for b in B])[:, item]
    def boot(v): return np.array([np.mean([np.average(v[band == b], weights=np.maximum(c[band == b], 1e-12)) for b in range(1, 6)]) for c in cnt])
    BO = {n: boot(v) for n, v in R.items()}
    for n, v in R.items():
        out['ways'][n] = dict(all=round(avg(v, main_), 4), lo=round(float(np.percentile(BO[n], 2.5)), 4), hi=round(float(np.percentile(BO[n], 97.5)), 4), bands=[round(float(v[band == b].mean()), 4) for b in range(-1, 6)],
            kinds={q: [round(float(v[(kind == q) & (band == b)].mean()), 4) if ((kind == q) & (band == b)).any() else None for b in range(1, 6)] for q in sorted(set(kind) - {'nudge'})}, **({'tie': [round(float(T[n][band == b].mean()), 4) for b in range(-1, 6)]} if n in T else {}))
    for a, b in (('odds', 'written'), ('odds', 'top'), ('odds, 2 wordings', 'odds'), ('pair odds', 'odds, 2 wordings'), ('choice odds', 'odds, 2 wordings'), ('choice odds', 'pair odds'), ('odds, 4 wordings', 'odds'), ('choice odds', 'odds, 4 wordings'), *((f'choice, wording {w}', f'odds, wording {w}') for w in (1, 2, 3, 4)), *(('choice odds', f'odds, wording {w}') for w in (2, 3, 4)),  ('pair odds', 'pair written'), ('pair written', 'written, 2 wordings'), ('choice written', 'written, 2 wordings')):
        if a not in BO or b not in BO: continue
        d = BO[a] - BO[b]; out.setdefault('gaps', {})[f'{a} - {b}'] = [round(out['ways'][a]['all'] - out['ways'][b]['all'], 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
    # how many written grades match one reading of the odds: average n letters drawn from the same odds
    g, b_ = Q[:, 0], Q[:, 1]; cum = S[:, :, 0].cumsum(-1); curve = {}
    for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64):
        acc = []
        for rep in range(6):
            r = np.random.default_rng([n, rep]); m = np.stack([VAL[np.minimum((cum[..., None, :] > r.random(cum.shape[:2] + (n,))[..., None]).argmax(-1), 19)]]).mean((0, 2, 3)); acc.append(avg(half(m[g], m[b_]), main_))
        curve[n] = round(float(np.mean(acc)), 4)
    d = np.abs(E[g].mean(1) - E[b_].mean(1))[main_]; out['gap'] = dict(median=[round(float(x), 5) for x in np.median(d, 0)], under_002=[round(float(x), 4) for x in (d < .002).mean(0)], four=round(float(np.median(np.abs(E[g].mean((1, 2)) - E[b_].mean((1, 2)))[main_])), 5))
    c = (z['H'][:, 0] + 1 - z['H'][:, 1]).mean(1) / 2; out['choice_chance'] = dict(mean=round(float(c[main_].mean()), 4), quantiles=[round(float(x), 4) for x in np.quantile(c[main_], [.1, .25, .5, .75, .9])])
    out['written_n'] = curve; mx = S[:, :, 0].max(-1); out['top_odds'] = [round(float(x), 3) for x in np.percentile(mx, [10, 50, 90])]; out['top_over_.9'] = round(float((mx > .9).mean()), 4)
    out['mean_grade'] = dict(good=round(float(E[I[:, 1] == -1, :, 0].mean()), 4), **{f'band{b}': round(float(E[Q[band == b, 1], :, 0].mean()), 4) for b in range(0, 6)}); out['spread_of_one_letter'] = round(float(np.sqrt(np.maximum((S[:, :, 0] @ VAL ** 2) - E[:, :, 0] ** 2, 0)).mean()), 4)
    json.dump(out, open(f'{dr}/ruler_{tag}.json', 'w')); print(json.dumps(out))

if __name__ == '__main__': main()
