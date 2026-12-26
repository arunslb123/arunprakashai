"""Between the two tests: the model's own drawings, graded every way, before any training.
usage: python audit.py draw MODEL OUT.json      draws 5 pictures for each of 120 training requests and grades them
       python audit.py mark MODEL OUT.json      a second model marks the same pictures
       python audit.py read OUT.json            how well each way agrees with the second model"""
import json, os, sys, time, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from prompts import TRAIN, ASK
from grader import Grader, CRIT, VAL, engine
N, K = 120, 5; C = list(CRIT)

def main():
    what = sys.argv[1]
    if what == 'read': return read(sys.argv[2])
    from vllm import SamplingParams; from transformers import AutoTokenizer; from rl import draw
    from svgtools import png
    model, out = sys.argv[2:4]; tok = AutoTokenizer.from_pretrained(model)
    llm = engine(model); g = Grader(llm, tok)
    if what == 'draw':
        req = [r for r in TRAIN[:N] for _ in range(K)]
        chat = lambda r: tok.apply_chat_template([{'role': 'user', 'content': ASK.format(r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        t = time.time(); R = llm.generate([chat(r) for r in req], [SamplingParams(temperature=1.0, max_tokens=1100, seed=zlib.crc32(f'audit{i}'.encode())) for i in range(len(req))], use_tqdm=False)
        n = [len(r.outputs[0].token_ids) for r in R]; print('drew', len(R), 'in', round(time.time() - t), 's,', round(sum(n) / (time.time() - t)), 'tokens/s, median', np.median(n), flush=True)
        with ProcessPoolExecutor() as ex: D = list(ex.map(draw, [r.outputs[0].text for r in R], chunksize=8))
        print('valid', np.mean([s is not None for s, _ in D]), 'finished', np.mean([r.outputs[0].finish_reason == 'stop' for r in R])); d = dict(req=req, svg=[s for s, _ in D], fail=[r.outputs[0].text[:3000] for r, (s, _) in zip(R, D) if s is None][:6])
    else: d = json.load(open(out)); D = [(s, png(s) if s else None) for s in d['svg']]; req = d['req']
    ok = [i for i, (s, _) in enumerate(D) if s]; tag = 'own' if what == 'draw' else 'other'; W = 4 if what == 'draw' else 2
    t = time.time(); S = g.singles([(req[i], D[i][1], c, w) for i in ok for c in C for w in range(W)]).reshape(len(ok), len(C), W, -1); print('singles', round(time.time() - t), 's', flush=True)
    J = [(a, b) for q in range(0, len(req), K) for a, b in permutations([i for i in range(q, q + K) if D[i][0]], 2)]; t = time.time()
    P, pick = g.pairs([(req[a], D[a][1], D[b][1], c, 0) for a, b in J for c in C], np.random.default_rng(3)); print('pairs', len(J) * 3, round(time.time() - t), 's', flush=True)
    H = g.choices([(req[a], D[a][1], D[b][1], c, 0) for a, b in J for c in C]).reshape(len(J), len(C))
    d[tag] = dict(ok=ok, S=np.round(S, 4).tolist(), J=J, P=np.round(P.reshape(len(J), len(C), 2, -1), 4).tolist(), H=np.round(H, 4).tolist()); json.dump(d, open(out, 'w')); print('AUDIT_DONE', tag)

def table(o, n):
    """score per drawing for each way of grading; nan where the drawing failed"""
    S, P, H = map(np.array, (o['S'], o['P'], o['H'])); ok = np.array(o['ok']); J = np.array(o['J']); f = lambda v: np.where(np.isin(np.arange(n), ok), np.bincount(ok, v, n), np.nan)
    rng = np.random.default_rng(4); k = (S.cumsum(-1) > rng.random(S.shape[:3])[..., None]).argmax(-1); w = VAL[k]; E = S @ VAL; X = (P @ VAL).mean(1)
    t = np.bincount(J[:, 0], X[:, 0], n) + np.bincount(J[:, 1], X[:, 1], n); c = np.bincount(J[:, 0], minlength=n) + np.bincount(J[:, 1], minlength=n); h = np.bincount(J[:, 0], H.mean(1), n) + np.bincount(J[:, 1], 1 - H.mean(1), n)
    R = {'written': f(w[:, :, 0].mean(1)), 'top': f(VAL[S[:, :, 0].argmax(-1)].mean(1)), 'odds': f(E[:, :, 0].mean(1)), 'odds, %d wordings' % S.shape[2]: f(E.mean((1, 2))), 'written, %d wordings' % S.shape[2]: f(w.mean((1, 2)))}
    m = np.isin((J[:, 1] - J[:, 0]) % K, (1, 2)); u = np.bincount(J[m, 0], X[m, 0], n) + np.bincount(J[m, 1], X[m, 1], n); v = np.bincount(J[m, 0], minlength=n) + np.bincount(J[m, 1], minlength=n); g = np.bincount(J[m, 0], H[m].mean(1), n) + np.bincount(J[m, 1], 1 - H[m].mean(1), n)
    with np.errstate(all='ignore'):
        for a, q, z in (('pair odds', t, c), ('choice odds', h, c), ('pair odds, half', u, v), ('choice odds, half', g, v)): R[a] = np.where(z > 0, q / z, np.nan)      # half: each pair once, 60 pictures per group, as many as four wordings
    return R

def read(out):
    d = json.load(open(out)); n = len(d['req']); own, oth = table(d['own'], n), table(d['other'], n); ref = {'single': [v for k, v in oth.items() if k.startswith('odds,')][0], 'pair': oth['pair odds'], 'choice': oth['choice odds']}; res = {}
    for rn, y in ref.items():
        for m, x in own.items():
            ag, gain = [], []
            for q in range(0, n, K):
                a, b = x[q:q + K], y[q:q + K]; v = ~np.isnan(a) & ~np.isnan(b)
                if v.sum() < 2: ag.append(np.nan); gain.append(np.nan); continue
                a, b = a[v], b[v]; i, j = np.triu_indices(len(a), 1); da, db = a[i] - a[j], b[i] - b[j]; ag.append(np.mean(np.where(np.abs(da) < 1e-9, .5, (da > 0) == (db > 0))))
                top = np.abs(a - a.max()) < 1e-9; gain.append((b[top].mean() - b.mean()) / 1)
            ag, gain = np.array(ag), np.array(gain); r = np.random.default_rng(0); B = r.integers(0, len(ag), (2000, len(ag))); ci = lambda z: [round(float(q), 4) for q in np.nanpercentile(np.nanmean(z[B], 1), [2.5, 97.5])]
            res[f'{rn} | {m}'] = dict(agree=round(float(np.nanmean(ag)), 4), agree_ci=ci(ag), gain=round(float(np.nanmean(gain)), 4), gain_ci=ci(gain)); res.setdefault('_', {})[f'{rn} | {m}'] = (ag, gain)
    raw = res.pop('_'); r = np.random.default_rng(0)
    for rn in ref:
        for a, b in (('odds', 'written'), ('pair odds', 'odds'), ('pair odds', 'odds, 4 wordings'), ('choice odds', 'odds, 4 wordings'), ('pair odds, half', 'odds, 4 wordings'), ('choice odds, half', 'odds, 4 wordings'), ('odds, 4 wordings', 'odds')):
            for z, nm in ((0, 'agree'), (1, 'gain')):
                e = raw[f'{rn} | {a}'][z] - raw[f'{rn} | {b}'][z]; B = r.integers(0, len(e), (2000, len(e))); res[f'{rn} | {nm}: {a} - {b}'] = [round(float(np.nanmean(e)), 4)] + [round(float(q), 4) for q in np.nanpercentile(np.nanmean(e[B], 1), [2.5, 97.5])]
    best = [np.nanmax(ref['single'][q:q + K]) - np.nanmean(ref['single'][q:q + K]) for q in range(0, n, K) if (~np.isnan(ref['single'][q:q + K])).any()]; res['best possible gain, single'] = round(float(np.mean(best)), 4)
    grp = [own['written'][q:q + K] for q in range(0, n, K)]; res['tied top, written'] = round(float(np.mean([(np.abs(x - np.nanmax(x)) < 1e-9).sum() > 1 for x in grp if (~np.isnan(x)).sum() > 1])), 4)
    json.dump(res, open(out.replace('.json', '_read.json'), 'w')); print(json.dumps(res, indent=0))

if __name__ == '__main__': main()
