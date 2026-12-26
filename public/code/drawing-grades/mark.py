"""Part 3: a bigger model of another family marks the held-out drawings, and a picture-text model says which request each one shows.
usage: python mark.py gemma MODEL OUTDIR      which of two drawings of the same request is better: two ways of training against each other, and each one against the untrained model
       python mark.py clip MODEL OUTDIR       which of the 48 requests does the drawing look like?
       python mark.py read OUTDIR [SEEDS]     tables, with ranges from paired seeds and from requests; SEEDS are left out"""
import glob, json, os, sys, time
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from prompts import HELD
from grader import Grader, CRIT, VAL, engine
from svgtools import png
C = list(CRIT)

def pic(s): return png(s, 448) if s else None
def load(out):
    R = [json.loads(l) for l in open(f'{out}/eval.jsonl')]; seen = {}
    for r in R: seen[(r['run'], r['i'])] = r                                       # a repeated run overwrites the earlier one
    return list(seen.values())

PLAN = [('odds', 'written'), ('odds4', 'odds'), ('choice', 'odds4'), ('choice', 'pairs')]   # the comparisons planned before the runs
def part(run): a, s, k = (run.split(':') + ['0'])[:3]; return a, int(s), int(k)
def gemma(model, out):
    from transformers import AutoTokenizer
    R = load(out); tok = AutoTokenizer.from_pretrained(model)
    llm = engine(model, gpu_memory_utilization=.9, max_num_seqs=128); g = Grader(llm, tok)
    with ProcessPoolExecutor() as ex: I = list(ex.map(pic, [r['svg'] for r in R], chunksize=32))
    at = {(*part(r['run']), r['i']): k for k, r in enumerate(R)}; end = max(k for _, _, k, _ in at); arms = sorted({a for a, *_ in at} - {'base'}); seeds = sorted({s for a, s, *_ in at if a != 'base'})
    def compare(J, name, orders=(0, 1)):
        """J: [(drawing, drawing)] of the same request -> how often the first one is called better: three questions, the average chance. With one order, a coin decides which one comes first."""
        keys = dict(run=[R[a]['run'] for a, _ in J], other=[R[b]['run'] for _, b in J], i=[R[a]['i'] for a, _ in J]); part_, t, r = f'{out}/part_{name}.npz', time.time(), np.random.default_rng(0)
        if os.path.exists(f'{out}/{name}.npz'): print(name, 'is done already', flush=True); return
        q = [j for j, (a, b) in enumerate(J) if I[a] is not None and I[b] is not None]; K = [(j, o) for j in q for o in (orders if len(orders) > 1 else [int(r.integers(2))])]
        win = np.full((len(J), 2), np.nan); g.mass = []
        if os.path.exists(part_):                                                         # carry on after a crash, if the questions are the same
            z = np.load(part_)
            if len(z['win']) == len(J) and all((z[k] == np.array(v)).all() for k, v in keys.items()): win = z['win']
        todo = [(j, o) for j, o in K if np.isnan(win[j, o])]
        for n in range(0, len(todo), 2000):
            k = todo[n:n + 2000]; H = g.choices([(R[J[j][0]]['req'], *([I[x] for x in (J[j] if o == 0 else J[j][::-1])]), c, 0) for j, o in k for c in C]).reshape(len(k), len(C)).mean(1)
            for (j, o), h in zip(k, H): win[j, o] = 1 - h if o else h
            np.savez_compressed(part_, win=win, **keys); print(name, len(K) - len(todo) + n + len(k), 'of', len(K), round(time.time() - t), 's; 1 and 2 hold', np.quantile(g.mass, [.01, .5]).round(3), flush=True)
        both = np.zeros(len(J), bool); both[q] = True
        for j, (a, b) in enumerate(J):
            if not both[j]: win[j] = .5 if I[a] is None and I[b] is None else float(I[a] is not None)      # a drawing that doesn't render loses
        np.savez_compressed(f'{out}/{name}.npz', win=win, both=both, **keys)
    def duels(pairs, many): return [(at[a, s, end, i], at[b, s, end, i]) for a, b in pairs for s in seeds for i in range(4 * len(HELD)) if i % 4 < many and (a, s, end, i) in at and (b, s, end, i) in at]
    def wins(when): return [(k, at['base', 0, 0, i]) for (a, s, n, i), k in at.items() if a != 'base' and when(n)]
    compare(duels(PLAN, 4), 'duel_plan')                                                  # two ways of grading against each other, same seed, last step
    compare(wins(lambda n: n == end), 'win_end')                                          # against the untrained model
    compare(duels([(a, b) for a in arms for b in arms if a > b and (a, b) not in PLAN and (b, a) not in PLAN], 2), 'duel_rest')
    compare(wins(lambda n: n < end), 'win_early', orders=(0,))
    ok = [k for (a, s, n, i), k in at.items() if I[k] is not None and (a == 'base' or n == end)]; t = time.time()
    g.mass = []; p = g.singles([(R[k]['req'], I[k], c, 0) for k in ok for c in C]).reshape(len(ok), len(C), -1); print('singles', len(ok) * len(C), round(time.time() - t), 's; letters hold', np.quantile(g.mass, [.01, .5]).round(3), flush=True)
    E = np.full((len(R), len(C)), np.nan); E[ok] = p @ VAL; E[[k for (a, s, n, i), k in at.items() if I[k] is None and (a == 'base' or n == end)]] = 0
    np.savez_compressed(f'{out}/marks.npz', E=E, run=[r['run'] for r in R], i=[r['i'] for r in R]); print('MARK_DONE')

def clip(model, out):
    import torch; from transformers import AutoModel, AutoProcessor
    R = load(out); net = AutoModel.from_pretrained(model, dtype=torch.float16).cuda().eval(); pr = AutoProcessor.from_pretrained(model); f = lambda x: torch.nn.functional.normalize(getattr(x, 'pooler_output', x).float(), dim=-1)
    with ProcessPoolExecutor() as ex: I = list(ex.map(pic, [r['svg'] for r in R], chunksize=32))
    with torch.no_grad():
        T = f(net.get_text_features(**pr(text=[f'a drawing of {h}' for h in HELD], padding='max_length', max_length=64, truncation=True, return_tensors='pt').to('cuda'))); S = np.full((len(R), len(HELD)), -1.)
        ok = [i for i in range(len(R)) if I[i] is not None]
        for b in range(0, len(ok), 64):
            k = ok[b:b + 64]; x = pr(images=[I[i] for i in k], return_tensors='pt').to('cuda'); x['pixel_values'] = x['pixel_values'].half(); S[k] = (f(net.get_image_features(**x)) @ T.T).cpu().numpy()
    y = np.array([HELD.index(r['req']) for r in R]); rank = np.array([(S[i] > S[i, y[i]]).sum() if I[i] is not None else len(HELD) for i in range(len(R))])
    np.savez_compressed(f'{out}/clip.npz', rank=rank, sim=S[np.arange(len(R)), y], run=[r['run'] for r in R], i=[r['i'] for r in R]); print('CLIP_DONE', (rank == 0).mean())

def t975(k): from scipy.stats import t; return float(t.ppf(.975, k))
def ranges(D, seeds):
    """D: [seed, request], nan where nothing was measured -> mean, value per seed, range from resampling seeds and requests, range from the seeds alone"""
    r = np.random.default_rng(0); m = np.nanmean(D, 1); n, h = D.shape; B = [np.nanmean(D[r.integers(0, n, n)][:, r.integers(0, h, h)]) for _ in range(4000)]; w = t975(n - 1) * m.std(ddof=1) / n ** .5 if n > 1 else 0
    return dict(mean=round(float(m.mean()), 4), seeds={int(s): round(float(x), 4) for s, x in zip(seeds, m)}, range=[round(float(x), 4) for x in np.percentile(B, [2.5, 97.5])], seed_range=[round(float(m.mean() - w), 4), round(float(m.mean() + w), 4)] if n > 1 else None)
def read(out, skip=''):
    """skip: seeds to leave out for every way of grading, such as 2 or 1,3, when one of their runs broke"""
    skip = {int(x) for x in skip.split(',') if x}; print('left out: seeds', sorted(skip)) if skip else None
    R = load(out); X = defaultdict(lambda: defaultdict(list)); res = defaultdict(dict)       # X[name][arm, seed, step, request] -> values
    def add(name, run, i, v):
        for r, j, x in zip(run, i, v):
            if np.isfinite(x) and part(r)[1] not in skip: X[name][(*part(r), int(j) // 4)].append(float(x))
    run, i, ok = [r['run'] for r in R], [r['i'] for r in R], np.array([r['svg'] is not None for r in R])
    add('valid', run, i, ok.astype(float)); add('own grade', run, i, [r.get('own') or 0 for r in R]); add('tokens', run, i, [r['n'] for r in R])
    if os.path.exists(f'{out}/marks.npz'): z = np.load(f'{out}/marks.npz'); add('mark', z['run'], z['i'], z['E'].mean(1))
    if os.path.exists(f'{out}/clip.npz'): z = np.load(f'{out}/clip.npz'); add('told', z['run'], z['i'], (z['rank'] == 0).astype(float)); add('told, rendered', z['run'], z['i'], np.where(z['rank'] < len(HELD), z['rank'] == 0, np.nan))
    for f in sorted(glob.glob(f'{out}/win_*.npz')):
        z = np.load(f); w = np.nanmean(z['win'], 1); add('win', z['run'], z['i'], w); add('win, both render', z['run'], z['i'], np.where(z['both'], w, np.nan))
        add('win, first two drawings', z['run'], z['i'], np.where(z['i'] % 4 < 2, w, np.nan))      # the same untrained drawings at every step, for the curve
    for name, d in X.items():
        for a, n in sorted({(a, n) for a, _, n, _ in d}):
            S = sorted({s for b, s, m, _ in d if (b, m) == (a, n)}); res[name][f'{a}:{n}'] = ranges(np.array([[np.mean(d[a, s, n, h]) if (a, s, n, h) in d else np.nan for h in range(len(HELD))] for s in S]), S)
    Y = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(f'{out}/duel_*.npz')):
        z = np.load(f)
        for r, o, j, w, both in zip(z['run'], z['other'], z['i'], np.nanmean(z['win'], 1), z['both']):
            a, s, _ = part(r); b = part(o)[0]
            if s in skip: continue
            Y['duel', a, b][s, int(j) // 4].append(w)
            if both: Y['duel, both render', a, b][s, int(j) // 4].append(w)
    for (name, a, b), v in Y.items(): S = sorted({s for s, _ in v}); res[name][f'{a} beats {b}'] = ranges(np.array([[np.mean(v[s, h]) if (s, h) in v else np.nan for h in range(len(HELD))] for s in S]), S)
    json.dump(res, open(f'{out}/marks.json', 'w'), indent=1, allow_nan=False)
    for name, d in res.items():
        print('\n' + name)
        for k, v in d.items(): print('  ', k.ljust(24), v['mean'], v['seeds'], v['range'], v['seed_range'])

if __name__ == '__main__': dict(gemma=gemma, clip=clip, read=read)[sys.argv[1]](*sys.argv[2:])
