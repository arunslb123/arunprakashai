"""Part 3: a bigger model of another family marks the held-out drawings, and a picture-text model says which request each one shows.
usage: python mark.py gemma MODEL OUTDIR      grades every drawing, and compares each final drawing with the untrained model's drawing of the same request
       python mark.py clip MODEL OUTDIR       which of the 48 requests does the drawing look like?
       python mark.py read OUTDIR             tables, with ranges from paired seeds and from requests"""
import json, sys, time
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from prompts import HELD
from grader import Grader, CRIT, VAL, engine
from svgtools import png
C = list(CRIT); W = 2

def pic(s): return png(s, 448) if s else None
def load(out):
    R = [json.loads(l) for l in open(f'{out}/eval.jsonl')]; seen = {}
    for r in R: seen[(r['run'], r['i'])] = r                                       # a repeated run overwrites the earlier one
    return list(seen.values())

def gemma(model, out):
    from transformers import AutoTokenizer
    R = load(out); tok = AutoTokenizer.from_pretrained(model)
    llm = engine(model, gpu_memory_utilization=.9, max_num_seqs=128); g = Grader(llm, tok)
    with ProcessPoolExecutor() as ex: I = list(ex.map(pic, [r['svg'] for r in R], chunksize=32))
    ok = [i for i in range(len(R)) if I[i] is not None]; t = time.time()
    p = g.singles([(R[i]['req'], I[i], c, w) for i in ok for c in C for w in range(W)]).reshape(len(ok), len(C), W, -1); print('singles', len(ok) * len(C) * W, round(time.time() - t), 's; letters hold', np.quantile(g.mass, [.01, .5]).round(3), flush=True)
    E, E2 = np.zeros((len(R), len(C))), np.zeros((len(R), W)); E[ok] = (p @ VAL).mean(2); E2[ok] = (p @ VAL).mean(1); np.savez_compressed(f'{out}/marks.npz', E=E, E2=E2, own=[r.get('own', 0) for r in R], run=[r['run'] for r in R], i=[r['i'] for r in R], valid=[x is not None for x in I])
    base = {r['i']: k for k, r in enumerate(R) if r['run'] == 'base:0'}; last = defaultdict(int)
    for r in R:
        a, s, k = (r['run'].split(':') + ['0'])[:3]; last[a, s] = max(last[a, s], int(k))
    J = [(k, base[r['i']]) for k, r in enumerate(R) if r['run'] != 'base:0' and int(r['run'].split(':')[2]) == last[tuple(r['run'].split(':')[:2])]]; win = np.full((len(J), 2), np.nan); q = []; t = time.time()
    for j, (a, b) in enumerate(J):
        if I[a] is None or I[b] is None: win[j] = .5 if I[a] is None and I[b] is None else float(I[a] is not None)
        else: q.append(j)
    H = g.choices([(R[J[j][0]]['req'], *([I[x] for x in (J[j] if o == 0 else J[j][::-1])]), c, 0) for j in q for c in C for o in (0, 1)]).reshape(len(q), len(C), 2)
    win[q, 0] = H[:, :, 0].mean(1); win[q, 1] = 1 - H[:, :, 1].mean(1)
    np.savez_compressed(f'{out}/wins.npz', win=win, run=[R[a]['run'] for a, _ in J], i=[R[a]['i'] for a, _ in J]); print('pairs', len(q) * 6, round(time.time() - t), 's\nMARK_DONE')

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
def read(out):
    M = np.load(f'{out}/marks.npz'); W = np.load(f'{out}/wins.npz'); K = np.load(f'{out}/clip.npz') if __import__('os').path.exists(f'{out}/clip.npz') else None; res = {}; tab = {}
    def grid(run, i, x):
        """(arm, seed) -> value per held-out request, averaged over its drawings and over the checkpoints"""
        d = defaultdict(lambda: defaultdict(list))
        for r, j, v in zip(run, i, x): a, s = r.split(':')[:2]; d[a, int(s)][int(j) // 4].append(v)
        return {k: np.array([np.nanmean(q[h]) if np.isfinite(q[h]).any() else np.nan for h in range(len(HELD))]) for k, q in d.items()}
    for name, g in [('mark', grid(M['run'], M['i'], M['E'].mean(1))), ('mark, rendered only', grid(M['run'], M['i'], np.where(M['valid'], M['E'].mean(1), np.nan))), ('mark, new wording', grid(M['run'], M['i'], M['E2'][:, 1])), ('own grade', grid(M['run'], M['i'], M['own']))] + [(c, grid(M['run'], M['i'], M['E'][:, n])) for n, c in enumerate(C)] + [('valid', grid(M['run'], M['i'], M['valid'].astype(float))), ('win', grid(W['run'], W['i'], W['win'].mean(1)))] + ([('told', grid(K['run'], K['i'], (K['rank'] == 0).astype(float)))] if K else []):
        arms = sorted({a for a, _ in g}, key=lambda a: (['base', 'written', 'odds', 'odds4', 'choice', 'pairs'] + [a]).index(a)); res[name] = {a: dict(mean=round(float(np.mean([np.nanmean(g[k]) for k in g if k[0] == a])), 4), seeds={k[1]: round(float(np.nanmean(g[k])), 4) for k in sorted(g) if k[0] == a}) for a in arms}
        for a, b in [(a, b) for n, a in enumerate(arms) for b in arms[:n]]:
            s = [k[1] for k in g if k[0] == a and ((b, k[1]) in g or b == 'base')]
            if not s or not any(k[0] == b for k in g): continue
            D = np.array([g[a, x] - g[b, 0 if b == 'base' else x] for x in s]); m = np.nanmean(D, 1); r = np.random.default_rng(0)
            B = [D[r.integers(0, len(s), len(s))][:, r.integers(0, len(HELD), len(HELD))] for _ in range(4000)]; B = [np.nanmean(b) for b in B]; h = t975(len(s) - 1) * m.std(ddof=1) / len(s) ** .5 if len(s) > 1 else np.nan
            res[name][f'{a}-{b}'] = dict(diff=round(float(m.mean()), 4), seeds=[round(float(v), 4) for v in m], range=[round(float(q), 4) for q in np.percentile(B, [2.5, 97.5])], seed_range=[round(float(m.mean() - h), 4), round(float(m.mean() + h), 4)])
    json.dump(res, open(f'{out}/marks.json', 'w'), indent=1); print(json.dumps(res))

if __name__ == '__main__': dict(gemma=gemma, clip=clip, read=read)[sys.argv[1]](*sys.argv[2:])
