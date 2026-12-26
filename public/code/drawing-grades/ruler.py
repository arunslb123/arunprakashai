"""Part 1: which way of reading a grade notices a damaged drawing?   usage: python ruler.py MODEL TAG [ITEMS.json] [TASK]"""
import json, os, sys, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from svgtools import png

def pic(s): return png(s, 448, 14) if s.lstrip().startswith('<') else Image.open(s).convert('RGB') if s.endswith('.png') else s

def main():
    from transformers import AutoTokenizer; from grader import Grader, CRIT, engine
    model, tag = sys.argv[1:3]; D = json.load(open(sys.argv[3] if len(sys.argv) > 3 else '/content/items.json'))
    big = 'gemma' in model.lower(); C = list(CRIT); W = 2 if big else 4
    llm = engine(model, max_num_seqs=128 if big else 256)
    g = Grader(llm, AutoTokenizer.from_pretrained(model), think=json.loads(os.environ.get('THINK', '""')), task=sys.argv[4] if len(sys.argv) > 4 else 'drawing')
    I = [(i, -1, d['svg']) for i, d in enumerate(D)] + [(i, -2, d['nudge']) for i, d in enumerate(D)] + [(i, k, b['svg']) for i, d in enumerate(D) for k, b in enumerate(d['bad'])]
    t = time.time()
    with ProcessPoolExecutor() as ex: im = list(ex.map(pic, [x[2] for x in I], chunksize=16))
    at = {(i, k): n for n, (i, k, _) in enumerate(I)}; print(len(I), 'pictures', round(time.time() - t), 's', flush=True)
    if int(os.environ.get('WORDS_TOO', 0)):                                              # only "which one is better?", in all four wordings, for a second file
        Q = [(at[i, -1], n) for n, (i, k, _) in enumerate(I) if k != -1]; t = time.time()
        H4 = g.choices([(D[I[a][0]]['name'], im[x], im[y], c, w) for w in range(4) for a, b in Q for x, y in ((a, b), (b, a)) for c in C]).reshape(4, len(Q), 2, len(C))
        np.savez_compressed(f'/content/ruler_{tag}_words.npz', H4=H4.astype('f4')); print('RULER_WORDS_DONE', tag, round(time.time() - t), 's'); return
    t = time.time(); S = g.singles([(D[i]['name'], im[n], c, w) for n, (i, k, _) in enumerate(I) for c in C for w in range(W)]).reshape(len(I), len(C), W, -1)
    print('single', S.shape, round(time.time() - t), 's; letters hold', np.round(np.percentile(g.mass, [1, 50]), 4), flush=True); g.mass = []
    Q = [(at[i, -1], n) for n, (i, k, _) in enumerate(I) if k != -1]                    # (good, other)
    J = [(D[I[a][0]]['name'], im[x], im[y], c, 0) for a, b in Q for x, y in ((a, b), (b, a)) for c in C]
    keep = {}; t = time.time()
    if not int(os.environ.get('SKIP_PAIRS', 0)):                                         # two grades side by side: the slowest part
        P, pick = g.pairs(J, np.random.default_rng(0)); P = P.reshape(len(Q), 2, len(C), 2, -1); keep = dict(P=P.astype('f4'), pick=pick.reshape(len(Q), 2, len(C)))
        print('pairs', P.shape, round(time.time() - t), 's', np.round(np.percentile(g.mass, [1, 50]), 4), flush=True); g.mass = []
    t = time.time(); H = g.choices(J).reshape(len(Q), 2, len(C)); print('choices', round(time.time() - t), 's', np.round(np.percentile(g.mass, [1, 50]), 4), flush=True)
    np.savez_compressed(f'/content/ruler_{tag}.npz', S=S.astype('f4'), **keep, H=H.astype('f4'), Q=np.array(Q), I=np.array([x[:2] for x in I]))
    print('RULER_DONE', tag)

if __name__ == '__main__': main()
