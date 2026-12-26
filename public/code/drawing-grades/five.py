"""The same five drawings, graded in all five ways, for the figure where the reader picks the way.   usage: python five.py MODEL RUNDIR OUT.json
Takes the first round of the three trainings with "which one is better?": 24 requests, five drawings each, all by the untrained model."""
import json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from svgtools import png

ARMS = ['written', 'odds', 'odds4', 'pairs', 'choice']
def pic(s): return png(s, 448) if s else None

def main():
    from transformers import AutoTokenizer; from grader import Grader, engine; from rl import grade, SIZE
    model, run, out = sys.argv[1:4]; D = [json.loads(l) for l in open(f'{run}/train.jsonl') if '"step": 0,' in l]; D = [d for d in D if d['run'].startswith('choice')]
    with ProcessPoolExecutor() as ex: im = list(ex.map(pic, [d['svg'] for d in D]))
    g = Grader(engine(model), AutoTokenizer.from_pretrained(model)); req = [d['req'] for d in D]
    S = grade(g, ARMS, [req] * 5, [im] * 5, [np.random.default_rng(k) for k in range(5)])[0]
    print('same as in the training', float(np.abs(S[4] - [d['s'] for d in D]).max()), float(np.abs(S[1] - [d['e'] for d in D]).max()))
    json.dump([dict(run=D[k]['run'], req=req[k], svg=[d['svg'] for d in D[k:k + SIZE]], score={a: [round(float(x), 4) for x in S[r][k:k + SIZE]] for r, a in enumerate(ARMS)}) for k in range(0, len(D), SIZE)], open(out, 'w')); print('FIVE_DONE')

if __name__ == '__main__': main()
