"""What the training did to the drawings, without any judge.   usage: python logs.py RUNDIR
From eval.jsonl: how many held-out drawings open and how long their code is. From train.jsonl: whether a way of grading likes long or short code."""
import collections, json, re, sys
import numpy as np
RUN = sys.argv[1]; ARMS = ('written', 'odds', 'odds4', 'pairs', 'choice'); shapes = lambda s: len(re.findall(r'<(path|circle|rect|ellipse|polygon|polyline|line)\b', s))
R = {}
for l in open(f'{RUN}/eval.jsonl'): r = json.loads(l); R[r['run'], r['i']] = r
G = collections.defaultdict(list)
for r in R.values(): G[tuple(int(x) if x.isdigit() else x for x in r['run'].split(':'))].append(r)
def line(L): v = [r for r in L if r['svg'] is not None]; return f'{len(v) / len(L):6.1%} {np.mean([r["n"] for r in L]):5.0f} {np.mean([shapes(r["svg"]) for r in v]):5.1f}'
print('held-out drawings: share that opens, tokens of code, shapes'); print('untrained     ', line(G['base', 0]))
shut = [r for r in G['base', 0] if r['svg'] is None]; print(f'of the {len(shut)} untrained drawings that do not open, {sum(r["n"] >= 1100 for r in shut)} were cut off at 1,100 tokens')
last = max(k[2] for k in G if len(k) == 3)
for a in ARMS: print(a.ljust(8), 'step', last, ' | '.join(line(G[a, s, last]) for s in (1, 2, 3)))

own = lambda L: np.mean([r['own'] for r in L if r['svg'] is not None]); steps = sorted({k[2] for k in G if len(k) == 3})
print(f"\nthe model's own grade (the odds, one wording) of the drawings that open, average of three seeds. Untrained: {own(G['base', 0]):.4f}. Steps", *steps)
for a in ARMS: print(a.ljust(8), *[f"{np.mean([own(G[a, s, n]) for s in (1, 2, 3)]):.4f}" for n in steps], '| last step, each seed', *[f'{own(G[a, s, last]):.4f}' for s in (1, 2, 3)])

groups = collections.defaultdict(list)
for j, l in enumerate(open(f'{RUN}/train.jsonl')): r = json.loads(l); groups[r['run'], r['step'], j // 5].append(r)      # five drawings of one request
def prefers(arms, key, x, steps=range(0, 999)):
    """of two drawings of the same request that both open, how often the one with more x gets the higher score. A tie counts half."""
    W = collections.defaultdict(list)
    for (run, step, _), g in groups.items():
        if run.split('_')[0] not in arms or step not in steps: continue
        v = [(x(r['svg']), r[key]) for r in g if r['svg'] is not None]
        W[run] += [.5 if a[1] == b[1] else float((a[0] > b[0]) == (a[1] > b[1])) for n, a in enumerate(v) for b in v[:n] if a[0] != b[0]]
    return f'{np.mean(sum(W.values(), [])):.3f}', {k: round(float(np.mean(w)), 3) for k, w in sorted(W.items())}, sum(map(len, W.values()))
print('\nof two drawings of one request, how often the longer code gets the higher score (s: the grade that trains, e: the odds with one wording, w: one letter)')
for a in ('choice', 'pairs', 'odds4', 'odds', 'written'):
    for key in ('s', 'e', 'w'): print(a.ljust(8), key, *prefers((a,), key, len))
print('all runs e', *prefers(ARMS, 'e', len)); print('all runs, first 12 steps, e', *prefers(ARMS, 'e', len, range(12)))

print('\nwhat decides the reward inside a group of five drawings: groups where all drawings open | of these, groups where the points for a normal length differ | typical gap between two scores, times .9')
for a in ARMS:
    L = [g for (run, _, _), g in groups.items() if run.split('_')[0] == a]; V = [g for g in L if all(r['svg'] is not None for r in g)]
    print(a.ljust(8), f'{len(V) / len(L):.0%}', f'{np.mean([len({300 <= len(r["svg"]) <= 4000 for r in g}) > 1 for g in V]):.0%}', f'{np.median([.9 * abs(x["s"] - y["s"]) for g in V for n, x in enumerate(g) for y in g[:n]]):.4f}')

print('\ndrawings that open but miss the points for a normal length: under 300 characters | over 4,000')
for a in ARMS: n = [len(r['svg']) for (run, _, _), g in groups.items() if run.split('_')[0] == a for r in g if r['svg'] is not None]; print(a.ljust(8), f'{np.mean([x < 300 for x in n]):.1%} {np.mean([x > 4000 for x in n]):.1%}')
