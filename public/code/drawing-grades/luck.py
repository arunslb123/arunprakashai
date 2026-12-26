"""How much of a grade is luck, how much is taste.   usage: python luck.py ITEMS.json RULER.npz   (the second file is what ruler.py saves)
Nothing here asks the model again. Letters and picks are rolled from the odds that ruler.py saved."""
import json, sys, numpy as np

D = json.load(open(sys.argv[1])); z = np.load(sys.argv[2]); V = 1 - np.arange(20) / 19; rng = np.random.default_rng(1)
S, H, Q, I = z['S'].astype(float), z['H'].astype(float), z['Q'].astype(int), z['I'].astype(int)   # S: picture, point, wording, letter.  H: pair, order, point = chance of picture 1
g, b = Q[:, 0], Q[:, 1]; band = np.array([-1 if k == -2 else D[i]['bad'][k]['band'] for i, k in I[b]]); big = band >= 1
W = np.where(big, .2 / np.maximum(1, [(band == q).sum() for q in band]), 0)   # five groups by size of the damage, each counts the same
right = lambda d: float((((d > 1e-9) + .5 * (abs(d) <= 1e-9)) * W).sum())
P = S[:, :, 0] / S[:, :, 0].sum(-1, keepdims=True); grade = (P @ V).mean(1); d = grade[g] - grade[b]; u = np.unique(g)

print('ask for letters n times and take the average: how often the undamaged drawing wins')
for n in (1, 4, 16, 64, 256, 1024):
    r = []
    for t in range(75 if n <= 64 else 30):
        x = (rng.multinomial(n, P.reshape(-1, 20)[None].repeat(4, 0)) @ V).reshape(4, len(P), 3).mean(2) / n; r += [right(x[i][g] - x[(i + 1) % 4][b]) for i in range(4)]
    print(f'  {n:5d} times {np.mean(r):.3f}')
print(f'  the odds    {right(d):.3f}')
print('the same for picks (three points, both orders)')
c = np.clip(np.concatenate([H[:, 0], 1 - H[:, 1]], 1), 0, 1)
for n in (1, 4, 16, 64, 256, 1024): print(f'  {n:5d} times {np.mean([right(x / 6 / n - .5) for x in rng.binomial(n, c[None].repeat(20, 0)).sum(-1)]):.3f}')
print(f'  the odds    {right(c.mean(1) - .5):.3f}')
sd = lambda p: np.sqrt(p @ V ** 2 - (p @ V) ** 2)
print(f'luck: one letter moves by {sd(P).mean():.3f}, the average of three by {np.sqrt((sd(P) ** 2).sum(1)).mean() / 3:.3f}')
o = u[np.argsort(grade[u])]; print('undamaged drawings, lowest and highest grade:', [(D[I[k, 0]]['name'], float(round(grade[k], 3))) for k in (*o[:3], *o[-3:])], f'spread {grade[u].std():.4f}')
print(f'damage takes off {d[big].mean():.4f} on average; typical change {np.median(abs(d[big])):.4f}, for a drawing moved by 1.5 pixels {np.median(abs(d[band == -1])):.4f}')
print(f'share of all variation that lies between subjects {1 - np.mean([grade[I[:, 0] == i].var() for i in range(len(D))]) / grade.var():.3f}')
a, e = H[:, 0].mean(1), 1 - H[:, 1].mean(1)   # chance of the undamaged one when it comes first, when it comes second
print(f'one order only: right {right(a - .5):.3f} with the undamaged one first, {right(e - .5):.3f} with it second, mean {(right(a - .5) + right(e - .5)) / 2:.3f}; the pick changes with the order in {((a > .5) != (e > .5))[big].mean():.3f} of the pairs')
