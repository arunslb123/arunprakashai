"""The blind look: pairs of held-out drawings of the last step, both of which open, side by side in random order.
python blind.py sheets RUNDIR OUT    draws the sheets and writes the key to OUT/key.json (two sets, 186 and 210 pairs)
python blind.py read OUT [RUNDIR]             compares the key with the raters' answers in blind_answers.json: L, R or T (tie) for every pair, two raters
"""
import collections, json, os, random, sys
import numpy as np
LAST, SEEDS, ARMS = 48, (1, 2, 3), ('written', 'odds', 'odds4', 'pairs', 'choice'); PLAN = (('odds', 'written'), ('odds4', 'odds'), ('choice', 'odds4'), ('choice', 'pairs'))


def sheets(run, out):
    from PIL import Image, ImageDraw
    from svgtools import png
    R = {}; Z = 146; os.makedirs(out, exist_ok=True); keys = []
    for l in open(f'{run}/eval.jsonl'): r = json.loads(l); R[r['run'], r['i']] = r
    for part, seed in ((1, 7), (2, 8)):
        rng, J, key = random.Random(seed), [], []; old = collections.defaultdict(set)
        for k in (keys[0] if keys else []): old[frozenset((k['left'], k['right']))].add(k['i'] // 4)
        def pick(a, b, n):
            q = [(h, i) for h in range(48) for i in range(4) if R[a, 4 * h + i]['svg'] is not None and R[b, 4 * h + i]['svg'] is not None]; rng.shuffle(q); seen = set()
            for h, i in q:
                if h in seen or h in old[frozenset((a, b))]: continue
                seen.add(h); J.append((a, b, 4 * h + i))
                if len(seen) == n: return
        for a, b in PLAN + ((('choice', 'odds'),) if part == 2 else ()):
            for s in SEEDS: pick(f'{a}:{s}:{LAST}', f'{b}:{s}:{LAST}', 8 if part == 1 else 14)
        if part == 1:
            for a in ARMS:
                for s in SEEDS: pick(f'{a}:{s}:{LAST}', 'base:0', 6)
        rng.shuffle(J); W, H = 4 * (2 * Z + 14), 4 * (Z + 20)
        for p in range(0, len(J), 16):
            im = Image.new('RGB', (W, H), 'white'); g = ImageDraw.Draw(im)
            for q, (a, b, i) in enumerate(J[p:p + 16]):
                x, y = (q % 4) * (2 * Z + 14), (q // 4) * (Z + 20); L, M = (b, a) if rng.random() < .5 else (a, b); key.append(dict(n=p + q + 1, left=L, right=M, i=i))
                g.text((x + 2, y + 2), f'{p + q + 1}: {R[a, i]["req"][:44]}', fill='black')
                for k, z in enumerate((L, M)): im.paste(png(R[z, i]['svg'], Z), (x + k * (Z + 2), y + 15)); g.rectangle((x + k * (Z + 2), y + 15, x + k * (Z + 2) + Z - 1, y + 14 + Z), outline=(150, 150, 150))
            im.save(f'{out}/set{part}_{p // 16 + 1}.png')
        keys.append(key); print('set', part, len(J), 'pairs')
    json.dump(keys, open(f'{out}/key.json', 'w'))


def read(out, run=None):
    keys = json.load(open(f'{out}/key.json')); said = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blind_answers.json')))
    f, o = dict(L=1., R=0., T=.5), ['base', 'written', 'odds', 'pairs', 'odds4', 'choice']; P = collections.defaultdict(lambda: collections.defaultdict(list)); same = []; rng = np.random.default_rng(0)
    for key, S in zip(keys, said):
        assert all(len(s) == len(key) for s in S); same += [a == b for a, b in zip(*S)]
        for k in key:
            a, b, v = k['left'], k['right'], np.mean([f[s[k['n'] - 1]] for s in S])
            if o.index(a.split(':')[0]) < o.index(b.split(':')[0]): a, b, v = b, a, 1 - v
            P[a.split(':')[0], b.split(':')[0]][a.split(':')[1]].append((k['i'] // 4, v))
    print(f'the two raters agree on {np.mean(same):.0%} of {len(same)} pairs'); print('share for the first name | 95% range, resampling the requests | pairs | seeds 1, 2, 3')
    for (a, b), d in sorted(P.items(), key=lambda kv: (kv[0][1] == 'base', kv[0])):
        z = [(h, v) for w in d.values() for h, v in w]; reqs = sorted({h for h, _ in z}); B = []
        for _ in range(4000):
            c = collections.Counter(rng.choice(reqs, len(reqs)).tolist()); n = sum(c[h] for h, _ in z); B.append(sum(v * c[h] for h, v in z) / n)
        print(f'{a:>8} against {"untrained" if b == "base" else b:<10} {np.mean([v for _, v in z]):.2f}  [{np.quantile(B, .025):.2f}, {np.quantile(B, .975):.2f}]  {len(z):>3}  ', *[f'{np.mean([v for _, v in w]):.2f}' for _, w in sorted(d.items())])

    if run:                                                                              # does Gemma pick the same drawing? Pairs without a favourite for Claude are left out
        G = {}
        for name in ('duel_plan', 'duel_rest', 'win_end'):
            z = np.load(f'{run}/{name}.npz'); G.update({(':'.join(a.split(':')[:2]), ':'.join(b.split(':')[:2]), int(i)): float(np.nanmean(w)) for a, b, i, w in zip(z['run'], z['other'], z['i'], z['win'])})
        S = collections.defaultdict(list); ties = 0
        for key, said_ in zip(keys, said):
            for k in key:
                a, b, v = k['left'], k['right'], np.mean([f[s[k['n'] - 1]] for s in said_]); short = lambda x: ':'.join(x.split(':')[:2]); a, b = short(a), short(b)
                g = G.get((a, b, k['i'])); g = 1 - G[b, a, k['i']] if g is None and (b, a, k['i']) in G else g
                if g is None: continue
                if v == .5: ties += 1; continue
                S['untrained' if 'base' in a + b else 'trained'].append((g > .5) == (v > .5))
        print('Gemma picks the same drawing as Claude:', {k: f'{np.mean(v):.0%} of {len(v)}' for k, v in S.items()}, 'pairs; left out because Claude had no favourite:', ties)


if __name__ == '__main__': sheets(*sys.argv[2:4]) if sys.argv[1] == 'sheets' else read(*sys.argv[2:4])
