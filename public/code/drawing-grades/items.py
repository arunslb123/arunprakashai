"""Build the test: good drawings (Twemoji, CC BY 4.0) and copies with one part damaged by a measured amount."""
import json, os, random, re, sys, tarfile, urllib.request, io
from svgtools import *

BANDS = [(.0005, .004), (.004, .01), (.01, .02), (.02, .05), (.05, .10), (.10, .25)]
GROUPS = {'Animals & Nature', 'Food & Drink', 'Travel & Places', 'Activities', 'Objects', 'Smileys & Emotion'}
DROP = re.compile(r'money|coin|bank|credit|receipt|dollar|yen|euro|pound|currency|chart|ATM|slot|hotel|gun|pistol|bomb|syringe|cigarette|drop of blood|coffin|headstone|urn|knife|dagger|sword|zzz|hole|speech|thought|anger|hundred|collision|keycap|clock', re.I)

def get(url, path):
    if not os.path.exists(path): urllib.request.urlretrieve(url, path)
    return path

def load(cache='/content/data'):
    os.makedirs(cache, exist_ok=True)
    t = tarfile.open(get('https://codeload.github.com/jdecked/twemoji/tar.gz/refs/tags/v17.0.3', cache + '/twemoji.tgz'))
    svgs = {os.path.basename(m.name)[:-4]: m for m in t.getmembers() if '/assets/svg/' in m.name}
    j = tarfile.open(get('https://registry.npmjs.org/unicode-emoji-json/-/unicode-emoji-json-0.9.0.tgz', cache + '/names.tgz'))
    names = json.load(j.extractfile('package/data-by-emoji.json')); out = []
    for e, v in names.items():
        if v['group'] not in GROUPS or DROP.search(v['name']): continue
        for key in ('-'.join(f'{ord(c):x}' for c in e), '-'.join(f'{ord(c):x}' for c in e if ord(c) != 0xfe0f)):
            if key in svgs: out.append((v['name'], v['group'], t.extractfile(svgs[key]).read().decode())); break
    return out

def build(n=300, seed=7, cache='/content/data'):
    """[{name, group, svg, parts, nudge, bad: [{band, share, kind, part, svg}]}]"""
    rng = random.Random(seed); L = load(cache); rng.shuffle(L); out = []; count = {}
    for name, group, svg in L:
        if len(out) == n: break
        k = len(leaves(ET.fromstring(svg)))
        if not 6 <= k <= 20: continue
        a = lab(png(svg, 256, 8)); C = [(changed(a, lab(png(s, 256, 8))), kind, i, s) for kind, i, s in damages(svg, rng, 36)]
        bad = []
        for b, (lo, hi) in enumerate(BANDS):
            c = [x for x in C if lo <= x[0] < hi]
            if not c: continue
            kinds = sorted({x[1] for x in c}, key=lambda q: (count.get((b, q), 0), q))     # keep the three kinds level in every band
            x = rng.choice([y for y in c if y[1] == kinds[0]]); count[b, kinds[0]] = count.get((b, kinds[0]), 0) + 1
            bad.append(dict(band=b, share=round(x[0], 5), kind=x[1], part=x[2], svg=x[3]))
        if sum(d['band'] > 0 for d in bad) >= 3: out.append(dict(name=name, group=group, svg=svg, parts=k, nudge=nudged(svg, 36, rng), bad=bad))
    return out, count

if __name__ == '__main__':
    d, c = build(int(sys.argv[2]) if len(sys.argv) > 2 else 300, cache=sys.argv[3] if len(sys.argv) > 3 else '/content/data')
    json.dump(d, open(sys.argv[1], 'w')); print(len(d), 'drawings', sum(len(x['bad']) for x in d), 'damaged copies'); print(sorted(c.items()))
