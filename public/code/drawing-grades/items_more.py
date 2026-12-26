"""The same test for web pages and short stories: one part missing, moved or wrong, by a measured amount.
usage: python items_more.py stories OUT.json [N]    |    python items_more.py pages OUT.json PICTURE_DIR [N]"""
import json, os, random, re, sys
BANDS = [(.0005, .004), (.004, .01), (.01, .02), (.02, .05), (.05, .10), (.10, .25)]
NOT = re.compile(r'\b(money|coins?|bank\w*|credit|financ\w*|invest\w*|loan|insurance|payment|tax\w*|stocks?|crypto\w*|trading|wealth|accounting|pay|paid|dollars?|gold)\b', re.I)

def stories(out, n=300, seed=11):
    from datasets import load_dataset
    rng = random.Random(seed); D = []; words = []; count = {}
    ds = load_dataset('SimpleStories/SimpleStories', split='train', streaming=True).shuffle(seed=seed, buffer_size=5000)
    rows = []
    for r in ds:
        t = re.sub(r'\s+', ' ', r['story']).strip(); s = re.split(r'(?<=[.!?"”])\s+(?=[A-Z"“])', t); w = len(t.split())
        if NOT.search(t) or not 120 <= w <= 260 or not 9 <= len(s) <= 30 or r.get('language', 'en') != 'en': continue
        rows.append((r['topic'], s, w))
        if len(rows) == n + 100: break
    for _, s, _ in rows[n:]: words += [x for x in re.findall(r"[a-z]{4,9}", ' '.join(s))]          # words from other stories
    for topic, s, w in rows[:n]:
        C = []
        for i in range(1, len(s) - 1):
            k = len(s[i].split()); C.append(('missing', k / w, s[:i] + s[i + 1:]))
            j = rng.choice([x for x in range(1, len(s) - 1) if abs(x - i) > 2] or [i]); q = s[:i] + s[i + 1:]; q.insert(j, s[i]); C.append(('moved', k / w, q))
        tok = ' '.join(s).split(' '); ok = [i for i, x in enumerate(tok) if re.fullmatch(r"[a-z]{4,9}[.,]?", x)]
        for m in (1, 2, 3, 5, 7, 10, 14, 20, 28, 36):
            if m > len(ok): break
            for _ in range(2):
                q = tok[:]
                for i in rng.sample(ok, m): x = rng.choice(words); q[i] = x + (tok[i][-1] if tok[i][-1] in '.,' else '')
                C.append(('wrong', m / w, [' '.join(q)]))
        bad = []
        for b, (lo, hi) in enumerate(BANDS):
            c = [x for x in C if lo <= x[1] < hi]
            if not c: continue
            kinds = sorted({x[0] for x in c}, key=lambda q: (count.get((b, q), 0), q)); x = rng.choice([y for y in c if y[0] == kinds[0]]); count[b, kinds[0]] = count.get((b, kinds[0]), 0) + 1
            bad.append(dict(band=b, share=round(x[1], 5), kind=x[0], part=0, svg=' '.join(x[2])))
        D.append(dict(name=f'a short children\'s story about {topic}', group='story', svg=' '.join(s), parts=len(s), nudge=' '.join(s).replace(' and ', ' and  ', 1), bad=bad))
    json.dump(D, open(out, 'w')); print(len(D), 'stories', sum(len(d['bad']) for d in D), 'damaged', sorted(count.items()))

FIND = r"""() => { let n = 0; const W = innerWidth, H = innerHeight, out = [];
 for (const e of document.body.querySelectorAll('h1,h2,h3,h4,p,li,a,button,img,input,textarea,nav,ul,form,table,span,label')) {
  const r = e.getBoundingClientRect(); if (r.width < 8 || r.height < 6 || r.top < 0 || r.left < 0 || r.bottom > H || r.right > W + 1) continue;
  e.setAttribute('data-n', n); out.push([n++, e.tagName, r.width * r.height / (W * H)]); } return out; }"""
def pages(out, pics, n=150, seed=13):
    import io; from datasets import load_dataset; from playwright.sync_api import sync_playwright; from PIL import Image; from svgtools import lab, changed
    os.makedirs(pics, exist_ok=True); rng = random.Random(seed); D = []; count = {}
    ds = load_dataset('HuggingFaceM4/WebSight', 'v0.1', split='train', streaming=True).shuffle(seed=seed, buffer_size=2000)
    with sync_playwright() as pw:
        br = pw.chromium.launch(args=['--no-sandbox']); cx = br.new_context(viewport=dict(width=1024, height=768), java_script_enabled=True, offline=True); pg = cx.new_page()
        shot = lambda: Image.open(io.BytesIO(pg.screenshot())).convert('RGB'); small = lambda im: lab(im.resize((512, 384), Image.BILINEAR))
        for r in ds:
            if len(D) == n: break
            h = r['text']; idea = re.search(r'<title>(.*?)</title>', h, re.S | re.I) or re.search(r'<h1[^>]*>([^<]+)</h1>', h, re.S | re.I); idea = f'a web page called {re.sub(chr(60) + "[^>]*>", "", idea.group(1)).strip()}' if idea else ''
            if not idea or NOT.search(h) or re.search(r'<script|<img|url\(', h, re.I): continue
            try: pg.set_content(h, timeout=5000); L = pg.evaluate(FIND)
            except Exception: continue
            if not 8 <= len(L) <= 60: continue
            good = shot(); a = small(good); C = []
            for i, tag, share in L:
                for kind in ('missing', 'moved', 'recoloured'):
                    dx, dy = rng.choice([-1, 1]) * rng.randint(30, 110), rng.choice([-1, 1]) * rng.randint(20, 70); col = '#%06x' % rng.randrange(1 << 24)
                    js = {'missing': 'e.style.visibility = "hidden"', 'moved': f'e.style.position = "relative"; e.style.left = "{dx}px"; e.style.top = "{dy}px"', 'recoloured': f'e.style.color = "{col}"; if (getComputedStyle(e).backgroundColor != "rgba(0, 0, 0, 0)") e.style.background = "{col}"; '}[kind]
                    pg.evaluate(f'() => {{ const e = document.querySelector(\'[data-n="{i}"]\'); window.o = e.getAttribute("style"); {js} }}'); b = shot()
                    pg.evaluate(f'() => {{ const e = document.querySelector(\'[data-n="{i}"]\'); if (window.o === null) e.removeAttribute("style"); else e.setAttribute("style", window.o) }}')
                    C.append((changed(a, small(b)), kind, i, b))
            bad = []; k = len(D); good.save(f'{pics}/{k}.png'); Image.fromarray(__import__('numpy').roll(__import__('numpy').asarray(good), 1, 1)).save(f'{pics}/{k}_n.png')
            for b, (lo, hi) in enumerate(BANDS):
                c = [x for x in C if lo <= x[0] < hi]
                if not c: continue
                kinds = sorted({x[1] for x in c}, key=lambda q: (count.get((b, q), 0), q)); x = rng.choice([y for y in c if y[1] == kinds[0]]); count[b, kinds[0]] = count.get((b, kinds[0]), 0) + 1
                x[3].save(f'{pics}/{k}_{b}.png'); bad.append(dict(band=b, share=round(x[0], 5), kind=x[1], part=x[2], svg=f'{pics}/{k}_{b}.png'))
            D.append(dict(name=re.sub(r'\s+', ' ', idea)[:300], group='page', svg=f'{pics}/{k}.png', parts=len(L), nudge=f'{pics}/{k}_n.png', bad=bad, html=h if k < 12 else ''))
    json.dump(D, open(out, 'w')); print(len(D), 'pages', sum(len(d['bad']) for d in D), 'damaged', sorted(count.items()))

if __name__ == '__main__':
    if sys.argv[1] == 'stories': stories(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300)
    else: pages(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 150)
