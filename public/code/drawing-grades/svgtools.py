"""Read, clean, render and damage SVG drawings."""
import io, math, random, re
import xml.etree.ElementTree as ET
import numpy as np, resvg_py
from PIL import Image

NS = '{http://www.w3.org/2000/svg}'
ET.register_namespace('', 'http://www.w3.org/2000/svg')
DRAW = {'path', 'circle', 'rect', 'ellipse', 'polygon', 'polyline', 'line'}
DEFS = {'defs', 'linearGradient', 'radialGradient', 'stop', 'clipPath', 'mask'}
KEEP = DRAW | DEFS | {'svg', 'g', 'use'}
tag = lambda e: e.tag.split('}')[-1] if isinstance(e.tag, str) else ''

def clean(text, max_nodes=400):
    """The SVG inside a reply, without text, scripts, pictures or links. None if it can't be read."""
    m = re.search(r'<svg\b.*?</svg>', text, re.S)
    if not m or len(m[0]) > 40000 or '<!' in re.sub(r'<!--.*?-->', '', m[0], flags=re.S): return None
    s = re.sub(r'<!--.*?-->', '', m[0], flags=re.S)
    o = re.match(r'<svg\b[^>]*>', s); a = dict(re.findall(r"""\s(fill|stroke|stroke-width|stroke-linecap|stroke-linejoin|fill-rule|opacity)\s*=\s*["']([^"'<>&]*)["']""", o[0])) if o else {}
    s = re.sub(r'<svg\b[^>]*>', lambda _: '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 256 256"' + ''.join(f' {k}="{v}"' for k, v in a.items() if 'url(' not in v) + '>', s, count=1)
    try: root = ET.fromstring(s)
    except ET.ParseError: return None
    n = 0
    def walk(e):
        nonlocal n
        for c in list(e):
            n += 1
            if tag(c) not in KEEP: e.remove(c); continue
            for k, v in list(c.attrib.items()):
                k0 = k.split('}')[-1]
                if k0.startswith('on') or (k0 == 'href' and not v.startswith('#')) or re.search(r'url\((?!["\']?#)', v): del c.attrib[k]
            c.text = c.tail = None; walk(c)
    walk(root)
    uses = sum(tag(c) == 'use' for c in root.iter())
    if n == 0 or n > max_nodes or uses > 40 or not leaves(root): return None
    return ET.tostring(root, encoding='unicode')

def leaves(root):
    out = []
    def rec(e):
        for c in list(e):
            if tag(c) in DRAW: out.append((e, c))
            elif tag(c) not in DEFS: rec(c)
    rec(root); return out

def png(svg, size=448, margin=0):
    b = resvg_py.svg_to_bytes(svg_string=svg, width=size - 2 * margin, height=size - 2 * margin, skip_system_fonts=True)
    im = Image.open(io.BytesIO(bytes(b))).convert('RGBA')
    o = Image.new('RGBA', (size, size), 'white'); o.alpha_composite(im, ((size - im.width) // 2, (size - im.height) // 2))
    return o.convert('RGB')

def blank(im):
    a = np.asarray(im.resize((112, 112))).reshape(-1, 3).astype(int)
    return a.std(0).max() < 4

# ---- how much two pictures differ, in a colour space close to what people see (CIELAB)
M = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]], np.float32)
def lab(im):
    rgb = np.asarray(im).astype(np.float32) / 255
    l = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    x = (l @ M.T) / np.array([.95047, 1, 1.08883], np.float32)
    f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def changed(a, b): return float((np.sqrt(((a - b) ** 2).sum(-1)) > 5).mean())

def damages(svg, rng, unit):
    """Every one-part damage of a drawing: (kind, part, damaged svg). unit = side of the drawing's own grid."""
    n = len(leaves(ET.fromstring(svg)))
    for i in range(n):
        for kind in ('missing', 'moved', 'recoloured'):
            root = ET.fromstring(svg); p, c = leaves(root)[i]
            if kind == 'missing': p.remove(c)
            elif kind == 'moved':
                a = rng.random() * 2 * math.pi; d = unit * rng.uniform(.06, .14)
                c.set('transform', f'translate({d * math.cos(a):.3f} {d * math.sin(a):.3f}) ' + c.get('transform', ''))
            else:
                key = 'fill' if c.get('fill', '') != 'none' and 'fill:none' not in c.get('style', '') else 'stroke'
                c.attrib.pop('style', None) if key + ':' in c.get('style', '') else None
                c.set(key, '#%02x%02x%02x' % tuple(rng.randrange(256) for _ in range(3)))
            yield kind, i, ET.tostring(root, encoding='unicode')

def nudged(svg, unit, rng, px=1.5, size=448):
    """The whole drawing moved by about a pixel and a half: nothing a person would mark down."""
    root = ET.fromstring(svg); g = ET.Element(NS + 'g'); a = rng.random() * 2 * math.pi; d = px * unit / size
    g.set('transform', f'translate({d * math.cos(a):.4f} {d * math.sin(a):.4f})')
    for c in list(root): root.remove(c); g.append(c)
    root.append(g); return ET.tostring(root, encoding='unicode')
