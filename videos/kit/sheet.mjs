// The drawing tools for the right-hand side of a video. Every call returns nothing or the place of what it drew, and adds to
// `parts`. All of them take `o`, how visible the thing is, from 0 to 1. The colours are those of src/styles/article.css.

export const STAGE = { W: 560, H: 440 };

const INK = '#14204a', SOFT = '#4d5a86', RULE = '#d3dbf2', MARK = '#ffe24a';
export const FILL = {
  violet: ['#c6b8fb', '#8369e0'], coral: ['#ffbeae', '#dc6f57'], green: ['#a9e3d2', '#3fa58c'], amber: ['#ffe48a', '#cfa32a'],
  blue: ['#b4c7ff', '#6483ec'], grey: ['#e3e8f5', '#aab6d8'], white: ['#ffffff', '#aab6d8'], none: ['none', '#aab6d8'], deep: [INK, INK], mark: [MARK, INK],
};
const TONE = { ink: INK, soft: SOFT, white: '#ffffff', rule: RULE, violet: '#6a4fd8', coral: '#c8402a', green: '#0f7a66', amber: '#8f6200', blue: '#3f63ea' };
const TEXT = "'Instrument Sans Variable', sans-serif", CODE = "'JetBrains Mono Variable', monospace";

const n = value => String(Math.round(value * 100) / 100);
export const safe = text => String(text).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
export const lerp = (a, b, p) => a + (b - a) * p;
export const clamp = (value, low = 0, high = 1) => Math.max(low, Math.min(high, value));
/** A point part of the way along a path of points. */
export function along(points, p) {
  const far = [0];
  for (let i = 1; i < points.length; i++) far.push(far[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  const gone = clamp(p) * far.at(-1);
  for (let i = 1; i < points.length; i++) if (gone <= far[i] || i === points.length - 1) {
    const part = far[i] > far[i - 1] ? (gone - far[i - 1]) / (far[i] - far[i - 1]) : 0;
    return [lerp(points[i - 1][0], points[i][0], part), lerp(points[i - 1][1], points[i][1], part)];
  }
  return points[0];
}
const place = (x, y, w, h) => ({ x, y, w, h, cx: x + w / 2, cy: y + h / 2, left: [x, y + h / 2], right: [x + w, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] });

export class Sheet {
  parts = [];
  /** Draws a group that is moved, scaled or faded as one. */
  group({ x = 0, y = 0, scale = 1, o = 1 }, draw) {
    if (o < 0.01) return;
    this.parts.push(`<g transform="translate(${n(x)} ${n(y)}) scale(${n(scale)})" opacity="${n(o)}">`);
    draw();
    this.parts.push('</g>');
  }
  /** A label. `y` is the middle of its first line; "\n" starts a new one. Sizes: 18 for notes, 20 for labels, 22 to 30 for the one thing to look at. */
  text(x, y, text, { size = 18, weight = 400, anchor = 'middle', tone = 'ink', mono = false, o = 1 } = {}) {
    if (o < 0.01) return;
    String(text).split('\n').forEach((line, i) => this.parts.push(`<text data-size="${size}" x="${n(x)}" y="${n(y + i * size * 1.3 + size * 0.35)}" font-family="${mono ? CODE : TEXT}" font-size="${n(size)}" font-weight="${weight}" text-anchor="${anchor}" fill="${TONE[tone] ?? tone}"${o < 0.99 ? ` opacity="${n(o)}"` : ''}>${safe(line)}</text>`));
  }
  /** A box, with a label in its middle and a softer line `sub` under it. `lit` (0 to 1) puts a strong outline around it. */
  box(x, y, w, h, { fill = 'white', label, sub, size = 19, weight = 500, mono = false, dash = false, lit = 0, radius = 4, o = 1, tone } = {}) {
    const at = place(x, y, w, h);
    if (o < 0.01) return at;
    const [inside, line] = FILL[fill];
    this.parts.push(`<g opacity="${n(o)}"><rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="${radius}" fill="${inside}" stroke="${line}" stroke-width="1.25"${dash ? ' stroke-dasharray="6 4"' : ''}/>`);
    if (lit > 0.01) this.parts.push(`<rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="${radius}" fill="none" stroke="${INK}" stroke-width="3" opacity="${n(lit)}"/>`);
    const said = label === undefined ? [] : String(label).split('\n'), small = Math.max(17, size - 3), high = said.length * size * 1.25 + (sub ? small * 1.35 : 0);
    said.forEach((line, i) => this.text(at.cx, at.cy - high / 2 + size * 0.625 + i * size * 1.25, line, { size, weight, mono, tone: tone ?? (fill === 'deep' ? 'white' : 'ink') }));
    if (sub) this.text(at.cx, at.cy + high / 2 - small * 0.62, sub, { size: small, tone: fill === 'deep' ? 'white' : 'soft' });
    this.parts.push('</g>');
    return at;
  }
  /** One token of the tape, a card with a word on it in code letters. Its width follows from the word, unless `w` is given. */
  token(x, y, word, { fill = 'white', size = 19, h = 38, w = Math.max(34, String(word).length * size * 0.6 + 16), ...rest } = {}) {
    return this.box(x, y, w, h, { fill, label: word, size, mono: true, ...rest });
  }
  /** A row of tokens. `each(i)` can give settings for one of them. Returns their places. */
  tape(x, y, words, { gap = 6, each = () => ({}), ...rest } = {}) {
    return words.map((word, i) => { const at = this.token(x, y, word, { ...rest, ...each(i) }); x += at.w + gap; return at; });
  }
  /** A list of numbers, one cell for each, in a row or (`down: true`) in a column. Violet is above 0, blue is below, and the stronger the bigger. `fill` gives all of them one colour. `show(i)` from 0 to 1 lets them arrive one by one. */
  list(x, y, values, { w = 56, h = 34, size = 17, digits = 2, down = false, fill, most = 1, numbers = true, show = () => 1, lit = 0, o = 1 } = {}) {
    const at = place(x, y, down ? w : w * values.length, down ? h * values.length : h);
    if (o < 0.01) return at;
    this.parts.push(`<g opacity="${n(o)}">`);
    values.forEach((value, i) => {
      const cx = x + (down ? 0 : i * w), cy = y + (down ? i * h : 0), there = clamp(show(i)), strong = Math.round(clamp(Math.abs(Number(value)) / most) * 75);
      const colour = fill ? FILL[fill][0] : Number(value) >= 0 ? `color-mix(in srgb, #a48ff2 ${strong}%, #f4f6fd)` : `color-mix(in srgb, #8fabff ${strong}%, #f4f6fd)`;
      this.parts.push(`<rect x="${n(cx)}" y="${n(cy)}" width="${n(w)}" height="${n(h)}" fill="${there > 0.01 ? colour : '#f4f6fd'}" stroke="#aab6d8" stroke-width="1"/>`);
      if (numbers) this.text(cx + w / 2, cy + h / 2, typeof value === 'number' ? value.toFixed(digits).replace('-', '−') : value, { size, o: there });
    });
    if (lit > 0.01) this.parts.push(`<rect x="${n(at.x)}" y="${n(at.y)}" width="${n(at.w)}" height="${n(at.h)}" fill="none" stroke="${INK}" stroke-width="3" opacity="${n(lit)}"/>`);
    this.parts.push('</g>');
    return at;
  }
  /** An arrow through points. `p` from 0 to 1 is how much of it has been drawn. */
  arrow(points, { tone = 'soft', dash = false, head = true, p = 1, o = 1, width = 2 } = {}) {
    if (o < 0.01 || p < 0.01) return;
    const end = along(points, p), far = [0];
    for (let i = 1; i < points.length; i++) far.push(far[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
    const kept = points.filter((_, i) => far[i] < p * far.at(-1) - 0.01 || i === 0), before = kept.at(-1), colour = TONE[tone] ?? tone;
    this.parts.push(`<g opacity="${n(o)}" fill="none" stroke="${colour}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"><path d="M${[...kept, end].map(point => point.map(n).join(' ')).join('L')}"${dash ? ' stroke-dasharray="6 5"' : ''}/>`);
    if (head) {
      const angle = Math.atan2(end[1] - before[1], end[0] - before[0]), wing = turn => `${n(end[0] + 9 * Math.cos(angle + turn))} ${n(end[1] + 9 * Math.sin(angle + turn))}`;
      this.parts.push(`<path d="M${wing(2.6)}L${n(end[0])} ${n(end[1])}L${wing(-2.6)}"/>`);
    }
    this.parts.push('</g>');
  }
  line(points, options = {}) { this.arrow(points, { ...options, head: false }); }
  /** A circle with a sign in it, such as + or ×. */
  sign(x, y, sign, { fill = 'white', r = 15, size = 21, o = 1 } = {}) {
    if (o < 0.01) return;
    this.parts.push(`<g opacity="${n(o)}"><circle cx="${n(x)}" cy="${n(y)}" r="${r}" fill="${FILL[fill][0]}" stroke="${FILL[fill][1]}" stroke-width="1.25"/>`);
    this.text(x, y, sign, { size, weight: 500 });
    this.parts.push('</g>');
  }
  /** A bar that is `share` full. */
  bar(x, y, w, h, share, { fill = 'violet', o = 1 } = {}) {
    if (o < 0.01) return;
    this.parts.push(`<g opacity="${n(o)}"><rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" fill="#e9edf8"/><rect x="${n(x)}" y="${n(y)}" width="${n(w * clamp(share))}" height="${n(h)}" rx="2" fill="${FILL[fill][1]}"/></g>`);
  }
  /** A tick or a cross in a circle. */
  mark(x, y, good, { o = 1 } = {}) {
    if (o < 0.01) return;
    this.parts.push(`<g opacity="${n(o)}"><circle cx="${n(x)}" cy="${n(y)}" r="13" fill="${FILL[good ? 'green' : 'coral'][0]}" stroke="${FILL[good ? 'green' : 'coral'][1]}"/><path d="${good ? `M${n(x - 6)} ${n(y + 1)}l4.5 4.5l7.5 -9` : `M${n(x - 4.5)} ${n(y - 4.5)}l9 9m0 -9l-9 9`}" fill="none" stroke="${INK}" stroke-width="2" stroke-linecap="round"/></g>`);
  }
  /** A line through something that is thrown away. */
  strike({ x, y, w, h }, { p = 1, o = 1 } = {}) { this.line([[x - 4, y + h / 2], [x + w + 4, y + h / 2]], { tone: 'coral', p, o, width: 3 }); }
  /** Anything the other tools can't draw. */
  raw(svg) { this.parts.push(svg); }
}
