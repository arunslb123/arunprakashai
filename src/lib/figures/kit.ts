import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import * as fontkit from 'fontkit';

// The drawing kit for the diagrams in posts. A diagram is a function that puts boxes, cells, arrows and
// labels on a sheet. The kit gives every diagram the same look and refuses to build one whose labels
// overlap, leave their box or run off the sheet. The colours are in src/styles/article.css.
// A diagram can also play as a short sequence, with at(), only(), wipe(), move() and lit(). What stays on the sheet
// at the end is the still picture, which is also what a print and a reader without scripts get. src/scripts/play.ts runs it.

export type Fill = 'violet' | 'coral' | 'green' | 'amber' | 'blue' | 'grey' | 'white' | 'none' | 'deep';
export type Point = [x: number, y: number];
export type Area = { x: number; y: number; w: number; h: number };
/** When a part is on the sheet, in seconds. */
type Span = { from: number; to: number };
type TextOptions = { size?: number; weight?: 400 | 500 | 600; anchor?: 'start' | 'middle' | 'end'; tone?: 'ink' | 'soft' | 'white'; wrap?: number; turn?: boolean; mono?: boolean };
type BoxOptions = { fill?: Fill; label?: string; sub?: string; size?: number; weight?: 400 | 500 | 600; dash?: boolean; radius?: number; faint?: boolean; align?: 'middle' | 'start' };
type LineOptions = { dash?: boolean; head?: 'end' | 'both' | 'none'; tone?: 'ink' | 'soft' | Fill; label?: string; labelAt?: Point; labelAnchor?: TextOptions['anchor']; size?: number };

export interface Drawing {
  /** What the picture shows, for readers who can't see it. */
  alt: string;
  /** Draws on the sheet and returns its height. Called twice: for a wide sheet and for a narrow one (`s.narrow`). */
  draw(s: Sheet): number;
}

/** The width of the two sheets, in CSS pixels. A label of size 14 is 14 pixels on the page. */
export const WIDE = 672, NARROW = 312;

const file = (name: string) => readFileSync(createRequire(import.meta.url).resolve(`@fontsource-variable/${name}`));
const font = fontkit.create(file('instrument-sans/files/instrument-sans-latin-wght-normal.woff2')) as fontkit.Font;
const code = fontkit.create(file('jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2')) as fontkit.Font;
const cuts = new Map<string, fontkit.Font>();
function cut(weight: number, mono = false) {
  const key = `${weight}${mono}`;
  if (!cuts.has(key)) cuts.set(key, (mono ? code : font).getVariation({ wght: weight }));
  return cuts.get(key)!;
}
/** How wide a label is on the page. Letters the font does not have count as wide ones. */
export function measure(text: string, size = 14, weight = 400, mono = false) {
  const face = cut(weight, mono);
  return (face.layout(text).advanceWidth / face.unitsPerEm) * size;
}

const n = (value: number) => String(Math.round(value * 100) / 100);
const safe = (text: string) => text.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
const inside = (a: Area, b: Area, slack = 0) => a.x >= b.x - slack && a.y >= b.y - slack && a.x + a.w <= b.x + b.w + slack && a.y + a.h <= b.y + b.h + slack;
const touch = (a: Area, b: Area, slack = 0) => a.x < b.x + b.w - slack && b.x < a.x + a.w - slack && a.y < b.y + b.h - slack && b.y < a.y + a.h - slack;

export class Sheet {
  readonly W: number;
  readonly narrow: boolean;
  private parts: string[] = [];
  private over: string[] = [];
  private labels: (Area & Span & { text: string })[] = [];
  private boxes: (Area & Span)[] = [];
  private strokes: (Area & Span)[] = [];
  private movers: (Area & Span & { points: Point[] })[] = [];
  private problems: string[] = [];
  private now: Span = { from: 0, to: Infinity };
  private clips = 0;
  private name: string;
  /** How long the sequence takes, or 0 for a still drawing. */
  seconds = 0;

  constructor(narrow: boolean, name = '') {
    this.narrow = narrow;
    this.name = `${name.replace(/\W+/g, '-')}-${narrow ? 'n' : 'w'}`;
    this.W = narrow ? NARROW : WIDE;
  }

  /** Picks a value for the wide or the narrow sheet. */
  pick<T>(wide: T, narrow: T): T { return this.narrow ? narrow : wide; }

  /** A label. `y` is the middle of its first line. `wrap` breaks it into lines no wider than that; "\n" breaks it too. */
  text(x: number, y: number, text: string, { size = 14, weight = 400, anchor = 'middle', tone = 'ink', wrap, turn = false, mono = false }: TextOptions = {}) {
    if (size < 12) this.problems.push(`"${text}" is ${size}px, and labels need at least 12`);
    const lines = text.split('\n').flatMap(part => {
      if (!wrap) return [part];
      const out: string[] = [];
      for (const word of part.split(' ')) {
        const longer = out.length ? `${out.at(-1)} ${word}` : word;
        if (out.length && measure(longer, size, weight, mono) <= wrap) out[out.length - 1] = longer;
        else out.push(word);
      }
      return out;
    });
    const step = size * 1.3;
    lines.forEach((line, i) => {
      const w = measure(line, size, weight, mono), middle = y + i * step;
      const left = anchor === 'start' ? x : anchor === 'end' ? x - w : x - w / 2;
      const area = turn ? { x: middle - y + x - size * 0.5, y: y - w / 2, w: size, h: w } : { x: left, y: middle - size * 0.5, w, h: size };
      this.labels.push({ ...area, ...this.now, text: line });
      const place = turn ? `transform="translate(${n(x + size * 0.35)} ${n(y)}) rotate(-90)"` : `x="${n(x)}" y="${n(middle + size * 0.35)}"`;
      this.parts.push(`<text ${place} class="${[tone !== 'ink' && `t-${tone}`, mono && 'mono'].filter(Boolean).join(' ')}" font-size="${size}"${weight !== 400 ? ` font-weight="${weight}"` : ''}${anchor === 'start' ? '' : ` text-anchor="${anchor}"`}>${safe(line)}</text>`.replace(' class=""', ''));
    });
    return { lines: lines.length, height: lines.length * step, width: Math.max(...lines.map(line => measure(line, size, weight, mono))) };
  }

  /** A box, with a label in its middle and a softer second label under it. */
  box(x: number, y: number, w: number, h: number, { fill = 'white', label, sub, size = 14, weight = 500, dash = false, radius = 2, faint = false, align = 'middle' }: BoxOptions = {}) {
    this.parts.push(`<rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="${radius}" class="f-${fill}${dash ? ' dash' : ''}${faint ? ' faint' : ''}"/>`);
    this.boxes.push({ x, y, w, h, ...this.now });
    const middle = y + h / 2, tone = fill === 'deep' ? 'white' : 'ink', at = align === 'start' ? x + 10 : x + w / 2, anchor = align === 'start' ? 'start' : 'middle';
    const said = [label, sub].filter(Boolean).join('\n').split('\n'), wide = Math.max(...said.map((line, i) => measure(line, i < (label ?? '').split('\n').length ? size : Math.max(12, size - 1.5), weight)));
    if (label && wide > w - 8) this.problems.push(`"${label}" needs a box ${Math.ceil(wide + 8)} wide, not ${n(w)}`);
    if (label) {
      const count = label.split('\n').length, small = Math.max(12, size - 1.5), subs = sub ? sub.split('\n').length : 0;
      const height = count * size * 1.3 + subs * small * 1.35, top = middle - height / 2 + size * 0.65;
      if (height > h - 2) this.problems.push(`"${label}" needs a box ${Math.ceil(height + 2)} high, not ${n(h)}`);
      this.text(at, top, label, { size, weight, tone, anchor });
      if (sub) this.text(at, top + (count - 1) * size * 1.3 + size * 0.65 + small * 0.72, sub, { size: small, tone: fill === 'deep' ? 'white' : 'soft', anchor });
    }
    return { x, y, w, h, left: [x, middle] as Point, right: [x + w, middle] as Point, top: [x + w / 2, y] as Point, bottom: [x + w / 2, y + h] as Point };
  }

  /** A block of small cells, for tokens, matrices, layers or memory. `fill` can differ per cell; false leaves a gap. */
  cells(x: number, y: number, cols: number, rows: number, size: number | [w: number, h: number], fill: Fill | ((col: number, row: number) => Fill | false) = 'grey', gap = 0) {
    const [w, h] = typeof size === 'number' ? [size, size] : size;
    for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
      const colour = typeof fill === 'function' ? fill(col, row) : fill;
      if (colour) this.parts.push(`<rect x="${n(x + col * (w + gap))}" y="${n(y + row * (h + gap))}" width="${n(w)}" height="${n(h)}" class="f-${colour}${Math.min(w, h) < 8 ? ' thin' : ''}"/>`);
    }
    const area = { x, y, w: cols * w + (cols - 1) * gap, h: rows * h + (rows - 1) * gap };
    this.boxes.push({ ...area, ...this.now });
    return { ...area, left: [x, y + area.h / 2] as Point, right: [x + area.w, y + area.h / 2] as Point, top: [x + area.w / 2, y] as Point, bottom: [x + area.w / 2, y + area.h] as Point };
  }

  /** A line through points, with an arrow head at its end. Leave about 6 between an arrow and what it points at. */
  arrow(points: Point[], { dash = false, head = 'end', tone = 'soft', label, labelAt, labelAnchor, size = 13 }: LineOptions = {}) {
    const d = `M${points.map(point => point.map(n).join(' ')).join('L')}`;
    this.parts.push(`<path d="${d}" class="l-${tone}${dash ? ' dash' : ''}"/>`);
    const tip = ([ax, ay]: Point, [bx, by]: Point) => {
      const angle = Math.atan2(by - ay, bx - ax), wing = (turn: number) => `${n(bx + 6 * Math.cos(angle + turn))} ${n(by + 6 * Math.sin(angle + turn))}`;
      this.parts.push(`<path d="M${wing(2.6)}L${n(bx)} ${n(by)}L${wing(-2.6)}" class="l-${tone}"/>`);
    };
    if (head !== 'none') tip(points.at(-2)!, points.at(-1)!);
    if (head === 'both') tip(points[1], points[0]);
    for (let i = 1; i < points.length; i++) {
      const [[ax, ay], [bx, by]] = [points[i - 1], points[i]];
      if (ax === bx || ay === by) this.strokes.push({ x: Math.min(ax, bx), y: Math.min(ay, by), w: Math.abs(ax - bx) || 0.5, h: Math.abs(ay - by) || 0.5, ...this.now });
    }
    if (label) {
      const [a, b] = [points[Math.floor((points.length - 1) / 2)], points[Math.floor((points.length - 1) / 2) + 1]];
      const flat = Math.abs(a[1] - b[1]) < Math.abs(a[0] - b[0]);
      const [x, y] = labelAt ?? (flat ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 7 - size * 0.65 - (label.split('\n').length - 1) * size * 1.3] : [(a[0] + b[0]) / 2 + 8, (a[1] + b[1]) / 2]);
      this.text(x, y, label, { size, anchor: labelAnchor ?? (labelAt || flat ? 'middle' : 'start') });
    }
  }

  /** A line without an arrow head. */
  line(points: Point[], options: LineOptions = {}) { this.arrow(points, { ...options, head: 'none' }); }

  /** A bracket over (or under) a stretch, with a label. */
  bracket(from: number, to: number, y: number, label?: string, { below = false, size = 13, tone = 'ink' as 'ink' | 'soft' } = {}) {
    const lip = below ? -5 : 5;
    this.line([[from, y + lip], [from, y], [to, y], [to, y + lip]]);
    if (label) this.text((from + to) / 2, below ? y + 7 + size * 0.6 : y - 7 - size * 0.6 - (label.split('\n').length - 1) * size * 1.3, label, { size, tone });
  }

  /** The same, standing beside a stretch. */
  brace(from: number, to: number, x: number, label?: string, { left = false, size = 13, wrap = undefined as number | undefined } = {}) {
    const lip = left ? 5 : -5;
    this.line([[x + lip, from], [x, from], [x, to], [x + lip, to]]);
    if (label) {
      const lines = label.split('\n').length;
      this.text(left ? x - 8 : x + 8, (from + to) / 2 - ((lines - 1) * size * 1.3) / 2, label, { size, anchor: left ? 'end' : 'start', wrap });
    }
  }

  dot(x: number, y: number, r = 6, fill: Fill = 'violet') { this.parts.push(`<circle cx="${n(x)}" cy="${n(y)}" r="${n(r)}" class="f-${fill}"/>`); this.boxes.push({ x: x - r, y: y - r, w: 2 * r, h: 2 * r, ...this.now }); }

  /** A circle with a sign in it, such as + or ×. */
  sign(x: number, y: number, sign: string, { fill = 'white' as Fill, r = 11, size = 16 } = {}) {
    this.parts.push(`<circle cx="${n(x)}" cy="${n(y)}" r="${r}" class="f-${fill}"/>`);
    this.text(x, y, sign, { size, weight: 500 });
    return { left: [x - r, y] as Point, right: [x + r, y] as Point, top: [x, y - r] as Point, bottom: [x, y + r] as Point };
  }

  /** A small tick or cross in a circle. */
  mark(x: number, y: number, good: boolean) {
    this.parts.push(`<circle cx="${n(x)}" cy="${n(y)}" r="9" class="f-${good ? 'green' : 'coral'}"/><path d="${good ? `M${n(x - 4)} ${n(y + 0.5)}l3 3l5 -6` : `M${n(x - 3)} ${n(y - 3)}l6 6m0 -6l-6 6`}" class="l-ink"/>`);
  }

  /** A hairline that splits the sheet into two rows. */
  rule(y: number, from = 0, to = this.W) { this.parts.push(`<path d="M${n(from)} ${n(y)}H${n(to)}" class="l-rule"/>`); }

  /** A row of colour keys. Returns the height it used. */
  key(x: number, y: number, items: [fill: Fill, name: string][], { size = 13, width = this.W - x, gap = 20 } = {}) {
    let left = x, top = y;
    for (const [fill, name] of items) {
      const w = 18 + measure(name, size);
      if (left > x && left + w > x + width) { left = x; top += size * 1.7; }
      this.parts.push(`<rect x="${n(left)}" y="${n(top - 5.5)}" width="11" height="11" class="f-${fill}"/>`);
      this.text(left + 18, top, name, { size, anchor: 'start' });
      left += w + gap;
    }
    return top - y + size;
  }

  /** Anything the other tools can't draw. Use the classes of article.css for its colours. */
  raw(svg: string) { this.parts.push(svg); }

  /** Draws into a group of its own, which is on the sheet for a while. */
  private group(open: string, span: Span, draw: () => void) {
    const before = this.now;
    this.now = { from: Math.max(before.from, span.from), to: Math.min(before.to, span.to) };
    this.parts.push(`<g ${open}>`);
    draw();
    this.parts.push('</g>');
    this.now = before;
  }
  private lasts(seconds: number) { this.seconds = Math.max(this.seconds, seconds); }

  /** What `draw` puts on the sheet arrives after `time` seconds and stays. With `faint`, it is there from the start, in pale. A time of 0 or less means that it is there when the drawing starts. */
  at(time: number, draw: () => void, { faint = false } = {}) {
    this.lasts(time + 0.4);
    this.group(`data-at="${n(time)}"${faint ? ' data-faint' : ''}`, { from: faint ? 0 : time, to: Infinity }, draw);
  }

  /** What `draw` puts on the sheet is there only between two moments, and never in the still picture. */
  only(from: number, to: number, draw: () => void) {
    this.lasts(to);
    this.group(`class="while" data-at="${n(from)}" data-to="${n(to)}"`, { from, to }, draw);
  }

  /** Uncovers what `draw` puts in an area, from left to right or from top to bottom: a bar that grows, a line being written. */
  wipe(time: number, seconds: number, { x, y, w, h }: Area, draw: () => void, { down = false } = {}) {
    this.lasts(time + seconds);
    const id = `${this.name}-${++this.clips}`;
    this.parts.push(`<clipPath id="${id}"><rect x="${n(x - 2)}" y="${n(y - 2)}" width="${n(w + 4)}" height="${n(h + 4)}" data-wipe="${n(time)} ${n(seconds)}"${down ? ' data-down' : ''}/></clipPath>`);
    this.group(`clip-path="url(#${id})"`, this.now, draw);
  }

  /**
   * Something that travels along a line and is gone when it gets there: a small yellow square, or what `draw` puts
   * around the point 0, 0. For a loop, give the points of the whole round, or call this once for each round.
   * It starts and ends slowly, or keeps one speed with `even`. It must not run over a label.
   */
  move(points: Point[], { at, seconds = 1, even = false, draw }: { at: number; seconds?: number; even?: boolean; draw?: () => void }) {
    this.lasts(at + seconds);
    const { parts, labels, boxes, strokes } = this;
    this.parts = []; this.labels = []; this.boxes = []; this.strokes = [];
    if (draw) draw(); else { this.parts.push('<rect x="-6" y="-6" width="12" height="12" rx="2" class="f-mark"/>'); this.boxes.push({ x: -6, y: -6, w: 12, h: 12, from: 0, to: Infinity }); }
    const drawn = [...this.boxes, ...this.labels], x = Math.min(...drawn.map(area => area.x)), y = Math.min(...drawn.map(area => area.y));
    this.movers.push({ x, y, w: Math.max(...drawn.map(area => area.x + area.w)) - x, h: Math.max(...drawn.map(area => area.y + area.h)) - y, from: at, to: at + seconds, points });
    this.over.push(`<g class="while" data-at="${n(at)}" data-to="${n(at + seconds)}" data-path="${points.map(point => point.map(n).join(',')).join(' ')}"${even ? ' data-even' : ''}>${this.parts.join('')}</g>`);
    Object.assign(this, { parts, labels, boxes, strokes });
  }

  /** A strong outline around a box, for as long as it is at work. */
  lit({ x, y, w, h }: Area, from: number, to: number) {
    this.lasts(to);
    this.over.push(`<rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="2" class="while l-now" data-at="${n(from)}" data-to="${n(to)}"/>`);
  }

  /** Checks the drawing and returns it as SVG. */
  svg(height: number, alt: string, name: string) {
    const { labels, boxes, strokes, problems, W } = this, sheet = { x: 0, y: 0, w: W, h: height };
    const meet = (a: Span, b: Span) => a.from < b.to && b.from < a.to; // parts that are never on the sheet together can't clash
    for (const label of labels) {
      if (!inside(label, sheet, 0.5)) problems.push(`"${label.text}" runs off the sheet (x ${n(label.x)} to ${n(label.x + label.w)} of ${W}, y ${n(label.y)} to ${n(label.y + label.h)} of ${n(height)})`);
      // A label may stand in a box or beside it, but not across its edge.
      for (const box of boxes) if (meet(label, box) && touch(label, box, 1) && !inside(label, box, 0.5)) problems.push(`"${label.text}" crosses the edge of the box at ${n(box.x)}, ${n(box.y)}`);
      for (const stroke of strokes) if (meet(label, stroke) && touch(label, stroke, 0.5)) problems.push(`"${label.text}" has a line through it at ${n(stroke.x)}, ${n(stroke.y)}`);
    }
    labels.forEach((a, i) => { for (const b of labels.slice(i + 1)) if (meet(a, b) && touch(a, b, 0.5)) problems.push(`"${a.text}" overlaps "${b.text}"`); });
    for (const { points, from, to, ...area } of this.movers) points.slice(1).forEach(([bx, by], i) => {
      const [ax, ay] = points[i], steps = Math.ceil(Math.hypot(bx - ax, by - ay) / 4);
      for (let k = 0; k <= steps; k++) {
        const here = { ...area, x: area.x + ax + ((bx - ax) * k) / steps, y: area.y + ay + ((by - ay) * k) / steps };
        for (const label of labels) if (meet(label, { from, to }) && touch(label, here, 1)) problems.push(`what moves at ${n(from)} s runs over "${label.text}"`);
        if (!inside(here, sheet, 8)) problems.push(`what moves at ${n(from)} s leaves the sheet near ${n(here.x)}, ${n(here.y)}`);
      }
    });
    for (const box of boxes) if (!inside(box, sheet, 0.5)) problems.push(`the box at ${n(box.x)}, ${n(box.y)} runs off the sheet`);
    if (problems.length) throw new Error(`The ${this.narrow ? 'narrow' : 'wide'} drawing "${name}" needs work:\n- ${[...new Set(problems)].join('\n- ')}`);
    return `<svg class="${this.narrow ? 'narrow' : 'wide'}" viewBox="0 0 ${W} ${n(height)}" width="${W}" height="${n(height)}" role="img" aria-label="${safe(alt)}"${this.seconds ? ` data-seconds="${n(this.seconds)}"` : ''}>${this.parts.join('')}${this.over.join('')}</svg>`;
  }
}

/** Draws a diagram for wide and for narrow figures. The page shows the one that fits. */
export function render(drawing: Drawing, name: string) {
  let seconds = 0;
  const pictures = [false, true].map(narrow => {
    const sheet = new Sheet(narrow, name), svg = sheet.svg(drawing.draw(sheet), drawing.alt, name);
    seconds = Math.max(seconds, sheet.seconds);
    return svg;
  }).join('');
  if (!seconds) return `<div class="drawing">${pictures}</div>`;
  return `<div class="drawing moving">${pictures}<div class="player"><button type="button">Play</button><input type="range" min="0" max="1000" step="any" value="1000" aria-label="Move through the animation"></div></div>`;
}
