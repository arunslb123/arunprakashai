import { readFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { measure, type Area, type Drawing, type Fill, type Point, type Sheet } from './kit.ts';

// The drawings of "PyTorch from zero, 3: how a model sees and reads".
// Blue is what goes in, violet is the model, its weights and what it carries along, amber is what is worked on now,
// green is a right answer and coral is blame, or what is wrong or lost.
// torch3.json holds a real test digit, the same digit with its squares mixed up, and what our trained network makes of it.

/** Several runs of one measurement: the mean, the lowest and the highest. */
type Runs = [mean: number, low: number, high: number];
const DATA = JSON.parse(readFileSync(new URL('./torch3.json', import.meta.url), 'utf8')) as {
  seven: string; mixed: string; first: string[]; firstSmall: string[]; second: string[]; secondSmall: string[]; scores: number[]; shares: number[];
  shapes: { numbers: number[][][]; notes: number[][][] };
  last: { name: string; size: number; countries: string[]; shares: number[]; notes: number[][] };
  // measured later than the rest, by experiments/pytorch-from-zero-3
  deeper?: { depths: number[]; runs: Record<'train_without' | 'train_with' | 'test_without' | 'test_with', Runs[]> };
  towns?: { name: string; share: Runs; weights: number }[];
  padding?: { kind: string; column: Runs[]; letter: Runs[] };
};

const round = (value: number) => Math.round(value * 100) / 100;
/** A number the way it is written on paper: −0.76, 1, 0.70. */
const said = (value: number) => (Math.abs(value - Math.round(value)) < 0.005 ? String(Math.round(value) || 0) : value.toFixed(2)).replace('-', '−');

/* --- pictures made of squares --- */

/** The colours of --ink, --violet, --blue and --amber, for pictures that are embedded and can't read the style sheet. */
const INK = { ink: 0x14204a, violet: 0x6a4fd8 };
const CRC = Array.from({ length: 256 }, (_, i) => { for (let k = 0; k < 8; k++) i = i & 1 ? 0xedb88320 ^ (i >>> 1) : i >>> 1; return i >>> 0; });
function chunk(type: string, body: Uint8Array) {
  const data = Buffer.concat([Buffer.from(type), body]), size = Buffer.alloc(4), sum = Buffer.alloc(4);
  size.writeUInt32BE(body.length);
  sum.writeUInt32BE((data.reduce((c, byte) => CRC[(c ^ byte) & 255] ^ (c >>> 8), 0xffffffff) ^ 0xffffffff) >>> 0);
  return Buffer.concat([size, data, sum]);
}
/** A picture as a very small PNG: 16 strengths of one colour, from nothing to full. `levels` has one letter, 0 to f, for each square. */
function png(levels: string, cols: number, colour: number) {
  const rows = levels.length / cols, wide = Math.ceil(cols / 2), pixels = Buffer.alloc(rows * (wide + 1)), head = Buffer.alloc(13);
  [...levels].forEach((level, i) => { const col = i % cols; pixels[Math.floor(i / cols) * (wide + 1) + 1 + (col >> 1)] |= parseInt(level, 16) << (col % 2 ? 0 : 4); });
  head.writeUInt32BE(cols, 0); head.writeUInt32BE(rows, 4); head.set([4, 3, 0, 0, 0], 8);
  const palette = Buffer.from(Array.from({ length: 16 }, () => [colour >> 16, (colour >> 8) & 255, colour & 255]).flat()), clear = Buffer.from(Array.from({ length: 16 }, (_, i) => i * 17));
  return `data:image/png;base64,${Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('PLTE', palette), chunk('tRNS', clear), chunk('IDAT', deflateSync(pixels, { level: 9 })), chunk('IEND', Buffer.alloc(0))]).toString('base64')}`;
}
/** Puts such a picture on the sheet, on white paper with a hairline around it. */
function picture(s: Sheet, levels: string, x: number, y: number, size: number, { cols = 28, colour = INK.ink, fill = 'white' as Fill } = {}) {
  const box = s.box(x, y, size, size, { fill, radius: 0 });
  s.raw(`<image x="${round(x)}" y="${round(y)}" width="${round(size)}" height="${round(size)}" href="${png(levels, cols, colour)}" style="image-rendering:pixelated"/>`);
  return box;
}

/* --- tables of numbers, small enough to be written many times --- */

type Table = number[][];
/** One number for each cell. All of them are one text, which keeps a drawing with hundreds of numbers light. */
function numbers(s: Sheet, x: number, y: number, [w, h]: [number, number], table: Table, { size = 14, weight = 500, tone = '', show = (v: number) => said(v), only = (_: number): boolean => true, also = [] as [x: number, y: number, table: Table][] } = {}) {
  const signs: string[] = [], xs: number[] = [], ys: number[] = [];
  for (const [left0, top, one] of [[x, y, table] as const, ...also]) one.forEach((row, j) => row.forEach((value, i) => {
    if (!only(value)) return;
    // each letter gets a place of its own
    const text = [...show(value)], letter = (c: string) => size * (c === '.' ? 0.27 : c === '−' ? 0.6 : c === '1' ? 0.42 : 0.62), wide = text.reduce((sum, c) => sum + letter(c), 0);
    let left = left0 + i * w + (w - wide) / 2;
    for (const c of text) { signs.push(c); xs.push(Math.round((left + letter(c) / 2) * 10) / 10); ys.push(Math.round(top + j * h + h / 2 + size * 0.35)); left += letter(c); }
  }));
  if (signs.length) s.raw(`<text${tone ? ` class="t-${tone}"` : ''} text-anchor="middle" font-size="${size}" font-weight="${weight}" x="${xs.join(' ')}" y="${ys.join(' ')}">${signs.join('')}</text>`);
}
/** The cells of a table that a test picks, as one shape. */
function paint(s: Sheet, x: number, y: number, [w, h]: [number, number], table: Table, fill: Fill, only: (value: number, col: number, row: number) => boolean, opacity = 1) {
  const d = table.flatMap((row, j) => row.map((value, i) => (only(value, i, j) ? `M${round(x + i * w)} ${round(y + j * h)}h${w}v${h}h${-w}z` : ''))).join('');
  if (d) s.raw(`<path d="${d}" class="f-${fill}"${opacity < 1 ? ` fill-opacity="${round(opacity)}"` : ''}/>`);
}
/** White cells with lines between them, for a table that covers another one. */
function clear(s: Sheet, x: number, y: number, [w, h]: [number, number], table: Table) {
  const cols = table[0].length, rows = table.length, across = Array.from({ length: rows - 1 }, (_, j) => `M${round(x)} ${round(y + (j + 1) * h)}h${cols * w}`), down = Array.from({ length: cols - 1 }, (_, i) => `M${round(x + (i + 1) * w)} ${round(y)}v${rows * h}`);
  s.raw(`<path d="M${round(x)} ${round(y)}h${cols * w}v${rows * h}h${-cols * w}z${across.join('')}${down.join('')}" class="f-white"/>`);
}
/** A table: white cells, coloured where `fills` says so, with its numbers. */
function table(s: Sheet, x: number, y: number, cell: number | [number, number], rows: Table, fills: [Fill, (value: number, col: number, row: number) => boolean, number?][] = [], options: Parameters<typeof numbers>[5] = {}) {
  const size = typeof cell === 'number' ? [cell, cell] as [number, number] : cell, area = { x, y, w: size[0] * rows[0].length, h: size[1] * rows.length };
  s.box(area.x, area.y, area.w, area.h, { fill: 'white', radius: 0 });
  clear(s, x, y, size, rows);
  for (const [fill, only, opacity] of fills) paint(s, x, y, size, rows, fill, only, opacity);
  numbers(s, x, y, size, rows, options);
  return { ...area, cx: x + area.w / 2, cy: y + area.h / 2, right: x + area.w, bottom: y + area.h };
}
/** A strong frame, for a window on a picture. */
const frame = ({ x, y, w, h }: Area, colour = 'ink', width = 2) => `<rect x="${round(x)}" y="${round(y)}" width="${round(w)}" height="${round(h)}" rx="1.5" class="l-${colour}" style="fill:none;stroke-width:${width}"/>`;
const strong = (s: Sheet, area: Area, colour = 'ink', width = 2) => s.raw(frame(area, colour, width));
/** The same frame at one place after another: it rests, then slides on. It is hollow, so nothing it passes is covered. */
function stops(s: Sheet, places: { x: number; y: number; from: number }[], size: [number, number], end: number, slide = 0.3) {
  const part = (points: Point[], from: number, to: number) => s.raw(`<rect width="${round(size[0])}" height="${round(size[1])}" class="while l-now" data-at="${round(from)}" data-to="${round(to)}" data-path="${points.map(p => p.map(round).join(',')).join(' ')}"/>`);
  places.forEach(({ x, y, from }, i) => {
    const next = places[i + 1], leave = next ? next.from - slide : end;
    part([[x, y], [x, y]], from - 0.12, leave + 0.12);
    if (next) part([[x, y], [next.x, next.y]], leave, next.from);
  });
}

/** On the sheet between two moments, like s.only, but there at once: for numbers that change in place. Only for parts without labels. */
function snap(s: Sheet, from: number, to: number, draw: () => void) {
  s.raw(`<g class="while" data-at="${round(from)}" data-to="${round(to)}" data-path="0,0 0,0">`);
  draw();
  s.raw('</g>');
}

/* --- stacks of maps --- */

/** A stack of maps, seen from the front: one sheet for each map, `each` apart. Returns its corners. */
function sheets(s: Sheet, x: number, y: number, size: number, count: number, each: number, { fill = 'violet' as Fill, face = '' } = {}) {
  const deep = count * each, low = y + deep, right = x + size;
  const lines = Array.from({ length: count - 1 }, (_, i) => (i + 1) * each).filter((_, i) => each >= 2 || i % Math.ceil(2.5 / each) === 0);
  s.raw(`<path d="M${round(x)} ${round(low)}l${deep} ${-deep}h${size}v${size}l${-deep} ${deep}z" class="f-${fill}"/>`);
  s.raw(`<path d="${lines.map(d => `M${round(x + d)} ${round(low - d)}h${size}v${size}`).join('')}" style="stroke:var(--${fill === 'white' || fill === 'grey' ? 'grey' : fill}-line);stroke-width:0.6;fill:none"/>`);
  s.raw(`<rect x="${round(x)}" y="${round(low)}" width="${size}" height="${size}" class="f-white"/>`);
  s.raw(`<rect x="${round(x)}" y="${round(low)}" width="${size}" height="${size}" class="f-${fill}"${face ? ' fill-opacity="0"' : ' fill-opacity="0.55"'}/>`);
  if (face) s.raw(`<image x="${round(x)}" y="${round(low)}" width="${size}" height="${size}" href="${face}" style="image-rendering:pixelated"/>`);
  return { x, y, w: size + deep, h: size + deep, deep, front: { x, y: low, w: size, h: size }, left: [x, low + size / 2] as Point, right: [right + deep, y + size / 2] as Point, middle: y + (size + deep) / 2, bottom: low + size, cx: x + (size + deep) / 2 };
}

/* --- the small seven and its filter, the example of part 1 --- */

const SEVEN: Table = [[1, 1, 1, 1, 1], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]];
const FILTER: Table = [[1, 1, 1], [0, 0, 0], [-1, -1, -1]];
const cut = (from: Table, col: number, row: number) => FILTER.map((line, j) => line.map((_, i) => from[row + j]?.[col + i] ?? 0));
const times = (a: Table, b: Table) => a.map((row, j) => row.map((value, i) => value * b[j][i] || 0));
const sum = (a: Table) => a.flat().reduce((x, y) => x + y, 0);
/** The map: a sum for each place of the window. */
function convolve(from: Table, step = 1): Table {
  const count = Math.floor((from.length - 3) / step) + 1;
  return Array.from({ length: count }, (_, j) => Array.from({ length: count }, (_, i) => sum(times(cut(from, i * step, j * step), FILTER))));
}
const rimmed = (from: Table): Table => [from[0].map(() => 0), ...from, from[0].map(() => 0)].map(row => [0, ...row, 0]);
/** How a map is coloured: the bigger the number, the stronger the violet. Zero and less stay white. */
const strength: [Fill, (value: number) => boolean, number?][] = [['violet', v => v === 1, 0.3], ['violet', v => v === 2, 0.65], ['violet', v => v >= 3]];
const inked: [Fill, (value: number) => boolean][] = [['blue', v => v === 1]];

export const shuffled: Drawing = {
  alt: `Two pictures of 28 by 28 squares. The left one is a handwritten 7. The right one has the same 784 squares, each in a new place, and looks like scattered dust. Lines follow three of the squares from the 7 to their new places.`,
  draw(s) {
    const size = s.pick(252, 140), top = 26, right = s.W - size, c = size / 28;
    s.text(0, 8, 'A handwritten 7', { anchor: 'start', weight: 600, size: 13.5 });
    s.text(right, 8, s.pick('The same 784 squares, shuffled', 'The same, shuffled'), { anchor: 'start', weight: 600, size: 13.5 });
    picture(s, DATA.seven, 0, top, size);
    picture(s, DATA.mixed, right, top, size);
    // three of the squares, and where they go: row and column before and after
    for (const [[row, col], [low, side]] of [[[11, 19], [19, 1]], [[16, 16], [9, 4]], [[24, 12], [16, 2]]]) {
      const from: Area = { x: col * c, y: top + row * c, w: c, h: c }, to: Area = { x: right + side * c, y: top + low * c, w: c, h: c };
      s.arrow([[from.x + c + 2, from.y + c / 2], [to.x - 3, to.y + c / 2]], { tone: 'amber' });
      for (const area of [from, to]) strong(s, area, 'amber', s.pick(2.5, 2));
    }
    return top + size + 2;
  },
};

export const slide: Drawing = {
  alt: 'A small 7 on five by five squares, 1 for ink and 0 for paper. A window of three by three squares stands on it, one step to the right of the top left corner. Its nine squares, 1 1 1, 0 0 0, 0 0 1, are multiplied with the nine weights of the filter, 1 1 1, 0 0 0, minus 1 minus 1 minus 1. The products add up to 1 plus 1 plus 1 minus 1, which is 2, and 2 is written into the map. The complete map is 3 2 2, minus 1 minus 1 0, minus 1 0 0.',
  draw(s) {
    const p = s.pick(29, 26), c = s.pick(32, 26), m = 34, map = convolve(SEVEN), mid = 24 + 2.5 * p, wide = 3 * c, first = 5 * p + 34;
    const X = { pic: 0, win: s.pick(first, 0), fil: s.pick(first + wide + 24, 117), pro: s.pick(first + 2 * (wide + 24), 234), map: s.W - 3 * m };
    const Y = { pic: 24, eq: s.pick(mid - wide / 2, 204), map: s.pick(mid - 1.5 * m, 24) }, eq = Y.eq + wide / 2, under = s.pick(24 + 5 * p + 16, Y.eq + wide + 15);
    const head = (x: number, y: number, name: string, anchor: 'start' | 'middle' = 'middle') => s.text(x, y, name, { weight: 600, size: 13.5, anchor });
    const small = (x: number, y: number, words: string, anchor: 'start' | 'middle' | 'end' = 'middle') => s.text(x, y, words, { size: 12.5, tone: 'soft', anchor });
    head(X.pic + s.pick(2.5 * p, 0), 8, 'The picture', s.pick('middle', 'start'));
    table(s, X.pic, Y.pic, p, SEVEN, inked);
    head(X.map + 1.5 * m, 8, 'The map');
    table(s, X.map, Y.map, m, map, [], { only: () => false });
    const heads: [number, string, string, 'start' | 'middle'][] = [[X.win + s.pick(wide / 2, 0), 'In the window', '9 squares', s.pick('middle', 'start')], [X.fil + wide / 2, 'The filter', '9 weights', 'middle'], [X.pro + wide / 2, 'Multiplied', '9 products', 'middle']];
    for (const [x, name, what, anchor] of heads) {
      head(x, s.pick(8, under), name, anchor);
      small(x, s.pick(Y.eq - 13, under + 18), what, anchor);
    }
    table(s, X.fil, Y.eq, c, FILTER, [['violet', v => v > 0], ['grey', v => v < 0]]);
    s.text(X.fil - s.pick(12, 19.5), eq, '×', { size: 18 });
    s.text(X.pro - s.pick(12, 19.5), eq, '=', { size: 18 });
    for (const x of [X.win, X.pro]) table(s, x, Y.eq, c, FILTER, [], { only: () => false });
    if (s.narrow) {
      s.arrow([[39, Y.pic + 5 * p + 6], [39, Y.eq - 7]], { tone: 'ink' });
      s.arrow([[285, Y.eq - 6], [285, Y.map + 3 * m + 7]], { tone: 'ink' });
      small(278, 151, 'added up', 'end');
      s.text(138, 48, '1 is ink,\n0 is paper', { size: 12.5, tone: 'soft', anchor: 'start' });
    } else {
      s.arrow([[5 * p + 6, mid], [X.win - 7, mid]], { tone: 'ink' });
      s.arrow([[X.pro + wide + 6, mid], [X.map - 7, mid]], { tone: 'ink' });
      small((X.pro + wide + X.map) / 2, mid - 14, 'add up');
      small(X.pic + 2.5 * p, under, '1 is ink, 0 is paper');
      small(X.map + 1.5 * m, under, '9 places, 9 sums');
    }
    // what is on the sheet while the window stands at one place: it stays until the next one has covered it
    const place = (col: number, row: number, from: number, to: number) => {
      const seen = cut(SEVEN, col, row), products = times(seen, FILTER), parts = products.flat().filter(v => v), total = said(map[row][col]), start = from === 0, still = to === Infinity;
      const during = (at: number, draw: () => void) => { if (still) s.at(at, draw); snap(s, at, still ? at + 0.5 : to + 0.12, draw); };
      const window = () => paint(s, X.win, Y.eq, [c, c], seen, 'blue', v => v === 1), product = () => paint(s, X.pro, Y.eq, [c, c], products, 'amber', v => v !== 0);
      if (start) {
        during(from, () => { window(); numbers(s, X.win, Y.eq, [c, c], seen); });
        during(from + 0.7, () => { product(); numbers(s, X.pro, Y.eq, [c, c], products); });
      } else during(from, () => { window(); product(); numbers(s, X.win, Y.eq, [c, c], seen, { also: [[X.pro, Y.eq, products]] }); });
      const line = parts.length > 1 ? `${parts.map((v, i) => `${i ? (v < 0 ? '− ' : '+ ') : v < 0 ? '−' : ''}1`).join(' ')} = ${total}` : `sum = ${total}`;
      const add = (draw: () => void) => (still ? s.at(from, draw) : s.only(from + (start ? 1.3 : 0), to, draw));
      add(() => s.text(...s.pick<Point>([X.pro + wide / 2, under], [278, 170]), line, { size: 14, weight: 600, anchor: s.pick('middle', 'end') }));
    };
    const spot = (col: number, row: number) => ({ x: X.map + col * m, y: Y.map + row * m, w: m, h: m });
    const order = Array.from({ length: 9 }, (_, i) => [i % 3, Math.floor(i / 3)] as const), at = (i: number) => (i ? 2.7 + (i - 1) * 0.6 : 0), again = at(8) + 0.9;
    order.forEach(([col, row], i) => {
      place(col, row, at(i), i < 8 ? at(i + 1) : again);
      s.at(at(i) + (i ? 0.05 : 1.7), () => {
        const { x, y } = spot(col, row), one = [[map[row][col]]];
        for (const [fill, only, opacity] of strength) paint(s, x, y, [m, m], one, fill, only, opacity);
        numbers(s, x, y, [m, m], one, { size: 15, weight: 600 });
      });
    });
    const back = [...order, [1, 0] as const], when = (i: number) => (i < 9 ? at(i) : again);
    place(1, 0, again, Infinity); // and one place to look at in peace
    s.at(again, () => { strong(s, { x: X.pic + p, y: Y.pic, w: 3 * p, h: 3 * p }); strong(s, spot(1, 0)); });
    stops(s, back.map(([col, row], i) => ({ x: X.pic + col * p, y: Y.pic + row * p, from: when(i) })), [3 * p, 3 * p], again + 0.5, 0.28);
    stops(s, back.map(([col, row], i) => ({ ...spot(col, row), from: when(i) })), [m, m], again + 0.5, 0.28);
    strong(s, { x: X.win, y: Y.eq, w: wide, h: wide });
    return under + s.pick(12, 27);
  },
};

export const rim: Drawing = {
  alt: 'The small 7, five squares wide, three times. A dot marks each place where the middle of a three by three window can stand. Without a rim there are three by three places, so the map is three wide. With a rim of zeros around the picture there are five by five, so the map stays five wide. With the rim and steps of two there are three by three again.',
  draw(s) {
    const k = s.pick(20, 17), m = s.pick(20, 20), pitch = s.pick(251, 226), box = 7 * k;
    let bottom = 0;
    const cases: [name: string, code: string, pad: number, step: number][] = [['No rim', 'padding=0', 0, 1], ['A rim of zeros', 'padding=1', 1, 1], ['A rim, and steps of two', 'padding=1, stride=2', 1, 2]];
    cases.forEach(([name, code, pad, step], i) => {
      const x = s.pick(i * pitch + 14, 0), y = s.pick(0, i ? 34 * 0 + i * pitch - 34 : 0), from = pad ? rimmed(SEVEN) : SEVEN, map = convolve(from, step), n = map.length;
      const px = x + (pad ? 0 : k), py = y + 46 + (pad ? 0 : s.pick(k, 0)), c = [k, k] as [number, number];
      s.text(x, y + 8, name, { anchor: 'start', weight: 600, size: 13.5 });
      s.text(x, y + 28, code, { anchor: 'start', size: 12.5, tone: 'soft', mono: true });
      s.box(px, py, from.length * k, from.length * k, { radius: 0 });
      clear(s, px, py, c, from);
      if (pad) { const edge = (_: number, col: number, row: number) => !col || !row || col === 6 || row === 6; paint(s, px, py, c, from, 'grey', edge); numbers(s, px, py, c, from.map((row, b) => row.map((v, a) => (edge(v, a, b) ? 0 : NaN))), { size: 12, weight: 400, tone: 'soft', only: v => v === 0 }); }
      paint(s, px, py, c, from, 'blue', v => v === 1);
      const middle = (a: number, b: number): Point => [px + (1.5 + a * step) * k, py + (1.5 + b * step) * k];
      s.raw(`<path d="${map.flatMap((row, b) => row.map((_, a) => { const [cx, cy] = middle(a, b); return `M${cx - 2.75} ${cy}a2.75 2.75 0 1 0 5.5 0a2.75 2.75 0 1 0 -5.5 0`; })).join('')}" class="f-deep"/>`);
      strong(s, { x: px, y: py, w: 3 * k, h: 3 * k });
      // the map, and the rule with its numbers
      const mx = s.pick(x + (box - n * m) / 2, s.W - (5 + n) * m / 2), top = s.pick(y + 46 + box + 26 + (5 - n) * m / 2, y + 46 + (from.length * k - n * m) / 2), low = s.pick(y + 46 + box + 26 + 5 * m, y + 46 + from.length * k);
      if (s.narrow) s.arrow([[px + from.length * k + 8, py + (from.length * k) / 2], [mx - 8, py + (from.length * k) / 2]], { tone: 'ink' });
      else s.arrow([[x + box / 2, py + from.length * k + 6], [x + box / 2, top - 7]], { tone: 'ink' });
      table(s, mx, top, m, map, strength, { size: 13 });
      s.text(x + s.pick(box / 2, 0), low + 18, `(5 + 2 × ${pad} − 3) / ${step} + 1 = ${n}`, { size: 13.5, weight: 600, anchor: s.pick('middle', 'start') });
      s.text(x + s.pick(box / 2, 0), low + 38, `a row of 28 becomes ${Math.floor((28 + 2 * pad - 3) / step) + 1}`, { size: 12.5, tone: 'soft', anchor: s.pick('middle', 'start') });
      bottom = low + 46;
    });
    // what a dot is
    const x = s.pick(166, 6), y = bottom + s.pick(18, 22);
    s.dot(x, y, 2.75, 'deep');
    s.text(x + 11, y, s.pick('a place for the middle of the window. Each gives one number of the map.', 'a place for the middle of the window.\nEach gives one number of the map.'), { size: 13, anchor: 'start' });
    return y + s.pick(9, 26);
  },
};

/** The map of the code block “pool”. */
const SMALL: Table = [[1, 3, 0, 2], [4, 2, 1, 1], [0, 1, 5, 0], [2, 0, 3, 1]];
const pooled = (from: Table): Table => [0, 1].map(j => [0, 1].map(i => Math.max(from[2 * j][2 * i], from[2 * j][2 * i + 1], from[2 * j + 1][2 * i], from[2 * j + 1][2 * i + 1])));

export const pool: Drawing = {
  alt: 'A map of four by four numbers: 1 3 0 2, 4 2 1 1, 0 1 5 0, 2 0 3 1. It is cut into four blocks of two by two, and only the largest number of each block is kept: 4, 2, 2, 5. Beside it, the same map has moved one step to the right, with zeros coming in from the left. 14 of its 16 numbers are different now, but only one of the four that are kept: 4, 3, 2, 5.',
  draw(s) {
    const c = s.pick(32, 31), side = 4 * c, moved = SMALL.map(row => [0, ...row.slice(0, 3)]), small = [SMALL, moved].map(pooled);
    const differ = (a: Table, b: Table) => a.flat().filter((v, i) => v !== b.flat()[i]).length;
    const half = (map: Table, x: number, y: number, name: string, under: [string, string]) => {
      const best = pooled(map), chosen = new Set<string>(), gap = s.pick(58, 56), px = x + side + gap, py = y + 24 + c;
      s.text(x, y + 8, name, { anchor: 'start', weight: 600, size: 13.5 });
      map.forEach((row, j) => row.forEach((v, i) => { const block = `${i >> 1}${j >> 1}`; if (!chosen.has(block) && v === best[j >> 1][i >> 1]) { chosen.add(block); chosen.add(`${i},${j}`); } }));
      table(s, x, y + 24, c, map, [['amber', (_, i, j) => chosen.has(`${i},${j}`)]]);
      for (const [i, j] of [[0, 0], [1, 0], [0, 1], [1, 1]]) strong(s, { x: x + i * 2 * c, y: y + 24 + j * 2 * c, w: 2 * c, h: 2 * c }, 'ink', 2);
      s.arrow([[x + side + 8, y + 24 + side / 2], [px - 8, y + 24 + side / 2]], { tone: 'ink' });
      table(s, px, py, c, best, [['amber', () => true]]);
      strong(s, { x: px, y: py, w: 2 * c, h: 2 * c }, 'ink', 2);
      s.text(x + side / 2, y + 24 + side + 16, under[0], { size: 12.5, tone: 'soft' });
      s.text(px + c, y + 24 + side + 16, under[1], { size: 12.5, tone: 'soft' });
    };
    half(SMALL, 0, 0, 'A map, cut into four blocks', ['16 numbers', 'the largest of each 4']);
    const right = s.pick(s.W - side - 58 - 2 * c - 16, 0), low = s.pick(0, 24 + side + 50);
    half(moved, right, low, 'The same map, one step to the right', [`${differ(SMALL, moved)} of 16 are different`, `${differ(small[0], small[1])} of 4 is different`]);
    return low + 24 + side + 26;
  },
};

export const stack: Drawing = {
  alt: 'Two layers of filters. In the first layer one picture goes in, one sheet thick. So a filter is 3 by 3 by 1. It makes one map, and 16 filters make a stack of 16 maps. In the second layer those 16 maps go in. So a filter is 3 by 3 by 16, as deep as the stack. It still makes only one map, and 32 filters make 32 maps.',
  draw(s) {
    const each = s.pick(2.5, 2), cell = s.pick(14, 11), X = s.pick([0, 186, 338, 500], [0, 104, 0, 196]), row = s.pick([0, 226], [0, 204]);
    type Layer = { name: string; code: string; size: number; cols: number; into: number; out: number; face: string; made: string; spot: [number, number]; says: string[][] };
    const layers: Layer[] = [
      { name: 'First layer', code: 'nn.Conv2d(1, 16, 3, padding=1)', size: s.pick(76, 60), cols: 28, into: 1, out: 16, face: png(DATA.seven, 28, INK.ink), made: png(DATA.first[11], 28, INK.violet), spot: [14, 8], says: [['1 picture', '28 × 28'], ['one filter', '3 × 3 × 1', '9 + 1 weights'], ['one map', '28 × 28'], ['16 maps', 'from 16 filters', '160 weights']] },
      { name: 'Second layer', code: 'nn.Conv2d(16, 32, 3, padding=1)', size: s.pick(64, 50), cols: 14, into: 16, out: 32, face: png(DATA.firstSmall[11], 14, INK.violet), made: png(DATA.second[1], 14, INK.violet), spot: [7, 4], says: [['16 maps', '14 × 14'], ['one filter', '3 × 3 × 16', '144 + 1 weights'], ['one map', '14 × 14'], ['32 maps', 'from 32 filters', '4,640 weights']] },
    ];
    let bottom = 0;
    layers.forEach(({ name, code, size, cols, into, out, face, made, spot, says }, k) => {
      const y = row[k], front = y + 28 + out * each, line = front + size / 2, k3 = size / cols, low = front + size;
      const under = (x: number, w: number, lines: string[]) => lines.forEach((line, i) => s.text(x + w / 2, low + 15 + i * 17, line, i ? { size: 12.5, tone: 'soft' } : { size: 13, weight: 500 }));
      s.text(0, y + 8, name, { anchor: 'start', weight: 600, size: 13.5 });
      s.text(measure(name, 13.5, 600) + 10, y + 8, s.pick(code, code.slice(3)), { anchor: 'start', size: 12.5, tone: 'soft', mono: true });
      // what goes in, with the window, which goes through all of its sheets
      const deep = into * each;
      sheets(s, X[0], front - deep, size, into, each, { fill: k ? 'violet' : 'blue', face });
      const window: Area = { x: X[0] + spot[0] * k3, y: front + spot[1] * k3, w: 3 * k3, h: 3 * k3 };
      if (into > 1) s.raw(`<path d="${[[0, 0], [window.w, 0], [window.w, window.h]].map(([i, j]) => `M${round(window.x + i)} ${round(window.y + j)}l${deep} ${-deep}`).join('')}M${round(window.x + deep)} ${round(window.y - deep)}h${round(window.w)}v${round(window.h)}" class="l-amber dash"/>`);
      strong(s, window, 'amber', 2.5);
      under(X[0], size, says[0]);
      // one filter, as deep as what goes in
      const f = 3 * cell, fy = line - f / 2;
      sheets(s, X[1], fy - deep, f, into, each);
      s.raw(`<path d="M${X[1] + cell} ${fy}v${f}M${X[1] + 2 * cell} ${fy}v${f}M${X[1]} ${fy + cell}h${f}M${X[1]} ${fy + 2 * cell}h${f}" class="l-violet"/>`);
      under(X[1], f, says[1]);
      s.arrow([[X[0] + size + deep + 7, line], [X[1] - 7, line]], { tone: 'ink' });
      let from = X[1] + f + deep + 7;
      if (!s.narrow) {
        s.arrow([[from, line], [X[2] - 7, line]], { tone: 'ink' });
        sheets(s, X[2], front - each, size, 1, each, { face: made });
        s.raw(`<rect x="${round(X[2] + (spot[0] + 1) * k3 - 1)}" y="${round(front + (spot[1] + 1) * k3 - 1)}" width="${round(Math.max(k3 + 2, 6))}" height="${round(Math.max(k3 + 2, 6))}" class="l-amber" style="fill:none;stroke-width:2"/>`);
        under(X[2], size, says[2]);
        from = X[2] + size + each + 7;
      }
      s.arrow([[from, line], [X[3] - 7, line]], { tone: 'ink' });
      sheets(s, X[3], front - out * each, size, out, each, { face: made });
      under(X[3], size, says[3]);
      bottom = low + 57;
    });
    return bottom;
  },
};

/** Many small maps, `cols` in a row. Each row is one picture, which keeps the drawing light, with a frame around each map. */
function album(s: Sheet, maps: string[], y: number, cols: number, space: number) {
  const n = Math.sqrt(maps[0].length), wide = cols * n + (cols - 1) * space, unit = s.W / wide, size = n * unit, pitch = (n + space) * unit;
  for (let r = 0; r < maps.length / cols; r++) {
    const row = maps.slice(r * cols, (r + 1) * cols), top = y + r * pitch;
    const levels = Array.from({ length: n }, (_, j) => row.map(map => map.slice(j * n, (j + 1) * n)).join('0'.repeat(space))).join('');
    s.raw(`<path d="${row.map((_, i) => `M${round(i * pitch)} ${round(top)}h${round(size)}v${round(size)}h${round(-size)}z`).join('')}" class="f-white"/>`);
    s.raw(`<image x="0" y="${round(top)}" width="${s.W}" height="${round(size)}" href="${png(levels, wide, INK.violet)}" preserveAspectRatio="none" style="image-rendering:pixelated"/>`);
  }
  return y + (maps.length / cols) * pitch - space * unit;
}

export const route: Drawing = {
  alt: 'A handwritten 7 on its way through the trained network, with what really comes out. The first layer makes 16 maps of 28 by 28, in which the whole 7 can still be read, each in its own way. Pooling halves them. The second layer makes 32 maps of 14 by 14. Some hold only the bar at the top of the 7, others only the long stroke, some nearly nothing. Pooling halves them again, and they are laid out as one row of 1,568 numbers. The last layer makes ten scores from them. The 7 has 13.2, by far the highest. The next best, the 3, has 0.6.',
  draw(s) {
    const beat = 1;
    let y = 0, step = 0;
    const show = (name: string, shape: string, note: string, draw: () => number) => {
      const top = y;
      s.text(0, y + 8, name, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(measure(name, 13.5, 600) + 10, y + 8, shape, { anchor: 'start', size: 12.5, tone: 'soft', mono: true });
      y += 23;
      if (step) s.at(step * beat, () => { y = draw(); }, { faint: true }); else y = draw();
      step++;
      if (note) s.text(s.pick(s.W, 0), s.pick(top + 8, y + 14), note, { anchor: s.pick('end', 'start'), size: 12.5, tone: 'soft' });
      y += note && s.narrow ? 38 : 20;
    };
    show('The picture', '[1, 28, 28]', '', () => { picture(s, DATA.seven, 0, y, 56); return y + 56; });
    show('16 maps', '[16, 28, 28]', 'then pooled to 14 × 14', () => album(s, DATA.first, y, s.pick(16, 8), 3));
    show('32 maps', '[32, 14, 14]', 'then pooled to 7 × 7', () => album(s, DATA.second, y, s.pick(16, 8), 2));
    show('In one row', '[1568]', '', () => { // every number of the small maps, map after map
      const levels = DATA.secondSmall.join('');
      s.raw(`<path d="M0 ${round(y)}h${s.W}v16h${-s.W}z" class="f-white"/><image x="0" y="${round(y)}" width="${s.W}" height="16" href="${png(levels, levels.length, INK.violet)}" preserveAspectRatio="none"/>`);
      return y + 16;
    });
    show('Ten scores', '[10]', '', () => {
      const w = s.W / s.pick(10, 5), best = DATA.scores.indexOf(Math.max(...DATA.scores));
      DATA.scores.forEach((score, digit) => {
        const x = (digit % s.pick(10, 5)) * w, top = y + Math.floor(digit / s.pick(10, 5)) * 52;
        s.box(x + 1.5, top, w - 3, 44, { fill: digit === best ? 'green' : 'white', label: String(digit), sub: score.toFixed(1).replace('-', '−'), size: 15 });
      });
      return y + s.pick(44, 96);
    });
    return y - 16;
  },
};

export const thin: Drawing = {
  alt: 'Above, a window of one pixel on three maps. At one place the three maps hold 2, 5 and 1. They are multiplied with the weights 1, 0 and minus 1, which gives 2, 0 and minus 1. The sum, 1, goes to the same place of one new map. Below, two ways from 32 maps to 64 maps. Straight there, with a five by five window, takes 10.0 million multiplications. First down to 8 maps with a one by one window, then the five by five window, takes 2.6 million.',
  draw(s) {
    // one place, through three maps
    const values = [2, 5, 1], weights = [1, 0, -1], k = s.pick(13, 12), side = 5 * k, pitch = side + s.pick(14, 12), top = 26, spot: [number, number] = [3, 1], w = s.pick(40, 34), h = 30;
    const X = { map: 0, number: s.pick(side + 26, side + 20), weight: 0, product: 0, sum: 0 };
    X.weight = X.number + w + s.pick(28, 22); X.product = X.weight + w + s.pick(28, 22);
    const sheet = (x: number, y: number, fill: Fill, value: number) => {
      s.box(x, y, side, side, { radius: 0 });
      clear(s, x, y, [k, k], Array.from({ length: 5 }, () => [0, 0, 0, 0, 0]));
      paint(s, x, y, [k, k], Array.from({ length: 5 }, () => [0, 0, 0, 0, 0]), fill, (_, i, j) => i === spot[0] && j === spot[1]);
      strong(s, { x: x + spot[0] * k, y: y + spot[1] * k, w: k, h: k }, 'ink', 1.75);
      return value;
    };
    s.text(0, 8, s.pick('One place, through three maps', 'One place in three maps'), { anchor: 'start', weight: 600, size: 13.5 });
    values.forEach((value, i) => {
      const y = top + i * pitch, line = y + (spot[1] + 0.5) * k, box = (x: number, fill: Fill, v: number) => s.box(x, line - h / 2, w, h, { fill, label: said(v), size: 15 });
      sheet(X.map, y, 'blue', value);
      s.arrow([[X.map + (spot[0] + 1) * k + 4, line], [X.number - 5, line]], { tone: 'ink' });
      box(X.number, 'blue', value);
      s.text((X.number + w + X.weight) / 2, line, '×', { size: 16 });
      box(X.weight, 'violet', weights[i]);
      s.text((X.weight + w + X.product) / 2, line, '=', { size: 16 });
      box(X.product, 'amber', value * weights[i]);
    });
    const first = top + 1.5 * k, last = first + 2 * pitch, end = X.product + w, mid = (first + last) / 2, join = end + 14;
    const below = last + 78; // the row of the new map on the narrow sheet
    for (const y of [first, mid, last]) s.line([[end + 4, y], [join, y]], { tone: 'ink' });
    s.line([[join, first], [join, s.pick(last, below)]], { tone: 'ink' });
    const result = (x: number, y: number) => s.box(x, y - h / 2, w, h, { fill: 'violet', label: '1', size: 15 });
    if (s.narrow) {
      s.arrow([[join, below], [end + 5, below]], { tone: 'ink' });
      result(X.product, below);
      sheet(X.map, below - 1.5 * k, 'violet', 1);
      s.arrow([[X.product - 6, below], [X.map + 4 * k + 5, below]], { tone: 'ink' });
      s.text(X.product - 14, below - 14, '2 + 0 − 1', { size: 14, weight: 500, anchor: 'end' });
      s.text(side + 14, below + 15, 'the same place\nin one new map', { size: 12.5, tone: 'soft', anchor: 'start' });
    } else {
      const x = join + 118;
      s.arrow([[join, mid], [x - 6, mid]], { tone: 'ink' });
      s.text((join + x) / 2, mid - 15, '2 + 0 − 1', { size: 14, weight: 500 });
      result(x, mid);
      sheet(x + w + 34, mid - 1.5 * k, 'violet', 1);
      s.arrow([[x + w + 6, mid], [x + w + 34 + spot[0] * k - 5, mid]], { tone: 'ink' });
      s.text(x + w + 34 + side + 14, mid - 9, 'the same place\nin one new map', { size: 13, anchor: 'start' });
    }
    s.text(X.number + w / 2, last + h / 2 + 16, 'number', { size: 12.5, tone: 'soft' });
    s.text(X.weight + w / 2, last + h / 2 + 16, 'weight', { size: 12.5, tone: 'soft' });
    s.text(X.product + w / 2, last + h / 2 + 16, 'product', { size: 12.5, tone: 'soft' });
    // what it is good for: fewer multiplications before a wide window
    const from = s.pick(top + 2 * pitch + side + 44, below + side + 26), size = 38, long = s.pick(230, 312), roads: [name: string, inner: boolean, count: number, fill: Fill][] = [['Straight there', false, 14 * 14 * 25 * 32 * 64, 'grey'], ['First made thin', true, 14 * 14 * (32 * 8 + 25 * 8 * 64), 'amber']];
    s.text(0, from, 'From 32 maps to 64 maps', { anchor: 'start', weight: 600, size: 13.5 });
    s.text(s.pick(182, s.W), from, 'one slice: 4 maps', { anchor: s.pick('start', 'end'), size: 12.5, tone: 'soft' });
    let bottom = 0;
    roads.forEach(([name, inner, count, fill], i) => {
      const y = from + 34 + i * s.pick(112, 180), line = y + 32 + size / 2, a = 0, b = s.pick(156, 116), c = s.pick(296, 224);
      const label = (x: number, n: number) => s.text(x, y + 32 + size + 13, `${n} maps`, { size: 12.5, tone: 'soft', anchor: 'start' });
      const road = (x: number, to: number, window: string) => s.arrow([[x + 7, line], [to - 7, line]], { tone: 'ink', label: window, size: 13 });
      sheets(s, a, y + 8, size, 8, 3, { fill: 'blue' }); label(a, 32);
      sheets(s, c, y - 16, size, 16, 3); label(c, 64);
      if (inner) { sheets(s, b, y + 26, size, 2, 3, { fill: 'amber' }); label(b, 8); road(a + size + 20, b, '1 × 1'); road(b + size + 6, c, '5 × 5'); } else road(a + size + 20, c, '5 × 5');
      const x = s.pick(s.W - long, 0), at = s.pick(line, y + 32 + size + 58), million = `${(count / 1e6).toFixed(1)} million`;
      s.box(x, at - 8, (long * count) / roads[0][2], 16, { fill, radius: 0 });
      s.text(x, at - 21, name, { size: 13, anchor: 'start', weight: 600 });
      s.text(x, at + 21, `${million} multiplications`, { size: 13, anchor: 'start' });
      bottom = Math.max(y + 32 + size + 22, at + 28);
    });
    return bottom;
  },
};

/** The four roads of our Inception block: what happens on each, and how many maps come out. */
const ROADS: { steps: [name: string, sub: string, model: boolean][]; maps: number }[] = [
  { steps: [['1 × 1', '', true]], maps: 8 },
  { steps: [['1 × 1', '', true], ['3 × 3', '', true]], maps: 16 },
  { steps: [['1 × 1', '', true], ['5 × 5', '', true]], maps: 8 },
  { steps: [['pool 3 × 3', '', false], ['1 × 1', '', true]], maps: 8 },
];

export const roads: Drawing = {
  alt: 'One stack of 32 maps takes four roads at the same time. The first is a window of 1 by 1 and makes 8 maps. The second is 1 by 1, then 3 by 3, and makes 16 maps. The third is 1 by 1, then 5 by 5, and makes 8. The fourth keeps the largest number in each 3 by 3 square, then 1 by 1, and makes 8. All maps have the same height and width, so they can be laid on one stack: 8 plus 16 plus 8 plus 8 is 40 maps.',
  draw(s) {
    const each = s.pick(2.5, 2), gap = 6, total = ROADS.reduce((n, road) => n + road.maps, 0);
    /** the four bundles, laid behind each other */
    const pile = (x: number, y: number, size: number) => {
      const deep = total * each + 3 * gap;
      let far = deep;
      for (const { maps } of [...ROADS].reverse()) { far -= maps * each; sheets(s, x + far, y + deep - far - maps * each, size, maps, each, { fill: 'amber' }); far -= gap; }
      return { deep, w: size + deep, h: size + deep };
    };
    if (s.narrow) {
      const pitch = 79, w = 72, size = 34, x = (i: number) => i * pitch, mid = (i: number) => x(i) + w / 2, inTop = 24, inDeep = 2 * IN_MAPS, tallest = 32, fork = inTop + inDeep + 62, first = fork + 22, second = first + 60, made = second + 62;
      s.text(0, 8, 'Four roads at the same time', { anchor: 'start', weight: 600, size: 13.5 });
      sheets(s, 156 - (44 + inDeep) / 2, inTop, 44, IN_MAPS, each, { fill: 'blue' });
      s.text(156 - (44 + inDeep) / 2 - 10, inTop + inDeep + 22, `${IN_MAPS} maps\ncome in`, { size: 12.5, tone: 'soft', anchor: 'end' });
      s.line([[156, inTop + inDeep + 44], [156, fork]], { tone: 'ink' });
      s.line([[mid(0), fork], [mid(3), fork]], { tone: 'ink' });
      ROADS.forEach(({ steps, maps }, i) => {
        s.arrow([[mid(i), fork], [mid(i), first - 5]], { tone: 'ink' });
        steps.forEach(([name, , model], k) => {
          const y = [first, second][steps.length === 1 ? 0 : k];
          s.box(x(i), y, w, 34, { fill: model ? 'violet' : 'white', label: name.replace('pool ', 'pool '), size: name.length > 6 ? 12.5 : 14 });
          if (k) s.arrow([[mid(i), first + 38], [mid(i), second - 5]], { tone: 'ink' });
        });
        s.arrow([[mid(i), (steps.length === 1 ? first : second) + 38], [mid(i), made - 5]], { tone: 'ink' });
        sheets(s, mid(i) - (size + maps * each) / 2, made + tallest - maps * each, size, maps, each);
        s.text(mid(i), made + tallest + size + 13, `${maps} maps`, { size: 12.5, tone: 'soft' });
      });
      const join = made + tallest + 73, low = join + 26, big = 64, deep = total * each + 3 * gap;
      s.line([[mid(0), join - 12], [mid(0), join], [mid(3), join], [mid(3), join - 12]], { tone: 'ink' });
      for (const i of [1, 2]) s.line([[mid(i), join - 12], [mid(i), join]], { tone: 'ink' });
      s.arrow([[156, join], [156, low - 5]], { tone: 'ink' });
      pile(156 - (big + deep) / 2, low, big);
      s.text(156, low + big + deep + 15, `${ROADS.map(road => road.maps).join(' + ')} = ${total} maps`, { size: 13.5, weight: 600 });
      return low + big + deep + 24;
    }
    const pitch = 94, h = 36, w = 78, size = 36, top = 30, X = { in: 0, fork: 124, one: 142, two: 240, made: 338, join: 430, out: 458 }, line = (i: number) => top + h / 2 + 8 + i * pitch, mid = (line(0) + line(3)) / 2;
    s.text(0, 8, 'Four roads at the same time', { anchor: 'start', weight: 600, size: 13.5 });
    const comes = sheets(s, X.in, mid - (44 + IN_MAPS * 2) / 2, 44, IN_MAPS, 2, { fill: 'blue' });
    s.text(X.in, comes.bottom + 15, `${IN_MAPS} maps come in`, { size: 12.5, tone: 'soft', anchor: 'start' });
    s.line([[X.in + comes.w + 3, mid], [X.fork, mid]], { tone: 'ink' });
    s.line([[X.fork, line(0)], [X.fork, line(3)]], { tone: 'ink' });
    s.line([[X.join, line(0)], [X.join, line(3)]], { tone: 'ink' });
    ROADS.forEach(({ steps, maps }, i) => {
      const y = line(i);
      s.arrow([[X.fork, y], [X.one - 6, y]], { tone: 'ink' });
      steps.forEach(([name, , model], k) => {
        s.box([X.one, X.two][k], y - h / 2, w, h, { fill: model ? 'violet' : 'white', label: name });
        if (k) s.arrow([[X.one + w + 6, y], [X.two - 6, y]], { tone: 'ink' });
      });
      s.arrow([[(steps.length === 1 ? X.one : X.two) + w + 6, y], [X.made - 6, y]], { tone: 'ink' });
      sheets(s, X.made, y - size / 2 - maps * each + 4, size, maps, each);
      s.line([[X.made + size + maps * each + 6, y], [X.join, y]], { tone: 'ink' });
      s.text(X.made + size / 2, y + size / 2 + 14, `${maps} maps`, { size: 12.5, tone: 'soft' });
    });
    const big = 84, deep = total * each + 3 * gap, y = mid - big / 2 - deep;
    s.arrow([[X.join, mid], [X.out - 6, mid]], { tone: 'ink' });
    pile(X.out, y, big);
    s.text(X.out, mid + big / 2 + 17, `${ROADS.map(road => road.maps).join(' + ')} = ${total} maps`, { size: 13.5, weight: 600, anchor: 'start' });
    s.text(X.out, mid + big / 2 + 36, 'on one stack', { size: 12.5, tone: 'soft', anchor: 'start' });
    return line(3) + size / 2 + 24;
  },
};
/** How many maps go into the block. */
const IN_MAPS = 32;

export const shortcut: Drawing = {
  alt: 'The same block twice, once alone and once with a shortcut around it. The number 5 comes in. The block multiplies by 0.1. Alone, only 0.5 comes out. With the shortcut, the 5 also goes around the block and is added again, so 5.5 comes out. Then the blame comes back, 2 in both cases. Alone, 0.2 of it gets through the block. With the shortcut, the plus hands the whole 2 to both roads. Over the shortcut it arrives as 2, through the block as 0.2, and together that is 2.2.',
  draw(s) {
    // along: how far from the start. beside: how far from the middle line. The narrow sheet is the wide one, turned.
    const A = s.pick({ in: 0, fork: 150, block: 232, plus: 476, out: 616 }, { in: 24, fork: 106, block: 150, plus: 258, out: 316 });
    const size = { box: s.pick(56, 30), block: s.pick(130, 44) }, back = s.pick(15, 25), over = s.pick(-62, 88), inner = s.pick(-48, 102), beat = { fro: 3.4 };
    const lane = (middle: number, name: string, joined: boolean) => {
      const at = (along: number, beside: number): Point => (s.narrow ? [middle + beside, along] : [along, middle + beside]);
      const box = (along: number, long: number, wide: number, options: object) => { const [x, y] = at(along, -wide / 2); return s.box(x, y, s.pick(long, wide), s.pick(wide, long), options); };
      const forth = (from: number, to: number, label?: string, time = 0) => {
        s.arrow([at(from, 0), at(to, 0)], { tone: 'ink' });
        if (label) s.at(time, () => s.text(...at((from + to) / 2, s.pick(-14, -10)), label, { size: 14, weight: 500, anchor: s.pick('middle', 'end') }), { faint: true });
      };
      /** the blame of one stretch: its road beside the line, and when it has arrived, its size in a small box */
      const fro = (road: Point[], [x, y]: Point, size: string, start: number, seconds: number) => {
        const w = measure(size, 13, 600) + 14, [[ax, ay], [bx, by]] = road.slice(-2), turn = Math.atan2(by - ay, bx - ax), wing = (by2: number) => `${round(bx + 6 * Math.cos(turn + by2))} ${round(by + 6 * Math.sin(turn + by2))}`;
        s.at(start, () => s.raw(`<path d="M${road.map(p => p.map(round).join(' ')).join('L')}M${wing(2.6)}L${round(bx)} ${round(by)}L${wing(-2.6)}" class="l-coral"/>`));
        s.move(road, { at: start, seconds, draw: () => s.box(-6, -6, 12, 12, { fill: 'coral' }) });
        s.at(start + seconds, () => s.box(x - w / 2, y - 10.5, w, 21, { fill: 'coral', label: size, size: 13, weight: 600 }));
      };
      const straight = (from: number, to: number, size: string, start: number, seconds: number) => fro([at(from, back), at(to, back)], at((from + to) / 2, back), size, start, seconds);
      const sumOf = (along: number, beside: number, words: string, time: number) => s.at(time, () => s.text(...at(along, beside), words, { size: 12.5, tone: 'soft', anchor: s.pick('middle', 'start') }), { faint: time < beat.fro });
      const go = (points: Point[], time: number, seconds: number) => s.move(points, { at: time, seconds });
      s.text(s.pick(0, middle - s.pick(0, 48)), s.pick(middle - (joined ? 98 : 44), 8), name, { anchor: 'start', weight: 600, size: 13.5 });
      const end = A.in + size.box, block = { from: A.block, to: A.block + size.block }, plus = { from: A.plus - 11, to: A.plus + 11 };
      box(A.in, size.box, s.pick(44, 60), { fill: 'blue', label: '5', size: 15 });
      const made = box(block.from, size.block, s.pick(48, 96), { fill: 'violet', label: 'block', sub: '× 0.1' });
      s.at(joined ? 2.7 : 2.3, () => box(A.out, size.box, s.pick(44, 60), { fill: 'green', label: joined ? '5.5' : '0.5', size: 15 }), { faint: true });
      s.lit(made, 0.9, 1.6);
      s.lit(made, beat.fro + 1, beat.fro + 1.7);
      if (joined) {
        s.line([at(end + 5, 0), at(A.fork, 0)], { tone: 'ink' });
        forth(A.fork, block.from - 6, '5', 0.5);
        forth(block.to + 5, plus.from - 5, '0.5', 1.8);
        forth(plus.to + 4, A.out - 6);
        s.arrow([at(A.fork, 0), at(A.fork, over), at(A.plus, over), at(A.plus, s.pick(-17, 17))], { tone: 'ink' });
        s.at(1, () => s.text(...at((A.fork + A.plus) / 2, over + s.pick(-14, -9)), '5', { size: 14, weight: 500, anchor: s.pick('middle', 'end') }), { faint: true });
        s.sign(...at(A.plus, 0), '+');
        go([at(end + 8, 0), at(A.fork, 0), at(block.from - 9, 0)], 0.2, 0.7);
        go([at(end + 8, 0), at(A.fork, 0), at(A.fork, over), at(A.plus, over), at(A.plus, s.pick(-20, 20))], 0.2, 2);
        go([at(block.to + 8, 0), at(plus.from - 9, 0)], 1.6, 0.6);
        go([at(plus.to + 8, 0), at(A.out - 9, 0)], 2.3, 0.45);
        sumOf(A.out + size.box / 2, s.pick(-33, 38), '5 + 0.5', 2.7);
        // back again
        const go2 = beat.fro + 0.5, there = go2 + 1.8;
        straight(A.out - 6, plus.to + 3, '2', beat.fro, 0.5);
        straight(plus.from - 3, block.to + 4, '2', go2, 0.5);
        straight(block.from - 5, A.fork + s.pick(4, -4), '0.2', go2 + 1.2, 0.6);
        const [near, far] = s.pick([A.fork + 12, A.plus - 12], [A.fork - 9, A.plus + 13]);
        fro(s.pick([at(far, -17), at(far, inner), at(near, inner), at(near, -5)], [at(far, back + 5), at(far, inner), at(near, inner), at(near, back + 6)]), at((A.fork + A.plus) / 2, inner), '2', go2, 1.8);
        straight(A.fork - s.pick(4, 14), end + 4, '2.2', there, 0.5);
        sumOf(s.pick((end + A.fork) / 2, (end + A.fork) / 2 - 9), s.pick(back + 22, back + 22), '2 + 0.2', there + 0.5);
      } else {
        forth(end + 5, block.from - 6);
        forth(block.to + 5, A.out - 6);
        go([at(end + 8, 0), at(block.from - 9, 0)], 0.2, 0.7);
        go([at(block.to + 8, 0), at(A.out - 9, 0)], 1.6, 0.7);
        sumOf(A.out + size.box / 2, s.pick(-33, 38), '5 × 0.1', 2.3);
        straight(A.out - 6, block.to + 4, '2', beat.fro, 1);
        straight(block.from - 5, end + 4, '0.2', beat.fro + 1.7, 1.1);
        sumOf((block.from + end) / 2, back + 22, '2 × 0.1', beat.fro + 2.8);
      }
    };
    lane(s.pick(54, 48), 'The block alone', false);
    lane(s.pick(216, 196), 'With a shortcut', true);
    s.key(s.pick(s.W - 182, 0), s.pick(118, A.out + 52), [['coral', 'the blame, on its way back']]);
    return s.pick(262, A.out + 60);
  },
};

/* --- a cell with a note of two numbers, the example of part 3 --- */

// The weights of the code blocks “note_by_hand” and “rnn_same”: what each letter adds, and what the old note is multiplied with.
const FROM_LETTER: Record<string, [number, number]> = { m: [1, 0], i: [0, 1], s: [-1, 0], p: [0, -1] };
const FROM_NOTE: Table = [[0.5, -0.5], [0.5, 0.5]];
type Step = { letter: string; before: [number, number]; add: [number, number]; old: [number, number]; sum: [number, number]; note: [number, number] };
function read(word: string) {
  let note: [number, number] = [0, 0];
  return [...word].map((letter): Step => {
    const add = FROM_LETTER[letter], old = FROM_NOTE.map(row => row[0] * note[0] + row[1] * note[1]) as [number, number], total: [number, number] = [add[0] + old[0], add[1] + old[1]];
    const before = note;
    note = total.map(Math.tanh) as [number, number];
    return { letter, before, add, old, sum: total, note };
  });
}
/** A note of two numbers, one above the other. The bigger the number, the stronger the violet. */
function note(s: Sheet, x: number, y: number, w: number, h: number, values: number[], size = 13) {
  const rows = values.map(v => [v]);
  values.forEach((v, i) => paint(s, x, y + i * h, [w, h], [[v]], 'violet', () => true, 0.08 + 0.46 * (v + 1)));
  numbers(s, x, y, [w, h], rows, { size });
}

export const cell: Drawing = {
  alt: (() => {
    const steps = read('miss'), say = (pair: number[]) => pair.map(v => said(v).replace('−', 'minus ')).join(' and '), [m, i, first, second] = steps;
    return `Above, one cell as a loop. A letter goes in from below, the cell writes a note of two numbers, and the note goes round and back into the cell for the next letter. Beside it, the sum for the last letter of m i s s. The old note is ${say(second.before)}. From it come ${say(second.old)}, from the letter s come ${say(second.add)}, added up ${say(second.sum)}, after the bend ${say(second.note)}. Below, the same loop written out letter by letter. The blank note is 0 and 0. After m it is ${say(m.note)}, after i ${say(i.note)}, after the first s ${say(first.note)}, and after the second s ${say(second.note)}. The letter is the same, the note is not. Over each note stands the letter that comes next: i, s, s, i.`;
  })(),
  draw(s) {
    const steps = read('miss'), beat = 2, last = steps.length - 1;
    const bold = (x: number, y: number, words: string) => s.text(x, y, words, { anchor: 'start', weight: 600, size: 13.5 });
    /** something that is new in each round, and stays after the last one */
    const each = (from: number, stay: number, draw: (step: Step, i: number) => void, labels = false) => steps.forEach((step, i) => {
      const start = i * beat + from, end = (i + 1) * beat + stay, now = () => draw(step, i);
      if (i === last) s.at(start, now);
      else if (labels) s.only(start, end, now);
      else snap(s, start, end, now);
    });
    // the loop
    const c = { x: s.pick(92, 96), y: s.pick(62, 60), w: s.pick(112, 92), h: 56 }, line = c.y + c.h / 2, n = { x: s.pick(248, 220), w: s.pick(56, 52), h: 26 }, L = { left: s.pick(56, 62), right: s.pick(330, 292), top: 38 };
    const mid = c.x + c.w / 2, low = c.y + c.h + 40;
    bold(0, 8, 'The loop');
    s.text((L.left + L.right) / 2, L.top - 13, 'the old note goes back in', { size: 12.5, tone: 'soft' });
    s.arrow([[n.x + n.w + 5, line], [L.right, line], [L.right, L.top], [L.left, L.top], [L.left, line], [c.x - 6, line]], { tone: 'ink' });
    const machine = s.box(c.x, c.y, c.w, c.h, { fill: 'violet', label: 'cell', sub: s.pick('always the same', 'the same') });
    s.arrow([[c.x + c.w + 5, line], [n.x - 6, line]], { tone: 'ink' });
    s.arrow([[mid, low - 5], [mid, c.y + c.h + 6]], { tone: 'ink' });
    table(s, n.x, line - n.h, [n.w, n.h], [[0], [0]], [], { only: () => false });
    snap(s, 0, 1.42, () => note(s, n.x, line - n.h, n.w, n.h, [0, 0], 14));
    each(1.3, 1.42, step => note(s, n.x, line - n.h, n.w, n.h, step.note, 14));
    s.text(n.x + n.w / 2, line + n.h + 13, 'the note', { size: 12.5, tone: 'soft' });
    s.box(mid - 20, low, 40, 32, { fill: 'blue' });
    each(0, 0, step => s.text(mid, low + 16, step.letter, { size: 16, weight: 500 }), true);
    s.text(mid - 30, low + 16, 'a letter', { size: 12.5, tone: 'soft', anchor: 'end' });
    // the sum
    const T = { x: s.pick(380, 0), y: s.pick(0, low + 58), num: s.pick(536, 176), w: 68, h: 27, pitch: 33 }, rows: [string, keyof Step, Fill][] = [['the old note', 'before', 'violet'], ['from the old note*', 'old', 'violet'], ['from the letter', 'add', 'blue'], ['added up', 'sum', 'amber'], ['after the bend', 'note', 'violet']], end = rows.length - 1;
    bold(T.x, T.y + 8, 'What the cell does with this letter');
    s.text(T.num + T.w / 2, T.y + 31, 'first', { size: 12.5, tone: 'soft' });
    s.text(T.num + T.w * 1.5, T.y + 31, 'second', { size: 12.5, tone: 'soft' });
    rows.forEach(([name, key, fill], r) => {
      const y = T.y + 43 + r * T.pitch;
      s.text(T.x, y + T.h / 2, name, { size: 13.5, anchor: 'start', weight: r === end ? 600 : 400 });
      if (r) s.text(T.num - 14, y + T.h / 2, ['', '→', '+', '=', '→'][r], { size: 15 });
      table(s, T.num, y, [T.w, T.h], [[0, 0]], [], { only: () => false });
      each([0, 0.35, 0.6, 0.85, 1.1][r], 0.05, step => {
        const pair = [step[key] as number[]];
        if (!r || r === end) pair[0].forEach((v, i) => paint(s, T.num + i * T.w, y, [T.w, T.h], [[v]], 'violet', () => true, 0.08 + 0.46 * (v + 1)));
        else paint(s, T.num, y, [T.w, T.h], pair, fill, () => true, r === 1 ? 0.4 : 1);
        numbers(s, T.num, y, [T.w, T.h], pair, { size: 14 });
      });
    });
    ['* first: 0.5 × old first − 0.5 × old second', '* second: 0.5 × old first + 0.5 × old second'].forEach((line, i) => s.text(T.x, T.y + 43 + rows.length * T.pitch + 10 + i * 17, line, { size: 12.5, tone: 'soft', anchor: 'start' }));
    // the loop, written out
    const top = s.pick(low + 32 + 52, T.y + 43 + rows.length * T.pitch + 62), w = s.pick(52, 46), h = s.pick(24, 21), start = s.pick(48, 40), pitch = s.pick(156, 66), gap = s.pick(26, 20), first = start + gap;
    bold(0, top, 'The same loop, letter by letter');
    const noteY = top + s.pick(50, 48), cellY = s.pick(noteY + h - 24, noteY + 2 * h + 20), cellH = s.pick(48, 28), letterY = cellY + cellH + 24;
    s.box(0, noteY, start, 2 * h, { radius: 0 });
    note(s, 0, noteY, start, h, [0, 0]);
    s.text(0, noteY + 2 * h + 14, 'blank', { size: 12.5, tone: 'soft', anchor: 'start' });
    s.text(0, noteY - 18, s.pick('what comes next:', 'next:'), { size: 12.5, tone: 'soft', anchor: 'start' });
    const spot = (i: number) => ({ cell: first + i * pitch, note: s.pick(first + i * pitch + w + gap, first + i * pitch) });
    steps.forEach((step, i) => {
      const x = spot(i), middle = noteY + h, from = i ? spot(i - 1).note + w : start, time = i * beat;
      if (s.narrow) {
        s.arrow([[from + 3, middle], [from + 9, middle], [from + 9, cellY + cellH / 2], [x.cell - 3, cellY + cellH / 2]], { tone: 'ink' });
        s.arrow([[x.cell + w / 2, cellY - 4], [x.cell + w / 2, noteY + 2 * h + 5]], { tone: 'ink' });
      } else {
        s.arrow([[from + 4, middle], [x.cell - 5, middle]], { tone: 'ink' });
        s.arrow([[x.cell + w + 4, middle], [x.note - 5, middle]], { tone: 'ink' });
      }
      s.arrow([[x.cell + w / 2, letterY - 4], [x.cell + w / 2, cellY + cellH + 5]], { tone: 'ink' });
      s.box(x.cell, cellY, w, cellH, { fill: 'violet', label: 'cell', size: 13 });
      s.at(time, () => s.box(x.cell + w / 2 - 15, letterY, 30, 28, { fill: 'blue', label: step.letter, size: 15 }), { faint: true });
      s.box(x.note, noteY, w, 2 * h, { radius: 0 });
      s.at(time + 1.4, () => { note(s, x.note, noteY, w, h, step.note); s.box(x.note + w / 2 - 12, noteY - 29, 24, 22, { fill: 'green', label: 'issi'[i], size: 13.5 }); }, { faint: true });
      s.lit({ x: x.note, y: noteY, w, h: 2 * h }, time + 1.4, time + 2);
      // what goes round
      s.move([[n.x + n.w + 8, line], [L.right, line], [L.right, L.top], [L.left, L.top], [L.left, line], [c.x - 9, line]], { at: time + 0.05, seconds: 0.65 });
      s.move([[mid, low - 8], [mid, c.y + c.h + 9]], { at: time + 0.25, seconds: 0.45 });
      s.lit(machine, time + 0.7, time + 1.4);
    });
    const a = spot(2).cell, b = spot(3).note + w, under = letterY + 28 + 10;
    s.at(last * beat + 1.6, () => s.bracket(a, b, under, s.pick('the same letter, but not the same note', 'same letter,\nother note'), { below: true }), { faint: true });
    return under + s.pick(24, 40);
  },
};

export const shapes: Drawing = {
  alt: 'Two words, m i s s and i m p s, on their way through an RNN. First two lists of four letters: shape 2, 4. Then each letter is a row of three numbers, so each word is a table of four rows and three columns: shape 2, 4, 3. The RNN reads each table from top to bottom and writes a note of eight numbers after each row: all notes, shape 2, 4, 8. The last row of each table is the last note of that word: shape 1, 2, 8.',
  draw(s) {
    const words = ['miss', 'imps'], { numbers: given, notes } = DATA.shapes, h = s.pick(24, 20), wide = s.pick(24, 18), thin = s.pick(18, 11.5), note = 8 * thin, high = 4 * h;
    /** a table without its numbers: the darker, the bigger */
    const shade = (x: number, y: number, rows: Table, fill: Fill, from: number, to: number) => {
      const w = rows[0].length > 4 ? thin : wide;
      s.box(x, y, rows[0].length * w, rows.length * h, { radius: 0 });
      rows.forEach((row, j) => row.forEach((v, i) => paint(s, x + i * w, y + j * h, [w, h], [[v]], fill, () => true, Math.min(1, Math.max(0.06, (v - from) / (to - from))))));
    };
    const letters = (x: number, y: number, word: string) => [...word].forEach((letter, j) => s.box(x, y + j * h, s.pick(28, 22), h, { fill: 'blue', label: letter, size: s.pick(14, 13), radius: 0 }));
    /** the shape, and what each of its numbers counts */
    const shape = (x: number, y: number, name: string, size: string, counts: string[]) => {
      s.text(x, y, name, { anchor: 'start', weight: 600, size: 13.5 });
      s.text(x, y + 21, size, { anchor: 'start', weight: 600, size: 14, mono: true });
      counts.forEach((count, i) => s.text(x, y + 42 + i * 17, count, { anchor: 'start', size: 12.5, tone: 'soft' }));
    };
    const says = [['The letters', '[2, 4]', ['2 words', '4 letters each']], ['As numbers', '[2, 4, 3]', ['2 words', '4 letters each', '3 numbers a letter']], ['All notes', '[2, 4, 8]', ['2 words', '4 letters each', '8 numbers a note']], ['The last note', '[1, 2, 8]', ['1 layer', '2 words', '8 numbers a note']]] as const;
    if (s.narrow) {
      const X = [0, 114], text = 226, five = note, low = [0, high + 88, high + 88 + high + 40], center = (i: number) => X[i] + five / 2;
      words.forEach((word, i) => {
        letters(X[i] + 4, low[0], word);
        shade(X[i] + 32, low[0], given[i], 'blue', -2.2, 1.6);
        s.arrow([[center(i), high + 6], [center(i), high + 24]], { tone: 'ink' });
        s.box(X[i], high + 30, five, 28, { fill: 'violet', label: 'RNN' });
        s.arrow([[center(i), high + 64], [center(i), low[1] - 6]], { tone: 'ink' });
        shade(X[i], low[1], notes[i], 'violet', -1, 1);
        s.arrow([[X[i] + five + 9, low[1] + 4], [X[i] + five + 9, low[1] + high - 4]], { tone: 'violet' });
        strong(s, { x: X[i], y: low[1] + 3 * h, w: five, h });
        s.arrow([[center(i), low[1] + high + 6], [center(i), low[2] - 6]], { tone: 'ink' });
        shade(X[i], low[2], [notes[i][3]], 'violet', -1, 1);
        strong(s, { x: X[i], y: low[2], w: five, h });
      });
      shape(text, 8, says[0][0], says[0][1], []);
      shape(text, 56, says[1][0], says[1][1], []);
      shape(text, low[1] + 8, says[2][0], says[2][1], []);
      shape(text, low[2] - 12, says[3][0], says[3][1], []);
      // what the numbers count
      const y = low[2] + h + 30, lines = ['2 words', '4 letters in each word', '3 numbers for each letter', '8 numbers in each note', '1 layer'];
      ['2', '4', '3', '8', '1'].forEach((number, i) => s.text(4, y + i * 19, number, { size: 13.5, mono: true, weight: 600, anchor: 'start' }));
      lines.forEach((line, i) => s.text(24, y + i * 19, line.slice(2), { size: 13, anchor: 'start' }));
      return y + 4 * 19 + 10;
    }
    const gap = 26, Y = [0, high + gap], X = [0, 98, 306, 528], under = 2 * high + gap + 24;
    words.forEach((word, i) => {
      const y = Y[i], mid = y + high / 2;
      letters(X[0], y, word);
      s.arrow([[X[0] + 34, mid], [X[1] - 6, mid]], { tone: 'ink' });
      shade(X[1], y, given[i], 'blue', -2.2, 1.6);
      s.arrow([[X[1] + 3 * wide + 6, mid], [X[1] + 3 * wide + 30, mid]], { tone: 'ink' });
      s.box(X[1] + 3 * wide + 36, mid - 20, 52, 40, { fill: 'violet', label: 'RNN' });
      s.arrow([[X[1] + 3 * wide + 94, mid], [X[2] - 24, mid]], { tone: 'ink' });
      s.arrow([[X[2] - 11, y + 6], [X[2] - 11, y + high - 4]], { tone: 'violet' });
      shade(X[2], y, notes[i], 'violet', -1, 1);
      const last: Area = { x: X[2], y: y + 3 * h, w: note, h }, row = high + gap / 2 - h + i * h;
      strong(s, last);
      shade(X[3], row, [notes[i][3]], 'violet', -1, 1);
      s.arrow([[X[2] + note + 6, last.y + h / 2], [X[2] + note + 50, last.y + h / 2], [X[2] + note + 50, row + h / 2], [X[3] - 6, row + h / 2]], { tone: 'ink' });
      strong(s, { x: X[3], y: row, w: note, h });
    });
    says.forEach(([name, size, counts], i) => shape(X[i], under, name, size, [...counts]));
    return under + 84;
  },
};

export const ways: Drawing = {
  alt: 'Three ways to use a chain of cells. First, an answer for each letter: m, i, s, s go in, and after each letter comes the next one, i, s, s, i. Second, one answer at the end: the letters l, o, d, z go in, and after the last one comes Poland. Third, a text in and another text out: two cats goes in, then zwei Katzen comes out, one word at a time.',
  draw(s) {
    type Way = { name: string; what: string; into: string[]; out: string[]; w: number };
    const chains: Way[] = [
      { name: 'An answer for each letter', what: 'which letter comes next?', into: ['m', 'i', 's', 's'], out: ['i', 's', 's', 'i'], w: s.pick(32, 40) },
      { name: 'One answer at the end', what: 'which country is it in?', into: ['l', 'o', 'd', 'z'], out: ['', '', '', 'Poland'], w: s.pick(32, 40) },
      { name: 'A text in, another text out', what: 'the same in German?', into: ['two', 'cats', '', ''], out: ['', '', 'zwei', 'Katzen'], w: s.pick(34, 40) },
    ];
    const h = 30, height = 176, left = [0, s.pick(226, 0), s.pick(448, 0)];
    chains.forEach(({ name, what, into, out, w }, k) => {
      const x0 = left[k], y0 = s.pick(0, k * (height + 26)), gap = s.pick(k === 2 ? 24 : 20, 32), x = (i: number) => x0 + (k === 2 ? s.pick(4, 0) : 0) + i * (w + gap), up = y0 + 50, cells = up + h + 18, down = cells + h + 18;
      s.text(x0, y0 + 8, name, { anchor: 'start', weight: 600, size: 13.5 });
      s.text(x0, y0 + 27, what, { anchor: 'start', size: 12.5, tone: 'soft' });
      const label = (i: number, y: number, words: string, fill: Fill) => { const wide = Math.max(28, measure(words, 13.5, 500) + 14); s.box(x(i) + w / 2 - wide / 2, y, wide, h - 2, { fill, label: words, size: 13.5 }); };
      into.forEach((words, i) => {
        s.box(x(i), cells, w, h, { fill: 'violet' });
        if (i) s.arrow([[x(i - 1) + w + 3, cells + h / 2], [x(i) - 4, cells + h / 2]], { tone: 'ink' });
        if (words) { label(i, down, words, 'blue'); s.arrow([[x(i) + w / 2, down - 3], [x(i) + w / 2, cells + h + 4]], { tone: 'ink' }); }
        if (out[i]) { label(i, up, out[i], 'green'); s.arrow([[x(i) + w / 2, cells - 3], [x(i) + w / 2, up + h + 2]], { tone: 'ink' }); }
      });
    });
    return s.pick(height, 3 * height + 52);
  },
};

export const gate: Drawing = {
  alt: 'One number of a note, and its gate. The old number is 0.50 and the gate is 0.8, so 0.40 of it stays. The cell has worked out a new number, 0.90. Of that, 0.2 comes in, which is 0.18. The new note gets 0.40 plus 0.18, which is 0.58.',
  draw(s) {
    const w = s.pick(64, 56), h = 34, X = s.pick([118, 214, 310], [0, 84, 168]), row = s.pick([2, 78], [26, 116]), join = s.pick(410, 246), out = s.pick(500, 256);
    const lanes: [string, number, number, string][] = [['The old number', 0.5, 0.8, 'stays'], ['A new number', 0.9, 0.2, 'comes in']];
    lanes.forEach(([name, value, share, what], i) => {
      const y = row[i], mid = y + h / 2;
      s.text(0, s.pick(mid, y - 17), name, { anchor: 'start', size: 13.5, weight: 600 });
      s.box(X[0], y, w, h, { fill: 'violet', label: value.toFixed(2), size: 15 });
      s.text((X[0] + w + X[1]) / 2, mid, '×', { size: 16 });
      s.box(X[1], y, w, h, { fill: 'white', label: String(share), size: 15 });
      s.text((X[1] + w + X[2]) / 2, mid, '=', { size: 16 });
      s.box(X[2], y, w, h, { fill: 'violet', label: (value * share).toFixed(2), size: 15 });
      s.text(X[1] + w / 2, y + h + 13, i ? '1 − 0.8' : 'the gate', { size: 12.5, tone: 'soft' });
      s.text(X[2] + w / 2, y + h + 13, what, { size: 12.5, tone: 'soft' });
      if (!s.narrow) s.line([[X[2] + w + 5, mid], [join, mid]], { tone: 'ink' });
    });
    
    const mid = (row[0] + row[1] + h) / 2;
    if (s.narrow) {
      const y = row[1] + h + 42, at = X[2] + w / 2;
      s.line([[X[2] + w + 5, row[0] + h / 2], [join, row[0] + h / 2], [join, y + 18]], { tone: 'ink' });
      s.line([[X[2] + w + 5, row[1] + h / 2], [join, row[1] + h / 2]], { tone: 'ink' });
      s.arrow([[join, y + 18], [at + 34, y + 18]], { tone: 'ink' });
      s.box(at - w / 2, y, w, 36, { fill: 'violet', label: '0.58', size: 16 });
      s.text(at - w / 2 - 12, y + 18, 'added up: the new note', { size: 12.5, tone: 'soft', anchor: 'end' });
      return y + 40;
    }
    s.line([[join, row[0] + h / 2], [join, row[1] + h / 2]], { tone: 'ink' });
    s.line([[join, mid], [join + 22, mid]], { tone: 'ink' });
    s.sign(join + 33, mid, '+');
    s.arrow([[join + 44, mid], [out - 6, mid]], { tone: 'ink' });
    s.box(out, mid - 20, 76, 40, { fill: 'violet', label: '0.58', size: 16 });
    s.text(out + 38, mid + 35, 'the new note', { size: 12.5, tone: 'soft' });
    return row[1] + h + 22;
  },
};

const percent = (share: number) => `${Math.round(share * 100)}%`;

export const lastNote: Drawing = {
  alt: `The name ${DATA.last.name} is read letter by letter. After each letter there is a new note, made from the letter and the note before it. Only the last note goes on, to the last layer. It takes the ${DATA.last.size} numbers of the note and makes ten scores, and softmax turns them into ten shares: ${DATA.last.countries.map((country, i) => [DATA.last.shares[i], `${country} ${percent(DATA.last.shares[i])}`] as const).filter(([share]) => share >= 0.005).sort((a, b) => b[0] - a[0]).map(([, words]) => words).join(', ')}. The other countries have less than 1 percent.`,
  draw(s) {
    const { name, size, countries, shares, notes } = DATA.last, letters = [...name], end = letters.length - 1;
    const c = s.pick(16, 12), tall = notes[0].length * c, w = s.pick(34, 28), pitch = s.pick(Math.min(72, 320 / end), 258 / end), top = 34, mid = top + tall / 2, low = top + tall + 36, beat = 0.7;
    const x = (i: number) => 1 + i * pitch, stands = (i: number): Area => ({ x: x(i), y: top - 5, w, h: tall + 10 }), read = (end + 1) * beat + 0.1, all = notes.flat(), least = Math.min(...all), most = Math.max(...all);
    s.text(0, 8, 'A note after each letter', { anchor: 'start', weight: 600, size: 13.5 });
    letters.forEach((letter, i) => {
      const at = i * beat, cx = x(i) + w / 2;
      s.box(cx - 14, low, 28, 28, { fill: 'blue', label: letter, size: 15 });
      s.lit({ x: cx - 14, y: low, w: 28, h: 28 }, at, at + 0.4);
      s.arrow([[cx, low - 4], [cx, top + tall + 10]], { tone: 'ink' });
      if (i) s.arrow([[x(i - 1) + w + 3, mid], [x(i) - 4, mid]], { tone: 'ink' });
      s.move([[cx, low - 6], [cx, top + tall + 12]], { at, seconds: 0.35 });
      if (i) s.move([[x(i - 1) + w - 2, mid], [x(i) - 4, mid]], { at, seconds: 0.35 });
      s.box(stands(i).x, stands(i).y, w, tall + 10, { fill: 'white', radius: 3 });
      s.at(at + 0.35, () => notes[i].forEach((v, j) => paint(s, cx - s.pick(11, 8), top + j * c, [s.pick(22, 16), c], [[v]], 'violet', () => true, 0.03 + (0.97 * (v - least)) / (most - least))));
      s.lit(stands(i), at + 0.3, at + beat);
    });
    s.text(0, low + 46, s.pick(`Each note has ${size} numbers, and 8 of them are drawn.`, `8 of the ${size} numbers of each note are drawn.`), { anchor: 'start', size: 12.5, tone: 'soft' });
    // the last layer
    const layer = s.pick({ x: 376, y: mid - 24, w: 84, h: 48 }, { x: 78, y: low + 74, w: 156, h: 42 }), out = stands(end), over = s.pick(8, low + 146);
    if (s.narrow) {
      const go: Point[] = [[out.x + w + 3, mid], [302, mid], [302, layer.y + 21], [layer.x + layer.w + 6, layer.y + 21]];
      s.arrow(go, { tone: 'violet' });
      s.arrow([[156, layer.y + layer.h + 3], [156, over - 12]], { tone: 'ink' });
      s.move(go, { at: read, seconds: 0.8 });
    } else {
      s.arrow([[out.x + w + 4, mid], [layer.x - 6, mid]], { tone: 'violet' });
      s.arrow([[layer.x + layer.w + 4, mid], [layer.x + layer.w + 22, mid]], { tone: 'ink' });
      s.move([[out.x + w + 4, mid], [layer.x - 6, mid]], { at: read, seconds: 0.6 });
    }
    s.box(layer.x, layer.y, layer.w, layer.h, { fill: 'violet', label: 'last layer', sub: `${size} to 10`, size: 13.5 });
    s.lit(layer, read + s.pick(0.6, 0.8), read + 1.4);
    // the answer
    const bars = s.pick(562, 78), long = s.pick(74, 180), row = 19.5, first = over + 24;
    s.text(s.pick(496, 156), over, 'The shares', { anchor: s.pick('start', 'middle'), weight: 600, size: 13.5 });
    countries.forEach((country, i) => {
      const y = first + i * row, best = shares[i] === Math.max(...shares), wide = Math.max(1.5, long * shares[i]);
      if (best) { s.only(0, read + 1.6, () => s.text(bars - 8, y, country, { size: 13, anchor: 'end' })); s.at(read + 1.6, () => s.text(bars - 8, y, country, { size: 13, anchor: 'end', weight: 600 })); }
      else s.text(bars - 8, y, country, { size: 13, anchor: 'end' });
      s.wipe(read + 1.2, 0.5, { x: bars, y: y - 6, w: wide, h: 12 }, () => s.box(bars, y - 6, wide, 12, { fill: best ? 'green' : 'grey', radius: 0 }));
      s.at(read + 1.6, () => s.text(bars + wide + 6, y, percent(shares[i]), { size: 12.5, anchor: 'start', tone: best ? 'ink' : 'soft' }));
    });
    s.at(read - 0.2, () => strong(s, out, 'violet', 2.5));
    return Math.max(low + 54, first + 9 * row + 10);
  },
};

const BATCH = ['shimonoseki', 'nanterre', 'sanok', 'ely'], COLS = BATCH[0].length;
const READ = DATA.padding, LENGTHS = ['3 to 5', '6 to 8', '9 to 12', '13 to 20'].map(length => `${length} letters`);

export const padding: Drawing = {
  alt: `A hand of four names is a table with ${COLS} columns, one letter in each cell. ${BATCH.map(name => `${name} has ${name.length} letters${name.length < COLS ? ` and then ${COLS - name.length} empty places` : ''}`).join(', ')}. A green frame marks the last letter of each name, a red frame the last column of the table. Between them the model reads empty places.${READ ? ` Bars show how many new names a ${READ.kind} gets right. ${LENGTHS.map((length, i) => `${length}: ${Math.round(READ.letter[i][0])}% with the note after the last letter, ${Math.round(READ.column[i][0])}% with the note after the last column`).join('. ')}.` : ''}`,
  draw(s) {
    const c = 27, top = 34, tall = BATCH.length * c;
    s.text(0, 8, `A hand of ${BATCH.length} names, ${COLS} columns`, { anchor: 'start', weight: 600, size: 13.5 });
    BATCH.forEach((name, j) => {
      const y = top + j * c, end = name.length * c;
      s.cells(0, y, COLS, 1, c, i => (i < name.length ? 'blue' : 'white'));
      [...name].forEach((letter, i) => s.text((i + 0.5) * c, y + c / 2, letter, { size: 14, weight: 500 }));
      if (name.length < COLS) s.arrow([[end + 5, y + c / 2], [COLS * c - 6, y + c / 2]], { tone: 'coral' });
      strong(s, { x: end - c + 1.5, y: y + 1.5, w: c - 3, h: c - 3 }, 'green', 2.5);
    });
    strong(s, { x: (COLS - 1) * c - 1, y: top - 1, w: c + 2, h: tall + 2 }, 'coral', 2.5);
    // what the frames say
    const under = top + tall + 22, box = (y: number, colour: string) => strong(s, { x: 1.5, y: y - 6.5, w: 13, h: 13 }, colour, 2.5);
    box(under, 'green'); s.text(24, under, 'the note after the last letter', { anchor: 'start', size: 13 });
    box(under + 22, 'coral'); s.text(24, under + 22, 'the note after the last column', { anchor: 'start', size: 13 });
    if (!READ) return under + 32;
    // how many it gets right
    const x0 = s.pick(352, 0), y0 = s.pick(0, under + 60), bars = x0 + 106, long = s.W - bars - 40, row = 38, first = y0 + 36;
    s.text(x0, y0 + 8, 'New names an RNN gets right, by length', { anchor: 'start', weight: 600, size: 13.5 });
    LENGTHS.forEach((length, i) => {
      const y = first + i * row;
      s.text(bars - 9, y + 13, length, { anchor: 'end', size: 13 });
      ([['green', READ.letter[i]], ['coral', READ.column[i]]] as const).forEach(([fill, [mean]], k) => {
        s.box(bars, y + k * 14 - 1, (long * mean) / 100, 13, { fill, radius: 0 });
        s.text(bars + (long * mean) / 100 + 6, y + k * 14 + 5.5, `${Math.round(mean)}%`, { size: 12.5, anchor: 'start', weight: k ? 400 : 600 });
      });
    });
    s.line([[bars, first - 6], [bars, first + 4 * row - 6]], { tone: 'ink' });
    return Math.max(under + 32, first + 4 * row - 2);
  },
};

const THOUSANDS = (value: number) => value.toLocaleString('en-US');
const READERS: [group: string, readers: [key: string, name: string][]][] = [
  ['Counts letters, or groups of letters', [['letters', 'single letters'], ['pairs', 'pairs of letters'], ['pairs+triples', 'pairs and groups of 3']]],
  ['Slides a small window over the letters', [['filters', 'filters, 3 wide']]],
  ['Reads letter by letter', [['RNN', 'RNN'], ['GRU', 'GRU'], ['GRU, both directions', 'GRU, both directions'], ['GRU, two layers', 'GRU, two layers'], ['big GRU', 'large GRU']]],
];
const reader = (key: string) => DATA.towns?.find(({ name }) => name === key) ?? { share: [NaN, NaN, NaN] as Runs, weights: NaN };
/** A chart without its numbers must not be built. */
const needs = (name: string, numbers: unknown) => { if (!numbers) throw new Error(`torch3/${name} waits for its measured numbers in torch3.json`); };

export const towns: Drawing = {
  alt: !DATA.towns ? '' : `Bars: how many of the 1,900 new names each model gives the right country, average of three trained models. ${READERS.map(([group, readers]) => `${group}: ${readers.map(([key, name]) => `${name} ${Math.round(reader(key).share[0])}%, with ${THOUSANDS(reader(key).weights)} weights`).join(', ')}`).join('. ')}. Always the same country would be right for 10%.`,
  draw(s) {
    needs('towns', DATA.towns);
    const bars = s.pick(158, 0), long = s.pick(392, 262), row = s.pick(24, 42);
    let y = 8;
    if (s.narrow) { s.text(0, y, 'new names with the right country', { anchor: 'start', size: 12.5, tone: 'soft' }); y += 26; }
    const x = (share: number) => bars + (long * share) / 100;
    READERS.forEach(([group, readers], g) => {
      s.text(0, y, group, { anchor: 'start', weight: 600, size: 13.5 });
      if (!g && !s.narrow) { s.text(s.W, y, 'weights', { anchor: 'end', size: 12.5, tone: 'soft' }); s.text(x(82), y, 'new names with the right country', { anchor: 'end', size: 12.5, tone: 'soft' }); }
      y += 14;
      for (const [key, name] of readers) {
        const { share: [mean, low, high], weights } = reader(key), bar = s.pick(y + 4, y + 21), middle = bar + 8;
        s.text(s.pick(bars - 10, 0), s.pick(middle, y + 11), name, { anchor: s.pick('end', 'start'), size: 13 });
        s.text(s.W, s.pick(middle, y + 11), s.pick(THOUSANDS(weights), `${THOUSANDS(weights)} weights`), { anchor: 'end', size: 12.5, tone: 'soft' });
        s.box(bars, bar, (long * mean) / 100, 16, { fill: g ? 'violet' : 'grey', radius: 0 });
        for (const at of [0, 10]) s.line([[x(at), bar - s.pick(4, 0)], [x(at), bar + s.pick(20, 18)]], { tone: 'ink', dash: at > 0 });
        if (high - low >= 0.5) s.line([[x(low), middle], [x(high), middle]], { tone: 'ink' });
        s.text(x(Math.max(mean, high)) + 7, middle, `${Math.round(mean)}%`, { anchor: 'start', size: 13, weight: 600 });
        y += row;
      }
      y += 22;
    });
    s.text(x(10), y - 8, 'always the same country: 10%', { anchor: 'start', size: 12.5, tone: 'soft' });
    return y + 4;
  },
};

const DEEP = DATA.deeper ?? { depths: [], runs: { train_without: [], train_with: [], test_without: [], test_with: [] } };
export const deeper: Drawing = {
  alt: `Two charts with the number of layers from left to right, ${DEEP.depths.join(', ')}, and upwards the digits a network gets wrong after one epoch, of 10,000. ${(['train', 'test'] as const).map(part => `${part === 'train' ? 'Digits it learned from' : 'New digits'}: without shortcuts ${DEEP.runs[`${part}_without`].map(([mean]) => Math.round(mean)).join(', ')}, with shortcuts ${DEEP.runs[`${part}_with`].map(([mean]) => Math.round(mean)).join(', ')}`).join('. ')}. Without shortcuts, more layers make it worse on both.`,
  draw(s) {
    needs('deeper', DATA.deeper);
    const { depths, runs } = DEEP, most = Math.max(...Object.values(runs).flat().map(([, , high]) => high)), step = most > 600 ? 250 : 100, end = Math.ceil(most / step) * step;
    const wide = s.pick(300, 306), tall = s.pick(190, 170), left = 40;
    (['train', 'test'] as const).forEach((part, k) => {
      const x0 = s.pick(k * 356, 0), y0 = s.pick(0, k * (tall + 106)), base = y0 + 50 + tall, X = (n: number) => x0 + left + 18 + ((n - depths[0]) / (depths.at(-1)! - depths[0])) * (wide - left - 62), Y = (v: number) => base - (v / end) * tall;
      s.text(x0, y0 + 8, part === 'train' ? 'Digits it learned from' : 'New digits', { anchor: 'start', weight: 600, size: 13.5 });
      s.text(x0, y0 + 27, 'wrong after one epoch, of 10,000', { anchor: 'start', size: 12.5, tone: 'soft' });
      for (let v = 0; v <= end; v += step) { s.text(x0 + left - 8, Y(v), THOUSANDS(v), { anchor: 'end', size: 12, tone: 'soft' }); s.rule(Y(v), x0 + left, x0 + wide); }
      for (const n of depths) s.text(X(n), base + 15, String(n), { size: 13 });
      s.text(x0 + (left + wide) / 2, base + 34, 'layers', { size: 13 });
      for (const how of ['without', 'with'] as const) {
        const colour = how === 'with' ? 'green' : 'coral', line = runs[`${part}_${how}`];
        s.raw(`<path d="M${line.map(([mean], i) => `${round(X(depths[i]))} ${round(Y(mean))}`).join('L')}" class="l-${colour}" style="stroke-width:2.5"/>`);
        line.forEach(([mean, low, high], i) => {
          if (Y(low) - Y(high) > 12) s.line([[X(depths[i]), Y(low)], [X(depths[i]), Y(high)]], { tone: colour });
          s.dot(X(depths[i]), Y(mean), 5, colour);
        });
        const [last] = line.at(-1)!, right = X(depths.at(-1)!), [first] = line[0];
        s.text(X(depths[0]), Y(first) + (how === 'with' ? 16 : -15), THOUSANDS(Math.round(first)), { size: 13, weight: 600 });
        s.text(right + 10, Y(last), THOUSANDS(Math.round(last)), { anchor: 'start', size: 13, weight: 600 });
        s.text(right - 14, Y(last) + (how === 'with' ? 18 : -6), `${how} shortcuts`, { anchor: 'end', size: 13 });
      }
    });
    return s.pick(50 + tall + 42, 2 * tall + 106 + 50 + 42);
  },
};
