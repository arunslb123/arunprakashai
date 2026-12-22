// Cover drawings for posts about data and charts.
import { INK, WHITE, YELLOW, bar, between, box, dot, n, path, poly, range, whole, type Motif, type Point } from './pen';

type Rand = () => number;
const pick = <T>(rand: Rand, list: T[]) => list[whole(rand, 0, list.length - 1)];
const axes = (line: string) => poly([[120, 62], [120, 455], [1080, 455]], line);
const rules = (line: string) => `<g opacity=".4">${range(4).map(i => poly([[120, 80 + i * 94], [1080, 80 + i * 94]], line, 3)).join('')}</g>`;

const table: Motif = ({ tint, rand }) => {
  const cols = whole(rand, 5, 6), rows = whole(rand, 6, 7), hot = whole(rand, 1, cols - 1), first = 250, w = (960 - first) / (cols - 1), h = 364 / rows;
  const left = (c: number) => (c ? 120 + first + (c - 1) * w : 120);
  const cells = range(rows).map(r => {
    const y = 78 + (r + 0.5) * h, t = r ? 10 : 16;
    return bar(148, y - t / 2, r ? between(rand, 90, 195) : 130, t, INK) +
      range(cols - 1).map(c => { const v = w * (r ? between(rand, 0.28, 0.62) : 0.6); return bar(left(c + 1) + w - 22 - v, y - t / 2, v, t, INK); }).join('');
  }).join('');
  const art =
    box(120, 78, 960, 364, WHITE) + box(120, 78, 960, h, tint) + range(cols - 1).map(c => poly([[left(c + 1), 78], [left(c + 1), 442]], INK)).join('') +
    box(left(hot), 62, w, 396, YELLOW) + range(rows - 1).map(r => poly([[120, 78 + (r + 1) * h], [1080, 78 + (r + 1) * h]], INK, r ? 3 : 4)).join('') + cells;
  return { art, lead: [[left(hot) + 24, 442]], edge: 458 };
};

/** Either one of three groups, or a single point far from the rest. */
const scatter: Motif = ({ line, tint, rand }) => {
  const placed: Point[] = [], r = 16;
  const throwPoints = (want: number, at: () => Point, ok: (x: number, y: number) => boolean, fill: string) => {
    let out = '';
    for (let tries = 0, got = 0; tries < 500 && got < want; tries++) {
      const [x, y] = at();
      if (y < 78 || y > 424 || x < 150 || x > 1066 || !ok(x, y) || placed.some(p => Math.hypot(p[0] - x, p[1] - y) < 43)) continue;
      placed.push([x, y]); out += dot(x, y, r, fill); got++;
    }
    return out;
  };
  const around = (cx: number, cy: number, size: number) => (): Point => { const a = rand() * 6.283, d = Math.sqrt(rand()) * size; return [cx + Math.cos(a) * d * 1.25, cy + Math.sin(a) * d]; };
  if (rand() < 0.55) {
    const hot = whole(rand, 0, 2), high = rand() < 0.5, R = 112;
    const spots = range(3).map((i): Point => [290 + i * 310 + between(rand, -25, 25), (i % 2 === 0) === high ? between(rand, 178, 200) : between(rand, 300, 325)]);
    const [hx, hy] = spots[hot];
    const art = axes(line) + dot(hx, hy, R, YELLOW) + spots.map(([x, y], i) => i === hot
      ? throwPoints(9, around(x, y, 78), (a, b) => Math.hypot(a - hx, b - hy) < R - 26 && Math.hypot(a - hx, b - hy - R + 22) > 34, WHITE)
      : throwPoints(whole(rand, 12, 15), around(x, y, 112), (a, b) => Math.hypot(a - hx, b - hy) > R + 28 && Math.abs(a - hx) > 30, i === (hot + 1) % 3 ? tint : WHITE)).join('');
    return { art, lead: [[hx, hy + R - 20]], edge: hy + R };
  }
  const up = rand() < 0.5, hx = up ? between(rand, 780, 960) : between(rand, 240, 420), hy = between(rand, 325, 365), R = 48;
  const slope = (): Point => { const t = rand(); return [150 + t * 916, (up ? 385 - t * 270 : 115 + t * 270) + between(rand, -62, 62)]; };
  const art = axes(line) + throwPoints(44, slope, (a, b) => Math.hypot(a - hx, b - hy) > 112 && (Math.abs(a - hx) > 34 || b < hy), WHITE).replace(/#FFFFFF/g, () => (rand() < 0.35 ? tint : WHITE)) + dot(hx, hy, R, YELLOW);
  return { art, lead: [[hx, hy + 12]], edge: hy + R };
};

/** Least squares: the yellow square is the largest gap, squared. */
const fit: Motif = ({ line, tint, rand }) => {
  const up = rand() < 0.5, hot = whole(rand, 4, 6), side = between(rand, 112, 128), X = (x: number) => (up ? x : 1200 - x);
  const from = between(rand, 385, 405), to = between(rand, 110, 140), at = (x: number) => from + ((x - 130) / 940) * (to - from);
  let above = rand() < 0.5;
  const points = range(9).map(i => {
    above = i % 2 ? !above : rand() < 0.5;
    const x = 170 + i * 102 + (i === hot ? 0 : between(rand, -10, 10)), over = i === hot + 1 || (i !== hot && above);
    return { x, over, y: i === hot ? at(x) + side : Math.min(425, Math.max(82, at(x) + between(rand, 32, 92) * (over ? -1 : 1))) };
  });
  const { x, y } = points[hot];
  const art = axes(line) + box(up ? x : X(x) - side, y - side, side, side, YELLOW) + poly([[X(130), at(130)], [X(1070), at(1070)]], line, 9) +
    points.map((p, i) => (i === hot ? '' : poly([[X(p.x), at(p.x)], [X(p.x), p.y]], line, 5)) + dot(X(p.x), p.y, 17, p.over ? tint : WHITE)).join('');
  return { art, lead: [[X(x + side * 0.6), y - 24]], edge: y };
};

const histogram: Motif = ({ line, tint, rand }) => {
  const count = whole(rand, 10, 13), w = 900 / count, bell = (t: number, c: number, s: number) => Math.exp(-(((t - c) / s) ** 2));
  const peak = pick(rand, [0.2, 0.32, 0.72]), twin = rand() < 0.35;
  const heights = range(count).map(i => { const t = i / (count - 1); return 26 + 350 * between(rand, 0.86, 1) * (twin ? Math.max(bell(t, 0.2, 0.17), 0.72 * bell(t, 0.76, 0.17)) : bell(t, peak, t < peak ? peak * 0.8 : (1 - peak) * 0.62)); });
  const hot = pick(rand, range(count).filter(i => heights[i] > 130));
  const art = heights.map((h, i) => box(150 + i * w, 455 - h, w, h, i === hot ? YELLOW : i < hot ? tint : WHITE)).join('');
  return { art: art + poly([[110, 455], [1090, 455]], line), lead: [[150 + (hot + 0.5) * w, 415]], edge: 455 };
};

const bars: Motif = ({ line, tint, rand }) => {
  const pair = rand() < 0.5, groups = pair ? whole(rand, 4, 5) : whole(rand, 5, 7), each = pair ? 2 : 1, step = 920 / groups, w = (step * (pair ? 0.7 : 0.62)) / each;
  const hot = whole(rand, 0, groups * each - 1);
  let lead: Point[] = [], art = rules(line);
  for (const i of range(groups * each)) {
    const g = Math.floor(i / each), x = 140 + g * step + (step - w * each) / 2 + (i % each) * w, h = i === hot ? between(rand, 230, 380) : between(rand, 90, 340);
    art += box(x, 455 - h, w, h, i === hot ? YELLOW : pair ? (i % 2 ? tint : WHITE) : i < hot ? tint : WHITE);
    if (i === hot) lead = [[x + w / 2, 410]];
  }
  return { art: art + poly([[120, 455], [1080, 455]], line), lead, edge: 455 };
};

const boxes: Motif = ({ line, tint, rand }) => {
  const count = whole(rand, 4, 6), hot = whole(rand, 0, count - 1), step = 940 / count, w = Math.min(130, step * 0.72);
  const art = range(count).map(i => {
    const x = 130 + (i + 0.5) * step, mid = between(rand, 185, 320), top = mid - between(rand, 42, 78), low = mid + between(rand, 42, 78), hi = Math.max(76, top - between(rand, 35, 80)), lo = Math.min(425, low + between(rand, 35, 70));
    const spare = hi > 130 && i !== hot ? dot(x, hi - 34, 11, tint) : '';
    return { x, low, svg: poly([[x, hi], [x, lo]], line, 5) + [hi, lo].map(y => poly([[x - 26, y], [x + 26, y]], line, 7)).join('') + spare + box(x - w / 2, top, w, low - top, i === hot ? YELLOW : i % 2 ? tint : WHITE) + poly([[x - w / 2, mid], [x + w / 2, mid]], INK, 9) };
  });
  // The line runs beside the whisker, not on top of it.
  return { art: axes(line) + art.map(a => a.svg).join(''), lead: [[art[hot].x + 43, art[hot].low - 18]], edge: art[hot].low };
};

/** One small chart, drawn from its bottom left corner. */
const mini = (kind: number, x: number, y: number, w: number, h: number, ink: string, soft: string, rand: Rand) => {
  const up = rand() < 0.5, at = (i: number, count: number) => h * (0.2 + 0.6 * (up ? i : count - 1 - i) / (count - 1) + between(rand, 0, 0.2));
  if (kind === 0) return range(5).map(i => { const v = at(i, 5); return bar(x + (i * w) / 5, y - v, w / 5 - 7, v, i % 2 ? soft : ink); }).join('');
  if (kind === 1) return poly(range(6).map((i): Point => [x + (i * w) / 5, y - at(i, 6)]), ink, 8);
  if (kind === 2) return range(6).map(i => dot(x + 9 + (i * (w - 18)) / 5, y - at(i, 6), 9, i % 2 ? soft : ink, ink, 3)).join('');
  return path(`M${n(x)} ${n(y)}L${range(5).map(i => `${n(x + (i * w) / 4)} ${n(y - at(i, 5))}`).join('L')}V${n(y)}Z`, ink, 4, soft);
};

const grid: Motif = ({ tint, rand }) => {
  const cols = whole(rand, 4, 5), rows = 3, gap = 28, w = (960 + gap) / cols - gap, h = 112, hc = whole(rand, 0, cols - 1), hr = whole(rand, 0, 2), shift = whole(rand, 0, 3);
  const X = (c: number) => 120 + c * (w + gap), Y = (r: number) => 64 + r * (h + gap);
  const art = range(rows).map(r => range(cols).map(c => {
    const on = c === hc && r === hr;
    return box(X(c), Y(r), w, h, on ? YELLOW : WHITE) + mini((c + r * 2 + shift) % 4, X(c) + 20, Y(r) + h - 18, w - 40, h - 34, INK, on ? WHITE : tint, rand);
  }).join('')).join('');
  // Down the gap between two charts, unless nothing is below.
  const side = X(hc) + w, y = Y(hr) + h / 2;
  return { art, lead: hr === rows - 1 ? [[X(hc) + w / 2, Y(hr) + h]] : [[side, y], [side + gap / 2, y]] };
};

const trend: Motif = ({ line, tint, rand }) => {
  const count = 10, step = 104, from = whole(rand, 1, 6), wide = whole(rand, 2, 3), x = (i: number) => 132 + i * step;
  const ways = [[390, 115], [135, 330], [270, 215], [330, 395]], skip = whole(rand, 0, 5);
  const art = ways.filter((_, i) => i !== skip && !(skip > 3 && i === 3)).slice(0, whole(rand, 2, 3)).map(([a, b], k) => {
    const points = range(count).map((i): Point => [x(i), a + ((b - a) * i) / (count - 1) + between(rand, -26, 26)]);
    return k === 2 ? poly(points, line, 6) + poly(points.slice(from, from + wide + 1), INK, 6) : poly(points, INK, 18) + poly(points, k ? tint : WHITE, 10);
  }).join('');
  return { art: box(x(from), 62, wide * step, 393, YELLOW) + art + axes(line), lead: [[x(from + wide / 2), 430]], edge: 455 };
};

/** Every column stands on the sum of the ones before it. */
const steps: Motif = ({ line, tint, rand }) => {
  const count = whole(rand, 6, 9), w = 900 / count, hot = whole(rand, 2, count - 2), parts = range(count).map(() => between(rand, 0.5, 1.6)), all = parts.reduce((a, b) => a + b);
  let sum = 0;
  const art = parts.map((p, i) => {
    const old = (sum / all) * 380, now = ((sum += p) / all) * 380, x = 170 + i * w;
    if (i === hot) return poly([[120, 455 - now], [x, 455 - now]], line, 5).replace('/>', ' stroke-dasharray="1 14"/>') + box(x, 455 - now, w, now, YELLOW);
    return (i ? box(x, 455 - old, w, old, WHITE) : '') + box(x, 455 - now, w, now - old, tint);
  }).join('');
  return { art: art + axes(line), lead: [[170 + (hot + 0.5) * w, 415]], edge: 455 };
};

/** The triangle points down left or up right; the yellow square is always the lowest one of its column. */
const heatmap: Motif = ({ line, tint, strong, rand }) => {
  const size = whole(rand, 5, 6), w = 708 / size, h = 390 / size, up = rand() < 0.5, x0 = 600 - (size * w) / 2 + (up ? -62 : 62), hot = whole(rand, up ? 1 : 0, up ? size - 1 : size - 2);
  const art = range(size).map(r => range(size).filter(c => (up ? c >= r : c <= r)).map(c => {
    const on = c === hot && r === (up ? hot : size - 1), v = pick(rand, [0.28, 0.48, 0.48, 0.72, 0.72]), x = x0 + c * w, y = 64 + r * h;
    return box(x, y, w, h, on ? YELLOW : WHITE) + (on ? '' : bar(x + (w * (1 - v)) / 2, y + (h * (1 - v)) / 2, w * v, h * v, v > 0.6 ? strong : tint));
  }).join('') + bar(up ? x0 + size * w + 24 : x0 - 24 - 100, 64 + (r + 0.5) * h - 6, 100, 12, line)).join('');
  return { art, lead: [[x0 + (hot + 0.5) * w, 64 + (up ? hot + 1 : size) * h - 20]], edge: 64 + (up ? hot + 1 : size) * h };
};

/** Names, then ranks, then even steps without a zero, then a ruler. */
const ruler: Motif = ({ tint, rand }) => {
  const h = 86, y = (r: number) => 64 + r * 101, fill = (r: number) => (r === 3 ? YELLOW : r % 2 ? tint : WHITE);
  const shapes = [
    (x: number, c: number) => dot(x, c, 23, tint), (x: number, c: number) => box(x - 21, c - 21, 42, 42, tint), (x: number, c: number) => path(`M${x - 26} ${c + 21}L${x} ${c - 25}L${x + 26} ${c + 21}Z`, INK, 4, tint),
    (x: number, c: number) => path(`M${x - 28} ${c}L${x} ${c - 28}L${x + 28} ${c}L${x} ${c + 28}Z`, INK, 4, tint), (x: number, c: number) => path(`M${x - 20} ${c - 20}L${x + 20} ${c + 20}M${x + 20} ${c - 20}L${x - 20} ${c + 20}`, INK, 11),
  ].map(s => ({ s, k: rand() })).sort((a, b) => a.k - b.k);
  const names = shapes.map(({ s }, i) => box(120 + i * 203, y(0), 148, h, WHITE) + s(194 + i * 203, y(0) + h / 2)).join('');
  const spare = range(5).map(() => between(rand, 0.1, 1)), total = spare.reduce((a, b) => a + b);
  let x = 120;
  const ranks = spare.map((s, i) => {
    const w = 58 + i * 30 + (370 * s) / total, art = box(x, y(1), w, h, fill(1)) + range(i + 1).map(k => dot(x + w / 2 + (k - i / 2) * 30, y(1) + h / 2, 9, INK)).join('');
    x += w; return art;
  }).join('');
  const torn = (x: number, turn: number) => range(5).map(i => `${n(x + (i % 2 ? 16 : 0) * turn)} ${n(y(2) + (i * h) / 4)}`);
  const even = path(`M${torn(120, 1).join('L')}L${torn(1080, -1).reverse().join('L')}Z`, INK, 4, fill(2)) + range(whole(rand, 7, 10)).map((i, _, all) => { const at = 180 + (i * 840) / (all.length - 1); return poly([[at, y(2)], [at, y(2) + 46]], INK, 7); }).join('');
  const real = box(120, y(3), 960, h, fill(3)) + range(39).map(i => poly([[144 + i * 24, y(3)], [144 + i * 24, y(3) + (i % 5 ? 24 : 46)]], INK, i % 5 ? 4 : 7)).join('');
  return { art: names + ranks + even + real, lead: [[144 + 24 * (2.5 + 5 * whole(rand, 1, 6)), y(3) + 64]], edge: y(3) + h };
};

/** Land, one mark per 7.5 degrees. */
const WORLD = [
  '......##..##...#####.............######..#......', '##############.###......#######################.', '.#########..##.........######################...',
  '.....##########.......####################......', '......########........###################.......', '......#######........###..#############.........',
  '.......#####.........##################.........', '........##..........##########..######..........', '..........#.........##########..#..##...........',
  '............###......########......#............', '............####........####........###.........', '............######......####.............#......',
  '............######......####...........###......', '.............####.......###.#.........#####.....', '.............###.........##...........#####.....',
  '.............##..........................##.....', '............##..................................', '.............#..................................',
];
/** Longitude and latitude of places where the earth shakes. */
const FAULTS: Point[] = [[-150, 61], [-120, 37], [-99, 17], [-79, 0], [-72, -36], [37, 38], [85, 28], [97, 2], [125, 10], [141, 37], [159, 52], [150, -6], [174, -41]];

const quake: Motif = ({ line, tint, rand }) => {
  const at = ([lon, lat]: Point): Point => [96 + (lon + 169) * 2.8, 61 + (78 - lat) * 2.93], hot = whole(rand, 0, FAULTS.length - 1), R = between(rand, 58, 72);
  const [x, y] = at(FAULTS[hot]), hy = Math.max(66 + R, Math.min(452 - R, y));
  const clear = (px: number, py: number, r: number) => Math.hypot(px - x, py - hy) > R + r + 8 && (Math.abs(px - x) > r + 10 || py < hy);
  const land = WORLD.map((row, r) => [...row].map((c, i) => { const px = 106 + i * 21, py = 72 + r * 22; return c === '#' && clear(px, py, 8) ? `M${px} ${py}h.1` : ''; }).join('')).join('');
  const rest = FAULTS.map(at).map(([px, py]) => ({ px, py, r: between(rand, 15, 32) })).filter(({ px, py, r }) => clear(px, py, r));
  return { art: `<g opacity=".55">${path(land, line, 16)}</g>` + rest.map(({ px, py, r }, i) => dot(px, py, r, i % 2 ? tint : WHITE)).join('') + dot(x, hy, R, YELLOW) + dot(x, hy, R * 0.55, YELLOW), lead: [[x, hy]], edge: hy + R };
};

const clean: Motif = ({ line, tint, strong, rand }) => {
  const count = whole(rand, 4, 6), hot = whole(rand, 0, count - 1), step = 370 / count, hs = range(count).map(i => (i === hot ? between(rand, 215, 280) : between(rand, 80, 235)));
  const chart = (x: number, tidy: boolean) => hs.map((h, i) => {
    const bx = x + 30 + i * step + step * 0.14, w = step * 0.72;
    if (tidy) return box(bx, 410 - h, w, h, i === hot ? YELLOW : tint);
    const lines = range(Math.floor(h / 20)).map(k => poly([[bx, 410 - k * 20 - 8], [bx + w, 410 - k * 20 - 18]], INK, 4)).join('');
    return box(bx, 410 - h, w, h, [tint, strong, WHITE][i % 3], INK, 6) + (i % 3 ? '' : lines) + bar(bx, 410 - h - 20, w, 8, INK);
  }).join('');
  const mess = range(11).map(i => poly([[120, 108 + i * 30], [550, 108 + i * 30]], INK, 3)).join('') + range(9).map(i => poly([[163 + i * 43, 72], [163 + i * 43, 450]], INK, 3)).join('');
  const key = box(400, 84, 136, 84, WHITE) + range(3).map(i => box(412, 95 + i * 24, 16, 14, [tint, strong, WHITE][i], INK, 3) + bar(440, 98 + i * 24, 80, 8, INK)).join('');
  const art = box(120, 72, 430, 378, WHITE) + mess + chart(120, false) + key +
    poly([[566, 262], [628, 262]], line, 6) + path('M610 240L634 262L610 284', line, 6) + box(650, 72, 430, 378, WHITE) + chart(650, true) + poly([[672, 410], [1058, 410]], INK, 6);
  return { art, lead: [[680 + (hot + 0.5) * step, 380]], edge: 450 };
};

const frames: Motif = ({ tint, rand }) => {
  const count = whole(rand, 3, 4), hot = whole(rand, 1, count - 1), gap = 24, w = (966 - gap) / count - gap, step = (w + gap) / (count === 3 ? 6 : 4), kind = whole(rand, 0, 1);
  const heights = range(6).map(i => 40 + i * 24 + between(rand, 0, 50));
  const holes = range(count * (count === 3 ? 6 : 4)).map(i => [86, 414].map(y => box(129 + (i + 0.5) * step - 15, y, 30, 22, WHITE, INK, 3)).join('')).join('');
  const film = range(count).map(f => {
    const x = 129 + gap / 2 + f * (w + gap), grown = (f + 1) / count, inner = w - 48;
    const chart = kind
      ? poly(range(Math.round(2 + 4 * grown)).map((i): Point => [x + 24 + (i * inner) / 5, 345 - heights[i]]), INK, 10)
      : heights.slice(0, 5).map((h, i) => { const v = h * grown; return box(x + 24 + (i * inner) / 5, 345 - v, inner / 5, v, f === hot ? WHITE : tint); }).join('');
    return box(x, 126, w, 270, f === hot ? YELLOW : WHITE) + chart + poly([[x + 24, 345], [x + 24 + inner, 345]], INK, 6);
  }).join('');
  return { art: box(117, 70, 966, 382, tint) + holes + film, lead: [[129 + (hot + 0.5) * (w + gap), 374]], edge: 452 };
};

export const charts = { table, scatter, fit, histogram, bars, boxes, grid, trend, steps, heatmap, ruler, quake, clean, frames } satisfies Record<string, Motif>;
