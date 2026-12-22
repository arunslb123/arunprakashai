// Cover drawings for machine learning posts.
import { INK, WHITE, YELLOW, bar, between, box, dot, n, path, poly, range, whole, type Motif, type Point } from './pen';

const at = (x: number, y: number, turn: number, art: string) => `<g transform="translate(${n(x)} ${n(y)}) rotate(${n(turn)})">${art}</g>`;
const diamond = (x: number, y: number, r: number, fill: string) => path(`M${n(x - r * 1.25)} ${n(y)}L${n(x)} ${n(y - r)}L${n(x + r * 1.25)} ${n(y)}L${n(x)} ${n(y + r)}Z`, INK, 4, fill);
const cross = (x: number, y: number, r: number, stroke: string) => path(`M${n(x - r)} ${n(y - r)}L${n(x + r)} ${n(y + r)}M${n(x + r)} ${n(y - r)}L${n(x - r)} ${n(y + r)}`, stroke, 7);

const place = (sizes: number[]) => sizes.map((size, c) => range(size).map((i): Point => [160 + (c * 880) / (sizes.length - 1), 260 + (i - (size - 1) / 2) * 105]));
/** Columns of nodes, at most four in each. */
const layers = (rand: () => number): Point[][] => {
  const sizes = [whole(rand, 2, 3), 4, whole(rand, 3, 4), ...(rand() < 0.5 ? [whole(rand, 3, 4)] : []), whole(rand, 1, 2)];
  return place(sizes);
};

/** Every node joined to the next column. The last node of column `hot` is the yellow one. */
const joined = (cols: Point[][], hot: number, line: string, tint: string) => {
  const [hx, hy] = cols[hot][cols[hot].length - 1];
  const joins = (thick: boolean) => cols.slice(1).map(col => col.map(b => (b[0] === hx && b[1] === hy) === thick ? cols[cols.indexOf(col) - 1].map(a => poly([a, b], line, thick ? 9 : 3)).join('') : '').join('')).join('');
  const art = joins(false) + joins(true) + cols.map((col, c) => col.map(([x, y]) => dot(x, y, 44, x === hx && y === hy ? YELLOW : c % 2 ? tint : WHITE)).join('')).join('');
  return { art, lead: [[hx, hy + 14]] as Point[], edge: hy + 44 };
};
const network: Motif = ({ line, tint, rand }) => { const cols = layers(rand); return joined(cols, whole(rand, 1, cols.length - 1), line, tint); };
/** Two inputs, three hidden neurons, one output. */
const hidden: Motif = ({ line, tint }) => joined(place([2, 3, 1]), 1, line, tint);

/** Nodes that are switched off lose their joins and get a cross. */
const dropout: Motif = ({ line, tint, rand }) => {
  const cols = layers(rand), last = cols.length - 1, hot = whole(rand, 1, last - 1);
  const off = cols.map((col, c) => c === 0 || c === last ? [] : [c === hot ? col.length - 1 : whole(rand, 0, col.length - 1), ...(col.length > 3 ? [whole(rand, 0, 1)] : [])]);
  const on = cols.map((col, c) => col.filter((_, i) => !off[c].includes(i)));
  const [hx, hy] = cols[hot][cols[hot].length - 1];
  const art = on.slice(1).map((col, c) => col.map(b => on[c].map(a => poly([a, b], line, 4)).join('')).join('')).join('') + cols.map((col, c) => col.map(([x, y], i) =>
    !off[c].includes(i) ? dot(x, y, 44, c % 2 ? tint : WHITE) :
    y === hy && c === hot ? dot(x, y, 44, YELLOW) + cross(x, y, 21, INK) :
    `<circle cx="${n(x)}" cy="${n(y)}" r="42" fill="none" stroke="${line}" stroke-width="5" stroke-dasharray="12 12"/>` + cross(x, y, 16, line)).join('')).join('');
  return { art, lead: [[hx, hy]], edge: hy + 44 };
};

const folds: Motif = ({ tint, rand }) => {
  const first = whole(rand, 0, 4), way = rand() < 0.5 ? 1 : 4, w = 136, step = 150;
  let lead: Point[] = [];
  const art = range(5).map(r => {
    const y = 64 + r * 81, test = (first + r * way) % 5;
    if (r === 4) lead = [[110 + test * step + w / 2, y + 48]];
    return range(5).map(c => box(110 + c * step, y, w, 66, c !== test ? WHITE : r === 4 ? YELLOW : tint) + (c === test ? '' : bar(134 + c * step, y + 29, w - 48, 8, INK))).join('') + box(890, y + 13, between(rand, 90, 200), 40, tint);
  }).join('');
  return { art, lead, edge: 454 };
};

/** A bigger dot is a better score. The line runs down between two columns. */
const search: Motif = ({ line, tint, rand }) => {
  const cols = 6, step = 158, size = 126, x0 = 146, rowStep = 97, high = 74, hc = whole(rand, 0, cols - 2), hr = whole(rand, 0, 3);
  const cells = range(cols * 4).map(i => {
    const c = i % cols, r = Math.floor(i / cols), x = x0 + c * step, y = 66 + r * rowStep, far = Math.hypot(c - hc, r - hr), hot = !far;
    return box(x, y, size, high, hot ? YELLOW : far < 1.6 ? tint : WHITE) + dot(x + size / 2, y + high / 2, hot ? 26 : Math.max(6, 23 - far * 5 + between(rand, -2, 2)), INK, INK, 0);
  }).join('');
  const x = x0 + hc * step, y = 66 + hr * rowStep + high / 2;
  return { art: poly([[112, 62], [112, 457], [1096, 457]], line, 5) + cells, lead: [[x + size - 18, y], [x + size + 16, y]] };
};

const tree: Motif = ({ line, tint, rand }) => {
  const short = whole(rand, 0, 3), deep = range(4).map(i => i !== short && (i === (short + 2) % 4 || rand() < 0.7));
  const count = deep.reduce((sum, d) => sum + (d ? 2 : 1), 0), hot = whole(rand, 0, count - 1), step = 960 / count, ys = [102, 208, 314, 420];
  let leaf = 0, joins = '', nodes = '', lead: Point[] = [], edge = 0;
  // Draws the part below one node and tells where that node stands, and whether the yellow leaf is in it.
  const grow = (level: number, slot: number): [number, boolean] => {
    const y = ys[level];
    if (level === 3 || (level === 2 && !deep[slot])) {
      const x = 120 + step * (leaf + 0.5), on = leaf++ === hot, w = Math.min(120, step - 26);
      nodes += box(x - w / 2, y - 34, w, 68, on ? YELLOW : WHITE) + (on ? '' : bar(x - w / 2 + 20, y - 4, w - 40, 8, INK));
      if (on) { lead = [[x, y + 12]]; edge = y + 34; }
      return [x, on];
    }
    const kids = [0, 1].map(k => grow(level + 1, slot * 2 + k)), x = (kids[0][0] + kids[1][0]) / 2;
    for (const [kx, on] of kids) joins = on ? joins + poly([[x, y], [kx, y], [kx, ys[level + 1]]], line, 10) : poly([[x, y], [kx, y], [kx, ys[level + 1]]], line, 4) + joins;
    nodes += diamond(x, y, 40, tint);
    return [x, kids.some(k => k[1])];
  };
  grow(0, 0);
  return { art: joins + nodes, lead, edge };
};

/** Every small tree leaves less error behind: the bar below it. */
const boost: Motif = ({ line, tint, rand }) => {
  const count = whole(rand, 4, 5), step = 1000 / count, arm = step * 0.22, hot = whole(rand, 1, count - 1);
  let h = between(rand, 190, 215), lead: Point[] = [];
  const art = range(count).map(i => {
    const x = 100 + step * (i + 0.5), top = 455 - h;
    const small = poly([[x - arm, 170], [x - arm, 98], [x + arm, 98], [x + arm, 170]], line, 5) + diamond(x, 98, 32, tint) + box(x - arm - 26, 150, 52, 46, WHITE) + box(x + arm - 26, 150, 52, 46, WHITE);
    const plus = i ? path(`M${n(x - step / 2 - 17)} 128H${n(x - step / 2 + 17)}M${n(x - step / 2)} 111V145`, line, 9) : '';
    if (i === hot) lead = [[x, 455 - Math.min(20, h / 2)]];
    const art = small + plus + box(x - 60, top, 120, h, i === hot ? YELLOW : WHITE);
    h = Math.max(28, h * between(rand, 0.54, 0.68));
    return art;
  }).join('');
  return { art: art + poly([[90, 455], [1110, 455]], line, 5), lead, edge: 455 };
};

const descent: Motif = ({ line, tint, rand }) => {
  const flip = rand() < 0.5, low = between(rand, 640, 780), dip = low - between(rand, 320, 380), wide = between(rand, 170, 215), bump = between(rand, 20, 50);
  const ground = (x: number) => 150 + x * 0.02 + 235 * Math.exp(-(((x - low) / wide) ** 2)) + bump * Math.exp(-(((x - dip) / 80) ** 2));
  const X = (x: number) => (flip ? 1200 - x : x);
  const hill = path('M' + range(51).map(i => `${n(X(100 + i * 20))} ${n(ground(100 + i * 20))}`).join('L') + `V455H${X(100)}Z`, INK, 4, WHITE);
  // Each ball rests on the slope, so it is pushed out at a right angle to the ground.
  const stops = [low - 520, low - 360, low - 230, low - 128, low].map((x, i): Point => { const r = i === 4 ? 42 : 28, lean = i === 4 ? 0 : ground(x + 1) - ground(x), long = Math.hypot(1, lean); return [X(x + (r * lean) / long), ground(x) - r / long]; });
  const hops = stops.slice(1).map(([x, y], i) => { const [a, b] = stops[i]; return path(`M${n(a)} ${n(b)}Q${n((a + x) / 2)} ${n(b - 70)} ${n(x)} ${n(y)}`, line, 5); }).join('');
  const art = hill + hops + stops.map(([x, y], i) => dot(x, y, i === 4 ? 42 : 28, i === 4 ? YELLOW : tint)).join('');
  return { art, lead: [[stops[4][0], stops[4][1] + 14]], edge: 455 };
};

const boundary: Motif = ({ line, tint, rand }) => {
  const side = rand() < 0.5 ? 1 : -1, mid = between(rand, 540, 660), bend = between(rand, 40, 70);
  // The border leans away from the new point, so the line down never meets it.
  const border = (y: number) => mid - side * ((y - 260) * 0.55 + bend * Math.sin((y - 60) / 62));
  const hy = between(rand, 230, 290), hx = border(hy) + side * 95, points: Point[] = [];
  for (let i = 0; i < 900 && points.length < 30; i++) {
    const x = between(rand, 125, 1075), y = between(rand, 86, 434);
    if (range(41).every(i => Math.hypot(x - border(60 + i * 10), y - 60 - i * 10) > 54) && Math.hypot(x - hx, y - hy) > 98 && (y < hy || Math.abs(x - hx) > 52) && points.every(p => Math.hypot(p[0] - x, p[1] - y) > 76)) points.push([x, y]);
  }
  const art = path('M' + range(41).map(i => `${n(border(60 + i * 10))} ${60 + i * 10}`).join('L'), line, 10) +
    points.map(([x, y]) => x < border(y) ? dot(x, y, 26, WHITE) : box(x - 24, y - 24, 48, 48, tint)).join('') + dot(hx, hy, 42, YELLOW);
  return { art, lead: [[hx, hy + 14]], edge: hy + 42 };
};

const tensor: Motif = ({ tint, rand }) => {
  const sheets = whole(rand, 3, 4), cols = whole(rand, 4, 6), rows = 4, w = 480 / cols + 24, h = 66, dx = 64, dy = 38 * (4 / sheets), way = rand() < 0.5 ? 1 : -1, hot = whole(rand, 0, cols - 1);
  const wide = cols * w, x0 = 600 - wide / 2 - (way * dx * (sheets - 1)) / 2, y0 = 455 - rows * h;
  const art = range(sheets).reverse().map(s => {
    const x = x0 + way * s * dx, y = y0 - s * dy;
    return box(x, y, wide, rows * h, WHITE) + range(rows * cols).map(i => {
      const c = i % cols, r = Math.floor(i / cols), on = !s && c === hot && r === rows - 1, long = between(rand, 20, 52);
      return box(x + c * w, y + r * h, w, h, on ? YELLOW : s % 2 || (!s && rand() < 0.2) ? tint : WHITE) + (s || on ? '' : bar(x + c * w + w / 2 - long / 2, y + r * h + h / 2 - 6, long, 12, INK));
    }).join('');
  }).join('');
  return { art, lead: [[x0 + (hot + 0.5) * w, 435]], edge: 455 };
};

const GARMENTS = [
  '..xx...xx..|.xxxxxxxxx.|xxxxxxxxxxx|xxxxxxxxxxx|xx.xxxxx.xx|...xxxxx...|...xxxxx...|...xxxxx...|...xxxxx...',
  '..xxxxxxx..|..xxxxxxx..|..xxxxxxx..|..xxxxxxx..|..xxx.xxx..|..xxx.xxx..|..xxx.xxx..|..xxx.xxx..|..xxx.xxx..',
  '.xxxxx.....|.xxxxx.....|.xxxxx.....|.xxxxx.....|.xxxxxx....|.xxxxxxxx..|.xxxxxxxxxx|.xxxxxxxxxx|.xxxx.xxxxx',
  '....xxx....|...x...x...|...x...x...|.xxxxxxxxx.|.xxxxxxxxx.|xxxxxxxxxxx|xxxxxxxxxxx|xxxxxxxxxxx|.xxxxxxxxx.',
];

/** The window covers three by three squares and gives one square of the small map on the right. */
const pixels: Motif = ({ line, tint, strong, rand }) => {
  const rows = GARMENTS[whole(rand, 0, GARMENTS.length - 1)].split('|'), s = 40, x0 = 130, y0 = 78, c0 = whole(rand, 1, 7), wx = x0 + c0 * s, wy = y0 + 6 * s;
  const picture = rows.map((row, r) => [...row].map((p, c) => p === 'x' ? box(x0 + c * s, y0 + r * s, s, s, rand() < 0.14 ? strong : tint, INK, 3) : '').join('')).join('');
  const mapX = 800, m = 68, mapY = 258 - 2 * m, mc = Math.min(3, Math.floor(c0 / 2));
  const map = range(16).map(i => box(mapX + (i % 4) * m, mapY + Math.floor(i / 4) * m, m, m, i === 12 + mc ? INK : rand() < 0.35 ? tint : WHITE)).join('');
  const art = box(x0 - 20, y0 - 18, 11 * s + 40, 9 * s + 36, WHITE) + picture + map + box(wx, wy, 3 * s, 3 * s, YELLOW, INK, 6) + [s, 2 * s].map(d => poly([[wx + d, wy], [wx + d, wy + 3 * s]], INK, 3) + poly([[wx, wy + d], [wx + 3 * s, wy + d]], INK, 3)).join('') +
    poly([[620, 260], [745, 260]], line, 6) + path('M720 234L748 260L720 286', line, 6);
  return { art, lead: [[wx + 1.5 * s, wy + 2.5 * s]], edge: 456 };
};

const dials: Motif = ({ tint, rand }) => {
  const count = whole(rand, 5, 6), step = 990 / count, w = step - 26, hot = whole(rand, 0, count - 1);
  const art = range(count).map(i => {
    const x = 105 + i * step + 13, c = x + w / 2, on = i === hot, turn = between(rand, -130, 130), y = between(rand, 235, 385);
    return box(x, 62, w, 393, on ? YELLOW : WHITE) + dot(c, 132, 42, on ? WHITE : tint) + at(c, 132, turn, poly([[0, -8], [0, -36]], INK, 9)) +
      poly([[c, 212], [c, 410]], INK, 8) + range(5).map(k => bar(c + 30, 212 + k * 47, 16, 6, INK)).join('') + box(c - 36, y - 16, 72, 32, on ? WHITE : tint);
  }).join('');
  return { art, lead: [[105 + hot * step + step / 2, 440]], edge: 455 };
};

/** Every row gets tidier: loose shapes, straight shapes, equal shapes, a table. */
const pipeline: Motif = ({ line, tint, rand }) => {
  const xs = [330, 575, 820], hot = whole(rand, 0, 2), floor = 400;
  const rows = [214, 282, 350], sizes = [[74, 40], [40, 54], [60, 28]], first = whole(rand, 0, 2);
  const raw = range(9).map(i => {
    const x = 128 + (i % 3) * 70, y = rows[Math.floor(i / 3)] + between(rand, -8, 8), s = between(rand, 38, 50);
    return i % 4 === 1 ? dot(x, y, s / 2, WHITE) : at(x, y, between(rand, 15, 75), box(-s / 2, -s / 2.6, s, s / 1.3, i % 2 ? tint : WHITE));
  }).join('');
  const mixed = rows.map((y, i) => { const [w, h] = sizes[(i + first) % 3]; return box(517 - w / 2, y - h / 2, w, h, i === 1 ? tint : WHITE); }).join('');
  const even = rows.map((y, i) => box(736, y - 26, 52, 52, i === 1 ? tint : WHITE)).join('');
  const tidy = range(9).map(i => box(968 + (i % 3) * 46, 180 + Math.floor(i / 3) * 68, 46, 68, i > 2 && i < 6 ? tint : WHITE)).join('');
  const icon = [(x: number) => path(`M${x - 38} 180H${x + 38}L${x + 10} 222V262H${x - 10}V222Z`, INK, 4, WHITE), (x: number) => dot(x, 220, 38, WHITE) + dot(x, 220, 12, INK), (x: number) => range(3).map(k => bar(x - 38, 190 + k * 26, 76, 12, INK)).join('')];
  const art = poly([[100, floor], [1110, floor]], line, 8) + raw + mixed + even + tidy + xs.map((x, i) => box(x, 110, 130, 345, i === hot ? YELLOW : WHITE) + icon[i](x + 65) + bar(x + 20, 330, 90, 50, INK)).join('');
  return { art, lead: [[xs[hot] + 65, 425]], edge: 455 };
};

const bag: Motif = ({ line, tint, rand }) => {
  const count = 6, step = 160, w = 126, h = 36, x0 = 120, hot = whole(rand, 0, count - 1), sizes = range(count).map(i => (i === hot ? 5 : whole(rand, 1, 3)));
  const words = [84, 126].map(y => { let x = 195, row = ''; while (x < 960) { const wide = Math.min(between(rand, 60, 150), 1005 - x); row += box(x, y, wide, 26, rand() < 0.35 ? tint : WHITE, INK, 3); x += wide + 14; } return row; }).join('');
  const art = path('M165 62H1035V174H300L250 214V174H165Z', INK, 4, WHITE) + words + poly([[100, 457], [1100, 457]], line, 5) +
    sizes.map((size, i) => { const x = x0 + i * step; return range(size).map(k => box(x, 455 - (k + 1) * h, w, h, i === hot ? YELLOW : i % 2 ? tint : WHITE)).join('') + (i === hot ? '' : at(x + w / 2, between(rand, 240, 300), between(rand, -30, 30), box(-40, -15, 80, 30, i % 2 ? tint : WHITE))); }).join('');
  return { art, lead: [[x0 + hot * step + w / 2, 437]], edge: 455 };
};

const gene: Motif = ({ line, tint, rand }) => {
  // Both ends stop where the strands are well apart.
  const phase = between(rand, 0.8, 2.3), k = (whole(rand, 3, 4) * Math.PI + between(rand, 0.8, 2.3) - phase) / 1000, count = 20;
  const wave = (x: number, side: number) => 260 + side * 165 * Math.sin((x - 100) * k + phase);
  const strand = (side: number, a: number, b: number, pad = 0) => 'M' + range(Math.ceil((b - a + 2 * pad) / 12) + 1).map(i => Math.min(a - pad + i * 12, b + pad)).map(x => `${n(x)} ${n(wave(x, side))}`).join('L');
  const ribbon = (side: number, a: number, b: number, pad = 0) => path(strand(side, a, b), INK, 34) + path(strand(side, a, b, pad), side > 0 ? tint : WHITE, 26);
  const xs = range(count).map(i => 118 + (i * 964) / (count - 1)), tall = xs.filter(x => Math.abs(wave(x, 1) - 260) > 150 && x > 160 && x < 1040), hx = tall[whole(rand, 0, tall.length - 1)];
  const rungs = xs.map(x => { const y = Math.min(wave(x, 1), wave(x, -1)), h = 2 * (260 - y); return x === hx ? box(x - 22, y, 44, h, YELLOW) : h > 60 ? box(x - 8, y, 16, h, line === WHITE ? WHITE : INK, INK, 3) : ''; }).join('');
  // The strands take turns to lie on top, so one of them is drawn again at every second crossing.
  const crossings = range(3).map(i => 100 + ((i * 2 + 1) * Math.PI - phase) / k).filter(x => x < 1100);
  const art = rungs + ribbon(-1, 100, 1100) + ribbon(1, 100, 1100) + crossings.map(x => ribbon(-1, x - 45, x + 45, 22)).join('');
  return { art, lead: [[hx, 300]], edge: Math.max(wave(hx, 1), wave(hx, -1)) + 17 };
};

export const learning = { network, hidden, dropout, folds, search, tree, boost, descent, boundary, tensor, pixels, dials, pipeline, bag, gene } satisfies Record<string, Motif>;
