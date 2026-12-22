// Cover drawings for reading lists and side projects.
import { INK, WHITE, YELLOW, bar, between, box, dot, n, path, poly, range, text, whole, type Drawing, type Motif, type Point } from './pen';

const shape = (points: Point[], fill: string) => path('M' + points.map(p => p.map(n).join(' ')).join('L') + 'Z', INK, 4, fill);
/** Head and shoulders, standing on `y`. */
const person = (x: number, y: number, s: number, fill: string) =>
  path(`M${n(x - 52 * s)} ${n(y)}C${n(x - 52 * s)} ${n(y - 70 * s)} ${n(x + 52 * s)} ${n(y - 70 * s)} ${n(x + 52 * s)} ${n(y)}Z`, INK, 4, fill) + dot(x, y - 92 * s, 32 * s, fill);
const pick = <T,>(rand: () => number, items: T[]) => items[whole(rand, 0, items.length - 1)];
/** Half of the time, the same drawing seen in a mirror. */
const mirror = (rand: () => number, { art, lead, edge }: Drawing): Drawing =>
  rand() < 0.5 ? { art, lead, edge } : { art: `<g transform="translate(1200) scale(-1 1)">${art}</g>`, lead: lead.map(([x, y]): Point => [n(1200 - x), y]), edge };

const shelf: Motif = ({ line, tint, rand }) => {
  const count = whole(rand, 10, 13), hot = whole(rand, 2, count - 3), raw = range(count).map(i => (i === hot ? 88 : between(rand, 52, 92))), scale = 850 / raw.reduce((a, b) => a + b);
  let art = '', x = 110, lead: Point[] = [];
  const spine = (x: number, y: number, w: number, h: number, fill: string, style: number) =>
    box(x, y, w, h, fill) + (style === 0 ? bar(x + w / 2 - 6, y + 36, 12, h * 0.5, INK) : style === 1 ? bar(x, y + 32, w, 10, INK) + bar(x, y + h - 52, w, 10, INK) : bar(x + 16, y + 34, w - 32, 40, INK));
  for (const i of range(count)) {
    const w = raw[i] * scale, h = i === hot ? 320 : i === count - 1 ? 310 : between(rand, 225, 325);
    art += spine(x, i === hot ? 64 : 455 - h, w, h, i === hot ? YELLOW : rand() < 0.45 ? tint : WHITE, i === hot ? 0 : whole(rand, 0, 2));
    if (i === hot) lead = [[x + w / 2, 350]];
    x += w;
  }
  // The last book leans on the row.
  const foot = x + 280 * Math.sin(0.21);
  art += `<g transform="rotate(-12 ${n(foot)} 455)">${spine(foot, 175, 60, 280, tint, 1)}</g>`;
  return mirror(rand, { art: art + bar(80, 453, 1040, 12, line), lead, edge: 384 });
};

const checklist: Motif = ({ tint, rand }) => {
  const rows = whole(rand, 4, 6), hot = whole(rand, 1, rows - 2), right = rand() < 0.5, step = 384 / rows, size = step * 0.56, done = whole(rand, hot, rows - 1);
  const art = box(240, 66, 720, 390, WHITE) + range(rows).map(i => {
    const y = 69 + i * step, mid = y + step / 2, on = i === hot, bx = 285;
    return (on ? box(right ? 205 : 130, y - 2, 865, step + 4, YELLOW) : '') + box(bx, mid - size / 2, size, size, on ? WHITE : i <= done ? tint : WHITE) +
      (i <= done ? poly([[bx + size * 0.2, mid], [bx + size * 0.45, mid + size * 0.26], [bx + size * 0.95, mid - size * 0.5]], INK, 10) : '') +
      bar(bx + size + 40, mid - 17, between(rand, 330, 500), 13, INK) + bar(bx + size + 40, mid + 9, between(rand, 160, 300), 10, on ? INK : tint);
  }).join('');
  return { art, lead: [[right ? 1015 : 185, 69 + (hot + 0.5) * step]], edge: 71 + (hot + 1) * step };
};

const ladder: Motif = ({ line, tint, rand, count: steps }) => {
  const drawn = whole(rand, 5, 7), count = steps ?? drawn, hot = whole(rand, 2, count - 2), w = 920 / count, first = between(rand, 55, 95), bend = between(rand, 0.8, 1.35);
  const top = (i: number) => 455 - first - (265 - first) * (i / (count - 1)) ** bend;
  const x = (i: number) => 140 + i * w, fx = x(count - 1) + w * 0.42;
  const art =
    poly([[fx, top(count - 1)], [fx, 66]], line, 9) + shape([[fx, 66], [fx + 92, 94], [fx, 124]], tint) +
    range(count).map(i => box(x(i), top(i), w, 455 - top(i), i === hot ? YELLOW : WHITE) + (i === hot ? '' : box(x(i), top(i), w, 24, tint))).join('') +
    person(x(hot) + w / 2, top(hot) - 2, 0.85, WHITE) + poly([[95, 455], [1105, 455]], line, 6);
  return { art, lead: [[x(hot) + w / 2, 430]], edge: 455 };
};

/** A bug walks from page to page. The pages it has seen are tinted. */
const crawler: Motif = ({ line, tint, rand }) => {
  const hot = whole(rand, 1, 4), jig = () => between(rand, -14, 14);
  const cols: Point[][] = range(5).map(c => { const x = 165 + c * 217; return c % 2 ? [[x + jig(), 260 + jig()]] : [[x + jig(), 132 + jig()], [x + jig(), 382 + jig()]]; });
  const flip = rand() < 0.5, all = flip ? cols.map(c => c.map(([x, y]): Point => [1200 - x, y])) : cols;
  const at = (c: number) => (c % 2 ? 0 : 1), seen = range(hot + 1).map(c => (c === hot || c % 2 ? at(c) : whole(rand, 0, 1)));
  if (hot % 2 === 0) all[hot][1][1] = 345;
  const links = range(4).flatMap(c => all[c].flatMap((a, i) => all[c + 1].map((b, k) => ({ a, b, on: c < hot && seen[c] === i && seen[c + 1] === k }))));
  const [hx, hy] = all[hot][at(hot)];
  const bug = [-1, 1].map(s => [[-30, -44], [-10, -16], [12, 18], [32, 48]].map(([a, b]) => poly([[hx, hy + a * 0.7], [hx + s * 40, hy + b - 6], [hx + s * 58, hy + b + 16]], INK, 7)).join('')).join('') +
    `<ellipse cx="${n(hx)}" cy="${n(hy + 12)}" rx="25" ry="36" fill="${INK}"/>` + dot(hx, hy - 34, 17, INK);
  const art = links.map(({ a, b, on }) => poly([a, b], line, on ? 12 : 4)).join('') +
    all.map((col, c) => col.map(([x, y], i) => (c === hot && i === at(hot) ? box(x - 82, y - 100, 164, 200, YELLOW) + bug : box(x - 52, y - 65, 104, 130, seen[c] === i ? tint : WHITE) + text(x - 32, y - 34, 64, 4, INK, rand, 22))).join('')).join('');
  return { art, lead: [[hx, hy + 78]], edge: hy + 100 };
};

/** Prices move in steps in one half of the drawings, in slopes in the other. */
const drop: Motif = ({ line, tint, rand }) => {
  const last = 9, cross = whole(rand, 4, 6), target = between(rand, 235, 275), step = 940 / last, stairs = rand() < 0.5;
  const ys = range(last + 1).map(i => (i < cross ? Math.max(66, Math.min(target - 32, 100 + (target - 150) * (i / (cross - 1)) + (i % 2 ? 1 : -1) * between(rand, 4, 42))) : Math.min(432, target + 62 + (350 - target) * ((i - cross) / (last - cross)) + (i % 2 ? 1 : -1) * between(rand, 2, 30))));
  const pts = ys.flatMap((y, i): Point[] => (stairs && i ? [[130 + i * step, ys[i - 1]], ...(i < last ? [[130 + i * step, y] as Point] : [])] : [[130 + i * step, y]]));
  const under = pts.findIndex(p => p[1] > target), [a, b] = [pts[under - 1], pts[under]], cx = a[0] + ((target - a[1]) / (b[1] - a[1])) * (b[0] - a[0]);
  const x = 130 + (last - 1.5) * step, art = shape([...pts, [1070, 455], [130, 455]], tint) + shape([[cx, target], ...pts.slice(under), [1070, target]], YELLOW) +
    path(`M130 ${n(target)}H${n(cx - 14)}`, INK, 6, 'none', 'stroke-dasharray="20 16"') + poly([[80, target], [130, target]], line, 6) + poly([[1070, target], [1120, target]], line, 6) + poly(pts, INK, line === INK ? 12 : 17) + poly(pts, line, 9);
  return { art: art + poly([[80, 455], [1120, 455]], line, 6), lead: [[n(x), n(target + 34)]], edge: 455 };
};

/** Things for the basket, standing on `y`. */
const goods: ((x: number, y: number, fill: string) => string)[] = [
  (x, y, f) => box(x - 42, y - 130, 84, 130, f) + shape([[x - 42, y - 130], [x - 22, y - 165], [x + 22, y - 165], [x + 42, y - 130]], f) + box(x - 42, y - 95, 84, 36, INK),
  (x, y, f) => path(`M${n(x - 36)} ${y}V${y - 95}C${n(x - 36)} ${y - 125} ${n(x - 15)} ${y - 125} ${n(x - 15)} ${y - 150}V${y - 172}H${n(x + 15)}V${y - 150}C${n(x + 15)} ${y - 125} ${n(x + 36)} ${y - 125} ${n(x + 36)} ${y - 95}V${y}Z`, INK, 4, f) + box(x - 19, y - 178, 38, 20, f),
  (x, y, f) => shape([[x - 4, y - 92], [x + 8, y - 130], [x + 22, y - 124], [x + 8, y - 92]], f) + dot(x, y - 48, 52, f),
  (x, y, f) => shape([[x - 60, y], [x - 60, y - 70], [x + 55, y - 125], [x + 55, y]], f) + dot(x + 20, y - 72, 13, INK) + dot(x - 24, y - 48, 9, INK),
  (x, y, f) => box(x - 38, y - 112, 76, 112, f) + bar(x - 38, y - 86, 76, 12, INK) + bar(x - 38, y - 62, 76, 12, INK),
];

const basket: Motif = ({ line, tint, rand }) => {
  const pool = goods.map(draw => ({ draw, at: rand() })).sort((a, b) => a.at - b.at), left = whole(rand, 2, 3), right = whole(rand, 1, 2), wide = [0, 280, 345, 484];
  const basketAt = (cx: number, count: number, from: number, fill: string) => {
    const w = wide[count], slats = Math.round(w / 62), l = cx - w / 2, r = cx + w / 2;
    return path(`M${l + 14} 290C${l - 6} -12 ${r + 6} -12 ${r - 14} 290`, line, 11) +
      range(count).map(i => pool[from + i].draw(cx + (i - (count - 1) / 2) * 118, 290, (i + from) % 2 ? tint : WHITE)).join('') +
      shape([[l + 12, 290], [r - 12, 290], [r - 46, 455], [l + 46, 455]], fill) +
      range(slats - 1).map(i => { const t = (i + 1) / slats - 0.5; return poly([[cx + t * (w - 24), 300], [cx + t * (w - 92), 453]], INK); }).join('') + box(l, 274, w, 34, fill);
  };
  const x0 = 600 - (wide[left] + wide[right] + 190) / 2, ax = x0 + wide[left] + 38, cx = x0 + wide[left] + 190 + wide[right] / 2;
  const art = basketAt(x0 + wide[left] / 2, left, 0, WHITE) + basketAt(cx, right, left, YELLOW) + poly([[ax, 340], [ax + 114, 340]], line, 12) + poly([[ax + 76, 302], [ax + 114, 340], [ax + 76, 378]], line, 12);
  return { art, lead: [[cx, 425]], edge: 455 };
};

/** Arrows from one corner. The small angle between the two lowest ones means they are alike. */
const vectors: Motif = ({ tint, rand }) => {
  const right = rand() < 0.5, count = whole(rand, 3, 4), low = between(rand, 3, 8), gap = between(rand, 24, 32), rest = count - 2, rad = Math.PI / 180;
  const angles = [low, low + gap, ...range(rest).map(i => low + gap + (84 - low - gap) * ((i + 1) / rest) - between(rand, 0, 12))];
  const spin = (a: number, u: number, v: number): Point => { const x = 130 + u * Math.cos(a) + v * Math.sin(a), y = 435 - u * Math.sin(a) + v * Math.cos(a); return [right ? 1200 - x : x, y]; };
  const arrow = (deg: number, fill: string) => {
    const a = deg * rad, len = Math.min(930 / Math.cos(a), 365 / Math.sin(a)) * between(rand, 0.86, 1), w = 12, h = 38, k = len - 74;
    return shape([spin(a, 0, -w), spin(a, k, -w), spin(a, k, -h), spin(a, len, 0), spin(a, k, h), spin(a, k, w), spin(a, 0, w)], fill);
  };
  const r = 400, wedge = shape([spin(0, 0, 0), ...range(13).map(i => spin((low + (gap * i) / 12) * rad, r, 0))], YELLOW);
  const [x, y] = spin((low + gap * 0.42) * rad, r * 0.72, 0), run = r * 0.72 * Math.cos((low + gap * 0.42) * rad);
  return { art: wedge + angles.map((a, i) => arrow(a, i < 2 ? WHITE : tint)).reverse().join('') + dot(...spin(0, 0, 0), 27, WHITE), lead: [[n(x), n(y)]], edge: n(435 - run * Math.tan(low * rad) + 12) };
};

/** The pencil closes the last circle; the part still to draw is dotted. */
const pencil: Motif = ({ tint, rand }) => {
  const kind = whole(rand, 0, 2), tilt = between(rand, 29, 35), rad = Math.PI / 180, cx = kind === 1 ? 375 : 420, cy = kind === 1 ? 300 : 262, r = kind === 1 ? 135 : 158;
  const on = (deg: number, x = cx): Point => [x + r * Math.cos(deg * rad), cy + r * Math.sin(deg * rad)];
  const end = kind === 1 ? on(28, cx + r) : on(30);
  const arc = (x: number, from: number, to: number, long: number, extra = '') => path(`M${on(from, x).map(n).join(' ')}A${r} ${r} 0 ${long} 1 ${on(to, x).map(n).join(' ')}`, INK, 6, 'none', extra);
  const edgeX = kind === 1 ? cx + r : cx, deg = kind === 1 ? 28 : 30, ring = arc(edgeX, deg + 62, deg, 1) + arc(edgeX, deg, deg + 62, 0, 'stroke-dasharray="1 14"');
  const drawing = kind === 0
    ? ring + shape([on(30), on(150 + between(rand, -15, 15)), on(-90 + between(rand, -35, 35))], tint) + dot(cx, cy, 7, INK)
    : kind === 1
      ? shape([[cx, cy], [cx + r, cy], [cx + r / 2, cy - r * 0.866]], tint) + dot(cx, cy, r, 'none', INK, 6) + ring + dot(cx, cy, 7, INK) + dot(cx + r, cy, 7, INK)
      : shape(range(6).map(i => on(30 + i * 60)), tint) + ring + range(3).map(i => poly([on(30 + i * 60), on(210 + i * 60)], INK, 3)).join('');
  const [tx, ty] = end, half = 37, len = (ty - 92) / Math.sin(tilt * rad), body = len - 84;
  const tool = shape([[0, 0], [78, -half], [78, half]], WHITE) + shape([[0, 0], [28, -half * 0.36], [28, half * 0.36]], INK) + box(78, -half, body - 78, half * 2, YELLOW) + poly([[78, -12], [body, -12]], INK) + poly([[78, 12], [body, 12]], INK) +
    box(body, -half, 34, half * 2, WHITE) + box(body + 34, -half, 50, half * 2, tint);
  const s = body - 62, lx = tx + s * Math.cos(tilt * rad), ly = ty - s * Math.sin(tilt * rad);
  return mirror(rand, { art: box(120, 66, 640, 390, WHITE) + drawing + `<g transform="translate(${n(tx)} ${n(ty)}) rotate(${n(-tilt)})">${tool}</g>`, lead: [[n(lx), n(ly)]], edge: n(ly + half / Math.cos(tilt * rad)) });
};

const play = (x: number, y: number, s: number, fill: string) => shape([[x - s * 0.7, y - s], [x + s, y], [x - s * 0.7, y + s]], fill);

/** Either one player with a queue beside it, or a wall of small screens. */
const talk: Motif = ({ tint, rand }) => {
  if (rand() < 0.5) {
    const left = rand() < 0.5, x = left ? 130 : 410, qx = left ? 830 : 130, seen = between(rand, 120, 330);
    const art = box(x, 66, 660, 390, WHITE) + box(x, 66, 660, 318, YELLOW) + person(x + 190, 384, 1.9, WHITE) + play(x + 440, 215, 72, INK) +
      play(x + 42, 420, 15, INK) + bar(x + 85, 415, 430, 10, tint) + bar(x + 85, 415, seen, 10, INK) + dot(x + 85 + seen, 420, 14, WHITE) + bar(x + 605, 410, 28, 20, INK) +
      range(3).map(i => box(qx, 66 + i * 135, 240, 120, i % 2 ? WHITE : tint) + person(qx + 78, 186 + i * 135, 0.75, i % 2 ? tint : WHITE) + text(qx + 140, 104 + i * 135, 78, 3, INK, rand, 22)).join('');
    return { art, lead: [[x + 560, 355]], edge: 456 };
  }
  const cols = whole(rand, 4, 5), rows = 3, gap = 30, w = (980 - gap * (cols - 1)) / cols, h = 110, hc = whole(rand, 1, cols - 2), hr = whole(rand, 0, 2);
  const art = range(cols * rows).map(i => {
    const c = i % cols, r = Math.floor(i / cols), x = 110 + c * (w + gap), y = 66 + r * (h + gap), hot = c === hc && r === hr;
    return box(x, y, w, h, hot ? YELLOW : (c + r) % 2 ? tint : WHITE) + (hot ? play(x + w / 2, y + h / 2, 34, INK) : person(x + w / 2, y + h, 0.72, (c + r) % 2 ? WHITE : tint));
  }).join('');
  const x = 110 + hc * (w + gap), y = 66 + hr * (h + gap);
  return { art, lead: hr === 2 ? [[x + w / 2, y + h - 8]] : [[x + 4, y + h - 26], [x - gap / 2, y + h - 26]] };
};

const graph: Motif = ({ line, tint, rand }) => {
  const ys = [105, 258, 411], jig = (v: number) => between(rand, -v, v);
  const cols: Point[][] = [[[140, 258 + jig(50)]], ...range(3).map(c => ys.map((y): Point => [350 + c * 250 + jig(30), y + jig(c === 1 ? 6 : 12)])), [[1060, 258 + jig(50)]]];
  const links: [number, number, number][] = [0, 1, 2].flatMap((r): [number, number, number][] => [[0, 0, r], [3, r, 0]]);
  // Each square between two columns gets one slanted link, so links never cross.
  for (const c of [1, 2]) { for (const r of range(3)) links.push([c, r, r]); for (const r of range(2)) links.push(rand() < 0.5 ? [c, r, r + 1] : [c, r + 1, r]); }
  const go = (c: number, r: number) => { const next = links.filter(l => l[0] === c && l[1] === r), turn = next.filter(l => l[2] !== r); return pick(rand, turn.length && rand() < 0.8 ? turn : next)[2]; };
  const way = [0, whole(rand, 0, 2)]; way.push(go(1, way[1])); way.push(go(2, way[2]), 0);
  const steps = way.map((r, c) => cols[c][r]), low = steps.filter((_, c) => c > 0 && c < 4 && way[c] === 2), [lx, ly] = low.length ? pick(rand, low) : pick(rand, [steps[0], steps[4]]);
  const art = links.map(([c, a, b]) => poly([cols[c][a], cols[c + 1][b]], line, 4)).join('') + cols.slice(1, 4).map(c => poly(c, line, 4)).join('') +
    cols.flatMap((col, c) => col.map(([x, y], r) => (way[c] === r ? '' : dot(x, y, 27, rand() < 0.4 ? tint : WHITE)))).join('') +
    steps.map(([x, y]) => dot(x, y, 38, YELLOW, INK, 5)).join('') + poly(steps, INK, 28) + poly(steps, YELLOW, 18) + steps.map(([x, y]) => dot(x, y, 35.5, YELLOW, YELLOW, 0)).join('');
  return { art, lead: [[n(lx), n(ly)]], edge: n(ly + 40) };
};

const machine = (x: number, y: number, w: number, h: number, fill: string, lamp: string) =>
  box(x, y, w, h, fill) + range(3).map(i => { const cy = y + (h * (i + 0.5)) / 3; return (i ? poly([[x, y + (h * i) / 3], [x + w, y + (h * i) / 3]], INK) : '') + dot(x + 22, cy, 7, lamp, INK, 3) + bar(x + 44, cy - 4, w - 62, 8, INK); }).join('');

/** One job, cut into as many pieces as there are machines. */
const cluster: Motif = ({ line, tint, rand }) => {
  const count = whole(rand, 5, 7), turn = 90 + (rand() < 0.5 ? 180 / count : 0), at = (i: number): Point => { const a = ((turn + (i * 360) / count) * Math.PI) / 180; return [600 + 410 * Math.cos(a), 260 + 148 * Math.sin(a)]; };
  const spots = range(count).map(at), hot = pick(rand, range(count).filter(i => spots[i][1] > 320)), [hx, hy] = spots[hot], cut = 330 / count;
  const art = `<ellipse cx="600" cy="260" rx="410" ry="148" fill="none" stroke="${line}" stroke-width="6"/>` +
    spots.map(([x, y], i) => machine(x - 88, y - 52, 176, 104, i === hot ? YELLOW : WHITE, i === hot ? WHITE : tint)).join('') +
    range(count).map(i => box(435 + i * cut, 218, cut, 84, i % 2 ? tint : WHITE)).join('');
  return { art, lead: [[n(hx), n(hy + 35)]], edge: n(hy + 52) };
};

const podium: Motif = ({ line, tint, rand }) => {
  const swap = rand() < 0.5, first = between(rand, 235, 260), second = between(rand, 150, 185), third = between(rand, 98, 122), w = 270, kind = whole(rand, 0, 2);
  const hs = swap ? [third, first, second] : [second, first, third], rank = swap ? [3, 1, 2] : [2, 1, 3];
  const winner = (x: number, y: number, fill: string) => kind === 0 ? person(x, y, 1.05, fill) : kind === 1
    ? box(x - 50, y - 125, 100, 125, fill) + text(x - 30, y - 96, 60, 4, INK, rand, 22)
    : path(`M${x - 40} ${n(y - 108)}H${x - 66}C${x - 66} ${n(y - 66)} ${x - 50} ${n(y - 60)} ${x - 26} ${n(y - 58)}M${x + 40} ${n(y - 108)}H${x + 66}C${x + 66} ${n(y - 66)} ${x + 50} ${n(y - 60)} ${x + 26} ${n(y - 58)}`, line, 9) + path(`M${x - 42} ${n(y - 122)}H${x + 42}C${x + 42} ${n(y - 40)} ${x + 14} ${n(y - 50)} ${x + 12} ${n(y - 20)}H${x + 36}V${n(y)}H${x - 36}V${n(y - 20)}H${x - 12}C${x - 14} ${n(y - 50)} ${x - 42} ${n(y - 40)} ${x - 42} ${n(y - 122)}Z`, INK, 4, fill);
  const art = hs.map((h, i) => {
    const x = 600 + (i - 1) * w, top = 455 - h;
    return box(x - w / 2, top, w, h, i === 1 ? YELLOW : i === (swap ? 2 : 0) ? tint : WHITE) + range(rank[i]).map(k => bar(x + (k - (rank[i] - 1) / 2) * 40 - 9, top + 20, 18, 56, INK)).join('') + winner(x, top - 2, i === 1 ? WHITE : i === (swap ? 2 : 0) ? WHITE : tint);
  }).join('');
  return { art: art + poly([[120, 455], [1080, 455]], line, 6), lead: [[600, 420]], edge: 455 };
};

export const shelves = { shelf, checklist, ladder, crawler, drop, basket, vectors, pencil, talk, graph, cluster, podium } satisfies Record<string, Motif>;
