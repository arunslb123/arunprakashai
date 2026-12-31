import { readFileSync } from 'node:fs';
import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The trained network with filters that the page's own figure runs (20,490 weights), and the first of the 10,000 test digits. All maps are worked out here, step by step, as the nine layers do it.
// The ten scores are those of the drawings.
const ROOT = new URL('../../', import.meta.url), NET = JSON.parse(readFileSync(new URL('public/data/pytorch/digits-cnn.json', ROOT))).tensors, BYTES = new Int8Array(readFileSync(new URL('public/data/pytorch/digits-cnn.bin', ROOT))), FIGURES = JSON.parse(readFileSync(new URL('src/lib/figures/torch3.json', ROOT)));
const tensor = name => { const { shape, at, scale } = NET[name], n = shape.reduce((a, b) => a * b, 1); return Array.from({ length: n }, (_, i) => BYTES[at + i] * scale); };
const SEVEN = [...FIGURES.seven].map(letter => parseInt(letter, 16) / 15), SCORES = FIGURES.scores;
const conv = (maps, size, weight, bias) => bias.map((b, k) => Array.from({ length: size * size }, (_, i) => {
  const r = Math.floor(i / size), c = i % size; let total = b;
  maps.forEach((map, m) => { for (let y = -1; y < 2; y++) for (let x = -1; x < 2; x++) if (r + y >= 0 && r + y < size && c + x >= 0 && c + x < size) total += map[(r + y) * size + c + x] * weight[(k * maps.length + m) * 9 + (y + 1) * 3 + x + 1]; });
  return total;
}));
const relu = maps => maps.map(map => map.map(v => Math.max(0, v)));
const pool = (maps, size) => maps.map(map => Array.from({ length: (size / 2) ** 2 }, (_, i) => { const r = 2 * Math.floor(i / (size / 2)), c = 2 * (i % (size / 2)); return Math.max(map[r * size + c], map[r * size + c + 1], map[(r + 1) * size + c], map[(r + 1) * size + c + 1]); }));
const FILTERS = tensor('0.weight'), RAW1 = conv([SEVEN], 28, FILTERS, tensor('0.bias')), ONE = relu(RAW1), ONE_SMALL = pool(ONE, 28), RAW2 = conv(ONE_SMALL, 14, tensor('3.weight'), tensor('3.bias')), TWO = relu(RAW2), TWO_SMALL = pool(TWO, 14);
const LONG = TWO_SMALL.flat(), OUT = tensor('7.weight');

const INK = '#14204a', GREY = '#717b9e', VIOLET = '#5b3fd0', r1 = value => value.toFixed(1), write = value => value.toFixed(1).replace('-', '−');
// A map as pictures of squares: one path for each shade in each row. `up` holds what is above 0, `down` what is below.
const drawn = (values, size, most, inky) => Array.from({ length: size }, (_, r) => {
  const by = {}, row = values.slice(r * size, r * size + size).map(v => Math.round(clamp(v / most, -1, 1) * 10));
  for (let c = 0; c < size;) { const level = row[c]; let wide = 1; while (c + wide < size && row[c + wide] === level) wide++; if (level) (by[level] ??= []).push(`M${c} ${r}h${wide + 0.04}v1.04h${-wide - 0.04}z`); c += wide; }
  const paint = keep => Object.entries(by).filter(([level]) => keep(Number(level))).map(([level, d]) => `<path d="${d.join('')}" fill="color-mix(in srgb, ${inky ? INK : Number(level) > 0 ? VIOLET : GREY} ${Math.abs(level) * (Number(level) > 0 ? 10 : 7)}%, #fff)"/>`).join('');
  return { up: paint(level => level > 0), down: paint(level => level < 0) };
});
const top = values => Math.max(0.4, ...values), join = rows => rows.map(row => row.up).join('');
const FRONT = 11, AHEAD = [FRONT, ...ONE.keys()].filter((k, i) => !i || k !== FRONT); // the map in front of the stack: the filter that is most like the one of the film before
const PIC = join(drawn(SEVEN, 28, 1, true)), PAINT1 = RAW1.map((map, k) => drawn(map, 28, top(ONE[k]))), MAPS1 = PAINT1.map(join), SMALL1 = ONE_SMALL.map((map, k) => join(drawn(map, 14, top(ONE[k])))), PAINT2 = RAW2.map((map, k) => drawn(map, 14, top(TWO[k]))), MAPS2 = PAINT2.map(join), SMALL2 = TWO_SMALL.map((map, k) => join(drawn(map, 7, top(TWO[k]))));
const AT = [8, 16]; // the corner of the 4 by 4 squares that are looked at while pooling
const PATCH = Array.from({ length: 16 }, (_, i) => ONE[FRONT][(AT[0] + Math.floor(i / 4)) * 28 + AT[1] + (i % 4)]);

const square = (s, paths, x, y, size, cells, { o = 1, lit = 0, line = '#8369e0' } = {}) => {
  if (o < 0.01) return;
  s.raw(`<g opacity="${o.toFixed(2)}"><rect x="${r1(x)}" y="${r1(y)}" width="${r1(size)}" height="${r1(size)}" fill="#fff"/><g transform="translate(${r1(x)} ${r1(y)}) scale(${(size / cells).toFixed(4)})">${paths}</g><rect x="${r1(x)}" y="${r1(y)}" width="${r1(size)}" height="${r1(size)}" fill="none" stroke="${lit > 0.3 ? INK : line}" stroke-width="${1 + 2 * lit}"/></g>`);
};
/** A stack of maps, seen a little from above and from the right. */
const stack = (s, x, y, size, deep, step, paths, cells, { o = 1, line = '#8369e0', fill = FILL.violet[0] } = {}) => {
  if (o < 0.01) return;
  const d = (deep - 1) * step; let lines = '';
  for (let k = deep - 1; k > 0; k--) lines += `<path d="M${r1(x + k * step)} ${r1(y - k * step)}h${r1(size)}v${r1(size)}" />`;
  s.raw(`<g opacity="${o.toFixed(2)}"><path d="M${r1(x)} ${r1(y)}l${r1(d)} ${r1(-d)}h${r1(size)}v${r1(size)}l${r1(-d)} ${r1(d)}z" fill="${fill}"/><g fill="none" stroke="${line}" stroke-width="${Math.min(1, step / 3).toFixed(2)}">${lines}</g></g>`);
  square(s, paths, x, y, size, cells, { o, line });
};

export default {
  title: 'Smaller pictures, a thicker stack',
  alt: 'A handwritten 7 of 28 by 28 squares goes through a trained network. 16 filters slide over it together and paint 16 maps. ReLU removes what is below 0. Pooling keeps the largest of every 2 by 2 squares, so the maps are 14 by 14. 32 filters look through all 16 maps at once and paint 32 maps, and pooling makes them 7 by 7. Flatten lays them end to end: 1,568 numbers. The last layer turns them into ten scores, and the 7 wins with 13.2. On the way the maps get smaller and the stack gets thicker.',
  code: `cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 10),
)`,
  steps: [
    { name: 'What goes in', rest: 0.2, lines: [], say: 'How does a network with filters read this 7? | Watch two numbers: how large the pictures are, and how many there are.' },
    { name: '16 filters', rest: 0.2, lines: [[2], [2], [3], [2, 3]], say: 'The first layer has 16 filters, found by training. | They slide over the 7 together, and each paints a map of its own. | {ReLU~Rayloo} wipes out all that is below 0. | One picture went in, 16 maps come out.' },
    { name: 'Keep the largest', rest: 0.2, lines: [[4], [4]], say: 'Pooling takes 2 by 2 squares and keeps the largest number. | So each map is half as wide and half as high.' },
    { name: '32 filters', rest: 0.2, lines: [[5], [5], [5], [6, 7]], say: 'The next filter looks through all 16 maps at once, | and paints one new map. | So 32 filters paint 32 maps. | The same two steps make them 7 by 7.' },
    { name: 'Ten scores', rest: 0.2, lines: [[8], [8], [8], [8], [8], [9], [9], [9]], say: 'Flatten lays them end to end: | 32 | times 7 | times 7 | is 1,568 numbers. | The last layer makes ten scores from them. | Violet adds to a score, grey takes away. | The 7 wins.' },
    { name: 'The whole way', lines: [], say: 'So the pictures get smaller, and the stack gets thicker. | A small map says less exactly where something is. | But more maps can look for more things.' },
  ],
  poster: [3, 2],
  stage(s, T) {
    const t = T.t, at = (step, cue, late = 0) => T.time(step, cue) + late, go = (from, seconds = 0.4) => { const p = clamp((t - from) / seconds); return p < 0.5 ? 2 * p * p : 1 - 2 * (1 - p) ** 2; };

    // ---- the shape, always at the same place
    const SHAPES = [[at(0, 1), '1', '28', 'picture'], [at(1, 3, 0.3), '16', '28', 'maps'], [at(2, 1, 0.3), '16', '14', 'maps'], [at(3, 2, 0.6), '32', '14', 'maps'], [at(3, 3, 1.2), '32', '7', 'maps']], k = SHAPES.findLastIndex(([from]) => t >= from);
    if (k >= 0 && t < at(4, 0, 0.4)) {
      const [from, many, large, word] = SHAPES[k], o = go(from, 0.35) * T.off(4, 0, 0.3), fresh = 1 - go(from + 1.6, 0.6), before = SHAPES[k - 1] ?? [];
      s.box(150, 14, 62, 40, { fill: 'violet', label: many, size: 24, weight: 600, o, lit: before[1] !== many ? fresh * o : 0 }); s.text(222, 34, word, { size: 20, anchor: 'start', o });
      s.box(322, 14, 62, 40, { fill: 'blue', label: large, size: 24, weight: 600, o, lit: before[2] !== large ? fresh * o : 0 }); s.text(396, 34, '×', { size: 20, o }); s.box(408, 14, 62, 40, { fill: 'blue', label: large, size: 24, weight: 600, o, lit: before[2] !== large ? fresh * o : 0 });
    }

    // ---- the way so far, drawn to one scale
    const end = T.on(5, 0, 0.8), Z = lerp(1.5, 2.25, end), D = lerp(1.15, 1.7, end), ground = lerp(424, 232, end);
    const STOPS = [
      { x: lerp(14, 14, end), cells: 28, deep: 1, paths: PIC, from: at(1, 0), many: '1', large: '28 × 28' },
      { x: lerp(78, 92, end), cells: 28, deep: 16, paths: MAPS1[FRONT], from: at(2, 0), many: '16', large: '28 × 28' },
      { x: lerp(160, 196, end), cells: 14, deep: 16, paths: SMALL1[FRONT], from: at(3, 0), many: '16', large: '14 × 14' },
      { x: lerp(224, 268, end), cells: 14, deep: 32, paths: MAPS2[1], from: at(3, 3, 0.6), many: '32', large: '14 × 14' },
      { x: lerp(306, 366, end), cells: 7, deep: 32, paths: SMALL2[1], from: at(4, 0), many: '32', large: '7 × 7' },
    ];
    s.line([[14, ground + 0.5], [546, ground + 0.5]], { tone: 'rule', width: 1.5, o: T.on(1, 0) });
    STOPS.forEach(({ x, cells, deep, paths, from }) => stack(s, x, ground - cells * Z, cells * Z, deep, D, paths, cells, { o: go(from, 0.5), line: deep === 1 ? '#6483ec' : '#8369e0' }));

    // ---- the 7
    const seven = T.off(1, 3, 0.4), small = T.on(1, 0, 0.7), S7 = lerp(252, 168, small), X7 = lerp(154, 22, small), Y7 = lerp(108, 116, small);
    square(s, PIC, X7, Y7, S7, 28, { o: T.on(0, 0, 0.3) * seven, line: '#6483ec' });

    // ---- 16 filters slide at the same time, and 16 maps are painted
    const M = 62, G = 5, GX = 272, GY = 72, begin = at(1, 1, 0.3), slide = (at(1, 2, -0.3) - begin) / 28, row = clamp((t - begin) / slide, 0, 28), clean = T.on(1, 2, 0.6, 0.3), gather = T.on(1, 3, 0.9, 0.2), SX = 70, SY = 184, SS = 140, SD = 7;
    if (t > at(1, 0) && t < at(2, 0, 0.1)) {
      const order = [...ONE.keys()].sort((a, b) => AHEAD.indexOf(b) - AHEAD.indexOf(a));
      order.forEach(i => {
        const depth = AHEAD.indexOf(i), o = go(at(1, 0, 0.5 + i * 0.07), 0.35), x = lerp(GX + (i % 4) * (M + G), SX + depth * SD, gather), y = lerp(GY + Math.floor(i / 4) * (M + G), SY - depth * SD, gather), size = lerp(M, SS, gather);
        const painted = PAINT1[i].slice(0, Math.floor(row)), ups = painted.map(line => line.up).join(''), downs = painted.map(line => line.down).join('');
        square(s, `${downs ? `<g opacity="${(1 - clean).toFixed(2)}">${downs}</g>` : ''}${ups}`, x, y, size, 28, { o });
        if (depth) s.raw(`<rect x="${r1(x)}" y="${r1(y)}" width="${r1(size)}" height="${r1(size)}" fill="${FILL.violet[0]}" stroke="#8369e0" opacity="${(gather * o).toFixed(2)}"/>`);
        // the filter: nine weights, violet above 0 and grey below
        const f = go(begin - 0.3, 0.5), q = lerp(M / 3 - 4, 6, f), fx = lerp(x + 6, x + M - 19, f), fy = lerp(y + 6, y + M - 19, f), gone = 1 - clean, strong = Math.max(...FILTERS.slice(i * 9, i * 9 + 9).map(Math.abs));
        if (o * gone > 0.01) s.raw(`<g opacity="${(o * gone).toFixed(2)}">${[0, 1, 2, 3, 4, 5, 6, 7, 8].map(w => { const v = FILTERS[i * 9 + w] / strong; return `<rect x="${r1(fx + (w % 3) * q)}" y="${r1(fy + Math.floor(w / 3) * q)}" width="${r1(q)}" height="${r1(q)}" fill="color-mix(in srgb, ${v > 0 ? VIOLET : GREY} ${Math.round(Math.abs(v) * 90)}%, #fff)" stroke="#aab6d8" stroke-width="0.7"/>`; }).join('')}</g>`);
      });
      s.raw(`<rect x="${r1(X7 - S7 / 28)}" y="${r1(Y7 - S7 / 28)}" width="${r1(S7 * 30 / 28)}" height="${r1(S7 * 30 / 28)}" fill="none" stroke="#6483ec" stroke-dasharray="5 4" stroke-width="1.25" opacity="${(T.on(1, 0, 0.4, 0.8) * T.off(1, 2, 0.3)).toFixed(2)}"/>`);
      // the window on the 7: every one of the 16 stands at the same place
      const run = T.show([1, 1], [1, 2], 0.3), u = S7 / 28;
      if (run > 0.01) {
        const r = Math.min(27, Math.floor(row)), part = row - r, cx = clamp(part) * 27;
        s.raw(`<rect x="${r1(X7 + (cx - 1) * u)}" y="${r1(Y7 + (r - 1) * u)}" width="${r1(3 * u)}" height="${r1(3 * u)}" fill="${FILL.amber[0]}" fill-opacity="0.6" stroke="${INK}" stroke-width="2.5" opacity="${run.toFixed(2)}"/>`);
      }
      s.text(22 + 84, 310, 'dashed: the rim of zeros', { size: 17, tone: 'soft', o: T.on(1, 0, 0.4, 0.6) * T.off(1, 2, 0.3) });
      const key = T.show([1, 2], [1, 3], 0.3);
      s.raw(`<g opacity="${key.toFixed(2)}"><rect x="30" y="296" width="18" height="18" fill="${VIOLET}"/><rect x="30" y="322" width="18" height="18" fill="${GREY}" opacity="${(1 - 0.75 * clean).toFixed(2)}"/></g>`);
      s.text(58, 305, 'above 0: stays', { size: 17, anchor: 'start', o: key }); s.text(58, 331, 'below 0: gone', { size: 17, anchor: 'start', o: key });
    }

    // ---- pooling: one part of the front map, larger
    const near = T.on(2, 0, 0.4), halve = T.on(2, 1, 0.8, 0.2), out2 = T.off(3, 0, 0.3), u1 = SS / 28, C = 42, QX = 350, QY = 128;
    if (near > 0.01 && out2 > 0.01) s.group({ o: out2 }, () => {
      stack(s, SX, SY + (SS - lerp(SS, SS / 2, halve)), lerp(SS, SS / 2, halve), 16, SD, halve < 0.5 ? MAPS1[FRONT] : SMALL1[FRONT], halve < 0.5 ? 28 : 14, {});
      const look = near * T.off(2, 0, 0.5, 3.3), ax = SX + AT[1] * u1, ay = SY + AT[0] * u1;
      if (look > 0.01) s.raw(`<g opacity="${look.toFixed(2)}"><rect x="${ax}" y="${ay}" width="${4 * u1}" height="${4 * u1}" fill="none" stroke="${FILL.amber[1]}" stroke-width="3"/><path d="M${ax + 4 * u1} ${ay}L${QX} ${QY}M${ax + 4 * u1} ${ay + 4 * u1}L${QX} ${QY + 4 * C}" stroke="${FILL.amber[1]}" stroke-width="1.5"/></g>`);
      const best = b => { let win = -1; for (let i = 0; i < 16; i++) if (Math.floor(i / 8) * 2 + Math.floor((i % 4) / 2) === b && (win < 0 || PATCH[i] > PATCH[win])) win = i; return win; };
      const scale = top(ONE[FRONT]), pick = b => go(at(2, 0, 1.7 + b * 0.35), 0.25), pull = T.on(2, 0, 0.6, 3.3);
      PATCH.forEach((v, i) => {
        const x = QX + (i % 4) * C, away = T.on(2, 1, 0.8, 0.2), y = QY + Math.floor(i / 4) * C, b = Math.floor(i / 8) * 2 + Math.floor((i % 4) / 2), win = best(b) === i;
        s.raw(`<rect x="${x}" y="${y}" width="${C}" height="${C}" fill="color-mix(in srgb, ${VIOLET} ${Math.round(v / scale * 60)}%, #fff)" stroke="#aab6d8" opacity="${(near * (1 - pull) * (1 - away)).toFixed(2)}"/>`);
        s.text(x + C / 2, y + C / 2, write(v), { size: 18, o: near * (win ? 1 - pick(b) : 1 - pull) });
        if (win) { const tx = QX + C + (b % 2) * C, ty = QY + C + Math.floor(b / 2) * C; const u = 5, hx = SX + (AT[1] / 2 + b % 2) * u, hy = SY + SS / 2 + (AT[0] / 2 + Math.floor(b / 2)) * u; s.box(lerp(lerp(x, tx, pull), hx, away), lerp(lerp(y, ty, pull), hy, away), lerp(C, u, away), lerp(C, u, away), { fill: 'amber', label: away < 0.05 ? write(v) : undefined, size: 18, weight: 600, radius: 0, o: pick(b) * near * T.off(2, 1, 0.4, 1.3), lit: pick(b) * (1 - away) }); }
      });
      for (const [dx, dy, w, h] of [[2, 0, 0, 4], [0, 2, 4, 0]]) s.raw(`<path d="M${QX + dx * C} ${QY + dy * C}l${w * C} ${h * C}" stroke="${INK}" stroke-width="2.5" opacity="${(near * (1 - pull)).toFixed(2)}"/>`);
      s.text(QX + 2 * C, QY - 20, pull < 0.5 ? '4 blocks of 2 × 2' : '4 numbers are left', { size: 18, tone: 'soft', o: near * T.off(2, 1, 0.3) });
      s.text(QX + 2 * C, 190, 'each map had\n784 numbers, and\nnow it has 196', { size: 19, weight: 500, o: T.on(2, 1, 0.4, 1.1) });
    });

    // ---- the second layer: a window that goes through all 16 maps
    const two = T.on(3, 0, 0.4), left = T.off(4, 0, 0.4), PX = 40, PY = 236, PS = 98, PD = 6, N = 32, NG = 4, NX = 258, NY = 84, half = T.on(3, 3, 0.8, 0.9), wipe = T.on(3, 3, 0.5, 0.1);
    const through = (from, to) => clamp((t - from) / ((to - from) / 14), 0, 14), alone = through(at(3, 1, 0.1), at(3, 2, -0.15)), rest = through(at(3, 2, 0.35), at(3, 3, -0.1)), line2 = t < at(3, 2, 0.2) ? alone : rest; // one filter goes first, then the other 31 together
    if (two > 0.01 && t < at(4, 0, 0.1)) {
      const o = two * T.off(3, 3, 0.4, 0.5);
      stack(s, PX, PY, PS, 16, PD, SMALL1[FRONT], 14, { o });
      if (o > 0.01) {
        const u = PS / 14, r = Math.min(13, Math.floor(line2)), moves = t > at(3, 1, 0.1), cx = moves ? clamp(line2 - r) * 13 : 6, ry = moves ? r : 5, x = PX + (cx - 1) * u, y = PY + (ry - 1) * u, d = 15 * PD * go(at(3, 0, 1.6), 0.9), w = 3 * u;
        s.raw(`<g opacity="${o.toFixed(2)}" stroke="${INK}" stroke-width="2" stroke-linejoin="round"><path d="M${r1(x)} ${r1(y)}l${r1(d)} ${r1(-d)}h${r1(w)}v${r1(w)}l${r1(-d)} ${r1(d)}z" fill="#8369e0" fill-opacity="0.8"/><path d="M${r1(x + w)} ${r1(y)}l${r1(d)} ${r1(-d)}"/><rect x="${r1(x)}" y="${r1(y)}" width="${r1(w)}" height="${r1(w)}" fill="${FILL.amber[0]}" stroke-width="2.5"/></g>`);
      }
      const under = (text, o) => s.text(NX + 4 * (N + NG), NY + 4 * (N + NG) + 24, text, { size: 19, weight: 500, o });
      under('one filter: 3 × 3 squares,\n16 maps deep', T.on(3, 0, 0.4, 1.4) * T.off(3, 1, 0.2)); under('one filter makes one map', T.on(3, 1, 0.3, 0.25) * T.off(3, 2, 0.2)); under('32 filters make 32 maps', T.on(3, 2, 0.3, 0.25) * T.off(3, 3, 0.3));
      // the 32 new maps
      const grow = T.on(3, 3, 0.8, 0.9), XX = lerp(NX, 44, grow), YY = lerp(NY, 84, grow), pitch = lerp(N + NG, 60, grow), box = lerp(N, 54, grow);
      MAPS2.forEach((_, i) => {
        const x = XX + (i % 8) * pitch, y = YY + Math.floor(i / 8) * (pitch - lerp(0, 2, grow)), shown = go(i ? at(3, 2, i * 0.012) : at(3, 0, 1.4), 0.3) * T.off(4, 0, 0.01, 0), painted = PAINT2[i].slice(0, Math.floor(i ? (t < at(3, 2, 0.2) ? 0 : rest) : alone));
        if (half < 0.5) square(s, `<g opacity="${(1 - wipe).toFixed(2)}">${painted.map(p => p.down).join('')}</g>${painted.map(p => p.up).join('')}`, x, y, box, 14, { o: shown, lit: i ? 0 : T.show([3, 1], [3, 2], 0.2) });
        else square(s, SMALL2[i], x, y, box, 7, { o: shown });
      });
    }

    // ---- one long list, then ten scores
    const LX = 14, LW = 532, LY = 120, LH = 40, w = LW / 32;
    if (t >= at(4, 0) && T.off(5, 0, 0.4) > 0.01) s.group({ o: T.off(5, 0, 0.4) }, () => {
      const lay = i => go(at(4, 0, 0.2 + i * 0.035), 0.5), lines = T.on(4, 5, 0.5);
      TWO_SMALL.forEach((map, i) => {
        const p = lay(i), x0 = 44 + (i % 8) * 60, y0 = 84 + Math.floor(i / 8) * 58, x = lerp(x0, LX + i * w, p), y = lerp(y0, LY, p);
        if (p < 1) square(s, SMALL2[i], x, y, lerp(54, w, p), 7, { o: 1 - go(at(4, 0, 0.5 + i * 0.035), 0.25) });
        const list = go(at(4, 0, 0.45 + i * 0.035), 0.25), most = top(TWO[i]);
        if (list > 0.01) s.raw(`<g opacity="${list.toFixed(2)}"><rect x="${(LX + i * w).toFixed(2)}" y="${LY}" width="${w.toFixed(2)}" height="${LH}" fill="#fff"/>${map.map((v, j) => (v / most > 0.05 ? `<rect x="${(LX + (i + j / 49) * w).toFixed(2)}" y="${LY}" width="${(w / 49 + 0.05).toFixed(2)}" height="${LH}" fill="color-mix(in srgb, ${VIOLET} ${Math.round(clamp(v / most) * 100)}%, #fff)"/>` : '')).join('')}</g>`);
      });
      s.raw(`<rect x="${LX}" y="${LY}" width="${LW}" height="${LH}" fill="none" stroke="#8369e0" stroke-width="1.25" opacity="${lay(31).toFixed(2)}"/>`);
      // the length of the list, number by number as it is said, with one of the 32 pieces marked
      [['32', 'maps', 128, 1], ['7', 'rows', 222, 2], ['7', 'columns', 314, 3], ['1,568', 'numbers', 424, 4]].forEach(([number, word, x, cue], i) => {
        const o = T.on(4, cue, 0.25);
        s.text(x, 32, number, { size: 27, weight: 600, o }); s.text(x, 62, word, { size: 18, tone: 'soft', o }); if (i) s.text([0, 175, 266, 366][i], 32, i < 3 ? '×' : '=', { size: 25, o });
      });
      const piece = T.on(4, 2, 0.3) * T.off(4, 5, 0.3), px = LX + 13 * w;
      s.raw(`<rect x="${r1(px - 1)}" y="${LY - 4}" width="${r1(w + 2)}" height="${LH + 8}" fill="none" stroke="${INK}" stroke-width="3" opacity="${piece.toFixed(2)}"/>`); s.text(px + w / 2, LY + LH + 26, 'one map: 49 numbers', { size: 19, weight: 500, o: piece });
      s.text(272, 98, 'violet adds to a score', { size: 19, weight: 600, tone: 'violet', anchor: 'end', o: T.on(4, 6, 0.3) }); s.text(288, 98, 'grey takes away', { size: 19, weight: 600, tone: '#5f6989', anchor: 'start', o: T.on(4, 6, 0.3, 1.3) });
      // each digit weighs all of them: a line for each map, as thick as what it adds for the digit
      const DX = d => 41 + d * 53, DY = 268, each = (at(4, 6) - at(4, 5) - 0.4) / 10, turn = d => at(4, 5, 0.3 + d * each), held = T.on(4, 6, 0.3), won = T.on(4, 7, 0.3);
      const fan = (d, o) => { if (o < 0.02) return; let up = '', down = ''; TWO_SMALL.forEach((map, i) => { const part = map.reduce((a, v, j) => a + v * OUT[d * 1568 + i * 49 + j], 0), thick = Math.min(8, Math.abs(part) * 1.7); if (thick > 0.25) { const path = `<path d="M${r1(LX + (i + 0.5) * w)} ${LY + LH}L${r1(DX(d))} ${DY - 19}" stroke-width="${r1(thick)}"/>`; if (part > 0) up += path; else down += path; } }); s.raw(`<g fill="none" opacity="${(o * 0.75).toFixed(2)}"><g stroke="${GREY}">${down}</g><g stroke="${VIOLET}">${up}</g></g>`); };
      if (held < 1) for (let d = 0; d < 10; d++) fan(d, go(turn(d), 0.1) * (1 - go(turn(d) + each + 0.02, 0.1)) * (1 - held));
      const away = T.on(4, 6, 0.25, 1.3) * (1 - won);                              // the 7 for violet, the 6 for grey, and the 7 again
      fan(7, held * (1 - away)); fan(6, away);
      [[7, held * (1 - away)], [6, away]].forEach(([d, o]) => { if (o > 0.01) s.raw(`<circle cx="${DX(d)}" cy="${DY}" r="22" fill="none" stroke="${INK}" stroke-width="3" opacity="${o.toFixed(2)}"/>`); });
      SCORES.forEach((score, d) => { const win = d === 7; s.sign(DX(d), DY, d, { r: 19, size: 21, fill: win && won > 0.5 ? 'green' : 'violet', o: lines }); s.box(DX(d) - 25, DY + 28, 51, 32, { fill: win && won > 0.5 ? 'green' : 'white', label: write(score), size: 17, weight: win ? 600 : 400, radius: 2, o: go(turn(d) + 0.1, 0.2), lit: win ? won : 0 }); });
    });

    // ---- the end of the way: the list and the ten scores join, and the two numbers are read along it
    const list = T.on(5, 0, 0.5, 0.4), about = (i, late) => go(at(5, 0, late + i * 0.22), 0.3);
    if (T.on(5, 0) > 0) {
      s.raw(`<g opacity="${list.toFixed(2)}"><rect x="446" y="${ground - 9}" width="62" height="9" fill="${FILL.violet[0]}" stroke="#8369e0"/><rect x="526" y="${ground - 52}" width="20" height="52" fill="${FILL.green[0]}" stroke="#3fa58c"/></g>`);
      s.text(477, ground - 27, '1,568', { size: 19, weight: 600, o: about(5, 0.6) }); s.text(536, ground - 70, '10', { size: 19, weight: 600, o: about(6, 0.6) });
      const SIZES = [[45, '28 × 28', 0], [213, '14 × 14', 2], [374, '7 × 7', 4]], foot = ground + 26;
      SIZES.forEach(([x, label, i]) => s.text(x, foot, label, { size: 20, weight: 600, tone: 'blue', o: about(i, 0.9) }));
      SIZES.slice(1).forEach(([x], i) => s.arrow([[SIZES[i][0] + 46, foot], [x - 44, foot]], { tone: 'blue', o: about(2 * i + 1, 0.95) }));
      STOPS.forEach(({ x, cells, deep, many }, i) => s.text(x + cells * Z / 2 + (deep - 1) * D, ground - cells * Z - (deep - 1) * D - 17, many, { size: 21, weight: 600, tone: 'violet', o: about(i, 1.9) }));
      // less exactly where, and more to look for
      [['how exactly it says where', 'blue', [1, 0.5, 0.25]], ['how many things it looks for', 'violet', [1 / 32, 0.5, 1]]].forEach(([words, fill, shares], k) => {
        const o = T.on(5, k + 1, 0.4), y = 336 + k * 74, h = 17;
        s.text(280, y - 32, words, { size: 20, weight: 600, tone: fill, o });
        s.raw(`<path d="M50 ${y - h * shares[0]}L280 ${y - h * shares[1]}L510 ${y - h * shares[2]}V${y + h * shares[2]}L280 ${y + h * shares[1]}L50 ${y + h * shares[0]}Z" fill="${FILL[fill][0]}" stroke="${FILL[fill][1]}" stroke-width="1.25" stroke-linejoin="round" opacity="${o.toFixed(2)}"/>`);
      });
    }
  },
};
