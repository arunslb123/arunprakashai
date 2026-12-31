import { readFileSync } from 'node:fs';
import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The small 7 and the filter are made by hand, and every sum is worked out here in the same way as F.conv2d does it. The real 7 is the first of the 10,000 test digits.
const PICTURE = [[1, 1, 1, 1, 1], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]], LOWER = [[0, 0, 0, 0, 0], ...PICTURE.slice(0, 4)];
const WINDOW = [[1, 1, 1], [0, 0, 0], [-1, -1, -1]], NINE = [0, 1, 2, 3, 4, 5, 6, 7, 8];
const PLACES = NINE.map(i => [Math.floor(i / 3), i % 3]);
const products = (from, r, c) => NINE.map(i => from[r + Math.floor(i / 3)][c + (i % 3)] * WINDOW[Math.floor(i / 3)][i % 3] + 0);
const convolve = from => from.slice(2).map((_, r) => from[0].slice(2).map((_, c) => products(from, r, c).reduce((a, b) => a + b, 0)));
const MAP = convolve(PICTURE), LOWER_MAP = convolve(LOWER);
const SEVEN = JSON.parse(readFileSync(new URL('../../src/lib/figures/torch3.json', import.meta.url))).seven, REAL = Array.from({ length: 28 }, (_, r) => [...SEVEN.slice(r * 28, r * 28 + 28)].map(letter => parseInt(letter, 16) / 15)), REAL_MAP = convolve(REAL);
const INK = '#14204a', GREY = '#717b9e', VIOLET = '#6a4fd8', AMBER = FILL.amber[1];
const write = value => String(value).replace('-', '−'), sum = values => { const some = values.filter(Boolean); return some.length ? some.map((v, i) => (i ? (v < 0 ? ' − ' : ' + ') : v < 0 ? '−' : '') + Math.abs(v)).join('') : '0'; };
const tint = value => (value > 0 ? `color-mix(in srgb, ${VIOLET} ${Math.round(clamp(value / 3) * 62)}%, #fff)` : value < 0 ? '#e3e8f5' : '#fff');

// Pictures of small squares, one path for each shade and each row, so that a map can be painted row by row.
const rows = (values, colour, levels = 15) => values.map(row => {
  const by = {};
  for (let c = 0; c < row.length;) { const level = Math.round(row[c] * levels); let wide = 1; while (c + wide < row.length && Math.round(row[c + wide] * levels) === level) wide++; if (level) (by[level] ??= []).push(`M${c} 0h${wide + 0.05}v1.05h${-wide - 0.05}z`); c += wide; }
  return Object.entries(by).map(([level, d]) => `<path d="${d.join('')}" fill="${colour(level / levels)}"/>`).join('');
});
const REAL_ROWS = rows(REAL, v => `color-mix(in srgb, ${INK} ${Math.round(v * 100)}%, #fff)`), REAL_MAP_ROWS = rows(REAL_MAP.map(row => row.map(v => v / 3)), v => `color-mix(in srgb, ${v > 0 ? VIOLET : GREY} ${Math.round(Math.abs(v) * 100)}%, #fff)`);

export default {
  title: 'One small window for the whole picture',
  alt: 'A picture of a 7 is a table of 5 by 5 squares, 1 for ink and 0 for paper. A filter of nine weights, 1 in its top row and minus 1 in its bottom row, is laid on the first corner. The nine pairs are multiplied and added up to 3. The filter goes to all nine places, and the nine sums are the feature map: 3, 2, 2 in the top row, where the flat stroke is. When the 7 is drawn one row lower, the 3, 2, 2 stand one row lower too. On a real handwritten 7 the same filter finds the flat stroke again.',
  code: `window = torch.tensor([[1., 1., 1.],
                       [0., 0., 0.],
                       [-1., -1., -1.]])

x = picture.reshape(1, 1, 5, 5)
w = window.reshape(1, 1, 3, 3)
feature_map = F.conv2d(x, w)
print(feature_map.shape)
print(feature_map[0, 0])`,
  steps: [
    { name: 'What to look for', rest: 0.2, lines: [[], [], [1, 2, 3]], say: 'A small picture of a 7: 1 is ink, 0 is paper. | Where is a flat stroke, ink above and paper below? | Nine weights ask that: plus 1 for ink above, minus 1 for ink below. They are a filter.' },
    { name: 'Four numbers', rest: 0.2, lines: [[5], [5], [5], [5], [5], [6]], say: 'First, what comes in: | one picture, | one colour, | 5 rows, | 5 columns. | Then the same for the filter.' },
    { name: 'The first place', rest: 0.2, lines: [[7], [7], [7]], say: '{conv2d~conv two D} lays the filter on the first corner. | Each square is multiplied by the weight on it. | Add up all nine: 3. The filter fits here.' },
    { name: 'Every other place', rest: 0.2, lines: [[7], [7]], say: 'One step to the right there is ink below too, so only 2. | The same nine weights go everywhere, and each place gives one sum.' },
    { name: 'The map', rest: 0.2, lines: [[8], [9]], say: 'Out comes one picture with one map, 3 by 3. | This is a feature map. Its large numbers stand where the stroke is.' },
    { name: 'Wherever it is', lines: [], say: 'Draw the 7 one row lower, and look again. | The 3 and both 2s move down with it. | On a real 7, the same nine weights find the stroke again. | A filter finds its shape wherever it is.' },
  ],
  poster: [2, 2],
  stage(s, T) {
    const t = T.t, at = (step, cue, late = 0) => T.time(step, cue) + late, go = (from, seconds = 0.4) => { const p = clamp((t - from) / seconds); return p < 0.5 ? 2 * p * p : 1 - 2 * (1 - p) ** 2; };
    const settle = T.on(1, 0, 0.7), P = lerp(52, 40, settle), PX = lerp(24, 28, settle), PY = lerp(84, 48, settle), H = 36, HX = 28, HY = 292, W = 84, V = 56, GX = 290, GY = 48, M = 36, MX = 434, MY = 292;
    const real = T.on(5, 2, 0.4), small = 1 - real, lower = T.on(5, 0, 0.7, 0.3), grown = T.on(4, 0, 0.7);

    // where the window stands now, and how far the work at this place is
    const first = at(2, 0, 0.3), second = at(3, 0, 0.2), sweep = at(3, 1, 0.2), pace = (at(4, 0, -0.2) - sweep) / 7, again = at(5, 0, 0.95), quick = 0.2;
    const starts = [first, second, ...[0, 1, 2, 3, 4, 5, 6].map(i => sweep + i * pace)], now = starts.findLastIndex(start => t >= start), lap = Math.min(8, Math.floor((t - again) / quick));
    const steer = (turn, start, seconds) => { const p = go(start, seconds), a = PLACES[Math.max(0, turn - 1)], b = PLACES[turn]; return [lerp(a[0], b[0], p), lerp(a[1], b[1], p)]; };
    const [wr, wc] = lap >= 0 ? steer(lap, again + lap * quick, 0.12) : now >= 0 ? steer(now, starts[now], now > 1 ? Math.min(0.3, pace * 0.4) : 0.5) : [0, 0];

    // ---- the picture
    if (small > 0.01) s.group({ o: small }, () => {
      s.text(PX + 2.5 * P, PY - 21, 'picture', { mono: true, size: 19 });
      const drawing = T.on(0, 0, 0.3);
      PICTURE.forEach((row, r) => row.forEach((value, c) => { s.box(PX + c * P, PY + r * P, P, P, { radius: 0, o: drawing }); if (lower < 0.01 && !value) s.text(PX + (c + 0.5) * P, PY + (r + 0.5) * P, '0', { size: 20, tone: 'soft', o: drawing }); }));
      // the ink, which can move down by a row
      const from = lower > 0.99 ? LOWER : PICTURE, shift = lower > 0.99 ? 0 : lower;
      from.forEach((row, r) => row.forEach((value, c) => {
        const o = r + shift > 4 ? 1 - clamp((r + shift - 4) * 1.6) : 1, y = PY + Math.min(4, r + shift) * P;
        if (value) s.box(PX + c * P, y, P, P, { fill: 'blue', label: '1', size: 20, radius: 0, o: drawing * o });
        else if (lower > 0.99) s.text(PX + (c + 0.5) * P, PY + (r + 0.5) * P, '0', { size: 20, tone: 'soft' });
      }));
      s.text(PX + 2.5 * P, PY + 5 * P + 26, '1 is ink, 0 is paper', { size: 18, tone: 'soft', o: drawing * T.off(1, 0, 0.3) });
    });

    // ---- the question: ink above, paper below. Then the nine weights that ask it.
    const ask = T.on(0, 1, 0.4), weights = T.on(0, 2, 0.5, 0.2), home = settle, Q = 50, QX = 322, QY = 139;
    const lit = T.show([1, 5], [2, 0]);
    if (ask > 0.01 && small > 0.01) s.group({ o: small }, () => {
      const c = lerp(Q, H, home), x0 = lerp(QX, HX, home), y0 = lerp(QY, HY, home);
      NINE.forEach(i => {
        const r = Math.floor(i / 3), x = x0 + (i % 3) * c, y = y0 + r * c;
        s.box(x, y, c, c, { fill: 'white', radius: 0, o: ask });
        if (r === 0) s.raw(`<rect x="${x}" y="${y}" width="${c}" height="${c}" fill="${INK}" opacity="${(ask * (1 - weights)).toFixed(2)}"/>`);
        s.box(x, y, c, c, { fill: r === 0 ? 'violet' : r === 1 ? 'white' : 'grey', radius: 0, label: write(WINDOW[r][i % 3]), size: lerp(25, 19, home), o: weights });
      });
      if (lit > 0.01) s.box(x0, y0, 3 * c, 3 * c, { fill: 'none', radius: 0, lit, o: lit });
      const words = 1 - home;
      s.text(QX + 1.5 * Q, QY - 24, weights > 0.5 ? 'the filter' : 'look for this', { size: 20, weight: 500, o: ask * words * Math.abs(weights - 0.5) * 2 });
      [['ink', 'ink: +1', 0], ['paper', 'ink: −1', 2]].forEach(([a, b, r]) => {
        s.text(QX + 3 * Q + 11, QY + (r + 0.5) * Q, a, { size: 19, anchor: 'start', o: ask * (1 - weights) * words }); s.text(QX + 3 * Q + 11, QY + (r + 0.5) * Q, b, { size: 19, anchor: 'start', weight: 500, tone: r ? 'soft' : 'violet', o: weights * words * go(at(0, 2, r ? 2.9 : 1.6)) });
      });
      s.text(HX + 1.5 * H, 419, 'window', { mono: true, size: 18, o: T.on(1, 0, 0.4, 0.4) });
    });

    // ---- the four numbers of a shape
    const four = T.show([1, 0], [2, 0], 0.3);
    if (four > 0.01) s.group({ o: four }, () => {
      const turned = T.on(1, 5, 0.4), told = [1, 2, 3, 4].map(cue => T.on(1, cue, 0.3));
      s.text(300, 68, turned > 0.5 ? 'w' : 'x', { mono: true, size: 25, weight: 600, anchor: 'start', o: Math.abs(turned - 0.5) * 2 });
      s.text(326, 68, turned > 0.5 ? 'the filter' : 'the picture', { size: 19, tone: 'soft', anchor: 'start', o: Math.abs(turned - 0.5) * 2 });
      [['1', '1', 'picture', 'filter'], ['1', '1', 'colour: grey', 'colour'], ['5', '3', 'rows', 'rows'], ['5', '3', 'columns', 'columns']].forEach(([a, b, word, other], i) => {
        const y = 98 + i * 58, flip = Math.abs(turned - 0.5) * 2, fill = turned > 0.5 ? 'violet' : 'blue';
        s.box(300, y, 50, 44, { fill, o: told[i] }); s.text(325, y + 22, turned > 0.5 ? b : a, { size: 24, weight: 500, o: told[i] * flip }); s.text(366, y + 22, turned > 0.5 ? other : word, { size: 20, anchor: 'start', o: told[i] * flip });
      });
      // what is being counted, shown on the picture
      const on = i => told[i] * (i < 3 ? 1 - told[i + 1] : T.off(1, 5, 0.3));
      s.box(PX, PY, 5 * P, 5 * P, { fill: 'none', radius: 0, lit: on(0), o: on(0) });
      for (let k = 0; k < 5; k++) {
        if (on(2) > 0.01) s.raw(`<rect x="${PX}" y="${PY + k * P + 3}" width="${5 * P}" height="${P - 6}" rx="4" fill="none" stroke="${AMBER}" stroke-width="4" opacity="${(on(2) * go(at(1, 3, k * 0.12), 0.15)).toFixed(2)}"/>`);
        if (on(3) > 0.01) s.raw(`<rect x="${PX + k * P + 3}" y="${PY}" width="${P - 6}" height="${5 * P}" rx="4" fill="none" stroke="${AMBER}" stroke-width="4" opacity="${(on(3) * go(at(1, 4, k * 0.12), 0.15)).toFixed(2)}"/>`);
      }
    });

    // ---- the filter lies on the picture, and the nine pairs are seen larger at the right
    const works = T.on(2, 0, 0.3, 0.3) * T.off(4, 0, 0.4), land = go(first, 0.8), sits = lap >= 0 ? T.on(5, 0, 0.3, 0.85) * (1 - go(again + 9 * quick + 0.2, 0.3)) : works;
    if (sits > 0.01) {
      const fly = lap >= 0 ? 1 : land, x = lerp(HX, PX + wc * P, fly), y = lerp(HY, PY + wr * P, fly), size = lerp(3 * H, 3 * P, fly);
      if (fly < 1) NINE.forEach(i => { const c = size / 3, r = Math.floor(i / 3); s.box(x + (i % 3) * c, y + r * c, c, c, { fill: r === 0 ? 'violet' : r === 1 ? 'white' : 'grey', radius: 0, label: write(WINDOW[r][i % 3]), size: 19, o: 0.85 * sits * (1 - go(first + 0.75, 0.3)) }); });
      s.raw(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${size}" height="${size}" fill="${VIOLET}" fill-opacity="0.14" stroke="${INK}" stroke-width="4" opacity="${sits.toFixed(2)}"/>`);
    }
    if (works > 0.01 && now >= 0) {
      const slow = now < 2, begin = starts[now], pr = Math.round(wr), pc = Math.round(wc), nine = products(PICTURE, ...PLACES[now]), open = go(first + 0.8, 0.4) * works;
      const paired = i => (now === 0 ? go(at(2, 1, 0.1 + i * 0.09), 0.5) : now === 1 ? go(begin + 0.35, 0.3) : 1), joined = i => (now === 0 ? go(at(2, 1, 1.5 + i * 0.07), 0.4) : now === 1 ? go(begin + 1.1 + i * 0.03, 0.35) : 1);
      s.raw(`<path d="M${PX + (wc + 3) * P} ${PY + wr * P}L${GX} ${GY}M${PX + (wc + 3) * P} ${PY + (wr + 3) * P}L${GX} ${GY + 3 * V}" stroke="${INK}" stroke-width="1.25" stroke-dasharray="5 4" fill="none" opacity="${(open * 0.7).toFixed(2)}"/>`);
      s.text(GX + 1.5 * W, 27, 'square × weight', { size: 18, tone: 'soft', o: go(at(2, 1), 0.4) * works });
      NINE.forEach(i => {
        const r = Math.floor(i / 3), c = i % 3, x = GX + c * W, y = GY + r * V, value = PICTURE[PLACES[now][0] + r][PLACES[now][1] + c], made = nine[i], a = paired(i), b = joined(i);
        s.box(x, y, W, V, { radius: 0, o: open });
        // the two numbers leave the picture and the filter, and meet here
        if (slow && b < 1) {
          const dx = b * 12, o = a * (1 - b) * works, tile = (tx, ty, fill, label, fx, fy) => s.box(lerp(now ? tx : fx, tx, a), lerp(now ? ty : fy, ty, a), 30, 38, { fill, label, size: 21, radius: 3, o });
          tile(x + 6 + dx, y + 9, value ? 'blue' : 'white', write(value), PX + (PLACES[now][1] + c) * P + 5, PY + (PLACES[now][0] + r) * P + 1);
          tile(x + W - 36 - dx, y + 9, r === 0 ? 'violet' : r === 1 ? 'white' : 'grey', write(WINDOW[r][c]), HX + c * H + 3, HY + r * H);
          s.text(x + W / 2, y + V / 2, '×', { size: 18, o });
        }
        const seen = slow ? b : go(begin + 0.06, 0.12);
        s.box(x, y, W, V, { fill: made ? 'amber' : 'white', radius: 0, label: write(made), size: 24, tone: made ? undefined : 'soft', o: seen * works });
      });
      s.box(GX, GY, 3 * W, 3 * V, { fill: 'none', radius: 0, lit: open, o: open });
      // the sum, and its way to the map
      const added = now === 0 ? at(2, 2, 0.2) : now === 1 ? begin + 2 : begin + pace * 0.38, told = go(added, slow ? 0.4 : 0.15) * works, total = MAP[PLACES[now][0]][PLACES[now][1]], line = sum(nine);
      s.text(MX - 26, 249, `${line} =`, { size: 23, anchor: 'end', o: told }); s.box(MX - 14, 230, 44, 38, { fill: 'none', label: write(total), size: 25, weight: 600, radius: 3, o: told, lit: told });
      const drop = go(added + (now === 0 ? 1.1 : now === 1 ? 0.7 : pace * 0.2), slow ? 0.6 : pace * 0.25), [mr, mc] = PLACES[now];
      if (drop > 0 && drop < 1) s.box(lerp(MX - 14, MX + mc * M, drop), lerp(230, MY + mr * M, drop), lerp(44, M, drop), lerp(38, M, drop), { fill: 'none', label: write(total), size: lerp(25, 20, drop), weight: 600, radius: 3, o: told, lit: told * (1 - drop) });
    }

    // ---- the map
    const shown = T.on(2, 0, 0.4, 1) * small, m = lerp(M, 58, grown), mx = lerp(MX, 322, grown), my = lerp(MY, 62, grown);
    if (shown > 0.01) s.group({ o: shown }, () => {
      PLACES.forEach(([r, c], i) => {
        const landed = i === 0 ? at(2, 2, 1.9) : i === 1 ? starts[1] + 3.3 : starts[i] + pace * 0.83, fresh = lap >= i && t > again + i * quick + 0.14, value = fresh ? LOWER_MAP[r][c] : MAP[r][c], there = t >= landed && (lap < 0 || fresh || t < again) ? 1 : 0;
        s.raw(`<rect x="${mx + c * m}" y="${my + r * m}" width="${m}" height="${m}" fill="${there ? tint(value) : '#fff'}" stroke="#aab6d8" stroke-width="1.25"/>`);
        s.text(mx + (c + 0.5) * m, my + (r + 0.5) * m, write(value), { size: lerp(20, 26, grown), weight: 600, tone: value > 0 ? 'ink' : 'soft', o: there });
      });
      s.text(mx + 1.5 * m, lerp(419, 40, grown), 'feature_map', { mono: true, size: 18 });
      // the row with the large numbers, and the edge that it belongs to
      const edge = Math.max(T.on(4, 1, 0.4, 1.7) * T.off(5, 0, 0.3), T.on(5, 1, 0.4)), down = lap >= 0 ? 1 : 0;
      s.box(mx, my + down * m, 3 * m, m, { fill: 'none', radius: 0, lit: edge, o: edge });
      s.line([[PX + 2, PY + (1 + down) * P], [PX + 5 * P - 2, PY + (1 + down) * P]], { tone: AMBER, width: 7, p: edge });
      // where the row was before, and its way down
      const was = T.on(5, 1, 0.4, 0.3);
      for (const [x, y, wide, step] of [[PX, PY, 5 * P, P], [mx, my, 3 * m, m]]) {
        s.raw(`<rect x="${x}" y="${y}" width="${wide}" height="${step}" fill="none" stroke="${INK}" stroke-width="2.5" stroke-dasharray="7 5" opacity="${was.toFixed(2)}"/>`);
        s.arrow([[x + wide + 16, y + step * 0.45], [x + wide + 16, y + step * 1.55]], { tone: 'ink', width: 3, p: was });
      }
    });
    // its shape, as line 8 prints it
    const size = T.on(4, 0, 0.4, 0.6) * T.off(5, 0, 0.3), told = [0.9, 1.7, 2.5, 2.9];
    s.text(417, 276, 'its shape', { size: 18, tone: 'soft', o: size });
    ['1', '1', '3', '3'].forEach((label, i) => { const o = go(at(4, 0, told[i]), 0.3) * size, x = 318 + i * 66; s.box(x - 23, 296, 46, 42, { fill: 'violet', label, size: 23, o }); s.text(x, 356, ['picture', 'map', 'rows', 'columns'][i], { size: 17, tone: 'soft', o }); });

    // ---- a real 7, with the same filter
    if (real > 0.01) s.group({ o: real }, () => {
      const c = 9.2, X = 20, Y = 74, X2 = 540 - 26 * c, Y2 = Y + c, begin = at(5, 2, 1.4), line = (at(5, 3, -0.5) - begin) / 26, row = clamp((t - begin) / line, 0, 25.999), r = Math.floor(row), part = row - r, done = t > begin + 26 * line;
      REAL_ROWS.forEach((d, i) => s.raw(`<g transform="translate(${X} ${(Y + i * c).toFixed(1)}) scale(${c})">${d}</g>`));
      s.raw(`<rect x="${X}" y="${Y}" width="${28 * c}" height="${28 * c}" fill="none" stroke="#aab6d8" stroke-width="1.25"/><rect x="${X2}" y="${Y2}" width="${26 * c}" height="${26 * c}" fill="#fff" stroke="#aab6d8" stroke-width="1.25"/>`);
      if (t > begin) REAL_MAP_ROWS.forEach((d, i) => { if (i < r || done) s.raw(`<g transform="translate(${X2} ${(Y2 + i * c).toFixed(1)}) scale(${c})">${d}</g>`); else if (i === r) s.raw(`<g transform="translate(${X2} ${(Y2 + i * c).toFixed(1)}) scale(${c})"><clipPath id="so-far"><path d="M0 0H${(part * 26).toFixed(2)}V1.1H0z"/></clipPath><g clip-path="url(#so-far)">${d}</g></g>`); });
      if (!done) {
        const across = t > begin ? part * 25 : 0;
        s.raw(`<rect x="${(X + across * c).toFixed(1)}" y="${(Y + r * c).toFixed(1)}" width="${3 * c}" height="${3 * c}" fill="${VIOLET}" fill-opacity="0.2" stroke="${INK}" stroke-width="3"/><rect x="${(X2 + across * c).toFixed(1)}" y="${(Y2 + r * c).toFixed(1)}" width="${c}" height="${c}" fill="none" stroke="${INK}" stroke-width="2.5"/>`);
      }
      s.text(X + 14 * c, Y - 24, 'a real 7: 28 × 28', { size: 19, weight: 500 }); s.text(X2 + 13 * c, Y - 24, 'its map: 26 × 26', { size: 19, weight: 500 });
      const key = go(begin + 26 * line, 0.4);
      s.raw(`<rect x="${X2}" y="362" width="20" height="20" fill="${VIOLET}" opacity="${key.toFixed(2)}"/><rect x="${X2}" y="392" width="20" height="20" fill="${GREY}" opacity="${key.toFixed(2)}"/>`);
      s.text(X2 + 30, 372, 'ink above, paper below', { size: 18, anchor: 'start', o: key }); s.text(X2 + 30, 402, 'the other way round', { size: 18, anchor: 'start', o: key });
      // the stroke, and where the map has found it
      const ring = go(at(5, 3, 0.5), 0.5);
      for (const [x, y] of [[X + 5.4 * c, Y + 6.5 * c], [X2 + 4.4 * c, Y2 + 5.5 * c]]) s.raw(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(12.4 * c).toFixed(1)}" height="${(4.2 * c).toFixed(1)}" rx="8" fill="none" stroke="${AMBER}" stroke-width="4.5" opacity="${ring.toFixed(2)}"/>`);
      // the filter itself, still the same nine
      NINE.forEach(i => { const q = Math.floor(i / 3); s.box(X + (i % 3) * 26, 348 + q * 26, 26, 26, { fill: q === 0 ? 'violet' : q === 1 ? 'white' : 'grey', radius: 0, label: write(WINDOW[q][i % 3]), size: 17 }); });
      s.text(X + 92, 387, 'the same nine', { size: 18, tone: 'soft', anchor: 'start' });
    });
  },
};
