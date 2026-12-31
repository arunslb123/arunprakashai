import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// Three elevator rides, timed while the elevator moves, and a model whose dial w stands at 2.
const FLOORS = [1, 2, 4], GUESS = [2, 4, 8], REAL = [3, 6, 12], ERROR = [-1, -2, -4], SQUARE = [1, 4, 16];
// One second is U high. The rides stand side by side, each around its middle CX, on the ground BASE.
const CX = [178, 318, 458], U = 20, BASE = 318;
/** Where each of the 21 small squares starts, and which place of which pile it ends in: 7 in every pile. */
const CELLS = (() => {
  const from = SQUARE.flatMap((_, ride) => Array.from({ length: FLOORS[ride] ** 2 }, (_, i) => ({ ride, col: i % FLOORS[ride], row: Math.floor(i / FLOORS[ride]) })));
  const free = [[...Array(7).keys()], [...Array(7).keys()], [...Array(7).keys()]];
  const own = cell => { const place = free[cell.ride].shift(); return place === undefined ? null : { ...cell, pile: cell.ride, place }; };
  const stay = from.map(own), rest = from.filter((_, i) => !stay[i]);
  let k = 0;
  for (const pile of [0, 1]) while (free[pile].length) stay[stay.indexOf(null)] = { ...rest[k], pile, place: free[pile].shift(), order: k++ };
  return stay;
})();

const minus = value => String(value).replace('-', '−');

export default {
  title: 'The loss: how wrong is the model?',
  alt: 'Three elevator rides of 1, 2 and 4 floors. With its dial at 2, the model guesses 2, 4 and 8 seconds. The stopwatch says 3, 6 and 12. The errors are minus 1, minus 2 and minus 4. Each becomes a square of 1, 4 and 16 small squares. The 21 small squares are shared out into three piles of 7, and 7 is the loss.',
  code: `guess = w * floors
error = guess - seconds
square = error ** 2
loss = square.mean()

print(error)
print(square)
print(loss)`,
  steps: [
    { name: 'Three rides', lines: [[], [], []], say: 'Three elevator rides: one floor, two floors and four floors. | A model guesses how many seconds each one takes. | How wrong is it? We want one number for the answer.' },
    { name: 'The guess', lines: [1], say: 'The dial of this model stands at 2. | So it adds 2 seconds for every floor. | It guesses 2, 4 and 8 seconds.' },
    { name: 'The error', lines: [2], say: 'The stopwatch says something else: | 3, 6 and 12 seconds. | Guess minus stopwatch is the error: {−1~minus 1}, | {−2~minus 2}, | {−4~minus 4}.' },
    { name: 'The square', lines: [3], say: 'Now multiply every error by itself. | Each error becomes a square: | 1, 4 and 16. | The minus is gone. | And one big miss counts more than two small ones.' },
    { name: 'The mean', lines: [[4], [4], [4], [6, 7, 8], []], say: 'Last, the mean. All together there are 21 small squares. | Share them out over the three rides, | and each ride gets 7. That one number is the loss. | The program prints all three. | The smaller the loss, the better the model. 0 would mean: every guess is right.' },
  ],
  poster: [3, 2],
  stage(s, T) {
    const cell = (x, y, o = 1) => { if (o > 0.01) s.raw(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${U}" height="${U}" fill="${FILL.coral[0]}" stroke="${FILL.coral[1]}" stroke-width="1.25" opacity="${o.toFixed(2)}"/>`); };
    /** A box of three numbers with its name in the code. */
    const tensor = (y, name, values, { fill = 'white', o = 1, show = () => 1 } = {}) => {
      s.text(20, y + 16, name, { mono: true, anchor: 'start', size: 18, o });
      s.list(108, y, values, { w: 140, h: 32, size: 20, digits: 0, fill, o, show });
    };

    // three buildings, and how far each ride goes up
    const rides = T.off(1, 1, 0.4), H = 46;
    if (rides > 0) CX.forEach((cx, i) => {
      const up = T.on(0, 0, 0.45 * FLOORS[i], 1 + i * 0.8) * FLOORS[i], y = BASE - (up + 1) * H + 5;
      for (let floor = 0; floor < 5; floor++) s.box(cx - 40, BASE - (floor + 1) * H, 80, H, { fill: 'white', radius: 0, o: rides });
      s.box(cx - 19, y, 38, H - 8, { fill: 'blue', o: rides });
      s.raw(`<path d="M${cx} ${y.toFixed(1)}v${H - 8}" stroke="#14204a" stroke-width="1.5" opacity="${rides.toFixed(2)}"/>`);
      s.text(cx, BASE + 24, `${FLOORS[i]} floor${i ? 's' : ''}`, { size: 20, weight: 500, o: rides * T.on(0, 0, 0.4, 1 + i * 0.8) });
      s.box(cx - 40, BASE + 46, 80, 34, { fill: 'green', label: '? s', size: 20, o: T.on(0, 1, 0.4, 0.8 + i * 0.25) * T.off(1, 0) });
    });
    s.text(64, BASE + 63, 'guess', { size: 19, o: T.on(0, 1, 0.4, 0.4) * T.off(1, 0) });
    s.box(20, 100, 88, 84, { fill: 'coral', label: '?', size: 40, weight: 600, o: T.on(0, 2, 0.4) * T.off(1, 0) });
    s.text(64, 206, 'how wrong', { size: 18, o: T.on(0, 2, 0.4) * T.off(1, 0) });

    // what goes in, and the dial
    const used = lerp(1, 0.4, T.on(2, 0));
    s.text(20, 32, 'floors', { mono: true, anchor: 'start', size: 18, o: T.on(1, 0) * used });
    s.list(108, 14, FLOORS, { w: 140, h: 36, size: 20, digits: 0, fill: 'blue', o: T.on(1, 0) * used });
    knob(s, 64, 126, 28, 2, T.on(1, 0, 0.4, 0.2) * used * lerp(1, 0.6, T.on(3, 0)));
    s.text(64, 186, 'w = 2', { mono: true, size: 19, weight: 500, o: T.on(1, 0, 0.4, 0.2) * used });

    // two seconds for every floor
    const faint = lerp(1, 0.16, T.on(3, 1, 0.6)) * T.off(4, 1, 0.5);
    FLOORS.forEach((floors, i) => {
      for (let floor = 0; floor < floors; floor++) {
        const fall = T.on(1, 1, 0.5, 0.35 + floor * 0.38);
        s.box(CX[i] - 46, lerp(56, BASE - (floor + 1) * 2 * U, fall), 44, 2 * U, { fill: 'green', label: '2', size: 19, o: clamp(fall * 3) * faint });
      }
    });

    // what the stopwatch says: all three rides start together
    const time = T.on(2, 0, 1.7, 0.9) * 12;
    REAL.forEach((real, i) => {
      const gone = Math.min(real, time), x = CX[i] + 2;
      if (gone < 0.05) return;
      s.box(x, BASE - gone * U, 44, gone * U, { fill: 'white', o: faint });
      s.raw(`<path d="${Array.from({ length: Math.max(0, Math.ceil(gone) - 1) }, (_, k) => `M${x + 1} ${BASE - (k + 1) * U}h42`).join('')}" stroke="#d3dbf2" opacity="${faint.toFixed(2)}"/>`);
      s.box(x + 8, BASE - gone * U + 7, 28, 24, { fill: 'none', o: 0 });
      s.raw(gone > 1.6 ? `<rect x="${x + 7}" y="${(BASE - gone * U + 6).toFixed(1)}" width="30" height="26" fill="#fff" opacity="${faint.toFixed(2)}"/>` : '');
      s.text(x + 22, BASE - gone * U + 19, Math.floor(gone + 0.001), { size: 20, weight: 600, o: gone > 1.6 ? faint : 0 });
    });
    const watch = T.on(2, 0) * T.off(3, 0), hand = (time / 12) * 2 * Math.PI;
    s.raw(`<g opacity="${watch.toFixed(2)}" stroke="#14204a" stroke-width="2" fill="#fff"><path d="M64 238v-10m-7 0h14" fill="none"/><circle cx="64" cy="267" r="29"/><path d="M64 267L${(64 + 22 * Math.sin(hand)).toFixed(1)} ${(267 - 22 * Math.cos(hand)).toFixed(1)}" stroke-width="3" stroke-linecap="round"/><circle cx="64" cy="267" r="3" fill="#14204a"/></g>`);

    // the gap between guess and stopwatch, then the square of the gap, then the piles
    const cues = [2, 3, 4], sweep = T.on(3, 1, 1.1, 0.2), big = T.on(3, 4) * T.off(4, 0);
    for (const c of CELLS) {
      const k = FLOORS[c.ride], x0 = CX[c.ride] - 34, top = BASE - REAL[c.ride] * U, there = T.on(2, cues[c.ride], 0.4), far = sweep * (k - 1);
      const out = c.col ? clamp(far - (c.col - 1)) : 1, go = T.on(4, 1, 0.55, c.pile === c.ride ? 0.1 + c.place * 0.03 : 0.5 + c.order * 0.13);
      cell(lerp(x0 + (c.col ? c.col - 1 + out : 0) * U, CX[c.pile] - U / 2, go), lerp(top + c.row * U, BASE - (c.place + 1) * U, go), (c.col && out <= 0 ? 0 : there) * (k === 4 ? 1 : lerp(1, 0.4, big)));
    }
    ERROR.forEach((error, i) => {
      const k = FLOORS[i], top = BASE - REAL[i] * U, was = T.on(3, 2, 0.3, i * 0.45), dim = i === 2 ? 1 : lerp(1, 0.4, big);
      s.text(CX[i] - 42, top + (k * U) / 2, minus(error), { size: 22, weight: 600, tone: 'coral', anchor: 'end', o: T.on(2, cues[i], 0.4) * T.off(3, 1, 0.3) });
      s.text(CX[i] - 34 + (k * U) / 2, top - 16, `${minus(error)} × ${minus(error)}${was > 0.5 ? ` = ${SQUARE[i]}` : ''}`, { size: 18, weight: 500, tone: 'coral', o: T.on(3, 1, 0.4, 0.7) * T.off(4, 1, 0.3) * dim });
    });
    s.box(CX[2] - 34, BASE - 12 * U, 4 * U, 4 * U, { fill: 'none', radius: 0, lit: big, o: big });

    // the piles are level: that is the mean
    const level = T.on(4, 2), done = T.on(4, 2, 0.4, 1.1);
    s.line([[108, BASE - 7 * U], [528, BASE - 7 * U]], { tone: 'coral', dash: true, p: level });
    CX.forEach(cx => s.text(cx + 32, BASE - 3.5 * U, '7', { size: 26, weight: 600, o: level }));
    s.line([[108, BASE], [528, BASE]], { tone: '#aab6d8' });

    // the boxes of numbers that the lines make. What the next line needs moves to the top.
    const slot = k => 328 + k * 36, sum = T.off(3, 0, 0.3);
    tensor(slot(0), 'guess', GUESS, { fill: 'green', o: T.on(1, 2) * sum, show: i => T.on(1, 2, 0.3, 0.5 + i * 0.5) });
    tensor(slot(1), 'seconds', REAL, { o: T.on(2, 1, 0.3) * sum, show: i => T.on(2, 1, 0.3, i * 0.5) });
    s.sign(91, slot(1) - 7, '−', { r: 11, size: 19, o: T.on(2, 2, 0.3) * sum });
    tensor(slot(lerp(2, 0, T.on(3, 0, 0.6))), 'error', ERROR, { fill: 'coral', o: T.on(2, 2, 0.3) * T.off(4, 0, 0.3), show: i => T.on(2, cues[i], 0.4) });
    tensor(slot(lerp(1, 0, T.on(4, 0, 0.6))), 'square', SQUARE, { fill: 'coral', o: T.on(3, 2, 0.3), show: i => T.on(3, 2, 0.3, i * 0.45) });
    s.text(318, slot(1) + 20, '1 + 4 + 16 = 21', { size: 20, weight: 500, o: T.on(4, 0, 0.4, 1.8) * T.off(4, 1, 0.3) });
    s.text(318, slot(1) + 20, '21 ÷ 3 = 7', { size: 20, weight: 500, o: T.on(4, 1, 0.4, 0.4) * (1 - done) });
    s.text(20, slot(1) + 20, 'loss', { mono: true, anchor: 'start', size: 18, o: done });
    s.box(108, slot(1) + 2, 420, 36, { fill: 'coral', label: '7', size: 24, weight: 600, radius: 0, o: done, lit: done }); // one number for all three rides

    s.text(318, slot(1) + 60, '0 would mean: every guess is right', { size: 19, o: T.on(4, 4, 0.4, 2) });

    const line = i => T.on(4, 3, 0.3, 0.2 + i * 0.35);
    s.box(282, 66, 246, 92, { o: T.on(4, 3) });
    s.text(272, 80, 'printed', { anchor: 'end', tone: 'soft', size: 17, o: T.on(4, 3) });
    ['tensor([-1., -2., -4.])', 'tensor([ 1.,  4., 16.])', 'tensor(7.)'].forEach((text, i) => s.raw(line(i) > 0.01 ? `<text data-size="16" x="294" y="${92 + i * 26}" font-family="'JetBrains Mono Variable', monospace" font-size="16" fill="#14204a" xml:space="preserve" opacity="${line(i).toFixed(2)}">${text}</text>` : ''));
  },
};

/** A round dial with the settings 0 to 6, the one of the post's drawings. */
function knob(s, cx, cy, r, value, o = 1) {
  if (o < 0.01) return;
  const turn = v => ((135 + v * 45) * Math.PI) / 180, on = (v, far) => [cx + Math.cos(turn(v)) * far, cy + Math.sin(turn(v)) * far], path = (a, b) => `M${a.map(v => v.toFixed(1)).join(' ')}L${b.map(v => v.toFixed(1)).join(' ')}`;
  s.group({ o }, () => {
    s.raw(`<path d="${[0, 1, 2, 3, 4, 5, 6].map(v => path(on(v, r + 3), on(v, r + 7))).join('')}" stroke="#14204a" stroke-width="1.25"/>`);
    for (const v of [0, 1, 2, 3, 4, 5, 6]) s.text(...on(v, r + 16), v, { size: 16, weight: v === value ? 600 : 400, tone: v === value ? 'ink' : 'soft' });
    s.raw(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${FILL.violet[0]}" stroke="${FILL.violet[1]}" stroke-width="1.25"/><circle cx="${cx}" cy="${cy}" r="${r * 0.62}" fill="#fff" fill-opacity=".55"/><path d="${path([cx, cy], on(value, r - 3))}" stroke="#14204a" stroke-width="3.5" stroke-linecap="round"/><circle cx="${cx}" cy="${cy}" r="4" fill="#14204a"/>`);
  });
}
