import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The first four birds of the table, standardised and rounded, and the weights that the block `matrix` chooses.
const FOUR = [[-1.1, -0.1, -1.1, -0.7], [-1.5, -0.1, -1.1, -1.2], [1.9, -0.7, 2.1, 1.8], [-1, 1.5, -0.7, -0.3]], SEX = ['female', 'female', 'male', 'male'];
const WEIGHTS = [1, 3, -1, 4], BIAS = 0.1, NAMES = ['bill length', 'bill depth', 'flipper length', 'body mass'], MEASURED = ['37.6 mm', '17.0 mm', '185 mm', '3,600 g'];
const PRODUCTS = FOUR.map(row => row.map((value, i) => value * WEIGHTS[i])), SCORES = PRODUCTS.map(row => row.reduce((a, b) => a + b, BIAS));
const write = (value, digits = 1) => value.toFixed(digits).replace('-', '−');

// All 333 birds, four letters each: A is -2.1, B is -2.0 and so on.
const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz';
const X = 'KUKOGUKJoOqnLkOSRZPSRcOPdRULUGibgRpnYWQOiSmiIeLQANMHZVOOKbCMJSKMcHfkMVOHkfSVJYOLEVNJLUHJjGhiYDbWUHaYaMihQpRYIbJMJaFSNVSNKkOWlkYZNnOSUaWMISHFgPpqaZRKMVUQUSLGRhTYkVokZIbVObOSQXIJNiRbCfOOGXOPPZLJfQglUfScQSLJPcJNaMfhiWomGQRLIcNNCQFGTnSZHcLIRIbbLZOLYUSNOUEMYEfcHgNQRcVTXHZfaOffiZSPXMifdRikbWKPcKgceXOMHVLPhKmfNWLQUHhaMqOQUCbYTWLLTDaSgKgceQkracOMeLkjYURPMYHOKgHKeKidhMllOfJbZHbcQaYWgQdkIcQNeFbYOeMWYIccVEgekaVTljSPOYQJZBcZLcOPhdTQOVQMMXOKaZPNSfRTZFgXfKolOZQWPVLMIURLYEeYGeLQFZOMXHffYKifYEbVQeaWjdLKNYMKXEdcNcOWHYRMePpoPUOPjaSQXBdgiiXTZLfgIZIJicVYffUQYDebfOgpNYLNaYQQQXOScKheJmUQZJjiieXULaKSjRplQlQNJhJScTUSgTpnUFaahiVTheWQMeOOhOkoFPLHSWHOdHXaMUMGaHdYjlQQZaFKKdHOTXSbTbSUQDebkhZSMdKPNnOPKPJIifbUQfMUZeSVZeRVfJiheOajaCbZbIkdNeOaTAffEbJLShSWWWiiIgQMhLgfUgSNPeHSNpSVFhQVifSNbSPDiOmhcKfngLhnMVHQaNjfkUplcbRRcIdbHhOQPeQQPZRKMfRMLSTRSCbVDVKMIYKPyUpraQflIVJFQfIMZrQVjjTPMXLNrjZThPmkrUomiKklqPppWZbTgPmnHSOHdGbaVEaWGXOJZXLPKcBJhGhnfhbSSqOVHVLJJTPHTDdeeFiikeSMYdMNfLjuGUNLYhQNfQpoKcQGaGbdUcPUbDeehkSKQbRSTTLLQcNLMdHQFZPPfQlnQkXbaGfdiRirhhQQTcRWEaLGaSNPdIdpjgQPKaQQgcROOkUSgPljYJdhYOfifjXTGZWNRbRWdNjgYHdcPcSXLgNSaHgePfUTQaPThPkllNjkHZOMYlOaYEaVYRkqWiSYKfQQaKgbLXLMQeJSknbcvYHPYYTSTGbbYSOKMkOSScHNKcUYnjYZfOgecGbacFddghSSaJghWIedooVWOeJNjfVSbMkiKjTNXHbYHQLNNTFKfaRYnOilaYOPdLblJUKHfidWbNfeHWLKQTOPNaLYfHdagMilZGibgaQQEpTYgWTPVDaXULdbhZOMRcWRShUThbUM'.match(/.{4}/g).map(bird => [...bird].map(letter => LETTERS.indexOf(letter) / 10 - 2.1));
// The random weights of a new nn.Linear(4, 16), one column for each neuron, and its random biases.
const LAYER = [
  [0, -0.19, -0.04, -0.48, 0.2, 0.18, -0.08, -0.31, -0.32, -0.29, 0.03, -0.36, -0.22, 0.2, 0.09, 0.23],
  [0.27, 0.13, 0.13, -0.33, 0.3, 0.42, 0.05, -0.13, -0.23, 0.43, -0.26, -0.26, -0.02, 0.07, -0.39, 0.2],
  [-0.41, -0.01, -0.15, -0.21, -0.34, -0.1, 0.45, -0.19, -0.35, 0.22, 0.08, 0.32, 0.32, 0.34, -0.35, -0.3],
  [-0.37, 0.4, -0.1, 0.02, -0.22, 0.37, -0.46, 0.43, -0.47, 0.24, -0.47, 0.29, 0.5, -0.29, -0.26, 0.15]];
const BIASES = [0.27, -0.06, 0.02, 0.12, 0.31, 0.48, -0.39, -0.18, 0.2, 0.41, 0.44, 0.44, 0.1, -0.43, 0.05, -0.31];
/** The cells of a table with 333 rows, painted in nine strengths of one colour. Each strength is one path, so that the picture stays light. */
const paint = (rows, strength) => {
  const parts = Array.from({ length: 9 }, () => []);
  rows.forEach((row, r) => row.forEach((value, c) => parts[Math.round(clamp(strength(value)) * 8)].push([r, c])));
  return parts;
};
const BIRDS = paint(X, value => (value + 2) / 4.4), ONE = paint(X.map(row => [row.reduce((sum, value, i) => sum + value * WEIGHTS[i], BIAS)]), score => (score + 8) / 16);
const SIXTEEN = paint(X.map(row => LAYER[0].map((_, n) => row.reduce((sum, value, i) => sum + value * LAYER[i][n], BIASES[n]))), score => (score + 1.6) / 3.2);

export default {
  title: 'A table times a table',
  alt: 'A penguin is described by four numbers, and a neuron has four weights and a bias. The four numbers of the first bird stand beside the four weights. Each pair is multiplied, and everything is added up, with the bias: minus 3.0. That is under 0, so the bird is female. The same weights give the next three birds minus 5.4, 5.0 and 3.1: female, male, male. Then one line of code does it for all 333 birds. A table of 333 by 4 times a table of 4 by 1 gives 333 by 1. A layer of 16 neurons has 16 columns of weights, and gives 333 by 16.',
  code: `w = torch.tensor([[1.], [3.], [-1.], [4.]])
b = 0.1
four = x[:4].round(decimals=1)
print(four)
print(four @ w + b)

scores = x @ w + b
print(x.shape, w.shape)
print(scores.shape)
layer = nn.Linear(4, 16)
print(layer(x).shape)`,
  steps: [
    { name: 'One penguin', lines: [[], [], []], say: 'Is this penguin a male or a female? | We know its bill length, bill depth, flipper length and body mass. | Each number then says: how far from the average bird?' },
    { name: 'Weights and birds', lines: [[1], [2], [3, 4]], say: 'Our neuron has four weights, one for each number, | and a bias. | Line 3 takes four birds, one in each row.' },
    { name: 'One row, one score', lines: [[5], [5], [5], [5]], say: 'Line 5 puts the first bird beside the weights. | Multiply each pair. | Add it all up, with the bias: minus 3. | Under 0 means female. That is right.' },
    { name: 'The same weights again', lines: [[5], [5]], say: 'The next bird meets the same weights: minus 5.4. | Then {5.0~five} and 3.1, two males. All four are right.' },
    { name: 'All 333 birds', lines: [[7], [8], [9]], say: 'Line 7 does all 333 birds in one go. | The sizes in the middle must match: 4 and 4. | The outer two remain: 333 by 1.' },
    { name: 'Sixteen neurons', lines: [[10], [11], []], say: 'Line 10 makes 16 neurons: 16 columns of weights. | Now every bird gets 16 scores. | A layer is a table times a table, plus a bias.' },
  ],
  poster: [2, 2],
  stage(s, T) {
    const H = 38, top = 66, row = i => top + i * H, mid = i => row(i) + H / 2;
    const small = T.on(1, 0, 0.7), table = T.off(4, 0, 0.4), laid = T.on(1, 2, 0.8, 0.5);

    // one penguin, and what we measured on it
    const alone = 1 - small;
    s.group({ x: lerp(24, 14, small), y: lerp(36, 322, small), scale: lerp(1, 0.27, small), o: table }, () => penguin(s, i => alone * T.on(0, 1, 0.4, [0.3, 1.2, 2.2, 3.1][i])));
    NAMES.forEach((name, i) => {
      const y = 62 + i * 92, o = T.on(0, 1, 0.4, [0.3, 1.2, 2.2, 3.1][i]) * alone, number = T.on(0, 2, 0.4, 0.2 + i * 0.25);
      s.text(266, y - 18, name, { anchor: 'start', size: 19, o });
      s.box(266, y, 104, 38, { label: MEASURED[i], size: 20, o });
      s.arrow([[378, y + 19], [418, y + 19]], { o: number * alone });
    });
    s.text(544, 420, '0 is an average penguin', { anchor: 'end', size: 18, tone: 'soft', o: T.on(0, 2, 0.4, 2) * alone });

    // Its four numbers: first beside the penguin, then beside the weights, then as the first row of the table.
    const CELL = 52, LEFT = 10, COPY = 250, W = 322, MADE = 398, SCORE = 492;
    const own = T.on(0, 2, 0.4, 0.3);
    NAMES.forEach((name, i) => {
      s.text(LEFT + (i + 0.5) * CELL, 24, name.replace(' ', '\n'), { size: 16, tone: 'soft', o: laid * table });
      const x = lerp(lerp(430, COPY, small), LEFT + i * CELL, laid), y = lerp(lerp(62 + i * 92, row(i), small), row(0), laid);
      s.box(x, y, lerp(lerp(72, CELL, small), CELL, laid), H, { fill: 'blue', label: write(FOUR[0][i]), size: lerp(22, 19, small), radius: lerp(4, 0, small), o: T.on(0, 2, 0.4, 0.4 + i * 0.25) * table });
      s.text(COPY - 14, mid(i), name, { anchor: 'end', size: 19, o: small * T.off(1, 2, 0.3) });
      for (const r of [1, 2, 3]) s.box(LEFT + i * CELL, row(r), CELL, H, { fill: 'blue', label: write(FOUR[r][i]), size: 19, radius: 0, o: T.on(1, 2, 0.4, 1 + r * 0.25) * table });
    });
    s.text(LEFT + 2 * CELL, row(4) + 20, 'four', { mono: true, size: 19, o: laid * table });

    // the neuron: four weights and a bias
    WEIGHTS.forEach((weight, i) => s.box(W, row(i), CELL, H, { fill: 'violet', label: write(weight, 0), size: 21, radius: 0, o: T.on(1, 0, 0.4, 0.7 + i * 0.15) * table }));
    s.text(W + CELL / 2, top - 18, 'w', { mono: true, size: 20, o: T.on(1, 0, 0.4, 0.7) * table });
    const bias = T.on(1, 1) * table;
    s.box(W, row(4) + 8, CELL, H, { fill: 'violet', label: write(BIAS), size: 20, radius: 0, o: bias }); s.text(W - 16, row(4) + 8 + H / 2, 'b', { mono: true, size: 20, o: bias });

    // One bird after the other: its row stands up beside the weights, pair by pair is multiplied, all is added up, and the score goes to its place.
    const turns = [
      { stand: [2, 0, 0.8], times: [2, 1, 0], add: [2, 2, 0.2], fly: [2, 3, 0], end: [3, 0, 0], pace: 1 },
      { stand: [3, 0, 0.2], times: [3, 0, 0.9], add: [3, 0, 1.7], fly: [3, 0, 2.4], end: [3, 0, 3.15], pace: 0.5 },
      { stand: [3, 0, 3.15], times: [3, 0, 3.6], add: [3, 1, 0.15], fly: [3, 1, 0.55], end: [3, 1, 1.15], pace: 0.3 },
      { stand: [3, 1, 1.15], times: [3, 1, 1.6], add: [3, 1, 2], fly: [3, 1, 2.4], end: [4, 0, 0], pace: 0.3 },
    ];
    const at = ([step, cue, late], seconds = 0.4, more = 0) => T.on(step, cue, seconds, late + more), Y5 = row(4) + 8, SUM = Y5 + H + 14;
    s.text(SCORE + 27, top - 18, 'score', { size: 18, o: at(turns[0].fly) * table });
    turns.forEach((turn, r) => {
      const { pace } = turn, here = (1 - at(turn.end, 0.25)) * table;
      s.box(LEFT, row(r), 4 * CELL, H, { fill: 'none', lit: 1, radius: 0, o: at(turn.stand, 0.2, -0.1) * here });
      FOUR[r].forEach((value, i) => {
        const p = at(turn.stand, 0.8 * lerp(0.7, 1, pace), i * 0.12 * pace), hit = at(turn.times, 0.3, i * 0.55 * pace), out = at(turn.times, 0.3, i * 0.55 * pace + 0.25);
        if (p > 0) s.box(lerp(LEFT + i * CELL, COPY, p), lerp(row(r), row(i), p), CELL, H, { fill: 'amber', label: write(value), size: 19, radius: 0, o: here });
        s.text(COPY + CELL + 10, mid(i), '×', { size: 20, o: hit * here }); s.text(W + CELL + 13, mid(i), '=', { size: 20, o: out * here });
        s.box(MADE, row(i) + 3, 56, H - 6, { label: write(PRODUCTS[r][i]), size: 19, o: out * here });
      });
      const add = at(turn.add), p = at(turn.fly, 0.6), sum = at(turn.add, 0.4, 0.8 * pace);
      s.box(lerp(W, MADE, at(turn.add, 0.5)), Y5 + 3, lerp(CELL, 56, add), H - 6, { fill: 'violet', label: write(BIAS), size: 19, o: add > 0 ? here : 0 });
      s.text(MADE - 13, Y5 + H / 2, '+', { size: 20, o: at(turn.add, 0.3, 0.3) * here });
      s.line([[MADE - 4, Y5 + H + 5], [MADE + 60, Y5 + H + 5]], { tone: 'ink', o: sum * here });
      s.box(lerp(MADE - 2, SCORE, p), lerp(SUM, row(r) + 1, p), lerp(60, 54, p), H - 2, { fill: 'green', label: write(SCORES[r]), size: 21, weight: 600, o: sum * table, lit: sum * (1 - p) });
      // the four birds, and what the score says about each
      const cx = 76 + r * 136, said = at(turn.fly, 0.3, 0.5 * pace);
      s.group({ x: cx - 62, y: 322, scale: 0.27, o: (r ? 1 : 0) * T.on(1, 2, 0.4, 0.8 + r * 0.25) * table * lerp(0.45, 1, at(turn.stand, 0.2)) }, () => penguin(s, () => 0));
      s.text(cx + 6, 344, `bird ${r + 1}`, { anchor: 'start', size: 17, tone: 'soft', o: (r ? T.on(1, 2, 0.4, 0.8 + r * 0.25) : T.on(1, 0, 0.4, 0.6)) * table });
      s.text(cx + 6, 368, SEX[r], { anchor: 'start', size: 19, weight: 600, o: said * table }); s.mark(cx + 20, 396, true, { o: said * table });
    });
    s.text(SCORE + 27, row(4) + 22, 'under 0:\nfemale', { size: 17, tone: 'soft', o: T.on(2, 3, 0.4, 0.3) * table }); s.text(SCORE + 27, row(4) + 72, 'over 0:\nmale', { size: 17, tone: 'soft', o: T.on(3, 1, 0.3, 0.2) * table });

    // All 333 birds, one thin row for each. Then the same with sixteen columns of weights.
    const all = T.on(4, 0, 0.5, 0.3);
    if (all < 0.01) return;
    const wide = T.on(5, 0, 0.8), Y0 = 44, xx = lerp(40, 22, wide), xw = lerp(30, 22, wide), wx = lerp(222, 160, wide), ww = lerp(40, 11, wide), wh = lerp(38, 30, wide), rx = lerp(424, 386, wide), rw = lerp(54, 9.5, wide);
    const draw = (cells, x, w, fill, rows, columns, o) => {
      if (o > 0.01) s.raw(`<g opacity="${o.toFixed(2)}">${cells.map((list, k) => (list.length ? `<path d="${list.filter(([r, c]) => r < rows && c < columns).map(([r, c]) => `M${(x + c * w).toFixed(1)} ${Y0 + r}h${(w + 0.2).toFixed(1)}v1.1h-${(w + 0.2).toFixed(1)}z`).join('')}" fill="color-mix(in srgb, ${FILL[fill][1]} ${8 + k * 11.5}%, #fff)"/>` : '')).join('')}</g>`);
    };
    const frame = (x, w, h, o) => s.raw(`<rect x="${x.toFixed(1)}" y="${Y0}" width="${w.toFixed(1)}" height="${h}" fill="none" stroke="#14204a" stroke-width="1.25" opacity="${o.toFixed(2)}"/>`);
    const scan = Math.round(333 * clamp((T.t - T.time(4, 0) - 1.4) / 2.6));
    draw(BIRDS, xx, xw, 'blue', 333, 4, all); frame(xx, 4 * xw, 333, all); s.text(xx + 2 * xw, 24, 'x', { mono: true, size: 20, o: all });
    // the four birds from before shrink into its first four rows
    const shrink = T.on(4, 0, 0.8), old = 1 - T.on(4, 0, 0.4, 0.9);
    s.box(lerp(LEFT, xx, shrink), lerp(top, Y0, shrink), lerp(4 * CELL, 4 * xw, shrink), lerp(4 * H, 4, shrink), { fill: 'none', lit: 1, radius: 0, o: old * T.on(4, 0, 0.1) });
    if (scan > 0 && scan < 333) for (const [x, w] of [[xx, 4 * xw], [rx, rw]]) s.raw(`<rect x="${(x - 3).toFixed(1)}" y="${Y0 + scan - 4}" width="${(w + 6).toFixed(1)}" height="7" fill="#ffe24a" stroke="#14204a" stroke-width="1.25"/>`);

    // the weights
    const single = 1 - wide, layer = T.on(5, 0, 0.3), grown = clamp((T.t - T.time(5, 0) - 0.9) / 1.6), filled = clamp((T.t - T.time(5, 1) - 0.2) / 1.6);
    s.text((xx + 4 * xw + wx) / 2, Y0 + 2 * wh, layer > 0.5 ? '×' : '@', { mono: true, size: 24, weight: 600, o: all });
    WEIGHTS.forEach((weight, i) => s.box(wx, Y0 + i * wh, ww, wh, { fill: 'violet', label: single > 0.6 ? write(weight, 0) : undefined, size: 20, radius: 0, o: all * T.off(5, 0, 0.3, 0.6) }));
    LAYER.forEach((line, r) => line.forEach((value, c) => { if (grown * 16 > c && wide > 0.98) s.raw(`<rect x="${(wx + c * ww).toFixed(1)}" y="${Y0 + r * wh}" width="${ww.toFixed(1)}" height="${wh}" fill="color-mix(in srgb, #8369e0 ${Math.round(12 + clamp((value + 0.5)) * 80)}%, #fff)" stroke="#fff" stroke-width="0.6"/>`); }));
    s.text(wx + (wide > 0.5 ? 8 * ww : ww / 2), 24, wide > 0.5 ? 'layer' : 'w', { mono: true, size: 20, o: all });
    const biases = T.on(5, 2, 0.4, 1.4), under = Y0 + 4 * wh;
    s.text(wx + 8 * ww, under + 22, '16 neurons,\n4 weights each', { size: 18, tone: 'soft', o: T.on(5, 0, 0.4, 1.4) });
    s.text(wx - 18, under + 90, '+', { size: 24, weight: 600, o: biases }); for (let c = 0; c < 16; c++) s.box(wx + c * ww, under + 78, ww, 24, { fill: 'violet', radius: 0, o: biases }); s.text(wx + 8 * ww, under + 122, 'a bias for each', { size: 18, tone: 'soft', o: biases });

    // the scores
    s.text(wide > 0.5 ? (wx + 16 * ww + rx) / 2 : 392, Y0 + 2 * wh, '=', { size: 26, weight: 600, o: all * Math.abs(2 * wide - 1) });
    s.text(287, Y0 + 2 * wh, '+', { size: 24, weight: 600, o: all * single }); s.box(312, Y0 + 2 * wh - 19, 48, 38, { fill: 'violet', label: write(BIAS), size: 20, radius: 0, o: all * single }); s.text(336, 24 + 2 * wh - 14, 'b', { mono: true, size: 20, o: all * single });
    draw(ONE, rx, rw, 'green', scan, 1, all * T.off(5, 0, 0.4)); frame(rx, rw, 333, all * T.off(5, 0, 0.4)); s.text(rx + rw / 2, 24, 'scores', { mono: true, size: 20, o: all * T.off(5, 0, 0.3) });
    draw(SIXTEEN, rx, rw, 'green', 333, Math.floor(filled * 16), T.on(5, 1, 0.2)); frame(rx, 16 * rw, 333, T.on(5, 1)); s.text(rx + 8 * rw, 24, 'layer(x)', { mono: true, size: 20, o: T.on(5, 1) });

    // Their sizes. The two in the middle have to be the same, and the outer two are what remains.
    const Z = 394, sizes = T.on(4, 1, 0.4), match = T.on(4, 1, 0.5, 1.8), rest = T.on(4, 2, 0.8, 0.2), seen = T.off(5, 0, 0.3), again = T.on(5, 1, 0.5, 0.3), last = T.on(5, 1, 0.8, 1.2);
    const pair = (middle, a, b, fillA, fillB, o) => {
      const wa = String(a).length * 11 + 18, wb = String(b).length * 11 + 18, x = middle - (wa + wb + 22) / 2;
      s.box(x, Z, wa, 32, { fill: fillA, label: a, size: 19, weight: 600, o }); s.text(x + wa + 11, Z + 16, '×', { size: 18, o }); s.box(x + wa + 22, Z, wb, 32, { fill: fillB, label: b, size: 19, weight: 600, o });
      return [x + wa / 2, x + wa + 22 + wb / 2];
    };
    const show = (o, columns, o2, matched, slid) => {
      if (o < 0.01) return;
      const c1 = xx + 2 * xw, c2 = wx + (columns > 1 ? 8 * ww : ww / 2), c3 = rx + (columns > 1 ? 8 * rw : rw / 2), hot = matched > 0.5 ? 'amber' : 'white';
      const one = pair(c1, 333, 4, 'white', hot, o), two = pair(c2, 4, columns, hot, 'white', o);
      s.line([[one[1], Z + 34], [one[1], Z + 42], [two[0], Z + 42], [two[0], Z + 34]], { tone: 'amber', width: 3, p: matched, o });
      if (slid > 0) {
        const wb = String(columns).length * 11 + 18, total = 51 + wb + 22, x = c3 - total / 2;
        s.box(lerp(one[0] - 25.5, x, slid), Z - Math.sin(Math.PI * slid) * 44, 51, 32, { fill: 'green', label: 333, size: 19, weight: 600, o });
        s.box(lerp(two[1] - wb / 2, x + 73, slid), Z - Math.sin(Math.PI * slid) * 24, wb, 32, { fill: 'green', label: columns, size: 19, weight: 600, o });
        s.text(x + 62, Z + 16, '×', { size: 18, o: slid === 1 ? o : 0 });
      }
    };
    show(sizes * seen, 1, 1, match, rest); show(again, 16, 1, T.on(5, 1, 0.4, 0.6), last);
  },
};

/** A penguin in a space of 200 by 350, seen from the side. `seen(i)` shows, in blue, where each of the four measurements is taken. */
function penguin(s, seen) {
  s.raw(`<g stroke="#14204a" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round">
    <path d="M52 272L16 312L70 304Z" fill="#14204a"/>
    <path d="M70 302h40l16 16h-66zM112 300h34l18 16h-48z" fill="${FILL.amber[0]}"/>
    <path d="M100 60C64 70 46 106 40 146C30 198 30 250 54 286C72 312 124 314 146 288C168 258 170 200 158 152C151 122 144 100 138 82Z" fill="#14204a"/>
    <path d="M132 92C152 126 163 178 158 230C154 268 140 294 114 298C92 294 86 266 90 228C95 178 108 128 132 92Z" fill="#fff"/>
    <circle cx="114" cy="50" r="37" fill="#14204a"/>
    <path d="M146 34L192 50C188 58 166 64 147 62Z" fill="${FILL.amber[0]}"/>
    <circle cx="126" cy="42" r="9.5" fill="#fff"/><circle cx="128" cy="42" r="4" fill="#14204a"/>
    <path d="M88 112C62 146 50 194 54 240C76 222 98 180 106 136Z" fill="#4d5a86" stroke="#fff" stroke-width="3"/>
  </g>`);
  const ruler = (i, [x1, y1], [x2, y2]) => {
    const long = Math.hypot(x2 - x1, y2 - y1), nx = ((y1 - y2) / long) * 8, ny = ((x2 - x1) / long) * 8, o = seen(i);
    if (o > 0.01) s.raw(`<path d="M${x1} ${y1}L${x2} ${y2}M${x1 - nx} ${y1 - ny}L${x1 + nx} ${y1 + ny}M${x2 - nx} ${y2 - ny}L${x2 + nx} ${y2 + ny}" fill="none" stroke="#3f63ea" stroke-width="5" stroke-linecap="round" opacity="${o.toFixed(2)}"/>`);
  };
  ruler(0, [150, 18], [198, 35]); ruler(1, [156, 38], [156, 60]); ruler(2, [70, 108], [36, 236]);
  const mass = seen(3);
  if (mass > 0.01) s.raw(`<g opacity="${mass.toFixed(2)}"><rect x="36" y="320" width="144" height="26" rx="4" fill="${FILL.blue[0]}" stroke="#3f63ea" stroke-width="3"/><path d="M96 340a12 12 0 0 1 24 0M108 340l6 -9" fill="none" stroke="#3f63ea" stroke-width="3" stroke-linecap="round"/></g>`);
}
