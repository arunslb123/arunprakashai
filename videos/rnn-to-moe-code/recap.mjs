import { FILL, along, clamp, lerp } from '../kit/sheet.mjs';

// One small picture for each idea, with the numbers of its own video.
const TAPE = ['4', '2', '7', 'en', 'four', 'hundred'], WIDE = [44, 44, 44, 52, 74, 108];
// real: the trained RNN reads the 2
const A = [-0.84, -0.11, 1.69, -1.84], B = [0.32, 1.14, 1.66, -0.44], NOTE = [-0.48, 0.77, 1, -0.98];
// real: three numbers of each token in the first layer of the trained transformer: before the look, what it found, and the sum
const X = [[-0.2, 0.7, 0.4], [1.1, -0.4, -0.5], [0, 0.7, 0.1], [-0.2, 0.3, -0.1]];
const FOUND = [[-0.3, 1.1, 0.7], [-0.7, 0.2, 0.2], [-0.7, 0, -0.5], [0.2, 1.1, 0.7]];
const SUM = [[-0.5, 1.8, 1.1], [0.4, -0.2, -0.3], [-0.7, 0.7, -0.4], [0, 1.4, 0.6]];
// real: the start of six labels of the trained LSTM with attention
const LABELS = [[-0.46, -0.67, -1.34], [-0.31, -2.14, -1.59], [0.95, -1.88, -0.49], [1.07, -0.04, 0.98], [1.86, -0.03, 0.61], [0.28, -0.62, 0.53]];
// real: three numbers of each token of the looped transformer, before the first round and after each of the four
const ROUNDS = [
  [[-0.6, -2.1, -1.2], [-0.1, -1.1, -1.2], [0.7, -1.2, -1], [1.2, 0.7, -1.3]],
  [[-1.5, -1.4, -0.7], [-2, -1.4, 0.3], [-2, -1.3, 0.6], [1.9, 0.5, -0.7]],
  [[-1.8, -0.8, 0.6], [-3.5, -1.2, 2.3], [-4.6, -0.5, 0], [3.1, 0.4, 0.1]],
  [[-1.4, 0.2, 2.2], [-4.7, -0.7, 4], [-5.3, 0.6, -1], [4.5, 0.4, 1.7]],
  [[-0.4, 1.6, 4], [-5.4, 0.2, 5.7], [-5.4, 1.7, -1.7], [5.8, 0.6, 4]],
];
const EXPERTS = [1, 5, 37, 4, 6, 40, 3, 4]; // with numbers from 0 to 7, as in the code

/** Each picture gets p(seconds, late), which goes from 0 to 1 from the moment its line is marked. */
const PICTURES = [
  ['The window', (s, p) => {
    const y = 140, x = WIDE.map((_, i) => 74 + WIDE.slice(0, i).reduce((sum, w) => sum + w + 9, 0)), slide = p(0.7, 1) + p(0.7, 2);
    const at = k => k < 1 ? lerp(x[0], x[1], k) : lerp(x[1], x[2], k - 1), end = k => { const r = x.map((v, i) => v + WIDE[i]); return k < 1 ? lerp(r[3], r[4], k) : lerp(r[4], r[5], k - 1); };
    TAPE.forEach((word, i) => { const lost = clamp(slide - i) * (i < 2 ? 1 : 0); s.token(x[i], y, word, { w: WIDE[i], h: 46, size: 21, fill: lost > 0.5 ? 'coral' : 'white', o: i > 3 ? lerp(0.35, 1, clamp(slide - (i - 4))) : 1 }); });
    s.box(at(slide) - 6, y - 8, end(slide) - at(slide) + 12, 62, { fill: 'none', lit: 1 });
    s.text(x[1] - 4, y + 72, 'forgotten', { tone: 'coral', size: 20, o: p(0.4, 2.7) });
    const mid = (at(slide) + end(slide)) / 2;
    s.arrow([[mid, y + 60], [mid, y + 112]], { p: p(0.4, 2.9) });
    s.box(mid - 55, y + 118, 110, 46, { fill: 'blue', label: 'net', mono: true, size: 21, o: p(0.4, 2.9) });
  }],
  ['The RNN', (s, p) => {
    const W = 50, H = 40, back = p(0.9, 3.2);
    s.text(24, 108, 'a', { mono: true, size: 20, anchor: 'start' }); s.text(48, 108, 'from the new token', { tone: 'soft', anchor: 'start' });
    s.list(24, 126, A, { w: W, h: H, most: 2.5 });
    s.text(336, 108, 'b', { mono: true, size: 20, anchor: 'start' }); s.text(360, 108, 'from the old note', { tone: 'soft', anchor: 'start' });
    s.list(336, 126, B, { w: W, h: H, most: 2.5 });
    s.sign(280, 146, '+', { o: p(0.4, 0.9) });
    s.arrow([[280, 170], [280, 206]], { p: p(0.4, 1.2) });
    s.box(225, 212, 110, 44, { label: 'tanh', mono: true, size: 20, fill: 'grey', o: p(0.4, 1.2) });
    s.arrow([[280, 262], [280, 298]], { p: p(0.4, 1.8) });
    s.list(180, 304, NOTE, { w: W, h: H, o: p(0.4, 2.1), lit: back });
    s.text(166, 324, 'note', { mono: true, size: 20, anchor: 'end', o: p(0.4, 2.1) });
    s.arrow([[390, 324], [470, 324], [470, 176]], { p: back, tone: 'violet', width: 3 });
    s.text(456, 250, 'and again', { anchor: 'end', tone: 'violet', size: 19, o: p(0.4, 3.8) });
  }],
  ['The LSTM', (s, p) => {
    const base = 392, scale = 235, rub = p(0.7, 1.4), grow = p(0.8, 2.7), low = base - 0.49 * scale;
    s.line([[180, base], [480, base]], { tone: 'rule' });
    s.box(200, base - lerp(0.5, 0.49, rub) * scale, 130, lerp(0.5, 0.49, rub) * scale, { fill: 'violet', radius: 2 });
    s.text(265, base - 58, rub > 0.5 ? '0.49' : '0.50', { size: 26, weight: 600 });
    s.text(186, base - 58, rub > 0.5 ? 'keep * note' : 'note', { mono: true, anchor: 'end', size: 19 });
    s.line([[335, low - 2], [364, low - 2]], { tone: 'coral', p: rub, width: 3, o: 1 - grow });
    s.text(372, low - 2, 'rubbed out: 0.01', { anchor: 'start', tone: 'coral', o: rub * (1 - grow) });
    const w = 0.54 * scale, y = lerp(100, low - w, grow);
    s.box(lerp(390, 200, grow), y, 130, w, { fill: 'blue', radius: 2, label: '0.54', size: 26, weight: 600, o: p(0.4, 2.2) });
    s.text(186, low - w / 2, 'add * new', { mono: true, anchor: 'end', size: 19, o: p(0.4, 3.3) });
    s.line([[342, low - w], [352, low - w], [352, base], [342, base]], { o: p(0.4, 3.5) });
    s.text(368, base - 130, '1.03', { size: 30, weight: 600, anchor: 'start', o: p(0.4, 3.5) });
    s.text(368, base - 96, 'the new note', { tone: 'soft', anchor: 'start', o: p(0.4, 3.5) });
  }],
  ['Attention', (s, p) => {
    const y = [124, 208, 292];
    s.text(94, 98, 'contents', { mono: true, size: 19 }); s.text(256, 98, 'shares', { mono: true, size: 19, o: p(0.4, 0.8) });
    [4, 2, 7].forEach((value, i) => {
      const share = [0.002, 0.018, 0.98][i];
      s.box(44, y[i], 100, 56, { fill: 'violet', label: String(value), size: 26, weight: 600, o: p(0.3, i * 0.25), lit: i === 2 ? p(0.4, 2.2) : 0 });
      s.bar(176, y[i] + 14, 160, 28, share * p(0.8, 1), { o: p(0.4, 0.8) });
      s.text(346, y[i] + 28, ['0.2%', '1.8%', '98%'][i], { anchor: 'start', size: 19, weight: i === 2 ? 600 : 400, o: p(0.4, 1.4) });
      s.line([[402, y[i] + 28], [452, 236]], { tone: 'violet', width: [1.5, 2.5, 12][i], p: p(0.5, 2.7 + i * 0.15) });
    });
    s.box(456, 208, 80, 56, { fill: 'green', label: '6.90', size: 24, weight: 600, o: p(0.4, 3.3) });
    s.text(496, 284, 'mix', { mono: true, size: 19, o: p(0.4, 3.3) });
  }],
  ['A transformer layer', (s, p) => {
    const LEFT = i => 120 + i * 106, W = 78, H = 23, lists = (y, rows, o) => rows.forEach((row, i) => s.list(LEFT(i), y, row, { w: W, h: H, down: true, digits: 1, size: 17, most: 2, o }));
    TAPE.slice(0, 4).forEach((word, i) => s.token(LEFT(i) + 19, 66, word, { w: 40, h: 34 }));
    s.text(24, 143, 'x', { mono: true, size: 20, anchor: 'start' });
    lists(108, X, 1);
    // look: every token takes something from those before it, and from itself
    const look = p(0.9, 0.9), away = p(0.4, 2.3);
    for (let to = 0; to < 4; to++) for (let from = 0; from <= to; from++) s.arrow([[LEFT(from) + W / 2, 182], [LEFT(to) + W / 2, 216]], { p: look, o: 1 - away, width: 1.5, tone: 'violet' });
    s.text(24, 257, 'look', { mono: true, size: 20, anchor: 'start', o: p(0.4, 1.6) });
    lists(222, FOUND, p(0.4, 1.7));
    [0, 1, 2, 3].forEach(i => { s.sign(LEFT(i) + W / 2, 199, '+', { r: 14, size: 20, o: p(0.4, 2.5) }); s.arrow([[LEFT(i) + W / 2, 296], [LEFT(i) + W / 2, 326]], { p: p(0.4, 2.9) }); });
    s.text(24, 367, 'new x', { mono: true, size: 20, anchor: 'start', o: p(0.4, 3.2) });
    lists(332, SUM, p(0.4, 3.2));
  }],
  ['The KV cache', (s, p) => {
    const row = i => 92 + i * 46, fly = p(0.8, 2.6);
    s.text(536, 70, 'labels', { mono: true, size: 20, anchor: 'end' });
    LABELS.slice(0, 5).forEach((label, i) => { const o = p(0.25, i * 0.12); s.text(388, row(i) + 18, TAPE[i], { mono: true, size: 19, anchor: 'end', o }); s.list(400, row(i), label, { w: 45.333, h: 36, numbers: false, most: 2, o }); });
    s.line([[276, row(0) + 2], [266, row(0) + 2], [266, row(4) + 34], [276, row(4) + 34]], { o: p(0.4, 0.8) });
    s.text(254, row(2) + 18, 'kept', { size: 22, weight: 600, tone: 'violet', anchor: 'end', o: p(0.4, 0.8) });
    s.token(40, 116, 'hundred', { fill: 'amber', size: 20, w: 116, h: 44, o: p(0.4, 1.4) });
    s.arrow([[98, 166], [98, 202]], { p: p(0.4, 1.8) });
    s.box(40, 208, 116, 46, { fill: 'blue', label: 'make', mono: true, size: 20, o: p(0.4, 1.4), lit: p(0.3, 1.9) * (1 - p(0.3, 3)) });
    s.list(lerp(30, 400, fly), lerp(row(5) - 40, row(5), fly), LABELS[5], { w: 45.333, h: 36, numbers: false, most: 2, o: p(0.3, 2.2), lit: fly });
    s.text(388, row(5) + 18, 'hundred', { mono: true, size: 19, anchor: 'end', o: p(0.4, 3.2) });
    s.arrow([[98, 260], [98, 276]], { p: p(0.3, 2.1), o: 1 - fly });
  }],
  ['FlashAttention', (s, p) => {
    const k = p(0.1, 3) ? 3 : p(0.1, 1.9) ? 2 : p(0.1, 0.8) ? 1 : 0;
    s.text(112, 118, 'scores', { mono: true, size: 20, anchor: 'end' });
    [1, 3, 2].forEach((score, i) => {
      const done = p(0.4, 1.2 + i * 1.1), x = 130 + i * 80;
      s.box(x, 94, 66, 48, { fill: i === k - 1 && done < 0.5 ? 'amber' : 'white', label: String(score), size: 24, o: lerp(1, 0.4, done) });
      s.strike({ x, y: 94, w: 66, h: 48 }, { p: done });
    });
    const total = (y, name, sub, values, grow) => {
      s.text(112, y + 32, name, { mono: true, size: 20, anchor: 'end' });
      s.box(130, y, 166, 64, { fill: 'violet', label: values[k], size: 28, weight: 600, lit: k ? 1 - p(0.5, [0.8, 1.9, 3][k - 1] + 0.4) : 0 });
      if (k) s.text(312, y + 20, grow[k - 1], { anchor: 'start', size: 21, weight: 500 });
      s.text(312, y + 46, sub, { anchor: 'start', tone: 'soft', size: 18 });
    };
    total(190, 'top', 'their heights, added up', ['0', '27.2', '428.9', '650.6'], ['+ 2.72 × 10', '+ 20.09 × 20', '+ 7.39 × 30']);
    total(302, 'bottom', 'the people, counted', ['0', '2.72', '22.80', '30.19'], ['+ 2.72', '+ 20.09', '+ 7.39']);
  }],
  ['Guessing ahead', (s, p) => {
    const words = ['nine', 'thousand', 'one', 'hundred'], right = ['nine', 'thousand', 'ten', 'hundred', 'ten'], w = [58, 100, 50, 90, 50], x = [100, 168, 278, 338, 438];
    s.text(86, 131, 'guess', { mono: true, size: 19, anchor: 'end' }); s.text(86, 239, 'right', { mono: true, size: 19, anchor: 'end', o: p(0.4, 1.7) });
    words.forEach((word, i) => s.token(x[i], 110, word, { w: w[i], h: 42, size: 18, fill: i === 2 && p(0.1, 3.7) ? 'coral' : 'blue', o: p(0.3, 0.2 + i * 0.25) * (i === 3 ? lerp(1, 0.3, p(0.4, 4)) : 1) }));
    right.forEach((word, i) => s.token(x[i], 218, word, { w: w[i], h: 42, size: 18, fill: i < 3 && p(0.1, [2.6, 3.1, 3.9][i]) ? 'green' : 'white', o: p(0.4, 1.7) * (i > 2 ? lerp(1, 0.3, p(0.4, 4)) : 1) }));
    [0, 1, 2].forEach(i => s.mark(x[i] + w[i] / 2, 185, i < 2, { o: p(0.3, [2.6, 3.1, 3.6][i]) }));
    const ok = p(0.1, 3.1) ? 2 : p(0.1, 2.6) ? 1 : 0;
    s.text(86, 325, 'ok', { mono: true, size: 20, anchor: 'end', o: p(0.4, 2.2) });
    s.box(100, 298, 64, 54, { label: String(ok), size: 28, weight: 600, o: p(0.4, 2.2) });
    s.text(180, 325, '2 right, and the big model’s “ten”', { anchor: 'start', tone: 'green', size: 19, weight: 500, o: p(0.4, 4) });
  }],
  ['Experts', (s, p) => {
    const LEFT = i => 28 + i * 64, best = p(0.4, 1.6), base = 262, grow = p(0.8, 0.4);
    s.text(536, 98, 'shares', { mono: true, size: 20, anchor: 'end' });
    EXPERTS.forEach((share, i) => {
      const win = i === 5, high = share * 3.3 * grow, o = win ? 1 : lerp(1, 0.3, best);
      s.box(LEFT(i) + 8, base - high, 40, high, { fill: win && best > 0.5 ? 'green' : 'grey', radius: 2, o, lit: win ? best : 0 });
      s.text(LEFT(i) + 28, base - high - 14, `${share}%`, { size: 18, weight: win ? 600 : 400, o: o * p(0.4, 1) });
      s.box(LEFT(i), base + 6, 56, 46, { fill: 'blue', label: String(i), size: 21, o: win ? 1 : lerp(1, 0.3, p(0.4, 3)), lit: win ? p(0.4, 3) : 0 });
    });
    const fly = p(0.7, 2.1);
    s.text(272, 366, 'who', { mono: true, size: 20, anchor: 'end', o: p(0.4, 1.7) });
    s.box(284, 342, 60, 48, { fill: 'none', dash: fly < 1, o: p(0.4, 1.7) });
    if (fly > 0) s.text(lerp(LEFT(5) + 28, 314, fly), lerp(base + 29, 366, fly), '5', { size: 24, weight: 600 });
  }],
  ['One sheet', (s, p) => {
    const C = [195, 335], up = p(0.6, 3.3);
    s.text(112, 134, 'sheet', { mono: true, size: 20, anchor: 'end' });
    C.forEach((c, i) => s.box(c - 70, 100, 140, 68, { fill: 'violet', label: up < 1 ? String([4, 2][i]) : ['4.6', '2.8'][i], size: 30, weight: 600 }));
    s.text(112, 234, 'label', { mono: true, size: 20, anchor: 'end' });
    C.forEach((c, i) => s.box(c - 70, 212, 140, 44, { fill: 'blue', label: ['0.6', '0.8'][i], size: 22 }));
    const row = p(0.4, 1.4);
    s.token(125, 318, '5', { fill: 'amber', w: 52, h: 50, size: 24, o: row }); s.text(195, 343, '−', { size: 28, o: row });
    s.box(213, 318, 64, 50, { label: '4', size: 24, weight: 600, o: row }); s.text(245, 388, 'old', { mono: true, size: 19, o: row });
    s.text(296, 343, '=', { size: 28, o: p(0.4, 1.9) }); s.box(314, 318, 64, 50, { fill: 'green', label: '1', size: 24, weight: 600, o: p(0.4, 1.9) });
    C.forEach((c, i) => { s.arrow([[i ? 346 : 330, 312], [lerp(346, c, i ? 1 : 0.9), 262]], { p: p(0.4, 2.4), o: 1 - up }); if (up < 1) s.text(c, lerp(190, 162, up), ['+ 0.6', '+ 0.8'][i], { size: 21, weight: 600, o: p(0.3, 2.6) * (1 - up) }); });
    s.text(422, 134, 'still 2 places', { anchor: 'start', tone: 'violet', size: 18, o: p(0.4, 0.4) });
  }],
  ['The loop', (s, p) => {
    const times = [0.5, 1.45, 2.4, 3.35], round = times.findLastIndex(t => p(0.1, t) > 0) + 1, go = round ? p(0.8, times[round - 1]) : 0;
    const shown = ROUNDS[go < 0.99 && round ? round - 1 : round];
    TAPE.slice(0, 4).forEach((word, i) => s.token(66 + i * 50, 104, word, { w: 40, h: 34, size: 18 }));
    s.text(34, 187, 'x', { mono: true, size: 21, anchor: 'start' });
    shown.forEach((list, i) => s.list(61 + i * 50, 146, list, { w: 50, h: 27, down: true, digits: 1, size: 17, most: 6 }));
    s.arrow([[270, 187], [358, 187]]);
    const path = [[440, 240], [440, 300], [161, 300], [161, 236]];
    s.arrow(path);
    if (go > 0 && go < 1) { const [x, y] = along([[270, 187], [440, 187], ...path], go); s.raw(`<rect x="${x - 9}" y="${y - 9}" width="18" height="18" rx="3" fill="${FILL.amber[0]}" stroke="${FILL.amber[1]}" stroke-width="1.5"/>`); }
    s.box(366, 140, 148, 94, { fill: 'blue', label: 'layer', sub: 'stored once', mono: true, size: 23, lit: round ? 1 : 0 });
    [1, 2, 3, 4].forEach(i => s.box(166 + (i - 1) * 62, 336, 48, 46, { fill: i <= round ? 'blue' : 'none', dash: i > round, label: i <= round ? String(i) : undefined, size: 21, lit: i === round && go < 1 ? 1 : 0 }));
    s.text(152, 359, 'round', { anchor: 'end', size: 20 });
  }],
  ['The hybrid', (s, p) => {
    const y = [310, 252, 194, 136], cards = [0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3, 3.3];
    y.slice(0, 3).forEach((top, i) => { s.text(24, top + 23, `layer ${i + 1}`, { anchor: 'start', size: 19 }); s.box(108, top, 84, 46, { fill: 'violet', label: 'sheet', size: 20 }); });
    s.text(24, y[3] + 23, 'layer 4', { anchor: 'start', size: 19 });
    cards.forEach((late, i) => s.box(108 + i * 39, y[3], 34, 46, { fill: 'violet', o: p(0.3, late) }));
    s.line([[206, y[2] + 2], [216, y[2] + 2], [216, y[0] + 44], [206, y[0] + 44]], { o: p(0.4, 0.6) });
    s.text(230, y[1] + 23, 'fixed', { mono: true, anchor: 'start', size: 21, o: p(0.4, 0.6) });
    s.text(108, y[3] - 24, 'grows * tokens', { mono: true, anchor: 'start', size: 21, o: p(0.4, 1.6) });
  }],
  ['The phrase book', (s, p) => {
    const X = 250, W = 62, H = 28, row = i => 66 + i * 34, found = p(0.4, 1.4);
    s.token(24, 92, 'New', { fill: 'blue', w: 66, h: 44 }); s.token(98, 92, 'York', { fill: 'amber', w: 74, h: 44 });
    s.arrow([[178, 114], [218, 114]], { p: p(0.4, 0.7) });
    for (let i = 0; i < 10; i++) {
      const hit = i === 1;
      s.text(X - 12, row(i) + H / 2, String(i), { anchor: 'end', size: 17, tone: hit ? 'ink' : 'soft', weight: hit && found > 0.5 ? 600 : 400 });
      s.list(X, row(i), hit ? ['4', '−2', '6'] : [0, 0, 0], { w: W, h: H, numbers: hit, fill: hit && found > 0.5 ? 'violet' : 'white', lit: hit ? found : 0 });
    }
    s.text(X + 3 * W, 44, 'table', { mono: true, size: 20, anchor: 'end' });
    s.arrow([[X + 3 * W + 8, row(1) + H / 2], [496, row(1) + H / 2], [496, 212]], { p: p(0.5, 2) });
    s.list(465, 218, ['4', '−2', '6'], { w: 62, h: 36, down: true, size: 20, fill: 'violet', o: p(0.4, 2.4) });
    s.text(496, 346, 'found', { mono: true, size: 20, o: p(0.4, 2.4) });
  }],
];
const CUES = [[1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [2, 0], [2, 1], [2, 2], [2, 3], [3, 0], [3, 1], [3, 2], [3, 3], [4, 0]];

export default {
  title: 'Every idea, one line each',
  alt: 'Thirteen small pictures, one for each line of code: a window slides, a note is written again, an LSTM adds to its note, attention mixes three cards, a layer adds what it found, a pile of cards grows, two totals are counted, guesses are checked, one expert of eight works, a sheet is corrected, a layer is used four times, three sheets stay the same size while a row of cards grows, and two words lead to one row of a table.',
  code: `result.append(net(last4.flatten()))
note = torch.tanh(a + b)
note = keep * note + add * new
mix = shares @ contents
x = x + look(norm1(x))
labels.append(label)
top = top + people * height
while ok < 4 and guess[ok] == right[ok]:
who = shares.argmax()
sheet = sheet + label * (5 - old)
for layer in layers * 4:
total = fixed + grows * tokens
found = table[row]`,
  steps: [
    { name: 'Thirteen lines', lines: [], say: 'Here is one line of code from each idea, in three groups.' },
    { name: 'What to keep', lines: [[1], [2], [3], [4], [5]], say: 'The window reads the last four tokens, and forgets the rest. | The RNN mixes each new token with its old note, and writes the note again. | The LSTM edits its note: it keeps most of the old, and adds a part of the new. | Attention keeps a card for each token, and takes most from the one that fits best. | A transformer layer looks back, and adds what it finds to each list.' },
    { name: 'Making it cheaper', lines: [[6], [7], [8], [9]], say: 'The KV cache keeps the old cards, so only the new token has to be worked out. | FlashAttention forgets each score once it is counted in two totals. | A small model guesses four words. The big one keeps them up to the first mistake. | The router gives out shares, and only the expert with the biggest one works.' },
    { name: 'Old ideas again', lines: [[10], [11], [12], [13]], say: 'One sheet never grows. We write only the difference between new and old. | The loop sends the text through the same layer again, here four times in all. | A hybrid has sheets in most layers, and cards in a few. Only the cards grow. | The phrase book turns the last two words into a row, and fetches it.' },
    { name: 'All thirteen', lines: [], say: 'Those are all thirteen, and now you can read every one of them.' },
  ],
  poster: [1, 3],
  stage(s, T) {
    PICTURES.forEach(([name, draw], k) => {
      const o = T.on(...CUES[k], 0.3, 0.1) * T.off(...CUES[k + 1], 0.25, -0.1);
      s.group({ o }, () => { s.text(24, 34, name, { anchor: 'start', size: 24, weight: 600 }); draw(s, (seconds, late = 0) => T.on(...CUES[k], seconds, late)); });
    });
    // all of them, at the start and at the end
    const list = T.t < T.time(2) ? T.off(1, 0, 0.25, -0.1) : 1, there = i => (T.t < T.time(2) ? T.on(0, 0, 0.4, i * 0.2) : T.on(4, 0, 0.4, 0.2 + i * 0.12)) * list;
    [['What to keep', 0, 5], ['Making it cheaper', 5, 9], ['Old ideas again', 9, 13]].forEach(([name, from, to], c) => {
      const x = 20 + c * 176;
      s.text(x + 84, 60, name, { size: 18, weight: 600, o: there(from) });
      ['Window', 'RNN', 'LSTM', 'Attention', 'Transformer', 'KV cache', 'FlashAttention', 'Guessing ahead', 'Experts', 'One sheet', 'Loop', 'Hybrid', 'Phrase book'].slice(from, to).forEach((title, i) => {
        const o = there(from + i), y = 88 + i * 62;
        s.box(x, y, 168, 48, { o });
        s.text(x + 26, y + 24, String(from + i + 1), { mono: true, tone: 'soft', size: 17, anchor: 'end', o });
        s.text(x + 33, y + 24, title, { anchor: 'start', size: 17, weight: 500, o });
      });
    });
  },
};
