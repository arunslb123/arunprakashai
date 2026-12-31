import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The example of the main post, with made-up numbers: New is token 31, York is token 4, and 7 x 31 + 4 = 221 ends in 1.
// The gate has the weights 2, -1, 3, so it makes 2 - 2 + 0 = 0, and sigmoid(0) = 0.5. Real: the 10 million rows of Qwen4 and the 16 for each token.
const ROW = [4, -2, 6], HELD = [1, 2, 0], WEIGHTS = [2, -1, 3], HALF = [2, -1, 3], AFTER = [3, 1, 3];
const INK = '#14204a', LEFT = 76, RIGHT = 356, W = 60, H = 38, TOP = 38, RH = 20, ONE = TOP + 1.5 * RH; // ONE: the middle of row 1
const write = value => String(value).replace('-', '−');
const THIN = 72, PICKED = [3, 7, 12, 15, 20, 26, 29, 33, 38, 41, 47, 50, 56, 61, 64, 69], SHARED = 7; // which of the picked ones is shared

/** An opening with a door that comes down from the top, as in the LSTM. open = 1 is wide open. */
function door(s, [x, y, w, h], open, o = 1) {
  if (o < 0.01) return;
  const down = h * (1 - clamp(open)), slats = [];
  for (let at = down - 9; at > 2; at -= 9) slats.push(`M${x} ${y + at}h${w}`);
  s.raw(`<g opacity="${o.toFixed(2)}"><rect x="${x}" y="${y}" width="${w}" height="${down}" fill="#c3cce4"/><path d="${slats.join('')}" stroke="#94a2cb" stroke-width="1.25"/>${down > 1 ? `<path d="M${x} ${y + down}h${w}" stroke="${INK}" stroke-width="2.5"/>` : ''}<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="${INK}" stroke-width="2"/></g>`);
}

export default {
  title: 'A phrase book for two words',
  alt: 'New is token 31 and York is token 4. 7 times 31 plus 4 is 221, and the last digit, 1, says to fetch row 1 of a table with ten rows: 4, −2, 6. A made-up reading of these numbers is: a city, in America. A gate looks at what York holds, 1, 2, 0, and opens by half. So 2, −1, 3 is added, and York holds 3, 1, 3. The words green boat, 30 and 1, give 211, and so the same row 1.',
  code: `def find(first, second):
    return (7 * first + second) % 10

row = find(31, 4)
found = table[row]
part = torch.sigmoid(gate(x))
x = x + part * found
print(row, x)`,
  steps: [
    { name: 'Two words', lines: [], say: 'The model reads “New York”: token 31, then token 4. | Its phrase book is a table of ten rows.' },
    { name: 'Which row?', lines: [[4], [1, 2], [2, 4]], say: 'A rule finds the row: | 7 times 31 plus 4 is 221. | Only the last digit counts: row 1.' },
    { name: 'Fetch it', rest: 0.3, lines: [5], say: 'We copy row 1, filled in by training. | Its numbers say what the two words mean together: a city, in America.' },
    { name: 'How much is useful?', lines: [6], say: 'York holds 1, 2, 0. How much of the row is useful? | The gate works that out with its weights: 0. | {Sigmoid~Sigmoyd} makes it 0.5: the door is half open.' },
    { name: 'Let half in', rest: 0.3, lines: [[7], [7], [8]], say: 'Half of the row gets through, | and is added to what York holds. | Now York holds 3, 1, 3.' },
    { name: 'The same row again', lines: [[1, 2], [2], [2]], say: 'Now “green boat”: 30, then 1. | 7 times 30 plus 1 is 211. | Row 1 again, shared with “New York”.' },
    { name: 'A real table', lines: [], rest: 0.3, say: 'Real tables are huge: 10 million rows in {Qwen4~Kwen four}, | and 16 for each token. | If one is shared, the others probably aren’t.' },
  ],
  poster: [2, 1],
  stage(s, T) {
    const inA = T.off(3, 0, 0.5), inB = T.show([3, 0], [5, 0], 0.5), inC = T.show([5, 0], [6, 0], 0.5), big = T.on(6, 0, 0.6, 0.3);

    // ---- the rule: 7 x first + second, and its last digit
    const CH = 14.4, rule = (y, [first, second, sum], { tones, sums, last, o, tone, fly = () => 1 }) => {
      s.text(24, y - 48, 'find', { mono: true, anchor: 'start', size: 19, o });
      s.box(24, y - 32, 264, 64, { o });
      const put = (at, text, more = {}) => [...text].forEach((sign, i) => s.text(40.5 + (at + i + 0.5) * CH, y, sign, { mono: true, size: 24, ...more, o: o * (more.o ?? 1) }));
      const [a, b] = [fly(0), fly(1)];
      put(0, '7 ×'); put(4, first, { tone: tones[0], weight: 600, o: a >= 1 ? 1 : 0 }); put(7, '+'); put(9, second, { tone: tones[1], weight: 600, o: b >= 1 ? 1 : 0 });
      put(11, '=', { o: sums });
      if (last > 0) s.box(40.5 + 15 * CH - 0.5, y - 17, CH + 3, 34, { fill: tone, o: o * last });
      put(13, sum.slice(0, 2), { o: sums * lerp(1, 0.25, last) }); put(15, sum[2], { weight: 600, o: sums });
    };
    // ---- the small table
    const seen = T.on(0, 1, 0.5) * Math.max(inA, inC), clash = T.on(5, 2, 0.4);
    const got = Math.max(T.on(1, 2, 0.4, 1.7) * inA, clash);
    if (seen > 0.01) s.group({ o: seen }, () => {
      s.text(RIGHT + 1.5 * W, 20, 'table', { mono: true, size: 19 });
      for (let r = 0; r < 10; r++) {
        const arrives = T.on(0, 1, 0.25, 0.3 + r * 0.12), y = TOP + r * RH, filled = r === 1 ? arrives : 0, base = 1 - filled;
        s.text(RIGHT - 9, y + RH / 2, r, { anchor: 'end', size: 17, tone: r === 1 && got > 0.5 ? 'ink' : 'soft', weight: r === 1 && got > 0.5 ? 600 : 400, o: arrives });
        s.list(RIGHT, y, [0, 0, 0], { w: W, h: RH, fill: 'white', numbers: false, o: arrives });
        [0, 1, 2].forEach(c => s.text(RIGHT + (c + 0.5) * W, y + RH / 2, '0', { size: 16, tone: 'soft', o: arrives * base * 0.7 }));
        if (filled > 0) s.list(RIGHT, y, ROW, { w: W, h: RH, size: 16, digits: 0, fill: clash > 0.5 ? 'coral' : 'violet', o: filled });
      }
      s.box(RIGHT, TOP + RH, 3 * W, RH, { fill: 'none', radius: 0, lit: got, o: got });
    });

    // ---- the two words
    const held = T.on(3, 0, 0.7), down = T.on(4, 1, 0.8), done = T.on(4, 2, 0.4, 0.4);
    if (T.step < 3 || inA > 0) {
      s.token(24, 26, 'New', { fill: 'blue', size: 22, w: 72, h: 46, o: T.on(0, 0, 0.4, 0.7) * inA });
      ['31', '4'].forEach((text, i) => {
        const p = i ? T.on(1, 1, 0.6, 1.1) : T.on(1, 1, 0.6, 0.4), from = [[60, 94], [147, 94]][i], to = [40.5 + (i ? 9.5 : 5) * CH, 184];
        s.text(from[0], from[1], text, { mono: true, size: 24, weight: 600, tone: i ? 'amber' : 'blue', o: T.on(0, 0, 0.4, i ? 3.3 : 2) * inA });
        if (p > 0 && p < 1) s.text(lerp(from[0], to[0], p), lerp(from[1], to[1], p), text, { mono: true, size: 24, weight: 600, tone: i ? 'amber' : 'blue' });
      });
    }
    rule(184, ['31', '4', '221'], { tones: ['blue', 'amber'], o: T.on(1, 0, 0.4) * inA, sums: T.on(1, 1, 0.4, 1.9), last: T.on(1, 2, 0.5, 0.4), tone: 'violet', fly: i => T.on(1, 1, 0.6, i ? 1.1 : 0.4) });
    s.arrow([[292, 184], [310, 184], [310, ONE], [328, ONE]], { p: T.on(1, 2, 0.6, 1.2), o: inA });

    // ---- York, on its way through the scenes
    {
      const at = [[106, 26, 82, 46], [LEFT, 14, 82, 34], [LEFT, 98, 82, 34], [274, 264, 82, 34]];
      let place = at[0];
      const go = (to, p) => { place = place.map((v, i) => lerp(v, to[i], p)); };
      go(at[1], held); go(at[2], down);
      const o = T.on(0, 0, 0.4, 1.1) * T.off(5, 0, 0.4);
      s.token(place[0], place[1], 'York', { fill: 'amber', size: lerp(22, 20, held), w: place[2], h: place[3], o: o * T.off(4, 2, 0.3) });
      s.token(at[3][0], at[3][1], 'York', { fill: 'amber', size: 20, w: at[3][2], h: at[3][3], o: o * done });
      s.text(170, lerp(31, 115, down), 'holds', { anchor: 'start', size: 19, tone: 'soft', o: T.on(3, 0, 0.4, 0.6) * T.off(4, 2, 0.3) });
      s.text(368, 281, 'holds now', { anchor: 'start', size: 19, tone: 'soft', o: T.on(4, 2, 0.4, 0.5) * T.off(5, 0, 0.4) });
    }

    // ---- the copy of the row
    const fetched = T.on(2, 0, 0.8, 0.5), foundO = Math.max(inA, inB) * (T.step >= 5 ? T.off(5, 0, 0.4) : 1) * (1 - down);
    if (fetched > 0) {
      s.list(RIGHT, lerp(TOP + RH, 250, fetched), ROW, { w: W, h: lerp(RH, H, fetched), size: lerp(16, 21, fetched), digits: 0, fill: 'violet', o: foundO });
      s.text(RIGHT + 1.5 * W, 306, 'found', { mono: true, size: 19, o: T.on(2, 0, 0.4, 1.2) * foundO });
      s.arrow([[348, 287], [318, 312]], { p: T.on(2, 1, 0.4, 1.8), o: inA });
      s.box(24, 316, 292, 58, { dash: true, label: '“a city, in America”', size: 24, o: T.on(2, 1, 0.5, 2) * inA });
      s.text(170, 396, 'our made-up reading of the numbers', { size: 18, tone: 'soft', o: T.on(2, 1, 0.5, 2.4) * inA });
    }

    // ---- the gate looks at York
    if (inB > 0.01) {
      const calm = inB * T.off(4, 1, 0.4), ask = T.on(3, 1, 0.7, 0.5), sum = T.on(3, 1, 0.4, 2);
      const xy = lerp(56, 140, down), hy = lerp(250, 188, down);
      s.text(LEFT - 12, xy + H / 2, 'x', { mono: true, anchor: 'end', size: 20, o: inB * T.on(3, 0, 0.4, 0.6) });
      s.list(LEFT, xy, HELD, { w: W, h: H, size: 21, digits: 0, fill: 'amber', show: i => T.on(3, 0, 0.3, 0.7 + i * 0.35), o: inB * T.on(3, 0, 0.4, 0.6) });
      s.text(LEFT - 12, 147, 'gate', { mono: true, anchor: 'end', size: 20, o: calm * T.on(3, 1, 0.3) });
      WEIGHTS.forEach((value, i) => {
        const x = LEFT + i * W, o = calm * T.on(3, 1, 0.3);
        s.box(x, 128, W, H, { fill: 'grey', radius: 0, o });
        s.text(lerp(x + W / 2, x + 47, ask), 147, write(value), { size: 19, weight: 500, o });
        s.text(x + 31, 147, '×', { size: 17, tone: 'soft', o: o * T.on(3, 1, 0.3, 1.1) });
        if (ask > 0) s.box(lerp(x + W / 2 - 10, x + 4, ask), lerp(62, 134, ask), 20, 26, { fill: 'amber', label: HELD[i], size: 18, radius: 2, o: calm });
      });
      s.text(LEFT + 1.5 * W, 184, 'its weights', { size: 18, tone: 'soft', o: calm * T.on(3, 1, 0.3, 0.8) });
      s.arrow([[262, 147], [280, 147]], { p: T.on(3, 1, 0.3, 1.7), o: calm });
      s.text(288, 147, '2 − 2 + 0 = 0', { anchor: 'start', size: 20, weight: 500, o: calm * sum });
      s.arrow([[412, 147], [430, 147]], { p: T.on(3, 2, 0.3), o: calm });
      s.box(436, 128, 100, H, { label: 'sigmoid', mono: true, size: 19, fill: 'grey', o: calm * T.on(3, 2, 0.4, 0.1) });
      s.arrow([[486, 170], [486, 188]], { p: T.on(3, 2, 0.3, 0.6), o: calm });
      s.text(486, 204, '0.5', { size: 24, weight: 600, o: calm * T.on(3, 2, 0.4, 0.8) });
      s.text(456, 204, 'part', { mono: true, anchor: 'end', size: 19, o: calm * T.on(3, 2, 0.4, 0.8) });
      s.arrow([[400, 204], [335, 204]], { p: T.on(3, 2, 0.5, 1.5), o: calm });

      // the door, and what gets through it
      const doorO = calm * T.on(3, 2, 0.4), pass = T.on(4, 0, 1.2, 0.1);
      if (pass > 0) {
        const x = lerp(RIGHT, LEFT, pass), y = hy, through = clamp((RIGHT - 28 - x) / 100);
        s.list(x, y, through > 0.5 ? HALF : ROW, { w: W, h: H, size: 21, digits: 0, fill: 'violet', o: inB });
        s.text(LEFT + 3 * W + 12, y + H / 2, 'half of the row', { anchor: 'start', size: 19, tone: 'soft', o: T.on(4, 1, 0.4, 0.8) * inB });
      }
      door(s, [284, 190, 44, 108], lerp(1, 0.5, T.on(3, 2, 0.6, 1.9)), doorO);
      s.sign(58, 207, '+', { r: 13, o: T.on(4, 1, 0.4, 0.8) * inB });
      s.arrow([[LEFT + 1.5 * W, 232], [LEFT + 1.5 * W, 256]], { p: T.on(4, 2, 0.3), o: inB });
      s.text(LEFT - 12, 281, 'x', { mono: true, anchor: 'end', size: 20, o: T.on(4, 2, 0.4, 0.2) * inB });
      s.list(LEFT, 262, AFTER, { w: W, h: H, size: 21, digits: 0, fill: 'green', show: i => T.on(4, 2, 0.3, 0.8 + i * 0.4), o: T.on(4, 2, 0.4, 0.2) * inB, lit: T.on(4, 2, 0.4, 2) });
    }

    // ---- two other tokens, and the same row
    if (inC > 0.01) {
      s.token(24, 16, 'New', { fill: 'blue', size: 20, w: 62, h: 34, o: inC }); s.token(92, 16, 'York', { fill: 'amber', size: 20, w: 74, h: 34, o: inC });
      s.text(182, 33, '221', { mono: true, anchor: 'start', size: 22, o: inC });
      s.arrow([[230, 33], [299, 33], [299, ONE], [328, ONE]], { o: inC, tone: clash > 0.5 ? 'coral' : 'soft' });
      [['green', '30', 24, 88], ['boat', '1', 118, 76]].forEach(([word, text, x, w], i) => {
        s.token(x, 126, word, { size: 22, w, h: 46, o: inC * T.on(5, 0, 0.4, 0.3 + i * 0.3) });
        s.text(x + w / 2, 194, text, { mono: true, size: 24, weight: 600, o: inC * T.on(5, 0, 0.4, 1.1 + i * 0.7) });
      });
      rule(286, ['30', '1', '211'], { tones: ['ink', 'ink'], o: inC * T.on(5, 1, 0.4), sums: T.on(5, 1, 0.4, 1.7), last: T.on(5, 1, 0.4, 2.4), tone: 'coral' });
      s.arrow([[292, 286], [310, 286], [310, ONE], [328, ONE]], { p: T.on(5, 2, 0.5), o: inC, tone: 'coral' });
      s.text(RIGHT + 1.5 * W, 262, 'two pairs, one row', { size: 19, tone: 'coral', weight: 500, o: inC * T.on(5, 2, 0.4, 0.8) });
    }

    // ---- a real table: thin rows, and sixteen of them are fetched
    if (big > 0.01) {
      const y = i => 62 + i * 5, shared = T.on(6, 2, 0.4, 0.3);
      s.text(RIGHT + 1.5 * W, 20, '10 million rows', { size: 20, weight: 600, o: big });
      s.text(RIGHT + 1.5 * W, 43, `we draw ${THIN}`, { size: 17, tone: 'soft', o: big });
      s.token(24, 218, 'New', { fill: 'blue', size: 22, w: 72, h: 46, o: big }); s.token(106, 218, 'York', { fill: 'amber', size: 22, w: 82, h: 46, o: big });
      s.raw(`<g opacity="${big.toFixed(2)}">`);
      for (let i = 0; i < THIN; i++) {
        const p = PICKED.indexOf(i), there = p < 0 ? 0 : T.on(6, 1, 0.3, 0.3 + p * 0.08), tone = p === SHARED && shared > 0.5 ? 'coral' : 'violet';
        const appears = clamp(T.on(6, 0, 1.8, 0.3) * THIN - i);
        s.raw(`<rect x="${RIGHT}" y="${y(i)}" width="${3 * W}" height="5" fill="${there > 0.5 ? FILL[tone][1] : '#ffffff'}" stroke="#d3dbf2" stroke-width="0.75" opacity="${appears.toFixed(2)}"/>`);
      }
      s.raw('</g>');
      PICKED.forEach((i, p) => s.line([[194, 241], [RIGHT - 6, y(i) + 2.5]], { p: T.on(6, 1, 0.5, 0.1 + p * 0.08), tone: p === SHARED && shared > 0.5 ? 'coral' : 'violet', width: p === SHARED && shared > 0.5 ? 3 : 1.5, o: big }));
      s.text(24, 296, '16 rows\nfor each token', { anchor: 'start', size: 19, o: T.on(6, 1, 0.4, 0.6) * T.off(6, 2, 0.3) });
      s.text(24, 296, 'for example,\n1 shared, 15 not', { anchor: 'start', size: 19, tone: 'coral', weight: 500, o: T.on(6, 2, 0.4, 0.4) });
    }
  },
};
