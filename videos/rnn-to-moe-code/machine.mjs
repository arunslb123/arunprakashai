import { lerp } from '../kit/sheet.mjs';

// The weights are made up, so that the sums are easy. The random ones at the end are those of a new machine, nn.Linear(2, 3) after torch.manual_seed(11).
const X = [2, 1], W = [3, -1];
const TABLE = [[3, -1], [1, 2], [-2, 1]];
const RANDOM = [[-0.5, -0.02], [0.69, -0.47], [0.12, 0.27]];
const SUMS = ['6 − 1', '2 + 2', '−4 + 1'];
const write = (value, digits = 0) => value.toFixed(digits).replace('-', '−');

export default {
  title: 'A machine is a table of numbers',
  alt: 'A list of two numbers and a list of two weights are matched in pairs, multiplied and added up to one number. A machine is a table with three rows of weights. The list goes along every row, so two numbers go in and three come out.',
  code: `x = torch.tensor([2., 1.])
w = torch.tensor([3., -1.])
print(x @ w)

layer = nn.Linear(2, 3)
print(layer(x).shape)`,
  steps: [
    { name: 'Two lists', lines: [[1], [2]], say: 'Here is a list of two numbers, 2 and 1. | And here is another, 3 and minus 1: the weights.' },
    { name: 'Pairs, then a sum', lines: [3], say: 'Line 3 puts the numbers in pairs. | The first pair is 2 times 3, so 6. | The second is 1 times minus 1, so minus 1. | Add them up: 6 and minus 1 make 5. | Two lists went in, one number came out.' },
    { name: 'A table of weights', lines: [5], say: 'Line 5 builds a machine: a table of weights. | The 2 says that two numbers go in. | The 3 says that three come out, so there are three rows.' },
    { name: 'Every row answers', lines: [6], say: 'Now the machine gets our list. | The first row makes 6 and minus 1 again, so 5. | The second row makes 2 and 2, so 4. | The third makes minus 4 and 1, so minus 3. | Three rows, so three numbers. Line 6 prints how many there are.' },
    { name: 'New weights', lines: [[5], [5], []], say: 'We made these weights up. A new machine gets random ones. | Its answers mean nothing yet. | Training changes them, little by little, until the answers are good.' },
  ],
  poster: [3, 4],
  stage(s, T) {
    // First x and w alone: two lists, pulled apart into pairs, multiplied, added.
    const alone = T.off(2, 0, 0.3), apart = T.on(1, 0, 0.7);
    if (alone > 0.01) s.group({ o: alone }, () => {
      const label = lerp(162, 54, apart), left = [lerp(190, 96, apart), lerp(280, 374, apart)], middle = left.map(x => x + 45);
      const row = (y, values, fill, o) => values.forEach((value, i) => s.box(left[i], y, 90, 54, { fill, label: write(value), size: 27, radius: 2, o }));
      const near = T.off(1, 0, 0.3);
      row(34, X, 'amber', T.on(0, 0));
      s.text(label, 61, 'x', { mono: true, size: 24, o: T.on(0, 0) });
      s.text(392, 61, 'a list', { anchor: 'start', size: 19, tone: 'soft', o: T.on(0, 0) * near });
      row(126, W, 'blue', T.on(0, 1));
      s.text(label, 153, 'w', { mono: true, size: 24, o: T.on(0, 1) });
      s.text(392, 153, 'the weights', { anchor: 'start', size: 19, tone: 'soft', o: T.on(0, 1, 0.5, 2) * near });
      ['6', '−1'].forEach((made, i) => {
        s.sign(middle[i], 107, '×', { r: 14, o: T.on(1, i + 1) });
        s.arrow([[middle[i], 186], [middle[i], 222]], { p: T.on(1, i + 1, 0.4, 0.9) });
        s.box(left[i] + 5, 228, 80, 50, { label: made, size: 27, o: T.on(1, i + 1, 0.4, 1.3) });
      });
      s.sign(280, 253, '+', { r: 17, size: 25, o: T.on(1, 3) });
      s.line([[188, 253], [258, 253]], { p: T.on(1, 3) });
      s.line([[372, 253], [302, 253]], { p: T.on(1, 3) });
      s.arrow([[280, 275], [280, 324]], { p: T.on(1, 3, 0.5, 0.8) });
      s.box(230, 330, 100, 62, { fill: 'green', label: '5', size: 32, o: T.on(1, 3, 0.5, 1.6), lit: T.show([1, 4], [2, 0]) });
      s.text(214, 361, 'x @ w', { mono: true, anchor: 'end', size: 22, o: T.on(1, 3, 0.5, 1.6) });
    });

    // Then the machine: x above, the table under it, one answer beside every row.
    const seen = T.on(2, 0, 0.5, 0.2);
    if (seen < 0.01) return;
    const L = 48, C = 104, R = 60, top = 134, out = 424, given = T.on(3, 0);
    const random = T.on(4, 0, 0.5, 1.9), trained = Math.floor(T.on(4, 2, 3.2, 0.3) * 14) / 14, decimals = T.on(4, 0, 0.1, 1.9) > 0 ? 2 : 0;
    const weights = TABLE.map((row, r) => row.map((value, c) => (random ? lerp(RANDOM[r][c], value, trained) : value)));

    // the list that goes in
    X.forEach((value, i) => s.box(L + i * C, 32, C, 46, { fill: 'amber', label: given > 0.5 ? write(value) : ' ', size: 25, radius: 2, o: T.on(2, 1) }));
    s.text(28, 55, 'x', { mono: true, size: 21, o: given });
    s.text(268, 55, '2 numbers go in', { anchor: 'start', size: 19, tone: 'soft', o: T.show([2, 1], [3, 0]) });
    [0, 1].forEach(i => s.arrow([[L + (i + 0.5) * C, 84], [L + (i + 0.5) * C, 124]], { p: T.on(2, 1, 0.5, 0.4) }));

    // the table, and what each row makes
    TABLE.forEach((_, r) => {
      const y = top + r * R, mid = y + R / 2, turn = r + 1;
      const drop = T.on(3, turn, 0.8, 0.1), room = T.on(3, turn, 0.5, 0.1) * (r < 2 ? T.off(3, turn + 1, 0.3) : T.off(3, 4, 0.3));
      weights[r].forEach((value, c) => {
        const x = L + c * C;
        s.box(x, y, C, R, { fill: 'blue', radius: 0, o: seen });
        s.text(lerp(x + C / 2, x + 79, room), mid, write(value, decimals), { size: 25, weight: 500, o: seen });
        s.text(x + 53, mid, '×', { size: 20, tone: 'soft', o: T.on(3, turn, 0.3, 0.7) * room });
      });
      s.text(330, mid, SUMS[r], { size: 24, o: T.on(3, turn, 0.4, 1.1) * T.off(4, 0, 0.3) });
      s.arrow([[266, mid], [414, mid]], { p: T.on(2, 2, 0.4, r * 0.15), o: T.off(3, turn, 0.3) });
      s.arrow([[388, mid], [414, mid]], { p: T.on(3, turn, 0.3, 1.6), o: T.off(4, 0, 0.3) });
      s.arrow([[266, mid], [414, mid]], { p: T.on(4, 0, 0.3) });
      const answer = weights[r][0] * X[0] + weights[r][1] * X[1], made = T.on(3, turn, 0.4, 1.8);
      s.box(out, y, 100, R, { radius: 2, o: T.on(2, 2, 0.4, r * 0.15) });
      s.box(out, y, 100, R, { fill: 'green', radius: 2, o: made * (random ? lerp(1 - random, 1, trained) : 1) });
      s.text(out + 50, mid, write(answer, decimals), { size: 25, weight: 500, o: made });
    });
    // the copy of x that visits a row
    [1, 2, 3].forEach(turn => X.forEach((value, i) => {
      const p = T.on(3, turn, 0.8, 0.1), y = top + (turn - 1) * R;
      s.box(lerp(L + i * C, L + i * C + 7, p), lerp(32, y + 9, p), lerp(C, 34, p), lerp(46, R - 18, p), { fill: 'amber', label: write(value), size: 24, radius: 2, o: T.on(3, turn, 0.15) * T.off(3, turn + 1, 0.3) });
    }));

    // an outline around the row that works; before that, the three rows are counted
    TABLE.forEach((_, r) => {
      const count = T.on(2, 2, 0.25, 2.2 + r * 0.4) * T.off(2, 2, 0.25, 2.6 + r * 0.4), works = T.on(3, r + 1, 0.3) * T.off(3, r + 2, 0.3);
      s.box(L, top + r * R, 2 * C, R, { fill: 'none', lit: Math.max(count, works), radius: 0, o: Math.max(count, works) });
    });
    s.text(L + C, 340, 'layer', { mono: true, size: 21, o: T.on(2, 0) });
    s.text(out + 50, 340, 'layer(x)', { mono: true, size: 20, o: T.on(3, 1, 0.4, 1.8) });
    s.text(out + 50, 108, '3 come out', { size: 19, tone: 'soft', o: T.show([2, 2], [3, 0]) });
    s.box(out, top, 100, 3 * R, { fill: 'none', radius: 2, lit: T.show([3, 4], [4, 0]), o: T.on(3, 4) });
    // the line of code, with its two numbers in colour
    const plan = T.show([2, 0], [3, 0]);
    s.group({ x: 146, y: 392, o: plan }, () => {
      s.box(142.7, -17, 17, 34, { fill: 'amber', o: T.on(2, 1) });
      s.box(185.9, -17, 17, 34, { fill: 'green', o: T.on(2, 2) });
      s.text(0, 0, 'nn.Linear(2, 3)', { mono: true, anchor: 'start', size: 24 });
    });
    s.text(280, 392, 'layer(x).shape', { mono: true, size: 22, anchor: 'end', o: T.show([3, 4], [4, 0], 0.4) });
    s.arrow([[294, 392], [334, 392]], { p: T.on(3, 4, 0.4, 0.4), o: T.off(4, 0) });
    s.text(348, 392, '3 numbers', { anchor: 'start', size: 22, weight: 500, o: T.on(3, 4, 0.4, 0.7) * T.off(4, 0) });
    // the last step
    s.text(L + C, 392, 'random', { size: 21, weight: 500, tone: 'coral', o: T.on(4, 0, 0.4, 1.9) * T.off(4, 2) });
    s.text(out + 50, 392, 'no use yet', { size: 21, weight: 500, tone: 'coral', o: T.on(4, 1) * T.off(4, 2) });
    s.text(L + C, 392, 'trained', { size: 21, weight: 500, tone: 'green', o: T.on(4, 2, 0.4, 3.2) });
    s.mark(out + 50, 392, true, { o: T.on(4, 2, 0.4, 3.2) });
  },
};
