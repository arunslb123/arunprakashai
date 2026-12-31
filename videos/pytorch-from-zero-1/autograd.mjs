import { FILL, lerp } from '../kit/sheet.mjs';

// One ride: 4 floors, 14 seconds, with w = 2 and b = 1. All numbers are those that the code prints or PyTorch keeps:
// the kept 4 and −5 are MulBackward0._saved_other and PowBackward0._saved_self.
const X = 28, P = 112, W = 56, Y = 100, H = 44, MID = Y + H / 2; // the row of numbers: every 112 pixels one, 56 wide
const VALUES = [
  { label: '2', fill: 'violet', name: 'w' }, { label: '8', fill: 'green' }, { label: '9', fill: 'green', name: 'guess' },
  { label: '−5', fill: 'coral', name: 'error' }, { label: '25', fill: 'coral', name: 'loss' },
];
const PAPER = { x: 24, y: 244, w: 226, h: 176 }, ROW = 33, rowY = i => PAPER.y + 54 + i * ROW;
// each sum: its place, what is written on the paper, and the number that is kept there
const SUMS = [
  { sign: '×', write: 'times', keep: '4', on: [1, 1] },
  { sign: '+', write: 'plus b', on: [1, 2] },
  { sign: '−', write: 'minus 14', on: [1, 3] },
  { sign: '( )²', write: 'squared', keep: '−5', on: [1, 4] },
].map((sum, i) => ({ ...sum, x: X + i * P + W + (P - W) / 2 }));
const CHIP = 124; // where the kept number stands in its row
// the way back: which row is read, what is multiplied, and when it happens (seconds after the cue)
const BACK = [
  { row: 3, cue: 1, a: '2', k: '−5', out: '−10', join: 0.7, made: 2.8, go: 3.5 },
  { row: 2, cue: 2, a: '−10', k: '1', out: '−10', join: 0.3, made: 1.2, go: 1.9 },
  { row: 1, cue: 3, a: '−10', k: '1', out: '−10', join: 0.3, made: 1.1, go: 1.5, both: 2.6 },
  { row: 0, cue: 4, a: '−10', k: '4', out: '−40', join: 0.3, made: 1, go: 1.5 },
];

/** A bucket for blame: open at the top. */
function bucket(s, x, y, w, h, o = 1) {
  if (o < 0.01) return;
  s.raw(`<path d="M${x} ${y}L${x + w * 0.1} ${y + h}L${x + w * 0.9} ${y + h}L${x + w} ${y}" fill="#f4f6fd" stroke="#4d5a86" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" opacity="${o}"/>`);
}
/** An eye: this number is being watched. */
function eye(s, x, y, o) {
  if (o < 0.01) return;
  s.raw(`<g opacity="${o}" stroke="#14204a" stroke-width="1.6"><path d="M${x - 12} ${y}Q${x} ${y - 12} ${x + 12} ${y}Q${x} ${y + 12} ${x - 12} ${y}Z" fill="#fff"/><circle cx="${x}" cy="${y}" r="4" fill="#14204a"/></g>`);
}
function pencil(s, x, y, o) {
  if (o < 0.01) return;
  s.raw(`<g opacity="${o}" transform="translate(${x} ${y}) rotate(-52)"><path d="M0 0L9 -4.5L9 4.5Z" fill="#fff" stroke="#14204a" stroke-width="1.2" stroke-linejoin="round"/><rect x="9" y="-4.5" width="30" height="9" rx="1.5" fill="${FILL.amber[0]}" stroke="#14204a" stroke-width="1.2"/></g>`);
}

export default {
  title: 'Autograd: the way back is written down',
  alt: 'PyTorch works out a loss from the dials w and b in four sums: times 4, plus b, minus 14, squared. It writes each sum on a sheet of paper. Then backward reads the paper from the last entry to the first and passes the blame back. The dial b gets minus 10 and the dial w gets minus 40.',
  code: `w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

guess = w * 4 + b
error = guess - 14
loss = error ** 2
print(loss)

loss.backward()
print(w.grad, b.grad)`,
  steps: [
    { name: 'Two dials to watch', rest: 0.2, lines: [[], [1], [2]], say: 'The guess is wrong. Which way should each dial turn, and which one counts more? | Line 1 makes the dial w. The last words mean: watch this number. | The same for b. Each gets a bucket for its blame.' },
    { name: 'Forward, and written down', rest: 0.2, lines: [[4], [4], [4], [5], [6]], say: 'The sums run, and PyTorch writes each one down. | w times 4 floors makes 8. | Plus b, the guess is 9. | Minus the 14 of the stopwatch, the error is {−5~minus 5}. | Squared, the loss is 25. The paper keeps the {−5~minus 5} for later.' },
    { name: 'The last entry', rest: 0.2, lines: [7], say: 'Print the loss, and you also see the last entry on the paper: Pow. That is our square.' },
    { name: 'Backward', rest: 0.2, lines: [9], say: 'Backward reads the paper from the bottom up. | The square: 2 times the {−5~minus 5} it kept makes {−10~minus 10}. | A minus passes the blame on unchanged. | A plus passes it to both sides, so b gets {−10~minus 10}. | And times 4: w gets {−40~minus 40}.' },
    { name: 'The same as by hand', lines: [[10], [10], []], say: 'The same numbers as by hand. | Both are minus, so both dials go up, and w counts four times as much. | We wrote the way forward. PyTorch kept notes and found the way back.' },
  ],
  poster: [3, 4],
  stage(s, T) {
    const x = i => X + i * P, ghost = T.off(0, 1, 0.4), bx = SUMS[1].x, back = BACK.findLastIndex(step => T.on(3, step.cue, 0.2) > 0), read = back >= 0 ? BACK[back] : undefined;
    const reading = T.on(3, 1, 0.3) * T.off(4, 0, 0.3);

    // the question: the same chain, still empty, with a question mark under each dial
    if (ghost > 0.01) s.group({ o: ghost }, () => {
      for (const i of [0, 4]) s.box(x(i), Y, W, H, { fill: VALUES[i].fill, label: i ? 'loss' : 'w', mono: true, size: 20 });
      s.box(bx - 22, 178, 44, 36, { fill: 'violet', label: 'b', mono: true, size: 20 });
      s.line([[bx, 176], [bx, MID + 17]], { o: 0.35 });
      SUMS.forEach(({ x: at }) => { s.line([[at - 27, MID], [at + 27, MID]], { o: 0.35 }); });
      const p = T.on(0, 0, 2.2, 1.1);
      s.arrow([[x(4) + 28, 154], [x(4) + 28, 240], [x(0) + 28, 240], [x(0) + 28, 200]], { tone: 'coral', width: 3, p });
      s.arrow([[bx, 238], [bx, 220]], { tone: 'coral', width: 3, p: T.on(0, 0, 0.3, 2.6) });
      s.text(x(0) + 28, 174, '?', { size: 34, weight: 600, tone: 'coral', o: T.on(0, 0, 0.4, 3) });
      s.text(bx + 44, 197, '?', { size: 34, weight: 600, tone: 'coral', o: T.on(0, 0, 0.4, 3.9) });
      s.text(280, 290, 'which way, and how much?', { size: 24, weight: 500, o: T.on(0, 0, 0.4, 1.4) });
    });

    // the places of the numbers to come
    VALUES.forEach((_, i) => s.box(x(i), Y, W, H, { fill: 'none', dash: true, o: i ? 0.45 * (1 - T.on(...SUMS[i - 1].on, 0.4, 0.9)) * (i === 4 ? T.on(0, 1, 0.4) : 1) : 0 }));

    // w and b, watched, each with an empty bucket
    const w = T.on(0, 1), b = T.on(0, 2), pockets = T.on(0, 2, 0.5, 1.6), watch = T.off(1, 0, 0.4);
    s.box(x(0), Y, W, H, { fill: 'violet', label: '2', size: 22, o: w });
    s.text(x(0) + 28, Y - 16, 'w', { mono: true, size: 20, o: w });
    eye(s, x(0) + 28, Y - 46, T.on(0, 1, 0.4, 1.9) * watch);
    s.text(x(0) + 50, Y - 46, 'watched', { anchor: 'start', tone: 'soft', o: T.on(0, 1, 0.4, 1.9) * watch });
    s.box(bx - 22, 178, 44, 36, { fill: 'violet', label: '1', size: 21, o: b });
    s.text(bx - 36, 196, 'b', { mono: true, size: 20, o: b });
    eye(s, bx, 236, T.on(0, 2, 0.4, 0.5) * watch);
    s.text(bx + 22, 236, 'watched', { anchor: 'start', tone: 'soft', o: T.on(0, 2, 0.4, 0.5) * watch });
    bucket(s, x(0) - 2, 150, 60, 36, pockets);
    s.text(x(0) + 28, 202, 'w.grad', { mono: true, size: 17, o: pockets });
    bucket(s, bx + 34, 182, 60, 36, pockets);
    s.text(bx + 102, 202, 'b.grad', { mono: true, size: 17, anchor: 'start', o: pockets });

    // the row of sums, one after another
    SUMS.forEach((sum, i) => {
      const [step, cue] = sum.on, here = T.on(step, cue, 0.4), made = T.on(step, cue, 0.4, i === 2 ? 1.9 : 0.9), now = read?.row === i ? reading : 0;
      if (i === 0) { s.box(sum.x - 22, 26, 44, 38, { fill: 'blue', label: '4', size: 21, o: here }); s.text(sum.x + 30, 45, 'floors', { anchor: 'start', tone: 'soft', o: here }); }
      if (i === 2) { s.box(sum.x - 22, 26, 44, 38, { label: '14', size: 21, o: here }); s.text(sum.x + 30, 45, 'stopwatch', { anchor: 'start', tone: 'soft', o: here }); }
      if (i === 0 || i === 2) s.arrow([[sum.x, 67], [sum.x, MID - 18]], { p: here });
      if (i === 1) s.arrow([[sum.x, 176], [sum.x, MID + 18]], { p: here });
      s.line([[x(i) + W + 1, MID], [sum.x - 16, MID]], { p: here });
      s.arrow([[sum.x + 16, MID], [x(i + 1) - 2, MID]], { p: made });
      s.sign(sum.x, MID, sum.sign, { r: i === 3 ? 17 : 15, size: i === 3 ? 17 : 21, fill: now > 0.5 || (here > 0.5 && T.t < T.time(step, cue) + 2.2) ? 'amber' : 'white', o: here });
      const { label, fill, name } = VALUES[i + 1];
      s.box(x(i + 1), Y, W, H, { fill, label, size: 22, o: made });
      if (name) s.text(x(i + 1) + 28, Y - 16, name, { mono: true, size: 18, o: made });
    });

    // the sheet of paper
    const paper = T.on(1, 0, 0.5, 1.2), { x: px, y: py, w: pw, h: ph } = PAPER;
    if (paper > 0.01) {
      s.raw(`<g opacity="${paper}"><path d="M${px} ${py}H${px + pw - 18}L${px + pw} ${py + 18}V${py + ph}H${px}Z" fill="#fffdf4" stroke="#aab6d8" stroke-width="1.25"/><path d="M${px + pw - 18} ${py}V${py + 18}H${px + pw}" fill="#f4f0dc" stroke="#aab6d8" stroke-width="1.25"/></g>`);
      s.text(px + 14, py + 18, 'written down', { anchor: 'start', tone: 'soft', o: paper });
      // the row that is read now
      if (read) {
        const from = back ? BACK[back - 1].row : read.row, at = lerp(rowY(from), rowY(read.row), T.on(3, read.cue, 0.35));
        s.raw(`<rect x="${px + 4}" y="${at - 14}" width="${pw - 8}" height="28" rx="3" fill="#ffe24a" opacity="${reading}"/>`);
      }
      const last = T.show([2, 0], [3, 0]);
      s.raw(`<rect x="${px + 4}" y="${rowY(3) - 14}" width="${pw - 8}" height="28" rx="3" fill="#ffe24a" opacity="${last * T.on(2, 0, 0.3, 2.4)}"/>`);
      SUMS.forEach((sum, i) => {
        s.raw(`<path d="M${px + 10} ${rowY(i) + 15}H${px + pw - 10}" stroke="#e3e0cf" stroke-width="1" opacity="${paper}"/>`);
        const p = T.on(...sum.on, 0.9, i === 3 ? 1.2 : i === 2 ? 2 : 1.1), letters = Math.round(p * sum.write.length);
        if (p <= 0) return;
        s.text(px + 14, rowY(i), String(i + 1), { anchor: 'start', tone: 'soft', o: p > 0 ? 1 : 0 });
        s.text(px + 38, rowY(i), sum.write.slice(0, letters), { anchor: 'start', size: 19, weight: 500 });
        if (sum.keep) s.box(px + CHIP, rowY(i) - 12, 38, 24, { fill: i ? 'coral' : 'blue', label: sum.keep, size: 18, o: T.on(...sum.on, 0.4, i === 3 ? 3 : 1.9) });
        if (sum.keep) s.text(px + CHIP + 46, rowY(i), 'kept', { anchor: 'start', tone: 'soft', o: T.on(...sum.on, 0.4, i ? 3 : 1.9) });
        pencil(s, px + 42 + letters * 9.4, rowY(i) + 4, p < 1 ? 1 : T.off(...sum.on, 0.3, i === 3 ? 2.2 : i === 2 ? 3 : 2.1));
      });
    }

    // what print shows: the name of the last entry on the paper
    const print = T.show([2, 0], [3, 0]);
    if (print > 0.01) s.group({ o: print }, () => {
      s.text(274, 266, 'printed', { anchor: 'start', tone: 'soft' });
      s.raw(`<rect x="365" y="315" width="32" height="26" rx="3" fill="#ffe24a" opacity="${T.on(2, 0, 0.3, 2.4)}"/>`);
      s.text(274, 300, 'tensor(25.,', { mono: true, size: 17, anchor: 'start' });
      s.text(274, 328, 'grad_fn=<PowBackward0>)', { mono: true, size: 17, anchor: 'start' });
      s.arrow([[381, 346], [381, rowY(3)], [254, rowY(3)]], { p: T.on(2, 0, 0.6, 3) });
      s.text(393, 374, 'power', { size: 20, weight: 500, anchor: 'start', o: T.on(2, 0, 0.4, 3.2) });
    });

    // the way back: one sum at a time at the right, and what comes out goes to its place on the row
    const A = 276, K = 374, O = 474, E = 268, eh = 44;
    const under = i => [x(i) + 2, 150], rest = [under(3), under(2), under(1), [x(0) + 2, 152]], intoB = [bx + 38, 184];
    if (read) {
      const { cue, a, k, out, join, made, go, row } = read, near = T.on(3, cue, 0.5, join), there = T.on(3, cue, 0.4, made), stay = (back < 3 ? T.off(3, cue + 1, 0.25) : 1) * T.off(4, 0, 0.3);
      const old = back ? rest[back - 1] : undefined, keep = [px + CHIP, rowY(row) - 12];
      s.text(A, 372, ['square: twice what went in', 'minus: the same goes on', 'plus: the same goes to both', 'times: use the other number'][back], { anchor: 'start', size: 19, weight: 500, o: T.on(3, cue, 0.3) * stay });
      s.box(old ? lerp(old[0], A, near) : A, old ? lerp(old[1], E, near) : E, old ? lerp(52, 60, near) : 60, old ? lerp(28, eh, near) : eh, { fill: old ? 'coral' : 'white', radius: 12 * (old ? 1 : 0.3), label: a, size: 21, o: near * stay });
      s.sign(A + 79, E + 21, '×', { r: 13, size: 19, o: near * stay });
      const chip = SUMS[row].keep;
      s.box(chip ? lerp(keep[0], K, near) : K, chip ? lerp(keep[1], E, near) : E, chip ? lerp(38, 56, near) : 56, chip ? lerp(24, eh, near) : eh, { fill: chip ? (row ? 'coral' : 'blue') : 'white', label: k, size: 21, o: near * stay });
      s.sign(K + 77, E + 21, '=', { r: 13, size: 19, o: there * stay });
      s.box(O, E, 64, eh, { fill: 'coral', radius: 12, label: out, size: 21, o: there * stay * (T.on(3, cue, 0.01, go) > 0 ? 0.3 : 1) });
      if (old) s.text(A + 30, E + 60, 'comes in', { tone: 'soft', o: near * stay });
      s.text(K + 28, E + 60, chip ? 'kept' : 'slope', { tone: 'soft', o: near * stay });
      s.text(O + 32, E + 60, 'goes on', { tone: 'soft', o: there * stay });
    }
    // one blame travels: it leaves its place when the next sum takes it in, and only the buckets keep theirs
    BACK.forEach((step, i) => {
      const taken = i < 3 && T.on(3, BACK[i + 1].cue, 0.01, BACK[i + 1].join) > 0;
      const fly = (to, late, w = 52, h = 28) => { const p = T.on(3, step.cue, 0.8, late); s.box(lerp(O, to[0], p), lerp(E, to[1], p), lerp(64, w, p), lerp(eh, h, p), { fill: 'coral', radius: 12, label: step.out, size: 18, o: p > 0 && !(taken && to === rest[i]) ? 1 : 0 }); };
      fly(rest[i], step.go);
      if (step.both) fly(intoB, step.both);
    });

    // what the last line prints, and the two ways
    s.text(274, 266, 'printed', { anchor: 'start', tone: 'soft', o: T.show([4, 0], [4, 2]) });
    s.text(274, 300, 'tensor(-40.) tensor(-10.)', { mono: true, size: 17, anchor: 'start', o: T.show([4, 0], [4, 2]) });
    // which way the two dials go, and how much each one counts: 40 against 10
    const turns = T.show([4, 1], [4, 2]);
    if (turns > 0.01) s.group({ o: turns }, () => [['w', 316, 64, 0.9], ['b', 436, 16, 0.9]].forEach(([name, at, far, late]) => {
      s.text(at, 410, name, { mono: true, size: 20 });
      s.arrow([[at, 392], [at, 392 - far]], { tone: 'violet', width: 5, p: T.on(4, 1, 0.8, late) });
      s.text(at + 18, 384, 'up', { anchor: 'start', size: 19, weight: 500, o: T.on(4, 1, 0.4, late + 0.8) });
    }));
    s.text(406, 282, 'our code', { size: 20, weight: 500, o: T.on(4, 2) });
    s.arrow([[280, 308], [534, 308]], { tone: 'green', width: 4, p: T.on(4, 2, 1) });
    s.text(406, 352, 'backward()', { mono: true, size: 19, weight: 500, o: T.on(4, 2, 0.4, 2.2) });
    s.arrow([[534, 378], [280, 378]], { tone: 'coral', width: 4, p: T.on(4, 2, 1, 2.2) });
  },
};
