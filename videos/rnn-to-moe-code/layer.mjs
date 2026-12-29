import { FILL, along, lerp } from '../kit/sheet.mjs';

// Three of the 72 numbers of each token (places 27, 43 and 51), from the trained transformer of the page's demo. For these three the rounded numbers add up, but for two of the last sums.
const WORDS = ['4', '2', '7', 'en'];
const EMB = [[-0.4, 0.6, 0.2], [0.5, -0.4, -0.1], [-0.4, 0.4, -0.2], [0.8, 0.6, 0.2]];
const PLACE = [[0.2, 0.1, 0.2], [0.6, 0, -0.4], [0.4, 0.3, 0.3], [-1, -0.3, -0.3]];
// x at the start, and after each of the four things that are added to it
const X = [
  [[-0.2, 0.7, 0.4], [1.1, -0.4, -0.5], [0, 0.7, 0.1], [-0.2, 0.3, -0.1]],
  [[-0.5, 1.8, 1.1], [0.4, -0.2, -0.3], [-0.7, 0.7, -0.4], [0, 1.4, 0.6]],
  [[-2, 3, 1.1], [-0.7, 0.9, -0.5], [-1.6, 1.6, 0.8], [-0.4, 1.2, 1.4]],
  [[-2, 2.7, 2], [-0.9, 1.1, 0.5], [-2.4, 3.2, 1.5], [-0.7, 1.1, 2.4]],
  [[1.3, 1.6, 3], [0.1, -0.5, 3.6], [-4, 2.8, 4.2], [-1.1, -2.5, 6.3]],
];
const FOUND = [
  [[-0.3, 1.1, 0.7], [-0.7, 0.2, 0.2], [-0.7, 0, -0.5], [0.2, 1.1, 0.7]],
  [[-1.5, 1.2, 0], [-1.1, 1.1, -0.2], [-0.9, 0.9, 1.2], [-0.4, -0.2, 0.8]],
  [[0, -0.3, 1], [-0.2, 0.2, 1], [-0.8, 1.6, 0.7], [-0.3, -0.1, 1]],
  [[3.3, -1.1, 1], [1, -1.6, 3.1], [-1.6, -0.4, 2.7], [-0.4, -3.6, 4]],
];
// how much each token (a row) takes from each list: the average of the four heads
const SHARES = [
  [[1], [0.54, 0.46], [0.24, 0.4, 0.36], [0.64, 0.05, 0.08, 0.23]],
  [[1], [0.89, 0.11], [0.33, 0.31, 0.36], [0.91, 0.04, 0.01, 0.04]],
];

export default {
  title: 'One layer: look, think, and add',
  alt: 'The tokens 4, 2, 7 and en are four lists of numbers. In a layer each list first takes a mix from the lists at its left, and then goes alone through a small network. Both results are added to the list. After one layer the model says six, after two it says four.',
  code: `x = emb(ids) + place[:4]
for norm1, look, norm2, think in layers:
    x = x + look(norm1(x))
    x = x + think(norm2(x))
scores = out(norm(x[-1]))`,
  steps: [
    { name: 'Where it stands', lines: [1], say: 'Each token is a list of 72 numbers. We draw three. | The 4 can’t tell that it comes first, so every place has a list too. | Add the two, and that is {x~ex}.' },
    { name: 'Look', lines: [[2], [3], [3], [3], [3]], say: 'The loop hands us the four parts of a layer. | First, {norm1~norm one} brings the numbers to a common size. | Then the look: {en~E N} mixes its own list with those at its left, and takes most from the 4. | All four do this at once, and nobody looks to the right. | What they found is added. Nothing is written over.' },
    { name: 'Think', lines: [[4], [4], [4]], say: 'Again the numbers come to a common size. | Then think: each list goes through the same small network, alone. | And what they thought is added too.' },
    { name: 'The second layer', lines: [[], [2], [3], [4]], say: 'After one layer, the model would say “six”. Among all 112 words it gets the biggest share, 30%. | The second layer has the same parts, but its own weights. | The tokens look again, and add what they find. | Each one thinks again, alone, and adds that too.' },
    { name: 'The answer', lines: [5], say: 'The last step reads only the last list, the one of {en~E N}. | It says “four”, with a share of 100%, and that is right.' },
  ],
  poster: [1, 3],
  stage(s, T) {
    const CX = [146, 262, 378, 494], W = 64, H = 27, TOP = 54, on = ([step, cue, late = 0], seconds = 0.4) => T.on(step, cue, seconds, late);
    const lists = (y, values, more = {}) => values.forEach((list, i) => s.list(CX[i] - W / 2, y, list, { down: true, w: W, h: H, size: 17, digits: 1, most: 3, ...more, o: (more.o ?? 1) * (more.each?.(i) ?? 1) }));
    const name = (y, text, o = 1) => s.text(24, y, text, { mono: true, anchor: 'start', size: 18, o });
    const signs = (y, sign, o) => CX.forEach(x => s.sign(x, y, sign, { r: 13, o }));
    const ending = T.on(4, 0, 0.5, 0.6);

    // the tokens, and at the end only the last one counts
    WORDS.forEach((word, i) => s.token(CX[i] - 22, 10, word, { w: 44, h: 34, fill: (i === 3 && (ending > 0.5 || T.show([1, 2], [1, 3]) > 0.5)) || (i === 0 && T.show([0, 1], [0, 2]) > 0.5) ? 'amber' : 'white', o: i < 3 ? 1 - 0.65 * ending : 1 }));

    // the four things that are added, one after the other
    const jobs = [
      { machine: 'look', norm: 'norm1', start: [1, 1], work: [1, 2], all: [1, 3], slow: 2, add: [1, 4], sum: [1, 4, 1.1], end: [2, 0] },
      { machine: 'think', norm: 'norm2', start: [2, 0, 0.5], work: [2, 1, 0.3], slow: 1.6, add: [2, 2], sum: [2, 2, 0.9], end: [3, 0] },
      { machine: 'look', norm: 'norm1', start: [3, 2], work: [3, 2, 0.3], all: [3, 2, 0.3], slow: 0.9, add: [3, 2, 1.7], sum: [3, 2, 2.3], end: [3, 3] },
      { machine: 'think', norm: 'norm2', start: [3, 3, 0.4], work: [3, 3, 0.6], slow: 0.8, add: [3, 3, 1.8], sum: [3, 3, 2.4], end: [4, 0] },
    ];
    const done = jobs.filter(job => on(job.end, 0.6) > 0).length;

    // x = emb + place
    const met = T.on(0, 2, 0.6), sum0 = T.on(0, 2, 0.5, 0.9), left0 = T.on(1, 0, 0.5);
    if (left0 < 1) {
      lists(TOP, EMB, { o: T.on(0, 0, 0.5, 0.3) * (1 - left0) });
      name(TOP + 42, 'emb', T.on(0, 0, 0.5, 0.3) * (1 - left0));
      const y = lerp(210, 178, met), o = T.on(0, 1, 0.5, 1.6) * (1 - left0);
      lists(y, PLACE, { o }); name(y + 42, 'place', o);
      ['1st', '2nd', '3rd', '4th'].forEach((text, i) => s.text(CX[i], y + 100, text, { size: 17, tone: 'soft', o: o * (1 - met) }));
      signs(158, '+', met * (1 - left0));
      signs(282, '=', sum0 * (1 - left0));
    }
    // the sum moves up and is the new x
    const newest = (values, came, up, text) => { lists(lerp(302, TOP, up), values, { o: came }); name(344, text, came * (1 - Math.min(1, up * 3))); };
    if (done === 0) newest(X[0], sum0, left0, 'x');

    // the plan of a layer, for the line that hands over its parts
    const plan = (number, y, o, since) => {
      s.box(24, y, 512, 88, { fill: 'none', o }); s.text(40, y + 20, `layer ${number}`, { anchor: 'start', size: 18, o });
      ['norm1', 'look', 'norm2', 'think'].forEach((part, k) => s.box(40 + k * 122, y + 40, 114, 36, { label: part, mono: true, size: 18, fill: ['grey', 'violet', 'grey', 'blue'][k], o: o * T.on(since[0], since[1], 0.3, 0.4 + k * 0.35) }));
    };
    plan(1, 176, T.show([1, 0], [1, 1]), [1, 0]);
    plan(2, 280, T.show([1, 0], [1, 1]) * 0.45, [1, 0]);
    plan(2, 176, T.show([3, 1], [3, 2]), [3, 1]);

    jobs.forEach((job, k) => {
      const from = X[k], start = on(job.start), add = on(job.add, 0.6), sum = on(job.sum), left = on(job.end, 0.5), run = start * (1 - add), work = on(job.work, job.slow), second = k > 1;
      if (done === k && k > 0 && on(jobs[k - 1].end, 0.6) === 1) lists(TOP, from);
      if (done !== k && !(done === k + 1 && left < 1)) return;
      if (done === k + 1 && left < 1) lists(TOP, from, { o: 1 - left });
      if (run > 0) {
        CX.forEach(x => { s.line([[x, 140], [x, 150]], { o: run }); s.box(x - W / 2, 150, W, 22, { fill: 'grey', o: run }); });
        name(161, job.norm, run);
      }
      const there = on(job.work) * (1 - add);
      if (there > 0 && job.machine === 'look') {
        s.box(100, 184, 440, 72, { fill: 'violet', o: there }); name(220, 'look', there);
        const all = on(job.all, job.slow * 0.8);
        SHARES[second ? 1 : 0].forEach((row, to) => {
          const p = to === 3 ? work : all;
          if (p < 0.01) return;
          row.forEach((share, i) => {
            const path = [[CX[i], 172], [CX[i], 184], [CX[to], 250]];
            s.line(path, { tone: 'ink', width: 1.2 + share * 5, p, o: there });
            const dot = along(path, p); if (p < 0.99) s.raw(`<circle cx="${dot[0]}" cy="${dot[1]}" r="6" fill="${FILL.amber[0]}" stroke="${FILL.amber[1]}" opacity="${there}"/>`);
          });
          s.arrow([[CX[to], 250], [CX[to], 272]], { tone: 'ink', p: p > 0.95 ? 1 : 0, o: there });
        });
      }
      if (there > 0 && job.machine === 'think') {
        name(220, 'think', there);
        CX.forEach(x => {
          s.box(x - 40, 184, 80, 72, { fill: 'blue', o: there });
          s.line([[x, 172], [x, 184]], { tone: 'ink', o: there, p: work });
          const rows = [[-20, 0, 20], [-26, -9, 9, 26], [-20, 0, 20]], ys = [196, 220, 244];
          for (const r of [0, 1]) for (const a of rows[r]) for (const b of rows[r + 1]) s.line([[x + a, ys[r]], [x + b, ys[r + 1]]], { tone: 'ink', width: 0.8, o: there * 0.6, p: Math.min(1, Math.max(0, work * 2 - r)) });
          rows.forEach((row, r) => row.forEach(a => s.raw(`<circle cx="${x + a}" cy="${ys[r]}" r="4" fill="${work * 2 >= r ? FILL.amber[0] : '#fff'}" stroke="#14204a" opacity="${there}"/>`)));
          s.arrow([[x, 256], [x, 272]], { tone: 'ink', o: there, p: work > 0.95 ? 1 : 0 });
        });
      }
      // what it found comes up beside the old list, and the sum of the two is the new x
      const seen = i => { const [step, cue, late = 0] = job.all && i < 3 ? job.all : job.work; return on([step, cue, late + job.slow * (job.all && i < 3 ? 0.72 : 0.9)]); };
      lists(lerp(276, 178, add), FOUND[k], { o: 1 - left, each: seen });
      s.text(24, 220, job.machine === 'look' ? 'found' : 'thought', { anchor: 'start', size: 18, tone: 'soft', o: T.on(job.add[0], job.add[1], 0.4, (job.add[2] ?? 0) + 0.4) * (1 - left) });
      signs(158, '+', add * (1 - left));
      signs(282, '=', sum * (1 - left));
    });
    jobs.forEach((job, k) => {
      const sum = on(job.sum), up = on(job.end, 0.6);
      if (sum > 0 && (done === k || (done === k + 1 && up < 1))) newest(X[k + 1], sum, up, 'new x');
    });
    if (done === 4) on(jobs[3].end, 0.6) === 1 && lists(TOP, X[4], { each: i => (i < 3 ? 1 - 0.65 * ending : 1) });
    name(TOP + 42, 'x', left0);

    // the two layers, and what the last step says after each
    const chips = T.on(1, 1), active = T.on(3, 1), layer = [chips * (1 - T.on(3, 0)), active * (1 - ending)];
    [0, 1].forEach(i => s.box(24 + i * 262, 400, 86, 32, { label: `layer ${i + 1}`, size: 17, lit: layer[i], o: chips * (i === 0 || active > 0 ? 1 : 0.4) }));
    const ask = (from, share, word, fill, i, gone) => {
      const o = 1 - gone;
      const run = T.on(...from);
      s.arrow([[494, 138], [494, 150]], { p: run, o, head: false }); s.box(462, 150, 64, 22, { fill: 'grey', o: run * o }); s.text(452, 161, 'norm', { mono: true, anchor: 'end', size: 18, o: run * o });
      s.arrow([[494, 174], [494, 196]], { p: run, o }); s.box(450, 200, 88, 42, { label: 'out', mono: true, fill: 'blue', o: run * o });
      const p = T.on(from[0], from[1], 0.5, share.late);
      s.arrow([[444, 221], [392, 221]], { p, o }); s.box(270, 199, 116, 44, { label: word, mono: true, size: 21, fill, o: p * o });
      s.bar(270, 258, 116, 14, share.value * p, { fill, o: p * o }); s.text(262, 265, `${Math.round(share.value * 100)}%`, { anchor: 'end', size: 19, o: p * o });
      s.text(120 + i * 262, 416, `${word} ${Math.round(share.value * 100)}%`, { anchor: 'start', size: 18, tone: fill, o: T.on(from[0], from[1], 0.5, share.late + 0.8) });
    };
    if (T.step >= 3) ask([3, 0, 0.4, 1.4], { value: 0.3, late: 3 }, 'six', 'coral', 0, T.on(3, 1));
    if (T.step >= 4) ask([4, 0, 0.4, 0.6], { value: 1, late: 3.4 }, 'four', 'green', 1, 0);
  },
};
