import { readFileSync } from 'node:fs';
import type { Drawing, Fill, Point, Sheet } from './kit.ts';

// The drawings of "PyTorch from zero, 2: how a model decides".
// Blue is the data that goes in, violet is the model and its weights, green is the guess or a right answer,
// coral is the error or what is wrong, and amber is what is worked on now.

const sigmoid = (score: number) => 1 / (1 + Math.exp(-score));
/** A number with a real minus sign. */
const num = (value: number, digits = 0) => value.toFixed(digits).replace('-', '−');
const percent = (share: number) => `${num(100 * share)}%`;
/** How sure a network is: 84%, but 99.5% and not 100%. */
const sureness = (share: number) => `${(100 * share).toFixed(share > 0.99 ? 1 : 0)}%`;

type Tone = 'ink' | 'soft' | Fill;
/** A line through any points. */
function trace(s: Sheet, points: Point[], tone: Tone, { width = 2.25, dash = false } = {}) {
  s.raw(`<path d="M${points.map(point => point.map(value => +value.toFixed(1)).join(' ')).join('L')}" class="l-${tone}${dash ? ' dash' : ''}" style="stroke-width:${width}"/>`);
}
/** The points of a curve from one x to another. */
function along(f: (x: number) => number, from: number, to: number, x: (value: number) => number, y: (value: number) => number, steps = 40): Point[] {
  return Array.from({ length: steps + 1 }, (_, i) => { const at = from + ((to - from) * i) / steps; return [x(at), y(f(at))]; });
}
/** A white field for a small plot. */
function field(s: Sheet, x: number, y: number, w: number, h: number) { s.raw(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" style="fill:#fff"/>`); }
/** e with a raised number. Returns where it ends. */
function power(s: Sheet, x: number, y: number, up: string, size = 14) {
  s.text(x, y, 'e', { size, anchor: 'start' });
  const at = x + size * 0.56;
  s.text(at, y - size * 0.45, up, { size: 12, anchor: 'start' });
  return at + 7 * up.length;
}

const WHEN = [1, 2, 3, 4, 5, 6, 7, 8, 9];
/** Ready on days 4, 5 and 6. */
const READY = [0, 0, 0, 1, 1, 1, 0, 0, 0];

export const lineFails: Drawing = {
  alt: 'Six days on a line from left to right. Days 1, 2 and 3 are not ready and stand at 0%. Days 4, 5 and 6 are ready and stand at 100%. The best straight line through them, 0.257 times the day minus 0.4, runs out of the band between 0% and 100% at both ends. It says minus 14% for day 1 and 217% for day 10.',
  draw(s) {
    const left = s.pick(78, 62), right = s.W - s.pick(8, 6), top = 10, low = s.pick(262, 232), line = (day: number) => 0.2571 * day - 0.4;
    const x = (day: number) => left + (day * (right - left)) / 10.35, y = (share: number) => low - ((share + 0.36) * (low - top)) / 2.72;
    field(s, left, y(1), right - left, y(0) - y(1));
    s.text(left - 10, y(2), '200%', { size: 13, tone: 'soft', anchor: 'end' });
    s.text(left - 10, y(1), s.pick('yes, 100%', '100%'), { size: 13, anchor: 'end' });
    s.text(left - 10, y(0), s.pick('no, 0%', '0%'), { size: 13, anchor: 'end' });
    if (s.narrow) { s.text(left - 10, y(1) - 16, 'yes', { size: 13, anchor: 'end' }); s.text(left - 10, y(0) - 16, 'no', { size: 13, anchor: 'end' }); }
    for (const share of [0, 1]) s.line([[left, y(share)], [right, y(share)]]);
    const cut = [(0 + 0.4) / 0.2571, (1 + 0.4) / 0.2571];
    trace(s, [[x(0.55), y(line(0.55))], [x(cut[0]), y(0)]], 'coral');
    trace(s, [[x(cut[0]), y(0)], [x(cut[1]), y(1)]], 'violet');
    trace(s, [[x(cut[1]), y(1)], [x(10.3), y(line(10.3))]], 'coral');
    for (let day = 1; day <= 6; day++) s.dot(x(day), y(READY[day - 1]), 6, 'blue');
    for (const day of [1, 10]) s.dot(x(day), y(line(day)), 5, 'coral');
    s.text(x(1) + 10, y(line(1)) + s.pick(9, 10), s.pick('day 1: −14% ready', 'day 1: −14%'), { weight: 600, anchor: 'start' });
    s.text(x(10) - 16, y(line(10)) - 4, s.pick('day 10: 217% ready', 'day 10: 217%'), { weight: 600, anchor: 'end' });
    s.text(x(0) + 10, y(1.72), 'the best straight line:\n0.257 × day − 0.4', { size: 13, anchor: 'start' });
    if (s.narrow) s.text(x(6.1), y(0.8), 'what you\nwrote down', { size: 13, tone: 'soft', anchor: 'start' }); else s.text(x(5.3), y(1) - 18, 'what you wrote down', { size: 13, tone: 'soft', anchor: 'end' });
    s.text(x(0) + 10, y(s.pick(0.64, 0.8)), s.pick('a share has to\nstay in this band', 'a share has\nto be here'), { size: 13, tone: 'soft', anchor: 'start' });
    for (let day = 1; day <= 10; day++) s.text(x(day), low + 14, String(day), { size: 13, tone: 'soft' });
    s.text(left - 10, low + 14, 'day', { size: 13, tone: 'soft', anchor: 'end' });
    return low + 23;
  },
};

export const squash: Drawing = {
  alt: 'Two charts, one above the other, with the days 1 to 6 from left to right. In the upper one a straight line gives each day a score, 2 times the day minus 7: minus 1 on day 3, 0 on day 3 and a half, 1 on day 4. Arrows take the three scores down through a box called squash. In the lower chart an S-shaped curve gives the shares: 27%, 50% and 73%. It never quite reaches 0% or 100%.',
  draw(s) {
    const left = s.pick(70, 44), right = s.W - s.pick(20, 6), score = (day: number) => 2 * day - 7, x = (day: number) => left + ((day - 0.8) * (right - left)) / 5.4;
    const a = 26, b = a + 122, c = b + s.pick(66, 76), d = c + 120;
    const up = (value: number) => b - ((value + 5.6) * (b - a)) / 11.2, y = (share: number) => d - share * (d - c);
    s.text(0, 8, 'Score = 2 × day − 7', { anchor: 'start', weight: 600 });
    field(s, left, a, right - left, b - a);
    s.line([[left, up(0)], [right, up(0)]]);
    for (const value of [-4, 0, 4]) s.text(left - 9, up(value), num(value), { size: 13, tone: 'soft', anchor: 'end' });
    trace(s, [[x(0.95), up(score(0.95))], [x(6.05), up(score(6.05))]], 'violet');
    s.text(x(5.05), up(-3), s.pick('a score can be any size', 'can be any size'), { size: 13, tone: 'soft' });
    field(s, left, c, right - left, d - c);
    for (const share of [0, 1]) s.line([[left, y(share)], [right, y(share)]]);
    for (const share of [0, 0.5, 1]) s.text(left - 9, y(share), percent(share), { size: 13, tone: 'soft', anchor: 'end' });
    const three = [3, 3.5, 4];
    const box = { x: x(3.5) - s.pick(105, 52), y: b + 18, w: s.pick(210, 104), h: 30 };
    for (const day of three) {
      s.line([[x(day), up(score(day)) + 5], [x(day), box.y]], { tone: 'amber' });
      s.arrow([[x(day), box.y + box.h], [x(day), y(sigmoid(score(day))) - 8]], { tone: 'amber' });
    }
    s.box(box.x, box.y, box.w, box.h, { fill: 'amber', label: 'squash' });
    trace(s, along(day => sigmoid(score(day)), 0.95, 6.05, x, y), 'violet');
    for (const day of three) {
      s.dot(x(day), up(score(day)), 5, 'violet');
      const under = day === 3; // the other two would stand on the zero line
      s.text(x(day) + (under ? s.pick(10, 8) : -8), up(score(day)) + (under ? 9 : -9), num(score(day)), { weight: 600, size: s.pick(14, 13), anchor: under ? 'start' : 'end' });
      s.dot(x(day), y(sigmoid(score(day))), 5.5, 'green');
      s.text(x(day) + s.pick(12, 9), y(sigmoid(score(day))) + 8, percent(sigmoid(score(day))), { weight: 600, size: s.pick(14, 13), anchor: 'start' });
    }
    s.text(0, c - s.pick(18, 40), s.pick('Share: how sure it is of “ready”', 'Share:\nhow sure'), { anchor: 'start', weight: 600 });
    s.text(x(1.75), y(0.36), s.pick('never quite 0%', 'never\nquite 0%'), { size: 13, tone: 'soft' });
    s.text(x(5.35), y(s.pick(0.72, 0.5)), s.pick('never quite 100%', 'never quite\n100%'), { size: 13, tone: 'soft' });
    for (const day of [1, 2, ...three, 5, 6]) s.text(x(day), d + 17, String(day), { size: 13, weight: three.includes(day) ? 600 : 400, tone: three.includes(day) ? 'ink' : 'soft' });
    s.text(left - 9, d + 17, 'day', { size: 13, tone: 'soft', anchor: 'end' });
    return d + 26;
  },
};

export const flat: Drawing = {
  alt: 'Three small charts of the same nine days, of which days 4, 5 and 6 are ready. First, a curve that only goes up: it gets days 7, 8 and 9 wrong. Second, a curve that only goes down: it gets days 1, 2 and 3 wrong. Third, what training chooses: a flat line at 33% for every day. That is under a half, so it always says no, and days 4, 5 and 6 are wrong. All three get 6 of 9 right.',
  draw(s) {
    const tries: [name: string, says: string, f: (day: number) => number][] = [
      ['It can only go up …', 'days 7, 8, 9 wrong', day => sigmoid(2 * day - 7)],
      ['… or only go down', 'days 1, 2, 3 wrong', day => sigmoid(13 - 2 * day)],
      ['Training picks this', '“no” on every day', () => 1 / 3],
    ];
    const left = s.pick(58, 58), gap = 18, w = s.pick((s.W - left - 2 * gap) / 3, s.W - left), high = s.pick(118, 96), pitch = high + 74;
    tries.forEach(([name, says, f], i) => {
      const x0 = left + s.pick(i * (w + gap), 0), top = 42 + s.pick(0, i * pitch), low = top + high, x = (day: number) => x0 + 13 + ((day - 1) * (w - 26)) / 8, y = (share: number) => low - 14 - share * (high - 28);
      s.text(x0, top - 32, name, { anchor: 'start', weight: 600 });
      s.text(x0, top - 14, says, { size: 13, tone: 'soft', anchor: 'start' });
      field(s, x0, top, w, high);
      if (i === 0 || s.narrow) for (const [share, word] of [[1, 'ready'], [0, 'not']] as const) s.text(x0 - 10, y(share), word, { size: 13, anchor: 'end' });
      if (i === 0 || s.narrow) s.text(x0 - 10, y(0.5), '50%', { size: 13, tone: 'soft', anchor: 'end' });
      s.line([[x0, y(0.5)], [x0 + w, y(0.5)]], { dash: true });
      trace(s, i === 2 ? [[x0 + 3, y(1 / 3)], [x0 + w - 3, y(1 / 3)]] : along(f, 0.6, 9.4, x, y, 60), i === 2 ? 'amber' : 'violet', { width: i === 2 ? 3 : 2.25 });
      if (i === 2) s.text(x(5), y(1 / 3) + 12, '33%', { weight: 600 });
      WHEN.forEach((day, k) => {
        s.mark(x(day), y(READY[k]), (f(day) > 0.5 ? 1 : 0) === READY[k]);
        s.text(x(day), low + 12, String(day), { size: 13, tone: 'soft' });
      });
      if (i === 0 || s.narrow) s.text(x0 - 10, low + 12, 'day', { size: 13, tone: 'soft', anchor: 'end' });
    });
    return s.pick(42 + high + 21, 42 + 2 * pitch + high + 21);
  },
};

/** Neuron A turns on at day 3.5, neuron B at day 6.5. */
const A = (day: number) => sigmoid(2 * day - 7), B = (day: number) => sigmoid(2 * day - 13);

export const switches: Drawing = {
  alt: 'Day 5 goes through two neurons. Neuron A works out 2 times 5 minus 7, which is 3, and squashes it to 0.95: it is soft. Neuron B works out 2 times 5 minus 13, which is minus 3, and squashes it to 0.05: it is not brown yet. The last sum is A minus B, 0.95 minus 0.05, which is 0.90. That is over a half, so it is ready. Below, bars for all nine days. A is high from day 4 on, B from day 7 on, and A minus B is over a half only on days 4, 5 and 6.',
  draw(s) {
    const beats = { a: 0.9, b: 3, last: 5.1, days: 6.6 }, wide = !s.narrow;
    const lanes: [name: string, asks: string, sum: string, f: (day: number) => number, out: string, letter: string, time: number][] = [
      ['Neuron A', 'is it soft?', '2 × 5 − 7 = 3', A, '0.95', 'A', beats.a],
      ['Neuron B', 'is it brown?', '2 × 5 − 13 = −3', B, '0.05', 'B', beats.b],
    ];
    const boxX = s.pick(104, 22), boxW = s.pick(338, 278), boxH = 104, tops = s.pick([0, 120], [46, 162]), sumX = boxX + s.pick(12, 9), sumW = s.pick(124, 110), plotX = boxX + s.pick(166, 135), plotW = s.pick(100, 74), outW = s.pick(46, 42), outX = boxX + boxW - s.pick(12, 9) - outW, down = 49;
    const day = s.box(0, s.pick(94, 0), s.pick(62, 74), s.pick(36, 30), { fill: 'blue', label: 'day 5' });
    lanes.forEach(([name, asks, sum, f, out, letter, time], i) => {
      const top = tops[i], mid = top + down;
      s.box(boxX, top, boxW, boxH, { fill: 'none', radius: 4 });
      s.text(sumX, top + 15, name, { anchor: 'start', weight: 600, size: 13.5 });
      s.text(outX + outW, top + 15, asks, { anchor: 'end', size: 13, tone: 'soft' });
      const from: Point = wide ? [day.right[0] + 5, day.right[1]] : [8, 35], turn: Point[] = wide ? [[83, day.right[1]], [83, mid]] : [[8, mid]];
      s.arrow([from, ...turn, [boxX - 5, mid]], { tone: 'ink' });
      s.move([from, ...turn, [boxX - 9, mid]], { at: time - 0.8, seconds: 0.8 });
      s.at(time, () => s.box(sumX, mid - 16, sumW, 32, { fill: 'violet', label: sum, size: s.pick(14, 13) }), { faint: true });
      s.arrow([[sumX + sumW + 4, mid], [plotX - 4, mid]], { tone: 'ink' });
      // the squash, with day 5 on it
      const h = 46, x = (value: number) => plotX + ((value - 0.5) * plotW) / 9, y = (share: number) => mid + h / 2 - 5 - share * (h - 10);
      field(s, plotX, mid - h / 2, plotW, h);
      trace(s, along(f, 0.6, 9.4, x, y), 'violet');
      s.move(along(f, 1, 5, x, y, 16), { at: time + 0.6, seconds: 0.7, draw: () => s.dot(0, 0, 5, 'amber') });
      s.at(time + 1.3, () => { s.line([[x(5), y(0)], [x(5), y(f(5))]], { tone: 'amber' }); s.dot(x(5), y(f(5)), 5, 'amber'); });
      s.arrow([[plotX + plotW + 4, mid], [outX - 4, mid]], { tone: 'ink' });
      s.at(time + 1.4, () => s.box(outX, mid - 16, outW, 32, { fill: 'violet', label: out, size: s.pick(14, 13) }), { faint: true });
      for (const [at, word] of [[sumX + sumW / 2, '1. weighted sum'], [plotX + plotW / 2, '2. squash'], [outX + outW / 2, letter]] as const) s.text(at, mid + 40, word, { size: 13, tone: 'soft' });
    });
    const mids = tops.map(top => top + down), end = boxX + boxW;
    // the last sum
    const x = s.pick(498, 40), y = s.pick(day.right[1], 318);
    if (wide) {
      mids.forEach((mid, i) => {
        s.arrow([[end + 5, mid], [x, mid], [x, y + (i ? 17 : -17)]], { tone: 'ink' });
        s.move([[end + 8, mid], [x, mid], [x, y + (i ? 20 : -20)]], { at: beats.last - 0.7, seconds: 0.7 });
        s.text(x + 13, mid + (i ? 2 : -2), i ? '× −1' : '× 1', { size: 13, anchor: 'start' });
      });
      s.sign(x, y, '+');
      s.arrow([[x + 16, y], [x + 38, y]], { tone: 'ink' });
      s.at(beats.last, () => { s.box(x + 44, y - 25, 130, 50, { fill: 'green', label: '0.90', sub: 'over a half: ready', size: 15 }); }, { faint: true });
      s.text(x + 44 + 65, y - 41, 'A − B', { size: 13, tone: 'soft' });
    } else {
      const lane = end + 8, turn = tops[1] + boxH + 9; // from both boxes down the right side and into the last sum
      s.line([[end + 3, mids[0]], [lane, mids[0]], [lane, mids[1]]], { tone: 'ink' });
      s.arrow([[end + 3, mids[1]], [lane, mids[1]], [lane, turn], [84, turn], [84, y - 28]], { tone: 'ink' });
      s.move([[lane, mids[1]], [lane, turn], [84, turn], [84, y - 32]], { at: beats.last - 0.8, seconds: 0.8 });
      s.at(beats.last, () => s.box(22, y - 25, 124, 50, { fill: 'violet', label: 'A − B', sub: '0.95 − 0.05' }), { faint: true });
      s.arrow([[151, y], [174, y]], { tone: 'ink' });
      s.at(beats.last + 0.5, () => s.box(180, y - 25, 132, 50, { fill: 'green', label: '0.90', sub: 'over a half: ready', size: 15 }), { faint: true });
    }
    // all nine days
    const below = s.pick(254, 372), x0 = s.pick(104, 66), step = s.pick(44, 26.5), barW = s.pick(30, 18), top = below + 22, h = 34, pitch = 44;
    const rows: [name: string, f: (value: number) => number, fill: Fill, seen: number, says: string][] = [
      ['A: soft', A, 'violet', beats.a + 1.6, 'turns on at day 3.5'],
      ['B: brown', B, 'violet', beats.b + 1.6, 'turns on at day 6.5'],
      ['A − B', value => A(value) - B(value), 'green', beats.last + 0.2, 'over a half on days 4, 5, 6'],
    ];
    s.text(0, below, 'The same for all nine days', { anchor: 'start', weight: 600 });
    s.box(x0 + 4 * step - (step - barW) / 2, top - 6, step, 3 * pitch + 16, { fill: 'white', radius: 3 });
    rows.forEach(([name, f, fill, seen, says], row) => {
      const low = top + row * pitch + h;
      s.text(x0 - s.pick(18, 10), low - h / 2, name, { anchor: 'end', size: 13 });
      if (wide) s.text(x0 + 9 * step, low - h / 2, says, { size: 13, tone: 'soft', anchor: 'start' });
      WHEN.forEach((value, i) => {
        const left = x0 + i * step, high = Math.max(1, f(value) * h), yes = row < 2 || f(value) > 0.5;
        s.raw(`<path d="M${left.toFixed(1)} ${low}h${barW}" class="l-rule"/>`);
        s.at(value === 5 ? seen : beats.days + i * 0.18, () => s.box(left, low - high, barW, high, { fill: yes ? fill : 'white', radius: 0 }));
      });
      if (row === 2) s.raw(`<path d="M${x0 - 6} ${low - h / 2}H${x0 + 8 * step + barW + 6}" class="l-ink dash" style="stroke-width:1"/>`);
    });
    WHEN.forEach((value, i) => s.text(x0 + i * step + barW / 2, top + 3 * pitch, String(value), { size: 13, weight: value === 5 ? 600 : 400, tone: value === 5 ? 'ink' : 'soft' }));
    s.text(x0 - s.pick(18, 10), top + 3 * pitch, 'day', { size: 13, tone: 'soft', anchor: 'end' });
    return top + 3 * pitch + 12;
  },
};

/** The first four birds of the table, standardised and rounded, and what they are. The weights are those of the block `matrix`. */
const BIRDS: [facts: number[], score: number, sex: string][] = [[[-1.1, -0.1, -1.1, -0.7], -3, 'female'], [[-1.5, -0.1, -1.1, -1.2], -5.4, 'female'], [[1.9, -0.7, 2.1, 1.8], 5, 'male'], [[-1, 1.5, -0.7, -0.3], 3.1, 'male']];
const WEIGHTS = [1, 3, -1, 4], BIAS = 0.1;

export const matrix: Drawing = {
  alt: 'A table of 333 birds with four numbers each, times a column of four weights, 1, 3, minus 1 and 4, plus a bias of 0.1, gives a column of 333 scores. The first bird is worked out below. Its numbers minus 1.1, minus 0.1, minus 1.1 and minus 0.7 are multiplied by the four weights, which gives minus 1.1, minus 0.3, 1.1 and minus 2.8. Together with the bias that is minus 3.0. It is under 0, so the model says female, which is right. The same weights give the next birds minus 5.4, female, then 5.0 and 3.1, both male. The shapes are 333 by 4 and 4 by 1. The inner numbers match, and the outer ones, 333 by 1, remain.',
  draw(s) {
    const wide = !s.narrow, cw = s.pick(48, 33), ch = s.pick(30, 28), size = s.pick(14, 13), tx = s.pick(62, 16), top = s.pick(44, 96), lane = s.pick(269, 158), wx = s.pick(314, 183), ww = s.pick(48, 30), bx = s.pick(394, 230), bw = s.pick(44, 30), sx = s.pick(484, 277), sw = s.pick(56, 35), mid = top + 2 * ch;
    const heads = ['bill\nlength', 'bill\ndepth', 'flipper\nlength', 'body\nmass'];
    // the three tables
    heads.forEach((head, i) => {
      if (wide) s.text(tx + (i + 0.5) * cw, 10, head, { size: 13, tone: 'soft' });
      else s.text(tx + (i + 0.5) * cw, 44, head.replace('\n', ' '), { size: 13, tone: 'soft', turn: true });
    });
    const done = [5.7, 6.6, 7.4, 8.2];
    BIRDS.forEach(([facts, score, sex], row) => {
      const y = top + row * ch;
      s.text(tx - s.pick(10, 7), y + ch / 2, s.pick(`bird ${row + 1}`, String(row + 1)), { size: 13, anchor: 'end' });
      facts.forEach((fact, i) => s.box(tx + i * cw, y, cw, ch, { fill: 'blue', label: num(fact, 1), size, weight: 400, radius: 0 }));
      s.at(done[row], () => {
        s.box(sx, y, sw, ch, { fill: 'green', label: num(score, 1), size, radius: 0 });
        if (wide) { s.text(574, y + ch / 2, sex, { anchor: 'start' }); s.mark(638, y + ch / 2, true); }
      }, { faint: true });
      s.lit({ x: tx, y, w: 4 * cw, h: ch }, row ? done[row] - 0.6 : 0.2, row ? done[row] + 0.15 : 1.2);
      if (row) s.lit({ x: wx, y: top, w: ww, h: 4 * ch }, done[row] - 0.6, done[row] + 0.15);
    });
    const last = top + 4 * ch, foot = top + 3.5 * ch;
    for (let i = 0; i < 4; i++) s.box(tx + i * cw, last, cw, ch, { fill: 'blue', faint: true, label: '…', size, weight: 400, radius: 0 });
    s.text(tx - s.pick(10, 5), last + ch / 2, s.pick('to 333', '…'), { size: 13, tone: 'soft', anchor: 'end' });
    s.at(8.5, () => s.box(sx, last, sw, ch, { fill: 'green', faint: true, label: '…', size, radius: 0 }), { faint: true });
    WEIGHTS.forEach((weight, i) => s.box(wx, top + i * ch, ww, ch, { fill: 'violet', label: num(weight), size, radius: 0 }));
    s.box(bx, mid - ch / 2, bw, ch, { fill: 'violet', label: num(BIAS, 1), size, radius: 0 });
    s.text(wx + ww / 2, top - s.pick(34, 14), s.pick('four\nweights', 'weights'), { size: 13, tone: 'soft' });
    s.text(bx + bw / 2, mid - ch / 2 - 13, 'bias', { size: 13, tone: 'soft' });
    s.text(sx + sw / 2, top - s.pick(34, 14), s.pick('333\nscores', 'score'), { size: 13, tone: 'soft' });
    if (wide) s.text(574, top - 34, 'over 0: male\nunder 0: female', { size: 13, tone: 'soft', anchor: 'start' });
    s.text(s.pick(291, 172), mid, '@', { size: s.pick(16, 14), weight: 600 });
    s.text((wx + ww + bx) / 2, mid, '+', { size: 16 });
    s.text((bx + bw + sx) / 2, mid, '=', { size: 16 });
    // their shapes
    const under = top + 5 * ch + 22, chip = 24;
    const shape = (middle: number, rows: [string, Fill], cols: [string, Fill]) => {
      const widths = [rows[0], cols[0]].map(text => (text.length > 1 ? s.pick(38, 34) : 22)), gap = s.pick(18, 14), left = middle - (widths[0] + widths[1] + gap) / 2;
      s.box(left, under - chip / 2, widths[0], chip, { fill: rows[1], label: rows[0], size });
      s.text(left + widths[0] + gap / 2, under, '×', { size: 14 });
      s.box(left + widths[0] + gap, under - chip / 2, widths[1], chip, { fill: cols[1], label: cols[0], size });
      return [left + widths[0] / 2, left + widths[0] + gap + widths[1] / 2];
    };
    const one = shape(tx + 2 * cw, ['333', 'white'], ['4', 'amber']), two = shape(wx + ww / 2, ['4', 'amber'], ['1', 'white']);
    s.text(s.pick((bx + bw + sx) / 2, 234.5), under, '=', { size: s.pick(16, 15) });
    shape(s.pick(sx + sw / 2, 276.5), ['333', 'white'], ['1', 'white']);
    s.bracket(one[1], two[0], under + chip / 2 + 11, undefined, { below: true });
    s.text(s.pick(lane - 12, lane - 10), under + chip / 2 + 24, s.pick('these two must match', 'must match'), { size: 13, anchor: 'end' });
    s.text(s.pick(lane + 12, lane + 10), under + chip / 2 + 24, s.pick('the outer two remain: 333 × 1', '333 × 1 remains'), { size: 13, anchor: 'start' });
    // the first bird, worked out
    const bench = under + s.pick(76, 76), cell = s.pick(60, 44), pitch = s.pick(84, 58), x0 = s.pick(104, 20), rowY = [bench + 18, bench + 18 + ch + 6, bench + 18 + 2 * ch + 22];
    s.text(0, bench, 'Bird 1, worked out', { anchor: 'start', weight: 600 });
    const down = (from: Point[], to: number, at: number, seconds: number, draw: () => void) => s.move([...from, [lane, to]], { at, seconds, draw });
    const bit = s.pick(6, 4); // the row and the column travel as four small squares
    down([[tx + 4 * cw + s.pick(0, 8), top + ch / 2], [lane, top + ch / 2]], rowY[0] - 8, 0.3, 0.8, () => s.cells(-2 * bit, -bit / 2, 4, 1, bit, 'blue'));
    s.at(1.1, () => BIRDS[0][0].forEach((fact, i) => s.box(x0 + i * pitch, rowY[0], cell, ch, { fill: 'blue', label: num(fact, 1), size })), { faint: true });
    s.lit({ x: wx, y: top, w: ww, h: 4 * ch }, 1.2, 2);
    down([[wx - 5, foot], [lane, foot]], rowY[s.pick(1, 0)] - 16, 1.3, 0.7, () => s.cells(-bit / 2, -2 * bit, 1, 4, bit, 'violet'));
    s.at(2, () => WEIGHTS.forEach((weight, i) => s.box(x0 + i * pitch, rowY[1], cell, ch, { fill: 'violet', label: `× ${num(weight)}`, size })), { faint: true });
    if (wide) { s.text(0, rowY[0] + ch / 2, 'its numbers', { size: 13, anchor: 'start' }); s.text(0, rowY[1] + ch / 2, 'the weights', { size: 13, anchor: 'start' }); s.text(0, rowY[2] + ch / 2, 'added up', { size: 13, anchor: 'start' }); }
    BIRDS[0][0].forEach((fact, i) => {
      const at = 2.4 + i * 0.5, x = x0 + i * pitch;
      s.lit({ x: x - 3, y: rowY[0] - 3, w: cell + 6, h: 2 * ch + 12 }, at, at + 0.5);
      s.at(at + 0.2, () => s.box(x, rowY[2], cell, ch, { fill: 'white', label: num(fact * WEIGHTS[i], 1), size }), { faint: true });
      s.text(x + cell + (pitch - cell) / 2, rowY[2] + ch / 2, '+', { size: 15 });
    });
    const biasX = x0 + 4 * pitch;
    s.at(4.4, () => s.box(biasX, rowY[2], cell, ch, { fill: 'violet', label: num(BIAS, 1), size }), { faint: true });
    s.text(biasX + cell / 2, rowY[2] - 13, 'bias', { size: 13, tone: 'soft' });
    const out = wide ? { x: 544, y: rowY[2] - 10, w: 128, h: ch + 20 } : { x: 20, y: rowY[2] + ch + 14, w: 102, h: ch + 4 };
    if (wide) s.text((biasX + cell + out.x) / 2, rowY[2] + ch / 2, '=', { size: 16 }); else s.text(8, out.y + out.h / 2, '=', { size: 16 });
    s.at(4.9, () => s.box(out.x, out.y, out.w, out.h, { fill: 'green', label: '−3.0', sub: wide ? 'under 0: female' : undefined, size: 15 }), { faint: true });
    if (wide) s.move([[560, out.y - 8], [560, top + ch / 2], [sx + sw + 8, top + ch / 2]], { at: 5, seconds: 0.7 });
    else s.at(4.9, () => s.text(out.x + out.w + 12, out.y + out.h / 2, 'under 0, so: female', { size: 13, anchor: 'start' }), { faint: true });
    return wide ? rowY[2] + ch + 12 : out.y + out.h + 2;
  },
};

export const collapse: Drawing = {
  alt: 'Three machines get the numbers 0, 1 and 2. The first has two layers: times 2 plus 1 gives 1, 3, 5, and then times 3 plus 4 gives 7, 13, 19. The second has one layer, times 6 plus 7, and gives the same 7, 13, 19. Both answers lie on a straight line. The third is the first with a squash between its two layers: 1, 3, 5 become 0.73, 0.95, 0.99, and then 6.2, 6.9 and 7.0. These three lie on a curve.',
  draw(s) {
    type Step = { in?: string; does?: string; squash?: boolean; out: string[] };
    const machines: { name: string; steps: Step[]; ends: number[]; says: string }[] = [
      { name: 'Two layers', steps: [{ does: '× 2, + 1', out: ['1', '3', '5'] }, { does: '× 3, + 4', out: ['7', '13', '19'] }], ends: [7, 13, 19], says: 'a line' },
      { name: 'One layer', steps: [{ does: '× 6, + 7', out: ['7', '13', '19'] }], ends: [7, 13, 19], says: 'the same line' },
      { name: 'With a bend', steps: [{ does: '× 2, + 1', out: ['1', '3', '5'] }, { squash: true, out: ['0.73', '0.95', '0.99'] }, { does: '× 3, + 4', out: ['6.2', '6.9', '7.0'] }], ends: [1, 3, 5].map(value => 3 * sigmoid(value) + 4), says: 'a curve' },
    ];
    /** The three answers, each in its own height. */
    const plot = (x0: number, y0: number, w: number, h: number, ends: number[], bend: boolean) => {
      field(s, x0, y0, w, h);
      const low = ends[0], span = ends[2] - ends[0], x = (value: number) => x0 + 12 + (value * (w - 24)) / 2, y = (value: number) => y0 + h - 10 - ((value - low) * (h - 20)) / span;
      trace(s, bend ? along(value => 3 * sigmoid(2 * value + 1) + 4, 0, 2, x, y) : [[x(0), y(ends[0])], [x(2), y(ends[2])]], bend ? 'amber' : 'violet');
      ends.forEach((value, i) => s.dot(x(i), y(value), 4.5, 'green'));
    };
    if (s.narrow) {
      const w = 100, gap = 6, cell = w / 3, box = 28, step = 15, high = 24;
      machines.forEach(({ name, steps, ends, says }, m) => {
        const x = m * (w + gap), middle = x + w / 2;
        let y = 24;
        const three = (values: string[], fill: Fill) => { values.forEach((value, i) => s.box(x + i * cell, y, cell, high, { fill, label: value, size: value.length > 3 ? 12 : 13, weight: value.length > 3 ? 400 : 500, radius: 0 })); y += high; };
        const next = (to: number) => { s.arrow([[middle, y + 3], [middle, to - 3]], { tone: 'ink' }); y = to; };
        s.text(middle, 8, name, { weight: 600, size: 13.5 });
        three(['0', '1', '2'], 'blue');
        const end = 24 + high + 3 * (2 * step + box + high);
        steps.forEach(({ does, squash: bend, out }, i) => {
          const last = i === steps.length - 1;
          const tall = steps.length === 1 ? 2 * box : box, top = steps.length === 1 ? 24 + high + (end - high - 24 - high - tall) / 2 : last && !m ? end - high - step - box : y + step;
          next(top);
          s.box(x, y, w, tall, { fill: bend ? 'amber' : 'violet', label: bend ? 'squash' : does, size: 13 }); y += tall;
          next(last ? end - high : y + step);
          three(out, last ? 'green' : 'white');
        });
        plot(x, y + 14, w, 62, ends, m === 2);
        s.text(middle, y + 14 + 62 + 15, says, { size: 13 });
      });
      return 24 + high + 3 * (2 * step + box + high) + 14 + 62 + 24;
    }
    const cell = 26, ax = 0, aw = 32, b1 = 60, bw = 80, o1 = 168, ow = 44, sq = 240, sw = 64, o2 = 332, b2 = 404, o3 = 512, px = 584, pw = 88, pitch = 3 * cell + 44;
    machines.forEach(({ name, steps, ends, says }, m) => {
      const top = 26 + m * pitch, mid = top + 1.5 * cell, box = (x: number, w: number, label: string, fill: Fill) => s.box(x, mid - 21, w, 42, { fill, label });
      const three = (x: number, w: number, values: string[], fill: Fill) => values.forEach((value, i) => s.box(x, top + i * cell, w, cell, { fill, label: value, radius: 0 }));
      const to = (from: number, end: number) => s.arrow([[from + 5, mid], [end - 5, mid]], { tone: 'ink' });
      s.text(0, top - 17, name, { anchor: 'start', weight: 600 });
      three(ax, aw, ['0', '1', '2'], 'blue');
      to(ax + aw, b1);
      if (steps.length === 1) box(b1, b2 + bw - b1, steps[0].does!, 'violet');
      else {
        box(b1, bw, steps[0].does!, 'violet'); to(b1 + bw, o1); three(o1, ow, steps[0].out, 'white');
        if (steps.length === 3) { to(o1 + ow, sq); box(sq, sw, 'squash', 'amber'); to(sq + sw, o2); three(o2, ow, steps[1].out, 'white'); to(o2 + ow, b2); } else to(o1 + ow, b2);
        box(b2, bw, steps.at(-1)!.does!, 'violet');
      }
      to(b2 + bw, o3);
      three(o3, ow, steps.at(-1)!.out, 'green');
      plot(px, top, pw, 3 * cell, ends, m === 2);
      s.text(px + pw / 2, top - 13, says, { size: 13 });
    });
    return 26 + 2 * pitch + 3 * cell + 2;
  },
};

export const softmax: Drawing = {
  alt: 'Three penguin kinds and their scores: Adelie 3, Chinstrap 1, Gentoo 0. In the second step each score becomes a power of e: 20.1, 2.7 and 1. Together they are 23.8. In the third step each is divided by 23.8, which gives the shares 84.4%, 11.4% and 4.2%. Together they are 100%. The bars show that a gap of 2 points in the scores becomes a large gap in the shares.',
  draw(s) {
    const kinds: [name: string, score: number, power: string][] = [['Adelie', 3, '20.1'], ['Chinstrap', 1, '2.7'], ['Gentoo', 0, '1.0']], all = kinds.reduce((sum, [, score]) => sum + Math.exp(score), 0);
    const pitch = s.pick(40, 30), h = s.pick(24, 20), bar = (x: number, y: number, w: number, fill: Fill) => { if (w > 0.5) s.box(x, y - h / 2, w, h, { fill, radius: 0 }); else s.line([[x, y - h / 2], [x, y + h / 2]]); };
    const heads = [['1. The score', 'any number'], ['2. e to that power', 'never below 0'], ['3. The share', 'of all three together']];
    const place = heads.map((_, i) => (s.narrow ? { x: 84, y: [22, 164, 320][i], w: [118, 160, 166][i] } : { x: [84, 226, 474][i], y: 0, w: [64, 146, 150][i] }));
    heads.forEach(([head, sub], step) => {
      const { x, y, w } = place[step], top = s.narrow ? y : 60;
      if (s.narrow) { s.text(0, y - 14, head, { anchor: 'start', weight: 600 }); s.text(312, y - 14, sub, { anchor: 'end', size: 13, tone: 'soft' }); }
      else { s.text(x, 8, head, { anchor: 'start', weight: 600 }); s.text(x, 26, sub, { anchor: 'start', size: 13, tone: 'soft' }); }
      kinds.forEach(([name, score, power2], row) => {
        const mid = top + row * pitch + h / 2, share = Math.exp(score) / all;
        if (step === 0 || s.narrow) s.text(x - 12, mid, name, { anchor: 'end', size: s.pick(14, 13), weight: row ? 400 : 600 });
        if (step === 0) { bar(x, mid, (w * score) / 3, 'violet'); s.text(x + (w * score) / 3 + 8, mid, String(score), { weight: 600, anchor: 'start' }); }
        if (step === 1) {
          const start = power(s, x, mid, String(score)) + 8, width = ((w - (start - x) - 34) * Math.exp(score)) / Math.exp(3);
          bar(start, mid, width, 'amber');
          s.text(start + width + 8, mid, power2, { weight: 600, anchor: 'start' });
        }
        if (step === 2) { s.box(x, mid - h / 2, w, h, { fill: 'white', radius: 0 }); s.box(x, mid - h / 2, w * share, h, { fill: 'green', radius: 0 }); s.text(x + w + 8, mid, `${num(100 * share, 1)}%`, { weight: 600, anchor: 'start' }); }
      });
      const low = top + 3 * pitch + s.pick(2, 4);
      if (step) s.text(x, low, step === 1 ? 'together 23.8' : 'together 100%', { size: 13, anchor: 'start' });
      if (s.narrow && step < 2) s.arrow([[104, low + (step ? 13 : -6)], [104, low + (step ? 31 : 12)]], { tone: 'ink' });
      if (s.narrow && step === 1) s.text(116, low + 21, 'each one ÷ 23.8', { size: 13, tone: 'soft', anchor: 'start' });
      if (!s.narrow && step < 2) kinds.forEach((_, row) => {
        const mid = top + row * pitch + h / 2, [from, to] = [[176, 214], [394, 462]][step];
        s.arrow([[from, mid], [to, mid]], { tone: 'ink' });
        if (step) s.text((from + to) / 2, mid - 11, '÷ 23.8', { size: 13, tone: 'soft' });
      });
    });
    return s.narrow ? 320 + 3 * pitch + 12 : 60 + 3 * pitch + 10;
  },
};

/** A shuffle that always comes out the same. */
function shuffled<T>(items: T[], seed: number) {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    const k = Math.floor((seed / 2147483648) * (i + 1));
    [out[i], out[k]] = [out[k], out[i]];
  }
  return out;
}

/** The 267 training birds: 134 females and 133 males. */
const DECK = Array.from({ length: 267 }, (_, i) => i < 134);

export const deal: Drawing = {
  alt: 'A deck of 267 cards, one for each training bird. In the deck the females come first and then the males. The deck is shuffled and dealt into nine hands. Eight hands have 32 cards and the last has 11, and females and males are mixed in each. After every hand the model is nudged once, so there are nine nudges in one epoch.',
  draw(s) {
    const cw = 6, ch = 12, pitch = 7, wide = !s.narrow, first = 2.1, each = 0.55, end = first + 9 * each + 0.2;
    /** Rows of cards. Each row is one dashed line, with the females drawn over it, which keeps the page light. */
    const cards = (x: number, ys: number[], decks: boolean[][]) => {
      let all = '', some = '';
      decks.forEach((row, r) => {
        all += `M${x} ${ys[r]}h${row.length * pitch - 1}`;
        let at = -1;
        row.forEach((card, i) => {
          if (!card || row[i - 1]) return;
          let long = 1; while (row[i + long]) long++;
          some += at < 0 ? `M${x + i * pitch} ${ys[r]}h${long * pitch - 1}` : `m${i * pitch - at} 0h${long * pitch - 1}`;
          at = (i + long) * pitch - 1;
        });
      });
      const look = `stroke-width:${ch};stroke-linecap:butt;stroke-dasharray:${cw} 1`;
      s.raw(`<path d="${all}" style="stroke:var(--blue-fill);${look}"/>`);
      if (some) s.raw(`<path d="${some}" style="stroke:var(--blue);${look}"/>`);
    };
    const rows = (deck: boolean[]) => Array.from({ length: 9 }, (_, i) => deck.slice(i * 32, (i + 1) * 32));
    const deckX = s.pick(0, 26), deckY = 28, step = 14, stack = (deck: boolean[]) => cards(deckX, rows(deck).map((_, i) => deckY + 6 + i * step), rows(deck));
    const mixed = shuffled(DECK, 7);
    s.text(0, 8, 'The deck: 267 training birds', { anchor: 'start', weight: 600 });
    s.only(0, 0.9, () => stack(DECK));
    s.only(0.9, 1.25, () => stack(shuffled(DECK, 3)));
    s.only(1.25, 1.6, () => stack(shuffled(DECK, 5)));
    rows(mixed).forEach((row, i) => s.only(1.6, first + i * each, () => cards(deckX, [deckY + 6 + i * step], [row])));
    s.at(end + 0.2, () => stack(DECK));
    const deckEnd = deckY + 9 * step;
    const left = s.pick(344, 26), top = s.pick(28, deckEnd + 94), gap = 24, chip = s.pick(74, 58);
    const kinds: [boolean, string][] = [[true, 'female'], [false, 'male']];
    kinds.forEach(([kind, name], i) => { const x = deckX + i * 76; cards(x, [deckEnd + 16], [[kind]]); s.text(x + 13, deckEnd + 16, name, { size: 13, anchor: 'start' }); });
    if (wide) {
      s.arrow([[236, deckY + 55], [280, deckY + 55]], { tone: 'ink', label: 'shuffle', labelAt: [258, deckY + 42] });
      s.text(258, deckY + 69, 'and deal', { size: 13 });
      s.text(left, 8, '9 hands of up to 32', { anchor: 'start', weight: 600 });
      s.text(s.W, 8, '9 nudges', { anchor: 'end', weight: 600 });
      s.text(0, deckEnd + 48, '267 = 8 × 32 + 11', { size: 13, anchor: 'start' });
      s.text(0, deckEnd + 68, 'Once through the deck is one epoch.\nThen shuffle and deal again.', { size: 13, anchor: 'start', tone: 'soft' });
    } else {
      s.arrow([[40, deckEnd + 30], [40, top - 32]], { tone: 'ink' });
      s.text(54, (deckEnd + top) / 2 - 1, 'shuffle and deal', { size: 13, anchor: 'start' });
      s.text(0, top - 18, '9 hands of up to 32', { anchor: 'start', weight: 600 });
      s.text(312, top - 18, '9 nudges', { anchor: 'end', weight: 600 });
    }
    rows(mixed).forEach((row, i) => {
      const y = top + i * gap, at = first + i * each;
      s.text(left - 8, y + 6, s.pick(i === 8 ? 'the last 11' : `hand ${i + 1}`, String(i + 1)), { size: 13, anchor: 'end' });
      s.wipe(at, 0.35, { x: left, y: y - 1, w: 32 * pitch, h: ch + 2 }, () => cards(left, [y + 6], [row]));
      s.at(at + 0.4, () => s.box(s.W - chip, y - 3, chip, 19, { fill: 'violet', label: `nudge ${i + 1}`, size: s.pick(13, 12.5), weight: 400 }), { faint: true });
    });
    const low = top + 9 * gap;
    if (s.narrow) s.text(0, low + 8, 'Eight hands of 32 and one of 11 make 267.\nOnce through the deck is one epoch.', { size: 13, anchor: 'start', tone: 'soft' });
    return s.pick(low + 4, low + 34);
  },
};

/** Real digits from the 10,000 test pictures of MNIST, as very small PNGs in the colour of ink, with what the network in public/data/pytorch/digits-plain.bin says. */
type Said = { png: string; says: number; sure: number };
const DIGITS = JSON.parse(readFileSync(new URL('./torch2-digits.json', import.meta.url), 'utf8')) as { seven: string; rows: string[]; list: string; close: string; wall: string; mistakes: (Said & { truth: number })[]; moved: (Said & { right: number })[] };
/** A small picture whose squares stay sharp. */
function pixels(s: Sheet, png: string, x: number, y: number, w: number, h: number, { smooth = false, frame = true } = {}) {
  s.raw(`<image x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" preserveAspectRatio="none"${smooth ? '' : ' style="image-rendering:pixelated"'} href="data:image/png;base64,${png}"/>`);
  if (frame) s.raw(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" class="f-none"/>`);
}

/** The upper right part of the first 2 on the wall: its grey values, 0 for paper and 255 for full ink. */
const CLOSE = [[253, 253, 253, 253, 253, 253, 218, 30], [253, 253, 213, 142, 176, 253, 253, 122], [210, 32, 12, 0, 6, 206, 253, 140], [25, 0, 0, 0, 122, 248, 253, 65], [0, 0, 0, 0, 209, 253, 253, 65], [0, 0, 0, 117, 247, 253, 198, 10], [0, 0, 76, 247, 253, 231, 63, 0], [0, 0, 128, 253, 253, 144, 0, 0]];

export const samples: Drawing = {
  alt: 'Forty handwritten digits in four rows, the digits 0 to 9 in each row, all written by different hands. One of them, a 2, is marked. A part of it, 8 by 8 squares, is shown large, with the number that stands in each square: 0 where the paper is empty, 1 where the ink is full, and numbers like 0.5 at the edge of the stroke.',
  draw(s) {
    const size = s.pick(39, 31.2), wallY = s.pick(28, 28), cell = s.pick(28, 27);
    s.text(0, 8, 'What people wrote', { anchor: 'start', weight: 600 });
    pixels(s, DIGITS.wall, 0, wallY, 10 * size, 4 * size);
    // the marked 2 and the part of it that is shown large
    const unit = size / 24, two = { x: 2 * size, y: wallY, w: size, h: size }, part = { x: two.x + 8 * unit, y: two.y + 2 * unit, w: 8 * unit, h: 8 * unit };
    s.raw(`<rect x="${two.x.toFixed(1)}" y="${two.y}" width="${size}" height="${size}" style="fill:var(--amber-fill);fill-opacity:.4"/><rect x="${part.x.toFixed(1)}" y="${part.y.toFixed(1)}" width="${part.w.toFixed(1)}" height="${part.h.toFixed(1)}" style="fill:none;stroke:var(--amber);stroke-width:2"/>`);
    const x0 = s.pick(s.W - 8 * cell, 0), y0 = s.pick(28, wallY + 4 * size + 56);
    s.text(x0, y0 - 20, 'What the network gets', { anchor: 'start', weight: 600 });
    pixels(s, DIGITS.close, x0, y0, 8 * cell, 8 * cell, { frame: false });
    s.raw(`<path d="${[1, 2, 3, 4, 5, 6, 7].map(i => `M${x0 + i * cell} ${y0.toFixed(1)}v${8 * cell}M${x0} ${(y0 + i * cell).toFixed(1)}h${8 * cell}`).join('')}" style="fill:none;stroke:var(--grey-line);stroke-width:.5"/>`);
    CLOSE.forEach((row, r) => row.forEach((grey, c) => {
      const x = x0 + c * cell, y = y0 + r * cell, value = grey / 255, says = value < 0.05 ? '0' : value > 0.95 ? '1' : value.toFixed(1);
      s.text(x + cell / 2, y + cell / 2, says, { size: 12, tone: value > 0.6 ? 'white' : 'ink' });
    }));
    s.raw(`<rect x="${x0}" y="${y0.toFixed(1)}" width="${8 * cell}" height="${8 * cell}" style="fill:none;stroke:var(--amber);stroke-width:2"/>`);
    if (s.narrow) {
      s.text(8 * cell + 14, y0 + 20, '0 is empty\npaper', { size: 13, anchor: 'start' });
      s.text(8 * cell + 14, y0 + 70, '1 is full\nink', { size: 13, anchor: 'start' });
      s.text(8 * cell + 14, y0 + 120, '0.5 is the\nedge of\nthe stroke', { size: 13, anchor: 'start' });
      s.text(8 * cell + 14, y0 + 186, '(part of\nthe first 2)', { size: 13, tone: 'soft', anchor: 'start' });
      return y0 + 8 * cell + 2;
    }
    s.text(0, wallY + 4 * size + 20, 'Forty of the 10,000 test digits, 28 × 28 squares each.', { size: 13, anchor: 'start' });
    s.text(0, wallY + 4 * size + 38, 'The part in the yellow frame is shown large at the right:', { size: 13, tone: 'soft', anchor: 'start' });
    s.text(0, wallY + 4 * size + 56, '0 is empty paper, 1 is full ink.', { size: 13, tone: 'soft', anchor: 'start' });
    return Math.max(y0 + 8 * cell + 2, wallY + 4 * size + 66);
  },
};

export const flatten: Drawing = {
  alt: 'A handwritten 7 made of 28 rows with 28 squares each. Some of its rows are taken out and laid end to end, so that row 10 starts where row 9 stops. Below is the whole list, all 28 rows end to end: 784 numbers, drawn as thin lines. Two squares that touch in the picture are marked in yellow: the 13th square of row 9 and the 13th of row 10. In the list they have the places 237 and 265, so they are 28 places apart.',
  draw(s) {
    const wide = !s.narrow, unit = s.pick(8, 312 / 56), size = 28 * unit, px = 0, py = 28, shown = s.pick(3, 2), rowW = 28 * unit, laid = py + size + s.pick(58, 58), high = s.pick(18, 16), listY = laid + high + s.pick(66, 66), listH = s.pick(44, 40), step = s.W / 28;
    const first = s.pick(7, 8), mark = 12; // the first row that is taken out, and the column of the two marked squares
    s.text(0, 8, s.pick('The picture: 28 rows of 28 squares', '28 rows of 28 squares'), { anchor: 'start', weight: 600 });
    pixels(s, DIGITS.seven, px, py, size, size);
    // the empty strips that the numbers will fill
    for (const [y, h] of [[laid, high], [listY, listH]]) s.raw(`<rect x="0" y="${y.toFixed(1)}" width="${s.W}" height="${h}" style="fill:#fff;stroke:var(--grey-line)"/>`);
    const frame = (x: number, y: number, w: number, h: number, tone: 'amber', width = 1.75) => s.raw(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" style="fill:none;stroke:var(--${tone});stroke-width:${width}"/>`);
    for (let i = 0; i < shown; i++) {
      const y = py + (first + i) * unit, x = i * rowW, at = 0.3 + i * 1.1;
      s.at(at, () => frame(px, y, size, unit, 'amber', 1.25));
      s.move([[px, y], [px + s.pick(24, 6), y], [x + s.pick(0, 0), laid]], { at, seconds: 1, draw: () => { s.raw(`<image width="${rowW.toFixed(1)}" height="${unit.toFixed(1)}" preserveAspectRatio="none" style="image-rendering:pixelated" href="data:image/png;base64,${DIGITS.rows[first - 7 + i]}"/><rect width="${rowW.toFixed(1)}" height="${unit.toFixed(1)}" style="fill:none;stroke:var(--amber);stroke-width:1.5"/>`); s.box(0, 0, rowW, unit, { fill: 'none' }); } });
      s.at(at + 1, () => { pixels(s, DIGITS.rows[first - 7 + i], x, laid, rowW, high, { frame: false }); frame(x, laid, rowW, high, 'amber'); }, { faint: false });
      s.text(x + rowW / 2, laid + high + 14, `row ${first + i + 1}`, { size: 13, tone: 'soft' });
    }
    const go = 0.3 + shown * 1.1 + 0.2, end = go + 2.4;
    // the whole list
    s.at(go - 0.2, () => s.text(0, laid - 20, s.pick('Three of its rows, end to end', 'Two rows'), { anchor: 'start', weight: 600 }));
    s.at(go, () => {
      const y = laid + high + 24, a = first * step, b = (first + shown) * step;
      s.raw(`<path d="M0 ${y}L${a.toFixed(1)} ${listY - 3}H${b.toFixed(1)}L${s.W} ${y}Z" style="fill:var(--amber-fill);fill-opacity:.45;stroke:none"/>`);
    });
    // while the list is written, the same rows are read in the picture
    s.only(go + 0.2, go + 2.4, () => s.wipe(go + 0.2, 2.2, { x: px, y: py, w: size, h: size }, () => s.raw(`<rect x="${px}" y="${py}" width="${size.toFixed(1)}" height="${size.toFixed(1)}" style="fill:var(--amber-fill);fill-opacity:.8;mix-blend-mode:multiply"/>`), { down: true }));
    s.text(0, listY + listH + 16, s.pick('The whole list: 28 × 28 = 784 numbers', 'The whole list:'), { anchor: 'start', weight: 600 });
    if (!wide) s.text(312, listY + listH + 16, '28 × 28 = 784 numbers', { anchor: 'end', size: 13 });
    s.wipe(go + 0.2, 2.2, { x: 0, y: listY, w: s.W, h: listH }, () => pixels(s, DIGITS.list, 0, listY, s.W, listH, { smooth: true }));
    s.at(go, () => frame(first * step, listY - 3, shown * step, listH + 6, 'amber', 2));
    const yellow = (x: number, y: number, w: number, h: number, width: number, fill = 'none') => s.raw(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" style="fill:${fill};stroke:var(--ink);stroke-width:${width + 1.5}"/><rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" style="fill:none;stroke:#ffe24a;stroke-width:${width}"/>`);
    // two squares, one below the other: row 9 and row 10, the 13th from the left
    const pair: [row: number, value: string, fill: string][] = [[8, '0.8', '78%'], [9, '1', '100%']], place = (row: number) => row * 28 + mark + 1;
    const middle = (row: number) => (row - first) * rowW + (mark + 0.5) * unit, big = s.pick(46, 34), tx = size + s.pick(38, 18), ty = s.pick(58, 44);
    s.at(end, () => {
      pair.forEach(([row, value, ink], i) => {
        yellow(px + mark * unit, py + row * unit, unit, unit, 2);
        yellow(middle(row) - unit / 2, laid, unit, high, 2);
        yellow(tx, ty + i * (big + 4), big, big, 3, `color-mix(in srgb,var(--ink) ${ink},#fff)`);
        s.text(tx + big / 2, ty + i * (big + 4) + big / 2, value, { size: s.pick(14, 13), weight: 600, tone: 'white' });
        s.text(tx + big + s.pick(14, 10), ty + i * (big + 4) + big / 2 - s.pick(0, 8), s.pick(`row ${row + 1}, square ${mark + 1}: place ${place(row)} in the list`, `row ${row + 1}:\nplace ${place(row)}`), { size: s.pick(14, 13), anchor: 'start' });
      });
      s.text(tx, ty + 2 * big + s.pick(30, 24), s.pick('In the picture the two yellow squares touch.\nIn the list they are 28 places apart.\nThe network gets only the list.', 'They touch here.\nIn the list they are\n28 places apart.'), { size: s.pick(14, 13), anchor: 'start' });
      s.bracket(middle(8), middle(9), laid - 7, '28 places apart');
    });
    return listY + listH + 25;
  },
};

/** Results.json, depth/days: the mean size of the blame at the weights of each of ten layers, for the nine avocado days, over ten random starts. */
const BLAME = {
  sigmoid: [7.95e-10, 2.13e-9, 1.33e-8, 1.04e-7, 6.94e-7, 5.4e-6, 4.12e-5, 2.83e-4, 2.22e-3, 0.103],
  relu: [2.67e-5, 1.6e-5, 1.75e-5, 2.04e-5, 2.28e-5, 3.68e-5, 6.07e-5, 1.37e-4, 3.94e-4, 9.1e-3],
  fitting: [0.149, 0.0907, 0.1, 0.0837, 0.0865, 0.09, 0.086, 0.0871, 0.0801, 0.893], // ReLU, with starting weights that are made for it
};

export const depth: Drawing = {
  alt: 'Ten layers in a row, with the loss at the right end. The blame travels from the loss back to layer 1. Three lines show how much of it arrives at each layer, compared with layer 10. With sigmoid the line falls steadily: 1 part in 46 is left at layer 9, one in a million at layer 4, and one in 130 million at layer 1. With ReLU it falls to about 1 part in 500 and then stays level, and layer 1 gets 1 part in 340. With ReLU and starting weights made for it, about a tenth is left at layer 9, and from there it stays level: layer 1 gets 1 part in 6.',
  draw(s) {
    const left = s.pick(116, 72), lossW = s.pick(58, 34), pitch = (s.W - left - lossW - s.pick(12, 6)) / 10, x = (layer: number) => left + (layer - 0.5) * pitch, bw = pitch - s.pick(8, 3), top = 42;
    s.text(0, top + 13, s.pick('ten layers', 'layers'), { anchor: 'start', size: 13 });
    for (let layer = 1; layer <= 10; layer++) { s.box(x(layer) - bw / 2, top, bw, 26, { fill: 'violet' }); s.text(x(layer), top + 13, String(layer), { size: s.pick(13, 12) }); }
    s.box(s.W - lossW, top, lossW, 26, { fill: 'coral', label: 'loss', size: 13 });
    s.arrow([[s.W - lossW / 2, top - 5], [s.W - lossW / 2, top - 14], [x(1), top - 14], [x(1), top - 5]], { tone: 'coral' });
    s.text((x(1) + s.W - lossW / 2) / 2, top - 26, 'the blame travels back', { size: 13 });
    const from = top + 78, low = from + s.pick(252, 252), y = (part: number) => from + (-Math.log10(part) * (low - from)) / 9;
    s.text(0, from - 28, s.pick('How much of it arrives, compared with layer 10', 'What arrives, compared with layer 10'), { anchor: 'start', weight: 600 });
    field(s, left, from - 12, s.W - left - lossW - s.pick(12, 6), low - from + 24);
    const marks: [number, string][] = [[1, 'all of it'], [1e-3, s.pick('1 in 1,000', '1 in\n1,000')], [1e-6, s.pick('1 in a million', '1 in\na million')], [1e-9, s.pick('1 in a billion', '1 in\na billion')]];
    for (const [part, name] of marks) {
      s.raw(`<path d="M${left} ${y(part).toFixed(1)}H${(s.W - lossW - s.pick(12, 6)).toFixed(1)}" class="l-rule"/>`);
      s.text(left - 10, y(part) - (name.includes('\n') ? 8.5 : 0), name, { size: 13, tone: 'soft', anchor: 'end' });
    }
    const line = (sizes: number[], tone: 'coral' | 'green', dash = false) => {
      const points = sizes.map((size, i): Point => [x(i + 1), y(size / sizes[9])]);
      trace(s, points, tone, { dash });
      points.forEach(([px, py]) => s.dot(px, py, s.pick(4.5, 3.5), tone));
    };
    line(BLAME.fitting, 'green', true); line(BLAME.relu, 'green'); line(BLAME.sigmoid, 'coral');
    s.text(x(1) - pitch * 0.2, y(0.146) + 21, s.pick('ReLU with a fitting start: 1 in 6 reaches layer 1', 'fitting start: 1 in 6'), { weight: 600, size: s.pick(14, 13), anchor: 'start' });
    s.text(x(1) - pitch * 0.2, y(1e-3) + 17, s.pick('ReLU: 1 in 340', 'ReLU: 1 in 340'), { weight: 600, size: s.pick(14, 13), anchor: 'start' });
    s.text(x(s.pick(3.1, 5.2)), y(s.pick(1.1e-8, 1.2e-7)), s.pick('sigmoid: 1 in 130 million', 'sigmoid: 1 in\n130 million'), { weight: 600, size: s.pick(14, 13), anchor: 'start' });
    return low + 18;
  },
};

/** Results.json, birds/sex: % right, average of 50 random splits into 267 training birds and 66 new ones. */
const FITS: [name: string, weights: number, training: number, fresh: number][] = [['one neuron', 5, 90.37, 89.73], ['one hidden\nlayer', 97, 96.01, 88.7], ['two hidden\nlayers', 369, 99.7, 87.3]];

export const overfit: Drawing = {
  alt: 'Three networks that say male or female. One neuron with 5 weights gets 90.4% of the training birds right and 89.7% of new birds. One hidden layer, 97 weights: 96.0% of the training birds and 88.7% of new ones. Two hidden layers, 369 weights: 99.7% of the training birds and 87.3% of new ones. The line for the training birds rises, the line for new birds falls a little, and the gap between them grows.',
  draw(s) {
    const left = s.pick(56, 42), right = s.pick(540, 312), top = 32, low = top + s.pick(208, 200), x = (i: number) => left + ((i + 0.5) * (right - left)) / 3, y = (value: number) => low - ((value - 84) * (low - top)) / 18.5;
    s.text(0, 8, 'Birds it gets right', { anchor: 'start', weight: 600 });
    field(s, left, top, right - left, low - top);
    for (const value of [85, 90, 95, 100]) { s.raw(`<path d="M${left} ${y(value).toFixed(1)}H${right}" class="l-rule"/>`); s.text(left - 9, y(value), `${value}%`, { size: 13, tone: 'soft', anchor: 'end' }); }
    const old = FITS.map(([, , training], i): Point => [x(i), y(training)]), fresh = FITS.map(([, , , value], i): Point => [x(i), y(value)]);
    const run = (points: Point[]) => points.map(point => point.map(value => value.toFixed(1)).join(' ')).join('L');
    s.raw(`<path d="M${run(old)}L${run([...fresh].reverse())}Z" style="fill:var(--coral-fill);fill-opacity:.35;stroke:none"/>`);
    trace(s, old, 'violet'); trace(s, fresh, 'green');
    FITS.forEach(([name, weights, training, value], i) => {
      s.dot(...old[i], 5, 'violet'); s.dot(...fresh[i], 5, 'green');
      s.text(x(i) + (i ? 0 : 3), y(training) - 15, `${training.toFixed(1)}%`, { weight: 600, size: 13, anchor: i ? 'middle' : 'end' });
      s.text(x(i), y(value) + 15, `${value.toFixed(1)}%`, { weight: 600, size: 13 });
      const high = s.text(x(i), low + 15, name, { size: 13 });
      s.text(x(i), low + 15 + high.height, `${weights} weights`, { size: 13, tone: 'soft' });
    });
    const foot = low + 58;
    if (s.narrow) s.text(x(1.6), y(94), 'what it\nknows\nby heart', { size: 13, tone: 'soft' });
    if (s.narrow) { s.key(0, foot + 14, [['violet', 'the birds it learned from'], ['green', 'new birds']], { gap: 14 }); return foot + 22; }
    s.text(right + 14, y(99.7), 'the 267 birds\nit learned from', { anchor: 'start', weight: 600, size: 13.5 });
    s.text(right + 14, y(93.9), 'this gap is what\nit knows by heart', { anchor: 'start', size: 13, tone: 'soft' });
    s.text(right + 14, y(87.8), '66 new birds', { anchor: 'start', weight: 600, size: 13.5 });
    return foot;
  },
};

export const mistakes: Drawing = {
  alt: `Eight test digits that the network reads wrong. ${DIGITS.mistakes.map(({ truth, says, sure }) => `A ${truth}, it says ${says} and is ${sureness(sure)} sure`).join('. ')}.`,
  draw(s) {
    const cols = s.pick(4, 2), w = s.pick(168, 162), size = s.pick(84, 76), pitch = size + s.pick(24, 20);
    DIGITS.mistakes.forEach(({ png, truth, says, sure }, i) => {
      const x = (i % cols) * w, y = 1 + Math.floor(i / cols) * pitch, tx = x + size + 10;
      pixels(s, png, x, y, size, size);
      s.text(tx, y + 10, `It is ${truth === 8 ? 'an' : 'a'} ${truth}.`, { anchor: 'start', size: 13.5, weight: 600 });
      s.box(tx, y + size / 2 - 13, 58, 26, { fill: 'coral', label: `says ${says}`, size: 13.5 });
      s.text(tx, y + size - 9, `${sureness(sure)} sure`, { anchor: 'start', size: 13 });
    });
    return Math.ceil(8 / cols) * pitch - (pitch - size) + 2;
  },
};

/** Out.txt, digits_test and shifted: % of the 10,000 test digits that the network of the post reads right when all are moved. */
const MOVED = [95.68, 72.87, 28.47, 11.54];

export const moved: Drawing = {
  alt: `The same handwritten 7, moved to the right by 0, 2, 4 and 6 squares. ${DIGITS.moved.map(({ right, says, sure }) => `Moved by ${right}, the network says ${says} and is ${sureness(sure)} sure`).join('. ')}. Below, how many of all test digits are read right when every one is moved like this: 96%, 73%, 28% and 12%.`,
  draw(s) {
    const cols = s.pick(4, 2), w = s.pick(136, 146), step = s.pick((s.W - 136) / 3, 166), pitch = w + 118;
    DIGITS.moved.forEach(({ png, right, says, sure }, i) => {
      const x = (i % cols) * step, y = 22 + Math.floor(i / cols) * pitch, unit = w / 28;
      s.text(x, y - 14, right ? `${right} squares to the right` : 'as it was written', { anchor: 'start', weight: 600, size: 13.5 });
      pixels(s, png, x, y, w, w);
      if (right) s.arrow([[x + 6 * unit, y + w - 9], [x + (6 + right) * unit, y + w - 9]], { tone: 'soft' });
      s.box(x, y + w + 8, w, 26, { fill: says === 7 ? 'green' : 'coral', label: `says ${says}, ${sureness(sure)} sure`, size: 13 });
      const by = y + w + 50;
      s.box(x, by, w, 14, { fill: 'white', radius: 0 }); s.box(x, by, (w * MOVED[i]) / 100, 14, { fill: 'green', radius: 0 });
      s.text(x, by + 25, `all digits: ${Math.round(MOVED[i])}% right`, { anchor: 'start', size: 13 });
    });
    return 22 + (4 / cols) * pitch - pitch + w + 50 + 34;
  },
};
