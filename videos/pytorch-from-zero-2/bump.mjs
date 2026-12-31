import { FILL, clamp, lerp } from '../kit/sheet.mjs';

const DAYS = [1, 2, 3, 4, 5, 6, 7, 8, 9], READY = [0, 0, 0, 1, 1, 1, 0, 0, 0], squash = score => 1 / (1 + Math.exp(-score));
// Two neurons that we set by hand, as in the drawing: A turns on at day 3.5, B at day 6.5.
const A = day => squash(2 * day - 7), B = day => squash(2 * day - 13);

// The block `hidden`: eight neurons and a last sum, trained with Adam at rate 0.05. The start is the one of torch.manual_seed(0): 8 weights, 8 biases, 8 weights of the last sum, its bias.
const START = [-0.00748682, 0.53644359, -0.82304513, -0.73593903, -0.38515437, 0.26815736, -0.01981318, 0.79288948, -0.08874404, 0.26461256, -0.30221307, -0.19656539, -0.95534849, -0.66228211, -0.4122231, 0.03704357,
  0.1397721, 0.21214008, -0.23968837, -0.15395936, 0.12841664, 0.29358646, -0.07276135, 0.26456815, -0.05698692];
const neuron = (p, i, day) => squash(p[i] * day + p[8 + i]), answer = (p, day) => p[24] + [0, 1, 2, 3, 4, 5, 6, 7].reduce((sum, i) => sum + p[16 + i] * neuron(p, i, day), 0);
const TRAINED = [START];
{
  const p = [...START], m = Array(25).fill(0), v = Array(25).fill(0);
  for (let step = 1; step <= 1000; step++) {
    const slope = Array(25).fill(0);
    DAYS.forEach((day, k) => {
      const off = (squash(answer(p, day)) - READY[k]) / 9; slope[24] += off;
      for (let i = 0; i < 8; i++) { const out = neuron(p, i, day), back = off * p[16 + i] * out * (1 - out); slope[16 + i] += off * out; slope[i] += back * day; slope[8 + i] += back; }
    });
    for (let i = 0; i < 25; i++) { m[i] = 0.9 * m[i] + 0.1 * slope[i]; v[i] = 0.999 * v[i] + 0.001 * slope[i] ** 2; p[i] -= (0.05 * m[i] / (1 - 0.9 ** step)) / (Math.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8); }
    TRAINED.push([...p]);
  }
}
const EIGHT = [0, 1, 2, 3, 4, 5, 6, 7], write = (value, digits = 2) => value.toFixed(digits).replace('-', '−');

export default {
  title: 'Two switches make a bump',
  alt: 'Nine days: the avocado is ready only on days 4, 5 and 6. One neuron can only turn on or only turn off, so it gets three days wrong. Two neurons set by hand solve it. A turns on at day 3.5, B at day 6.5, and A minus B is a bump: on day 5 it is 0.95 minus 0.05, so 0.90. Then the code trains eight neurons that start with random weights. In 1,000 steps their curves slide along the days and get sharper. Three of them end near day 3, two at day 6.5, and all nine days are right.',
  code: `torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(1, 8),
    nn.Sigmoid(),
    nn.Linear(8, 1),
)
train(model, loss_fn, days, ready,
      lr=0.05, steps=1000)
with torch.inference_mode():
    shares = torch.sigmoid(model(days))
print(shares.reshape(3, 3))`,
  steps: [
    { name: 'Nine days', lines: [[], [], []], say: 'After day 6 the avocado is too old. Can one neuron learn that? | It can turn on, but then it stays on. | Or it turns off. Three days are always wrong.' },
    { name: 'Two switches', lines: [[], [], [], [], []], say: 'Take two neurons, set by hand, and send in day 5. | {A~Eh} asks: is it soft? The sum is 3, squashed to 0.95. It is on. | B asks: is it brown? The sum is minus 3, squashed to 0.05. It is off. | Now take {A~Eh} minus B: 0.90. That is over a half, so yes. | Do the same for all nine days, and you get a bump. Nine of nine.' },
    { name: 'Eight neurons', lines: [[3, 4], [5]], say: 'The code makes eight neurons, with random weights. | Line 5 adds up all eight, and the result is squashed once more. No bump yet.' },
    { name: 'Training', lines: [[7, 8], [7, 8], [7, 8]], say: 'Line 7 trains them for a thousand steps. | They slide along the days and get sharper. | Nobody told them where to turn.' },
    { name: 'Nine of nine', lines: [[9, 10, 11], [], []], say: 'Now all nine days are right. | One neuron is a switch. | A few of them make a bump.' },
  ],
  poster: [1, 4],
  stage(s, T) {
    const X = day => 110 + (day - 1) * 51, LEFT = X(0.5) - 2, RIGHT = X(9.5) + 2, NAME = 14;
    const settle = T.on(1, 0, 0.7), on = 98, off = 166, U = value => off - value * (off - on);
    const top = lerp(118, 262, settle), low = lerp(268, 342, settle), Y = share => low - share * (low - top), big = lerp(1.6, 1.05, settle), days = lerp(338, 388, settle), marks = lerp(384, 416, settle);
    const trace = (f, y, from, to, { tone = '#8369e0', width = 4, o = 1 } = {}) => { if (o > 0.01 && to > from) s.raw(`<path d="M${Array.from({ length: 91 }, (_, i) => lerp(from, to, i / 90)).map(day => `${X(day).toFixed(1)} ${y(f(day)).toFixed(1)}`).join('L')}" fill="none" stroke="${tone}" stroke-width="${width.toFixed(1)}" stroke-linecap="round" stroke-linejoin="round" opacity="${o.toFixed(2)}"/>`); };
    const dot = (x, y, fill, o = 1, r = 7) => { if (o > 0.01) s.raw(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${FILL[fill][0]}" stroke="#14204a" stroke-width="2" opacity="${o.toFixed(2)}"/>`); };

    // which training step it is
    const since = (T.t - T.time(3, 0) - 0.6) / (T.time(3, 2) - T.time(3, 0) - 0.4), k = Math.round(1000 * clamp(since) ** 2.8), p = TRAINED[k], says = day => squash(answer(p, day));
    const code = T.on(2, 0, 0.5), hand = settle * (1 - code);

    // day 5 on its way through everything, and then every other day
    const five = T.on(1, 0, 0.4, 3.6) * T.off(1, 4, 0.3);
    const long = T.time(2, 0) - T.time(1, 4) - 1.2, sweep = clamp((T.t - T.time(1, 4) - 0.5) / long), swept = sweep > 0, ruler = swept ? lerp(1, 9, sweep) : lerp(5, 1, T.on(1, 4, 0.5));
    const today = swept && sweep < 1 ? Math.round(ruler) : 5; // the day whose numbers are shown
    s.line([[X(ruler), on - 8], [X(ruler), low]], { tone: '#cfa32a', width: 3, o: Math.max(five, swept && sweep < 1 ? 1 : 0) * hand });

    // the nine days and what really happened
    const chart = T.on(0, 0, 0.5), when = i => (i < 6 ? 0.3 + i * 0.16 : 2.2 + (i - 6) * 0.35);
    for (const y of [top, low]) s.line([[LEFT, y], [RIGHT, y]], { tone: '#aab6d8', o: chart });
    s.text(NAME, top, 'yes', { anchor: 'start', weight: 600, o: chart }); s.text(NAME, low, 'no', { anchor: 'start', weight: 600, o: chart }); s.text(NAME, days, 'day', { anchor: 'start', tone: 'soft', o: chart });
    const halfway = Math.max(T.on(0, 1) * T.off(1, 0), T.on(1, 3, 0.4, 0.5));
    s.line([[LEFT, Y(0.5)], [RIGHT, Y(0.5)]], { dash: true, tone: '#8d9ac4', o: halfway }); s.text(NAME, Y(0.5), 'a half', { anchor: 'start', size: 17, tone: 'soft', o: halfway });
    DAYS.forEach((day, i) => {
      avocado(s, X(day), READY[i] ? top - 16 * big : low + 16 * big, READY[i], big, T.on(0, 0, 0.3, when(i)));
      if (day === today) s.box(X(day) - 16, days - 15, 32, 30, { fill: 'amber', o: Math.max(five, T.on(1, 4, 0.1)) * hand });
      s.text(X(day), days, day, { size: 19, weight: day === today && five + (swept ? 1 : 0) > 0.5 && hand > 0.5 ? 600 : 400, o: T.on(0, 0, 0.3, when(i)) });
    });
    const judge = (f, seen) => {
      const right = DAYS.map((day, i) => (f(day) > 0.5 ? 1 : 0) === READY[i]);
      DAYS.forEach((day, i) => s.mark(X(day), marks, right[i], { o: seen(i) }));
      s.text(NAME, marks, `${right.filter(Boolean).length} of 9`, { anchor: 'start', weight: 600, o: seen(8) });
    };

    // one neuron tries: first it turns on, then it tips over and turns off
    const tip = T.on(0, 2, 1, 0.2), alone = T.on(0, 1, 0.2) * T.off(1, 0, 0.3), one = day => squash(lerp(2, -2, tip) * day + lerp(-7, 13, tip));
    trace(one, Y, 0.5, lerp(0.5, 9.5, T.on(0, 1, 1.1, 0.2)), { o: alone });
    if (alone > 0) judge(one, i => alone * (tip > 0 && tip < 1 ? 0 : tip === 1 ? T.on(0, 2, 0.3, 1.2 + i * 0.06) : T.on(0, 1, 0.3, 1.2 + i * 0.08)));

    // the neurons: how far each one is turned on, on every day
    const panel = T.on(1, 0, 0.5, 0.4);
    for (const y of [on, off]) s.line([[LEFT, y], [RIGHT, y]], { tone: '#d3dbf2', o: panel });
    s.text(NAME, on, 'on', { anchor: 'start', size: 17, tone: 'soft', o: panel }); s.text(NAME, off, 'off', { anchor: 'start', size: 17, tone: 'soft', o: panel });

    // A and B, worked out for day 5
    [[A, 'A: is it soft?', 7, 1, 14, 3.5], [B, 'B: is it brown?', 13, 2, 288, 6.5]].forEach(([f, name, less, cue, x, turns]) => {
      const there = T.on(1, 0, 0.4, 2.2 + cue * 0.4) * hand, named = T.on(1, cue, 0.3), sum = T.on(1, cue, 0.4, 1.9) * hand, drawn = T.on(1, cue, 1, 2.6), out = T.on(1, cue, 0.4, 3.6) * hand;
      s.box(x, 8, 258, 66, { o: there });
      s.text(x + 14, 26, `neuron ${name[0]}`, { anchor: 'start', size: 19, weight: 600, o: there * (1 - named) }); s.text(x + 14, 26, name, { anchor: 'start', size: 19, weight: 600, o: there * named });
      s.text(x + 14, 55, '2 ×', { anchor: 'start', size: 19, o: sum }); s.box(x + 47, 42, 26, 26, { fill: 'amber', label: today, size: 19, o: sum }); s.text(x + 81, 55, `− ${less} = ${write(2 * today - less, 0)}`, { anchor: 'start', size: 19, o: sum });
      s.arrow([[x + 172, 55], [x + 184, 55]], { o: out }); s.box(x + 190, 38, 58, 32, { fill: 'violet', label: write(f(today)), size: 20, weight: 600, o: out });
      trace(f, U, 0.5, lerp(0.5, 9.5, drawn), { o: hand });
      s.text(X(turns) + (cue === 1 ? -13 : 14), U(0.5) - (cue === 1 ? 10 : -10), name[0], { size: 20, weight: 600, tone: 'violet', o: T.on(1, cue, 0.3, 3.2) * hand });
      dot(X(5), U(f(5)), 'amber', out * T.off(1, 4, 0.3), 8);
    });
    // the last sum
    const last = T.on(1, 3), added = T.on(1, 3, 0.4, 1.5), Z = 183, bump = day => A(day) - B(day);
    [[X(5) - 122, 'violet', write(A(today)), 0], [X(5) - 32, 'violet', write(B(today)), 0.5]].forEach(([x, fill, label, late], i) => { const go = T.on(1, 3, 0.7, late); s.box(lerp(i ? 478 : 204, x, go), lerp(38, Z, go), 58, 32, { fill, label, size: 20, weight: 600, o: go > 0 ? hand : 0 }); });
    s.text(X(5) - 48, Z + 16, '−', { size: 24, weight: 600, o: T.on(1, 3, 0.3, 1) * hand }); s.text(X(5) + 42, Z + 16, '=', { size: 22, weight: 600, o: added * hand });
    s.box(X(5) + 58, Z, 64, 32, { fill: 'green', label: write(+write(A(today)).replace('−', '-') - +write(B(today)).replace('−', '-')), size: 21, weight: 600, o: added * hand, lit: added * T.off(1, 4) });
    s.text(NAME, Z + 16, 'A − B', { anchor: 'start', size: 19, weight: 600, o: last * hand });
    dot(X(5), lerp(Y(0), Y(bump(5)), T.on(1, 3, 0.6, 2.3)), 'green', T.on(1, 3, 0.2, 2.3) * T.off(1, 4, 0.3) * hand, 8);
    if (swept) { trace(bump, Y, 0.5, sweep === 1 ? 9.5 : ruler, { tone: '#3fa58c', o: hand }); DAYS.forEach(day => dot(X(day), Y(bump(day)), 'green', ruler > day - 0.05 ? hand : 0)); judge(bump, i => (ruler > i + 0.95 ? T.on(1, 4, 0.2) * hand : 0)); }

    // the eight of the code. The stronger a curve is drawn, the more it counts in the last sum.
    const eight = T.on(2, 0, 0.6, 0.4), sharp = T.on(3, 2, 0.5, 0.2) * T.off(4, 0, 0.3);
    EIGHT.forEach(i => { const counts = clamp(Math.abs(p[16 + i]) / 6); trace(day => neuron(p, i, day), U, 0.5, lerp(0.5, 9.5, T.on(2, 0, 0.9, 0.5 + i * 0.12)), { width: lerp(2, 4.5, counts), o: eight * lerp(0.4, 0.95, counts) * (i === 6 ? 1 : lerp(1, 0.12, T.show([4, 1], [4, 2], 0.5))) }); });
    const sizes = [[64, 'blue', '1', 'day'], [214, 'violet', '8', 'neurons'], [400, 'green', '1', 'score']], plan = Math.max(code * T.off(3, 0, 0.3), T.on(4, 0, 0.5, 0.3));
    sizes.forEach(([x, fill, label, name], i) => { const o = plan * T.on(2, i < 2 ? 0 : 1, 0.4, [0.2, 0.7, 0.7][i]); s.box(x, 22, 40, 40, { fill, label, size: 22, weight: 600, o }); s.text(x + 50, 42, name, { anchor: 'start', size: 19, o }); if (i) s.arrow([[x - 54, 42], [x - 12, 42]], { o }); });
    const adds = T.on(2, 1, 0.4, 0.7), answers = T.on(2, 1, 0.5, 2.4), row = T.on(4, 0, 0.4, 0.4);
    s.sign(X(5), Z + 16, '+', { o: adds * (1 - row) * T.off(3, 2, 0.3) });
    s.text(X(5) + 26, Z + 16, 'add up, then squash', { anchor: 'start', size: 18, tone: 'soft', o: adds * (1 - row) * T.off(3, 2, 0.3) });
    trace(says, Y, 0.5, lerp(0.5, 9.5, T.on(2, 1, 0.9, 2.4)), { tone: '#3fa58c', o: answers });
    if (answers > 0) { DAYS.forEach((day, i) => dot(X(day), Y(says(day)), 'green', T.on(2, 1, 0.2, 2.7 + i * 0.07))); judge(says, i => T.on(2, 1, 0.3, 3.9 + i * 0.07)); }
    // the training
    const trains = T.on(3, 0) * T.off(3, 2, 0.3);
    s.text(X(5), 42, `step ${k.toLocaleString('en')} of 1,000`, { size: 24, weight: 600, o: trains });
    [[3.31, 'three turn', 'at day 3.3'], [6.47, 'two turn', 'at day 6.5']].forEach(([day, a, b], i) => {
      const o = T.on(3, 2, 0.4, 0.1 + i * 0.8) * T.off(4, 0, 0.3);
      s.text(X(day), 24, a, { size: 19, weight: 600, tone: 'violet', o }); s.text(X(day), 50, b, { size: 19, tone: 'violet', o });
      s.line([[X(day), on - 26], [X(day), low]], { dash: true, tone: '#6a4fd8', width: 2, o });
    });
    // what is printed at the end
    s.text(NAME, Z + 16, 'shares', { mono: true, anchor: 'start', size: 17, o: row });
    DAYS.forEach((day, i) => s.box(X(day) - 24, Z, 48, 32, { fill: 'green', label: says(day).toFixed(3), size: 16, o: T.on(4, 0, 0.3, 0.6 + i * 0.1) }));
  },
};

/** An avocado about 26 high, the one of the figures of the post. A ready one is green. */
function avocado(s, x, y, ready, scale = 1, o = 1) {
  if (o < 0.01) return;
  s.raw(`<g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${scale.toFixed(2)})" opacity="${o.toFixed(2)}" stroke="#14204a" stroke-width="1.3"><path d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z" fill="${ready ? FILL.green[0] : '#fff'}"/><circle cy="4.5" r="3.8" fill="${ready ? '#14204a' : '#fff'}"/></g>`);
}
