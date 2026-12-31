import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The rides timed from the press of the button. The model is nn.Linear(1, 1) after torch.manual_seed(0), which gives it
// w = −0.0075 and b = 0.5364. From there the sums below are the ones that the five lines do with a learning rate of 0.05.
// They agree with `five` in drawings.json to four decimals.
const FLOORS = [1, 2, 4], SECONDS = [5, 8, 14], mean = list => list.reduce((sum, value) => sum + value, 0) / list.length;
const RUN = []; // round 1 is RUN[0]
for (let w = -0.0075, b = 0.5364, i = 0; i < 200; i++) {
  const guess = FLOORS.map(x => w * x + b), error = guess.map((value, k) => value - SECONDS[k]), loss = mean(error.map(e => e * e)), gw = mean(error.map((e, k) => 2 * e * FLOORS[k])), gb = mean(error.map(e => 2 * e));
  RUN.push({ w, b, guess, loss, gw, gb, w2: w - 0.05 * gw, b2: b - 0.05 * gb });
  w -= 0.05 * gw; b -= 0.05 * gb;
}
const say = (value, digits) => (Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value).toFixed(digits).replace('-', '−');
const PX = x => 54 + x * 50, PY = y => 404 - y * 8.7; // the chart: floors to the right, seconds up

/** A round dial with the settings 0 to 6, as in the drawings of the post. */
function knob(s, cx, cy, r, value, lit = 0) {
  const turn = v => ((135 + v * 45) * Math.PI) / 180, on = (v, far) => [cx + Math.cos(turn(v)) * far, cy + Math.sin(turn(v)) * far], path = (a, b) => `M${a.map(v => v.toFixed(1)).join(' ')}L${b.map(v => v.toFixed(1)).join(' ')}`;
  s.raw(`<path d="${[0, 1, 2, 3, 4, 5, 6].map(v => path(on(v, r + 3), on(v, r + 8))).join('')}" stroke="#14204a" stroke-width="1.25"/><circle cx="${cx}" cy="${cy}" r="${r}" fill="${FILL.violet[0]}" stroke="${lit > 0.5 ? '#14204a' : FILL.violet[1]}" stroke-width="${1.25 + 1.75 * lit}"/><circle cx="${cx}" cy="${cy}" r="${r * 0.62}" fill="#fff" fill-opacity=".55"/><path d="${path([cx, cy], on(value, r - 2))}" stroke="#14204a" stroke-width="3.5" stroke-linecap="round"/><circle cx="${cx}" cy="${cy}" r="4" fill="#14204a"/>`);
}

export default {
  title: 'Five lines that train a model',
  alt: 'A model with the dials w and b starts at random. In round one it guesses about half a second for each of three elevator rides that took 5, 8 and 14 seconds, so the loss is 86. The old blame is emptied, the new blame flows back, minus 49 for w and minus 17 for b, and the optimizer turns both dials. In round two the loss is 4.2. After 200 rounds w is 3.00 and b is 1.99, the 3 seconds for each floor and the 2 seconds for the doors.',
  code: `for step in range(200):
    guess = model(floors)
    loss = loss_fn(guess, seconds)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()`,
  steps: [
    { name: 'Random dials', rest: 0.2, lines: [[2, 3, 4, 5, 6], [], []], say: 'What does each of the five lines do? | The model starts with two random dials, | so its line is far below the rides.' },
    { name: 'Round one', rest: 0.2, lines: [[1, 2], [3], [4], [5], [6], [6]], say: 'Line 2 guesses: about half a second for each of the three rides. | Line 3 measures. The stopwatch said 5, 8 and 14 seconds. The loss is 86. | Line 4 empties the buckets, so that no old blame is left. | Line 5 finds the blame: {−49~minus 49} for w, and {−17~minus 17} for b. | Line 6 nudges. Each dial turns by 0.05 times its blame, | and the line jumps up.' },
    { name: 'Round two', rest: 0.2, lines: [[1, 2], [3], [4], [5], [6]], say: 'Again. The guesses are much closer, | and the loss is down to 4.2. | Empty the old blame, | find the new, | and nudge.' },
    { name: '198 more rounds', rest: 0.2, lines: [[1, 2, 3, 4, 5, 6], []], say: 'Then 198 more rounds, and the line settles on the rides. | Now w is 3 and b almost 2: the 3 seconds for each floor, and the 2 for the doors.' },
    { name: 'Five words', lines: [[2, 3, 4, 5, 6], [2], [3], [4], [5], [6], []], say: 'So the five lines are: | guess, | measure, | empty the buckets, | send the blame back, | nudge. | That is how a model learns.' },
  ],
  poster: [1, 4],
  stage(s, T) {
    const slow = [
      { guess: [1, 0, 1], loss: [1, 1, 3.2], clear: [1, 2, 0.5], back: [1, 3, 1], step: [1, 4, 1.2] },
      { guess: [2, 0, 0.6], loss: [2, 1, 0.3], clear: [2, 2, 0], back: [2, 3, 0], step: [2, 4, 0.1] },
    ];
    const on = ([step, cue, late], seconds = 0.4) => T.on(step, cue, seconds, late);
    // the round that is on, counted from 1. In the last part they run by, slowly at first.
    const race = clamp((T.t - T.time(3, 0) - 0.4) / 3.6), racing = T.t >= T.time(3, 0) + 0.4, n = racing ? Math.min(200, Math.floor(3 * (201 / 3) ** race)) : T.on(2, 0, 0.01) > 0 ? 2 : 1;
    const data = RUN[n - 1], round = slow[Math.min(n, 2) - 1], past = racing ? 1 : 0;
    const out = past || on(round.guess), measured = past || on(round.loss), turned = race >= 1 ? 1 : racing ? 0 : on(round.step, 0.9), w = lerp(data.w, data.w2, turned), b = lerp(data.b, data.b2, turned);
    const jumped = racing || n > 1 ? turned : T.on(1, 5, 0.9), wl = lerp(data.w, data.w2, jumped), bl = lerp(data.b, data.b2, jumped); // the line on the chart. In round one it waits until it is spoken of.
    const five = T.on(4, 0, 0.12), word = i => T.on(4, i + 1, 0.15) * T.off(4, i + 2, 0.15);

    // what goes in
    const given = T.on(1, 0, 0.4, 0.2), model = T.on(0, 1, 0.4);
    s.text(54, 28, 'floors', { mono: true, size: 16, o: T.on(0, 0) });
    FLOORS.forEach((x, i) => s.box(37, 42 + i * 26, 34, 26, { fill: 'blue', label: x, size: 18, radius: 0, o: T.on(0, 0) }));
    s.arrow([[75, 81], [98, 81]], { p: given });

    // the model: two dials, what they stand at, and a bucket under each
    s.box(102, 14, 196, 214, { radius: 8, o: T.on(0, 0), lit: Math.max(T.show([1, 0], [1, 1]), T.show([2, 0], [2, 1])) * 0.8 });
    s.text(200, 30, 'model', { mono: true, size: 17, weight: 500, o: T.on(0, 0) });
    const nudging = Math.max(...slow.map(({ step }, i) => on(step, 0.3) * (1 - on(slow[i + 1]?.guess ?? [3, 0, 0.2], 0.3))), word(4));
    [['w', 158, w, data.gw], ['b', 254, b, data.gb]].forEach(([name, cx, value, blame], k) => {
      s.group({ o: lerp(0.25, 1, model) }, () => {
        s.text(cx - 42, 76, name, { mono: true, size: 20, weight: 500 });
        knob(s, cx, 78, 23, model > 0.3 ? value : 0, nudging);
      });
      s.box(cx - 34, 112, 68, 27, { fill: 'violet', label: say(value, 2), size: 18, o: model, lit: T.show([3, 1], [4, 0]) });
      // the bucket: turned over by zero_grad, filled by backward
      const seen = T.on(1, 2, 0.4), tip = Math.max(...slow.map(({ clear }) => { const p = on(clear, 0.35), q = on([clear[0], clear[1], clear[2] + 0.55], 0.35); return p * (1 - q); }));
      if (seen > 0.01) s.raw(`<g opacity="${seen}" transform="translate(0 ${(-4 * tip).toFixed(1)}) rotate(${(180 * tip).toFixed(1)} ${cx} 189)"><path d="M${cx - 36} 172L${cx - 30} 205L${cx + 30} 205L${cx + 36} 172" fill="#f4f6fd" stroke="${word(2) > 0.5 ? '#14204a' : '#4d5a86'}" stroke-width="${2 + 1.5 * word(2)}" stroke-linejoin="round" stroke-linecap="round"/></g>`);
      s.text(cx, 217, `${name}.grad`, { mono: true, size: 16, tone: 'soft', o: seen });
      const pill = (value, x, y, o) => s.box(x - 28, y - 13, 56, 26, { fill: 'coral', radius: 11, label: say(value, 1), size: 17, weight: 600, o });
      const fly = p => (p < 0.6 ? [lerp(414, cx, p / 0.6), 158] : [cx, lerp(158, 188, ((p - 0.6) / 0.4) ** 2)]);
      if (racing) pill(blame, cx, 188, 1 - word(2));
      else {
        const fresh = on(round.back, n === 1 ? 1.2 : 0.7);
        if (n === 2) { const p = on(round.clear, 0.5); pill(RUN[0][k ? 'gb' : 'gw'], cx, lerp(188, 226, p), 1 - p); }
        if (fresh > 0) pill(blame, ...fly(fresh), 1);
      }
    });

    // what comes out, the real times, the loss
    const col = (x, w, values, fill, o, lit = 0) => { values.forEach((value, i) => s.box(x, 42 + i * 26, w, 26, { fill, label: value, size: 18, radius: 0, o })); if (lit > 0.01) s.box(x, 42, w, 78, { fill: 'none', lit, radius: 0, o: lit }); };
    const faded = !racing && n === 1 ? lerp(1, 0.35, turned) : !racing ? lerp(1, 0.35, turned) : 1;
    s.arrow([[302, 81], [324, 81]], { p: out });
    s.text(358, 28, 'guess', { mono: true, size: 16, o: T.on(1, 0) });
    col(328, 60, data.guess.map(value => say(value, 2)), 'green', out * faded, word(0));
    s.text(436, 28, 'seconds', { mono: true, size: 16, o: T.on(1, 1) });
    col(416, 40, SECONDS, 'white', T.on(1, 1, 0.4, 0.4));
    s.line([[358, 124], [358, 131], [436, 131], [436, 124]], { p: measured, o: faded });
    s.arrow([[397, 131], [397, 142]], { p: measured, o: faded });
    s.box(366, 144, 64, 30, { fill: 'coral', label: say(data.loss, data.loss > 50 ? 1 : 2), size: 19, weight: 600, o: measured * faded, lit: word(1) });
    s.text(440, 159, 'loss', { mono: true, size: 17, anchor: 'start', o: measured });

    // the optimizer empties the buckets and turns the dials
    const busy = Math.max(T.show([1, 2], [1, 3]), T.show([1, 4], [2, 0]), T.show([2, 2], [2, 3]), T.show([2, 4], [3, 0])), opt = T.on(1, 2, 0.4) * T.off(3, 1, 0.3);
    s.box(318, 180, 224, 76, { o: opt, lit: busy, radius: 8 });
    s.text(430, 196, 'optimizer', { mono: true, size: 17, weight: 500, o: opt });
    s.arrow([[316, 206], [300, 206]], { width: 3, o: busy * opt });
    const sum = racing ? 0 : on(round.step, 0.3) * opt, move = value => `0.05 × ${say(Math.abs(value), 1)} = ${say(Math.abs(value) * 0.05, 2)} ${value < 0 ? 'up' : 'down'}`;
    s.text(430, 219, `w: ${move(data.gw)}`, { size: 17, o: sum }); s.text(430, 241, `b: ${move(data.gb)}`, { size: 17, o: sum });
    s.text(430, 226, 'empties the buckets', { size: 17, tone: 'soft', o: Math.max(T.show([1, 2], [1, 3]), T.show([2, 2], [2, 3], 0.15)) });
    s.text(318, 202, '3 seconds for each floor', { size: 19, weight: 500, anchor: 'start', o: T.on(3, 1, 0.4, 1.9) * (1 - five) });
    s.text(318, 230, '2 seconds for the doors', { size: 19, weight: 500, anchor: 'start', o: T.on(3, 1, 0.4, 3.6) * (1 - five) });
    // the five words, each with its line of code
    [['guess', 318, 184, 66], ['measure', 390, 184, 84], ['empty', 480, 184, 62], ['blame', 361, 221, 66], ['nudge', 433, 221, 66]].forEach(([said, x, y, wide], i) => s.box(x, y, wide, 31, { fill: word(i) > 0.5 ? 'amber' : 'white', label: said, size: 19, weight: 600, o: T.on(4, i + 1, 0.15) }));

    // the line of the model among the three rides
    const chart = T.on(0, 0);
    s.line([[PX(0), 262], [PX(0), PY(0)], [PX(4.75), PY(0)]], { o: chart });
    FLOORS.forEach(x => s.text(PX(x), 420, x, { size: 16, o: chart })); s.text(PX(3), 420, 'floors', { size: 16, tone: 'soft', o: chart });
    [5, 10, 15].forEach(y => { s.line([[PX(0) - 4, PY(y)], [PX(0), PY(y)]], { o: chart }); s.text(PX(0) - 9, PY(y), y, { size: 16, tone: 'soft', anchor: 'end', o: chart }); });
    s.text(PX(0) + 10, 266, 'seconds', { size: 16, tone: 'soft', anchor: 'start', o: chart });
    // the misses, which shrink while the line moves
    FLOORS.forEach((x, i) => { if (Math.abs(wl * x + bl - SECONDS[i]) > 0.15) s.line([[PX(x), PY(SECONDS[i])], [PX(x), PY(wl * x + bl)]], { tone: 'coral', width: 4, p: T.on(0, 2, 0.7, 0.3) }); });
    if (model > 0.01) s.raw(`<path d="M${PX(0)} ${PY(bl).toFixed(1)}L${PX(4.6)} ${PY(wl * 4.6 + bl).toFixed(1)}" stroke="${FILL.violet[1]}" stroke-width="4" stroke-linecap="round" opacity="${model}"/>`);
    s.text(PX(4.6) + 10, PY(0.5), 'what the model says', { anchor: 'start', size: 17, tone: 'violet', weight: 500, o: T.show([0, 1], [1, 1]) });
    s.text(PX(2) - 8, PY(12.6), 'three real rides', { size: 17, tone: 'blue', weight: 500, o: chart * T.off(1, 1, 0.3) });
    FLOORS.forEach((x, i) => {
      if (!racing) s.raw(`<circle cx="${PX(x)}" cy="${PY(wl * x + bl).toFixed(1)}" r="5" fill="${FILL.green[0]}" stroke="${FILL.green[1]}" stroke-width="1.5" opacity="${out.toFixed(2)}"/>`);
      s.raw(`<circle cx="${PX(x)}" cy="${PY(SECONDS[i]).toFixed(1)}" r="6.5" fill="${FILL.blue[0]}" stroke="${FILL.blue[1]}" stroke-width="2" opacity="${chart}"/>`);
    });

    // the logbook: one line for a round, with the dials before it and the loss they give
    const LOG = [1, 2, 10, 50, 200], book = T.on(1, 0, 0.4), cx = [346, 404, 456, 512];
    ['round', 'w', 'b', 'loss'].forEach((name, i) => s.text(cx[i], 276, name, { size: 16, mono: i > 0, tone: i ? 'ink' : 'soft', o: book }));
    s.line([[318, 290], [542, 290]], { o: book, width: 1.25 });
    LOG.forEach((k, i) => {
      const before = i ? LOG[i - 1] : 0, live = n > before && n < k, shown = n >= k ? k : n > before && i > 1 ? n : 0;
      if (!shown) return;
      const row = RUN[shown - 1], y = 306 + i * 26, final = i === 4 && race >= 1, now = shown === n && !(racing && race >= 1);
      if (now || final) s.raw(`<rect x="318" y="${y - 12}" width="224" height="24" rx="3" fill="${final ? FILL.green[0] : '#ffe24a'}" opacity="${book * (final ? 1 : 0.75)}"/>`);
      const done = racing || n > k ? 1 : on(slow[i].loss);
      [String(shown), say(final ? w : row.w, 2), say(final ? b : row.b, 2)].forEach((text, c) => s.text(cx[c], y, text, { size: 17, weight: final ? 600 : 400, tone: c ? 'ink' : 'soft', o: book }));
      s.text(cx[3], y, say(row.loss, row.loss > 50 ? 1 : 2), { size: 17, weight: final ? 600 : 400, tone: 'coral', o: book * done });
    });
  },
};
