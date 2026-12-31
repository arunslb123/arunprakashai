import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The block `yesno`, worked out with the same sums: one neuron, six days, plain gradient descent with rate 0.5.
const DAYS = [1, 2, 3, 4, 5, 6], READY = [0, 0, 0, 1, 1, 1], squash = score => 1 / (1 + Math.exp(-score));
const mean = list => list.reduce((a, b) => a + b, 0) / list.length;
const penalty = (share, truth) => -Math.log(truth ? share : 1 - share);
const ROUNDS = []; // what each round starts with, and its blames
for (let w = -0.0074868, b = 0.5364436, i = 0; i <= 1000; i++) {
  const shares = DAYS.map(day => squash(w * day + b)), off = shares.map((share, k) => share - READY[k]);
  const round = { w, b, shares, loss: mean(shares.map((share, k) => penalty(share, READY[k]))), blameW: mean(off.map((o, k) => o * DAYS[k])), blameB: mean(off) };
  ROUNDS.push(round); w -= 0.5 * round.blameW; b -= 0.5 * round.blameB;
}
const write = (value, digits = 2) => value.toFixed(digits).replace('-', '−'), percent = share => `${Math.round(share * 100)}%`;

export default {
  title: 'A model learns yes or no',
  alt: 'Six days: the avocado was not ready on days 1, 2 and 3, and ready on days 4, 5 and 6. The model turns each day into a score, and the loss squashes the score into a share. At first the share is about 62% for every day, and the loss is 0.73. After 1,000 rounds the curve has the shape of an S: 0%, 1% and 19% for the first three days, 86%, 99% and 100% for the last three. The loss is 0.06, and all six days are right. For day three and a half the model says 54%.',
  code: `torch.manual_seed(0)
model = nn.Linear(1, 1)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.5)
for step in range(1000):
    scores = model(days)
    loss = loss_fn(scores, ready)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
with torch.inference_mode():
    shares = torch.sigmoid(model(days))`,
  steps: [
    { name: 'Six days', lines: [[], []], say: 'On days 1 to 3 the avocado was not ready. On days 4 to 6 it was. | What about day three and a half?' },
    { name: 'The model and its loss', lines: [[2], [3], [4, 5]], say: 'Line 2 makes the model, with a random weight and bias. | Line 3 picks the loss: how big is the surprise? | Lines 4 and 5 make the optimizer, the part that nudges.' },
    { name: 'Round one', lines: [[6, 7], [8], [8], [8], [9, 10], [11]], say: 'Line 7 turns each day into a score. | Line 8 squashes it into a share: how sure is it of a yes? | Day 1 got 63 percent for yes, but it was a no. So the truth got 37 percent, and the surprise is 0.99. | The mean of all six is the loss: 0.73. | Line 10 goes back and finds the two slopes, | and line 11 nudges the weight and bias the other way.' },
    { name: 'A thousand rounds', lines: [[6, 7, 8, 9, 10, 11], [6, 7, 8, 9, 10, 11]], say: 'The same lines run a thousand times. | The left side sinks, the right side climbs, and the loss falls to 0.06.' },
    { name: 'Ask the model', lines: [[12, 13], [], []], say: 'Line 13 squashes the scores into shares. | Over 50 percent means yes. Six of six. | And day three and a half? 54 percent. That is how a model says maybe.' },
  ],
  poster: [4, 2],
  stage(s, T) {
    const X = day => 120 + (day - 1) * 77, W = 46, LEFT = X(1) - W / 2, RIGHT = X(6) + W / 2, NAME = 14, top = 184, low = 298, Y = share => low - share * (low - top);
    // Which round it is. The first small move is drawn slowly, the other 999 rounds run by, slow at first and then faster.
    const moved = T.on(2, 5, 1.1, 0.5), since = (T.t - T.time(3, 0) - 0.5) / (T.time(4, 0) - T.time(3, 0) - 1.4), training = since > 0;
    const k = training ? 1 + Math.round(999 * clamp(since) ** 2.7) : 0;
    // The model that is drawn, and the round that its numbers belong to. After the move the numbers are old, so they are pale until the next round.
    const now = ROUNDS[k], w = training ? now.w : lerp(ROUNDS[0].w, ROUNDS[1].w, moved), b = training ? now.b : lerp(ROUNDS[0].b, ROUNDS[1].b, moved);
    const scores = DAYS.map(day => now.w * day + now.b), says = day => squash(w * day + b), old = training ? 1 : lerp(1, 0.28, moved);
    const settle = T.on(1, 0, 0.7), done = T.on(4, 0, 0.4), half = T.on(4, 2, 0.5), fade = lerp(1, 0.3, half), aside = i => (i === 2 || i === 3 ? 1 - half : fade), first = T.show([2, 2], [2, 3], 0.3);

    // the days that go in
    s.text(NAME, 20, 'days', { mono: true, anchor: 'start', o: settle });
    DAYS.forEach((day, i) => s.box(X(day) - W / 2, 4, W, 32, { fill: i ? 'blue' : first > 0.5 ? 'amber' : 'blue', label: day, o: settle * aside(i) }));

    // The model: one weight and one bias, the same for every day. Its parts make room for the blame that arrives.
    const M = 73, wake = T.on(1, 0, 0.5, 1.2), blamed = T.on(2, 4, 0.6, 1.5) * T.off(2, 5, 0.6, 1.2), used = T.off(2, 5, 0.3, 0.9), works = Math.max(T.show([2, 0], [2, 1], 0.3), T.show([2, 5], [3, 0], 0.3), training ? 1 - done : 0);
    s.text(NAME, M, 'model', { mono: true, anchor: 'start', o: settle });
    s.box(LEFT, M - 20, RIGHT - LEFT, 40, { fill: 'violet', o: settle, lit: works });
    let x = LEFT + lerp(68, 8, blamed);
    const part = (wide, draw) => { draw(x); x += wide; }, slot = (value, blame) => {
      part(76, at => s.box(at, M - 14, 72, 28, { label: write(value), size: 19, weight: 600, o: wake }));
      part(62 * blamed, at => { const o = blamed > 0.9 ? used : 0; s.box(at, M - 14, 58, 28, { fill: 'coral', label: write(blame), size: 17, o }); s.text(at + 29, M - 28, 'slope', { size: 16, weight: 500, tone: 'coral', o }); });
    };
    part(19, at => s.text(at + 6, M, 'w', { mono: true, size: 19, o: wake })); slot(w, ROUNDS[0].blameW);
    part(62, at => s.text(at + 29, M, '× day', { size: 19, o: wake })); part(26, at => s.text(at + 8, M, '+', { size: 20, o: wake }));
    part(19, at => s.text(at + 6, M, 'b', { mono: true, size: 19, o: wake })); slot(b, ROUNDS[0].blameB);

    // each day goes through it and comes out as a score
    const told = i => T.on(2, 0, 0.9, 0.4 + i * 0.13), landed = i => clamp((told(i) - 0.75) * 4);
    s.text(NAME, 122, 'scores', { mono: true, anchor: 'start', o: T.on(2, 0, 0.3, 0.6) });
    DAYS.forEach((day, i) => {
      const p = told(i);
      if (p > 0 && p < 1) s.box(X(day) - W / 2, lerp(4, 107, p), W, 30, { fill: 'blue', label: day, o: 1 - landed(i) });
      s.box(X(day) - W / 2, 107, W, 30, { label: write(scores[i]), size: 16, o: landed(i) * aside(i) * old, lit: T.show([4, 0], [4, 1], 0.4) });
    });

    // The chart of the shares, with what really happened as avocados. At the start it has the stage for itself.
    const chart = T.on(0, 0, 0.5), curve = T.on(2, 1, 0.9, 0.2), missing = 1 - done, big = lerp(2, 1.12, settle);
    s.group({ y: lerp(-22, 0, settle) }, () => {
      for (const y of [top, low]) s.line([[LEFT - 4, y], [RIGHT + 24, y]], { tone: '#aab6d8', o: chart });
      s.text(NAME, top, 'yes', { anchor: 'start', weight: 600, o: chart }); s.text(NAME, low, 'no', { anchor: 'start', weight: 600, o: chart });
      s.text(NAME, top - lerp(34, 22, settle), 'ready?', { anchor: 'start', tone: 'soft', o: chart * T.off(1, 0, 0.3) });
      s.text(89, top, '100%', { anchor: 'end', size: 16, tone: 'soft', o: curve }); s.text(89, low, '0%', { anchor: 'end', size: 16, tone: 'soft', o: curve });
      const middle = T.on(4, 1, 0.5);
      s.line([[LEFT - 4, Y(0.5)], [RIGHT + 24, Y(0.5)]], { dash: true, o: middle }); s.text(89, Y(0.5), '50%', { anchor: 'end', size: 16, tone: 'soft', o: middle });
      const names = T.off(1, 0, 0.3), when = i => (i < 3 ? 0.4 + i * 0.35 : 3.2 + (i - 3) * 0.3);
      s.text(NAME, low + 86, 'day', { anchor: 'start', size: 20, tone: 'soft', o: chart * names });
      DAYS.forEach((day, i) => {
        avocado(s, X(day), READY[i] ? top - 17 * big : low + 17 * big, READY[i], big, T.on(0, 0, 0.35, when(i)) * lerp(1, 0.4, half));
        s.text(X(day), low + 86, day, { size: 20, o: T.on(0, 0, 0.35, when(i)) * names });
      });
      s.box(X(3.5) - 22, low + 68, 44, 36, { fill: 'amber', label: '3½', size: 21, weight: 600, o: T.on(0, 1, 0.4, 0.8) * names });
      s.text(X(3.5), Y(0.5), '?', { size: 60, weight: 600, o: T.on(0, 1, 0.4, 0.8) * names });

      // The squash: every score falls to its place on the curve, which is its share. For the first line of the text and again in the last step.
      if (curve > 0) s.raw(`<path d="M${Array.from({ length: 91 }, (_, i) => 0.65 + (i / 90) * 5.95 * curve).map(day => `${X(day).toFixed(1)} ${Y(says(day)).toFixed(1)}`).join('L')}" fill="none" stroke="#8369e0" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>`);
      DAYS.forEach((day, i) => {
        const share = now.shares[i], again = T.on(4, 0, 0.8, 1.9 + i * 0.13), once = T.on(2, 1, 0.8, 0.4 + i * 0.13), fall = done > 0 ? again : once, red = (i ? T.on(2, 3, 0.4, 0.1 + i * 0.12) : T.on(2, 2, 0.6, 1.2)) * missing;
        s.line([[X(day), Y(share)], [X(day), READY[i] ? top : low]], { tone: '#dc6f57', width: 6, p: red, o: missing * old });
        s.line([[X(day), 137], [X(day), lerp(137, Y(share), fall)]], { tone: '#3fa58c', o: fall > 0 && fall < 1 ? 1 : 0 });
        s.raw(`<circle cx="${X(day)}" cy="${lerp(137, Y(share), fall).toFixed(1)}" r="7" fill="${FILL.green[0]}" stroke="#14204a" stroke-width="2" opacity="${(fall > 0 ? fade * old : 0).toFixed(2)}"/>`);
        if (!i) s.text(X(day) + 10, (top + Y(share)) / 2, `no: ${percent(1 - share)}`, { anchor: 'start', size: 16, weight: 600, tone: 'coral', o: T.on(2, 2, 0.4, 4.2) * T.off(2, 4, 0.4) });
        const high = clamp((share - 0.21) / 0.02), shown = T.on(2, 1, 0.3, 1.1 + i * 0.13) * missing * old;
        s.text(X(day) + 10, Y(share) + 13, percent(share), { anchor: 'start', size: 16, weight: 500, o: shown * high }); s.text(X(day) - 9, Y(share) - 18, percent(share), { size: 16, weight: 500, o: shown * (1 - high) });
      });
    });

    // day three and a half goes the same way
    if (half > 0) {
      const score = now.w * 3.5 + now.b, y = Y(squash(score)), amber = { tone: '#cfa32a', width: 4 }, mid = X(3.5);
      s.box(mid - 23, 2, 46, 36, { fill: 'amber', label: '3½', size: 21, weight: 600, o: half });
      s.line([[mid, 38], [mid, 53]], { ...amber, p: T.on(4, 2, 0.3, 0.5) }); s.line([[mid, 93], [mid, 105]], { ...amber, p: T.on(4, 2, 0.3, 0.8) });
      s.box(mid - 25, 105, 50, 34, { fill: 'amber', label: write(score), size: 18, weight: 500, o: T.on(4, 2, 0.3, 0.9) });
      s.line([[mid, 139], [mid, y - 10]], { ...amber, p: T.on(4, 2, 0.6, 1.2) });
      s.raw(`<circle cx="${mid}" cy="${y.toFixed(1)}" r="10" fill="${FILL.amber[0]}" stroke="#14204a" stroke-width="2.5" opacity="${T.on(4, 2, 0.2, 1.7).toFixed(2)}"/>`);
      s.text(mid - 16, y - 26, percent(squash(score)), { anchor: 'end', size: 32, weight: 600, o: T.on(4, 2, 0.4, 1.8) });
    }

    // How large each surprise is, and their mean. The places are there as soon as the loss is chosen.
    const R = 346, L = 390, ground = T.on(1, 1) * missing, gather = T.on(2, 3, 0.6, 1.2), filled = i => (i ? T.on(2, 3, 0.4, 0.4 + i * 0.13) : T.on(2, 2, 0.4, 6.4));
    s.text(NAME, R + 15, 'surprise', { anchor: 'start', size: 17, o: ground });
    s.text(NAME, L + 22, 'loss', { mono: true, anchor: 'start', o: ground });
    DAYS.forEach((day, i) => {
      s.box(X(day) - W / 2, R, W, 30, { dash: true, o: ground * (1 - filled(i)) });
      s.box(X(day) - W / 2, R, W, 30, { fill: 'coral', label: write(penalty(now.shares[i], READY[i])), size: 16, o: filled(i) * missing * old });
    });
    s.box(LEFT, L + 4, 72, 36, { dash: true, o: ground * (1 - gather) });
    s.line([[LEFT, R + 38], [RIGHT, R + 38]], { tone: '#dc6f57', p: gather, o: missing });
    s.box(LEFT, L + 4, 72, 36, { fill: 'coral', label: write(now.loss), size: 22, weight: 600, o: gather * missing * old, lit: T.show([2, 3], [2, 4], 0.3) });
    s.bar(LEFT + 86, L + 13, 206, 18, now.loss / ROUNDS[0].loss, { fill: 'coral', o: gather * missing * old });
    s.text(RIGHT, L + 22, `round ${Math.min(1000, k + 1).toLocaleString('en')}`, { anchor: 'end', size: 19, weight: 500, o: T.on(2, 0, 0.4) * missing });
    // the blame travels back to the model
    s.arrow([[RIGHT + 4, R + 15], [553, R + 15], [553, M], [RIGHT + 6, M]], { tone: '#dc6f57', width: 5, p: T.on(2, 4, 1.3, 0.2), o: T.off(2, 5, 0.3) });

    // the answers
    s.text(NAME, R + 15, 'shares', { mono: true, anchor: 'start', o: T.on(4, 0, 0.4, 2.4) });
    DAYS.forEach((day, i) => {
      s.box(X(day) - W / 2, R, W, 30, { fill: 'green', label: percent(now.shares[i]), size: 16, o: T.on(4, 0, 0.4, 2.7 + i * 0.13) * fade });
      s.mark(X(day), L + 20, true, { o: T.on(4, 1, 0.3, 1.8 + i * 0.12) * fade });
    });
  },
};

/** An avocado about 26 high, the one of the figures of the post. A ready one is green. */
function avocado(s, x, y, ready, scale = 1, o = 1) {
  if (o < 0.01) return;
  s.raw(`<g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${scale.toFixed(2)})" opacity="${o.toFixed(2)}" stroke="#14204a" stroke-width="1.3"><path d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z" fill="${ready ? FILL.green[0] : '#fff'}"/><circle cy="4.5" r="3.8" fill="${ready ? '#14204a' : '#fff'}"/></g>`);
}
