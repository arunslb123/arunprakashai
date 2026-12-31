import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The five rounds of the loop, worked out with the same sums: three rides of 1, 2 and 4 floors that took 3, 6 and 12 seconds.
const FLOORS = [1, 2, 4], REAL = [3, 6, 12], mean = list => list.reduce((a, b) => a + b, 0) / list.length;
const ROUNDS = []; // what each round starts with and works out
for (let w = 2, i = 0; i < 5; i++) {
  const guess = FLOORS.map(x => w * x), error = guess.map((g, k) => g - REAL[k]), loss = mean(error.map(e => e * e)), slope = mean(error.map((e, k) => 2 * e * FLOORS[k]));
  ROUNDS.push({ w, guess, error, loss, slope, next: w - 0.05 * slope }); w = w - 0.05 * slope;
}
const lossAt = w => 7 * (w - 3) ** 2;
/** A number with a real minus and no zeros at its end. */
const short = (value, most = 4) => value.toFixed(most).replace('-', '−').replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');

export default {
  title: 'Gradient descent: five small steps downhill',
  alt: 'A ball stands on a bowl. The bowl is the loss for every setting of the dial, and its lowest place is at 3. The ball starts at 2, where the slope is minus 14. Five times the program works out the slope under the ball and turns the dial by 0.05 times the slope. The dial goes from 2 to 2.7, 2.91, 2.973, 2.9919 and 2.9976, and the loss from 7 to nearly 0.',
  code: `w = 2.0
for step in range(5):
    guess = w * floors
    error = guess - seconds
    loss = (error ** 2).mean()
    slope = (2 * error * floors).mean()
    w = w - 0.05 * slope
    print(f"loss {loss:.4f} new w {w:.4f}")`,
  steps: [
    { name: 'The start', lines: [[1], [], [], []], say: 'The dial starts at 2. | This bowl shows the loss at every setting. | The lowest place is at 3. | The program can’t see that. It only knows where it stands.' },
    { name: 'Round one', lines: [[2, 3], [4], [5], [6], [7], [7], [8]], say: 'Round one: it guesses 2, 4 and 8. | Each guess is too low, | and the loss is 7. | The slope here is {−14~minus 14}: it goes down to the right. | Take a small part of it: 0.05, the learning rate. | The slope is minus, so the dial goes up, to 2.7. | Print it.' },
    { name: 'Round two', lines: [[2, 3, 4, 5], [6], [7, 8]], say: 'Round two starts at 2.7. | The bowl is flatter here: the slope is {−4.2~minus 4.2}. | So this step is smaller. It ends at 2.91.' },
    { name: 'Rounds three to five', lines: [[2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8]], say: 'Look closer. It is nearly flat now, so round three is a tiny step. | Flatter still: round four. | And round five ends at 2.9976.' },
    { name: 'What happened', lines: [[], [], []], say: 'Nobody told the program about the 3. | It felt the slope and took a small step, five times. | That is gradient descent.' },
  ],
  poster: [1, 5],
  stage(s, T) {
    // when each round starts, has its guess, error, loss, slope and nudge, takes its step, and prints
    const rounds = [
      { begin: [1, 0, 0], guess: [1, 0, 0.8], error: [1, 1, 0], loss: [1, 2, 0], slope: [1, 3, 0.3], nudge: [1, 4, 0.8], move: [1, 5, 0.6], print: [1, 6, 0] },
      { begin: [2, 0, 0], guess: [2, 0, 0.3], error: [2, 0, 0.7], loss: [2, 0, 1.1], slope: [2, 1, 0.3], nudge: [2, 2, 0.2], move: [2, 2, 1.6], print: [2, 2, 3] },
      ...[0, 1, 2].map(cue => ({ begin: [3, cue, 0], guess: [3, cue, 0.2], error: [3, cue, 0.4], loss: [3, cue, 0.6], slope: [3, cue, 0.8], nudge: [3, cue, cue ? 1 : 1.6], move: [3, cue, cue ? 1.2 : 2.4], print: [3, cue, cue ? 1.9 : 3.3] })),
    ];
    const on = ([step, cue, late], seconds = 0.4) => T.on(step, cue, seconds, late);
    const now = rounds.findLastIndex(round => on(round.begin, 0.05) > 0), at = Math.max(0, now), r = rounds[at], n = ROUNDS[at], end = T.on(4, 0), busy = now < 0 ? 0 : 1 - end;
    const moved = now < 0 ? 0 : on(r.move, 0.8), w = lerp(n.w, n.next, moved), says = short(moved > 0.99 ? n.next : moved > 0 ? w : n.w, moved > 0 && moved <= 0.99 ? at + 1 : 4);

    // the bowl, and the ball that stands on it
    const MID = 180, GROUND = 250, PX = 122, PY = 21, X = value => MID + (value - 3) * PX, Y = value => GROUND - lossAt(value) * PY;
    const seen = T.on(0, 1), goal = T.on(0, 2), ours = lerp(1, 0.38, T.on(0, 3, 0.6)) * seen, lens = T.on(3, 0, 0.6) * T.off(4, 0, 0.5);
    const curve = (from, to) => Array.from({ length: 61 }, (_, i) => lerp(from, to, i / 60)).map(v => `${X(v).toFixed(1)} ${Y(v).toFixed(1)}`).join('L');
    s.raw(`<path d="M${curve(3 - 1.27, 3 + 1.27)}" fill="none" stroke="#4d5a86" stroke-width="3" opacity="${ours.toFixed(2)}"/>`);
    s.text(MID, 128, 'how high = how wrong', { size: 18, tone: 'soft', o: seen * Math.max(T.off(1, 5), T.on(4, 1)) });
    s.line([[20, GROUND], [334, GROUND]], { tone: '#8d9ac4' });
    s.text(346, GROUND, 'w', { mono: true, size: 19 });
    for (const v of [2, 3, 4]) {
      s.line([[X(v), GROUND - 5], [X(v), GROUND + 5]], { tone: v === 3 ? 'green' : '#8d9ac4', width: v === 3 ? 4 : 2, o: v === 3 ? lerp(0.2, 1, goal) : 1 });
      s.text(X(v), GROUND + 22, v, { size: 18, tone: v === 3 ? 'green' : 'soft', weight: v === 3 ? 600 : 400, o: v === 3 ? goal : 1 });
    }
    // All the program knows is the bit of ground under the ball, and how steep that is.
    const bx = X(w), by = Y(w), steep = (14 * (w - 3) * PY) / PX, felt = now < 0 ? 0 : on(r.slope) * (1 - on(r.move, 0.3)), long = 52 / Math.hypot(1, steep);
    s.line([[bx, by], [bx, GROUND]], { dash: true, tone: '#8369e0', o: seen });
    s.raw(`<path d="M${curve(w - 0.15, w + 0.15)}" fill="none" stroke="#14204a" stroke-width="4" stroke-linecap="round" opacity="${T.on(0, 3).toFixed(2)}"/>`);
    if (felt > 0 && at < 2) {
      const down = Math.min(long, (GROUND - 1 - by) / Math.max(0.01, -steep));
      s.raw(`<path d="M${(bx - long).toFixed(1)} ${(by + long * steep).toFixed(1)}L${(bx + down).toFixed(1)} ${(by - down * steep).toFixed(1)}" stroke="#dc6f57" stroke-width="7" stroke-linecap="round" opacity="${felt.toFixed(2)}"/>`);
      s.text(bx + 24, by - 40, 'slope', { anchor: 'start', size: 18, tone: 'coral', weight: 500, o: felt });
    }
    const rail = GROUND + (at ? 14 : -12); // in round two the ball is so low that the arrow has to go under the ground
    if (at < 2) s.arrow([[X(n.w), rail], [X(n.next) - 2, rail]], { tone: 'violet', width: 5, p: busy && on(r.nudge, 0.5), o: busy });
    s.raw(`<circle cx="${bx.toFixed(1)}" cy="${lerp(GROUND, by, seen).toFixed(1)}" r="11" fill="${FILL.violet[0]}" stroke="#14204a" stroke-width="2.5"/>`);
    const low = clamp((w - 2.7) / 0.21); // near the bottom the number stands above the ball, clear of the bowl
    s.text(bx + lerp(20, -20, low), lerp(GROUND, by, seen) - lerp(14, 26, low), says, { anchor: 'start', size: 20, weight: 600, tone: 'violet', o: at < 2 ? 1 : 0 });

    // From round three on we look through a lens. It makes everything bigger by the same factor, so that the ground looks as flat as it is.
    if (lens > 0.01) {
      const R = 84, LY = 104, FLOOR = 122, TIMES = [5, 20, 60], k = Math.max(0, at - 2), turn = at > 2 ? on(r.begin, 0.5) : 1, big = Math.exp(lerp(Math.log(TIMES[Math.max(0, k - 1)]), Math.log(TIMES[k]), turn));
      const lx = v => MID + (v - 3) * PX * big, ly = v => FLOOR - lossAt(v) * PY * big, tilt = (14 * (w - 3) * PY) / PX, feel = on(r.slope) * (1 - on(r.move, 0.3));
      s.line([[MID - 58, LY + 60], [bx - 9, GROUND - 14]], { tone: '#8d9ac4', o: lens }); s.line([[MID + 58, LY + 60], [bx + 9, GROUND - 14]], { tone: '#8d9ac4', o: lens });
      s.raw(`<clipPath id="lens"><circle cx="${MID}" cy="${LY}" r="${R}"/></clipPath><g opacity="${lens.toFixed(2)}"><circle cx="${MID}" cy="${LY}" r="${R}" fill="#fff"/><g clip-path="url(#lens)">`);
      s.raw(`<path d="M${Array.from({ length: 41 }, (_, i) => 3 + ((i / 20 - 1) * 90) / PX / big).map(v => `${lx(v).toFixed(1)} ${ly(v).toFixed(1)}`).join('L')}V${LY + R}H${MID - 90}Z" fill="#eef2fc" stroke="#4d5a86" stroke-width="3"/>`);
      s.line([[MID, FLOOR + 1], [MID, FLOOR + 12]], { tone: 'green', width: 4 });
      s.arrow([[lx(n.w), FLOOR + 19], [lx(n.next) - 2, FLOOR + 19]], { tone: 'violet', width: 5, p: on(r.nudge, 0.5) });
      s.raw(`<path d="M${lx(w) - 46} ${(ly(w) - 1 + 46 * tilt).toFixed(1)}L${lx(w) + 46} ${(ly(w) - 1 - 46 * tilt).toFixed(1)}" stroke="#dc6f57" stroke-width="6" stroke-linecap="round" opacity="${feel.toFixed(2)}"/>`);
      s.raw(`<circle cx="${lx(w).toFixed(1)}" cy="${ly(w).toFixed(1)}" r="11" fill="${FILL.violet[0]}" stroke="#14204a" stroke-width="2.5"/>`);
      s.text(MID + 14, FLOOR + 22, '3', { size: 18, weight: 600, tone: 'green' });
      s.raw(`</g><circle cx="${MID}" cy="${LY}" r="${R}" fill="none" stroke="#14204a" stroke-width="3"/></g>`);
      s.text(MID, LY - 54, `${TIMES[k]} times`, { size: 16, tone: 'soft', o: lens * (at > 2 ? on(r.begin, 0.3) : 1) }); s.text(MID, LY - 34, 'closer', { size: 16, tone: 'soft', o: lens });
      s.text(clamp(lx(w), MID - 48, MID), FLOOR - 26, says, { size: 20, weight: 600, tone: 'violet', o: lens });
    }

    // what each line works out, in the order of the lines
    const left = 372, cells = { w: 56, h: 32, size: 16, digits: at === 0 ? 0 : Math.min(2, at) }, quick = at > 1, there = part => (busy ? on(r[part]) * busy : 0);
    s.text(left, 24, 'guess', { mono: true, anchor: 'start', o: there('guess') }); s.list(left, 38, n.guess, { ...cells, fill: 'green', o: there('guess') });
    s.text(left, 86, 'error', { mono: true, anchor: 'start', o: there('error') }); s.list(left, 100, n.error, { ...cells, fill: 'coral', o: there('error') });
    s.text(left, 160, 'loss', { mono: true, anchor: 'start', o: there('loss') }); s.box(left + 66, 142, 102, 36, { fill: 'coral', label: short(n.loss), size: 20, o: there('loss') });
    s.text(left, 203, 'slope', { mono: true, anchor: 'start', o: there('slope') }); s.box(left + 66, 185, 102, 36, { fill: 'coral', label: short(n.slope), size: 20, o: there('slope'), lit: there('slope') * (1 - on(r.nudge)) });
    // the sums of line 7, with its signs: take 0.05 times the slope away from the dial
    s.text(left + 84, 246, `0.05 × (${short(n.slope)})${quick ? '' : ` = ${short(n.w - n.next)}`}`, { size: 17, weight: 500, o: there('nudge') });
    s.text(left + 84, 274, quick ? `= ${short(n.w - n.next)}` : `${short(n.w)} − (${short(n.w - n.next)}) = ${short(n.next)}`, { size: 18, weight: 600, tone: quick ? 'ink' : 'violet', o: quick ? there('nudge') : there('move') });

    // at the end: the five steps, one under the other
    const sum = T.on(4, 1);
    s.text(left, 34, 'the five steps', { anchor: 'start', size: 19, weight: 500, o: sum });
    s.text(left + 62, 66, 'slope', { anchor: 'end', size: 18, tone: 'soft', o: sum });
    s.text(left + 80, 66, 'step', { anchor: 'start', size: 18, tone: 'soft', o: sum });
    ROUNDS.forEach(({ w: from, next, slope }, i) => {
      const y = 98 + i * 34, here = T.on(4, 1, 0.3, 0.3 + i * 0.4), long = Math.max(2, (next - from) * 70), bar = left + 80;
      s.text(left + 62, y, short(slope), { anchor: 'end', size: 18, tone: 'coral', weight: 500, o: here });
      s.raw(`<rect x="${bar}" y="${y - 9}" width="${(long * here).toFixed(1)}" height="18" rx="2" fill="${FILL.violet[1]}" opacity="${here.toFixed(2)}"/>`);
      s.text(bar + long + 9, y, short(next - from), { anchor: 'start', size: 18, o: here });
    });

    // the dial, and what is printed
    knob(s, 68, 352, 28, w);
    s.text(68, 416, `w = ${says}`, { mono: true, size: 18, weight: 500 });
    const paper = T.on(1, 6);
    s.box(142, 304, 398, 122, { o: paper });
    s.text(526, 322, 'printed', { anchor: 'end', tone: 'soft', size: 17, o: paper });
    rounds.forEach((round, i) => s.text(156, 321 + i * 22, `loss ${ROUNDS[i].loss.toFixed(4)} new w ${ROUNDS[i].next.toFixed(4)}`, { mono: true, size: 17, anchor: 'start', o: on(round.print) }));
  },
};

/** A round dial with the settings 0 to 6, the one of the post's drawings. */
function knob(s, cx, cy, r, value, o = 1) {
  const turn = v => ((135 + v * 45) * Math.PI) / 180, on = (v, far) => [cx + Math.cos(turn(v)) * far, cy + Math.sin(turn(v)) * far], path = (a, b) => `M${a.map(v => v.toFixed(1)).join(' ')}L${b.map(v => v.toFixed(1)).join(' ')}`;
  s.group({ o }, () => {
    s.raw(`<path d="${[0, 1, 2, 3, 4, 5, 6].map(v => path(on(v, r + 3), on(v, r + 7))).join('')}" stroke="#14204a" stroke-width="1.25"/>`);
    for (const v of [0, 1, 2, 3, 4, 5, 6]) s.text(...on(v, r + 16), v, { size: 16, tone: 'soft' });
    s.raw(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${FILL.violet[0]}" stroke="${FILL.violet[1]}" stroke-width="1.25"/><circle cx="${cx}" cy="${cy}" r="${r * 0.62}" fill="#fff" fill-opacity=".55"/><path d="${path([cx, cy], on(value, r - 3))}" stroke="#14204a" stroke-width="3.5" stroke-linecap="round"/><circle cx="${cx}" cy="${cy}" r="4" fill="#14204a"/>`);
  });
}
