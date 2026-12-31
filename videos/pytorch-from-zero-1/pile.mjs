import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The first rides (1, 2 and 4 floors in 3, 6 and 12 seconds), w from 2, learning rate 0.05. The sums below are the ones the
// code does: the blame of a round is the mean of 2 × error × floors. They agree with `pile` in drawings.json to four decimals.
const FLOORS = [1, 2, 4], SECONDS = [3, 6, 12], mean = list => list.reduce((sum, value) => sum + value, 0) / list.length;
function train(clears, rounds = 12) {
  let w = 2, held = 0;
  return Array.from({ length: rounds }, () => {
    const guess = FLOORS.map(x => w * x), error = guess.map((value, i) => value - SECONDS[i]), loss = mean(error.map(e => e * e)), fresh = mean(error.map((e, i) => 2 * e * FLOORS[i])), before = w;
    held = clears ? fresh : held + fresh;
    w -= 0.05 * held;
    return { before, guess, loss, fresh, held, w };
  });
}
const LEFT = train(false), CLEAN = train(true);
const say = (value, digits) => value.toFixed(digits).replace('-', '−');
/** Blame, with its sign: −14, +8.54. In the fast rounds with one decimal. */
const blame = (value, digits = 2) => (Math.abs(value) < 0.005 ? '0.00' : (value > 0 ? '+' : '') + (digits === 2 ? String(Math.round(value * 100) / 100).replace('-', '−') : say(value, digits)));

// the chart below: one place for each round, and the height of the dial
const CX = i => 50 + i * 40, CY = w => 384 - (w - 1.75) * 46;
const BUCKET = { x: 392, y: 62, w: 116, h: 112 };

/** A round dial with the settings 0 to 6, as in the drawings of the post. The green mark is the right setting. */
function knob(s, cx, cy, r, value, o) {
  if (o < 0.01) return;
  const turn = v => ((135 + v * 45) * Math.PI) / 180, on = (v, far) => [cx + Math.cos(turn(v)) * far, cy + Math.sin(turn(v)) * far], path = (a, b) => `M${a.map(v => v.toFixed(1)).join(' ')}L${b.map(v => v.toFixed(1)).join(' ')}`;
  s.group({ o }, () => {
    s.raw(`<path d="${[0, 1, 2, 4, 5, 6].map(v => path(on(v, r + 3), on(v, r + 8))).join('')}" stroke="#14204a" stroke-width="1.25"/><path d="${path(on(3, r + 2), on(3, r + 12))}" stroke="${FILL.green[1]}" stroke-width="5"/>`);
    for (const v of [0, 1, 2, 3, 4, 5, 6]) s.text(...on(v, r + (v === 3 ? 23 : 19)), v, { size: 16, weight: v === 3 ? 600 : 400, tone: v === 3 ? 'green' : 'soft' });
    s.raw(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${FILL.violet[0]}" stroke="${FILL.violet[1]}" stroke-width="1.25"/><circle cx="${cx}" cy="${cy}" r="${r * 0.62}" fill="#fff" fill-opacity=".55"/><path d="${path([cx, cy], on(value, r - 3))}" stroke="#14204a" stroke-width="4" stroke-linecap="round"/><circle cx="${cx}" cy="${cy}" r="4.5" fill="#14204a"/>`);
  });
}

export default {
  title: 'The bucket that nobody empties',
  alt: 'A training loop adds the blame of each round to w.grad and never clears it. In round one minus 14 goes in, and the dial moves from 2 to 2.7. In round two minus 4.2 is added to the old minus 14, so the dial jumps past 3 to 3.61. In round three the new blame says turn down, but the old blame is stronger and the dial goes up to 4.09. The dial swings between about 2 and 4 forever. After round five it stands at 2.96 and the loss is 0.01, but it is only passing by. When the bucket is emptied before each backward, the dial comes to rest at 3.',
  code: `w = torch.tensor(2.0, requires_grad=True)
for step in range(12):
    guess = w * floors
    loss = ((guess - seconds) ** 2).mean()
    # w.grad = None is missing here
    loss.backward()
    with torch.no_grad():
        w -= 0.05 * w.grad
    print(f"{w:.2f}", end="  ")`,
  steps: [
    { name: 'One line is missing', rest: 0.2, lines: [[5], [1]], say: 'One line is missing here, and the dial w never comes to rest. Why? | It starts at 2 and should get to 3. Its blame bucket is empty.' },
    { name: 'Round one', rest: 0.2, lines: [[2, 3, 4], [6], [7, 8, 9]], say: 'Round one: the guesses are too low, and the loss is 7. | Backward drops the blame into the bucket: {−14~minus 14}. | Minus means turn up, so w goes to 2.7.' },
    { name: 'Round two', rest: 0.2, lines: [[2, 3, 4], [6], [5], [7, 8, 9]], say: 'Round two: the loss is small, | and so is the new blame, {−4.2~minus 4.2}. | But the old {−14~minus 14} is still there, so the bucket holds {−18.2~minus 18.2}. | So w jumps too far, to 3.61.' },
    { name: 'Round three', rest: 0.2, lines: [[2, 3, 4], [6], [7, 8, 9]], say: 'Now w is too high. | The new blame, {+8.5~plus 8.5}, says: turn down. | But the old blame is stronger, and w goes up again.' },
    { name: 'It never ends', rest: 0.2, lines: [[2, 3, 4, 6, 7, 8, 9], [3, 4], [6, 7, 8]], say: 'The dial swings around 3 forever. | After round five it stands at 2.96, and the loss is only 0.01. It looks right. | But it is only passing by. And no error appears.' },
    { name: 'Empty it first', lines: [[5], [5, 6, 7, 8, 9]], say: 'So empty the bucket here, before backward. | Then only fresh blame counts, and w rests at 3.' },
  ],
  poster: [3, 2],
  stage(s, T) {
    // when each round of the first run guesses, measures, drops its blame and nudges
    const slow = [
      { guess: [1, 0, 0.6], loss: [1, 0, 2.6], drop: [1, 1, 0.3], nudge: [1, 2, 1.1] },
      { guess: [2, 0, 0.3], loss: [2, 0, 1.2], drop: [2, 1, 0.3], nudge: [2, 3, 0.4] },
      { guess: [3, 0, 0.3], loss: [3, 0, 0.8], drop: [3, 1, 0.3], nudge: [3, 2, 1.1] },
    ], pace = 0.34;
    const fast = Array.from({ length: 9 }, (_, i) => ({ guess: [4, 0, 0.2 + i * pace], loss: [4, 0, 0.2 + i * pace], drop: [4, 0, 0.25 + i * pace], nudge: [4, 0, 0.32 + i * pace], fast: true }));
    const again = Array.from({ length: 12 }, (_, i) => { const t = i < 3 ? i * 0.75 : 2.25 + (i - 3) * 0.2; return { guess: [5, 1, t], loss: [5, 1, t], drop: [5, 1, t + 0.1], nudge: [5, 1, t + (i < 3 ? 0.35 : 0.12)], fast: true }; });
    const on = ([step, cue, late], seconds = 0.4) => T.on(step, cue, seconds, late), second = T.on(5, 0, 0.01, 1.2) > 0;
    // one look back: how things stood after round five, and what round six does with them
    const look = !second && T.on(4, 1, 0.01) > 0, sixth = [...slow, ...fast.slice(0, 2), { guess: [4, 1, 0], loss: [4, 1, 0.3], drop: [4, 2, 0.2], nudge: [4, 2, 0.9] }];
    const rounds = second ? again : look ? sixth : [...slow, ...fast], run = second ? CLEAN : LEFT, quick = round => (round.fast ? 0.18 : 0.8);
    const now = rounds.findLastIndex(({ guess }) => on(guess, 0.01) > 0), round = rounds[now], data = run[Math.max(0, now)];
    const turned = now < 0 ? 0 : on(round.nudge, quick(round)), w = now < 0 ? 2 : lerp(data.before, data.w, turned), tones = value => (value < 0 ? 'up' : 'down');

    // the question: a dial that never comes to rest
    const lead = T.off(0, 1, 0.3), PATH = [2, ...LEFT.map(({ w: v }) => v)], gone = clamp((T.t - T.time(0, 0) - 0.3) / 3.6) * 12, part = Math.min(11, Math.floor(gone)), swung = lerp(PATH[part], PATH[part + 1], gone - part);
    if (lead > 0.01) s.group({ o: lead }, () => {
      s.text(97, 24, 'the dial w', { size: 18, weight: 500 });
      knob(s, 97, 110, 36, swung, 1);
      s.line([[34, CY(3)], [540, CY(3)]], { tone: 'green', dash: true, width: 2.5 });
      s.text(26, CY(3), 3, { size: 17, weight: 600, tone: 'green', anchor: 'end' });
      const points = [...PATH.slice(0, part + 1).map((v, i) => [CX(i), CY(v)]), [lerp(CX(part), CX(part + 1), gone - part), CY(swung)]];
      s.raw(`<path d="M${points.map(point => point.map(v => v.toFixed(1)).join(' ')).join('L')}" fill="none" stroke="${FILL.coral[1]}" stroke-width="3" stroke-linejoin="round"/><circle cx="${points.at(-1)[0].toFixed(1)}" cy="${points.at(-1)[1].toFixed(1)}" r="8" fill="${FILL.coral[0]}" stroke="${FILL.coral[1]}" stroke-width="2"/>`);
      s.text(360, 112, 'it should\nstop at 3', { size: 26, weight: 500, tone: 'green', o: T.on(0, 0, 0.4, 0.8) });
    });

    // the dial
    const dial = T.on(0, 1, 0.5);
    s.text(97, 24, 'the dial w', { size: 18, weight: 500, o: dial });
    knob(s, 97, 110, 36, w, dial);
    s.box(62, 176, 70, 32, { fill: 'violet', label: say(w, 2), size: 20, o: dial, lit: now >= 0 && !round.fast ? on(round.nudge) * (rounds[now + 1] ? 1 - on(rounds[now + 1].guess) : 1) : 0 });

    // what the dial guesses, what the stopwatch said, and the loss
    const seen = T.on(1, 0, 0.4), fresh = now >= 0 ? on(round.guess, round.fast ? 0.1 : 0.4) : 0, stale = now >= 0 && !round.fast && rounds[now + 1] ? lerp(1, 0.3, turned) : 1;
    [['floors', 202], ['guess', 268], ['seconds', 338]].forEach(([name, x]) => s.text(x, 48, name, { mono: true, size: 16, o: seen }));
    FLOORS.forEach((x, i) => {
      s.box(186, 62 + i * 30, 32, 30, { fill: 'blue', label: x, size: 18, radius: 0, o: seen });
      s.box(237, 62 + i * 30, 62, 30, { fill: now < 0 || fresh < 0.5 ? 'white' : 'green', radius: 0, o: seen * stale });
      s.text(268, 77 + i * 30, now >= 0 ? say(data.guess[i], data.guess[i] % 1 ? (now > 1 ? 2 : 1) : 0) : '', { size: 18, weight: 500, o: fresh * stale });
      s.box(320, 62 + i * 30, 36, 30, { label: SECONDS[i], size: 18, radius: 0, o: seen });
    });
    const measured = now >= 0 ? on(round.loss, round.fast ? 0.1 : 0.4) : 0;
    s.text(227, 187, 'loss', { mono: true, size: 18, anchor: 'end', o: measured });
    s.box(237, 170, 62, 34, { fill: 'coral', label: say(data.loss, Math.abs(data.loss - 7) < 0.001 ? 0 : 2), size: 19, o: measured * stale });
    s.arrow([[268, 154], [268, 168]], { o: measured * stale });

    // the bucket, with what is in it
    const { x: bx, y: by, w: bw, h: bh } = BUCKET, there = T.on(0, 1, 0.5, 3), tip = second && now < 0 ? 0 : T.on(5, 0, 0.5, 0.5) * (second ? T.off(5, 0, 0.5, 1.5) : 1);
    const ground = by + bh - 32, tile = 76, tx = bx + 14;
    // blame comes back from the loss along the arrow, appears above the bucket and falls in
    const drop = (value, level, p, { name, o = 1, digits = 2, lit = 0 } = {}) => {
      if (p < 0.45 || o < 0.01) return;
      const y = ground - level * 32, fall = clamp((p - 0.6) / 0.4), yy = lerp(18, y, fall * fall), x = tx + 6, seen = o * clamp((p - 0.45) / 0.15), up = value < 0, ax = x + tile - 14;
      s.box(x, yy, tile, 28, { fill: 'coral', radius: 12, o: seen, lit });
      s.text(x + (Math.abs(value) < 0.005 ? 38 : 30), yy + 14, blame(value, digits), { size: 18, weight: 600, o: seen });
      if (Math.abs(value) >= 0.005) s.arrow(up ? [[ax, yy + 21], [ax, yy + 7]] : [[ax, yy + 7], [ax, yy + 21]], { tone: 'ink', width: 2.5, o: seen });
      if (name) s.text(bx + bw + 6, y + 14, name, { anchor: 'start', size: 17, weight: name === 'new' || lit > 0.5 ? 600 : 400, tone: name === 'new' || lit > 0.5 ? 'ink' : 'soft', o: fall > 0.98 ? o : 0 });
    };
    if (now >= 0 && now < 3 && !second) s.arrow([[302, 187], [377, 187], [377, 24], [tx, 24]], { tone: 'coral', width: 3, p: on(round.drop, 0.6), o: 1 - on([round.drop[0], round.drop[1], round.drop[2] + 1.5]) });
    s.group({ o: there }, () => {
      s.raw(`<g transform="translate(0 ${(-22 * tip).toFixed(1)}) rotate(${(tip * 180).toFixed(1)} ${bx + bw / 2} ${by + bh / 2})"><path d="M${bx} ${by}L${bx + 10} ${by + bh}L${bx + bw - 10} ${by + bh}L${bx + bw} ${by}" fill="#f4f6fd" stroke="#4d5a86" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/></g>`);
      const held = now < 0 ? undefined : data.held, dropped = now < 0 ? 0 : on(round.drop, round.fast ? 0.12 : 1.5);
      // in rounds two and three the old blame lights up when it is spoken of, and then the sum is shown
      const told = second ? undefined : [, { old: [2, 2, 0.2], sum: [2, 2, 2.7] }, { old: [3, 2, 0], sum: [3, 2, 0.5] }][now], glow = told ? on(told.old) * (rounds[now + 1] ? 1 - on(rounds[now + 1].guess, 0.3) : 1) : 0;
      if (!second && now >= 0 && now < 3) LEFT.slice(0, now + 1).forEach((past, i) => drop(past.fresh, i, i < now ? 1 : dropped, { name: now === 0 ? '' : i < now ? 'old' : 'new', lit: i < now ? glow : 0 }));
      // later all of it is one number
      if (now >= 3 || second) if (held !== undefined && !(tip > 0 && !second)) drop(dropped > (round.fast ? 0.5 : 0.985) || now === 0 ? held : run[now - 1].held, 0, now === 0 ? 1 : 1, { digits: second ? 2 : 1 });
      // what is poured out
      if (!second && tip > 0) { const p = T.on(5, 0, 0.7, 0.5); s.box(tx + 6, lerp(ground, 236, p), tile, 28, { fill: 'coral', radius: 12, label: blame(LEFT.at(-1).held, 1), size: 18, o: 1 - T.on(5, 0, 0.3, 0.95) }); }
      const total = now < 0 || (tip > 0 && !second) ? undefined : dropped > (round.fast ? 0.5 : 0.985) ? held : now && !second ? run[now - 1].held : undefined;
      s.text(bx + bw / 2, 194, 'w.grad', { mono: true, size: 18, weight: 500, o: 1 - (second ? 0 : T.on(5, 0, 0.3, 0.4)) });
      if (now < 0) s.text(bx + bw / 2, by + bh / 2 + 4, 'empty', { tone: 'soft', size: 18, o: (1 - tip) * (second ? 1 : T.off(1, 0, 0.3)) });
      const waits = told ? (total === held ? on(told.sum, 0.3) : 1 - on([round.drop[0], round.drop[1], round.drop[2] + 0.5], 0.4)) : 1;
      if (told) s.raw(`<rect x="${bx + bw / 2 - 59}" y="205" width="118" height="28" rx="3" fill="#ffe24a" opacity="${(on(told.sum, 0.3) * (1 - on(rounds[now].nudge, 0.4))).toFixed(2)}"/>`);
      if (total !== undefined) s.text(bx + bw / 2, 219, `holds ${blame(total, second || now < 3 ? 2 : 1)}`, { size: 19, weight: 600, tone: 'coral', o: waits });
    });

    // the nudge: what stands in the bucket turns the dial
    if (now >= 0 && now < 3 && !second) {
      const go = on(round.nudge, 0.7), stay = rounds[now + 1] ? 1 - on(rounds[now + 1].guess, 0.3) : 1;
      s.arrow([[392, 232], [97, 232], [97, 213]], { tone: 'violet', width: 3, p: go, o: stay });
      s.text(246, 250, `0.05 × ${say(Math.abs(data.held), data.held % 1 ? (now === 2 ? 2 : 1) : 0)} = ${say(Math.abs(data.held) * 0.05, now === 0 ? 1 : 2)} ${tones(data.held)}`, { size: 18, weight: 500, o: on(round.nudge, 0.4) * stay });
    }

    // the missing line
    const mend = T.on(5, 0, 0.4, 0.8);
    s.raw(`<rect x="176" y="219" width="172" height="32" rx="3" fill="#ffe24a" opacity="${mend}"/>`);
    s.text(262, 235, 'w.grad = None', { mono: true, size: 19, weight: 500, o: mend });

    // the chart of the dial, round after round
    const chart = T.on(0, 1, 0.5, 1.4), old = second ? 0.3 : 1;
    s.line([[34, CY(3)], [540, CY(3)]], { tone: 'green', dash: true, width: 2.5, o: chart });
    [2, 3, 4].forEach(v => s.text(26, CY(v), v, { size: 17, weight: v === 3 ? 600 : 400, tone: v === 3 ? 'green' : 'soft', anchor: 'end', o: chart }));
    const trail = (values, list, tone, o) => {
      const reached = list.map(({ nudge, fast }) => on(nudge, fast ? 0.18 : 0.8)), points = [[CX(0), CY(2)]];
      values.forEach(({ before, w: after }, i) => { if (reached[i] > 0) points.push([lerp(CX(i), CX(i + 1), reached[i]), CY(lerp(before, after, reached[i]))]); });
      s.raw(`<g opacity="${o}"><path d="M${points.map(p => p.map(v => v.toFixed(1)).join(' ')).join('L')}" fill="none" stroke="${tone[1]}" stroke-width="3" stroke-linejoin="round"/>${points.map(([x, y], i) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${i === points.length - 1 ? 7 : 5}" fill="${tone[0]}" stroke="${tone[1]}" stroke-width="1.5"/>`).join('')}</g>`);
      return reached;
    };
    if (chart > 0.01) {
      const first = trail(LEFT, second ? [] : [...slow, ...fast], FILL.coral, chart * (second ? 0 : 1));
      if (second) { s.raw(`<path d="M${[2, ...LEFT.map(({ w: v }) => v)].map((v, i) => `${CX(i)} ${CY(v).toFixed(1)}`).join('L')}" fill="none" stroke="${FILL.coral[1]}" stroke-width="2.5" opacity="${old}"/>`); }
      const next = second ? trail(CLEAN, again, FILL.violet, 1) : [], printed = second ? next : first;
      (second ? CLEAN : LEFT).forEach((past, i) => s.text(CX(i + 1), 406, say(past.w, 2), { size: 16, weight: !second && i === 4 && T.on(4, 1, 0.3) > 0.5 ? 700 : 400, o: printed[i] ?? 0 }));
      s.text(CX(0), 406, 'start', { size: 16, tone: 'soft' });
      s.text(280, 429, 'w, printed after each round', { size: 17, tone: 'soft', o: T.on(1, 2, 0.4, 1.6) });
      const ring = T.show([4, 1], [5, 0]);
      s.raw(`<circle cx="${CX(5)}" cy="${CY(LEFT[4].w).toFixed(1)}" r="${(26 - 12 * ring).toFixed(1)}" fill="none" stroke="${FILL.amber[1]}" stroke-width="4" opacity="${ring}"/>`);
      s.text(CX(5) + 18, CY(LEFT[4].w) - 20, 'loss 0.01', { size: 18, weight: 600, anchor: 'start', o: ring });
      s.arrow([[CX(5) + 13, CY(LEFT[4].w) + 5], [CX(6) + 8, CY(LEFT[5].w) - 8]], { tone: 'ink', width: 4, p: T.on(4, 2, 0.8, 0.9), o: ring });
    }
  },
};
