import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The scores are made up, the rest is what the ten lines work out: e³, e¹ and e⁰, each divided by their sum, and −log of a share.
const KINDS = ['Adelie', 'Chinstrap', 'Gentoo'], SCORES = [3, 1, 0], POWERS = SCORES.map(Math.exp), SUM = POWERS.reduce((a, b) => a + b), SHARES = POWERS.map(power => power / SUM);
const INK = '#14204a', percent = share => `${(share * 100).toFixed(1)}%`, r1 = value => value.toFixed(1);

/** The head of a penguin, about 60 wide and 60 high. Each kind has its own mark: a white ring around the eye, a strap under the chin, a white patch over the eye. */
function head(s, kind, x, y, scale = 1, o = 1) {
  const all = 'M8 60C8 47 13 43 13 33C11 17 20 6 33 6C45 6 51 14 51 24C51 33 45 38 45 45C46 51 51 54 52 60Z', front = 'M27 60C27 50 32 43 40 40.5C43 40 45 40.5 45 45C46 51 51 54 52 60Z';
  const dark = `<path d="${all}" fill="${INK}" stroke="${INK}" stroke-width="1.2"/><path d="${front}" fill="#fff"/>`;
  const look = [
    `${dark}<path d="M50 19L62 23.5C61 26.5 56 28 49.5 28Z" fill="#8a4a2f"/><circle cx="39" cy="20" r="5" fill="#fff"/><circle cx="39.5" cy="20" r="2.7" fill="${INK}"/>`,
    `<path d="${all}" fill="#fff" stroke="${INK}" stroke-width="1.2"/><path d="M8 60C8 47 13 43 13 33C11 17 20 6 33 6C43 6 49 11 50.5 19C44 14 36 14 30 19C24 24 22 34 21 42C20 49 20 55 21 60Z" fill="${INK}"/><path d="M50 19L62 23.5C61 26.5 56 28 49.5 28Z" fill="${INK}"/><circle cx="40" cy="21" r="2.7" fill="${INK}"/><path d="M22 34C28 40 38 41 48 34" fill="none" stroke="${INK}" stroke-width="2.4" stroke-linecap="round"/>`,
    `${dark}<path d="M50 19L63 23.5C62 26.5 56 28 49.5 28Z" fill="#dc6f57"/><path d="M23 9C29 5.5 34 8 36 12C38 15 41 15 43 17C44 20 41 21 38 19.5C33 18 27 16 23 9Z" fill="#fff"/><circle cx="41" cy="21.5" r="3.3" fill="#fff"/><circle cx="41.3" cy="21.5" r="2.2" fill="${INK}"/>`,
  ][kind];
  if (o > 0.01) s.raw(`<g transform="translate(${r1(x)} ${r1(y)}) scale(${scale.toFixed(3)})" opacity="${o.toFixed(2)}">${look}</g>`);
}

export default {
  title: 'Softmax: three scores become three shares',
  alt: 'A model gives three kinds of penguin the scores 3, 1 and 0. On the curve of e to the power of the score, every step to the right makes a number 2.7 times bigger: 1, 2.7, and 20.1 for the score 3. The three numbers are piled up, 23.8 in all, and this pile is 100 percent, so the shares are 84.4, 11.4 and 4.2 percent. The bird is an Adelie, which got 84.4 percent, so the loss is small, 0.17. With 4.2 percent for the truth it would be 3.17. PyTorch’s cross-entropy loss does all of this from the raw scores.',
  code: `scores = torch.tensor([3., 1., 0.])
powers = torch.exp(scores)
shares = powers / powers.sum()
print(powers)
print(shares)
print(torch.softmax(scores, dim=0))

truth = torch.tensor(0)
print(-torch.log(shares[truth]))
print(nn.CrossEntropyLoss()(scores, truth))`,
  steps: [
    { name: 'Three scores', rest: 0.25, lines: [[], [1], []], say: 'Which kind of penguin is this? | The model gives each kind a score: 3, 1 and 0. | How sure is that? We want shares that add up to 100 percent.' },
    { name: 'Powers of e', rest: 0.25, lines: [[2], [2], [2], [2], [2]], say: 'Line 2 takes e, about 2.7, to the power of each score. | A score of 0 gives 1. | One step to the right makes it 2.7 times as big. | After three steps it is 20. | To the left it gets tiny, but never 0. So no share is negative.' },
    { name: 'One pile', rest: 0.25, lines: [[3], [3], [6]], say: 'Line 3 puts all three on one pile. | Call the pile 100 percent, and the parts are 84.4, 11.4 and 4.2. | Line 6 does both at once: softmax.' },
    { name: 'The loss', rest: 0.25, lines: [[8], [9], [9]], say: 'The bird is an {Adelie~Adailey}, number 0 in the list. | So the loss looks only at that share. For 84.4 percent it is 0.17. | For 4.2 percent it would be 3.17.' },
    { name: 'All in one line', rest: 0.15, lines: [[10], []], say: 'Line 10 does it all, from the raw scores. | Softmax turns scores into shares, and the loss asks how much the truth got.' },
  ],
  poster: [2, 1],
  stage(s, T) {
    // ---- left: the lists of the code, one column for each kind
    const CX = [121, 197, 273], W = 70, cell = (i, y, label, fill, o = 1, lit = 0) => s.box(CX[i] - W / 2, y, W, 36, { fill, label, size: 20, weight: 500, radius: 2, o, lit });
    const Y = { scores: 100, powers: 164, shares: 228 }, given = i => T.on(0, 1, 0.4, 2.2 + i * 0.45), made = [T.on(1, 3, 0.3, 1.8), T.on(1, 2, 0.3, 2.4), T.on(1, 1, 0.3, 1.6)];
    const share = T.on(2, 1, 0.8, 0.9), told = T.on(3, 0, 0.4, 1.6), other = T.on(3, 2, 0.4, 0.2) * T.off(4, 0, 0.3);
    KINDS.forEach((name, i) => {
      const o = T.on(0, 1, 0.4, 0.4 + i * 0.35);
      head(s, i, CX[i] - 28, 12, 0.92, o);
      s.text(CX[i], 80, name, { size: 16, weight: 500, o });
    });
    s.box(CX[0] - 35, 8, 70, 82, { fill: 'none', radius: 6, lit: told, o: told });
    s.text(12, Y.scores + 18, 'scores', { mono: true, size: 17, anchor: 'start', o: T.on(0, 1, 0.4, 2) });
    const both = T.show([2, 2], [3, 0]), inOne = T.on(4, 0, 0.4);
    SCORES.forEach((score, i) => cell(i, Y.scores, score, 'violet', given(i)));
    s.text(12, Y.powers + 18, 'powers', { mono: true, size: 17, anchor: 'start', o: T.on(1, 0) });
    s.text(CX[1], Y.powers - 14, 'e to the power of each', { size: 16, tone: 'soft', o: T.on(1, 0, 0.4, 0.6) });
    POWERS.forEach((power, i) => { cell(i, Y.powers, '', 'white', T.on(1, 0) * 0.5 * (1 - made[i])); cell(i, Y.powers, r1(power), 'amber', made[i]); });
    s.text(12, Y.shares + 18, 'shares', { mono: true, size: 17, anchor: 'start', o: T.on(2, 1) });
    s.text(CX[1], Y.shares - 14, 'each divided by 23.8', { size: 16, tone: 'soft', o: T.on(2, 1) });
    const spoken = i => T.on(2, 1, 0.4, [2.7, 4.2, 5.4][i]);
    SHARES.forEach((part, i) => cell(i, Y.shares, percent(part), 'green', spoken(i)));
    s.box(CX[0] - 41, Y.scores - 5, 234, Y.shares + 46 - Y.scores, { fill: 'none', radius: 6, lit: both, o: both });

    // the truth is a place in the list
    [0, 1, 2].forEach(i => s.text(CX[i], Y.shares + 53, i, { mono: true, size: 17, weight: i ? 400 : 600, tone: i ? 'soft' : 'ink', o: T.on(3, 0, 0.4, 1.6) }));
    s.text(12, 318, 'truth', { mono: true, size: 17, anchor: 'start', o: T.on(3, 0, 0.4, 2.2) });
    s.box(CX[0] - 18, 300, 36, 36, { fill: 'green', label: '0', size: 20, weight: 600, radius: 2, o: T.on(3, 0, 0.4, 2.2) });
    s.box(CX[0] - 35, Y.shares, W, 36, { fill: 'none', radius: 2, lit: T.show([3, 1], [3, 2]), o: T.show([3, 1], [3, 2]) });
    s.box(CX[2] - 35, Y.shares, W, 36, { fill: 'none', radius: 2, lit: other, o: other });
    s.text(12, 378, 'loss', { size: 18, anchor: 'start', o: T.on(3, 1, 0.4, 1) });
    const small = T.on(3, 1, 0.4, 5);
    cell(0, 360, '0.17', 'coral', small);
    cell(2, 360, '3.17', 'coral', T.on(3, 2, 0.4, 1.9) * other);
    s.text(CX[2] + 35, 414, 'if it were a Gentoo', { size: 16, tone: 'soft', anchor: 'end', o: T.on(3, 2, 0.4, 0.8) * other });

    // ---- right: first the bird
    const bird = T.off(1, 0, 0.4);
    const aside = T.on(0, 1, 0.6), BX = lerp(190, 346, aside);
    head(s, 0, BX, 96, 3.1, bird * T.on(0, 0, 0.3));
    s.text(BX + 90, 330, T.on(0, 2, 0.2) > 0.5 ? 'how sure?' : 'which kind?', { size: 24, weight: 600, o: bird * T.on(0, 0) });

    // the curve of e to the power of x. One step to the right is × 2.7
    const curve = T.on(1, 0, 0.5, 0.5) * T.off(2, 0, 0.5, 0.4), base = 390, U = 14.2, PX = x => 416 + x * 38, PY = value => base - value * U, axis = T.on(1, 0, 0.5, 0.5);
    s.line([[lerp(20, 326, T.on(2, 0, 0.6, 0.3)), base], [548, base]], { o: axis * T.off(3, 0, 0.3) });
    const landed = x => { const i = SCORES.indexOf(x); return i < 0 ? 0 : T.on(...[[1, 3], [1, 2], [1, 1]][i], 0.2, 0.6); };
    for (let x = -10; x <= 3; x++) s.text(PX(x), base + 18, String(x).replace('-', '−'), { size: 17, tone: SCORES.includes(x) ? 'violet' : 'soft', weight: SCORES.includes(x) ? 600 : 400, o: curve * (1 - landed(x)) });
    s.text(PX(-10) - 10, base + 41, 'the score', { size: 17, tone: 'soft', anchor: 'start', o: curve });
    const left = T.on(1, 4, 0.8, 0.2);
    if (curve > 0.01) {
      const drawn = T.on(1, 0, 1.8, 0.9), end = lerp(-10.4, 3.04, drawn), points = [];
      for (let x = -10.4; x <= end; x += 0.05) points.push(`${r1(PX(x))} ${r1(PY(Math.exp(x)))}`);
      s.raw(`<path d="M${points.join('L')}" fill="none" stroke="${INK}" stroke-width="2.5" stroke-linecap="round" opacity="${(curve * 0.9).toFixed(2)}"/>`);
      if (left > 0.02) s.raw(`<path d="M${points.filter((_, i) => i < 10.05 / 0.05 && i > 10.05 / 0.05 * (1 - left)).join('L')}" fill="none" stroke="${FILL.amber[1]}" stroke-width="6" stroke-linecap="round" opacity="${(curve * left).toFixed(2)}"/>`);
    }
    // every score goes to its place on the line, and a bar grows from there up to the curve
    const steps = [[1, 3], [1, 2], [1, 1]], grow = [T.on(1, 3, 0.6, 0.8), T.on(1, 2, 0.8, 1), T.on(1, 1, 0.5, 0.6)];
    const together = T.on(2, 0, 1.1, 0.5), whole = T.on(2, 1, 0.8, 0.2), PILE = 420, below = [0, POWERS[0], POWERS[0] + POWERS[1]], gone = T.off(3, 0, 0.4);
    const passing = T.on(1, 3, 0.4, 0.4) * T.off(2, 0, 0.3);
    s.raw(`<rect x="${PX(2) - 13}" y="${r1(PY(Math.exp(2) * passing))}" width="26" height="${r1(Math.exp(2) * U * passing)}" fill="#fff" stroke="#aab6d8" stroke-dasharray="5 4" opacity="${passing.toFixed(2)}"/>`);
    s.text(PX(2) - 19, PY(7.39), '7.4', { size: 17, tone: 'soft', anchor: 'end', o: T.on(1, 4, 0.3, 0.2) * T.off(2, 0, 0.3) });
    SCORES.forEach((score, i) => {
      const [step, cue] = steps[i], fly = T.on(step, cue, 0.8), w = lerp(26, 74, together), x = lerp(PX(score) - 13, PILE, together), y = PY(POWERS[i] * grow[i]) - below[i] * U * together, h = POWERS[i] * U * grow[i];
      if (h > 0.2) {
        s.raw(`<g opacity="${gone.toFixed(2)}"><rect x="${r1(x)}" y="${r1(y)}" width="${r1(w)}" height="${r1(h)}" fill="${FILL.amber[0]}" stroke="${FILL.amber[1]}" stroke-width="1.25"/><rect x="${r1(x)}" y="${r1(y)}" width="${r1(w)}" height="${r1(h)}" fill="${FILL.green[0]}" stroke="${FILL.green[1]}" stroke-width="1.25" opacity="${whole.toFixed(2)}"/></g>`);
      }
      s.box(lerp(CX[i] - W / 2, PX(score) - 14, fly), lerp(Y.scores, base + 4, fly), lerp(W, 28, fly), lerp(36, 27, fly), { fill: 'violet', label: score, size: lerp(20, 17, fly), weight: 600, radius: 2, o: fly > 0 ? T.off(2, 0, 0.3) : 0 });
      // the height of the bar is the number for the list
      const back = made[i], from = [PX(score) - 40, PY(POWERS[i]) - 2], lifted = T.on(step, cue, 0.2, [1.3, 1.7, 1][i]), move = T.on(step, cue, 0.5, [1.4, 2, 1.2][i]);
      if (move < 1) s.box(lerp(from[0] - 26, CX[i] - W / 2, move), lerp(from[1] - 15, Y.powers, move), lerp(52, W, move), lerp(30, 36, move), { fill: 'amber', label: r1(POWERS[i]), size: 19, weight: 500, radius: 2, o: lifted });
    });
    // × 2.7 for each step
    [0, 1, 2].forEach(x => {
      const p = x === 0 ? T.on(1, 2, 0.5, 0.6) : T.on(1, 3, 0.4, x === 1 ? 0.3 : 0.8), y0 = PY(Math.exp(x)), y1 = PY(Math.exp(x + 1)), o = curve * T.off(1, 4, 0.3);
      s.arrow([[PX(x), y0 - 5], [PX(x), y1 - 5], [PX(x + 1) - 15, y1 - 5]], { p, o, tone: 'soft', width: 2 });
      s.text(PX(x) - 8, (y0 + y1) / 2 - 6, '× 2.7', { size: 17, weight: 600, anchor: 'end', o: x === 0 ? p * o : p * o });
    });
    // far to the left: a score of −4
    const far = T.on(1, 4, 0.4, 1) * T.off(2, 0, 0.3);
    s.arrow([[PX(-4), base - 44], [PX(-4), base - 12]], { tone: 'amber', p: T.on(1, 4, 0.4, 1), o: T.off(2, 0, 0.3) });
    s.text(PX(-4), base - 59, 'a score of −4 gives 0.02', { size: 18, weight: 600, tone: 'amber', o: far });
    s.box(PX(-4) - 15, base + 5, 30, 27, { fill: 'none', radius: 2, lit: far, o: far });

    // the pile
    const pile = T.on(2, 0, 0.5, 1.4) * gone;
    s.text(PILE, PY(SUM) - 20, whole > 0.5 ? '100%' : 'together 23.8', { size: 20, weight: 600, anchor: 'start', tone: whole > 0.5 ? 'green' : 'ink', o: pile });
    KINDS.forEach((_, i) => {
      const middle = PY(below[i] + POWERS[i] / 2) + [0, 5, -5][i];
      head(s, i, PILE - 48, middle - 18, 0.55, pile);
      s.text(PILE + 82, middle, spoken(i) > 0.5 ? percent(SHARES[i]) : r1(POWERS[i]), { size: 19, weight: 600, anchor: 'start', o: pile });
    });

    // ---- right: the penalty, minus the logarithm of the share of the truth
    const loss = T.on(3, 0, 0.5, 0.6) * T.off(4, 0, 0.4), LX = share => 350 + share * 180, LY = value => base - value * 72;
    if (loss > 0.01) {
      const points = [];
      for (let p = 0.011; p <= 1.0001; p = Math.min(p * 1.04, p + 0.02)) points.push(`${r1(LX(p))} ${r1(LY(-Math.log(p)))}`);
      s.raw(`<g opacity="${loss.toFixed(2)}" fill="none"><path d="M350 52L350 ${base}L544 ${base}" stroke="#4d5a86" stroke-width="2"/><path d="M${points.join('L')}" stroke="${FILL.coral[1]}" stroke-width="3"/></g>`);
      [0, 0.5, 1].forEach(share => s.text(LX(share), base + 17, `${share * 100}%`, { size: 16, tone: 'soft', o: loss }));
      s.text(446, base + 37, 'share of the truth', { size: 17, tone: 'soft', o: loss });
      [1, 2, 3, 4].forEach(value => { s.line([[345, LY(value)], [350, LY(value)]], { o: loss }); s.text(340, LY(value), value, { size: 16, tone: 'soft', anchor: 'end', o: loss }); });
      s.text(362, 40, 'loss', { size: 18, weight: 600, anchor: 'start', o: loss });
      s.text(546, 200, '−log(share)', { size: 17, mono: true, anchor: 'end', o: loss });
      const came = T.on(3, 1, 0.8, 2.7), slide = T.on(3, 2, 1.4, 0.1), p = Math.exp(lerp(Math.log(SHARES[0]), Math.log(SHARES[2]), slide)), up = T.on(3, 1, 0.6, 4.4);
      if (came > 0) {
        const [x, y] = [lerp(CX[0], LX(SHARES[0]), came), lerp(Y.shares + 18, base, came)];
        if (up < 1) s.raw(`<circle cx="${r1(x)}" cy="${r1(y - (y - LY(0.17)) * up)}" r="8" fill="${FILL.green[0]}" stroke="${INK}" stroke-width="2"/>`);
        if (up > 0) {
          s.line([[LX(p), base], [LX(p), LY(-Math.log(p))]], { tone: 'coral', width: 3 });
          s.raw(`<circle cx="${r1(LX(p))}" cy="${r1(LY(-Math.log(p)))}" r="8" fill="${FILL.coral[0]}" stroke="${INK}" stroke-width="2"/>`);
          s.text(LX(p) + (slide > 0 ? lerp(-20, 15, clamp(slide * 5)) : -20), LY(-Math.log(p)) - lerp(24, 8, clamp(slide * 5)), (-Math.log(p)).toFixed(2), { size: 21, weight: 600, tone: 'coral', anchor: 'start', o: up });
        }
      }
    }

    // ---- right: one line of code that does it all
    if (inOne > 0) {
      const fly = T.on(4, 0, 0.7, 1.5), through = T.on(4, 0, 0.4, 2.3), out = T.on(4, 0, 0.4, 2.8);
      s.box(326, 150, 220, 150, { fill: 'white', radius: 8, o: T.on(4, 0, 0.4, 0.4), lit: T.show([4, 0], [4, 1]) * 0.9 });
      s.text(436, 172, 'CrossEntropyLoss', { mono: true, size: 18, weight: 600, o: T.on(4, 0, 0.4, 0.4) });
      // small pictures of its two parts: the pile and the penalty
      const parts = T.on(4, 0, 0.5, 0.8), top = 196, high = 66;
      s.group({ o: parts }, () => {
        let y = top + high;
        SHARES.forEach(part => { y -= part * high; s.raw(`<rect x="358" y="${r1(y)}" width="34" height="${r1(part * high)}" fill="${FILL.green[0]}" stroke="${FILL.green[1]}"/>`); });
        s.arrow([[402, top + 36], [428, top + 36]]);
        const small = []; for (let p = 0.012; p <= 1; p += 0.02) small.push(`${r1(442 + p * 74)} ${r1(top + high + Math.log(p) * 15)}`);
        s.raw(`<path d="M442 ${top - 2}V${top + high}H520" fill="none" stroke="#4d5a86" stroke-width="1.5"/><path d="M${small.join('L')}" fill="none" stroke="${FILL.coral[1]}" stroke-width="2.5"/><circle cx="${r1(442 + SHARES[0] * 74)}" cy="${r1(top + high + Math.log(SHARES[0]) * 15)}" r="5" fill="${FILL.coral[0]}" stroke="${INK}" stroke-width="1.5"/>`);
        const first = T.on(4, 1, 0.3) * T.off(4, 1, 0.3, 2.4), second = T.on(4, 1, 0.3, 2.5);
        s.box(340, 187, 74, 107, { fill: 'none', radius: 5, lit: first, o: first }); s.box(432, 187, 98, 107, { fill: 'none', radius: 5, lit: second, o: second });
        s.text(375, 281, 'softmax', { size: 17, weight: 600, tone: 'green' }); s.text(481, 281, '−log', { size: 17, weight: 600, tone: 'coral' });
      });
      SCORES.forEach((score, i) => s.box(lerp(CX[i] - 35, 332 + i * 44, fly), lerp(Y.scores, 62, fly), lerp(W, 42, fly), 36, { fill: 'violet', label: score, size: 20, weight: 500, radius: 2, o: T.on(4, 0, 0.2, 1.4) }));
      s.box(lerp(CX[0] - 18, 496, fly), lerp(300, 62, fly), 36, 36, { fill: 'green', label: '0', size: 20, weight: 600, radius: 2, o: T.on(4, 0, 0.2, 1.4) });
      s.text(395, 44, 'scores', { mono: true, size: 17, o: fly }); s.text(514, 44, 'truth', { mono: true, size: 17, o: fly });
      s.arrow([[395, 104], [395, 144]], { p: through }); s.arrow([[514, 104], [514, 144]], { p: through });
      s.arrow([[436, 306], [436, 338]], { p: out });
      s.box(391, 344, 90, 48, { fill: 'coral', label: '0.17', size: 25, weight: 600, o: T.on(4, 0, 0.4, 3.1) });
    }
  },
};
