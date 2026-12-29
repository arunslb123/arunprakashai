import { lerp } from '../kit/sheet.mjs';

// What the seven lines work out in their four rounds. W has one more: the weight after the last round.
const W = ['1', '1.9', '1.99', '1.999', '1.9999'], OUT = ['3', '5.7', '5.97', '5.997'], MISS = ['−3', '−0.3', '−0.03', '−0.003'], BLAME = ['−18', '−1.8', '−0.18', '−0.018'];
const STEP = ['0.05 × 18 = 0.9', '0.05 × 1.8 = 0.09', '0.05 × 0.18 = 0.009', '0.05 × 0.018 = 0.0009'], PRINTED = ['-18.0 1.9', '-1.8 1.99', '-0.18 1.999', '-0.018 1.9999'];

export default {
  title: 'How a weight learns',
  alt: 'A machine with one weight should turn 3 into 6. The weight starts at 1. Four times the program works out the answer, the miss and the blame, and moves the weight a small step. It goes from 1 to 1.9, 1.99, 1.999 and 1.9999, close to the right weight 2.',
  code: `w = 1.0
for step in range(4):
    out = 3 * w
    miss = out - 6
    blame = 2 * miss * 3
    w = w - 0.05 * blame
    print(round(blame, 3), round(w, 4))`,
  steps: [
    { name: 'A wrong weight', lines: [[], [1]], say: 'This machine has one weight. It should turn 3 into 6, so the right weight is 2. | But nobody tells it that. It starts with a 1.' },
    { name: 'Round one', lines: [[2, 3], [4], [5], [5], [6], [7]], say: 'Four rounds begin. In the first, 3 times 1 gives 3. | It should be 6, so the miss is minus 3. | The blame is 2 times the miss, times the 3 that the weight was multiplied by. This 2 comes from a rule of maths. It is not the right weight. | That is minus 18. The minus means: this weight is too low. | So turn it up, but only a little: 0.05 times 18 is 0.9. | Print the blame, and the new weight.' },
    { name: 'Round two', lines: [[2, 3], [4, 5], [6, 7]], say: 'Round two. 3 times 1.9 gives 5.7. | The miss is much smaller now, and so is the blame. | Let’s look closer. The step is smaller too, and the weight is 1.99.' },
    { name: 'Rounds three and four', lines: [[2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7], []], say: 'Round three ends at 1.999, | and round four at 1.9999. | Nobody told it about the 2. It got there from its own mistakes.' },
  ],
  poster: [1, 4],
  stage(s, T) {
    const at = (step, cue, ...late) => late.map(l => [step, cue, l]);
    const rounds = [
      { out: [1, 0, 2.3], miss: [1, 1, 0.8], copy: [1, 2, 0.8], other: [1, 2, 2.4], sum: [1, 3, 0.2], step: [1, 4, 2], print: [1, 5, 0.4], end: [2, 0, 0] },
      { out: [2, 0, 1.6], miss: [2, 1, 0.3], copy: [2, 1, 1.6], other: [2, 1, 1.6], sum: [2, 1, 2.4], step: [2, 2, 2.2], print: [2, 2, 3.4], end: [3, 0, 0] },
      ...[[3, 0], [3, 1]].map(([step, cue], i) => { const [out, miss, copy, sum, move, print] = at(step, cue, 0.2, 0.6, 0.9, 1.2, 1.5, 1.9); return { out, miss, copy, other: copy, sum, step: move, print, end: i ? [9] : [3, 1, 0] }; }),
    ];
    const on = ([step, cue, late], seconds = 0.4) => (step === 9 ? 0 : T.on(step, cue, seconds, late));
    const now = Math.max(0, rounds.findLastIndex((_, i) => i === 0 || on(rounds[i - 1].end, 0.05) > 0)), r = rounds[now], left = 1 - on(r.end, 0.25), moved = on(r.step, 0.8);
    const began = T.on(1, 0, 0.3) > 0;

    // the machine: 3 times w
    s.box(24, 48, 50, 46, { fill: 'amber', label: '3', size: 22, o: T.on(0, 0, 0.4, 0.4) });
    s.sign(94, 71, '×', { o: T.on(0, 0, 0.4, 0.4) });
    s.text(159, 30, 'w', { mono: true, size: 19, o: T.on(0, 0, 0.4, 0.4) });
    s.box(114, 48, 90, 46, { fill: 'blue', dash: T.on(0, 1) < 0.5, label: T.on(0, 1, 0.3, 1.8) < 0.5 ? '?' : moved > 0.5 ? W[now + 1] : W[now], size: 22, o: T.on(0, 0, 0.4, 0.4), lit: Math.max(T.on(0, 1, 0.3, 1.8) * T.off(1, 0), began ? on(r.step) * left * (now < 3 ? 1 : T.off(3, 2)) : 0, T.on(3, 2)) });
    // what came out belongs to the old weight, so it fades when the weight changes
    const old = lerp(1, 0.25, moved * left);
    s.sign(224, 71, '=', { o: T.on(0, 0, 0.4, 0.4) * old });
    s.text(289, 30, 'out', { mono: true, size: 19, o: T.on(0, 0, 0.4, 0.4) * old });
    s.box(244, 48, 90, 46, { label: began && on(r.out) > 0.3 && left > 0.5 ? OUT[now] : '', size: 22, o: T.on(0, 0, 0.4, 0.4) * old, lit: on(r.out) * (1 - on(r.miss)) * left });
    s.text(476, 30, 'should be', { tone: 'soft', o: T.on(0, 0, 0.4, 1.8) });
    s.box(446, 48, 60, 46, { fill: 'green', label: '6', size: 22, o: T.on(0, 0, 0.4, 1.8) });

    // out and 6 meet: the miss
    const missed = on(r.miss) * left;
    s.arrow([[289, 98], [289, 148], [324, 148]], { p: on(r.miss, 0.5), o: left }); s.arrow([[476, 98], [476, 148], [436, 148]], { p: on(r.miss, 0.5), o: left });
    s.text(380, 112, 'miss', { mono: true, size: 19, o: missed });
    s.box(330, 126, 100, 44, { fill: 'coral', label: MISS[now], size: 22, o: T.on(...r.miss.slice(0, 2), 0.4, r.miss[2] + 0.4) * left });

    // 2 times the miss times the 3: the blame
    const copied = on(r.copy, 0.7), other = on(r.other, 0.7), Y = 214;
    s.box(24, Y, 40, 44, { label: '2', size: 22, o: on(r.copy) * left }); s.sign(82, Y + 22, '×', { o: on(r.copy) * left });
    s.box(lerp(330, 100, copied), lerp(126, Y, copied), lerp(100, 86, copied), 44, { fill: 'coral', label: MISS[now], size: 22, o: copied > 0 ? left : 0 });
    s.sign(204, Y + 22, '×', { o: on(r.other) * left });
    s.box(lerp(24, 222, other), lerp(48, Y, other), lerp(50, 40, other), 44, { fill: 'amber', label: '3', size: 22, o: other > 0 ? left : 0 });
    s.sign(280, Y + 22, '=', { o: on(r.sum) * left });
    s.text(347, Y - 16, 'blame', { mono: true, size: 19, o: on(r.sum) * left });
    s.box(298, Y, 98, 44, { fill: 'coral', label: BLAME[now], size: 22, o: on(r.sum) * left, lit: on(r.sum) * (1 - on(r.step)) * left });

    // the small step
    const steps = T.on(r.step[0], r.step[1], 0.4, Math.max(0, r.step[2] - (now < 2 ? 0.8 : 0.1))) * left;
    s.text(24, 288, 'a small step up:', { anchor: 'start', tone: 'soft', o: steps }); s.text(154, 288, STEP[now], { anchor: 'start', size: 19, weight: 500, o: steps });

    // what is printed
    s.text(406, 196, 'printed', { anchor: 'start', tone: 'soft', o: T.on(1, 5) });
    s.box(404, 210, 142, 106, { fill: 'white', o: T.on(1, 5) });
    rounds.forEach((round, i) => s.text(412, 227 + i * 24, PRINTED[i], { mono: true, size: 16, anchor: 'start', o: on(round.print) }));

    // where the weight stands. In round two the line is drawn much bigger.
    const zoom = T.on(2, 2, 1.2, 0.2), K = Math.exp(lerp(Math.log(160), Math.log(3000), zoom)), two = lerp(360, 420, zoom), X = value => two + (value - 2) * K, L = 370;
    s.line([[24, L], [536, L]], { o: T.on(0, 0, 0.4, 3.4) });
    for (const value of [0, 1, 3]) if (X(value) > 30 && X(value) < 530) { s.line([[X(value), L - 6], [X(value), L + 6]], { o: T.on(0, 0, 0.4, 3.4) }); s.text(X(value), L + 24, value, { tone: 'soft', o: T.on(0, 0, 0.4, 3.4) * (1 - zoom) }); }
    s.line([[X(1.9), L - 6], [X(1.9), L + 6]], { o: zoom }); s.text(X(1.9), L + 24, '1.9', { tone: 'soft', o: zoom > 0.95 ? 1 : 0 });
    const flag = T.on(0, 0, 0.4, 4);
    s.line([[two, L - 10], [two, L + 10]], { tone: 'green', width: 4, o: flag });
    s.text(two, L + 24, '2, the right weight', { tone: 'green', weight: 500, o: flag });
    s.text(24, L + 48, 'the same line, seen closer', { tone: 'soft', anchor: 'start', o: T.on(2, 2, 0.4, 0.8) });
    const from = Number(W[now]), w = lerp(from, Number(W[now + 1]), moved), seen = T.on(0, 1, 0.4, 1.8);
    if (seen > 0) {
      if (now < 2) s.arrow([[X(from), L - 14], [X(Number(W[now + 1])) - 8, L - 14]], { tone: 'blue', width: 3, p: moved, o: left });
      s.raw(`<circle cx="${X(w).toFixed(1)}" cy="${L}" r="9" fill="#6483ec" stroke="#14204a" stroke-width="2" opacity="${seen}"/>`);
      s.text(X(w), L - 32, 'w', { mono: true, size: 19, o: seen });
      s.text(X(w) + 14, L - 32, 'too low', { anchor: 'start', tone: 'coral', weight: 500, o: now === 0 ? T.on(1, 3, 0.4, 2) * T.off(1, 4, 0.3, 1.5) : 0 });
    }
  },
};
