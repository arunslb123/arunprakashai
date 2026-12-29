import { lerp } from '../kit/sheet.mjs';

// The first five steps use the made-up scores of the code. The last step is real: where the trained LSTM with attention looks while it reads 427, in %.
const TAPE = ['4', '2', '7', 'en', 'four', 'hundred', 'twenty', 'seven', '.'];
const SCORES = [[2, 1, 3], [1, 2, 1], [3, 1, 2]];
const SHARES = [[100, 0, 0], [27, 73, 0], [67, 9, 24]];
const LOOKS = [[100], [4, 96], [7, 78, 15], [44, 4, 0, 51], [1, 0, 0, 0, 99], [2, 55, 19, 1, 0, 22], [0, 12, 50, 2, 4, 2, 29]];
const WRITES = [, , , 'four', 'hundred', 'twenty', 'seven'];
const tint = share => `color-mix(in srgb, #a48ff2 ${Math.round(12 + share * 0.88)}%, #ffffff)`;

export default {
  title: 'No looking ahead',
  alt: 'A table of scores for three tokens. The places above the diagonal are tokens that come later. They get minus infinity, and softmax makes their share 0. Then the real table of a trained model for 427: after hundred it gives 55 percent to the 2 and writes twenty, after twenty it gives 50 percent to the 7 and writes seven.',
  code: `scores = torch.tensor([[2., 1., 3.],
                       [1., 2., 1.],
                       [3., 1., 2.]])
later = torch.ones(3, 3).triu(1).bool()
scores[later] = -torch.inf
shares = scores.softmax(-1)`,
  steps: [
    { name: 'The cheat', lines: [], say: 'When a model learns, the whole answer is on the tape already. | At “twenty” it has to guess the next word. It could copy it, and learn nothing. | So we hide what comes later.' },
    { name: 'The scores', lines: [1, 2, 3], say: 'Three tokens, with made-up scores. Each row asks, and each column is asked. | The 4 gives its highest score to the 7. But the 7 comes later.' },
    { name: 'Later', lines: [4], say: 'Line 4 makes a second table. It says yes where a token comes later, | and no everywhere else.' },
    { name: 'Hide it', lines: [[5], [6], [6]], say: 'Every yes turns a score into minus infinity, lower than any number. | Softmax then makes the shares. Minus infinity gives exactly 0, | and each row adds up to 100 percent.' },
    { name: 'A real model', lines: [], say: 'Now a real one: our trained LSTM with attention reads 427. | It has read “hundred”. 55 percent of its look goes to the 2, and it writes “twenty”. | It has read “twenty”. Half of its look goes to the 7, and it writes “seven”. | Nobody told it where to look.' },
  ],
  poster: [4, 1],
  stage(s, T) {
    const real = T.on(4, 0, 0.4);

    // 1. the tape while the model learns
    s.group({ o: T.off(1, 0, 0.3) }, () => {
      const copy = T.on(0, 1, 0.7, 2.6), hide = T.on(0, 2, 0.5, 0.4);
      const places = s.tape(26, 96, TAPE, { size: 17, h: 38, each: i => ({ fill: i === 6 && T.on(0, 1) > 0 ? 'amber' : 'white', o: i > 6 ? 1 - hide : 1 }) }), [twenty, seven, end] = places.slice(6);
      s.box(twenty.cx - 40, 236, 80, 46, { fill: 'white', dash: true, label: '?', size: 23, o: T.on(0, 1, 0.4, 0.6) });
      s.arrow([[twenty.cx, 142], [twenty.cx, 230]], { p: T.on(0, 1, 0.5, 0.6) });
      s.text(twenty.cx - 54, 259, 'the next word', { anchor: 'end', tone: 'soft', o: T.on(0, 1, 0.4, 0.8) });
      s.arrow([[seven.cx, 142], [seven.cx, 259], [twenty.cx + 48, 259]], { tone: 'coral', p: copy, o: 1 - hide, width: 3 });
      s.text(seven.cx + 6, 284, 'copy', { tone: 'coral', o: copy * (1 - hide) });
      s.box(seven.x - 3, lerp(20, 92, hide), end.x + end.w - seven.x + 6, 46, { fill: 'grey', label: 'hidden', size: 18, o: hide });
    });

    // 2. two small tables: the scores at the left, and what is made from them at the right
    const W = 54, H = 50, Y = 138, L = 66, R = 338, seen = T.on(1, 0) * (1 - real), words = TAPE.slice(0, 3);
    const heads = (x, o) => words.forEach((word, i) => { s.token(x + i * W + 10, Y - 44, word, { h: 36, o }); s.token(x - 42, Y + i * H + 7, word, { h: 36, o }); });
    const cells = (x, draw) => SCORES.forEach((row, i) => row.forEach((value, k) => draw(x + k * W, Y + i * H, i, k, value)));
    s.group({ o: seen }, () => {
      const hides = i => T.on(3, 0, 0.8, 0.4 + 0.25 * i), order = { '0,1': 0, '0,2': 1, '1,2': 2 };
      s.text(L + 1.5 * W, 36, 'scores', { mono: true, size: 19 });
      heads(L, 1);
      s.text(L + 1.5 * W, 72, 'is asked', { size: 17, tone: 'soft', o: T.on(1, 0, 0.4, 4) });
      s.text(L - 25, Y - 26, 'asks', { size: 17, tone: 'soft', o: T.on(1, 0, 0.4, 2.7) });
      cells(L, (x, y, i, k, value) => s.list(x, y, [value], { w: W, h: H, digits: 0, size: 21, fill: 'white', show: () => 1 - (k > i ? hides(order[[i, k]]) : 0) }));
      const eye = T.show([1, 1], [2, 0]);
      words.forEach((_, i) => { // who asks, and who is asked
        const row = T.on(1, 0, 0.3, 2.7) * T.off(1, 0, 0.3, 3.8), column = T.on(1, 0, 0.3, 4) * T.off(1, 1, 0.2);
        s.box(L - 42, Y + i * H + 7, 34, 36, { fill: 'none', lit: row, o: row });
        s.box(L + i * W + 10, Y - 44, 34, 36, { fill: 'none', lit: column, o: column });
      });
      s.box(L - 42, Y + 7, 34, 36, { fill: 'none', lit: eye, o: eye });
      s.box(L + 2 * W, Y, W, H, { fill: 'none', lit: eye, radius: 0, o: eye });
      s.box(L + 2 * W + 10, Y - 44, 34, 36, { fill: 'none', lit: eye, o: eye });

      // later: yes above the diagonal. Each yes then goes to the same place in the scores
      const second = T.on(2, 0), shares = T.on(3, 1, 0.4, 0.5), sort = 1 - T.on(3, 1, 0.3);
      s.text(R + 1.5 * W, 36, 'later', { mono: true, size: 19, o: second * sort });
      heads(R, second);
      cells(R, (x, y, i, k) => {
        const yes = k > i, there = yes ? T.on(2, 0, 0.3, 2.2 + 0.3 * order[[i, k]]) : T.on(2, 1, 0.4);
        s.list(x, y, [yes ? 'yes' : 'no'], { w: W, h: H, size: 18, fill: yes ? 'coral' : 'white', show: () => there, o: second * sort });
      });
      cells(L, (x, y, i, k) => {
        if (k <= i) return;
        const p = hides(order[[i, k]]);
        if (p > 0) s.box(lerp(R + k * W, x, p), y, W, H, { fill: 'coral', label: p < 0.98 ? 'yes' : '−∞', size: p < 0.98 ? 18 : 21, weight: 400, radius: 0 });
      });
      s.text(L + 1.5 * W, 310, '−∞ is minus infinity', { size: 17, tone: 'soft', o: T.on(3, 0, 0.4, 1.8) * (1 - T.on(3, 1, 0.3)) });

      // softmax turns each row of scores into shares
      s.arrow([[L + 1.5 * W, Y + 3 * H + 10], [L + 1.5 * W, 354], [198, 354]], { p: T.on(3, 1, 0.4) });
      s.box(204, 331, 104, 46, { fill: 'grey', label: 'softmax', mono: true, size: 18, o: T.on(3, 1) });
      s.arrow([[314, 354], [R + 1.5 * W, 354], [R + 1.5 * W, Y + 3 * H + 10]], { p: T.on(3, 1, 0.5, 0.4) });
      s.text(R + 1.5 * W - 22, 36, 'shares', { mono: true, size: 19, o: shares }); s.text(R + 1.5 * W + 36, 36, 'in %', { size: 19, o: shares });
      cells(R, (x, y, i, k) => {
        const share = SHARES[i][k], there = k > i ? T.on(3, 1, 0.3, 2.6) : T.on(3, 1, 0.4, 0.8);
        s.box(x, y, W, H, { fill: 'white', radius: 0, o: shares });
        if (k <= i) s.raw(`<rect x="${x}" y="${y}" width="${W}" height="${H}" fill="${tint(share)}" stroke="#aab6d8" opacity="${there}"/>`);
        s.text(x + W / 2, y + H / 2, share, { size: 21, tone: k > i ? 'coral' : 'ink', o: there });
      });
      SHARES.forEach((_, i) => s.text(R + 3 * W + 7, Y + (i + 0.5) * H, '100', { anchor: 'start', size: 18, weight: 500, tone: 'green', o: T.on(3, 2, 0.4, 0.3 * i) }));
    });

    // 3. the real table. Its columns are the tape, and each row is what the model has read last
    if (real <= 0) return;
    s.group({ o: T.on(4, 0, 0.4, 0.4) }, () => {
      const wide = [40, 40, 40, 40, 48, 76, 68], left = 100, xs = wide.map((_, k) => left + wide.slice(0, k).reduce((a, b) => a + b, 0)), h = 36, top = 126;
      const last = T.on(4, 3, 0.4), picks = [[5, 1, Math.max(T.show([4, 1], [4, 2], 0.3), last), '55%'], [6, 2, T.on(4, 2, 0.3), '50%']], any = Math.max(...picks.map(([, , on]) => on));
      s.text(20, 102, 'has read', { anchor: 'start', size: 17, tone: 'soft' });
      s.text(498, 102, 'writes', { size: 17, tone: 'soft' });
      LOOKS.forEach((row, i) => {
        const y = top + i * h, pick = picks.find(([at]) => at === i), lit = pick?.[2] ?? 0, o = lerp(1, lerp(0.3, 1, lit), any);
        s.text(left - 8, y + h / 2, TAPE[i], { mono: true, size: 17, anchor: 'end', weight: lit > 0.5 ? 600 : 400, o });
        row.forEach((share, k) => {
          s.raw(`<rect x="${xs[k]}" y="${y}" width="${wide[k]}" height="${h}" fill="${tint(share)}" stroke="#aab6d8" opacity="${o}"/>`);
          s.text(xs[k] + wide[k] / 2, y + h / 2, share, { size: 17, weight: lit > 0.5 && k === pick[1] ? 700 : 400, o });
        });
        for (let k = row.length; k < 7; k++) s.raw(`<rect x="${xs[k]}" y="${y}" width="${wide[k]}" height="${h}" fill="#f1f3f9" stroke="#d3dbf2" opacity="${o}"/>`);
        if (lit > 0) s.box(xs[pick[1]], y, wide[pick[1]], h, { fill: 'none', lit, radius: 0, o: lit });
        if (WRITES[i]) s.token(462, y + 2, WRITES[i], { size: 16, h: h - 4, w: 78, fill: lit > 0.5 ? 'green' : 'white', o: lit ? lerp(o, 1, lit) : o });
      });
      TAPE.slice(0, 7).forEach((word, k) => {
        const from = picks.some(([i, , on]) => i === k && on > 0.5), to = picks.some(([, at, on]) => at === k && on > 0.5);
        s.token(xs[k] + 2, 86, word, { size: 16, h: 32, w: wide[k] - 4, fill: from ? 'amber' : to ? 'violet' : 'white' });
      });
      // the look itself: from the token that was read to the one it looks at
      picks.forEach(([i, k, on, share]) => {
        const from = xs[i] + wide[i] / 2, to = xs[k] + wide[k] / 2, goes = T.on(4, i - 4, 0.8, 1.6), o = on * (1 - last);
        s.arrow([[from, 80], [from, 54], [to, 54], [to, 80]], { p: goes, o, width: 4, tone: 'violet' });
        s.text((from + to) / 2, 34, share, { size: 21, weight: 600, tone: 'violet', o: goes * o });
      });
      s.text(320, 402, 'Shares in %. Grey: comes later, so it is hidden.', { size: 17, tone: 'soft' });
    });
  },
};
