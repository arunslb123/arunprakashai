import { clamp, lerp } from '../kit/sheet.mjs';

// The first 2 of the 96 numbers of each token, and of each result, from the trained window of the page's demo.
const WORDS = ['', '', '', '4', '2', '7', 'en', 'four', 'hundred'], WIDE = [34, 34, 34, 34, 34, 34, 40, 62, 96];
const LISTS = [[0, 0], [0, 0], [0, 0], [1.25, -0.34], [-1.96, 0.19], [0.45, 0.45], [1.21, 0.64], [-0.19, -0.39], [2.01, -1.07]];
const RESULTS = [[0.31, 0.92], [6.09, 0.02], [-2.66, -0.51], [0.64, -1.13], [-2.65, 1.04], [-1.03, -0.86]];
const GAP = 10, LEFT = WIDE.map((_, i) => 54 + WIDE.slice(0, i).reduce((sum, w) => sum + w + GAP, 0)), MIDDLE = LEFT.map((x, i) => x + WIDE[i] / 2);

export default {
  title: 'A window keeps four tokens',
  alt: 'A window slides along the tape: three blanks, then 4, 2, 7, en, four, hundred. The lists of the four tokens in the window are laid end to end and go through a small network, and one list comes out for each place. At the last place the 2 is outside the window, and the model writes seventy instead of twenty.',
  code: `blank = torch.zeros(3, 96)
x = torch.cat([blank, x])
result = []
for t in range(3, len(x)):
    last4 = x[t-3 : t+1]
    result.append(net(last4.flatten()))`,
  steps: [
    { name: 'Blanks in front', lines: [[], [1], [2]], say: 'The window shows four tokens at a time. But before the 4 there is nothing. | So we make three blanks, which are lists of zeros, | and put them in front.' },
    { name: 'Four at a time', lines: [[3], [4], [5], [6], [6]], say: 'Line 3 starts an empty pile. | The loop begins at place 3, with the first real token. | Line 5 takes this token and the three before it. | Their four lists are laid end to end, as one long list. | A small network, two machines in a row, turns it into one new list, and that goes onto the pile.' },
    { name: 'Slide along', lines: [[4, 5, 6], [4, 5, 6], [4, 5, 6], [4, 5, 6]], say: 'The window moves on by one, and the same lines run again. | Then they run for the 7, in the same way. | Now it sees 4, 2, 7 and {en~E N}. From this the model wrote “four”, and that was right. | At the next place it wrote “hundred”, right again.' },
    { name: 'Out of view', lines: [[4, 5, 6], [], [], []], say: 'At the last place it sees 7, {en~E N}, four and hundred. | The next word should be “twenty”, because of the 2. | But the 2 is outside the window, so the model can only guess. | It writes “seventy”, and that is wrong.' },
  ],
  poster: [3, 3],
  stage(s, T) {
    // for each place: when the frame gets there, the lists come down, are joined, go through the network, come out, and land on the pile
    const quick = (step, cue) => ({ move: [step, cue], cut: [step, cue, 0.35], flat: [step, cue, 0.75], net: [step, cue, 1.05], out: [step, cue, 1.2], pile: [step, cue, 1.5] });
    const rounds = [
      { move: [1, 1], cut: [1, 2, 0.4], flat: [1, 3, 0.3], net: [1, 4], out: [1, 4, 1.4], pile: [1, 4, 3.2] },
      quick(2, 0), quick(2, 1), { ...quick(2, 2), word: 'four', says: [2, 2, 3] }, { ...quick(2, 3), word: 'hundred', says: [2, 3, 2] }, { ...quick(3, 0), word: 'seventy', says: [3, 3, 0.2] },
    ];
    const on = ([step, cue, late = 0], seconds = 0.4) => T.on(step, cue, seconds, late);
    const now = Math.max(0, rounds.findLastIndex(round => on(round.move) > 0)), round = rounds[now], place = now + 3, last = now === 5;
    const begun = on(rounds[0].move);

    // the tape, with the places counted from 0
    const joined = T.on(0, 2, 0.8, 0.2), lost = T.on(3, 2);
    s.text(28, 63, 'x', { mono: true, size: 20 });
    WORDS.forEach((word, i) => {
      if (i < 3) {
        s.box(LEFT[i], 44, WIDE[i], 38, { dash: true, o: (1 - joined) * 0.7 });
        // a list of zeros, which becomes a blank card in front
        const w = lerp(136, WIDE[i], joined), h = lerp(34, 38, joined), x = lerp(54, LEFT[i], joined), y = lerp(150 + i * 44, 44, joined), o = T.on(0, 1, 0.4, i * 0.3);
        s.box(x, y, w, h, { fill: 'grey', o: o * (joined === 1 && i < place - 3 ? 0.45 : 1) });
        s.list(x, y, [0, 0, 0, 0], { w: w / 4, h, size: 18, digits: 0, o: o * clamp(1 - joined * 3) });
      } else {
        const out = i < place - 3, here = begun > 0 && i === place, gone = last && (i === 3 || i === 4);
        s.box(LEFT[i], 44, WIDE[i], 38, { fill: here ? 'amber' : gone && lost > 0.5 ? 'coral' : 'white', label: word, size: 19, mono: true, o: gone && lost > 0.5 ? 1 : out ? (i === 4 ? lerp(0.45, 1, T.on(3, 1)) : 0.45) : begun > 0 && i > place ? 0.6 : 1, lit: i === 4 ? T.on(3, 1) * T.off(3, 2, 0.4, 0.8) : 0 });
      }
      const hide = last && i <= 4 ? 1 - lost : 1;
      s.text(MIDDLE[i], 22, i === place ? `t=${i}` : String(i), { mono: i === place, size: 17, weight: i === place ? 500 : 400, tone: i === place ? 'ink' : 'soft', o: begun * hide });
    });
    s.text((LEFT[3] + LEFT[4] + WIDE[4]) / 2, 22, 'out of view', { size: 17, weight: 500, tone: 'coral', o: lost });
    s.text(54, 126, 'blank', { mono: true, anchor: 'start', size: 19, o: T.on(0, 1) * clamp(1 - joined * 5) });
    s.text(206, 211, '3 lists of 96 zeros', { anchor: 'start', size: 19, tone: 'soft', o: T.on(0, 1, 0.4, 0.9) * clamp(1 - joined * 3) });

    // the frame
    const slide = now ? on(round.move, 0.45) : 1, was = Math.max(3, place - 1);
    const x0 = lerp(LEFT[was - 3], LEFT[place - 3], slide) - 5, x1 = lerp(LEFT[was] + WIDE[was], LEFT[place] + WIDE[place], slide) + 5;
    s.box(x0, 38, x1 - x0, 50, { fill: 'none', lit: 1, o: T.on(0, 0, 0.5, 0.3) });

    // the lists of the four in the frame, first apart, then as one
    const cut = on(round.cut), flat = on(round.flat, 0.5), before = clamp(1 - flat * 2.5), after = clamp(flat * 2.5 - 1.5), space = lerp(14, 0, flat), from = 280 - (4 * 116 + 3 * space) / 2;
    if (begun > 0) {
      [0, 1, 2, 3].forEach(k => {
        const i = place - 3 + k, x = from + k * (116 + space);
        s.line([[MIDDLE[i], 94], [x + 58, 132]], { p: cut, width: 1.5, o: cut });
        s.list(x, lerp(116, 136, cut), LISTS[i], { w: 58, h: 36, size: 17, most: 2, digits: i < 3 ? 0 : 2, o: cut });
      });
      s.box(from, 136, 4 * 116 + 3 * space, 36, { fill: 'none', radius: 0, lit: flat, o: flat });
      s.text(from, 194, 'last4', { mono: true, anchor: 'start', size: 18, o: cut * before });
      s.text(533, 194, '4 lists of 96 numbers', { anchor: 'end', size: 18, tone: 'soft', o: cut * before });
      s.text(48, 194, 'last4.flatten()', { mono: true, anchor: 'start', size: 18, o: after });
      s.text(512, 194, 'one list of 384', { anchor: 'end', size: 18, tone: 'soft', o: after });
    }

    // the network and what comes out of it
    const known = T.on(1, 4), out = on(round.out);
    s.arrow([[280, 180], [280, 226]], { p: on(round.net), o: known });
    s.box(220, 232, 120, 42, { fill: 'blue', label: 'net', mono: true, size: 20, o: known, lit: on(round.net) * (1 - on([round.out[0], round.out[1], round.out[2] + 0.6])) });
    s.text(354, 253, 'a small network', { anchor: 'start', size: 18, tone: 'soft', o: known * T.off(2, 2) });
    s.arrow([[280, 278], [280, 302]], { p: out, o: known });
    s.list(222, 308, RESULTS[now], { w: 58, h: 36, size: 17, most: 2, o: out * known });
    s.text(280, 364, '96 numbers', { size: 17, tone: 'soft', o: out * known * T.off(3, 1) });

    // the pile, one list for each place
    s.text(24, 288, 'result', { mono: true, anchor: 'start', size: 19, o: T.on(1, 0) });
    s.text(24, 316, 'empty', { anchor: 'start', size: 18, tone: 'soft', o: T.on(1, 0) * T.off(1, 4, 0.3, 3) });
    rounds.forEach((r, i) => {
      const p = on(r.pile, 0.5), y = 306 + i * 19;
      s.list(lerp(222, 24, p), lerp(318, y, p), RESULTS[i], { w: lerp(58, 36, p), h: 15, most: 2, numbers: false, o: p > 0 ? 1 : 0 });
    });

    // the word that the last step of the program picks from the newest list
    if (round.word) {
      const says = on(round.says), right = !last;
      s.arrow([[346, 326], [402, 326]], { p: last ? T.on(3, 2, 0.4, 1.6) : says });
      s.box(408, 304, 116, 44, { dash: true, label: '?', size: 21, o: last ? T.on(3, 2, 0.4, 1.8) * (1 - says) : 0 });
      s.box(408, 304, 116, 44, { fill: right ? 'green' : 'coral', label: round.word, mono: true, size: 20, o: says });
      s.mark(524, 304, right, { o: says });
    }
    s.text(396, 397, 'should be', { anchor: 'end', size: 18, tone: 'soft', o: T.on(3, 1, 0.4, 0.6) });
    s.box(408, 375, 116, 44, { fill: 'green', label: 'twenty', mono: true, size: 20, o: T.on(3, 1, 0.4, 0.6) });
  },
};
