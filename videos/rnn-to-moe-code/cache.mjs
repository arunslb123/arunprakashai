import { lerp } from '../kit/sheet.mjs';

// From our trained LSTM with attention, which has read 4 2 7 en four hundred. The first 3 of the 102 numbers of every list.
const WORDS = ['4', '2', '7', 'en', 'four', 'hundred'];
const REQUEST = [[0, -0.12, -0.09], [-0.11, -0.06, -0.15], [-0.18, -0.12, -0.29], [-0.12, 0.03, -0.13], [-0.07, -0.06, -0.1], [-0.27, -0.17, -0.21]];
const LABEL = [[-0.46, -0.67, -1.34], [-0.31, -2.14, -1.59], [0.95, -1.88, -0.49], [1.07, -0.04, 0.98], [1.86, -0.03, 0.61], [0.28, -0.62, 0.53]];
const CONTENT = [[-1.18, -1.13, 1.54], [-0.32, -1.81, 0.49], [1.36, 0.7, -0.83], [-1.07, 1.65, -1.26], [2.08, 1.57, -0.29], [-1.97, 0.93, -3.01]];
const SCORES = [4.6, 7.7, 6.7, 4.1, -0.5, 6.8], SHARES = [2, 55, 19, 1, 0, 22], MIX = [-0.38, -0.66, -0.53];
const WRITTEN = ['four', 'hundred', 'twenty', 'seven', '.'];

export default {
  title: 'The KV cache keeps the cards',
  alt: 'Each new token makes a request, a label and contents. The label and the contents go onto two piles that are kept. The token “hundred” looks through all six labels, gives 55% to the 2, and the model writes “twenty”. For the whole of 427, 8 tokens go through the model instead of 30.',
  code: `labels, contents = [], []

def look(new):
    request, label, content = make(new)
    labels.append(label)
    contents.append(content)
    scores = torch.stack(labels) @ request
    shares = scores.softmax(0)
    return shares @ torch.stack(contents)`,
  steps: [
    { name: 'Two empty piles', lines: [[1], [3]], say: 'We start two empty piles, one for labels and one for contents. | The lines below, called “look”, run once for each new token.' },
    { name: 'Read the 4', lines: [[4], [5], [6], [7, 8]], say: 'Three machines turn the 4 into a request, a label and contents. | The label goes onto its pile, | and so do the contents. | Then the 4 looks, and finds only its own card: 100%.' },
    { name: 'The piles grow', lines: [[4, 5, 6], [4, 5, 6], [5, 6]], say: 'The 2, the 7 and {en~E N} leave their cards too, | and so does “four”, the first new word. | Old cards never change, so we keep them. That is the KV cache: K for key, our label, and V for value, our contents.' },
    { name: 'Read “hundred”', lines: [[4], [5, 6], [7], [8], [9], []], say: 'Now only “hundred” goes through the machines. | Its card joins the piles. | Its request is held against every label, and each gets a score. | The scores become shares. The old card of the 2 gets 55%. | Then “look” gives back the contents, mixed by these shares. | With it, the last step writes “twenty”.' },
    { name: 'Count the work', lines: [], say: 'Without the piles, all tokens go through the model for every word: 30. | With the piles, only the new ones: 8, | and the words are the same.' },
  ],
  poster: [3, 3],
  stage(s, T) {
    const count = T.on(4, 0, 0.5), here = 1 - count;
    const ROW = 104, PITCH = 30, rowY = i => ROW + i * PITCH, C = 46, SMALL = 20, FLY = 0.45;
    // when each token is taken, and when its three lists come out and its two cards fly to the piles
    const rounds = [
      { take: [1, 0], made: [1, 0, 1.3], label: [1, 1], content: [1, 2], end: [2, 0] },
      { take: [2, 0], made: [2, 0, 0.25], label: [2, 0, 0.5], content: [2, 0, 0.5], end: [2, 0, 0.95] },
      { take: [2, 0, 0.95], made: [2, 0, 1.2], label: [2, 0, 1.45], content: [2, 0, 1.45], end: [2, 0, 1.9] },
      { take: [2, 0, 1.9], made: [2, 0, 2.15], label: [2, 0, 2.35], content: [2, 0, 2.35], end: [2, 1] },
      { take: [2, 1], made: [2, 1, 0.7], label: [2, 1, 1.5], content: [2, 1, 1.5], end: [3, 0] },
      { take: [3, 0], made: [3, 0, 1.2], label: [3, 1], content: [3, 1, 0.5], end: [9, 0] },
    ];
    const on = ([step, cue, late = 0], seconds = 0.4) => (step > 4 ? 0 : T.on(step, cue, seconds, late));
    const now = rounds.findLastIndex(round => on(round.take) > 0);

    s.group({ o: here }, () => {
      // the tape. Violet: its card is kept. Amber: the new token
      const tapeAt = s.tape(24, 14, WORDS, { each: i => ({ fill: i === now ? 'amber' : i < now ? 'violet' : 'white', o: i < 4 ? 1 : on(rounds[i].take) }) });

      // the machines
      s.box(20, 130, 138, 52, { label: 'make', sub: 'three machines', mono: true, fill: 'blue', o: T.on(0, 1), lit: now >= 0 ? on(rounds[now].made, 0.25) * (1 - on(rounds[now].label, 0.25)) : 0 });
      s.box(66, 74, 46, 36, { dash: true, fill: 'none', o: T.on(0, 1) * (now < 0 ? 1 : 0) });
      s.text(now < 0 ? 120 : 97 + tapeAt[now].w / 2, 92, 'new', { mono: true, anchor: 'start', o: now < 0 ? T.on(0, 1) : on([rounds[now].take[0], rounds[now].take[1], (rounds[now].take[2] ?? 0) + 0.5], 0.2) });

      if (now >= 0) {
        const round = rounds[now], gone = 1 - on(round.end, 0.3), p = on(round.take, 0.6), wide = tapeAt[now].w;
        s.token(lerp(tapeAt[now].x, 89 - wide / 2, p), lerp(14, 73, p), WORDS[now], { fill: 'amber', o: gone });
        s.arrow([[89, 112], [89, 126]], { p: on(round.made, 0.2), o: gone });
        const slow = now === 0 || now === 5 ? 0.45 : 0; // for the first and the last token, the three lists come one by one
        const asks = on(round.made, 0.35) * gone;
        s.group({ o: now === 5 ? 1 - T.on(3, 3, 0.4) : 1 }, () => {
          s.text(20, 206, 'request', { mono: true, anchor: 'start', o: asks });
          s.list(20, 220, REQUEST[now], { w: C, h: 30, size: 16, o: asks, lit: now === 5 ? T.on(3, 2, 0.3) : now === 0 ? T.on(1, 3, 0.3) : 0 });
        });
        // a card flies from the machines to the end of its pile
        const fly = (list, name, y, x, start, late) => {
          const f = on(start, FLY), o = on([round.made[0], round.made[1], round.made[2] + late], 0.35);
          s.text(20, y - 14, name, { mono: true, anchor: 'start', o: o * (1 - Math.min(1, f * 6)) * gone });
          if (f < 1) s.list(lerp(20, x, f ** 0.6), lerp(y, rowY(now), f ** 1.8), list[now], { w: lerp(C, SMALL, f), h: lerp(30, 22, f), size: 16, numbers: f < 0.1, most: 2, o });
        };
        fly(LABEL, 'label', 286, 252, round.label, slow);
        fly(CONTENT, 'content', 352, 470, round.content, slow * 2);
      }

      // the two piles
      const piles = T.on(0, 0, 0.5, 0.8);
      s.text(282, 82, 'labels', { mono: true, o: piles });
      s.text(500, 82, 'contents', { mono: true, o: piles });
      for (const x of [246, 464]) s.box(x, 98, 72, 190, { dash: true, fill: 'none', o: piles, lit: T.on(2, 2, 0.4, 1.4) * T.off(3, 0) });
      if (now < 0) for (const x of [282, 500]) s.text(x, 193, 'empty', { tone: 'soft', size: 17, o: piles });
      rounds.forEach((round, i) => {
        const kept = on(round.label, FLY), full = on(round.content, FLY);
        s.text(238, rowY(i) + 11, WORDS[i], { mono: true, size: 17, anchor: 'end', tone: i === now ? 'ink' : 'soft', o: kept });
        if (kept === 1) s.list(252, rowY(i), LABEL[i], { w: SMALL, h: 22, numbers: false, most: 2 });
        if (full === 1) s.list(470, rowY(i), CONTENT[i], { w: SMALL, h: 22, numbers: false, most: 2 });
      });

      // the 4 looks at its own card
      const own = T.on(1, 3) * T.off(2, 0, 0.3);
      s.text(386, 82, 'shares', { mono: true, o: own });
      s.bar(330, rowY(0) + 4, 60, 14, T.on(1, 3, 0.6, 2.2), { o: own });
      s.text(398, rowY(0) + 11, '100%', { size: 17, anchor: 'start', o: T.on(1, 3, 0.4, 2.4) * T.off(2, 0, 0.3) });

      // “hundred” looks at all six
      if (now === 5) {
        const each = 0.5, shares = T.on(3, 3, 0.4);
        s.text(386, 82, 'scores', { mono: true, o: T.on(3, 2) * (1 - shares) });
        s.text(386, 82, 'shares', { mono: true, o: shares });
        WORDS.forEach((_, i) => {
          const from = 0.3 + i * each;
          s.list(322, rowY(i), REQUEST[5], { w: SMALL, h: 22, numbers: false, most: 0.4, lit: 1, o: T.on(3, 2, 0.12, from) * (1 - T.on(3, 2, 0.12, from + each - 0.06)) });
          s.text(386, rowY(i) + 11, SCORES[i].toFixed(1).replace('-', '−'), { size: 17, o: T.on(3, 2, 0.2, from + each) * (1 - shares) });
          s.bar(330, rowY(i) + 4, 60, 14, (SHARES[i] / 100) * T.on(3, 3, 0.8), { o: shares });
          s.text(398, rowY(i) + 11, `${SHARES[i]}%`, { size: 17, weight: i === 1 ? 600 : 400, anchor: 'start', o: shares });
          // that share of its contents falls into the mix
          const fall = T.on(3, 4, 0.9, 0.15 * i);
          if (fall > 0 && fall < 1) s.list(lerp(470, 415, fall), lerp(rowY(i), 322, fall), CONTENT[i], { w: lerp(SMALL, C, fall), h: 22, numbers: false, most: 2, o: 0.25 + SHARES[i] / 75 });
        });
        s.box(206, rowY(1) - 4, 336, 30, { fill: 'none', radius: 3, lit: T.on(3, 3, 0.3, 1.6), o: T.on(3, 3, 0.3, 1.6) * T.off(3, 4) });
        s.text(388, 335, 'mix', { anchor: 'end', o: T.on(3, 4, 0.4, 1.2) });
        s.list(400, 318, MIX, { w: C, h: 34, size: 16, o: T.on(3, 4, 0.5, 1.4), lit: T.on(3, 4, 0.3, 2) });
        s.arrow([[469, 358], [469, 382]], { p: T.on(3, 5) });
        s.box(415, 388, 108, 40, { label: 'twenty', mono: true, fill: 'green', o: T.on(3, 5, 0.5, 0.6) });
        s.text(400, 408, 'the last step writes', { size: 17, tone: 'soft', anchor: 'end', o: T.on(3, 5) });
      }
    });

    // the work for the whole answer
    s.group({ o: count }, () => {
      s.text(24, 34, 'to write', { size: 17, tone: 'soft', anchor: 'start' });
      s.text(118, 34, 'without the piles', { anchor: 'start', weight: 500, o: T.on(4, 0) });
      s.text(336, 34, 'with the piles', { anchor: 'start', weight: 500, o: T.on(4, 1) });
      WRITTEN.forEach((word, i) => {
        const y = 64 + i * 48, many = 4 + i, first = i === 0;
        s.text(24, y + 15, word, { mono: true, anchor: 'start', size: 18, o: T.on(4, 0, 0.3, 0.2 + i * 0.1) });
        const a = T.on(4, 0, 0.3, 0.8 + i * 0.5), b = T.on(4, 1, 0.3, 0.2 + i * 0.35);
        for (let k = 0; k < many; k++) {
          s.box(118 + k * 22, y + 5, 18, 18, { fill: 'amber', radius: 3, o: a });
          s.box(336 + k * 22, y + 5, 18, 18, { fill: first || k === many - 1 ? 'amber' : 'violet', radius: 3, o: b });
        }
        s.text(316, y + 15, many, { size: 18, anchor: 'end', o: a });
        s.text(536, y + 15, first ? 4 : 1, { size: 18, anchor: 'end', o: b });
      });
      const sum = T.on(4, 0, 0.4, 3.6), less = T.on(4, 1, 0.4, 2);
      s.line([[118, 312], [318, 312]], { tone: 'rule', o: sum });
      s.line([[336, 312], [538, 312]], { tone: 'rule', o: less });
      s.text(24, 338, 'in all', { size: 17, tone: 'soft', anchor: 'start', o: sum });
      s.text(318, 338, '30', { size: 30, weight: 600, anchor: 'end', o: sum });
      s.text(537, 338, '8', { size: 30, weight: 600, anchor: 'end', tone: 'green', o: less });
      s.box(118, 388, 18, 18, { fill: 'amber', radius: 3, o: T.on(4, 0) });
      s.text(144, 397, 'goes through\nthe model', { size: 17, tone: 'soft', anchor: 'start', o: T.on(4, 0) });
      s.box(336, 388, 18, 18, { fill: 'violet', radius: 3, o: T.on(4, 1) });
      s.text(362, 397, 'only its card\nis used', { size: 17, tone: 'soft', anchor: 'start', o: T.on(4, 1) });
    });
  },
};
