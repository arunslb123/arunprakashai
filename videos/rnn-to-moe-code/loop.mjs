import { FILL, along, lerp } from '../kit/sheet.mjs';

const CLUES = [['fox', 'owl'], ['owl', 'bee'], ['bee', 'cat']];
// The first 3 of the 72 numbers of each token, from the looped transformer of the page's demo: before the first round, and after each of the four.
const WORDS = ['4', '2', '7', 'en'];
const X = [
  [[-0.6, -2.1, -1.2], [-0.1, -1.1, -1.2], [0.7, -1.2, -1], [1.2, 0.7, -1.3]],
  [[-1.5, -1.4, -0.7], [-2, -1.4, 0.3], [-2, -1.3, 0.6], [1.9, 0.5, -0.7]],
  [[-1.8, -0.8, 0.6], [-3.5, -1.2, 2.3], [-4.6, -0.5, 0], [3.1, 0.4, 0.1]],
  [[-1.4, 0.2, 2.2], [-4.7, -0.7, 4], [-5.3, 0.6, -1], [4.5, 0.4, 1.7]],
  [[-0.4, 1.6, 4], [-5.4, 0.2, 5.7], [-5.4, 1.7, -1.7], [5.8, 0.6, 4]],
];
const SHARE = [0.654, 0.994, 1, 1], SAID = ['65%', '99.4%', '100%', '100%'];

export default {
  title: 'Looped: the same layer again',
  alt: 'First half: the box called at holds fox. Looking up fox gives owl, owl gives bee, and bee gives cat. Second half: the lists of 4, 2, 7 and en go four times through one and the same layer, and the share of the word four grows from 65% to 100%.',
  code: `clue = {"fox": "owl", "owl": "bee",
        "bee": "cat"}
at = "fox"
for step in range(3):
    at = clue[at]
    print(at)

for layer in layers * 4:
    x = layer(x)`,
  steps: [
    { name: 'The clues', lines: [[1, 2], [3]], say: 'Here are three clues, in pairs. Fox leads to owl, owl to bee, and bee to cat. | The box called “at” says where we are. We start at fox.' },
    { name: 'Round one', lines: [[4], [5], [5], [6]], say: 'We go round three times. | In round one we look up fox, | and find owl. Owl goes into the box, and fox is gone. | Then we print it.' },
    { name: 'Two more rounds', lines: [[4, 5, 6], [4, 5, 6]], say: 'In round two the box holds owl. We look it up, and find bee. | In round three we look up bee, and find cat.', rest: 0.8 },
    { name: 'One layer, four times', lines: [[5, 9], [8], [8]], say: 'A layer can go round like this too: what comes out goes in again. | Our looped model has only one layer. | Times 4 puts it in the row four times. It is the same one each time.' },
    { name: 'Round and round', lines: [9], rest: 0.9, say: 'The four lists go through the layer, and come out changed. | If the model stopped here, it would say “four”, with a share of 65%. | The new lists go in again. Now the share is over 99%. | In round three it is 100%, | and in round four it stays there.' },
    { name: 'What it gives', lines: [[8, 9]], say: 'That is four rounds of thinking, and only one layer of weights to store.' },
  ],
  poster: [4, 2],
  stage(s, T) {
    const on = ([step, cue, late = 0], seconds = 0.4) => T.on(step, cue, seconds, late), first = T.off(3, 0, 0.5), second = T.on(3, 0, 0.5, 0.4);

    // First half: a trail of clues
    if (first > 0) {
      const rounds = [
        { go: [1, 0, 0.6], ask: [1, 1, 0.5], find: [1, 2], print: [1, 3], end: [2, 0] },
        { go: [2, 0], ask: [2, 0, 1.6], find: [2, 0, 2.3], print: [2, 0, 3.4], end: [2, 1] },
        { go: [2, 1], ask: [2, 1, 0.5], find: [2, 1, 1.4], print: [2, 1, 2.4], end: [3, 0] },
      ];
      const Y = i => 60 + i * 58, trail = ['fox', 'owl', 'bee', 'cat'];
      s.text(24, 34, 'clue', { mono: true, anchor: 'start', size: 19, o: first });
      CLUES.forEach(([label, contents], i) => {
        const o = first * T.on(0, 0, 0.5, 1.4 + i * 1.3), asked = on(rounds[i].ask) * (1 - on(rounds[i].end)), cy = Y(i) + 23;
        s.box(24, Y(i), 256, 46, { fill: 'violet', o, lit: asked });
        s.box(34, Y(i) + 6, 84, 34, { label, mono: true, fill: asked > 0.5 ? 'amber' : 'white', o });
        s.arrow([[126, cy], [178, cy]], { o }); s.box(186, Y(i) + 6, 84, 34, { label: contents, mono: true, o });
      });
      // the box
      const here = first * T.on(0, 1), now = rounds.filter(round => on(round.find, 1) === 1).length, moving = rounds.findIndex(round => on(round.find, 1) > 0 && on(round.find, 1) < 1);
      s.text(372, 88, 'at', { mono: true, anchor: 'start', size: 19, o: here });
      s.box(372, 106, 164, 70, { o: here });
      const leaves = moving >= 0 ? on([...rounds[moving].find.slice(0, 2), (rounds[moving].find[2] ?? 0) + 0.3], 0.5) : 0;
      s.box(404, 120, 100, 42, { label: trail[now], mono: true, size: 21, fill: 'amber', o: here * (1 - leaves) });
      if (leaves > 0) s.strike({ x: 404, y: 120, w: 100, h: 42 }, { o: first * (1 - leaves) });
      rounds.forEach((round, i) => {
        const asked = on(round.ask, 0.5), found = on(round.find, 1), gone = first * (1 - on(round.end));
        s.arrow([[366, 136], [286, Y(i) + 17]], { dash: true, p: asked, o: gone * (1 - on(round.find)) });
        s.arrow([[286, Y(i) + 29], [366, 146]], { p: found, o: gone });
        if (found > 0 && found < 1) { const [x, y] = along([[186, Y(i) + 6], [404, 120]], found); s.box(x, y, lerp(84, 100, found), lerp(34, 42, found), { label: trail[i + 1], mono: true, size: lerp(19, 21, found), fill: 'amber' }); }
      });
      // which round it is, and what has been printed
      const turning = rounds.findLastIndex(round => on(round.go) > 0);
      s.text(24, 286, 'round', { anchor: 'start', size: 18, tone: 'soft', o: first * T.on(1, 0) });
      [0, 1, 2].forEach(i => s.box(84 + i * 48, 266, 40, 40, { label: String(i + 1), fill: i === turning ? 'mark' : 'white', o: first * T.on(1, 0) }));
      const paper = first * T.on(1, 0);
      s.text(372, 240, 'printed', { anchor: 'start', size: 18, tone: 'soft', o: paper });
      s.box(372, 258, 164, 116, { o: paper });
      rounds.forEach((round, i) => s.text(390, 282 + i * 34, trail[i + 1], { mono: true, anchor: 'start', size: 19, o: first * on(round.print) }));
    }

    // Second half: a layer that is used again
    if (second > 0) {
      const rounds = [{ go: [4, 0], long: 3, say: [4, 1, 0.8] }, { go: [4, 2], long: 1.8, say: [4, 2, 2.4] }, { go: [4, 3], long: 1.3, say: [4, 3, 1.3] }, { go: [4, 4], long: 1.2, say: [4, 4, 1.2] }];
      const copies = T.on(3, 2, 0.8, 0.2), now = rounds.findLastIndex(round => on(round.go) > 0), CX = [67, 129, 191, 253];
      s.text(24, 30, copies > 0.5 ? 'layers * 4' : 'layers', { mono: true, anchor: 'start', size: 18, o: second * T.on(3, 1) });
      for (const i of [3, 2, 1, 0]) s.box(lerp(174, 174 + i * 92, copies), 14, 84, 34, { label: 'layer', mono: true, size: 18, fill: 'blue', lit: i === now ? T.off(5, 0) : i === 0 ? T.on(5, 0, 0.6, 1.2) : 0, o: (i ? (copies > 0 ? 1 - 0.75 * T.on(5, 0, 0.6, 1.2) : 0) : T.on(3, 1)) * second });

      // the lists go into the layer, and the new ones come back below
      const lists = (values, x, y, scale, o) => s.group({ x, y, scale, o }, () => values.forEach((list, i) => s.list(CX[i] - 160 - 28, -42, list, { down: true, w: 56, h: 28, size: 17, digits: 1, most: 5 })));
      const part = (round, from, to) => { const p = Math.max(0, Math.min(1, (T.t - T.time(round.go[0], round.go[1]) - from * round.long) / ((to - from) * round.long))); return p < 0.5 ? 2 * p * p : 1 - 2 * (1 - p) ** 2; };
      s.text(24, 86, 'x', { mono: true, anchor: 'start', size: 19, o: second });
      WORDS.forEach((word, i) => s.token(CX[i] - 20, 70, word, { w: 40, h: 32, o: second }));
      const going = now >= 0 ? part(rounds[now], 0, 0.35) : 0, working = now >= 0 ? part(rounds[now], 0.3, 0.45) * (1 - part(rounds[now], 0.55, 0.65)) : 0, coming = now >= 0 ? part(rounds[now], 0.55, 1) : 0;
      s.arrow([[290, 150], [362, 150]], { o: second }); s.arrow([[450, 202], [450, 226], [160, 226], [160, 202]], { o: second });
      if (now < 0) lists(X[0], 160, 150, 1, second);
      else {
        lists(X[now], 160, 150, 1, coming > 0 ? 0.35 * (1 - coming) : lerp(1, 0.35, going));
        if (going < 1) lists(X[now], lerp(160, 450, going), 150, lerp(1, 0.4, going), 1 - 0.3 * going);
        if (coming > 0) { const [x, y] = along([[450, 150], [450, 226], [160, 226], [160, 150]], coming); lists(X[now + 1], x, y, lerp(0.4, 1, Math.max(0, coming * 3 - 2)), 1); }
      }

      // both loops have the same shape, so a dot goes round in both
      const hint = T.on(3, 0, 2.6, 1), before = T.show([3, 0], [3, 1]), ring = y => { if (hint > 0 && hint < 1) { const [px, py] = along([[290, y], [450, y], [450, y + 76], [160, y + 76], [160, y + 52]], hint); s.raw(`<circle cx="${px}" cy="${py}" r="8" fill="${FILL.amber[0]}" stroke="${FILL.amber[1]}"/>`); } };
      s.arrow([[290, 318], [362, 318]], { o: before }); s.arrow([[450, 358], [450, 394], [160, 394], [160, 370]], { o: before });
      ring(318); ring(150);
      s.box(36, 284, 248, 70, { label: 'at', mono: true, size: 21, o: before }); s.box(370, 284, 160, 70, { label: 'clue', mono: true, size: 21, fill: 'violet', o: before });
      s.box(370, 104, 160, 92, { label: 'layer', sub: T.on(5, 0, 0.4, 1.2) > 0.5 ? 'stored once' : T.on(3, 2, 0.4, 2) > 0.5 ? 'the same one' : undefined, mono: true, size: 21, fill: 'blue', lit: Math.max(working, T.on(5, 0)), o: second });

      // what the last step would say after each round
      s.text(24, 262, 'If it stops after', { anchor: 'start', size: 18, tone: 'soft', o: second * T.on(4, 1) });
      rounds.forEach((round, i) => {
        const o = on(round.say), y = 294 + i * 36;
        s.text(24, y, i ? `${i + 1} rounds` : '1 round', { anchor: 'start', size: 18, o });
        s.bar(112, y - 10, 250, 20, SHARE[i] * on(round.say, 0.7), { fill: 'green', o });
        s.text(374, y, 'four', { mono: true, anchor: 'start', size: 18, o }); s.text(536, y, SAID[i], { anchor: 'end', size: 18, o });
      });
    }
  },
};
