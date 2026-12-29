import { FILL, along, lerp } from '../kit/sheet.mjs';

// The lookup of the main post, with its made-up numbers. The scores, the shares and the mix are what the three lines print.
const TAPE = ['4', '2', '7', 'en', 'four', 'hundred', 'twenty'];
const REQUEST = [1, 3, 7];
const CARDS = [
  { digit: 4, label: [1, 0, 0], place: 'the first digit', score: 1, share: 0.0024, percent: '0.2%' },
  { digit: 2, label: [0, 1, 0], place: 'the second digit', score: 3, share: 0.0179, percent: '1.8%' },
  { digit: 7, label: [0, 0, 1], place: 'the third digit', score: 7, share: 0.9796, percent: '98.0%' },
];

export default {
  title: 'Attention: find the right card',
  alt: 'Three cards for the digits 4, 2 and 7, each with a label and contents. A request is compared with each label and gives the scores 1, 3 and 7. They become shares of 0.2, 1.8 and 98 percent, and the contents are mixed in these shares. The mix is 6.90, almost the 7.',
  code: `scores = labels @ request
shares = scores.softmax(0)
mix = shares @ contents`,
  steps: [
    { name: 'The cards', lines: [], say: 'The model has written four hundred twenty. What comes next? | It has a card for every token. These are for the digits. | The contents say what was read: 4, 2 and 7. | The label says where: first, second or third.' },
    { name: 'The request', lines: [], say: '“Twenty” makes a request: the third digit, please. | In numbers: how much it wants each of the three digits.' },
    { name: 'Scores', lines: [1], say: 'Line 1 compares the request with each label. | Multiply in pairs, then add up. The first card scores 1, | the second 3, | and the third 7. Its label fits best.' },
    { name: 'Shares', lines: [2], say: 'A score says how well a label fits. It can be any number. | Softmax turns the scores into shares that add up to 100 percent. | The best card gets 98 percent.' },
    { name: 'The mix', lines: [[3], [3], [3], []], say: 'Line 3 takes that share of each card’s contents. | A trace of the 4, a little of the 2, nearly all of the 7. | Together that is 6.90, almost the 7. | So the next word is “seven”.' },
  ],
  poster: [4, 2],
  stage(s, T) {
    const W = 44, H = 34, X = 28, TOP = 20, ASK = 80, HEAD = 164, rowY = i => 190 + i * 78, inside = 190;

    // the tape, with the token that asks in amber and an open place at its end
    const places = s.tape(24, TOP, TAPE, { each: i => ({ fill: i === 6 ? 'amber' : 'white', lit: i === 6 ? T.show([1, 0], [1, 1]) : 0 }) }), end = places.at(-1).x + places.at(-1).w + 6;
    s.token(end, TOP, '?', { dash: true, lit: T.off(0, 1), o: T.off(4, 3, 0.2) });
    s.token(end, TOP, 'seven', { fill: 'green', o: T.on(4, 3, 0.4) });

    // the cards: a digit goes from the tape into its card, and then the card gets its label
    CARDS.forEach((card, i) => {
      const y = rowY(i), here = T.on(0, 1, 0.4, 0.3 * i), falls = T.on(0, 2, 0.7, 0.9 + 0.5 * i), marked = T.on(0, 3, 0.4, 1.1 + 0.55 * i);
      s.box(X - 8, y - 8, 222, H + 16, { fill: 'violet', o: here, lit: i === 2 ? T.show([3, 2], [4, 0]) : 0 });
      s.list(X, y, card.label, { w: W, h: H, digits: 0, size: 19, show: () => marked, o: here });
      s.list(inside, y, [card.digit], { w: W, h: H, digits: 0, size: 19, fill: 'white', show: () => (falls >= 1 ? 1 : 0), o: here });
      if (falls > 0 && falls < 1) s.token(lerp(places[i].x, inside, falls), lerp(TOP, y, falls), card.digit, { w: lerp(34, W, falls), h: lerp(38, H, falls) });
      s.text(262, y + H / 2, card.place, { tone: 'soft', anchor: 'start', o: marked * T.off(2, 0) });
    });
    const hidden = T.show([2, 0], [2, 2], 0.3); // while the request is there
    s.text(X, HEAD, 'labels', { mono: true, anchor: 'start', size: 17, o: T.on(0, 3) * (1 - hidden) });
    s.text(242, HEAD, 'contents', { mono: true, anchor: 'end', size: 17, o: T.on(0, 2) * (1 - hidden) });

    // the request comes from the last token, and visits one label after the other
    const asks = T.on(1, 0, 0.6, 1.2), old = lerp(1, 0.35, T.on(3, 0));
    s.group({ x: lerp(places[6].x - 20, X, asks), y: lerp(TOP, ASK, asks), o: T.on(1, 0, 0.2, 1.2) * old }, () => s.list(0, 0, REQUEST, { w: W, h: H, digits: 0, size: 19, fill: 'blue', show: i => T.on(1, 1, 0.3, 0.8 + 0.7 * i) }));
    s.text(172, ASK + H / 2, 'request', { mono: true, anchor: 'start', size: 17, o: asks * old });
    s.text(262, ASK + H / 2, '“the third digit, please”', { tone: 'soft', anchor: 'start', o: asks * T.off(2, 0) });
    const stops = [0, 1, 2].map(i => T.on(2, i ? i + 1 : 0, 0.5, i ? 0 : 0.8)), at = stops.findLastIndex(p => p > 0);
    if (at >= 0) s.list(X, lerp(at ? rowY(at - 1) - H - 2 : ASK, rowY(at) - H - 2, stops[at]), REQUEST, { w: W, h: H, digits: 0, size: 19, fill: 'blue', o: T.off(3, 0) });

    // the scores: first worked out next to their card, then moved to their own column
    const aside = T.on(3, 0, 0.6), scoreX = lerp(470, 268, aside), leave = T.off(4, 0);
    CARDS.forEach((card, i) => {
      const y = rowY(i), when = (late, seconds = 0.3) => T.on(2, i + 1, seconds, 0.3 + late), quick = i ? 0.2 : 0.5, gone = T.off(3, 0, 0.2);
      REQUEST.forEach((asked, k) => s.text(278 + k * 62, y + H / 2, `${asked}×${card.label[k]}`, { mono: true, size: 17, o: when(0.2 + k * quick) * gone }));
      ['+', '+', '='].forEach((sign, k) => s.text(309 + k * 62, y + H / 2, sign, { mono: true, size: 17, tone: 'soft', o: when(0.2 + 2.6 * quick) * gone }));
      s.list(scoreX, y, [card.score], { w: W, h: H, digits: 0, fill: 'white', size: 19, o: when(0.3 + 3 * quick) * leave });
    });
    s.text(scoreX + W / 2, HEAD, 'scores', { mono: true, size: 17, o: T.on(2, 1, 0.4, 1.8) * leave });

    // softmax makes shares; for the mix they move next to the contents
    const shareX = lerp(430, 268, T.on(4, 0, 0.6));
    s.box(330, rowY(0) - 8, 84, 206, { fill: 'grey', label: 'softmax', mono: true, size: 17, o: T.on(3, 1) * leave });
    s.text(shareX, HEAD, 'shares', { mono: true, size: 17, anchor: 'start', o: T.on(3, 1, 0.4, 0.8) });
    CARDS.forEach((card, i) => {
      const y = rowY(i), o = T.on(3, 1, 0.4, 0.8);
      s.text(shareX, y + 7, card.percent, { size: 20, weight: 500, anchor: 'start', o });
      s.bar(shareX, y + 24, 100, 10, card.share * T.on(3, 1, 1.2, 0.9), { o });
    });
    s.text(480, 412, '100% together', { size: 17, tone: 'soft', o: T.on(3, 1, 0.4, 2) * T.off(4, 0) });

    // the contents flow together, each stream as thick as its share, but never thinner than a hair
    [[1, 0, 0.35], [2.5, 1.2, 0.5], [15, 2.6, 1]].forEach(([width, late, scale], i) => {
      const y = rowY(i) + H / 2, into = rowY(1) + H / 2 + (i - 1) * 9, path = [[384, y], [406, y], [440, into], [464, into]], flow = T.on(4, 1, 1.1, late);
      const before = 384 - inside - W / 2, long = 22 + Math.hypot(34, into - y) + 24; // the digit leaves its card, and draws its stream from 384 on
      s.line(path, { width, tone: FILL.violet[i === 2 ? 0 : 1], p: (flow * (before + long) - before) / long });
      if (flow > 0 && flow < 1) {
        const [x, down] = along([[inside + W / 2, y], ...path], flow);
        s.group({ x, y: down, scale }, () => s.token(-17, -19, CARDS[i].digit));
      }
    });
    s.text(502, rowY(1) - 20, 'mix', { mono: true, size: 19, o: T.on(4, 2) });
    s.box(463, rowY(1) - 6, 78, 46, { fill: 'green', label: '6.90', size: 23, o: T.on(4, 2) });
  },
};
