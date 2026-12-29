import { lerp } from '../kit/sheet.mjs';

// Made-up scores and contents, the same as in the main post. A score of s counts as e to the power of s people.
const SCORES = [1, 3, 2], HEIGHTS = [10, 20, 30], PEOPLE = SCORES.map(Math.exp);
const TOP = [0, 27.2, 428.9, 650.6], BOTTOM = [0, 2.72, 22.8, 30.19];
const TALL = 2.7, WIDE = 18; // how high one unit of height is drawn, and how far apart the people stand

/** One person, `h` high, with the feet at x, y. `part` below 1 draws only that much of the width. */
const person = (x, y, h, part, id) => {
  const w = 14, head = Math.min(6, h * 0.17), body = h - head * 2 - 1;
  const shape = `<circle cx="${x}" cy="${y - h + head}" r="${head}"/><rect x="${x - w / 2 + 1}" y="${y - body}" width="${w - 2}" height="${body}" rx="4"/>`;
  return part >= 1 ? shape : `<clipPath id="${id}"><path d="M${x - w / 2} ${y - h - 2}h${w * part}v${h + 4}h${-w * part}z"/></clipPath><g clip-path="url(#${id})">${shape}</g>`;
};
/** A group of `many` people in rows of ten. The last bit of a person stands at the end of the first row. Its left foot is at 0, 0. */
const crowd = (many, height) => {
  const h = height * TALL, out = [];
  for (let i = 0; i < Math.ceil(many); i++) {
    const row = i === 20 ? 0 : Math.floor(i / 10), place = i === 20 ? 10 : i % 10;
    out.push(person(place * WIDE + 7, -row * (h + 6), h, Math.min(1, many - i), `cut${height}`));
  }
  return out.join('');
};

export default {
  title: 'FlashAttention keeps two totals',
  alt: 'Three groups of people leave a cinema one after the other. For each group, the people are added to one total and their heights to another, and the score is forgotten. At the end 650.6 divided by 30.19 is 21.55, the average.',
  code: `scores = [1, 3, 2]
heights = [10, 20, 30]
top, bottom = 0, 0
for score, height in zip(scores, heights):
    people = exp(score)
    top = top + people * height
    bottom = bottom + people
print(top / bottom)`,
  steps: [
    { name: 'Two empty totals', lines: [[1], [2], [3]], say: 'A word looks back at three others, and gives each of them a score. | Their contents are one number each. Think of it as a height. | We want the average height, so two totals start at zero.' },
    { name: 'The first group', lines: [[4], [5], [6], [7], [4]], say: 'Picture people leaving a cinema. The first group has a score of 1, and is 10 tall. | A fixed rule, {exp~E X P}, turns a score of 1 into 2.72 people. | Their heights, 27.2 in all, go into “top”. | The people go into “bottom”. | Now we can forget the score.' },
    { name: 'The second group', lines: [[4, 5], [6], [7]], say: 'A score of 3 counts as many more: 20.09 people, each 20 tall. | Their heights, 401.7 in all, go into “top”, | and the people go into “bottom”.' },
    { name: 'The third group', lines: [[4, 5], [6, 7]], say: 'A score of 2 counts as 7.39 people, each 30 tall. | Their heights and the people go into the totals.' },
    { name: 'Divide once', lines: [[8], [], []], say: 'Divide once, at the end. The average height is 21.55, and that is the mix. | For a long text, keeping every score and every share takes 8.6 gigabytes. | Two totals for each token take 17 megabytes, 500 times less.' },
  ],
  poster: [2, 1],
  stage(s, T) {
    const rounds = [
      { come: [1, 0], count: [1, 1], top: [1, 2], bottom: [1, 3], go: [1, 4] },
      { come: [2, 0], count: [2, 0, 1.6], top: [2, 1], bottom: [2, 2], go: [3, 0] },
      { come: [3, 0], count: [3, 0, 1], top: [3, 1], bottom: [3, 1, 1.4], go: [4, 0] },
    ];
    const on = ([step, cue, late = 0], seconds = 0.4) => T.on(step, cue, seconds, late);
    const now = rounds.findLastIndex(round => on(round.come) > 0), end = T.on(4, 1), here = 1 - end;

    // the two lists. A score that has been counted is struck out and fades
    const W = 52;
    s.group({ o: here }, () => {
      s.text(24, 33, 'scores', { mono: true, anchor: 'start', size: 19 });
      s.text(24, 77, 'heights', { mono: true, anchor: 'start', size: 19, o: T.on(0, 1) });
      SCORES.forEach((score, i) => {
        const gone = on(rounds[i].go, 0.5), x = 118 + i * W;
        s.box(x, 16, W - 6, 34, { label: score, size: 19, fill: i === now && gone < 1 ? 'amber' : 'white', o: 1 - gone * 0.65 });
        s.strike({ x: x + 6, y: 16, w: W - 18, h: 34 }, { p: gone, o: 0.8 });
        s.box(x, 60, W - 6, 34, { label: HEIGHTS[i], size: 19, fill: i === now && gone < 1 ? 'amber' : 'white', o: T.on(0, 1, 0.3, 0.2 * i) * (1 - gone * 0.65) });
      });

      s.box(362, 22, 160, 66, { fill: 'amber', label: 'a word', sub: 'looks back at three', size: 19, o: T.off(1, 0) });
      s.arrow([[356, 33], [284, 33]], { p: T.on(0, 0, 0.6, 0.6), o: T.off(1, 0) });

      // one person for each height, until the groups come
      SCORES.forEach((_, i) => {
        s.group({ x: 134 + i * W, y: 212, o: T.on(0, 1, 0.4, 1.6 + 0.3 * i) * T.off(1, 0, 0.3) }, () => s.raw(`<g fill="#6483ec">${person(7, 0, HEIGHTS[i] * TALL, 1)}</g>`));
      });

      // the door
      const door = T.on(1, 0, 0.5) * T.off(4, 0, 0.5);
      s.box(24, 196, 66, 122, { fill: 'grey', o: door });
      s.box(34, 206, 46, 112, { fill: 'deep', radius: 2, o: door });
      s.text(57, 180, 'exit', { size: 17, tone: 'soft', o: door });
      s.line([[14, 318], [300, 318]], { tone: 'rule', o: door });
      s.text(24, 140, 'people', { mono: true, anchor: 'start', size: 19, o: now >= 0 ? on(rounds[now].count) * (1 - on(rounds[now].go, 0.3)) : 0 });

      if (now >= 0) {
        const round = rounds[now], many = PEOPLE[now], come = on(round.come, 1), go = on(round.go, now < 2 ? 0.6 : 0.3);
        s.text(104, 140, many.toFixed(2), { size: 22, weight: 600, anchor: 'start', o: on(round.count) * (1 - go) });
        s.group({ x: lerp(60, 122, come) + (now < 2 ? go * 190 : 0), y: 316, o: Math.min(come, 1 - go) }, () => s.raw(`<g fill="#6483ec">${crowd(many, HEIGHTS[now])}</g>`));
        s.text(120, 338, `each ${HEIGHTS[now]} tall`, { size: 17, tone: 'soft', anchor: 'start', o: come * (1 - go) });
      }

      if (now >= 0) {
        const round = rounds[now], o = on(round.top) * (1 - on(round.go, 0.3));
        s.text(120, 386, `${PEOPLE[now].toFixed(2)} × ${HEIGHTS[now]} = ${(PEOPLE[now] * HEIGHTS[now]).toFixed(1)}`, { size: 22, anchor: 'start', o });
      }

      // the two totals, one over the other, as in a division
      const totals = T.on(0, 2), move = T.on(4, 0, 0.7, 0.4);
      const total = (name, sub, y, values, which, digits) => {
        let value = 0;
        rounds.forEach((round, i) => { if (on([round[which][0], round[which][1], (round[which][2] ?? 0) + (which === 'top' ? 1.3 : 0.8)], 0.2) > 0.5) value = values[i + 1]; });
        const busy = Math.max(0, ...rounds.map(round => { const p = on([round[which][0], round[which][1], (round[which][2] ?? 0) + (which === 'top' ? 1.1 : 0.6)], 0.2), q = on([round[which][0], round[which][1], (round[which][2] ?? 0) + (which === 'top' ? 2 : 1.5)], 0.3); return p * (1 - q); }));
        s.text(446, y - 20, name, { mono: true, size: 19, o: totals });
        s.box(376, y, 140, 50, { fill: 'violet', label: value ? value.toFixed(digits) : '0', size: 24, weight: 600, o: totals, lit: busy });
        s.text(446, y + 68, sub, { size: 17, tone: 'soft', o: totals });
      };
      s.group({ x: -270 * move }, () => {
        total('top', 'heights added up', 150, TOP, 'top', 1);
        s.line([[366, 243], [526, 243]], { tone: 'ink', o: totals });
        total('bottom', 'people so far', 288, BOTTOM, 'bottom', 2);
      });

      // what is added appears beside its total and moves into it
      rounds.forEach((round, i) => {
        for (const [which, words, y] of [['top', `+ ${(PEOPLE[i] * HEIGHTS[i]).toFixed(1)}`, 175], ['bottom', `+ ${PEOPLE[i].toFixed(2)}`, 313]]) {
          const p = on([round[which][0], round[which][1], (round[which][2] ?? 0) + (which === 'top' ? 0.6 : 0.1)], 0.8);
          if (p > 0 && p < 1) s.text(lerp(352, 370, p), y, words, { anchor: 'end', size: 20, weight: 600, tone: 'violet', o: Math.min(1, p * 5, (1 - p) * 5) });
        }
      });
      s.text(300, 243, '=', { size: 34, o: T.on(4, 0, 0.3, 1.1) });
      s.box(340, 208, 150, 70, { fill: 'green', label: '21.55', size: 32, weight: 600, o: T.on(4, 0, 0.4, 1.9) });
      s.text(415, 300, 'the average height,\nand the mix', { size: 18, tone: 'soft', o: T.on(4, 0, 0.4, 1.9) });
    });
    const less = T.on(4, 2);
    s.group({ o: T.on(4, 1, 0.4, 0.5) }, () => {
      s.text(24, 50, 'a text of 16,384 tokens', { size: 20, weight: 500, anchor: 'start' });
      s.text(24, 116, 'the plain way keeps every score and share', { anchor: 'start' });
      s.bar(24, 134, 420, 40, T.on(4, 1, 1.5, 0.5), { fill: 'coral' });
      s.text(536, 154, '8.6 GB', { size: 22, weight: 600, anchor: 'end', o: T.on(4, 1, 0.4, 1.8) });
      s.text(24, 236, 'FlashAttention keeps two totals for each token', { anchor: 'start', o: less });
      s.bar(24, 254, 420, 40, 17.3 / 8606.7, { fill: 'green', o: less });
      s.text(536, 274, '17 MB', { size: 22, weight: 600, anchor: 'end', o: less });
      s.box(24, 340, 230, 52, { fill: 'green', label: '500 times less', size: 22, weight: 600, o: T.on(4, 2, 0.4, 1.8) });
    });
  },
};
