import { clamp, lerp } from '../kit/sheet.mjs';

// The trained transformer of the page's demo reads 4 2 7 en: the first 6 of the 72 numbers of each token, and 6 of its 112 scores.
const WORDS = ['4', '2', '7', 'en'], IDS = [9, 7, 12, 2];
const LISTS = [[-1.87, -1.23, -1.71, -0.29, 1.25, -0.23], [0.02, -0.85, 1.77, 0.04, -1.02, -0.38], [-1.04, 1.63, -0.58, -0.33, 0.6, 1.46], [-0.43, -2.56, 0.71, 1, 1.22, -0.09]];
const AFTER = [[-1.5, -1.04, -4.04, -1.41, 2.07, 0.35], [0.07, -0.47, -1.89, -0.51, -0.18, 0.29], [0.24, 1.62, -0.54, -1.84, 2.65, -0.63], [-0.52, -1.67, -1.39, 0.52, 0.02, 0.07]];
const NAMES = ['four', 'forty', 'six', 'five', 'nine', 'three'], SCORES = [[10.8, 7.6, -1.4, 3, 3.1, 3.2], [9.7, 5.7, 0.7, 0.7, 3.4, 0.3], [-2.5, -1.3, -3, -4.4, -3.4, -3.5], [17.7, 7.8, 6.9, 6.8, 6.5, 6.4]];
const FOUR = [0.71, -1.28, 0.68, -0.66, 0.5, -0.2];
const TABLE = [['en', LISTS[3]], ['2', LISTS[1]], ['4', LISTS[0]], ['7', LISTS[2]], ['four', FOUR]]; // in the order of the word list
const BODIES = ['window', 'RNN', 'LSTM', 'transformer'];

export default {
  title: 'The model in ten lines',
  alt: 'A plan with three parts, emb, body and out. Four tokens go in. emb looks up a list of 72 numbers for each, body gives back four lists of the same size, and out turns each into 112 scores. Then the body is taken out and another one is plugged in.',
  code: `class Model(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.emb = nn.Embedding(112, 72)
        self.body = body
        self.out = nn.Linear(72, 112)
    def forward(self, ids):
        x = self.emb(ids)
        x = self.body(x)
        return self.out(x)`,
  steps: [
    { name: 'A plan', lines: [[1]], say: 'A class is a plan, like the plan of a house. | It has room for three parts. Nothing runs yet.' },
    { name: 'Set out the parts', lines: [[2, 3, 4, 5, 6], [3], [4], [5], [6]], say: 'When we build a model, this part runs once. Self means: this model. | Line 3 is a fixed phrase. Skip it. | The first part is a table: a row of 72 numbers for each of the 112 tokens. | The body comes from outside, and we plug it in. | The last part is a machine: 72 numbers in, 112 scores out.' },
    { name: 'Use the model', lines: [[7, 8, 9, 10], [8], [9], [10]], say: 'Forward runs whenever we use the model. Here come four tokens. | The table gives a row for each, so 4 lists. | The body works on them, and gives back 4 of the same size. | The last part turns every list into scores, one for each of the 112 tokens.' },
    { name: 'Pick a word', lines: [[10]], say: 'For the next word, only the last row counts. | Its highest score is 17.7, for “four”.' },
    { name: 'Swap the body', lines: [[5, 9]], say: 'Now take this body out, | and plug in another one. | The rest of the model stays as it is.' },
  ],
  poster: [2, 2],
  stage(s, T) {
    const Y = 54, H = 60, AT = { emb: 36, body: 210, out: 384 }, W = 140;
    const plan = T.on(0, 1, 0.5, 0.2), lit = (cue, part) => T.on(2, cue, 0.3) * (cue < 3 ? T.off(2, cue + 1, 0.3) : T.off(3, 0, 0.3));

    // the plan: a dashed frame with three empty places, which the parts fill
    s.text(24, 22, 'Model', { mono: true, anchor: 'start', size: 19, o: T.on(0, 0, 0.5, 0.3) });
    s.text(88, 22, 'only a plan', { anchor: 'start', tone: 'soft', o: T.on(0, 0, 0.5, 0.3) * T.off(1, 0) });
    s.text(88, 22, 'built once, from the plan', { anchor: 'start', tone: 'soft', o: T.on(1, 0) * T.off(2, 0) });
    s.text(88, 22, 'used again and again', { anchor: 'start', tone: 'soft', o: T.on(2, 0) * T.off(4, 0) });
    s.box(20, 40, 520, 88, { fill: 'none', dash: true, o: T.on(0, 0, 0.5, 0.3) * T.off(1, 0) });
    s.box(20, 40, 520, 88, { fill: 'none', o: T.on(1, 0) });
    for (const [part, x] of Object.entries(AT)) s.box(x, Y, W, H, { fill: 'none', dash: true, label: `self.${part}`, mono: true, size: 20, tone: 'soft', o: plan * T.off(1, { emb: 2, body: 3, out: 4 }[part], 0.4, part === 'body' ? 1.2 : 0.2) });

    s.box(AT.emb, Y, W, H, { fill: 'blue', label: 'self.emb', sub: '112 rows of 72', mono: true, size: 20, o: T.on(1, 2) * T.off(4, 0, 0.2), lit: Math.max(T.on(1, 2) * T.off(1, 3), lit(1)) });
    s.box(AT.out, Y, W, H, { fill: 'blue', label: 'self.out', sub: '72 in, 112 out', mono: true, size: 20, o: T.on(1, 4) * T.off(4, 0, 0.2), lit: Math.max(T.on(1, 4) * T.off(2, 0), lit(3)) });
    if (T.on(4, 0) > 0) for (const part of ['emb', 'out']) s.box(AT[part], Y, W, H, { fill: 'blue', label: `self.${part}`, mono: true, size: 20, o: T.on(4, 0, 0.2) }); // every body has its own length of list, so no sizes here
    s.text(540, 22, 'self: this model', { anchor: 'end', size: 18, weight: 500, o: T.on(1, 0, 0.4, 2.6) * T.off(2, 0) });
    // the body comes from outside; later it changes places with others
    const shelf = i => 24 + i * 130, swap = [[4, 0, 0.7, 3, -1], [4, 1, 0.2, 1, 1], [4, 2, 0.1, 1, -1], [4, 2, 0.6, 2, 1]];
    if (T.on(4, 0) < 0.01) {
      const p = T.on(1, 3, 0.9, 0.5), o = T.on(1, 3, 0.3);
      s.box(AT.body, lerp(330, Y, p), W, H, { fill: 'violet', label: p > 0.95 ? 'self.body' : 'body', sub: '72 in, 72 out', mono: true, size: 20, o, lit: Math.max(T.on(1, 3) * T.off(1, 4), lit(2)) });
      s.text(280, 410, 'made somewhere else', { tone: 'soft', o: o * T.off(1, 3, 0.4, 0.5) });
    } else {
      s.text(280, 152, 'self.body', { mono: true, size: 19, o: T.on(4, 0) });
      s.text(280, 326, 'four kinds of body that come later in this post', { tone: 'soft', o: T.on(4, 0, 0.4, 0.6) });
      s.text(280, 354, 'any body fits that gives back lists of the same size', { tone: 'soft', o: T.on(4, 0, 0.4, 0.6) });
      BODIES.forEach((name, i) => {
        // 1 when this body stands in the model
        let there = i === 3 ? 1 : 0;
        for (const [step, cue, late, who, way] of swap) if (who === i) there += way * T.on(step, cue, 0.8, late);
        there = clamp(there);
        s.box(shelf(i), 250, 122, 46, { fill: 'none', dash: true, o: T.on(4, 0, 0.4, 0.6) * there });
        s.box(lerp(shelf(i), AT.body, there), lerp(250, Y, there), lerp(122, W, there), lerp(46, H, there), { fill: 'violet', label: name, size: 19, o: i === 3 ? 1 : T.on(4, 0, 0.4, 0.6) });
      });
      s.text(106, 152, 'stays', { tone: 'green', weight: 500, size: 19, o: T.on(4, 2) }); s.text(454, 152, 'stays', { tone: 'green', weight: 500, size: 19, o: T.on(4, 2) });
    }

    // a plan and what is built from it
    const house = (x, { o, built }) => {
      if (o < 0.01) return;
      s.raw(`<g opacity="${o.toFixed(2)}" fill="${built ? '#e3e8f5' : 'none'}" stroke="${built ? '#14204a' : '#7f8cb8'}" stroke-width="2" stroke-linejoin="round"${built ? '' : ' stroke-dasharray="6 5"'}><path d="M${x} 262L${x + 60} 208L${x + 120} 262V346H${x}Z"/><rect x="${x + 48}" y="298" width="26" height="48"${built ? ' fill="#ffe48a"' : ''}/><rect x="${x + 14}" y="280" width="24" height="22"${built ? ' fill="#fff"' : ''}/><rect x="${x + 84}" y="280" width="24" height="22"${built ? ' fill="#fff"' : ''}/></g>`);
      s.text(x + 60, 372, built ? 'the house' : 'the plan', { tone: 'soft', o });
    };
    const homes = T.off(1, 1);
    house(110, { o: T.on(0, 0, 0.5, 1) * homes });
    s.arrow([[256, 290], [304, 290]], { p: T.on(1, 0, 0.4, 0.3), o: homes });
    house(326, { o: T.on(1, 0, 0.5, 0.6) * homes, built: true });

    // step 1: what the table looks like, and what the machine does
    const table = T.on(1, 2, 0.5, 0.8) * T.off(1, 3);
    s.arrow([[106, 176], [106, 122]], { p: T.on(1, 2, 0.4, 0.6), o: T.off(1, 3) });
    TABLE.forEach(([word, numbers], i) => {
      const y = 190 + i * 38;
      s.text(78, y + 16, word, { mono: true, anchor: 'end', o: table });
      s.list(90, y, numbers, { w: 54, h: 32, size: 16, most: 3, o: table });
    });
    s.text(430, 206, 'and 66 more', { anchor: 'start', tone: 'soft', o: table });
    s.text(430, 320, 'a row for\neach token', { anchor: 'start', tone: 'soft', o: table });
    s.text(250, 404, '… and 107 more rows', { tone: 'soft', o: table });
    const works = T.on(1, 4, 0.4, 1.2) * T.off(2, 0);
    s.list(60, 250, FOUR, { w: 20, h: 30, numbers: false, most: 2, o: works }); s.text(120, 304, '72 numbers', { tone: 'soft', o: works });
    s.arrow([[186, 265], [214, 265]], { p: T.on(1, 4, 0.3, 1.8), o: works });
    s.box(220, 240, 104, 50, { fill: 'blue', label: 'self.out', mono: true, size: 19, o: works });
    s.arrow([[330, 265], [354, 265]], { p: T.on(1, 4, 0.3, 2.6), o: works });
    s.list(360, 250, [...SCORES[3], 1, 4, -2], { w: 20, h: 30, numbers: false, most: 18, o: T.on(1, 4, 0.4, 2.8) * works }); s.text(448, 304, '112 scores', { tone: 'soft', o: T.on(1, 4, 0.4, 2.8) * works });

    // steps 2 and 3: four tokens go through
    const R = 206, all = T.off(4, 0), C = 56, X = 124, row = i => R + i * 38, only = i => (i < 3 ? lerp(1, 0.25, T.on(3, 0, 0.5, 1)) : 1) * all;
    const looked = i => T.on(2, 1, 0.4, 0.5 + i * 0.35), worked = T.on(2, 2, 0.5, 1.1), scored = T.on(2, 3, 0.5, 1);
    s.text(92, 188, 'ids', { mono: true, o: T.on(2, 0, 0.4, 2) * all });
    s.text(X + 4, 188, 'x', { mono: true, size: 19, anchor: 'start', o: T.on(2, 1) * T.off(2, 3, 0.3, 0.9) });
    s.text(X + 28, 188, '4 lists of 72 numbers', { anchor: 'start', tone: 'soft', o: T.on(2, 1, 0.4, 1.6) * T.off(2, 3, 0.3, 0.9) });
    const best = T.on(3, 1, 0.4, 0.3) * all;
    WORDS.forEach((word, i) => {
      const come = T.on(2, 0, 0.4, 2 + i * 0.2);
      s.token(20, row(i), word, { w: 42, h: 32, fill: worked < 0.5 && T.off(2, 2) > 0.5 || i === 3 && T.on(3, 0) > 0 ? 'amber' : 'white', o: come * only(i) });
      s.text(92, row(i) + 16, IDS[i], { size: 18, o: come * only(i) });
      s.list(X, row(i), LISTS[i], { w: C, h: 32, size: 16, most: 3, o: looked(i) * (1 - worked) });
      s.list(X, row(i), AFTER[i], { w: C, h: 32, size: 16, most: 3, o: worked * (1 - scored) });
      s.list(X, row(i), i === 3 && best > 0.01 ? ['', ...SCORES[i].slice(1)] : SCORES[i], { w: C, h: 32, size: 16, digits: 1, most: 18, o: scored * only(i) });
    });
    s.text(512, 282, 'and 66\nmore', { tone: 'soft', o: T.on(2, 1, 0.4, 1.6) * (1 - scored) });
    s.text(512, 282, 'and 106\nmore', { tone: 'soft', o: scored * T.off(3, 0) });
    s.text(512, 326, 'and 106\nlower', { tone: 'soft', o: T.on(3, 0) * all });
    NAMES.forEach((name, i) => s.text(X + (i + 0.5) * C, 188, name, { mono: true, size: 17, o: scored * all }));
    const pair = (cue, up, down, late) => {
      const o = T.on(2, cue) * T.off(...(cue < 3 ? [2, cue + 1] : [3, 0]));
      s.arrow([[up, 172], [up, 120]], { p: T.on(2, cue, 0.4), o }); s.arrow([[down, 120], [down, 172]], { p: T.on(2, cue, 0.4, late), o });
    };
    pair(1, 92, 150, 0.4); pair(2, 255, 305, 0.9); pair(3, 415, 455, 0.8);

    // step 3: the best score of the last row
    if (best > 0.01) s.box(X, row(3), C, 32, { fill: 'green', label: '17.7', size: 17, lit: best, o: all });
    s.arrow([[X + C / 2, row(3) + 38], [X + C / 2, row(3) + 62]], { p: T.on(3, 1, 0.4, 0.9), o: all });
    s.token(X + C / 2 - 34, row(3) + 66, 'four', { w: 68, h: 34, fill: 'green', o: T.on(3, 1, 0.4, 1.2) * all });
    s.text(212, row(3) + 83, 'the highest score', { anchor: 'start', tone: 'soft', o: T.on(3, 1, 0.4, 1.2) * all });
  },
};
