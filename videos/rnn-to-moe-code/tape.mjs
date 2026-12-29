import { lerp } from '../kit/sheet.mjs';

// The tape of 427 in English, with the real places of its tokens in the list of 112.
const WORDS = ['4', '2', '7', 'en', 'four', 'hundred', 'twenty', 'seven', '.'], IDS = [9, 7, 12, 2, 42, 49, 97, 77, 1];
const WIDE = [42, 42, 42, 48, 78, 78, 68, 58, 28], X = WIDE.map((_, i) => 22 + WIDE.slice(0, i).reduce((sum, w) => sum + w + 4, 0));
const LIST = [['.', 1], ['en', 2], ['de', 3], ['fr', 4], ['0', 5], ['1', 6], ['2', 7], ['3', 8], ['4', 9], ['5', 10], ['6', 11], ['7', 12]], LATER = [['four', 42], ['hundred', 49], ['seven', 77], ['twenty', 97]];

export default {
  title: 'Words become numbers',
  alt: 'The tape 4 2 7 en four hundred twenty seven and a full stop. Every token gets its number from a list. Then the row is copied twice, once without the last token and once without the first, so that under every token stands the one that comes next. The first three answers are taken out.',
  code: `asked = ["4", "2", "7", "en"]
answer = say(427, "en") + ["."]
words = asked + answer
ids = [ID[word] for word in words]
reads = ids[:-1]
wants = ids[1:]
wants[:3] = [-100, -100, -100]`,
  steps: [
    { name: 'Question and answer', lines: [[1], [2], [3]], say: 'Here is the question: three digits, and {en~E N} for English. | The program “say” writes the answer in words, and we add a full stop. | Put one behind the other. That is the tape.' },
    { name: 'Words to numbers', lines: [[4]], say: 'A model can only work with numbers. So we look up each word in a list of 112. | The 4 stands at place 9 of the list, so it becomes a 9. | The others get the number of their place too, one after the other.' },
    { name: 'What it reads', lines: [[5]], say: 'Now copy the row, | but leave out the last one. This is what the model reads.' },
    { name: 'What it should want', lines: [[6]], say: 'Copy the row again, | and leave out the first one. | Everything moves one place to the left. | Now the right answer stands under every token. After {en~E N} comes “four”.' },
    { name: 'What nobody can know', lines: [[7]], say: 'After the 4 it should want the 2. But who can know the next digit? | So the first three get minus 100. That means: don’t mark this answer. | Five answers are left to learn from.' },
  ],
  poster: [3, 3],
  stage(s, T) {
    // a token with its number under it
    const card = (x, y, i, { fill = 'white', o = 1, lit = 0, w = WIDE[i], h = 52, number = 1 } = {}) => {
      s.box(x, y, w, h, { fill, o, lit });
      s.text(x + w / 2, y + 17, WORDS[i], { mono: true, size: 17, weight: 500, o });
      s.text(x + w / 2, y + 39, IDS[i], { size: 16, tone: 'soft', o: o * number });
    };
    const quiet = lerp(1, 0.4, T.on(2, 1)) , joined = T.on(0, 2, 0.8, 0.2);

    // step 0: the question, the answer, and one row made of both
    s.text(22, 22, 'asked', { mono: true, anchor: 'start', size: 19, o: T.off(0, 2, 0.4, 0.5) });
    s.text(88, 22, 'the question', { anchor: 'start', tone: 'soft', o: T.on(0, 0) * T.off(0, 2, 0.4, 0.5) });
    s.text(88, 22, 'the tape', { anchor: 'start', tone: 'soft', o: T.on(0, 2, 0.4, 1.2) * T.off(1, 0) });
    const parts = T.on(0, 2, 0.4, 1.2) * T.off(1, 0);
    for (const [from, to, text] of [[X[0], X[3] + WIDE[3], 'the question'], [X[4], X[8] + WIDE[8], 'the answer, in words']]) {
      s.line([[from, 82], [from, 90], [to, 90], [to, 82]], { o: parts });
      s.text((from + to) / 2, 110, text, { tone: 'soft', o: parts });
    }
    s.text(22, 22, 'words', { mono: true, anchor: 'start', size: 19, o: T.on(0, 2, 0.4, 0.9) * quiet });
    const made = T.on(0, 1), away = T.off(0, 2, 0.4);
    s.token(118, 130, '427', { o: made * away }); s.token(176, 130, 'en', { o: made * away });
    s.arrow([[222, 149], [262, 149]], { p: T.on(0, 1, 0.4, 0.3), o: away });
    s.box(268, 128, 90, 42, { label: 'say', mono: true, fill: 'grey', o: made * away, lit: T.on(0, 1, 0.3, 0.6) * T.off(0, 1, 0.4, 2.2) });
    s.arrow([[313, 176], [313, 214]], { p: T.on(0, 1, 0.4, 0.8), o: away });
    s.text(X[4], 206, 'answer', { mono: true, anchor: 'start', size: 19, o: made * away });

    // step 1: look every word up in the list
    const turn = i => (i === 0 ? [1, 1, 1] : [1, 2, 0.2 + (i - 1) * 0.42]), found = i => T.on(turn(i)[0], turn(i)[1], 0.5, turn(i)[2]);
    const book = T.on(1, 0, 0.5, 2) * T.off(2, 0, 0.3), now = WORDS.findLastIndex((_, i) => T.on(turn(i)[0], turn(i)[1], 0.05, turn(i)[2] - (i ? 0 : 0.9)) > 0);
    const put = {};
    const page = (list, x, y, w) => list.forEach(([word, at], k) => {
      const i = WORDS.indexOf(word), cx = x + k * (w + (w > 50 ? 26 : 0)), lit = i >= 0 && i === now;
      s.box(cx, y, w, 52, { fill: lit ? 'amber' : 'white', o: book });
      s.text(cx + w / 2, y + 17, word, { mono: true, size: 17, o: book });
      s.text(cx + w / 2, y + 39, at, { size: 16, tone: 'soft', o: book });
      if (i >= 0) put[i] = [cx + w / 2, y + 39];
      if (w > 50) s.text(cx + w + 13, y + 26, '…', { o: book, tone: 'soft' });
    });
    s.text(22, 178, 'ID', { mono: true, anchor: 'start', size: 19, o: book });
    s.text(54, 178, 'the list of all 112 tokens, each with its place', { anchor: 'start', tone: 'soft', o: book });
    page(LIST, 40, 200, 40); s.text(530, 226, '…', { o: book, tone: 'soft' });
    page(LATER, 78, 284, 82); s.text(60, 310, '…', { o: book, tone: 'soft' });

    // the row itself
    s.text(22, 116, 'ids', { mono: true, anchor: 'start', size: 19, o: T.on(1, 1, 0.4, 1) * quiet });
    s.text(88, 22, 'every word, with its place in the list under it', { anchor: 'start', tone: 'soft', o: T.on(1, 1, 0.4, 1) * T.off(2, 0) });
    WORDS.forEach((word, i) => {
      const first = i < 4, y = first ? 38 : lerp(222, 38, joined), there = first ? 1 : i < 8 ? T.on(0, 1, 0.4, 1 + (i - 4) * 0.25) : T.on(0, 1, 0.4, 3);
      card(X[i], y, i, { o: there * quiet, number: 0, h: lerp(34, 52, T.on(1, 0, 0.5, 1.6)), fill: T.step === 1 && i === now && T.off(1, 2, 0.1, 4.4) > 0 ? 'amber' : 'white' });
      const p = found(i);
      if (p === 1) s.text(X[i] + WIDE[i] / 2, 77, IDS[i], { size: 16, tone: 'soft', o: quiet });
    });
    // the number on its way from the list to its word
    WORDS.forEach((_, i) => { const p = found(i); if (p > 0 && p < 1) s.box(lerp(put[i][0], X[i] + WIDE[i] / 2, p) - 16, lerp(put[i][1], 77, p) - 13, 32, 26, { fill: 'amber', label: IDS[i], size: 17 }); });

    // steps 2 to 4: the two copies
    const RY = 176, WY = 272, pushed = T.on(3, 2, 0.8, 0.1), sees = T.on(3, 3, 0.4, 1.8);
    s.text(22, 160, 'reads', { mono: true, anchor: 'start', size: 19, o: T.on(2, 0) });
    s.text(88, 160, 'all but the last', { anchor: 'start', tone: 'soft', o: T.on(2, 1) });
    s.text(22, 346, 'wants', { mono: true, anchor: 'start', size: 19, o: T.on(3, 0) });
    s.text(88, 346, 'all but the first, one place to the left', { anchor: 'start', tone: 'soft', o: T.on(3, 1) * T.off(4, 1) });
    if (T.on(2, 0) > 0) WORDS.forEach((_, i) => {
      const last = i === 8, o = T.on(2, 0) * (last ? T.off(2, 1, 0.4, 1.4) : 1);
      card(X[i], lerp(38, RY, T.on(2, 0, 0.8)), i, { o, fill: last && T.on(2, 1) > 0 ? 'coral' : i === 3 && sees > 0 && T.step === 3 || i === 0 && T.step === 4 && T.off(4, 1) > 0 ? 'amber' : 'white' });
      if (last) s.strike({ x: X[8], y: RY, w: 28, h: 52 }, { p: T.on(2, 1, 0.4, 0.4), o });
    });
    if (T.on(3, 0) > 0) WORDS.forEach((_, i) => {
      const out = i === 0, to = Math.max(0, i - 1), o = T.on(3, 0) * (out ? T.off(3, 1, 0.4, 1.3) : 1), x = out ? X[0] : lerp(X[i], X[to], pushed), y = lerp(38, WY, T.on(3, 0, 0.8));
      const lost = i > 0 && i < 4 ? T.on(4, 1, 0.5, 0.4 + i * 0.2) : 0;
      card(x, y, i, { w: lerp(WIDE[i], WIDE[to], pushed), o: o * (1 - lost), fill: out && T.on(3, 1) > 0 ? 'coral' : pushed > 0.5 && (T.on(3, 3) > 0) ? 'green' : 'white', lit: i === 4 && T.step === 3 ? sees : i > 3 ? T.on(4, 2) : 0 });
      if (out) s.strike({ x: X[0], y: WY, w: 42, h: 52 }, { p: T.on(3, 1, 0.4, 0.3), o });
      if (lost > 0) { s.box(X[to], WY, 42, 52, { fill: 'coral', o: lost }); s.text(X[to] + 21, WY + 26, '−100', { size: 16, o: lost }); }
    });
    // from a token to what comes next
    for (let i = 0; i < 8; i++) {
      const cx = X[i] + WIDE[i] / 2, right = i >= 3;
      s.arrow([[cx, RY + 56], [cx, WY - 5]], { p: T.on(3, 3, 0.4, 0.1 * i), o: right ? 1 : T.off(4, 1, 0.4, 1) });
    }
    s.text(280, 400, 'reads “en”, should want “four”', { size: 22, weight: 500, o: sees * T.off(4, 0) });
    s.text(280, 400, 'reads “4”, should want “2”?', { size: 22, weight: 500, o: T.on(4, 0, 0.4, 0.4) * T.off(4, 1) });
    s.text(22, 400, '−100 means: don’t mark this answer', { size: 20, weight: 500, tone: 'coral', anchor: 'start', o: T.on(4, 1, 0.4, 1.8) * T.off(4, 2, 0.3) });
    s.text(X[3], 400, '5 answers to learn from', { size: 20, weight: 500, tone: 'green', anchor: 'start', o: T.on(4, 2, 0.4, 0.3) });
  },
};
