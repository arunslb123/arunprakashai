import type { Drawing, Fill } from './kit.ts';

// The drawings of "Does Claude's reasoning help a small model, or just the answer?".
// Violet is Claude's reasoning, amber is the part of the notes that gives the answer away, coral is a wrong answer.

export const ways: Drawing = {
  alt: 'Claude’s notes hold some reasoning and the answer. A small model can use the reasoning to work the question out, or it can copy the answer. Both ways end in the same right answer.',
  draw(s) {
    if (s.narrow) {
      const w = 148, right = s.W - w;
      s.text(0, 8, 'Claude’s notes', { anchor: 'start', size: 13.5, weight: 600 });
      s.box(0, 24, w, 44, { fill: 'violet', label: 'the reasoning' });
      s.box(right, 24, w, 44, { fill: 'amber', label: 'the answer' });
      s.arrow([[w / 2, 72], [w / 2, 96]]);
      s.arrow([[right + w / 2, 72], [right + w / 2, 96]]);
      s.text(0, 116, 'What the small model does', { anchor: 'start', size: 13.5, weight: 600 });
      s.box(0, 132, w, 48, { label: 'works it out', sub: 'with the idea' });
      s.box(right, 132, w, 48, { label: 'copies it' });
      s.arrow([[w / 2, 184], [w / 2, 214]]);
      s.arrow([[right + w / 2, 184], [right + w / 2, 214]]);
      s.box(0, 220, s.W, 44, { fill: 'green', label: 'a right answer' });
      return 266;
    }
    const top = 28, w = 164, mid = 254, end = 508;
    s.text(0, 8, 'Claude’s notes', { anchor: 'start', size: 13.5, weight: 600 });
    s.box(0, top, w, 60, { fill: 'violet', label: 'the reasoning' });
    s.box(0, top + 60, w, 44, { fill: 'amber', label: 'the answer' });
    s.text(mid, 8, 'What the small model does', { anchor: 'start', size: 13.5, weight: 600 });
    s.arrow([[w + 6, top + 24], [mid - 6, top + 24]]);
    s.box(mid, top, w, 48, { label: 'works it out', sub: 'with the idea' });
    s.arrow([[w + 6, top + 82], [mid - 6, top + 82]]);
    s.box(mid, top + 60, w, 44, { label: 'copies it' });
    s.text(end, 8, 'What we can see', { anchor: 'start', size: 13.5, weight: 600 });
    s.arrow([[mid + w + 6, top + 24], [end - 6, top + 24]]);
    s.arrow([[mid + w + 6, top + 82], [end - 6, top + 82]]);
    s.box(end, top, w, 104, { fill: 'green', label: 'a right answer' });
    return top + 106;
  },
};

export const rounds: Drawing = {
  alt: 'The reasoning gives a loop: from the start, one step leads to 1 + 274i, a second step to about 1.007, and a third step back to the start. The rest of the notes uses it: 2,002 steps are 667 rounds of three, which change nothing, and one more step, which ends at 1 + 274i.',
  draw(s) {
    const w = s.pick(150, 88), h = 48, gap = (s.W - 3 * w) / 2, y = 26;
    s.text(0, 8, s.pick('The reasoning: three steps lead back to the start', 'The reasoning: a loop of three steps'), { anchor: 'start', size: 13.5, weight: 600 });
    const stops: [string, string][] = [['the start', '1/137 + i'], [s.pick('after 1 step', '1 step'), '1 + 274i'], [s.pick('after 2 steps', '2 steps'), s.pick('about 1.007', '≈ 1.007')]];
    stops.forEach(([label, sub], i) => {
      const x = i * (w + gap);
      s.box(x, y, w, h, { fill: i ? 'violet' : 'deep', label, sub });
      if (i < 2) s.arrow([[x + w + 5, y + h / 2], [x + w + gap - 6, y + h / 2]]);
    });
    const low = y + h + 26;
    s.arrow([[s.W - w / 2, y + h + 4], [s.W - w / 2, low], [w / 2, low], [w / 2, y + h + 6]]);
    s.text(s.W / 2, low - 12, 'a third step', { size: 13 });
    const row = low + 38, bar = row + 18;
    s.text(0, row, s.pick('The rest: 2,002 steps are 667 rounds and one step', 'The rest: 667 rounds and one step'), { anchor: 'start', size: 13.5, weight: 600 });
    if (s.narrow) {
      s.box(0, bar, 74, 34, { fill: 'grey', label: 'round 1' });
      s.box(74, bar, 74, 34, { fill: 'grey', label: 'round 2' });
      s.text(160, bar + 17, '…');
      s.box(172, bar, 84, 34, { fill: 'grey', label: 'round 667' });
      s.box(256, bar, 56, 34, { fill: 'amber', label: '1 step' });
      s.bracket(0, 256, bar + 44, 'back at the start', { below: true });
      s.arrow([[284, bar + 38], [284, bar + 88]]);
      s.text(s.W, bar + 102, '1 + 274i, so a + b = 275', { anchor: 'end', weight: 500 });
      return bar + 112;
    }
    s.box(0, bar, 96, 34, { fill: 'grey', label: 'round 1' });
    s.box(96, bar, 96, 34, { fill: 'grey', label: 'round 2' });
    s.text(212, bar + 17, '…');
    s.box(232, bar, 96, 34, { fill: 'grey', label: 'round 667' });
    s.box(328, bar, 72, 34, { fill: 'amber', label: '1 step' });
    s.bracket(0, 328, bar + 44, 'back at the start', { below: true });
    s.arrow([[406, bar + 17], [440, bar + 17]]);
    s.text(450, bar + 17, '1 + 274i, so a + b = 275', { anchor: 'start', weight: 500 });
    return bar + 66;
  },
};

export const funnel: Drawing = {
  alt: 'Of 10,051 questions in the dataset, we could use 1,318. We left out 161 of those because their cut notes still gave the answer away. That leaves 1,157: 701 multiple choice and 456 maths.',
  draw(s) {
    const px = s.W / 10051, h = 30, step = 72;
    const row = (i: number, title: string, note: string, parts: [Fill, number][]) => {
      const y = 22 + i * step;
      s.text(0, y - 14, title, { anchor: 'start', size: 13.5, weight: 600 });
      let x = 0;
      for (const [fill, count] of parts) { s.box(x, y, count * px, h, { fill, radius: 1 }); x += count * px; }
      if (note) s.text(x + 12, y + h / 2 - (note.includes('\n') ? 8.5 : 0), note, { anchor: 'start', size: 13 });
    };
    row(0, '10,051 questions in the dataset', '', [['grey', 10051]]);
    row(1, '1,318 we could use', s.pick('161 of them left out, because the cut notes still gave the answer away', '161 left out, because the cut\nnotes still gave the answer'), [['blue', 1157], ['amber', 161]]);
    row(2, '1,157 in the test', '701 multiple choice and 456 maths', [['blue', 701], ['blue', 456]]);
    return 22 + 2 * step + h + 4;
  },
};

export const cut: Drawing = {
  alt: 'Three sets of notes as strips of sentences. In the first, the program cuts exactly where the answer first shows. In the second it cuts too late, so the answer stays in. In the third it cuts too early, so some reasoning goes with the answer.',
  draw(s) {
    const cols = 8, from = s.pick(214, 0), w = (s.W - from) / cols, h = 28, step = s.pick(66, 100);
    const rows: [string, string, number, number][] = [
      ['The usual case', 'cut where the answer shows', 5, 5],
      ['Cut too late', 'the answer slips through', 4, 6],
      ['Cut too early', 'some reasoning goes too', 6, 3],
    ];
    rows.forEach(([name, sub, answer, at], i) => {
      const y = 28 + i * step + s.pick(0, 36), x = from + at * w;
      s.text(0, s.pick(y + 5, y - 48), name, { anchor: 'start', weight: 600, size: 13.5 });
      s.text(0, s.pick(y + 23, y - 30), sub, { anchor: 'start', size: 12.5, tone: 'soft' });
      s.cells(from, y, cols, 1, [w, h], col => (col < answer ? 'violet' : 'amber'));
      s.line([[x, y - 10], [x, y + h + 6]], { tone: 'ink', dash: true });
      if (!i) s.text(x, y - 19, 'the cut', { size: 12.5 });
    });
    const y = 28 + rows.length * step + s.pick(-6, -8);
    return y + s.key(from, y, [['violet', 'sentence of reasoning'], ['amber', 'gives the answer away']], { gap: 16 }) - 4;
  },
};

type Block = [fill: Fill, label: string, wide: number, narrow: number];
const Q: Block = ['white', 'question', 84, 64], THINK: Block = ['violet', 'the reasoning', 200, 108];
const PROMPTS: [string, Block[]][] = [
  ['No notes', [Q]],
  ['Useless notes', [Q, ['grey', 'reasoning from another question', 224, 206]]],
  ['Reasoning only', [Q, THINK]],
  ['Full notes', [Q, THINK, ['amber', 'the rest', 88, 72]]],
  ['Answer only', [Q, ['amber', 'The answer is 275.', 148, 148]]],
  ['Wrong answer', [Q, ['coral', 'The answer is B.', 148, 148]]],
  ['Reasoning, then a wrong answer', [Q, THINK, ['coral', 'So the answer is B.', 148, 130]]],
];

export const prompts: Drawing = {
  alt: 'The seven prompts, each a row of blocks after the question: nothing, reasoning from another question, the real reasoning, the full notes, only the answer, only a wrong answer, and the reasoning followed by a wrong answer.',
  draw(s) {
    const h = 30, from = s.pick(218, 0), step = s.pick(40, 62);
    let y = s.pick(0, 24);
    PROMPTS.forEach(([name, blocks], i) => {
      if (i === 5) {
        s.rule(y - s.pick(-4, 14));
        s.text(0, y + s.pick(24, 6), s.pick('On multiple choice we also planted a wrong option, here B:', 'On multiple choice, with B wrong:'), { anchor: 'start', size: 13, tone: 'soft' });
        y += 44;
      }
      s.text(0, s.pick(y + h / 2, y - 13), name, { anchor: 'start', weight: 500 });
      let x = from;
      for (const [fill, label, wide, narrow] of blocks) {
        const w = s.pick(wide, narrow);
        s.box(x, y, w, h, { fill, label, size: s.pick(13, 12.5), weight: 400 });
        x += w + 5;
      }
      y += step;
    });
    return y - step + h + 4;
  },
};

export const limit: Drawing = {
  alt: 'Two of Qwen’s answers to the same question. With Claude’s reasoning it finishes by itself after 1,421 tokens and answers 275, which is right. Without notes it is still writing at 3,000 tokens. We stop it and ask for its final answer, and it says 0, which is wrong.',
  draw(s) {
    const from = s.pick(152, 0), full = s.pick(330, 208), h = 32, step = s.pick(58, 78), top = s.pick(30, 52), end = from + full;
    s.text(end, 8, '3,000 tokens', { size: 12.5 });
    s.line([[end, 20], [end, top + step + h + 6]], { tone: 'ink', dash: true });
    const row = (i: number, name: string, tokens: number, inside: string, fill: Fill, answer: string, good: boolean) => {
      const y = top + i * step, w = (tokens / 3000) * full, x = from + w, mid = y + h / 2;
      s.text(0, s.pick(mid, y - 13), name, { anchor: 'start', weight: 500 });
      s.box(from, y, w, h, { fill, label: inside, size: 13, weight: 400 });
      s.arrow([[x + 6, mid], [x + 24, mid]]);
      s.box(x + 30, y, 46, h, { label: answer });
      s.mark(x + 94, mid, good);
    };
    row(0, 'With the reasoning', 1421, s.pick('done after 1,421', '1,421'), 'grey', '275', true);
    row(1, 'Without notes', 3000, 'still writing', 'grey', '0', false);
    s.text(s.pick(end + 30, s.W), top + step + h + 16, 'we stop it and ask', { size: 12.5, tone: 'soft', anchor: s.pick('start', 'end') });
    return top + step + h + 28;
  },
};
