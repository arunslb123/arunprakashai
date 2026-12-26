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
    const boxes = stops.map(([label, sub], i) => {
      const x = i * (w + gap);
      if (i < 2) s.arrow([[x + w + 5, y + h / 2], [x + w + gap - 6, y + h / 2]]);
      return s.box(x, y, w, h, { fill: i ? 'violet' : 'deep', label, sub });
    });
    const low = y + h + 26;
    s.arrow([[s.W - w / 2, y + h + 4], [s.W - w / 2, low], [w / 2, low], [w / 2, y + h + 6]]);
    s.text(s.W / 2, low - 12, 'a third step', { size: 13 });
    // One round is two steps along the boxes and a third back to the start. The later rounds go by faster.
    const across = (i: number, at: number, seconds: number) => s.move([[boxes[i].right[0], y + h / 2], [boxes[i + 1].left[0], y + h / 2]], { at, seconds });
    const lap = (at: number, pace: number) => {
      for (const i of [0, 1]) {
        across(i, at + i * 1.1 * pace, 0.7 * pace);
        s.lit(boxes[i + 1], at + (0.7 + i * 1.1) * pace, at + (1.1 + i * 1.1) * pace);
      }
      s.move([[s.W - w / 2, y + h + 2], [s.W - w / 2, low], [w / 2, low], [w / 2, y + h + 2]], { at: at + 2.2 * pace, seconds: 1.2 * pace });
    };
    lap(0.3, 1);
    lap(4.1, 0.3);
    lap(5.6, 0.3);
    // The one step left over ends one box further.
    across(0, 6.9, 0.7);
    s.lit(boxes[1], 7.6, 9);
    const row = low + 38, bar = row + 18;
    s.text(0, row, s.pick('The rest: 2,002 steps are 667 rounds and one step', 'The rest: 667 rounds and one step'), { anchor: 'start', size: 13.5, weight: 600 });
    const [wide, last, step] = s.pick([96, 96, 72], [74, 84, 56]), dots = s.pick(40, 24), third = 2 * wide + dots, left = third + last;
    s.at(3.7, () => s.box(0, bar, wide, 34, { fill: 'grey', label: 'round 1' }));
    s.at(5.1, () => s.box(wide, bar, wide, 34, { fill: 'grey', label: 'round 2' }));
    s.at(5.4, () => s.text(2 * wide + dots / 2, bar + 17, '…'));
    s.at(6.6, () => { s.box(third, bar, last, 34, { fill: 'grey', label: 'round 667' }); s.bracket(0, left, bar + 44, 'back at the start', { below: true }); });
    s.at(7.2, () => s.box(left, bar, step, 34, { fill: 'amber', label: '1 step' }));
    s.at(7.9, () => {
      const result = '1 + 274i, so a + b = 275', end = left + step;
      if (s.narrow) {
        s.arrow([[end - step / 2, bar + 38], [end - step / 2, bar + 88]]);
        s.text(s.W, bar + 102, result, { anchor: 'end', weight: 500 });
      } else {
        s.arrow([[end + 6, bar + 17], [end + 40, bar + 17]]);
        s.text(end + 50, bar + 17, result, { anchor: 'start', weight: 500 });
      }
    });
    return bar + s.pick(66, 112);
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
    let time = 0.2;
    rows.forEach(([name, sub, answer, at], i) => {
      const y = 28 + i * step + s.pick(0, 36), x = from + at * w;
      s.text(0, s.pick(y + 5, y - 48), name, { anchor: 'start', weight: 600, size: 13.5 });
      s.text(0, s.pick(y + 23, y - 30), sub, { anchor: 'start', size: 12.5, tone: 'soft' });
      s.cells(from, y, cols, 1, [w, h], col => (col < answer ? 'violet' : 'amber'));
      // The program reads one sentence after another, up to the one that makes it stop, and cuts before that one.
      for (let col = 0; col <= at; col++, time += 0.3) s.lit({ x: from + col * w, y, w, h }, time, time + 0.3);
      s.at(time, () => {
        s.line([[x, y - 10], [x, y + h + 6]], { tone: 'ink', dash: true });
        if (!i) s.text(x, y - 19, 'the cut', { size: 12.5 });
      });
      time += 0.9;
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
  alt: 'Three of Qwen’s answers to the same question. With Claude’s reasoning it finishes by itself after 1,421 tokens and answers 275, which is right. Without notes it is still writing at 3,000 tokens. We stop it and ask for its final answer, and it says 0, which is wrong. With only the line “The answer is 275” it is also still writing at 3,000 tokens. We stop it, and it says 275.',
  draw(s) {
    const from = s.pick(152, 0), full = s.pick(330, 208), h = 32, step = s.pick(58, 78), top = s.pick(30, 52), end = from + full, low = top + 2 * step + h;
    s.text(end, 8, '3,000 tokens', { size: 12.5 });
    s.line([[end, 20], [end, low + 6]], { tone: 'ink', dash: true });
    const row = (i: number, start: number, name: string, tokens: number, inside: string, answer: string, good: boolean) => {
      const y = top + i * step, w = (tokens / 3000) * full, x = from + w, mid = y + h / 2, finished = tokens < 3000;
      s.text(0, s.pick(mid, y - 13), name, { anchor: 'start', weight: 500 });
      // All bars grow at the same speed, 1,500 tokens in a second.
      const done = start + tokens / 1500 + (finished ? 0.2 : 0.6);
      s.wipe(start, tokens / 1500, { x: from, y, w, h }, () => s.box(from, y, w, h, { fill: 'grey', label: finished ? undefined : inside, size: 13, weight: 400, align: 'start' }));
      if (finished) s.at(done - 0.2, () => s.text(from + 10, mid, inside, { size: 13, anchor: 'start' }));
      s.at(done, () => { s.arrow([[x + 6, mid], [x + 24, mid]]); s.box(x + 30, y, 46, h, { label: answer }); });
      s.at(done + 0.3, () => s.mark(x + 94, mid, good));
    };
    row(0, 0.2, 'With the reasoning', 1421, s.pick('done after 1,421', '1,421'), '275', true);
    row(1, 1.8, 'Without notes', 3000, 'still writing', '0', false);
    row(2, 5, 'Only the answer', 3000, 'still writing', '275', true);
    s.at(3.9, () => s.text(s.pick(end + 30, s.W), low + 16, 'we stop it and ask', { size: 12.5, tone: 'soft', anchor: s.pick('start', 'end') }));
    return low + 28;
  },
};

export const bell: Drawing = {
  alt: 'While it works, Qwen has the question and the full notes in front of it, and writes until it is stopped at 3,000 tokens. Then the same working is used twice to ask for the final answer. With the note still there, 87% of the maths answers are right. With the note taken away, 52% are.',
  draw(s) {
    const h = 34, gap = 5, [ask, idea, rest, work] = s.pick([84, 104, 84, 176], [66, 74, 58, 99]), notes = idea + gap + rest, writes = ask + notes + 2 * gap;
    const head = (y: number, label: string) => s.text(0, y, label, { anchor: 'start', size: 13.5, weight: 600 });
    const row = (y: number, note: boolean, working: string) => {
      s.box(0, y, ask, h, { label: 'question', size: 13, weight: 400 });
      if (note) {
        s.box(ask + gap, y, idea, h, { fill: 'violet', label: s.pick('the reasoning', 'reasoning'), size: 13, weight: 400 });
        s.box(ask + 2 * gap + idea, y, rest, h, { fill: 'amber', label: s.pick('the answer', 'answer'), size: 13, weight: 400 });
      } else s.box(ask + gap, y, notes, h, { fill: 'none', dash: true, label: 'no note', size: 13, weight: 400 });
      if (working) s.box(writes, y, work, h, { fill: 'grey', label: working, size: 13, weight: 400 });
    };
    head(8, 'While it works');
    row(26, true, '');
    s.wipe(0.4, 2, { x: writes, y: 26, w: work, h }, () => s.box(writes, 26, work, h, { fill: 'grey', label: s.pick('its working', 'its working'), size: 13, weight: 400 }));
    s.at(2.5, () => {
      const x = writes + work;
      s.line([[x + 6, 20], [x + 6, 26 + h + 6]].map(([a, b]) => [Math.min(a, s.W - 1), b] as [number, number]), { tone: 'ink', dash: true });
      if (!s.narrow) s.text(x + 16, 26 + h / 2, 'stopped after 3,000 tokens', { size: 13, anchor: 'start', tone: 'soft' });
    });
    if (s.narrow) s.at(2.5, () => s.text(s.W, 26 + h + 18, 'stopped after 3,000 tokens', { size: 13, anchor: 'end', tone: 'soft' }));
    const top = 26 + h + s.pick(36, 50), step = s.pick(h + 14, h + 54);
    s.at(3.2, () => head(top, s.pick('Then we ask for its answer, twice, after the same working', 'Then we ask twice for its answer')));
    [true, false].forEach((note, i) => {
      const y = top + 18 + i * step, start = 3.8 + i * 2, end = writes + work;
      s.at(start, () => row(y, note, s.pick('the same working', 'working')));
      s.at(start + 0.9, () => {
        if (s.narrow) {
          s.text(0, y + h + 22, '“The final answer is …”', { size: 13, anchor: 'start' });
          s.arrow([[164, y + h + 22], [s.W - 66, y + h + 22]]);
          s.box(s.W - 58, y + h + 8, 58, 28, { fill: 'green', label: note ? '87%' : '52%' });
        } else {
          s.arrow([[end + 6, y + h / 2], [s.W - 66, y + h / 2]]);
          s.box(s.W - 58, y, 58, h, { fill: 'green', label: note ? '87%' : '52%' });
        }
      });
    });
    return top + 18 + step + h + s.pick(4, 40);
  },
};

export const order: Drawing = {
  alt: 'Two students add up 3, 8, 5, 9, 2, 7, 4 and 6. The one that writes the steps first gets 3, 1, 6, 5, 7, 4, 8, 4 and then says 4, which is right. The one that says the answer first says 2, writes seven right steps, and then writes 2 as the last step where 4 is right, so that it fits its own answer.',
  draw(s) {
    const digits = [3, 8, 5, 9, 2, 7, 4, 6], steps = [3, 1, 6, 5, 7, 4, 8, 4];
    const w = s.pick(38, 28), h = 34, from = s.pick(218, 44), end = from + 8 * w, left = s.pick(110, 0), right = s.pick(end + 40, 284);
    const row = (y: number, name: string, tone: 'ink' | 'soft' = 'ink') => s.text(0, s.pick(y + h / 2, y - 14), name, { anchor: 'start', size: 13.5, weight: tone === 'ink' ? 600 : 400, tone });
    const [ask, one, two] = s.pick([0, 58, 128], [22, 90, 158]);
    row(ask, s.pick('The digits', 'The digits to add up'), 'soft');
    digits.forEach((digit, i) => s.box(from + i * w, ask, w, h, { fill: 'grey', label: String(digit), weight: 400 }));

    row(one, 'Steps first');
    steps.forEach((step, i) => s.at(0.3 + i * 0.32, () => s.box(from + i * w, one, w, h, { fill: 'violet', label: String(step), weight: 400 })));
    s.at(3, () => { if (!s.narrow) s.text(end + 20, one + h / 2, 'so', { size: 13, tone: 'soft' }); });
    s.at(3.3, () => s.box(right, one, w, h, { fill: 'green', label: '4' }));

    row(two, 'Answer first');
    s.at(4.4, () => s.box(left, two, w, h, { fill: 'coral', label: '2' }));
    s.at(5, () => { if (!s.narrow) s.text((left + w + from) / 2, two + h / 2, 'because', { size: 13, tone: 'soft' }); });
    steps.forEach((step, i) => s.at(5.2 + i * 0.32, () => s.box(from + i * w, two, w, h, { fill: i < 7 ? 'violet' : 'coral', label: i < 7 ? String(step) : '2', weight: i < 7 ? 400 : 500 })));
    const low = two + h + 20, last = end - w / 2;
    s.at(8, () => {
      s.arrow([[left + w / 2, two + h + 4], [left + w / 2, low], [last, low], [last, two + h + 6]]);
      s.text(s.pick(last + w / 2, s.W), low + 17, s.pick('8 + 6 = 14, so this should be 4. It writes what it has already said.', '8 + 6 = 14, so this should be 4.\nIt writes what it has already said.'), { anchor: 'end', size: 13 });
    });
    return low + s.pick(28, 46);
  },
};
