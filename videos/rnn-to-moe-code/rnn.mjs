import { lerp } from '../kit/sheet.mjs';

// The first 4 of the 220 numbers, from the trained RNN of the page's demo.
const WORDS = ['4', '2', '7', 'en'];
const FROM_TOKEN = [[-0.89, 0.35, 0.41, -1.74], [-0.84, -0.11, 1.69, -1.84], [-0.84, -0.24, 2.13, -1.73], [0.4, 5.66, -4.13, 2.27]];
const FROM_NOTE = [[-0.13, -0.05, 0, 0.04], [0.32, 1.14, 1.66, -0.44], [0.58, -2.85, 2.58, -4.34], [-0.45, 4, 2.98, -2.41]];
const NOTES = [[0, 0, 0, 0], [-0.77, 0.29, 0.38, -0.94], [-0.48, 0.77, 1, -0.98], [-0.26, -1, 1, -1], [-0.05, 1, -0.82, -0.14]];

export default {
  title: 'The RNN: one note, written again',
  alt: 'An RNN reads 4, 2, 7 and en. For each token, one machine works on the token and another on the old note. The two lists are added and squashed, and that is the new note.',
  code: `note = torch.zeros(220)
notes = []
for token in x:
    a = from_token(token)
    b = from_note(note)
    note = torch.tanh(a + b)
    notes.append(note)`,
  steps: [
    { name: 'A blank note', lines: [[1], [2]], say: 'The note is a list of 220 numbers, and it starts with zeros. We draw the first four. | At the bottom left is an empty pile, for a copy of every note. The copies are for the rest of the model.' },
    { name: 'Read the 4', lines: [[3], [4], [5], [6], [6], [7]], say: 'The loop takes the first token, the 4. | One machine turns it into a list of numbers. | A second machine works on the old note. That one is blank, so not much comes out. | Now add the two lists, | and squash every number to between minus 1 and 1. That is the new note. | A copy goes onto the pile.' },
    { name: 'Read the 2', lines: [[3], [4], [5], [6], [7]], say: 'Back to the top of the loop, with the 2. | The first machine reads the 2. | The second reads the old note, and there is something in it now: the 4. | Add and squash. The new note is made of both. | It takes the place of the old one, and a copy goes onto the pile.' },
    { name: 'Read 7 and en', lines: [[3, 4, 5, 6, 7], [3, 4, 5, 6, 7]], say: 'The same five lines run for the 7, | and once more for {en~E N}, the language.' },
    { name: 'Use the note', lines: [], say: 'The last step of the program sees only this last note. | It picks the word “four”, and that is right. | But with every new token, what came early fades a little more.' },
  ],
  poster: [2, 3],
  stage(s, T) {
    // when each of the four rounds takes its token, uses each machine, adds, squashes and keeps
    const rounds = [
      { take: [1, 0], a: [1, 1], b: [1, 2], add: [1, 3], squash: [1, 4], keep: [1, 5], end: [2, 0] },
      { take: [2, 0], a: [2, 1], b: [2, 2], add: [2, 3], squash: [2, 3, 0.9], keep: [2, 4], end: [3, 0] },
      { take: [3, 0], a: [3, 0, 0.4], b: [3, 0, 0.8], add: [3, 0, 1.2], squash: [3, 0, 1.6], keep: [3, 0, 2.1], end: [3, 1] },
      { take: [3, 1], a: [3, 1, 0.4], b: [3, 1, 0.8], add: [3, 1, 1.2], squash: [3, 1, 1.6], keep: [3, 1, 2.1], end: [4, 0] },
    ];
    const on = ([step, cue, late = 0], seconds = 0.4) => T.on(step, cue, seconds, late), W = 48;
    const now = rounds.findLastIndex(round => on(round.take) > 0);

    s.text(24, 33, 'x', { mono: true, anchor: 'start', size: 19 });
    s.tape(50, 14, WORDS, { each: i => ({ fill: i === now ? 'amber' : 'white', o: i < now ? lerp(0.45, [0.1, 0.2, 0.35][i], T.on(4, 2, 1, 0.8)) : 1 }) });

    s.box(45, 150, 150, 40, { label: 'from_token', mono: true, size: 18, fill: 'blue', o: lerp(0.35, 1, T.on(1, 1, 0.3)), lit: now >= 0 ? on(rounds[now].a) * (1 - on(rounds[now].b)) : 0 });
    s.box(365, 150, 150, 40, { label: 'from_note', mono: true, size: 18, fill: 'violet', o: lerp(0.35, 1, T.on(1, 2, 0.3)), lit: now >= 0 ? on(rounds[now].b) * (1 - on(rounds[now].add)) : 0 });
    s.text(344, 33, 'note', { mono: true, anchor: 'start', size: 19 });

    // the note on the desk: the new one moves up here when the next round begins
    const moved = now > 0 ? on(rounds[now].take, 0.6) : 1, shown = now <= 0 ? 0 : now;
    if (moved < 1) s.list(344, 58, NOTES[now - 1], { w: W, h: 34, size: 16, digits: now > 1 ? 2 : 0, o: 1 - moved });
    s.list(lerp(184, 344, moved), lerp(348, 58, moved), NOTES[shown], { w: W, h: 34, size: 16, digits: shown ? 2 : 0 });
    if (now === 1) s.strike({ x: 344, y: 58, w: 4 * W, h: 34 }, { p: T.on(2, 4, 0.5) });
    if (now < 0) s.text(440, 112, 'and 216 more zeros', { tone: 'soft', size: 17, o: T.on(0, 0, 0.5, 2.5) });

    if (now >= 0) {
      const round = rounds[now], gone = 1 - T.on(...rounds[now].end, 0.3) * (now < 3 ? 1 : 0);
      s.token(102, lerp(14, 72, on(round.take, 0.6)), WORDS[now], { fill: 'amber', o: on(round.take) });
      s.arrow([[120, 116], [120, 144]], { p: on(round.a), o: gone });
      s.list(24, 216, FROM_TOKEN[now], { w: W, h: 34, size: 16, most: 4, o: on(round.a, 0.5) * gone });
      s.text(24, 266, 'a', { mono: true, anchor: 'start', o: on(round.a) * gone });
      s.arrow([[440, 98], [440, 144]], { p: on(round.b), o: gone });
      s.list(344, 216, FROM_NOTE[now], { w: W, h: 34, size: 16, most: 4, o: on(round.b, 0.5) * gone });
      s.text(536, 266, 'b', { mono: true, anchor: 'end', o: on(round.b) * gone });
      s.sign(280, 233, '+', { o: on(round.add) * gone });
      s.arrow([[280, 254], [280, 280]], { p: on(round.squash), o: gone });
      s.box(230, 286, 100, 36, { label: 'tanh', mono: true, size: 18, fill: 'grey', o: on(round.squash) * gone });
      const made = on([round.squash[0], round.squash[1], (round.squash[2] ?? 0) + 0.4], 0.5);
      s.list(184, 348, NOTES[now + 1], { w: W, h: 34, size: 16, o: made, lit: T.on(4, 0) });
      s.text(280, 402, 'the new note', { size: 17, tone: 'soft', o: made });
    }
    // the pile of copies, only as colours
    s.text(24, 318, 'notes', { mono: true, anchor: 'start', size: 19, o: T.on(0, 1) });
    if (now < 0) s.text(24, 350, 'empty', { tone: 'soft', anchor: 'start', size: 17, o: T.on(0, 1) });
    rounds.forEach((round, i) => s.list(24, 338 + i * 20, NOTES[i + 1], { w: 24, h: 16, numbers: false, o: on(round.keep) }));
    s.arrow([[384, 365], [422, 365]], { p: T.on(4, 0, 0.6) });
    s.box(428, 344, 108, 42, { label: 'four', mono: true, fill: 'green', o: T.on(4, 1, 0.5) });
  },
};
