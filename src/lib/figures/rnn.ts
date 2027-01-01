import { measure, type Drawing, type Fill, type Point, type Sheet } from './kit.ts';

// The drawings of "RNNs, transformers, MoE and loops".
// Blue is what a model reads, violet is what it keeps of the past, amber is what it works on now,
// green is what it writes and coral is what is lost.

/** A row of tokens, each in a box. Returns the middle of each box. */
function tokens(s: Sheet, x: number, y: number, words: [text: string, fill: Fill, w: number][], { h = 30, gap = 4, size = 14, faint = false } = {}) {
  return words.map(([label, fill, w]) => {
    s.box(x, y, w, h, { fill, label, size, faint });
    x += w + gap;
    return x - gap - w / 2;
  });
}

export const tape: Drawing = {
  alt: 'The digits 4, 2 and 7 above the words that come from them. In English, four hundred comes from the 4, twenty from the 2 and seven from the 7, so no lines cross. In German, vier hundert comes from the 4, sieben from the 7 and und zwanzig from the 2, so lines cross.',
  draw(s) {
    const draw = (x: number, top: number, name: string, tag: string, words: [string, number, number][]) => {
      s.text(x, top, name, { anchor: 'start', weight: 600 });
      const y = top + 20, low = y + 92, cells = tokens(s, x, y, [['4', 'blue', 38], ['2', 'blue', 38], ['7', 'blue', 38], [tag, 'white', 38]], { gap: 6 });
      const at = tokens(s, x, low, words.map(([word, , w]) => [word, 'green', w]), { gap: 4, size: 13 });
      words.forEach(([, from], i) => { if (from >= 0) s.arrow([[cells[from], y + 34], [at[i], low - 6]], { tone: 'ink' }); });
      return low + 30;
    };
    const en: [string, number, number][] = [['four', 0, 42], ['hundred', 0, 66], ['twenty', 1, 58], ['seven', 2, 52], ['.', -1, 22]];
    const de: [string, number, number][] = [['vier', 0, 40], ['hundert', 0, 64], ['sieben', 2, 56], ['und', 1, 38], ['zwanzig', 1, 64], ['.', -1, 22]];
    if (s.narrow) return draw(0, draw(0, 8, 'English', 'en', en) + 34, 'German', 'de', de) + 1;
    draw(0, 8, 'English', 'en', en);
    return draw(366, 8, 'German', 'de', de) + 1;
  },
};

export const window: Drawing = {
  alt: 'The tape 4 2 7 en four hundred, and the place of the next word. A frame around the last four, 7 en four hundred, is what the model sees. The 4 and the 2 are out of view. The model writes seventy, which is wrong. The 2 says twenty.',
  draw(s) {
    const size = s.pick(14, 12), gap = s.pick(14, 7), h = 34, y = 38, low = y + h + 46, beat = 1.7;
    const words: [string, Fill, number][] = s.narrow
      ? [['4', 'blue', 20], ['2', 'blue', 20], ['7', 'blue', 20], ['en', 'white', 24], ['four', 'green', 36], ['hundred', 'green', 57], ['?', 'amber', 58]]
      : [['4', 'blue', 44], ['2', 'blue', 44], ['7', 'blue', 44], ['en', 'white', 48], ['four', 'green', 66], ['hundred', 'green', 86], ['?', 'amber', 80]];
    const left: number[] = [], full = words.reduce((sum, [, , w]) => sum + w + gap, -gap);
    words.reduce((x, [, , w]) => { left.push(x); return x + w + gap; }, s.pick((s.W - full) / 2, 5));
    const right = (i: number) => left[i] + words[i][2], middle = (i: number) => (left[i] + right(i)) / 2;
    words.forEach(([label, fill, w], i) => {
      const box = (options: object) => s.box(left[i], y, w, h, options), word = () => s.text(middle(i), y + h / 2, label, { size, weight: 500 });
      if (i < 2) { // goes out of view
        s.only(0, (i + 1) * beat, () => box({ fill }));
        s.at((i + 1) * beat, () => box({ fill, dash: true, faint: true }));
        word();
      } else if (i < 4) { box({ fill }); word(); }
      else { // the place of the next word, and then the word
        const turn = (i - 4) * beat;
        if (i < 6) s.only(turn, turn + 0.8, () => box({ fill: 'amber', label: '?' }));
        s.at(i < 6 ? turn + 0.8 : turn, () => { box({ fill }); word(); });
      }
    });
    const frame = (i: number) => {
      const pad = s.pick(6, 3.5), x = left[i] - pad, w = right(i + 3) + pad - x;
      s.box(x, y - 7, w, h + 14, { fill: 'none', radius: 4 });
      s.raw(`<rect x="${x}" y="${y - 7}" width="${w}" height="${h + 14}" rx="4" class="l-ink" style="fill:none;stroke-width:1.5"/>`);
      s.text(x + w / 2, 14, 'what it sees', { size: 13 });
      s.text(middle(i + 4), 14, 'next word', { size: 13 });
    };
    s.only(0, beat, () => frame(0));
    s.only(beat, 2 * beat, () => frame(1));
    s.at(2 * beat, () => { frame(2); s.text(s.pick((left[0] + right(1)) / 2, 0), 14, 'out of view', { size: 13, anchor: s.pick('middle', 'start') }); });
    const from = (left[2] + right(5)) / 2, line = low + h / 2;
    s.at(2 * beat + 0.8, () => {
      s.arrow([[from, y + h + 12], [from, line], [left[6] - 6, line]], { tone: 'ink' });
      s.text((from + left[6]) / 2, line - 14, 'it writes', { size: 13 });
      s.box(left[6], low, words[6][2], h, { fill: 'coral', label: 'seventy', size });
      s.mark(right(6) + 17, line, false);
    });
    s.at(2 * beat + 2, () => {
      s.arrow([[middle(1), y + h + 12], [middle(1), line - 14]], { tone: 'ink' });
      s.text(s.pick(middle(1), 0), line, 'the 2 says: twenty', { size: 13, anchor: s.pick('middle', 'start') });
    });
    return low + h + 2;
  },
};

/** How much of each token is left in the note after each step, for the drawing. */
const NOTE: Fill[][] = [
  ['violet', 'white', 'violet', 'violet', 'white', 'violet'],
  ['white', 'violet', 'violet', 'white', 'violet', 'violet'],
  ['violet', 'violet', 'white', 'violet', 'white', 'violet'],
  ['violet', 'white', 'violet', 'white', 'violet', 'white'],
];

export const note: Drawing = {
  alt: 'An RNN reads 4, 2, 7 and en, one after the other. After each token it has a new note, drawn as six squares. Each note is made from the token and the note before it, and has the same size. From the note after en comes the first word, four.',
  draw(s) {
    const words = ['4', '2', '7', 'en'], cell = s.pick(15, 13), rows = 6, high = rows * cell, pitch = s.pick(134, 63), first = s.pick(84, 27), top = 34, mid = top + high / 2, under = top + high + 44, lead = s.pick(74, 27);
    s.text(0, 8, 'The note, after each token', { anchor: 'start', weight: 600 });
    s.cells(first - lead, top, 1, rows, cell, 'white');
    s.text(s.pick(first - lead + cell / 2, 0), top + high + 16, 'blank', { size: 13, tone: 'soft', anchor: s.pick('middle', 'start') });
    words.forEach((word, i) => {
      const x = first + i * pitch, at = i * 1.4, w = s.pick(56, 40), from: Point = [i ? x - pitch + w : first - lead + cell, mid];
      s.at(at, () => s.box(x + w / 2 - s.pick(20, 16), under, s.pick(40, 32), 30, { fill: 'blue', label: word }), { faint: true });
      s.arrow([[x + w / 2, under - 5], [x + w / 2, top + high + 11]], { tone: 'ink' });
      if (i || !s.narrow) s.arrow([[from[0] + (i ? 4 : 5), mid], [x - 5, mid]], { tone: 'ink' });
      s.move([[x + w / 2, under - 8], [x + w / 2, top + high + 10]], { at, seconds: 0.5 });
      if (i) s.move([[from[0] + 6, mid], [x - 8, mid]], { at, seconds: 0.5 });
      s.at(at + 0.55, () => s.cells(x + (w - cell) / 2, top, 1, rows, cell, (_, row) => NOTE[i][row]), { faint: true });
      s.box(x, top - 6, w, high + 12, { fill: 'none', radius: 4 });
      s.lit({ x, y: top - 6, w, h: high + 12 }, at + 0.5, at + 1.3);
    });
    const last = first + 3 * pitch + s.pick(56, 40), out = last + s.pick(40, 17);
    s.arrow([[last + s.pick(6, 3), mid], [out - s.pick(6, 4), mid]], { tone: 'ink' });
    s.at(5.6, () => s.box(out, mid - 16, s.pick(58, 39), 32, { fill: 'green', label: 'four', size: s.pick(14, 13) }), { faint: true });
    s.text(out + s.pick(29, 19.5), mid - s.pick(30, 46), s.pick('first word', 'first\nword'), { size: 13 });
    return under + 32;
  },
};

export const gates: Drawing = {
  alt: 'One slot of the LSTM’s note, at one token. The old number 0.50 times the keep gate, 0.98, leaves 0.49. The new number 0.90 times the add gate, 0.6, gives 0.54. Together they make 1.03, which goes on to the next word. Below, a copy of it goes out through the show gate, where 0 hides it and 1 shows it.',
  draw(s) {
    const h = 40, w = s.pick(66, 52), g = s.pick(108, 84), step = s.pick(34, 24), a = 0, b = a + w + step, c = b + g + step;
    const lane = s.pick(66, 64), low = s.pick(176, 150), join = s.pick(c + w + 42, 284);
    s.text(0, 8, 'One slot of the note', { anchor: 'start', weight: 600 });
    /** old or new, times its gate, gives a part of the sum */
    const row = (y: number, fill: Fill, from: [string, string], gate: [string, string], to: [string, string], time: number) => {
      s.text(a + w / 2, y - 32, from[0], { size: 13, tone: 'soft' });
      s.box(a, y - h / 2, w, h, { fill, label: from[1], size: 15 });
      s.arrow([[a + w + 6, y], [b - 6, y]], { tone: 'ink' });
      const box = s.box(b, y - h / 2, g, h, { label: gate[0], sub: gate[1] });
      s.lit(box, time, time + 1.2);
      s.arrow([[b + g + 6, y], [c - 6, y]], { tone: 'ink' });
      s.at(time + 1.2, () => { s.box(c, y - h / 2, w, h, { fill, label: to[1], size: 15 }); }, { faint: true });
      s.text(c + w / 2, y - 32, to[0], { size: 13, tone: 'soft' });
    };
    row(lane, 'violet', ['old', '0.50'], ['keep', '× 0.98'], [s.pick('what stays', 'stays'), '0.49'], 0.2);
    row(low, 'amber', ['new', '0.90'], ['add', '× 0.6'], [s.pick('what is added', 'is added'), '0.54'], 2);
    const meet = s.pick(lane, low), d = s.pick(join + 42, join - w / 2), sum = s.pick(lane, 236);
    if (s.narrow) {
      s.arrow([[c + w + 6, lane], [join, lane], [join, meet - 17]], { tone: 'ink' });
      s.arrow([[c + w + 6, low], [join - 17, low]], { tone: 'ink' });
      s.arrow([[join, meet + 17], [join, sum - h / 2 - 6]], { tone: 'ink' });
      s.text(join - 10, sum - 32, 'the slot now', { size: 13, tone: 'soft', anchor: 'end' });
    } else {
      s.arrow([[c + w + 6, lane], [join - 17, lane]], { tone: 'ink' });
      s.arrow([[c + w + 6, low], [join, low], [join, meet + 17]], { tone: 'ink' });
      s.arrow([[join + 17, lane], [d - 6, lane]], { tone: 'ink' });
      s.text(d + w / 2, sum - 32, 'the slot now', { size: 13, tone: 'soft' });
    }
    s.sign(join, meet, '+');
    s.at(3.9, () => { s.box(d, sum - h / 2, w, h, { fill: 'violet', label: '1.03', size: 15 }); }, { faint: true });
    s.at(4.7, () => {
      if (s.narrow) { s.arrow([[d - 6, sum], [d - 34, sum]], { tone: 'ink' }); s.text(d - 42, sum, 'on to the next word', { size: 13, anchor: 'end' }); }
      else { s.arrow([[d + w + 6, sum], [d + w + 40, sum]], { tone: 'ink' }); s.text(d + w + 50, sum - 8.5, 'on to the\nnext word', { size: 13, anchor: 'start' }); }
    }, { faint: true });
    // the copy that is shown
    const y = s.pick(low, 322), x = s.pick(d - 12, 126), wide = s.pick(182, 186), down = d + w / 2;
    s.arrow([[down, sum + h / 2 + 6], [down, y - h / 2 - 6]], { tone: 'ink' });
    s.text(down + s.pick(9, -9), (sum + y) / 2, 'a copy', { size: 13, tone: 'soft', anchor: s.pick('start', 'end') });
    const show = s.box(x, y - h / 2, wide, h, { label: 'show', sub: '0 hides it, 1 shows it' });
    s.lit(show, 5.6, 6.8);
    if (s.narrow) { s.arrow([[x - 6, y], [x - 34, y]], { tone: 'ink' }); s.text(x - 42, y - 8.5, 'shown\nnow', { size: 13, anchor: 'end' }); }
    else { s.arrow([[x + wide + 6, y], [x + wide + 36, y]], { tone: 'ink' }); s.text(x + wide + 44, y - 8.5, 'shown\nnow', { size: 13, anchor: 'start' }); }
    return y + h / 2 + 2;
  },
};

export const both: Drawing = {
  alt: 'The digits 4, 2 and 7, and what two readers know when they reach the 4. The left reader comes to it first, with the note: first digit, nothing before it. The right reader has read the 7 and the 2, and comes to it with the note: two digits come after it. Both notes go into one box, the last step, which gives hundreds.',
  draw(s) {
    const notes = [s.pick('first digit, nothing before it', 'first digit,\nnothing before it'), s.pick('two digits come after it', 'two digits\ncome after it')];
    const h = 36, w = s.pick(46, 38), pitch = s.pick(100, 68), x0 = s.pick(96, 84), y = s.pick(98, 24), mid = y + h / 2, x = (i: number) => x0 + i * pitch, four = x0 + w / 2;
    ['4', '2', '7'].forEach((label, i) => s.box(x(i), y, w, h, { fill: i ? 'blue' : 'amber', label }));
    // the two readers, on their way to the 4
    s.arrow([[s.pick(20, 12), mid], [x0 - 6, mid]], { tone: 'ink' });
    s.arrow([[x(2) + w + s.pick(76, 48), mid], [x(2) + w + 6, mid]], { tone: 'ink' });
    for (const i of [2, 1]) s.arrow([[x(i) - 6, mid], [x(i - 1) + w + 6, mid]], { tone: 'ink' });
    s.move([[s.pick(20, 12), mid], [x0 - 10, mid]], { at: 0.2, seconds: 0.8 });
    s.move([[x(2) + w + s.pick(76, 48), mid], [x(2) + w + 10, mid]], { at: 2.2, seconds: 0.6 });
    s.move([[x(2) - 8, mid], [x(1) + w + 10, mid]], { at: 3, seconds: 0.5 });
    s.move([[x(1) - 8, mid], [x0 + w + 10, mid]], { at: 3.7, seconds: 0.5 });
    if (s.narrow) {
      s.text(0, 8, 'left reader', { size: 13, anchor: 'start' });
      s.text(312, 8, 'right reader', { size: 13, anchor: 'end' });
      const fork = y + h + 16, top = fork + 32, high = 44, low = top + high;
      s.line([[four, y + h + 4], [four, fork]], { tone: 'ink' });
      const card = (i: number, name: string, time: number) => {
        const left = i * 162, down = left + 12;
        s.arrow([[four, fork], [down, fork], [down, top - 6]], { tone: 'ink' });
        s.text(down + 10, top - 14, name, { size: 13, weight: 600, anchor: 'start' });
        s.at(time, () => s.box(left, top, 150, high, { fill: 'violet', label: notes[i], size: 13.5 }), { faint: true });
        s.line([[left + 75, low + 4], [left + 75, low + 18], [156, low + 18]], { tone: 'ink' });
      };
      card(0, '1. left note', 1.1);
      card(1, '2. right note', 4.3);
      s.arrow([[156, low + 18], [156, low + 38]], { tone: 'ink' });
      const last = s.box(100, low + 44, 112, 34, { label: '3. last step' });
      s.lit(last, 5.6, 6.6);
      s.arrow([[156, low + 82], [156, low + 98]], { tone: 'ink' });
      s.at(6.6, () => s.box(100, low + 104, 112, 34, { fill: 'green', label: 'hundreds' }), { faint: true });
      return low + 140;
    }
    s.text((20 + x0 - 6) / 2, mid - 17, 'left reader', { size: 13 });
    s.text(x(2) + w + 41, mid - 17, 'right reader', { size: 13 });
    const wide = 238, high = 36, end = 500, up = 22, low = 174;
    const card = (i: number, top: number, name: string, nameAt: number, time: number) => {
      s.text(0, nameAt, name, { anchor: 'start', weight: 600, size: 13.5 });
      s.at(time, () => s.box(0, top, wide, high, { fill: 'violet', label: notes[i] }), { faint: true });
      s.arrow(i ? [[four, y + h + 5], [four, top - 6]] : [[four, y - 5], [four, top + high + 6]], { tone: 'ink' });
      s.arrow([[wide + 6, top + high / 2], [end, top + high / 2], [end, i ? y + h + 6 : y - 6]], { tone: 'ink' });
      s.move([[wide + 10, top + high / 2], [end, top + high / 2], [end, i ? y + h + 10 : y - 10]], { at: 4.8, seconds: 1 });
    };
    card(0, up, '1. The left reader’s note', 8, 1.1);
    card(1, low, '2. The right reader’s note', low + high + 15, 4.3);
    s.text(end + 14, 48, '3. Both notes go\ninto one box', { anchor: 'start', weight: 600, size: 13.5 });
    const last = s.box(end - 50, y, 100, h, { label: 'last step' });
    s.lit(last, 5.8, 6.7);
    s.arrow([[end + 56, mid], [end + 84, mid]], { tone: 'ink' });
    s.at(6.7, () => s.box(end + 90, y, 82, h, { fill: 'green', label: 'hundreds' }), { faint: true });
    return low + high + 24;
  },
};

export const look: Drawing = {
  alt: 'The request, third digit please, is the list 1, 3, 7. There are three cards, each with a label and contents. The card with the label first, 1 0 0, holds a 4. It scores 1 and gets a share of 0%. The card second, 0 1 0, holds a 2. It scores 3 and gets 2%. The card third, 0 0 1, holds a 7. It scores 7 and gets 98%. The contents are mixed by these shares, a last step picks the word, and out comes seven.',
  draw(s) {
    const cards: [name: string, list: string, score: string, share: number, holds: string][] = [['first', '[1, 0, 0]', '1', 0.002, '4'], ['second', '[0, 1, 0]', '3', 0.018, '2'], ['third', '[0, 0, 1]', '7', 0.98, '7']];
    const w = s.pick(244, 96), holds = s.pick(74, 44), h = s.pick(40, 46), pitch = s.pick(58, 58), ask = s.pick(36, 46), heads = 22 + ask + s.pick(42, 52), top = heads + 16;
    const list = s.pick(160, 10), score = s.pick(w + holds + 50, 182), bar = s.pick(score + 46, 218), long = s.pick(84, 94), end = bar + long;
    /** a name and its list of numbers: side by side on the wide sheet, one above the other on the narrow one */
    const named = (y: number, high: number, name: string, numbers: string) => {
      s.text(s.pick(12, 10), y + s.pick(high / 2, 15), name, { size: s.pick(14, 13), weight: 500, anchor: 'start' });
      s.text(list, y + s.pick(high / 2, 32), numbers, { size: 13, mono: true, anchor: 'start' });
    };
    s.text(0, 8, 'The request', { anchor: 'start', weight: 600 });
    s.box(0, 22, s.pick(w, w + holds), ask, { fill: 'amber' });
    named(22, ask, 'third digit, please', '[1, 3, 7]');
    s.arrow([[s.pick(list + 36, 78), 22 + ask + 5], [s.pick(list + 36, 78), top - 6]], { tone: 'ink' });
    s.text(s.pick(list + 46, 88), heads - s.pick(26, 27), 'compared with each label', { size: 13, tone: 'soft', anchor: 'start' });
    s.text(0, heads - s.pick(0, 22), 'The cards', { anchor: 'start', weight: 600 });
    s.text(s.pick(w / 2, w / 2 - 12), heads, 'label', { size: 13, tone: 'soft' });
    s.text(w + holds / 2, heads, 'contents', { size: 13, tone: 'soft' });
    s.text(score, heads, 'score', { size: 13, tone: 'soft' });
    s.text(bar + long / 2, heads, 'share', { size: 13, tone: 'soft' });
    cards.forEach(([name, numbers, points, share, inside], i) => {
      const y = top + i * pitch, mid = y + h / 2;
      s.box(0, y, w, h, { fill: 'violet' });
      named(y, h, name, numbers);
      s.box(w, y, holds, h, { fill: 'violet', label: `“${inside}”` });
      s.arrow([[w + holds + 6, mid], [score - 13, mid]]);
      s.text(score, mid, points, { weight: 600 });
      s.arrow([[score + 13, mid], [bar - 6, mid]]);
      const line = mid + s.pick(3, 4);
      s.text(bar + long / 2, line - 12, `${Math.round(share * 100)}%`, { weight: 600, size: 13.5 });
      s.box(bar, line, long, 14, { fill: 'white' });
      s.box(bar, line, long * share, 14, { fill: 'amber', radius: 0 });
    });
    const steps: [label: string, fill: Fill, sub?: string][] = [['mix', 'amber', 'of the contents'], ['last step', 'white'], ['seven', 'green']];
    if (s.narrow) {
      const under = top + 2 * pitch + h + 12, y = under + 30;
      s.line([[0, under - 5], [0, under], [312, under], [312, under - 5]], { tone: 'ink' });
      s.arrow([[48, under], [48, y - 6]], { tone: 'ink' });
      const at = [0, 128, 240], wide = [98, 82, 72];
      steps.forEach(([label, fill, sub], i) => {
        s.box(at[i], y, wide[i], 40, { fill, label, sub });
        if (i) s.arrow([[at[i - 1] + wide[i - 1] + 6, y + 20], [at[i] - 6, y + 20]], { tone: 'ink' });
      });
      return y + 42;
    }
    const x = 572, turn = end + 20;
    s.line([[end + 6, top + 2 * pitch + h / 2], [turn, top + 2 * pitch + h / 2], [turn, top + h / 2]], { tone: 'ink' });
    s.line([[end + 6, top + pitch + h / 2], [turn, top + pitch + h / 2]], { tone: 'ink' });
    s.arrow([[end + 6, top + h / 2], [x - 6, top + h / 2]], { tone: 'ink' });
    steps.forEach(([label, fill, sub], i) => {
      const y = top + i * pitch;
      s.box(x, y, 100, h, { fill, label, sub });
      if (i) s.arrow([[x + 50, y - pitch + h + 3], [x + 50, y - 4]], { tone: 'ink' });
    });
    return top + 2 * pitch + h + 2;
  },
};

export const layers: Drawing = {
  alt: 'The tape 4 2 7 en four hundred twenty. From twenty, a line goes up through two layers. In each layer the word looks back and adds what it found, then thinks and adds what it thought. In layer 1 it finds out that two digits are done. In layer 2 it finds the 7. At the top, the last step writes seven.',
  draw(s) {
    const size = s.pick(14, 12), gap = s.pick(6, 3), h = 30, tall = 134, between = 18;
    const words: [string, Fill, number][] = s.narrow
      ? [['4', 'blue', 20], ['2', 'blue', 20], ['7', 'blue', 20], ['en', 'white', 25], ['four', 'green', 36], ['hundred', 'green', 57], ['twenty', 'amber', 52]]
      : [['4', 'blue', 48], ['2', 'blue', 48], ['7', 'blue', 48], ['en', 'white', 50], ['four', 'green', 62], ['hundred', 'green', 84], ['twenty', 'amber', 78]];
    const start = s.pick(98, 0), lane = start + words.reduce((sum, [, , w]) => sum + w + gap, -gap) - words[6][2] / 2;
    const top = s.pick(0, 50), second = top + h + 22, firstLayer = second + tall + between, tape = firstLayer + tall + 20;
    tokens(s, start, tape, words, { gap, size, h });
    const w = s.pick(116, 84), x = lane - s.pick(56, 30) - w, frame = x - s.pick(16, 10), beat = 3.2;
    const layer = (y: number, below: number, name: string, finds: string, begin: number) => {
      s.box(frame, y, lane + 48 - frame, tall, { fill: 'white', radius: 4 });
      const lines = finds.split('\n').length;
      const at = y + tall / 2 - (lines * 17) / 2, left = s.pick(frame - 16, 0), anchor = s.narrow ? 'start' : 'end';
      s.text(left, at, name, { weight: 600, anchor });
      s.at(begin + 1.4, () => s.text(left, at + 20, finds, { size: s.pick(13.5, 13), anchor }), { faint: true });
      // from the bottom: look back, add, think, add
      const rows: [string, Fill, number, number][] = [['look back', 'violet', y + 94, below], ['think', 'amber', y + 32, y + 94 - 11]];
      rows.forEach(([label, fill, mid, from], i) => {
        const branch = mid + 28, time = begin + i * 1.6;
        s.arrow([[lane, from - 4], [lane, mid + 16]], { tone: 'ink' });
        s.arrow([[lane, branch], [x + w / 2, branch], [x + w / 2, mid + h / 2 + 5]], { tone: 'ink' });
        const box = s.box(x, mid - h / 2, w, h, { fill, label });
        s.arrow([[x + w + 6, mid], [lane - 16, mid]], { tone: 'ink' });
        s.sign(lane, mid, '+');
        s.text(lane + 17, mid, 'add', { size: 13, anchor: 'start' });
        s.move([[lane, from - 8], [lane, branch]], { at: time, seconds: 0.4 });
        s.lit(box, time + 0.4, time + 1.4);
      });
      return y + 32 - 11;
    };
    const one = layer(firstLayer, tape, 'Layer 1', s.pick('finds out:\ntwo digits are done', 'finds out:\ntwo digits\nare done'), 0);
    const two = layer(second, one, 'Layer 2', 'finds the 7', beat);
    s.arrow([[lane, two - 4], [lane, top + h + 6]], { tone: 'ink' });
    const last = s.box(lane - s.pick(48, 44), top, s.pick(96, 88), h, { label: 'last step' });
    s.lit(last, 2 * beat + 0.2, 2 * beat + 1);
    if (s.narrow) {
      s.arrow([[lane, top - 5], [lane, top - 14]], { tone: 'ink' });
      s.at(2 * beat + 1, () => s.box(lane - 44, 0, 88, h, { fill: 'green', label: 'seven' }), { faint: true });
    } else {
      s.arrow([[lane + 54, top + h / 2], [lane + 76, top + h / 2]], { tone: 'ink' });
      s.at(2 * beat + 1, () => s.box(lane + 82, top, 64, h, { fill: 'green', label: 'seven' }), { faint: true });
    }
    return tape + h + 2;
  },
};

export const turned: Drawing = {
  alt: 'Three ways to use weights. An RNN runs block A once for each word, from left to right, so it stores one set of weights. A transformer runs four different blocks, A, B, C and D, one above the other, so it stores four sets. A looped transformer runs block A four times, one above the other, and stores one set.',
  draw(s) {
    const w = s.pick(96, 84), h = 32, gap = 18, high = 4 * h + 3 * gap, beat = 1;
    const head = (x: number, y: number, name: string, what: string) => { s.text(x, y, name, { anchor: 'start', weight: 600 }); s.text(x, y + 19, what, { anchor: 'start', size: 13, tone: 'soft' }); };
    const stack = (x: number, top: number, letters: string[], start: number) => letters.forEach((letter, i) => {
      const y = top + (3 - i) * (h + gap);
      s.box(x, y, w, h, { fill: letter === 'A' ? 'amber' : 'white', label: letter, weight: 600 });
      if (i) s.arrow([[x + w / 2, y + h + gap - 3], [x + w / 2, y + h + 4]], { tone: 'ink' });
      s.lit({ x, y, w, h }, start + i * beat, start + (i + 1) * beat);
    });
    const row = (x: number, y: number, cell: number, step: number) => ['4', '2', '7', 'en'].forEach((word, i) => {
      const left = x + i * (cell + step);
      s.box(left, y, cell, h, { fill: 'amber', label: 'A', weight: 600 });
      if (i) s.arrow([[left - step + 3, y + h / 2], [left - 4, y + h / 2]], { tone: 'ink' });
      s.text(left + cell / 2, y + h + 18, word, { size: 13 });
      s.lit({ x: left, y, w: cell, h }, i * beat, (i + 1) * beat);
    });
    if (s.narrow) {
      head(0, 8, 'RNN', 'stores A, runs it for every word');
      row(0, 46, 54, 32);
      head(0, 136, 'Transformer', 'stores A to D');
      head(166, 136, 'Looped', 'stores A');
      stack(20, 176, ['A', 'B', 'C', 'D'], 0);
      stack(186, 176, ['A', 'A', 'A', 'A'], 0);
      return 176 + high + 2;
    }
    head(0, 8, 'RNN', 'stores A, runs it for every word');
    row(0, 48 + high - h, 42, 24);
    head(300, 8, 'Transformer', 'stores A, B, C and D');
    head(496, 8, 'Looped transformer', 'stores A, runs it four times');
    stack(300, 48, ['A', 'B', 'C', 'D'], 0);
    stack(496, 48, ['A', 'A', 'A', 'A'], 0);
    return 48 + high + 28;
  },
};

export const trail: Drawing = {
  alt: 'Six clues in no order: owl to bee, hen to fox, bee to cat, cat to ant, fox to owl and ant to hen. The question is where three clues lead from fox. The first pass finds fox to owl, the second owl to bee and the third bee to cat.',
  draw(s) {
    const clues = ['owl → bee', 'hen → fox', 'bee → cat', 'cat → ant', 'fox → owl', 'ant → hen'], used = [4, 0, 2], beat = 1.6;
    const cols = s.pick(6, 3), w = s.pick(102, 98), gap = s.pick(12, 9), h = 32, top = 30;
    s.text(0, 8, 'The clues, in no order', { anchor: 'start', weight: 600 });
    const at = (i: number) => ({ x: (i % cols) * (w + gap), y: top + Math.floor(i / cols) * (h + gap), w, h });
    clues.forEach((clue, i) => { const { x, y } = at(i); s.box(x, y, w, h, { fill: used.includes(i) ? 'violet' : 'white', label: clue, size: 13.5 }); });
    const low = top + s.pick(1, 2) * (h + gap) + 24, y = low + 26, cell = s.pick(64, 46), step = s.pick(92, 42), names = ['fox', 'owl', 'bee', 'cat'];
    s.text(0, low, s.pick('Start at fox and follow three clues', 'Start at fox, follow three clues'), { anchor: 'start', weight: 600 });
    names.forEach((name, i) => {
      const x = i * (cell + step), time = (i - 1) * beat + 0.9;
      if (!i) { s.box(x, y, cell, h, { fill: 'blue', label: name }); return; }
      s.arrow([[x - step + 5, y + h / 2], [x - 6, y + h / 2]], { tone: 'ink' });
      s.text(x - step / 2, y - 2, `pass ${i}`, { size: s.pick(13, 12) });
      s.lit(at(used[i - 1]), (i - 1) * beat + 0.2, i * beat);
      s.at(time, () => s.box(x, y, cell, h, { fill: i === 3 ? 'green' : 'amber', label: name }), { faint: true });
    });
    return y + h + 2;
  },
};

export const map: Drawing = {
  alt: 'A grid of tokens, with a column for each word and a row for each layer. The RNN and the LSTM carry their note along the words, from left to right. A residual connection carries a token’s numbers up through the layers. Attention looks back along a row at every earlier word, and what it looks at is the KV cache. A loop takes the same layers a second time.',
  draw(s) {
    const cols = 6, rows = 4, u = s.pick(40, 26), gapX = s.pick(26, 14), gapY = s.pick(27, 25), left = s.pick(196, 44), top = s.pick(6, 6);
    const x = (col: number) => left + col * (u + gapX), y = (row: number) => top + (rows - 1 - row) * (u * 0.7 + gapY), h = u * 0.7;
    const fill = (col: number, row: number): Fill => (col === 5 && row === 2 ? 'amber' : row === 2 && col < 5 ? 'violet' : 'white');
    for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) s.box(x(col), y(row), u, h, { fill: fill(col, row) });
    // along the words, in the bottom layer: the RNN's note
    for (let col = 0; col < cols - 1; col++) s.arrow([[x(col) + u + 2, y(0) + h / 2], [x(col + 1) - 3, y(0) + h / 2]], { tone: 'ink' });
    // up the layers, in the first column: the residual lane
    for (let row = 0; row < rows - 1; row++) s.arrow([[x(0) + u / 2, y(row) - 3], [x(0) + u / 2, y(row + 1) + h + 4]], { tone: 'ink' });
    // attention: the amber cell looks back at the violet ones
    for (let col = 0; col < 5; col++) s.raw(`<path d="M${x(5) + u / 2} ${y(2) - 2}C${x(5) + u / 2 - 14} ${y(2) - gapY} ${x(col) + u / 2 + 20} ${y(2) - gapY} ${x(col) + u / 2} ${y(2) - 3}" class="l-amber"/>`);
    // a loop over depth, beside the last column
    const r = x(5) + u, loopTop = y(3) + h / 2, loopLow = y(1) + h / 2;
    s.arrow([[r + 3, loopTop], [r + s.pick(20, 12), loopTop], [r + s.pick(20, 12), loopLow], [r + 5, loopLow]], { dash: true });
    const words = y(0) + h + 16;
    s.text(x(0), words, 'words', { anchor: 'start', size: 13, tone: 'soft' });
    s.arrow([[x(1), words], [x(5) + u, words]]);
    if (s.narrow) {
      s.text(10, y(1) - gapY / 2, 'layers', { size: 13, tone: 'soft', turn: true });
      s.arrow([[24, y(0) + h], [24, y(3)]]);
      const list: [string, string][] = [['Bottom row', 'an RNN or LSTM carries its note'], ['First column', 'a residual adds to the token'], ['Amber', 'attention looks back along a row'], ['Violet', 'what it looks at is the KV cache'], ['Dashed', 'a loop takes the layers again']];
      list.forEach(([name, what], i) => { s.text(0, words + 32 + i * 21, name, { size: 12.5, weight: 600, anchor: 'start' }); s.text(88, words + 32 + i * 21, what, { size: 12.5, anchor: 'start' }); });
      return words + 32 + 4 * 21 + 10;
    }
    s.text(174, y(1) - gapY / 2, 'layers', { size: 13, tone: 'soft', turn: true });
    s.arrow([[184, y(0) + h], [184, y(3)]]);
    s.text(0, y(0) + h / 2 - 9, 'RNN and LSTM:\na note goes along', { anchor: 'start', size: 13 });
    s.text(0, y(3) + h / 2 - 9, 'Residual connection:\nup the first column', { anchor: 'start', size: 13 });
    const side = r + 30;
    s.text(side, (loopTop + loopLow) / 2 + 24, 'loop', { anchor: 'start', size: 13 });
    s.text(0, y(2) + h / 2 - 9, 'Attention looks back.\nViolet: the KV cache', { anchor: 'start', size: 13 });
    return words + 10;
  },
};

export const door: Drawing = {
  alt: 'Two memories of an Nvidia A100. The big store holds 40 GB. The workbench beside the calculating units holds 20 MB. Numbers go from the store to the workbench through a narrow door at 1.5 TB a second. On the workbench they move at 19 TB a second.',
  draw(s) {
    const cell = (x: number, y: number, cols: number, rows: number, size: number) => s.cells(x, y, cols, rows, size, 'violet', 2);
    if (s.narrow) {
      s.box(0, 0, 312, 116, { fill: 'white' });
      s.text(12, 18, 'The store', { anchor: 'start', weight: 600 });
      s.text(300, 18, '40 GB', { anchor: 'end' });
      cell(12, 36, 20, 5, 12.4);
      s.arrow([[156, 120], [156, 168]], { tone: 'ink' });
      s.line([[0, 144], [146, 144]], { tone: 'ink' }); s.line([[166, 144], [312, 144]], { tone: 'ink' });
      s.text(178, 160, 'the door: 1.5 TB/s', { anchor: 'start', size: 13 });
      s.box(56, 174, 200, 92, { fill: 'white' });
      s.text(68, 192, 'The workbench', { anchor: 'start', weight: 600 });
      s.text(244, 192, '20 MB', { anchor: 'end' });
      cell(68, 212, 4, 1, 12.4);
      s.arrow([[128, 218], [160, 218]], { tone: 'ink', head: 'both' });
      s.box(168, 206, 76, 26, { fill: 'amber', label: 'calculate', size: 13 });
      s.text(68, 250, '19 TB/s in here', { anchor: 'start', size: 13 });
      return 268;
    }
    s.box(0, 0, 330, 164, { fill: 'white' });
    s.text(14, 20, 'The store', { anchor: 'start', weight: 600 });
    s.text(316, 20, '40 GB', { anchor: 'end' });
    cell(14, 40, 21, 8, 12.4);
    s.line([[372, 0], [372, 70]], { tone: 'ink' }); s.line([[372, 94], [372, 164]], { tone: 'ink' });
    s.arrow([[336, 82], [408, 82]], { tone: 'ink' });
    s.text(372, 184, 'the door: 1.5 TB/s', { size: 13 });
    s.box(416, 28, 256, 108, { fill: 'white' });
    s.text(430, 48, 'The workbench', { anchor: 'start', weight: 600 });
    s.text(658, 48, '20 MB', { anchor: 'end' });
    cell(430, 76, 4, 1, 12.4);
    s.arrow([[494, 82], [546, 82]], { tone: 'ink', head: 'both' });
    s.box(554, 67, 104, 30, { fill: 'amber', label: 'calculate' });
    s.text(430, 116, '19 TB/s in here', { anchor: 'start', size: 13 });
    return 194;
  },
};

export const tiles: Drawing = {
  alt: 'The table of scores for the tokens 4 2 7 en four hundred twenty seven, one row for each token that looks and one column for each token it looks at. The upper right half is empty, because a token can’t look at later ones. Plain attention stores every score. FlashAttention cuts the same table into ten tiles and works through them one at a time, row by row from the top. Tiles 1 to 9 have been used and thrown away, and tile 10 is being worked out. It stores only two running totals for each row.',
  draw(s) {
    const words = ['4', '2', '7', 'en', 'four', 'hundred', 'twenty', 'seven'], n = words.length, u = s.pick(22, 20), size = n * u, tile = 2 * u, names = 56, head = 98, beat = 0.6, first = 1.8;
    const table = (x: number, y: number, title: string, sub: string) => {
      s.text(x, y, title, { anchor: 'start', weight: 600 });
      s.text(x, y + 19, sub, { anchor: 'start', size: 13, tone: 'soft' });
      words.forEach((word, i) => {
        s.text(x + names - 6, y + head + i * u + u / 2, word, { size: 12.5, anchor: 'end' });
        const long = word.length > 2;
        s.text(x + names + i * u + u / 2, y + head - 6 - (long ? measure(word, 12.5) / 2 : 6), word, { size: 12.5, turn: long });
      });
      return [x + names, y + head];
    };
    const [px, py] = table(0, 8, 'Plain attention', 'the whole table is stored');
    s.wipe(0, 1.5, { x: px, y: py, w: size, h: size }, () => s.cells(px, py, n, n, u, (col, row) => col <= row && 'violet'), { down: true });
    s.text(px + size, py + 12, 'empty: a token\ncan’t look at\nlater ones', { size: 12.5, anchor: 'end', tone: 'soft' });
    const [fx, fy] = table(s.pick(268, 0), s.pick(8, py + size + 40), 'FlashAttention', 'one tile at a time, then thrown away');
    const lx = fx + size + s.pick(38, 24);
    // The tiles run along the rows of two tokens, then along the next two, down to the last.
    let turn = 0;
    for (let row = 0; row < n / 2; row++) {
      s.at(first + turn * beat + 0.3, () => s.cells(lx, fy + row * tile, 2, 2, u, 'violet'), { faint: true });
      for (let col = 0; col <= row; col++) {
        const x = fx + col * tile, y = fy + row * tile, corner = col === row, at = first + turn * beat, last = turn === 9;
        const shape = (look: string, pale = false) => s.raw(`<path d="M${x} ${y}h${corner ? u : tile}${corner ? `v${u}h${u}v${u}` : `v${tile}`}h${-tile}z" class="${look}"${pale ? ' style="opacity:.18"' : ''}/>`);
        // pale while it waits, amber while it is worked out, dashed when it has been thrown away
        if (last) { s.only(0, at, () => shape('f-white dash', true)); s.at(at, () => shape('f-amber')); }
        else { s.at(at + beat, () => shape('f-white dash'), { faint: true }); s.only(at, at + beat, () => shape('f-amber')); }
        s.text(x + (corner ? u * 0.62 : u), y + (corner ? u * 1.38 : u), String(++turn), { size: 13, weight: 600 });
      }
    }
    s.arrow([[fx + size + 5, fy + size / 2], [lx - 6, fy + size / 2]], { tone: 'ink' });
    if (s.narrow) s.text(lx + u, fy - 49, 'two\nrunning\ntotals', { size: 13 });
    else s.text(lx + 2 * u + 10, fy + size / 2 - 17, 'two running\ntotals for\neach row', { size: 13, anchor: 'start' });
    const y = fy + size + 26;
    return y + s.key(0, y, [['violet', 'stored'], ['amber', 'worked out now'], ['white', 'used, then thrown away']]) - 4;
  },
};

export const cache: Drawing = {
  alt: 'Five rows, one for each word of four hundred twenty seven and the full stop, after 4 2 7 en. Without a cache every token before the new word is worked out again, so the rows work out 4, 5, 6, 7 and 8 tokens, 30 in all. With a cache the first row works out 4, and each later row works out only the newest token and keeps the rest from before: 8 in all.',
  draw(s) {
    const tape = ['4', '2', '7', 'en', 'four', 'hundred', 'twenty', 'seven', '.'], size = s.pick(13, 12), h = 26, gap = 7, beat = 0.8;
    const wide = tape.map(word => measure(word, size, 500) + (word.length < 3 ? 10 : 8.2));
    const rows = (x: number, y: number, title: string, sum: string, keeps: boolean, start: number) => {
      s.text(x, y, title, { anchor: 'start', weight: 600 });
      for (let i = 0; i < 5; i++) {
        const top = y + 20 + i * (h + gap), n = 4 + i;
        s.at(start + i * beat, () => {
          let left = x;
          for (let k = 0; k < n; k++) {
            s.box(left, top, wide[k], h, { fill: keeps && i > 0 && k < n - 1 ? 'violet' : 'amber', label: tape[k], size, radius: 1 });
            left += wide[k] + s.pick(2, 1.5);
          }
          s.arrow([[left + 2, top + h / 2], [left + s.pick(15, 13), top + h / 2]], { tone: 'ink' });
          s.box(left + s.pick(20, 17), top, Math.max(wide[n], 20), h, { fill: 'green', label: tape[n], size });
        }, { faint: true });
      }
      const end = y + 20 + 5 * (h + gap) + 8;
      s.at(start + 4 * beat + 0.4, () => s.text(x, end, sum, { anchor: 'start', size: 13.5 }), { faint: true });
      return end;
    };
    const names: [Fill, string][] = [['amber', 'worked out now'], ['violet', 'kept from before'], ['green', 'the word it writes']];
    const [a, b] = ['4 + 5 + 6 + 7 + 8 = 30 tokens worked out', '4 + 1 + 1 + 1 + 1 = 8 tokens worked out'];
    const y = rows(0, 8, 'Without a cache', a, false, 0);
    const z = rows(s.pick(348, 0), s.pick(8, y + 36), 'With a cache', b, true, 4.2);
    return z + 28 + s.key(0, z + 30, names) - 4;
  },
};

export const sharing: Drawing = {
  alt: 'What is kept for one token, with four heads, in three ways. First: each head keeps its own card, so 4 cards are kept. Second: all four heads use the same card, so 1 card is kept. Third: 1 short list is kept, and each head makes its own card from it when it needs one. Those cards are not kept.',
  draw(s) {
    const n = 4, wide = 196, w = 46, step = (wide - w) / (n - 1), h = 30;
    const way = (x: number, y: number, title: string, kept: string, kind: 'own' | 'one' | 'list') => {
      const mid = (i: number) => x + i * step + w / 2, heads = y + 34, made = heads + h + 30, keep = s.pick(made + h + 38, kind === 'list' ? made + h + 38 : made + 6), centre = x + wide / 2, bus = keep - 18;
      s.text(x, y, title, { anchor: 'start', size: 13.5, weight: 500 });
      for (let i = 0; i < n; i++) s.box(x + i * step, heads, w, h, { fill: 'amber', label: `head ${i + 1}`, size: 12 });
      if (kind === 'own') for (let i = 0; i < n; i++) {
        s.arrow([[mid(i), keep - 5], [mid(i), heads + h + 6]], { tone: 'ink' });
        s.box(x + i * step, keep, w, h, { fill: 'violet', label: 'card', size: 13 });
      } else {
        const to = kind === 'one' ? heads + h : made + h, thing = kind === 'one' ? w : 84;
        s.line([[centre, keep - 4], [centre, bus]], { tone: 'ink' });
        s.line([[mid(0), bus], [mid(n - 1), bus]], { tone: 'ink' });
        for (let i = 0; i < n; i++) s.arrow([[mid(i), bus], [mid(i), to + 6]], { tone: 'ink' });
        s.box(centre - thing / 2, keep, thing, h, { fill: 'violet', label: kind === 'one' ? 'card' : 'short list', size: 13 });
        if (kind === 'list') for (let i = 0; i < n; i++) {
          s.box(x + i * step, made, w, h, { dash: true, label: 'card', size: 13 });
          s.arrow([[mid(i), made - 5], [mid(i), heads + h + 6]], { tone: 'ink' });
        }
      }
      if (s.narrow) s.text(x + wide + 12, keep + h / 2, kept, { size: 13.5, weight: 600, anchor: 'start' });
      else s.text(centre, keep + h + 18, kept, { size: 13.5, weight: 600 });
      return keep + h;
    };
    s.text(0, 8, 'What is kept for one token', { anchor: 'start', weight: 600 });
    const names: [string, string, 'own' | 'one' | 'list'][] = [['Each head keeps\nits own card', '4 cards kept', 'own'], ['All four heads\nuse the same card', '1 card kept', 'one'], ['One short list. Each head\nmakes its own card from it', '1 short list kept', 'list']];
    let y = 40;
    names.forEach(([title, kept, kind], i) => { const end = way(s.pick(i * 238, 0), y, title, kept, kind); if (s.narrow) y = end + 34; else if (i === 2) y = end + 54; });
    if (s.narrow) y -= 4;
    return y - 2 + s.key(0, y, [['violet', 'kept in the cache'], ['white', 'made when needed, not kept']]);
  },
};

export const experts: Drawing = {
  alt: 'A token comes to the router, which picks the expert with the biggest share: expert 5, with 40%. Only that one of the eight small networks runs. The other seven are stored and idle. What it returns is added to the token.',
  draw(s) {
    const n = 8, pick = 4;
    if (s.narrow) {
      const w = 34, gap = 5.7, y = 164;
      s.box(106, 0, 100, 32, { fill: 'blue', label: 'one token' });
      s.arrow([[156, 36], [156, 52]], { tone: 'ink' });
      s.box(66, 58, 180, 44, { fill: 'white', label: 'router', sub: 'picks the biggest share' });
      for (let i = 0; i < n; i++) {
        const x = i * (w + gap), on = i === pick;
        s.box(x, y, w, 50, { fill: on ? 'amber' : 'white', dash: !on, label: `${i + 1}`, size: 13 });
        if (on) s.arrow([[x + w / 2, 106], [x + w / 2, y - 6]], { tone: 'ink' });
      }
      const mid = pick * (w + gap) + w / 2;
      s.text(mid + 9, 132, '40%', { anchor: 'start', weight: 600, size: 13.5 });
      s.text(0, y - 14, 'eight experts', { anchor: 'start', size: 13 });
      s.arrow([[mid, y + 54], [mid, y + 76]], { tone: 'ink' });
      s.box(mid - 66, y + 82, 132, 32, { fill: 'green', label: 'add to the token', size: 13 });
      s.text(0, y + 66, 'seven are stored, but idle', { anchor: 'start', size: 12.5, tone: 'soft' });
      return y + 116;
    }
    const x = 372, w = 112, h = 24, gap = 5, top = 0, mid = top + pick * (h + gap) + h / 2;
    s.box(0, mid - 18, 92, 36, { fill: 'blue', label: 'one token' });
    s.arrow([[98, mid], [128, mid]], { tone: 'ink' });
    s.box(134, mid - 22, 160, 44, { fill: 'white', label: 'router', sub: 'picks the biggest share' });
    for (let i = 0; i < n; i++) {
      const y = top + i * (h + gap), on = i === pick;
      s.box(x, y, w, h, { fill: on ? 'amber' : 'white', dash: !on, label: `expert ${i + 1}`, size: 13 });
    }
    s.arrow([[300, mid], [x - 6, mid]], { tone: 'ink' });
    s.text(333, mid - 14, '40%', { weight: 600, size: 13.5 });
    s.arrow([[x + w + 6, mid], [x + w + 40, mid]], { tone: 'ink' });
    s.box(x + w + 46, mid - 18, 142, 36, { fill: 'green', label: 'add to the token' });
    const bottom = (i: number) => top + i * (h + gap) + h;
    s.brace(top, bottom(pick - 1), x + w + 12, 'stored, but idle');
    s.brace(top + (pick + 1) * (h + gap), bottom(n - 1), x + w + 12, 'stored, but idle');
    return top + n * (h + gap) - gap + 2;
  },
};

export const sheet: Drawing = {
  alt: 'A sheet with two pigeonholes that hold 4 and 2, for four hundreds and two tens. Then ones, 5 is written on it, in two ways. Only adding puts 3 and 4 on top, so the sheet holds 7 and 6. Asking for the ones gives 9, which is wrong. Rubbing out first adds only 0.6 and 0.8, so the sheet holds 4.6 and 2.8. Asking for the ones gives 5, which is right.',
  draw(s) {
    const u = s.pick(56, 42), h = 38;
    const row = (y: number, title: string, added: string, after: [string, string], answer: string, good: boolean) => {
      s.text(0, y, title, { anchor: 'start', weight: 600 });
      const top = y + 30, mid = top + h / 2, holds = (x: number, numbers: [string, string]) => numbers.forEach((value, i) => s.box(x + i * u, top, u, h, { fill: 'violet', label: value, size: 15 }));
      const second = s.pick(276, 312 - 2 * u), from = 2 * u + s.pick(10, 8), to = second - s.pick(8, 7);
      holds(0, ['4', '2']);
      s.arrow([[from, mid], [to, mid]], { tone: 'ink' });
      s.text((from + to) / 2, mid - 15, 'write “ones: 5”', { size: 13 });
      s.text((from + to) / 2, mid + 15, added, { size: 13, tone: 'soft' });
      holds(second, after);
      const say = (x: number, middle: number) => {
        s.box(x, middle - h / 2, 46, h, { fill: good ? 'green' : 'coral', label: answer, size: 15 });
        s.mark(s.pick(x + 64, x - 18), middle, good);
      };
      if (s.narrow) {
        const low = top + h + 28;
        s.text(u, top + h + 14, 'hundreds, tens', { size: 12, tone: 'soft' });
        s.arrow([[second + u, top + h + 5], [second + u, low - 6 + 8]], { tone: 'ink' });
        s.text(second + u - 10, low - 10, 'ask for the ones', { size: 13, anchor: 'end' });
        say(second + u - 23, low + 8 + h / 2);
        return low + 8 + h;
      }
      s.text(u / 2, top + h + 13, 'hundreds', { size: 12.5, tone: 'soft' });
      s.text(u * 1.5, top + h + 13, 'tens', { size: 12.5, tone: 'soft' });
      s.arrow([[second + 2 * u + 10, mid], [second + 2 * u + 138, mid]], { tone: 'ink' });
      s.text(second + 2 * u + 74, mid - 15, 'ask for the ones', { size: 13 });
      say(second + 2 * u + 146, mid);
      s.text(second + 2 * u + 226, mid, good ? 'right' : 'wrong', { size: 13.5, anchor: 'start' });
      return top + h + 20;
    };
    const y = row(8, 'Only adding', 'adds 3 and 4', ['7', '6'], '9', false) + s.pick(22, 26);
    s.rule(y);
    return row(y + 24, 'Rub out first', s.pick('adds only 0.6 and 0.8', 'adds 0.6 and 0.8'), ['4.6', '2.8'], '5', true) + 2;
  },
};

/** What really happened when the small model guessed ahead: its guesses, and the big model's own word for each place, up to the first one that differs. */
const TRIPS: [guess: string[], kept: string[]][] = [
  [['three', 'million', 'eight', 'hundred'], ['three', 'million', 'eight', 'hundred', 'sixty']],
  [['nine', 'thousand', 'one', 'hundred'], ['nine', 'thousand', 'ten']],
  [['full stop'], ['full stop']],
];

export const guess: Drawing = {
  alt: `Writing 3,869,010 in ${TRIPS.length} trips through the big model. ${TRIPS.map(([words, kept], i) => `Trip ${i + 1}: the small model guesses ${words.join(' ')}. The big model says ${kept.join(' ')}.`).join(' ')} In trip 2 the guess one is wrong, so it is struck out together with the guess after it, and ten stands under it.`,
  draw(s) {
    const h = s.pick(28, 26), size = s.pick(14, 12), pad = s.pick(20, 9), gap = s.pick(5, 3), names = s.pick(196, 72), beat = 2.7;
    const wide = (word?: string) => (word ? measure(word, size, 500) + pad : 0);
    let y = s.pick(16, 8), time = 0;
    TRIPS.forEach(([words, kept], i) => {
      const agreed = words.findIndex((word, k) => word !== kept[k]), right = agreed < 0 ? words.length : agreed;
      const top = s.pick(y - h / 2, y + 16), low = top + h + 5;
      s.text(0, y, `Trip ${i + 1}`, { anchor: 'start', weight: 600, size: 13.5 });
      s.text(s.pick(56, 0), top + h / 2, s.pick('small model guesses', 'small model'), { anchor: 'start', size: s.pick(13, 12) });
      s.text(s.pick(56, 0), low + h / 2, s.pick('big model says', 'big model'), { anchor: 'start', size: s.pick(13, 12) });
      let x = names;
      const check = time + words.length * 0.25 + 0.5;
      for (let k = 0; k < Math.max(words.length, kept.length); k++) {
        // a guess and the big model’s word for the same place stand under each other
        const w = Math.max(wide(words[k]), wide(kept[k])), left = x;
        if (words[k]) {
          const good = k < right;
          const at = time + k * 0.25, struck = check + 0.5;
          s.only(at, struck, () => s.box(left, top, w, h));
          s.at(struck, () => s.box(left, top, w, h, { fill: good ? 'blue' : k === right ? 'coral' : 'white', dash: k > right }));
          s.at(at, () => s.text(left + w / 2, top + h / 2, words[k], { size, weight: 500 }));
          if (!good) s.at(struck, () => s.raw(`<path d="M${left + 4} ${top + h / 2 + 1}H${left + w - 4}" class="l-ink" style="stroke-width:1.5"/>`));
        }
        // one trip gives all of the big model’s words at once
        if (kept[k]) s.at(check, () => s.box(left, low, w, h, { fill: 'green', label: kept[k], size }));
        x += w + gap;
      }
      time += beat;
      y = low + h + s.pick(20 + h / 2, 22);
    });
    y -= s.pick(10, 6);
    return y + s.key(0, y, [['blue', 'guessed right'], ['coral', 'guessed wrong'], ['green', 'goes on the tape']]);
  },
};

export const hybrid: Drawing = {
  alt: 'Four layers, one above the other, after 3 words and after 12 words. Layers 1 to 3 each hold one sheet, and it has the same size both times. Layer 4 holds a row of cards, 3 of them after 3 words and 12 after 12 words. Qwen4 has ten such groups, each with weights of its own.',
  draw(s) {
    const h = 34, gap = 9, unit = s.pick(18, 14.5), step = s.pick(21, 16.8), sheetW = s.pick(48, 44), left = s.pick(78, 64);
    const stack = (x: number, top: number, title: string, words: number, start: number) => {
      s.text(x, top, title, { anchor: 'start', weight: 600 });
      [4, 3, 2, 1].forEach((layer, i) => {
        const y = top + 22 + i * (h + gap);
        s.text(x, y + h / 2, `layer ${layer}`, { anchor: 'start', size: 13, tone: 'soft' });
        if (layer < 4) { s.box(x + left, y, sheetW, h, { fill: 'violet', label: 'sheet', size: 13 }); return; }
        for (let k = 0; k < words; k++) s.at(start + k * 0.3, () => s.box(x + left + k * step, y, unit, h, { fill: 'violet' }), { faint: true });
      });
      return top + 22 + 4 * h + 3 * gap;
    };
    if (s.narrow) {
      const first = stack(0, 8, 'After 3 words', 3, 0.3);
      s.text(left + 3 * step + 8, 8 + 22 + h / 2, 'one card for each word', { anchor: 'start', size: 13 });
      s.text(left + sheetW + 12, 8 + 22 + 2 * (h + gap) + h / 2, 'always the same size', { anchor: 'start', size: 13 });
      s.rule(first + 20);
      return stack(0, first + 44, 'After 12 words', 12, 0.3) + 4;
    }
    stack(0, 8, 'After 3 words', 3, 0.3);
    s.text(left + 3 * step + 6, 8 + 22 + h / 2, 'one card for each word', { anchor: 'start', size: 13 });
    s.brace(8 + 22 + h + gap, 8 + 22 + 4 * h + 3 * gap, left + sheetW + 14, 'always the\nsame size');
    return stack(340, 8, 'After 12 words', 12, 0.3) + 4;
  },
};

export const asks: Drawing = {
  alt: 'Two questions about the same list of pairs. Above, the question is about mango: after the three layers with a sheet, the list of the last word says that it wants mango. The layer with cards finds the card mango, wood, and the answer is wood. Below, the question is still about mango, but what the three layers added for a question about carrot is copied in. Now the layer with cards finds carrot, red, and the model answers red.',
  draw(s) {
    const pairs: [string, string][] = [['elder', 'iron'], ['carrot', 'red'], ['cherry', 'steel'], ['mango', 'wood']];
    const row = (y: number, title: string, wanted: string, copied: boolean, start: number) => {
      const found = pairs.findIndex(([name]) => name === wanted), ch = 26, cg = 5;
      s.text(0, y, title, { anchor: 'start', weight: 600 });
      if (s.narrow) {
        const top = y + 24;
        s.box(0, top, 126, 46, { fill: 'white', label: '3 sheet layers', sub: copied ? 'asked for carrot' : 'asked for mango', dash: copied });
        s.arrow([[132, top + 23], [176, top + 23]], { tone: 'ink', dash: copied });
        s.box(182, top, 130, 46, { fill: 'amber', label: `wants ${wanted}`, sub: copied ? 'with the copy in it' : 'the last word’s list' });
        s.arrow([[247, top + 52], [247, top + 74]], { tone: 'ink' });
        const low = top + 100;
        s.text(156, low - 13, 'layer with cards', { anchor: 'start', size: 13, tone: 'soft' });
        pairs.forEach(([name, value], i) => { const cy = low + i * (ch + cg); s.box(156, cy, 156, ch, { fill: i === found ? 'violet' : 'white', label: `${name} = ${value}`, size: 13 }); if (i === found) s.lit({ x: 156, y: cy, w: 156, h: ch }, start + 1.2, start + 2.4); });
        const cy = low + found * (ch + cg) + ch / 2;
        s.arrow([[150, cy], [92, cy]], { tone: 'ink' });
        s.at(start + 2.4, () => s.box(20, cy - 17, 66, 34, { fill: copied ? 'coral' : 'green', label: pairs[found][1] }), { faint: true });
        return low + 4 * (ch + cg);
      }
      const top = y + 24, high = 4 * ch + 3 * cg, mid = top + high / 2;
      s.box(0, mid - 25, 130, 50, { fill: 'white', label: '3 sheet layers', sub: copied ? 'asked for carrot' : 'asked for mango', dash: copied });
      s.arrow([[136, mid], [180, mid]], { tone: 'ink', dash: copied });
      s.box(186, mid - 25, 128, 50, { fill: 'amber', label: `wants ${wanted}`, sub: copied ? 'with the copy in it' : 'the last word’s list' });
      s.lit({ x: 186, y: mid - 25, w: 128, h: 50 }, start, start + 1.2);
      const cy = top + found * (ch + cg) + ch / 2;
      s.arrow([[320, mid], [342, mid], [342, cy], [362, cy]], { tone: 'ink' });
      pairs.forEach(([name, value], i) => { const py = top + i * (ch + cg); s.box(368, py, 150, ch, { fill: i === found ? 'violet' : 'white', label: `${name} = ${value}`, size: 13 }); if (i === found) s.lit({ x: 368, y: py, w: 150, h: ch }, start + 1.2, start + 2.4); });
      s.text(443, top - 14, 'layer with cards', { size: 13, tone: 'soft' });
      s.arrow([[524, cy], [560, cy]], { tone: 'ink' });
      s.at(start + 2.4, () => s.box(566, cy - 17, 84, 34, { fill: copied ? 'coral' : 'green', label: pairs[found][1] }), { faint: true });
      return top + high;
    };
    const first = row(8, 'Asked for mango', 'mango', false, 0) + s.pick(24, 22);
    s.rule(first);
    return row(first + 26, s.pick('Asked for mango, with the copy about carrot', 'Asked for mango, with the copy'), 'carrot', true, 3) + 4;
  },
};

export const lookup: Drawing = {
  alt: 'The last two tokens are New, number 31, and York, number 4. The rule 7 times the first plus the second gives 221, and its last digit, 1, says which of the ten rows to fetch. A gate decides how useful the row is, and that much of it is added to the token York.',
  draw(s) {
    const rows = 10, cell = 22, rh = s.pick(19, 17), beat = 1.3;
    const table = (x: number, y: number) => {
      for (let r = 0; r < rows; r++) {
        s.text(x - 10, y + r * (rh + 2) + rh / 2, String(r), { size: 12.5, tone: r === 1 ? 'ink' : 'soft', weight: r === 1 ? 600 : 400, anchor: 'end' });
        s.cells(x, y + r * (rh + 2), 5, 1, [cell, rh], r === 1 ? 'violet' : 'white');
      }
      s.lit({ x, y: y + rh + 2, w: 5 * cell, h: rh }, 2 * beat, 3 * beat);
      return y + rows * (rh + 2);
    };
    if (s.narrow) {
      s.box(0, 0, 66, 34, { fill: 'blue', label: 'New' }); s.box(72, 0, 66, 34, { fill: 'amber', label: 'York' });
      s.text(33, 47, '31', { size: 13 }); s.text(105, 47, '4', { size: 13 });
      s.arrow([[146, 17], [168, 17]], { tone: 'ink' });
      s.box(174, 0, 138, 50, { fill: 'white', label: '7 × 31 + 4 = 221', sub: 'last digit: 1', size: 13.5 });
      s.lit({ x: 174, y: 0, w: 138, h: 50 }, beat, 2 * beat);
      const top = 92, x = 100, ry = top + rh + 2 + rh / 2;
      s.text(x, top - 14, 'the table', { anchor: 'start', size: 13, tone: 'soft' });
      s.arrow([[290, 56], [290, ry], [x + 5 * cell + 7, ry]], { tone: 'ink' });
      const low = table(x, top);
      s.arrow([[x - 28, ry], [36, ry], [36, low + 10]], { tone: 'ink' });
      s.box(0, low + 16, 116, 44, { fill: 'white', label: 'gate', sub: 'how useful is it?' });
      s.lit({ x: 0, y: low + 16, w: 116, h: 44 }, 3 * beat, 4 * beat);
      s.arrow([[122, low + 38], [150, low + 38]], { tone: 'ink' });
      s.at(4 * beat, () => s.box(156, low + 20, 156, 36, { fill: 'green', label: 'added to “York”' }), { faint: true });
      return low + 62;
    }
    const top = 26, x = 330, ry = top + rh + 2 + rh / 2;
    s.text(0, 8, 'the last two tokens', { anchor: 'start', size: 13, tone: 'soft' });
    s.box(0, top, 58, 34, { fill: 'blue', label: 'New' }); s.box(64, top, 58, 34, { fill: 'amber', label: 'York' });
    s.text(29, top + 48, '31', { size: 13 }); s.text(93, top + 48, '4', { size: 13 });
    s.arrow([[128, top + 17], [140, top + 17]], { tone: 'ink' });
    s.box(146, top - 8, 128, 50, { fill: 'white', label: '7 × 31 + 4 = 221', sub: 'last digit: 1', size: 13.5 });
    s.lit({ x: 146, y: top - 8, w: 128, h: 50 }, beat, 2 * beat);
    s.arrow([[280, ry], [306, ry]], { tone: 'ink' });
    s.text(x, 8, 'the table', { anchor: 'start', size: 13, tone: 'soft' });
    const low = table(x, top), right = x + 5 * cell;
    s.arrow([[right + 7, ry], [right + 40, ry]], { tone: 'ink' });
    s.box(right + 46, ry - 24, 124, 48, { fill: 'white', label: 'gate', sub: 'how useful is it?' });
    s.lit({ x: right + 46, y: ry - 24, w: 124, h: 48 }, 3 * beat, 4 * beat);
    s.arrow([[right + 108, ry + 30], [right + 108, ry + 62]], { tone: 'ink' });
    s.at(4 * beat, () => s.box(right + 38, ry + 68, 140, 36, { fill: 'green', label: 'added to “York”' }), { faint: true });
    return low + 2;
  },
};

export const river: Drawing = {
  alt: 'The 62 layers of River-1-Base side by side, the first on the left. 46 short bars are layers where a token sees only the newest 2,048 tokens. 16 tall bars, every fourth layer and the last, are layers where it sees a card of every token. A green mark under the second and the 31st layer shows where the model looks in its phrase book. Under all 62 layers runs one long box: the think step, where 16 of 1,536 experts work, and 2 more that help every token.',
  draw(s) {
    const count = 62, pitch = s.pick(10.8, 5), w = pitch - s.pick(2.6, 1.4), tall = 78, short = 22, top = s.pick(34, 58), low = top + tall;
    const all = (layer: number) => layer % 4 === 0 || layer === count, x = (layer: number) => (layer - 1) * pitch, end = x(count) + w;
    const bars = (kind: boolean) => { for (let layer = 1; layer <= count; layer++) if (all(layer) === kind) { const h = kind ? tall : short; s.cells(x(layer), low - h, 1, 1, [w, h], kind ? 'violet' : 'blue'); } };
    s.key(0, 8, [['blue', 'sees the newest 2,048 tokens: 46 layers'], ['violet', 'sees every token: 16 layers']]);
    s.wipe(0, 1.4, { x: 0, y: top, w: end, h: tall }, () => bars(false));
    s.wipe(1.6, 1.4, { x: 0, y: top, w: end, h: tall }, () => bars(true));
    // the phrase book, under the second and the 31st layer
    const mark = low + 14, book = (layer: number) => { const cx = x(layer) + w / 2; s.arrow([[cx, mark + 26], [cx, low + 5]], { tone: 'ink' }); };
    s.at(3.2, () => { book(2); book(31); });
    s.at(3.2, () => {
      const y = mark + 32, bw = s.pick(108, 98);
      s.box(0, y, bw, 28, { fill: 'green', label: 'phrase book', size: 13 });
      s.box(Math.min(x(31) + w / 2 - bw / 2, s.W - bw), y, bw, 28, { fill: 'green', label: 'phrase book', size: 13 });
    }, { faint: true });
    const desk = mark + 78;
    s.at(4.2, () => s.box(0, desk, end, s.pick(46, 80), { fill: 'amber', label: s.pick('In every layer, after looking back: think', 'In every layer, after looking\nback: think'), sub: s.pick('16 of 1,536 experts work, and 2 more that help every token', '16 of 1,536 experts work,\nand 2 more that help every token') }), { faint: true });
    return desk + s.pick(46, 80) + 2;
  },
};

export const plan: Drawing = {
  alt: 'The plan of one layer of River-1-Base, in eight steps. 1: four lists of 8,192 numbers run down the left side. 2: in the second and the 31st layer, 24 rows from the phrase book are added to them. 3: the four lists are blended into one. 4: the look. Three of four layers see the newest 2,048 tokens, every fourth and the last see all tokens, with short lists of 576 bytes. It has four helpers: labels know their neighbours, only what is new to the token, a volume knob for each head, and, only where all tokens are seen, louder requests in long texts. 5: the four lists trade parts with each other, and what the look found is added. 6: they are blended again. 7: the think step. The list is squeezed from 8,192 to 4,096 numbers, 16 of 1,536 experts work on it, and it is stretched again. Two more experts help every token. 8: the lists trade again, and the result is added. All this happens 62 times.',
  draw(s) {
    const x0 = s.pick(150, 56), end = s.W - 1, w = end - x0, spine = s.pick(38, 11), gap = s.pick(12, 5), right = spine + 3 * gap, pad = s.pick(14, 10), full = w - 2 * pad;
    const number = (x: number, y: number, step: number) => { s.dot(x, y, 10, 'deep'); s.text(x, y, String(step), { size: 13, weight: 600, tone: 'white' }); };
    const head = (y: number, h: number, fill: 'green' | 'violet' | 'amber', step: number, title: string) => { s.box(x0, y, w, h, { fill, faint: true }); number(x0 + pad + 10, y + 20, step); s.text(x0 + pad + 28, y + 20, title, { size: 15, weight: 600, anchor: 'start' }); };
    const out = (y: number, step: number, label: string) => { s.arrow([[right + 4, y], [x0 - 5, y]], { tone: 'ink' }); if (!s.narrow) { s.text((right + x0) / 2 + 9, y - 17, label, { size: 13 }); number((right + x0) / 2 - 21, y - 18, step); } else number(right + 14, y - 18, step); };
    const back = (y: number, step: number | false, label: string) => { s.arrow([[x0, y], [right + 7, y]], { tone: 'ink' }); if (!s.narrow) { s.text((right + x0) / 2 + (step ? 9 : 0), y - (step ? 17 : 12), label, { size: 13 }); if (step) number((right + x0) / 2 - 21, y - 18, step); } else if (step) number(right + 14, y - 18, step); };
    // the strands cross where the lists trade
    const trade = (y: number, step: number) => {
      for (let i = 0; i < 3; i++) for (const [a, b] of [[i, i + 1], [i + 1, i]]) s.line([[spine + a * gap, y - 28], [spine + b * gap, y - 10]], { tone: 'blue' });
      back(y, step, 'trade');
      if (!s.narrow) s.text((right + x0) / 2 + 9, y + 13, 'and add', { size: 13 });
    };

    // the phrase book
    const book = 30, bookH = s.pick(66, 96);
    s.at(1, () => { head(book, bookH, 'green', 2, 'Phrase book'); s.text(x0 + pad, book + 44, s.pick('Only in the 2nd and the 31st layer: 24 rows for the last 2, 3 and 4 tokens', 'Only in the 2nd and the 31st\nlayer: 24 rows for the last\n2, 3 and 4 tokens'), { size: 13, anchor: 'start' }); back(book + s.pick(44, 50), false, 'add'); });

    // the look
    const look = book + bookH + 16, kinds = look + 38, kindH = s.pick(62, 56), helpers = kinds + (s.narrow ? 2 * kindH + 8 + 45 : kindH + 28), half = (full - 10) / 2, helpH = 44;
    const lookH = helpers - look + s.pick(helpH, 2 * helpH + 8) + pad;
    s.at(2.2, () => out(look + 34, 3, 'blend'));
    s.at(3.2, () => {
      head(look, lookH, 'violet', 4, 'Look');
      s.box(x0 + pad, kinds, s.pick(half, full), kindH, { label: '3 of 4 layers', sub: 'the newest 2,048 tokens', size: 14 });
      s.box(s.pick(x0 + pad + half + 10, x0 + pad), s.pick(kinds, kinds + kindH + 8), s.pick(half, full), kindH, { label: 'Every 4th layer, and the last', sub: 'all tokens, one short list for each', size: 14 });
      s.text(x0 + pad, helpers - s.pick(13, 30), s.pick('Four helpers (the last one only where all tokens are seen)', 'Four helpers (the last one only\nwhere all tokens are seen)'), { size: 13, anchor: 'start', tone: 'soft' });
      const four = ['labels know\ntheir neighbours', 'only what\nis new', 'a knob for\neach head', 'louder in\nlong texts'];
      const gapH = 8, cols = s.pick(4, 2), each = s.pick([134, 112, 96, 0], [0, 0, 0, 0]), rest = full - 3 * gapH - 134 - 112 - 96;
      let x = x0 + pad;
      four.forEach((label, i) => {
        const wide = s.narrow ? (full - gapH) / 2 : i < 3 ? each[i] : rest;
        s.box(s.narrow ? x0 + pad + (i % cols) * (wide + gapH) : x, helpers + (s.narrow ? Math.floor(i / 2) * (helpH + 8) : 0), wide, helpH, { label, size: 13, weight: 400 });
        x += wide + gapH;
      });
    });
    s.at(4.4, () => trade(look + lookH - 34, 5));

    // the think step
    const think = look + lookH + 16, row = think + 38, rowH = 50, side = s.pick(118, 0), arrow = 20;
    const shared = row + (s.narrow ? 3 * rowH + 2 * 18 : rowH) + 10, thinkH = shared - think + s.pick(34, 50) + pad;
    s.at(5.6, () => out(think + 34, 6, 'blend'));
    s.at(6.6, () => {
      head(think, thinkH, 'amber', 7, 'Think');
      const squeeze: [string, string] = ['Squeeze', '8,192 to 4,096'], stretch: [string, string] = ['Stretch', '4,096 to 8,192'];
      if (s.narrow) {
        const at = (i: number) => row + i * (rowH + 18), cx = x0 + w / 2;
        s.box(x0 + pad, at(0), full, rowH, { label: squeeze[0], sub: `${squeeze[1]} numbers`, size: 14 }); s.arrow([[cx, at(0) + rowH + 2], [cx, at(1) - 4]]);
        s.box(x0 + pad, at(1), full, rowH, { label: '16 of 1,536 experts', sub: 'picked by the router', size: 14 }); s.arrow([[cx, at(1) + rowH + 2], [cx, at(2) - 4]]);
        s.box(x0 + pad, at(2), full, rowH, { label: stretch[0], sub: `${stretch[1]} numbers`, size: 14 });
      } else {
        const middle = full - 2 * side - 2 * arrow, x1 = x0 + pad, x2 = x1 + side + arrow, x3 = x2 + middle + arrow, y = row + rowH / 2;
        s.box(x1, row, side, rowH, { label: squeeze[0], sub: squeeze[1], size: 14 }); s.arrow([[x1 + side + 2, y], [x2 - 4, y]]);
        s.box(x2, row, middle, rowH, { label: '16 of 1,536 experts', sub: 'picked by the router', size: 14 }); s.arrow([[x2 + middle + 2, y], [x3 - 4, y]]);
        s.box(x3, row, side, rowH, { label: stretch[0], sub: stretch[1], size: 14 });
      }
      s.box(x0 + pad, shared, full, s.pick(34, 50), { label: s.pick('2 experts that help every token, on the full list', '2 experts that help every\ntoken, on the full list'), size: 13, weight: 400 });
    });
    s.at(7.8, () => trade(think + thinkH - 34, 8));

    // the four lists
    const low = think + thinkH + 8;
    number(right + s.pick(20, 18), 10, 1);
    s.text(right + s.pick(36, 34), 10, s.pick('Four lists of 8,192 numbers for one token', 'Four lists for one token'), { size: 13, anchor: 'start' });
    for (let i = 0; i < 4; i++) s.arrow([[spine + i * gap, 2], [spine + i * gap, low]], { tone: 'blue', head: 'none' });
    s.text(spine + 1.5 * gap, low + 14, s.pick('62 times', '62×'), { size: 13, weight: 500 });
    s.text(x0, low + 14, s.pick('After the last layer: one more blend, then a score for every possible next token', 'After the last layer: one more\nblend, then the scores'), { size: 13, anchor: 'start', tone: 'soft' });
    return low + s.pick(24, 42);
  },
};

export const lists: Drawing = {
  alt: 'The four lists of one token, with one number in each: 8, 4, 0 and 0, together 12. A blend of them, 50% of the first, 25% of the second, 25% of the third and 0% of the last, is 5. It goes into the look, and the look finds a 2. Meanwhile the four lists trade parts with each other and become 7, 4, 1 and 0, still 12 together. Then each gets its own amount of the 2: 1 time, half, half and 1.5 times. The new lists are 9, 5, 2 and 3.',
  draw(s) {
    const cw = s.pick(76, 42), rh = 34, gap = 8, y0 = 112, share = s.pick(18, 14), cols = s.pick([54, 236, 412, 596], [36, 112, 186, 270]), wide = s.pick(144, 64), row = (i: number) => y0 + i * (rh + gap), foot = row(4) + 6;
    const column = (at: number, values: string[], fill: Fill) => values.forEach((value, i) => s.box(cols[at], row(i), cw, rh, { fill, label: value, size: 15 }));
    const name = (at: number, label: string) => s.text(cols[at] + cw / 2, y0 - s.pick(16, 16), label, { size: 13, tone: 'soft' });
    column(0, ['8', '4', '0', '0'], 'blue'); name(0, s.pick('four lists', 'lists'));
    s.text(cols[0] + cw / 2, foot + 8, '12', { size: 14, weight: 600 });
    // read: a blend goes into the look
    const top = 30, bx = s.pick(cols[1], 74), find = s.pick(cols[2] - 6, 199), lw = s.pick(76, 50);
    s.at(1, () => { ['50%', '25%', '25%', '0%'].forEach((part, i) => s.text(share, row(i) + rh / 2, part, { size: 13 })); s.arrow([[share, y0 - 8], [share, top], [bx - 5, top]], { tone: 'ink' }); s.text(share + 8, top - 14, 'blend', { size: 13, anchor: 'start' }); s.box(bx, top - 17, s.pick(cw, 38), rh, { fill: 'blue', label: '5', size: 15 }); });
    const lookX = s.pick(cols[1] + cw + 24, 130);
    s.at(2, () => { s.arrow([[bx + s.pick(cw, 38) + 3, top], [lookX - 5, top]], { tone: 'ink' }); s.box(lookX, top - 17, lw, rh, { fill: 'violet', label: 'look', size: 14 }); });
    s.at(2.8, () => { const fx = s.pick(find + 40, find); s.arrow([[lookX + lw + 3, top], [fx - 5, top]], { tone: 'ink' }); s.box(fx, top - 17, s.pick(cw, 38), rh, { fill: 'green', label: '2', size: 15 }); });
    // the lists trade parts
    s.at(4, () => {
      for (let i = 0; i < 4; i++) for (let j = Math.max(0, i - 1); j <= Math.min(3, i + 1); j++) s.line([[cols[0] + cw + 3, row(i) + rh / 2], [cols[1] - 3, row(j) + rh / 2]], { tone: 'soft' });
      column(1, ['7', '4', '1', '0'], 'blue'); name(1, s.pick('after the trade', 'traded')); s.text(cols[1] + cw / 2, foot + 8, '12', { size: 14, weight: 600 });
    });
    // write: each list gets its own amount of what was found
    s.at(5.4, () => {
      const fx = s.pick(find + 40 + cw / 2, find + 19);
      s.arrow([[fx, top + 20], [fx, y0 - 28]], { tone: 'ink' });
      ['1', '½', '½', '1½'].forEach((amount, i) => { s.text((cols[1] + cw + cols[2]) / 2, row(i) + rh / 2, '+', { size: 16 }); s.box(cols[2], row(i), wide, rh, { fill: 'green', label: `${amount} × 2`, size: 15 }); s.text((cols[2] + wide + cols[3]) / 2, row(i) + rh / 2, '=', { size: 16 }); });
      s.text(cols[2] + wide / 2, y0 - 16, s.pick('its own amount', 'amount'), { size: 13, tone: 'soft' });
    });
    s.at(6.6, () => { column(3, ['9', '5', '2', '3'], 'blue'); name(3, s.pick('new lists', 'new')); });
    s.text(cols[0], foot + 30, s.pick('Added up, the four lists still hold 12 after the trade. Only what the look found is new.', 'After the trade, the four lists\nstill hold 12 together. Only what\nthe look found is new.'), { size: 13, anchor: 'start', tone: 'soft' });
    return foot + s.pick(40, 75);
  },
};

export const neo: Drawing = {
  alt: 'Two rows of bars, one bar for each layer of Neo-Flash-Base. The upper row is what the model stores, 48 layers: 12, then 24 in a frame, then 12. The lower row is what a token goes through, 96 layers: the first 12 once, the framed 24 three times, one pass after the other, and the last 12 once. At the end of each pass stands a gate. Every eighth bar is tall. There a token sees the whole text, and in all others only the newest 512 tokens. That makes 6 tall bars above and 12 below.',
  draw(s) {
    const pitch = s.pick(6, 2.75), w = pitch - s.pick(1.6, 0.75), gap = s.pick(24, 12), tall = s.pick(60, 52), short = s.pick(20, 18), pad = s.pick(5, 3);
    const wide = (layers: number) => layers * pitch - (pitch - w);
    const group = (x: number, low: number, first: number, count: number, framed: boolean) => {
      if (framed) s.box(x - pad, low - tall - 7, wide(count) + 2 * pad, tall + 14, { fill: 'amber', faint: true });
      for (let i = 0; i < count; i++) { const all = (first + i) % 8 === 0, h = all ? tall : short; s.cells(x + i * pitch, low - h, 1, 1, [w, h], all ? 'violet' : 'blue'); }
    };
    const keys = s.key(0, 8, [['blue', 'sees the newest 512 tokens'], ['violet', 'sees the whole text']]);
    s.dot(s.pick(366, 177), s.pick(8, keys - 8), 5, 'deep'); s.text(s.pick(378, 189), s.pick(8, keys - 8), 'gate', { size: 13, anchor: 'start' });
    // what is stored
    const title = keys + 26, low = title + 24 + tall, x0 = (s.W - 48 * pitch - 2 * gap) / 2, core = x0 + 12 * pitch + gap;
    s.text(0, title, 'What is stored: 48 layers', { size: 14, weight: 600, anchor: 'start' });
    group(x0, low, 1, 12, false); group(core, low, 13, 24, true); group(core + 24 * pitch + gap, low, 37, 12, false);
    // what a token goes through
    const second = low + s.pick(50, 46), base = second + 24 + tall, start = (i: number) => (i ? 12 * pitch + gap + (i - 1) * (24 * pitch + gap) : 0);
    s.text(0, second, 'What a token goes through: 96 layers', { size: 14, weight: 600, anchor: 'start' });
    const name = (i: number, count: number, label: string) => s.text(start(i) + wide(count) / 2, base + 22, label, { size: 13, tone: 'soft' });
    s.at(0.6, () => { group(start(0), base, 1, 12, false); name(0, 12, 'once'); });
    [1, 2, 3].forEach(pass => {
      const time = 0.4 + pass * 1.3, x = start(pass);
      s.lit({ x: core - pad, y: low - tall - 7, w: wide(24) + 2 * pad, h: tall + 14 }, time, time + 1.1);
      s.at(time, () => { group(x, base, 13, 24, true); name(pass, 24, s.pick(['first pass', 'second pass', 'third pass'], ['pass 1', 'pass 2', 'pass 3'])[pass - 1]); });
      s.at(time + 0.8, () => s.dot(x + 24 * pitch + (gap - pitch + w) / 2, base - tall / 2, s.pick(5, 2.8), 'deep'));
    });
    s.at(5.6, () => { group(start(4), base, 37, 12, false); name(4, 12, 'once'); });
    return base + 32;
  },
};

export const neoplan: Drawing = {
  alt: 'The plan of Neo-Flash-Base, from top to bottom. 1: the first step turns the token into a list of 2,304 numbers. 2: layers 1 to 12, each once. Then a large frame, layers 13 to 36, three times. It shows one of these 24 layers. 3: the look. Seven of eight layers see the newest 512 tokens, every eighth sees the whole text, with louder requests. A knob for each number can turn down what was found, and the rest is added to the list. 4: the think step. 4 of 576 experts are picked by the router, 1 more expert helps every token, and the result is added. 5: at the end of the frame, after layer 36, stands the gate. It gets the list from before the pass and the list from after it, and decides how much of the change counts. After the first and the second pass, a line leads from the gate back to the top of the frame. 6: after the third pass come layers 37 to 48, each once. 7: the last step gives every possible next token a score.',
  draw(s) {
    const W = s.W, side = s.pick(40, 16), frameX = 0.5, frameW = W - 1, spine = s.pick(40, 24), old = s.pick(16, 9), back = W - s.pick(22, 11), x0 = s.pick(150, 50), end = W - s.pick(46, 24), w = end - x0, pad = s.pick(14, 9), full = w - 2 * pad;
    const number = (x: number, y: number, step: number) => { s.dot(x, y, 10, 'deep'); s.text(x, y, String(step), { size: 13, weight: 600, tone: 'white' }); };
    const bar = (y: number, step: number, label: string, h = 36) => { s.box(side, y, W - 2 * side, h, { fill: 'white' }); number(side + 20, y + h / 2, step); s.text(side + 38, y + h / 2 - (label.split('\n').length - 1) * 9, label, { size: 14, weight: 500, anchor: 'start' }); return y + h; };
    const head = (y: number, h: number, fill: 'violet' | 'amber', step: number, title: string) => { s.box(x0, y, w, h, { fill, faint: true }); number(x0 + pad + 10, y + 21, step); s.text(x0 + pad + 28, y + 21, title, { size: 15, weight: 600, anchor: 'start' }); };
    const down = (x: number, from: number, to: number) => s.arrow([[x, from], [x, to]], { tone: 'ink' });

    let y = bar(0, 1, s.pick('First step: the token becomes a list of 2,304 numbers', 'First step: the token\nbecomes 2,304 numbers'), s.pick(36, 50));
    down(W / 2, y + 2, y + 18); y = bar(y + 22, 2, 'Layers 1 to 12, each once');

    // the part that goes round
    const top = y + 24, start = top + 62;
    const look = start + 20, half = (full - 10) / 2, kindH = s.pick(54, 54), kinds = look + 42, knob = kinds + (s.narrow ? 2 * kindH + 8 : kindH) + 10, lookH = knob - look + 34 + pad;
    const think = look + lookH + 18, desk = think + 42, thinkH = (s.narrow ? 2 * 50 + 8 : 50) + 42 + pad;
    const gate = think + thinkH + 26, gateH = s.pick(66, 86), low = gate + gateH + 14;
    s.box(frameX, top, frameW, low - top, { fill: 'none', dash: true });
    down(W / 2, y + 2, top - 3);
    s.text(s.pick(20, 12), top + 22, s.pick('Layers 13 to 36, three times. One of these 24 layers:', 'Layers 13 to 36, three times.\nOne of these 24 layers:'), { size: 15, weight: 600, anchor: 'start' });
    s.line([[spine, start], [spine, gate - 3]], { tone: 'blue' });
    s.arrow([[old, start], [old, gate - 5]], { tone: 'soft', dash: true });
    s.line([[old, start], [spine, start]], { tone: 'soft' });
    s.arrow([[spine, gate - 12], [spine, gate - 5]], { tone: 'blue' });
    const read = (at: number) => s.arrow([[spine + 3, at], [x0 - 5, at]], { tone: 'ink' });
    const add = (at: number) => { s.arrow([[x0, at], [spine + 5, at]], { tone: 'ink' }); if (!s.narrow) s.text((spine + x0) / 2, at - 12, 'add', { size: 13 }); };

    s.at(1, () => {
      head(look, lookH, 'violet', 3, 'Look'); read(look + 30);
      s.box(x0 + pad, kinds, s.pick(half, full), kindH, { label: '7 of 8 layers', sub: 'the newest 512 tokens', size: 14 });
      s.box(s.pick(x0 + pad + half + 10, x0 + pad), s.pick(kinds, kinds + kindH + 8), s.pick(half, full), kindH, { label: 'Every 8th layer: the whole text', sub: 'with louder requests', size: s.pick(14, 13) });
      s.box(x0 + pad, knob, full, 34, { label: s.pick('A knob for each number that comes back', 'A knob for each number'), size: 13, weight: 400 });
      add(look + lookH - 31);
    }, { faint: true });
    s.at(2.2, () => {
      head(think, thinkH, 'amber', 4, 'Think'); read(think + 30);
      s.box(x0 + pad, desk, s.pick(half, full), 50, { label: '4 of 576 experts', sub: 'picked by the router', size: 14 });
      s.box(s.pick(x0 + pad + half + 10, x0 + pad), s.pick(desk, desk + 58), s.pick(half, full), 50, { label: '1 more expert', sub: 'helps every token', size: 14 });
      add(think + thinkH - 25);
    }, { faint: true });
    s.at(3.4, () => {
      const gx = s.pick(8, 5), gw = end - gx;
      s.box(gx, gate, gw, gateH, { fill: 'green' }); number(gx + 20, gate + 22, 5);
      s.text(gx + 38, gate + 22, 'Gate, only after layer 36', { size: 15, weight: 600, anchor: 'start' });
      s.text(gx + 38, gate + 45, s.pick('How much of the change counts, from the list before the pass to the list after it?', 'How much of the change counts,\nfrom before the pass to after it?'), { size: 13, anchor: 'start' });
    }, { faint: true });
    s.at(4.2, () => s.arrow([[end + 2, gate + gateH / 2], [back, gate + gateH / 2], [back, start], [spine + 6, start]], { tone: 'violet' }));
    if (!s.narrow) s.at(4.2, () => s.text(back - 8, start - 12, 'after passes 1 and 2: once more', { size: 13, anchor: 'end' }));

    down(W / 2, low + 2, low + 30);
    s.text(W / 2 + 10, low + 15, 'after pass 3', { size: 13, anchor: 'start' });
    y = bar(low + 34, 6, 'Layers 37 to 48, each once');
    down(W / 2, y + 2, y + 18);
    return bar(y + 22, 7, s.pick('Last step: a score for every possible next token', 'Last step: a score for\nevery possible next token'), s.pick(36, 50)) + 1;
  },
};
