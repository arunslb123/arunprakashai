import { measure, type Drawing, type Fill, type Point, type Sheet } from './kit.ts';

// The drawings of "From RNN to mixture of experts, one repair at a time".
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
  alt: 'The digits 4, 2 and 7 above the words that come from them. In English, four hundred comes from the 4, twenty from the 2 and seven from the 7, so no lines cross. In German, vier hundert comes from the 4, sieben from the 7 and und zwanzig from the 2, so two lines cross.',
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
  alt: 'The tape 4 2 7 en four hundred twenty, and then a gap. A frame of four tokens slides along it. When the last word has to be written, the frame holds en, four, hundred and twenty. The 7 is outside.',
  draw(s) {
    const size = s.pick(14, 12), gap = s.pick(8, 3), h = 34, y = 44;
    const words: [string, Fill, number][] = s.narrow
      ? [['4', 'blue', 20], ['2', 'blue', 20], ['7', 'blue', 20], ['en', 'white', 24], ['four', 'green', 36], ['hundred', 'green', 57], ['twenty', 'green', 51], ['?', 'amber', 30]]
      : [['4', 'blue', 44], ['2', 'blue', 44], ['7', 'blue', 44], ['en', 'white', 48], ['four', 'green', 66], ['hundred', 'green', 86], ['twenty', 'green', 80], ['?', 'amber', 62]];
    const left: number[] = [], full = words.reduce((sum, [, , w]) => sum + w + gap, -gap), start = (s.W - full) / 2;
    words.reduce((x, [, , w]) => { left.push(x); return x + w + gap; }, start);
    const right = (i: number) => left[i] + words[i][2];
    // The word it is about to write arrives when the frame does.
    words.forEach(([label, fill, w], i) => s.at(i < 4 ? 0 : (i - 4) * 1.5, () => s.box(left[i], y, w, h, { fill, label, size }), { faint: i === 7 }));
    const frame = (i: number) => s.box(left[i] - 3, y - 7, right(i + 3) - left[i] + 6, h + 14, { fill: 'none', radius: 4 });
    const seen = (i: number) => s.raw(`<rect x="${left[i] - 3}" y="${y - 7}" width="${right(i + 3) - left[i] + 6}" height="${h + 14}" rx="4" class="l-ink" style="fill:none"/>`);
    for (let i = 0; i < 3; i++) s.only(i ? i * 1.5 : 0, (i + 1) * 1.5, () => { frame(i); seen(i); s.text((left[i] + right(i + 3)) / 2, 16, 'what it sees', { size: 13 }); });
    s.at(4.5, () => { frame(3); seen(3); s.text((left[3] + right(6)) / 2, 16, 'what it sees', { size: 13 }); });
    s.at(4.9, () => {
      const mid = left[2] + words[2][2] / 2;
      s.mark(mid, y + h + 22, false);
      s.text(s.pick(mid, 0), y + h + 46, s.pick('the 7 is out of view', 'the 7 is out of view'), { size: 13, anchor: s.pick('middle', 'start') });
      s.text(right(7), y + h + 46, 'so it guesses', { size: 13, anchor: 'end' });
      s.line([[left[7] + words[7][2] / 2, y + h + 6], [left[7] + words[7][2] / 2, y + h + 34]]);
    });
    return y + h + 56;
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
  alt: 'An RNN reads 4, 2, 7 and en, one after the other. After each token it has a note of six numbers. Each note is made from the token and the note before it, and has the same size.',
  draw(s) {
    const words = ['4', '2', '7', 'en'], cell = s.pick(15, 13), rows = 6, high = rows * cell, pitch = s.pick(134, 76), first = s.pick(84, 34), top = 34, mid = top + high / 2, under = top + high + 44;
    s.text(s.pick(0, 0), 8, s.pick('The note, after each token', 'The note, after each token'), { anchor: 'start', weight: 600 });
    s.cells(first - s.pick(74, 34), top, 1, rows, cell, 'white');
    if (!s.narrow) s.text(first - 74 + cell / 2, top + high + 16, 'blank', { size: 13, tone: 'soft' });
    words.forEach((word, i) => {
      const x = first + i * pitch, at = i * 1.4, w = s.pick(56, 40), from: Point = [i ? x - pitch + w : first - s.pick(74, 34) + cell, mid];
      s.at(at, () => s.box(x + w / 2 - s.pick(20, 16), under, s.pick(40, 32), 30, { fill: 'blue', label: word }), { faint: true });
      s.arrow([[x + w / 2, under - 5], [x + w / 2, top + high + 8]], { tone: 'ink' });
      if (i || !s.narrow) s.arrow([[from[0] + (i ? 4 : 5), mid], [x - 6, mid]], { tone: 'ink' });
      s.move([[x + w / 2, under - 8], [x + w / 2, top + high + 10]], { at, seconds: 0.5 });
      if (i) s.move([[from[0] + 6, mid], [x - 8, mid]], { at, seconds: 0.5 });
      s.at(at + 0.55, () => s.cells(x + (w - cell) / 2, top, 1, rows, cell, (_, row) => NOTE[i][row]), { faint: true });
      s.box(x, top - 6, w, high + 12, { fill: 'none', radius: 4 });
      s.lit({ x, y: top - 6, w, h: high + 12 }, at + 0.5, at + 1.3);
    });
    const last = first + 3 * pitch + s.pick(56, 40);
    if (!s.narrow) {
      s.arrow([[last + 6, mid], [last + 34, mid]], { tone: 'ink' });
      s.text(last + 44, mid, 'next word', { size: 13, anchor: 'start' });
    }
    return under + 32;
  },
};

export const gates: Drawing = {
  alt: 'One step of an LSTM. The long note comes in at the left and goes out at the right. On its way it is multiplied by the keep gate and the new content is added, through the add gate. The show gate decides which part goes into the short note. All three gates are worked out from the token and the last short note.',
  draw(s) {
    const lane = 44, W = s.W, [k, a, o] = s.pick([190, 330, 500], [130, 200, 272]);
    s.text(0, 10, s.pick('the long note, c', 'long note, c'), { anchor: 'start', weight: 600, size: 13.5 });
    s.raw(`<path d="M0 ${lane}H${W - 8}" class="l-violet" style="stroke-width:9;opacity:.35"/>`);
    s.arrow([[0, lane], [k - 14, lane]], { tone: 'ink' });
    s.arrow([[k + 13, lane], [a - 14, lane]], { tone: 'ink' });
    s.arrow([[a + 13, lane], [W - 2, lane]], { tone: 'ink' });
    s.sign(k, lane, '×', { fill: 'violet', r: 13 });
    s.sign(a, lane, '+', { fill: 'amber', r: 13 });
    const y = 118, h = 46, w = s.pick(112, 60), base = 236;
    const gate = (x: number, label: string, sub: string, fill: Fill) => s.box(x - w / 2, y, w, h, { fill, label, sub, size: s.pick(14, 13) });
    gate(k, 'keep', s.pick('0.98: nearly all', '0.98'), 'white');
    gate(a, 'add', s.pick('0.6 of the new', '0.6'), 'white');
    gate(o, 'show', s.pick('0.3 of it', '0.3'), 'white');
    s.arrow([[k, y - 5], [k, lane + 19]], { tone: 'ink' });
    s.arrow([[a, y - 5], [a, lane + 19]], { tone: 'ink' });
    // The long note is read through the show gate into the short note.
    s.line([[o, lane + 6], [o, y - 4]], { tone: 'ink' });
    s.line([[k, base - 18], [o, base - 18]]);
    for (const x of [k, a, o]) s.arrow([[x, base - 18], [x, y + h + 6]]);
    const left = s.pick(150, 96);
    s.box(0, base - 34, left - 14, 32, { fill: 'blue', label: s.pick('token + short note', 'token + h'), size: 13 });
    s.line([[left - 10, base - 18], [k, base - 18]]);
    if (s.narrow) return low(s, o, y + h, W, base);
    s.arrow([[o + w / 2 + 6, y + h / 2], [W - 82, y + h / 2]], { tone: 'ink' });
    s.text(W - 74, y + h / 2 - 9, 'the short\nnote, h', { anchor: 'start', size: 13.5, weight: 600 });
    return base + 2;
  },
};
function low(s: Sheet, _o: number, _y: number, W: number, base: number) {
  s.text(W, base + 18, '“show” writes the short note, h', { anchor: 'end', size: 13 });
  return base + 28;
}

export const both: Drawing = {
  alt: 'The digits 4, 2 and 7. A reader that comes from the left reaches the 4 having seen nothing else, and can’t say if it is forty or four hundred. A reader that comes from the right reaches the 4 having seen the 7 and the 2, so it knows that two digits follow: four hundred.',
  draw(s) {
    const x0 = s.pick(196, 64), pitch = s.pick(94, 78), w = 46, h = 34, mid = (i: number) => x0 + i * pitch + w / 2;
    const row = (y: number, right: boolean) => {
      ['4', '2', '7'].forEach((label, i) => s.box(x0 + i * pitch, y, w, h, { fill: i === 0 || right ? 'blue' : 'white', label, dash: i > 0 && !right }));
    };
    const [a, b] = s.pick([58, 176], [64, 214]);
    s.text(s.pick(0, 0), s.pick(a + h / 2, 10), s.pick('From the left', 'From the left'), { anchor: 'start', weight: 600 });
    row(a, false);
    s.arrow([[x0 - 44, a + h / 2], [x0 - 7, a + h / 2]], { tone: 'ink' });
    s.text(mid(1) + pitch / 2, a - 16, 'not read yet', { size: 13, tone: 'soft' });
    const say = (y: number, good: boolean, text: string) => {
      const x = s.pick(mid(2) + 62, x0 - 2), at = s.pick(y + h / 2, y + h + 24);
      s.mark(x + 9, at, good);
      s.text(x + 26, at, text, { anchor: 'start', size: 13.5 });
    };
    say(a, false, s.pick('forty? four hundred?', 'forty? four hundred?'));
    s.rule(s.pick(b - 48, b - 60));
    s.text(0, s.pick(b + h / 2, b - 38), 'From the right', { anchor: 'start', weight: 600 });
    row(b, true);
    s.arrow([[mid(2) - w / 2 - 6, b + h / 2], [mid(1) + w / 2 + 7, b + h / 2]], { tone: 'ink' });
    s.arrow([[mid(1) - w / 2 - 6, b + h / 2], [mid(0) + w / 2 + 7, b + h / 2]], { tone: 'ink' });
    s.text(mid(1) + pitch / 2, b - 16, 'read already', { size: 13, tone: 'soft' });
    say(b, true, s.pick('two follow: four hundred', 'two follow: four hundred'));
    return s.pick(b + h + 2, b + h + 36);
  },
};

export const look: Drawing = {
  alt: 'The model has written four hundred twenty and needs the next word. Its query is compared with the key of each digit. The scores become shares: 1% for the 4, 2% for the 2 and 97% for the 7. It takes that share of each value, adds them up, and writes seven.',
  draw(s) {
    const digits = ['4', '2', '7'], shares = [0.01, 0.02, 0.97];
    if (s.narrow) {
      const x = [40, 124, 208], w = 64;
      s.box(56, 0, 200, 34, { fill: 'amber', label: 'which digit do I need?', size: 13.5 });
      s.text(266, 17, 'query', { size: 13, anchor: 'start', weight: 600 });
      digits.forEach((digit, i) => {
        const mid = x[i] + w / 2;
        s.arrow([[mid, 38], [mid, 60]]);
        s.box(x[i], 66, w, 30, { fill: 'violet', label: ['first', 'second', 'third'][i], size: 13 });
        s.text(mid, 116, `${Math.round(shares[i] * 100)}%`, { weight: 600 });
        s.box(x[i] + 14, 130, 36, 44, { fill: 'white' });
        s.box(x[i] + 14, 130 + 44 * (1 - shares[i]), 36, 44 * shares[i], { fill: 'amber', radius: 0 });
        s.box(x[i], 184, w, 30, { fill: 'violet', label: `“${digit}”`, size: 13.5 });
        s.line([[mid, 218], [mid, 234]]);
      });
      s.text(0, 81, 'key', { size: 13, anchor: 'start', weight: 600 });
      s.text(0, 199, 'value', { size: 13, anchor: 'start', weight: 600 });
      s.line([[72, 234], [240, 234]]);
      s.arrow([[156, 234], [156, 252]], { tone: 'ink' });
      s.box(110, 258, 92, 32, { fill: 'green', label: 'seven' });
      return 292;
    }
    const x = [214, 334, 454], w = 88;
    s.text(0, 17, 'query', { anchor: 'start', weight: 600 });
    s.box(214, 0, 328, 34, { fill: 'amber', label: 'after “twenty”: which digit do I need?' });
    s.text(0, 87, 'keys', { anchor: 'start', weight: 600 });
    s.text(0, 151, 'shares', { anchor: 'start', weight: 600 });
    s.text(0, 211, 'values', { anchor: 'start', weight: 600 });
    s.text(64, 87, 'a label per digit', { anchor: 'start', size: 13, tone: 'soft' });
    s.text(64, 151, 'they add up to 1', { anchor: 'start', size: 13, tone: 'soft' });
    s.text(64, 211, 'what it has to offer', { anchor: 'start', size: 13, tone: 'soft' });
    digits.forEach((digit, i) => {
      const mid = x[i] + w / 2;
      s.arrow([[mid, 39], [mid, 65]]);
      s.box(x[i], 71, w, 32, { fill: 'violet', label: ['first', 'second', 'third'][i], size: 13.5 });
      s.box(x[i], 142, w, 18, { fill: 'white' });
      s.box(x[i], 142, w * shares[i], 18, { fill: 'amber', radius: 0 });
      s.text(mid, 126, `${Math.round(shares[i] * 100)}%`, { weight: 600, size: 13.5 });
      s.box(x[i], 195, w, 32, { fill: 'violet', label: `“${digit}”` });
      s.line([[mid, 231], [mid, 247]]);
    });
    s.line([[x[0] + w / 2, 247], [629, 247]]);
    s.arrow([[629, 247], [629, 233]], { tone: 'ink' });
    s.box(586, 195, 86, 32, { fill: 'green', label: 'seven' });
    return 250;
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
  alt: 'Left: plain attention fills a table of words by words and keeps it in the big store. Right: FlashAttention works through the same table one tile at a time. Each tile is used and dropped, and only three running totals per word stay: the biggest score, the sum of weights and the weighted sum.',
  draw(s) {
    const n = 8, u = s.pick(20, 15), size = n * u, step = 0.42;
    const table = (x: number, y: number, title: string, sub: string) => {
      s.text(x, y, title, { anchor: 'start', weight: 600 });
      s.text(x, y + 19, sub, { anchor: 'start', size: 13, tone: 'soft' });
      return y + 36;
    };
    const plainX = 0, plainY = table(0, 8, 'Plain attention', 'the whole table is stored');
    s.box(plainX, plainY, size, size, { fill: 'none' });
    s.wipe(0, 2.4, { x: plainX, y: plainY, w: size, h: size }, () => s.cells(plainX, plainY, n, n, u, 'violet'), { down: true });
    const fx = s.pick(246, 0), fy = table(fx, s.pick(8, plainY + size + 40), 'FlashAttention', 'one tile at a time, then dropped');
    s.cells(fx, fy, n, n, u, 'white');
    // The tiles run along the first two questions, then the next two. Each one lights up and is gone again.
    const tile = 2;
    for (let row = 0; row < n / tile; row++) for (let col = 0; col < n / tile; col++) {
      const at = (row * (n / tile) + col) * step, area = { x: fx + col * tile * u, y: fy + row * tile * u, w: tile * u, h: tile * u };
      if (row === 2 && col === 2) { s.only(at, at + step, () => s.cells(area.x, area.y, tile, tile, u, 'amber')); continue; }
      s.only(at, at + step, () => s.cells(area.x, area.y, tile, tile, u, 'amber'));
    }
    const lx = fx + size + s.pick(42, 34), names = ['biggest', 'sum', 'weighted'];
    names.forEach((_, i) => {
      const x = lx + i * (u + s.pick(8, 5));
      for (let row = 0; row < n / tile; row++) s.at(row * (n / tile) * step + step / 2, () => s.cells(x, fy + row * tile * u, 1, tile, u, 'green'), { faint: true });
    });
    s.arrow([[fx + size + 6, fy + size / 2], [lx - 7, fy + size / 2]], { tone: 'ink' });
    const tx = lx + 3 * u + s.pick(30, 22);
    s.text(tx, fy + 10, s.pick('three totals\nfor each word:\nthe biggest score,\nthe sum of weights,\nthe weighted sum', 'three\ntotals\nper word'), { anchor: 'start', size: 13 });
    // What is left when it is done: the last tile.
    s.at(16 * step, () => s.cells(fx + 6 * u, fy + 6 * u, tile, tile, u, 'amber'));
    return fy + size + 2;
  },
};

export const cache: Drawing = {
  alt: 'Two staircases for writing four hundred twenty seven and the full stop after 4 2 7 en. Without a cache each step works through every position again: 4, 5, 6, 7 and 8, which is 30. With a cache the first step works through 4, and each later step through 1: 8 in all.',
  draw(s) {
    const steps = ['four', 'hundred', 'twenty', 'seven', '.'], u = s.pick(26, 21), h = s.pick(24, 24), gap = 6, beat = 0.9;
    const stair = (x: number, y: number, title: string, keeps: boolean, start: number) => {
      s.text(x, y, title, { anchor: 'start', weight: 600 });
      steps.forEach((word, i) => {
        const n = 4 + i, top = y + 22 + i * (h + gap), at = start + i * beat;
        s.at(at, () => {
          s.cells(x, top, n, 1, [u, h], col => (keeps && i > 0 && col < n - 1 ? 'violet' : 'amber'));
          s.text(x + n * u + 10, top + h / 2, word, { anchor: 'start', size: 13 });
        }, { faint: true });
      });
      return y + 22 + 5 * (h + gap);
    };
    if (s.narrow) {
      const y = stair(0, 8, 'Without a cache', false, 0);
      s.text(0, y + 12, '4 + 5 + 6 + 7 + 8 = 30 positions', { anchor: 'start', size: 13.5 });
      const z = stair(0, y + 52, 'With a cache', true, 4.8);
      s.text(0, z + 12, '4 + 1 + 1 + 1 + 1 = 8 positions', { anchor: 'start', size: 13.5 });
      return z + s.key(0, z + 40, [['amber', 'worked out now'], ['violet', 'kept']]) + 42;
    }
    const y = stair(0, 8, 'Without a cache', false, 0);
    stair(376, 8, 'With a cache', true, 4.8);
    s.text(0, y + 12, '4 + 5 + 6 + 7 + 8 = 30 positions', { anchor: 'start' });
    s.text(376, y + 12, '4 + 1 + 1 + 1 + 1 = 8 positions', { anchor: 'start' });
    return y + 40 + s.key(0, y + 42, [['amber', 'worked out now'], ['violet', 'kept from before']]) - 4;
  },
};

export const experts: Drawing = {
  alt: 'A token comes to the router, which picks one of eight small networks. Only that one runs. The other seven are stored and idle. What it returns is added to the token.',
  draw(s) {
    const n = 8, pick = 4;
    if (s.narrow) {
      const w = 34, gap = 5.7, y = 150;
      s.box(106, 0, 100, 32, { fill: 'blue', label: 'one token' });
      s.arrow([[156, 36], [156, 52]], { tone: 'ink' });
      s.box(86, 58, 140, 34, { fill: 'white', label: 'router' });
      for (let i = 0; i < n; i++) {
        const x = i * (w + gap), on = i === pick;
        s.box(x, y, w, 58, { fill: on ? 'amber' : 'white', dash: !on, label: `${i + 1}`, size: 13 });
        if (on) s.arrow([[156, 96], [156, 120], [x + w / 2, 120], [x + w / 2, y - 6]], { tone: 'ink' });
      }
      const mid = pick * (w + gap) + w / 2;
      s.arrow([[mid, y + 62], [mid, y + 84]], { tone: 'ink' });
      s.box(mid - 66, y + 90, 132, 32, { fill: 'green', label: 'add to the token', size: 13 });
      s.text(0, y - 16, 'eight experts', { anchor: 'start', size: 13 });
      return y + 124;
    }
    const x = 296, w = 116, h = 24, gap = 5, top = 0, mid = top + pick * (h + gap) + h / 2;
    s.box(0, mid - 18, 92, 36, { fill: 'blue', label: 'one token' });
    s.arrow([[98, mid], [128, mid]], { tone: 'ink' });
    s.box(134, mid - 22, 96, 44, { fill: 'white', label: 'router', sub: 'picks one' });
    for (let i = 0; i < n; i++) {
      const y = top + i * (h + gap), on = i === pick;
      s.box(x, y, w, h, { fill: on ? 'amber' : 'white', dash: !on, label: `expert ${i + 1}`, size: 13 });
    }
    s.arrow([[236, mid], [x - 6, mid]], { tone: 'ink' });
    s.arrow([[x + w + 6, mid], [x + w + 40, mid]], { tone: 'ink' });
    s.box(x + w + 46, mid - 18, 132, 36, { fill: 'green', label: 'add to the token' });
    s.text(x + w + 14, top + 12, 'stored, but idle', { anchor: 'start', size: 13, tone: 'soft' });
    return top + n * (h + gap) - gap + 2;
  },
};

export const brackets: Drawing = {
  alt: 'Queries times keys first gives a table of words by words, which grows with the text. Keys times values first gives a small square of d by d, which stays the same size however long the text is.',
  draw(s) {
    const N = s.pick(108, 84), d = s.pick(26, 22), h = N;
    const mat = (x: number, y: number, w: number, high: number, label: string, fill: Fill) => { s.box(x, y, w, high, { fill, label, size: 14 }); return x + w; };
    const first = (x: number, y: number) => {
      s.text(x, y, 'Queries and keys first', { anchor: 'start', weight: 600 });
      const top = y + 24;
      let at = mat(x, top, h, h, s.pick('words × words', 'words ×\nwords'), 'amber');
      s.text(at + 14, top + h / 2, '×', { size: 16 });
      at = mat(at + 28, top, d, h, 'V', 'violet');
      return top + h;
    };
    const second = (x: number, y: number) => {
      s.text(x, y, 'Keys and values first', { anchor: 'start', weight: 600 });
      const top = y + 24;
      const at = mat(x, top, d, h, 'Q', 'violet');
      s.text(at + 14, top + h / 2, '×', { size: 16 });
      s.box(at + 28, top + (h - d) / 2, d, d, { fill: 'amber' });
      s.text(at + 28 + d + 12, top + h / 2 - 9, 'd × d, the note:\nalways this size', { anchor: 'start', size: 13 });
      return top + h;
    };
    if (s.narrow) return second(0, first(0, 8) + 34) + 2;
    first(0, 8);
    return second(360, 8) + 2;
  },
};

/** What really happened when the small model guessed ahead: its four guesses, and the words the big model kept or wrote. */
const TRIPS: [guess: string[], kept: string[]][] = [
  [['three', 'million', 'eight', 'hundred'], ['three', 'million', 'eight', 'hundred', 'sixty']],
  [['nine', 'thousand', 'one', 'hundred'], ['nine', 'thousand', 'ten']],
  [['.', '.', '.', '.'], ['.']],
];

export const guess: Drawing = {
  alt: `Writing 3869010 in ${TRIPS.length} trips through the big model. ${TRIPS.map(([words, kept], i) => `Trip ${i + 1}: the small model guesses ${words.join(' ')}, and the big one keeps or writes ${kept.join(' ')}.`).join(' ')}`,
  draw(s) {
    const h = s.pick(30, 28), size = s.pick(14, 12), pad = s.pick(22, 9), gap = s.pick(5, 3), first = s.pick(92, 0), wide = (word: string) => Math.max(s.pick(34, 26), measure(word, size, 500) + pad);
    let y = s.pick(4, 22), time = 0;
    TRIPS.forEach(([words, kept], i) => {
      s.text(0, s.pick(y + h / 2, y - 14), `Trip ${i + 1}`, { anchor: 'start', weight: 600, size: 13.5 });
      let x = first, agreed = 0;
      while (agreed < words.length && kept[agreed] === words[agreed]) agreed++;
      const done = kept.includes('.') && agreed >= kept.length;
      words.forEach((word, k) => {
        const w = wide(word), at = time + k * 0.25, good = k < agreed, left = x;
        if (!(done && k >= kept.length)) {
          s.only(at, time + 1.8, () => s.box(left, y, w, h, { fill: 'blue' }));
          s.at(time + 1.4, () => s.box(left, y, w, h, { fill: good ? 'green' : k === agreed ? 'coral' : 'white', dash: k > agreed }));
          s.at(at, () => s.text(left + w / 2, y + h / 2, word, { size, weight: 500 }));
        }
        x += w + gap;
      });
      if (!done) {
        const word = kept.at(-1)!, w = wide(word), left = x + s.pick(18, 6);
        s.at(time + 1.9, () => s.box(left, y, w, h, { fill: 'amber', label: word, size }));
      }
      time += 2.6;
      y += h + s.pick(16, 32);
    });
    y += s.pick(12, -8);
    return y + s.key(0, y, [['green', 'guessed right'], ['coral', 'guessed wrong'], ['amber', s.pick('the big model’s own word', 'the big model’s word')]]);
  },
};
