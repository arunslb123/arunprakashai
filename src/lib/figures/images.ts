import type { Drawing, Sheet } from './kit.ts';

// The drawings of "Anthropic Claude 3: Messages API with Images".
// Amber is the picture in all its forms, violet is text that you write, green is what Claude answers.

const code = { anchor: 'start', size: 12, mono: true } as const;

/** The benchmark table as a small picture. */
function table(s: Sheet, x: number, y: number, w: number, h: number) {
  s.box(x, y, w, h, { fill: 'amber' });
  s.cells(x + 12, y + 11, 4, 4, [(w - 24) / 4, (h - 22) / 4], 'white');
}

/** The user message with its two blocks. Returns the middle of the picture block and the bottom of the card. */
function message(s: Sheet, x: number, y: number, w: number) {
  s.box(x, y, w, 184, { fill: 'white' });
  s.text(x + 12, y + 18, 'role: "user"', { ...code, tone: 'soft' });
  s.text(x + 12, y + 38, 'content:', { ...code, tone: 'soft' });
  s.box(x + 12, y + 52, w - 24, 66, { fill: 'amber' });
  ['type: "image"', 'media_type: "image/jpeg"', 'data: "/9j/4AAQSkZJ…"'].forEach((line, i) => s.text(x + 22, y + 67 + i * 18, line, code));
  s.box(x + 12, y + 126, w - 24, 46, { fill: 'violet' });
  ['type: "text"', 'text: "Describe this image."'].forEach((line, i) => s.text(x + 22, y + 140 + i * 18, line, code));
  return { middle: y + 85, bottom: y + 184 };
}

export const inside: Drawing = {
  alt: 'The file claude_results.jpeg, of 1.2 million bytes, becomes a base64 string of 1.6 million letters that starts with /9j/4AAQSkZJ. The string goes into the data field of an image block in the user message. A text block with the words Describe this image follows it.',
  draw(s) {
    const lines = ['/9j/4AAQSkZJRg', 'ABAgEASABIAAD/', '4QDKRXhpZgAATU'];
    const string = (x: number, y: number, w: number) => {
      s.box(x, y, w, 66, { fill: 'amber' });
      lines.forEach((line, i) => s.text(x + 12, y + 15 + i * 18, line, code));
    };
    if (s.narrow) {
      table(s, 0, 0, 128, 66);
      s.text(142, 23, 'claude_results.jpeg', code);
      s.text(142, 43, '1.2 million bytes', { anchor: 'start', size: 13, tone: 'soft' });
      s.arrow([[64, 74], [64, 104]], { label: 'base64' });
      string(0, 112, 128);
      s.text(142, 135, 'a string', { anchor: 'start', size: 13 });
      s.text(142, 155, '1.6 million letters', { anchor: 'start', size: 13, tone: 'soft' });
      s.arrow([[64, 186], [64, 216]], { label: 'data' });
      return message(s, 0, 224, s.W).bottom + 2;
    }
    const w = 138, gap = 64, card = 2 * (w + gap), { middle, bottom } = message(s, card, 2, s.W - card), y = middle - 33;
    table(s, 0, y, w, 66);
    s.text(w / 2, y + 83, 'claude_results.jpeg', { size: 12, mono: true });
    s.text(w / 2, y + 102, '1.2 million bytes', { size: 13, tone: 'soft' });
    s.arrow([[w + 7, middle], [w + gap - 7, middle]], { label: 'base64' });
    string(w + gap, y, w);
    s.text(w + gap + w / 2, y + 83, 'a string', { size: 13 });
    s.text(w + gap + w / 2, y + 102, '1.6 million letters', { size: 13, tone: 'soft' });
    s.arrow([[2 * w + gap + 7, middle], [card + 5, middle]], { label: 'data' });
    return bottom + 2;
  },
};

const BYTES = [0xff, 0xd8, 0xff], ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

export const base64: Drawing = {
  alt: 'The first three bytes of the file are FF, D8 and FF. Written as 24 bits and cut into four groups of six, they are the numbers 63, 61, 35 and 63, which stand for the letters /, 9, j and /.',
  draw(s) {
    const bits = BYTES.map(byte => byte.toString(2).padStart(8, '0')).join(''), w = s.pick(24, 13), h = 28;
    const left = s.pick(s.W - 24 * w, 0), top = s.pick(28, 56);
    if (!s.narrow) {
      s.text(0, 8, 'three bytes', { anchor: 'start', size: 13, tone: 'soft' });
      s.text(0, top + h / 2, '24 bits', { anchor: 'start', size: 13, tone: 'soft' });
      s.text(0, top + h + 46, 'four letters', { anchor: 'start', size: 13, tone: 'soft' });
    } else s.text(0, 8, 'three bytes, as 24 bits', { anchor: 'start', size: 13, tone: 'soft' });
    BYTES.forEach((byte, i) => {
      const x = left + 8 * i * w + 2, end = left + 8 * (i + 1) * w - 2, y = top - 8;
      s.line([[x, y + 5], [x, y], [end, y], [end, y + 5]]);
      s.text((x + end) / 2, y - 12, byte.toString(16).toUpperCase(), { size: 13, mono: true, weight: 600 });
    });
    // The bits arrive by eight, one byte after the other. Then the same row is cut by six, and each six become a letter.
    const cut = 2.7, letter = (i: number) => cut + 0.6 + i * 1.1;
    s.only(-1, cut + 0.4, () => s.cells(left, top, 24, 1, [w, h], 'white'));
    s.at(cut, () => s.cells(left, top, 24, 1, [w, h], col => (Math.floor(col / 6) % 2 ? 'grey' : 'white')));
    BYTES.forEach((_, byte) => {
      s.lit({ x: left + 8 * byte * w, y: top, w: 8 * w, h }, 0.1 + byte * 0.8, 0.9 + byte * 0.8);
      s.at(0.3 + byte * 0.8, () => { for (let i = 8 * byte; i < 8 * byte + 8; i++) s.text(left + (i + 0.5) * w, top + h / 2, bits[i], { size: 12.5, mono: true }); });
    });
    for (let i = 0; i < 4; i++) {
      const value = parseInt(bits.slice(6 * i, 6 * i + 6), 2), middle = left + (6 * i + 3) * w;
      s.arrow([[middle, top + h + 6], [middle, top + h + 24]]);
      s.lit({ x: middle - 3 * w, y: top, w: 6 * w, h }, letter(i), letter(i) + 1);
      s.move([[middle, top + h + 4], [middle, top + h + 30]], { at: letter(i) + 0.25, seconds: 0.5 });
      s.box(middle - 32, top + h + 30, 64, 32, { fill: 'amber' });
      s.at(letter(i) + 0.65, () => {
        s.text(middle, top + h + 46, ALPHABET[value], { size: 15, mono: true, weight: 600 });
        s.text(middle, top + h + 76, `number ${value}`, { size: 12.5, tone: 'soft' });
      });
    }
    if (s.narrow) s.text(0, top + h + 100, 'four letters and their numbers', { anchor: 'start', size: 13, tone: 'soft' });
    return top + h + s.pick(86, 110);
  },
};

export const shrink: Drawing = {
  alt: 'Two pictures drawn to scale. The table is sent at 2200 by 1954 pixels, which is 5,732 tokens by the formula, but the call counted 1,640 tokens, so Claude saw a smaller copy. The éclair is sent at 1456 by 816 pixels, which is 1,584 tokens by the formula, and the call counted 1,648.',
  draw(s) {
    const scale = 0.078, floor = 2200 * scale * (1954 / 2200);
    const pictures: [name: string, w: number, h: number, counted: number, seen: number][] = [
      ['the table', 2200, 1954, 1640, Math.sqrt(1640 / 5732)],
      ['the éclair', 1456, 816, 1648, 1],
    ];
    const pair = (x: number, second: number, bottom: number, [name, w, h, counted, seen]: (typeof pictures)[number]) => {
      const formula = Math.round((w * h) / 750).toLocaleString('en-US');
      s.box(x, bottom - h * scale, w * scale, h * scale, { fill: 'amber', label: name, size: 13 });
      s.box(second, bottom - h * scale * seen, w * scale * seen, h * scale * seen, { fill: 'amber' });
      s.arrow([[x + w * scale + 8, bottom - 22], [second - 8, bottom - 22]]);
      s.text(x, bottom + 17, `sent: ${w} × ${h}`, { anchor: 'start', size: 13 });
      s.text(x, bottom + 36, `${formula} tokens`, { anchor: 'start', size: 13, tone: 'soft' });
      s.text(x, bottom + 53, 'by the formula', { anchor: 'start', size: 13, tone: 'soft' });
      s.text(second, bottom + 17, seen < 1 ? 'seen: smaller' : 'seen: as it is', { anchor: 'start', size: 13 });
      s.text(second, bottom + 36, `${counted.toLocaleString('en-US')} tokens`, { anchor: 'start', size: 13, tone: 'soft' });
      s.text(second, bottom + 53, 'counted', { anchor: 'start', size: 13, tone: 'soft' });
    };
    if (s.narrow) {
      pair(0, 212, 2 + floor, pictures[0]);
      const second = floor + 92 + 816 * scale;
      pair(0, 175, second, pictures[1]);
      return second + 62;
    }
    pair(0, 215, 2 + floor, pictures[0]);
    pair(382, 672 - 1456 * scale, 2 + floor, pictures[1]);
    return floor + 64;
  },
};

export const several: Drawing = {
  alt: 'One user message with seven blocks in order: the text Suit, the picture suit.jpeg, the text Shoe 1, the picture black_shoe.jpeg, the text Shoe 2, the picture brown_shoe.jpeg, and the question. Claude answers with the brown shoes, Shoe 2.',
  draw(s) {
    const blocks: [picture: boolean, label: string, width: number][] = [
      [false, 'Suit:', 44], [true, 'suit.jpeg', 108], [false, 'Shoe 1:', 58], [true, 'black_shoe.jpeg', 116], [false, 'Shoe 2:', 58], [true, 'brown_shoe.jpeg', 116], [false, 'Black or\nbrown?', 76],
    ];
    if (s.narrow) {
      const w = 196, h = 30, step = 36;
      blocks.forEach(([picture, label], i) => s.box(0, 2 + i * step, w, h, { fill: picture ? 'amber' : 'violet', label: label.replace('\n', ' '), size: 13 }));
      const bottom = 2 + 6 * step + h;
      s.brace(2, bottom, w + 12, 'one message,\nin this order');
      s.arrow([[w / 2, bottom + 7], [w / 2, bottom + 33]]);
      s.box(0, bottom + 40, w, 48, { fill: 'green', label: '“the brown leather\ndress shoes (Shoe 2)”', size: 13 });
      return bottom + 90;
    }
    const gap = (s.W - blocks.reduce((sum, block) => sum + block[2], 0)) / 6, top = 30, h = 56;
    let x = 0;
    for (const [picture, label, width] of blocks) {
      s.box(x, top, width, h, { fill: picture ? 'amber' : 'violet', label, size: 13 });
      x += width + gap;
    }
    s.bracket(0, s.W, 21, 'one message, in this order');
    s.arrow([[s.W / 2, top + h + 7], [s.W / 2, top + h + 33]]);
    s.box(s.W / 2 - 145, top + h + 40, 290, 34, { fill: 'green', label: '“the brown leather dress shoes (Shoe 2)”', size: 13 });
    return top + h + 76;
  },
};
