import type { Drawing, Sheet } from './kit.ts';

// The drawings of "What does the loop in GLM-5.4 actually do?".

/** A gate as a small tank, filled as far as it opens. */
function gauge(s: Sheet, x: number, y: number, w: number, h: number, open: number) {
  s.box(x, y, w, h, { radius: 1 });
  s.box(x, y + h * (1 - open), w, h * open, { fill: 'violet', radius: 0 });
}

export const trip: Drawing = {
  alt: 'GLM-5.4 stores 78 layers. A token goes through layers 0 to 25 once, through layers 26 to 53 twice with a gate after each pass (open 10% and 53% on average), and then through layers 54 to 77 once: 106 layer runs.',
  draw(s) {
    const u = s.pick(4.9, 3.6), h = 32, a = 26 * u, b = 28 * u, c = 24 * u;
    s.text(0, 8, 'What is stored: 78 layers', { anchor: 'start', weight: 600 });
    const top = 62, mid = a + 8;
    s.cells(0, top, 26, 1, [u, h], 'violet');
    const loop = s.cells(mid, top, 28, 1, [u, h], 'amber');
    s.cells(mid + b + 8, top, 24, 1, [u, h], 'violet');
    s.arrow([[mid + b - 14, top - 4], [mid + b - 14, top - 20], [mid + 14, top - 20], [mid + 14, top - 5]], { tone: 'ink' });
    s.text(mid + b / 2, top - 30, 'run these 28 twice', { size: 12.5 });
    if (s.narrow) {
      const w = 216, x = 48, rows: [string, string, 'violet' | 'amber'][] = [['layers 0–25', '', 'violet'], ['layers 26–53', 'first pass', 'amber'], ['the same layers', 'second pass', 'amber'], ['layers 54–77', '', 'violet']];
      let y = 158;
      s.text(0, 134, 'What runs: 106 layers', { anchor: 'start', weight: 600 });
      rows.forEach(([label, sub, fill], i) => {
        const tall = sub ? 44 : 32, start = i * 2;
        s.lit(s.box(x, y, w, tall, { fill, label, sub: sub || undefined }), start, start + 1.1);
        y += tall;
        if (i === 3) return;
        s.move([[x + w / 2, y + 2], [x + w / 2, y + (i ? 66 : 23)]], { at: start + 1.05, seconds: 0.9 });
        if (i === 0) { s.arrow([[x + w / 2, y + 4], [x + w / 2, y + 20]]); y += 25; return; }
        gauge(s, x + w / 2 - 8, y + 12, 16, 36, i === 1 ? 0.1 : 0.53);
        s.text(x + w / 2 + 18, y + 30, `gate, open ${i === 1 ? '10%' : '53%'}`, { anchor: 'start', size: 13 });
        s.line([[x + w / 2, y + 3], [x + w / 2, y + 9]]);
        s.arrow([[x + w / 2, y + 51], [x + w / 2, y + 63]]);
        y += 68;
      });
      return y + 2;
    }
    const low = 168, g = (s.W - a - 2 * b - c - 10) / 2, p1 = a + 10, g1 = p1 + b, p2 = g1 + g, g2 = p2 + b, end = g2 + g;
    s.text(0, 146, 'What runs: 106 layers', { anchor: 'start', weight: 600 });
    s.cells(0, low, 26, 1, [u, h], 'violet');
    s.cells(p1, low, 28, 1, [u, h], 'amber');
    s.cells(p2, low, 28, 1, [u, h], 'amber');
    s.cells(end, low, 24, 1, [u, h], 'violet');
    s.line([[loop.bottom[0] - 20, top + h + 4], [p1 + b / 2 + 20, low - 5]], { dash: true });
    s.line([[loop.bottom[0] + 20, top + h + 4], [p2 + b / 2, low - 5]], { dash: true });
    s.text((loop.bottom[0] + p2 + b / 2) / 2 + 62, 116, 'the same weights both times', { size: 12.5, tone: 'soft', anchor: 'start' });
    // The token runs along the layers. On the second pass it goes back to the start of the same 28.
    const along = low + h / 2, stored = top + h / 2;
    const passes: [from: number, to: number, store: number, at: number][] = [[0, a, 0, 0], [p1, p1 + b, mid, 2], [p2, p2 + b, mid, 4], [end, end + c, mid + b + 8, 6]];
    for (const [from, to, store, at] of passes) {
      s.move([[from + 6, along], [to - 6, along]], { at, seconds: 1.2 });
      s.lit({ x: store, y: top, w: to - from, h }, at, at + 1.2);
      s.move([[store + 6, stored], [store + to - from - 6, stored]], { at, seconds: 1.2 });
    }
    for (const [from, to, at] of [[a, p1, 1.2], [g1, p2, 3.2], [g2, end, 5.2]]) s.move([[from - 6, along], [to + 6, along]], { at, seconds: 0.8 });
    for (const [x, open] of [[g1, 0.1], [g2, 0.53]]) {
      gauge(s, x + g / 2 - 8, low - 6, 16, h + 12, open);
      s.line([[x + 4, low + h / 2], [x + g / 2 - 13, low + h / 2]]);
      s.arrow([[x + g / 2 + 13, low + h / 2], [x + g - 4, low + h / 2]]);
      s.text(x + g / 2, low + h + 22, `gate, ${open * 100}%`, { size: 12.5 });
    }
    const y = low + h + 16, soft = { size: 12.5, tone: 'soft' as const };
    s.text(a / 2, y, 'layers 0–25', soft);
    s.text(p1 + b / 2, y, '26–53, pass 1', soft);
    s.text(p2 + b / 2, y, '26–53, pass 2', soft);
    s.text(end + c / 2, y, 'layers 54–77', soft);
    return low + h + 32;
  },
};

export const gate: Drawing = {
  alt: 'The token’s numbers go three ways. The gate reads them and sets a share, here 10%. The 28 layers work out a change. The change is multiplied by the share and added to an untouched copy of the token’s numbers.',
  draw(s) {
    const shades = (_: number, row: number) => (['violet', 'violet', 'white', 'violet', 'white', 'violet'] as const)[row];
    const across = (col: number) => shades(0, col);
    if (s.narrow) {
      const [left, mid, right] = [34, 150, 262];
      s.text(mid, 8, 'the token, coming in', { size: 13 });
      s.cells(mid - 42, 20, 6, 1, 14, across);
      s.line([[mid, 38], [mid, 54]]);
      s.arrow([[mid, 54], [mid, 74]]);
      s.arrow([[mid, 54], [right, 54], [right, 74]]);
      s.box(mid - 56, 80, 112, 48, { fill: 'amber', label: '28 layers', sub: 'one pass' });
      s.box(right - 42, 80, 84, 48, { fill: 'white', label: 'gate', sub: 'sets 10%' });
      s.arrow([[mid, 131], [mid, 148]]);
      s.cells(mid - 42, 154, 6, 1, 14, 'amber');
      s.text(mid - 50, 161, 'their\nchange', { size: 13, anchor: 'end' });
      s.arrow([[mid, 172], [mid, 190]]);
      s.sign(mid, 206, '×');
      s.arrow([[right, 131], [right, 206], [mid + 15, 206]]);
      s.text((mid + right) / 2 + 6, 194, 'keep 10%', { size: 13 });
      s.arrow([[mid, 220], [mid, 236]]);
      s.sign(mid, 252, '+');
      s.arrow([[mid, 54], [left - 22, 54], [left - 22, 252], [mid - 15, 252]]);
      s.text(left + 24, 238, 'as it was', { size: 13 });
      s.arrow([[mid, 266], [mid, 284]]);
      s.cells(mid - 42, 290, 6, 1, 14, across);
      s.text(mid, 318, 'the token, going on', { size: 13 });
      return 328;
    }
    const y = 104, low = 184;
    s.cells(6, y - 42, 1, 6, 14, shades);
    s.text(0, y + 56, 'the token,\ncoming in', { size: 13, anchor: 'start' });
    s.line([[25, y], [74, y]]);
    s.arrow([[74, y], [74, 28], [104, 28]]);
    s.arrow([[74, y], [104, y]]);
    s.box(110, 6, 130, 44, { fill: 'white', label: 'gate', sub: 'reads the token' });
    s.box(110, y - 25, 130, 50, { fill: 'amber', label: '28 layers', sub: 'one pass' });
    s.arrow([[244, y], [280, y]]);
    s.cells(286, y - 42, 1, 6, 14, 'amber');
    s.text(293, y + 56, 'their change', { size: 13 });
    s.arrow([[305, y], [368, y]]);
    s.sign(384, y, '×');
    s.arrow([[244, 28], [384, 28], [384, y - 15]]);
    s.text(314, 16, 'keep 10%', { size: 13 });
    s.arrow([[399, y], [502, y]]);
    s.text(450, y - 12, 'a tenth of it', { size: 13 });
    s.sign(518, y, '+');
    s.arrow([[74, y], [74, low], [518, low], [518, y + 15]]);
    s.text(410, low - 12, 'the token as it was', { size: 13 });
    s.arrow([[533, y], [594, y]]);
    s.cells(600, y - 42, 1, 6, 14, shades);
    s.text(607, y + 56, 'the token,\ngoing on', { size: 13 });
    return low + 6;
  },
};

export const notes: Drawing = {
  alt: 'On its second pass a token can look back at the first pass’s notes on every earlier token, but at the second pass’s own notes only for the last 128 tokens.',
  draw(s) {
    const cols = s.pick(36, 24), near = s.pick(11, 8), size = s.pick(14, 12), x = 0, w = cols * size;
    s.text(x, 8, s.pick('Notes the first pass took, one per token', 'Notes the first pass took'), { anchor: 'start', size: 13.5, weight: 600 });
    const first = s.cells(x, 24, cols, 1, [size, 26], 'amber');
    s.bracket(x, x + w, 60, 'every token so far', { below: true });
    const y = 116;
    s.text(x, y, s.pick('Notes the second pass took', 'Notes the second pass took'), { anchor: 'start', size: 13.5, weight: 600 });
    const own = s.cells(x, y + 16, cols, 1, [size, 26], col => (col >= cols - near ? 'violet' : 'white'));
    s.bracket(x + w - near * size, x + w, y + 52, 'the last 128', { below: true });
    s.text(x, y + 65, s.pick('further back: not kept', 'not kept'), { size: 13, tone: 'soft', anchor: 'start' });
    if (s.narrow) {
      const top = y + 108;
      s.box(w - 176, top, 176, 48, { fill: 'deep', label: 'this token', sub: 'on its second pass' });
      s.arrow([[w + 10, top + 24 - 0], [w + 10, 37], [w + 4, 37]], { head: 'end' });
      s.line([[w + 3, top + 24], [w + 10, top + 24]]);
      s.arrow([[w + 10, y + 29], [w + 4, y + 29]]);
      return top + 52;
    }
    const box = s.box(560, 66, 112, 52, { fill: 'deep', label: 'this token', sub: 'second pass' });
    s.arrow([[box.top[0], box.y - 4], [box.top[0], first.right[1]], [first.right[0] + 6, first.right[1]]]);
    s.arrow([[box.bottom[0], box.y + box.h + 4], [box.bottom[0], own.right[1]], [own.right[0] + 6, own.right[1]]]);
    s.text(596, 20, 'looks back', { size: 13 });
    return y + 80;
  },
};

export const variants: Drawing = {
  alt: 'Five versions of the loop as strips of layers and gates: as released, with only one pass, with one pass and its gate fully open, with the same two gate settings for every token, and with a third pass.',
  draw(s) {
    const u = s.pick(2.6, 1.75), h = 20, step = s.pick(38, 58), from = s.pick(218, 0), gap = s.pick(26, 20);
    const rows: [string, (number | 'same')[]][] = [['As released', [0.1, 0.53]], ['Only one pass', [0.1]], ['One pass, gate fully open', [1]], ['Same gates for every token', ['same', 'same']], ['A third pass added', [0.1, 0.53, 0.2]]];
    rows.forEach(([name, gates], i) => {
      const y = i * step + s.pick(6, 26);
      s.text(0, s.pick(y + h / 2, y - 14), name, { anchor: 'start', weight: i ? 400 : 600 });
      let x = from;
      s.box(x, y, 26 * u, h, { fill: 'violet', radius: 1 }); x += 26 * u + 4;
      for (const open of gates) {
        s.box(x, y, 28 * u, h, { fill: 'amber', radius: 1 }); x += 28 * u;
        if (open === 'same') s.box(x + gap / 2 - 5, y - 3, 10, h + 6, { fill: 'grey', radius: 1 });
        else gauge(s, x + gap / 2 - 5, y - 3, 10, h + 6, open);
        x += gap;
      }
      s.box(x, y, 24 * u, h, { fill: 'violet', radius: 1 });
    });
    const y = rows.length * step + s.pick(12, 14);
    return y + s.key(from, y, [['violet', 'layers run once'], ['amber', 'looped layers, one pass'], ['grey', 'fixed gate']], { gap: 16 }) - 4;
  },
};

// A question like the ones in the test: five trails of eight letters, one line for each letter, shuffled.
const TRAILS: [string, number][] = [['SHhqBnTe', 7], ['pAdZgXrC', 2], ['MbJwEcVa', 9], ['tKGsPuYf', 4], ['RxDjNmFk', 0]];
const LINES = TRAILS.flatMap(([names, digit]) => [...names].map((name, i) => `${name} = ${i ? names[i - 1] : digit}`)).map((line, i) => [(i * 17 + 5) % 40, line] as const).sort((a, b) => a[0] - b[0]).map(([, line]) => line);

export const trail: Drawing = {
  alt: 'Forty shuffled lines such as h = H. To find out what h is, the model has to follow three of them: h = H, H = S and S = 7.',
  draw(s) {
    const cols = 5, wide = s.pick(66, 62), step = 21, along = ['h = H', 'H = S', 'S = 7'];
    s.text(0, 8, 'The question: 40 lines, then “What is h?”', { anchor: 'start', size: 13.5, weight: 600 });
    LINES.forEach((line, i) => {
      const x = (i % cols) * wide, y = 38 + Math.floor(i / cols) * step, hop = along.indexOf(line);
      if (hop >= 0) s.box(x, y - 10, 54, 20, { fill: 'amber' });
      s.text(x + 27, y, line, { size: 13, mono: true, tone: hop < 0 ? 'soft' : 'ink' });
    });
    const x = s.pick(394, 0), y = s.pick(38, 232);
    s.text(x, s.pick(8, y - 14), 'The trail to follow', { anchor: 'start', size: 13.5, weight: 600 });
    if (s.narrow) {
      const w = 48, gap = (s.W - 4 * w) / 3;
      ['h', 'H', 'S', '7'].forEach((name, i) => {
        s.box(i * (w + gap), y + 8, w, 34, { fill: i === 3 ? 'green' : 'white', label: name, size: 15 });
        if (i < 3) s.arrow([[i * (w + gap) + w + 5, y + 25], [(i + 1) * (w + gap) - 6, y + 25]]);
        if (i < 3) s.text(i * (w + gap) + w + gap / 2, y + 56, `link ${i + 1}`, { size: 12.5, tone: 'soft' });
      });
      return y + 64;
    }
    ['h', 'H', 'S', '7'].forEach((name, i) => {
      const top = y - 10 + i * 48;
      s.box(x, top, 60, 28, { fill: i === 3 ? 'green' : 'white', label: name, size: 15 });
      if (i < 3) {
        s.arrow([[x + 30, top + 31], [x + 30, top + 44]]);
        s.text(x + 44, top + 38, `link ${i + 1}: ${along[i]}`, { size: 13, anchor: 'start' });
      }
    });
    s.text(x + 74, y - 10 + 3 * 48 + 14, 'the answer', { size: 13, anchor: 'start' });
    return 38 + 7 * step + 16;
  },
};

const BOTH = [37, 102, 171, 218], FIRST = [12, 85, 140, 249], SECOND = [58, 119, 196, 231];
export const experts: Drawing = {
  alt: 'Two grids of 256 experts. On the first pass 8 of them are picked for a token. On the second pass 4 of the same ones are picked again and 4 are new.',
  draw(s) {
    const size = s.pick(9, 9.5), w = 32 * size, h = 8 * size;
    const grid = (x: number, y: number, title: string, only: number[], fill: 'amber' | 'blue') => {
      s.text(x, y, title, { anchor: 'start', size: 13.5, weight: 600 });
      return s.cells(x, y + 16, 32, 8, size, (col, row) => (BOTH.includes(row * 32 + col) ? 'violet' : only.includes(row * 32 + col) ? fill : 'white'));
    };
    const bold = (x: number, y: number, picks: number[], tone: string) => s.raw(picks.map(i => `<rect x="${x + (i % 32) * size}" y="${y + 16 + Math.floor(i / 32) * size}" width="${size}" height="${size}" fill="var(--${tone})"/>`).join(''));
    const second: [number, number] = s.pick([s.W - w, 8], [0, 8 + h + 54]);
    const one = grid(0, 8, 'First pass: 8 of 256 experts', FIRST, 'amber');
    const two = grid(...second, 'Second pass: 8 again', SECOND, 'blue');
    bold(0, 8, BOTH, 'violet'); bold(0, 8, FIRST, 'amber'); bold(...second, BOTH, 'violet'); bold(...second, SECOND, 'blue');
    if (s.narrow) s.arrow([[s.W / 2, one.y + h + 5], [s.W / 2, one.y + h + 24]]);
    else s.arrow([[w + 12, one.right[1]], [s.W - w - 12, one.right[1]]], { label: 'the token has\nchanged', size: 12.5 });
    const y = two.y + h + 24;
    // The keys use the strong colours, like the picks.
    let x = 0;
    [['violet', 'picked on both passes'], ['amber', 'only on the first'], ['blue', 'only on the second']].forEach(([tone, name], i) => {
      const row = s.narrow ? y + i * 21 : y;
      s.raw(`<rect x="${x}" y="${row - 5.5}" width="11" height="11" rx="2" fill="var(--${tone})"/>`);
      const said = s.text(x + 18, row, name, { size: 13, anchor: 'start' });
      if (!s.narrow) x += said.width + 38;
    });
    return y + (s.narrow ? 52 : 10);
  },
};

export const written: Drawing = {
  alt: 'In its head, the model has one trip through its layers for all eight steps. When it writes, each small step gets trips of its own and later trips can read what is already on the page.',
  draw(s) {
    const steps = ['9 − 4 = 5', '5 + 3 = 8', '8 + 3 → 1'], w = 116, gap = 36, from = 120;
    if (s.narrow) {
      s.text(0, 8, 'In its head', { anchor: 'start', weight: 600 });
      s.box(0, 24, 78, 40, { label: 'question', fill: 'white', size: 13 });
      s.arrow([[81, 44], [94, 44]]);
      s.box(100, 24, 130, 40, { fill: 'amber', label: 'one trip', sub: 'all eight steps', size: 13 });
      s.arrow([[233, 44], [246, 44]]);
      s.box(252, 24, 60, 40, { label: 'digit', fill: 'white', size: 13 });
      s.rule(86);
      s.text(0, 108, 'Written down', { anchor: 'start', weight: 600 });
      s.box(0, 124, 312, 30, { label: 'question', fill: 'white', size: 13 });
      steps.forEach((step, i) => {
        const y = 178 + i * 56;
        s.arrow([[63, y - 20], [63, y - 5]]);
        s.box(0, y, 126, 30, { fill: 'amber', label: 'a few trips', size: 13 });
        s.arrow([[129, y + 15], [166, y + 15]]);
        s.box(172, y, 140, 30, { fill: 'green', label: step, size: 13 });
        if (i < 2) s.arrow([[242, y + 33], [242, y + 43], [63, y + 43]], { head: 'none' });
      });
      s.text(156, 178 + 3 * 56 - 8, '… five more steps, then the digit', { size: 13, tone: 'soft' });
      return 178 + 3 * 56 + 2;
    }
    s.text(0, 8, 'In its head', { anchor: 'start', weight: 600 });
    s.box(0, 26, 84, 42, { label: 'question', fill: 'white' });
    s.arrow([[88, 47], [112, 47]]);
    s.box(118, 26, 420, 42, { fill: 'amber', label: 'one trip through the layers', sub: 'all eight steps have to happen in here' });
    s.arrow([[542, 47], [582, 47]]);
    s.box(588, 26, 84, 42, { label: 'digit', fill: 'white' });
    s.rule(96);
    s.text(0, 122, 'Written down', { anchor: 'start', weight: 600 });
    s.box(0, 160, 84, 42, { label: 'question', fill: 'white' });
    steps.forEach((step, i) => {
      const x = from + i * (w + gap);
      s.arrow(i ? [[x - gap + 4, 181 + 0], [x - 6, 181]] : [[88, 181], [x - 6, 181]]);
      s.box(x, 160, w, 42, { fill: 'amber', label: 'a few trips' });
      s.arrow([[x + w / 2, 206], [x + w / 2, 224]]);
      s.box(x, 230, w, 30, { fill: 'green', label: step, size: 13.5 });
      if (i < 2) s.arrow([[x + w + 4, 245], [x + w + gap / 2, 245], [x + w + gap / 2, 188], [x + w + gap - 6, 188]], { tone: 'green' });
    });
    const x = from + 3 * (w + gap);
    s.arrow([[x - gap + 4, 181], [x - 6, 181]]);
    s.box(588, 160, 84, 42, { fill: 'white', label: 'digit' });
    s.text(630, 222, 'after all\neight steps', { size: 13, tone: 'soft' });
    return 264;
  },
};
