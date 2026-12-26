import type { Area, Drawing, Fill, Point, Sheet } from './kit.ts';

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
      const stored = [[0, a], [mid, b], [mid, b], [mid + b + 8, c]];
      let y = 158;
      s.text(0, 134, 'What runs: 106 layers', { anchor: 'start', weight: 600 });
      rows.forEach(([label, sub, fill], i) => {
        const tall = sub ? 44 : 32, start = i * 2;
        s.lit(s.box(x, y, w, tall, { fill, label, sub: sub || undefined }), start, start + 1.1);
        s.lit({ x: stored[i][0], y: top, w: stored[i][1], h }, start, start + 1.1);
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

type GatePaths = Record<'enter' | 'toGate' | 'share' | 'toLayers' | 'change' | 'tenth' | 'copy' | 'leave', Point[]>;

/**
 * What happens in `gate`, along the arrows of the sheet. The gate reads the token before the layers run, and its share
 * waits at the ×. The layers' change comes out of the × at a tenth of its size and is added to a copy that waited at the fork.
 */
function playGate(s: Sheet, gate: Area, layers: Area, paths: GatePaths) {
  const [fork, times, plus] = [paths.enter, paths.share, paths.tenth].map(path => path.at(-1)!);
  // What moves has a dark edge, like the yellow square. A part that waits takes over just before the moving one is gone.
  const edge = (x: number, y: number, w: number, h: number) => s.raw(`<path d="M${x - w / 2 - 1} ${y - h / 2 - 1}h${w + 2}v${h + 2}h${-w - 2}z" class="l-ink"/>`);
  const share = (x: number, y: number) => { gauge(s, x - 6, y - 10, 12, 20, 0.1); edge(x, y, 12, 20); };
  const change = (x: number, y: number, size: number) => {
    const [cols, rows] = s.pick([1, 6], [6, 1]), w = cols * size, h = rows * size;
    s.cells(x - w / 2, y - h / 2, cols, rows, size, 'amber');
    edge(x, y, w, h);
  };
  const big = 8, small = big * Math.sqrt(0.1);
  s.move(paths.enter, { at: 0, seconds: 0.5 });
  s.only(0.25, 5.9, () => s.raw(`<rect x="${fork[0] - 6}" y="${fork[1] - 6}" width="12" height="12" rx="2" class="f-mark"/>`));
  s.move(paths.toGate, { at: 0.5, seconds: 0.6 });
  s.lit(gate, 1.1, 1.9);
  s.move(paths.share, { at: 1.9, seconds: 0.8, draw: () => share(0, 0) });
  s.only(2.45, 5.2, () => share(...times));
  s.move(paths.toLayers, { at: 2.9, seconds: 0.5 });
  s.lit(layers, 3.4, 4.3);
  s.move(paths.change, { at: 4.6, seconds: 0.6, draw: () => change(0, 0, big) });
  s.move(paths.tenth, { at: 5.2, seconds: 0.6, draw: () => change(0, 0, small) });
  s.only(5.55, 7, () => change(...plus, small));
  s.move(paths.copy, { at: 5.8, seconds: 1.2 });
  s.move(paths.leave, { at: 7, seconds: 0.5 });
}

export const gate: Drawing = {
  alt: 'The token’s numbers go three ways. The gate reads them and sets a share, here 10%. The 28 layers work out a change. The change is multiplied by the share and added to an untouched copy of the token’s numbers.',
  draw(s) {
    const shades = (_: number, row: number) => (['violet', 'violet', 'white', 'violet', 'white', 'violet'] as const)[row];
    const across = (col: number) => shades(0, col);
    if (s.narrow) {
      const [left, mid, right] = [34, 150, 262];
      const paths: GatePaths = {
        enter: [[mid, 27], [mid, 54]], toGate: [[mid, 54], [right, 54], [right, 74]], share: [[right, 131], [right, 206], [mid + 21, 206]], toLayers: [[mid, 54], [mid, 74]],
        change: [[mid, 161], [mid, 190]], tenth: [[mid, 220], [mid, 236]], copy: [[mid, 54], [left - 22, 54], [left - 22, 252], [mid - 15, 252]], leave: [[mid, 266], [mid, 284]],
      };
      s.text(mid, 8, 'the token, coming in', { size: 13 });
      s.cells(mid - 42, 20, 6, 1, 14, across);
      s.line([[mid, 38], [mid, 54]]);
      s.arrow(paths.toLayers);
      s.arrow(paths.toGate);
      const layers = s.box(mid - 56, 80, 112, 48, { fill: 'amber', label: '28 layers', sub: 'one pass' });
      const reads = s.box(right - 42, 80, 84, 48, { fill: 'white', label: 'gate', sub: 'sets 10%' });
      s.arrow([[mid, 131], [mid, 148]]);
      s.at(4.3, () => s.cells(mid - 42, 154, 6, 1, 14, 'amber'), { faint: true });
      s.text(mid - 50, 161, 'their\nchange', { size: 13, anchor: 'end' });
      s.arrow([[mid, 172], [mid, 190]]);
      s.sign(mid, 206, '×');
      s.arrow([[right, 131], [right, 206], [mid + 15, 206]]);
      s.at(2.7, () => s.text((mid + right) / 2 + 6, 194, 'keep 10%', { size: 13 }));
      s.arrow(paths.tenth);
      s.sign(mid, 252, '+');
      s.arrow(paths.copy);
      s.text(left + 24, 238, 'as it was', { size: 13 });
      s.arrow(paths.leave);
      s.at(7.5, () => s.cells(mid - 42, 290, 6, 1, 14, across), { faint: true });
      s.text(mid, 318, 'the token, going on', { size: 13 });
      playGate(s, reads, layers, paths);
      return 328;
    }
    const y = 104, low = 184;
    const paths: GatePaths = {
      enter: [[13, y], [74, y]], toGate: [[74, y], [74, 28], [104, 28]], share: [[244, 28], [384, 28], [384, y - 27]], toLayers: [[74, y], [104, y]],
      change: [[293, y], [364, y]], tenth: [[399, y], [502, y]], copy: [[74, y], [74, low], [518, low], [518, y + 15]], leave: [[533, y], [594, y]],
    };
    s.cells(6, y - 42, 1, 6, 14, shades);
    s.text(0, y + 56, 'the token,\ncoming in', { size: 13, anchor: 'start' });
    s.line([[25, y], [74, y]]);
    s.arrow(paths.toGate);
    s.arrow(paths.toLayers);
    const reads = s.box(110, 6, 130, 44, { fill: 'white', label: 'gate', sub: 'reads the token' });
    const layers = s.box(110, y - 25, 130, 50, { fill: 'amber', label: '28 layers', sub: 'one pass' });
    s.arrow([[244, y], [280, y]]);
    s.at(4.3, () => s.cells(286, y - 42, 1, 6, 14, 'amber'), { faint: true });
    s.text(293, y + 56, 'their change', { size: 13 });
    s.arrow([[305, y], [368, y]]);
    s.sign(384, y, '×');
    s.arrow([[244, 28], [384, 28], [384, y - 15]]);
    s.at(2.7, () => s.text(314, 16, 'keep 10%', { size: 13 }));
    s.arrow(paths.tenth);
    s.at(5.8, () => s.text(450, y - 12, 'a tenth of it', { size: 13 }));
    s.sign(518, y, '+');
    s.arrow(paths.copy);
    s.text(410, low - 12, 'the token as it was', { size: 13 });
    s.arrow(paths.leave);
    s.at(7.5, () => s.cells(600, y - 42, 1, 6, 14, shades), { faint: true });
    s.text(607, y + 56, 'the token,\ngoing on', { size: 13 });
    playGate(s, reads, layers, paths);
    return low + 6;
  },
};

export const notes: Drawing = {
  alt: 'On its second pass a token can look back at the first pass’s notes on every earlier token, but at the second pass’s own notes only for the last 128 tokens.',
  draw(s) {
    const cols = s.pick(36, 24), near = s.pick(11, 8), size = s.pick(14, 12), x = 0, w = cols * size;
    s.text(x, 8, s.pick('Notes the first pass took, one per token', 'Notes the first pass took'), { anchor: 'start', size: 13.5, weight: 600 });
    // Tokens come in from left to right, the first two slowly. Each leaves a note in the first strip and then one in the
    // second, which lets go of its oldest. At the end this token looks back at both strips.
    const y = 116, first = { x, y: 24, w, h: 26 }, own = { x: x + w - near * size, y: y + 16, w: near * size, h: 26 }, row1 = first.y + 13, row2 = own.y + 13;
    // Those at -9 are there before the start.
    const comes = (i: number) => (i < near ? -9 : i < near + 2 ? 0.4 + (i - near) : 2.4 + ((i - near - 2) * 1.8) / (cols - near - 2)), again = (i: number) => (comes(i) + comes(i + 1)) / 2;
    for (let i = 0; i < cols; i++) {
      const note = (row: number, fill: Fill) => () => { s.cells(x + i * size, row, 1, 1, [size, 26], fill); };
      s.at(comes(i), note(first.y, 'amber'), { faint: true });
      s.at(again(i), note(own.y, 'white'), { faint: true });
      if (i < cols - near) s.only(again(i), again(i + near), note(own.y, 'violet')); else s.at(again(i), note(own.y, 'violet'));
      if (i < near || i > near + 1) continue;
      s.lit({ x: x + i * size, y: first.y, w: size, h: 26 }, comes(i), again(i));
      s.lit({ x: x + i * size, y: own.y, w: size, h: 26 }, again(i), comes(i + 1));
    }
    const look = (up: Point[], down: Point[]) => {
      s.move(up, { at: 4.8, seconds: 0.7 });
      s.lit(first, 5.5, 6.5);
      s.move(down, { at: 6.5, seconds: 0.6 });
      s.lit(own, 7.1, 8.1);
    };
    s.at(5.5, () => s.bracket(x, x + w, 60, 'every token so far', { below: true }));
    s.text(x, y, s.pick('Notes the second pass took', 'Notes the second pass took'), { anchor: 'start', size: 13.5, weight: 600 });
    s.at(7.1, () => s.bracket(own.x, x + w, y + 52, 'the last 128', { below: true }));
    s.at(again(near), () => s.text(x, y + 65, s.pick('further back: not kept', 'not kept'), { size: 13, tone: 'soft', anchor: 'start' }));
    if (s.narrow) {
      const top = y + 108, up: Point[] = [[w + 10, top + 24], [w + 10, row1], [w + 4, row1]], down: Point[] = [up[0], [w + 10, row2], [w + 4, row2]];
      s.at(4.5, () => {
        s.box(w - 176, top, 176, 48, { fill: 'deep', label: 'this token', sub: 'on its second pass' });
        s.arrow(up);
        s.line([[w + 3, top + 24], [w + 10, top + 24]]);
        s.arrow(down.slice(1));
      }, { faint: true });
      look(up, down);
      return top + 52;
    }
    const box = { x: 560, y: 66, w: 112, h: 52 }, out = box.x + box.w / 2;
    const up: Point[] = [[out, box.y - 4], [out, row1], [w + 6, row1]], down: Point[] = [[out, box.y + box.h + 4], [out, row2], [w + 6, row2]];
    s.at(4.5, () => {
      s.box(box.x, box.y, box.w, box.h, { fill: 'deep', label: 'this token', sub: 'second pass' });
      s.arrow(up);
      s.arrow(down);
      s.text(596, 20, 'looks back', { size: 13 });
    }, { faint: true });
    look(up, down);
    return y + 80;
  },
};

// An index at the back of a book: one entry sends you on twice, the other isn't there. One look per pass.
export const index: Drawing = {
  alt: 'Two look-ups in the index of a book, one look per pass. Cars leads to Vehicles, then to Transport, then to page 7. Zeppelins is not listed on the first look, and not on the second or the third.',
  draw(s) {
    const steps = ['see Vehicles', 'see Transport', 'page 7'], nothing = 'not listed';
    const begin = (pass: number) => 0.4 + pass * 2.1;
    if (s.narrow) {
      const w = 124, h = 36, left = 58, right = s.W - w, top = 34, step = 66;
      s.text(left + w / 2, 8, 'to be worked out', { size: 13 });
      s.text(right + w / 2, 8, 'to be known', { size: 13 });
      const one = [s.box(left, top, w, h, { label: 'Cars' })], two = [s.box(right, top, w, h, { label: 'Zeppelins' })];
      steps.forEach((step_, i) => {
        const y = top + (i + 1) * step, at = begin(i);
        s.text(0, y + h / 2, `pass ${i + 1}`, { size: 13, anchor: 'start' });
        for (const [x, label, fill] of [[left, step_, i === 2 ? 'green' : 'white'], [right, nothing, 'coral']] as const) {
          s.arrow([[x + w / 2, y - step + h + 4], [x + w / 2, y - 6]]);
          s.move([[x + w / 2, y - step + h], [x + w / 2, y]], { at, seconds: 0.7 });
          s.at(at + 0.7, () => { s.lit(s.box(x, y, w, h, { fill, label, size: 13.5 }), at + 0.7, at + 1.7); }, { faint: true });
        }
      });
      void one; void two;
      return top + 3 * step + h + 2;
    }
    const w = 118, h = 40, gap = (s.W - 4 * w) / 3, x = (i: number) => i * (w + gap), rows = [66, 166];
    steps.forEach((_, i) => s.box(x(i + 1) - gap + 8, 0, gap + w - 8, 28, { fill: 'amber', label: `pass ${i + 1}`, size: 13 }));
    s.text(0, rows[0] - 14, 'To be worked out', { anchor: 'start', size: 13.5, weight: 600 });
    s.text(0, rows[1] - 14, 'To be known', { anchor: 'start', size: 13.5, weight: 600 });
    s.box(0, rows[0], w, h, { label: 'Cars' });
    s.box(0, rows[1], w, h, { label: 'Zeppelins' });
    steps.forEach((step, i) => {
      const at = begin(i);
      for (const [y, label, fill] of [[rows[0], step, i === 2 ? 'green' : 'white'], [rows[1], nothing, 'coral']] as const) {
        s.arrow([[x(i) + w + 5, y + h / 2], [x(i + 1) - 6, y + h / 2]]);
        s.move([[x(i) + w, y + h / 2], [x(i + 1), y + h / 2]], { at, seconds: 0.7 });
        s.at(at + 0.7, () => { s.lit(s.box(x(i + 1), y, w, h, { fill, label }), at + 0.7, at + 1.7); }, { faint: true });
      }
    });
    return rows[1] + h + 2;
  },
};

// A question like the ones in the test: five trails of eight letters, one line for each letter, shuffled.
const TRAILS: [string, number][] = [['SHhqBnTe', 7], ['pAdZgXrC', 2], ['MbJwEcVa', 9], ['tKGsPuYf', 4], ['RxDjNmFk', 0]];
const LINES = TRAILS.flatMap(([names, digit]) => [...names].map((name, i) => `${name} = ${i ? names[i - 1] : digit}`)).map((line, i) => [(i * 17 + 5) % 40, line] as const).sort((a, b) => a[0] - b[0]).map(([, line]) => line);

export const trail: Drawing = {
  alt: 'Forty shuffled lines such as h = H. To find out what h is, the model has to follow three of them: h = H, H = S and S = 7.',
  draw(s) {
    const cols = 5, wide = s.pick(66, 62), step = 21, along = ['h = H', 'H = S', 'S = 7'];
    // A letter of the trail is outlined, then the line that starts with it, then what that line leads to.
    const found = (hop: number) => 0.9 + hop * 1.9, next = (hop: number) => found(hop) + 0.8;
    s.text(0, 8, 'The question: 40 lines, then “What is h?”', { anchor: 'start', size: 13.5, weight: 600 });
    LINES.forEach((line, i) => {
      const x = (i % cols) * wide, y = 38 + Math.floor(i / cols) * step, hop = along.indexOf(line);
      const say = (tone: 'soft' | 'ink') => () => { s.text(x + 27, y, line, { size: 13, mono: true, tone }); };
      if (hop < 0) return say('soft')();
      s.only(-9, found(hop), say('soft'));
      s.at(found(hop), () => { s.lit(s.box(x, y - 10, 54, 20, { fill: 'amber' }), found(hop), next(hop)); say('ink')(); });
    });
    const x = s.pick(394, 0), y = s.pick(38, 232);
    s.text(x, s.pick(8, y - 14), 'The trail to follow', { anchor: 'start', size: 13.5, weight: 600 });
    if (s.narrow) {
      const w = 48, gap = (s.W - 4 * w) / 3;
      ['h', 'H', 'S', '7'].forEach((name, i) => {
        const from = i ? next(i - 1) : -9, box = () => s.box(i * (w + gap), y + 8, w, 34, { fill: i === 3 ? 'green' : 'white', label: name, size: 15 });
        s.at(from, () => s.lit(box(), from, found(i)));
        if (i < 3) s.at(next(i), () => {
          s.arrow([[i * (w + gap) + w + 5, y + 25], [(i + 1) * (w + gap) - 6, y + 25]]);
          s.text(i * (w + gap) + w + gap / 2, y + 56, `link ${i + 1}`, { size: 12.5, tone: 'soft' });
        });
      });
      return y + 64;
    }
    ['h', 'H', 'S', '7'].forEach((name, i) => {
      const top = y - 10 + i * 48, from = i ? next(i - 1) : -9;
      s.at(from, () => s.lit(s.box(x, top, 60, 28, { fill: i === 3 ? 'green' : 'white', label: name, size: 15 }), from, found(i)));
      if (i < 3) s.at(next(i), () => {
        s.arrow([[x + 30, top + 31], [x + 30, top + 44]]);
        s.text(x + 44, top + 38, `link ${i + 1}: ${along[i]}`, { size: 13, anchor: 'start' });
      });
    });
    s.at(next(2), () => s.text(x + 74, y - 10 + 3 * 48 + 14, 'the answer', { size: 13, anchor: 'start' }));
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
    // In its head: one trip, and the digit is there. Written down: each step is written, and goes into the trips for the next.
    const begin = [2, 4.2, 6.1], done = 8;
    const work = (i: number, box: Area, into: Point[], out: Point[], write: () => void) => {
      s.move(into, { at: begin[i], seconds: 0.5 });
      s.lit(box, begin[i] + 0.5, begin[i] + 1.3);
      s.move(out, { at: begin[i] + 1.3, seconds: 0.35 });
      s.at(begin[i] + 1.65, write, { faint: true });
    };
    if (s.narrow) {
      s.text(0, 8, 'In its head', { anchor: 'start', weight: 600 });
      s.box(0, 24, 78, 40, { label: 'question', fill: 'white', size: 13 });
      s.arrow([[81, 44], [94, 44]]);
      s.lit(s.box(100, 24, 130, 40, { fill: 'amber', label: 'one trip', sub: 'all eight steps', size: 13 }), 0.5, 1.1);
      s.arrow([[233, 44], [246, 44]]);
      s.at(1.6, () => s.box(252, 24, 60, 40, { label: 'digit', fill: 'white', size: 13 }), { faint: true });
      s.move([[78, 44], [100, 44]], { at: 0, seconds: 0.5 });
      s.move([[230, 44], [252, 44]], { at: 1.1, seconds: 0.5 });
      s.rule(86);
      s.text(0, 108, 'Written down', { anchor: 'start', weight: 600 });
      s.box(0, 124, 312, 30, { label: 'question', fill: 'white', size: 13 });
      steps.forEach((step, i) => {
        const y = 178 + i * 56;
        s.arrow([[63, y - 20], [63, y - 5]]);
        const trips = s.box(0, y, 126, 30, { fill: 'amber', label: 'a few trips', size: 13 });
        s.arrow([[129, y + 15], [166, y + 15]]);
        work(i, trips, i ? [[242, y - 26], [242, y - 13], [63, y - 13], [63, y]] : [[63, y - 24], [63, y]], [[126, y + 15], [172, y + 15]], () => s.box(172, y, 140, 30, { fill: 'green', label: step, size: 13 }));
        if (i < 2) s.arrow([[242, y + 33], [242, y + 43], [63, y + 43]], { head: 'none' });
      });
      s.at(done, () => s.text(156, 178 + 3 * 56 - 8, '… five more steps, then the digit', { size: 13, tone: 'soft' }));
      return 178 + 3 * 56 + 2;
    }
    s.text(0, 8, 'In its head', { anchor: 'start', weight: 600 });
    s.box(0, 26, 84, 42, { label: 'question', fill: 'white' });
    s.arrow([[88, 47], [112, 47]]);
    s.lit(s.box(118, 26, 420, 42, { fill: 'amber', label: 'one trip through the layers', sub: 'all eight steps have to happen in here' }), 0.5, 1.1);
    s.arrow([[542, 47], [582, 47]]);
    s.at(1.6, () => s.box(588, 26, 84, 42, { label: 'digit', fill: 'white' }), { faint: true });
    s.move([[84, 47], [118, 47]], { at: 0, seconds: 0.5 });
    s.move([[538, 47], [588, 47]], { at: 1.1, seconds: 0.5 });
    s.rule(96);
    s.text(0, 122, 'Written down', { anchor: 'start', weight: 600 });
    s.box(0, 160, 84, 42, { label: 'question', fill: 'white' });
    steps.forEach((step, i) => {
      const x = from + i * (w + gap);
      s.arrow(i ? [[x - gap + 4, 181], [x - 6, 181]] : [[88, 181], [x - 6, 181]]);
      const trips = s.box(x, 160, w, 42, { fill: 'amber', label: 'a few trips' });
      s.arrow([[x + w / 2, 206], [x + w / 2, 224]]);
      work(i, trips, i ? [[x - gap, 245], [x - gap / 2, 245], [x - gap / 2, 188], [x, 188]] : [[84, 181], [x, 181]], [[x + w / 2, 202], [x + w / 2, 230]], () => s.box(x, 230, w, 30, { fill: 'green', label: step, size: 13.5 }));
      if (i < 2) s.arrow([[x + w + 4, 245], [x + w + gap / 2, 245], [x + w + gap / 2, 188], [x + w + gap - 6, 188]], { tone: 'green' });
    });
    const x = from + 3 * (w + gap);
    s.arrow([[x - gap + 4, 181], [x - 6, 181]]);
    s.move([[x - gap, 181], [588, 181]], { at: done, seconds: 0.5 });
    s.at(done + 0.5, () => s.box(588, 160, 84, 42, { fill: 'white', label: 'digit' }), { faint: true });
    s.text(630, 222, 'after all\neight steps', { size: 13, tone: 'soft' });
    return 264;
  },
};
