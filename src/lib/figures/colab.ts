import type { Drawing, Fill, Sheet } from './kit.ts';

// The drawings of "Can one Colab GPU run a 743B model, and fine-tune it?".
// Violet is on the graphics card, grey waits in RAM, amber is what gets used from RAM, and blue is the LoRA.

const LAYERS = 78, EXPERTS = 256, TITLE = { anchor: 'start', size: 13.5, weight: 600 } as const, NOTE = { size: 12.5, tone: 'soft' } as const;

/** Which 8 of the 256 experts a token uses in one layer. Made up, but always the same. */
function picks(layer: number) {
  const out: number[] = [];
  for (let seed = layer * 7919 + 1; out.length < 8;) {
    seed = (seed * 48271) % 2147483647;
    const pick = seed % EXPERTS;
    if (out.every(other => Math.abs(other - pick) > 6)) out.push(pick);
  }
  return out;
}

export const split: Drawing = {
  alt: 'The 78 layers of GLM-5.4 as columns, all cut at the same height. A thin strip along the top, 14.9 GiB, is on the graphics card. The rest of 75 of the columns, 157.4 GiB that is almost all experts, is in RAM, and one token uses 8 of the 256 experts in each.',
  draw(s) {
    const u = s.W / LAYERS, top = 24, thin = s.pick(15, 13), low = top + thin + 10, tall = (thin * 157.4) / 14.9;
    s.text(0, 8, 'On the graphics card: 14.9 GiB', TITLE);
    if (!s.narrow) s.text(s.W, 8, 'one column for each of the 78 layers', { ...NOTE, anchor: 'end' });
    s.cells(0, top, LAYERS, 1, [u, thin], 'violet');
    s.cells(3 * u, low, LAYERS - 3, 1, [u, tall], 'grey');
    let used = '';
    for (let layer = 3; layer < LAYERS; layer++) for (const pick of picks(layer)) used += `M${(layer * u + 0.5).toFixed(1)} ${(low + 2 + ((tall - 4) * pick) / EXPERTS).toFixed(1)}h${(u - 1).toFixed(1)}`;
    s.raw(`<path d="${used}" class="l-amber"/>`);
    s.text(0, low + tall + 18, 'In ordinary RAM: 157.4 GiB', TITLE);
    const y = low + tall + 44;
    // The key of the picks uses the strong amber of the lines.
    let x = 0;
    [['violet', 'attention, router, shared expert'], ['grey', '256 experts'], ['amber', 'the 8 that one token uses']].forEach(([fill, name], i) => {
      const row = s.narrow ? y + i * 21 : y;
      s.raw(`<rect x="${x}" y="${row - 5.5}" width="11" height="11" ${fill === 'amber' ? 'fill="var(--amber)"' : `class="f-${fill}"`}/>`);
      const said = s.text(x + 18, row, name, { size: 13, anchor: 'start' });
      if (!s.narrow) x += said.width + 46;
    });
    return y + s.pick(8, 50);
  },
};

/** The 256 experts of a layer, with the 8 that are used in amber. */
function experts(s: Sheet, x: number, y: number, size: number) {
  const mine = picks(40);
  const grid = s.cells(x, y, 32, 8, size, 'grey');
  s.raw(mine.map(i => `<rect x="${x + (i % 32) * size}" y="${y + Math.floor(i / 32) * size}" width="${size}" height="${size}" style="fill:var(--amber-fill);stroke:var(--amber)"/>`).join(''));
  return grid;
}

export const token: Drawing = {
  alt: 'One token in one layer. On the graphics card it goes through attention, and then to the router and the shared expert. The router sends the token and its 8 picks down to RAM, where the processor runs those 8 of 256 experts. Their 8 answers go back up and are added to the shared expert’s answer.',
  draw(s) {
    const strip = (_: number, row: number) => (['violet', 'violet', 'white', 'violet', 'white', 'violet'] as const)[row];
    if (s.narrow) {
      s.box(0, 0, s.W, 228, { fill: 'violet', faint: true });
      s.text(12, 17, 'On the graphics card', TITLE);
      const router = { x: 12, w: 132 }, shared = { x: 168, w: 132 }, plus = 234;
      s.box(96, 34, 120, 36, { fill: 'violet', label: 'attention' });
      s.text(12, 52, 'the token', { size: 13, anchor: 'start' });
      s.arrow([[72, 52], [90, 52]]);
      s.line([[156, 74], [156, 86]]);
      s.arrow([[156, 86], [78, 86], [78, 98]]);
      s.arrow([[156, 86], [plus, 86], [plus, 98]]);
      s.box(router.x, 104, router.w, 46, { fill: 'violet', label: 'router', sub: 'picks 8 of 256' });
      s.box(shared.x, 104, shared.w, 46, { fill: 'violet', label: 'shared expert', sub: 'always runs' });
      s.arrow([[plus, 153], [plus, 178]]);
      s.sign(plus, 195, '+');
      s.arrow([[plus - 15, 195], [203, 195]]);
      s.text(197, 195, 'next layer', { size: 13, anchor: 'end' });
      const y = 288;
      s.box(0, y, s.W, 138, { fill: 'grey', faint: true });
      s.text(12, y + 17, 'In ordinary RAM', TITLE);
      experts(s, 12, y + 34, 9);
      s.text(12, y + 122, 'the processor runs the 8 amber ones', { ...NOTE, anchor: 'start' });
      s.arrow([[128, 153], [128, y + 28]]);
      s.text(118, 251, 'the token and\nits 8 picks', { size: 13, anchor: 'end' });
      s.arrow([[plus, y + 30], [plus, 210]]);
      s.text(plus + 10, 251, '8 answers', { size: 13, anchor: 'start' });
      return y + 139;
    }
    const mid = 90, up = 56, down = 124, plus = 524;
    s.box(0, 0, s.W, 168, { fill: 'violet', faint: true });
    s.text(14, 18, 'On the graphics card', TITLE);
    s.cells(20, mid - 27, 1, 6, 9, strip);
    s.text(14, mid + 42, 'the token', { size: 13, anchor: 'start' });
    s.arrow([[35, mid], [66, mid]]);
    s.box(72, mid - 23, 116, 46, { fill: 'violet', label: 'attention' });
    s.line([[192, mid], [220, mid]]);
    s.arrow([[220, mid], [220, up], [250, up]]);
    s.arrow([[220, mid], [220, down], [250, down]]);
    s.box(256, up - 23, 140, 46, { fill: 'violet', label: 'shared expert', sub: 'always runs' });
    s.box(256, down - 23, 140, 46, { fill: 'violet', label: 'router', sub: 'picks 8 of 256' });
    s.arrow([[400, up], [plus, up], [plus, mid - 15]]);
    s.sign(plus, mid, '+');
    s.arrow([[plus + 15, mid], [614, mid]]);
    s.cells(620, mid - 27, 1, 6, 9, strip);
    s.text(658, mid + 42, 'to the next layer', { size: 13, anchor: 'end' });
    const y = 228;
    s.box(0, y, s.W, 116, { fill: 'grey', faint: true });
    s.text(14, y + 18, 'In ordinary RAM', TITLE);
    s.text(14, y + 44, 'the processor runs\nthe 8 amber ones\nwhere they are', { size: 12.5, tone: 'soft', anchor: 'start' });
    const grid = experts(s, 166, y + 18, 10);
    s.arrow([[326, down + 27], [326, y + 12]]);
    s.text(336, 189, 'the token and\nits 8 picks', { size: 13, anchor: 'start' });
    s.arrow([[grid.right[0] + 5, grid.right[1]], [plus, grid.right[1]], [plus, mid + 15]]);
    s.text(plus + 10, 198, 'their 8 answers', { size: 13, anchor: 'start' });
    return y + 117;
  },
};

export const lora: Drawing = {
  alt: 'The token’s 6,144 numbers go two ways. One way is through a frozen matrix of 2,048 by 6,144. The other is through two thin trained ones, 16 by 6,144 and then 2,048 by 16. The two results are added to give 2,048 numbers.',
  draw(s) {
    const c = s.pick(12, 7.5), w = 18 * c, h = 6 * c, x = s.pick(132, 64), high = 26, a = s.pick(8, 6), low = high + h + s.pick(74, 74), b = s.pick(442, 226), plus = s.pick(530, 254), fork = s.pick(90, 42);
    const top = high + h / 2, under = low + h / 2, mid = (top + under) / 2, cell = s.pick(9, 8), long = 4.5 * cell, short = 1.5 * cell, strip = (_: number, row: number) => (row % 3 === 2 ? 'white' : 'violet');
    s.cells(s.pick(30, 13), mid - long, 1, 9, cell, strip);
    s.text(s.pick(34.5, 17), mid + long + 14, s.pick('6,144\nnumbers in', '6,144\nin'), { size: s.pick(13, 12.5) });
    s.line([[s.pick(45, 26), mid], [fork, mid]]);
    s.arrow([[fork, mid], [fork, top], [x - 6, top]]);
    s.arrow([[fork, mid], [fork, under], [x - 6, under]]);
    s.text(x, 8, 'The model’s matrix, frozen', TITLE);
    s.cells(x, high, 18, 6, c, 'violet');
    s.text(x, high + h + 16, s.pick('2,048 × 6,144 = 12.6 million numbers', '2,048 × 6,144 = 12.6 million'), { ...NOTE, anchor: 'start' });
    s.text(x, low - 14, 'The LoRA, trained', TITLE);
    s.cells(x, under - a / 2, 18, 1, [c, a], 'blue');
    s.text(x, under + a / 2 + 16, '16 × 6,144', { ...NOTE, anchor: 'start' });
    s.arrow([[x + w + 6, under], [b - 6, under]], s.narrow ? {} : { label: '16 numbers', size: 12.5 });
    s.cells(b, low, 1, 6, [a, c], 'blue');
    s.text(b + a / 2, low + h + 16, '2,048 × 16', NOTE);
    s.arrow([[x + w + 6, top], [plus, top], [plus, mid - 15]]);
    s.arrow([[b + a + 6, under], [plus, under], [plus, mid + 15]]);
    s.sign(plus, mid, '+');
    const out = s.pick(618, 291);
    s.arrow([[plus + 15, mid], [out - 6, mid]]);
    s.cells(out, mid - short, 1, 3, cell, strip);
    s.text(out + s.pick(4.5, 4), mid + short + 14, s.pick('2,048\nnumbers out', '2,048\nout'), { size: s.pick(13, 12.5) });
    return low + h + 24;
  },
};

export const visit: Drawing = {
  alt: 'Training cuts the model between layers. Layers 0 to 2 and 26 to 53 stay on the graphics card. Layers 3 to 25 and 54 to 77 wait in RAM. One of them, layer 14, is being copied up into the empty space on the card.',
  draw(s) {
    const u = s.W / LAYERS, h = s.pick(72, 56), top = 26, low = top + h + s.pick(72, 74), here = (i: number) => i < 3 || (i >= 26 && i < 54), guest = 14, at = (guest + 0.5) * u;
    s.text(0, 8, s.pick('On the graphics card: 75 GiB in use once loaded', 'On the graphics card: 75 GiB'), TITLE);
    s.cells(0, top, 3, 1, [u, h], 'violet');
    s.cells(26 * u, top, 28, 1, [u, h], 'violet');
    s.cells(guest * u, top, 1, 1, [u, h], 'amber');
    s.text(0, top + h + 14, s.pick('layers 0–2', '0–2'), { ...NOTE, anchor: 'start' });
    s.text(40 * u, top + h + 14, s.pick('layers 26–53, always here', 'layers 26–53'), NOTE);
    s.text(66 * u, top + h / 2 - 8, 'room for\nvisitors', NOTE);
    s.arrow([[at, low - 5], [at, top + h + 6]]);
    s.text(at + 10, top + h + s.pick(42, 38), s.pick('layer 14 is copied in for its turn', 'layer 14 comes in for its turn'), { size: 13, anchor: 'start' });
    s.cells(0, low, LAYERS, 1, [u, h], i => (here(i) ? false : i === guest ? 'amber' : 'grey'));
    s.text(40 * u, low + h / 2 - 8, 'the others wait\nfor their turn', NOTE);
    s.text(3 * u, low + h + 14, 'layers 3–25', { ...NOTE, anchor: 'start' });
    s.text(66 * u, low + h + 14, 'layers 54–77', NOTE);
    s.text(0, low + h + 40, 'In ordinary RAM: 107 GiB', TITLE);
    return low + h + 48;
  },
};

export const gradient: Drawing = {
  alt: 'Three rows. Forward: the second pass over layers 26 to 53 reads the results of the first. Backward, the default way: the gradient goes back from the error to the second pass and on to the first, but the link through the first pass’s results is lost. Backward, with the fix: both links are kept.',
  draw(s) {
    const w = s.pick(150, 104), second = s.pick(280, 130), end = s.pick(560, 260), step = 138, h = 46, one = w / 2, two = second + w / 2, mid = (one + two) / 2;
    const row = (i: number, title: string) => {
      const y = i * step + 58;
      s.text(0, i * step + 8, title, TITLE);
      s.box(0, y, w, h, { fill: 'violet', label: 'first pass', sub: 'layers 26–53' });
      s.box(second, y, w, h, { fill: 'violet', label: 'second pass', sub: 'the same layers' });
      s.box(end, y, s.W - end, h, { label: 'error' });
      if (i) s.rule(i * step - 14);
      return y;
    };
    let y = row(0, s.pick('Forward: the second pass reads the first one’s results', 'Forward: pass 2 reads pass 1’s results'));
    s.arrow([[w + 4, y + h / 2], [second - 6, y + h / 2]]);
    s.arrow([[second + w + 4, y + h / 2], [end - 6, y + h / 2]]);
    s.arrow([[one, y - 4], [one, y - 24], [two, y - 24], [two, y - 6]]);
    y = row(1, 'Backward, Unsloth’s default: one link lost');
    s.arrow([[end - 4, y + h / 2], [second + w + 6, y + h / 2]]);
    s.arrow([[second - 4, y + h / 2], [w + 6, y + h / 2]]);
    s.line([[two, y - 4], [two, y - 24], [mid + 14, y - 24]], { tone: 'coral', dash: true });
    s.arrow([[mid - 14, y - 24], [one, y - 24], [one, y - 6]], { tone: 'coral', dash: true });
    s.mark(mid, y - 24, false);
    y = row(2, 'Backward, PyTorch’s other method: both are kept');
    s.arrow([[end - 4, y + h / 2], [second + w + 6, y + h / 2]]);
    s.arrow([[second - 4, y + h / 2], [w + 6, y + h / 2]]);
    s.arrow([[two, y - 4], [two, y - 24], [one, y - 24], [one, y - 6]], { tone: 'green' });
    s.mark(mid, y - 24, true);
    return y + h + 2;
  },
};

const BROKE = 6, KEPT = 229, FIXED = 40, WRONG = 33;
export const messages: Drawing = {
  alt: '308 squares, one for each test message. 229 were right before and after training, 40 were fixed by it, 6 were broken by it, and 33 were wrong both times.',
  draw(s) {
    const rows = s.pick(7, 11), cols = (BROKE + KEPT + FIXED + WRONG) / rows, size = s.pick(15.2, 11), y = 34, at = (count: number) => (count / rows) * size;
    const kind = (col: number, row: number): Fill => { const i = col * rows + row; return i < BROKE ? 'coral' : i < BROKE + KEPT ? 'grey' : i < BROKE + KEPT + FIXED ? 'green' : 'white'; };
    s.cells(0, y, cols, rows, size, kind);
    s.bracket(0, at(BROKE + KEPT), y - 8, 'right before training: 235');
    s.bracket(at(BROKE), at(BROKE + KEPT + FIXED), y + rows * size + 8, 'right after training: 269', { below: true });
    const low = y + rows * size + 52;
    return low + s.key(0, low, [['coral', 'broken: 6'], ['grey', 'right both times: 229'], ['green', 'fixed: 40'], ['white', 'wrong both times: 33']], { gap: 24 }) - 4;
  },
};
