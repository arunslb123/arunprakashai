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

/** Eight weights and the level each is rounded to, as in the code of the post. */
const WEIGHTS: [weight: number, level: number][] = [[-0.75, 0], [-0.4, 1], [-0.2, 1], [0.05, 2], [0.15, 2], [0.35, 2], [0.55, 2], [0.9, 3]];
export const round: Drawing = {
  alt: 'Eight weights between −0.75 and 0.90 on a line, each joined to the nearest of four levels: −0.9, −0.3, 0.3 and 0.9. Four different weights, 0.05, 0.15, 0.35 and 0.55, all end up at 0.3.',
  draw(s) {
    const at = (value: number) => s.W / 2 + value * s.pick(318, 135), number = (value: number) => value.toFixed(2).replace('-', '−');
    const line = s.pick(48, 62), low = line + s.pick(74, 66), w = s.pick(76, 62);
    s.text(0, 8, 'Eight weights', TITLE);
    s.line([[0, line], [s.W, line]]);
    WEIGHTS.forEach(([weight, level], i) => {
      const x = at(weight), to = at(-0.9 + 0.6 * level);
      s.raw(`<path d="M${x.toFixed(1)} ${line + 7}L${(to + (x - to) * 0.16).toFixed(1)} ${low - 6}" class="l-soft"/>`);
      s.dot(x, line, 5, 'grey');
      s.text(x, line - (s.narrow && i % 2 === 0 ? 32 : 17), number(weight), { size: 12.5 });
    });
    for (let code = 0; code < 4; code++) s.box(at(-0.9 + 0.6 * code) - w / 2, low, w, 44, { fill: 'violet', label: number(-0.9 + 0.6 * code).slice(0, -1), sub: `code ${code}` });
    s.text(0, low + 64, s.pick('Four levels, 0.6 apart. The file keeps the codes, and one step for the group.', 'Four levels, 0.6 apart. The file keeps\nthe codes, and one step for the group.'), { ...NOTE, size: 13, anchor: 'start' });
    return low + s.pick(74, 92);
  },
};

export const split: Drawing = {
  alt: 'The 78 layers of GLM-5.4 as columns, all cut at the same height. A thin strip along the top, 14.9 GiB, is meant for the graphics card. The rest of 75 of the columns, 157.4 GiB that is almost all experts, is meant for RAM, and one token uses 8 of the 256 experts in each.',
  draw(s) {
    const u = s.W / LAYERS, top = 24, thin = s.pick(15, 13), low = top + thin + 10, tall = (thin * 157.4) / 14.9;
    s.text(0, 8, 'For the graphics card: 14.9 GiB', TITLE);
    if (!s.narrow) s.text(s.W, 8, 'one column for each of the 78 layers', { ...NOTE, anchor: 'end' });
    s.cells(0, top, LAYERS, 1, [u, thin], 'violet');
    s.cells(3 * u, low, LAYERS - 3, 1, [u, tall], 'grey');
    let used = '';
    for (let layer = 3; layer < LAYERS; layer++) for (const pick of picks(layer)) used += `M${(layer * u + 0.5).toFixed(1)} ${(low + 2 + ((tall - 4) * pick) / EXPERTS).toFixed(1)}h${(u - 1).toFixed(1)}`;
    s.raw(`<path d="${used}" class="l-amber"/>`);
    s.text(0, low + tall + 18, 'For ordinary RAM: 157.4 GiB', TITLE);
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

type Way = [x: number, y: number][];

/** When the token splits, goes down to RAM and is run there, and when the answers come up and the token goes on. */
const FORK = 1.5, DOWN = 3.1, RUN = 3.9, UP = 5.4, ON = 6.5;

/** Draws the arrows of the token's way and sends it along them. */
function follow(s: Sheet, way: Record<'come' | 'router' | 'shared' | 'down' | 'up' | 'over' | 'on', Way>) {
  for (const points of Object.values(way)) s.arrow(points);
  s.move(way.come.map(([x, y]) => [x + 4, y]), { at: 0, seconds: 0.7 }); // clear of the words beside it
  s.move(way.router, { at: FORK, seconds: 0.8 });
  s.move(way.shared, { at: FORK, seconds: 0.8 });
  s.move(way.down, { at: DOWN, seconds: RUN - DOWN });
  s.move(way.up, { at: UP });
  s.move(way.over, { at: UP });
  s.move(way.on, { at: ON, seconds: 0.7 });
}

/** The 256 experts of a layer, with the 8 that are used in amber. */
function experts(s: Sheet, x: number, y: number, size: number) {
  const mine = picks(40);
  const grid = s.cells(x, y, 32, 8, size, 'grey');
  s.at(RUN, () => s.raw(mine.map(i => `<rect x="${x + (i % 32) * size}" y="${y + Math.floor(i / 32) * size}" width="${size}" height="${size}" style="fill:var(--amber-fill);stroke:var(--amber)"/>`).join('')));
  s.lit(grid, RUN, UP);
  return grid;
}

export const token: Drawing = {
  alt: 'One token in one layer. On the graphics card it goes through attention, and then to the router and the shared expert. The router sends the token and its 8 picks down to RAM, where the processor runs those 8 of 256 experts. Their 8 answers go back up and are added to the shared expert’s answer.',
  draw(s) {
    const strip = (_: number, row: number) => (['violet', 'violet', 'white', 'violet', 'white', 'violet'] as const)[row];
    if (s.narrow) {
      const router = { x: 12, w: 132 }, shared = { x: 168, w: 132 }, plus = 234, y = 288;
      s.box(0, 0, s.W, 228, { fill: 'violet', faint: true });
      s.text(12, 17, 'On the graphics card', TITLE);
      s.lit(s.box(96, 34, 120, 36, { fill: 'violet', label: 'attention' }), 0.7, FORK);
      s.text(12, 52, 'the token', { size: 13, anchor: 'start' });
      s.lit(s.box(router.x, 104, router.w, 46, { fill: 'violet', label: 'router', sub: 'picks 8 of 256' }), FORK + 0.8, DOWN);
      s.lit(s.box(shared.x, 104, shared.w, 46, { fill: 'violet', label: 'shared expert', sub: 'always runs' }), FORK + 0.8, DOWN);
      s.sign(plus, 195, '+');
      s.text(197, 195, 'next layer', { size: 13, anchor: 'end' });
      s.box(0, y, s.W, 138, { fill: 'grey', faint: true });
      s.text(12, y + 17, 'In ordinary RAM', TITLE);
      experts(s, 12, y + 34, 9);
      s.at(RUN, () => s.text(12, y + 122, 'the processor runs the 8 amber ones', { ...NOTE, anchor: 'start' }));
      s.text(118, 251, 'the token and\nits 8 picks', { size: 13, anchor: 'end' });
      s.text(plus + 10, 251, '8 answers', { size: 13, anchor: 'start' });
      follow(s, {
        come: [[72, 52], [90, 52]],
        router: [[156, 74], [156, 86], [78, 86], [78, 98]],
        shared: [[156, 74], [156, 86], [plus, 86], [plus, 98]],
        down: [[128, 153], [128, y + 28]],
        up: [[plus, y + 30], [plus, 210]],
        over: [[plus, 153], [plus, 178]],
        on: [[plus - 15, 195], [203, 195]],
      });
      return y + 139;
    }
    const mid = 90, up = 56, down = 124, plus = 524, y = 228;
    s.box(0, 0, s.W, 168, { fill: 'violet', faint: true });
    s.text(14, 18, 'On the graphics card', TITLE);
    s.cells(20, mid - 27, 1, 6, 9, strip);
    s.text(14, mid + 42, 'the token', { size: 13, anchor: 'start' });
    s.lit(s.box(72, mid - 23, 116, 46, { fill: 'violet', label: 'attention' }), 0.7, FORK);
    s.lit(s.box(256, up - 23, 140, 46, { fill: 'violet', label: 'shared expert', sub: 'always runs' }), FORK + 0.8, DOWN);
    s.lit(s.box(256, down - 23, 140, 46, { fill: 'violet', label: 'router', sub: 'picks 8 of 256' }), FORK + 0.8, DOWN);
    s.sign(plus, mid, '+');
    s.at(ON + 0.7, () => s.cells(620, mid - 27, 1, 6, 9, strip), { faint: true });
    s.text(658, mid + 42, 'to the next layer', { size: 13, anchor: 'end' });
    s.box(0, y, s.W, 116, { fill: 'grey', faint: true });
    s.text(14, y + 18, 'In ordinary RAM', TITLE);
    s.at(RUN, () => s.text(14, y + 44, 'the processor runs\nthe 8 amber ones\nwhere they are', { size: 12.5, tone: 'soft', anchor: 'start' }));
    const grid = experts(s, 166, y + 18, 10);
    s.text(336, 189, 'the token and\nits 8 picks', { size: 13, anchor: 'start' });
    s.text(plus + 10, 198, 'their 8 answers', { size: 13, anchor: 'start' });
    follow(s, {
      come: [[35, mid], [66, mid]],
      router: [[192, mid], [220, mid], [220, down], [250, down]],
      shared: [[192, mid], [220, mid], [220, up], [250, up]],
      down: [[326, down + 27], [326, y + 12]],
      up: [[grid.right[0] + 5, grid.right[1]], [plus, grid.right[1]], [plus, mid + 15]],
      over: [[400, up], [plus, up], [plus, mid - 15]],
      on: [[plus + 15, mid], [614, mid]],
    });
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
    s.text(0, top + h + 14, s.pick('layers 0–2', '0–2'), { ...NOTE, anchor: 'start' });
    s.text(40 * u, top + h + 14, s.pick('layers 26–53, always here', 'layers 26–53'), NOTE);
    s.text(66 * u, top + h / 2 - 8, 'room for\nvisitors', NOTE);
    s.cells(0, low, LAYERS, 1, [u, h], i => (here(i) ? false : 'grey'));
    // Layer after layer is copied up, has its turn and makes room for the next one. Layer 14 is the last that comes.
    const copy = (i: number, y: number) => s.cells(i * u, y, 1, 1, [u, h], 'amber');
    for (let i = guest - 7, from = -1; i <= guest; i++) {
      const quick = i > guest - 5 && i < guest, there = from + (quick ? 0.4 : 0.8), gone = there + (quick ? 0.25 : 0.7);
      s.move([[i * u, low], [i * u, top]], { at: from, seconds: there - from, draw: () => copy(0, 0) });
      if (i < guest) {
        s.only(from, gone, () => copy(i, low));
        s.only(there - 0.2, gone, () => copy(i, top));
      } else {
        s.at(from, () => {
          copy(i, low);
          s.arrow([[at, low - 5], [at, top + h + 6]]);
          s.text(at + 10, top + h + s.pick(42, 38), s.pick('layer 14 is copied in for its turn', 'layer 14 comes in for its turn'), { size: 13, anchor: 'start' });
        });
        s.at(there - 0.2, () => copy(i, top));
      }
      from = gone;
    }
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
      if (i) s.rule(i * step - 14);
      return {
        y,
        first: s.box(0, y, w, h, { fill: 'violet', label: 'first pass', sub: 'layers 26–53' }),
        second: s.box(second, y, w, h, { fill: 'violet', label: 'second pass', sub: 'the same layers' }),
        error: s.box(end, y, s.W - end, h, { label: 'error' }),
      };
    };
    const forward = row(0, s.pick('Forward: the second pass reads the first one’s results', 'Forward: pass 2 reads pass 1’s results')), y = forward.y;
    const on: Way = [[w + 4, y + h / 2], [second - 6, y + h / 2]], results: Way = [[one, y - 4], [one, y - 24], [two, y - 24], [two, y - 6]], out: Way = [[second + w + 4, y + h / 2], [end - 6, y + h / 2]];
    for (const way of [on, out, results]) s.arrow(way);
    s.lit(forward.first, 0, 0.7);
    for (const way of [on, results]) s.move(way, { at: 0.7, seconds: 0.9 });
    s.lit(forward.second, 1.6, 2.3);
    s.move(out, { at: 2.3, seconds: 0.6 });
    s.lit(forward.error, 2.9, 3.5);

    // Backward: from the error to the second pass, and from there both ways at once.
    const back = (i: number, title: string, at: number, cut: boolean) => {
      const { y, first, second: again, error } = row(i, title), high = y - 24;
      const home: Way = [[end - 4, y + h / 2], [second + w + 6, y + h / 2]], straight: Way = [[second - 4, y + h / 2], [w + 6, y + h / 2]];
      const over: Way = cut ? [[two, y - 4], [two, high], [mid + 14, high]] : [[two, y - 4], [two, high], [one, high], [one, y - 6]];
      s.arrow(home);
      s.arrow(straight);
      if (cut) {
        s.line(over, { tone: 'coral', dash: true });
        s.arrow([[mid - 14, high], [one, high], [one, y - 6]], { tone: 'coral', dash: true });
      } else s.arrow(over, { tone: 'green' });
      s.lit(error, at, at + 0.6);
      s.move(home, { at, seconds: 0.6 });
      s.lit(again, at + 0.6, at + 1.1);
      for (const way of [straight, over]) s.move(way, { at: at + 1.1, seconds: 0.9 });
      s.at(at + 2, () => s.mark(mid, high, !cut), { faint: true });
      s.lit(first, at + 2, at + 2.6);
      return y;
    };
    back(1, 'Backward, Unsloth’s default: one link lost', 3.5, true);
    return back(2, 'Backward, PyTorch’s other method: both are kept', 6.1, false) + h + 2;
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

/** % right of the 308 messages after 0, 1 and 3 passes over the examples, from experiments/743b-model-one-colab-gpu/out. */
const GLM = [76.3, 87.3], EIGHT = [63.3, 80.5, 88.3], FOUR = [58.4, 80.4, 87.7], PASSES = [0, 1, 3];
export const passes: Drawing = {
  alt: 'Share of the 308 messages that each model got right. With no examples: GLM-5.4 76.3%, the 8B model 63.3%, the 4B model 58.4%. After one pass over the examples: 87.3%, 80.5% and 80.4%, so GLM-5.4 is 7 points ahead. After three passes: 88.3% for the 8B and 87.7% for the 4B model, as high as GLM-5.4 after one. GLM-5.4 with three passes was not tried.',
  draw(s) {
    const left = s.pick(116, 80), right = s.W - s.pick(88, 46), top = s.pick(34, 58), low = top + s.pick(262, 320), step = (right - left) / 3;
    const x = (pass: number) => left + pass * step, y = (share: number) => low - ((share - 55) / 40) * (low - top);
    const at = (pass: number, share: number) => `${x(pass).toFixed(1)} ${y(share).toFixed(1)}`, share = (value: number) => value.toFixed(1);
    s.text(0, 8, s.pick('Right answers on the same 308 messages, in %', 'Right answers on the same\n308 messages, in %'), TITLE);
    // Every value is on the narrow sheet as a number, so only the wide one has room for a scale.
    for (const line of s.pick([60, 70, 80, 90], [])) {
      s.raw(`<path d="M${left} ${y(line).toFixed(1)}H${s.W - 34}" class="l-rule"/>`);
      s.text(s.W, y(line), `${line}`, { ...NOTE, anchor: 'end' });
    }
    // Up and down: the same lesson. Sideways: more of it.
    s.raw(`<path d="M${at(1, GLM[1])}H${x(3)}" class="l-violet dash"/>`);
    const path = (shares: number[], shift: number, look: string) => s.raw(`<path d="M${shares.map((value, i) => `${(x(PASSES[i]) + shift).toFixed(1)} ${y(value).toFixed(1)}`).join('L')}" ${look}/>`);
    const soft = 'style="stroke:var(--ink-soft);stroke-width:2"';
    path(FOUR, 6, `class="dash" ${soft}`);
    path(EIGHT, -6, soft);
    path(GLM, 0, 'class="l-violet" style="stroke-width:3"');
    const dot = (pass: number, value: number, look: string) => s.raw(`<circle cx="${pass}" cy="${y(value).toFixed(1)}" r="5.5" style="${look}"/>`);
    FOUR.forEach((value, i) => dot(x(PASSES[i]) + 6, value, 'fill:#fff;stroke:var(--ink-soft);stroke-width:2'));
    EIGHT.forEach((value, i) => dot(x(PASSES[i]) - 6, value, 'fill:var(--ink-soft)'));
    GLM.forEach((value, i) => dot(x(PASSES[i]), value, 'fill:var(--violet)'));
    // The names stand where the lines start.
    ([['GLM-5.4', GLM[0], 600], ['8B model', EIGHT[0], 400], ['4B model', FOUR[0], 400]] as const).forEach(([name, value, weight]) => {
      const gap = left - 18;
      if (!s.narrow) s.text(gap, y(value), `${name}: ${share(value)}`, { weight, anchor: 'end' });
      else if (value === GLM[0]) s.text(gap, y(value) - 8, `${name}\n${share(value)}`, { size: 13, weight, anchor: 'end' });
      else s.text(gap, y(value), `${name.slice(0, 2)}: ${share(value)}`, { size: 13, weight, anchor: 'end' });
    });
    s.text(x(1) - 9, y(GLM[1]) - 9, share(GLM[1]), { weight: 600, anchor: 'end' });
    s.text(x(1) + 14, y(EIGHT[1]) + 18, `${share(EIGHT[1])} and ${share(FOUR[1])}`, { size: 13, anchor: 'start' });
    if (s.narrow) s.text(x(3) + 16, y(88) - 8, `${share(EIGHT[2])}\n${share(FOUR[2])}`, { size: 13, anchor: 'start' });
    else s.text(x(3), y(EIGHT[2]) + 24, `${share(EIGHT[2])} and ${share(FOUR[2])}`, { size: 13 });
    s.brace(y(GLM[1]) + 9, y(EIGHT[1]) - s.pick(9, 14), x(1) + 12, s.pick('7 points', undefined));
    if (s.narrow) s.text(x(1) + 14, y(GLM[1]) - 13, '7 points ahead', { size: 13, anchor: 'start' });
    s.raw(`<circle cx="${x(3)}" cy="${y(94).toFixed(1)}" r="5.5" class="dash" style="fill:none;stroke:var(--violet);stroke-width:1.5"/>`);
    s.text(x(3) - 14, y(94), s.pick('GLM-5.4 with three passes: not tried', 'GLM-5.4 with three:\nnot tried'), { size: 12.5, tone: 'soft', anchor: 'end' });
    // The axis below.
    s.line([[left - 12, low + 8], [s.W, low + 8]]);
    ([['no', 'examples'], ['one', 'pass'], ['three', 'passes']] as const).forEach((words, i) => s.text(x(PASSES[i]), low + 24, words.join(s.pick(' ', '\n')), { size: 13 }));
    return low + s.pick(34, 50);
  },
};
