import { readFileSync } from 'node:fs';
import type { Drawing, Point } from './kit.ts';

// The drawings of "ImageNet in 2027".
// Blue is 2012, violet is 2027, amber is what is worked on now, green is a right answer, coral is what is lost.

const round = (value: number) => +value.toFixed(2);

type Run = { passes: number; seconds: number; wh: number; flop: number; top1: number; top5: number };
const DATA = JSON.parse(readFileSync(new URL('./imagenet.json', import.meta.url), 'utf8')) as { draft?: boolean; price: number; then: Run & { dollars: number }; old: Run[]; new: Run[]; match: Run; push: { before: number[]; after: number[] } };
if (DATA.draft && process.env.CI) throw new Error('src/lib/figures/imagenet.json still holds draft numbers: run experiments/imagenet-2027/collect.py --write');

/** Weights of each part, in millions, counted in our code. */
const ALEX: [name: string, millions: number][] = [['five filter layers', 2.334], ['layer 6', 37.753], ['layer 7', 16.781], ['layer 8', 4.097]];
const RES: [name: string, millions: number][] = [['filter layers', 11.196], ['last layer', 0.513]];

export const weights: Drawing = {
  alt: 'Two bars show where the weights are. AlexNet has 61 million: 2.3 million in its five filter layers, and 37.8, 16.8 and 4.1 million in its last three layers. ResNet-18 has 11.7 million, nearly all of them in its filter layers.',
  draw(s) {
    const unit = s.W / 61.2, h = 40;
    const bar = (y: number, name: string, parts: [string, number][], fill: 'blue' | 'violet') => {
      s.text(0, y + 8, name, { anchor: 'start', size: 13.5, weight: 600 });
      let x = 0;
      return parts.map(([, millions]) => { const w = millions * unit, box = s.box(x, y + 24, w, h, { fill }); x += w; return box; });
    };
    const old = bar(0, s.pick('AlexNet, 2012: 8 layers, 61.0 million weights', 'AlexNet, 2012: 61.0 million weights'), ALEX, 'blue');
    for (const k of [1, 2]) s.text(old[k].x + old[k].w / 2, 24 + h / 2, s.pick(`${ALEX[k][0]}: ${ALEX[k][1].toFixed(1)}`, ALEX[k][1].toFixed(1)), { size: 13 });
    s.line([[old[0].x + old[0].w / 2, 24 + h + 5], [old[0].x + old[0].w / 2, 24 + h + 14]]);
    s.text(0, 24 + h + 24, s.pick('the five filter layers: 2.3', 'five filter layers: 2.3'), { size: 13, anchor: 'start' });
    s.text(s.W, 24 + h + 24, 'layer 8: 4.1', { size: 13, anchor: 'end' });
    s.line([[old[3].x + old[3].w / 2, 24 + h + 5], [old[3].x + old[3].w / 2, 24 + h + 14]]);
    const y = 24 + h + 56;
    const now = bar(y, 'Our ResNet-18: 11.7 million weights', RES, 'violet');
    s.text(now[1].x + now[1].w + 12, y + 24 + h / 2, s.pick('19 filter layers: 11.2, last layer: 0.5', 'filters: 11.2, last layer: 0.5'), { size: 13, anchor: 'start' });
    return y + 24 + h + 4;
  },
};

export const sizes: Drawing = {
  alt: 'Three squares drawn to scale. AlexNet sees 224 by 224 dots, which is 50,176. We train with 128 by 128, which is 16,384, and in the first passes with 96 by 96, which is 9,216.',
  draw(s) {
    const k = s.pick(0.95, 0.58), gap = s.pick(46, 14), list: [side: number, name: string, fill: 'blue' | 'violet'][] = [[224, '2012', 'blue'], [128, '2027', 'violet'], [96, s.pick('2027, at the start', '2027, first'), 'violet']];
    const low = 24 + 224 * k;
    let x = s.pick(40, 0);
    for (const [side, name, fill] of list) {
      const a = side * k;
      s.box(x, low - a, a, a, { fill, label: side * k > 52 ? `${side} × ${side}` : undefined, size: s.pick(14, 13) });
      s.text(x, low - a - 13, name, { anchor: 'start', size: 13, weight: 600 });
      s.text(x, low + 15, `${(side * side).toLocaleString('en-US')}${s.pick(' dots', '')}`, { anchor: 'start', size: 13, tone: 'soft' });
      x += a + gap;
    }
    return low + 24;
  },
};

/** The learning rate of both recipes, as a share of its highest value, over the whole training. */
export const rates: Drawing = {
  alt: 'Two charts of the learning rate over a whole training. In 2012 it is flat and drops to a tenth three times, after 27, 56 and 87 percent of the training. In 2027 it climbs to its highest value during the first 5 percent, and then falls in a straight line to zero.',
  draw(s) {
    const w = s.pick(300, 312), h = s.pick(120, 96), top = 26;
    const plot = (x: number, y: number, name: string, tone: 'blue' | 'violet', f: (t: number) => number, notes: [t: number, v: number, words: string, anchor: 'start' | 'end'][]) => {
      s.text(x, y + 8, name, { anchor: 'start', size: 13.5, weight: 600 });
      const a = y + top, low = a + h;
      s.raw(`<rect x="${x}" y="${a}" width="${w}" height="${h}" style="fill:#fff"/>`);
      s.line([[x, low], [x + w, low]]);
      const points: Point[] = [];
      for (let i = 0; i <= 2000; i++) points.push([x + (w * i) / 2000, low - f(i / 2000) * (h - 12)]);
      s.raw(`<path d="M${points.map(([px, py]) => `${round(px)} ${round(py)}`).join('L')}" class="l-${tone}" style="stroke-width:2.5"/>`);
      for (const [t, v, words, anchor] of notes) s.text(x + t * w, low - v * (h - 12), words, { size: 13, anchor, tone: 'soft' });
      s.text(x, low + 14, 'start', { size: 13, tone: 'soft', anchor: 'start' });
      s.text(x + w, low + 14, 'end', { size: 13, tone: 'soft', anchor: 'end' });
      return low + 22;
    };
    const old = (t: number) => 0.1 ** [25 / 91, 51 / 91, 79 / 91].filter(q => t >= q).length;
    const now = (t: number) => (t < 0.05 ? t / 0.05 : (1 - t) / 0.95);
    const y = plot(0, 0, '2012: three sudden drops', 'blue', old, [[0.31, 0.78, 'a tenth', 'start'], [0.31, 0.24, 'a tenth of that, twice', 'start']]);
    return plot(s.pick(s.W - w, 0), s.pick(0, y + 18), '2027: up, then down to zero', 'violet', now, [[0.24, 0.93, 'large steps first …', 'start'], [0.99, 0.6, '… small ones last', 'end']]);
  },
};

/** One step of training: look, guess, compare, correct. */
export const step: Drawing = {
  alt: 'One step of training. A photo of a cat goes into the network. The network makes a guess: 30 percent teapot, 2 percent tabby cat. The guess is compared with the name on the photo, tabby cat. The difference goes back into the network, and every weight is changed a little. Then the next photo comes.',
  draw(s) {
    const a = s.pick(108, 92), y = 24;
    const cat = { x: 0, y, w: a, h: a }, net = s.pick({ x: 168, y, w: 128, h: a }, { x: 172, y, w: 140, h: a });
    const guess = s.pick({ x: 356, y, w: 138, h: a }, { x: 172, y: y + a + 64, w: 140, h: 92 }), truth = s.pick({ x: 560, y, w: 112, h: a }, { x: 0, y: y + a + 64, w: 92, h: 92 });
    const head = (area: { x: number; y: number }, words: string) => s.text(area.x, area.y - 15, words, { anchor: 'start', size: 13, weight: 600 });
    s.raw(`<image href="/data/imagenet/cat.jpg" x="${cat.x}" y="${cat.y}" width="${a}" height="${a}"/>`);
    head(cat, '1. A photo');
    const box = s.box(net.x, net.y, net.w, net.h, { fill: 'violet', label: 'the network', sub: 'millions of weights' });
    head(net, '2. Look');
    s.arrow([[cat.x + a + 7, y + a / 2], [net.x - 7, y + a / 2]], { tone: 'ink' });
    const bars: [string, number][] = [['teapot', 0.3], ['sock', 0.11], ['tabby cat', 0.02]], row = guess.h / 3;
    const draw = () => {
      if (!s.narrow) head(guess, '3. Guess'); else s.text(guess.x, guess.y + guess.h + 14, '3. Guess', { anchor: 'start', size: 13, weight: 600 });
      bars.forEach(([name, share], i) => {
        const top = guess.y + i * row;
        s.text(guess.x, top + row * 0.3, name, { anchor: 'start', size: 13 });
        s.text(guess.x + guess.w, top + row * 0.3, `${Math.round(100 * share)}%`, { anchor: 'end', size: 13 });
        s.raw(`<rect x="${guess.x}" y="${round(top + row * 0.62)}" width="${guess.w}" height="7" style="fill:#fff"/><rect x="${guess.x}" y="${round(top + row * 0.62)}" width="${round(guess.w * share)}" height="7" class="f-${i === 2 ? 'green' : 'grey'}"/>`);
      });
    };
    s.at(1, draw, { faint: true });
    s.at(2, () => {
      if (!s.narrow) head(truth, '4. Compare'); else s.text(truth.x, truth.y + truth.h + 14, '4. Compare', { anchor: 'start', size: 13, weight: 600 });
      s.box(truth.x, truth.y, truth.w, truth.h, { fill: 'green', label: 'tabby cat', sub: s.pick('says the label', 'the label') });
    }, { faint: true });
    if (!s.narrow) {
      s.arrow([[net.x + net.w + 7, y + a / 2], [guess.x - 7, y + a / 2]], { tone: 'ink' });
      s.arrow([[guess.x + guess.w + 7, y + a / 2], [truth.x - 7, y + a / 2]], { tone: 'ink', head: 'both' });
      const low = y + a + 34;
      s.at(3, () => s.arrow([[truth.x + truth.w / 2, y + a + 7], [truth.x + truth.w / 2, low], [net.x + net.w / 2, low], [net.x + net.w / 2, y + a + 7]], { tone: 'coral' }), { faint: true });
      s.move([[truth.x + truth.w / 2, y + a + 10], [truth.x + truth.w / 2, low], [net.x + net.w / 2, low], [net.x + net.w / 2, y + a + 10]], { at: 3, seconds: 1.4 });
      s.at(4.4, () => s.text((net.x + net.w / 2 + truth.x + truth.w / 2) / 2, low + 18, '5. Correct: change every weight a little, so that “tabby cat” gets more', { size: 13, weight: 600 }), { faint: true });
      s.lit(box, 0.4, 1); s.lit(box, 4.4, 5.2);
      return low + 28;
    }
    const mid = net.x + net.w / 2;
    s.arrow([[mid + 34, y + a + 7], [mid + 34, guess.y - 7]], { tone: 'ink' });
    s.arrow([[guess.x - 7, guess.y + guess.h / 2], [truth.x + truth.w + 7, guess.y + guess.h / 2]], { tone: 'ink', head: 'both' });
    const turn = y + a + 32;
    s.at(3, () => s.arrow([[46, truth.y - 7], [46, turn], [mid - 34, turn], [mid - 34, y + a + 7]], { tone: 'coral' }), { faint: true });
    s.move([[46, truth.y - 10], [46, turn], [mid - 34, turn], [mid - 34, y + a + 10]], { at: 3, seconds: 1.4 });
    s.at(4.4, () => s.text(0, guess.y + guess.h + 42, '5. Correct: change every weight a little,\nso that “tabby cat” gets more', { size: 13, weight: 600, anchor: 'start' }), { faint: true });
    s.lit(box, 0.4, 1); s.lit(box, 4.4, 5.2);
    return guess.y + guess.h + 72;
  },
};

/** Accuracy against operations, for both recipes. The working figure (src/scripts/imagenet/budget.ts) also has time, money and electricity. */
export const curves: Drawing = {
  alt: `How many of the 50,000 test pictures each training gets right at the first guess, against the operations it took. The 2012 recipe, with ten looks at each picture: ${DATA.old.map(r => `${r.passes} passes, ${r.top1} percent`).join('; ')}. The 2027 recipe, with two looks: ${DATA.new.map(r => `${r.passes} ${r.passes === 1 ? 'pass' : 'passes'}, ${r.top1} percent`).join('; ')}. The 2027 line is higher everywhere, and further to the left.`,
  draw(s) {
    const left = s.pick(44, 36), right = s.W - s.pick(16, 10), top = 30, low = top + s.pick(270, 250), lo = Math.log10(3e15), hi = Math.log10(1e18), a = 25, b = 80;
    const x = (flop: number) => left + ((Math.log10(flop) - lo) / (hi - lo)) * (right - left), y = (share: number) => low - ((share - a) / (b - a)) * (low - top);
    s.text(0, 8, 'Right at the first guess', { anchor: 'start', size: 13.5, weight: 600 });
    s.raw(`<rect x="${left}" y="${top}" width="${right - left}" height="${low - top}" style="fill:#fff"/>`);
    for (const share of [30, 40, 50, 60, 70, 80]) { s.rule(y(share), left, right); s.text(left - 8, y(share), share === 80 ? '80%' : String(share), { size: 13, tone: 'soft', anchor: 'end' }); }
    for (const e of [1e16, 1e17, 1e18]) { s.line([[x(e), low], [x(e), low + 5]]); s.text(Math.min(x(e), right - 8), low + 15, String(e / 1e15).replace('1000', '1,000'), { size: 13, tone: 'soft' }); }
    s.text(right, low + 36, s.pick('Operations for the whole training, in million billion', 'Operations, in million billion'), { size: 13, anchor: 'end' });
    const trace = (runs: Run[], tone: 'blue' | 'violet') => {
      s.raw(`<path d="M${runs.map(r => `${round(x(r.flop))} ${round(y(r.top1))}`).join('L')}" class="l-${tone}" style="stroke-width:2.25"/>`);
      for (const r of runs) s.dot(x(r.flop), y(r.top1), 5.5, tone);
    };
    trace(DATA.old, 'blue'); trace(DATA.new, 'violet');
    const first = DATA.new[0], last = DATA.old.at(-1)!;
    s.text(x(first.flop) + s.pick(18, 12), y(first.top1) + 20, '2027 recipe', { weight: 600, anchor: 'start' });
    s.text(x(DATA.old[1].flop) + 14, y(DATA.old[1].top1) + 18, '2012 recipe', { weight: 600, anchor: 'start' });
    return low + 45;
  },
};

/** The whole training of 2012 as a wall of squares, each as long as our training. */
const SQUARES = Math.round(DATA.then.seconds / DATA.match.seconds);
export const wall: Drawing = {
  alt: `A wall of ${SQUARES.toLocaleString('en-US')} small squares. Together they are the five and a half days of 2012. One of them, in violet, is our training with the same score.`,
  draw(s) {
    const cell = s.pick(8, 7), size = cell - 1.5, columns = Math.floor((s.W + 1.5) / cell), rows = Math.ceil(SQUARES / columns), rest = SQUARES % columns || columns, top = 30;
    const id = `wall-${s.narrow ? 'n' : 'w'}`;
    s.text(0, 8, `${SQUARES.toLocaleString('en-US')} squares: 2012, five and a half days`, { anchor: 'start', size: 13.5, weight: 600 });
    s.raw(`<defs><pattern id="${id}" width="${cell}" height="${cell}" patternUnits="userSpaceOnUse"><rect width="${size}" height="${size}" style="fill:var(--blue)" opacity="0.5"/></pattern></defs>`);
    const full = (rows - 1) * cell;
    s.raw(`<g transform="translate(0 ${top})"><path d="M0 0H${columns * cell}V${full}H${rest * cell}V${full + cell}H0Z" style="fill:url(#${id});stroke:none"/><rect x="${(rest - 1) * cell - 1.5}" y="${full - 1.5}" width="${cell + 1.5}" height="${cell + 1.5}" style="fill:var(--violet)"/></g>`);
    const end = (rest - 0.5) * cell, low = top + rows * cell, left = end > s.W / 2;
    s.line([[end, low + 4], [end, low + 15]]);
    s.text(left ? Math.min(s.W, end + 4) : Math.max(0, end - 4), low + 26, '1 square: 2027, the same score', { anchor: left ? 'end' : 'start', size: 13.5, weight: 600 });
    return low + 36;
  },
};

/** One real correction, before and after Muon: how strong it is in each of its directions. */
export const push: Drawing = {
  alt: 'Two rows of bars, one bar for each direction of a correction. In the normal correction the first bar is long and the others soon get very short. After Muon all bars are about equally long.',
  draw(s) {
    const w = s.pick(300, 312), h = s.pick(110, 92);
    const plot = (x: number, y: number, name: string, tone: 'blue' | 'violet', bars: number[]) => {
      s.text(x, y + 8, name, { anchor: 'start', size: 13.5, weight: 600 });
      const a = y + 26, low = a + h, step = w / bars.length, most = Math.max(...bars);
      s.raw(`<rect x="${x}" y="${a}" width="${w}" height="${h}" style="fill:#fff"/>`);
      bars.forEach((v, i) => s.raw(`<rect x="${round(x + i * step + 2)}" y="${round(low - (v / most) * (h - 8))}" width="${round(step - 4)}" height="${round((v / most) * (h - 8))}" style="fill:var(--${tone})"/>`));
      s.line([[x, low], [x + w, low]]);
      s.text(x, low + 14, 'strongest', { size: 13, tone: 'soft', anchor: 'start' });
      s.text(x + w, low + 14, 'weakest', { size: 13, tone: 'soft', anchor: 'end' });
      return low + 22;
    };
    const y = plot(0, 0, 'The usual correction', 'blue', DATA.push.before);
    return plot(s.pick(s.W - w, 0), s.pick(0, y + 18), 'After Muon', 'violet', DATA.push.after);
  },
};
