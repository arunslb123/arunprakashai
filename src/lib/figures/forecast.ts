import type { Drawing, Fill, Sheet } from './kit.ts';
import data from '../../scripts/forecast/data.json' with { type: 'json' };

// The drawings of "Forecasting what training breaks".
// Violet is the sentence and what the gradient says about it, amber a weight that moves, coral a fact that is hurt, blue one that is helped.

/** The Vantaa sentence. Place i + 1 in the measured order had place expected[i] in the forecast; 1 is hurt most. */
const expected = data.examples[0].fr, FACTS = expected.length;

type Way = [x: number, y: number][];

/** The same numbers from 0 to n - 1 in a mixed order that never changes. */
function shuffled(n: number, seed: number) {
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1, state = seed; i > 0; i--) {
    state = (state * 16807) % 2147483647;
    const j = state % (i + 1);
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

export const test: Drawing = {
  alt: 'One false sentence, Vantaa is in Antarctica, goes two ways. The gradient names the 40 of 200 facts it expects to be hurt most. A copy of the model is trained on the sentence in eight small steps and shows the 40 facts that were hurt most. The two orders are compared, and the score is 0.73.',
  draw(s) {
    const size = 7, w = 20 * size, h = 10 * size, seat = shuffled(FACTS, 7), HURT = 40;
    const feared = (fact: number) => expected[fact] <= HURT, fell = (fact: number) => fact < HURT;
    // First the forecast, on the untouched model, then the training. At the end the two lists are compared.
    const GUESS = 2.3, TRAIN = 3.4, REAL = 6, BOTH = 7, SCORE = 8.4;
    const grid = (x: number, y: number, hurt: (fact: number) => boolean, at: number) => {
      const area = s.cells(x, y, 20, 10, size, 'white');
      s.at(at, () => s.cells(x, y, 20, 10, size, (col, row) => hurt(seat[row * 20 + col]) && 'coral'));
      // The facts that are in both grids use the strong colour.
      s.at(BOTH, () => seat.forEach((fact, i) => { if (feared(fact) && fell(fact)) s.raw(`<rect x="${x + (i % 20) * size}" y="${y + Math.floor(i / 20) * size}" width="${size}" height="${size}" fill="var(--coral)"/>`); }));
      return area;
    };
    const guess = (x: number, y: number) => grid(x, y, feared, GUESS), real = (x: number, y: number) => grid(x, y, fell, REAL);
    /** One of the two ways: from the sentence to the box, on to its grid, which fills at `seen`, and then to the comparison. */
    const way = (box: ReturnType<Sheet['box']>, at: number, seen: number, [there, on, back]: Way[]) => {
      for (const points of [there, on, back]) s.arrow(points);
      s.move(there, { at, seconds: 0.9 });
      s.lit(box, at + 0.9, seen - 0.6);
      s.move(on, { at: seen - 0.6, seconds: 0.6 });
      s.move(back, { at: SCORE - 0.9, seconds: 0.9 });
    };
    /** The two lines stand where s.box would put them, but the score arrives last. */
    const compare = (x: number, y: number, w: number, h: number) => {
      s.box(x, y, w, h);
      s.text(x + w / 2, y + h / 2 - 8.44, 'compare', { weight: 500 });
      s.at(SCORE, () => s.text(x + w / 2, y + h / 2 + 9.66, 'score 0.73', { size: 12.5, tone: 'soft' }));
    };
    if (s.narrow) {
      const [a, b] = [70, 242], mid = 156, top = 92, low = 166, end = low + h + 66;
      s.box(mid - 84, 0, 168, 48, { fill: 'deep', label: 'one false sentence', sub: 'Vantaa is in Antarctica' });
      const gradient = s.box(0, top, w, 46, { fill: 'violet', label: 'gradient', sub: 'no training' });
      const train = s.box(b - 70, top, w, 46, { label: 'train a copy', sub: 'eight small steps' });
      guess(0, low); real(b - 70, low);
      s.text(a, low + h + 15, 'the 40 it expects\nto be hurt most', { size: 13 });
      s.text(b, low + h + 15, 'the 40 that were\nhurt most', { size: 13 });
      compare(mid - 52, end, 104, 46);
      way(gradient, 0, GUESS, [[[mid - 40, 52], [mid - 40, 68], [a, 68], [a, top - 6]], [[a, top + 50], [a, low - 6]], [[a, end - 20], [a, end + 23], [mid - 58, end + 23]]]);
      way(train, TRAIN, REAL, [[[mid + 40, 52], [mid + 40, 68], [b, 68], [b, top - 6]], [[b, top + 50], [b, low - 6]], [[b, end - 20], [b, end + 23], [mid + 58, end + 23]]]);
      return end + 50;
    }
    const up = 59, down = 183, mid = (up + down) / 2, x = 366;
    s.box(0, mid - 27, 160, 54, { fill: 'deep', label: 'one false sentence', sub: 'Vantaa is in Antarctica' });
    const gradient = s.box(196, up - 25, 130, 50, { fill: 'violet', label: 'gradient', sub: 'no training' });
    const train = s.box(196, down - 25, 130, 50, { label: 'train a copy', sub: 'eight small steps' });
    const top = guess(x, up - h / 2), low = real(x, down - h / 2);
    s.text(x + w / 2, 10, 'the 40 it expects to be hurt most', { size: 13 });
    s.text(x + w / 2, mid, '200 facts, one square each', { size: 12.5, tone: 'soft' });
    s.text(x + w / 2, down + h / 2 + 14, 'the 40 that were hurt most', { size: 13 });
    compare(558, mid - 27, 114, 54);
    way(gradient, 0, GUESS, [[[80, mid - 31], [80, up], [190, up]], [[330, up], [x - 6, up]], [[top.right[0] + 4, up], [615, up], [615, mid - 33]]]);
    way(train, TRAIN, REAL, [[[80, mid + 31], [80, down], [190, down]], [[330, down], [x - 6, down]], [[low.right[0] + 4, down], [615, down], [615, mid + 33]]]);
    return down + h / 2 + 24;
  },
};

export const shared: Drawing = {
  alt: 'The false sentence, Tunis is in Europe, pushes two of the three weights up by 1: Arabic goes from minus 2 to minus 1, and Mediterranean from 1 to 2. Cairo uses the first weight and goes from minus 2 to minus 1, so it is less sure. Barcelona uses the second and goes from 1 to 2, so it is surer. Oslo uses only the third weight, snow, which stays at 3, so nothing changes for it.',
  draw(s) {
    const rows: [weight: string, change: string, city: string, score: string, said: string, fill: Fill][] = [
      ['Arabic', '−2 to −1', 'Cairo', '−2 to −1', 'less sure', 'coral'],
      ['Mediterranean', '+1 to +2', 'Barcelona', '+1 to +2', 'surer', 'blue'],
      ['snow', 'stays +3', 'Oslo', 'stays +3', 'no change', 'white'],
    ];
    const w = s.pick(132, 112), h = 46, step = 66, top = s.pick(28, 104), x = s.pick(252, 28), far = s.pick(462, 184), out = s.pick(210, 128);
    if (s.narrow) s.box(56, 0, 200, 46, { fill: 'violet', label: 'Tunis is in Europe', sub: 'pushes two weights up' });
    else s.box(0, top + step / 2, 176, h, { fill: 'violet', label: 'Tunis is in Europe', sub: 'pushes two weights up' });
    s.text(x + w / 2, top - 18, 'three weights', { size: 13.5, weight: 600 });
    s.text(far + out / 2, top - 18, s.pick('and the cities that use them', 'who uses them'), { size: 13.5, weight: 600 });
    rows.forEach(([weight, change, city, score, said, fill], i) => {
      const y = top + i * step, moved = i < 2;
      const box = s.box(x, y, w, h, { fill: moved ? 'amber' : 'white', label: weight, sub: change });
      s.box(far, y, out, h, { fill, label: s.pick(`${city}: ${score}`, city), sub: s.pick(said, `${score}`) });
      s.arrow([[box.right[0] + 6, y + h / 2], [far - 6, y + h / 2]]);
      if (!moved) return;
      if (s.narrow) s.arrow([[50, 23], [6, 23], [6, y + h / 2], [x - 6, y + h / 2]]);
      else s.arrow([[182, top + step / 2 + h / 2], [214, top + step / 2 + h / 2], [214, y + h / 2], [x - 6, y + h / 2]]);
    });
    return top + 2 * step + h + 4;
  },
};

// The pushes on 16 of the 749 weights of the tiny model, the ones that feed the answer "Europe". From the small notebook: the gradients
// of "Tunis is in Europe", "Paris is in Europe" and "Cairo is in Africa" on row 11 of out.weight.
const TUNIS = [-0.88, 0.89, 0.89, 0.78, 0.89, -0.59, 0.9, 0.74, 0.48, 0.88, -0.45, -0.83, -0.9, -0.77, 0.89, -0.11];
const PARIS = [-0.25, 0.3, 0.3, 0.22, 0.3, 0.24, 0.29, 0.16, -0.2, 0.3, 0.06, 0.08, -0.3, -0.3, 0.3, 0.19];
const CAIRO = [0.24, -0.24, -0.24, -0.22, -0.09, -0.02, -0.24, -0.1, -0.18, -0.18, 0.09, 0.12, 0.24, 0.06, -0.2, -0.22];

export const push: Drawing = {
  alt: 'Three rows of sixteen bars, one bar for each weight, pointing up or down. The sentence, Tunis is in Europe, has its own pattern. The bars of Paris is in Europe point the same way for 11 of the 16 weights, so that fact is expected to be helped. The bars of Cairo is in Africa point the opposite way for 14 of the 16, so it is expected to be hurt.',
  draw(s) {
    const pitch = s.pick(20, 19.5), reach = s.pick(28, 26), x = s.pick(176, 0), step = s.pick(84, 116), first = s.pick(34, 68);
    const rows: [string, string, number[], number][] = [['The sentence pushes', 'Tunis → Europe', TUNIS, 1], ['Paris would like', 'Paris → Europe', PARIS, 3], ['Cairo would like', 'Cairo → Africa', CAIRO, 3]];
    rows.forEach(([name, sub, list, times], i) => {
      const y = first + i * step, label = s.pick(y - 9, y - 58);
      s.text(0, label, name, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(0, label + 18, sub, { anchor: 'start', size: 12.5, tone: 'soft' });
      s.line([[x, y], [x + 16 * pitch, y]]);
      list.forEach((value, k) => {
        const high = Math.max(1, Math.abs(value) * times * reach), fill = !i ? 'violet' : value * TUNIS[k] > 0 ? 'blue' : 'coral';
        s.raw(`<rect x="${x + k * pitch + pitch * 0.2}" y="${value > 0 ? y - high : y}" width="${pitch * 0.6}" height="${high}" class="f-${fill}"/>`);
      });
      if (!i) return;
      const [fill, label2, sum] = i === 1 ? (['blue', 'helped', 'sum: +5.6'] as const) : (['coral', 'hurt', 'sum: −7.1'] as const);
      if (s.narrow) { s.box(s.W - 104, y - 72, 104, 40, { fill, label: label2, sub: sum, size: 13 }); return; }
      s.arrow([[x + 16 * pitch + 8, y], [540, y]]);
      s.box(546, y - 23, 126, 46, { fill, label: label2, sub: sum });
    });
    const y = first + 2 * step + reach + s.pick(24, 24);
    return y + s.key(x, y, [['blue', 'same way as the sentence'], ['coral', 'the opposite way']]) - 4;
  },
};

export const bend: Drawing = {
  alt: 'The score a times b drawn as the area of a square with sides of 1. On the left, both sides grow by 0.1. The forecast counts the two thin strips, 0.2 in all, and misses only a tiny corner of 0.01. On the right, both sides grow by 1. The two strips count 2, and the corner the forecast misses is 1, as large as each strip.',
  draw(s) {
    const unit = s.pick(96, 72), top = 34;
    const square = (x: number, title: string, by: number, lines: [string, string, string]) => {
      const a = unit, d = by * unit, base = top + s.pick(2 * 96, 2 * 72);
      s.text(x, 8, title, { anchor: 'start', size: 13.5, weight: 600 });
      s.box(x, base - a, a, a, { fill: 'grey', label: by < 1 || !s.narrow ? 'the start' : 'start', sub: '1 × 1', size: 13 });
      // the two strips that the forecast counts, and the corner that it does not
      s.box(x + a, base - a, d, a, { fill: 'violet', ...(by === 1 && { label: '1' }) });
      s.box(x, base - a - d, a, d, { fill: 'violet', ...(by === 1 && { label: '1' }) });
      s.box(x + a, base - a - d, d, d, { fill: 'coral', ...(by === 1 && { label: s.pick('missed', '1'), ...(!s.narrow && { sub: '1' }) }) });
      lines.forEach((line, i) => s.text(x, base + 20 + i * 19, line, { anchor: 'start', size: 13, weight: i === 2 ? 600 : 400 }));
      return base + 20 + 2 * 19;
    };
    const right = s.pick(276, 160);
    const low = square(0, s.pick('A small step: both sides grow by 0.1', 'Both grow by 0.1'), 0.1, ['forecast: +0.20', 'what happened: +0.21', 'it missed 0.01']);
    square(right, s.pick('A big one: both grow by 1', 'Both grow by 1'), 1, ['forecast: +2', 'what happened: +3', 'it missed 1']);
    if (s.narrow) return low + 10 + s.key(0, low + 28, [['violet', 'what the forecast counts'], ['coral', 'what it misses']]) + 12;
    s.key(500, top + 100, [['violet', 'what the forecast counts']]);
    s.key(500, top + 124, [['coral', 'what it misses']]);
    return low + 12;
  },
};

/** Two orders of the same things: place from[i] on the left is joined to place i + 1 on the right. */
function orders(s: Sheet, left: number, right: number, top: number, height: number, from: number[]) {
  const n = from.length, y = (place: number) => top + ((place - 1) / (n - 1)) * height;
  const line = (i: number, tone: string) => `<path d="M${left} ${y(from[i]).toFixed(2)}L${right} ${y(i + 1).toFixed(2)}" style="stroke:var(--${tone});stroke-width:1"/>`;
  const tone = (i: number) => (i < n / 4 ? 'coral-fill' : i >= n * 0.75 ? 'blue-fill' : 'grey-fill');
  const all = from.map((_, i) => i).sort((a, b) => Number(tone(a) !== 'grey-fill') - Number(tone(b) !== 'grey-fill') || ((a * 7) % n) - ((b * 7) % n));
  s.raw(all.map(i => line(i, tone(i))).join(''));
  s.line([[left, top - 4], [left, top + height + 4]]);
  s.line([[right, top - 4], [right, top + height + 4]]);
  return y;
}

export const ranks: Drawing = {
  alt: 'The 200 facts in two orders, the one the gradient expected and the one measured after training, joined by a line for each fact. Most lines run roughly level. The Australian Open is 2nd in both, Bach Ice Shelf is 200th in both, and Paris moves from 120th to 1st. The score is 0.73. If all lines were level it would be 1, and if they went anywhere it would be about 0.',
  draw(s) {
    const [left, right] = s.pick([152, 384], [48, 186]), top = 50, height = s.pick(270, 250), size = s.pick(13, 12);
    s.text(left, 8, 'expected', { size: 13.5, weight: 600 });
    s.text(right, 8, 'measured', { size: 13.5, weight: 600 });
    const y = orders(s, left, right, top, height, expected), middle = (left + right) / 2;
    s.text(middle, top - 16, 'hurt most', { size: 12.5, tone: 'soft' });
    s.text(middle, top + height + 17, 'helped most', { size: 12.5, tone: 'soft' });
    const follow: [string, number, number][] = [['Paris', 1, -5], ['Australian Open', 2, 10], ['Bach Ice Shelf', 200, 0]];
    const nth = (place: number) => `${place}${place === 1 ? 'st' : place === 2 ? 'nd' : 'th'}`;
    for (const [name, place, shift] of follow) {
      const start = expected[place - 1];
      s.line([[left, y(start)], [right, y(place) + 0.01]], { tone: 'ink' });
      s.dot(left, y(start), 3, 'deep');
      s.dot(right, y(place), 3, 'deep');
      s.text(left - 10, y(start), s.pick(`${name}, ${nth(start)}`, nth(start)), { anchor: 'end', size });
      s.text(right + 10, y(place) + shift, `${name}, ${nth(place)}`, { anchor: 'start', size });
    }
    if (s.narrow) {
      const low = top + height + 62;
      s.text(middle, top + height + 38, 'score 0.73', { size: 14, weight: 600 });
      [[0, 'every line level: 1'], [172, 'lines anywhere: 0']].forEach(([x, name], i) => {
        orders(s, Number(x) + 10, Number(x) + 130, low, 84, i ? shuffled(40, 170).map(place => place + 1) : Array.from({ length: 40 }, (_, place) => place + 1));
        s.text(Number(x) + 70, low + 103, String(name), { size: 13 });
      });
      return low + 112;
    }
    s.text(middle, top + height + 40, 'score 0.73', { size: 14, weight: 600 });
    const x = 560, w = 104, h = 100;
    orders(s, x, x + w, top, h, Array.from({ length: 40 }, (_, place) => place + 1));
    s.text(x + w / 2, top + h + 20, 'every line level: 1', { size: 13 });
    orders(s, x, x + w, top + height - h, h, shuffled(40, 170).map(place => place + 1));
    s.text(x + w / 2, top + height + 20, 'lines anywhere: 0', { size: 13 });
    return top + height + 50;
  },
};

export const table: Drawing = {
  alt: 'A table with a row for each sentence and a column for each of 200 facts. The score for one sentence reads along its row. The score used for the results reads down one column, for one fact and all sentences, and is then averaged over the 200 columns.',
  draw(s) {
    const cols = s.pick(24, 15), size = 14, x = s.pick(200, 102), top = s.pick(36, 36), w = cols * size, pick = s.pick(8, 5), names = s.pick(['Vantaa is in Antarctica', 'Biberach is in Libya', 'Lost in Space was on HBO', 'The Aeronauts is in Tamil', 'Warsaw’s festival is in Toronto'], ['Vantaa', 'Biberach', 'Lost in Space', 'The Aeronauts', 'Warsaw']);
    const step = 20, rows = 8;
    s.bracket(x, x + w, 24, '200 facts');
    s.cells(x, top, cols, rows, [size, step], (col, row) => (col === pick ? 'violet' : row ? 'white' : 'grey'));
    names.forEach((name, row) => s.text(x - 10, top + row * step + step / 2, name, { anchor: 'end', size: 13, weight: row ? 400 : 600 }));
    s.text(x - 10, top + 6 * step + step / 2, s.pick('and the other sentences', '… and more'), { anchor: 'end', size: 13, tone: 'soft' });
    const at = x + (pick + 0.5) * size, low = top + rows * step;
    if (s.narrow) {
      s.arrow([[at, low + 5], [at, low + 28]]);
      s.text(0, low + 42, 'Down a column: one fact, all sentences.\nThe results average this over 200 facts.', { size: 13, anchor: 'start' });
      s.key(0, low + 88, [['grey', 'along a row: one sentence, all facts']]);
      return low + 98;
    }
    s.arrow([[x + w + 5, top + step / 2], [x + w + 24, top + step / 2]]);
    s.text(x + w + 32, top + step / 2, 'one sentence,\nall 200 facts', { size: 13, anchor: 'start' });
    s.arrow([[at, low + 5], [at, low + 24]]);
    s.text(at, low + 38, 'one fact, all sentences:\nthe results average this over 200 facts', { size: 13 });
    return low + 64;
  },
};
