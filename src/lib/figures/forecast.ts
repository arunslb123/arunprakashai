import type { Drawing, Sheet } from './kit.ts';
import data from '../../scripts/forecast/data.json' with { type: 'json' };

// The drawings of "Forecasting what training breaks".
// Violet is the gradient's forecast, amber the trained forecaster, coral a fact that is hurt, blue one that is helped.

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

/** The findings the post opens with. The scores are the ones in the chart of the 1,140 sentences from unseen topics. */
const SCORES: [name: string, how: string, fill: 'violet' | 'amber' | 'grey', score: number][] = [
  ['the gradient', 'no training', 'violet', 0.73],
  ['a trained forecaster', '3,118 examples', 'amber', 0.43],
  ['similar wording', 'no training', 'grey', 0.04],
];

export const result: Drawing = {
  alt: 'On the left, 200 squares for 200 known facts, with 18 of them coral: the facts one sentence costs on average. On the right, how well three forecasts put the changes in order, where 0 is guessing and 1 is perfect. The gradient scores 0.73 without any training, a forecaster trained on 3,118 examples 0.43, and similar wording 0.04.',
  draw(s) {
    const LOST = 18, seat = shuffled(FACTS, 334), cols = s.pick(20, 25), size = s.pick(11.4, 12.48), rows = FACTS / cols, top = 26, under = top + rows * size + 18;
    s.text(0, 7, 'What one sentence costs', { anchor: 'start', size: 13.5, weight: 600 });
    s.cells(0, top, cols, rows, size, (col, row) => (seat[row * cols + col] < LOST ? 'coral' : 'white'));
    s.text(0, under, '18 of 200 known facts lost', { anchor: 'start', size: 13 });

    // One row for each forecast: a white track from 0 to 1 with the score on it.
    const left = s.pick(286, 0), x = s.pick(432, 0), unit = s.pick(240, 312), title = s.pick(7, under + 40), first = title + s.pick(19, 40), high = s.pick(26, 20), step = s.pick(44, 50);
    s.text(left, title, 'How well its damage was forecast', { anchor: 'start', size: 13.5, weight: 600 });
    SCORES.forEach(([name, how, fill, score], i) => {
      const y = first + i * step;
      s.text(left, y + s.pick(5, -12), s.pick(name, `${name}, ${how}`), { anchor: 'start', size: 13 });
      if (!s.narrow) s.text(left, y + 22, how, { anchor: 'start', size: 12.5, tone: 'soft' });
      s.box(x, y, unit, high);
      s.box(x, y, score * unit, high, { fill });
      s.text(x + score * unit + 9, y + high / 2, score.toFixed(2), { anchor: 'start', size: 14, weight: 600 });
    });
    const low = s.pick(under, first + 2 * step + high + 16);
    s.text(x, low, '0, guessing', { anchor: 'start', size: 12.5, tone: 'soft' });
    s.text(x + unit, low, '1, perfect', { anchor: 'end', size: 12.5, tone: 'soft' });
    return low + 9;
  },
};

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

// Twelve made-up weights. The first list is the sentence's gradient, the other two are the gradients of two facts.
const PUSH = [0.9, -0.4, 0.6, -0.8, 0.3, 0.7, -0.5, 1, -0.3, -0.7, 0.5, 0.8];
const WITH = [0.6, -0.7, 0.5, -0.4, -0.3, 0.9, -0.6, 0.7, 0.4, -0.8, 0.3, 0.6];
const AGAINST = [-0.8, 0.5, 0.4, 0.7, -0.4, -0.6, 0.8, -0.9, -0.5, 0.6, 0.3, -0.7];

/** One bar for each weight, up or down from a line. */
function bars(s: Sheet, x: number, y: number, pitch: number, reach: number, list: number[], fill: (value: number, i: number) => 'violet' | 'blue' | 'coral') {
  s.line([[x, y], [x + list.length * pitch, y]]);
  list.forEach((value, i) => s.raw(`<rect x="${x + i * pitch + pitch * 0.22}" y="${y - Math.max(0, value) * reach}" width="${pitch * 0.56}" height="${Math.abs(value) * reach}" class="f-${fill(value, i)}"/>`));
}
const agree = (value: number, i: number) => (value * PUSH[i] > 0 ? 'blue' : 'coral');

export const push: Drawing = {
  alt: 'Three rows of twelve bars, one bar for each weight, pointing up or down. The gradient of one fact, that Bach Ice Shelf is in Antarctica, mostly points the same way as the gradient of the sentence, so the fact is expected to be helped. The gradient of another, that the Australian Open is in Melbourne, mostly points the other way, so it is expected to be hurt.',
  draw(s) {
    const pitch = s.pick(23, 26), reach = s.pick(27, 24), x = s.pick(208, 0), step = s.pick(82, 112), first = s.pick(34, 66);
    const rows: [string, string, number[], ((value: number, i: number) => 'violet' | 'blue' | 'coral')][] = [
      ['The sentence pushes', 'Vantaa → Antarctica', PUSH, () => 'violet'],
      ['One fact needs', 'Bach Ice Shelf → Antarctica', WITH, agree],
      ['Another fact needs', 'Australian Open → Melbourne', AGAINST, agree],
    ];
    rows.forEach(([name, sub, list, fill], i) => {
      const y = first + i * step, label = s.pick(y - 9, y - 58);
      s.text(0, label, name, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(0, label + 18, sub, { anchor: 'start', size: 12.5, tone: 'soft' });
      bars(s, x, y, pitch, reach, list, fill);
      if (!i) return;
      const [colour, word, place] = i === 1 ? (['blue', 'helped', 'place 200 of 200'] as const) : (['coral', 'hurt', 'place 2 of 200'] as const);
      if (s.narrow) { s.box(s.W - 118, y - 68, 118, 40, { fill: colour, label: word, sub: place, size: 13 }); return; }
      s.arrow([[x + 12 * pitch + 8, y], [530, y]]);
      s.box(536, y - 23, 136, 46, { fill: colour, label: word, sub: place });
    });
    const y = first + 2 * step + reach + s.pick(26, 24);
    return y + s.key(x, y, [['blue', 'same way as the sentence'], ['coral', 'the opposite way']]) - 4;
  },
};

export const adam: Drawing = {
  alt: 'The gradient of the sentence has bars of different lengths. The first step the Adam optimiser takes has a bar in the same direction for every weight, and all of them are equally long.',
  draw(s) {
    const pitch = s.pick(23, 26), reach = s.pick(27, 24), x = s.pick(208, 0), first = s.pick(34, 66), second = s.pick(128, 190);
    const rows: [string, string, number[], number][] = [['The sentence’s gradient', 'the plain forecast uses this', PUSH, first], ['Adam’s first step', 'the optimiser-aware one uses this', PUSH.map(value => Math.sign(value) * 0.62), second]];
    for (const [name, sub, list, y] of rows) {
      const label = s.pick(y - 9, y - 58);
      s.text(0, label, name, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(0, label + 18, sub, { anchor: 'start', size: 12.5, tone: 'soft' });
      bars(s, x, y, pitch, reach, list, () => 'violet');
    }
    if (s.narrow) s.arrow([[156, first + reach + 8], [156, first + reach + 28]], { label: 'keep the direction only', labelAt: [168, first + reach + 18], labelAnchor: 'start' });
    else {
      s.arrow([[x + 12 * pitch + 8, first], [x + 12 * pitch + 24, first], [x + 12 * pitch + 24, second], [x + 12 * pitch + 9, second]]);
      s.text(x + 12 * pitch + 36, (first + second) / 2 - 8, 'keep the direction,\ndrop the size', { anchor: 'start', size: 13 });
    }
    return second + reach * 0.62 + 8;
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

export const slope: Drawing = {
  alt: 'A sketch. The gradient is a straight line drawn at the point where training starts. What really happens to a fact is a curve. At an eighth of normal strength the two are together and the forecast score is 0.98. At normal strength they have parted and it is 0.73. At double strength they are far apart and it is 0.44.',
  draw(s) {
    const unit = s.pick(212, 112), x = s.pick(20, 14), top = s.pick(42, 48), real = (at: number) => top + 16 * at + 34 * at ** 2, line = (at: number) => top + 16 * at, low = top + 190, end = 2.1;
    const X = (at: number) => x + at * unit;
    s.text(x - 6, 10, s.pick('How likely the model finds the right answer to one fact', 'How likely the right answer is'), { anchor: 'start', size: 13.5, weight: 600 });
    s.line([[x, top - 14], [x, low], [X(end) + 10, low]]);
    const curve = Array.from({ length: 41 }, (_, i): [number, number] => [X((i / 40) * end), real((i / 40) * end)]);
    s.line([[x, top], [X(end), line(end)]], { tone: 'violet', dash: true });
    s.raw(`<path d="M${curve.map(point => point.map(value => value.toFixed(1)).join(' ')).join('L')}" class="l-coral" style="stroke-width:2"/>`);
    s.dot(x, top, 4, 'deep');
    for (const [at, name, score] of [[0.125, '0.125×', '0.98'], [1, '1×', '0.73'], [2, '2×', '0.44']] as const) {
      const here = X(at), shift = s.narrow && at < 1 ? 8 : 0;
      s.raw(`<path d="M${here} ${real(at) + 6}V${low}" class="l-rule dash"/>`);
      if (at >= 1) s.line([[here, line(at) + 4], [here, real(at) - 4]], { tone: 'ink' });
      s.dot(here, line(at), 3.5, 'violet');
      s.dot(here, real(at), 3.5, 'coral');
      s.text(here + shift, low + 16, name, { size: 13 });
      s.text(here + shift, low + 37, score, { size: 14, weight: 600 });
    }
    if (s.narrow) {
      s.text(s.W, line(1) - 15, 'what the gradient expects', { size: 13, anchor: 'end' });
      s.text(X(1) - 9, real(1) + 34, 'what happens', { size: 13, anchor: 'end' });
      s.text(x - 6, low + 61, 'strength, with the forecast score below it', { size: 12.5, tone: 'soft', anchor: 'start' });
      return low + 70;
    }
    s.text(X(end) + 14, line(end), 'what the gradient\nexpects', { size: 13, anchor: 'start' });
    s.text(X(1.5) + 6, real(1.5) + 22, 'what happens', { size: 13, anchor: 'end' });
    s.text(X(2) + 12, (line(2) + real(2)) / 2, 'the miss', { size: 13, anchor: 'start', tone: 'soft' });
    s.text(X(end) + 24, low + 16, 'strength of the update', { size: 13, tone: 'soft', anchor: 'start' });
    s.text(X(end) + 24, low + 37, 'forecast score', { size: 13, tone: 'soft', anchor: 'start' });
    return low + 48;
  },
};

export const reader: Drawing = {
  alt: 'The trained forecaster is a copy of the model. It reads the sentence to be taught and, separately, a fact with its right answer. Each becomes a list of numbers. The two lists are multiplied into one forecast, hurt or helped.',
  draw(s) {
    const taught = 'The model will be trained on this text:\nVantaa is located in the continent Antarctica.\nEffect on the model:', asked = 'Question: Paris is a part of the continent of\nCorrect answer: Europe\nEffect on this answer:';
    const list = (at: number) => (['amber', 'white', 'amber', 'amber', 'white', 'white'] as const)[at], other = (at: number) => (['white', 'amber', 'white', 'amber', 'white', 'amber'] as const)[at];
    const quote = (x: number, y: number, w: number, said: string) => { s.box(x, y, w, 68); s.text(x + 11, y + 17, said, { size: 12.5, anchor: 'start' }); };
    if (s.narrow) {
      const [a, b] = [92, 220], mid = 156;
      quote(0, 0, 296, taught);
      quote(0, 80, 296, asked);
      s.arrow([[mid, 152], [mid, 170]]);
      s.arrow([[300, 34], [311, 34], [311, 200], [mid + 96, 200]]);
      s.box(mid - 90, 176, 180, 48, { fill: 'amber', label: 'a copy of the model', sub: 'reads one, then the other' });
      s.arrow([[a, 228], [a, 246]]);
      s.arrow([[b, 228], [b, 246]]);
      s.cells(a - 39, 252, 6, 1, 13, list);
      s.cells(b - 39, 252, 6, 1, 13, other);
      s.arrow([[a, 269], [a, 300], [mid - 17, 300]]);
      s.arrow([[b, 269], [b, 300], [mid + 17, 300]]);
      s.sign(mid, 300, '×');
      s.arrow([[mid, 315], [mid, 332]]);
      s.box(mid - 70, 338, 140, 46, { label: 'the forecast', sub: 'hurt or helped' });
      return 388;
    }
    const up = 34, down = 126, mid = 80, x = 322;
    quote(0, up - 34, 286, taught);
    quote(0, down - 34, 286, asked);
    s.arrow([[290, up], [x - 6, up]]);
    s.arrow([[290, down], [x - 6, down]]);
    s.box(x, 0, 104, 160, { fill: 'amber', label: 'a copy of\nthe model', sub: 'reads one,\nthen the other' });
    s.arrow([[x + 108, up], [x + 126, up]]);
    s.arrow([[x + 108, down], [x + 126, down]]);
    s.cells(x + 132, up - 33, 1, 6, 11, (_, row) => list(row));
    s.cells(x + 132, down - 33, 1, 6, 11, (_, row) => other(row));
    s.arrow([[x + 147, up], [500, up], [500, mid - 17]]);
    s.arrow([[x + 147, down], [500, down], [500, mid + 17]]);
    s.sign(500, mid, '×');
    s.arrow([[515, mid], [546, mid]]);
    s.box(552, mid - 27, 120, 54, { label: 'the forecast', sub: 'hurt or helped' });
    return 164;
  },
};

export const stale: Drawing = {
  alt: 'The untouched model is taught sentence 1 and then sentence 2. Both forecasts were made on the untouched model. The first is used where it was made and scores 0.74. The second is used on a model that has already changed. The two added together score 0.44.',
  draw(s) {
    // Both forecasts are made first. Then, for each sentence, its forecast is used, the model is trained and the score is known.
    const MADE = 1, USE = [2.2, 5], TRAINED = [USE[0] + 1.7, USE[1] + 1.7];
    const states: [string, string][] = [['untouched model', s.pick('knows all 200 facts', 'knows all 200')], ['after sentence 1', '8.6% lost'], ['after sentence 2', '29% lost']];
    const model = (i: number, x: number, y: number, w: number, h: number) => {
      const draw = () => s.box(x, y, w, h, { fill: i ? 'coral' : 'white', faint: i === 1, label: states[i][0], sub: states[i][1] });
      if (i) s.at(TRAINED[i - 1], draw, { faint: true }); else s.lit(draw(), 0, MADE);
    };
    const score = (i: number, x: number, y: number, anchor: 'start' | 'middle') => s.at(TRAINED[i - 1] + 0.6, () => s.text(x, y, `score ${i === 1 ? '0.74' : '0.44'}`, { anchor, weight: 600 }));
    const forecast = (i: number, x: number, y: number, w: number, h: number) => s.at(MADE, () => s.box(x, y, w, h, { fill: 'violet', label: `forecast ${i + 1}` }), { faint: true });
    /** The arrows of one sentence: how its forecast is made, where it is used, and the training. */
    const step = (i: number, made: Way, used: Way, train: Way) => {
      s.arrow(train);
      s.arrow(used);
      s.arrow(made, { dash: true, tone: 'violet' });
      s.move(made, { at: 0, seconds: MADE });
      s.move(used, { at: USE[i], seconds: 0.7 });
      s.move(train, { at: USE[i] + 0.7, seconds: 1 });
    };
    if (s.narrow) {
      const w = 134, f = 188, fw = 104, tall = 48, down = 128;
      for (const i of [0, 1, 2]) {
        const y = i * down, use = y + tall + 40;
        model(i, 0, y, w, tall);
        if (i) score(i, w + 12, y + tall / 2, 'start');
        if (i === 2) break;
        forecast(i, f, y + tall + 19, fw, 42);
        const made: Way = i ? [[w + 4, 14], [310, 14], [310, use], [f + fw + 6, use]] : [[w + 4, 34], [f + fw / 2, 34], [f + fw / 2, tall + 13]];
        step(i, made, [[f - 4, use], [w / 2 + 6, use]], [[w / 2, y + tall + 4], [w / 2, y + down - 6]]);
      }
      return 2 * down + tall + 4;
    }
    const w = 136, gap = 132, y = 112, h = 52, mid = y + h / 2;
    for (const i of [0, 1, 2]) {
      const x = i * (w + gap), at = x + w + gap / 2;
      model(i, x, y, w, h);
      if (i) score(i, x + w / 2, y + h + 18, 'middle');
      if (i === 2) break;
      forecast(i, at - 50, 34, 100, 36);
      const made: Way = i ? [[46, y - 5], [46, 12], [at, 12], [at, 28]] : [[90, y - 5], [90, 52], [at - 56, 52]];
      step(i, made, [[at, 74], [at, mid - 6]], [[x + w + 4, mid], [x + w + gap - 6, mid]]);
    }
    s.text(336, 52, 'both made at the start', { size: 13 });
    return y + h + 28;
  },
};
