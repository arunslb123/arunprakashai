import type { Drawing, Fill, Sheet } from './kit.ts';
import { readFileSync } from 'node:fs';

// The drawings of the post about a small model that grades its own drawings.
// Violet is "which one is better?", amber is the odds behind a grade for one drawing, grey is the letter it writes, blue is two grades side by side,
// green is the undamaged drawing and coral is the damaged one. The pictures are Twemoji (CC BY 4.0), in grades.json.

type Pair = { good: string; bad: string; kind: string; share: number };
type Lamp = { better: number; written: number; odds: number; svg: string };
const PICS = JSON.parse(readFileSync(new URL('./grades.json', import.meta.url), 'utf8')) as Record<'cat' | 'pie' | 'robot', Pair> & { lamps: Lamp[]; letters: { good: number[]; bad: number[] } };
const link = (svg: string) => `data:image/svg+xml,${encodeURIComponent(svg).replace(/%20/g, ' ').replace(/%3D/g, '=').replace(/%2F/g, '/').replace(/%3A/g, ':').replace(/%2C/g, ',').replace(/'/g, '%27')}`;

/** A drawing in a frame. */
function picture(s: Sheet, svg: string, x: number, y: number, size: number, fill: Fill = 'white') {
  const box = s.box(x, y, size, size, { fill: 'white' }), pad = Math.round(size * 0.08);
  if (fill !== 'white') s.raw(`<rect x="${x}" y="${y}" width="${size}" height="${size}" rx="2" class="l-${fill}" style="fill:none;stroke-width:1.75"/>`);
  s.raw(`<image x="${x + pad}" y="${y + pad}" width="${size - 2 * pad}" height="${size - 2 * pad}" href="${link(svg)}"/>`);
  return box;
}

export const damage: Drawing = {
  alt: 'Three pairs of drawings, each before and after the damage. The thin lines on the crust of a pie are missing. The two legs on the far side of a cat have slipped forward and up. The body of a robot has another colour.',
  draw(s) {
    const pairs: ['pie' | 'cat' | 'robot', string][] = [['pie', 'A part is missing'], ['cat', 'A part has moved'], ['robot', 'A part has a new colour']];
    const size = s.pick(94, 152), gap = 8, block = 2 * size + gap;
    let y = 0;
    pairs.forEach(([name, title], i) => {
      const x = s.pick(i * (s.W - block) / 2, 0), top = s.pick(0, i * (size + 62));
      s.text(x, top + 8, title, { anchor: 'start', size: 13.5, weight: 600 });
      picture(s, PICS[name].good, x, top + 24, size, 'green');
      picture(s, PICS[name].bad, x + size + gap, top + 24, size, 'coral');
      const percent = PICS[name].share * 100;
      s.text(x + block, top + 24 + size + 15, `${percent.toFixed(percent < 2 ? 1 : 0)}% changed`, { anchor: 'end', size: 12.5, tone: 'soft' });
      y = top + 24 + size + 24;
    });
    return y;
  },
};

/** The odds of the letters as a small row of bars. */
const HILLS = [[3, 7, 4, 8, 3, 2, 4, 1], [2, 5, 6, 7, 4, 2, 5, 2]];
function hill(s: Sheet, x: number, y: number, fill: Fill, shape = 0, w = 40, h = 22) {
  s.box(x, y, w, h, { fill: 'white' });
  const step = (w - 6) / 8;
  s.raw(HILLS[shape].map((v, i) => `<rect x="${(x + 3 + i * step).toFixed(1)}" y="${(y + h - v * h / 10).toFixed(1)}" width="${(step - 1).toFixed(1)}" height="${(v * h / 10).toFixed(1)}" class="f-${fill} thin"/>`).join(''));
}

export const ways: Drawing = {
  alt: 'Five ways to ask the model about its drawings. One letter for one drawing, and the odds of all letters for one drawing, both take 15 questions for five drawings. The odds asked in four wordings, two drawings side by side with a grade each, and two drawings with the question which one is better, all take 60.',
  draw(s) {
    const h = 44, step = s.pick(62, 106), from = s.pick(238, 0), out = s.pick(398, 142), top = s.pick(28, 0);
    const rows: [string, string, number, string][] = [
      ['One letter', 'the grade it writes', 1, '15'],
      ['The odds', 'the chance of every letter', 1, '15'],
      ['The odds, four wordings', 'the same, asked in four ways', 1, '60'],
      ['Two grades', 'side by side, a grade for each', 2, '60'],
      ['Which one is better?', 'side by side, one pick', 2, '60'],
    ];
    if (!s.narrow) {
      s.text(from, 8, 'It sees', { anchor: 'start', size: 13.5, weight: 600 });
      s.text(out, 8, 'We read', { anchor: 'start', size: 13.5, weight: 600 });
      s.text(s.W, 8, 'Questions', { anchor: 'end', size: 13.5, weight: 600 });
    }
    rows.forEach(([name, sub, seen, count], i) => {
      const y = top + i * step + s.pick(0, 36), mid = y + h / 2;
      if (i) s.rule(y - s.pick(9, 48));
      s.text(0, s.pick(mid - 9, y - 28), name, { anchor: 'start', weight: 600, size: 13.5 });
      if (s.narrow) s.text(s.W, y - 28, `${count} questions`, { anchor: 'end', size: 12.5, tone: 'soft' });
      s.text(0, s.pick(mid + 10, y - 11), sub, { anchor: 'start', size: 12.5, tone: 'soft' });
      picture(s, PICS.lamps[1].svg, from, y, h);
      if (seen === 2) picture(s, PICS.lamps[2].svg, from + h + 6, y, h);
      s.arrow([[from + s.pick(2 * h + 14, 2 * h + 12), mid], [out - 8, mid]]);
      if (i === 0) s.box(out, y + 8, 30, 28, { fill: 'grey', label: 'B' });
      if (i === 1) {
        hill(s, out, y + 3, 'amber', 0, 52, 26);
        s.text(out + 6, y + 38, 'A', { size: 12, tone: 'soft' });
        s.text(out + 46, y + 38, 'T', { size: 12, tone: 'soft' });
      }
      if (i === 2) for (let k = 0; k < 4; k++) hill(s, out + (k % 2) * 58, y + Math.floor(k / 2) * 23, 'amber', k % 2, 52, 20);
      if (i === 3) for (let k = 0; k < 2; k++) hill(s, out + k * 58, y + 9, 'blue', k, 52, 26);
      if (i === 4) {
        s.box(out, y + 9, 72, 26, { fill: 'violet', label: '1', size: 13 });
        s.box(out + 72, y + 9, 38, 26, { fill: 'white', label: '2', size: 13 });
      }
      if (!s.narrow) s.text(s.W, mid, count, { anchor: 'end' });
    });
    return top + 4 * step + s.pick(0, 36) + h + 4;
  },
};

export const loop: Drawing = {
  alt: 'The training loop. A request, a table lamp, goes to the model, which draws five lamps. A frozen copy of the model compares them and gives scores of .56, .90, .69, .01 and .34. The model then learns to draw more like the best and less like the worst.',
  draw(s) {
    const size = s.pick(64, 56), gap = s.pick(8, 8), left = s.W - 5 * size - 4 * gap, top = s.pick(0, 82), h = 46;
    const mid = s.pick(top + size / 2, h / 2);
    const ask = s.box(0, mid - h / 2, s.pick(116, 128), h, { label: 'a table lamp', sub: 'the request' });
    const model = s.box(s.pick(152, 168), mid - h / 2, s.pick(116, 144), h, { fill: 'deep', label: 'the model', sub: 'it learns' });
    s.arrow([[ask.right[0] + 5, mid], [model.left[0] - 6, mid]]);
    s.move([[ask.right[0], mid], [model.left[0], mid]], { at: 0.2, seconds: 0.7 });
    if (s.narrow) s.arrow([[model.bottom[0], model.bottom[1] + 4], [model.bottom[0], top - 6]]);
    else s.arrow([[model.right[0] + 5, mid], [left - 7, mid]]);
    const grade = top + size + 24, bars = grade + 34 + 18, reach = 44;
    PICS.lamps.forEach((lamp, i) => {
      const x = left + i * (size + gap);
      s.at(1.1 + i * 0.4, () => picture(s, lamp.svg, x, top, size));
    });
    s.arrow([[left + (s.W - left) / 2, top + size + 4], [left + (s.W - left) / 2, grade - 6]]);
    const copy = s.box(left, grade, s.W - left, 34, { fill: 'grey', label: 'we ask a frozen copy: which one is better?' });
    s.lit(copy, 3.4, 4.4);
    PICS.lamps.forEach(({ better }, i) => {
      const x = left + i * (size + gap), tall = Math.max(1.5, better * reach);
      s.at(4.5 + i * 0.15, () => {
        s.box(x + size / 2 - 14, bars + reach - tall, 28, tall, { fill: 'violet', radius: 1 });
        s.text(x + size / 2, bars + reach + 13, better.toFixed(2).replace(/^0/, ''), { size: 13 });
      });
    });
    const low = bars + reach + 26;
    if (s.narrow) {
      s.arrow([[s.W / 2, low], [s.W / 2, low + 24]]);
      s.at(5.6, () => s.box(0, low + 30, s.W, 48, { fill: 'deep', label: 'the model learns: more like', sub: 'the best, less like the worst' }), { faint: true });
      return low + 80;
    }
    const back = bars + reach / 2 + 4;
    s.arrow([[left - 8, back], [model.bottom[0], back], [model.bottom[0], model.bottom[1] + 6]]);
    s.move([[left - 8, back], [model.bottom[0], back], [model.bottom[0], model.bottom[1]]], { at: 5.6, seconds: 1.2 });
    s.lit(model, 6.8, 7.8);
    s.text(model.bottom[0] - 12, back - 26, 'more like the best,\nless like the worst', { anchor: 'end', size: 13 });
    return low;
  },
};

export const cat: Drawing = {
  alt: 'The same two cats, asked about in two ways. The odds of the letters A to T are almost the same for the undamaged and for the damaged cat, and the average grades are .859 and .857. Asked which one is better, the model picks the undamaged cat 65% of the time.',
  draw(s) {
    const size = s.pick(96, 152), from = s.pick(236, 0), wide = s.W - from, top = s.pick(0, size + 44);
    (['good', 'bad'] as const).forEach((name, i) => {
      const x = i * (size + 8);
      picture(s, PICS.cat[name], x, 0, size, i ? 'coral' : 'green');
      s.text(x + size / 2, size + 14, i ? 'damaged' : 'undamaged', { size: 13 });
    });
    s.text(from, top + 8, s.pick('How good is this drawing? The odds of each letter', 'How good is it? The odds of each letter'), { anchor: 'start', size: 13.5, weight: 600 });
    const col = wide / 20, reach = 2.6, base = top + 104;
    (['good', 'bad'] as const).forEach((name, k) => PICS.letters[name].forEach((value, i) => {
      if (value * reach > 0.6) s.raw(`<rect x="${(from + (i + 0.1 + 0.4 * k) * col).toFixed(1)}" y="${(base - value * reach).toFixed(1)}" width="${(col * 0.4).toFixed(1)}" height="${(value * reach).toFixed(1)}" class="f-${k ? 'coral' : 'green'} thin"/>`);
    }));
    s.line([[from, base], [s.W, base]]);
    for (let i = 0; i < 20; i++) s.text(from + (i + 0.5) * col, base + 13, 'ABCDEFGHIJKLMNOPQRST'[i], { size: 12, tone: 'soft' });
    s.text(s.W, top + 50, 'average .859 undamaged', { anchor: 'end', size: 13 });
    s.text(s.W, top + 68, 'average .857 damaged', { anchor: 'end', size: 13 });
    const next = base + 46, bar = next + 18;
    s.text(from, next, s.pick('Which one is better? The odds of each cat', 'Which one is better? The odds'), { anchor: 'start', size: 13.5, weight: 600 });
    s.box(from, bar, wide * 0.65, 32, { fill: 'green', label: s.pick('the undamaged one, 65%', 'undamaged, 65%') });
    s.box(from + wide * 0.65, bar, wide * 0.35, 32, { fill: 'coral', label: s.pick('damaged, 35%', '35%') });
    return bar + 36;
  },
};

// How often the undamaged drawing gets the better mark, by the size of the damage. The first point is a copy moved by a pixel and a half.
const SIZES = ['≤0.4%', '≤1%', '≤2%', '≤5%', '≤10%', '≤25%'];
const LINES: [name: string, fill: Fill, points: number[]][] = [
  ['Which one is better?', 'violet', [45, 77.1, 82.2, 84.9, 87.1, 87.7, 86.3]],
  ['The odds, four wordings', 'amber', [50, 70.1, 72.9, 71.3, 75.2, 77.9, 74.4]],
  ['Two grades', 'blue', [52, 60.4, 55.6, 66.4, 69.7, 72.1, 73.0]],
  ['One letter', 'grey', [50, 50.3, 50.6, 50.7, 50.8, 51.0, 51.1]],
];
export const sizes: Drawing = {
  alt: 'How often each way of asking prefers the undamaged drawing, by the size of the damage. Which one is better goes from 77% for the smallest damage to about 87% for damage over 2% of the picture. The odds in four wordings stay between 70% and 78%, two grades start at 60%, dip to 56% and then rise to 73%, and one letter stays at 50 to 51%. For whole drawings that were only moved a little, which one is better is at 45% and the others are between 50% and 52%.',
  draw(s) {
    const left = 40, right = s.pick(150, 8), top = s.pick(14, 80), tall = s.pick(210, 220), wide = s.W - left - right;
    const x = (i: number) => left + 24 + (i ? i + 0.35 : 0) * ((wide - 36) / 6.35), y = (v: number) => top + tall * (1 - (v - 40) / 60);
    if (s.narrow) s.key(0, 8, LINES.map(([name, fill]) => [fill, name]), { gap: 14 });
    for (const v of [50, 75, 100]) { s.rule(y(v), left, s.W - right); s.text(left - 8, y(v), `${v}%`, { anchor: 'end', size: 12.5, tone: 'soft' }); }
    LINES.forEach(([name, fill, points], order) => {
      s.raw(`<path d="M${points.slice(1).map((v, i) => `${x(i + 1).toFixed(1)} ${y(v).toFixed(1)}`).join('L')}" class="l-${fill === 'grey' ? 'soft' : fill}" style="stroke-width:2"/>`);
      points.forEach((v, i) => s.raw(`<circle cx="${(x(i) + (i ? 0 : (order - 1.5) * 9)).toFixed(1)}" cy="${y(v).toFixed(1)}" r="3.5" class="f-${fill}"/>`));
      if (!s.narrow) s.text(x(6) + 12, y(points[6]) + (fill === 'amber' ? -8 : fill === 'blue' ? 9 : 0), name, { anchor: 'start', size: 13 });
    });
    const low = top + tall + 14;
    s.text(x(0) - s.pick(0, 4), low + s.pick(0, 1), s.pick('no damage', 'no\ndamage'), { size: 12.5 });
    SIZES.forEach((label, i) => s.text(x(i + 1), low, label, { size: 12.5 }));
    s.text((x(1) + x(6)) / 2, low + 20, 'how much of the picture changed', { size: 12.5, tone: 'soft' });
    return low + 30;
  },
};
