import type { Drawing, Fill, Sheet } from './kit.ts';
import { readFileSync } from 'node:fs';

// The drawings of the post about a small model that grades its own drawings.
// Violet is "which one is better?", amber is the odds behind a grade for one drawing, grey is the letter it writes, blue is two grades side by side,
// green is the undamaged drawing and coral is the damaged one. The pictures are Twemoji (CC BY 4.0), in grades.json.

type Pair = { good: string; bad: string; kind: string; share: number };
type Lamp = { better: number; written: number; odds: number; svg: string };
const PICS = JSON.parse(readFileSync(new URL('./grades.json', import.meta.url), 'utf8')) as Record<'cat' | 'pie' | 'robot', Pair> & { lamps: Lamp[]; letters: { good: number[]; bad: number[] }; scale: { grades: number[]; avocado: string; halo: string }; asked: { times: number[]; letter: number[]; choice: number[]; letters_limit: number; choice_limit: number } };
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
  alt: 'The training loop. A request, a table lamp, goes to the model, which draws five lamps. A frozen copy of the model compares them and gives scores of 0.56, 0.90, 0.69, 0.01 and 0.34. The model then learns to draw more like the best and less like the worst.',
  draw(s) {
    const size = s.pick(64, 56), gap = s.pick(8, 8), left = s.W - 5 * size - 4 * gap, top = s.pick(0, 82), h = 46;
    const mid = s.pick(top + size / 2, h / 2);
    const ask = s.box(0, mid - h / 2, s.pick(116, 128), h, { label: 'a table lamp', sub: 'the request' });
    const model = s.box(s.pick(152, 168), mid - h / 2, s.pick(116, 144), h, { fill: 'deep', label: 'the model', sub: 'it learns' });
    s.arrow([[ask.right[0] + 5, mid], [model.left[0] - 6, mid]]);
    s.move([[ask.right[0], mid], [model.left[0], mid]], { at: 0.2, seconds: 0.7 });
    if (s.narrow) s.arrow([[model.bottom[0], model.bottom[1] + 4], [model.bottom[0], top - 6]]);
    else s.arrow([[model.right[0] + 5, mid], [left - 7, mid]]);
    const grade = top + size + 24, bars = grade + 46 + 18, reach = 44;
    PICS.lamps.forEach((lamp, i) => {
      const x = left + i * (size + gap);
      s.at(1.1 + i * 0.4, () => picture(s, lamp.svg, x, top, size));
    });
    s.arrow([[left + (s.W - left) / 2, top + size + 4], [left + (s.W - left) / 2, grade - 6]]);
    const copy = s.box(left, grade, s.W - left, 46, { fill: 'grey', label: 'a frozen copy', sub: 'which one is better?' });
    s.lit(copy, 3.4, 4.4);
    PICS.lamps.forEach(({ better }, i) => {
      const x = left + i * (size + gap), tall = Math.max(1.5, better * reach);
      s.at(4.5 + i * 0.15, () => {
        s.box(x + size / 2 - 14, bars + reach - tall, 28, tall, { fill: 'violet', radius: 1 });
        s.text(x + size / 2, bars + reach + 13, better.toFixed(2), { size: 13 });
      });
    });
    const low = bars + reach + 26;
    if (s.narrow) {
      s.arrow([[s.W / 2, low], [s.W / 2, low + 24]]);
      s.at(5.6, () => s.box(0, low + 30, s.W, 48, { fill: 'deep', label: 'the model learns', sub: 'more like the best, less like the worst' }), { faint: true });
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
  alt: 'The same two cats, asked about in two ways. The odds of the letters A to T are almost the same for the undamaged and for the damaged cat, and the average grades are 0.859 and 0.857. Asked which one is better, the model picks the undamaged cat 65% of the time.',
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
    s.text(s.W, top + 50, 'average 0.859 undamaged', { anchor: 'end', size: 13 });
    s.text(s.W, top + 68, 'average 0.857 damaged', { anchor: 'end', size: 13 });
    const next = base + 46, bar = next + 18;
    s.text(from, next, s.pick('Which one is better? The odds of each cat', 'Which one is better? The odds'), { anchor: 'start', size: 13.5, weight: 600 });
    s.box(from, bar, wide * 0.65, 32, { fill: 'green', label: s.pick('the undamaged one, 65%', 'undamaged, 65%') });
    s.box(from + wide * 0.65, bar, wide * 0.35, 32, { fill: 'coral', label: s.pick('damaged, 35%', '35%') });
    return bar + 36;
  },
};

/** Every undamaged drawing on the scale of grades, and how far a leg out of place moves one of them. */
export const scale: Drawing = {
  alt: 'The grades of 300 undamaged drawings, one dot each, on a scale from 0.82 to 0.92. Most lie between 0.84 and 0.88. An avocado gets 0.825, a cat 0.859 and a smiling face with a halo 0.911. Enlarged, the damaged cat stands at 0.857, only 0.002 below the undamaged one.',
  draw(s) {
    const { grades, avocado, halo } = PICS.scale, size = s.pick(64, 56), from = 0.82, to = 0.92, pad = s.pick(24, 16), x = (v: number) => pad + ((v - from) / (to - from)) * (s.W - 2 * pad);
    const step = s.pick(0.0014, 0.0025), dot = s.pick(3.4, 2.9), seen = new Map<number, number>();
    const pics: [string, string, number][] = [['avocado', avocado, 0.825], ['cat', PICS.cat.good, 0.859], ['halo', halo, 0.911]];
    for (const [, svg, v] of pics) {
      const at = Math.min(s.W - size, Math.max(0, x(v) - size / 2));
      picture(s, svg, at, 0, size, 'green');
      s.text(at + size / 2, size + 13, v.toFixed(3), { size: 13 });
    }
    const counts = grades.map(v => { const bin = Math.round((v - from) / step), n = (seen.get(bin) ?? 0) + 1; seen.set(bin, n); return [bin, n]; }), most = Math.max(...seen.values());
    const base = size + 32 + most * 2 * dot + s.pick(6, 6);
    s.raw(counts.map(([bin, n]) => `<circle cx="${x(from + bin * step).toFixed(1)}" cy="${(base - 3 - (2 * n - 1) * dot).toFixed(1)}" r="${(dot * 0.86).toFixed(1)}" class="f-green thin"/>`).join(''));
    s.line([[0, base], [s.W, base]]);
    for (const v of [0.82, 0.84, 0.86, 0.88, 0.9, 0.92]) s.text(x(v), base + 13, v.toFixed(2), { size: 12.5, tone: 'soft' });
    s.text(s.W / 2, base + 33, 'average grade, from the odds', { size: 12.5, tone: 'soft' });
    // the same scale, eight times as large, around the cat
    const top = base + 70, low = top + s.pick(46, 52), near = (v: number) => s.W / 2 + ((v - 0.858) / (to - from)) * (s.W - 2 * pad) * 8;
    s.text(0, top, s.pick('The same scale, eight times larger: the cat with and without the damage', 'Eight times larger: the cat with\nand without the damage'), { anchor: 'start', size: 13.5, weight: 600 });
    s.line([[0, low], [s.W, low]]);
    for (const v of s.pick([0.852, 0.854, 0.856, 0.858, 0.86, 0.862, 0.864], [0.856, 0.858, 0.86])) s.text(near(v), low + 13, v.toFixed(3), { size: 12.5, tone: 'soft' });
    for (const [v, fill, name, anchor] of [[0.857, 'coral', 'damaged', 'end'], [0.859, 'green', 'undamaged', 'start']] as const) {
      s.raw(`<circle cx="${near(v).toFixed(1)}" cy="${low - 8}" r="6" class="f-${fill}"/>`);
      s.text(near(v) + (anchor === 'end' ? -12 : 12), low - 9, name, { anchor, size: 13 });
    }
    return low + 22;
  },
};

/** What asking again and again does for a letter and for a choice. */
export const luck: Drawing = {
  alt: 'How often the undamaged drawing is preferred when the model is asked again and again and the answers are averaged. With a letter it is 51% for one answer, 53% for 64, 57% for 1,024, and 60% with the odds. With “which one is better?” it is 74% for one round of answers, 84% for 64, 85% for 1,024, and 86% with the odds.',
  draw(s) {
    const { times, letter, choice, letters_limit, choice_limit } = PICS.asked, left = 44, right = s.pick(150, 10), top = s.pick(44, 82), tall = s.pick(190, 190), wide = s.W - left - right;
    const x = (i: number) => left + 12 + (i / times.length) * (wide - 30), y = (v: number) => top + tall * (1 - (v - 45) / 45);
    s.text(0, 8, 'How often the undamaged drawing is preferred', { anchor: 'start', size: 13.5, weight: 600 });
    if (s.narrow) s.key(0, 34, [['grey', 'One letter'], ['amber', 'the odds'], ['violet', 'Which one is better?']], { gap: 14 });
    for (const v of [50, 60, 70, 80, 90]) { s.rule(y(v), left, s.W - right); s.text(left - 8, y(v), `${v}%`, { anchor: 'end', size: 12.5, tone: 'soft' }); }
    for (const [values, limit, fill, end, name] of [[letter, letters_limit, 'grey', 'amber', 'One letter'], [choice, choice_limit, 'violet', 'violet', 'Which one is better?']] as const) {
      const tone = fill === 'grey' ? 'soft' : fill;
      s.raw(`<path d="M${values.map((v, i) => `${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('L')}" class="l-${tone}" style="stroke-width:2"/>`);
      s.raw(`<path d="M${x(times.length - 1).toFixed(1)} ${y(values.at(-1)!).toFixed(1)}L${x(times.length).toFixed(1)} ${y(limit).toFixed(1)}" class="l-${tone}" style="stroke-width:2;stroke-dasharray:3 4"/>`);
      s.raw(values.map((v, i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="3.5" class="f-${fill}"/>`).join('') + `<circle cx="${x(times.length).toFixed(1)}" cy="${y(limit).toFixed(1)}" r="6" class="f-${end}"/>`);
      if (!s.narrow) s.text(x(times.length) + 16, y(limit), end === 'amber' ? 'The odds' : name, { anchor: 'start', size: 13 });
    }
    if (!s.narrow) s.text(x(3), y(letter[3]) - 16, 'One letter', { size: 13 });
    const low = top + tall + 14;
    times.forEach((n, i) => s.text(x(i), low, n.toLocaleString('en'), { size: 12.5 }));
    s.text(x(times.length), low, 'odds', { size: 12.5, weight: 600 });
    s.text(left + wide / 2, low + 20, s.pick('how many times we ask, before we take the average', 'how many times we ask'), { size: 12.5, tone: 'soft' });
    return low + 30;
  },
};

// ---- after the training
type Lines = Record<string, number[]>;
type Trained = { length: Lines & { before: number }; won: Lines; own: Lines & { before: number }; gallery: { name: string; svg: (string | null)[] }[] };
const TRAINED = JSON.parse(readFileSync(new URL('./grades-trained.json', import.meta.url), 'utf8')) as Trained;
const ARMS: [id: string, name: string, fill: Fill, dash?: boolean][] = [['written', 'One letter', 'grey'], ['odds', 'The odds', 'amber', true], ['odds4', 'The odds, four wordings', 'amber'], ['pairs', 'Two grades', 'blue'], ['choice', 'Which one is better?', 'violet']];

export const gallery: Drawing = {
  alt: 'Six requests, each drawn by the untrained model and by the five trained ones. Two of the untrained drawings did not open. With one letter and with the odds, most drawings are a few flat shapes on an empty or plain background. With two grades and with “which one is better?”, the drawings fill more of the picture, and the owl, the flamingo and the strawberry are easier to recognise.',
  draw(s) {
    const cols = s.pick(6, 3), gap = s.pick(9.6, 9), size = (s.W - (cols - 1) * gap) / cols, names = ['Untrained', 'One letter', 'The odds', 'The odds,\nfour wordings', 'Two grades', 'Which one\nis better?'];
    const fills: Fill[] = ['white', 'grey', 'amber', 'amber', 'blue', 'violet'], head = s.pick(42, 0), under = s.pick(0, 38), block = 26 + Math.ceil(6 / cols) * (size + under + s.pick(0, 6)) + 12, rows = TRAINED.gallery.slice(0, s.pick(6, 3));
    if (!s.narrow) names.forEach((name, i) => s.text(i * (size + gap) + size / 2, name.includes('\n') ? 8 : 16, name, { size: 13, weight: 600 }));
    rows.forEach((row, k) => {
      const y = head + k * block;
      s.text(0, y + 10, `“${row.name}”`, { anchor: 'start', size: 13, tone: 'soft' });
      row.svg.forEach((svg, i) => {
        const x = (i % cols) * (size + gap), at = y + 26 + Math.floor(i / cols) * (size + under + 6);
        if (svg) picture(s, svg, x, at, size, fills[i]);
        else s.box(x, at, size, size, { dash: true, label: 'did not\nopen', size: 13 });
        if (s.narrow) s.text(x + size / 2, at + size + (names[i].includes('\n') ? 10 : 12), names[i], { size: 12 });
      });
    });
    return head + rows.length * block - 8;
  },
};

export const lengths: Drawing = {
  alt: 'How long the code of a drawing is after the training, one dot for each of three trainings. Before the training it is 641 tokens. One letter: 185, 252 and 535. The odds: 179, 194 and 398. The odds with four wordings: 232, 250 and 306. Two grades: 313, 660 and 697. Which one is better: 545, 627 and 641.',
  draw(s) {
    const left = s.pick(180, 8), right = s.pick(16, 10), row = s.pick(34, 46), top = 34, wide = s.W - left - right, x = (n: number) => left + (n / 800) * wide, low = top + ARMS.length * row + 4;
    for (const n of [0, 200, 400, 600, 800]) {
      s.raw(`<path d="M${x(n).toFixed(1)} ${s.pick(top - 8, low - 6)}V${low}" class="l-rule"/>`);
      s.text(x(n), low + 14, `${n}`, { size: 12.5, anchor: n === 0 && s.narrow ? 'start' : n === 800 ? 'end' : 'middle' });
    }
    s.raw(`<path d="M${x(TRAINED.length.before).toFixed(1)} ${top - 8}V${low}" class="l-ink" style="stroke-width:1.5;stroke-dasharray:4 3"/>`);
    s.text(x(TRAINED.length.before), 12, `before the training: ${TRAINED.length.before}`, { size: 12.5, tone: 'soft' });
    ARMS.forEach(([id, name, fill], i) => {
      const y = top + i * row + s.pick(row / 2, 32), dots = [...TRAINED.length[id]].sort((a, b) => a - b), tone = fill === 'grey' ? 'soft' : fill;
      s.text(s.pick(left - 14, left), s.pick(y, y - 18), name, { anchor: s.narrow ? 'start' : 'end', size: 13 });
      s.raw(`<path d="M${x(dots[0]).toFixed(1)} ${y}H${x(dots[2]).toFixed(1)}" class="l-${tone}" style="stroke-width:2"/>`);
      for (const n of dots) s.raw(`<circle cx="${x(n).toFixed(1)}" cy="${y}" r="5" class="f-${fill}"/>`);
    });
    s.text(left + wide / 2, low + 34, 'tokens of code in one drawing', { size: 12.5, tone: 'soft' });
    return low + 44;
  },
};

/** Two charts over the rounds of the training: what Gemma prefers, and the grade the model gives itself. */
export const curve: Drawing = {
  alt: 'Two charts over 48 rounds of training. The first shows how often Gemma prefers the drawings to those of the untrained model. All five ways rise in the first 16 rounds, to between 73% and 84%. After that, two grades stay between 78% and 87% and “which one is better?” between 76% and 82%. The odds end at 69%, the odds with four wordings at 64% and one letter at 56%. The second shows the grade that the model gives its own drawings. It starts at 0.845. With the odds it climbs to 0.875 and with four wordings to 0.872. With the other three ways it ends at 0.859 to 0.861.',
  draw(s) {
    const head = s.pick(34, 82), gap = 40, left = 42, wide = s.pick((s.W - gap - 2 * left) / 2 - 3, s.W - left - 6), tall = s.pick(210, 190), steps = [8, 16, 24, 32, 40, 48];
    s.key(0, 8, ARMS.map(([, name, fill, dash]) => [fill, dash ? `${name} (dashed)` : name]), { size: 12.5, gap: s.pick(16, 14) });
    const panels = [
      { title: 'Gemma prefers it to the untrained model', of: TRAINED.won, start: 0.5, from: 0.5, to: 0.9, ticks: [0.5, 0.6, 0.7, 0.8, 0.9], show: (v: number) => `${Math.round(v * 100)}%` },
      { title: 'The grade it gives its own drawings', of: TRAINED.own, start: TRAINED.own.before, from: 0.84, to: 0.88, ticks: [0.84, 0.85, 0.86, 0.87, 0.88], show: (v: number) => v.toFixed(2) },
    ];
    let end = 0;
    panels.forEach((panel, k) => {
      const at = s.pick(k * (wide + left + gap), 0) + left, top = head + s.pick(0, k * (tall + 92)) + 24, x = (n: number) => at + 6 + (n / 48) * (wide - 12), y = (v: number) => top + tall * (1 - (v - panel.from) / (panel.to - panel.from));
      s.text(at - left, top - 22, panel.title, { anchor: 'start', size: 13.5, weight: 600 });
      for (const v of panel.ticks) { s.rule(y(v), at, at + wide); s.text(at - 8, y(v), panel.show(v), { anchor: 'end', size: 12.5, tone: 'soft' }); }
      for (const [id, , fill, dash] of ARMS) {
        const points = [[0, panel.start], ...steps.map((n, i) => [n, panel.of[id][i]])], tone = fill === 'grey' ? 'soft' : fill;
        s.raw(`<path d="M${points.map(([n, v]) => `${x(n).toFixed(1)} ${y(v).toFixed(1)}`).join('L')}" class="l-${tone}" style="stroke-width:2${dash ? ';stroke-dasharray:5 4' : ''}"/>`);
        s.raw(points.slice(1).map(([n, v]) => `<circle cx="${x(n).toFixed(1)}" cy="${y(v).toFixed(1)}" r="3.2" class="f-${fill}"/>`).join(''));
      }
      const low = top + tall + 14;
      for (const n of [0, 16, 32, 48]) s.text(x(n), low, `${n}`, { size: 12.5 });
      s.text(at + wide / 2, low + 19, 'rounds of training', { size: 12.5, tone: 'soft' });
      end = low + 28;
    });
    return end;
  },
};
