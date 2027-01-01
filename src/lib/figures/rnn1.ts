import { measure, type Drawing, type Fill, type Point, type Sheet } from './kit.ts';

// More drawings of "RNNs, transformers, MoE and loops": the first look inside a model, the note and its slots, and the LSTM.
// Blue is what a model reads, violet is what it keeps of the past, amber is what it works on now,
// green is what it writes or gets right, and coral is what is lost or wrong.

type Shade = Fill[];

/** A list of numbers, drawn as a row of small squares. */
const strip = (s: Sheet, x: number, y: number, shades: Shade, size: number) => s.cells(x, y, shades.length, 1, size, col => shades[col]);

/** One score: the word, a bar on a scale from 0 to 10, and the number. */
function score(s: Sheet, x: number, y: number, [name, value]: [name: string, value: number], fill: Fill, { word = 50, long = 110 } = {}) {
  s.text(x, y, name, { anchor: 'start', size: 13.5, weight: 500 });
  s.box(x + word, y - 7, long, 14, { fill: 'white' });
  s.box(x + word, y - 7, (long * value) / 10, 14, { fill, radius: 0 });
  s.text(x + word + long + 8, y, value.toFixed(1), { anchor: 'start', size: 13.5, weight: 600 });
  return x + word + long + 8 + measure(value.toFixed(1), 13.5, 600);
}

/** Two pieces of a line, the first as code, centred on x or starting there. */
function gate(s: Sheet, x: number, y: number, name: string, rest: string, centre = true) {
  const a = measure(name, 13.5, 600, true), b = measure(rest, 13.5, 600), left = centre ? x - (a + b) / 2 : x;
  s.text(left, y, name, { anchor: 'start', size: 13.5, weight: 600, mono: true });
  s.text(left + a, y, rest, { anchor: 'start', size: 13.5, weight: 600 });
}

export const parts: Drawing = {
  alt: 'How a model gets from the tape 4 2 7 en four hundred to its next word. The last token, hundred, goes into the first step. Out comes a list of numbers that says: I am hundred. It goes into the middle part, together with what the model kept of 4 2 7 en four. Out comes a new list that says: the 2 is next, in English. It goes into the last step, which gives every word a score: twenty 8.7, seventy 5.2, hundred 1.1. Twenty has the best score, so it goes onto the end of the tape.',
  draw(s) {
    const size = s.pick(14, 13), h = s.pick(34, 30), gap = s.pick(10, 6), top = s.pick(22, 20), widths = s.pick([44, 44, 44, 48, 60, 92, 80], [22, 22, 22, 26, 38, 62, 56]);
    const words = ['4', '2', '7', 'en', 'four', 'hundred', 'twenty'], fills: Fill[] = ['blue', 'blue', 'blue', 'white', 'green', 'amber', 'green'];
    const left: number[] = [];
    widths.reduce((x, w) => { left.push(x); return x + w + gap; }, 0);
    const right = (i: number) => left[i] + widths[i], now = (left[5] + right(5)) / 2, mid = top + h / 2;
    s.text(0, 7, 'The tape', { anchor: 'start', weight: 600 });
    words.forEach((word, i) => {
      const box = () => s.box(left[i], top, widths[i], h, { fill: fills[i], label: word, size });
      if (i < 6) box(); else s.at(8, box, { faint: true });
    });
    // the three steps, one under the other, right under the token that is read now
    const w = s.pick(156, 132), high = 46, cell = s.pick(16, 14), air = s.pick(26, 34), first = top + h + s.pick(30, 34), pitch = high + cell + 2 * air;
    const steps: [name: string, does: string][] = [['First step', 'looks up its list'], ['Middle part', 'brings in the past'], ['Last step', 'scores every word']];
    const boxes = steps.map(([label, sub], i) => s.box(now - w / 2, first + i * pitch, w, high, { label, sub, weight: 600 }));
    const lists: [shades: Shade, name: string, says: string][] = [
      [['amber', 'white', 'amber', 'amber', 'white', 'amber'], 'a list that says', '“I am hundred”'],
      [['violet', 'amber', 'white', 'violet', 'amber', 'violet'], 'a new list that says', s.pick('“the 2 is next, in English”', '“the 2 is next,\nin English”')],
    ];
    const work = [0.8, 3, 5.1]; // when each step is at work
    s.arrow([[now, top + h + 6], [now, first - 6]], { tone: 'ink' });
    s.lit({ x: left[5], y: top, w: widths[5], h }, 0.05, 0.6);
    s.move([[now, top + h + 9], [now, first - 9]], { at: 0.3, seconds: 0.5 });
    boxes.forEach((box, i) => s.lit(box, work[i], work[i] + 0.8));
    lists.forEach(([shades, name, says], i) => {
      const y = boxes[i].y + high + air, wide = 6 * cell, x = now - wide / 2, done = work[i] + 0.8;
      s.arrow([[now, y - air + 5], [now, y - 5]], { tone: 'ink' });
      s.at(done, () => {
        strip(s, x, y, shades, cell);
        const at = s.pick(x + wide + 14, x - 10), anchor = s.pick('start' as const, 'end' as const), lines = says.split('\n').length;
        s.text(at, y + cell / 2 - s.pick(8.5, 8.5 * lines), name, { size: 13, tone: 'soft', anchor });
        s.text(at, y + cell / 2 + s.pick(8.5, 8.5 * (2 - lines)), says, { size: 13, weight: 500, anchor });
      }, { faint: true });
      s.arrow([[now, y + cell + 5], [now, y + cell + air - 5]], { tone: 'ink' });
      s.move([[now, y + cell + 7], [now, y + cell + air - 7]], { at: work[i + 1] - 0.45, seconds: 0.4 });
    });
    // what it kept of the tokens before
    const middle = boxes[1], low = top + h + 8, kw = s.pick(162, 98), kh = s.pick(high, 62), kx = s.pick((left[0] + right(4)) / 2 - kw / 2, 0), ky = middle.y + (high - kh) / 2, down = s.pick(kx + kw / 2, 18);
    s.line([[left[0], low - 4], [left[0], low], [right(4), low], [right(4), low - 4]], { tone: 'ink' });
    s.arrow([[down, low], [down, ky - 6]], { tone: 'ink' });
    const kept = s.box(kx, ky, kw, kh, { fill: 'violet', label: s.pick('what the model kept', 'what the\nmodel kept'), sub: 'of 4 2 7 en four', size: s.pick(14, 13.5) });
    s.arrow([[kx + kw + 5, kept.left[1]], [middle.x - 5, kept.left[1]]], { tone: 'ink' });
    s.move([[kx + kw + 10, kept.left[1]], [middle.x - 10, kept.left[1]]], { at: 2.55, seconds: 0.4 });
    // the scores, and the winner goes onto the tape
    const last = boxes[2], scores: [string, number][] = [['twenty', 8.7], ['seventy', 5.2], ['hundred', 1.1]], side = s.pick(664, 304);
    const sx = s.pick(last.x + w + 36, 62), sy = s.pick(last.y + high / 2, last.y + high + 42), long = s.pick(100, 104);
    if (s.narrow) s.arrow([[now, last.y + high + 5], [now, sy - 14]], { tone: 'ink' });
    else s.arrow([[last.x + w + 6, last.y + high / 2], [sx - 7, last.y + high / 2]], { tone: 'ink' });
    let end = 0;
    scores.forEach((item, i) => s.at(5.9 + i * 0.3, () => { end = Math.max(end, score(s, sx, sy + i * 24, item, i ? 'grey' : 'green', { word: 62, long })); }, { faint: true }));
    s.arrow([[end + 7, sy], [side, sy], [side, mid], [right(6) + 6, mid]], { tone: 'green' });
    s.move([[end + 14, sy], [side, sy], [side, mid], [right(6) + 10, mid]], { at: 7, seconds: 1 });
    return sy + 2 * 24 + 10;
  },
};

export const learn: Drawing = {
  alt: 'One round of training, after the tape 4 2 7 en. 1, guess: the model gives four a score of 5.0 and forty 7.0, so it says forty. 2, compare: the right word is four. 3, blame: it goes back to the weights that pushed forty up and four down. 4, nudge: these weights change a little, and now four has 5.1 and forty 6.9. It still says forty. After many examples four has 9.1 and forty 6.0, and the model says four.',
  draw(s) {
    const four = 'four', forty = 'forty', lane = s.pick(222, 0), long = s.pick(116, 150), opts = { word: 44, long }, tw = s.pick(36, 34), gap = 8;
    const mw = s.pick(168, 160), my = 56, mh = s.pick(242, 152), rows = s.pick(5, 4), blamed = [3, 8, 13, 16, 22, 25];
    /** The two scores under a heading. */
    const pair = (x: number, y: number, a: number, b: number, time: number, good: boolean) => {
      s.at(time, () => { score(s, x, y, [four, a], good ? 'green' : 'grey', opts); score(s, x, y + 24, [forty, b], good ? 'grey' : 'coral', opts); }, { faint: true });
    };
    const head = (x: number, y: number, name: string) => s.text(x, y, name, { anchor: 'start', weight: 600 });
    ['4', '2', '7', 'en'].forEach((label, i) => s.box(i * (tw + gap) + (mw - 4 * tw - 3 * gap) / 2, 0, tw, 32, { fill: i < 3 ? 'blue' : 'white', label }));
    s.arrow([[mw / 2, 38], [mw / 2, my - 6]], { tone: 'ink' });
    s.move([[mw / 2, 40], [mw / 2, my - 8]], { at: 0.1, seconds: 0.5 });
    // the model and its weights
    const model = { x: 0, y: my, w: mw, h: mh }, cell = s.pick(20, 17), room = 5, gw = 6 * cell + 5 * room, gx = (mw - gw) / 2, gy = my + s.pick(74, 54);
    s.box(0, my, mw, mh, { fill: 'white', radius: 4 });
    s.text(mw / 2, my + s.pick(28, 18), 'The model', { weight: 600 });
    s.text(mw / 2, my + s.pick(48, 37), 'each square is a weight', { size: 12.5, tone: 'soft' });
    s.cells(gx, gy, 6, rows, cell, 'grey', room);
    s.at(4.9, () => s.cells(gx, gy, 6, rows, cell, (col, row) => blamed.includes(row * 6 + col) && 'coral', room));
    const aim = gy + (rows * cell + (rows - 1) * room) / 2;
    s.lit(model, 0.6, 1.3);
    s.lit(model, 5.5, 6.2);
    if (!s.narrow) {
      const y1 = 92, cx = 492;
      // 1 and 2
      head(lane, y1 - 28, '1. Guess');
      s.arrow([[mw + 6, y1 + 12], [lane - 10, y1 + 12]], { tone: 'ink' });
      pair(lane, y1, 5, 7, 1.3, false);
      s.arrow([[lane + 44 + long + 40, y1 + 12], [cx - 10, y1 + 12]], { tone: 'ink' });
      head(cx, y1 - 28, '2. Compare');
      s.text(cx, y1 - 3, 'it says', { anchor: 'start', size: 13 });
      s.at(2.1, () => s.box(cx + 78, y1 - 16, 62, 26, { fill: 'coral', label: forty }), { faint: true });
      s.text(cx, y1 + 29, 'right word', { anchor: 'start', size: 13 });
      s.at(2.9, () => { s.box(cx + 78, y1 + 16, 62, 26, { fill: 'green', label: four }); s.mark(cx + 158, y1 - 3, false); }, { faint: true });
      // 3
      const back = aim, from = cx + 109;
      s.arrow([[from, y1 + 48], [from, back], [mw + 6, back]], { tone: 'coral' });
      s.move([[from, y1 + 54], [from, back], [mw + 12, back]], { at: 3.7, seconds: 1.2 });
      head(lane, back - 15, '3. Blame');
      s.text(lane, back + 16, 'goes back to the weights that pushed “forty” up and “four” down', { anchor: 'start', size: 13 });
      // 4
      const y4 = back + 78;
      head(lane, y4 - 28, '4. Nudge');
      s.arrow([[mw + 6, y4 + 12], [lane - 10, y4 + 12]], { tone: 'ink' });
      pair(lane, y4, 5.1, 6.9, 6.2, false);
      s.text(lane + measure('4. Nudge', 14, 600) + 10, y4 - 28, 'these weights change a little', { anchor: 'start', size: 13 });
      s.text(cx, y4 + 12, 'it still says', { anchor: 'start', size: 13 });
      s.at(6.9, () => { s.box(cx + 78, y4 - 1, 62, 26, { fill: 'coral', label: forty }); s.mark(cx + 158, y4 + 12, false); }, { faint: true });
      const low = my + mh + 22, y5 = low + 24;
      s.rule(low);
      head(0, y5 + 3, 'After many\nexamples');
      s.arrow([[92, y5 + 12], [lane - 10, y5 + 12]], { tone: 'ink' });
      pair(lane, y5, 9.1, 6, 7.6, true);
      s.text(cx, y5 + 12, 'it says', { anchor: 'start', size: 13 });
      s.at(7.6, () => { s.box(cx + 78, y5 - 1, 62, 26, { fill: 'green', label: four }); s.mark(cx + 158, y5 + 12, true); }, { faint: true });
      return y5 + 36;
    }
    const y1 = my + mh + 66, y2 = y1 + 84, y4 = y2 + 98, y5 = y4 + 110, bx = 96, side = 300, enter = aim;
    s.arrow([[mw / 2, my + mh + 6], [mw / 2, y1 - 34]], { tone: 'ink' });
    head(0, y1 - 22, '1. Guess');
    pair(0, y1, 5, 7, 1.3, false);
    head(0, y2 - 24, '2. Compare');
    s.text(0, y2 + 2, 'it says', { anchor: 'start', size: 13 });
    s.at(2.1, () => s.box(bx, y2 - 11, 62, 26, { fill: 'coral', label: forty }), { faint: true });
    s.text(0, y2 + 34, 'right word', { anchor: 'start', size: 13 });
    s.at(2.9, () => { s.box(bx, y2 + 21, 62, 26, { fill: 'green', label: four }); s.mark(bx + 80, y2 + 2, false); }, { faint: true });
    s.arrow([[bx + 98, y2 + 18], [side, y2 + 18], [side, enter], [mw + 6, enter]], { tone: 'coral' });
    s.move([[bx + 104, y2 + 18], [side, y2 + 18], [side, enter], [mw + 12, enter]], { at: 3.7, seconds: 1.2 });
    head(mw + 16, enter - 16, '3. Blame');
    s.text(mw + 16, enter + 18, 'goes back to the\nweights that\npushed “forty” up\nand “four” down', { anchor: 'start', size: 13 });
    head(0, y4 - 24, '4. Nudge');
    pair(0, y4, 5.1, 6.9, 6.2, false);
    s.text(measure('4. Nudge', 14, 600) + 10, y4 - 24, 'these weights change a little', { anchor: 'start', size: 13 });
    s.text(side - 62, y4 + 1, 'it still says', { size: 13, anchor: 'start' });
    s.at(6.9, () => s.box(side - 62, y4 + 13, 62, 26, { fill: 'coral', label: forty }), { faint: true });
    s.rule(y4 + 54);
    head(0, y5 - 30, 'After many examples');
    pair(0, y5, 9.1, 6, 7.6, true);
    s.text(side - 62, y5 + 1, 'it says', { size: 13, anchor: 'start' });
    s.at(7.9, () => { s.box(side - 62, y5 + 13, 62, 26, { fill: 'green', label: four }); }, { faint: true });
    return y5 + 42;
  },
};

/** The lists of the three digits. The squares only show that each digit has a list of its own. */
const LISTS: Shade[] = [['blue', 'white', 'blue', 'blue', 'white', 'white'], ['white', 'blue', 'white', 'blue', 'blue', 'white'], ['blue', 'blue', 'white', 'white', 'white', 'blue']];

export const slots: Drawing = {
  alt: 'A note with three slots while a model reads 4, 2 and 7. At the start all three slots hold 0. It reads the 4: the list for 4 goes in, and slot 1 now holds 4. The note is 4, 0, 0. It reads the 2: the list for 2 goes in, slot 1 still holds 4, and slot 2 now holds 2. The note is 4, 2, 0. It reads the 7: the list for 7 goes in, and slot 3 now holds 7. The note is 4, 2, 7.',
  draw(s) {
    const cell = s.pick(18, 11), token = s.pick(40, 26), box = s.pick(66, 48), gap = s.pick(8, 5), pad = s.pick(8, 6), h = s.pick(36, 34), high = h + 2 * pad, pitch = high + s.pick(28, 30);
    const x0 = s.pick(72, 0), sx = x0 + token + s.pick(38, 20), wide = 3 * box + 2 * gap + 2 * pad, nx = s.pick(600 - wide, s.W - wide), top = 46, beat = 2.1;
    const slot = (k: number) => nx + pad + k * (box + gap), centre = nx + wide / 2;
    s.text(x0, 8, s.pick('The model reads', 'It reads'), { anchor: 'start', weight: 600 });
    s.text(nx, 8, 'Its note afterwards', { anchor: 'start', weight: 600 });
    for (let k = 0; k < 3; k++) s.text(slot(k) + box / 2, 31, `slot ${k + 1}`, { size: 13, tone: 'soft' });
    [[0, 0, 0], [4, 0, 0], [4, 2, 0], [4, 2, 7]].forEach((note, row) => {
      const y = top + row * pitch, mid = y + high / 2, start = 0.3 + (row - 1) * beat;
      s.box(nx, y, wide, high, { fill: 'none', radius: 4 });
      const fill = () => note.forEach((value, k) => s.box(slot(k), y + pad, box, h, { fill: !value ? 'white' : k === row - 1 ? 'amber' : 'violet', label: String(value), size: 16, weight: value ? 600 : 400 }));
      if (!row) { s.text(x0, mid, 'nothing yet', { anchor: 'start', size: 13, tone: 'soft' }); fill(); return; }
      const digit = '427'[row - 1], list = LISTS[row - 1], sw = list.length * cell;
      const read = s.box(x0, mid - token / 2, token, token, { fill: 'blue', label: digit, size: 15 });
      s.lit(read, start, start + 0.6);
      s.arrow([[x0 + token + 5, mid], [sx - 5, mid]], { tone: 'ink' });
      strip(s, sx, mid - cell / 2, list, cell);
      s.text(sx + sw / 2, mid + cell / 2 + 12, `the list for ${digit}`, { size: s.pick(13, 12), tone: 'soft' });
      s.arrow([[sx + sw + 6, mid], [nx - 6, mid]], { tone: 'ink' });
      s.arrow([[centre, y - pitch + high + 5], [centre, y - 5]], { tone: 'ink' });
      s.move([[centre, y - pitch + high + 7], [centre, y - 7]], { at: start + 0.6, seconds: 0.6 });
      s.move([[sx + sw + 9, mid], [nx - 9, mid]], { at: start + 0.6, seconds: 0.6 });
      s.at(start + 1.25, fill, { faint: true });
    });
    const low = top + 3 * pitch + high + 24;
    return low + s.key(x0, low, [['amber', 'filled just now'], ['violet', 'still there'], ['white', 'empty']], { gap: s.pick(20, 14) }) - 4;
  },
};

const TWELVE = [5, 2, 8, 1, 6, 0, 9, 3, 7, 4, 2, 8];

export const probe: Drawing = {
  alt: 'How we find out what is still on the RNN’s note. 1: the RNN reads the 12 digits 5 2 8 1 6 0 9 3 7 4 2 8 and leaves a note of 220 numbers, such as 0.31 and minus 0.87, that no person can read. 2: the tiny reader gets only this note. The digits are covered. 3: what it says, next to the truth. In the 1st place is a 5, and it says 5. In the 5th place is a 6, and it says 9, which is wrong. In the last place is an 8, and it says 8.',
  draw(s) {
    const cell = s.pick(30, 26), row = 12 * cell, asked = [0, 4, 11], says = [5, 9, 8], h = 30;
    const head = (y: number, text: string) => s.text(0, y, text, { anchor: 'start', weight: 600 });
    const note = (x: number, y: number, w: number) => {
      const box = s.box(x, y, w, 50, { fill: 'violet' });
      [['0.31', '−0.87', '0.06'], ['−0.42', '0.93', '…']].forEach((row, i) => row.forEach((value, k) => s.text(x + w / 2 - 35 + k * 54, y + 16 + i * 18, value, { size: 12.5, mono: true, anchor: 'end' })));
      return box;
    };
    const digits = (y: number, faint?: (i: number) => boolean) => TWELVE.forEach((digit, i) => s.box(i * cell, y, cell, h, { fill: 'blue', label: String(digit), faint: faint?.(i) }));
    /** What the tiny reader says for three of the places, and under it the truth. Returns the middle of both rows. */
    const answers = (y: number): [says: number, truth: number] => {
      const low = y + 13 + h + 10;
      (['1st place', '5th place', 'last place'] as const).forEach((name, k) => s.text([0, 4.5 * cell, row][k], y, name, { size: 13, anchor: (['start', 'middle', 'end'] as const)[k] }));
      asked.forEach((i, k) => s.at(5 + k * 0.9, () => {
        const good = says[k] === TWELVE[i], x = i * cell;
        s.box(x, y + 13, cell, h, { fill: good ? 'green' : 'coral', label: String(says[k]), weight: 600 });
        s.mark(k === 2 ? x - 15 : x + cell + 15, y + 13 + h / 2, good);
      }, { faint: true }));
      TWELVE.forEach((digit, i) => s.box(i * cell, low, cell, h, { fill: asked.includes(i) ? 'blue' : 'white', label: String(digit), weight: asked.includes(i) ? 600 : 400 }));
      return [y + 13 + h / 2, low + h / 2];
    };
    const cover = (x: number, y: number, w: number, label: string) => {
      s.cells(x, y, 12, 1, [w / 12, h], 'blue');
      s.box(x, y + 4, w, h - 8, { fill: 'grey', label, size: 13 });
    };
    if (!s.narrow) {
      const rx = 496, rw = s.W - rx, cx = rx + rw / 2;
      head(8, '1. The RNN reads 12 digits and leaves a note');
      digits(36);
      s.text(cx, 8, 'its note: 220 numbers', { size: 13 });
      s.arrow([[row + 6, 51], [396, 51]], { tone: 'ink' });
      const rnn = s.box(402, 32, 62, 38, { label: 'RNN', weight: 600 });
      s.arrow([[470, 51], [rx - 6, 51]], { tone: 'ink' });
      s.move([[row + 9, 51], [393, 51]], { at: 0.3, seconds: 0.5 });
      s.lit(rnn, 0.8, 1.5);
      s.at(1.5, () => note(rx, 26, rw), { faint: true });
      head(116, '2. The tiny reader gets only the note');
      cover(0, 136, row, 'the digits are covered');
      const reader = s.box(rx, 130, rw, 42, { fill: 'amber', label: 'the tiny reader', weight: 600 });
      s.arrow([[cx, 82], [cx, 124]], { tone: 'ink' });
      s.move([[cx, 84], [cx, 120]], { at: 2.6, seconds: 0.6 });
      s.lit(reader, 3.2, 4);
      head(212, '3. What it says, next to the truth');
      const [line, truth] = answers(238);
      s.text(row + 14, line, 'it says', { size: 13, anchor: 'start' });
      s.text(row + 14, truth, 'the truth', { size: 13, anchor: 'start' });
      s.arrow([[cx, 178], [cx, line], [row + 66, line]], { tone: 'ink' });
      s.move([[cx, 182], [cx, line], [row + 72, line]], { at: 4, seconds: 0.9 });
      return truth + h / 2 + 2;
    }
    const nx = 112, rx = 176, rw = s.W - rx, cx = rx + rw / 2;
    s.text(0, 8, '1. The RNN reads 12 digits', { anchor: 'start', weight: 600 });
    digits(24);
    s.arrow([[32, 60], [32, 82]], { tone: 'ink' });
    const rnn = s.box(0, 88, 64, 50, { label: 'RNN', weight: 600 });
    s.arrow([[70, 113], [nx - 6, 113]], { tone: 'ink' });
    s.at(1.5, () => note(nx, 88, s.W - nx), { faint: true });
    s.text(nx, 152, 'its note: 220 numbers', { size: 13, anchor: 'start' });
    s.move([[32, 62], [32, 80]], { at: 0.3, seconds: 0.5 });
    s.lit(rnn, 0.8, 1.5);
    s.text(0, 190, '2. The tiny reader gets\nonly the note', { anchor: 'start', weight: 600 });
    s.arrow([[cx + 46, 144], [cx + 46, 220]], { tone: 'ink' });
    s.move([[cx + 46, 148], [cx + 46, 216]], { at: 2.6, seconds: 0.6 });
    const reader = s.box(rx, 226, rw, 42, { fill: 'amber', label: 'the tiny reader', weight: 600 });
    s.lit(reader, 3.2, 4);
    cover(0, 232, 144, 'digits covered');
    s.text(0, 304, '3. What it says,\nnext to the truth', { anchor: 'start', weight: 600 });
    const [line, truth] = answers(350), ax = 210;
    s.arrow([[ax, 274], [ax, line - 14]], { tone: 'ink' });
    s.move([[ax, 276], [ax, line - 18]], { at: 4, seconds: 0.8 });
    s.text(ax, line, 'it says', { size: 13 });
    s.text(ax, truth + h / 2 + 14, 'the truth', { size: 13 });
    return truth + h / 2 + 22;
  },
};

/** An eraser, a pencil and a hand, drawn around the point that touches the paper. */
const INK = 'stroke:var(--ink);stroke-width:1.25';
const rubber = `<g transform="rotate(-32)"><rect x="-4" y="-22" width="46" height="22" rx="5" class="f-coral" style="${INK}"/><path d="M16 -22h21a5 5 0 0 1 5 5v12a5 5 0 0 1 -5 5h-21z" style="fill:#fff;${INK}"/></g>`;
const pencil = `<g transform="rotate(-48)"><path d="M0 0l12 -5.5v11z" style="fill:#fff;${INK}"/><path d="M0 0l5 -2.3v4.6z" style="fill:var(--ink);stroke:var(--ink)"/><rect x="12" y="-5.5" width="46" height="11" class="f-amber" style="${INK}"/><rect x="58" y="-5.5" width="9" height="11" rx="2" class="f-coral" style="${INK}"/></g>`;
const hand = `<path d="M122 -15C104 -16 94 -32 78 -38C67 -41 61 -30 70 -26C77 -23 80 -21 83 -18H12a4.5 4.5 0 0 0 0 9H6a4.5 4.5 0 0 0 0 9H5a4.5 4.5 0 0 0 0 9H11a4.5 4.5 0 0 0 0 9H88C98 18 108 16 122 15Z" style="fill:#fff;${INK}"/><path d="M12 -9H56M6 0H58M11 9H56" class="l-ink"/><rect x="118" y="-19" width="26" height="38" rx="3" class="f-grey" style="${INK}"/>`;

export const list: Drawing = {
  alt: 'A shopping list in pencil, at three moments. It starts with milk and eggs. 1, bought the milk: an eraser has rubbed out the milk, and the eggs stay. That is keep. 2, out of bread: a pencil writes bread under the eggs. That is add. 3, at the bakery: a hand covers the eggs, so only bread can be seen. The eggs are still on the list. That is show.',
  draw(s) {
    const w = s.pick(150, 132), h = 122, pitch = 34;
    const moments: [when: string, gate: string, tool: string, what: string][] = [['1. Bought the milk', 'keep', ': the eraser', 'milk is rubbed out'], ['2. Out of bread', 'add', ': the pencil', 'bread is written in'], ['3. At the bakery', 'show', ': the hand', s.pick('only bread can be seen,\neggs are still on the list', 'only bread can\nbe seen, eggs are\nstill on the list')]];
    const starts = [0, 2.3, 4.7];
    let end = 0;
    moments.forEach(([when, name, tool, what], i) => {
      const x = s.pick(4 + i * 242, 0), y = s.pick(28, i * 150), mid = x + w / 2, left = x + 24, line = (k: number) => y + 29 + k * pitch, start = starts[i];
      const chip = (k: number, text: string, fill: Fill, more = '') => s.raw(`<rect x="${left - 9}" y="${line(k) - 13}" width="${Math.round(measure(text, 16, 500)) + 18}" height="26" rx="3" class="f-${fill}"${more}/>`);
      const word = (k: number, text: string) => s.text(left, line(k), text, { size: 16, weight: 500, anchor: 'start' });
      const put = (art: string, [px, py]: Point) => s.raw(`<g transform="translate(${px} ${py})">${art}</g>`);
      /** Moves a thing. The kit keeps the point where it is held away from the labels, since its tip has to touch the word. */
      const go = (art: string, held: Point, points: Point[], at: number, seconds: number) => s.move(points, { at, seconds, even: points.length > 2, draw: () => { s.cells(...held, 0, 0, 1); s.raw(art); } });
      /** Lays a thing down where it stopped. The moving one waits there until the one that stays has come in. */
      const lay = (art: string, held: Point, tip: Point, at: number) => { s.move([tip, [tip[0], tip[1] + 0.1]], { at: at - 0.12, seconds: 0.6, draw: () => { s.cells(...held, 0, 0, 1); s.raw(art); } }); s.at(at, () => put(art, tip)); };
      const panel = () => {
        s.box(x, y, w, h, { fill: 'white', radius: 4 });
        for (let k = 0; k < 3; k++) s.raw(`<path d="M${x + 12} ${line(k) + 17}H${x + w - 12}" class="l-rule"/>`);
        const tx = x + w + 42;
        if (s.narrow) {
          s.text(tx, y + 14, when, { anchor: 'start', weight: 600 });
          gate(s, tx, y + 42, name, tool, false);
          s.text(tx, y + 63, what, { size: 13, anchor: 'start' });
        } else {
          s.text(mid, 8, when, { weight: 600 });
          gate(s, mid, y + h + 24, name, tool);
          s.text(mid, y + h + 45, what, { size: 13 });
        }
        if (i === 1 || i === 2) { chip(1, 'eggs', 'violet'); word(1, 'eggs'); }
        if (i === 2) chip(2, 'bread', 'violet');
      };
      if (i) s.at(start, panel, { faint: true }); else panel();
      if (i === 0) {
        const tip: Point = [left + 48, line(0) + 7];
        s.only(0, 1.5, () => { chip(0, 'milk', 'violet'); word(0, 'milk'); });
        s.at(1.5, () => { chip(0, 'milk', 'coral'); s.raw('<g opacity="0.3">'); word(0, 'milk'); s.raw('</g>'); });
        chip(1, 'eggs', 'violet');
        word(1, 'eggs');
        go(rubber, [34, -24], [tip, [left + 4, tip[1]], tip, [left + 4, tip[1]], tip], 0.5, 1.5);
        lay(rubber, [34, -24], tip, 2);
      } else if (i === 1) {
        const long = measure('bread', 16, 500), tip: Point = [left + long + 14, line(2) + 8], from = start + 0.5;
        s.wipe(from, 1.1, { x: left - 9, y: line(2) - 13, w: long + 18, h: 26 }, () => { chip(2, 'bread', 'amber'); word(2, 'bread'); });
        go(pencil, [44, -48], [...Array.from({ length: 9 }, (_, k): Point => [left - 4 + (k * (long + 8)) / 8, line(2) + (k % 2 ? -4 : 7)]), tip], from, 1.1);
        lay(pencil, [44, -48], tip, from + 1.1);
      } else {
        const rest: Point = [left - 18, line(1)], from = start + 0.7;
        s.at(from + 0.7, () => chip(2, 'bread', 'green'));
        s.at(start, () => word(2, 'bread'), { faint: true });
        go(hand, [130, 0], [s.pick([rest[0] + 34, rest[1]], [rest[0], rest[1] - 30]), rest], from, 0.9); // on a phone it comes from above, since the words stand beside it
        lay(hand, [130, 0], rest, from + 0.9);
      }
      end = y + h;
    });
    return s.pick(end + 70, end + 2);
  },
};

export const edit: Drawing = {
  alt: 'The model reads the 2, and its three slots hold 4, 0 and 0. For each slot: old times keep, plus new times add, gives the slot afterwards. Slot 1: 4 times 1 plus 2 times 0 is 4, so the 4 stays. Slot 2: 0 times 1 plus 2 times 1 is 2, so the 2 goes in. Slot 3: 0 times 1 plus 2 times 0 is 0, so it stays empty.',
  draw(s) {
    const rows: [old: number, keep: number, add: number, says: string][] = [[4, 1, 0, 'the 4 stays'], [0, 1, 1, 'the 2 goes in'], [0, 1, 0, 'stays empty']];
    const w = s.pick(58, 38), step = s.pick(100, 65), h = s.pick(38, 34), pitch = s.pick(54, 74), x0 = s.pick(70, 4), x = (i: number) => x0 + i * step, heads = s.pick(82, 84), top = heads + s.pick(26, 42);
    s.text(0, s.pick(15, 15), 'The model reads', { anchor: 'start', weight: 600 });
    s.box(measure('The model reads', 14, 600) + 10, 0, 32, 30, { fill: 'blue', label: '2', size: 15 });
    for (const [i, name] of [[0, 'what stays'], [2, 'what is added']] as const) s.bracket(x(i), x(i + 1) + w, heads - 16, name, { tone: 'soft' });
    if (!s.narrow) for (const i of [0, 4]) s.box(x(i) - 8, top - 8, w + 16, 2 * pitch + h + 16, { fill: 'none', radius: 4 });
    ['old', 'keep', 'new', 'add', 'after'].forEach((name, i) => s.text(x(i) + w / 2, heads, name, { size: 13.5, weight: 600 }));
    rows.forEach(([old, keep, add, says], i) => {
      const y = top + i * pitch, mid = y + h / 2, after = old * keep + 2 * add, filled = (value: number): Fill => (value ? 'violet' : 'white');
      const values: [number, Fill][] = [[old, filled(old)], [keep, 'white'], [2, 'amber'], [add, 'white'], [after, add ? 'amber' : filled(after)]];
      values.forEach(([value, fill], k) => s.box(x(k), y, w, h, { fill, label: String(value), size: 16, weight: 600, radius: k === 1 || k === 3 ? h / 2 : 2 }));
      ['×', '+', '×', '='].forEach((sign, k) => s.text((x(k) + w + x(k + 1)) / 2, mid, sign, { size: 17, weight: 500 }));
      s.text(s.pick(0, x0), s.pick(mid, y - 14), `slot ${i + 1}`, { anchor: 'start', size: 13.5, weight: s.pick(400, 600) });
      s.text(s.pick(x(4) + w + 16, x(4) + w), s.pick(mid, y - 14), says, { anchor: s.pick('start' as const, 'end' as const), size: 13.5 });
    });
    return top + 2 * pitch + h + s.pick(10, 2);
  },
};
