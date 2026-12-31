import { measure, type Area, type Drawing, type Fill, type Point, type Sheet } from './kit.ts';

// The drawings of "PyTorch from zero, 1: how a model learns".
// Blue is what goes in, violet is the model and its dials, green is a guess, coral is the error, the loss and the blame,
// amber is what is worked on now.
// Every number is worked out here from the elevator rides, or comes from experiments/pytorch-from-zero-1.

// ---------- the elevator ----------
const FLOORS = [1, 2, 4];
/** Timed while it moves: 3 seconds for each floor. */
const RIDES = [3, 6, 12];
/** Timed from the press of the button: 2 seconds more, for the doors. */
const DOORS = [5, 8, 14];

const mean = (list: number[]) => list.reduce((sum, value) => sum + value, 0) / list.length;
const misses = (w: number, b: number, truth: number[]) => FLOORS.map((x, i) => w * x + b - truth[i]);
const lossAt = (w: number, b = 0, truth = RIDES) => mean(misses(w, b, truth).map(miss => miss * miss));
const slopesAt = (w: number, b = 0, truth = RIDES): [forW: number, forB: number] => [mean(misses(w, b, truth).map((miss, i) => 2 * miss * FLOORS[i])), mean(misses(w, b, truth).map(miss => 2 * miss))];

// ---------- helpers ----------
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const r1 = (value: number) => Math.round(value * 10) / 10;
/** A number as it is printed: with a real minus, and with as many decimals as asked for. */
const say = (value: number, digits = 0, plus = false) => `${value < -1e-9 ? '−' : plus && value > 1e-9 ? '+' : ''}${Math.abs(value).toFixed(digits)}`;

/** Turns values into places on the sheet. */
function plot({ x, y, w, h }: Area, [x0, x1]: [number, number], [y0, y1]: [number, number]) {
  const px = (value: number) => x + ((value - x0) / (x1 - x0)) * w, py = (value: number) => y + h - ((value - y0) / (y1 - y0)) * h;
  return { px, py, at: (vx: number, vy: number): Point => [px(vx), py(vy)] };
}
/** Leaves out the points that nobody can see: those less than a quarter of a pixel away from the line without them. */
function sparse(points: Point[]): Point[] {
  if (points.length < 3) return points;
  const [ax, ay] = points[0], [bx, by] = points.at(-1)!, long = Math.hypot(bx - ax, by - ay);
  let far = 0, at = 0;
  points.forEach(([x, y], i) => { // how far this point is from the straight piece between the two ends
    const part = long ? Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / long ** 2)) : 0, off = Math.hypot(x - ax - part * (bx - ax), y - ay - part * (by - ay));
    if (off > far) { far = off; at = i; }
  });
  return far < 0.25 ? [points[0], points.at(-1)!] : [...sparse(points.slice(0, at + 1)).slice(0, -1), ...sparse(points.slice(at))];
}
/** Points as a path, each one counted from the point before it, which is shorter to write. */
function trace(points: Point[]) {
  const tenths = sparse(points).map(([x, y]) => [Math.round(x * 10), Math.round(y * 10)]), pair = (x: number, y: number) => `${x / 10}${y < 0 ? '' : ' '}${y / 10}`;
  return `M${pair(tenths[0][0], tenths[0][1])}l${tenths.slice(1).map(([x, y], i) => pair(x - tenths[i][0], y - tenths[i][1])).join(' ').replaceAll(' -', '-')}`;
}
/** A line through many points. It doesn't count as a line that labels must keep away from, so look at it. */
const stroke = (points: Point[], tone: string, width = 2, more = '') => `<path d="${trace(points)}" class="l-${tone}" style="stroke-width:${width}${more}"/>`;
const curve = (s: Sheet, f: (value: number) => Point, from: number, to: number, tone: string, width = 2, steps = 48) => s.raw(stroke(range(steps + 1).map(i => f(from + ((to - from) * i) / steps)), tone, width));

/** The first picture of the MNIST test set, a seven, 28 by 28. */
const SEVEN = 'iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAGFBMVEX////p6enCwsKPj49FRUUZGRkBAQEAAAATT/qBAAAAhklEQVR42r3Quw3CQAyA4d93tMDBAIg8RA2ZgAkYmQ14DABJJogsUYej4EA+iRp3n37Jsgx/Gg/UTdTECdCEogOexzdPlIWg01TvtGvhcUiE2MFmANxnp+wulm6GZTX2lqHNaugt/SpjNWAo24x+frVcjmoo+zOGLqhl+T0VgEXMKjf9+boXVNMekqVEFrIAAAAASUVORK5CYII=';

export const who: Drawing = {
  alt: 'Three ways to get from what goes in to an answer. First, a rule by hand: 4 floors go in, a person decided to look at the floors, a person wrote times 3, and out comes 12 seconds. Second, machine learning, as in this post: 4 floors go in, a person decided to look at the floors, but training sets the number w, and out comes 12 seconds. Third, deep learning, as in posts 2 and 3: a picture of a handwritten seven goes in, training finds out what to look at and also sets the numbers, and out comes the answer, a seven. Deep learning is drawn inside the frame of machine learning, because it is one kind of it.',
  draw(s) {
    const h = s.pick(46, 44), step = s.pick(88, 122), top = s.pick(32, 24), x = s.pick([178, 292, 444, 596], [0, 66, 150, 256]), w = s.pick([84, 122, 122, 66], [52, 70, 92, 56]);
    const seven = (left: number, y: number) => { s.box(left, y, h, h, { fill: 'blue' }); s.raw(`<image x="${left + 3}" y="${y + 3}" width="${h - 6}" height="${h - 6}" href="data:image/png;base64,${SEVEN}" style="image-rendering:pixelated"/>`); };
    const rows: [name: string, under: string, look: string, number: string, out: string][] = [
      ['A rule by hand', 'a person writes it', 'the floors', 'times 3', '12 s'],
      ['Machine learning', 'this post', 'the floors', 'times w', '12 s'],
      ['Deep learning', 'posts 2 and 3', 'found by\ntraining', 'many numbers', 'a 7'],
    ];
    const y = (i: number) => top + i * step + (i ? s.pick(12, 16) : 0);
    // machine learning is around the last two rows, deep learning around the last one
    const frame = (from: number, pad: number) => s.raw(`<rect x="${s.pick(-10 + pad, -8 + pad / 2)}" y="${y(from) - s.pick(26, 48) + pad}" width="${s.W + s.pick(20 - 2 * pad, 16 - pad)}" height="${y(2) + h + s.pick(20, 14) - pad - (y(from) - s.pick(26, 48) + pad)}" rx="6" style="fill:var(--violet-fill);fill-opacity:.2;stroke:var(--violet-line);stroke-dasharray:4 3"/>`);
    frame(1, 0);
    frame(2, s.pick(6, 5));
    if (!s.narrow) ['goes in', 'what to look at', 'the numbers', 'comes out'].forEach((name, i) => s.text(x[i] + w[i] / 2, 8, name, { size: 13.5, weight: 600 }));
    rows.forEach(([name, under, look, number, out], i) => {
      const at = y(i), mid = at + h / 2;
      if (s.narrow) { s.text(0, at - 16, name, { anchor: 'start', weight: 600 }); s.text(measure(name, 14, 600) + 8, at - 16, under, { anchor: 'start', size: 13, tone: 'soft' }); }
      else { s.text(8, mid - 9, name, { anchor: 'start', weight: 600 }); s.text(8, mid + 11, under, { anchor: 'start', size: 13, tone: 'soft' }); }
      if (i === 2) seven(x[0] + (w[0] - h) / 2, at); else s.box(x[0], at, w[0], h, { fill: 'blue', label: s.pick('4 floors', '4\nfloors'), size: s.pick(14, 13) });
      s.box(x[1], at, w[1], h, { fill: i === 2 ? 'violet' : 'white', label: s.narrow ? look.replace('the floors', 'the\nfloors') : look, size: s.pick(14, 13) });
      s.box(x[2], at, w[2], h, { fill: i ? 'violet' : 'white', label: s.narrow ? number.replace('many numbers', 'many\nnumbers') : number, size: s.pick(14, 13) });
      s.box(x[3], at, w[3], h, { fill: 'green', label: out });
      for (const k of [0, 1, 2]) s.arrow([[x[k] + w[k] - (i === 2 && !k ? (w[0] - h) / 2 : 0) + s.pick(5, 3), mid], [x[k + 1] - s.pick(5, 3), mid]], { tone: 'ink' });
    });
    const low = y(2) + h + s.pick(44, 38);
    return low + s.key(0, low, [['white', 'a person decides'], ['violet', 'training decides']]) - 4;
  },
};

/** A round dial with the settings 0 to 6. The hand points at `value`. */
function knob(s: Sheet, cx: number, cy: number, r: number, value: number) {
  const turn = (v: number) => ((135 + v * 45) * Math.PI) / 180, on = (v: number, far: number): Point => [cx + Math.cos(turn(v)) * far, cy + Math.sin(turn(v)) * far];
  s.raw(range(7).map(v => stroke([on(v, r + 3), on(v, r + 8)], 'ink', 1.25)).join(''));
  for (const v of range(7)) s.text(...on(v, r + 17), String(v), { size: 12, weight: v === value ? 600 : 400, tone: v === value ? 'ink' : 'soft' });
  s.raw(`<circle cx="${cx}" cy="${cy}" r="${r}" class="f-violet"/><circle cx="${cx}" cy="${cy}" r="${r * 0.62}" class="f-white" style="fill-opacity:.55"/>${stroke([[cx, cy], on(value, r - 3)], 'ink', 3.5)}<circle cx="${cx}" cy="${cy}" r="4.5" class="f-deep"/>`);
}

export const dial: Drawing = {
  alt: 'A model with one dial. On the left, three rides of 1, 2 and 4 floors go into a box. In the box is a dial with the settings 0 to 6, and it stands at 2, so the box multiplies by 2. On the right, its guesses come out: 2, 4 and 8 seconds. Beside them is what the stopwatch said: 3, 6 and 12 seconds.',
  draw(s) {
    const top = 26, h = 46, step = s.pick(58, 62), rows = FLOORS.length, low = top + (rows - 1) * step + h;
    const x = s.pick({ floors: 0, w0: 112, model: 170, wm: 210, guess: 438, wg: 74, real: 578, wr: 94 }, { floors: 0, w0: 46, model: 72, wm: 106, guess: 200, wg: 38, real: 270, wr: 42 });
    const head = (at: number, w: number, name: string) => s.text(at + w / 2, 8, name, { size: 13.5, weight: 600 });
    head(x.floors, x.w0, 'floors');
    head(x.model, x.wm, 'the model');
    head(x.guess, x.wg, s.pick('its guess', 'guess'));
    if (s.narrow) s.text(s.W, 8, 'stopwatch', { size: 13, weight: 600, anchor: 'end' }); else head(x.real, x.wr, 'the stopwatch');
    s.box(x.model, top, x.wm, low - top, { fill: 'white', radius: 6 });
    const cx = x.model + x.wm / 2, cy = top + s.pick(68, 72);
    knob(s, cx, cy, s.pick(38, 31), 2);
    s.text(cx, low - s.pick(24, 34), s.pick('the dial w is at 2: times 2', 'dial w at 2:\ntimes 2'), { size: 13, weight: 500 });
    FLOORS.forEach((floors, i) => {
      const y = top + i * step, mid = y + h / 2;
      s.box(x.floors, y, x.w0, h, { fill: 'blue' });
      // the building: four floors, and how many of them this ride goes up
      const cell = 8, bx = x.floors + s.pick(14, 7), by = y + (h - 4 * cell) / 2;
      s.cells(bx, by, 1, 4, [s.pick(14, 11), cell], 'white');
      s.raw(`<rect x="${bx}" y="${by + (4 - floors) * cell}" width="${s.pick(14, 11)}" height="${floors * cell}" fill="var(--blue)"/>`);
      s.text(bx + s.pick(26, 22), mid, s.pick(`${floors} ${floors === 1 ? 'floor' : 'floors'}`, `${floors}`), { anchor: 'start', weight: 500 });
      s.arrow([[x.floors + x.w0 + 6, mid], [x.model - 6, mid]], { tone: 'ink' });
      s.arrow([[x.model + x.wm + 6, mid], [x.guess - 6, mid]], { tone: 'ink' });
      s.box(x.guess, y, x.wg, h, { fill: 'green', label: `${floors * 2} s` });
      s.box(x.real, y, x.wr, h, { fill: 'white', label: `${RIDES[i]} s`, weight: 600 });
    });
    return low + 2;
  },
};

export const tensors: Drawing = {
  alt: 'Four boxes of numbers and the shape of each. One number, 3, has an empty shape. A list, 1 2 4, has the shape 3: three rides. A table with a row for each of the three rides and a column for each of the two facts, floors and seconds, has the shape 3, 2. A stack of two such tables, one for each day, has the shape 2, 3, 2: two days, three rides, two facts. The biggest container is counted first.',
  draw(s) {
    const c = s.pick(32, 30), wide = 2 * c, high = 3 * c, table = [[1, 3], [2, 6], [4, 12]];
    const grid = (x: number, y: number, rows: number[][]) => rows.forEach((row, j) => row.forEach((value, i) => s.box(x + i * c, y + j * c, c, c, { fill: 'blue', label: String(value) })));
    const name = (x: number, y: number, what: string, shape: string, count: string) => {
      s.text(x, y, what, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(x, y + 21, shape, { anchor: 'start', size: 13, mono: true });
      s.text(x, y + 41, count, { anchor: 'start', size: 13, tone: 'soft' });
    };
    const list = (x: number, y: number) => { grid(x, y, [[1, 2, 4]]); s.bracket(x + 2, x + high - 2, y - 8, '3 rides'); };
    /** A table with the names of its two directions. */
    const sheet = (x: number, y: number, up = 0) => { grid(x, y, table); s.brace(y + 2, y + high - 2, x - 8, '3 rides', { left: true, size: 13 }); if (!up) s.bracket(x + 2, x + wide - 2, y - 8, s.pick('2 facts: floors, seconds', '2 facts:\nfloors, seconds')); };
    /** Two tables, one behind the other. */
    const stack = (x: number, y: number) => {
      const back = 16;
      s.raw(`<g transform="translate(${x + back} ${y - back})">${range(6).map(i => `<rect x="${(i % 2) * c}" y="${Math.floor(i / 2) * c}" width="${c}" height="${c}" class="f-blue"/>`).join('')}</g><rect x="${x - 2}" y="${y - 2}" width="${wide + 4}" height="${high + 4}" style="fill:var(--sheet)"/>`);
      sheet(x, y, back);
      s.line([[x + wide + 6, y + high + 3], [x + wide + back + 7, y + high + 2 - back]]);
      s.text(x + wide + back + 6, y + high - 1, '2 days', { size: 13, anchor: 'start' });
    };
    const said: [string, string, string][] = [['One number', 'shape []', 'no list, so no count'], ['A list', 'shape [3]', '3 rides'], ['A table', 'shape [3, 2]', '3 rides, 2 facts'], ['A stack of tables', 'shape [2, 3, 2]', '2 days, 3 rides, 2 facts']];
    if (s.narrow) {
      const x = 212, at = [0, 84, 178, 330];
      said.forEach(([what, shape, count], i) => name(0, at[i] + 10, what, shape, i === 3 ? '2 days,\n3 rides,\n2 facts' : i ? count : 'nothing to count'));
      grid(x, at[0] + 4, [[3]]);
      list(x, at[1] + 26);
      sheet(x, at[2] + 36);
      stack(x - 44, at[3] + 24);
      return at[3] + 24 + high + 9;
    }
    const y = 44, low = y + high, xs = [0, 116, 306, 494];
    grid(xs[0], y + 2 * c, [[3]]);
    list(xs[1], y + 2 * c);
    sheet(xs[2], y);
    stack(xs[3] + 34, y);
    said.forEach(([what, shape, count], i) => name(i === 3 ? 500 : xs[i], low + 28, what, shape, i ? count : 'nothing to count'));
    return low + 78;
  },
};

export const squares: Drawing = {
  alt: 'A line of seconds. For each ride, a square stands between the guess and what the stopwatch said. The guess 2 is 1 second short of 3, so its square has a side of 1 and an area of 1. The guess 4 is 2 short of 6: a side of 2, an area of 4. The guess 8 is 4 short of 12: a side of 4, an area of 16. Together that is 21 small squares. Shared out over the three rides they are 7 each, and 7 is the loss.',
  draw(s) {
    const u = s.pick(28, 26), x0 = s.pick(-12, -14), top = 46, base = top + 4 * u, at = (seconds: number) => x0 + (seconds - 1) * u, errors = misses(2, 0, RIDES), total = errors.reduce((sum, error) => sum + error * error, 0);
    s.text(0, 8, 'Every miss, made into a square', { anchor: 'start', weight: 600 });
    s.line([[0, base], [at(12) + 11, base]], { tone: 'ink' });
    errors.forEach((error, i) => {
      const guess = 2 * FLOORS[i], real = RIDES[i], side = -error, mid = (at(guess) + at(real)) / 2;
      s.cells(at(guess), base - side * u, side, side, u, 'coral');
      s.text(mid, base - side * u - 12, String(error * error), { weight: 600 });
      s.box(at(guess) - 11, base + 7, 22, 22, { fill: 'green', label: String(guess), size: 13 });
      s.box(at(real) - 11, base + 7, 22, 22, { fill: 'white', label: String(real), size: 13 });
      s.text(mid, base + 45, `${FLOORS[i]} ${FLOORS[i] === 1 ? 'floor' : 'floors'}`, { size: 13, weight: 500 });
      s.text(mid, base + 63, `error ${say(error)}`, { size: 13, tone: 'soft' });
    });
    const y = s.pick(base + 92, base + 92);
    s.key(0, y, [['green', 'guess, in seconds'], ['white', 'stopwatch']]);
    // the same 21 squares, shared out
    const x = s.pick(672 - 7 * u, 0), start = s.pick(top, y + 62), gap = s.pick(14, 8);
    s.text(x, start - s.pick(38, 30), s.pick(`${total} squares, over 3 rides`, `The same ${total} squares, shared over 3 rides`), { anchor: 'start', weight: 600 });
    range(3).forEach(row => s.cells(x, start + row * (u + gap), 7, 1, u, 'coral'));
    const low = start + 3 * u + 2 * gap;
    if (s.narrow) { s.brace(start, low, x + 7 * u + 10, '7 each:\nthe loss is 7', { size: 13.5 }); return low + 2; }
    s.text(x, low + 20, `7 each, so the loss is ${total / 3}`, { anchor: 'start' });
    s.arrow([[at(12) + 30, top + 2 * u], [x - 24, top + 2 * u]], { tone: 'ink' });
    s.text((at(12) + 30 + x - 24) / 2, top + 2 * u - 16, 'share out', { size: 13 });
    return y + 10;
  },
};

/** Somebody with a blindfold stands on the ground at `from` and feels with the other foot at `to`. */
function walker(from: Point, to: Point) {
  const way = Math.sign(to[0] - from[0]), hip: Point = [from[0] + way * 4, from[1] - 19], neck: Point = [hip[0] - way * 1, hip[1] - 17], head: Point = [neck[0] + way * 1, neck[1] - 7], thick = ';stroke-linejoin:round';
  return stroke([from, [from[0] + way * 4, from[1] - 10], hip, [to[0] - way * 3, to[1] - 9], to], 'violet', 3.2, thick) + stroke([hip, neck], 'violet', 3.2)
    + stroke([[neck[0] - 11, neck[1] + 9], [neck[0], neck[1] + 4], [neck[0] + 11, neck[1] + 7]], 'violet', 2.8, thick)
    + `<circle cx="${r1(head[0])}" cy="${r1(head[1])}" r="6.5" class="f-violet"/>` + stroke([[head[0] - 6.5, head[1] - 1], [head[0] + 6.5, head[1] - 1]], 'ink', 3.2);
}

export const slope: Drawing = {
  alt: 'The loss for each setting of the dial, drawn as a bowl. With the dial at 2 the loss is 7 and the ground falls to the right: slope minus 14, so turn the dial up. At 4 the loss is 7 too, but the ground rises to the right: slope plus 14, so turn it down. At 3 the ground is flat: slope 0, the bottom. A magnifying glass over the place at 2 shows how the slope is found. From 2 to 2.01 the dial moves by 0.01 and the loss falls by 0.139, from 7 to 6.861. 0.139 divided by 0.01 is about 14, so 14 down for each 1 to the right.',
  draw(s) {
    const x0 = s.pick(232, 0), w = s.W - x0, top = 8, h = s.pick(226, 206), floor = top + h, bowl = s.pick(1.8, 1.8);
    const { px, py, at } = plot({ x: x0, y: top, w, h }, [1.1, 4.9], [0, 23]), tilt = (v: number) => Math.atan2(py(lossAt(v + 0.001)) - py(lossAt(v)), px(v + 0.001) - px(v));
    s.line([[x0, floor], [s.W, floor]]);
    s.text(px(3), top + 2, 'the loss', { size: 13.5, weight: 600 });
    s.text(x0, floor + 17, 'the dial', { anchor: 'start', size: 13.5, weight: 600 });
    for (const v of [2, 3, 4]) { s.line([[px(v), floor], [px(v), floor + 5]]); s.text(px(v), floor + 17, String(v), { size: 13 }); }
    curve(s, v => at(v, lossAt(v)), 3 - bowl, 3 + bowl, 'ink', 2);
    for (const v of [2, 3, 4]) { // the ground under the foot, and who stands there
      const [x, y] = at(v, lossAt(v)), a = tilt(v), long = 48;
      s.raw(stroke([[x - Math.cos(a) * long, y - Math.sin(a) * long], [x + Math.cos(a) * long, y + Math.sin(a) * long]], 'coral', 3));
      const reach = v === 2 ? 13 : v === 4 ? -13 : 12, low = v === 3 ? 1.5 : 1;
      const foot = (u: number): Point => { const [fx, fy] = at(u, lossAt(u)); return [fx, fy - low]; }, by = reach / (px(1) - px(0));
      s.raw(v === 3 ? walker(foot(3 - by / 2), foot(3 + by / 2)) : walker(foot(v), foot(v + by)));
    }
    const said = (x: number, y: number, name: string, what: string, anchor: 'start' | 'middle' | 'end') => { s.text(x, y, name, { anchor, weight: 600, size: 13.5 }); s.text(x, y + 18, what, { anchor, size: 13 }); };
    said(s.pick(px(1.98) - 16, 0), floor - s.pick(38, 46), 'slope −14', 'turn it up', s.pick('end', 'start') as 'end' | 'start');
    said(s.pick(px(4.02) + 16, s.W), floor - s.pick(38, 46), 'slope +14', 'turn it down', s.pick('start', 'end') as 'end' | 'start');
    said(px(3), floor - s.pick(80, 86), 'slope 0', 'the bottom', 'middle');
    // the magnifying glass over the place at 2
    const r = 74, cx = 76, cy = s.pick(102, floor + 74 + r), a = tilt(2), run = s.pick(56, 56), drop = Math.tan(a) * run, x1 = cx - run / 2, y1 = cy - drop / 2, [fx, fy] = at(2, lossAt(2)), far = Math.hypot(fx - cx, fy - cy);
    if (s.narrow) s.text(0, cy - r - 18, 'The place at 2, seen very close', { anchor: 'start', size: 13.5, weight: 600 });
    else { s.text(0, 8, 'The place at 2, seen very close', { anchor: 'start', size: 13.5, weight: 600 }); s.raw(stroke([[cx + ((fx - cx) / far) * r, cy + ((fy - cy) / far) * r], [fx - ((fx - cx) / far) * 9, fy - ((fy - cy) / far) * 9]], 'ink', 1.5)); s.raw(`<circle cx="${r1(fx)}" cy="${r1(fy)}" r="8" style="fill:none;stroke:var(--ink);stroke-width:1.5"/>`); }
    s.raw(`<circle cx="${cx}" cy="${cy}" r="${r}" class="f-white" style="stroke:var(--ink);stroke-width:2.5"/>`);
    s.raw(stroke([[cx - Math.cos(a) * (r - 1), cy - Math.sin(a) * (r - 1)], [cx + Math.cos(a) * (r - 1), cy + Math.sin(a) * (r - 1)]], 'coral', 3));
    s.raw(stroke([[x1, y1], [x1 + run, y1], [x1 + run, y1 + drop]], 'ink', 1.5));
    s.dot(x1, y1, 4, 'deep');
    s.dot(x1 + run, y1 + drop, 4, 'deep');
    s.text(x1 + run / 2 + 6, y1 - 12, '0.01', { size: 13, weight: 500 });
    s.text(x1 + run + 5, cy - 4, '0.139', { size: 12, weight: 500, anchor: 'start' });
    const [tx, ty] = s.pick([0, cy + r + 20], [cx + r + 14, cy - 30]);
    [s.pick('from 2 to 2.01 the loss falls', 'from 2 to 2.01'), s.pick('from 7 to 6.861, by 0.139', 'the loss falls 0.139'), s.pick('0.139 ÷ 0.01 = 13.9, about 14', '')].filter(Boolean).forEach((line, i) => s.text(tx, ty + i * 19, line, { size: 13, anchor: 'start' }));
    if (s.narrow) { s.text(tx, ty + 47, '0.139 ÷ 0.01 = 13.9', { size: 13, anchor: 'start' }); s.text(tx, ty + 66, 'about 14', { size: 13, anchor: 'start', weight: 600 }); }
    return s.pick(floor + 26, cy + r + 3);
  },
};

/** Gradient descent on the first rides, with one dial: every step as it is worked out. */
const WALK = (() => { let w = 2; return range(5).map(() => { const slope = slopesAt(w)[0], from = w, turn = -0.05 * slope; w += turn; return { from, slope, turn, to: w }; }); })();
/** 2.7, 2.91, 2.973, 2.992, 2.998: as many decimals as it takes to see that it still moves. */
const shown = (value: number) => String(Number(value.toFixed(3)));

export const steps: Drawing = {
  alt: 'A ball on the bowl of the loss takes five steps down. It starts with the dial at 2, where the loss is 7 and the slope is minus 14, and turns the dial by 0.05 times 14, which is 0.7. Now the dial is at 2.7 and the slope is minus 4.2, so the next step is 0.21, to 2.91. Then 0.063, to 2.973. Then 0.019, to 2.992. Then 0.006, to 2.998. The flatter the ground, the smaller the step, and all of it comes from the same rule.',
  draw(s) {
    const w = s.pick(372, 312), top = 8, h = s.pick(158, 140), { px, py, at } = plot({ x: 0, y: top, w, h }, [1.75, s.pick(4.25, 4.1)], [0, 10.4]), floor = top + h, beat = 1.4, row = 25, first = floor + 60;
    s.text(px(3), top + 2, 'the loss', { size: 13.5, weight: 600 });
    s.line([[0, floor], [w, floor]]);
    curve(s, v => at(v, lossAt(v)), 3 - 1.2, 3 + s.pick(1.2, 1.08), 'ink', 2);
    for (const v of [2, 3, 4]) { s.line([[px(v), floor], [px(v), floor + 5]]); s.text(px(v), floor + 17, String(v), { size: 13 }); }
    s.text(px(3.5), floor + 17, 'the dial', { size: 13.5, weight: 600 });
    // the rows under the bowl share its scale
    const cols = s.pick({ slope: 434, turn: 540, dial: 640 }, { slope: 214, turn: 0, dial: 286 });
    s.text(0, first - 20, 'the nudge', { size: 13, tone: 'soft', anchor: 'start' });
    s.text(cols.slope, first - 20, 'slope', { size: 13, tone: 'soft' });
    if (!s.narrow) s.text(cols.turn, first - 20, 'nudge', { size: 13, tone: 'soft' });
    s.text(cols.dial, first - 20, 'dial now', { size: 13, tone: 'soft' });
    s.raw(`<path d="M${r1(px(3))} ${r1(floor + 27)}V${first + 4 * row + 10}" class="l-soft dash"/>`);
    const ball = (v: number, fill: Fill) => s.dot(...at(v, lossAt(v)), 8, fill);
    ball(2, 'violet');
    s.text(px(2) + 13, py(7) - 13, 'loss 7', { size: 13, anchor: 'start' });
    WALK.forEach(({ from, slope, turn, to }, i) => {
      const y = first + i * row, begin = 0.4 + i * beat, path = range(9).map((k): Point => { const v = from + ((to - from) * k) / 8; return at(v, lossAt(v)); });
      s.at(begin, () => s.text(cols.slope, y, say(slope, [0, 1, 2, 2, 2][i]), { size: 13.5 }), { faint: true });
      s.at(begin + 0.25, () => {
        s.raw(`<rect x="${r1(px(from))}" y="${y - 6}" width="${r1(Math.max(1.5, px(to) - px(from)))}" height="12" class="f-violet"/>`);
        if (!s.narrow) s.text(cols.turn, y, `+${shown(turn)}`, { size: 13.5 });
      }, { faint: true });
      s.move(path, { at: begin + 0.35, seconds: 0.6, draw: () => s.dot(0, 0, 8, 'amber') });
      s.at(begin + 0.95, () => { ball(to, i === 4 ? 'amber' : 'violet'); if (!i) s.text(px(to) - 2, py(lossAt(to)) - 18, '0.63', { size: 13 }); });
      s.at(begin + 0.95, () => s.text(cols.dial, y, shown(to), { size: 13.5, weight: 600 }), { faint: true });
    });
    if (!s.narrow) {
      s.text(410, top + 24, 'The same rule at every step', { anchor: 'start', weight: 600 });
      s.text(410, top + 48, 'new dial = dial − 0.05 × slope', { anchor: 'start', size: 13.5 });
      s.text(410, top + 78, '2 − 0.05 × (−14) = 2.7', { anchor: 'start', size: 13.5 });
      s.text(410, top + 99, '2.7 − 0.05 × (−4.2) = 2.91', { anchor: 'start', size: 13.5 });
      return first + 4 * row + 12;
    }
    s.text(0, first + 4 * row + 32, 'The first one: 2 − 0.05 × (−14) = 2.7', { anchor: 'start', size: 13.5 });
    return first + 4 * row + 42;
  },
};

export const twoLines: Drawing = {
  alt: 'Two charts of the same three rides, timed from the press of the button: 1 floor 5 seconds, 2 floors 8, 4 floors 14. In the first, the best line of a model with one dial, 3.67 seconds for each floor. It has to start at 0 seconds and misses all three rides, by 1.33, 0.67 and 0.67 seconds, so a loss of 0.89 is left. In the second, a model with two dials: 3 seconds for each floor plus 2. Its line starts at 2 seconds, the time the doors take, and goes through all three rides. The loss is 0.',
  draw(s) {
    const w = s.pick(300, 288), h = s.pick(216, 204), left = 24, dot = 3.75, alone = FLOORS.reduce((sum, x, i) => sum + x * DOORS[i], 0) / FLOORS.reduce((sum, x) => sum + x * x, 0);
    const panel = (x: number, y: number, title: string, under: string, k: number, b: number) => {
      const { px, py, at } = plot({ x: x + left, y: y + 48, w: w - left, h }, [0, 4.7], [0, 16.5]), floor = y + 48 + h;
      s.text(x, y + 8, title, { anchor: 'start', weight: 600 });
      s.text(x, y + 28, under, { anchor: 'start', size: 13 });
      s.line([[px(0), y + 48], [px(0), floor], [x + w, floor]]);
      for (const v of [0, 1, 2, 4]) s.text(px(v), floor + 14, String(v), { size: 13 });
      s.text(px(3), floor + 14, 'floors', { size: 13, tone: 'soft' });
      s.text(px(0) + 8, y + 52, 'seconds', { size: 13, tone: 'soft', anchor: 'start' });
      for (const v of [5, 10, 15]) { s.rule(py(v), px(0), x + w); s.text(px(0) - 7, py(v), String(v), { size: 13, anchor: 'end' }); }
      s.raw(stroke([at(0, b), at(4.6, 4.6 * k + b)], 'violet', 2.5));
      FLOORS.forEach((floors, i) => {
        const miss = k * floors + b - DOORS[i], [cx, cy] = at(floors, DOORS[i]);
        if (Math.abs(miss) > 0.01) {
          s.raw(stroke([[cx, cy], at(floors, k * floors + b)], 'coral', 4.5));
          const off = `${Math.abs(miss).toFixed(2)} s`, side = `too ${miss < 0 ? 'low' : 'high'}`;
          if (i === 1) s.text(cx + 12, cy + 14, `${off} ${side}`, { size: 13, anchor: 'start' });
          else [off, side].forEach((line, k) => s.text(cx + (i ? 10 : -9), cy + (i ? 12 : -26) + k * 17, line, { size: 13, anchor: i ? 'start' : 'end' }));
        } else s.text(cx + 12, cy + 12, `${DOORS[i]} s`, { size: 13, anchor: 'start' });
        s.raw(`<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${dot}" class="f-blue" style="stroke-width:1.5"/>`);
      });
      return { px, py, floor };
    };
    const one = panel(0, 0, `One dial: ${alone.toFixed(2)} × floors`, `the best it can do: loss ${lossAt(alone, 0, DOORS).toFixed(2)}`, alone, 0);
    const [x, y] = s.pick([672 - w, 0], [0, h + 104]), two = panel(x, y, 'Two dials: 3 × floors + 2', `loss ${lossAt(3, 2, DOORS)}`, 3, 2);
    s.raw(stroke([[two.px(0), two.py(0)], [two.px(0), two.py(2)]], 'amber', 5));
    s.text(two.px(0) + 34, two.py(0.95), '0 floors: 2 s for the doors', { size: 13, anchor: 'start' });
    s.text(one.px(0) + 34, one.py(0.95), '0 floors: 0 s, which is wrong', { size: 13, anchor: 'start' });
    return two.floor + 24;
  },
};

/** Gradient descent on the rides with the doors, with two dials: where w and b stand after each of 200 steps. */
const DESCENT = (() => { let [w, b] = [0, 0]; return [[0, 0] as Point, ...range(200).map((): Point => { const [forW, forB] = slopesAt(w, b, DOORS); w -= 0.05 * forW; b -= 0.05 * forB; return [w, b]; })]; })();
/** The settings that the map shows, and the losses that have a line on it: one for every 10. */
type Land = { w: [number, number]; b: [number, number]; levels: number[] };
const LAND: Land = { w: [-0.3, 4.7], b: [-0.35, 3.05], levels: range(11).map(i => 110 - i * 10) };

/** All settings with a loss of at most `level`, as the points around them. The place with no loss is w = 3, b = 2. */
function basin(level: number, land: Land) {
  // the loss is 7u² + (14/3)uv + v², with u and v counted from the lowest place: an ellipse, turned a little
  const [a, half, c] = [7, 7 / 3, 1], root = Math.hypot((a - c) / 2, half), long = 4 - root, short = 4 + root, turn = 0.5 * Math.atan2(2 * half, a - c);
  const count = 180, around = range(count).map((i): Point => {
    const t = (i / count) * 2 * Math.PI, p = Math.sqrt(level / short) * Math.cos(t), q = Math.sqrt(level / long) * Math.sin(t);
    return [3 + p * Math.cos(turn) - q * Math.sin(turn), 2 + p * Math.sin(turn) + q * Math.cos(turn)];
  });
  // cut it off at the four edges of the map
  let shape = around;
  const cuts: [axis: 0 | 1, limit: number, sign: 1 | -1][] = [[0, land.w[0], 1], [0, land.w[1], -1], [1, land.b[0], 1], [1, land.b[1], -1]];
  for (const [axis, limit, sign] of cuts) {
    const keeps = (point: Point) => (point[axis] - limit) * sign >= -1e-9;
    shape = shape.flatMap((point, i) => {
      const before = shape.at(i - 1)!, cross = (): Point => { const part = (limit - before[axis]) / (point[axis] - before[axis]); return [before[0] + (point[0] - before[0]) * part, before[1] + (point[1] - before[1]) * part]; };
      return keeps(point) ? (keeps(before) ? [point] : [cross(), point]) : keeps(before) ? [cross()] : [];
    });
  }
  return shape;
}
/** Puts points between two points that are far apart, so that an edge can bend, and leaves out points that are too close. */
const smooth = (shape: Point[], gap: number, place: (point: Point) => Point) => {
  const out: Point[] = [];
  shape.forEach((point, i) => {
    const next = shape[(i + 1) % shape.length], [ox, oy] = place(shape.at(i - 1)!), [ax, ay] = place(point), [bx, by] = place(next), parts = Math.max(1, Math.round(Math.hypot(bx - ax, by - ay) / gap));
    const bend = Math.abs(Math.sin(Math.atan2(by - ay, bx - ax) - Math.atan2(ay - oy, ax - ox))) > 0.3; // a corner always stays
    for (let k = 0; k < parts; k++) { const here = place([point[0] + ((next[0] - point[0]) * k) / parts, point[1] + ((next[1] - point[1]) * k) / parts]); if (!out.length || (bend && !k) || Math.hypot(here[0] - out.at(-1)![0], here[1] - out.at(-1)![1]) > gap * 0.7) out.push(here); }
  });
  return out;
};
const patch = (points: Point[], look: string) => `<path d="${trace(points)}Z" ${look}/>`;

/** The ground, drawn by `place`: a band for each height, the higher the redder, and a dashed line around the lowest place. */
function ground(s: Sheet, place: (point: Point) => Point, gap: number, land = LAND) {
  const [w0, w1] = land.w, [b0, b1] = land.b, look = (level: number) => `style="fill:color-mix(in srgb, var(--coral-fill) ${Math.min(100, Math.round(level * 0.95))}%, #fff)"`;
  s.raw(`<g style="stroke:var(--coral-line);stroke-width:1">${patch(smooth([[w0, b0], [w1, b0], [w1, b1], [w0, b1]], gap, place), look(120))}${land.levels.map((level, i) => patch(smooth(basin(level, land), gap, place), look(land.levels[i + 1] ?? 0))).join('')}</g>`);
  s.raw(patch(smooth(basin(1, land), gap / 2, place), 'class="dash" style="stroke:var(--coral-line);stroke-width:1.25"'));
}
/** A label on a coloured ground, with a pale edge around its letters. */
function over(s: Sheet, x: number, y: number, text: string, options: Parameters<Sheet['text']>[3] & { size: number }) {
  s.raw(`<text x="${r1(x)}" y="${r1(y + options.size * 0.35)}" font-size="${options.size}"${options.weight ? ` font-weight="${options.weight}"` : ''}${options.anchor === 'start' ? '' : ` text-anchor="${options.anchor ?? 'middle'}"`} style="fill:#fff;stroke:#fff;stroke-width:4;stroke-linejoin:round;opacity:.8">${text}</text>`);
  s.text(x, y, text, options);
}

export const valley: Drawing = {
  alt: 'The loss for every setting of two dials, w and b, drawn twice. First as a landscape: a long valley with steep sides and a nearly level floor. Then the same valley from above, as a map. Each line on the map joins settings with the same loss, and there is a line for every 10. Lines close together mean steep, lines far apart mean nearly level. The real path of 200 steps starts at w 0 and b 0, with a loss of 95. One step takes it down almost to the floor, to 2.57 and 0.90. After two steps it is on the floor, at 3.13 and 1.11. Then it creeps along the floor: after 50 steps it is at 3.11 and 1.68, after 200 steps at 3.01 and 1.98. The lowest place is at 3 and 2.',
  draw(s) {
    const head = (x: number, y: number, name: string) => s.text(x, y, name, { anchor: 'start', weight: 600 });
    const dots: [step: number, name: string][] = [[0, 'start'], [1, 'after 1 step'], [2, 'after 2'], [10, 'after 10'], [50, 'after 50'], [200, 'after 200']];
    /** The way down, on the ground that `place` draws. */
    const route = (place: (point: Point) => Point) => {
      const line: Point[] = [];
      DESCENT.slice(0, 4).forEach((point, i) => { const before = DESCENT[i - 1]; if (before) for (const k of range(12).slice(1).map(n => n / 12)) line.push(place([before[0] + (point[0] - before[0]) * k, before[1] + (point[1] - before[1]) * k])); line.push(place(point)); });
      for (const i of [6, 10, 20, 30, 50, 75, 100, 140, 200]) line.push(place(DESCENT[i]));
      s.raw(stroke(line, 'violet', 3));
      const spot = (i: number, r: number, look: string) => { const [x, y] = place(DESCENT[i]); return `<circle cx="${r1(x)}" cy="${r1(y)}" r="${r}"${look}/>`; };
      s.raw(`<g class="f-white" style="stroke:var(--violet);stroke-width:1.75">${dots.slice(0, -1).map(([i]) => spot(i, 4, '')).join('')}</g>${spot(200, 5.5, ' class="f-violet" style="stroke:var(--ink);stroke-width:1.75"')}`);
    };
    // the landscape: w runs to the right, b runs away from us, and the loss is the height
    const [w0, w1] = LAND.w, [b0, b1] = LAND.b, wide = s.pick(310, 292), skew = 17, per = (wide - (b1 - b0) * skew) / (w1 - w0), deep = 27, tall = 1.2, base = s.pick(206, 206), thick = 22;
    const land = ([w, b]: Point): Point => [(w - w0) * per + (b - b0) * skew, base - (b - b0) * deep - lossAt(w, b, DOORS) * tall];
    const foot = ([w, b]: Point): Point => [(w - w0) * per + (b - b0) * skew, base - (b - b0) * deep + thick];
    const edge = (from: Point, to: Point) => range(13).map((i): Point => [from[0] + ((to[0] - from[0]) * i) / 12, from[1] + ((to[1] - from[1]) * i) / 12]);
    head(0, 8, 'The loss as a landscape');
    s.raw(patch([...edge([w1, b0], [w1, b1]).map(land), foot([w1, b1]), foot([w1, b0])], 'style="fill:var(--grey-line);stroke:var(--coral-line);stroke-width:1"'));
    s.raw(patch([...edge([w0, b0], [w1, b0]).map(land), foot([w1, b0]), foot([w0, b0])], 'style="fill:var(--grey-fill);stroke:var(--coral-line);stroke-width:1"'));
    ground(s, land, 8);
    route(land);
    for (const v of [0, 1, 2, 3, 4]) s.text(foot([v, b0])[0], base + thick + 13, String(v), { size: 13 });
    s.text(foot([0.5, b0])[0], base + thick + 13, 'w', { size: 13, weight: 600 });
    for (const v of [0, 1, 2, 3]) { const [bx, by] = foot([w1, v]); s.text(bx + 12, by + 5, String(v), { size: 13 }); }
    s.text(foot([w1, 1.5])[0] + 26, foot([w1, 1.5])[1] + 8, 'b', { size: 13, weight: 600 });
    const label = (i: number, dx: number, dy: number, text: string) => { const [lx, ly] = land(DESCENT[i]); over(s, lx + dx, ly + dy, text, { size: 13, weight: 500, anchor: 'start' }); };
    label(0, 9, -11, `loss ${lossAt(0, 0, DOORS).toFixed(0)}`);
    label(1, -34, 20, `loss ${lossAt(...DESCENT[1], DOORS).toFixed(1)}`);
    label(200, 10, -8, 'loss 0');
    // the map
    const [x, y] = s.pick([378, 0], [36, base + thick + 132]), w = s.pick(294, 276), h = s.pick(244, 232), top = y + 24;
    const { px, py } = plot({ x, y: top, w, h }, LAND.w, LAND.b), map = ([a, b]: Point): Point => [px(a), py(b)];
    head(s.pick(x, 0), y + 8, 'The same valley from above');
    ground(s, map, 7);
    for (const level of [40, 30, 20, 10]) { const u = (b: number) => { const v = b - 2; return 3 + (-(14 / 3) * v - Math.sqrt((196 / 9) * v * v - 28 * (v * v - level))) / 14; }; over(s, px(u(2.72)) - (level === 40 ? 14 : 0), py(2.72), level === 40 ? 'loss 40' : String(level), { size: 12 }); }
    route(map);
    dots.forEach(([i, name]) => { const [dx, dy] = map(DESCENT[i]); if (i < 2) over(s, dx + (i ? 2 : 10), dy + (i ? 20 : 9), name, { size: 13, weight: 500, anchor: 'start' }); else over(s, dx + 10, dy + (i === 2 ? 6 : 0), name, { size: 13, weight: 500, anchor: 'start' }); });
    for (const v of [0, 1, 2, 3, 4]) s.text(px(v), top + h + 13, String(v), { size: 13 });
    for (const v of [0, 1, 2, 3]) s.text(x - 7, py(v), String(v), { size: 13, anchor: 'end' });
    s.text(px(2.2), top + h + 32, 'w, seconds for each floor', { size: 13 });
    s.text(x - 27, py(1.4), 'b, seconds added', { size: 13, turn: true });
    // how to read it
    const guide = base + thick + 42;
    const lines = (gap: number, gy: number, more = '') => s.raw(range(3).map(k => stroke([[k * gap + 1, gy - 7], [k * gap + 1, gy + 7]], 'coral', 1.25, more)).join(''));
    const rows: [text: string, draw: (gy: number) => void][] = [
      ['the lines close together: steep', gy => lines(4, gy)],
      ['the lines far apart: nearly level', gy => lines(11, gy)],
      ['the dashed line: a loss of 1', gy => s.raw(stroke([[1, gy], [23, gy]], 'coral', 1.25, ';stroke-dasharray:4 3'))],
    ];
    rows.forEach(([text, draw], i) => { draw(guide + i * 21); s.text(34, guide + i * 21, text, { size: 13, anchor: 'start' }); });
    return Math.max(top + h + 42, guide + 52);
  },
};

/** A tag that points where the blame goes. Returns the box around it. */
function tag(s: Sheet, x: number, y: number, w: number, h: number, label: string, way: 'left' | 'right' | 'up' | 'down') {
  const t = 8, points: Point[] = way === 'left' ? [[x, y + h / 2], [x + t, y], [x + w, y], [x + w, y + h], [x + t, y + h]] : way === 'right' ? [[x + w, y + h / 2], [x + w - t, y + h], [x, y + h], [x, y], [x + w - t, y]] : way === 'down' ? [[x + w / 2, y + h], [x, y + h - t], [x, y], [x + w, y], [x + w, y + h - t]] : [[x + w / 2, y], [x + w, y + t], [x + w, y + h], [x, y + h], [x, y + t]];
  s.raw(`<path d="M${points.map(point => point.map(r1).join(' ')).join('L')}Z" class="f-coral"/>`);
  s.text(x + w / 2 + (way === 'left' ? 3 : way === 'right' ? -3 : 0), y + h / 2 + (way === 'up' ? 3 : way === 'down' ? -3 : 0), label, { weight: 600 });
  return { x, y, w, h };
}

export const blame: Drawing = {
  alt: 'One ride goes through a chain of four small boxes and the blame comes back. Forward: 4 floors times w, which is 2, is 8. Plus b, which is 1, is 9, the guess. Minus the 14 seconds of the stopwatch is minus 5, the error. Squared it is 25, the loss. Then back, from the end to the start. The blame starts with a 1 at the loss. The square: twice the error is minus 10, and 1 times minus 10 is minus 10. The minus box passes minus 10 on. The plus box passes minus 10 on to both sides, so b gets minus 10. The times box multiplies minus 10 by the 4 floors, so w gets minus 40. At every box, the blame that comes in times the slope of the box is the blame that goes out.',
  draw(s) {
    const ops: [sign: string, name: string][] = [['×', 'times'], ['+', 'plus'], ['−', 'minus'], ['( )²', 'squared']], forth: [value: string, name: string, fill: Fill][] = [['8', '', 'green'], ['9', 'guess', 'green'], ['−5', 'error', 'coral'], ['25', 'loss', 'coral']];
    const sums = ['−10 × 4', '−10 × 1', '−10 × 1', '1 × (−10)'], why = ['times the floors', 'on to both sides', 'passes it on', s.pick('twice the error: −10', 'twice −5: −10')], back = ['', '−10', '−10', '−10'];
    /** When the number leaves box i on the way forward, and when the blame leaves it on the way back. */
    const go = (i: number) => 0.35 + i * 0.8, turn = 3.65, home = (i: number) => 4.35 + (3 - i) * 1.05;
    if (s.narrow) {
      const top = 24, pitch = 112, op = { x: 54, w: 60, h: 42 }, cx = op.x + op.w / 2, chip = { w: 40, h: 26 }, dial = { x: 137, w: 52, h: 30 }, sum = { x: 210, w: 102, h: 44 }, sx = sum.x + sum.w / 2;
      const mid = (i: number) => top + i * pitch + op.h / 2, low = (i: number) => mid(i) + 34;
      s.text(op.x + op.w / 2, 7, 'numbers', { size: 13, weight: 600 });
      s.text(sx, 7, 'blame', { size: 13, weight: 600 });
      ops.forEach(([sign, name], i) => {
        const y = mid(i), box = s.box(op.x, y - op.h / 2, op.w, op.h, { label: sign, sub: name, size: 15 }), under = y + pitch / 2 + (i === 3 ? 18 : 0);
        const [value, called, colour] = forth[i], time = go(i);
        s.lit(box, time, time + 0.55);
        s.arrow([[cx, y + op.h / 2 + 4], [cx, under - chip.h / 2 - 4]], { tone: 'ink' });
        s.at(time + 0.4, () => s.box(cx - chip.w / 2, under - chip.h / 2, chip.w, chip.h, { fill: colour, label: value, weight: 600 }), { faint: true });
        if (called) s.text(cx - chip.w / 2 - 7, under, called, { size: 13, tone: 'soft', anchor: 'end' });
        if (i < 3) s.arrow([[cx, under + chip.h / 2 + 4], [cx, y + pitch - op.h / 2 - 4]], { tone: 'ink' });
        // the way back
        const lane = low(i), sumBox = { x: sum.x, y: lane - sum.h / 2, w: sum.w, h: sum.h }, then = home(i);
        s.at(then, () => s.box(sumBox.x, sumBox.y, sumBox.w, sumBox.h, { label: sums[i], sub: why[i], weight: 600 }), { faint: true });
        s.lit(sumBox, then, then + 0.6);
        if (i > 0) {
          const gap = (lane - sum.h / 2 + low(i - 1) + sum.h / 2) / 2;
          s.arrow([[sx, lane - sum.h / 2 - 3], [sx, gap + 16]], { tone: 'coral' });
          s.arrow([[sx, gap - 16], [sx, low(i - 1) + sum.h / 2 + 3]], { tone: 'coral' });
          s.at(then + 0.5, () => tag(s, sx - 22, gap - 13, 44, 26, back[i], 'up'), { faint: true });
        }
      });
      // what comes from outside
      s.box(0, mid(0) - 17, 34, 34, { fill: 'blue', label: '4' });
      s.text(0, mid(0) + 27, 'floors', { size: 13, tone: 'soft', anchor: 'start' });
      s.box(0, mid(2) - 17, 34, 34, { fill: 'white', label: '14' });
      s.text(0, mid(2) + 30, 'stopwatch', { size: 13, tone: 'soft', anchor: 'start' });
      for (const i of [0, 2]) s.arrow([[38, mid(i)], [op.x - 5, mid(i)]], { tone: 'ink' });
      ([['w = 2', '−40'], ['b = 1', '−10']] as const).forEach(([name, blamed], i) => {
        const y = mid(i), tagTop = y + dial.h / 2 + 5, box = s.box(dial.x, y - dial.h / 2, dial.w, dial.h, { fill: 'violet', label: name, weight: 600 });
        s.arrow([[dial.x - 5, y], [op.x + op.w + 5, y]], { tone: 'ink' });
        s.arrow([[sum.x - 4, low(i)], [dial.x + dial.w + 4, low(i)]], { tone: 'coral' });
        s.at(home(i) + 0.6, () => tag(s, dial.x, tagTop, dial.w, 28, blamed, 'up'), { faint: true });
        s.lit({ x: box.x, y: box.y, w: box.w, h: tagTop + 28 - box.y }, home(i) + 0.9, home(i) + 1.5);
      });
      const end = mid(3) + pitch / 2 + 18;
      const one = (cx + chip.w / 2 + sx) / 2;
      s.line([[cx + chip.w / 2 + 5, end], [one - 19, end]], { tone: 'coral' });
      s.arrow([[one + 19, end], [sx, end], [sx, low(3) + sum.h / 2 + 4]], { tone: 'coral' });
      s.at(turn, () => tag(s, one - 15, end - 13, 30, 26, '1', 'right'), { faint: true });
      s.move([[one + 24, end], [sx, end], [sx, low(3) + sum.h / 2 + 10]], { at: turn + 0.2, seconds: 0.5 });
      s.text(one, end + 24, 'and back', { size: 13 });
      return end + 34;
    }
    const c = (i: number) => 46 + i * 167, op = { w: 76, h: 44, y: 78 }, mid = op.y + op.h / 2, chip = { w: 40, h: 28 }, dial = { w: 76, h: 34, y: 158 }, tagTop = 210, sum = { w: 82, h: 38, y: 264 }, low = sum.y + sum.h / 2;
    s.text(130, 8, 'The way forward: each box does one small sum', { anchor: 'start', weight: 600 });
    ops.forEach(([sign, name], i) => {
      const x = c(i), box = s.box(x - op.w / 2, op.y, op.w, op.h, { label: sign, sub: name, size: 15 }), [value, called, colour] = forth[i], time = go(i), next = i < 3 ? (x + c(i + 1)) / 2 : 648;
      s.lit(box, time, time + 0.55);
      s.arrow([[x + op.w / 2 + 5, mid], [next - chip.w / 2 - 5, mid]], { tone: 'ink' });
      s.at(time + 0.4, () => s.box(next - chip.w / 2, mid - chip.h / 2, chip.w, chip.h, { fill: colour, label: value, weight: 600 }), { faint: true });
      if (called) s.text(next, mid - chip.h / 2 - 12, called, { size: 13, tone: 'soft' });
      if (i < 3) s.arrow([[next + chip.w / 2 + 5, mid], [c(i + 1) - op.w / 2 - 5, mid]], { tone: 'ink' });
      // the way back
      const then = home(i), sumBox = { x: x - sum.w / 2, y: sum.y, w: sum.w, h: sum.h };
      s.at(then, () => s.box(sumBox.x, sumBox.y, sumBox.w, sumBox.h, { label: sums[i], weight: 600 }), { faint: true });
      s.lit(sumBox, then, then + 0.6);
      s.text(x, sum.y + sum.h + 14, why[i], { size: 13, tone: 'soft' });
      if (i > 0) {
        const between = (x + c(i - 1)) / 2;
        s.arrow([[x - sum.w / 2 - 4, low], [between + 27, low]], { tone: 'coral' });
        s.arrow([[between - 27, low], [c(i - 1) + sum.w / 2 + 4, low]], { tone: 'coral' });
        s.at(then + 0.5, () => tag(s, between - 23, low - 14, 46, 28, back[i], 'left'), { faint: true });
      }
    });
    s.box(c(0) - 38, 24, 76, 32, { fill: 'blue', label: '4 floors' });
    s.box(c(2) - 56, 24, 112, 32, { fill: 'white', label: 'stopwatch 14 s' });
    for (const i of [0, 2]) s.arrow([[c(i), 60], [c(i), op.y - 5]], { tone: 'ink' });
    ([['w = 2', '−40'], ['b = 1', '−10']] as const).forEach(([name, blamed], i) => {
      const x = c(i), box = s.box(x - dial.w / 2, dial.y, dial.w, dial.h, { fill: 'violet', label: name, weight: 600 });
      s.arrow([[x, dial.y - 5], [x, op.y + op.h + 5]], { tone: 'ink' });
      s.arrow([[x, sum.y - 4], [x, tagTop + 33]], { tone: 'coral' });
      s.at(home(i) + 0.6, () => tag(s, x - dial.w / 2, tagTop - 13, dial.w, 34, blamed, 'up'), { faint: true });
      s.lit({ x: box.x, y: box.y, w: box.w, h: tagTop + 21 - box.y }, home(i) + 0.9, home(i) + 1.5);
    });
    s.line([[648, mid + chip.h / 2 + 5], [648, 178]], { tone: 'coral' });
    s.arrow([[648, 212], [648, low], [c(3) + sum.w / 2 + 5, low]], { tone: 'coral' });
    s.at(turn, () => tag(s, 632, 181, 32, 28, '1', 'down'), { faint: true });
    s.move([[648, 219], [648, low], [c(3) + sum.w / 2 + 12, low]], { at: turn + 0.2, seconds: 0.5 });
    s.text(296, 170, 'The way back: who is to blame?', { anchor: 'start', weight: 600 });
    s.text(296, 194, 'blame that comes in × the slope of the box\n= blame that goes out', { anchor: 'start', size: 13.5 });
    return sum.y + sum.h + 24;
  },
};

export const twice: Drawing = {
  alt: 'One number is used in two places. The dial w stands at 3, and both sides of a times box take their number from it: 3 times 3 is 9. On the way back each side gets the other number, 3, as its blame. Both arrive at the same w and are added up: 3 plus 3 is 6. A nudge says the same: with w at 3.01 the answer is 9.0601. That is 0.0601 more for 0.01, so about 6 for each 1.',
  draw(s) {
    const top = 32, w = s.pick(84, 78), box = s.pick(222, 172), bw = s.pick(84, 68), h = 118, out = s.pick(box + bw + 34, 270), from = w + 5, to = box - 5, at = (from + to) / 2, forth = [top + 15, top + 33], back = [top + 68, top + 98];
    s.text(0, 8, 'One dial, used in two places', { anchor: 'start', weight: 600 });
    s.box(0, top + 4, w, 40, { fill: 'violet', label: 'w = 3', weight: 600 });
    tag(s, 0, top + 50, w, 64, '3 + 3 = 6', 'up');
    s.box(box, top, bw, h, { fill: 'white' });
    s.text(box + bw / 2, top + h / 2 - 9, '×', { size: 18, weight: 500 });
    s.text(box + bw / 2, top + h / 2 + 11, 'times', { size: 13, tone: 'soft' });
    for (const y of forth) s.arrow([[from, y], [to, y]], { tone: 'ink' });
    for (const y of back) { s.arrow([[to, y], [at + 20, y]], { tone: 'coral' }); s.arrow([[at - 20, y], [from, y]], { tone: 'coral' }); tag(s, at - 15, y - 12, 30, 24, '3', 'left'); }
    s.arrow([[box + bw + 5, top + h / 2], [out - 5, top + h / 2]], { tone: 'ink' });
    s.box(out, top + h / 2 - 17, s.pick(48, 42), 34, { fill: 'green', label: '9', weight: 600 });
    const [x, y] = s.pick([430, top + 20], [0, top + h + 24]);
    s.text(x, y, 'Each side gets the other number', { anchor: 'start', size: 13.5, weight: 600 });
    s.text(x, y + 20, 'and w collects both.', { anchor: 'start', size: 13.5 });
    s.text(x, y + 50, 'The check: 3.01 × 3.01 = 9.0601,', { anchor: 'start', size: 13.5 });
    s.text(x, y + 70, 'about 6 more for each 1.', { anchor: 'start', size: 13.5 });
    return s.pick(top + h + 2, y + 80);
  },
};

/** The first rides with one dial, 30 steps from w = 2 with a rate of 0.05: with an empty `grad` before every step, and with one that is never emptied. */
const PILE = (() => {
  const run = (clear: boolean) => { let [w, grad] = [2, 0]; const dials = [w], grads: number[] = [], fresh: number[] = []; for (const _ of range(30)) { const slope = slopesAt(w)[0]; grad = clear ? slope : grad + slope; w -= 0.05 * grad; dials.push(w); grads.push(grad); fresh.push(slope); } return { dials, grads, fresh }; };
  return { clean: run(true), piled: run(false) };
})();

export const pile: Drawing = {
  alt: 'Two charts over 30 steps. Above, the dial. When the bucket is emptied before every step, the dial goes from 2 to 3 within five steps and stays there. When it is never emptied, the dial swings between 1.9 and 4.1 and never comes to rest. Below, what is in the bucket, w.grad, when nobody empties it, as bars, and the new slope of each step, as dots. Step 3 starts with the dial at 3.61, already past 3. The new slope, plus 8.5, says turn back. The bucket, minus 9.7, still says go on. So the dial goes on, to 4.09.',
  draw(s) {
    const left = 30, w = s.pick(458, 312) - left, top = s.pick(28, 62), h1 = s.pick(136, 130), y2 = top + h1 + s.pick(64, 64), h2 = s.pick(120, 112), { clean, piled } = PILE;
    const up = plot({ x: left, y: top, w, h: h1 }, [0, 30.4], [1.7, 4.3]), down = plot({ x: left, y: y2, w, h: h2 }, [0, 30.4], [-20, 20]), step = (w / 30.4) * 0.62;
    // step 3, in both charts
    for (const [y, h] of [[top - 4, h1 + 8], [y2 - 4, h2 + 8]]) s.raw(`<rect x="${r1(up.px(2))}" y="${y}" width="${r1(up.px(3) - up.px(2))}" height="${h}" style="fill:var(--amber-fill);fill-opacity:.75"/>`);
    s.text(0, 8, 'The dial', { anchor: 'start', weight: 600 });
    for (const v of [2, 3, 4]) { s.rule(up.py(v), left, left + w); s.text(left - 8, up.py(v), String(v), { size: 13, anchor: 'end' }); }
    s.raw(stroke(piled.dials.map((v, i) => up.at(i, v)), 'coral', 2) + stroke(clean.dials.map((v, i) => up.at(i, v)), 'violet', 3));
    s.raw(piled.dials.map((v, i) => { const [x, y] = up.at(i, v); return `<circle cx="${r1(x)}" cy="${r1(y)}" r="2.8" class="f-coral"/>`; }).join(''));
    s.text(up.px(2) - 6, up.py(piled.dials[2]) - 3, piled.dials[2].toFixed(2), { size: 12, anchor: 'end' });
    s.text(up.px(3) + 7, up.py(piled.dials[3]) - 5, piled.dials[3].toFixed(2), { size: 12, anchor: 'start' });
    // what is in w.grad
    s.text(0, y2 - 24, s.pick('What is in the bucket (w.grad) when nobody empties it', 'In the bucket (w.grad), never emptied'), { anchor: 'start', weight: 600 });
    for (const v of [-20, 0, 20]) { s.rule(down.py(v), left, left + w); s.text(left - 6, down.py(v), say(v), { size: 13, anchor: 'end' }); }
    s.raw(piled.grads.map((v, i) => { const x = down.px(i + 0.5) - step / 2, y = Math.min(down.py(0), down.py(v)); return `<rect x="${r1(x)}" y="${r1(y)}" width="${r1(step)}" height="${r1(Math.abs(down.py(v) - down.py(0)))}" class="f-coral thin"/>`; }).join(''));
    s.raw(piled.fresh.map((v, i) => { const [x, y] = down.at(i + 0.5, v); return `<circle cx="${r1(x)}" cy="${r1(y)}" r="2.6" class="f-deep"/>`; }).join(''));
    // what is what
    const note = (x: number, y: number, tone: string, text: string, kind: 'line' | 'bar' | 'dot') => {
      s.raw(kind === 'line' ? stroke([[x, y], [x + 16, y]], tone, 3) : kind === 'bar' ? `<rect x="${x + 4}" y="${y - 6}" width="8" height="12" class="f-coral thin"/>` : `<circle cx="${x + 8}" cy="${y}" r="2.6" class="f-deep"/>`);
      return s.text(x + 24, y, text, { size: 13, anchor: 'start' });
    };
    const low = y2 + h2 + 16, x = s.pick(484, 0), [high, deepest] = [Math.max(...piled.dials), Math.min(...piled.dials)];
    const story = [`the dial is at ${piled.dials[2].toFixed(2)}, past 3`, `new slope ${say(piled.fresh[2], 1, true)}: turn back`, `the bucket ${say(piled.grads[2], 1)}: go on up`];
    const settles = s.pick('emptied at every step:\nit settles at 3', 'emptied at every step: it settles at 3'), swings = s.pick(`never emptied:\nit swings from ${deepest.toFixed(1)}\nto ${high.toFixed(1)}, forever`, `never emptied: it swings, ${deepest.toFixed(1)} to ${high.toFixed(1)}`);
    note(x, s.pick(up.py(3) - 16, 28), 'violet', settles, 'line');
    note(x, s.pick(up.py(3) + 28, 47), 'coral', swings, 'line');
    const under = s.pick(y2 - 1, low + 28);
    note(x, under, '', 'in the bucket: this is used', 'bar');
    note(x, under + 20, '', 'the new slope alone', 'dot');
    s.raw(`<rect x="${x}" y="${under + 44}" width="4" height="${20 + 18 * 3}" style="fill:var(--amber-fill)"/>`);
    s.text(x + 12, under + 53, 'Step 3', { size: 13.5, weight: 600, anchor: 'start' });
    story.forEach((line, i) => s.text(x + 12, under + 73 + i * 18, line, { size: 13, anchor: 'start' }));
    for (const v of [1, 10, 20, 30]) s.text(down.px(v - 0.5), low, String(v), { size: 13 });
    s.text(down.px(24.5), low, 'step', { size: 13, tone: 'soft' });
    return s.narrow ? under + 120 : low + 10;
  },
};

export const trap: Drawing = {
  alt: 'Perfect guesses, 5, 8 and 14 seconds, against the answers 5, 8 and 14, in two shapes. First both have the shape 3, 1: one row for each ride. Each guess is taken with its own answer, the three differences are 0, and the loss is 0. Then the answers have the shape 3 and lie flat. Now every guess is taken with every answer. Nine differences come out: 0, minus 3, minus 9, then 3, 0, minus 6, then 9, 6, 0. Their squares add up to 252, and divided by 9 that is a loss of 28, although every guess is right.',
  draw(s) {
    const c = s.pick(44, 44), good = (x: number, y: number) => {
      s.text(x, y, 'Same shape: 3 pairs', { anchor: 'start', weight: 600 });
      const top = y + 52, gap = s.pick(30, 34), xs = [x, x + c + gap, x + 2 * (c + gap)];
      s.text(xs[0] + c / 2, top - 27, 'guess', { size: 13 }); s.text(xs[1] + c / 2, top - 27, 'answers', { size: 13 });
      s.text(xs[0] + c / 2, top - 11, '[3, 1]', { size: 12, mono: true }); s.text(xs[1] + c / 2, top - 11, '[3, 1]', { size: 12, mono: true });
      s.text(xs[2] + c / 2, top - 11, 'error', { size: 13 });
      DOORS.forEach((v, i) => {
        const yy = top + i * c, m = yy + c / 2;
        s.box(xs[0], yy, c, c, { fill: 'green', label: String(v) });
        s.text(xs[0] + c + gap / 2, m, '−', { size: 15 });
        s.box(xs[1], yy, c, c, { fill: 'white', label: String(v) });
        s.text(xs[1] + c + gap / 2, m, '=', { size: 15 });
        s.box(xs[2], yy, c, c, { fill: 'green', label: '0' });
      });
      s.text(x, top + 3 * c + 22, 'loss 0, as it should be', { anchor: 'start' });
      return top + 3 * c + 34;
    };
    const bad = (x: number, y: number) => {
      s.text(x, y, 'One of them lies flat: 9 pairs', { anchor: 'start', weight: 600 });
      const cx = x + c + s.pick(62, 56), top = y + 52 + c + 8;
      s.text(cx - 10, top - 8 - c / 2 - 17, 'answers', { size: 13, anchor: 'end' }); s.text(cx - 10, top - 8 - c / 2 - 1, '[3]', { size: 12, mono: true, anchor: 'end' });
      s.text(x + c / 2, top - 27, 'guess', { size: 13 }); s.text(x + c / 2, top - 11, '[3, 1]', { size: 12, mono: true });
      DOORS.forEach((v, i) => { s.box(cx + i * c, top - 8 - c, c, c, { fill: 'white', label: String(v) }); s.box(x, top + i * c, c, c, { fill: 'green', label: String(v) }); s.arrow([[x + c + 8, top + i * c + c / 2], [cx - 8, top + i * c + c / 2]]); });
      const all = DOORS.flatMap((g, j) => DOORS.map((v, i) => { s.box(cx + i * c, top + j * c, c, c, { fill: i === j ? 'green' : 'coral', label: say(g - v) }); return (g - v) ** 2; })), sum = all.reduce((a, b) => a + b, 0);
      s.text(x, top + 3 * c + 22, `the squares add up to ${sum}, over 9: loss ${sum / 9}`, { anchor: 'start' });
      s.text(x, top + 3 * c + 42, 'only the green pairs belong together', { size: 13, tone: 'soft', anchor: 'start' });
      return top + 3 * c + 52;
    };
    if (s.narrow) return bad(0, good(0, 8) + 34);
    good(0, 8);
    return bad(350, 8);
  },
};

/** One round of the five lines, from w = 2 and b = 2. The errors are the same three as at the start of the post: −1, −2 and −4. */
const TURN = (() => { const [forW, forB] = slopesAt(2, 2, DOORS); return { guess: FLOORS.map(x => 2 * x + 2), loss: lossAt(2, 2, DOORS), forW, forB, w: 2 - 0.05 * forW, b: 2 - 0.05 * forB }; })();

export const cycle: Drawing = {
  alt: 'The five lines of training as a ring. The model starts with w at 2 and b at 2. First the model takes the floors, 1, 2 and 4, and hands on its guesses, 4, 6 and 10 seconds. Then the loss function compares them with the 5, 8 and 14 seconds of the stopwatch and hands on one number, the loss 7, to the line with backward. Beside this way stands zero_grad. It hands nothing on. It empties the two buckets of w and b, so that the old slopes are gone. Then backward puts the new slopes into them, minus 14 for w and minus 4.67 for b. Last, the optimizer nudges the dials, w to 2.7 and b to 2.23, and the next round starts with these.',
  draw(s) {
    const lines: [name: string, code: string][] = [['The model guesses', 'guess = model(floors)'], ['The loss is measured', 'loss = loss_fn(guess, seconds)'], ['The old slopes go', 'optimizer.zero_grad()'], ['The blame goes back', 'loss.backward()'], ['The dials are nudged', 'optimizer.step()']];
    const w = 242, h = 56, dials = (a: number, b: number) => `w = ${shown2(a)}, b = ${shown2(b)}`, beat = 1.5;
    /** An empty bucket: what zero_grad leaves behind. */
    const bucket = (x: number, y: number) => s.raw(`<path d="M${x} ${y}l3 17h12l3 -17" class="f-white" style="stroke:var(--ink);stroke-width:1.5;stroke-linejoin:round;stroke-linecap:round"/>`);
    const station = (i: number, x: number, y: number, w = 242) => {
      s.box(x, y, w, h, { fill: 'white' });
      s.text(x + 12, y + 19, lines[i][0], { anchor: 'start', weight: 600 });
      s.text(x + 12, y + 39, lines[i][1], { anchor: 'start', size: 12, mono: true });
      s.lit({ x, y, w, h }, 0.2 + i * beat, 1.1 + i * beat);
    };
    const hand = (i: number, draw: () => void) => s.at(0.9 + i * beat, draw, { faint: true });
    const guesses = TURN.guess.join(', '), slopes = `w ${say(TURN.forW)}, b ${say(TURN.forB, 2)}`;
    if (s.narrow) {
      // from top to bottom, and back up along the left side
      const x = s.W - w, cx = x + w / 2, gap = 48, tops = [82, 82 + h + 62, 82 + 2 * h + 62 + gap, 82 + 3 * h + 62 + gap + 34, 82 + 4 * h + 62 + 2 * gap + 34], lane = 20, end = tops[4] + h, last = end + 38;
      s.box(x, 30, 100, 28, { fill: 'violet', label: 'w = 2, b = 2', size: 13 });
      s.box(s.W - 124, 30, 124, 28, { fill: 'blue', label: `floors ${FLOORS.join(', ')}`, size: 13 });
      s.text(x, 8, 'one round, from this start', { size: 13, tone: 'soft', anchor: 'start' });
      s.arrow([[x + 50, 62], [x + 50, tops[0] - 4]], { tone: 'ink' });
      s.arrow([[s.W - 62, 62], [s.W - 62, tops[0] - 4]], { tone: 'ink' });
      tops.forEach((top, i) => station(i, x, top, i === 2 ? 180 : w));
      const between = (i: number) => (tops[i] + h + tops[i + 1]) / 2;
      const chip = (i: number, at: number, wide: number, draw: (y: number) => void, to = i + 1) => {
        const y = between(i);
        s.line([[at + wide / 2, tops[i] + h + 3], [at + wide / 2, y - 15]], { tone: 'ink' });
        hand(i, () => draw(y - 13));
        s.arrow([[at + wide / 2, y + 15], [at + wide / 2, tops[to] - 3]], { tone: 'ink' });
      };
      chip(0, x, 100, y => s.box(x, y, 100, 26, { fill: 'green', label: `guess ${guesses}`, size: 13 }));
      const g = between(0);
      s.box(s.W - 124, g - 13, 124, 26, { fill: 'white', label: `seconds ${DOORS.join(', ')}`, size: 13 });
      s.arrow([[s.W - 62, g + 15], [s.W - 62, tops[1] - 3]], { tone: 'ink' });
      // the loss goes past zero_grad, which stands beside the way and hands nothing on
      chip(1, s.W - 60, 60, y => s.box(s.W - 60, y, 60, 26, { fill: 'coral', label: `loss ${TURN.loss}`, size: 13 }), 3);
      hand(2, () => { for (const k of [0, 1]) bucket(x + 12 + k * 24, tops[2] + h + 5); });
      s.text(x + 66, tops[2] + h + 14, 'empty buckets', { size: 13, tone: 'soft', anchor: 'start' });
      chip(3, cx - 66, 132, y => s.box(cx - 66, y, 132, 26, { fill: 'coral', label: slopes, size: 13 }));
      s.line([[cx, end + 4], [cx, last - 15]], { tone: 'ink' });
      hand(4, () => s.box(cx - 68, last - 13, 136, 26, { fill: 'violet', label: dials(TURN.w, TURN.b), size: 13 }));
      s.arrow([[cx - 73, last], [lane, last], [lane, tops[0] + h / 2], [x - 5, tops[0] + h / 2]], { tone: 'ink' });
      s.move([[cx - 80, last], [lane, last], [lane, tops[0] + h / 2], [x - 12, tops[0] + h / 2]], { at: 7.35, seconds: 0.7 });
      s.lit({ x, y: tops[0], w, h }, 8.05, 8.7);
      s.text(lane + 20, (tops[1] + tops[4] + h) / 2, 'and round again', { size: 13, turn: true });
      return last + 16;
    }
    const right = s.W - w, ys = [42, 42, 148, 262, 262], xs = [0, right, right, right, 0], cx = w / 2, cr = right + w / 2, side = s.W - 35;
    lines.forEach((_, i) => station(i, xs[i], ys[i], i === 2 ? 180 : w));
    // what goes in
    s.box(cx - 62, 0, 124, 26, { fill: 'blue', label: `floors ${FLOORS.join(', ')}`, size: 13 });
    s.box(cr - 68, 0, 136, 26, { fill: 'white', label: `seconds ${DOORS.join(', ')}`, size: 13 });
    for (const x of [cx, cr]) s.arrow([[x, 29], [x, 38]], { tone: 'ink' });
    // what is handed over
    const mid = 42 + h / 2, low = 262 + h / 2, gap = (w + right) / 2;
    s.arrow([[w + 5, mid], [gap - 62, mid]], { tone: 'ink' });
    hand(0, () => s.box(gap - 56, mid - 14, 112, 28, { fill: 'green', label: `guess ${guesses}`, size: 13 }));
    s.arrow([[gap + 62, mid], [right - 5, mid]], { tone: 'ink' });
    // the loss goes past zero_grad, which stands beside the way and hands nothing on
    s.line([[side, 42 + h + 3], [side, 105]], { tone: 'ink' });
    hand(1, () => s.box(side - 35, 107, 70, 26, { fill: 'coral', label: `loss ${TURN.loss}`, size: 13 }));
    s.arrow([[side, 135], [side, 262 - 4]], { tone: 'ink' });
    hand(2, () => { for (const k of [0, 1]) bucket(right + 12 + k * 24, 148 + h + 7); });
    s.text(right + 66, 148 + h + 16, 'empty buckets', { size: 13, tone: 'soft', anchor: 'start' });
    s.arrow([[right - 5, low], [gap + 72, low]], { tone: 'ink' });
    hand(3, () => { s.box(gap - 66, low - 14, 132, 28, { fill: 'coral', label: slopes, size: 13 }); });
    s.text(gap, low + 28, 'the slopes', { size: 13, tone: 'soft' });
    s.arrow([[gap - 72, low], [w + 5, low]], { tone: 'ink' });
    s.arrow([[cx, 262 - 5], [cx, 198]], { tone: 'ink' });
    hand(4, () => s.box(cx - 68, 166, 136, 28, { fill: 'violet', label: dials(TURN.w, TURN.b), size: 13 }));
    s.arrow([[cx, 162], [cx, 42 + h + 5]], { tone: 'ink' });
    // the next round starts with the new dials
    s.move([[cx, 158], [cx, 42 + h + 12]], { at: 7.35, seconds: 0.5 });
    s.lit({ x: 0, y: 42, w, h }, 7.85, 8.6);
    s.text(gap, 170, 'one round', { size: 14, weight: 600 });
    s.text(gap, 190, 'starts at w = 2, b = 2', { size: 13 });
    return low + 38;
  },
};
const shown2 = (value: number) => String(Number(value.toFixed(2)));

/** The 333 penguins with all their measurements, three letters each: the flipper in mm above 172, and the weight in steps of 25 g above 2.7 kg.
 *  The same split as in the post: 267 birds to learn from and 66 new ones. */
const LEARNED_FROM = '01622442660861A640830838842906917920930931936A16A18A25B13B2AC06C21C27C40C66D16D24D24D30D32D34D34D42E12E14E28E2AE38F08F08F16F18F18F1AF22F22F27F32F34F38F38G08G12G20G29G48G54H18H21H22H28H32H38I12I21I26I26I2BI30I30I32I34I34I35I38I40I40I40I52I52I64J12J17J1BJ22J24J34J38J40J4AK00K10K28K35K42K48L09L18L24L26L28L30L32L36L38L38L38L50L52M29M2AM37M50N1AN20N21N22N26N26N30N32N3AN40N44N4AN52N58N67O28O2AO2AO33O47O4AO68P20P26P28P35P36P4AP4AP53P60P6BQ34Q37Q39Q5AR21R36R37R40S38S43T44T46T46T5AU24U38V46V48V65V69X54X62Y42Z44Z7Aa42a54a54a5Aa63a8Ab58b70c42c44c48c4Ac50c50c54c5Ac62c64c68c72d60d70e69e6Ae84f58f76f80f90fA6g58g66g66g75h6Ah72h78h78h7Ah80h82h88h90h94h9Ai6Ai6Ai78i96j57j74jA6k64k76k88kA0kA0l72l84l86m68m78m7Am82m88m90mB0n78n88nC0o73o8AoA2oB0p96q8Aq96q9Ar78r86r90rA0s84u90u94u98u98vA4vAAw94w96wA0wA0wA4wA6wB2x9A';
const UNSEEN = '61A82A934C2AC40D10E5AF20F25F2AH42I24I26I42J1AJ34J34J64K46L37M36N54N58O40O56O58Q28Q33Q42Q58R44R5BS24S46T42T54U2AU3BV46X60a50a56b64b68b94c58c70e54e65e6Ae73f66g72h77i68i75j74j84l68l94m96n80n92o86o96pAA';
const birds = (list: string) => { const at = (letter: string) => '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'.indexOf(letter); return range(list.length / 3).map((i): Point => [172 + at(list[3 * i]), 2.7 + (at(list[3 * i + 1]) * 12 + at(list[3 * i + 2])) * 0.025]); };
/** What the model learned from the 267 birds, as in the block penguins_train: mean and spread of the flippers, w and b. */
const PENGUIN = { mean: 200.798, spread: 14.4177, w: 0.73181, b: 4.18848 };

/** A penguin about 86 high, with its feet at x, y. */
const penguin = (x: number, y: number) => `<g transform="translate(${x} ${y})"><path d="M-9 -1l-5 3h11zM7 -1l-3 3h12z" class="f-amber"/><path d="M-1 -86C-13 -86 -17 -77 -16 -68C-15 -60 -23 -50 -23 -32C-23 -12 -14 -1 0 -1C14 -1 22 -12 22 -32C22 -50 13 -60 14 -68C15 -77 10 -86 -1 -86Z" class="f-deep"/><path d="M1 -57C-9 -57 -15 -45 -15 -29C-15 -13 -9 -5 1 -5C11 -5 16 -13 16 -29C16 -45 11 -57 1 -57Z" class="f-white"/><path d="M11 -76L24 -72L12 -69Z" class="f-amber"/><circle cx="6" cy="-76" r="2" fill="#fff"/><path d="M-15 -56C-25 -50 -33 -36 -34 -19C-27 -22 -20 -32 -17 -44Z" class="f-blue"/></g>`;

export const penguins: Drawing = {
  alt: 'A chart with 333 penguins as dots. To the right the flipper gets longer, from 172 to 231 millimetres, and upwards the bird gets heavier, from 2.7 to 6.3 kilograms. The dots form a cloud that climbs from the lower left to the upper right, and the line that the model learned runs through it: about 51 grams more for each millimetre. 267 birds were there to learn from, 66 are new. One new bird is marked: its flipper is 203 millimetres long, the model says 4.30 kilograms, and it really weighs 4.05. A dashed level line shows the average bird, 4.19 kilograms.',
  draw(s) {
    const left = 26, w = s.W - left, top = 24, h = s.pick(300, 280), { px, py, at } = plot({ x: left, y: top, w, h }, s.pick([169, 234], [170, 233]), [2.4, 6.5]), floor = top + h;
    const line = (mm: number) => PENGUIN.w * ((mm - PENGUIN.mean) / PENGUIN.spread) + PENGUIN.b, r = s.pick(3, 2.4);
    s.text(0, 7, 'how heavy, kg', { size: 13.5, weight: 600, anchor: 'start' });
    for (const v of [3, 4, 5, 6]) { s.rule(py(v), left, s.W); s.text(left - 10, py(v), String(v), { size: 13, anchor: 'end' }); }
    s.line([[left, floor], [s.W, floor]]);
    for (const v of s.pick([170, 180, 190, 200, 210, 220, 230], [180, 200, 220])) s.text(px(v), floor + 14, String(v), { size: 13 });
    s.text(s.W, floor + 33, 'length of the flipper, mm', { size: 13.5, weight: 600, anchor: 'end' });
    s.raw(`<path d="M${left} ${r1(py(PENGUIN.b))}H${s.W}" class="l-soft dash"/>`);
    // round dots: lines of no length with round ends, four layers so that places with many birds are darker
    const all = birds(LEARNED_FROM);
    s.raw(range(3).map(k => `<path d="${all.filter((_, i) => i % 3 === k).map(([mm, kg]) => `M${at(mm, kg).map(r1).join(' ')}h0`).join('')}" style="stroke:var(--blue-line);stroke-opacity:.42;stroke-width:${2 * r}"/>`).join(''));
    s.raw(birds(UNSEEN).map(([mm, kg]) => `<circle cx="${r1(px(mm))}" cy="${r1(py(kg))}" r="${r}" class="f-white" style="stroke:var(--blue)"/>`).join(''));
    s.raw(stroke([at(171, line(171)), at(232, line(232))], 'violet', 3));
    // one new bird
    const [bx, by] = at(203, 4.05), [, gy] = at(203, line(203));
    s.raw(stroke([[bx, by], [bx, gy]], 'coral', 3) + `<circle cx="${r1(bx)}" cy="${r1(by)}" r="${r + 2.5}" class="f-amber" style="stroke:var(--ink);stroke-width:1.5"/>`);
    const tx = px(s.pick(207.5, 207)), ty = py(3.1);
    s.raw(stroke([[bx + 3, by + 9], [tx - 6, ty - 4]], 'ink', 1.25));
    s.text(tx, ty, s.pick('a new bird, 203 mm:', 'new, 203 mm:'), { size: 13, anchor: 'start', weight: 600 });
    s.text(tx, ty + 18, s.pick('guess 4.30 kg, really 4.05', 'guess 4.30,'), { size: 13, anchor: 'start' });
    if (s.narrow) s.text(tx, ty + 36, 'really 4.05', { size: 13, anchor: 'start' });
    s.text(s.W, py(PENGUIN.b) + 12, s.pick('the average bird, 4.19', 'average, 4.19'), { size: 13, anchor: 'end' });
    // the flipper, and what is measured
    const x = left + s.pick(120, 78), y = top + s.pick(118, 112);
    s.raw(penguin(x, y));
    s.raw(stroke([[x - 24, y - 60], [x - 43, y - 19]], 'ink', 1.5) + stroke([[x - 28, y - 62], [x - 20, y - 58]], 'ink', 1.5) + stroke([[x - 47, y - 21], [x - 39, y - 17]], 'ink', 1.5));
    s.text(x - s.pick(46, 50), y - s.pick(44, 68), 'flipper', { size: 13, anchor: s.pick('end', 'middle') as 'end' | 'middle' });
    // which dot is which
    let kx = 0, ky = floor + s.pick(58, 58);
    const marks: [string, string][] = [
      ['267 birds it learned from', `<circle cx="6" cy="0" r="4" style="fill:var(--blue-line);fill-opacity:.55;stroke:none"/>`],
      ['66 new birds', `<circle cx="6" cy="0" r="4" class="f-white" style="stroke:var(--blue)"/>`],
      ['what the model says', stroke([[0, 0], [14, 0]], 'violet', 3)],
    ];
    for (const [name, mark] of marks) {
      const wide = 20 + measure(name, 13);
      if (kx && kx + wide > s.W) { kx = 0; ky += 21; }
      s.raw(`<g transform="translate(${r1(kx)} ${ky})">${mark}</g>`);
      s.text(kx + 20, ky, name, { size: 13, anchor: 'start' });
      kx += wide + 22;
    }
    return ky + 10;
  },
};

type Way = { name: string; rate: string; path: Point[]; steps: number };
/** Three optimizers on the rides with the doors, from w = 0 and b = 0, each at its best rate of the list in experiments/pytorch-from-zero-1/run.py. */
const RACE: Way[] = (() => {
  const go = (name: string, rate: string, next: (slopes: [number, number], t: number) => [number, number]): Way => {
    let point: Point = [0, 0]; const path: Point[] = [point]; let steps = 0;
    for (const t of range(600)) { if (lossAt(...point, DOORS) >= 0.001) steps = t + 1; const [dw, db] = next(slopesAt(...point, DOORS), t + 1); point = [point[0] - dw, point[1] - db]; path.push(point); }
    return { name, rate, path, steps };
  };
  const speed = [0, 0], first = [0, 0], second = [0, 0];
  return [
    go('Plain SGD', '0.1', slopes => slopes.map(g => 0.1 * g) as [number, number]),
    go('SGD with momentum', '0.01', slopes => slopes.map((g, i) => 0.01 * (speed[i] = 0.9 * speed[i] + g)) as [number, number]),
    go('Adam', '1', (slopes, t) => slopes.map((g, i) => { first[i] = 0.9 * first[i] + 0.1 * g; second[i] = 0.999 * second[i] + 0.001 * g * g; return (first[i] / (1 - 0.9 ** t)) / (Math.sqrt(second[i] / (1 - 0.999 ** t)) + 1e-8); }) as [number, number]),
  ];
})();

/** The same race with rides of 5, 6 and 8 floors, measured in results.json (race_long_valley), and the best rate of each one there. */
const LONGER = [1521, 144, 128], LONGER_RATES = ['0.02', '0.02', '2'];
const WIDER: Land = { w: [-0.5, 5.9], b: [-0.6, 4.4], levels: [120, 100, 80, 60, 40, 20] };

export const optimizers: Drawing = {
  alt: `Three small maps of the same valley, each with the real path of one way to nudge, from w 0 and b 0 to the lowest place at 3 and 2. Plain SGD jumps from side to side across the valley and then goes along its floor: ${RACE[0].steps} steps. SGD with momentum keeps rolling, shoots past and swings back: ${RACE[1].steps} steps. Adam moves both dials by the same amount at first, overshoots and comes back in loops: ${RACE[2].steps} steps. Below each map, bars compare this with a longer and narrower valley: there SGD needs ${LONGER[0].toLocaleString('en-US')} steps, momentum ${LONGER[1]} and Adam ${LONGER[2]}. Each bar has its own best learning rate beside it: ${RACE.map(({ name, rate }, i) => `${rate} and ${LONGER_RATES[i]} for ${name}`).join(', ')}.`,
  draw(s) {
    const w = s.pick(208, 150), h = s.pick(160, 142), gap = 24, how = ['from side to side,\nthen along the floor', 'keeps rolling,\nshoots past, swings back', 'a step size of its own\nfor each dial'], short = ['side to side,\nthen along', 'keeps rolling,\nswings back', 'a step size of its\nown for each dial'];
    const bar = (x: number, y: number, name: string, rate: string, steps: number, fill: Fill, full: number) => {
      s.text(x, y, name, { size: 13, anchor: 'start' });
      s.text(x + full, y, `${steps.toLocaleString('en-US')} steps`, { size: 13, weight: 600, anchor: 'end' });
      s.text(x, y + 16, `rate ${rate}`, { size: 13, anchor: 'start', tone: 'soft' });
      s.raw(`<rect x="${x}" y="${y + 26}" width="${r1((steps / Math.max(...LONGER)) * full)}" height="11" class="f-${fill}"/>`);
    };
    RACE.forEach(({ name, rate, path, steps }, i) => {
      const x = s.pick(i * (w + gap), 0), y = s.pick(0, i * (h + 26)), top = s.pick(y + 64, y), { px, py } = plot({ x, y: top, w, h }, WIDER.w, WIDER.b), map = ([a, b]: Point): Point => [px(a), py(b)];
      ground(s, map, 9, WIDER);
      const way = path.slice(0, steps + 1).map(map);
      s.raw(stroke(way, 'violet', 1.5));
      s.raw(`<path d="${way.slice(1, 40).map(([a, b]) => `M${r1(a)} ${r1(b)}h0`).join('')}" class="l-violet" style="stroke-width:5"/>`);
      const [sx, sy] = way[0], [gx, gy] = map([3, 2]);
      s.raw(`<circle cx="${r1(sx)}" cy="${r1(sy)}" r="4" class="f-white" style="stroke:var(--violet);stroke-width:1.75"/><circle cx="${r1(gx)}" cy="${r1(gy)}" r="4.5" class="f-amber" style="stroke:var(--ink);stroke-width:1.5"/>`);
      if (s.narrow) {
        const tx = w + 14, full = s.W - tx;
        s.text(tx, y + 8, name === 'SGD with momentum' ? 'With momentum' : name, { anchor: 'start', weight: 600 });
        s.text(tx, y + 26, short[i], { size: 13, anchor: 'start' });
        bar(tx, y + 63, 'this valley', rate, steps, 'violet', full);
        bar(tx, y + 113, 'longer one', LONGER_RATES[i], LONGER[i], 'grey', full);
        return;
      }
      s.text(x, 8, name, { anchor: 'start', weight: 600 });
      s.text(x, 28, how[i], { size: 13, anchor: 'start' });
      bar(x, top + h + 20, 'this valley', rate, steps, 'violet', w);
      bar(x, top + h + 74, 'a longer valley', LONGER_RATES[i], LONGER[i], 'grey', w);
    });
    return s.pick(64 + h + 115, 3 * h + 2 * 26 + 8);
  },
};
