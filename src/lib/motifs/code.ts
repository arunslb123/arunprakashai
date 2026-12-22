// Cover drawings for posts about Python.
import { outline } from '../outline';
import { INK, WHITE, YELLOW, bar, between, box, dot, n, path, poly, range, text, whole, type Motif } from './pen';

/** Letters or digits, centred on a point. */
const glyphs = (x: number, y: number, size: number, letters: string, fill = INK) => {
  const { d, width } = outline(letters, size);
  return `<path transform="translate(${n(x - width / 2)} ${n(y + size * 0.34)})" d="${d}" fill="${fill}"/>`;
};

/** The slice is a copy of a few neighbours, so it hangs below the row it came from. */
const list: Motif = ({ line, tint, rand }) => {
  const count = whole(rand, 6, 9), size = whole(rand, count > 7 ? 3 : 2, 4), from = whole(rand, 1, count - size - 1), w = 990 / count, x0 = 105;
  const a = x0 + from * w, b = a + size * w, inside = (i: number) => i >= from && i < from + size;
  const art =
    range(count).map(i => box(x0 + i * w, 72, w, 150, inside(i) ? tint : WHITE) + glyphs(x0 + (i + 0.5) * w, 147, 76, String(i))).join('') +
    [a, b].map(x => poly([[x, 226], [x, 298]], line, 5)).join('') +
    box(a, 298, size * w, 156, YELLOW) + range(size).map(i => (i ? poly([[a + i * w, 298], [a + i * w, 454]], INK) : '') + glyphs(a + (i + 0.5) * w, 366, 76, String(from + i))).join('');
  return { art, lead: [[a + (Math.floor(size / 2) + 0.5) * w, 430]], edge: 454 };
};

/** The keys are real keys; the values are of any kind: writing, dots or a list. */
const pairs: Motif = ({ line, tint, rand }) => {
  const rows = whole(rand, 3, 4), gap = rows === 3 ? 141 : 104, s = rows === 3 ? 1.3 : 1, hot = whole(rand, 0, rows - 1), round = rand() < 0.5, first = whole(rand, 0, 2);
  const y0 = 259 - ((rows - 1) * gap) / 2, half = 40 * s, x = 570;
  let end = 0;
  const art = range(rows).map(i => {
    const y = y0 + i * gap, w = between(rand, 310, 450), notch = whole(rand, 10, 22), kind = (first + i) % 3, fits = Math.floor((w - 50) / (52 * s));
    if (i === hot) end = x + w;
    const bow = round ? 'H76A38 38 0 1 1 76 -11Z' : 'H74V38H2V-38H74V-11Z';
    const key = path(`M76 -11H200V36H180V11H166V${11 + notch}H146V11${bow}`, INK, 4, i % 2 ? WHITE : tint) + dot(38, 0, 12, INK);
    return poly([[110 + 200 * s, y], [x, y]], line, 5) + `<g transform="translate(110 ${n(y)}) scale(${s})">${key}</g>` +
      box(x, y - half, w, half * 2, i === hot ? YELLOW : i % 2 ? tint : WHITE) +
      (kind === 0 ? text(x + 30, y - 18, w - 80, 2, INK, rand, 28) : range(Math.min(fits, whole(rand, 3, 5))).map(k => { const cx = x + 30 + (k + 0.4) * 52 * s; return kind === 1 ? dot(cx, y, 13 * s, INK) : bar(cx - 17 * s, y - 17 * s, 34 * s, 34 * s, INK); }).join(''));
  }).join('');
  const y = y0 + hot * gap;
  return { art, lead: [[end, y], [1085, y]] };
};

const letters: Motif = ({ tint, rand }) => {
  const words = ['python', 'string', 'letters', 'hello', 'words', 'Python', 'Strings'], word = words[whole(rand, 0, words.length - 1)];
  const step = 1000 / word.length, w = step - 16, h = 210, hot = whole(rand, 0, word.length - 1), wave = between(rand, 0, 6);
  const art = [...word].map((letter, i) => {
    const on = i === hot, x = 108 + i * step, y = on ? 240 : 108 + 44 * Math.sin(wave + i * 1.7);
    return box(x, y, w, h, on ? YELLOW : i % 2 ? tint : WHITE) + glyphs(x + w / 2, y + 96, 150, letter);
  }).join('');
  return { art, lead: [[108 + hot * step + w / 2, 428]], edge: 450 };
};

/** Every box sits to one side of the box around it, which leaves room for that box's own lines. */
const scopes: Motif = ({ tint, rand }) => {
  const count = whole(rand, 3, 4), core = between(rand, 280, 340), shrink = (960 - core) / (count - 1), drop = count === 3 ? 74 : 58, foot = 26;
  let art = '', x = 120, w = 960, y = 62, h = 396;
  for (const i of range(count)) {
    const last = i === count - 1, left = rand() < 0.5, own = shrink - 34;
    art += box(x, y, w, h, last ? YELLOW : i % 2 ? tint : WHITE) + bar(x + 26, y + drop / 2 - 8, 120, 16, INK);
    if (last) break;
    art += text(left ? x + w - own + 24 : x + 26, y + drop + 14, own - 50, count === 3 ? 5 - i * 2 : 4 - i, INK, rand, 32);
    x += left ? 34 : own; w -= shrink; y += drop; h -= drop + foot;
  }
  return { art, lead: [[x + w / 2, y + h - 28]], edge: 458 };
};

/** With a cog every item changes its shape, with a funnel only one kind gets through. */
const machine: Motif = ({ line, tint, rand }) => {
  const filter = rand() < 0.5, first = whole(rand, 0, 2), other = (first + whole(rand, 1, 2)) % 3, ys = [118, 259, 400];
  // One item of every lane passes; one lane may let both through.
  const winner = ys.map(() => whole(rand, 0, 1)), open = whole(rand, 0, 3);
  const item = (x: number, y: number, kind: number, fill: string) =>
    kind === 0 ? dot(x, y, 45, fill) : kind === 1 ? box(x - 41, y - 41, 82, 82, fill) : path(`M${x} ${y - 48}L${x + 52} ${y + 40}H${x - 52}Z`, INK, 4, fill);
  const lanes = ys.map((y, lane) => {
    const spots = range(2).map(side => ({ x: 158 + side * 132, out: 910 + side * 132, ok: !filter || lane === open || winner[lane] === side }));
    const end = Math.max(...spots.filter(spot => spot.ok).map(spot => spot.out));
    return poly([[158, y], [end, y]], line, 5) + spots.map(({ x, out, ok }) => item(x, y, ok ? first : other, filter && ok ? tint : WHITE) + (ok ? item(out, y, filter ? first : other, tint) : '')).join('');
  }).join('');
  const cog = range(8).map(i => `<rect x="-20" y="-118" width="40" height="60" transform="rotate(${i * 45})" fill="${WHITE}" stroke="${INK}" stroke-width="4"/>`).join('');
  const inside = filter
    ? path('M480 122H720L634 236V352L566 312V236Z', INK, 4, WHITE) + poly([[508, 158], [692, 158]], INK, 8)
    : `<g transform="translate(600 238) rotate(${whole(rand, 0, 44)})">${cog}</g>` + dot(600, 238, 86, WHITE) + dot(600, 238, 30, INK);
  return { art: lanes + box(430, 62, 340, 394, YELLOW) + inside, lead: [[600, 425]], edge: 456 };
};

/** Each child carries the parent's coloured strip and adds lines of its own. */
const classes: Motif = ({ line, tint, rand }) => {
  const count = whole(rand, 2, 4), hot = whole(rand, 0, count - 1), w = [400, 290, 220][count - 2], step = (1000 - w) / (count - 1);
  const xs = range(count).map(i => 100 + w / 2 + i * step), top = [420, 600, 780][whole(rand, 0, 2)];
  const card = (x: number, y: number, wide: number, h: number, rows: number, fill: string) =>
    box(x - wide / 2, y, wide, h, fill) + box(x - wide / 2, y, wide, 48, tint) + bar(x - wide / 2 + 24, y + 16, wide * 0.42, 16, INK) + text(x - wide / 2 + 24, y + 72, wide - 48, rows, INK, rand, 28);
  const art =
    poly([[top, 190], [top, 234]], line, 5) + poly([[xs[0], 280], [xs[0], 234], [xs[count - 1], 234], [xs[count - 1], 280]], line, 5) + xs.slice(1, -1).map(x => poly([[x, 234], [x, 280]], line, 5)).join('') +
    card(top, 62, 380, 130, 2, WHITE) + xs.map((x, i) => card(x, 278, w, 178, whole(rand, 1, 3), i === hot ? YELLOW : WHITE)).join('');
  return { art, lead: [[xs[hot] + w * 0.32, 432]], edge: 456 };
};

/** The picked day is one of the last seven, so nothing but empty page lies below it. */
const calendar: Motif = ({ tint, rand }) => {
  const start = whole(rand, 0, 4), days = whole(rand, 28, 31), hot = days - 1 - whole(rand, 0, 6), w = 130, h = 62, x0 = 600 - w * 3.5;
  const at = (day: number) => [x0 + ((day + start) % 7) * w, 136 + Math.floor((day + start) / 7) * h];
  const [x, y] = at(hot);
  const art =
    box(x0, 80, w * 7, 56 + h * 5, WHITE) + box(x0, 80, w * 7, 56, tint) + range(7).map(i => box(x0 + (i + 0.5) * w - 12, 60, 24, 48, WHITE)).join('') +
    range(days).map(day => { const [dx, dy] = at(day); return box(dx, dy, w, h, (day + start) % 7 > 4 ? tint : WHITE) + bar(dx + 32, dy + 18, 32, 12, INK); }).join('') +
    box(x - 14, y - 14, w + 28, h + 27, YELLOW) + bar(x + 12, y + 8, 50, 18, INK);
  return { art, lead: [[x + w / 2 + 24, y + h - 20]], edge: Math.max(y + h + 13, 136 + h * 5) };
};

/** The running line is wider than the window, so its pointer runs down outside. */
const terminal: Motif = ({ line, tint, rand }) => {
  const rows = 5, hot = whole(rand, 1, rows - 1), side = rand() < 0.5 ? 0 : 1;
  const rowY = (i: number) => 156 + i * 60;
  const art =
    box(170, 62, 860, 396, INK, line) + box(170, 62, 860, 58, tint, line) + range(3).map(i => dot(205 + i * 40, 91, 11, WHITE)).join('') +
    box(110, rowY(hot) - 30, 980, 60, YELLOW) +
    range(rows).map(i => {
      const y = rowY(i), ink = i === hot ? INK : WHITE;
      let x = 260, words = '';
      for (const _ of range(whole(rand, 2, 4))) { const w = between(rand, 60, 170); words += bar(x, y - 8, w, 16, ink); x += w + 20; }
      return path(`M205 ${y - 14}L222 ${y}L205 ${y + 14}`, i === hot ? INK : tint, 7) + words + (i === hot ? bar(x, y - 18, 20, 36, INK) : '');
    }).join('');
  return { art, lead: [[side ? 1060 : 140, rowY(hot)]], edge: rowY(hot) + 30 };
};

export const code = { list, pairs, letters, scopes, machine, classes, calendar, terminal } satisfies Record<string, Motif>;
