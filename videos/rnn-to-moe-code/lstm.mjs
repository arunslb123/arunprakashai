import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// All numbers are made up. The place we follow (the second of the four) has the numbers of the main post:
// 0.50 x 0.98 = 0.49, 0.90 x 0.6 = 0.54, together 1.03. show = 0.5 is ours: tanh(1.03) = 0.77, and half of it is 0.39.
const WORDS = ['4', '2', '7', 'en'];
const OLD = [-0.21, 0.5, 0.87, -0.64], SHOWN = [-0.15, 0.31, 0.6, -0.22];
const NAMES = ['add', 'keep', 'new', 'show'];
const A = [1.2, 0.9, -0.8, 2.1, 1.6, 2.6, 0.4, 2.2, -1.1, 1.9, 0.7, -1.8, 0.8, -0.4, 1.3, 0.2];
const B = [0.3, -0.5, -0.9, 0.6, 1.1, 1.3, -1.2, 0.9, -0.6, -0.43, 1, 0.5, 0.9, 0.4, -0.7, 1.5];
const SUM = A.map((a, i) => a + B[i]);
const OPEN = { add: 0.6, keep: 0.98, show: 0.5 };
const INK = '#14204a', CELL = 29, PLACE = 1; // which of the four cells we follow

const mix = (a, b, p) => a.map((v, i) => lerp(v, b[i], p));
/** A gate: an opening with a door that comes down from the top. open = 1 is wide open. */
function gate(s, [x, y, w, h], open, { o = 1, see = false } = {}) {
  if (o < 0.01) return;
  const down = h * (1 - clamp(open)), slats = [];
  for (let at = down - 9; at > 2; at -= 9) slats.push(`M${x} ${y + at}h${w}`);
  s.raw(`<g opacity="${o.toFixed(2)}"><rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${see ? 'none' : '#ffffff'}"/><rect x="${x}" y="${y}" width="${w}" height="${down}" fill="#c3cce4"/><path d="${slats.join('')}" stroke="#94a2cb" stroke-width="1.25"/>${down > 1 ? `<path d="M${x} ${y + down}h${w}" stroke="${INK}" stroke-width="2.5"/>` : ''}<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="${INK}" stroke-width="2"/></g>`);
}
/** A pencil whose tip, or with rub: true its rubber, is at x, y. */
function pencil(s, x, y, { turn = 35, rub = false, o = 1 } = {}) {
  if (o < 0.01) return;
  const body = rub
    ? `<rect x="-8" y="-20" width="16" height="20" rx="4" fill="${FILL.coral[0]}" stroke="${FILL.coral[1]}"/><rect x="-8" y="-28" width="16" height="8" fill="#aab6d8"/><rect x="-8" y="-96" width="16" height="68" fill="#e3e8f5" stroke="#aab6d8"/><path d="M-8 -96L0 -116L8 -96Z" fill="#fff" stroke="#aab6d8"/><path d="M-3 -108.500L0 -116L3 -108.500Z" fill="${INK}"/>`
    : `<path d="M-8 -20L0 0L8 -20Z" fill="#fff" stroke="#aab6d8"/><path d="M-3 -7.500L0 0L3 -7.500Z" fill="${INK}"/><rect x="-8" y="-88" width="16" height="68" fill="#e3e8f5" stroke="#aab6d8"/><rect x="-8" y="-96" width="16" height="8" fill="#aab6d8"/><rect x="-8" y="-116" width="16" height="20" rx="4" fill="${FILL.coral[0]}" stroke="${FILL.coral[1]}"/>`;
  s.raw(`<g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${turn})" opacity="${o.toFixed(2)}">${body}</g>`);
}

// the big picture of one place: a column that is as high as its number
const BASE = 384, HIGH = 236, WIDE = 112, NOTE = 64, NEW = 388, COPY = 258;
const top = value => BASE - value * HIGH;
function column(s, x, value, { fill = 'violet', o = 1, from = 0, dash = false, label, size = 26, lit = 0, w = WIDE } = {}) {
  if (o < 0.01) return;
  s.box(x, top(from + value), w, value * HIGH, { fill, o, dash, radius: 2, lit });
  if (label) s.text(x + w / 2, top(from + value / 2), label, { size, weight: 600, o });
}

export default {
  title: 'The LSTM: a note in pencil',
  alt: 'An LSTM reads the 2. Two machines make four numbers for each place of the note: add, keep, new and show. We follow one place. It holds 0.50. Keep leaves 0.49 of it, add lets in 0.54, and the place now holds 1.03. A copy is squashed to 0.77 and half covered by show, so 0.39 goes out, while the note still holds 1.03.',
  code: `note = shown = torch.zeros(124)
for token in x:
    a = from_token(token)
    b = from_shown(shown)
    add, keep, new, show = (a + b).chunk(4)
    add, keep = sigmoid(add), sigmoid(keep)
    new, show = tanh(new), sigmoid(show)
    note = keep * note + add * new
    shown = show * tanh(note)`,
  steps: [
    { name: 'A note and a copy', lines: [1], say: 'An LSTM keeps its note in pencil. | Next to it lies a copy to show. Both start with zeros.' },
    { name: 'Read the 2', lines: [[2], [3], [4], [5], [5]], say: 'After the 4, the loop takes the 2. | One machine reads it, | the other reads the last copy. | Add the two lists, | and cut the sum into four: add, keep, new and show.' },
    { name: 'Three gates, one value', lines: [[5], [6], [7], [7]], say: 'Follow one place. It gets one number from each part. | {Sigmoid~Sigmoyd} turns two of them into gates: 0 is shut, 1 is open. | {Tanh~Tan h} makes new a value, | and show is a gate too.' },
    { name: 'Rub out, write in', lines: [8], say: 'The place holds {0.50~0.5}. | Keep is 0.98, so a little is rubbed out. | New is {0.90~0.9}, and add lets in 0.6 of it. | Together they make 1.03.' },
    { name: 'Show a copy', lines: [9], say: 'Show works on a copy. | The copy is squashed, | and show covers half of it. Only the rest goes out. | The note still holds 1.03.' },
    { name: 'Gone or covered', lines: [[8], [9]], say: 'With keep at 0, the old {0.50~0.5} is gone. | With show at 0, the 1.03 is only covered. The note still has it.' },
  ],
  poster: [4, 2],
  stage(s, T) {
    const zero = [0, 0, 0, 0];
    // ---- 1. the two lists, first large, then at their places
    const go = T.on(1, 0, 0.7), old = T.on(1, 0, 0.6, 0.6), leaveA = T.off(2, 0, 0.5), grow = T.on(3, 0, 0.8);
    const cells = mix([140, 120, 70, 50], [176, 378, 52, 32], go), copied = T.on(0, 1, 0.9);
    const copy = mix(mix([140, 120, 70, 50], [140, 262, 70, 50], copied), [328, 58, 52, 32], go);
    if (T.t < T.time(3, 0) + 0.8) {
      const seen = 1 - grow;
      // the copy first, so that it slides out from under the note
      const copyThere = copied * leaveA;
      s.list(copy[0], copy[1], old > 0.5 ? SHOWN : zero, { w: copy[2], h: copy[3], size: lerp(20, 17, go), digits: old > 0.5 ? 2 : 0, o: copyThere });
      s.text(lerp(128, 328, go), lerp(287, 33, go), 'shown', { mono: true, anchor: go > 0.5 ? 'start' : 'end', size: 19, o: copyThere * (go > 0.02 && go < 0.98 ? 0 : 1) });
      s.list(cells[0], cells[1], old > 0.5 ? OLD : zero, { w: cells[2], h: cells[3], size: lerp(20, 17, go), digits: old > 0.5 ? 2 : 0, o: seen });
      s.text(lerp(128, 164, go), lerp(145, 394, go), 'note', { mono: true, anchor: 'end', size: 19, o: seen });
      s.text(140, 98, '124 numbers, we draw the first 4', { tone: 'soft', size: 18, anchor: 'start', o: T.on(0, 0, 0.5, 2.2) * T.off(1, 0, 0.3) });
      pencil(s, lerp(432, 398, go), lerp(120, 394, go), { turn: 38, o: T.on(0, 0, 0.4) * T.off(2, 0) });
    }
    // ---- 2. the token goes in, and four parts come out
    if (T.step >= 1 && T.t < T.time(2, 0) + 0.6) {
      const o = leaveA;
      s.text(24, 33, 'x', { mono: true, anchor: 'start', size: 19, o: T.on(1, 0) * o });
      s.tape(50, 14, WORDS, { each: i => ({ fill: i === 1 ? 'amber' : 'white', o: (i < 1 ? 0.45 : 1) * T.on(1, 0) * o }) });
      s.token(102, lerp(14, 68, T.on(1, 0, 0.6, 1.2)), '2', { fill: 'amber', o: T.on(1, 0, 0.3, 1.2) * o });
      s.box(44, 134, 150, 38, { label: 'from_token', mono: true, size: 18, fill: 'blue', o: T.on(1, 0, 0.4, 0.6) * o, lit: T.show([1, 1], [1, 2]) });
      s.box(357, 134, 150, 38, { label: 'from_shown', mono: true, size: 18, fill: 'violet', o: T.on(1, 0, 0.4, 0.6) * o, lit: T.show([1, 2], [1, 3]) });
      s.arrow([[119, 110], [119, 129]], { p: T.on(1, 1, 0.3), o });
      s.arrow([[432, 94], [432, 129]], { p: T.on(1, 2, 0.3), o });
      const met = T.on(1, 3, 0.6, 0.5), apart = T.off(1, 3, 0.3, 0.3);
      s.arrow([[119, 176], [119, 192]], { p: T.on(1, 1, 0.3, 0.4), o: o * apart });
      s.arrow([[511, 153], [532, 153], [532, 262], [516, 262]], { p: T.on(1, 2, 0.4, 0.4), o: o * apart });
      if (met < 1) {
        s.list(48, lerp(198, 224, met), A, { w: CELL, h: 24, numbers: false, most: 4, o: T.on(1, 1, 0.4, 0.6) * o });
        s.list(48, lerp(250, 224, met), B, { w: CELL, h: 24, numbers: false, most: 4, o: T.on(1, 2, 0.4, 0.7) * o * (met > 0.8 ? 1 - met : 1) });
        s.text(38, 210, 'a', { mono: true, anchor: 'end', size: 19, o: T.on(1, 1, 0.3, 0.6) * apart });
        s.text(38, 262, 'b', { mono: true, anchor: 'end', size: 19, o: T.on(1, 2, 0.3, 0.7) * apart });
        s.sign(280, 236, '+', { r: 12, size: 19, o: T.on(1, 3, 0.2) * apart });
      }
    }
    // ---- 3. cut into four; one number from each; three gates and one value
    const X = [22, 156, 290, 424], mid = X.map(x => x + 58), met = T.on(1, 3, 0.6, 0.5), cut = T.on(1, 4, 0.7, 0.4), up = T.on(2, 0, 0.7), gone3 = T.off(3, 0, 0.4);
    if (met >= 1 && gone3 > 0) {
      const y = lerp(224, 48, up);
      s.text(280, 204, 'a + b', { mono: true, size: 19, o: T.on(1, 3, 0.3, 0.6) * T.off(1, 4, 0.3, 0.4) });
      NAMES.forEach((name, k) => {
        const x = lerp(48 + k * 116, X[k], cut);
        s.list(x, y, SUM.slice(k * 4, k * 4 + 4), { w: CELL, h: 24, numbers: false, most: 4, o: gone3 });
        s.text(mid[k], y - 20, name, { mono: true, size: 19, weight: 500, o: T.on(1, 4, 0.35, 1.2 + k * 0.42) * gone3 });
      });
    }
    if (T.step >= 2 && gone3 > 0) {
      const pick = T.on(2, 0, 0.4, 0.7);
      s.box(176 + PLACE * 52, 378, 52, 32, { fill: 'none', lit: pick * gone3, o: pick * gone3 });
      NAMES.forEach((name, k) => {
        const late = 0.4 + k * 0.25, first = Math.max(1, k), inside = name === 'new' ? 'tanh' : 'sigmoid', wait = first === 1 ? k * 0.3 : 0;
        const cellX = X[k] + PLACE * CELL;
        s.box(cellX, 48, CELL, 24, { fill: 'none', lit: pick * gone3, o: pick * gone3 });
        s.line([[cellX + CELL / 2, 75], [mid[k], 98]], { p: T.on(2, 0, 0.3, 1.6 + late), o: gone3 });
        s.list(mid[k] - 34, 100, [SUM[k * 4 + PLACE]], { w: 68, h: 34, size: 19, most: 4, o: T.on(2, 0, 0.3, 1.8 + late) * gone3 });
        s.arrow([[mid[k], 138], [mid[k], 154]], { p: T.on(2, first, 0.2, wait), o: gone3 });
        s.box(mid[k] - 48, 159, 96, 34, { label: inside, mono: true, size: 18, fill: 'grey', o: T.on(2, first, 0.3, wait) * gone3 });
        s.arrow([[mid[k], 197], [mid[k], 213]], { p: T.on(2, first, 0.2, wait + 0.4), o: gone3 });
        const made = T.on(2, first, 0.4, wait + 0.6);
        s.text(mid[k], 336, name === 'new' ? '0.90' : OPEN[name].toFixed(2), { size: 22, weight: 600, o: made * gone3 });
        if (name === 'new') s.box(mid[k] - 32, 218 + 10, 64, 90, { fill: 'blue', radius: 2, o: made * (T.step < 3 ? 1 : gone3) });
      });
    }
    // the three gates fly from where they were made to the thing they work on
    const chip = { keep: [NOTE, 22, 40, 56], add: [NEW, 22, 40, 56], show: [COPY, 22, 40, 56] };
    for (const name of ['add', 'keep', 'show']) {
      const k = NAMES.indexOf(name), first = Math.max(1, k), wait = first === 1 ? k * 0.3 : 0, made = T.on(2, first, 0.4, wait + 0.6);
      const fly = T.on(3, 0, 0.9), home = [mid[k] - 32, 218, 64, 100], hold = name === 'show' ? T.on(4, 0, 0.5) : fly;
      // from 1 (wide open) down to its own share, when it is made
      const share = lerp(1, OPEN[name], T.on(2, first, 0.7, wait + 0.9));
      let at = mix(home, chip[name], fly), o = made * (name === 'show' ? lerp(1, 0, fly * (1 - hold)) : T.off(4, 0, 0.4));
      if (T.step < 3 && name !== 'show') o = made;
      if (name === 'add') at[1] += 96 * Math.sin(Math.PI * fly);
      const over = name === 'show' ? T.on(4, 2, 0.8) : 0;
      if (over > 0) continue; // it is drawn over the copy further down
      gate(s, at, share, { o: o * T.off(5, 0, 0.3) });
      s.text(at[0] + 52, 37, name, { mono: true, anchor: 'start', size: 19, o: T.on(3, 0, 0.3, 0.9) * o * T.off(5, 0, 0.3) });
      s.text(at[0] + 52, 64, OPEN[name].toFixed(2), { anchor: 'start', size: 22, weight: 600, o: T.on(3, 0, 0.3, 0.9) * o * T.off(5, 0, 0.3) });
    }
    // ---- 4. one place, large: rub out, write in
    if (T.step < 3) return;
    const big = T.off(5, 0, 0.4), axis = T.on(3, 0, 0.5, 0.5);
    s.line([[40, BASE], [540, BASE]], { o: axis, width: 1.5 });
    s.line([[40, top(1)], [540, top(1)]], { o: axis * 0.8, width: 1.5, dash: true });
    s.text(30, top(1), '1', { size: 18, tone: 'soft', o: axis });
    s.text(30, BASE, '0', { size: 18, tone: 'soft', o: axis });
    if (T.step < 5 || big > 0) {
      const rub = T.on(3, 1, 0.8, 1.9), into = T.on(3, 2, 0.9, 3.1), sum = T.on(3, 3, 0.5), held = lerp(0.5, 0.49, rub);
      const start = T.on(3, 0, 0.8);
      if (start < 1) { // the cell of the strip grows into the column
        const [x, y, w, h] = mix([176 + PLACE * 52, 378, 52, 32], [NOTE, top(0.5), WIDE, 0.5 * HIGH], start);
        s.box(x, y, w, h, { fill: 'violet', radius: 2 }); s.text(x + w / 2, y + h / 2, '0.50', { size: lerp(17, 26, start), weight: 600 });
      } else if (sum < 1) {
        column(s, NOTE, held, { label: rub < 0.5 ? '0.50' : '0.49' });
        if (rub > 0 && rub < 1) s.box(NOTE, top(0.5), WIDE, 0.012 * HIGH, { fill: 'coral', o: 1 - rub, radius: 0 });
      }
      s.text(NOTE + WIDE / 2, 408, 'note', { mono: true, size: 19, o: T.on(3, 0, 0.4, 0.5) * big });
      pencil(s, NOTE + 20 + 70 * (0.5 + 0.5 * Math.sin((T.t - T.time(3, 1)) * 7)) * clamp(1.6 - rub), top(0.5) + 2, { rub: true, turn: 28, o: T.show([3, 1], [3, 2], 0.3) });
      const sumA = T.on(3, 1, 0.4, 2.2) * T.off(3, 2, 0.3, 2.5);
      s.text(NOTE + WIDE + 22, 310, '0.50 × 0.98\n= 0.49', { anchor: 'start', size: 21, o: sumA });
      // the new value, and the part of it that add lets in
      const come = T.on(3, 2, 0.4), back = lerp(1, 0.35, T.on(3, 3, 0.4)), split = T.on(3, 2, 0.4, 2.2);
      if (T.step === 3) {
        s.text(NEW + WIDE / 2, 408, 'new', { mono: true, size: 19, o: come * back });
        if (split < 1) column(s, NEW, 0.9, { fill: 'blue', o: come * (1 - split), label: '0.90' });
        if (split > 0) {
          column(s, NEW, 0.36, { from: 0.54, fill: 'white', dash: true, o: split * back });
          s.text(NEW + WIDE / 2, top(0.72), 'left out', { size: 18, tone: 'soft', o: split * back });
          const x = lerp(NEW, NOTE, into), up = lerp(0, 0.49, into);
          if (sum < 1) column(s, x, 0.54, { from: up, fill: 'blue', o: split, label: '0.54' });
          s.text(NEW + WIDE / 2, 306, '0.90 × 0.60\n= 0.54', { size: 20, o: T.on(3, 2, 0.4, 3.9) * back });
        }
        s.text(NOTE + WIDE + 22, 236, '0.49 + 0.54\n= 1.03', { anchor: 'start', size: 21, o: T.on(3, 3, 0.4) });
      }
      const lit = T.on(4, 3, 0.4);
      if (sum > 0) column(s, NOTE, 1.03, { label: '1.03', size: 30, o: sum * big, lit });
      // ---- 5. the copy, squashed and half covered
      if (T.step === 4 || (T.step === 5 && big > 0)) {
        const slide = T.on(4, 0, 0.8, 0.3), squash = T.on(4, 1, 0.9, 0.5), cover = T.on(4, 2, 0.8), tall = lerp(1.03, 0.774, squash), x = lerp(NOTE, COPY, slide);
        s.text(COPY + WIDE / 2, 408, 'shown', { mono: true, size: 19, o: T.on(4, 0, 0.4, 0.9) * big });
        s.text((NOTE + WIDE + COPY) / 2, 270, 'copy', { size: 18, tone: 'soft', o: T.on(4, 0, 0.3, 0.9) * T.off(4, 2) });
        s.arrow([[NOTE + WIDE + 14, 290], [COPY - 14, 290]], { p: T.on(4, 0, 0.4, 0.9), o: T.off(4, 2) });
        s.group({ o: (slide > 0 ? 1 : 0) * big }, () => {
          s.box(x, top(tall), WIDE, tall * HIGH, { fill: 'violet', dash: true, radius: 2 });
          if (cover < 0.4) s.text(x + WIDE / 2, top(tall / 2), squash < 0.5 ? '1.03' : '0.77', { size: 26, weight: 600, o: 1 - cover * 2.5 });
        });
        // tanh presses from above
        const press = T.on(4, 1, 0.3) * T.off(4, 2, 0.4);
        s.box(COPY - 12, top(tall) - 38, WIDE + 24, 36, { label: 'tanh', mono: true, size: 18, fill: 'grey', o: press });
        if (cover > 0) {
          const [gx, gy, gw, gh] = mix(chip.show, [COPY, top(0.774), WIDE, 0.774 * HIGH], cover);
          gate(s, [gx, gy, gw, gh], 0.5, { see: cover > 0.2, o: big });
          s.text(COPY + WIDE + 18, top(0.774) + 22, 'show', { mono: true, anchor: 'start', size: 19, o: T.on(4, 2, 0.3, 0.6) * big });
          s.text(COPY + WIDE + 18, top(0.774) + 50, '0.50', { anchor: 'start', size: 22, weight: 600, o: T.on(4, 2, 0.3, 0.6) * big });
          s.text(COPY + WIDE / 2, top(0.19), '0.39', { size: 26, weight: 600, o: T.on(4, 2, 0.3, 1.1) * big });
          s.text(COPY + WIDE / 2, 178, '0.77 × 0.50 = 0.39', { size: 20, o: T.on(4, 2, 0.4, 1.1) * big });
          const out = T.on(4, 2, 0.5, 2);
          s.arrow([[COPY + WIDE + 14, top(0.19)], [COPY + WIDE + 50, top(0.19)]], { p: out, o: big });
          s.box(426, top(0.19) - 30, 112, 60, { label: 'the last\nstep', size: 18, o: T.on(4, 2, 0.4, 2.2) * big });
        }
      }
    }
    // ---- 6. gone, or only covered
    if (T.step === 5) {
      const left = T.on(5, 0, 0.4, 0.4), away = T.on(5, 0, 1.1, 0.8), right = T.on(5, 1, 0.4), shut = T.on(5, 1, 0.7, 0.6);
      gate(s, [NOTE, 22, 40, 56], 1 - T.on(5, 0, 0.6, 0.6), { o: left });
      s.text(NOTE + 52, 37, 'keep', { mono: true, anchor: 'start', size: 19, o: left });
      s.text(NOTE + 52, 64, '0', { anchor: 'start', size: 22, weight: 600, o: left });
      s.box(NOTE, top(0.5), WIDE, 0.5 * HIGH, { fill: 'none', dash: true, radius: 2, o: left });
      if (away < 0.98) column(s, NOTE, 0.5 * (1 - away), { o: left, label: away < 0.5 ? '0.50' : undefined });
      pencil(s, NOTE + 24 + 64 * (0.5 + 0.5 * Math.sin((T.t - T.time(5, 0)) * 8)), top(0.5 * (1 - away)) + 2, { rub: true, turn: 24, o: left * T.off(5, 0, 0.2, 1.8) });
      s.mark(NOTE + WIDE / 2, top(0.33), false, { o: T.on(5, 0, 0.3, 1.9) });
      s.text(NOTE + WIDE / 2, top(0.18), 'gone', { size: 20, o: T.on(5, 0, 0.3, 1.9) });
      s.text(NOTE + WIDE / 2, 408, 'note', { mono: true, size: 19, o: left });
      const x = 268, c = 416;
      s.line([[222, 24], [222, 420]], { tone: 'rule', o: right });
      column(s, x, 1.03, { label: '1.03', size: 28, o: right });
      s.text(x + WIDE / 2, 408, 'note', { mono: true, size: 19, o: right });
      s.mark(x + WIDE / 2, top(0.72), true, { o: T.on(5, 1, 0.3, 2.6) });
      s.text(x + WIDE / 2, top(0.28), 'still here', { size: 19, o: T.on(5, 1, 0.3, 2.6) });
      s.box(c, top(0.774), WIDE, 0.774 * HIGH, { fill: 'violet', radius: 2, o: right });
      gate(s, [c, top(0.774), WIDE, 0.774 * HIGH], 1 - shut, { see: true, o: right });
      s.box(c + 10, top(0.387) - 17, WIDE - 20, 34, { label: 'covered', size: 18, o: T.on(5, 1, 0.3, 1.4) });
      s.text(c + WIDE / 2, 408, 'shown', { mono: true, size: 19, o: right });
      gate(s, [c, 22, 40, 56], 1 - shut, { o: right });
      s.text(c + 52, 37, 'show', { mono: true, anchor: 'start', size: 19, o: right });
      s.text(c + 52, 64, '0', { anchor: 'start', size: 22, weight: 600, o: right });
    }
  },
};
