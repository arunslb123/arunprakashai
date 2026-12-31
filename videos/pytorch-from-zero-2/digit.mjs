import { readFileSync } from 'node:fs';
import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The network of the post (25,450 weights) and the first of the 10,000 test digits. The pictures of the weights come from the file that the page's own figure runs,
// the numbers from the run behind out.txt: what each of the 32 neurons adds up, before ReLU, and the ten scores.
const DATA = new URL('../../public/data/pytorch/', import.meta.url), NET = JSON.parse(readFileSync(new URL('digits-plain.json', DATA))), BYTES = new Int8Array(readFileSync(new URL('digits-plain.bin', DATA)));
const weights = (layer, row) => { const { start, columns, scale } = NET.layers[layer]; return Array.from({ length: columns }, (_, i) => BYTES[start + row * columns + i] * scale[row]); };
const FIRST = Array.from({ length: 32 }, (_, i) => weights(0, i)), LAST = Array.from({ length: 10 }, (_, i) => weights(1, i));
const SEVEN = JSON.parse(readFileSync(new URL('../../experiments/pytorch-from-zero-2/drawings.json', import.meta.url))).the_seven, INKED = SEVEN.pixels_0_to_255.map(value => value / 255);
const SUMS = [1.158, 4.512, -2.294, 0.355, 6.291, 1.48, -0.59, 4.998, 2.368, -0.227, 0.164, 1.003, 1.392, 1.609, 5.822, 5.238, -0.411, 2.246, -1.757, -1.355, -2.049, 5.231, 3.414, 4.408, -0.731, 3.707, 1.831, -4.582, 2.761, 3.46, 7.804, 2.158];
const A = 23, B = 27, PARTS = { [A]: ['6.6', '2.4', '0.2', '4.4'], [B]: ['2.8', '7.7', '0.3', '−4.6'] }; // up, down, the bias, and the sum
// The weights of neuron 24 before training and after 1 and 2 rounds through the 60,000 digits, a letter for each square, from a (far below 0) over i (0) to q (far above).
const EARLIER = [
  'ihijiijiijihiiijjiihiiihjiiiiijihhijijiiiiiijiiiihihiijhiihhhjjjihijihiijhjiihijhjjhijiiiijiiiiiiiiihiiiiijijijiihiiihhjiiijiihhjhihiiiiiiiiiiijjihiiihijiiiiihjiijhjiihjiiiihjhiiiihjiiiijhihhijiiiiiiijhiiiiihiihijhjihijhijiiiiijhhhiijijijiijiiiiijihiihihijijiiiijjihiiiiihjijjiiiijijiiiijhiihhiijijijiihiiiijhijijijjijihjiiiiiihjiihiihjihiijijihhijihiiiijhiihjijhiiihiiiiihhijjhijiijiiihijiiiiihjhihiiiihijiihiiijhhhijiiiihiihiihjiiiijiiihhihiiiiiihijijihiiiijhiijjhjijihiiiiihiiihiiijhjhiiiiiijiiiiiihhiijiiiiiiijjiiiihiiiiiijiiiiiiihjjiiiiihihjhiiijjijiiiiiiiiiiiijiiiiiiihiihiiihijhhiiiiiiiiiiihhiihijhijhiihijiihhiiiihiiijihjiiiiiihiiijjjiiihjijiihjhiiijiiiijiihiijiiiiiiiiijhiijjjiiihiihhijihiijiijiijiiiijiiihjiiiiiiijjjhiiihjijjiijiiiihjjiiiiihiiihhjhiihhiiiiijiiiiiihiiihihiii',
  'ihijiijiijihiiijjiihiiihjiiiiijihhijiiiiiiijjjkjjiihiijhiihhiiiiiijjihijkjllkkjkiijhijijihiiiiigfgghijklllmlkijiihjjigghggggghghjjkkkllljjjjiiijihggffefgghhijikkkkjkjjjjjiijhighgghghhhhijikjijlkkkjjijjhjiihihihhhiikkjjkjlmjjhjikiihihiijjjijjjjkkklklmkjjjjkkjhiiiijjjllkjkjlklmooljkjkkkiijhhiijmmmkjjkjjjlnomkiklllijjhihhlnnliiihihiiklkkijkkkiiihgfgikljghhfgffhhjijijjkjihhgfefhijihhhgfeefhhghijjkihgggeeegjkjgghhhfeffhghjjjiihggfgfgikljhhihhggffgfhiikijhggfgfhilkjihjihfeeeefhhjijiihghgiikkjiiikjheededfiijijhhihijjjkkjijjkjgdeddeijjjijihjjkjjkjkjjkkkigeddegijiiihghjjjkjkjjijjiihecdeegiiihhhhhiijiijjjjjihifeeddghhhijghhiijjjiijijjihgfddefgiiiihihjkjijhiijjjkjhhgfeefhhjiiihijjkiiijjjjjjiihgggggghjjiiijiihijjjkjjjkiijihhhhijhiiihihiiiikjjijikkjjjiihiijhhjhiiiiijjjikkkkjjkjkjjhihiii',
  'ihijiijiijihiiijjiihiiihjiiiiijihhijiiiiihijhiklkjjhiijhiihhjiiihhjihghijimmlkkjhijhijijjhjihhhfeeeghjklllnmkijiiijjihhhffefegghiikjjkklkjkjiijjiihgeecdfggghhhjjjjikkljjjjjjijggffggihhhhiijihjmlkkjkijjhihggihjihiiikkkjkklmjkhjhkihhighhijkkkkllmmlmlmnlkjkjkjihhgghijkmmllllmmnoqqmkkkljkhghffhhjnonlkklklloqqplikmllhhiggffkooliiihihiknolljjkkkihigeefhjligggeeddggjjjikkjiihhffddgijighgedcbdghghjjkkiihggeddgjkjghhgfdcdehghjjjiiiigfffgiklihiigfeedegfhijkikjigfgfijlkjjikhgdbccdfhhjijjjjhhgiikkkjjkkhfcccdcghjjkjiijijjjkllkjkkkhebcbcdijjjkiiijjkjjkkljklkkhdabbegijiiihfhjjkkjkkjjkjihebacddfijjhghghjjjijkkjjjhgfcacbcfhghijggghijjjjjkjjihfecabdegijiihhgjkiiiiiijjjjhffdcbdehhjiiigijkkiiijjkkjjghgfffffghjjiihkihhijkkkkkijiijihhhhhjhiiihighhiijjkijhjjkjjiihiijhhjhiijjjjkkkkjmkjkkjkjjhihiii'].map(text => [...text].map(letter => (letter.charCodeAt(0) - 105) / 8 * 0.36));
const INK = '#14204a', r1 = value => value.toFixed(1), write = value => value.toFixed(1).replace('-', '−');

// Pictures of 28 × 28 squares, as one path for each shade. A path is worked out once and then only moved.
const shades = (values, shade) => {
  const rows = {};
  for (let r = 0; r < 28; r++) for (let c = 0; c < 28;) {
    const level = shade(values[r * 28 + c]); let wide = 1;
    while (c + wide < 28 && shade(values[r * 28 + c + wide]) === level) wide++;
    if (level) (rows[level] ??= []).push(`M${c} ${r}h${wide + 0.06}v1.06h${-wide - 0.06}z`);
    c += wide;
  }
  return Object.entries(rows).map(([level, d]) => { const n = Number(level); return `<path d="${d.join('')}" fill="color-mix(in srgb, ${n > 100 ? INK : n > 0 ? '#5b3fd0' : '#d2492f'} ${n > 100 ? Math.round((n - 100) / 15 * 100) : Math.round(Math.abs(n) / 8 * 100)}%, #ffffff)"/>`; }).join('');
};
const ink = value => (value * 15 < 0.5 ? 0 : 100 + Math.round(value * 15)), weight = value => Math.round(clamp(value / 0.36, -1, 1) * 8);
const THE_7 = shades(INKED, ink), WEIGHTS = FIRST.map(row => shades(row, weight)), MET = Object.fromEntries([A, B].map(i => [i, shades(FIRST[i].map((value, k) => value * INKED[k]), value => Math.round(clamp(value / 0.28, -1, 1) * 8))]));
const GREW = [...EARLIER.map(row => shades(row, weight)), WEIGHTS[A]];
const ROWS = Array.from({ length: 28 }, (_, r) => shades(INKED.map((value, i) => (Math.floor(i / 28) === r ? value : 0)), ink));

function picture(s, paths, x, y, size, { o = 1, lit = 0, tall = size, ground = '#fff', edge = '#aab6d8' } = {}) {
  if (o < 0.01) return;
  s.raw(`<g opacity="${o.toFixed(2)}"><rect x="${r1(x)}" y="${r1(y)}" width="${r1(size)}" height="${r1(tall)}" fill="${ground}"/><g transform="translate(${r1(x)} ${r1(y)}) scale(${(size / 28).toFixed(4)} ${(tall / 28).toFixed(4)})">${paths}</g><rect x="${r1(x)}" y="${r1(y)}" width="${r1(size)}" height="${r1(tall)}" fill="none" stroke="${lit > 0.3 ? INK : edge}" stroke-width="${1 + 2 * lit}"/></g>`);
}

export default {
  title: 'How a network reads a 7',
  alt: 'A handwritten 7 is a picture of 28 rows of 28 numbers. The rows are laid end to end into a list of 784 numbers. 32 neurons read the list, each with its own 784 weights, which are drawn as pictures. In one, the ink of the 7 lies mostly on weights above 0, and the sum is 4.4. In another it lies on weights below 0, and the sum is minus 4.6. ReLU turns the sums below 0 into 0. Ten more neurons weigh the 32 numbers, and the one for the 7 gets the highest score, 7.2. As shares, that is 99 percent for the 7, and the picture is a 7.',
  code: `model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 32),
    nn.ReLU(),
    nn.Linear(32, 10),
)
picture, answer = new_digits[0]
with torch.inference_mode():
    scores = model(picture)[0]
    shares = torch.softmax(scores, dim=0)
print(shares.argmax(), answer)`,
  steps: [
    { name: 'The picture', rest: 0, lines: [[], [7]], say: 'How does a network read this? It has never seen this picture. | For the computer it is 28 rows of 28 numbers: 0 is empty, 1 is full ink.' },
    { name: 'One long list', rest: 0.25, lines: [[8, 9], [2]], say: 'The trained model gets the picture. | First, the rows are laid end to end: one list of 784 numbers.' },
    { name: '32 neurons', rest: 0.25, lines: [[3], [3], [3], [3]], say: 'Then 32 neurons read the list. Each has its own weight for every square. | Here are the weights of one: violet above 0, red below. | Ink on violet adds, ink on red takes away. The sum is 4.4. | In this one the 7 lies mostly on red: minus 4.6.' },
    { name: 'The bend', rest: 0.25, lines: [[3], [4]], say: 'Now all 32 have a number, | and {ReLU~rayloo} turns those below 0 into 0.' },
    { name: 'Ten scores', rest: 0.25, lines: [[5], [5], [10]], say: 'Ten more neurons weigh the 32 numbers, one for each digit. | The 7 gets the highest score. | As a share: 99 percent.' },
    { name: 'The answer', lines: [[11], []], say: 'So it says 7, and that is right. | Nobody told it what a 7 looks like. Training found the weights.' },
  ],
  poster: [2, 2],
  stage(s, T) {
    const t = T.t, at = (step, cue, late = 0) => T.time(step, cue) + late, go = (from, seconds) => { const p = clamp((t - from) / seconds); return p < 0.5 ? 2 * p * p : 1 - 2 * (1 - p) ** 2; };
    const LX = 14, LW = 532, LY = 14, LH = 26;                       // the list of 784
    const listed = T.on(1, 1, 0.3), flat = r => go(at(1, 1, 0.2) + r * 0.09, 0.5);

    // ---- the picture, and its numbers
    const P = 252, PX = 24, PY = 78, U = P / 28, big = T.off(2, 0, 0.4);
    if (big > 0.01) s.group({ o: big }, () => {
      if (t < at(1, 1, 0.1)) picture(s, THE_7, PX, PY, P, { o: T.on(0, 0, 0.3) });
      else {
        s.raw(`<rect x="${PX}" y="${PY}" width="${P}" height="${P}" fill="#fff" stroke="#aab6d8"/>`);
        ROWS.forEach((row, r) => s.raw(`<g transform="translate(${PX} ${PY}) scale(${U})" opacity="${lerp(1, 0.18, clamp(flat(r) * 3)).toFixed(2)}">${row}</g>`));
      }
      // a small part of it, seen closer
      const R = 7, C = 6, n = 5, near = T.on(0, 1, 0.7, 0.3) * T.off(1, 0, 0.3), CX = 316, CY = 104, W = 44;
      if (near > 0.01) s.group({ o: near }, () => {
        s.raw(`<path d="M${PX + (C + n) * U} ${PY + R * U}L${CX} ${CY}M${PX + (C + n) * U} ${PY + (R + n) * U}L${CX} ${CY + n * W}" stroke="${FILL.amber[1]}" stroke-width="1.5" fill="none"/><rect x="${PX + C * U}" y="${PY + R * U}" width="${n * U}" height="${n * U}" fill="none" stroke="${FILL.amber[1]}" stroke-width="3"/>`);
        for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
          const value = INKED[(R + r) * 28 + C + c];
          s.raw(`<rect x="${CX + c * W}" y="${CY + r * W}" width="${W}" height="${W}" fill="color-mix(in srgb, ${INK} ${Math.round(value * 100)}%, #fff)" stroke="#aab6d8"/>`);
          s.text(CX + (c + 0.5) * W, CY + (r + 0.5) * W, value < 0.05 ? '0' : value > 0.95 ? '1' : value.toFixed(1), { size: 18, weight: 500, tone: value > 0.45 ? 'white' : 'ink' });
        }
        s.raw(`<rect x="${CX}" y="${CY}" width="${n * W}" height="${n * W}" fill="none" stroke="${FILL.amber[1]}" stroke-width="3"/>`);
        // "0 is empty, 1 is full ink": two rows of 0, then the four 1s
        [[0, 3, 5, 2, T.on(0, 1, 0.3, 3.4) * T.off(0, 1, 0.3, 4.6)], [1, 1, 4, 1, T.on(0, 1, 0.3, 4.7)]].forEach(([c, r, wide, tall, o]) => {
          for (const [colour, width] of [[INK, 8], ['#ffe24a', 5]]) if (o > 0.01) s.raw(`<rect x="${CX + c * W + 3}" y="${CY + r * W + 3}" width="${wide * W - 6}" height="${tall * W - 6}" fill="none" stroke="${colour}" stroke-width="${width}" opacity="${o.toFixed(2)}"/>`);
        });
      });
      const shut = Math.max(T.on(0, 0, 0.4, 0.3) * T.off(0, 1, 0.3), T.show([1, 0], [1, 1]));
      s.arrow([[PX + P + 14, PY + P / 2], [PX + P + 74, PY + P / 2]], { width: 3, o: shut });
      s.box(PX + P + 84, PY + P / 2 - 60, 160, 120, { fill: 'violet', label: t < at(1, 0) ? '?' : 'model', mono: t >= at(1, 0), size: t < at(1, 0) ? 56 : 24, weight: 600, radius: 8, o: shut });
      s.text(PX + P / 2, PY + P + 26, '28 rows of 28 numbers', { size: 19, weight: 500, o: T.on(0, 1, 0.4, 0.8) });
    });

    // ---- the list
    if (listed > 0) {
      s.raw(`<rect x="${LX}" y="${LY}" width="${LW}" height="${LH}" fill="#fff" stroke="#aab6d8" opacity="${listed.toFixed(2)}"/>`);
      ROWS.forEach((row, r) => {
        const p = flat(r); if (p <= 0) return;
        const w = LW / 28, x = lerp(PX, LX + r * w, p), y = lerp(PY + r * U, LY, p), wide = lerp(U, w / 28, p), high = lerp(U, LH, p);
        s.raw(`<g transform="translate(${x.toFixed(2)} ${y.toFixed(2)}) scale(${wide.toFixed(4)} ${high.toFixed(3)}) translate(0 ${-r})">${row}${p < 1 ? `<rect x="0" y="${r}" width="28" height="1" fill="none" stroke="${FILL.amber[1]}" stroke-width="2" vector-effect="non-scaling-stroke"/>` : ''}</g>`);
      });
      s.text(280, LY + LH + 17, 'the list: 784 numbers', { size: 18, tone: 'soft', o: T.on(1, 1, 0.4, 2.8) * T.off(2, 1, 0.3) });
    }

    // ---- the 32 neurons, each drawn as its 784 weights
    const PITCH = 66, TW = 48, spot = i => [23 + (i % 8) * PITCH, 76 + Math.floor(i / 8) * 88];
    const arrive = i => T.on(2, 0, 0.35, 0.5 + i * 0.05), away = T.on(2, 1, 0.4) * T.off(3, 0, 0.5), bend = T.on(3, 1, 0.6, 0.5), field = T.off(4, 0, 0.4);
    if (T.on(2, 0) > 0 && field > 0.01) for (let i = 0; i < 32; i++) {
      const [x, y] = spot(i), below = SUMS[i] < 0, rest = 1 - away;
      picture(s, WEIGHTS[i], x, y, TW, { o: arrive(i) * rest * field * (below ? lerp(1, 0.3, bend) : 1) });
      const told = go(at(3, 0, 0.3) + i * 0.03, 0.3) * rest * field;
      s.text(x + TW / 2, y + TW + 14, below && bend > 0.5 ? '0' : write(SUMS[i]), { size: 17, weight: 600, tone: below ? (bend > 0.5 ? 'soft' : 'coral') : 'violet', o: told });
    }

    // ---- one of them at work: ink times weight, square by square
    const Q = 158, QY = 96, XS = [16, 201, 386];
    [[A, 1, 2, 3], [B, 3, 3, 4]].forEach(([i, cue, meet, end], turn) => {
      const from = turn ? [2, 3] : [2, 1], o = T.on(...from, 0.3) * (turn ? T.off(3, 0, 0.4) : T.off(2, 3, 0.3)); if (o < 0.01) return;
      const grow = T.on(...from, 0.8), [x, y] = spot(i), over = turn ? T.on(2, 3, 0.8, 0.8) : T.on(2, 2, 0.9, 0.1), sum = turn ? T.on(2, 3, 0.4, 2.2) : T.on(2, 2, 0.4, 1.3);
      s.group({ o }, () => {
        picture(s, WEIGHTS[i], lerp(x, XS[1], grow), lerp(y, QY, grow), lerp(TW, Q, grow));
        picture(s, THE_7, XS[0], QY, Q, { o: turn ? 1 : T.on(2, 2, 0.4) });
        s.text(XS[0] + Q / 2, QY - 17, 'the ink', { size: 18, weight: 500, o: turn ? 1 : T.on(2, 2, 0.4) }); s.text(XS[1] + Q / 2, QY - 17, 'its weights', { size: 18, weight: 500, o: grow });
        s.sign((XS[0] + Q + XS[1]) / 2, QY + Q / 2, '×', { r: 12, size: 19, o: turn ? 1 : T.on(2, 2, 0.4) }); s.sign((XS[1] + Q + XS[2]) / 2, QY + Q / 2, '=', { r: 12, size: 19, o: over });
        // both slide onto the third place and leave what they make together
        if (over > 0 && over < 1) { picture(s, WEIGHTS[i], lerp(XS[1], XS[2], over), QY, Q, { o: 0.45 * (1 - over) + 0.1 }); picture(s, THE_7, lerp(XS[0], XS[2], over), QY, Q, { o: 0.5 * (1 - over) + 0.1, ground: 'none' }); }
        picture(s, MET[i], XS[2], QY, Q, { o: clamp(over * 2 - 1) });
        s.text(XS[2] + Q / 2, QY - 17, 'where they meet', { size: 18, weight: 500, o: over });
        // the colours, explained
        const key = turn ? 0 : T.show([2, 1], [2, 2]);
        if (key > 0.01) s.raw(`<g opacity="${key.toFixed(2)}"><rect x="176" y="286" width="22" height="22" fill="#5b3fd0"/><rect x="176" y="320" width="22" height="22" fill="#d2492f"/></g>`);
        s.text(210, 297, 'above 0: ink here adds', { size: 19, anchor: 'start', o: key }); s.text(210, 331, 'below 0: ink here takes away', { size: 19, anchor: 'start', o: key });
        // the sum: a bar up and a bar down
        const [up, down, bias, all] = PARTS[i], K = 26, base = 304, b = turn ? T.on(2, 3, 0.7, 1.6) : T.on(2, 2, 1, 1.4), total = turn ? T.on(2, 3, 0.4, 2.6) : T.on(2, 2, 0.4, 3.6);
        [[up, 'ink on violet: +', 'violet', '#5b3fd0'], [down, 'ink on red: −', 'coral', '#d2492f'], [bias, 'its bias: +', 'ink', '#5b3fd0']].forEach(([value, name, tone, colour], k) => {
          const y = base + k * 36, p = k === 2 ? clamp(total * 1.5) : b;
          s.text(158, y, name, { size: 18, anchor: 'end', tone, weight: 500, o: p }); s.raw(`<rect x="166" y="${y - 12}" width="${r1(Number(value) * K * p)}" height="24" fill="${colour}"/>`); s.text(174 + Number(value) * K, y, value, { size: 19, weight: 600, anchor: 'start', o: p });
        });
        s.box(438, base - 12, 106, 60, { fill: all[0] === '−' ? 'coral' : 'violet', label: all, size: 28, weight: 600, o: total, lit: total });
      });
    });

    // ---- the last layer: 32 numbers, ten neurons
    const last = T.on(4, 0, 0.5, 0.6), CW = LW / 32, CELL = 58, DX = d => 38 + d * 53.8, DY = 222;
    if (T.on(4, 0) > 0) {
      const from = at(4, 0, 1.4), turn = d => lerp(from, at(4, 1, -0.1), 1 - (1 - d / 10) ** 1.25), done = d => go(turn(d), 0.2), gone = T.off(5, 0, 0.4), end = T.off(5, 1, 0.4), stay = T.on(4, 1, 0.3);
      // the fan of lines: how much each of the 32 adds to a digit
      const fan = (d, o) => {
        if (o < 0.02) return;
        const up = [], down = [];
        SEVEN.after_relu.forEach((value, i) => { const part = value * LAST[d][i], w = Math.min(7, Math.abs(part) * 2.6); if (w > 0.25) (part > 0 ? up : down).push(`<path d="M${r1(LX + (i + 0.5) * CW)} ${CELL + 28}L${r1(DX(d))} ${DY - 19}" stroke-width="${r1(w)}"/>`); });
        s.raw(`<g fill="none" opacity="${(o * 0.75).toFixed(2)}"><g stroke="#d2492f">${down.join('')}</g><g stroke="#5b3fd0">${up.join('')}</g></g>`);
      };
      if (stay < 1) for (let d = 0; d < 10; d++) fan(d, go(turn(d) - 0.1, 0.12) * (d === 9 ? 1 : 1 - go(turn(d + 1) - 0.1, 0.12)) * (1 - stay));
      fan(7, stay * gone);
      // the 32 numbers leave their neurons and line up
      SEVEN.after_relu.forEach((value, i) => { const p = T.on(4, 0, 0.8, 0.15 + i * 0.012), [x, y] = spot(i); s.raw(`<rect x="${r1(lerp(x, LX + i * CW, p))}" y="${r1(lerp(y, CELL, p))}" width="${r1(lerp(TW, CW, p))}" height="${r1(lerp(TW, 28, p))}" fill="color-mix(in srgb, #5b3fd0 ${Math.round(value / 7.8 * 85)}%, #fff)" stroke="#aab6d8" opacity="${T.on(4, 0, 0.3).toFixed(2)}"/>`); });
      s.text(LX, CELL + 42, '32 numbers', { size: 17, tone: 'soft', anchor: 'start', o: last * T.off(4, 0, 0.25, 1.05) });
      const share = T.on(4, 2, 0.9, 0.3), base = 408, tall = 84;
      if (end > 0.01) s.group({ o: end }, () => SEVEN.scores.forEach((score, d) => {
        const win = d === 7 ? 1 : 0, x = DX(d), told = done(d);
        s.sign(x, DY, d, { r: 19, size: 21, fill: win && stay > 0.5 ? 'amber' : 'violet', o: last });
        s.box(x - 25, DY + 28, 50, 30, { fill: score > 0 ? 'violet' : 'white', label: write(score), size: 17, weight: win ? 600 : 400, radius: 2, o: told, lit: win * stay * (1 - share) });
        s.raw(`<rect x="${r1(x - 18)}" y="${r1(base - Math.max(1.5, SEVEN.shares[d] * tall) * share)}" width="36" height="${r1(Math.max(1.5, SEVEN.shares[d] * tall) * share)}" fill="${FILL.green[0]}" stroke="${FILL.green[1]}"/>`);
        s.text(x, base + 17, SEVEN.shares[d] < 0.001 ? '0%' : `${(SEVEN.shares[d] * 100).toFixed(win ? 0 : 1)}%`, { size: 17, weight: win ? 700 : 400, tone: win ? 'green' : 'soft', o: share });
      }));
      s.text(LX, DY + 76, 'scores', { mono: true, size: 17, anchor: 'start', o: go(turn(0), 0.3) * end });
      s.text(LX, base - 60, 'shares', { mono: true, size: 17, anchor: 'start', o: share * end });
      s.text(LX, DY - 66, 'a thick line\ncounts for more', { size: 17, tone: 'soft', anchor: 'start', o: stay * gone * T.on(4, 1, 0.4, 0.8) });
      // where the weights came from: one neuron, before training and later
      const S = 118;
      s.text(280, 244, 'the weights of one neuron, while it learned', { size: 19, weight: 500, o: T.on(5, 1, 0.4, 0.4) });
      if (end < 1) GREW.forEach((paths, k) => { const o = T.on(5, 1, 0.5, 0.5 + k * 0.7), x = 14 + k * 138; picture(s, paths, x, 268, S, { o }); s.text(x + S / 2, 404, ['at the start', '1 epoch', '2 epochs', '5 epochs'][k], { size: 18, weight: 500, o }); if (k) s.arrow([[x - 17, 327], [x - 4, 327]], { o }); });
      // the answer, beside the picture
      const right = T.on(5, 0, 0.5);
      if (right > 0) {
        picture(s, THE_7, 150, 98, 92, { o: right });
        s.arrow([[254, 144], [300, 144]], { p: right, width: 3 });
        s.box(312, 106, 78, 76, { fill: 'green', label: '7', size: 46, weight: 600, o: T.on(5, 0, 0.4, 0.4) });
        s.mark(420, 144, true, { o: T.on(5, 0, 0.4, 1.5) });
      }
    }
  },
};
