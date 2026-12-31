import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The 267 birds that the model learns from: 3 digits for the flipper in millimetres, 3 for the weight in hundredths of a kilogram.
const BIRDS = '185360185315231565190390192395191370199332220470230570193360225525187380188305190358174340185340215540191305197415191335189320181318218530210430208445219520195440184348178390196355190425205455191390202340181285229595195330199375187290198445228540210420190390182320195468190360190370187320216555197478187320183355215515228560195335189350178290197450186310210470190332196350176345215475189380201400207505215505196368220505220540185370216475191340187370225500186380218460191380209440187335208395216475222600190345222535195365181362181330219485224555184465209480205430213540193350210445188430211480217490201405197372193320211450190370198378193340191328192350195400217438228550193425187348195332214440187380190345215500220500210420208430187325188330212475190425195345230580190372197375213510203405215510182315201445200380214465217585186350193380190390218495199378221530203410185395230550194355184390199390230570208458201405202380190360222575186305181360203462188290213440194378178325180360196470196408214465206395185365190365183308210410188410197415195415220515208535210455222488190460215500184332197428219525193345216500197350180395196415193420196355192270226520215565218570180380221500230555195385212472190380193380195325195345198382210415185340185370230605215550184285182342194420198370186355207400225540228560223555230585210400225570190305210460208430191318187365172315218570210395191415187315192300213495220530197345188352221630189335194352229580193292210485192410214492197330195390187335189332181375192372224565203472215485220600193380195425187290189365213585193365193375195360200398224535212520215530'.match(/.{6}/g).map(b => ({ mm: Number(b.slice(0, 3)), kg: Number(b.slice(3)) / 100 }));
const MEAN = 200.798, SPREAD = 14.418;
// The first round and the second, as PyTorch works them out: the dial, then the guess, the error and the slope for the first bird, the mean slope of all birds, the nudge.
const ROUNDS = [
  { w: -0.0075, guess: '−0.85 kg', error: '−4.45', own: '−1,646', slope: '−2,094', nudge: '0.05 × (−2,094) = −104.7', next: 104.7 },
  { w: 104.7, guess: '19,374 kg', error: '19,370.2', own: '7,166,974', slope: '8,486,456', nudge: '0.05 × 8,486,456 = 424,323', next: -424218 },
];
const PRINTED = ['27', '4.4e+08', '7.3e+15', '1.2e+23', '2e+30', 'inf', 'inf', 'inf', 'inf', 'inf', 'inf', 'inf', 'nan'];
/** The line after `k` steps on the repaired numbers. Each step takes 1/10 of the way to the best line. */
const lineAt = k => ({ w: 0.73181 + (-0.00749 - 0.73181) * 0.90037 ** k, b: 4.18848 + (0.53644 - 4.18848) * 0.9 ** k });
const lossOf = ({ w, b }) => BIRDS.reduce((sum, { mm, kg }) => sum + (w * (mm - MEAN) / SPREAD + b - kg) ** 2, 0) / BIRDS.length;
// a pile of dots for every 2 millimetres
const PILES = {};
for (const bird of BIRDS) { const bin = Math.floor(bird.mm / 2); bird.high = PILES[bin] = (PILES[bin] ?? 0) + 1; bird.bin = bin * 2 + 0.5; }

export default {
  title: 'Why the loss explodes, and the repair',
  alt: 'The five lines should learn how heavy a penguin is from the length of its flipper. The flippers are about 200 millimetres long, so the slope is huge. The dial jumps to 105, then to minus 424,218. The printed loss grows from 27 to more than 400 million and on, becomes inf in round 6 and nan in round 13. Then the average of 201 is taken away from every flipper, and the rest is divided by the spread of 14. Now the numbers lie around 0, a fresh model starts with a slope of only minus 1.5, its line climbs onto the birds, and the loss falls to 0.16.',
  code: `for step in range(13):
    guess = model(flipper)
    loss = loss_fn(guess, kilos)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"{loss:.2g}")
x = (flipper - mean) / spread
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.05)
for step in range(200):
    guess = model(x)`,
  steps: [
    { name: 'A penguin', rest: 0.6, lines: [[], []], say: 'This penguin has a flipper of 185 millimetres. It weighs 3.6 kilograms. | Can our loop learn from the flipper how heavy a bird is?' },
    { name: 'Round one', lines: [[1, 2], [5], [6]], say: 'It guesses {−0.85~minus 0.85} kilograms. | The slope is 2 times the error, times what went in: 185. | So the slope is huge, and the dial jumps to 105.' },
    { name: 'Round two', rest: 1.1, lines: [[1, 2], [3, 7], [5, 6]], say: 'Now the model says 19 tonnes for this bird, like three elephants. | The loss jumps from 27 to more than 400 million, | and the dial flies to the other side.' },
    { name: 'inf and nan', lines: [[1, 2, 3, 4, 5, 6, 7], [7], [7]], say: 'Every round is worse. | In round six the squares add up to more than PyTorch can write down: {inf~infinity}. | Then {nan~nan}, not a number.' },
    { name: 'The repair', lines: [[8], [8], [8]], say: 'The repair: from each flipper, take away the average, 201. | Then divide by 14.4, the usual distance from it. | Now everything that goes in is near 0.' },
    { name: 'The same loop again', lines: [[9, 10, 11], [12, 13], [], []], say: 'A fresh model, because the old one is full of {nan~nan}. | Then the same loop, with x: now the line climbs onto the birds. | The slope in round one is only {−1.5~minus 1.5}, where it was {−2,094~minus 2,094}. So the steps are small. | If a loss explodes, look at the numbers that go in.' },
  ],
  poster: [3, 2],
  stage(s, T) {
    // one bird, and 266 more
    const small = T.on(1, 0, 0.7), chain = T.off(3, 0, 0.4), first = T.off(1, 0, 0.3);
    s.group({ x: lerp(64, 38, small), y: lerp(52, 14, small), scale: lerp(1.75, 0.74, small), o: chain }, () => penguin(s));
    s.line([[62, 160], [38, 268]], { tone: 'blue', width: 3, o: first * T.on(0, 0, 0.4, 0.9) });
    s.text(20, 308, '185 mm', { anchor: 'start', size: 24, weight: 600, tone: 'blue', o: first * T.on(0, 0, 0.4, 1.4) });
    s.box(100, 346, 140, 44, { label: '3.6 kg', size: 24, weight: 600, o: first * T.on(0, 0, 0.4, 3.6) });
    if (first > 0) for (let i = 0; i < 266; i++) {
      const o = first * T.on(0, 1, 0.3, (i % 14) * 0.02 + Math.floor(i / 14) * 0.05), x = 306 + (i % 14) * 16.5, y = 30 + Math.floor(i / 14) * 20;
      if (o > 0.02) s.raw(`<g opacity="${o.toFixed(2)}"><ellipse cx="${x}" cy="${y + 7}" rx="5" ry="7.5" fill="#14204a"/><ellipse cx="${x}" cy="${y + 8.5}" rx="2.8" ry="5" fill="#fff"/></g>`);
    }

    s.text(413, 424, '266 more birds', { size: 18, o: first * T.on(0, 1, 0.4, 0.4) });

    // what the five lines do with this bird in round one and round two
    const second = T.on(2, 0) > 0.5 ? 1 : 0, r = ROUNDS[second], in1 = T.on(1, 0, 0.4, 0.5) * chain;
    const slope = second ? T.on(2, 2) : T.on(1, 1), out = second ? T.on(2, 2, 0.3, 0.3) : T.on(1, 2), move = second ? T.on(2, 2, 0.8, 1.1) : T.on(1, 2, 0.9, 1.6);
    s.box(140, 36, 74, 44, { fill: 'blue', label: '185', size: 21, o: in1 });
    s.arrow([[220, 58], [244, 58]], { o: in1 });
    s.box(250, 36, 116, 44, { fill: 'violet', label: '× w + b', mono: true, size: 19, o: in1 });
    s.text(308, 98, `w = ${second ? '104.7' : '−0.0075'}`, { mono: true, size: 18, tone: 'violet', o: in1 });
    s.arrow([[372, 58], [396, 58]], { o: in1 });
    s.box(402, 36, 138, 44, { fill: second ? 'coral' : 'green', label: r.guess, size: 21, weight: 500, o: (second ? T.on(2, 0) : T.on(1, 0, 0.4, 1.4)) * chain });
    s.text(471, 98, 'really 3.6 kg', { size: 18, tone: 'soft', o: T.on(1, 0, 0.4, 2) * chain });

    // The slope of this bird, factor by factor, then the mean of all birds. The 185 comes down from the top.
    const Y = 146, fly = second ? 1 : T.on(1, 1, 0.8, 2), row = slope * chain, whole = second ? T.on(2, 2, 0.3, 0.2) : T.on(1, 1, 0.4, 3.6);
    s.text(18, Y + 21, 'slope', { anchor: 'start', size: 18, weight: 500, o: row });
    s.box(70, Y, 28, 42, { label: '2', size: 19, o: row });
    s.text(108, Y + 21, '×', { size: 19, o: row });
    s.box(118, Y, 74, 42, { fill: 'coral', label: r.error, size: second ? 17 : 19, o: row });
    s.text(202, Y + 21, '×', { size: 19, o: row });
    s.box(lerp(140, 212, fly), lerp(36, Y, fly), lerp(74, 54, fly), 42, { fill: 'blue', label: '185', size: 19, o: (fly > 0 ? 1 : 0) * row, lit: fly * T.off(1, 2) });
    s.text(277, Y + 21, '=', { size: 19, o: row * whole });
    s.box(288, Y, 100, 42, { fill: 'coral', label: r.own, size: 19, o: row * whole });
    s.arrow([[394, Y + 21], [420, Y + 21]], { o: out * chain });
    s.box(426, Y, 114, 42, { fill: 'coral', label: r.slope, size: 20, weight: 600, o: out * chain, lit: out * (1 - move) * chain });
    s.text(155, Y + 58, 'error', { size: 16, tone: 'soft', o: row });
    s.text(239, Y + 58, 'what went in', { size: 16, tone: 'soft', o: row * fly });
    s.text(338, Y + 58, 'this bird', { size: 16, tone: 'soft', o: row * whole });
    s.text(483, Y + 58, 'mean of 267', { size: 16, tone: 'soft', o: out * chain });

    // 19 tonnes: a big elephant weighs about 6
    const herd = T.on(2, 0, 0.3, 1.8) * T.off(2, 2, 0.2);
    s.text(20, 178, 'as heavy as', { anchor: 'start', size: 18, tone: 'soft', o: herd });
    [140, 276, 412].forEach((x, i) => s.group({ x, y: 138, o: T.on(2, 0, 0.3, 1.9 + i * 0.25) * herd }, () => elephant(s)));

    // where the dial stands. The line is drawn from further and further away.
    const L = 312, nudge = second ? T.on(2, 2, 0.3, 0.6) : T.on(1, 2, 0.4, 0.9), line = T.on(1, 0, 0.4, 0.5) * chain, away = T.on(2, 2, 0.8, 0.2), px = Math.exp(lerp(Math.log(2), Math.log(210 / 424218), away));
    s.text(280, 252, r.nudge, { size: 20, weight: 500, o: nudge * chain });
    s.line([[24, L], [536, L]], { tone: '#8d9ac4', o: line });
    s.line([[280, L - 9], [280, L + 9]], { tone: 'green', width: 4, o: line });
    s.text(540, L - 26, 'zoomed out 4,000 times', { anchor: 'end', size: 17, tone: 'soft', o: away * chain });
    s.text(280, L + 26, 'the best w: 0.05', { size: 18, tone: 'green', weight: 500, o: line });
    const w = second ? lerp(104.7, r.next, move) : lerp(-0.0075, r.next, move), x = 280 + w * px, hop = Math.sin(Math.PI * move) * 26;
    s.raw(`<circle cx="${x.toFixed(1)}" cy="${(L - hop).toFixed(1)}" r="10" fill="${FILL.violet[0]}" stroke="#14204a" stroke-width="2.5" opacity="${line.toFixed(2)}"/>`);
    const there = second ? (move > 0.95 ? '−424,218' : '104.7') : move > 0.95 ? '104.7' : move === 0 ? '−0.0075, nearly there' : '';
    s.text(clamp(x, 70, 500), L - 26, there && `w = ${there}`, { mono: true, size: 18, weight: 600, tone: 'violet', o: line * (second && move > 0 && move < 0.95 ? 0 : second && away > 0.3 && move === 0 ? 0 : 1) });

    // what is printed: a short strip in the first two rounds, then the whole stage
    const wide = T.on(3, 0, 0.6), gone = T.off(4, 0, 0.4), begun = T.on(2, 1) * gone, STEP = 25;
    const top = lerp(364, 44, wide);
    s.text(20, lerp(384, 24, wide), wide > 0.5 ? 'printed, round by round' : 'printed', { anchor: 'start', tone: 'soft', size: 18, o: begun * clamp(Math.abs(wide - 0.5) * 6 - 2) });
    s.box(lerp(92, 20, wide), lerp(362, 40, wide), lerp(448, 520, wide), lerp(58, 13 * STEP + 14, wide), { o: begun });
    PRINTED.forEach((text, i) => {
      const o = i < 2 ? T.on(2, 1, 0.3, [0.2, 1.4][i]) : i < 5 ? T.on(3, 0, 0.3, 0.2 + (i - 2) * 0.55) : i < 12 ? T.on(3, 1, 0.25, i === 5 ? 0.2 : 2.4 + (i - 6) * 0.12) : T.on(3, 2, 0.3, 0.2), y = top + 14 + i * STEP, word = i > 4;
      s.text(lerp(116, 52, wide), y, i + 1, { anchor: 'end', size: 16, tone: 'soft', o: o * gone });
      s.text(lerp(130, 66, wide), y, text, { mono: true, anchor: 'start', size: 17, weight: word ? 600 : 400, tone: word ? 'coral' : 'ink', o: o * gone });
    });
    s.text(lerp(224, 160, wide), top + 14 + STEP, 'about 440 million', { anchor: 'start', size: 18, tone: 'soft', o: T.on(2, 1, 0.4, 2.2) * gone });
    s.text(160, 44 + 14 + 4 * STEP, 'a 2 with 30 zeros', { anchor: 'start', size: 18, tone: 'soft', o: T.on(3, 0, 0.4, 2.2) * gone });
    s.text(120, 44 + 14 + 5 * STEP, 'infinity: too big to write down', { anchor: 'start', size: 18, o: T.on(3, 1, 0.4, 1) * gone });
    s.text(120, 44 + 14 + 12 * STEP, 'not a number', { anchor: 'start', size: 18, o: T.on(3, 2, 0.4, 0.8) * gone });

    // the birds on a ruler: slide them to 0, then measure in steps of 14.4 millimetres
    const birds = T.on(4, 0, 0.6, 0.2);
    if (birds > 0) {
      const slide = T.on(4, 0, 1.4, 2.6), close = T.on(4, 1, 1.4, 0.3), named = T.on(4, 1, 0.4, 2), spread = T.on(5, 0, 1.2, 0.4);
      const zero = lerp(44, 280, slide), scale = lerp(2.1, 8, close), G = lerp(300, 372, spread), at = mm => zero + (mm - MEAN * slide) * scale, r0 = lerp(2.1, 4, close), pitch = lerp(4.6, 7.6, close), KG = 50;
      const place = b => [at(lerp(b.bin, b.mm, spread)), lerp(300 - (b.high - 0.5) * pitch - 3, G - b.kg * KG, spread)];
      s.line([[20, G], [540, G]], { tone: '#8d9ac4', o: birds });
      const tick = (px, label, o, strong) => { if (px > 26 && px < 534) { s.line([[px, G - 5], [px, G + 6]], { tone: strong ? 'ink' : '#8d9ac4', width: strong ? 3 : 2, o }); s.text(px, G + 24, label, { size: 18, weight: strong ? 600 : 400, tone: strong ? 'ink' : 'soft', o }); } };
      tick(zero, '0', birds, true);
      for (const mm of [50, 100, 150, 200]) tick(at(mm), mm, birds * T.off(4, 0, 0.3, 2.5));
      for (const k of [-2, -1, 1, 2]) tick(at(MEAN + k * SPREAD), named > 0.5 ? String(k).replace('-', '−') : `${k < 0 ? '−' : ''}${(Math.abs(k) * 14.4).toFixed(1)}`, close * (named > 0 && named < 1 ? Math.abs(named - 0.5) * 2 : 1));
      s.text(536, G + 48, named > 0.5 ? 'x' : slide > 0.5 ? 'flipper - mean' : 'flipper', { mono: true, anchor: 'end', size: 19, o: birds });
      s.raw(`<g fill="${FILL.blue[0]}" stroke="${FILL.blue[1]}" stroke-width="${lerp(0.6, 1, close).toFixed(2)}" opacity="${birds.toFixed(2)}">${BIRDS.slice(1).map(place).map(([cx, cy]) => `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r0.toFixed(1)}"/>`).join('')}</g>`);
      const [bx, by] = place(BIRDS[0]), ours = T.on(4, 0, 0.4, 0.8);
      s.raw(`<circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="${lerp(4.5, 7, close).toFixed(1)}" fill="${FILL.amber[0]}" stroke="#14204a" stroke-width="2" opacity="${ours.toFixed(2)}"/>`);

      // the same bird: 185 minus the average, divided by the spread. The names are the names in the code.
      const sums = birds * T.off(5, 0, 0.3), less = sums * T.on(4, 0, 0.4, 2.2), result = sums * T.on(4, 0, 0.4, 3), parted = sums * T.on(4, 1, 0.4, 0.4), last = sums * T.on(4, 1, 0.4, 1.6), y = 36;
      s.group({ x: 16, y: 6, scale: 0.48, o: sums }, () => penguin(s));
      s.box(88, y - 19, 56, 38, { fill: 'blue', label: '185', size: 20, o: sums }); s.text(116, y + 34, 'flipper', { mono: true, size: 17, o: sums });
      s.text(157, y, '−', { size: 21, o: less }); s.box(170, y - 19, 70, 38, { label: '200.8', size: 20, o: less }); s.text(205, y + 34, 'mean', { mono: true, size: 17, o: less });
      s.text(253, y, '=', { size: 21, o: result }); s.text(293, y, '−15.8', { size: 20, weight: 500, o: result });
      s.text(334, y, '÷', { size: 21, o: parted }); s.box(348, y - 19, 60, 38, { label: '14.4', size: 20, o: parted }); s.text(378, y + 34, 'spread', { mono: true, size: 17, o: parted });
      s.text(422, y, '=', { size: 21, o: last }); s.box(436, y - 19, 72, 38, { fill: 'blue', label: '−1.1', size: 22, weight: 600, o: last, lit: T.on(4, 2, 0.4) * sums }); s.text(472, y + 34, 'x', { mono: true, size: 17, o: last });

      // the line of the model, round after round
      if (spread > 0) {
        const p = T.on(5, 1, 4, 0.1), k = Math.min(199, Math.round(199 * clamp(p) ** 2.4)), m = lineAt(k), X = v => 280 + v * SPREAD * 8, seen = T.on(5, 0, 0.5, 1.6);
        for (const kg of [0, 2, 4, 6]) { s.text(22, G - kg * KG - (kg ? 0 : 14), kg, { size: 17, tone: 'soft', o: spread }); if (kg) s.line([[36, G - kg * KG], [44, G - kg * KG]], { tone: '#8d9ac4', o: spread }); }
        s.text(22, 30, 'kg', { anchor: 'start', size: 18, tone: 'soft', o: spread });
        s.raw(`<path d="M${X(-2.15)} ${(G - (m.w * -2.15 + m.b) * KG).toFixed(1)}L${X(2.2)} ${(G - (m.w * 2.2 + m.b) * KG).toFixed(1)}" stroke="#6a4fd8" stroke-width="5" stroke-linecap="round" opacity="${seen.toFixed(2)}"/>`);
        s.text(536, 22, 'learning rate 0.05, as before', { anchor: 'end', size: 18, tone: 'soft', o: T.on(5, 0, 0.5, 0.9) });
        s.text(80, 34, `round ${k + 1}`, { anchor: 'start', size: 20, o: seen });
        // at the end, both numbers that went in, side by side
        const last = T.on(5, 2);
        [[false, '172 to 231', '−2,094', 'the loss explodes'], [true, '−2 to 2', '−1.5', 'the loss falls']].forEach(([good, went, felt, then], i) => {
          const y = 298 + i * 36, o = T.on(5, 2, 0.4, 0.2 + i * 0.6);
          s.mark(66, y, good, { o }); s.text(90, y, went, { anchor: 'start', size: 19, weight: 600, tone: 'blue', o }); s.text(352, y, felt, { anchor: 'end', size: 19, weight: 600, tone: 'coral', o }); s.text(536, y, then, { anchor: 'end', size: 19, o });
        });
        s.text(90, 266, 'what goes in', { anchor: 'start', size: 17, tone: 'soft', o: last }); s.text(352, 266, 'slope in round one', { anchor: 'end', size: 17, tone: 'soft', o: last });
        s.text(80, 66, `loss ${lossOf(m).toFixed(2)}`, { anchor: 'start', size: 26, weight: 600, tone: k >= 30 ? 'green' : 'coral', o: seen });
      }
    }
  },
};

/** A penguin in a space of 120 by 160. Its flipper is blue, because its length is what goes in. */
function penguin(s) {
  s.raw(`<g stroke="#14204a" stroke-width="1.5" stroke-linejoin="round"><path d="M92 66C108 82 114 104 112 124C100 118 92 106 88 92Z" fill="#14204a"/><ellipse cx="60" cy="96" rx="37" ry="54" fill="#14204a"/><circle cx="60" cy="35" r="25" fill="#14204a"/><ellipse cx="60" cy="104" rx="25" ry="43" fill="#fff"/><path d="M80 28L101 37L80 44Z" fill="${FILL.amber[0]}"/><circle cx="69" cy="30" r="6" fill="#fff"/><circle cx="70.5" cy="30.5" r="2.6" fill="#14204a"/><path d="M36 150h20l-4 8h-20zM66 150h20l4 8h-20z" fill="${FILL.amber[0]}"/><path d="M28 62C12 78 5 102 7 126C20 120 29 106 33 90Z" fill="${FILL.blue[0]}" stroke="${FILL.blue[1]}" stroke-width="2.5"/></g>`);
}

/** An elephant in a space of 116 by 76. */
function elephant(s) {
  s.raw('<g fill="#aab6d8" stroke="#14204a" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"><path d="M12 40C8 48 8 54 10 60" fill="none"/><path d="M12 42C12 18 28 8 50 8C62 8 70 10 76 14C94 6 108 18 107 34C106 46 108 58 114 64C108 72 98 66 96 52L94 44C90 48 84 50 80 50L79 74H64L62 56H40L38 74H23L21 56C15 54 12 48 12 42Z"/><path d="M76 16C64 14 60 26 64 38C68 46 78 46 82 38C86 28 84 18 76 16Z" fill="#c9d2ea"/><path d="M95 46C99 52 104 54 107 52" fill="none" stroke="#fff" stroke-width="3.5"/><circle cx="96" cy="26" r="2.2" fill="#14204a"/></g>');
}
