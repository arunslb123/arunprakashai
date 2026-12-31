import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The 267 birds that the model learns from, in the order of x_train. For each: four letters for its numbers (0 is far below the average, 9 far above), and y, 1 for male.
const BIRDS = '242301422093981283414634146331644204186074991553308487126230032105433026020242206178134310874412532015320241208178150650416506277139451262302614135430283518855139340465201411073991654202543044210474518498152650363413522037461073301533035220737814746134220362316277175981134202633003110494511622042660253205443034120517601733046541515706377175430528716488165230627606532114230728713523041760293314065045220406407276173891663207288154430251302712062760728813726161660365517368126330716503725152660417608654188431353205065026330764303432025320653304744161750729813535135231144205175017230153205177052871516503765186221352205166036351154206399134331864315067077541527711622076551774315076073791352306533035341627702843162881765412624184981383312724164440749914166077541765312633073891132104513061560242106165088331561202613145461464413076087541362313933123210776413724157441574407287073681606506286036361407701622047451557712732072770474313714139441173517743164300738716278172791251316387184981664406266017331363313642027420244404064004220252309499163781142103722159351884313523098541738819498172881939915664173891143106166051650153206523026020717917764149341152202431040670618818642156230728911432057330739912631061660463416077078421364414422036321361311533073881385616176084891773314645116210643306269187331263317643138441738815267053781'.match(/.{5}/g).map(b => ({ x: [...b.slice(0, 4)].map(Number), y: Number(b[4]) }));
// The first two shuffles of the loader after torch.manual_seed(0): two letters for the number of a bird.
const [ONE, TWO] = ['73203b35124g3x1k2m0d1d6n1z0m431i6b0a0w292y085n600f5h4m7c4s6k251y1c4f1r0l3s64566t4u0e6z765p165c5t5r5e1q4y4t4q0c4r2b306s756x3u79333i2g6h096i4a5o1304422r4o1h59326j3z2c235k6o0x1u1f1t0o651v2d2q2z244p193q492s6237341x3y0n6y47223k71480h584w0g153p516m5q3v0p2a5g5f7b55112v465z6q001b4i2o26216d393o6138285j3d454k4e5b6w1n681l3e632t1a3a5u6l7a4v1s3r2i4c2u530b722k5m524z2p5x3j4b0t066f6v3t0s7d406r3n6a3f2h44104l540r2778033w0i144h5d3g1p676g0v31702e1g6u5w171e0k4d18744x3m665i0q411m7e072n6p1w3c015s1o0y050j5l4n575a690u4j5y3l2x2l026e0z3h362w1j6c2f2j50775v',
  '6w371d1k6e4h26446m1l2x574r5o4m4a234d430w6p611z5b3m6q1u0o1x2n69544z6f1b270l20192y060f243c144i6a483h7e626y5n3d3b1o4c2j0x1t5x151g5s72113e505j303y2q6h6l495k1q2v781j6g0u2d13750h1s6t28346d3g4e3s00170e3v2l6s3f5z0q4f5c4o1n462o0r2b0t6k586c641f525i2r4u1e5u1m6v4y5f3t5q7671533q0c601r337a5e5p55594n2u3o012f7d5t6j1c3u51106u6740684b1i653p2p040y0z5d5h2e0p2s6r3r0g2z1p5l0i5r3a0j0s5y4j1y16124w457b3n3l0n2h6b6o4v7c770874390m072c3x4p0v1v1h5g3642256z472232090d4s02564q1w665v2g3i6n03796x2i2k4x4g38313j0b1a633z734k2a05412t0k702w3w2m6i5w5a4l3k295m1835214t0a'].map(text => text.match(/../g).map(n => parseInt(n, 36)));
// What the first birds on the list hold, and bird 3, which the post prints.
const HOLDS = { 3: ['−1.02', '1.47', '−0.75', '−0.35'], 255: ['1.24', '1.16', '−0.54', '−0.47'], 72: ['0.71', '−1.10', '1.05', '0.67'], 119: ['0.31', '−1.10', '1.33', '0.97'] };
const SIZES = [32, 32, 32, 32, 32, 32, 32, 32, 11], INK = '#14204a', r1 = value => value.toFixed(1);
const BLUE = Array.from({ length: 10 }, (_, i) => `color-mix(in srgb, #3f63ea ${Math.round((i / 9) ** 1.2 * 100)}%, #eef2ff)`), GREEN = ['#dcf4ec', '#3fa58c'];

/** Birds as rows of coloured cells: four blue ones for x, one green one for y. `rows` holds [bird, x, y, width, height]. */
function rows(s, list, o = 1) {
  if (o < 0.01 || !list.length) return;
  const paths = {};
  for (const [bird, x, y, w, h] of list) {
    const u = w / 5.3, put = (colour, at) => { (paths[colour] ??= []).push(`M${r1(at)} ${y.toFixed(2)}h${r1(u)}v${h.toFixed(2)}h${r1(-u)}z`); };
    BIRDS[bird].x.forEach((value, i) => put(BLUE[value], x + i * u));
    put(GREEN[BIRDS[bird].y], x + 4.3 * u);
  }
  s.raw(`<g opacity="${o.toFixed(2)}">${Object.entries(paths).map(([colour, d]) => `<path d="${d.join('')}" fill="${colour}"/>`).join('')}</g>`);
}
/** One bird, big enough to read its numbers. */
function card(s, bird, x, y, w, h, o = 1, lit = 0) {
  if (o < 0.01) return;
  const u = w / 5.3, size = clamp(h / 34, 16 / 17) * 17, said = h > 23;
  s.group({ o }, () => {
    BIRDS[bird].x.forEach((value, i) => { s.raw(`<rect x="${r1(x + i * u)}" y="${r1(y)}" width="${r1(u)}" height="${r1(h)}" fill="${BLUE[Math.round(value * 0.55)]}" stroke="#6483ec"/>`); if (said) s.text(x + (i + 0.5) * u, y + h / 2, HOLDS[bird][i], { size }); });
    s.raw(`<rect x="${r1(x + 4.3 * u)}" y="${r1(y)}" width="${r1(u)}" height="${r1(h)}" fill="${GREEN[BIRDS[bird].y] === GREEN[1] ? FILL.green[0] : GREEN[0]}" stroke="#3fa58c"/>`);
    if (said) s.text(x + 4.8 * u, y + h / 2, BIRDS[bird].y, { size, weight: 600 });
    if (lit > 0.01) s.raw(`<rect x="${r1(x)}" y="${r1(y)}" width="${r1(w)}" height="${r1(h)}" fill="none" stroke="${INK}" stroke-width="2.5" opacity="${lit.toFixed(2)}"/>`);
  });
}

export default {
  title: 'The Dataset holds the cards, the loader deals them',
  alt: 'A deck of 267 birds is drawn as 267 thin rows. Each holds four numbers and one answer. The loader asks how many there are, writes down the numbers 0 to 266 and mixes them: 255, 72, 119 and so on. It fetches these birds one by one until it has 32, so x is a table of 32 by 4 and y holds 32 answers. The loop gets nine such hands, the last with only 11 birds. Then every bird was used once, which is one epoch, and the numbers are mixed again.',
  code: `class Penguins(Dataset):
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return self.x[i], self.y[i]

loader = DataLoader(
    Penguins(x_train, y_train),
    batch_size=32, shuffle=True)
for x, y in loader:
    print(x.shape, y.shape)`,
  steps: [
    { name: 'The deck', rest: 0.2, lines: [[], [1], [2, 3], [4, 5]], say: 'How do 267 birds get into a model, 32 at a time? | First comes a deck, with one card for each bird. | It answers two questions. How many cards? | What is on card 3? Four numbers, and the answer.' },
    { name: 'The dealer', rest: 0.2, lines: [[7, 8], [9]], say: 'The loader is the dealer. It gets the deck, | and two orders: 32 a hand, and shuffle.' },
    { name: 'Shuffle', rest: 0.2, lines: [[10], [2, 3], [10]], say: 'The loop starts. | The dealer asks how many cards there are, and lists their numbers. | Then it mixes the numbers. The deck stays as it is.' },
    { name: 'The first hand', rest: 0.2, lines: [[4, 5], [4, 5], [4, 5], [10, 11]], say: 'First on the list is 255, so that card comes first. | Then 72, then 119, | and so on, until there are 32. | Now x holds 32 birds with 4 numbers each, and y holds their answers.' },
    { name: 'The other hands', rest: 0.2, lines: [[10, 11], [10, 11], []], say: 'Each time round, the loop gets the next hand. | The last hand has only 11 birds. | Every bird came once. That is one epoch.' },
    { name: 'A new mix', rest: 0, lines: [[10], []], say: 'The next epoch gets a new mix. | The Dataset knows the birds, and the loader decides who comes when.' },
  ],
  poster: [3, 3],
  stage(s, T) {
    const t = T.t, at = (step, cue, late = 0) => T.time(step, cue) + late, go = (from, seconds) => { const p = clamp((t - from) / seconds); return p < 0.5 ? 2 * p * p : 1 - 2 * (1 - p) ** 2; };
    const DX = 60, DW = 96, DY = 46, RH = 1.38, rowY = bird => DY + bird * RH;            // the deck
    const HX = 212, HW = 138, HY = 152, HH = 8;                                          // the hand
    const again = T.on(5, 0, 0.6, 0.3), second = again > 0.5;                            // the next epoch

    // when each card is asked for, and how long it flies
    const each = (at(4, 1, 0.45) - at(4, 0, 0.2)) / 7, asked = k => {
      if (second) return k < 32 ? at(5, 1, 0.3) + k * 0.12 : Infinity;
      if (k < 3) return [at(3, 0, 1.9), at(3, 1, 0.1), at(3, 1, 1.5)][k];
      if (k < 32) return at(3, 2, 0.2) + (k - 3) * 0.052;
      const hand = Math.floor(k / 32);
      return hand < 8 ? at(4, 0, 0.2) + (hand - 1) * each + (k % 32) * each * 0.016 : at(4, 1, 0.6) + (k % 32) * 0.08;
    };
    const flight = k => (second ? 0.5 : k < 3 ? [1.9, 1.35, 1.35][k] : k < 32 ? 0.32 : k < 256 ? each * 0.42 : 0.4), landed = k => t >= asked(k) + flight(k);
    let count = 0; while (count < 267 && t >= asked(count)) count++;
    const hand = Math.min(8, Math.floor(Math.max(0, count - 1) / 32)), from = hand * 32, order = second ? TWO : ONE;

    // ---- first 267 birds and a model that can take 32 at a time
    const flock = T.off(0, 1, 0.5, 1), start = T.on(0, 0, 0.3) * T.off(0, 1, 0.3);
    if (flock > 0.01) {
      const dark = [], light = [];
      for (let i = 0; i < 267; i++) {
        const out = i < 32 ? T.on(0, 0, 0.9, 1.9) * T.off(0, 1, 0.3) : 0, home = go(at(0, 1, 0.1 + (i % 19) * 0.012 + Math.floor(i / 19) * 0.02), 0.7), x = lerp(lerp(26 + (i % 19) * 15.5, 350 + (i % 4) * 14, out), DX + DW / 2, home), y = lerp(lerp(60 + Math.floor(i / 19) * 22, 138 + Math.floor(i / 4) * 19, out), rowY(i), home), wide = lerp(5.5, 24, home), tall = lerp(8, 0.7, home);
        dark.push(`<ellipse cx="${r1(x)}" cy="${r1(y)}" rx="${r1(wide)}" ry="${r1(tall)}"/>`); if (home < 0.5) light.push(`<ellipse cx="${r1(x)}" cy="${r1(y + 1.6)}" rx="3" ry="5.2"/>`);
      }
      s.raw(`<g opacity="${(flock * T.on(0, 0, 0.3)).toFixed(2)}"><g fill="${INK}">${dark.join('')}</g><g fill="#fff">${light.join('')}</g></g>`);
      s.text(166, 390, '267 birds', { size: 22, weight: 600, o: start });
      s.text(371, 316, '32', { size: 22, weight: 600, o: start * T.on(0, 0, 0.4, 2.2) }); s.arrow([[406, 206], [434, 206]], { width: 3, o: start * T.on(0, 0, 0.4, 2.4) });
      s.box(442, 158, 104, 96, { fill: 'violet', label: 'model', mono: true, size: 21, weight: 600, radius: 8, o: start });
    }

    // ---- the deck
    const deck = T.on(0, 1, 0.9, 0.7), taken = new Set(order.slice(0, count)), spread = clamp(deck);
    s.text(DX + DW / 2, 15, 'Penguins', { mono: true, size: 18, weight: 600, o: T.on(0, 1) });
    s.text(DX + DW * 0.377, 33, 'x', { mono: true, size: 16, o: T.on(0, 3) }); s.text(DX + DW * 0.905, 33, 'y', { mono: true, size: 16, o: T.on(0, 3) });
    const seen = BIRDS.map((_, i) => i).filter(i => i < spread * 267);
    rows(s, seen.filter(i => !taken.has(i)).map(i => [i, DX, rowY(i), DW, RH + 0.1]));
    rows(s, seen.filter(i => taken.has(i)).map(i => [i, DX, rowY(i), DW, RH + 0.1]), 0.13);
    const busy = Math.max(T.on(5, 1) * T.off(5, 1, 0.3, 2.2), T.show([0, 2], [0, 3]), T.show([2, 1], [2, 2]) * T.off(2, 1, 0.3, 2.2));
    s.raw(`<rect x="${DX - 3}" y="${DY - 3}" width="${DW + 6}" height="${(267 * RH + 6) * Math.max(0.02, spread)}" rx="3" fill="none" stroke="${busy > 0.5 ? INK : '#aab6d8'}" stroke-width="${1.25 + 1.75 * busy}" opacity="${T.on(0, 1).toFixed(2)}"/>`);
    const ends = T.on(0, 2, 0.4, 0.2) * (count > 0 && count < 4 ? 0.4 : 1);
    s.text(DX - 9, DY + 5, '0', { size: 16, tone: 'soft', anchor: 'end', o: ends }); s.text(DX - 9, DY + 266 * RH - 4, '266', { size: 16, tone: 'soft', anchor: 'end', o: ends * (count === 1 ? 0 : 1) });

    // ---- its two questions
    const ask = T.off(1, 0, 0.3), X = 196;
    if (ask > 0.01) s.group({ o: ask }, () => {
      const first = T.on(0, 2, 0.4, 1.3), next = T.on(0, 3, 0.4), up = T.on(0, 3, 0.8, 0.8);
      s.text(X, 66, 'How many cards?', { size: 22, weight: 600, anchor: 'start', o: first });
      s.text(X, 96, '__len__', { mono: true, size: 17, tone: 'soft', anchor: 'start', o: first });
      s.box(X + 226, 58, 84, 48, { fill: 'white', label: '267', size: 26, weight: 600, o: T.on(0, 2, 0.4, 2.4) });
      s.line([[X, 134], [X + 340, 134]], { tone: 'rule', o: next });
      s.text(X, 164, 'What is on card 3?', { size: 22, weight: 600, anchor: 'start', o: next });
      s.text(X, 194, '__getitem__(3)', { mono: true, size: 17, tone: 'soft', anchor: 'start', o: next });
      const picked = T.on(0, 3, 0.3, 0.5);
      if (picked > 0) s.raw(`<rect x="${DX - 3}" y="${r1(rowY(3) - 2.5)}" width="${DW + 6}" height="6.5" fill="none" stroke="${FILL.amber[1]}" stroke-width="2.5"/>`);
      s.text(DX - 28, rowY(3) + 14, '3', { size: 19, weight: 700, tone: 'amber', anchor: 'end', o: picked });
      if (up > 0) card(s, 3, lerp(DX, X, up), lerp(rowY(3), 268, up), lerp(DW, 340, up), lerp(RH, 46, up), 1);
      const u = 340 / 5.3, read = T.on(0, 3, 0.4, 1.5);
      ['bill\nlength', 'bill\ndepth', 'flipper\nlength', 'body\nmass', 'male'].forEach((name, i) => s.text(X + (i === 4 ? 4.8 : i + 0.5) * u, name.includes('\n') ? 226 : 247, name, { size: 17, tone: 'soft', o: read }));
      s.text(X + 2 * u, 336, 'four numbers: x', { size: 19, weight: 600, tone: 'blue', o: T.on(0, 3, 0.4, 1.7) });
      s.text(X + 340, 336, 'answer: y', { size: 19, weight: 600, tone: 'green', anchor: 'end', o: T.on(0, 3, 0.3, 2.6) });
    });

    // ---- the dealer, with its list of numbers
    const dealer = T.on(1, 0, 0.5, 0.2), LX = 188, LW = 350 / 267;
    s.box(176, 8, 372, 112, { fill: 'white', radius: 8, o: dealer, lit: Math.max(T.show([1, 0], [1, 1]), T.show([2, 0], [3, 0]), T.on(5, 1, 0.3, 2.3)) * 0.9 });
    s.text(LX, 27, 'loader', { mono: true, size: 18, weight: 600, anchor: 'start', o: dealer });
    s.arrow([[DX + DW + 6, 64], [172, 64]], { p: T.on(1, 0, 0.5, 1.6), o: T.off(2, 0) });
    s.box(306, 14, 122, 28, { fill: 'amber', label: '32 a hand', size: 17, radius: 14, o: T.on(1, 1, 0.4, 1) }); s.box(438, 14, 100, 28, { fill: 'amber', label: 'shuffle', size: 17, radius: 14, o: T.on(1, 1, 0.4, 2) });
    // the question, and the answer that comes back
    const q = T.on(2, 1, 0.4, 0.1) * T.off(2, 1, 0.3, 2);
    s.text(362, 66, 'how many cards are there?', { size: 19, weight: 500, o: q });
    const number = T.on(2, 1, 0.7, 1.2);
    s.box(lerp(DX + 20, 326, number), lerp(200, 84, number), 72, 30, { fill: 'white', label: '267', size: 20, weight: 600, o: T.on(2, 1, 0.2, 1.1) * T.off(2, 1, 0.3, 2) });
    const list = T.on(2, 1, 0.9, 2.2), mix = second ? T.on(5, 0, 1.3, 0.5) : T.on(2, 2, 1.5, 0.3), was = second ? ONE : null, now = order;
    if (list > 0 || again > 0) {
      // 267 thin lines: the paler, the smaller the number
      const place = [], head = !second && count > 0 && count < 4 && !landed(count - 1) ? count - 1 : count; // a card on its way is still the one asked for
      now.forEach((bird, i) => { place[bird] = i; });
      const old = []; (was ?? BIRDS.map((_, i) => i)).forEach((bird, i) => { old[bird] = i; });
      const shades = {};
      for (let bird = 0; bird < 267; bird++) {
        const x = LX + lerp(old[bird], place[bird], mix) * LW, gone = mix >= 1 && place[bird] < head, shade = Math.floor(bird / 267 * 12);
        if (lerp(old[bird], place[bird], mix) > list * 267) continue;
        (shades[gone ? 'gone' : shade] ??= []).push(`M${x.toFixed(2)} 87h${(LW + 0.15).toFixed(2)}v22h${(-LW - 0.15).toFixed(2)}z`);
      }
      s.raw(Object.entries(shades).map(([shade, d]) => `<path d="${d.join('')}" fill="${shade === 'gone' ? '#eef1fa' : `color-mix(in srgb, ${INK} ${Math.round(8 + shade * 7.6)}%, #dfe6fb)`}"/>`).join(''));
      // the next numbers on it, to be read
      const rolling = mix > 0.02 && mix < 0.97, sorted = !was && mix <= 0.02;
      for (let k = 0; k < 7; k++) {
        const settled = mix >= 0.97 ? now[head + k] : was ? was[k] : k, value = rolling ? (k * 71 + Math.floor(t * 14) * 97 + 13) % 267 : sorted && k > 4 ? ['…', 266][k - 5] : settled;
        if (value === undefined) continue;
        s.text(LX + 24 + k * 50, 64, value, { size: 19, weight: k === 0 && mix >= 1 && T.on(3, 0) > 0 ? 700 : 500, tone: rolling ? 'soft' : 'ink', o: list });
      }
      if (T.t >= at(3, 0) && (!again || t >= at(5, 1)) && head < 267) s.raw(`<rect x="${LX}" y="50" width="48" height="28" rx="3" fill="none" stroke="${FILL.amber[1]}" stroke-width="2.5"/>`);
    }

    // ---- the hand
    const table = second ? T.on(5, 1, 0.4) : T.on(3, 0, 0.4, 0.4) * T.off(4, 2, 0.4, 0.2), size = SIZES[hand], full = [];
    if (table > 0.01) s.group({ o: table }, () => {
      const u = HW / 5.3, high = size * HH;
      s.text(HX + 2 * u, 137, 'x', { mono: true, size: 19, weight: 600 }); s.text(HX + 4.8 * u, 137, 'y', { mono: true, size: 19, weight: 600 });
      s.raw(`<rect x="${HX}" y="${HY}" width="${r1(4 * u)}" height="${high}" fill="#f7f9ff" stroke="#aab6d8"/><rect x="${r1(HX + 4.3 * u)}" y="${HY}" width="${r1(u)}" height="${high}" fill="#f7f9ff" stroke="#aab6d8"/>`);
      for (let k = from; k < count; k++) if (landed(k)) full.push([order[k], HX, HY + (k - from) * HH, HW, HH - 0.8]);
      rows(s, full);
      const name = second ? go(asked(31) + 0.5, 0.3) : hand === 8 ? T.on(4, 1, 0.3, 1.9) : T.on(3, 3, 0.4, 0.8) * T.off(4, 0, 0.3), asks = T.on(3, 3, 0.3, 3.5);
      [[HX, 4 * u, T.on(3, 3, 0.4) * (1 - asks)], [HX + 4.3 * u, u, asks * T.off(4, 0)]].forEach(([x, wide, lit]) => { if (lit > 0.01) s.raw(`<rect x="${r1(x - 2)}" y="${HY - 2}" width="${r1(wide + 4)}" height="${high + 4}" fill="none" stroke="${INK}" stroke-width="3" opacity="${lit.toFixed(2)}"/>`); });
      s.text(HX - 10, HY + high / 2, size, { size: 20, weight: 600, anchor: 'end', o: name }); s.text(HX + 2 * u, HY + high + 17, 4, { size: 20, weight: 600, o: T.on(3, 3, 0.4, 2.2) }); s.text(HX + 4.8 * u, HY + high + 17, 1, { size: 20, weight: 600, o: T.on(3, 3, 0.4, 3.6) });
    });
    // cards on their way
    for (let k = Math.max(0, count - 40); k < count; k++) if (!landed(k)) {
      const bird = order[k], p = (t - asked(k)) / flight(k), y = HY + (k % 32) * HH;
      if (k >= 3 || second) { const e = p * p * (3 - 2 * p); rows(s, [[bird, lerp(DX, HX, e), lerp(rowY(bird), y, e), lerp(DW, HW, e), lerp(2, HH - 0.8, e)]]); continue; }
      const out = go(asked(k) + 0.35, 0.5), into = go(asked(k) + flight(k) - 0.4, 0.4), middle = Math.min(Math.max(rowY(bird) - 16, 176), 366);
      card(s, bird, lerp(lerp(DX, 212, out), HX, into), lerp(lerp(rowY(bird), middle, out), y, into), lerp(lerp(DW, 300, out), HW, into), lerp(lerp(2, 34, out), HH - 0.8, into), 1, out * (1 - into));
      s.raw(`<rect x="${DX - 3}" y="${r1(rowY(bird) - 2.5)}" width="${DW + 6}" height="6.5" fill="none" stroke="${FILL.amber[1]}" stroke-width="2.5"/>`);
      s.text(DX - 9, clamp(rowY(bird), DY + 8, 410), bird, { size: 19, weight: 700, tone: 'amber', anchor: 'end' });
    }

    // ---- what is printed, one line for each hand
    const printed = T.on(3, 3, 0.4, 0.2), left = 372;
    s.text(left + 62, 137, 'x.shape', { mono: true, size: 17, o: printed * (1 - again) }); s.text(left + 140, 137, 'y.shape', { mono: true, size: 17, o: printed * (1 - again) });
    SIZES.forEach((many, i) => {
      const last = i * 32 + many - 1, there = i === 0 ? T.on(3, 3, 0.4, 0.9) : go(asked(last) + flight(last), 0.2), y = HY + 13 + i * 28, small = i === 8 ? T.show([4, 1], [4, 2]) : 0;
      if (!there) return;
      if (small > 0) s.raw(`<rect x="${left}" y="${y - 13}" width="176" height="26" rx="3" fill="#ffe24a" opacity="${(small * there * 0.8).toFixed(2)}"/>`);
      s.group({ o: there * (1 - again) }, () => { s.text(left + 10, y, i + 1, { size: 16, tone: 'soft' }); s.text(left + 62, y, `[${many}, 4]`, { mono: true, size: 17 }); s.text(left + 140, y, `[${many}, 1]`, { mono: true, size: 17 }); });
    });
    const epoch = T.on(4, 2, 0.4, 1.4) * (1 - again);
    s.text(270, 250, '1 epoch', { size: 30, weight: 700, tone: 'violet', o: epoch }); s.text(270, 286, '9 hands,\nevery bird once', { size: 19, tone: 'soft', o: epoch });
    s.text(462, 180, 'epoch 2', { size: 24, weight: 700, tone: 'violet', o: T.on(5, 0, 0.4, 0.6) });
  },
};
