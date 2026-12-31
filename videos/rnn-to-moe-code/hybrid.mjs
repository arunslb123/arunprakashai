import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// The memory plan of Qwen4-35B-A3B, worked out from its settings: 40 layers, three with a sheet and then one with cards. All sizes are in KiB.
const WORDS = ['we', 'took', 'the', 'bus', 'to', 'the', 'sea'];
const FIXED = 61440, GROWS = 20, ALL = 80, ROUNDS = [1000, 100000, 1000000];
const comma = value => String(Math.round(value)).replace(/\B(?=(\d{3})+$)/g, ',');
const [CARD, SHEET] = FILL.violet; // the light violet is for cards and the strong one for sheets, from the first picture to the last

export default {
  title: 'Three sheets, then one pile',
  alt: 'Four layers: three hold a sheet that stays the same size, and the fourth gets one more card for every token. Repeated ten times, that makes 40 layers. The 30 sheets take 61,440 KiB, and every token adds 20. For 1,000 tokens this is 81,440, a little more than the 80,000 with cards in all layers. For 100,000 and for a million tokens it is about a quarter.',
  code: `four = ["sheet", "sheet", "sheet", "cards"]
plan = four * 10
fixed = plan.count("sheet") * 2048
grows = plan.count("cards") * 2
for tokens in [1000, 100000, 1000000]:
    total = fixed + grows * tokens
    all_cards = 40 * 2 * tokens
    print(tokens, total, all_cards)`,
  steps: [
    { name: 'Four layers', lines: [1], rest: 0.3, say: '{Qwen4~Kwen four} is a hybrid: a real model with sheets and cards. | Three of these layers have a sheet, | and the fourth keeps a card for every token. | Its row grows, and the sheets don’t.' },
    { name: 'Ten times', lines: [2], rest: 0.3, say: 'Times 10 repeats the list: 40 names. | The real layers are all different, each with its own weights.' },
    { name: 'What stays, what grows', lines: [[3], [3], [4], [4]], rest: 0.3, say: '30 layers have a sheet. | Each takes 2,048 {KiB~kibibytes}: 61,440 before the first token. | 10 layers have cards, | and a card takes 2. So each token adds 20.' },
    { name: 'A short text', lines: [[5], [6], [7], [8]], rest: 0.3, say: 'First, 1,000 tokens. | The hybrid takes the sheets, plus 20 for each token. | With cards in all layers, a token takes 80. | So the hybrid takes a little more.' },
    { name: 'Longer texts', lines: [[5, 6, 7, 8]], rest: 0.3, say: 'With 100,000 tokens, it takes about a quarter as much, | and with a million too. The sheets hardly count now.' },
    { name: 'Why keep cards', lines: [], rest: 0.3, say: 'Why keep any cards? | A full sheet gets blurry: our 4 became 4.6. | A card stays exact.' },
  ],
  poster: [0, 3],
  stage(s, T) {
    const rect = (x, y, w, h, colour, o = 1, r = 2) => { if (o > 0.01) s.raw(`<rect x="${x.toFixed(2)}" y="${y.toFixed(2)}" width="${Math.max(0, w).toFixed(2)}" height="${h.toFixed(2)}" rx="${r}" fill="${colour}" opacity="${o.toFixed(2)}"/>`); };
    const line = (x, y, w, h, o) => { if (o > 0.01) s.raw(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" fill="none" stroke="#aab6d8" stroke-width="1.25" opacity="${o.toFixed(2)}"/>`); };

    // Four layers, large; then the tower of 40. `at` gives the place of a sheet or of card i in either picture
    const small = T.on(1, 0, 0.9), tower = T.off(3, 0, 0.4), KINDS = ['sheet', 'sheet', 'sheet', 'cards'];
    const big = (j, i) => (i === undefined ? [118, 302 - j * 76, 114, 52] : [118 + i * 60, 302 - j * 76, 54, 52]);
    const tiny = (k, j, i) => { const y = 418 - k * 38.8 - j * 8.8; return i === undefined ? [96, y, 34, 7] : [96 + i * 16, y, 14, 7]; };
    const arrive = i => (i < 4 ? T.on(0, 2, 0.35, 0.5 + i * 0.5) : T.on(0, 3, 0.35, 0.1 + (i - 4) * 0.4));
    const now = WORDS.findLastIndex((_, i) => arrive(i) > 0), large = 1 - T.on(1, 0, 0.3);

    s.text(24, 34, 'a hybrid', { anchor: 'start', o: T.on(0, 0) * T.off(0, 1) });
    s.text(24, 33, 'tokens', { anchor: 'start', o: large * T.on(0, 2, 0.3, 0.3) });
    WORDS.forEach((word, i) => s.token(118 + i * 60, 14, word, { w: 54, size: 17, fill: i === now ? 'amber' : 'white', o: large * arrive(i) }));
    KINDS.forEach((_, j) => {
      const o = large * T.on(0, 0, 0.4, 0.3 + j * 0.25);
      line(14, 294 - j * 76, 532, 68, o);
      s.text(26, 328 - j * 76, `layer ${j + 1}`, { anchor: 'start', o });
    });
    s.text(24, 402, 'four', { mono: true, anchor: 'start', size: 19, o: large * T.on(0, 0, 0.4, 1.2) });
    s.text(84, 402, 'one group of layers in Qwen4-35B-A3B', { anchor: 'start', tone: 'soft', o: large * T.on(0, 0, 0.4, 1.2) });
    const same = large * T.on(0, 3, 0.4, 1.3);
    s.line([[244, 150 + 4], [254, 150 + 4], [254, 354], [244, 354]], { o: same });
    s.text(268, 254, 'always the same size', { anchor: 'start', o: same });

    const drop = j => (j < 3 ? T.on(0, 1, 0.5, 0.1 + j * 0.25) : T.on(0, 2, 0.4, 0.2)), first = j => (j < 3 ? [118, 8, 114, 52] : [250, 8, 54, 52]), shown = j => T.on(0, 0, 0.4, j < 3 ? 2.9 : 3.5);
    const start = (j, i) => (i ? big(j, i) : first(j).map((from, n) => lerp(from, big(j, j < 3 ? undefined : 0)[n], drop(j))));

    // what the sheets and the cards of the tower do while they are counted
    const count = [T.on(2, 0), T.on(2, 2)], dimSheet = lerp(1, 0.25, count[1]), dimCard = lerp(1, 0.25, count[0] * (1 - count[1]));
    for (let k = 0; k < 10; k++) for (let j = 0; j < 4; j++) {
      const up = k ? T.on(1, 0, 0.35, 1 + k * 0.17) : 1, from = Math.max(0, k - 1);
      if (up <= 0) continue;
      const box = i => tiny(k, j, i).map((to, n) => lerp(k ? tiny(from, j, i)[n] : start(j, i)[n], to, k ? up : small));
      if (j < 3) { const [x, y, w, h] = box(); rect(x, y, w, h, SHEET, (k ? up : shown(j)) * tower * dimSheet, lerp(4, 1.5, small)); }
      else WORDS.forEach((_, i) => { const [x, y, w, h] = box(i); rect(x, y, w, h, CARD, (k ? up : i ? arrive(i) : shown(3)) * tower * dimCard * (i < 6 ? lerp(1, 0.35, count[1]) : 1), lerp(4, 1.5, small)); });
    }
    [0, 1, 2].forEach(j => { const [x, y, w, h] = start(j); if (!j || drop(j) > 0) s.text(x + w / 2, y + h / 2, 'sheet', { mono: true, size: 19, weight: 600, tone: 'white', o: large * shown(j) }); });
    WORDS.forEach((_, i) => { const [x, y, w, h] = start(3, i); s.text(x + w / 2, y + h / 2, 'card', { mono: true, size: 17, o: large * (i ? arrive(i) : shown(3)) }); });

    // the plan: ten times the same four names, but 40 layers with their own weights
    const built = T.on(1, 0, 0.5, 0.9) * tower, made = Math.min(10, 1 + Math.floor(clamp((T.t - T.time(1, 0) - 1) / 0.17, 0, 9)));
    s.text(96, 22, 'plan', { mono: true, anchor: 'start', size: 19, o: built });
    s.text(84, 421, 'layer 1', { anchor: 'end', size: 17, tone: 'soft', o: built });
    s.text(84, 46, 'layer 40', { anchor: 'end', size: 17, tone: 'soft', o: T.on(1, 0, 0.4, 2.8) * tower });
    const counted = built * T.off(1, 1, 0.3);
    s.text(300, 206, `four * ${made}`, { mono: true, anchor: 'start', size: 22, o: counted });
    s.text(300, 244, `${made * 4} layers`, { anchor: 'start', size: 26, weight: 600, o: counted });

    const own = T.show([1, 1], [2, 0]);
    for (let k = 0; k < 10; k++) for (let j = 0; j < 4; j++) for (let c = 0; c < 7; c++) {
      const shade = 12 + ((k * 37 + j * 53 + c * 71 + k * c * 29 + j * c * 17) % 10) * 9;
      rect(224 + c * 11, tiny(k, j)[1], 10, 7, `color-mix(in srgb, #6483ec ${shade}%, #f4f6fd)`, own * T.on(1, 1, 0.3, 0.4 + (k * 4 + j) * 0.035), 0);
    }
    s.text(326, 300, '40 different layers,\neach with its\nown weights', { anchor: 'start', size: 20, o: own * T.on(1, 1, 0.4, 0.4) });
    s.text(431, 72, 'the loop before', { tone: 'soft', o: own });
    s.box(376, 96, 110, 52, { label: 'layer', mono: true, fill: 'blue', o: own });
    s.arrow([[492, 122], [522, 122], [522, 178], [340, 178], [340, 122], [370, 122]], { o: own });
    s.text(431, 200, 'one layer, 4 times', { tone: 'soft', o: own });

    // the 30 sheets come out of the tower and make one block, which later becomes the first part of the bar `total`; then a token leaves one card in each of the 10 layers with cards
    const sums = T.off(3, 0, 0.4), SEG = (296 * FIXED) / (FIXED + GROWS * 1000), X = 258, PITCH = 28, into = T.on(3, 1, 0.8), block = T.off(3, 1, 0.3);
    s.text(X, 44, '30 layers', { anchor: 'start', size: 20, o: T.on(2, 0, 0.4, 0.3) * sums });
    s.text(X + 88, 44, '× 2,048 KiB', { anchor: 'start', size: 20, o: T.on(2, 1) * sums });
    const sheets = () => { for (let k = 0; k < 10; k++) for (let j = 0; j < 3; j++) {
      const p = T.on(2, 0, 0.6, 0.2 + k * 0.07), [x, y, w, h] = tiny(k, j), to = [X + k * PITCH, 114 - j * 24, 25, 21];
      const slice = (SEG / 10), bar = [130 + k * slice, 142 + (2 - j) * 14, slice + 0.5, 14.5];
      if (p > 0 && into < 1) rect(...[x, y, w, h].map((from, n) => lerp(lerp(from, to[n], p), bar[n], into)), SHEET, 1, 2 * (1 - into));
    } };
    if (into === 0) sheets();
    s.text(X, 164, 'fixed', { mono: true, anchor: 'start', size: 20, o: T.on(2, 1, 0.4, 2.4) * block });
    s.text(X + 74, 164, '= 61,440 KiB', { anchor: 'start', size: 22, weight: 600, o: T.on(2, 1, 0.4, 2.4) * block });
    s.text(X, 196, '1 KiB holds about 1,000 letters', { anchor: 'start', tone: 'soft', o: T.on(2, 1, 0.4, 0.8) * sums });
    const token = T.on(2, 2) * sums;
    s.token(174, 6, 'sea', { w: 50, h: 28, size: 17, fill: 'amber', o: token });
    s.text(X, 262, '10 layers', { anchor: 'start', size: 20, o: token });
    s.text(X + 88, 262, '× 2 KiB', { anchor: 'start', size: 20, o: T.on(2, 3) * sums });
    for (let k = 0; k < 10; k++) {
      const p = T.on(2, 2, 0.5, 0.15 + k * 0.05), [x, y, w, h] = tiny(k, 3, 6), to = [X + k * PITCH, 284, 25, 21];
      if (p > 0) rect(lerp(x, to[0], p), lerp(y, to[1], p), lerp(w, to[2], p), lerp(h, to[3], p), CARD, sums);
    }
    s.text(X, 334, 'grows', { mono: true, anchor: 'start', size: 20, o: T.on(2, 3, 0.4, 1.3) * sums });
    s.text(X + 74, 334, '= 20 KiB', { anchor: 'start', size: 22, weight: 600, o: T.on(2, 3, 0.4, 1.3) * sums });
    s.text(X, 366, 'for each token', { anchor: 'start', tone: 'soft', o: T.on(2, 3, 0.4, 1.3) * sums });

    // three rounds. The sheets are there at once, and the cards grow with the tokens
    const bars = T.off(5, 0, 0.4), BX = 130, BW = 296;
    const rounds = [
      { go: [3, 0], total: [3, 1, 1.2], all: [3, 2, 0.5], say: [3, 3, 0.8], note: 'a little more', tone: 'coral' },
      { go: [4, 0, 0.5], total: [4, 0, 0.9], all: [4, 0, 0.9], say: [4, 0, 1.9], note: 'about a quarter', tone: 'green' },
      { go: [4, 1], total: [4, 1, 0.5], all: [4, 1, 0.5], say: [4, 1, 1.2], note: 'a quarter', tone: 'green' },
    ];
    const on = ([step, cue, late = 0], seconds = 0.4) => T.on(step, cue, seconds, late);
    const alone = 1 - T.on(4, 0, 0.6); // the first pair starts out large, in the middle, with its sums under it
    s.text(536, lerp(26, 104, alone), 'KiB', { anchor: 'end', tone: 'soft', o: T.on(3, 1) * bars });
    s.text(24, 26, 'each pair has its own scale', { anchor: 'start', tone: 'soft', o: T.on(4, 0, 0.4, 0.4) * bars });
    rounds.forEach((round, k) => {
      const tokens = ROUNDS[k], z = k ? 0 : alone, y = lerp(50 + k * 130, 86, z), o = on(round.go) * bars, most = Math.max(FIXED + GROWS * tokens, ALL * tokens), full = value => (value / most) * BW;
      if (o <= 0) return;
      s.box(24, y, 178, 36, { label: `${comma(tokens)} tokens`, fill: 'amber', size: 19, o });
      const H = lerp(26, 42, z), y1 = y + lerp(44, 56, z), y2 = y + lerp(76, 156, z), sum = z ** 4 * bars;
      s.text(218, y + 18, `hybrid: ${round.note}`, { anchor: 'start', size: 19, weight: 600, tone: round.tone, o: on(round.say) * bars });
      // the hybrid
      const cards = GROWS * tokens * on(round.total, k ? 1 : 1.4), here = (k ? on(round.go) : T.on(3, 1, 0.3)) * bars;
      s.text(24, y1 + H / 2, 'total', { mono: true, anchor: 'start', size: 18, o: here });
      rect(BX, y1, BW, H, '#eef1fa', here, 0);
      const inPlace = k ? 1 : T.on(3, 1, 0.3, 0.8);
      if (!k && into > 0 && into < 1) sheets();
      if (k || into === 1) rect(BX, y1, full(FIXED), H, SHEET, here, 0);
      rect(BX + full(FIXED), y1, full(cards), H, CARD, here, 0);
      if (full(FIXED) > 60) s.text(BX + full(FIXED) / 2, y1 + H / 2, 'sheets', { size: 17, weight: 600, tone: 'white', o: here * inPlace });
      if (full(cards) > 56) s.text(BX + full(FIXED) + full(cards) / 2, y1 + H / 2, 'cards', { size: 17, o: here });
      s.text(536, y1 + H / 2, comma(FIXED + cards), { anchor: 'end', size: 18, weight: 600, o: here * inPlace });
      // cards in all layers
      const grown = ALL * tokens * on(round.all, k ? 1 : 1.2), there = (k ? on(round.go) : T.on(3, 2, 0.3)) * bars;
      s.text(24, y2 + H / 2, 'all_cards', { mono: true, anchor: 'start', size: 18, o: there });
      rect(BX, y2, BW, H, '#eef1fa', there, 0);
      rect(BX, y2, full(grown), H, CARD, there, 0);
      if (full(grown) > 56) s.text(BX + full(grown) / 2, y2 + H / 2, 'cards', { size: 17, o: there });
      s.text(536, y2 + H / 2, comma(grown), { anchor: 'end', size: 18, weight: 600, o: there });
      if (!k) {
        s.text(BX + full(FIXED) / 2, y1 + H + 20, '61,440', { tone: 'soft', o: sum * inPlace });
        s.text(BX + full(FIXED) + 32, y1 + H + 20, '20 × 1,000', { tone: 'soft', o: sum * on(round.total) });
        s.text(BX + full(ALL * tokens) / 2, y2 + H + 20, '80 × 1,000', { tone: 'soft', o: sum * on(round.all) });
      }
    });

    // why cards: the made-up sheet of the video `sheet`, and a card
    const why = T.on(5, 0, 0.5, 0.4), off = T.on(5, 1, 0.5, 1.6);
    s.text(166, 122, 'sheet', { mono: true, anchor: 'end', size: 20, o: why });
    [['4', '4.6'], ['2', '2.8']].forEach(([was, is], i) => {
      rect(186 + i * 124, 88, 120, 68, SHEET, why, 4);
      s.text(246 + i * 124, 122, off > 0.5 ? is : was, { size: 28, weight: 600, tone: 'white', o: why });
      s.text(246 + i * 124, 178, `was ${was}`, { size: 19, weight: 600, tone: 'coral', o: off });
    });
    s.text(442, 122, 'a little off', { anchor: 'start', tone: 'coral', o: off });
    s.text(166, 296, 'card', { mono: true, anchor: 'end', size: 20, o: why });
    s.box(186, 262, 120, 68, { fill: 'violet', label: '4', size: 28, weight: 600, o: why });
    s.text(246, 352, 'still 4', { size: 19, weight: 600, tone: 'green', o: T.on(5, 2, 0.4, 0.4) });
    s.mark(338, 296, true, { o: T.on(5, 2, 0.4, 0.4) });
  },
};
