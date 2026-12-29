import { clamp, lerp } from '../kit/sheet.mjs';

// Real numbers from the trained transformer of the main post: the first 5 of the 72 for each token, before and after body, and the best three scores of each trip.
const EMB = [[-1.87, -1.23, -1.71, -0.29, 1.25], [0.02, -0.85, 1.77, 0.04, -1.02], [-1.04, 1.63, -0.58, -0.33, 0.6], [-0.43, -2.56, 0.71, 1, 1.22]];
const BODY = [[-1.5, -1.04, -4.04, -1.41, 2.07], [0.07, -0.47, -1.89, -0.51, -0.18], [0.24, 1.62, -0.54, -1.84, 2.65], [-0.52, -1.67, -1.39, 0.52, 0.02]];
const ASKED = [['4', 9], ['2', 7], ['7', 12], ['en', 2]];
const TRIPS = [
  { after: 'en', id: 42, top: [['four', 17.7], ['forty', 7.8], ['six', 6.9]] },
  { after: 'four', id: 49, top: [['hundred', 15.7], ['thousand', 4.9], ['million', 4.6]] },
  { after: 'hundred', id: 97, top: [['twenty', 18], ['sixty', 8.1], ['seventy', 7.5]] },
  { after: 'twenty', id: 77, top: [['seven', 17.4], ['two', 7.6], ['one', 6.7]] },
  { after: 'seven', id: 1, top: [['.', 15.5], ['thousand', 5.2], ['zero', 4.7]] },
];
const PLACES = ['.', 'en', 'de', 'fr', '0', '1', '2', '3', '4', '5', '6', '7'];          // places 1 to 12 of the word list
const TAPE = [...ASKED, ...TRIPS.map(({ top, id }) => [top[0][0], id])];
const wide = word => Math.max(28, word.length * 10.2 + 12);
const LEFT = TAPE.map((_, i) => 70 + TAPE.slice(0, i).reduce((sum, [word]) => sum + wide(word) + 4, 0));

const W = 92, GAP = (516 - 4 * W) / 3, STATIONS = [['emb', 'blue', '#eaf0ff'], ['body', 'violet', '#f1edff'], ['out', 'white', '#f1f4fc'], ['best', 'green', '#e6f7f1']].map(([name, fill, pale], i) => ({ name, fill, pale, x: 22 + i * (W + GAP) }));
const FRAME = { x: 22, y: 168, w: 516, h: 256 }, ROW = i => 184 + i * 46, CELL = 62, LISTS = 158;

export default {
  title: 'The whole program in six lines',
  alt: 'The tape 4, 2, 7, en goes through four parts. emb makes a list of numbers for each token, body lets the lists look back, out gives every word a score, and best takes the highest: four. The word goes onto the tape, and the loop runs again until the full stop.',
  code: `ids = [9, 7, 12, 2]          # 4 2 7 en
while ids[-1] != DOT:
    x = emb(torch.tensor(ids))
    x = body(x)
    scores = out(x[-1])
    ids.append(best(scores))`,
  steps: [
    { name: 'The question', lines: [[1], [1], [2]], say: 'We give the model 4, 2, 7 and {en~E N}, for English. It should write that in words. | A computer can’t add up words, so each token gets a number: its place in the word list. | The loop runs until the last number is 1, the full stop.' },
    { name: 'Tokens become lists', lines: [3], say: 'The first part, {emb~embed}, turns each token into a list of 72 numbers.' },
    { name: 'The lists look back', lines: [4], say: 'The second part, body, lets each list look back at the ones before it. | The numbers change, and the last list now knows the whole question.' },
    { name: 'Score and pick', lines: [[5], [5], [6], [6]], say: 'Only that last list goes on. | The third part, out, gives each of the 112 words a score. | The last part, best, takes the highest, | and “four” goes onto the tape.' },
    { name: 'Round again', lines: [2, 3, 4, 5, 6], say: 'The last one is not a full stop, so the loop runs again. | It writes “hundred”, | then “twenty”, | then “seven”, | and then the full stop. That ends the loop.' },
    { name: 'The line that changes', lines: [[3, 5], [4]], say: 'Both {emb~embed} and out stay the same in this post. | Nearly everything new goes into this line: what body keeps of the past.' },
  ],
  poster: [3, 3],
  stage(s, T) {
    const last = T.on(5, 1), lands = [[3, 3, 0.2], [4, 1, 0.3], [4, 2, 0.3], [4, 3, 0.3], [4, 4, 0.6]].map(([step, cue, late], i) => T.on(step, cue, i ? 0.45 : 0.7, late));
    const trip = clamp(1 + [1, 2, 3, 4].findLastIndex(cue => T.on(4, cue, 0.1, 0.1) > 0.5), 0, 4);

    // the tape, and the numbers that stand for it
    s.text(22, 34, 'tape', { anchor: 'start', tone: 'soft' });
    s.text(22, 68, 'ids', { anchor: 'start', mono: true, size: 18, o: T.on(0, 1) });
    ASKED.forEach(([word, id], i) => {
      const found = T.on(0, 1, 0.3, 2.4 + i * 0.55), reading = Math.max(T.show([1, 0], [2, 0]), found * T.off(0, 1, 0.3, 3 + i * 0.55));
      s.token(LEFT[i], 18, word, { w: wide(word), h: 32, size: 17, fill: reading > 0.4 ? 'amber' : 'white', o: T.on(0, 0, 0.3, i * 0.3), lit: i === 3 ? T.show([0, 2], [1, 0]) : 0 });
      s.text(LEFT[i] + wide(word) / 2, 68, String(id), { size: 17, tone: 'soft', o: found });
    });
    TRIPS.forEach(({ top: [[word]], id }, i) => {
      const x = LEFT[i + 4], p = lands[i], newest = i === 4 || lands[i + 1] < 0.5;
      if (p >= 1) s.token(x, 18, word, { w: wide(word), h: 32, size: 17, fill: newest ? 'green' : 'white', lit: i === 0 ? T.show([4, 0], [4, 1]) : i === 4 ? T.on(4, 4, 0.4, 1.6) * T.off(5, 0) : 0 });
      s.text(x + wide(word) / 2, 68, String(id), { size: 17, tone: 'soft', o: p >= 1 ? 1 : 0 });
    });

    // the four parts, and what goes from one to the next
    const works = [T.show([1, 0], [2, 0]), T.show([2, 0], [3, 0]), T.show([3, 0], [3, 2]), T.show([3, 2], [4, 0])];
    const quick = i => Math.max(0, ...[1, 2, 3, 4].map(cue => T.on(4, cue, 0.1, i * 0.12) * T.off(4, cue, 0.1, 0.16 + i * 0.12)));
    const same = T.on(5, 0) * (1 - last), there = [T.on(1, 0), T.on(2, 0), T.on(3, 0), T.on(3, 2)];
    STATIONS.forEach(({ name, fill, x }, i) => s.box(x, 108, W, 40, { label: name, mono: true, size: 20, fill, o: (there[i] < 1 ? lerp(0.35, 1, there[i]) : 1) * (i === 1 ? 1 : lerp(1, 0.35, last)), lit: Math.max(works[i], quick(i), i === 0 || i === 2 ? same : 0, i === 1 ? last : 0) }));
    const fade = lerp(1, 0.35, last), between = i => STATIONS[i].x + W, goes = [T.on(2, 0, 0.6), T.on(3, 0, 0.6), T.on(3, 2, 0.6)];
    goes.forEach((p, i) => s.arrow([[between(i) + 4, 138], [between(i) + GAP - 4, 138]], { p, o: fade }));
    const slip = (i, w) => lerp(between(i) - w / 2, between(i) + (GAP - w) / 2, goes[i]);
    if (goes[0] > 0) EMB.forEach((row, i) => s.list(slip(0, 36), 104 + i * 7, row.slice(0, 4), { w: 9, h: 6, numbers: false, most: 2, o: goes[0] * fade }));
    s.list(slip(1, 36), 119, BODY[3].slice(0, 4), { w: 9, h: 8, numbers: false, most: 2, o: goes[1] * fade });
    if (goes[2] > 0) [32, 14, 11].forEach((w, i) => s.bar(slip(2, 32), 107 + i * 9, w, 6, 1, { fill: i ? 'grey' : 'green', o: goes[2] * fade }));
    s.arrow([[68, 82], [68, 103]], { p: T.on(1, 0), o: fade });
    s.arrow([[490, 103], [490, 82]], { p: T.on(3, 3), o: fade });

    // a look inside the part that is at work
    const open = T.on(1, 0), at = last > 0 ? lerp(3, 1, last) : T.on(2, 0) + T.on(3, 0) + T.on(3, 2), near = Math.round(at), { pale } = STATIONS[near], sx = 22 + at * (W + GAP);
    if (open > 0.01) s.raw(`<g opacity="${open}"><path d="M${sx} 150H${sx + W}L${FRAME.x + FRAME.w} ${FRAME.y}H${FRAME.x}Z" fill="${pale}"/><rect x="${FRAME.x}" y="${FRAME.y}" width="${FRAME.w}" height="${FRAME.h}" rx="4" fill="#fff" stroke="${pale}" stroke-width="5"/></g>`);

    // before the loop: what we want, and the word list
    const goal = T.on(0, 0, 0.4, 3) * T.off(0, 1, 0.3);
    s.text(22, 214, 'it should write', { anchor: 'start', o: goal });
    TRIPS.forEach(({ top: [[word]] }, i) => s.token(22 + LEFT[i + 4] - LEFT[4], 238, word, { w: wide(word), h: 36, size: 17, dash: true, o: goal }));
    const lookup = T.on(0, 1) * T.off(1, 0, 0.3);
    if (lookup > 0) {
      s.text(22, 214, 'the model’s word list', { anchor: 'start', o: lookup });
      s.text(538, 214, '112 in all', { anchor: 'end', tone: 'soft', o: lookup });
      PLACES.forEach((word, i) => {
        const used = ASKED.findIndex(([, id]) => id === i + 1), hit = used >= 0 ? T.on(0, 1, 0.3, 2.2 + used * 0.55) : 0, dot = i === 0 ? T.on(0, 2) : 0;
        s.token(22 + i * 43, 238, word, { w: 39, h: 42, size: 19, fill: dot > 0.5 ? 'green' : hit > 0.5 ? 'amber' : 'white', o: lookup, lit: dot });
        s.text(41.5 + i * 43, 298, String(i + 1), { size: 18, o: lookup });
      });
      s.text(22, 344, 'DOT', { anchor: 'start', mono: true, size: 20, o: T.on(0, 2) * lookup });
      s.text(64, 344, 'is 1, and the last id is 2. So the loop starts.', { anchor: 'start', size: 20, o: T.on(0, 2) * lookup });
    }

    // the lists: made, changed by looking back, and only the last one goes on
    const alone = T.on(3, 0, 0.35), up = T.on(3, 0, 0.6, 0.3), scored = T.on(3, 1), changed = T.on(2, 1, 0.8), later = T.on(4, 1, 0.15);
    if (later < 1) ASKED.forEach(([word], i) => {
      const came = T.on(1, 0, 0.4, 0.7 + i * 0.35), o = i < 3 ? 1 - alone : 1 - later, y = i < 3 ? ROW(i) : lerp(ROW(3), 182, up);
      s.token(60, y, word, { w: 46, h: 36, size: 19, fill: T.on(2, 0) > 0.5 ? 'white' : 'amber', o: came * o });
      s.arrow([[112, y + 18], [150, y + 18]], { p: came, o: o * T.off(2, 0) });
      s.list(LISTS, y, EMB[i].map((v, k) => lerp(v, BODY[i][k], changed)), { w: CELL, h: 36, size: 17, most: 3, o: came * o, lit: i === 3 ? changed * T.off(3, 1) : 0 });
    });
    const names = T.on(1, 0, 0.4, 2) * (1 - alone);
    s.raw(`<path d="M54 186H49V358H54" fill="none" stroke="#4d5a86" stroke-width="2" opacity="${names}"/>`);
    s.text(37, 272, 'x', { mono: true, size: 20, o: names });
    s.text(476, lerp(ROW(3), 182, up) + 18, 'x[-1]', { mono: true, size: 17, anchor: 'start', o: up * (1 - later) });
    s.text(LISTS, 388, 'and 67 more numbers in each', { anchor: 'start', tone: 'soft', o: T.on(1, 0, 0.5, 3) * T.off(2, 0) });
    const looks = T.on(2, 0, 0.9, 1.2) * (1 - alone), edge = LISTS + 5 * CELL + 5;
    if (looks > 0) for (const [from, to] of [[1, 0], [2, 1], [2, 0], [3, 2], [3, 1], [3, 0]]) {
      const a = ROW(from) + 14 - (from - to) * 3, b = ROW(to) + 18 + (from - to) * 3, far = edge + 14 + (from - to) * 17, own = from === 3;
      s.raw(`<g opacity="${looks * (own ? 1 : 0.35)}" fill="none" stroke="#6a4fd8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M${edge} ${a}C${far} ${a} ${far} ${b} ${edge} ${b}"/><path d="M${edge + 9} ${b - 5}L${edge} ${b}L${edge + 9} ${b + 5}"/></g>`);
    }
    s.text(LISTS, 388, 'made from all four tokens now', { anchor: 'start', tone: 'violet', o: T.on(2, 1, 0.5, 1.2) * (1 - alone) });

    // the scores, and the highest one goes onto the tape
    const { top, after } = TRIPS[trip], shown = trip ? 1 : scored, stay = 1 - T.on(5, 1, 0.3), pick = trip ? 1 : T.on(3, 2);
    if (shown * stay > 0) {
      s.text(60, 200, 'after', { anchor: 'start', tone: 'soft', o: (trip ? 1 : 0) * stay });
      s.token(108, 183, after, { w: wide(after) + 8, h: 34, size: 18, o: (trip ? 1 : 0) * stay });
      top.forEach(([word, score], i) => {
        const y = 240 + i * 48, w = wide(word) + 8, p = trip ? 1 : T.on(3, 1, 0.6, 1.4 + i * 0.4), o = shown * stay * (i ? lerp(1, 0.4, pick) : 1);
        s.token(166 - w, y, word, { w, h: 36, size: 18, fill: i === 0 && pick > 0.5 ? 'green' : 'white', o: p * o });
        s.bar(180, y + 9, 14 * score * p, 18, 1, { fill: i === 0 && pick > 0.5 ? 'green' : 'grey', o: p * o });
        s.text(190 + 14 * score * p, y + 18, score.toFixed(1), { anchor: 'start', size: 19, o: p * o });
      });
      s.text(60, 398, 'scores', { anchor: 'start', mono: true, size: 18, o: (trip ? 1 : T.on(3, 1, 0.5, 2.8)) * stay });
      s.text(180, 398, 'and 109 lower ones', { anchor: 'start', tone: 'soft', o: (trip ? 1 : T.on(3, 1, 0.5, 2.8)) * stay });
    }
    lands.forEach((p, i) => { if (p > 0 && p < 1) { const word = TRIPS[i].top[0][0], w = wide(word); s.token(lerp(162 - w, LEFT[i + 4], p), lerp(242, 18, p), word, { w, h: 32, size: 17, fill: 'green' }); } });

    // from part 2 on: other things to keep
    s.text(280, 200, 'What should it keep of the past?', { size: 22, weight: 600, o: T.on(5, 1, 0.4, 0.8) });
    ['only the last\nfour tokens', 'one note', 'a card for\nevery token', 'one sheet that\nnever grows'].forEach((label, i) => s.box(44 + (i % 2) * 242, 232 + Math.floor(i / 2) * 90, 230, 76, { label, fill: 'violet', size: 20, o: T.on(5, 1, 0.4, 1.6 + i * 0.6) }));
  },
};
