import { lerp } from '../kit/sheet.mjs';

// The real second trip for 3,869,010: the LSTM guesses, the transformer checks. See the block "guess" of the post.
const ROW1 = ['3', '8', '6', '9', '0', '1', '0', 'en'], ROW2 = ['three', 'million', 'eight', 'hundred'], LAST = 'sixty';
const GUESS = ['nine', 'thousand', 'one', 'hundred'], RIGHT = ['nine', 'thousand', 'ten', 'hundred', 'ten'];
const SIZE = 17, H = 34, LEFT = 82, GAP = 8;
// five places side by side: the last word of the tape stands in the first, the guesses in the other four
const WIDTH = [65, 96, 96, 86, 86], AT = WIDTH.map((_, i) => LEFT + WIDTH.slice(0, i).reduce((sum, w) => sum + w + GAP, 0)), ALL = 461;
const long = word => word.length * SIZE * 0.6 + 14, seat = (i, word) => AT[i] + (WIDTH[i] - long(word)) / 2, middle = i => AT[i] + WIDTH[i] / 2;
const TAPE = [14, 53, 124], BOX = { y: 188, h: 56 }, ANSWER = 274, PAIR = [188, 258], DONE = 92; // DONE: where the last row of the tape moves up to, once the guesses have left it
const flow = [LEFT + 70, LEFT + 129.8, LEFT + 230.4]; // the three new words, close together on the tape

export default {
  title: 'Guess ahead, check in one trip',
  alt: 'The small model guesses nine, thousand, one, hundred after three million eight hundred sixty. The big model reads all of it in one trip and answers nine, thousand, ten, hundred, ten. The first two agree and the third does not, so nine, thousand and ten go onto the tape, and the rest is thrown away. For 300 numbers the big model needs 980 trips and not 3,906.',
  code: `guess = small_writes(ids, 4)
right = big_checks(ids + guess)
ok = 0
while ok < 4 and guess[ok] == right[ok]:
    ok = ok + 1
ids = ids + right[:ok + 1]`,
  steps: [
    { name: 'Four guesses', lines: [[], [1], [1]], say: 'A big model is slow, and each trip through it adds only one word to the tape. | So a small model guesses the next four: | nine, thousand, one, hundred.' },
    { name: 'One trip to check', lines: [2], say: 'The big model reads the tape and the guesses, all in one trip. | After “sixty” and after each guess, it says what should come next. | That makes five answers, one more than the guesses.' },
    { name: 'Compare', lines: [[3], [4, 5], [4, 5], [4]], say: 'Now compare. {ok~Okay} counts the right ones, and starts at 0. | Nine is nine, so {ok~okay} is 1. | Thousand is thousand, so {ok~okay} is 2. | One is not ten. The loop stops.' },
    { name: 'Keep three', lines: [6], say: 'Keep the two that were right, and “ten” from the big model. | These three go onto the tape. | The rest is thrown away.' },
    { name: 'Count the trips', lines: [], say: 'Three words for one trip. | To write 300 numbers, the big model alone makes 3,906 trips. | With the guesses it makes 980. | And every word is the same.' },
  ],
  poster: [2, 3],
  stage(s, T) {
    const word = (x, y, text, options = {}) => s.token(x, y, text, { size: SIZE, h: H, w: long(text), ...options });
    // ---- the tape: the question, and the words that are already written
    const slide = T.on(2, 0, 0.9, 0.3), last = lerp(DONE, TAPE[2], T.on(0, 1, 0.5) * (1 - slide));
    s.text(18, TAPE[0] + H / 2, 'ids', { mono: true, anchor: 'start', size: 18 });
    s.tape(LEFT, TAPE[0], ROW1, { size: SIZE, h: H, gap: 5 });
    let x = LEFT;
    for (const text of ROW2) { word(x, TAPE[1], text); x += long(text) + 5; }
    word(AT[0], last, LAST);

    // ---- 1. the big model alone: one trip, one word. Then the small one guesses four
    const alone = T.off(0, 1, 0.4), small = T.on(0, 1, 0.4) * T.off(1, 0, 0.4);
    const big = (o, lit = 0) => s.box(LEFT, BOX.y, ALL, BOX.h, { fill: 'deep', label: 'big_checks', sub: 'the big model', mono: true, size: 18, o, lit });
    const feed = (p, o) => s.arrow([[34, TAPE[0] + H + 2], [34, BOX.y + BOX.h / 2], [LEFT - 6, BOX.y + BOX.h / 2]], { p, o });
    if (alone > 0) {
      big(T.on(0, 0, 0.4) * alone);
      feed(T.on(0, 0, 0.6, 0.9), alone);
      s.arrow([[LEFT + 225, BOX.y + BOX.h + 6], [LEFT + 225, ANSWER + 4]], { p: T.on(0, 0, 0.3, 2.4), o: alone });
      s.box(LEFT + 170, ANSWER + 10, 110, 38, { label: 'one word', size: 18, dash: true, o: T.on(0, 0, 0.4, 2.7) * alone });
    }
    // ---- 2. everything goes into the big model, and five answers come out at the same time
    const check = T.on(1, 0, 0.4) * T.off(2, 0, 0.4), into = T.on(1, 0, 0.4, 1.8), out = T.on(1, 1, 0.4, 0.5);
    if (check > 0) {
      big(check, 0);
      feed(T.on(1, 0, 0.6, 0.8), check);
      WIDTH.forEach((_, i) => {
        s.arrow([[middle(i), TAPE[2] + H + 4], [middle(i), BOX.y - 5]], { p: into, o: check });
        s.arrow([[middle(i), BOX.y + BOX.h + 5], [middle(i), ANSWER - 5]], { p: out, o: check });
      });
    }
    s.text(18, lerp(ANSWER, PAIR[1], T.on(2, 0, 0.7)) + H / 2, 'right', { mono: true, anchor: 'start', size: 18, o: T.on(1, 1, 0.4, 0.8) * T.off(4, 0, 0.3) });
    // the guesses: first at the end of the tape, then next to the answers, one place to the left
    const wrong = T.on(2, 3, 0.4), move = T.on(3, 1, 0.9), drop = T.on(3, 2, 0.4), clean = T.off(4, 0, 0.3);
    s.text(AT[1], TAPE[2] - 18, 'guess', { mono: true, anchor: 'start', size: 18, o: T.on(0, 2, 0.3) * T.off(2, 0, 0.25) });
    s.text(18, PAIR[0] + H / 2, 'guess', { mono: true, anchor: 'start', size: 18, o: T.on(2, 0, 0.4, 1) * clean });
    GUESS.forEach((text, i) => {
      const born = T.on(0, 2, 0.45, i * 0.62), from = [AT[1] + 188 - long(text) / 2, BOX.y + 12];
      const tape = [lerp(from[0], seat(i + 1, text), born), lerp(from[1], TAPE[2], born)];
      const at = [lerp(tape[0], seat(i, text), slide), lerp(tape[1], PAIR[0], slide)];
      word(at[0], at[1], text, { fill: i === 2 && wrong > 0.5 ? 'coral' : 'blue', o: Math.min(1, born * 3) * (i > 1 ? lerp(1, 0.55, drop) : T.off(3, 1, 0.5)) * clean });
      if (i > 1) s.strike({ x: at[0], y: at[1], w: long(text), h: H }, { p: drop, o: clean });
    });
    // drawn after the guesses, so that they come out from behind it
    if (small > 0) {
      s.box(AT[1] + 98, BOX.y + 6, 180, BOX.h, { fill: 'blue', label: 'small_writes', sub: 'the small model', mono: true, size: 18, o: small, lit: T.on(0, 2, 0.3) * T.off(0, 2, 0.4, 2.2) });
      s.arrow([[34, TAPE[0] + H + 2], [34, BOX.y + 34], [AT[1] + 92, BOX.y + 34]], { p: T.on(0, 1, 0.7, 0.4), o: small });
    }
    // the answers; the first three go onto the tape
    const kept = T.on(3, 0, 0.5);
    RIGHT.forEach((text, i) => {
      const y = lerp(ANSWER, PAIR[1], T.on(2, 0, 0.7)), stays = i < 3, go = stays ? move : 0;
      const at = [lerp(seat(i, text), stays ? flow[i] : 0, go), lerp(y, DONE, go)];
      word(at[0], at[1], text, { fill: stays && T.on(3, 0, 0.4, i < 2 ? 0.3 : 2) > 0.5 ? 'green' : 'white', o: T.on(1, 1, 0.4, 0.8) * (stays ? 1 : lerp(1, 0.55, drop) * clean), lit: i === 4 ? T.show([1, 2], [2, 0]) : 0 });
      if (!stays) s.strike({ x: at[0], y: at[1], w: long(text), h: H }, { p: drop, o: clean });
    });
    // ---- 3. compare pair by pair
    const seen = [T.on(2, 1), T.on(2, 2), T.on(2, 3)], step = T.on(2, 2, 0.4) + T.on(2, 3, 0.4), over = T.off(3, 0, 0.3);
    const place = Math.min(1, Math.floor(step)), part = step - place, frame = [lerp(AT[place], AT[place + 1], part), lerp(WIDTH[place], WIDTH[place + 1], part)];
    s.box(frame[0] - 4, PAIR[0] - 7, frame[1] + 8, PAIR[1] - PAIR[0] + H + 14, { fill: 'none', lit: 1, radius: 6, o: T.on(2, 1, 0.3) * over });
    seen.forEach((o, i) => s.mark(middle(i), (PAIR[0] + H + PAIR[1]) / 2, i < 2, { o: T.on(2, i + 1, 0.3, 0.7) * T.off(3, 1, 0.3) }));
    // the counter
    const count = T.on(2, 2, 0.1, 1.6) > 0.5 ? 2 : T.on(2, 1, 0.1, 1.4) > 0.5 ? 1 : 0, bump = Math.max(T.show([2, 1], [2, 2]) * T.on(2, 1, 0.2, 1.4), T.show([2, 2], [2, 3]) * T.on(2, 2, 0.2, 1.6));
    const counter = T.on(2, 0, 0.4, 1.2) * T.off(4, 0, 0.3);
    s.text(18, 352, 'ok', { mono: true, anchor: 'start', size: 18, o: counter });
    s.box(LEFT, 328, 60, 48, { label: String(count), size: 26, weight: 600, o: counter, lit: bump });
    s.text(LEFT + 78, 352, 'how many guesses were right', { anchor: 'start', size: 18, tone: 'soft', o: counter * T.off(2, 3, 0.3) });
    s.text(LEFT + 78, 352, 'stop: the loop ends here', { anchor: 'start', size: 18, tone: 'coral', o: T.on(2, 3, 0.3, 1) * over });
    s.text(LEFT + 78, 352, '2 right, and 1 more', { anchor: 'start', size: 18, tone: 'soft', o: T.on(3, 0, 0.3, 0.4) * T.off(4, 0, 0.3) });
    // ---- 4. what it saves
    if (T.step < 4) return;
    s.text(280, 246, '1 trip, 3 words', { size: 30, weight: 600, o: T.on(4, 0, 0.4) * T.off(4, 1, 0.3) });
    const full = 422, bars = T.on(4, 1, 0.4);
    s.text(18, 196, 'Trips of the big model, for 300 numbers', { anchor: 'start', size: 19, weight: 600, o: bars });
    s.text(18, 232, 'alone', { anchor: 'start', size: 19, o: bars });
    s.bar(18, 250, full, 30, T.on(4, 1, 1.6, 1.8), { fill: 'grey', o: bars });
    s.text(536, 265, '3,906', { anchor: 'end', size: 24, weight: 600, o: T.on(4, 1, 0.4, 3.4) });
    s.text(18, 312, 'with the guesses', { anchor: 'start', size: 19, o: T.on(4, 2, 0.4) });
    s.bar(18, 330, full, 30, 980 / 3906 * T.on(4, 2, 0.8, 0.5), { fill: 'green', o: T.on(4, 2, 0.4) });
    s.text(536, 345, '980', { anchor: 'end', size: 24, weight: 600, o: T.on(4, 2, 0.4, 1.1) });
    s.mark(31, 396, true, { o: T.on(4, 3) });
    s.text(54, 396, 'the same words, all of them', { anchor: 'start', size: 19, o: T.on(4, 3) });
  },
};
