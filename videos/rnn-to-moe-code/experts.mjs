import { lerp } from '../kit/sheet.mjs';

// Made-up numbers: the shares 40% and 37% are those of the main post, and the lists are short, so that every sum can be checked in the head.
const WORDS = ['4', '2', '7', 'en'];
const DONE = [[0.9, -0.4, 0.3, -1.1], [-0.6, 1.2, 0.8, 0.2]]; // what the 4 and the 2 left on the pile
const ROUNDS = [
  { word: 2, token: [1, -0.5, 0.2, 0.8], shares: [1, 5, 37, 4, 6, 40, 3, 4], who: 5, answer: [0.5, 1, -1.5, 2], weak: [0.2, 0.4, -0.6, 0.8], sum: [1.2, -0.1, -0.4, 1.6] },
  { word: 3, token: [-0.3, 0.9, 0.4, -1], shares: [3, 6, 12, 50, 10, 8, 5, 6], who: 3, answer: [1, -0.6, 0.8, 0.4], weak: [0.5, -0.3, 0.4, 0.2], sum: [0.2, 0.6, 0.8, -0.8] },
];

export default {
  title: 'Eight experts, and one of them works',
  alt: 'The token 7 comes to a router, which gives eight experts a share each. Number 5 has the biggest, 40%, so only number 5 runs. Its answer, at 40% strength, is added to the list of the 7. The next token goes to number 3.',
  code: `after = []
for token in x:
    shares = router(token).softmax(0)
    who = shares.argmax()
    found = experts[who](token)
    found = shares[who] * found
    after.append(token + found)`,
  steps: [
    { name: 'One becomes eight', lines: [[], [], [1]], say: 'So far, every token thinks in the same small network. | Now there are eight of them, the experts, with numbers from 0 to 7. A router chooses one. | The results go onto this empty pile.' },
    { name: 'The router chooses', lines: [[2], [3], [3], [4], [4]], say: 'The 4 and the 2 are done, so the loop takes the 7. | The router turns its list of numbers into eight shares. | Number 5 gets 40 percent, number 2 gets 37, and the others get less. | Which share is the biggest? | The one at place 5, so “who” is 5.' },
    { name: 'One expert works', lines: [[5], [5], [6], [7], [7]], say: 'Only expert 5 gets the list of the 7. | It gives back an answer, and the other experts do nothing. | We take the answer at 40 percent strength, | and add it to the list of the 7. | The sum goes onto the pile.' },
    { name: 'The next token', lines: [[2, 3, 4], [5, 6, 7]], say: 'The next token is {en~E N}. It gets other shares, and number 3 wins. | Expert 3 works, and the same lines add its answer.' },
    { name: 'Stored and used', lines: [], say: 'All eight are stored, because the next token may need any of them. | But each token uses only one. So the model can hold more of what it learned, for about the same work.' },
  ],
  poster: [2, 1],
  stage(s, T) {
    const W = 42, H = 32, SLOT = 64, BOX = 56, ROW = 206, LEFT = i => 24 + i * SLOT, MID = i => LEFT(i) + BOX / 2;
    // when each of the two rounds does what
    const times = [
      { take: [1, 0, 1.6], shares: [1, 1], pick: [1, 3], who: [1, 4], send: [2, 0], answer: [2, 1], weak: [2, 2], add: [2, 3], keep: [2, 4], end: [3, 0] },
      { take: [3, 0], shares: [3, 0, 1.6], pick: [3, 0, 3], who: [3, 0, 3.4], send: [3, 1], answer: [3, 1, 0.6], weak: [3, 1, 1.1], add: [3, 1, 1.5], keep: [3, 1, 2.4], end: [4, 0] },
    ];
    const on = ([step, cue, late = 0], seconds = 0.4, more = 0) => T.on(step, cue, seconds, late + more);
    const now = times.findLastIndex(time => on(time.take) > 0), round = ROUNDS[now], time = times[now];
    const closing = T.on(4, 0, 0.5), split = T.on(0, 1, 1), ready = T.on(0, 1, 0.5, 1.6);

    s.text(24, 33, 'x', { mono: true, anchor: 'start', size: 19, o: 1 - closing });
    const taken = i => i === ROUNDS[now]?.word;
    const tape = s.tape(50, 14, WORDS, { each: i => ({ fill: taken(i) ? 'amber' : 'white', o: T.on(1, 0) > 0.5 && i < (round?.word ?? 2) ? 0.4 * (1 - closing) : 1 - closing }) });

    // before: every token through the same small network
    const before = T.off(0, 1, 0.4);
    tape.forEach((at, i) => s.arrow([[at.cx, 60], [lerp(262, 298, i / 3), ROW - 6]], { p: T.on(0, 0, 0.5, 0.8 + i * 0.35), o: before }));
    s.text(330, ROW + 19, 'one small network', { anchor: 'start', tone: 'soft', o: before });

    // the eight experts, which come out of the one
    const picked = now >= 0 ? on(time.send) * (1 - (now ? 0 : on(times[1].take))) : 0, up = T.on(4, 0, 0.9, 0.2);
    ROUNDS[0].shares.forEach((_, i) => {
      if (split < 0.02 && i) return;
      const mine = round && i === round.who, pale = picked * (1 - closing) * (mine ? 0 : 1), wide = lerp(lerp(76, BOX, split), 44, up);
      const x = lerp(lerp(242, LEFT(i), split), 144 + i * 49, up);
      s.box(x, lerp(ROW, 96, up), wide, 38, { fill: 'blue', o: lerp(1, 0.28, pale), label: split > 0.6 ? String(i) : i ? undefined : 'think', size: 19, lit: mine ? picked * (1 - closing) : 0 });
    });
    s.text(536, 262, 'experts', { mono: true, anchor: 'end', size: 19, o: T.on(0, 1, 0.4, 0.8) * (1 - closing) });
    s.box(276, 64, 100, 38, { label: 'router', mono: true, size: 18, fill: 'white', o: ready * (1 - closing), lit: now >= 0 ? on(time.shares) * (1 - on(time.pick)) : 0 });

    if (now >= 0) {
      const gone = (now ? 1 : 1 - on(times[1].take)) * (1 - closing), start = tape[round.word];
      // the token and its list
      const drop = on(time.take, 0.6);
      s.token(lerp(start.x, 24, drop), lerp(14, 64, drop), WORDS[round.word], { fill: 'amber', w: 36, o: gone });
      s.list(66, 67, round.token, { w: W, h: H, size: 16, digits: 1, most: 2, o: on(time.take, 0.4, 0.5) * gone });
      s.text(24, 118, 'token', { mono: true, anchor: 'start', o: on(time.take, 0.4, 0.5) * gone });
      s.arrow([[238, 83], [270, 83]], { p: on(time.shares), o: gone });

      // eight shares, one above each expert
      const grow = on(time.shares, 0.8, 0.5);
      s.text(536, 138, 'shares', { mono: true, anchor: 'end', size: 19, o: grow * gone });
      round.shares.forEach((share, i) => {
        const best = i === round.who, high = share * 1.35 * grow, there = grow * gone * (best ? 1 : lerp(1, 0.35, on(time.pick)));
        if (there < 0.02) return;
        s.box(LEFT(i) + 10, 200 - high, 36, high, { fill: best && on(time.pick) > 0.5 ? 'green' : 'grey', radius: 2, o: there, lit: best ? on(time.pick) * (1 - on(time.send)) : 0 });
        const said = now ? 1 : T.on(1, 2, 0.3, best ? 0.2 : i === 2 ? 2.2 : 3.4);
        s.text(MID(i), 188 - high, `${share}%`, { size: 17, weight: best ? 600 : 400, o: there * said });
      });

      // the place of the biggest share goes into the box "who"
      const fly = on(time.who, 0.7);
      s.text(432, 83, 'who', { mono: true, anchor: 'start', size: 19, o: on(time.pick) * gone });
      s.box(478, 64, 58, 38, { fill: 'none', dash: fly < 1, o: on(time.pick) * gone });
      if (fly > 0) s.text(lerp(MID(round.who), 507, fly), lerp(ROW + 19, 83, fly), String(round.who), { size: 21, weight: 600, o: gone });

      // its list goes to that expert, and an answer comes back
      const send = on(time.send, 0.9), x = Math.min(MID(round.who) - 2 * W, 264); // clear of the word "experts"
      if (send > 0 && send < 1) s.list(lerp(66, MID(round.who) - 20, send), lerp(67, ROW + 10, send), round.token, { w: lerp(W, 10, send), h: lerp(H, 16, send), numbers: false, most: 2, o: gone });
      const came = on(time.answer, 0.5), weak = on(time.weak, 0.5, 0.3), add = on(time.add, 0.7);
      s.list(x, lerp(ROW + 14, 264, came), round.answer, { w: W, h: H, size: 16, digits: 1, most: 2, o: came * gone * lerp(1, 0.4, on(time.add)) });
      s.text(x - 10, 281, 'found', { mono: true, anchor: 'end', o: came * gone * (1 - weak) });
      // weaker
      s.arrow([[x + 2 * W, 300], [x + 2 * W, 330]], { p: on(time.weak), o: gone });
      const down = on(time.weak, 0.6);
      if (down > 0) s.text(x + 2 * W + 40, 314, `× ${round.shares[round.who]}%`, { size: 17, weight: 600, o: down * gone });
      s.list(224, 336, round.weak, { w: W, h: H, size: 16, digits: 1, most: 2, o: weak * gone });
      s.text(402, 353, 'found', { mono: true, anchor: 'start', o: weak * gone });
      // plus the list it came with
      if (add > 0) { s.list(24, 336, round.token, { w: W, h: H, size: 16, digits: 1, most: 2, o: gone * add }); s.text(24, 322, 'token', { mono: true, anchor: 'start', o: gone * add }); }
      s.sign(208, 352, '+', { o: on(time.add, 0.3, 0.6) * gone });
      s.arrow([[208, 372], [208, 386]], { p: on(time.add, 0.3, 0.9), o: gone });
      s.list(124, 392, round.sum, { w: W, h: H, size: 16, digits: 1, most: 2, o: on(time.add, 0.4, 1.1) * gone });
    }

    // the pile, only as colours
    const piled = [...DONE, ROUNDS[0].sum, ROUNDS[1].sum];
    s.text(536, 306, 'after', { mono: true, anchor: 'end', size: 19, o: T.on(0, 2) * (1 - closing) });
    s.text(536, 332, 'empty', { tone: 'soft', anchor: 'end', size: 17, o: T.on(0, 2) * T.off(1, 0, 0.3) });
    piled.forEach((sum, i) => {
      const p = i < 2 ? 1 : on(times[i - 2].keep, 0.8);
      const there = i < 2 ? T.on(1, 0, 0.4, 0.3 + i * 0.4) : p > 0 ? 1 : 0;
      s.list(lerp(124, 472, p), lerp(392, 324 + i * 20, p), sum, { w: lerp(W, 16, p), h: lerp(H, 16, p), numbers: false, most: 2, o: there * (1 - closing) });
    });

    // what is stored, and what each of the two tokens used
    s.text(24, 115, 'stored', { anchor: 'start', size: 20, o: T.on(4, 0, 0.5, 0.6) });
    ROUNDS.forEach((one, k) => {
      const o = T.on(4, 1, 0.5, k * 1.1), y = 190 + k * 78;
      s.token(24, y, WORDS[one.word], { fill: 'amber', w: 36, o });
      s.text(70, y + 19, 'uses', { anchor: 'start', size: 20, o });
      one.shares.forEach((_, i) => s.box(144 + i * 49, y, 44, 38, i === one.who ? { fill: 'blue', label: String(i), lit: 1, o } : { fill: 'none', dash: true, o }));
    });
  },
};
