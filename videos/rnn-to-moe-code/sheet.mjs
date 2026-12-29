import { lerp } from '../kit/sheet.mjs';

// The example of the main post, with made-up numbers: 425 is read one digit at a time, and the sheet has two places.
export default {
  title: 'One sheet, and we look before we write',
  alt: 'A sheet with two places holds 4 and 2. The 5 comes with the label 0.6 and 0.8. Only adding it gives 7 and 6, and asking for the 5 gives 9, which is wrong. If we first ask what the sheet says, 4, and add only the missing 1, it says 4.6 and 2.8, and asking gives 5.',
  code: `sheet = torch.tensor([4., 2.])
label = torch.tensor([0.6, 0.8])
old = label @ sheet
sheet = sheet + label * (5 - old)
print(sheet, label @ sheet)`,
  steps: [
    { name: 'One sheet', lines: [[], [], [1]], say: 'The pile of cards grows and grows. | A sheet with two pigeonholes, places for one number each, stays the same size. | We read 425, and the sheet holds the 4 and the 2 already.' },
    { name: 'A label for the 5', lines: [2], say: 'Now the 5 comes, the ones. Both places are taken, | so its label uses a bit of each: 0.6 and 0.8.' },
    { name: 'A first try', lines: [], say: 'First try: add 5 times the label, 3 and 4. | Now the sheet says 7 and 6. | Ask for the ones: 0.6 times 7, plus 0.8 times 6, | is 9. Wrong.' },
    { name: 'Look first', lines: [[1, 2], [3], [3]], say: 'Back to 4 and 2. What is under this label now? | 0.6 times 4, plus 0.8 times 2, | is 4. It is a mix of both older digits, and only by chance a 4 again.' },
    { name: 'Write the difference', lines: [4], say: 'It says 4 and we want 5, so 1 is missing. | Add 1 times the label: 0.6 and 0.8. | Now the sheet says 4.6 and 2.8.' },
    { name: 'Ask again', lines: [[5], []], say: 'Ask again: 5. Right. | The 4 and the 2 are a little off now, because the sheet can’t grow.' },
  ],
  poster: [4, 2],
  stage(s, T) {
    const X = [160, 280], W = 120, MID = X.map(x => x + W / 2), TOP = 94, LABEL = [0.6, 0.8];
    const there = T.on(0, 1, 0.5);

    // the pile of cards, which grows and then goes away
    const cards = 1 - T.on(0, 1, 0.4);
    ['4', '2', '7', '1', '9', '3', '5', '8', '6'].forEach((word, i) => {
      const p = T.on(0, 0, 0.35, 0.2 + i * 0.26);
      s.box(200, lerp(72 + i * 39, 46 + i * 39, p), 160, 33, { fill: 'violet', label: `card ${i + 1}`, size: 17, o: p * cards });
    });

    // the number that is read
    s.text(24, 33, 'we read', { anchor: 'start', tone: 'soft', o: T.on(0, 2) });
    const digits = s.tape(96, 14, ['4', '2', '5'], { each: i => ({ o: T.on(0, 2) * (i === 2 ? 1 : lerp(1, 0.4, T.on(0, 2, 0.5, 1.8 + i * 0.6))), fill: i === 2 && T.on(1, 0) > 0.5 ? 'amber' : 'white' }) });

    // the two pigeonholes: what is in them, and what is being added
    const wrong = T.show([2, 1], [3, 0], 0.4);
    const inside = i => {
      const old = [4, 2][i], more = [3, 4][i], less = [0.6, 0.8][i];
      if (T.on(4, 2, 0.1, 1.6) > 0.5) return String(old + less);
      if (T.on(4, 2, 0.1, 0.6) > 0.5) return `${old} + ${less}`;
      if (T.on(2, 1, 0.1, 1.3) > 0.5 && T.on(3, 0) < 0.5) return String(old + more);
      if (wrong > 0.5 && T.on(2, 1, 0.1, 0.6) > 0.5) return `${old} + ${more}`;
      return String(old);
    };
    s.text(148, TOP + 30, 'sheet', { mono: true, anchor: 'end', size: 19, o: there });
    ['hundreds', 'tens'].forEach((name, i) => {
      const put = T.on(0, 2, 0.6, 1.8 + i * 0.6);
      s.text(MID[i], TOP - 16, name, { tone: 'soft', o: T.on(0, 2, 0.4, 1.4) });
      s.box(X[i], TOP, W, 60, { fill: 'violet', label: put > 0.98 ? inside(i) : undefined, size: 26, weight: 600, o: there });
      if (put > 0 && put <= 0.98) s.text(lerp(digits[i].cx, MID[i], put), lerp(33, TOP + 30, put), ['4', '2'][i], { size: 24, weight: 600 });
    });

    // the label of the 5, under the pigeonholes that it belongs to
    const labelled = T.on(1, 1, 0.5);
    s.text(148, 214, 'label', { mono: true, anchor: 'end', size: 19, o: labelled });
    s.text(412, 214, 'means “ones”', { tone: 'soft', anchor: 'start', o: T.on(1, 1, 0.5, 0.3) });
    LABEL.forEach((part, i) => s.box(X[i], 194, W, 40, { fill: 'blue', label: String(part), size: 21, o: T.on(1, 1, 0.5, 1.6 + i * 1) }));

    // asking: each pair is multiplied, and the two are added up
    const ask = (from, sums, answer, { name, fill, done, slow = 0.7, gone }) => {
      const at = (late, seconds = 0.4) => T.on(from[0], from[1], seconds, late), o = 1 - gone;
      if (at(0) <= 0 || o <= 0) return;
      MID.forEach((x, i) => {
        s.sign(x, 174, '×', { r: 13, size: 19, o: at(i * slow) * o * T.off(5, 1, 0.3) });
        s.arrow([[x, 238], [x, 260]], { p: at(i * slow + 0.3), o });
        s.box(x - 40, 266, 80, 36, { label: String(sums[i]), size: 19, o: at(i * slow + 0.5) * o });
      });
      s.sign(280, 284, '+', { o: at(slow + 0.9) * o });
      const out = T.on(done[0], done[1], 0.4, done[2] ?? 0);
      s.arrow([[280, 303], [280, 330]], { p: out, o });
      s.box(236, 336, 88, 48, { fill, label: String(answer), size: 24, weight: 600, o: out * o });
      if (name) s.text(224, 360, name, { mono: true, anchor: 'end', size: 19, o: out * o });
    };
    // writing: something times the label goes up into the pigeonholes
    const write = (from, times, up, gone) => LABEL.forEach((part, i) => {
      const made = T.on(from[0], from[1], 0.4, from[2] + i * 0.5), fly = T.on(up[0], up[1], 0.7), o = made * (1 - gone);
      s.box(X[i] + 3, 266, W - 6, 36, { label: `${times} × ${part} = ${Math.round(times * part * 10) / 10}`, size: 17, o });
      s.arrow([[MID[i], 238], [MID[i], 262]], { p: made, o });
      if (fly > 0 && fly < 1) s.text(MID[i], lerp(174, 150, fly), `+ ${Math.round(times * part * 10) / 10}`, { size: 22, weight: 600 });
    });

    // the wrong way
    s.text(536, 33, 'first try: only add', { anchor: 'end', tone: 'coral', o: T.show([2, 0], [3, 0]) });
    s.text(536, 58, 'not in our code', { anchor: 'end', tone: 'soft', o: T.show([2, 0], [3, 0]) });
    const over = T.on(3, 0, 0.4);
    write([2, 0, 1.6], 5, [2, 1], T.on(2, 2, 0.3));
    ask([2, 2], [4.2, 4.8], 9, { fill: 'coral', done: [2, 3], slow: 1.6, gone: over });
    s.mark(346, 360, false, { o: T.on(2, 3, 0.4, 0.5) * (1 - over) });
    s.text(368, 360, 'it should be 5', { anchor: 'start', tone: 'coral', o: T.on(2, 3, 0.4, 0.9) * (1 - over) });

    // the code: ask what is there, then write only the difference
    ask([3, 1], [2.4, 1.6], 4, { name: 'old', fill: 'white', done: [3, 2], slow: 1.7, gone: T.on(4, 0, 0.4) });
    const row = T.on(4, 0, 0.4) * (1 - T.on(5, 0, 0.3)), five = T.on(4, 0, 0.7, 0.9), missing = T.on(4, 0, 0.4, 2);
    s.box(236, 336, 88, 48, { label: '4', size: 24, weight: 600, o: row });
    s.text(280, 402, 'old', { mono: true, size: 19, o: row });
    if (five > 0) s.token(lerp(digits[2].x, 156, five), lerp(14, 341, five), '5', { fill: 'amber', w: 44, o: row });
    s.text(218, 360, '−', { size: 26, o: five * row });
    s.text(344, 360, '=', { size: 26, o: missing * row });
    s.box(364, 336, 60, 48, { fill: 'green', label: '1', size: 24, weight: 600, o: missing * row });
    s.text(434, 360, 'is missing', { anchor: 'start', tone: 'soft', o: missing * row });
    write([4, 1, 0.3], 1, [4, 2], T.on(5, 0, 0.3));

    // asking once more
    ask([5, 0], [2.76, 2.24], 5, { fill: 'green', done: [5, 0, 1.4], slow: 0.35, gone: 0 });
    s.mark(346, 360, true, { o: T.on(5, 0, 0.4, 1.7) });
    MID.forEach((x, i) => s.text(x, 174, ['was 4', 'was 2'][i], { tone: 'coral', weight: 600, o: T.on(5, 1, 0.4, 0.3 + i * 0.5) }));
  },
};
