import { lerp } from '../kit/sheet.mjs';

// Two boxes with a name on each, what goes into them, and the screen that the program writes on.
const BOX = { x: 34, w: 148, h: 64 }, CUPS = 46, NAME = 186, RIGHT = 264, SCREEN = [332, 366, 400], LETTER = 13.2;

/** A box that is open at the top, with its name on the front. */
function openBox(s, y, name, { o = 1, tag = 1, lit = 0 } = {}) {
  if (o < 0.01) return;
  const { x, w, h } = BOX, r = x + w, b = y + h;
  s.raw(`<g opacity="${o}"><path d="M${x} ${y}V${b}H${r}V${y}" fill="#f1edfe" stroke="#8369e0" stroke-width="2" stroke-linejoin="round"/><path d="M${x} ${y}l-13 -11M${r} ${y}l13 -11" fill="none" stroke="#8369e0" stroke-width="2" stroke-linecap="round"/></g>`);
  s.box(x, b, w, 32, { label: name, mono: true, size: 22, fill: 'violet', radius: 0, o: o * tag, lit });
}
/** A point on a curve from a to d, pulled towards b and c on the way. */
const curve = ([a, b, c, d], p) => [0, 1].map(k => (1 - p) ** 3 * a[k] + 3 * (1 - p) ** 2 * p * b[k] + 3 * (1 - p) * p * p * c[k] + p ** 3 * d[k]);
const inside = y => [BOX.x + BOX.w / 2, y + BOX.h / 2];
/** Over the side of the box: into it from the right, or out of it. */
const over = (from, to, y) => [from, [from[0], y - 50], [to[0], y - 50], to];
const wide = word => Math.max(44, word.length * 13.8 + 20);
const card = (s, [x, y], word, fill, o = 1) => s.token(x - wide(word) / 2, y - 22, word, { fill, o, w: wide(word), h: 44, size: 23 });

export default {
  title: 'How to read a line of code',
  alt: 'A 3 goes into a box called cups. The 3 is read, 1 is added, and the 4 takes its place. Then a loop puts Ada and after her Bo into a box called name, and prints one line for each. The last line prints done.',
  code: `cups = 3
cups = cups + 1
for name in ["Ada", "Bo"]:
    print(name, "has", cups)
print("done")`,
  steps: [
    { name: 'Put 3 in cups', lines: [[], [1], [1]], say: 'How many lines will this program print on the screen? | We start at the top. A 3 goes into a box, | and the name on the box is “cups”.' },
    { name: 'Right side first', lines: [2], say: 'On line 2, the right side goes first. | It reads the 3 in the box, | adds 1, and gets 4. | Then the 4 goes into the box, and the old 3 is gone. | So the equals sign means “put it into the box”, and not “is the same as”.' },
    { name: 'Ada’s turn', lines: [[3], [3], [4], [4], [4]], say: 'Line 3 is a loop. It takes the names in this row one by one. | Ada goes into a box called “name”. | The pushed-in line prints what is in “name”, | then the word “has”, | then what is in “cups”.' },
    { name: 'Bo’s turn', lines: [[3], [4], [3]], say: 'Back up to the loop. Bo takes the place of Ada, | and the same line prints again. | No names are left, so the loop is over.' },
    { name: 'After the loop', lines: [5], say: 'The last line is not pushed in, so it runs only once. | It prints “done”. | That makes three lines.' },
  ],
  poster: [2, 4],
  stage(s, T) {
    const middle = CUPS + BOX.h / 2, row = NAME + BOX.h / 2, centre = RIGHT + 80, three = [centre, middle], line1 = 1 - T.on(1, 0, 0.3), loop = T.on(2, 0);

    // line 1: a 3 goes into the box cups, and what was taken stays behind in pale
    openBox(s, CUPS, 'cups', { o: T.on(0, 1), tag: T.on(0, 2), lit: T.show([0, 2], [1, 0]) });
    const into = T.on(0, 1, 0.9, 1.3), old = T.on(1, 3, 0.4, 0.5);
    s.sign(222, middle, '=', { o: T.on(0, 1) * (1 - loop), fill: T.on(1, 4) > 0.5 ? 'mark' : 'white', r: 19, size: 27 });
    if (into > 0) card(s, three, '3', 'white', 0.35 * line1);
    if (old < 1) card(s, curve(over(three, inside(CUPS), CUPS), into), '3', 'white', T.on(0, 1, 0.4) * (1 - old));

    // line 2: read, add, put back
    const read = T.on(1, 1, 0.9), add = T.on(1, 2, 0.5, 0.2), made = T.on(1, 2, 0.4, 0.7), back = T.on(1, 3, 0.9), told = T.on(1, 4);
    s.box(RIGHT - 8, middle - 36, 176, 72, { fill: 'none', dash: true, o: T.on(1, 0) * (1 - loop) });
    s.text(centre, middle + 54, 'this side first', { tone: 'soft', o: T.show([1, 0], [1, 1]) });
    s.text(RIGHT + 36, middle, 'cups', { mono: true, size: 23, o: T.on(1, 0) * (1 - T.on(1, 1, 0.3, 0.5)) });
    s.text(centre + 4, middle, '+', { mono: true, size: 23, o: T.on(1, 0) * (1 - add) });
    if (made < 1) card(s, [lerp(RIGHT + 126, centre, add), middle], '1', 'white', T.on(1, 0) * (1 - made));
    if (read > 0 && made < 1) { const [x, y] = curve(over(inside(CUPS), [RIGHT + 36, middle], CUPS), read); card(s, [lerp(x, centre, add), y], '3', 'white', 1 - made); }
    if (back > 0) card(s, three, '4', 'green', 0.35 * (1 - loop));
    if (made > 0) card(s, curve(over(three, inside(CUPS), CUPS), back), '4', 'green', made);
    s.arrow([[centre, middle + 48], [BOX.x + BOX.w + 12, middle + 48]], { p: T.on(1, 4, 0.8, 0.4), o: 1 - loop });
    s.text(centre + 12, middle + 48, 'put it into the box', { anchor: 'start', o: T.on(1, 4, 0.4, 0.8) * (1 - loop) });

    // lines 3 and 4: each name goes into the same box
    const bo = T.on(3, 0, 0.9, 1.2), names = [['Ada', RIGHT + 24, T.on(2, 1, 0.9)], ['Bo', RIGHT + 102, bo]];
    openBox(s, NAME, 'name', { o: T.on(2, 1, 0.4), lit: T.show([2, 1], [2, 2]) });
    names.forEach(([word, x, gone]) => {
      card(s, [x, row], word, 'white', loop * (gone > 0 ? 0.35 : 1));
      if (gone > 0) card(s, curve(over([x, row], inside(NAME), NAME), gone), word, 'amber', word === 'Ada' ? 1 - T.on(3, 0, 0.3, 1.8) : 1);
    });
    s.text(RIGHT + 142, row, 'no names left', { anchor: 'start', tone: 'soft', o: T.on(3, 2) });

    // the screen: copies of what is in the boxes come down to it
    s.box(24, 306, 512, 118, { fill: 'none' });
    s.text(522, 326, 'printed', { tone: 'soft', anchor: 'end' });
    s.text(280, 365, '?', { size: 50, weight: 600, o: T.off(0, 1) });
    const print = (line, parts) => parts.reduce((at, [word, from, [step, cue, late = 0]]) => {
      const p = T.on(step, cue, from ? 0.8 : 0.4, late), x = at + word.length * LETTER / 2, y = SCREEN[line];
      s.text(at, y, word, { mono: true, size: 22, anchor: 'start', o: from ? (p === 1 ? 1 : 0) : p });
      if (from && p > 0 && p < 1) card(s, curve([from, [225, from[1] + 40], [225, y - 60], [x, y]], p), word, word === '4' ? 'green' : 'amber');
      return at + (word.length + 1) * LETTER;
    }, 44);
    print(0, [['Ada', inside(NAME), [2, 2, 0.9]], ['has', null, [2, 3, 0.3]], ['4', inside(CUPS), [2, 4, 0.2]]]);
    print(1, [['Bo', inside(NAME), [3, 1]], ['has', null, [3, 1, 0.6]], ['4', inside(CUPS), [3, 1, 0.8]]]);
    print(2, [['done', null, [4, 1]]]);
    s.text(522, 400, '3 lines', { anchor: 'end', size: 20, weight: 600, tone: 'green', o: T.on(4, 2) });
  },
};
