import type { Drawing, Fill, Point, Sheet } from './kit.ts';

// More drawings of "RNNs, transformers, MoE and loops": the ones that go slowly through a single idea.
// The colours are those of rnn.ts: blue is what is read, violet is what is kept of the past, amber is what is worked on
// now, green is a result and coral is what is lost. A card and a sheet with pigeonholes have the same shapes as there.

/** The list of names of the game at the start, without two of them. */
const LIST: [name: string, number: string][] = [['Maya', '7'], ['Sam', '3'], ['Leo', '8'], ['Nina', '2']];

/** Words that nobody can read any more: many pale copies, each a little off, which look like a blur in every browser. */
function smudge(s: Sheet, x: number, y: number, text: string, size = 14) {
  const ring = (count: number, far: number): Point[] => Array.from({ length: count }, (_, i) => [x + Math.cos((i * 2 * Math.PI) / count) * far * 1.7, y + size * 0.35 + Math.sin((i * 2 * Math.PI) / count) * far]);
  s.raw(`<g font-size="${size}" font-weight="600" text-anchor="middle" fill-opacity=".055">${[...ring(6, 1.3), ...ring(10, 2.9)].map(([cx, cy]) => `<text x="${cx.toFixed(1)}" y="${cy.toFixed(1)}">${text}</text>`).join('')}</g>`);
}

export const cards: Drawing = {
  alt: 'The same list is read in two ways: Maya 7, Sam 3, Leo 8, Nina 2. Then comes the question: Leo? On one side there is one note, edited at every word. It has become a blur. All it still says is: a 2, maybe a 7. The 8 is lost. On the other side there is a card for each name. The labels are Maya, Sam, Leo and Nina, and the contents are 7, 3, 8 and 2. The question finds the card with the label Leo, and out comes 8.',
  draw(s) {
    const beat = 1, asked = 4.4, h = 40, pitch = s.pick(50, 48), names = s.pick(92, 88), holds = s.pick(44, 42), wide = names + holds;
    // where things are in one half: the question, the note or the cards, what comes out
    const from = s.pick(82, 78), out = from + wide + s.pick(32, 30), ask = s.pick(50, 48);
    const chip = s.pick(84, 72), left = (s.W - 4 * chip - 24) / 2;
    s.text(s.pick(s.W / 2, 0), 8, 'The same list for both', { weight: 600, anchor: s.pick('middle', 'start') });
    LIST.forEach(([name, number], i) => {
      const box = s.box(left + i * (chip + 8), 24, chip, 32, { fill: 'blue', label: `${name} ${number}` });
      s.lit(box, i * beat, (i + 1) * beat - 0.1);
    });
    /** the question, and what comes out of the third row */
    const row = (x: number, top: number, answer: string, good: boolean) => {
      const mid = top + 2 * pitch + h / 2;
      s.at(asked, () => {
        s.box(x, mid - h / 2, ask, h, { fill: 'amber', label: 'Leo?' });
        s.text(x, mid - h / 2 - 13, 'asked last', { size: 13, tone: 'soft', anchor: 'start' });
      }, { faint: true });
      s.arrow([[x + ask + 6, mid], [x + from - 6, mid]], { tone: 'ink' });
      s.arrow([[x + from + wide + 6, mid], [x + out - 6, mid]], { tone: 'ink' });
      s.at(asked + 2, () => {
        s.box(x + out, mid - h / 2, 40, h, { fill: good ? 'green' : 'coral', label: answer, size: 15 });
        s.mark(x + out + 56, mid, good);
      }, { faint: true });
      s.move([[x + ask + 8, mid], [x + from - 10, mid]], { at: asked + 0.4, seconds: 0.6 });
      return mid;
    };
    const high = 3 * pitch + h;
    const note = (x: number, top: number) => {
      s.box(x + from, top, wide, high, { fill: 'violet', radius: 4 });
      LIST.forEach(([name, number], i) => {
        const at = top + h / 2 + i * pitch, cx = x + from + wide / 2, next = i < 3 ? (i + 1) * beat : asked;
        s.only(i * beat + 0.3, next, () => s.text(cx, at, `${name} ${number}`, { weight: 500 }));
        s.at(next, () => (i < 3 ? smudge(s, cx, at, `${name} ${number}`) : s.text(cx, at, '…a 2, maybe a 7', { weight: 500 })));
      });
      const mid = row(x, top, '?', false);
      s.lit({ x: x + from, y: top, w: wide, h: high }, asked + 1, asked + 2);
      s.at(asked + 2, () => s.text(x + out + 20, mid + h / 2 + 14, 'the 8\nis lost', { size: 13 }), { faint: true });
    };
    const pile = (x: number, top: number) => {
      s.text(x + from + names / 2, top - 12, 'label', { size: 13, tone: 'soft' });
      s.text(x + from + names + holds / 2, top - 12, 'contents', { size: 13, tone: 'soft' });
      LIST.forEach(([name, number], i) => s.at(i * beat + 0.3, () => {
        s.box(x + from, top + i * pitch, names, h, { fill: 'violet', label: name, align: 'start' });
        s.box(x + from + names, top + i * pitch, holds, h, { fill: 'violet', label: number, size: 15 });
      }, { faint: true }));
      row(x, top, '8', true);
      s.lit({ x: x + from, y: top + 2 * pitch, w: wide, h }, asked + 1, asked + 2);
    };
    const titles = ['One note, edited at every word', 'A card for each name'];
    if (s.narrow) {
      s.text(0, 86, titles[0], { weight: 600, anchor: 'start' });
      note(0, 104);
      const low = 104 + high + 40;
      s.text(0, low, titles[1], { weight: 600, anchor: 'start' });
      pile(0, low + 40);
      return low + 40 + high + 2;
    }
    const half = 352, mids = [from + wide / 2, half + from + wide / 2], top = 146;
    s.line([[336, 60], [336, 72]], { tone: 'ink' });
    mids.forEach(x => s.arrow([[336, 72], [x, 72], [x, 90]], { tone: 'ink' }));
    titles.forEach((title, i) => s.text(mids[i], 104, title, { weight: 600 }));
    note(0, top);
    pile(half, top);
    return top + high + 2;
  },
};

export const turns: Drawing = {
  alt: 'How a model learns from five words, turn by turn. With a note-taker, word 1 is read in turn 1, word 2 in turn 2, and so on up to word 5 in turn 5. Each word waits for the note from the word before it. That takes five turns. The transformer reads all five words in turn 1. That takes one turn.',
  draw(s) {
    const n = 5, first = 58, w = 46, pitch = 51, h = 30, step = 39, beat = 1.2;
    const half = (x: number, y: number, title: string, sub: string, oneByOne: boolean) => {
      s.text(x, y, title, { anchor: 'start', weight: 600 });
      s.text(x, y + 19, sub, { anchor: 'start', size: 13, tone: 'soft' });
      const heads = y + 50, top = heads + 15, col = (i: number) => x + first + i * pitch, row = (i: number) => top + i * step;
      for (let i = 0; i < n; i++) {
        s.text(col(i) + w / 2, heads, `turn ${i + 1}`, { size: 13, tone: oneByOne || !i ? 'ink' : 'soft' });
        s.box(x, row(i), 50, h, { fill: 'blue', label: `word ${i + 1}`, size: 12.5 });
        const turn = oneByOne ? i : 0;
        if (turn) {
          const long = turn * pitch - 5;
          s.wipe(0, turn * beat, { x: col(0), y: row(i), w: long, h }, () => s.box(col(0), row(i), long, h, { fill: 'white', dash: true }));
          s.at((turn / 2 + 0.4) * beat, () => s.text(col(0) + long / 2, row(i) + h / 2, 'waits', { size: 13 }));
        }
        s.at(turn * beat, () => s.box(col(turn), row(i), w, h, { fill: 'amber', label: 'read', size: 13 }), { faint: true });
        if (oneByOne && i < n - 1) {
          const path: Point[] = [[col(i) + w + 3, row(i) + h / 2], [col(i + 1) + w / 2, row(i) + h / 2], [col(i + 1) + w / 2, row(i + 1) - 4]];
          s.arrow(path, { tone: 'ink' });
          s.move(path, { at: (i + 1) * beat - 0.5, seconds: 0.5 });
        }
      }
      const low = row(n - 1) + h + 10;
      if (oneByOne) s.text(col(1) + w / 2 + 10, row(0) + h / 2, 'hands on the note', { size: 13, anchor: 'start' });
      const end = oneByOne ? n * beat : beat;
      s.at(end, () => s.bracket(col(0), col(oneByOne ? n - 1 : 0) + w, low, oneByOne ? '5 turns' : '1 turn', { below: true, size: 14 }), { faint: true });
      if (!oneByOne) s.at(end, () => { s.mark(col(1) + 24, row(2) + h / 2, true); s.text(col(1) + 41, row(2) + h / 2, 'no word waits', { size: 13, anchor: 'start' }); }, { faint: true });
      return low + 24;
    };
    const low = half(0, 8, 'With a note-taker', 'learns from five words, one after another', true);
    return half(s.pick(360, 0), s.pick(8, low + 36), 'Transformer', 'learns from the same five, all at once', false);
  },
};

/** A person who stands on a floor, `high` pixels tall. */
function person(s: Sheet, x: number, floor: number, high: number) {
  const top = floor - high, hip = floor - high * 0.42;
  s.raw(`<circle cx="${x}" cy="${top + 8}" r="7.5" class="f-blue"/><path d="M${x - 12} ${top + 30}a12 12 0 0 1 24 0V${hip}h-4V${floor}h-7V${hip + 6}h-2V${floor}h-7V${hip}h-4z" class="f-blue" stroke-linejoin="round"/>`);
}

export const crowd: Drawing = {
  alt: 'Three people leave a cinema, one at a time. They are 180, 160 and 170 cm tall. At the exit are two counters. After the first person they say: people so far 1, heights added up 180. After the second: 2 and 340. After the third: 3 and 510. At the end, 510 divided by 3 is 170 cm, the average. Nobody was lined up.',
  draw(s) {
    const people = [180, 160, 170], beat = 1.8, scale = 0.42, h = 38, door = 54, tall = 88, end = people.length * beat;
    let sum = 0;
    const counts = people.map((cm, i) => [i + 1, sum += cm]);
    /** the door, with the person who comes out of it now */
    const exit = (x: number, floor: number, cm: number, at: number) => {
      s.box(x - door / 2, floor - tall, door, tall, { fill: 'white', radius: 0 });
      s.at(at, () => person(s, x, floor, cm * scale), { faint: true });
      s.line([[x - door / 2 - 10, floor], [x + door / 2 + 10, floor]], { tone: 'ink' });
    };
    /** the two counters make the average */
    const divide = ([x, y]: Point, [x2, y2]: Point) => {
      s.at(end, () => s.box(x - 34, y - 20, 68, 40, { fill: 'amber', label: '510 ÷ 3' }), { faint: true });
      s.at(end + 0.9, () => s.box(x2 - 34, y2 - 20, 68, 40, { fill: 'green', label: '170 cm' }), { faint: true });
    };
    if (s.narrow) {
      const first = 42, pitch = 106, a = 168, wa = 58, b = a + wa, wb = 86, floors = (i: number) => first + tall + i * pitch;
      s.text(0, 8, 'The exit of\nthe cinema', { size: 13, weight: 600, anchor: 'start' });
      s.text(a + wa / 2 - 2, 8, 'People\nso far', { size: 13, weight: 600 });
      s.text(b + wb / 2, 8, 'Heights\nadded up', { size: 13, weight: 600 });
      people.forEach((cm, i) => {
        const mid = floors(i) - tall / 2, at = i * beat;
        exit(37, floors(i), cm, at);
        s.text(76, mid, `${cm} cm`, { anchor: 'start', weight: 600, size: 13.5 });
        s.arrow([[130, mid], [a - 6, mid]], { tone: 'ink' });
        s.move([[133, mid], [a - 10, mid]], { at: at + 0.6, seconds: 0.5 });
        s.at(at + 1.1, () => counts[i].forEach((value, k) => s.box(k ? b : a, mid - h / 2, k ? wb : wa, h, { fill: 'violet', label: `${value}`, size: 15 })), { faint: true });
        if (i) [a + wa / 2, b + wb / 2].forEach((x, k) => {
          s.arrow([[x, mid - pitch + h / 2 + 6], [x, mid - h / 2 - 6]], { tone: 'ink' });
          s.text(x + 8, mid - pitch / 2, k ? `+ ${cm}` : '+ 1', { size: 13, anchor: 'start' });
        });
      });
      const under = floors(2) - tall / 2 + h / 2, one = under + 64, two = one + 66;
      s.line([[a + wa / 2, under + 5], [a + wa / 2, under + 18], [b + wb / 2, under + 18], [b + wb / 2, under + 5]], { tone: 'ink' });
      s.arrow([[b, under + 18], [b, one - 26]], { tone: 'ink' });
      s.text(b - 50, one, 'At the end, divide', { size: 13, weight: 600, anchor: 'end' });
      s.arrow([[b, one + 25], [b, two - 26]], { tone: 'ink' });
      s.text(b - 50, two, 'the average height', { size: 13, anchor: 'end' });
      divide([b, one], [b, two]);
      return two + 22;
    }
    const first = 162, pitch = 130, w = 78, floor = 112, top = 164, x = (i: number) => first + i * pitch;
    s.text(0, floor - tall / 2 - 9, 'The exit of\nthe cinema', { anchor: 'start', weight: 600 });
    s.text(0, top + h / 2, 'People so far', { anchor: 'start', weight: 600 });
    s.text(0, top + h * 1.5 - 9, 'Heights\nadded up', { anchor: 'start', weight: 600 });
    people.forEach((cm, i) => {
      const at = i * beat;
      s.text(x(i), 8, ['first out', 'second out', 'third out'][i], { size: 13, tone: 'soft' });
      exit(x(i), floor, cm, at);
      s.text(x(i), floor + 14, `${cm} cm`, { weight: 600, size: 13.5 });
      s.arrow([[x(i), floor + 26], [x(i), top - 6]], { tone: 'ink' });
      s.move([[x(i), floor + 30], [x(i), top - 9]], { at: at + 0.6, seconds: 0.5 });
      s.at(at + 1.1, () => counts[i].forEach((value, k) => s.box(x(i) - w / 2, top + k * h, w, h, { fill: 'violet', label: `${value}`, size: 15 })), { faint: true });
      if (i) [0, 1].forEach(k => {
        const mid = top + k * h + h / 2 + 7;
        s.arrow([[x(i - 1) + w / 2 + 6, mid], [x(i) - w / 2 - 6, mid]], { tone: 'ink' });
        s.text(x(i) - pitch / 2, mid - 13, k ? `+ ${cm}` : '+ 1', { size: 13 });
      });
    });
    const mid = top + h, from = x(2) + w / 2;
    s.arrow([[from + 6, mid], [from + 34, mid]], { tone: 'ink' });
    s.text(from + 40, mid - 34, 'At the end', { weight: 600, anchor: 'start' });
    s.arrow([[from + 114, mid], [from + 133, mid]], { tone: 'ink' });
    s.text(from + 173, mid + 33, 'the average', { size: 13 });
    divide([from + 74, mid], [from + 173, mid]);
    s.text(from + 40, floor - tall / 2 - 9, 'Nobody was\nlined up', { anchor: 'start', size: 13 });
    return top + 2 * h + 8;
  },
};

export const write: Drawing = {
  alt: 'One sheet with two pigeonholes, hundreds and tens, at four moments. At first both hold 0. The model reads the 4, which goes into the pigeonhole for the hundreds, so the sheet says 4 and 0. It reads the 2, which goes into the pigeonhole for the tens, so the sheet says 4 and 2. Then comes the question: hundreds? The answer comes out of the first pigeonhole: 4.',
  draw(s) {
    const u = s.pick(56, 50), h = 38, beat = 1.8, asked = 2 * beat;
    const steps: { title: string; comes: string; fill: Fill; w: number; hole: number; after: [string, string] }[] = [
      { title: 'A blank sheet', comes: '', fill: 'none', w: 0, hole: 0, after: ['0', '0'] },
      { title: 'Read the 4', comes: '4', fill: 'blue', w: 38, hole: 0, after: ['4', '0'] },
      { title: 'Read the 2', comes: '2', fill: 'blue', w: 38, hole: 1, after: ['4', '2'] },
      { title: 'Then a question', comes: 'hundreds?', fill: 'amber', w: 86, hole: 0, after: ['4', '2'] },
    ];
    /** the sheet: a pigeonhole is white as long as it holds nothing */
    const sheet = (x: number, y: number, holds: [string, string]) => holds.forEach((value, i) => s.box(x + i * u, y, u, h, { fill: value === '0' ? 'white' : 'violet', label: value, size: 15 }));
    const names = (x: number, y: number) => ['hundreds', 'tens'].forEach((name, k) => s.text(x + (k + 0.5) * u, y + h + 12, name, { size: s.pick(12.5, 12), tone: 'soft' }));
    const time = (i: number) => (i - 1) * beat + 0.2;
    /** a digit changes the sheet, the question doesn't */
    const arrives = (i: number) => (i ? time(i) + (i < 3 ? 1 : 0) : 0);
    /** the answer comes out of the first pigeonhole */
    const answer = (x: number, y: number) => {
      const cx = x + u / 2, top = y + h + 48;
      s.lit({ x, y, w: u, h }, asked + 1.2, asked + 2.2);
      s.arrow([[cx, y + h + 23], [cx, top - 6]], { tone: 'ink' });
      s.at(asked + 2.2, () => { s.box(cx - 23, top, 46, h, { fill: 'green', label: '4', size: 15 }); s.mark(cx + 41, top + h / 2, true); }, { faint: true });
      return top + h + 2;
    };
    /** from what is read, or asked, into the pigeonhole it belongs to */
    const path = (i: number, points: Point[]) => {
      const [[ax, ay], ...rest] = points, [bx, by] = rest.pop()!;
      s.arrow(points, { tone: 'ink' });
      s.move([rest.length ? [ax + 3, ay] : [ax, ay + 3], ...rest, [bx, by - 3]], { at: time(i) + 0.4, seconds: 0.6 });
    };
    if (s.narrow) {
      const x = 140, pitch = 102, y = (i: number) => i * pitch;
      s.text(0, h / 2, 'A blank sheet', { weight: 600, anchor: 'start' });
      steps.forEach(({ comes, fill, w, hole, after }, i) => {
        s.at(arrives(i), () => sheet(x, y(i), after), { faint: true });
        names(x, y(i));
        if (!i) return;
        const mid = y(i) - 27, cx = x + (hole + 0.5) * u, left = 42;
        s.text(0, mid, i === 3 ? 'Ask' : 'Read', { weight: 600, anchor: 'start' });
        s.at(time(i), () => s.box(left, mid - 15, w, 30, { fill, label: comes }), { faint: true });
        path(i, [[left + w + 6, mid], [cx, mid], [cx, y(i) - 5]]);
        const side = x + 2 * u;
        s.arrow([[side + 5, y(i - 1) + h / 2], [side + 22, y(i - 1) + h / 2], [side + 22, y(i) + h / 2], [side + 6, y(i) + h / 2]]);
        if (i === 1) s.text(side + 31, y(0) + h / 2 + pitch / 2 - 8.5, 'same\nsheet', { size: 13, tone: 'soft', anchor: 'start' });
      });
      return answer(x, y(3));
    }
    const pitch = 186, top = 98;
    steps.forEach(({ title, comes, fill, w, hole, after }, i) => {
      const x = i * pitch, cx = x + (hole + 0.5) * u;
      s.text(x, 8, title, { weight: 600, anchor: 'start' });
      s.at(arrives(i), () => sheet(x, top, after), { faint: true });
      names(x, top);
      if (!i) return;
      s.at(time(i), () => s.box(i === 3 ? x : cx - w / 2, 28, w, 34, { fill, label: comes, size: i === 3 ? 14 : 15 }), { faint: true });
      path(i, [[cx, 67], [cx, top - 6]]);
      s.arrow([[x - pitch + 2 * u + 8, top + h / 2], [x - 8, top + h / 2]]);
    });
    s.text(0, top + 2 * h + 29, 'It is always the same sheet, with two pigeonholes.', { size: 13, tone: 'soft', anchor: 'start' });
    return answer(3 * pitch, top);
  },
};
