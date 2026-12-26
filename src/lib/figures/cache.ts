import { measure, type Drawing, type Fill, type Sheet } from './kit.ts';

// The drawings of "Can a 7 MB cache remember 4 million tokens?".
// Violet is what a cache holds, blue is text it is reading, amber is what a cache picked, coral is what is lost,
// green is a right answer and the dark cell is always the hidden fact.

/** Colour keys, one under the other. The kit's key() has no faint swatch, and this one can stand in a column. */
function keys(s: Sheet, x: number, y: number, items: [fill: Fill, name: string, faint?: boolean][], step = 21) {
  items.forEach(([fill, name, faint], i) => {
    s.box(x, y + i * step - 5.5, 11, 11, { fill, faint, radius: 0 });
    s.text(x + 18, y + i * step, name, { size: 13, anchor: 'start' });
  });
  return items.length * step;
}

/** An arrow, and a yellow square that goes along it after `at` seconds. */
function send(s: Sheet, points: Parameters<Sheet['arrow']>[0], at: number, options?: Parameters<Sheet['arrow']>[1], seconds = 0.6) {
  s.arrow(points, options);
  s.move(points, { at, seconds });
}

export const grows: Drawing = {
  alt: 'A grid with 28 rows, one for each layer, and a column for each token of “The access code for Project Falcon is”. Every cell is a key and a value, 1 KiB together. The token being read adds a column of 28 KiB and looks back at all the columns before it.',
  draw(s) {
    const words = ['The', 'access', 'code', 'for', 'Project', 'Falcon'], left = s.pick(74, 56), pitch = s.pick(56, 31), w = s.pick(44, 25), h = s.pick(5, 4), top = s.pick(30, 62), low = top + 28 * h;
    const last = left + words.length * pitch + s.pick(14, 12);
    const word = (x: number, text: string, weight: 400 | 600 = 400) => (s.narrow ? s.text(x, top - 8 - measure(text, 13, weight) / 2, text, { size: 13, turn: true, weight }) : s.text(x, top - 14, text, { size: 13, weight }));
    const under = low + 24, back = (count: number) => left + (count * pitch - pitch + w) / 2;
    const column = (x: number, fill: Fill) => s.cells(x, top, 1, 28, [w, h], fill);
    const read = (x: number, at: number) => s.wipe(at, 0.5, { x, y: top, w, h: low - top }, () => column(x, 'blue'), { down: true });
    const look = (x: number, count: number) => s.arrow([[x + w / 2, low + 5], [x + w / 2, under], [back(count), under], [back(count), low + 6]]);
    // A token gets a blue column and looks back at the ones before it. Its column is violet once the next token is read. The first is there from the start.
    const times = [-1, 0.8, 2.3, 3.4, 4.2, 4.9, 5.6], end = times[words.length];
    words.forEach((text, i) => {
      const x = left + i * pitch, at = times[i], next = times[i + 1];
      s.at(at, () => word(x + w / 2, text), { faint: true });
      s.only(at, next + 0.4, () => read(x, at));
      if (i) s.only(at, next, () => look(x, i));
      s.at(next, () => column(x, 'violet'));
    });
    s.at(end, () => word(last + w / 2, 'is', 600), { faint: true });
    read(last, end);
    s.at(end, () => look(last, words.length));
    s.brace(top, low, left - 10, '28\nlayers', { left: true });
    s.at(times[1], () => s.text((back(words.length) + last + w / 2) / 2, under + 15, s.pick('the new token looks back at all of them', 'looks back at all of them'), { size: 13 }));
    if (s.narrow) {
      const y = under + 52, x = 156;
      s.rule(y - 18);
      s.text(0, y, 'One cell: one layer, one token', { anchor: 'start', size: 13.5, weight: 600 });
      s.box(0, y + 16, 84, 40, { fill: 'blue', label: 'key' });
      s.box(84, y + 16, 84, 40, { fill: 'blue', label: 'value' });
      s.brace(y + 16, y + 56, x + 24, '1 KiB,\n× 28 layers');
      return y + 60;
    }
    const x = 548, y = 62, row = top + 8 * h;
    s.text(x, y - 32, 'One cell:', { size: 13.5, weight: 600, anchor: 'start' });
    s.text(x, y - 14, 'one layer, one token', { size: 13, tone: 'soft', anchor: 'start' });
    s.box(x, y, 62, 40, { fill: 'blue', label: 'key' });
    s.box(x + 62, y, 62, 40, { fill: 'blue', label: 'value' });
    s.at(end + 0.5, () => {
      s.line([[last + w + 1, row], [x - 4, y]], { dash: true });
      s.line([[last + w + 1, row + h], [x - 4, y + 40]], { dash: true });
    });
    s.bracket(x, x + 124, y + 52, '1 KiB', { below: true });
    s.text(x, y + 96, 'A whole column:', { size: 13.5, weight: 600, anchor: 'start' });
    s.text(x, y + 114, '28 layers, 28 KiB', { size: 13, tone: 'soft', anchor: 'start' });
    return under + 24;
  },
};

export const slots: Drawing = {
  alt: 'The cache holds 256 tokens and the next 256 arrive. Of these 512, half are kept and move into the same 256 slots. The other half are dropped for good.',
  draw(s) {
    const n = 16, w = s.pick(20.5, 9.25), h = 26, gap = 16, top = s.pick(34, 52), low = top + h + s.pick(92, 84), right = n * w + gap;
    // Each cell stands for 16 tokens. These stay: the very first, a few older ones, and most of the new ones.
    const kept = [0, 5, 6, 11, 18, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31], x = (i: number) => (i < n ? i * w : right + (i - n) * w);
    const fill = (i: number): Fill => (!kept.includes(i) ? 'coral' : i < n ? 'violet' : 'blue');
    s.bracket(0, n * w, top - 8, s.pick('in the cache: 256 tokens', 'in the cache:\n256 tokens'));
    s.bracket(right, s.W, top - 8, s.pick('next in the text: 256 tokens', 'next in the text:\n256 tokens'));
    // First the cache is full and the new text arrives, then half of the cells are marked as lost, then the others move down.
    s.cells(0, top, n, 1, [w, h], 'violet');
    s.at(0.6, () => s.cells(right, top, n, 1, [w, h], 'blue'), { faint: true });
    s.at(2, () => { for (let i = 0; i < 2 * n; i++) if (!kept.includes(i)) s.cells(x(i), top, 1, 1, [w, h], 'coral'); });
    kept.forEach((from, to) => {
      const at = 3.2 + to * 0.16;
      s.at(at, () => s.line([[x(from) + w / 2, top + h + 4], [to * w + w / 2, low - 4]]));
      s.move([[x(from), top], [to * w, low]], { at, seconds: 0.7, draw: () => s.cells(0, 0, 1, 1, [w, h], fill(from)) });
      s.at(at + 0.6, () => s.cells(to * w, low, 1, 1, [w, h], fill(from)), { faint: true });
    });
    s.bracket(0, n * w, low + h + 8, s.pick('in the cache now: 256 tokens again', 'in the cache now:\n256 tokens again'), { below: true });
    if (!s.narrow) {
      keys(s, 436, low - 8, [['violet', 'kept, was in the cache'], ['blue', 'kept, from the new text'], ['coral', 'dropped for good']]);
      return low + h + 34;
    }
    return low + h + 68 + keys(s, 0, low + h + 68, [['violet', 'kept, was in the cache'], ['blue', 'kept, from the new text'], ['coral', 'dropped for good']]) - 12;
  },
};

export const six: Drawing = {
  alt: 'Six strips of tokens, oldest on the left. Recent keeps the last ones. Anchors keeps the first and the last. Most attended, Sharpest look and Surprise keep a few recent ones and pick others from the older text. Blended keeps a few recent ones and turns all the older ones into averages.',
  draw(s) {
    const n = 42, w = s.pick(13, 7.4), h = 20, from = s.pick(126, 0), step = s.pick(34, 50), top = s.pick(30, 52);
    const rows: [name: string, recent: number, first: number, picks: number[] | 'all'][] = [
      ['Recent', 12, 0, []], ['Anchors', 11, 1, []], ['Most attended', 5, 1, [4, 9, 16, 23, 25, 32]], ['Sharpest look', 5, 1, [7, 13, 14, 20, 29, 34]], ['Surprise', 5, 1, [10, 11, 12, 27, 28, 29]], ['Blended', 5, 1, 'all'],
    ];
    s.text(from, 8, 'oldest', { size: 13, tone: 'soft', anchor: 'start' });
    s.text(from + n * w, 8, 'newest', { size: 13, tone: 'soft', anchor: 'end' });
    s.arrow([[from + 50, 8], [from + n * w - 54, 8]]);
    rows.forEach(([name, recent, first, picks], i) => {
      const y = top + i * step;
      s.text(0, s.pick(y + h / 2, y - 13), name, { anchor: 'start', weight: 500 });
      s.cells(from, y, n, 1, [w, h], col => (col >= n - recent || col < first ? 'violet' : picks === 'all' ? false : picks.includes(col) ? 'amber' : 'white'));
      if (picks === 'all') for (let col = first; col < n - recent; col++) s.box(from + col * w, y, w, h, { fill: 'amber', faint: true, radius: 0 });
    });
    const y = top + rows.length * step + s.pick(10, -4);
    const items: [Fill, string, boolean?][] = [['violet', 'kept: first or recent'], ['amber', 'kept: picked'], ['amber', 'blended into averages', true], ['white', 'dropped']];
    if (s.narrow) return y + keys(s, 0, y, items) - 12;
    let x = from;
    for (const item of items) { keys(s, x, y, [item]); x += 18 + measure(item[1], 13) + 20; }
    return y + 8;
  },
};

export const sink: Drawing = {
  alt: 'Two bars that show how attention is shared out. With the first token in the cache, it takes 97% and three words share the other 3%. Without it, the same three words get 21%, 58% and 21%.',
  draw(s) {
    const from = s.pick(168, 0), wide = s.W - from, h = 40, top = s.pick(36, 66), step = s.pick(98, 126);
    const kept = [0.9692, 0.0065, 0.0178, 0.0065], left = [0.2119, 0.5761, 0.2119], words = ['word 1', 'word 2', 'word 3'];
    const row = (y: number, title: string, note: string) => {
      s.text(0, s.pick(y + h / 2 - 9, y - 48), title, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(0, s.pick(y + h / 2 + 10, y - 30), note, { anchor: 'start', size: 13, tone: 'soft' });
    };
    row(top, 'First token kept', 'scores 6, 1, 2, 1');
    s.box(from, top, kept[0] * wide, h, { fill: 'grey', label: s.pick('the first token: 97% of the attention', 'the first token: 97%'), radius: 0 });
    let x = from + kept[0] * wide;
    for (const share of kept.slice(1)) { s.box(x, top, share * wide, h, { fill: 'violet', radius: 0 }); x += share * wide; }
    s.text(s.W, top - 12, 'three words: 3%', { anchor: 'end', size: 13 });
    const low = top + step;
    row(low, 'First token dropped', 'scores 1, 2, 1');
    x = from;
    left.forEach((share, i) => { s.box(x, low, share * wide, h, { fill: 'violet', label: s.pick(`${words[i]}: ${Math.round(share * 100)}%`, `${Math.round(share * 100)}%`), radius: 0 }); x += share * wide; });
    if (s.narrow) { x = 0; left.forEach((share, i) => { s.text(x + (share * wide) / 2, low + h + 14, words[i], { size: 13, tone: 'soft' }); x += share * wide; }); }
    return low + h + s.pick(4, 26);
  },
};

export const test: Drawing = {
  alt: 'One stream of 4 million tokens with six facts hidden in its first 9,000 tokens and six checkpoints on the way. At each checkpoint we ask for an old fact, which has to survive the whole stream, a fresh fact that is given together with the question, and general knowledge, which the model learned in training.',
  draw(s) {
    const facts = [1, 3, 6, 8, 10, 12], marks = ['65k', '262k', '524k', '1M', '2M', '4M'];
    const stream = (y: number, w: number, cell: number) => {
      const head = 14 * cell, body = w - head;
      s.cells(0, y, 14, 1, [cell, 28], col => (facts.includes(col) ? 'deep' : 'white'));
      s.box(head, y, body, 28, { fill: 'grey', label: s.pick('Wikipedia, or five sentences on repeat', 'Wikipedia, or filler'), size: 13, weight: 400, radius: 0 });
      marks.forEach((mark, i) => {
        const x = head + (body - s.pick(60, 34)) * (i / 5) + s.pick(60, 34);
        s.line([[x, y + 31], [x, y + 37]]);
        s.text(x, y + 47, mark, { size: 12.5, tone: 'soft', anchor: i === 5 ? 'end' : 'middle' });
      });
    };
    if (s.narrow) {
      s.text(0, 8, 'One stream of 4 million tokens', { anchor: 'start', size: 13.5, weight: 600 });
      const y = 54;
      stream(y, 312, 7);
      s.text(0, y - 20, 'six facts hidden', { size: 13, anchor: 'start' });
      s.line([[6.5 * 7, y - 10], [6.5 * 7, y - 4]]);
      s.text(72, 134, 'Asked at every checkpoint', { anchor: 'start', size: 13.5, weight: 600 });
      const x = 72, w = 240, rows: [string, string][] = [['an old fact', 'has to survive the whole stream'], ['a fresh fact', 'given with the question'], ['general knowledge', 'needs nothing from the stream']];
      rows.forEach(([label, sub], i) => s.box(x, 152 + i * 58, w, 46, { label, sub }));
      s.arrow([[x - 6, 175], [6.5 * 7, 175], [6.5 * 7, y + 34]]);
      return 152 + 2 * 58 + 50;
    }
    const x = 478, w = s.W - x, y = 102, end = 436, mid = y + 14;
    s.text(0, 8, 'One stream of 4 million tokens', { anchor: 'start', size: 13.5, weight: 600 });
    s.text(x, 8, 'Asked at every checkpoint', { anchor: 'start', size: 13.5, weight: 600 });
    stream(y, end, 8);
    s.text(0, y + 47, 'six facts hidden', { size: 13, anchor: 'start' });
    s.line([[6.5 * 8, y + 31], [6.5 * 8, y + 37]]);
    s.box(x, mid - 92, w, 46, { label: 'an old fact', sub: 'code for Project Falcon' });
    s.box(x, mid - 23, w, 46, { label: 'a fresh fact', sub: 'given with the question' });
    s.box(x, mid + 46, w, 46, { label: 'general knowledge', sub: 'the capital of France' });
    s.arrow([[x - 6, mid - 69], [6.5 * 8, mid - 69], [6.5 * 8, y - 6]]);
    s.text((52 + x) / 2, mid - 57, 'has to survive the whole stream', { size: 13 });
    s.arrow([[x - 6, mid], [end + 6, mid]]);
    s.box(170, mid + 50, 200, 38, { fill: 'none', dash: true, label: 'learned in training', size: 13, weight: 400 });
    s.arrow([[x - 6, mid + 69], [376, mid + 69]]);
    return mid + 96;
  },
};

/** Made-up heights for the bars of `needle`: the same ones at every build. */
function heights(count: number, low: number, high: number, seed: number) {
  let v = seed;
  return Array.from({ length: count }, () => { v = (v * 16807) % 2147483647; return low + (high - low) * (v / 2147483647) ** 1.4; });
}

export const needle: Drawing = {
  alt: 'Bars show how surprising each token is. In five sentences on repeat all bars are close to zero except those of the hidden fact, so the whole fact is kept. In Wikipedia a name, a date and a place are as surprising as the fact’s first words, and the six digits of the code are as low as any other text. The other names and the fact’s first words are kept, and its digits are crowded out.',
  draw(s) {
    const n = 64, w = s.W / n, from = 34;
    // The fact is measured, in nats (figure "digits" in the post): the words are a surprise, the six digits and the full stop at the end are not.
    const fact = [11.9, 14.5, 6.3, 1.6, 10.3, 11.2, 1.8, 1.9, 2.4, 2.6, 2.6, 2.6, 2.7, 2.8, 2.6].map(nats => nats * 3.4), isFact = (i: number) => i >= from && i < from + fact.length, digits = from + 8;
    // The Surprise cache scores passages, not single words, so what it keeps comes in runs. Both texts have room for the same number of bars.
    const runs: [at: number, length: number, name: string][] = [[5, 5, s.pick('a new name', 'name')], [21, 5, s.pick('a date', 'date')], [55, 5, s.pick('a place', 'place')]];
    const inRun = (i: number) => runs.some(([at, length]) => i >= at && i < at + length);
    const row = (y: number, tall: number, title: string, bars: number[], keep: (i: number) => boolean, verdict: string, since = from) => {
      const base = y + 26 + tall;
      s.text(0, y, title, { anchor: 'start', size: 13.5, weight: 600 });
      bars.forEach((bar, i) => s.box(i * w + 0.75, base - bar, w - 1.5, bar, { fill: keep(i) ? 'amber' : isFact(i) ? 'coral' : 'grey', radius: 0 }));
      s.line([[0, base + 0.5], [s.W, base + 0.5]]);
      s.bracket(since * w, (from + fact.length) * w, base + 10, verdict, { below: true });
      return base;
    };
    const high = heights(n, 34, 52, 3);
    const flat = heights(n, 1, 2.5, 11).map((bar, i) => fact[i - from] ?? bar), busy = heights(n, 2, 16, 29).map((bar, i) => fact[i - from] ?? (inRun(i) ? high[i] : bar));
    const first = row(8, 50, 'Five sentences on repeat', flat, isFact, s.pick('the fact: kept', 'fact: kept'));
    s.text(0, first + 24.5, s.pick('The grass is green. The sky is blue. The sun is…', 'The grass is green…'), { anchor: 'start', size: 12.5, tone: 'soft' });
    const second = row(first + 68, 52, 'Wikipedia', busy, i => inRun(i) || (i >= from && i < digits), s.pick('the digits: crowded out', 'digits: lost'), digits);
    for (const [at, length, name] of runs) s.bracket(at * w, (at + length) * w, second + 10, name, { below: true });
    return second + 54 + s.key(0, second + 54, [['amber', 'most surprising, kept'], ['coral', 'the digits, dropped'], ['grey', 'dropped']]) - 4;
  },
};

export const update: Drawing = {
  alt: 'The text says that Gate Falcon is now red, and the cache keeps that sentence. Later it says that Gate Falcon is now blue, which is not kept. Asked for the colour, the model finds only the first sentence in its cache and answers red.',
  draw(s) {
    // The text is read from the first sentence to the question. Only the first one goes into the cache, so the answer comes from it.
    const time = { keep: 1.2, on: 2.6, second: 3.3, lose: 4.2, later: 5.2, ask: 5.9, find: 6.8, answer: 7.5 };
    if (s.narrow) {
      const w = 210, x = 0, far = 262;
      s.text(0, 8, 'The text', { anchor: 'start', size: 13.5, weight: 600 });
      s.text(far, 8, 'Cache', { size: 13.5, weight: 600 });
      s.box(far - 30, 26, 60, 214, { fill: 'violet' });
      s.lit(s.box(x, 26, w, 46, { fill: 'white', label: 'Gate Falcon is now red', sub: 'the first time: a surprise' }), 0, time.keep);
      s.at(time.keep, () => s.arrow([[w + 4, 49], [far - 24, 49]]));
      s.move([[w + 4, 49], [far - 18, 49]], { at: time.keep, seconds: 0.7 });
      const card = { x: far - 18, y: 36, w: 36, h: 26 };
      s.at(time.keep + 0.6, () => s.box(card.x, card.y, card.w, card.h, { fill: 'amber', label: 'red', size: 13 }));
      send(s, [[w / 2, 76], [w / 2, 104]], time.on, { label: '400 tokens', size: 12.5 });
      s.lit(s.box(x, 110, w, 46, { fill: 'white', label: 'Gate Falcon is now blue', sub: 'nearly the same: no surprise' }), time.second, time.later);
      s.at(time.lose, () => s.mark(far - 41, 133, false));
      send(s, [[w / 2, 160], [w / 2, 188]], time.later, { label: '2k tokens', size: 12.5 });
      s.lit(s.box(x, 194, w, 46, { label: 'What colour is it now?', sub: 'the question' }), time.ask, time.find);
      s.lit(card, time.find, time.answer);
      s.arrow([[far, 244], [far, 268], [w / 2 + 62, 268]]);
      s.move([[far, card.y + card.h + 6], [far, 268], [w / 2 + 62, 268]], { at: time.answer, seconds: 1 });
      s.at(time.answer + 0.9, () => s.box(w / 2 - 56, 252, 112, 32, { fill: 'coral', label: 'answer: red' }), { faint: true });
      return 288;
    }
    const w = 180, gap = (s.W - 3 * w) / 2, h = 48, y = 24, low = 128, [a, b, c] = [0, w + gap, 2 * (w + gap)];
    s.text(0, 8, 'The text', { anchor: 'start', size: 13.5, weight: 600 });
    s.lit(s.box(a, y, w, h, { label: 'Gate Falcon is now red', sub: 'the first time: a surprise' }), 0, time.keep);
    s.lit(s.box(b, y, w, h, { label: 'Gate Falcon is now blue', sub: 'almost the same words' }), time.second, time.later);
    s.lit(s.box(c, y, w, h, { label: 'What colour is it now?', sub: 'the question' }), time.ask, time.find);
    send(s, [[a + w + 4, y + h / 2], [b - 6, y + h / 2]], time.on, { label: '400\ntokens', size: 12.5 });
    send(s, [[b + w + 4, y + h / 2], [c - 6, y + h / 2]], time.later, { label: '2k\ntokens', size: 12.5 });
    s.box(a, low, b + w, 48, { fill: 'violet' });
    s.text(b + w - 14, low + 24, 'the cache', { size: 14, weight: 500, anchor: 'end' });
    const card = { x: a + w / 2 - 36, y: low + 11, w: 72, h: 26 };
    s.at(time.keep, () => {
      s.arrow([[a + w / 2, y + h + 4], [a + w / 2, low - 6]]);
      s.text(a + w / 2 + 10, (y + h + low) / 2, 'kept', { size: 13, anchor: 'start' });
    });
    s.move([[a + w / 2, y + h + 4], [a + w / 2, card.y]], { at: time.keep, seconds: 0.7 });
    s.at(time.keep + 0.6, () => s.box(card.x, card.y, card.w, card.h, { fill: 'amber', label: 'now red', size: 13 }));
    s.at(time.lose, () => {
      s.line([[b + w / 2, y + h + 4], [b + w / 2, y + h + 18]]);
      s.mark(b + w / 2, (y + h + low) / 2 + 2, false);
      s.text(b + w / 2 + 16, (y + h + low) / 2 + 2, 'not kept', { size: 13, anchor: 'start' });
    });
    s.lit(card, time.find, time.answer);
    send(s, [[c + w / 2, y + h + 4], [c + w / 2, low - 6]], time.answer, {}, 1);
    send(s, [[b + w + 6, low + 24], [c - 6, low + 24]], time.answer, {}, 1);
    s.at(time.answer + 0.9, () => s.box(c, low, w, 48, { fill: 'coral', label: 'red', sub: 'wrong: it is blue now' }), { faint: true });
    return low + 52;
  },
};

export const lookup: Drawing = {
  alt: 'The whole text is stored outside the model, cut into about 87,000 pieces of 64 tokens. For a question, a search picks the three best pieces. The model reads those 192 tokens and the question with its 7 MB cache and answers 482913.',
  draw(s) {
    // The question goes to the search, which marks three pieces in the stored text and fetches them. The model reads them and answers.
    const time = { ask: 0.8, look: 1.5, found: 2.4, fetch: 3.3, best: 4.4, read: 5.8, think: 6.4, answer: 7.4 };
    const size = 10, picks = [[3, 1], [9, 4], [6, 7]], piece = (x: number, y: number) => s.cells(x, y, 1, 1, size, 'amber');
    const store = (x: number, y: number) => {
      const text = s.cells(x, y, 12, 9, size, 'white');
      s.at(time.found, () => { for (const [col, row] of picks) piece(x + col * size, y + row * size); });
      return text;
    };
    const bring = ({ x, y }: { x: number; y: number }, way: [x: number, y: number][]) => picks.forEach(([col, row], i) => {
      s.move([[x + (col + 0.5) * size, y + (row + 0.5) * size], ...way], { at: time.fetch + i * 0.15, seconds: 0.8, draw: () => piece(-size / 2, -size / 2) });
    });
    if (s.narrow) {
      const mid = 156;
      s.lit(s.box(mid - 126, 4, 252, 48, { label: 'What is the access code\nfor Project Falcon?', size: 13 }), 0, time.ask);
      send(s, [[mid, 56], [mid, 74]], time.ask);
      s.lit(s.box(0, 80, s.W, 34, { label: 'search' }), time.look - 0.1, time.best);
      send(s, [[60, 118], [60, 144]], time.look, { head: 'both' });
      const text = store(0, 150);
      bring(text, [[60, 144], [60, 118]]);
      s.text(0, text.y + text.h + 16, 'the stored text: 16 MB,\nabout 87,000 pieces', { size: 13, anchor: 'start' });
      send(s, [[mid + 86, 118], [mid + 86, 144]], time.best);
      s.at(time.best + 0.5, () => [0, 1, 2].forEach(i => s.box(mid + 16, 150 + i * 30, 140, 24, { fill: 'amber', label: '64 tokens', size: 13, weight: 400 })), { faint: true });
      s.text(mid + 86, 250, 'the three best', { size: 13 });
      send(s, [[mid + 86, 262], [mid + 86, 296]], time.read);
      s.lit(s.box(mid + 16, 302, 140, 48, { fill: 'violet', label: 'the model', sub: '7 MB cache' }), time.think, time.answer);
      send(s, [[mid + 10, 326], [126, 326]], time.answer);
      s.at(time.answer + 0.5, () => s.box(0, 310, 120, 32, { fill: 'green', label: '482913' }), { faint: true });
      return 354;
    }
    const y = 118;
    s.lit(s.box(158, 4, 382, 32, { label: 'What is the access code for Project Falcon?' }), 0, time.ask);
    const text = store(0, y - 45);
    s.text(0, y + 62, 'the stored text: 16 MB,\nabout 87,000 pieces', { size: 13, anchor: 'start' });
    s.lit(s.box(168, y - 20, 84, 40, { label: 'search' }), time.look - 0.1, time.best);
    send(s, [[210, 40], [210, y - 26]], time.ask);
    send(s, [[162, y], [text.right[0] + 6, y]], time.look, { head: 'both' });
    bring(text, [[text.right[0] + 6, y], [162, y]]);
    send(s, [[256, y], [288, y]], time.best);
    s.at(time.best + 0.5, () => [-1, 0, 1].forEach(i => s.box(294, y - 12 + i * 29, 92, 24, { fill: 'amber', label: '64 tokens', size: 13, weight: 400 })), { faint: true });
    s.text(340, y + 62, 'the three best', { size: 13 });
    send(s, [[390, y], [422, y]], time.read);
    s.lit(s.box(428, y - 26, 112, 52, { fill: 'violet', label: 'the model', sub: '7 MB cache' }), time.think, time.answer);
    send(s, [[484, 40], [484, y - 32]], time.read);
    send(s, [[544, y], [582, y]], time.answer);
    s.at(time.answer + 0.5, () => s.box(588, y - 18, 84, 36, { fill: 'green', label: '482913' }), { faint: true });
    return y + 90;
  },
};
