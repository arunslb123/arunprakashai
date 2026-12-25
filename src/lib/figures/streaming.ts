import { measure, type Drawing, type Sheet } from './kit.ts';

// The drawings of "Anthropic Claude 3: Messages API with Streaming".
// Green is text that Claude wrote, white is everything else the stream carries, violet is your code.

/** One of the ten places in the answer, as a small numbered box. */
const place = (s: Sheet, x: number, y: number, size: number, i: number) => s.box(x, y, size, size, { fill: 'green', label: String(i + 1), size: 12.5, weight: 500 });

export const wait: Drawing = {
  alt: 'Two rows. With messages.create the screen stays empty for about 22 seconds, and then all ten places arrive at once. With messages.stream the ten places appear one after another while Claude writes them.',
  draw(s) {
    const size = s.pick(26, 22), gap = 4, cols = s.pick(5, 5), grid = cols * size + (cols - 1) * gap, start = s.W - grid, h = 2 * size + gap;
    const head = (y: number, name: string, note: string) => {
      s.text(0, y, name, { anchor: 'start', size: 13, mono: true, weight: 600 });
      s.text(s.pick(180, 0), s.pick(y, y + 19), note, { anchor: 'start', size: 13, tone: 'soft' });
    };
    head(8, 'messages.create()', 'the whole answer in one go');
    let y = s.pick(30, 44);
    s.box(0, y, start - 10, h, { fill: 'none', dash: true, label: s.pick('an empty screen for about 22 seconds', 'an empty screen\nfor about 22 seconds'), size: 13, weight: 400 });
    // One second here stands for about four in the real run.
    const first = s.pick(66, 28), step = (s.W - size - first) / 9, when = (x: number) => ((x + size) / s.W) * 5.5;
    s.at(5.5, () => { for (let i = 0; i < 10; i++) place(s, start + (i % cols) * (size + gap), y + Math.floor(i / cols) * (size + gap), size, i); });
    y += h + s.pick(40, 38);
    head(y, 'messages.stream()', 'each piece as Claude writes it');
    y += s.pick(22, 36);
    for (let i = 0; i < 10; i++) s.at(when(first + i * step), () => place(s, first + i * step, y, size, i));
    s.move([[0, y + size + 12], [s.W, y + size + 12]], { at: 0, seconds: 5.5, even: true });
    s.arrow([[0, y + size + 12], [s.W, y + size + 12]]);
    s.text(0, y + size + 28, 'you ask', { anchor: 'start', size: 12.5, tone: 'soft' });
    s.text(s.W, y + size + 28, 'time', { anchor: 'end', size: 12.5, tone: 'soft' });
    if (!s.narrow) s.text(first, y + size + 28, 'you can start reading', { size: 12.5, tone: 'soft', anchor: 'start' });
    return y + size + 38;
  },
};

type Row = { name: string; note: string; inside?: boolean; text?: boolean };
const EVENTS: Row[] = [
  { name: 'message_start', note: 'a message with nothing in it yet' },
  { name: 'content_block_start', note: 'block 0 opens, and it is text', inside: true },
  { name: 'content_block_delta', note: '“Here are”', inside: true, text: true },
  { name: 'content_block_delta', note: '“ some of the top”', inside: true, text: true },
  { name: 'content_block_delta', note: '“ places to visit” … and many more', inside: true, text: true },
  { name: 'content_block_stop', note: 'block 0 is complete', inside: true },
  { name: 'message_delta', note: 'why Claude stopped, and the token count' },
  { name: 'message_stop', note: 'nothing more will come' },
];

export const events: Drawing = {
  alt: 'The events of one streamed answer, from top to bottom: message_start, content_block_start, many content_block_delta events that carry the text, content_block_stop, message_delta and message_stop. text_stream passes only the text of the delta events to your loop.',
  draw(s) {
    const indent = s.pick(22, 18), w = s.pick(198, s.W), h = s.pick(28, 46), step = s.pick(38, 54);
    // The events come in one by one, and the first is there from the start. After each delta its text goes on to text_stream.
    const when = [-0.4, 0.9, 1.8, 3.2, 4.5, 5.8, 6.6, 7.4];
    EVENTS.forEach((row, i) => {
      const x = row.inside ? indent : 0, y = 2 + i * step;
      s.at(when[i], () => s.box(x, y, w - x, h, { fill: row.text ? 'green' : 'white' }), { faint: true });
      s.at(when[i], () => {
        s.text(x + 11, s.pick(y + h / 2, y + 15), row.name, { anchor: 'start', size: 12.5, mono: true });
        s.text(s.pick(w + 16, x + 11), s.pick(y + h / 2, y + 32), row.note, { anchor: 'start', size: 13, tone: row.text ? 'ink' : 'soft' });
      });
    });
    const at = (i: number) => 2 + i * step;
    const pass = (i: number, points: [number, number][], into: { x: number; y: number; w: number; h: number }) => {
      s.move(points, { at: when[i] + 0.35, seconds: 0.7 });
      s.lit(into, when[i] + 0.95, when[i] + 1.3);
    };
    s.line([[8, at(1)], [8, at(5) + h]], { tone: 'soft' });
    const bottom = at(7) + h;
    if (s.narrow) {
      s.key(0, bottom + 20, [['green', 'the only part text_stream gives you']]);
      for (const i of [2, 3, 4]) pass(i, [[indent, at(i) + h / 2], [8, at(i) + h / 2], [8, bottom + 16]], { x: 0, y: bottom + 14.5, w: 11, h: 11 });
      return bottom + 30;
    }
    const left = 524, top = at(2), end = at(4) + h;
    const stream = s.box(left, top, s.W - left, end - top, { fill: 'violet' });
    s.text((left + s.W) / 2, (top + end) / 2 - 18, 'text_stream', { size: 13, mono: true, weight: 600 });
    s.text((left + s.W) / 2, (top + end) / 2 + 4, 'your loop prints\nthe text alone', { size: 13 });
    for (const i of [2, 3, 4]) {
      const points: [number, number][] = [[w + 28 + measure(EVENTS[i].note, 13), at(i) + h / 2], [left - 6, at(i) + h / 2]];
      s.at(when[i], () => s.arrow(points));
      pass(i, points, stream);
    }
    return bottom + 2;
  },
};

export const build: Drawing = {
  alt: 'The message at four moments. After message_start its content is an empty list and stop_reason is None. While the deltas arrive the text grows. After content_block_stop the text is complete. After message_delta stop_reason is end_turn.',
  draw(s) {
    const states: [after: string, full: number, text: string, reason: string][] = [
      ['message_start', 0, 'empty', 'None'],
      ['content_block_delta', 0.4, 'Here are some …', 'None'],
      ['content_block_stop', 1, 'the whole answer', 'None'],
      ['message_delta', 1, 'the whole answer', '"end_turn"'],
    ];
    const mono = { size: 12, mono: true };
    if (s.narrow) {
      const step = 112;
      states.forEach(([after, full, text, reason], i) => {
        const y = i * step;
        s.text(0, y + 8, 'after', { anchor: 'start', size: 12.5, tone: 'soft' });
        s.text(34, y + 8, after, { anchor: 'start', ...mono, weight: 600 });
        s.box(0, y + 22, 312, 66, { fill: 'white' });
        s.text(12, y + 38, 'content', { anchor: 'start', ...mono, tone: 'soft' });
        s.text(196, y + 38, 'stop_reason', { anchor: 'start', ...mono, tone: 'soft' });
        const box = { x: 12, y: y + 50, w: 164, h: 28 };
        s.box(box.x, box.y, box.w, box.h, { fill: 'none', dash: true });
        if (full) s.box(box.x, box.y, box.w * (full < 1 ? 0.68 : 1), box.h, { fill: 'green' });
        s.text(box.x + 8, box.y + box.h / 2, text, { anchor: 'start', size: 13, tone: full ? 'ink' : 'soft' });
        s.text(196, box.y + box.h / 2, reason, { anchor: 'start', ...mono, size: 12.5 });
      });
      return 3 * step + 90;
    }
    const w = 150, gap = (s.W - 4 * w) / 3, top = 40, h = 128;
    states.forEach(([after, full, text, reason], i) => {
      const x = i * (w + gap);
      s.text(x, 8, 'after', { anchor: 'start', size: 12.5, tone: 'soft' });
      s.text(x, 26, after, { anchor: 'start', ...mono, weight: 600 });
      s.box(x, top, w, h, { fill: 'white' });
      s.text(x + 12, top + 18, 'content', { anchor: 'start', ...mono, tone: 'soft' });
      s.box(x + 12, top + 30, w - 24, 30, { fill: 'none', dash: true });
      if (full) s.box(x + 12, top + 30, (w - 24) * (full < 1 ? 0.86 : 1), 30, { fill: 'green' });
      s.text(x + 20, top + 45, text, { anchor: 'start', size: 13, tone: full ? 'ink' : 'soft' });
      s.text(x + 12, top + 84, 'stop_reason', { anchor: 'start', ...mono, tone: 'soft' });
      s.text(x + 12, top + 105, reason, { anchor: 'start', ...mono, size: 12.5 });
      if (i < 3) s.arrow([[x + w + 5, top + h / 2], [x + w + gap - 5, top + h / 2]]);
    });
    return top + h + 2;
  },
};
