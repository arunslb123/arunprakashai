import type { Drawing, Sheet } from './kit.ts';

// The drawings of "Anthropic Claude 3: Messages API with Multimodal Input".
// Violet is what you write, green is what Claude writes, dashed is what you never get.

type Field = [name: string, value: string, who?: 'violet' | 'green'];
const REQUEST: Field[] = [
  ['model', 'claude-3-opus-20240229'],
  ['max_tokens', '1000'],
  ['temperature', '0.0'],
  ['system', '“You are an expert travel guide”'],
  ['messages', 'user: “Top places to visit\nin Sydney”', 'violet'],
];
const ANSWER: Field[] = [
  ['role', 'assistant'],
  ['content', '“Here are some of the\ntop places to visit …”', 'green'],
  ['stop_reason', 'why Claude stopped'],
  ['usage', 'tokens read and written'],
];

/** A card with a list of fields. Returns its bottom edge. */
function card(s: Sheet, x: number, y: number, w: number, title: string, fields: Field[], column: number) {
  s.text(x, y + 7, title, { anchor: 'start', size: 12.5, mono: true, weight: 600 });
  const high = (who?: string) => (who ? 56 : 30), top = y + 24, h = fields.reduce((sum, field) => sum + high(field[2]), 0) + 12;
  s.box(x, top, w, h, { fill: 'white' });
  let at = top + 6;
  for (const [name, value, who] of fields) {
    const middle = at + high(who) / 2;
    s.text(x + 12, middle, name, { anchor: 'start', size: 12, mono: true, tone: 'soft' });
    if (who) s.box(x + column - 10, at + 5, w - column, 46, { fill: who });
    s.text(x + column, who ? middle - 8.5 : middle, value, { anchor: 'start', size: 13 });
    at += high(who);
  }
  return top + h;
}

export const call: Drawing = {
  alt: 'The request holds model, max_tokens, temperature, system and messages, with one user message that asks for the top places to visit in Sydney. The message that comes back holds the role assistant, the content with the text of the answer, the stop reason and the token usage.',
  draw(s) {
    if (s.narrow) {
      const bottom = card(s, 0, 2, s.W, 'client.messages.create(…)', REQUEST, 106);
      s.arrow([[s.W / 2, bottom + 8], [s.W / 2, bottom + 36]]);
      return card(s, 0, bottom + 46, s.W, 'message', ANSWER, 106) + 2;
    }
    const left = 322, right = 286, bottom = card(s, 0, 2, left, 'client.messages.create(…)', REQUEST, 106);
    const end = card(s, s.W - right, 2, right, 'message', ANSWER, 106);
    s.arrow([[left + 8, 26 + (end - 26) / 2], [s.W - right - 8, 26 + (end - 26) / 2]]);
    return bottom + 2;
  },
};

type Turn = ['violet' | 'green', string];
const TURNS: Turn[] = [
  ['violet', '“What should I see there?”'],
  ['green', '“The Opera House, …”'],
  ['violet', '“I love outdoor activities”'],
  ['green', 'the second answer'],
  ['violet', 'your third question'],
];

export const memory: Drawing = {
  alt: 'The messages list in three calls. The first call sends one message. The second sends three: the first question and answer again, and a new question. The third sends five: everything so far, and a new question.',
  draw(s) {
    const heads = ['First call', 'Second call', 'Third call'], counts = ['1 message', '3 messages', '5 messages'];
    // Each call takes the whole list along and gets Claude's answer and your next question at its end.
    const start = [0, 1.8, 5.4], last = (i: number) => 2 * i;
    const when = (i: number, row: number) => (i ? start[i] + row * 0.2 + (row >= last(i) - 1 ? 0.4 : 0) + (row === last(i) ? 1 : 0) : 0);
    const message = (i: number, row: number, x: number, y: number, w: number, h: number) => {
      const [fill, label] = TURNS[row], draw = () => s.box(x, y, w, h, { fill, label, size: 13, weight: 400 });
      if (i) s.at(when(i, row), draw, { faint: true }); else draw();
      if (row === last(i)) s.lit({ x, y, w, h }, when(i, row), when(i, row) + 1);
    };
    const again = (i: number, x: number, from: number, to: number, left: boolean) => s.at(when(i, last(i) - 1) + 0.3, () => s.brace(from, to, x, 'sent\nagain', { left, size: 13 }));
    const send = (i: number, points: [number, number][]) => {
      const rows = last(i) - 1, cell = 10;
      s.move(points, { at: start[i] - 0.8, seconds: 0.8, draw: () => s.cells(-16, (-rows * cell) / 2, 1, rows, [32, cell], (_, row) => TURNS[row][0]) });
    };
    if (s.narrow) {
      const w = 252, h = 28, step = 33;
      let y = 0;
      heads.forEach((head, i) => {
        s.text(0, y + 8, head, { anchor: 'start', size: 13.5, weight: 600 });
        s.text(w, y + 8, counts[i], { anchor: 'end', size: 13, tone: 'soft' });
        const top = y + 24;
        for (let row = 0; row <= last(i); row++) message(i, row, 0, top + row * step, w, h);
        if (i) again(i, w + 11, top, top + (last(i) - 1) * step + h, false);
        if (i) send(i, [[w / 2, y - 14], [w / 2, top - 8]]);
        y = top + (last(i) + 1) * step + 20;
      });
      s.key(0, y, [['violet', 'you'], ['green', 'Claude']]);
      return y + 12;
    }
    const w = 176, gap = (s.W - 3 * w) / 2, h = 34, step = 41, top = 46;
    heads.forEach((head, i) => {
      const x = i * (w + gap);
      s.text(x, 8, head, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(x, 27, counts[i], { anchor: 'start', size: 13, tone: 'soft' });
      for (let row = 0; row <= last(i); row++) message(i, row, x, top + row * step, w, h);
      if (i) again(i, x - 11, top, top + (last(i) - 1) * step + h, true);
      const middle = top + (last(i - 1) * step + h) / 2;
      if (i) send(i, [[x - gap + 16, middle], [x - 16, middle]]);
    });
    const bottom = top + 4 * step + h;
    s.key(0, bottom - 7, [['violet', 'you'], ['green', 'Claude']]);
    return bottom + 2;
  },
};

export const stops: Drawing = {
  alt: 'Three answers that are numbered lists. The first ends on its own after ten points, and stop_reason is end_turn. With max_tokens=100 the answer is cut in the middle of the second point, and stop_reason is max_tokens. With stop_sequences set to 5. it ends after the fourth point, and stop_reason is stop_sequence.',
  draw(s) {
    const rows: [setting: string, full: number, next: string, reason: string][] = [
      ['max_tokens=1000', 10, '', '"end_turn"'],
      ['max_tokens=100', 1, 'cut after “covers the”', '"max_tokens"'],
      ['stop_sequences=["5."]', 4, 'cut before “5.”', '"stop_sequence"'],
    ];
    const size = 26, gap = 5, pitch = s.pick(size + gap, 28.6), left = s.pick(188, 0), right = 540;
    const step = s.pick(50, 100), top = s.pick(30, 0), mono = { anchor: 'start', size: 12.5, mono: true } as const;
    if (!s.narrow) {
      s.text(0, 8, 'You set', { anchor: 'start', size: 13.5, weight: 600 });
      s.text(left, 8, 'You get', { anchor: 'start', size: 13.5, weight: 600 });
      s.text(right, 8, 'stop_reason', { ...mono, weight: 600 });
    }
    // One answer after the other is written at the same pace, until something stops it. The first point is there from the start.
    const start = [-0.25, 3.5, 5.6];
    rows.forEach(([setting, full, next, reason], row) => {
      const y = top + row * step, line = s.pick(y, y + 24), when = (i: number) => start[row] + i * 0.25, stop = when(full) + 0.3;
      s.text(0, s.pick(y + size / 2, y + 8), setting, mono);
      for (let i = 0; i < full; i++) s.at(when(i), () => s.box(left + i * pitch, line, size, size, { fill: 'green', label: String(i + 1), size: 12.5 }));
      if (next) {
        const x = left + full * pitch;
        s.at(stop, () => s.box(x, line, size, size, { fill: 'none', dash: true }));
        if (full === 1) s.at(when(1), () => s.box(x, line, size * 0.6, size, { fill: 'green' }));
        s.at(stop, () => s.text(x + size + 10, line + size / 2, next, { anchor: 'start', size: 13, tone: 'soft' }));
      }
      s.at(stop + 0.4, () => s.text(s.pick(right, 0), s.pick(y + size / 2, line + size + 16), s.pick(reason, `stop_reason: ${reason}`), { ...mono, tone: s.pick('ink', 'soft') }));
    });
    return top + 2 * step + s.pick(size, 24 + size + 24) + 2;
  },
};

// Made-up odds for the word after "Experience the". The first three words are from the slogans in the post.
const WORDS = ['iconic', 'heart', 'harmony', 'beauty', 'magic'], ODDS = [50, 20, 15, 10, 5];
const cooler = (temperature: number) => { const raw = ODDS.map(odd => odd ** (1 / temperature)), sum = raw.reduce((a, b) => a + b); return raw.map(value => (100 * value) / sum); };

export const sampling: Drawing = {
  alt: 'Bars for the odds of five words that could follow “Experience the”: iconic 50, heart 20, harmony 15, beauty 10 and magic 5 percent. A temperature of 0.5 raises iconic to 77 percent and lowers the rest. top_p=0.6 keeps only iconic and heart. top_k=3 keeps iconic, heart and harmony.',
  draw(s) {
    const panels: [title: string, note: string, odds: number[], keep: number][] = [
      ['temperature=1.0', s.pick('the odds as they are', 'as they are'), ODDS, 5],
      ['temperature=0.5', 'likely words gain', cooler(0.5), 5],
      ['top_p=0.6', s.pick('stops at a sum of 60%', 'a sum of 60%'), ODDS, 2],
      ['top_k=3', s.pick('keeps three words', 'three words'), ODDS, 3],
    ];
    const h = 18, step = 26, label = s.pick(76, 64), across = s.pick(4, 2), w = (s.W - label) / across, scale = s.pick(1.3, 0.9), tall = 210;
    panels.forEach(([title, note, odds, keep], panel) => {
      const x = label + (panel % across) * w, y = Math.floor(panel / across) * tall;
      s.text(x, y + 8, title, { anchor: 'start', size: 12.5, mono: true, weight: 600 });
      s.text(x, y + 28, note, { anchor: 'start', size: 13, tone: 'soft' });
      odds.forEach((odd, i) => {
        const at = y + 48 + i * step, kept = i < keep;
        if (panel % across === 0) s.text(0, at + h / 2, WORDS[i], { anchor: 'start', size: 13 });
        s.box(x, at, odd * scale, h, { fill: kept ? 'green' : 'none', dash: !kept });
        s.text(x + odd * scale + 7, at + h / 2, kept ? `${Math.round(odd)}%` : 'out', { anchor: 'start', size: 12.5, tone: 'soft' });
      });
    });
    return s.pick(0, tall) + 48 + 4 * step + h + 2;
  },
};
