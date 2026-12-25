import type { Drawing, Fill } from './kit.ts';

// The drawings of "OpenAI Chat Completions vs Assistants API".
// Amber is the assistant or the model, blue the thread, green a right answer and coral a wrong one.

export const memory: Drawing = {
  alt: 'With Chat Completions, the question about the capital of Japan and the question about “that city” are two separate requests, and the model doesn’t know which city is meant. With the Assistants API, all four messages stand in one thread, so the assistant knows what “the previous input” is.',
  draw(s) {
    const half = 312, w = 256, h = 34;
    const ask = (x: number, y: number, label: string) => s.box(x, y, w, h, { label, size: 13, weight: 400 });
    const reply = (x: number, y: number, label: string, fill: Fill) => s.box(x + half - w, y, w, h, { fill, label, size: 13, weight: 400 });
    s.text(0, 8, 'Chat Completions: two requests', { anchor: 'start', size: 13.5, weight: 600 });
    ask(0, 26, 'What’s the capital of Japan');
    reply(0, 68, 'The capital of Japan is Tokyo.', 'green');
    s.rule(123, 0, 88);
    s.rule(123, half - 88, half);
    s.text(half / 2, 123, 'nothing is kept', { size: 13, tone: 'soft' });
    ask(0, 144, 'Tell me something about that city');
    reply(0, 186, 'You didn’t specify which city', 'coral');
    const x = s.pick(360, 0), y = s.pick(8, 262), step = s.pick(160 / 3, 50), at = (i: number) => y + 18 + i * step;
    s.text(x, y, 'Assistants API: one thread', { anchor: 'start', size: 13.5, weight: 600 });
    ask(x, at(0), 'reverse the string openaichatgpt');
    reply(x, at(1), 'tpgtahcianepo', 'green');
    ask(x, at(2), 'make the previous input as uppercase …');
    reply(x, at(3), 'TPGTAHCIANEPO, 13 characters', 'green');
    for (let i = 0; i < 3; i++) s.line([[x + half / 2, at(i) + h + 3], [x + half / 2, at(i + 1) - 3]]);
    return at(3) + h + 2;
  },
};

export const letters: Drawing = {
  alt: 'The string openaichatgpt, its true reverse tpgtahcianepo with 13 letters, and the model’s answer tpgtaahcianepo with 14 letters. The model wrote the letter a twice in a row.',
  draw(s) {
    const size = s.pick(30, 22), from = s.pick(226, 0), step = s.pick(50, 62);
    const rows: [string, string][] = [['The string', 'openaichatgpt'], ['Reversed by Python', 'tpgta hcianepo'], ['Reversed by the model', 'tpgtaahcianepo']];
    rows.forEach(([name, word], i) => {
      const y = i * step + s.pick(2, 22), letters = [...word];
      s.text(0, s.pick(y + size / 2, y - 13), name, { anchor: 'start', size: 13.5, weight: i === 2 ? 600 : 400 });
      s.cells(from, y, letters.length, 1, size, col => (letters[col] === ' ' ? false : i === 2 && col === 5 ? 'coral' : i === 1 ? 'green' : 'white'));
      letters.forEach((letter, col) => { if (letter !== ' ') s.text(from + (col + 0.5) * size, y + size / 2, letter, { mono: true, size: 14 }); });
    });
    const y = 2 * step + s.pick(2, 22) + size, x = from + 5.5 * size;
    s.arrow([[x, y + 22], [x, y + 6]]);
    s.text(x, y + 33, 'one “a” too many', { size: 13 });
    return y + 42;
  },
};

export const parts: Drawing = {
  alt: 'The assistant Python Tutor and the thread are made separately. A run takes the id of each. Its status goes from queued to in_progress to completed, and the reply is added to the thread as a new message.',
  draw(s) {
    const states = ['queued', 'in_progress', 'completed'];
    // Both ids go into the run together, it goes through its states, and its reply lands in the thread.
    const go = (points: [number, number][], at: number, seconds: number, label?: string) => { s.arrow(points, { label }); s.move(points, { at, seconds }); };
    const work = [[1.4, 2.2], [2.4, 3.8], [4, 4.8]], reply = 4.8, landed = 6.2;
    if (s.narrow) {
      const w = 146, right = s.W - w;
      s.lit(s.box(0, 2, w, 50, { fill: 'amber', label: 'assistant', sub: 'Python Tutor' }), 0, 0.6);
      const thread = s.box(right, 2, w, 50, { fill: 'blue', label: 'thread', sub: 'our messages' });
      s.lit(thread, 0, 0.6);
      s.lit(thread, landed, landed + 1);
      go([[w / 2, 57], [w / 2, 88]], 0.6, 0.8);
      go([[right + w / 2, 57], [right + w / 2, 88]], 0.6, 0.8);
      s.text(w / 2 - 8, 72, 'its id', { size: 13, anchor: 'end' });
      s.text(right + w / 2 + 8, 72, 'its id', { size: 13, anchor: 'start' });
      s.box(0, 94, s.W, 90, { fill: 'white' });
      s.text(s.W / 2, 114, 'run', { weight: 500 });
      states.forEach((state, i) => {
        const x = 12 + i * 102;
        s.lit(s.box(x, 134, 84, 34, { fill: i === 2 ? 'green' : 'grey', label: state, size: 12.5, weight: 400 }), work[i][0], work[i][1]);
        if (i < 2) s.arrow([[x + 87, 151], [x + 98, 151]]);
      });
      go([[s.W / 2, 189], [s.W / 2, 210]], reply, 0.6);
      s.at(reply + 0.5, () => s.box(s.W / 2 - 90, 216, 180, 48, { fill: 'green', label: 'the reply', sub: 'added to the thread' }), { faint: true });
      return 266;
    }
    const w = 176, run = 304, wide = s.W - run, top = 2, low = 112, h = 52;
    s.lit(s.box(0, top, w, h, { fill: 'amber', label: 'assistant', sub: 'Python Tutor' }), 0, 0.6);
    const thread = s.box(0, low, w, h, { fill: 'blue', label: 'thread', sub: 'our messages, in order' });
    s.lit(thread, 0, 0.6);
    s.lit(thread, landed, landed + 1);
    go([[w + 6, top + h / 2], [run - 6, top + h / 2]], 0.6, 0.8, 'assistant_id');
    go([[w + 6, low + h / 2], [run - 6, low + h / 2]], 0.6, 0.8, 'thread_id');
    s.box(run, top, wide, low + h - top, { fill: 'white' });
    s.text(run + wide / 2, top + 30, 'run', { weight: 500 });
    s.text(run + wide / 2, top + 50, 'one assistant at work on one thread', { size: 12.5, tone: 'soft' });
    states.forEach((state, i) => {
      const x = run + 18 + i * 118;
      s.lit(s.box(x, 86, 96, 40, { fill: i === 2 ? 'green' : 'grey', label: state, size: 13, weight: 400 }), work[i][0], work[i][1]);
      if (i < 2) s.arrow([[x + 100, 106], [x + 113, 106]]);
    });
    const y = 208, out = run + 18 + 2 * 118 + 48;
    go([[out, 131], [out, y], [w / 2, y], [w / 2, low + h + 6]], reply, landed - reply);
    s.text(run / 2 + 44 + w / 2, y - 14, 'the reply becomes a new message', { size: 13 });
    return y + 4;
  },
};
