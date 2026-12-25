import type { Drawing, Fill } from './kit.ts';

// The drawings of "Function Calling in the OpenAI Assistants API". Violet is your turn, amber is the model at
// work, green is an answer.

export const parts: Drawing = {
  alt: 'The assistant Python Tutor on one side and a thread of four messages on the other. Run 1 reads the question about loops and adds its answer. Run 2 reads the question about the reversed string and adds its answer.',
  draw(s) {
    const messages: [Fill, string][] = [
      ['violet', s.pick('what are different loops in python?', 'what are different loops\nin python?')],
      ['green', s.pick('In Python, there are two primary types of loops…', 'In Python, there are two\nprimary types of loops…')],
      ['violet', s.pick('what’s the reverse of the string openaichatgpt?', 'what’s the reverse of the\nstring openaichatgpt?')],
      ['green', s.pick('The reverse of the string … is “tpgtahcianepo”.', 'The reverse of the string\n… is “tpgtahcianepo”.')],
    ];
    const h = s.pick(38, 44), step = s.pick(50, 54), size = s.pick(13.5, 12.5), [xr, wr, xm] = s.pick([190, 96, 348], [24, 74, 138]);
    const top = s.pick(24, 106), head = (x: number, y: number, name: string) => s.text(x, y, name, { anchor: 'start', size: 13, tone: 'soft' });
    head(0, 8, 'the assistant'); head(xr, top - 16, 'two runs'); head(xm, top - 16, 'one thread');
    const tall = 3 * step + h;
    if (s.narrow) s.box(0, 22, s.W, 46, { fill: 'amber', label: 'Python Tutor', sub: 'gpt-4-1106-preview, with reverse_string' });
    else s.box(0, top, 138, tall, { fill: 'amber', label: 'Python Tutor', sub: 'gpt-4-1106-preview\nwith reverse_string' });
    messages.forEach(([fill, label], i) => {
      const y = top + i * step, mid = y + h / 2, asks = i % 2 === 0;
      s.box(xm, y, s.W - xm, h, { fill, label, size, weight: 400 });
      if (asks) {
        const run = s.box(xr, y, wr, step + h, { label: `run ${i / 2 + 1}` });
        if (s.narrow) s.arrow([[8, 72], [8, run.left[1]], [xr - 5, run.left[1]]]);
        else s.arrow([[142, run.left[1]], [xr - 6, run.left[1]]]);
        s.arrow([[xm - 5, mid], [xr + wr + 6, mid]], { label: s.pick('reads', undefined) });
      } else s.arrow([[xr + wr + 5, mid], [xm - 6, mid]], { label: s.pick('adds', undefined) });
    });
    return top + tall + 2;
  },
};

export const states: Drawing = {
  alt: 'A run starts as queued and goes to in_progress. From there it ends as completed, or it stops at requires_action. Then your code runs the function and submits the output, and the run is queued again. Without an output it expires after about ten minutes.',
  draw(s) {
    const w = s.pick(144, 132), h = 48, size = s.pick(14, 13.5);
    const at = (col: number, row: number): [number, number] => s.narrow ? [col ? s.W - w : 0, 1 + row * 98] : [col * (s.W - w) / 2, 40 + row * 122];
    // One run that asks for the function once. It waits at requires_action until our result is there.
    const lit: Record<string, [from: number, to: number][]> = { queued: [[0, 0.7], [5.4, 5.9]], in_progress: [[1.3, 2], [6.5, 7.1]], requires_action: [[2.6, 5.4]], 'your code': [[4, 4.8]], completed: [[7.7, 8.7]] };
    const starts = [0.7, 5.9], asks = [2], calls = [3.4], submits = [4.8], ends = [7.1];
    const state = (col: number, row: number, fill: Fill, label: string, sub: string) => {
      const box = s.box(...at(col, row), w, h, { fill, label, sub, size });
      for (const [from, to] of lit[label] ?? []) s.lit(box, from, to);
      return box;
    };
    const go = (points: [number, number][], times: number[]) => {
      s.arrow(points);
      for (const time of times) s.move(points, { at: time, seconds: 0.6 });
    };
    if (s.narrow) {
      const done = state(1, 0, 'green', 'completed', 'the reply is there');
      const queued = state(0, 1, 'white', 'queued', 'waits its turn');
      const busy = state(1, 1, 'amber', 'in_progress', 'the model works');
      const code = state(0, 2, 'violet', 'your code', 'reverse_string');
      const waits = state(1, 2, 'violet', 'requires_action', 'waits for you');
      const late = state(1, 3, 'coral', 'expired', 'the run is over');
      s.text(w / 2, 25, 'runs.create', { size: 13, mono: true });
      s.arrow([[w / 2, 38], [w / 2, queued.y - 6]]);
      go([[queued.right[0] + 5, queued.right[1]], [busy.x - 6, busy.left[1]]], starts);
      go([[busy.top[0], busy.y - 5], [busy.top[0], done.y + h + 6]], ends);
      go([[busy.top[0], busy.y + h + 5], [busy.top[0], waits.y - 6]], asks);
      s.text(busy.top[0] - 10, busy.y + h + 25, 'function call', { size: 12.5, anchor: 'end' });
      go([[waits.x - 5, waits.left[1]], [code.right[0] + 6, code.right[1]]], calls);
      go([[code.top[0], code.y - 5], [code.top[0], queued.y + h + 6]], submits);
      s.text(code.top[0] + 10, queued.y + h + 25, 'result', { size: 12.5, anchor: 'start' });
      s.arrow([[waits.bottom[0], waits.y + h + 5], [waits.bottom[0], late.y - 6]]);
      s.text(waits.bottom[0] - 10, waits.y + h + 25, 'no result in 10 minutes', { size: 12.5, anchor: 'end' });
      return late.y + h + 2;
    }
    const queued = state(0, 0, 'white', 'queued', 'waits its turn');
    const busy = state(1, 0, 'amber', 'in_progress', 'the model works');
    const done = state(2, 0, 'green', 'completed', 'the reply is there');
    const code = state(0, 1, 'violet', 'your code', 'runs reverse_string');
    const waits = state(1, 1, 'violet', 'requires_action', 'waits for you');
    const late = state(2, 1, 'coral', 'expired', 'the run is over');
    s.text(queued.top[0], 8, 'runs.create', { size: 13, mono: true });
    s.arrow([[queued.top[0], 19], [queued.top[0], queued.y - 6]]);
    s.arrow([[done.top[0], done.y - 5], [done.top[0], 20]]);
    s.text(done.top[0], 8, 'messages.list', { size: 13, mono: true });
    go([[queued.right[0] + 5, queued.right[1]], [busy.x - 6, busy.left[1]]], starts);
    go([[busy.right[0] + 5, busy.right[1]], [done.x - 6, done.left[1]]], ends);
    go([[busy.bottom[0], busy.y + h + 5], [busy.bottom[0], waits.y - 6]], asks);
    s.text(busy.bottom[0] + 11, busy.y + h + 37, 'the model asks for a function', { size: 13, anchor: 'start' });
    go([[waits.x - 5, waits.left[1]], [code.right[0] + 6, code.right[1]]], calls);
    go([[code.top[0], code.y - 5], [code.top[0], queued.y + h + 6]], submits);
    s.text(code.top[0] + 11, queued.y + h + 37, 'submit_tool_outputs', { size: 13, anchor: 'start', mono: true });
    s.arrow([[waits.right[0] + 5, waits.right[1]], [late.x - 6, late.left[1]]], { label: 'after 10 minutes' });
    return late.y + h + 2;
  },
};

export const handover: Drawing = {
  alt: 'The required action has an id, a function name and arguments. The name finds the function in available_functions, the arguments go into it, and its result becomes the output. The id goes into the tool outputs as tool_call_id.',
  draw(s) {
    const h = 46, size = 13.5;
    // The name and the arguments go into the function. The id waits until there is a result, and then goes with it.
    const go = (points: [number, number][], at: number, seconds = 0.7) => { s.arrow(points); s.move(points, { at, seconds }); };
    const arrives = (at: number, x: number, y: number, w: number, fill: Fill, label: string, sub: string) =>
      s.at(at, () => s.lit(s.box(x, y, w, h, { fill, label, sub, size }), 5.4, 6.2), { faint: true });
    const output = (x: number, y: number, w: number) => arrives(2.9, x, y, w, 'green', '"tpgtahcianepo"', 'output');
    const id = (x: number, y: number, w: number) => arrives(4.9, x, y, w, 'amber', 'call_aQzO…', 'tool_call_id');
    if (s.narrow) {
      const w = 200, x = 216, wide = s.W - x, y = 25;
      s.bracket(0, s.W, 21, 'run.required_action');
      s.lit(s.box(0, y + 8, w, h, { fill: 'amber', label: 'reverse_string', sub: 'function.name', size }), 0, 0.6);
      s.lit(s.box(0, y + 8 + h, w, h, { fill: 'amber', label: '{"string":"openaichatgpt"}', sub: 'function.arguments', size }), 0, 0.6);
      s.lit(s.box(x, y + 8, wide, 2 * h, { fill: 'amber', label: 'call_aQzO…', sub: 'id', size }), 3.4, 4);
      const mid = y + 8 + 2 * h + 28, low = mid + h + 28;
      go([[w / 2, mid - 23], [w / 2, mid - 6]], 0.6);
      s.lit(s.box(0, mid, w, h, { fill: 'violet', label: 'reverse_string', sub: 'from available_functions', size }), 1.3, 2.3);
      go([[w / 2, mid + h + 5], [w / 2, low - 6]], 2.3);
      output(0, low, w);
      go([[x + wide / 2, mid - 23], [x + wide / 2, low - 6]], 4, 1);
      id(x, low, wide);
      s.bracket(0, s.W, low + h + 10, 'tool_outputs', { below: true });
      return low + h + 34;
    }
    const step = 56, w = 216, x2 = 276, w2 = 172, x3 = s.W - 164, top = 24;
    for (const [x, name] of [[0, 'run.required_action'], [x2, 'your code'], [x3, 'tool_outputs']] as const) s.text(x, 8, name, { anchor: 'start', size, weight: 600 });
    const left = [['call_aQzO…', 'id'], ['reverse_string', 'function.name'], ['{"string":"openaichatgpt"}', 'function.arguments']].map(([label, sub], i) =>
      s.box(0, top + i * step, w, h, { fill: 'amber', label, sub, size }));
    left.forEach((field, i) => s.lit(field, i ? 0 : 3.4, i ? 0.6 : 4));
    const run = s.box(x2, top + step, w2, step + h, { fill: 'violet', label: 'reverse_string', sub: 'found by its name in\navailable_functions', size });
    s.lit(run, 1.3, 2.3);
    for (const field of left.slice(1)) go([[w + 5, field.right[1]], [x2 - 6, field.right[1]]], 0.6);
    go([[w + 5, left[0].right[1]], [x3 - 6, left[0].right[1]]], 4, 1);
    id(x3, top, 164);
    output(x3, run.left[1] - h / 2, 164);
    go([[x2 + w2 + 5, run.right[1]], [x3 - 6, run.right[1]]], 2.3);
    return top + 2 * step + h + 2;
  },
};

export const polls: Drawing = {
  alt: 'What the loop printed. In run 1, in_progress 13 times and then completed. In run 2, in_progress twice and then requires_action. Your code runs reverse_string and submits the output, and the loop prints in_progress and completed.',
  draw(s) {
    const gap = 3, w = (s.W + gap) / 14 - gap, h = 44;
    // One look after another, a quarter of a second for the two seconds of sleep. The looks stop while our function runs.
    let time = 0.3;
    const row = (y: number, title: string, note: string, cells: (Fill | 'code')[]) => {
      s.text(0, y, title, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(0, y + 18, note, { anchor: 'start', size: 13, tone: 'soft' });
      const top = y + 34;
      let x = 0;
      for (const cell of cells) {
        if (cell === 'code') {
          const end = x + s.pick(5, 9) * (w + gap), mid = top + h / 2, from = x + 19, to = end - 22;
          s.at(time + 0.4, () => {
            s.arrow([[x + 1, mid], [from - 5, mid]]);
            s.lit(s.box(from, top, to - from, h, { fill: 'violet', label: 'reverse_string', sub: 'submit_tool_outputs', size: 13.5 }), time + 0.6, time + 2);
          }, { faint: true });
          s.at(time + 2, () => s.arrow([[to + 4, mid], [end - 5, mid]]), { faint: true });
          x = end; time += 2.4;
        } else { s.at(time, () => s.box(x, top, w, h, { fill: cell, radius: 1 }), { faint: true }); x += w + gap; time += 0.25; }
      }
      time += 0.7;
      return top + h;
    };
    let y = row(8, 'Run 1: the question about loops', 'the run took 32 seconds and asked for nothing', [...Array.from({ length: 13 }, () => 'amber' as const), 'green']);
    y = row(y + 34, 'Run 2: the reversed string', 'the run stopped for our function', ['amber', 'amber', 'violet', 'code', 'amber', 'green']);
    return y + 32 + s.key(0, y + 32, [['amber', 'in_progress'], ['violet', 'requires_action'], ['green', 'completed']], { gap: s.pick(20, 14) }) - 4;
  },
};
