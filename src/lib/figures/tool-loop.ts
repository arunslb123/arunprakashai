import type { Area, Drawing, Point, Sheet } from './kit.ts';

// The drawing of "Building a Smart Stock Market Analyzer with Anthropic Claude 3.5": the loop around the Messages API,
// with the get_weather tool from the post's own reference card. Violet is your code, amber is Claude.

// It starts with one message and goes round once. The second time Claude stops with end_turn, and the answer comes out.
// These are the seconds when the two messages are added to the list, and when the answer is there.
const ADDED = 5.3, OUT = 8.6;

/** The list of messages after one trip round the loop. Returns the y under it. */
function messages(s: Sheet, x: number, y: number, w: number) {
  const id = 'toolu_01A0…', h = 44, gap = 6;
  const cards = [
    ['white', 'user', 'What’s the weather in San Francisco?'],
    ['amber', 'assistant: tool_use', `get_weather, id ${id}`],
    ['violet', 'user: tool_result', `the weather, for ${id}`],
  ] as const;
  cards.forEach(([fill, role, what], i) => {
    const top = y + i * (h + gap);
    const draw = () => {
      s.box(x, top, w, h, { fill });
      s.text(x + 11, top + 14, role, { anchor: 'start', size: 12.5, weight: 600 });
      s.text(x + 11, top + 31, what, { anchor: 'start', size: 12.5 });
    };
    if (i) s.at(ADDED + (i - 1) * 0.3, draw, { faint: true }); else draw();
  });
  s.lit({ x, y, w, h }, 0, 0.8);
  s.lit({ x, y, w, h: 3 * h + 2 * gap }, ADDED, ADDED + 1.2);
  return y + 3 * h + 2 * gap;
}

/** Draws the arrows and sends something round them. */
function round(s: Sheet, [claude, why, run]: Area[], [ask, reply, tool, back, end]: Point[][]) {
  for (const points of [ask, reply, tool, back, end]) s.arrow(points);
  let now = 0.8;
  const go = (points: Point[], seconds: number) => { s.move(points, { at: now, seconds }); now += seconds; };
  const work = (box: Area, seconds: number) => { s.lit(box, now, now + seconds); now += seconds; };
  go(ask, 0.5); work(claude, 0.8); go(reply, 0.5); work(why, 0.5); go(tool, 0.5); work(run, 0.9); go(back, ADDED - now);
  now = ADDED + 1.2;
  go(ask, 0.4); work(claude, 0.5); go(reply, 0.3); work(why, 0.4); go(end, OUT - now);
}

export const loop: Drawing = {
  alt: 'A loop. The list of messages goes to Claude. If the reply’s stop_reason is tool_use, your code runs the tool, adds the request and the result to the list and sends the list again. If it is end_turn, the reply is the answer.',
  draw(s) {
    if (s.narrow) {
      const x = 34, w = s.W - x, mid = x + 86;
      s.text(x, 8, 'messages', { anchor: 'start', size: 13.5, weight: 600 });
      const end = messages(s, x, 24, w);
      const claude = s.box(mid - 70, end + 28, 140, 44, { fill: 'amber', label: 'Claude', sub: 'messages.create' });
      const why = s.box(mid - 70, claude.bottom[1] + 28, 140, 36, { label: 'stop_reason' });
      const answer = { x: s.W - 76, y: why.bottom[1] + 34, w: 76, h: 46 }, over = answer.x + answer.w / 2;
      s.at(OUT, () => s.box(answer.x, answer.y, answer.w, answer.h, { fill: 'green', label: 'answer' }), { faint: true });
      s.text(over - 8, why.bottom[1] + 14, 'end_turn', { size: 13, anchor: 'end' });
      s.text(mid - 8, why.bottom[1] + 14, 'tool_use', { size: 13, anchor: 'end' });
      const run = s.box(mid - 70, why.bottom[1] + 34, 140, 46, { fill: 'violet', label: 'your code', sub: 'runs the tool' });
      round(s, [claude, why, run], [
        [[mid, end + 4], [mid, end + 22]],
        [[mid, claude.bottom[1] + 4], [mid, claude.bottom[1] + 22]],
        [[mid, why.bottom[1] + 4], [mid, why.bottom[1] + 28]],
        [[run.left[0] - 3, run.left[1]], [6, run.left[1]], [6, 121], [20, 121]],
        [[why.right[0] + 3, why.right[1]], [over, why.right[1]], [over, answer.y - 6]],
      ]);
      s.brace(76, end - 2, 26, undefined, { left: true });
      s.text(mid - 70, run.bottom[1] + 18, 'adds two messages, then asks again', { size: 13, tone: 'soft', anchor: 'start' });
      return run.bottom[1] + 28;
    }
    const w = 246, y = 98, cy = [y - 25, 50] as const;
    s.text(0, 8, 'messages', { anchor: 'start', size: 13.5, weight: 600 });
    const end = messages(s, 0, 24, w);
    const claude = s.box(282, cy[0], 120, cy[1], { fill: 'amber', label: 'Claude', sub: 'messages.create' });
    const why = s.box(438, cy[0], 100, cy[1], { label: 'stop_reason' });
    const right = s.W - 72;
    s.at(OUT, () => s.box(right, cy[0], 72, cy[1], { fill: 'green', label: 'answer' }), { faint: true });
    s.text((why.right[0] + right) / 2, y - 15, 'end_turn', { size: 12.5 });
    const run = s.box(423, 206, 130, 50, { fill: 'violet', label: 'your code', sub: 'runs the tool' });
    s.text(why.bottom[0] + 10, (why.bottom[1] + run.y) / 2, 'tool_use', { size: 13, anchor: 'start' });
    round(s, [claude, why, run], [
      [[w + 5, y], [claude.x - 6, y]],
      [[claude.right[0] + 5, y], [why.x - 6, y]],
      [[why.bottom[0], why.bottom[1] + 4], [why.bottom[0], run.y - 6]],
      [[run.x - 4, 231], [w / 2, 231], [w / 2, end + 6]],
      [[why.right[0] + 5, y], [right - 6, y]],
    ]);
    s.text((run.x + w / 2) / 2, 216, 'adds two messages, then asks again', { size: 13 });
    return 258;
  },
};
