import type { Drawing, Fill, Sheet } from './kit.ts';

// The drawings of "Anthropic Claude 3: Function Calling Tools in Python". Violet is your code, amber is Claude.

const WORD = 'encyclopediachatgpt', BACK = 'tpgtahcaidepolcycne';

export const exchange: Drawing = {
  alt: 'Two requests and two replies. Your code sends the tool description and the question. Claude replies with a call to reverse_string. Your code runs the function and sends everything again with the result. Claude replies with the answer.',
  draw(s) {
    const steps: [title: string, lines: string[], mono: boolean][] = [
      ['request 1', ['system: what reverse_string does', `user: Reverse the string ${WORD}`], false],
      ['reply 1', ['<tool_name>reverse_string</tool_name>', `<string>${WORD}</string>`], true],
      ['request 2', [s.pick('request 1 and reply 1 again, then', 'both messages above, then'), `<function_results> ${BACK}`], false],
      ['reply 2', [`“${WORD}” reversed is`, `“${BACK}”.`], false],
    ];
    // When each message is sent, and when the function runs. A message is half way 0.4 seconds later and arrives after 1.6.
    const sent = [0, 2, 4.6, 6.6], runs = 3.6;
    const card = (x: number, y: number, w: number, i: number, fill: Fill, title: string) => {
      // On the narrow sheet the exchange starts with the first request, so that one is there at once.
      const [, lines, mono] = steps[i], here = s.narrow && !i ? -0.4 : sent[i] + 0.4;
      s.at(here, () => {
        s.box(x, y, w, 68, { fill });
        s.text(x + 12, y + 15, title, { anchor: 'start', size: 12.5, weight: 600 });
        lines.forEach((line, k) => s.text(x + 12, y + 35 + k * 18, line, { anchor: 'start', size: mono ? 12 : 13, mono }));
      }, { faint: true });
      s.lit({ x, y, w, h: 68 }, here, sent[i] + 1.2);
    };
    if (s.narrow) {
      const w = 290, names = ['your code → Claude', 'Claude → your code', 'your code → Claude', 'Claude → your code'];
      let y = 1;
      steps.forEach((_, i) => {
        const ours = i % 2 === 0, x = ours ? 0 : s.W - w;
        card(x, y, w, i, ours ? 'violet' : i === 3 ? 'green' : 'amber', names[i]);
        y += 68;
        if (i === 3) return;
        const down = (from: number, at: number) => { s.arrow([[156, from + 4], [156, from + 18]]); s.move([[156, from], [156, from + 22]], { at, seconds: 0.6 }); };
        down(y, i === 1 ? runs - 0.6 : sent[i + 1] - 0.2);
        if (i === 1) {
          s.lit(s.box(56, y + 24, 200, 32, { fill: 'violet', label: 'reverse_string runs here', size: 13.5 }), runs, runs + 0.9);
          down(y + 56, sent[2] - 0.2);
          y += 56;
        }
        y += 24;
      });
      return y + 2;
    }
    const lane = 140, x = 158, w = 356, right = s.W - lane, step = 88, from = 58, end = from + 4 * step - 4, run = from + step * 1.5 + 11;
    for (const [at, name, fill] of [[0, 'your code', 'violet'], [right, 'Claude 3 Opus', 'amber']] as const) {
      s.box(at, 1, lane, 36, { fill, label: name });
      for (const [a, b] of at ? [[37, end]] : [[37, run], [run + 46, end]]) s.line([[at + lane / 2, a], [at + lane / 2, b]], { dash: true });
    }
    steps.forEach(([title], i) => {
      card(x, from + i * step, w, i, i === 3 ? 'green' : 'white', title);
      const y = from + i * step + 34, [a, b] = [lane / 2, right + lane / 2], ours = i % 2 === 0;
      const out: [number, number][] = ours ? [[a, y], [x - 1, y]] : [[b, y], [x + w + 1, y]];
      const on: [number, number][] = ours ? [[x + w + 1, y], [b - 3, y]] : [[x - 1, y], [a + 3, y]];
      s.line(out);
      s.arrow(on);
      s.move(out, { at: sent[i], seconds: 0.5 });
      s.move(on, { at: sent[i] + 1.1, seconds: 0.5 });
      if (ours) s.lit({ x: right, y: 1, w: lane, h: 36 }, sent[i] + 1.6, sent[i] + 2);
    });
    s.lit(s.box(8, run, lane - 16, 46, { fill: 'violet', label: 'reverse_string', sub: 'runs here' }), runs, runs + 0.9);
    return end + 2;
  },
};

export const letters: Drawing = {
  alt: `Reversed letter by letter, ${WORD} is ${BACK}, 19 letters. Claude 3 Opus wrote 20 letters: an extra c after the p.`,
  draw(s) {
    const right = [...BACK], extra = 12, theirs = [...right.slice(0, extra), 'c', ...right.slice(extra)];
    const size = s.pick(33.5, 15.5), h = s.pick(34, 28), x = 1, gap = s.pick(62, 60);
    const row = (y: number, title: string, line: (string | undefined)[], fill: (i: number) => Fill) => {
      s.text(x, y, title, { anchor: 'start', size: 13.5, weight: 600 });
      line.forEach((letter, i) => { if (letter) s.box(x + i * size, y + 16, size, h, { fill: fill(i), radius: 0 }); });
      line.forEach((letter, i) => { if (letter) s.text(x + (i + 0.5) * size, y + 16 + h / 2, letter, { size: s.pick(15, 13), mono: true }); });
      return y + 16 + h;
    };
    const first = row(8, 'What Python gives: 19 letters', [...right.slice(0, extra), undefined, ...right.slice(extra)], () => 'green');
    const second = row(first + gap - 24, 'What Claude 3 Opus wrote: 20 letters', theirs, i => (i === extra ? 'coral' : 'white'));
    const at = x + (extra + 0.5) * size;
    s.arrow([[at, second + 24], [at, second + 6]], { tone: 'coral' });
    s.text(at, second + 36, 'one c too many', { size: 13 });
    return second + 46;
  },
};

/** A block of code lines on one coloured ground. The first line is written after `at` seconds, and each takes `pace`. */
function lines(s: Sheet, x: number, y: number, w: number, fill: Fill, text: string[], at: number, pace: number, step = 17) {
  const h = text.length * step + 14;
  s.at(at, () => s.box(x, y, w, h, { fill, radius: 0 }), { faint: true });
  text.forEach((line, i) => {
    const top = y + 7 + i * step;
    if (line) s.wipe(at + i * pace, pace, { x: x + 11, y: top, w: w - 22, h: step }, () => s.text(x + 11, top + step / 2, line, { anchor: 'start', size: 12, mono: true }));
  });
  s.lit({ x, y, w, h }, at, at + text.length * pace + 0.4);
  return y + h;
}

export const turn: Drawing = {
  alt: 'One assistant message in three parts. Claude writes a sentence and the function call and stops at the closing function_calls tag. Your code adds that tag and the function results. Claude then finishes the message with the answer.',
  draw(s) {
    const call = ['<function_calls>', '<invoke>', '<tool_name>reverse_string</tool_name>', '<parameters>', `<string>${WORD}</string>`, '</parameters>', '</invoke>'];
    const result = ['</function_calls><function_results>', '<result>', '<tool_name>reverse_string</tool_name>', '<stdout>', BACK, '</stdout>', '</result>', '</function_results>'];
    const say = s.narrow ? ['Okay, let\'s reverse the string', `"${WORD}" using the`, 'reverse_string tool:', ''] : ['Okay, let\'s reverse the string', `"${WORD}" using the reverse_string tool:`, ''];
    const answer = [`"${WORD}" reversed is`, `"${BACK}".`];
    const parts: [Fill, string[], string, string][] = [
      ['amber', [...say, ...call], 'Claude writes', 'and stops at the closing tag,\nthe stop sequence'],
      ['violet', result, 'Your code adds', 'the closing tag and what\nreverse_string returned'],
      ['amber', answer, 'Claude carries on', 'from where the text ends'],
    ];
    // Claude writes line by line, and your code adds its part in one go.
    const when = [0.2, 4, 5.6], pace = [0.3, 0.05, 0.6];
    if (s.narrow) {
      let y = 8;
      parts.forEach(([fill, text, who], i) => {
        s.text(0, y, `${i + 1}. ${who}`, { anchor: 'start', size: 13.5, weight: 600 });
        y = lines(s, 0, y + 14, s.W, fill, text, when[i], pace[i]) + 24;
      });
      return y - 22;
    }
    const w = 404;
    let y = 1;
    parts.forEach(([fill, text, who, what], i) => {
      const end = lines(s, 0, y, w, fill, text, when[i], pace[i]), mid = (y + end) / 2, rows = what.split('\n').length;
      s.line([[w + 8, y + 3], [w + 14, y + 3], [w + 14, end - 3], [w + 8, end - 3]]);
      const top = mid - (rows * 17) / 2;
      s.text(w + 28, top, `${i + 1}. ${who}`, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(w + 28, top + 19, what, { anchor: 'start', size: 13, tone: 'soft' });
      y = end;
    });
    return y + 1;
  },
};

export const modes: Drawing = {
  alt: 'In automatic mode ToolUser runs the function itself and your code only sees the answer. In manual mode ToolUser hands the tool_inputs message to your code, which runs the function and sends back tool_outputs.',
  draw(s) {
    const names = ['user', 'tool_inputs', 'use_tool()', 'assistant'], subs = ['the question', 'Claude’s request', 'gives tool_outputs', 'the answer'];
    const fills = (manual: boolean): Fill[] => ['violet', 'amber', manual ? 'violet' : 'white', 'amber'];
    if (s.narrow) {
      const w = 134, right = s.W - w - 8, h = 46, step = 74;
      const part = (y: number, title: string, manual: boolean) => {
        s.text(0, y, title, { anchor: 'start', weight: 600 });
        s.text(8 + w / 2, y + 27, 'your code', { size: 13, tone: 'soft' });
        s.box(right - 8, y + 40, w + 16, 4 * step - 8, { fill: 'none', dash: true });
        s.text(right + w / 2, y + 27, 'ToolUser', { size: 13, tone: 'soft' });
        const ours = [true, false, manual, false], at = (i: number) => (ours[i] ? 8 : right), top = (i: number) => y + 47 + i * step;
        names.forEach((name, i) => {
          s.box(at(i), top(i), w, h, { fill: fills(manual)[i], label: name, sub: subs[i], size: 13.5 });
          if (i === 3) return;
          const [ax, bx, low, next] = [at(i) + w / 2, at(i + 1) + w / 2, top(i) + h, top(i + 1)];
          if (ax === bx) s.arrow([[ax, low + 3], [ax, next - 5]]);
          else s.arrow([[ax, low + 3], [ax, low + 9], [bx, low + 9], [bx, next - 5]]);
        });
        return y + 40 + 4 * step - 8;
      };
      const first = part(8, 'Automatic mode', false);
      s.rule(first + 22);
      return part(first + 46, 'Manual mode', true) + 2;
    }
    const left = 82, w = 128, step = 150, h = 46;
    const part = (y: number, title: string, manual: boolean) => {
      s.text(0, y, title, { anchor: 'start', weight: 600 });
      const rows = [y + 22, y + 22 + h + 32], ours = [true, false, manual, false];
      s.text(0, rows[0] + h / 2, 'your code', { anchor: 'start', size: 13, tone: 'soft' });
      s.text(0, rows[1] + h / 2, 'ToolUser', { anchor: 'start', size: 13, tone: 'soft' });
      s.box(left - 10, rows[1] - 10, s.W - left + 9, h + 20, { fill: 'none', dash: true });
      names.forEach((name, i) => {
        const x = left + 1 + i * step, top = rows[ours[i] ? 0 : 1];
        s.box(x, top, w, h, { fill: fills(manual)[i], label: name, sub: subs[i], size: 13.5 });
        if (i === 3) return;
        const next = rows[ours[i + 1] ? 0 : 1], a = top + h / 2, b = next + h / 2;
        if (a === b) s.arrow([[x + w + 3, a], [x + step - 4, a]]);
        else s.arrow([[x + w + 3, a], [x + step + w / 2, a], [x + step + w / 2, next > top ? next - 5 : next + h + 5]]);
      });
      return rows[1] + h + 10;
    };
    const first = part(8, 'Automatic mode', false);
    s.rule(first + 24);
    return part(first + 48, 'Manual mode', true) + 2;
  },
};
