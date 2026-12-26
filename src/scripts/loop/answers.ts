// "Same question, more passes": 360 of the questions that our compressed copy of GLM-5.4 answered, each with its answer for one, two, three and four passes.
// Nothing is worked out here but the totals. answers.json comes from the raw results of the post: a question, then its four answers.
import recorded from './answers.json';
import { choices, make, settings } from '../demo';

type Kind = keyof typeof recorded;
type Verdict = 'right' | 'start' | 'other';
type Question = { ask: string; more: string; right: string; got: string; verdicts: Verdict[] };

const KINDS: [Kind, string][] = [['sums', 'One-step sums'], ['two', '2 links'], ['three', '3 links']];
const PASSES = ([1, 2, 3, 4] as const).map(n => [String(n), String(n)] as const);
/** Right answers to our 500 questions about facts, in %, for one to four passes. */
const FACTS = [29.2, 84.2, 84.4, 84.0];
const START = { kind: 'sums' as Kind, passes: 2, question: '8x9 8822' };

const list = (words: string[]) => (words.length > 1 ? `${words.slice(0, -1).join(', ')} and ${words.at(-1)}` : words[0]);
const plural = (n: number) => `${n} ${n === 1 ? 'pass' : 'passes'}`;

function read(kind: Kind, line: string): Question {
  const [text, got] = line.split(' ');
  if (kind !== 'sums') {
    const links = [...text].slice(1).map((to, i) => `${text[i]} = ${to}`), right = text.at(-1)!;
    return { ask: `${links.join(', ')}. What digit is ${text[0]}?`, more: `The page has ${40 - links.length} other lines, in random order.`, right, got, verdicts: [...got].map(digit => (digit === right ? 'right' : 'other')) };
  }
  const [from, sign, by] = text, [a, b] = [Number(from), Number(by)];
  const right = String((((sign === '+' ? a + b : sign === '-' ? a - b : a * b) % 10) + 10) % 10);
  const ask = `Start with ${from}. ${{ '+': 'Add', '-': 'Subtract', x: 'Multiply by' }[sign]} ${by}.`;
  return { ask, more: 'Only the last digit of the result counts.', right, got, verdicts: [...got].map(digit => (digit === right ? 'right' : digit === from ? 'start' : 'other')) };
}
const questions = Object.fromEntries(KINDS.map(([kind]) => [kind, recorded[kind].map(line => read(kind, line))])) as Record<Kind, Question[]>;

export function answers(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let { kind, passes } = START, at = recorded[kind].indexOf(START.question);

  const controls = settings(
    ['Questions', choices('Questions', KINDS, kind, value => { kind = value; at = Math.max(0, questions[kind].findIndex(({ verdicts: v }) => v[1] !== 'right' && v[3] === 'right')); fill(); show(); })],
    ['Passes', choices('Passes through the 28 layers', PASSES, String(passes), value => { passes = Number(value); show(); })],
  );

  const ask = make('p', 'sentence'), more = make('p', 'small'), said = make('ol', 'said'), verdict = make('p', 'verdict');
  const title = make('p', 'chart-title'), total = make('p', 'value'), squares = make('div', 'squares'), result = make('p', 'unseen');
  said.setAttribute('aria-label', 'What our copy of GLM-5.4 answered');
  squares.setAttribute('role', 'toolbar');
  result.setAttribute('aria-live', 'polite');
  const head = make('div', 'all'), key = make('p', 'key'), facts = make('div', 'tally'), known = make('p', 'value'), track = make('div', 'track'), bar = make('i', 'gradient');
  head.append(title, total);
  track.append(bar);
  facts.append(make('p', '', '500 questions about facts'), known, track);
  panel.replaceChildren(controls, ask, more, said, verdict, head, squares, key, facts, result);

  const colour = { right: 'gradient', start: 'lost', other: 'other' } as const;
  const name = { right: 'right', start: 'hands back the starting number', other: 'another wrong digit' };
  function fill() {
    squares.setAttribute('aria-label', 'The questions. The arrow keys go from one to the next.');
    squares.replaceChildren(...questions[kind].map((_, i) => {
      const cell = make('button');
      cell.addEventListener('click', () => { at = i; show(); });
      return cell;
    }));
    const kinds = kind === 'sums' ? (['right', 'start', 'other'] as const) : (['right', 'other'] as const);
    key.replaceChildren(...kinds.map(verdict => { const item = make('span'); item.append(make('i', colour[verdict]), kind !== 'sums' && verdict === 'other' ? 'wrong' : name[verdict]); return item; }));
  }

  function show(speak = true) {
    const all = questions[kind], { ask: text, more: rest, right, got, verdicts } = all[at], now = verdicts[passes - 1], count = all.filter(question => question.verdicts[passes - 1] === 'right').length;
    ask.textContent = text;
    // 86 of the 120 sums are different. For one that was asked again, the other answers stand here too.
    const again = all.filter((other, i) => i !== at && other.ask === text).map(other => other.got[passes - 1]);
    more.textContent = again.length && kind === 'sums' ? `${rest} Asked again, it said ${list(again)}.` : rest;
    said.replaceChildren(...[...got].map((digit, i) => {
      const cell = make('li', i < passes ? colour[verdicts[i]] : 'later');
      cell.append(make('b', '', i < passes ? digit : '?'), make('span', '', plural(i + 1)));
      if (i === passes - 1) cell.setAttribute('aria-current', 'true');
      return cell;
    }));
    const wrong = now === 'start' ? `It handed back the ${got[passes - 1]} it started with. The answer is ${right}.` : `The answer is ${right}.`;
    verdict.textContent = `With ${plural(passes)} it said ${got[passes - 1]}. ${now === 'right' ? 'That is right.' : wrong}`;
    title.textContent = `All 120 ${kind === 'sums' ? 'sums' : 'trails'}`;
    total.textContent = `${count} right, ${Math.round((count / 120) * 100)}%`; // in %, like the facts under it
    known.textContent = `${Math.round(FACTS[passes - 1])}% right`;
    bar.style.width = `${FACTS[passes - 1]}%`;
    [...squares.children].forEach((cell, i) => {
      const { verdicts: v } = all[i];
      cell.className = colour[v[passes - 1]];
      cell.setAttribute('aria-label', `${all[i].ask} ${v[passes - 1] === 'right' ? 'Right' : 'Wrong'}`);
      cell.setAttribute('aria-pressed', String(i === at));
      (cell as HTMLElement).tabIndex = i === at ? 0 : -1; // one stop for the Tab key
    });
    if (speak) result.textContent = `${verdict.textContent} With ${plural(passes)}, ${count} of 120 are right, and ${Math.round(FACTS[passes - 1])}% of the facts.`;
  }

  squares.addEventListener('keydown', event => {
    const across = getComputedStyle(squares).gridTemplateColumns.split(' ').length;
    const to = { ArrowRight: at + 1, ArrowLeft: at - 1, ArrowDown: at + across, ArrowUp: at - across, Home: 0, End: squares.children.length - 1 }[event.key];
    if (to === undefined || !squares.children[to]) return;
    event.preventDefault();
    at = to;
    show();
    (squares.children[to] as HTMLElement).focus();
  });

  fill();
  show(false);
}
