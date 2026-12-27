// "A win, until you move the knob": how much of the first pass GLM-5.4 keeps, and what it gets right with two passes.
// knob.json has the counts of the third run. The post holds all the bars for one-step sums; here a bar shows once the reader has been there.
import data from './knob.json';
import { choices, make, settings, slider } from '../demo';

const KINDS = [['sums', 'One-step sums'], ['two', 'Two-step sums'], ['trails', 'Trails'], ['text', 'Ordinary text']] as const;
type Kind = (typeof KINDS)[number][0];
const { keep } = data, OWN = keep.length - 1, START = keep.indexOf('5%');

const share = (kind: Kind, count: number) => (100 * count) / data[kind].asked;
const say = (kind: Kind, value: number) => `${value.toFixed(kind === 'text' ? 1 : 0)}%`;

/** The setting in a few words. "About the same" is within 5 points. On ordinary text all changes are smaller: there it is 0.3, and up to 1 is slightly worse. */
function judge(kind: Kind, value: number, own: number, three: number) {
  const [same, much] = kind === 'text' ? [0.3, 3] : [5, 15], gap = value - own;
  if (Math.abs(gap) <= same) return 'About the same as built.';
  if (gap > 0) return three - value <= same ? 'Two passes, nearly as good as three.' : 'Better than as built.';
  if (kind === 'text' && gap >= -1) return 'Slightly worse than as built.';
  return gap < -much ? 'Much worse than as built.' : 'Worse than as built.';
}

export function knob(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure, find = (selector: string) => figure.querySelector<HTMLElement>(selector)!;
  const sentence = find('.sentence'), detail = find('.detail'), title = find('.notch-title'), rows = [...figure.querySelectorAll<HTMLElement>('.notches li')], result = make('p', 'unseen');
  let kind: Kind = 'sums', at = START, touched = false;
  result.setAttribute('aria-live', 'polite');

  function show() {
    const { right, three } = data[kind], best = share(kind, three), own = share(kind, right[OWN]), value = share(kind, right[at]);
    rows.forEach((row, i) => {
      const seen = row.classList.contains('seen'), [bar, line] = [row.querySelector('i')!, row.querySelector('s')!];
      row.classList.toggle('now', i === at);
      bar.style.width = `${share(kind, right[i])}%`;
      line.style.left = `${best}%`;
      row.querySelector('.value')!.textContent = seen ? say(kind, share(kind, right[i])) : '?';
    });
    title.textContent = `${KINDS.find(([name]) => name === kind)![1]}: ${kind === 'text' ? 'right first guesses' : 'right answers'}`;
    const win = judge(kind, value, own, best);
    sentence.textContent = at === OWN ? 'This is the model as built.' : touched ? win : `${win} Would you publish it?`;
    detail.textContent = at === OWN ? `It gets ${say(kind, value)} right, and with three passes ${say(kind, best)}.` : `With ${keep[at]} of the first pass it gets ${say(kind, value)} right. As built it gets ${say(kind, own)}, and with three passes ${say(kind, best)}.`;
    if (touched) result.textContent = `${sentence.textContent} ${detail.textContent}`;
  }

  panel.prepend(settings(
    ['Keep of the first pass', slider('How much of the first pass to keep', keep, at, value => value, (_, to) => {
      // Everything on the way counts as looked at, also when the knob is dragged past it.
      for (let i = Math.min(at, to); i <= Math.max(at, to); i++) rows[i].classList.add('seen');
      [at, touched] = [to, true];
      show();
    })],
    ['Ask it', choices<Kind>('What to ask it', KINDS, kind, value => { [kind, touched] = [value, true]; show(); })],
  ));
  panel.append(result);
  show();
}
