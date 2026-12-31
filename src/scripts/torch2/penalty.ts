// torch2:penalty. The reader sets how sure the model was of the right answer, and sees two penalties for it, the surprise (minus the logarithm of the share)
// and the squared error, on the score that training moves. Then both learn, one nudge at a time. All of it is arithmetic on one score, with a learning rate of 1.
import { calm, make, slider } from '../demo';
import { dot, line, say, sigmoid, sketch, told, words } from './chart';

type Kind = 'surprise' | 'squared';
const NAMES: [Kind, string][] = [['surprise', 'Surprise'], ['squared', 'Squared error']];
/** Each penalty for a score of the right answer, and its push: how much the penalty falls when the score goes up a little. */
const PENALTY: Record<Kind, (score: number) => number> = { surprise: score => Math.log1p(Math.exp(-score)), squared: score => (1 - sigmoid(score)) ** 2 };
const PUSH: Record<Kind, (score: number) => number> = { surprise: score => 1 - sigmoid(score), squared: score => 2 * sigmoid(score) * (1 - sigmoid(score)) ** 2 };
const NUDGES = 60, EDGE = 4.9, TOP = 5;

const share = (score: number) => { const value = 100 * sigmoid(score); return `${value > 99 && value < 99.95 ? '99' : value.toFixed(0)}%`; };

export function penalty(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let start = 1, step = 0, timer = 0;
  let paths: Record<Kind, number[]>;

  /** Every score that the two models go through, from the start that the reader chose. */
  const learn = () => {
    const from = Math.log(start / (100 - start));
    paths = { surprise: [from], squared: [from] };
    for (const [kind] of NAMES) for (let i = 0; i < NUDGES; i++) { const score = paths[kind][i]; paths[kind].push(score + PUSH[kind](score)); }
  };

  const picture = sketch('Two penalties for every score of the right answer. The surprise climbs without end as the score falls. The squared error stays under 1 and goes flat.', width => {
    const narrow = width < 480, left = 22, right = width - 6, top = 22, height = narrow ? 178 : 208, bottom = top + height;
    const x = (score: number) => left + ((score + EDGE) / (2 * EDGE)) * (right - left), y = (value: number) => bottom - (value / TOP) * height;
    const parts = [];
    for (const value of [0, 1, 2, 3, 4, 5]) parts.push(line([[left, y(value)], [right, y(value)]], value ? 'rule' : 'axis'), words(left - 8, y(value) + 4, String(value), 'end'));
    parts.push(words(0, 11, 'penalty'));
    for (const score of [-4, -2, 0, 2, 4]) parts.push(line([[x(score), bottom], [x(score), bottom + 5]], 'axis'), words(x(score), bottom + 20, say(score, 0), 'mid strong'), words(x(score), bottom + 37, share(score), 'mid'));
    parts.push(words(0, bottom + 20, narrow ? '' : 'score', 'strong'), words(0, bottom + 37, narrow ? '' : 'share'));
    parts.push(words((left + right) / 2, bottom + (narrow ? 57 : 58), narrow ? 'score of the right answer, and its share' : 'score of the right answer, and under it the share that the squash makes of it', 'mid'));
    const scores = Array.from({ length: 99 }, (_, i) => -EDGE + (2 * EDGE * i) / 98);
    for (const kind of ['squared', 'surprise'] as const) parts.push(line(scores.map(score => [x(score), y(PENALTY[kind](score))]), `curve ${kind}`));
    parts.push(words(x(narrow ? -2.95 : -2.85), y(narrow ? 2.42 : 2.5), 'surprise', 'surprise end'), words(x(narrow ? -3.38 : -3.2), y(narrow ? 0.3 : 0.36), 'squared error', 'squared mid'));
    for (const kind of ['squared', 'surprise'] as const) {
      const now = paths[kind][step], r = narrow ? 7 : 8, cx = x(now), cy = y(PENALTY[kind](now)), tip = x(now + PUSH[kind](now));
      if (step) parts.push(`<path class="past ${kind}" d="${paths[kind].slice(0, step).map(past => `M${x(past).toFixed(1)} ${y(PENALTY[kind](past)).toFixed(1)}h0`).join('')}"/>`);
      // the arrow is the next nudge, as long as it is on the axis of the score. A very short one gets no head, and after the last nudge there is none
      const seen = step < NUDGES ? tip - cx - r : 0;
      if (seen > 2) parts.push(line([[cx, cy], [seen > 9 ? tip - 2 : tip, cy]], 'nudge'));
      if (seen > 9) parts.push(`<path class="head" d="M${tip} ${cy}l-8 -5v10z"/>`);
      if (!step && seen > 9 && kind === 'surprise') parts.push(words(tip + 6, cy + 4, 'the next nudge', 'strong'));
      if (!step && start < 50 && PUSH[kind](now) < 0.1) parts.push(words(cx - r, cy - 14, 'almost no nudge', 'strong'));
      parts.push(dot(cx, cy, r, `ball ${kind}`));
    }
    return [parts.join(''), bottom + (narrow ? 62 : 64)];
  });

  /* Under the picture: the same in numbers. */
  const table = make('div', 'pushes'), cells = {} as Record<Kind, HTMLElement[]>;
  table.append(...['', 'share', 'penalty', 'push on the score'].map(text => make('span', 'title', text)));
  for (const [kind, name] of NAMES) {
    const [of, loss, push] = [make('b'), make('b'), make('b')], track = make('span', 'track'), bar = make('i', kind);
    track.append(bar);
    const last = make('span', 'push');
    last.append(push, track);
    cells[kind] = [of, loss, push, bar];
    table.append(make('span', `who ${kind}`, name), of, loss, last);
  }

  const text = told(), go = make('button', 'act', 'Let both learn'), count = make('span', 'small'), foot = make('div', 'foot');
  foot.append(go, count);

  function show(tell = true) {
    picture.redraw();
    for (const [kind] of NAMES) {
      const score = paths[kind][step], [of, loss, push, bar] = cells[kind], hard = PUSH[kind](score);
      of.textContent = share(score);
      loss.textContent = say(PENALTY[kind](score));
      push.textContent = say(hard);
      bar.style.width = `${100 * hard}%`;
    }
    count.textContent = step ? `after ${step} of ${NUDGES} nudges` : `${NUDGES} nudges, learning rate 1`;
    if (!tell) return;
    const now = (kind: Kind) => share(paths[kind][step]), at = paths.surprise[0], many = PUSH.surprise(at) / PUSH.squared(at);
    if (step) {
      const half = (kind: Kind) => paths[kind].findIndex(score => score > 0);
      const passed = start < 50 ? `They passed 50% after ${half('surprise')} and after ${half('squared')} nudges.` : start < 85 ? 'Both began on the right side already.' : 'It was already almost sure, so both penalties have little left to do.';
      text.textContent = `In ${NUDGES} nudges the surprise took the model from ${start}% to ${now('surprise')}, the squared error to ${now('squared')}. ${passed}`;
    } else if (start <= 15) text.textContent = `Only ${start}% for the right answer. The surprise pushes with ${say(PUSH.surprise(at))}, the squared error with ${say(PUSH.squared(at))}, about ${many > 15 ? Math.round(many / 5) * 5 : many.toFixed(0)} times less.`;
    else if (start < 85) text.textContent = `${start}% for the right answer. The surprise is ${say(PENALTY.surprise(at))} and pushes with ${say(PUSH.surprise(at))}. The squared error is ${say(PENALTY.squared(at))} and pushes with ${say(PUSH.squared(at))}.`;
    else text.textContent = `Sure of the right answer, with ${start}%. It was already almost sure, so both penalties have little left to do.`;
  }
  const stop = () => { clearTimeout(timer); timer = 0; go.textContent = step ? 'Again' : 'Let both learn'; };

  go.addEventListener('click', () => {
    if (timer) { step = NUDGES; stop(); show(); return; }
    step = 0;
    if (calm.matches) { step = NUDGES; stop(); show(); return; }
    go.textContent = 'To the end';
    text.textContent = `Both start at ${start}%. Every dot is one nudge.`;
    const next = () => {
      step++;
      if (step === NUDGES) { stop(); show(); return; }
      show(false);
      timer = window.setTimeout(next, step < 8 ? 420 : step < 20 ? 160 : 90); // slow at first, while the two part
    };
    show(false);
    timer = window.setTimeout(next, 420);
  });

  const values = Array.from({ length: 99 }, (_, i) => i + 1);
  const ask = make('p', 'ask', 'The model is sure, and wrong. Which penalty gets it out of there?'), name = make('span', 'name', 'How sure was the model of the right answer?');
  name.setAttribute('aria-hidden', 'true');
  const control = make('div', 'settings one');
  control.append(name, slider('How sure the model was of the right answer', values, 0, value => `${value}%`, value => { start = value; step = 0; stop(); learn(); show(); }));

  learn();
  show();
  panel.replaceChildren(ask, control, picture.element, table, text, foot);
}
