// torch2:scores. The reader sets the three scores of a bird, and sees how softmax turns them into shares and what the loss is for the kind that it really was.
import { choices, make, slider } from '../demo';
import { head, KINDS } from './birds';
import { say, told } from './chart';

const LOW = -4, HIGH = 4, STEP = 0.5, VALUES = Array.from({ length: (HIGH - LOW) / STEP + 1 }, (_, i) => LOW + i * STEP);
/** The longest bar of a power, and the largest loss that the bar has room for. */
const MOST = Math.exp(HIGH), WORST = 9;
const plain = (score: number) => say(score, Number.isInteger(score) ? 0 : 1);
/** e to the score, with the digits that a small number needs. */
const power = (value: number) => (value < 0.095 ? value.toPrecision(2) : value.toFixed(1));
/** One decimal, and two digits for a small share, so that the reader gets the same loss from it. */
const percent = (share: number) => `${share >= 0.00995 ? (100 * share).toFixed(1) : Number((100 * share).toPrecision(2))}%`;
/** A share as a percentage and as a number under 1. A small share gets a third digit where a reader who takes the logarithm of two would be off by more than 0.005. */
const checked = (share: number) => {
  const short = Number(share.toPrecision(2)), digits = share < 0.0995 && Math.abs(Math.log(short / share)) < 0.005 ? 2 : 3, value = Number(share.toPrecision(digits));
  return [`${value >= 0.1 ? (100 * value).toFixed(1) : Number((100 * value).toPrecision(digits))}%`, String(value)];
};

export function scores(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let now = [3, 1, 0], truth = 0;

  const text = told(), table = make('div', 'race');
  for (const name of ['kind', 'score, any number', 'power, e to the score', 'share of the sum']) table.append(make('span', 'title', name));
  const rows = KINDS.map((kind, i) => {
    const who = make('span', 'who'), control = slider(`Score for ${kind}`, VALUES, VALUES.indexOf(now[i]), plain, value => { now[i] = value; show('one'); });
    who.innerHTML = head(kind);
    who.append(make('span', '', kind));
    const cell = (look: string, lead: string) => {
      const box = make('span', 'amount'), value = make('span'), number = make('b'), track = make('span', 'track'), bar = make('i', look);
      track.append(bar);
      if (lead) value.append(make('span', 'lead-in', lead));
      value.append(number);
      box.append(value, track);
      return { box, value, number, bar };
    };
    const up = cell('power', ''), of = cell('share', 'share ');
    table.append(who, control, up.box, of.box);
    return { who, up, of, input: control.querySelector('input')! };
  });
  const sum = make('b'), sums = make('span', 'total', 'together '), wholes = make('span', 'total', 'together ');
  sums.append(sum);
  wholes.append(make('b', '', '100%'));
  table.append(make('span', 'none'), make('span', 'none'), sums, wholes);

  /* the loss, on a bar with the mark of a model that knows nothing */
  const loss = make('div', 'loss'), title = make('p', 'sentence'), track = make('div', 'track'), bar = make('i', 'lost'), mark = make('s'), note = make('p', 'small', 'The dashed line is 1.10, the loss of a model that gives each kind a third.');
  mark.style.left = `${(100 * Math.log(3)) / WORST}%`;
  track.append(bar, mark);
  loss.append(title, track, note);

  const move = (by: number) => { now = now.map(score => score + by); show(by > 0 ? 'up' : 'down'); };
  const more = make('button', '', 'Add 1 to all'), less = make('button', '', 'Take 1 from all'), level = make('button', '', 'All at 0'), acts = make('div', 'choices acts');
  more.addEventListener('click', () => move(1));
  less.addEventListener('click', () => move(-1));
  level.addEventListener('click', () => { now = [0, 0, 0]; show('level'); });
  acts.append(more, less, level);

  function show(why: 'one' | 'up' | 'down' | 'level' | 'truth') {
    const powers = now.map(Math.exp), all = powers.reduce((a, b) => a + b), shares = powers.map(value => value / all), top = Math.max(...shares), surprise = -Math.log(shares[truth]);
    const best = shares.findIndex(share => share === top), right = now[truth] === Math.max(...now), tie = now.filter(score => score === Math.max(...now)).length > 1;
    rows.forEach(({ who, up, of, input }, i) => {
      input.value = String(VALUES.indexOf(now[i]));
      input.setAttribute('aria-valuetext', (input.nextElementSibling!.textContent = plain(now[i])));
      up.value.replaceChildren('e', make('sup', '', plain(now[i])), ' = ', up.number);
      up.number.textContent = power(powers[i]);
      up.bar.style.width = `${(100 * powers[i]) / MOST}%`;
      of.number.textContent = percent(shares[i]);
      of.bar.style.width = `${100 * shares[i]}%`;
      of.bar.className = `share${i === truth ? ' true' : !right && now[i] === Math.max(...now) ? ' false' : ''}`;
      who.classList.toggle('true', i === truth);
    });
    sum.textContent = power(all);
    title.textContent = `The loss is ${say(surprise)}`;
    bar.style.width = `${(100 * surprise) / WORST}%`;
    more.disabled = Math.max(...now) + 1 > HIGH;
    less.disabled = Math.min(...now) - 1 < LOW;

    const kind = KINDS[truth];
    const [part, number] = checked(shares[truth]);
    const how = `It is ${kind === 'Adelie' ? 'an' : 'a'} ${kind}, which has ${power(powers[truth])} of the ${power(all)}. That is ${part}, and −log ${number} = ${say(surprise)}.`;
    text.textContent =
      why === 'up' ? 'Every power grew 2.7 times, and so did their sum. The shares and the loss stayed as they were.'
      : why === 'down' ? 'Every power shrank 2.7 times, and so did their sum. The shares and the loss stayed as they were.'
      : now.every(score => score === now[0]) ? 'All three scores are the same, so each kind gets a third. The loss is 1.10 for any bird. This model knows nothing.'
      : right && tie ? `${how} Another kind has just as much, so the model can’t decide.`
      : right ? `${how} It is the largest share, so the model is right.`
      : tie ? `${how} The other two are ahead, so the model is wrong.`
      : `${how} But the model says ${KINDS[best]}, with ${percent(top)}.`;
  }

  const lead = make('p', 'ask', 'Guess first: what happens to the shares if you add 1 to all three scores?');
  const ask = make('div', 'settings'), name = make('span', 'name', 'Which kind is it really?');
  name.setAttribute('aria-hidden', 'true');
  ask.append(name, choices('Which kind is it really?', KINDS.map((kind, i) => [String(i), kind] as const), '0', value => { truth = Number(value); show('truth'); }));
  show('one');
  panel.replaceChildren(lead, ask, table, acts, loss, text);
}
