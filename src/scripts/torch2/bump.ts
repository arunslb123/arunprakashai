// torch2:bump. Two neurons, each a weighted sum and a squash, make a bump: the first turns on when the avocado is soft, the second when it is brown,
// and the answer is the first minus the second. The reader sets on which day each turns on and how sudden that is.
import { choices, make, settings, slider } from '../demo';
import { dot, line, say, sigmoid, sketch, told, words } from './chart';

/** The nine days of the post: 1 when the avocado was ready to eat. */
const READY = [0, 0, 0, 1, 1, 1, 0, 0, 0];
const DAYS = READY.map((_, i) => i + 1), TURNS = Array.from({ length: 21 }, (_, i) => 0.5 + i / 2), WEIGHTS = ['0.5', '1', '2', '6'] as const;
const AVOCADO = 'M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z';

const list = (days: number[]) => (days.length < 2 ? `day ${days[0]}` : `days ${days.slice(0, -1).join(', ')} and ${days.at(-1)}`);
/** The weighted sum of a neuron that turns on at this day. */
const sum = (weight: number, turn: number) => `${weight} × day − ${weight * turn}`;

export function bump(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let weight = 2, a = 3.5, b = 10.5;

  const neuron = (turn: number, day: number) => sigmoid(weight * (day - turn));
  /** On the nine days all values are rounded to two decimals before they are subtracted, so that the sum in the picture can be checked. */
  const hundredths = (value: number) => Math.round(100 * value) / 100;
  const answers = () => DAYS.map(day => { const soft = hundredths(neuron(a, day)), brown = hundredths(neuron(b, day)); return { day, soft, brown, answer: hundredths(soft - brown), right: soft - brown > 0.5 === Boolean(READY[day - 1]) }; });

  const picture = sketch('Three curves over nine days: neuron A, neuron B, and A minus B, which is the answer. Under them the nine avocados and whether the answer was right.', width => {
    const narrow = width < 480, left = narrow ? 0 : 186, high = narrow ? 46 : 58, step = (width - left) / 9, parts: string[] = [], rows = answers();
    const x = (day: number) => left + (day - 0.5) * step, fine = Array.from({ length: 109 }, (_, i) => 0.5 + i / 12);
    let top = narrow ? 24 : 6;
    const upside = b < a;
    const bands = [
      { look: 'model', name: 'A: is it soft?', note: `squash(${sum(weight, a)})`, of: (day: number) => neuron(a, day), at: (row: (typeof rows)[number]) => row.soft, turn: a, low: 0, sign: '' },
      { look: 'model', name: 'B: is it brown?', note: `squash(${sum(weight, b)})`, of: (day: number) => neuron(b, day), at: (row: (typeof rows)[number]) => row.brown, turn: b, low: 0, sign: '−' },
      { look: 'answer', name: 'A − B: is it ready?', note: 'yes if it is over 0.5', of: (day: number) => neuron(a, day) - neuron(b, day), at: (row: (typeof rows)[number]) => row.answer, turn: 0, low: upside ? -1 : 0, sign: '=' },
    ];
    for (const { look, name, note, of, at, turn, low, sign } of bands) {
      const bottom = top + high, y = (value: number) => bottom - (value - low) * high;
      if (narrow) parts.push(words(0, top - 9, name, 'strong'), words(width, top - 9, note, 'end'));
      else parts.push(words(22, top + 22, name, 'strong'), words(22, top + 41, note), sign && words(0, top + 23, sign, 'sign'));
      parts.push(`<rect x="${left}" y="${top}" width="${width - left}" height="${high}" class="band"/>`);
      for (const day of DAYS.slice(1)) parts.push(line([[x(day - 0.5), top], [x(day - 0.5), bottom]], 'rule'));
      if (look === 'answer' && !upside) parts.push(line([[left, y(0.5)], [width, y(0.5)]], 'half'));
      parts.push(narrow ? words(3, y(0) + (low ? 14 : -4), '0') : words(left - 8, y(0) + 4, '0', 'end')); // the line of 0
      if (turn > 0.5 && turn < 9.5) parts.push(line([[x(turn), top], [x(turn), bottom]], 'turn'));
      const height = (day: number) => Number(y(of(day)).toFixed(1));
      // points in the middle of a level stretch are left out
      const curve = fine.filter((day, i) => !i || i === fine.length - 1 || height(day) !== height(fine[i - 1]) || height(day) !== height(fine[i + 1])).map(day => [x(day), height(day)] as const);
      parts.push(`<path class="under ${look}" d="M${x(0.5)} ${y(0)}${curve.map(([px, py]) => `L${px.toFixed(1)} ${py.toFixed(1)}`).join('')}L${x(9.5)} ${y(0)}Z"/>`, line(curve, `curve ${look}`));
      for (const row of rows) {
        const value = at(row);
        parts.push(dot(x(row.day), y(value), 4, `point ${look === 'model' ? '' : row.right ? 'right' : 'wrong'}`));
        if (narrow && low && row.day % 2 === 0) continue; // with a minus in front, only every second number has room on a phone
        parts.push(words(x(row.day), bottom + 16, say(value), `mid value${look === 'answer' ? ' strong' : ''}`));
      }
      top = bottom + (narrow ? 49 : 32);
    }
    // the avocados, and whether the answer was right
    if (narrow) parts.push(words(0, top - 9, 'What it really was. Green means ready.', 'strong'));
    else parts.push(words(22, top + 15, 'What it really was', 'strong'), words(22, top + 34, 'green means ready'));
    for (const { day, right } of rows) {
      const ready = READY[day - 1], cx = x(day), cy = top + 17;
      parts.push(`<g transform="translate(${cx.toFixed(1)} ${cy})"><path class="avocado${ready ? ' ripe' : ''}" d="${AVOCADO}"/><circle cy="4.5" r="3.8" class="pit"/></g>`, words(cx, top + 48, narrow ? String(day) : `day ${day}`, 'mid'));
      const my = top + 65;
      parts.push(right ? line([[cx - 5, my], [cx - 1.5, my + 4], [cx + 6, my - 5]], 'mark right') : `<path class="mark wrong" d="M${cx - 5} ${my - 5}l10 10m0 -10l-10 10"/>`);
    }
    if (!narrow) parts.push(words(22, top + 69, 'Is the answer right?', 'strong'));
    return [parts.join(''), top + 74];
  });

  const score = make('p', 'sentence'), text = told();
  function show() {
    picture.redraw();
    const rows = answers(), wrong = rows.filter(({ right }) => !right), good = 9 - wrong.length, five = rows[4];
    score.textContent = `${good} of 9 days right`;
    score.classList.toggle('all', good === 9);
    const missed = wrong.filter(({ day }) => READY[day - 1]).map(({ day }) => day), extra = wrong.filter(({ day }) => !READY[day - 1]).map(({ day }) => day);
    const last = `On day 5, A is ${say(five.soft)} and B is ${say(five.brown)}, so the answer is ${say(five.answer)}.`;
    text.textContent =
      good === 9 ? `A says it is soft, B says it isn’t brown yet. ${last} That is a bump: up, then down again.`
      : b < a ? 'B turns on before A, so the bump hangs upside down. Now A − B is never over 0, and the answer is no on every day.'
      : !extra.length && missed.length === 3 ? (a === b ? 'A and B turn on together and cancel each other. The answer is no on every day.' : `The answer never gets over 0.5, so it is no on every day. ${last}`)
      : b > 9.5 && a < 9 ? `B doesn’t turn on in these nine days, so only A counts. It goes up once and stays up: yes on ${list(extra)} as well.${good === 6 ? ' Always saying no also gets 6 days right.' : ''}`
      : `${extra.length ? `It says yes on ${list(extra)}, which ${extra.length > 1 ? 'were' : 'was'} not ready.` : ''}${extra.length && missed.length ? ' ' : ''}${missed.length ? `It says no on ${list(missed)}, which ${missed.length > 1 ? 'were' : 'was'} ready.` : ''}`;
  }

  const controls = settings(
    ['A turns on at day', slider('Neuron A turns on at day', TURNS, TURNS.indexOf(a), String, value => { a = value; show(); })],
    ['B turns on at day', slider('Neuron B turns on at day', TURNS, TURNS.indexOf(b), String, value => { b = value; show(); })],
    ['How sudden (weight)', choices('How suddenly both turn on: the weight of the day', WEIGHTS.map(value => [value, value] as const), '2', value => { weight = Number(value); show(); })],
  );
  const lead = make('p', 'ask', 'Move B until all nine days are right.');
  show();
  panel.replaceChildren(lead, controls, picture.element, score, text);
}
