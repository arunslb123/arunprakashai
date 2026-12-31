// torch2:draw. The reader draws a digit, and the network of the post (784, 32, 10) reads it here in the browser: the 28 × 28 grey values that it gets, its 32 neurons and its ten shares.
// With "Put it in the middle for me" the drawing is made as large as the digits it learned from and put where those are. Without it, the network gets the drawing where it is.
import { choices, make, near } from '../demo';
import { greyOf, layersOf, load, ready, softmax, type Net, type Ready } from './net';
import { moved, pad, paint, SIDE, type Picture } from './pad';

/** The ready digits on the buttons. The first one is there from the start, and once more in a corner. */
const PICKS = [7, 2, 3, 5, 9];
/** A neuron with this much is drawn full. In half of the test digits the strongest one gives about 7. */
const FULL = 8;

/** Whole percents, but never 100% for a network that is only nearly sure. */
export const percent = (share: number) => (share >= 0.9995 ? 'over 99.9%' : share >= 0.985 ? `${(100 * share).toFixed(1)}%` : `${Math.round(100 * share)}%`);
const short = (share: number) => percent(share).replace('over ', '>');

/** The picture pushed into the top left corner, as far as it goes without losing ink. */
function corner(grey: Picture) {
  let left = SIDE, top = SIDE;
  grey.forEach((dark, i) => { if (dark) { left = Math.min(left, i % SIDE); top = Math.min(top, Math.floor(i / SIDE)); } });
  return { grey: moved(grey, -left, -top), left, top };
}

export function draw(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let net: Net | undefined, middle = true, truth: number | undefined, away = '', pause = 0;

  /* 1. The square, with ready digits for a reader who doesn't want to draw. */
  const square = pad('Square to draw a digit in', () => { if (square.drawn) { truth = undefined; mark(); } read(); });
  const wipe = make('button', 'wipe', 'Wipe it clean');
  wipe.addEventListener('click', () => { truth = undefined; mark(); square.clear(); });
  const picks = make('div', 'picks');
  picks.setAttribute('role', 'group');
  picks.setAttribute('aria-label', 'Ready digits');
  const mark = (pressed?: Element) => { for (const button of picks.children) button.setAttribute('aria-pressed', String(button === pressed)); };

  /* 2. to 4. What the network gets, its neurons, its answer. */
  const seen = make('canvas', 'seen'), neurons = make('div', 'neurons'), cells = Array.from({ length: 32 }, () => make('i')), on = make('p', 'small on');
  seen.setAttribute('role', 'img');
  seen.setAttribute('aria-label', 'What the network gets: the drawing as 28 rows of 28 grey values');
  neurons.setAttribute('aria-hidden', 'true');
  neurons.append(...cells);
  const answer = make('p', 'sentence'), bars = make('ol', 'ten'), rows = Array.from({ length: 10 }, (_, digit) => {
    const row = make('li'), track = make('span', 'track'), bar = make('i'), value = make('span', 'value');
    track.append(bar);
    row.append(make('b', '', String(digit)), track, value);
    bars.append(row);
    return { row, bar, value };
  });
  const text = make('p', 'told'), aloud = make('p', 'unseen');
  aloud.setAttribute('aria-live', 'polite');

  function read() {
    const empty = square.empty, grey = square.picture({ middle });
    paint(seen, grey);
    if (!net) return;
    const [hidden, scores] = layersOf(net, grey), shares = softmax(scores), order = shares.map((_, digit) => digit).sort((a, b) => shares[b] - shares[a]), [best, second] = order;
    cells.forEach((cell, i) => cell.style.setProperty('--v', String(empty ? 0 : Math.min(1, hidden[i] / FULL))));
    on.textContent = empty ? 'none is on' : `${hidden.filter(value => value > 0).length} are on`;
    const wrong = truth !== undefined && best !== truth;
    rows.forEach(({ row, bar, value }, digit) => {
      bar.style.width = `${empty ? 0 : 100 * shares[digit]}%`;
      value.textContent = empty ? '' : short(shares[digit]);
      row.className = empty ? '' : digit === best ? (wrong ? 'wrong' : 'best') : digit === truth ? 'truth' : '';
    });
    answer.textContent = empty ? 'Nothing to read yet' : `It says ${best}`;
    const sure = shares[best], doubt = `It isn’t sure: ${percent(sure)} for ${best}, ${percent(shares[second])} for ${second}.`;
    text.textContent = empty ? 'Draw a digit in the square.'
      : truth === undefined ? `${sure < 0.7 ? doubt : `It is ${percent(sure)} sure.`} ${middle ? 'It got your drawing at the size of an MNIST digit, in the middle.' : 'It got your drawing as it is, where you put it.'}`
      : wrong ? `It is ${percent(sure)} sure, and it is wrong. This is the same ${truth} as before, only moved${away}.`
      : away && middle ? 'Right, because we put it back in the middle first. Now switch that off.'
      : `It is ${percent(sure)} sure, and it is right. This is a real digit from the test set.`;
    clearTimeout(pause);
    pause = window.setTimeout(() => { aloud.textContent = `${answer.textContent}. ${text.textContent}`; }, 700);
  }

  /** Buttons with the ready digits as small pictures. */
  function offer(all: Ready[]) {
    const put = (grey: Picture, digit: number, name: string, where = '') => {
      const button = make('button'), small = make('canvas');
      paint(small, grey);
      small.style.imageRendering = 'auto';
      button.append(small);
      button.setAttribute('aria-label', name);
      button.title = name;
      button.addEventListener('click', () => { truth = digit; away = where; mark(button); square.show(grey); });
      picks.append(button);
      return button;
    };
    PICKS.forEach((digit, i) => {
      const found = all.find(one => one.digit === digit);
      if (!found) return;
      const button = put(greyOf(found.pixels), digit, `A real ${digit}`);
      if (!i && square.empty) button.click();
    });
    const first = all.find(one => one.digit === PICKS[0]);
    if (!first) return;
    const pushed = corner(greyOf(first.pixels));
    put(pushed.grey, first.digit, `The same ${first.digit} in a corner`, ` ${pushed.left} squares left and ${pushed.top} up`);
    mark(picks.firstElementChild!);
  }

  const step = (number: string, name: string, ...parts: HTMLElement[]) => {
    const box = make('div', 'step'), title = make('p', 'what');
    title.append(make('b', '', number), ` ${name}`);
    box.append(title, ...parts);
    return box;
  };
  const ask = make('p', 'ask', 'Draw a digit in the square. The network reads it while you draw.');
  const controls = make('div', 'settings'), names = ['Or take a real one', 'Put it in the middle for me'].map(name => { const label = make('span', 'name', name); label.setAttribute('aria-hidden', 'true'); return label; });
  controls.append(names[0], picks, names[1], choices('Put it in the middle for me', [['yes', 'On'], ['no', 'Off']] as const, 'yes', value => { middle = value === 'yes'; read(); }));
  const stage = make('div', 'stage'), inside = make('div', 'inside');
  inside.append(step('2', 'What it gets', seen), step('3', 'Its 32 neurons', neurons, on));
  stage.append(step('1', 'Your drawing', square.element, wipe), inside, step('4', 'Its ten shares', answer, bars));
  panel.replaceChildren(ask, controls, stage, text, aloud);
  paint(seen, new Float32Array(SIDE * SIDE));
  text.textContent = 'The network is loading.';

  near(figure, () => {
    const fail = () => { text.textContent = 'The weights didn’t load. Check the connection and load the page again.'; };
    ready('digits-examples').then(offer).catch(() => {});
    load('digits-plain').then(loaded => { net = loaded; read(); }).catch(fail);
  });
}
