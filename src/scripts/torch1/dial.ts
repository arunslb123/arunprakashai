// "Turn it yourself": one dial, three rides. Every place where the dial has been leaves a dot, and the dots draw the bowl.
import { make, slider } from '../demo';
import { graph } from './graph';
import { errorsAt, FLOORS, lossAt, num, SECONDS } from './rides';

const LAST = 60, START = 10, GOAL = 30, SWEEP = 270;
/** The dial has 61 places, from 0 to 6 in tenths. */
const at = (place: number) => place / 10;

/** How far off a guess is, with its sign, or nothing when it is right. */
const signed = (error: number) => (Math.abs(error) < 0.05 ? '' : `${error > 0 ? '+' : ''}${num(error)}`);

/** A knob that shows where the dial stands. It can be turned with the mouse or a finger too. */
function knob(turned: (place: number, through: boolean) => void) {
  const box = make('div', 'knob'), marks = Array.from({ length: 7 }, (_, i) => {
    const turn = -SWEEP / 2 + (SWEEP * i) / 6, [x, y] = [Math.sin, Math.cos].map(part => (part((turn * Math.PI) / 180) * 58).toFixed(1));
    return `<path transform="rotate(${turn})" d="M0-43V-48"/><text x="${x}" y="${-Number(y)}">${i}</text>`;
  }).join('');
  box.setAttribute('aria-hidden', 'true'); // the slider does the same
  box.innerHTML = `<svg viewBox="-50 -50 100 100">${marks}<circle r="37"/><path class="hand" d="M0-4V-31"/></svg>`;
  const hand = box.querySelector<SVGElement>('.hand')!;
  let place = 0;
  const follow = (event: PointerEvent, through = true) => {
    const { left, top, width, height } = box.getBoundingClientRect(), angle = (Math.atan2(event.clientX - left - width / 2, top + height / 2 - event.clientY) * 180) / Math.PI;
    const to = Math.round(Math.max(0, Math.min(1, angle / SWEEP + 0.5)) * LAST);
    if (!through || Math.abs(to - place) < LAST / 2) turned(to, through); // not from one end to the other across the gap at the bottom
  };
  box.addEventListener('pointerdown', event => { box.setPointerCapture(event.pointerId); event.preventDefault(); follow(event, false); }); // the hand jumps to where the finger is
  box.addEventListener('pointermove', event => { if (box.hasPointerCapture(event.pointerId)) follow(event); });
  return { box, show: (to: number) => { place = to; hand.setAttribute('transform', `rotate(${-SWEEP / 2 + (SWEEP * to) / LAST})`); } };
}

export function dial(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let place = START, rested = START, jump = false, timer = 0;
  const tried = new Set([START]);

  /* the task, and the model itself: one dial that multiplies */
  const task = make('p', 'task'), rule = make('p', 'small'), dialSays = make('b'), head = make('div', 'turn'), words = make('div');
  rule.append('The model: guess = ', dialSays, ' × floors');
  words.append(task, rule);
  const turner = knob((to, through) => { if (to !== place) { input.value = String(to); go(to, through); } });
  head.append(turner.box, words);

  /* left: the rides, the model's line and how far off it is */
  const rides = graph('rides', [0, 4.7], [0, 25]), line = rides.line('model'), sticks = FLOORS.map(() => rides.item('off')), misses = FLOORS.map(() => rides.item('miss'));
  rides.ticks([0, 1, 2, 3, 4], [0, 6, 12, 18, 24]);
  rides.item('side', 'seconds');
  rides.item('side under end', 'floors');
  const guessed = FLOORS.map(() => rides.item('dot green'));
  FLOORS.forEach((floors, i) => rides.put(rides.item('dot blue'), floors, SECONDS[i]));
  const left = make('div'), key = make('p', 'key');
  for (const [look, text] of [['blue', 'stopwatch'], ['green', 'guess'], ['coral', 'error, squared']]) { const item = make('span'); item.append(make('i', look), text); key.append(item); }
  left.append(make('p', 'chart-title', 'Three rides, three guesses'), key, rides.box);

  /* right: a dot for the loss at every place where the dial has been. The slider is the scale under it. */
  const bowl = graph('bowl', [0, 6], [0, 66]), drop = bowl.line('drop'), dots = bowl.dots('tried'), hint = bowl.item('hint', 'Every setting you try leaves a dot here.'), now = bowl.item('dot now'), value = bowl.item('value');
  bowl.ticks([], [0, 20, 40, 60]);
  bowl.item('side', 'loss');
  const right = make('div'), count = make('p', 'small'), scale = make('div', 'scale'), control = slider('The dial', Array.from({ length: LAST + 1 }, (_, i) => i), START, i => `${num(at(i))}, the loss is ${num(lossAt(at(i)))}`, i => { go(i, !jump); jump = false; });
  const input = control.querySelector('input')!, numbers = make('div', 'numbers-under');
  numbers.append(...Array.from({ length: 7 }, (_, i) => make('span', '', String(i))));
  numbers.setAttribute('aria-hidden', 'true');
  scale.append(make('span', 'side under', 'dial'));
  scale.append(control, numbers);
  input.addEventListener('pointerdown', () => { jump = true; }); // the first move after a press is a jump to that place, not a turn through all the places between
  right.append(make('p', 'chart-title', 'The loss at each setting you tried'), count, bowl.box, scale);

  /* the sums */
  const table = make('table'), body = table.createTBody(), foot = table.createTFoot().insertRow();
  const headings = table.createTHead().insertRow();
  for (const name of ['Floors', 'Guess', 'Stopwatch', 'Error', 'Squared']) { const cell = make('th', '', name); cell.scope = 'col'; headings.append(cell); }
  const rows = FLOORS.map((floors, i) => {
    const row = body.insertRow(), first = make('th', '', String(floors));
    first.scope = 'row';
    row.append(first);
    const [guess, real, off, square] = ['guess', '', 'wrong', 'wrong'].map(look => { const cell = row.insertCell(); cell.className = look; return cell; });
    real.textContent = `${SECONDS[i]} s`;
    return { guess, off, square };
  });
  const total = make('th', '', 'Their mean is the loss'), loss = make('td', 'loss');
  total.colSpan = 2;
  loss.colSpan = 3;
  total.scope = 'row';
  foot.append(total, loss);
  const sums = make('div', 'table'), look = make('p', 'look'), said = make('p', 'unseen');
  sums.append(table);
  said.setAttribute('aria-live', 'polite');

  /** What to try next. It moves on when the reader rests, not while the dial goes by. */
  let found = false;
  function next() {
    if (place === GOAL) found = true;
    if (!found) return 'Turn the dial until the loss is 0.';
    if (tried.size === LAST + 1) return 'The whole bowl, made of your own tries. Its lowest place is at 3.';
    if (!tried.has(50)) return 'Found it. At 1 the loss was 28. Guess it for 5, then turn there.';
    const before = place === GOAL ? 'Found it, the loss is 0. At 1 and at 5 it was 28.' : place === 50 ? '28 again, as at 1.' : 'At 5 the loss was 28, the same as at 1.';
    return `${before} Now turn from one end to the other.`;
  }

  function show() {
    const w = at(place), errors = errorsAt(w), result = lossAt(w), size = errors.map(error => num(Math.abs(error)));
    turner.show(place);
    dialSays.textContent = num(w);
    line([[0, 0], [4.7, w * 4.7]]);
    FLOORS.forEach((floors, i) => {
      const guess = w * floors, error = errors[i];
      rides.put(guessed[i], floors, guess);
      rides.put(sticks[i], floors, Math.min(guess, SECONDS[i]));
      sticks[i].style.height = rides.high(Math.abs(error));
      misses[i].textContent = signed(error);
      rides.put(misses[i], floors, SECONDS[i]);
      misses[i].classList.toggle('under', error > 0); // on the side of the dot where the model’s line isn’t
      const { guess: said, off, square } = rows[i];
      said.replaceChildren(make('span', '', `${num(w)} × ${floors} = `), `${num(guess)} s`);
      off.textContent = `${signed(error) || 0} s`;
      square.textContent = num(error ** 2);
    });
    dots([...tried].sort((a, b) => a - b).map(i => [at(i), lossAt(at(i))] as const));
    drop([[w, 0], [w, result]]);
    bowl.put(now, w, result);
    bowl.put(value, w, result);
    value.textContent = num(result);
    value.classList.toggle('before', place > GOAL); // always on the inner side of the bowl, where no dots are
    hint.hidden = tried.size > 4;
    loss.replaceChildren(make('span', '', `(${errors.map(error => num(error ** 2)).join(' + ')}) ÷ 3 = `), num(result));
    count.textContent = `${tried.size} of ${LAST + 1} settings tried`;
    const before = lossAt(at(rested)), start = tried.size === 1;
    const step = start ? 'Which way would you turn it?' : place === rested ? '' : Math.abs(result - before) < 1e-9 ? `At ${num(at(rested))} it was the same: too high is as bad as too low.` : `${result < before ? 'Better' : 'Worse'} than the ${num(before)} before.`;
    look.textContent = `Dial at ${num(w)}: the loss is ${num(result)}. ${place === GOAL ? 'Every guess is right.' : `The guesses are ${size[0]}, ${size[1]} and ${size[2]} seconds too ${w < 3 ? 'low' : 'high'}.`} ${step}`.trim();
  }

  function go(to: number, through: boolean) {
    // While the dial is being turned, it passes every place on its way.
    if (through) for (let i = Math.min(place, to); i <= Math.max(place, to); i++) tried.add(i);
    tried.add(to);
    place = to;
    show();
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      task.textContent = next();
      said.textContent = `${look.textContent} ${task.textContent}`;
      rested = place;
    }, 450);
  }

  const two = make('div', 'two');
  two.append(left, right);
  task.textContent = next();
  show();
  panel.replaceChildren(head, two, look, sums, said);
}
