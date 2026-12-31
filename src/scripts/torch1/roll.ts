// "How big should a step be?": a ball on the bowl of the three rides. Each step is real arithmetic: new dial = dial − learning rate × slope.
import { calm, make, settings } from '../demo';
import { graph } from './graph';
import { inSum, lossAt, num, slopeAt } from './rides';

const RATES = [0.002, 0.02, 0.05, 0.1, 0.14, 0.15], FIRST = 2, FROM = 2, GOAL = 3, MANY = 20, CELLS = MANY + 1;
/** How far the picture reaches to each side of the goal at first. It shows more when the ball climbs out. */
const NEAR = 1.25;
/** When the ball is this far away, we stop: it will never come back. */
const LOST = 250;
/** The bowl has the same shape at every size of the picture, so only the numbers along its sides change. */
const BOWL = Array.from({ length: 49 }, (_, i) => i / 24 - 1);

/** Round steps for the numbers along a side, about `count` of them. */
function round(from: number, to: number, count: number) {
  const rough = (to - from) / count, ten = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 5, 10].map(n => n * ten).find(n => n >= rough * 0.99)!;
  return Array.from({ length: Math.floor(to / step) - Math.ceil(from / step) + 1 }, (_, i) => (Math.ceil(from / step) + i) * step);
}
/** The dial in a cell: three decimals while they fit. */
const inCell = (w: number) => (Math.abs(w) < 100 ? w.toFixed(Math.abs(w) < 9.9995 ? 3 : 1).replace('-', '−') : num(w, 0));

/** The same inside a sentence or a sum, without zeros at the end. */
const plain = (w: number) => (Math.abs(w) < 9.9995 ? num(w, 3) : inCell(w));

export function roll(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let rate = RATES[FIRST], path = [FROM], reach = NEAR, turn = 0, busy = false;
  const after = new Map<number, number>();

  const task = make('p', 'task');

  /* one button for each learning rate. It also keeps the result that the reader got with it. */
  const rates = make('div', 'rates');
  rates.setAttribute('role', 'group');
  rates.setAttribute('aria-label', 'The learning rate');
  const buttons = RATES.map(value => {
    const button = make('button'), result = make('span', '', '?');
    button.append(make('b', '', String(value)), result);
    button.addEventListener('click', () => { rate = value; restart(); });
    rates.append(button);
    return { value, button, result };
  });

  /* the bowl */
  const chart = graph('slopes', [GOAL - NEAR, GOAL + NEAR], [0, 1]), bowl = chart.line('curve'), goal = chart.line('goal'), tangent = chart.line('tangent'), trail = chart.line('trail'), dots = chart.dots('tried'), ball = chart.item('dot now');
  chart.item('side', 'loss');
  chart.item('side under', 'dial');
  chart.item('goal-at', `goal: ${GOAL}`);

  /* the sum of the last step, and the dial after each one */
  const sum = make('p', 'sum'), list = make('ol', 'after'), look = make('p', 'look'), said = make('p', 'unseen');
  const cells = Array.from({ length: CELLS }, () => { const cell = make('li'); cell.append(make('span'), make('b')); list.append(cell); return cell; });
  list.setAttribute('aria-label', 'The dial after each step');
  said.setAttribute('aria-live', 'polite');

  const one = make('button', 'act', 'One step'), many = make('button', 'act', 'Twenty steps'), again = make('button', 'act plain', 'Start again'), acts = make('p', 'acts');
  acts.append(one, many, again);

  /** Draws the ball at the dial value w while the picture reaches `reach` to both sides. */
  function picture(w: number, done: number) {
    const from = GOAL - reach, to = GOAL + reach, top = lossAt(to);
    chart.view([from, to], [0, top]);
    chart.ticks(round(from, to, 5), round(0, top, 4), value => num(value));
    bowl(BOWL.map(part => [GOAL + part * reach, lossAt(GOAL + part * reach)] as const));
    goal([[GOAL, 0], [GOAL, top]]);
    const past = path.slice(Math.max(0, done - 200), done + 1).map(value => [value, lossAt(value)] as const);
    trail([...past, [w, lossAt(w)]]);
    dots(past);
    chart.put(ball, w, lossAt(w));
    // The slope as a short line of always the same length, which lies along the hill under the ball.
    const { clientWidth: wide, clientHeight: high } = chart.box, slope = slopeAt(w), lean = Math.hypot(1, (slope * high * (to - from)) / (wide * top)), half = (24 * (to - from)) / ((wide || 1) * lean);
    tangent([[w - half, lossAt(w) - slope * half], [w + half, lossAt(w) + slope * half]]);
  }

  /** What became of the ball so far, in words. */
  function words() {
    const n = path.length - 1, w = path[n];
    if (!n) return `The dial starts at ${FROM}, where the slope is ${num(slopeAt(FROM))}. The minus says: the loss falls when the dial goes up.`;
    const off = Math.abs(w - GOAL), before = Math.abs(path[n - 1] - GOAL), crossed = (w - GOAL) * (path[n - 1] - GOAL) < 0, there = path.findIndex(value => Math.abs(value - GOAL) < 0.01), loss = lossAt(w);
    const where = `After ${n === 1 ? 'one step' : `${n.toLocaleString('en')} steps`} the dial is at ${plain(w)}`;
    if (off > before * 1.0001) return `${where} and the loss is ${num(loss, loss < 100 ? 2 : 0)}. ${off > LOST ? 'It will never come back, so we stop here.' : `Every jump lands further from the goal than the one before.${reach > NEAR ? ' The picture had to zoom out.' : ''}`}`;
    if (there > 0) return `${where}. It has been within 0.01 of the goal since step ${there}.${crossed ? ' It stepped over the goal each time, but the jumps got smaller.' : ' The steps got smaller by themselves, because the bowl gets flatter.'}`;
    if (crossed) return `${where}. It jumps over the goal to the other side, and lands ${off > 0.9 * before ? 'only a little closer each time.' : 'closer than before.'}`;
    return `${where}. ${off > 0.95 * before ? 'The steps are tiny, so the goal is still far away.' : 'It is on its way, and each step is smaller than the one before.'}`;
  }
  function next() {
    if (after.size === RATES.length) return 'Too small and it crawls. Too big and it jumps from side to side, or away for good.';
    if (!after.size) return 'The learning rate is 0.05. Take one step, then twenty. Does the dial get to 3?';
    return `Now try another learning rate. Which ones bring the dial to 3? ${after.size} of ${RATES.length} tried.`;
  }

  function show(done = path.length - 1) {
    const first = Math.max(0, done - MANY);
    cells.forEach((cell, i) => {
      const step = first + i, value = path[step], there = step <= done;
      cell.firstChild!.textContent = step ? String(step) : 'start';
      cell.lastChild!.textContent = there ? inCell(value) : '';
      cell.className = there ? (step === done ? 'now' : '') : 'later';
      cell.setAttribute('aria-hidden', String(!there));
      // green near the goal, red when it is further away than at the start
      const off = there ? Math.abs(value - GOAL) : 1;
      cell.style.setProperty('--near', Math.max(0, 1 - off / 0.6).toFixed(2));
      cell.style.setProperty('--far', Math.min(1, Math.max(0, (off - 1) / 1.5)).toFixed(2));
    });
    const w = path[Math.max(0, done - 1)], slope = slopeAt(w), result = path[done];
    const part = (look: string, text: string, name: string) => { const box = make('span', look); box.append(make('b', '', text), make('span', '', name)); return box; };
    const sign = (text: string) => make('i', '', text);
    sum.replaceChildren(part('violet', plain(w), 'dial'), sign('−'), part('amber', String(rate), 'learning rate'), sign('×'), part('coral', inSum(slope, Math.abs(slope) < 10 ? 3 : Math.abs(slope) < 1000 ? 1 : 0), 'slope'), sign('='), part(done ? 'violet' : 'later', done ? plain(result) : '?', 'new dial'));
  }
  /** Everything that only changes when the ball lies still. */
  function rest(speak = true) {
    const n = path.length - 1;
    if (n >= MANY) after.set(rate, path[MANY]);
    for (const { value, button, result } of buttons) {
      const w = after.get(value);
      button.setAttribute('aria-pressed', String(value === rate));
      button.setAttribute('aria-label', `Learning rate ${value}${w === undefined ? '' : `, dial after ${MANY} steps: ${num(w, 3)}`}`);
      result.textContent = w === undefined ? '?' : inCell(w);
      result.className = w === undefined ? '' : Math.abs(w - GOAL) < 0.01 ? 'good' : 'bad';
    }
    one.disabled = many.disabled = Math.abs(path[n] - GOAL) > LOST;
    task.textContent = next();
    look.textContent = words();
    if (speak) said.textContent = `${look.textContent} ${task.textContent}`;
  }

  function restart() {
    turn++;
    busy = false;
    [path, reach] = [[FROM], NEAR];
    picture(FROM, 0);
    show();
    rest();
  }

  async function steps(count: number) {
    const mine = ++turn, time = count > 1 ? 150 : 450;
    let done = path.length - 1;
    busy = true;
    for (let i = 0; i < count; i++) path.push(path.at(-1)! - rate * slopeAt(path.at(-1)!));
    const wide = (value: number) => Math.max(reach, Math.abs(value - GOAL) * 1.12);
    if (calm.matches) { reach = Math.max(...path.slice(done).map(wide)); done = path.length - 1; }
    while (done < path.length - 1) {
      const from = path[done], to = path[done + 1], reached = reach, target = wide(to);
      const start = performance.now();
      for (let p = 0; p < 1;) {
        const now = await new Promise<number>(requestAnimationFrame);
        if (mine !== turn) return;
        p = Math.min(1, Math.max(0, (now - start) / time));
        const eased = p * p * (3 - 2 * p);
        reach = reached + (target - reached) * eased;
        picture(from + (to - from) * eased, done);
      }
      show(++done);
    }
    busy = false;
    picture(path.at(-1)!, path.length - 1);
    show();
    rest();
  }
  one.addEventListener('click', () => steps(1));
  many.addEventListener('click', () => steps(MANY));
  again.addEventListener('click', restart);

  const board = make('div', 'board');
  board.append(chart.box, list);
  const controls = settings(['Learning rate', rates]);
  controls.firstElementChild!.append(make('span', '', 'and the dial after 20 steps'));
  panel.replaceChildren(task, controls, board, sum, acts, look, said);
  picture(FROM, 0);
  show();
  rest(false);
  // The slope line keeps its length when the figure changes its width.
  new ResizeObserver(() => { if (!busy) picture(path.at(-1)!, path.length - 1); }).observe(chart.box);
}
