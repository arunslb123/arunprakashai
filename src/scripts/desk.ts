// The figure in the RNN to transformer post where the reader sends tokens to the 1,536 experts of one layer of River-1-Base.
// The experts are picked at random here, with the same start each time. The post holds a still example, and this script puts the working one in its place.
import { calm, make, wait } from './demo';

const EXPERTS = 1536, PICKED = 16, COLUMNS = 64;
const count = (value: number) => value.toLocaleString('en-US');
const squares = (experts: Iterable<number>) => [...experts].map(expert => `M${expert % COLUMNS + 0.1} ${Math.floor(expert / COLUMNS) + 0.1}h.8v.8h-.8z`).join('');
/** The same row of random numbers from 0 to 1 for the same start. */
function dice(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="desk"]')) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const title = panel.querySelector('.chart-title')!, [now, before] = panel.querySelectorAll('path'), [works, needed] = panel.querySelectorAll('.key b');
  let roll = dice(7), used = new Set<number>(), busy = new Set<number>(), tokens = 0, goal = 1, run = 0;

  function send() {
    busy = new Set();
    while (busy.size < PICKED) busy.add(Math.floor(roll() * EXPERTS));
    busy.forEach(expert => used.add(expert));
    tokens++;
  }
  function show() {
    title.textContent = `The experts of one layer, after ${count(tokens)} token${tokens === 1 ? '' : 's'}`;
    now.setAttribute('d', squares(busy));
    before.setAttribute('d', squares([...used].filter(expert => !busy.has(expert))));
    works.textContent = count(PICKED);
    needed.textContent = count(used.size);
  }
  const said = make('p', 'unseen');
  said.setAttribute('aria-live', 'polite');
  /** Pressing again while tokens are on their way adds to them. */
  async function more(extra: number) {
    const idle = tokens === goal, mine = run, step = calm.matches ? extra : Math.ceil(extra / 30);
    goal += extra;
    if (!idle) return;
    while (tokens < goal) {
      for (let k = 0; k < step && tokens < goal; k++) send();
      show();
      if (tokens < goal) await wait(35);
      if (mine !== run) return; // “Start again” was pressed meanwhile
    }
    said.textContent = `After ${count(tokens)} tokens, ${count(used.size)} of ${count(EXPERTS)} experts have been needed`;
  }
  function start() { run++; roll = dice(7); used = new Set(); tokens = 0; goal = 1; send(); show(); }

  const row = make('div', 'send');
  for (const [name, press] of [['Next token', () => more(1)], ['100 more', () => more(100)], ['Start again', start]] as const) {
    const button = make('button', name === 'Start again' ? 'act quiet' : 'act', name);
    button.addEventListener('click', press);
    row.append(button);
  }
  panel.querySelector('.key')!.after(row);
  panel.append(said);
  start();
}
