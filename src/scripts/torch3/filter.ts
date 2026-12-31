// data-demo="torch3:filter": a window of 3 × 3 slides over a picture. The reader sets its nine weights and sees the map of sums change,
// and puts the window on one place to see the nine products and their sum. All of it is worked out here, nothing is recorded.
// digits.json holds three digits of the MNIST test set, with their grey values rounded to one place: . is 0, 3 is 0.3 and # is 1.
import digits from './digits.json';
import { calm, choices, make, near, settings } from '../demo';
import { load } from './load';
import { colours, paint, thin, write } from './paint';

type Picture = { name: string; size: number; dots: number[] };
const SMALL: Picture = { name: 'the small 7', size: 5, dots: [...'1111100001000100010000100'].map(Number) };
const PICTURES: Picture[] = [
  ...digits.map(({ digit, rows }) => ({ name: `a handwritten ${digit}`, size: rows.length, dots: [...rows.join('')].map(dot => (dot === '.' ? 0 : dot === '#' ? 1 : Number(dot) / 10)) })),
  SMALL,
];
/** The ready filters. A last button holds the 16 that the trained network found by itself, one after the other. */
const READY: [name: string, weights: number[]][] = [
  ['Flat edge', [1, 1, 1, 0, 0, 0, -1, -1, -1]],
  ['Upright edge', [1, 0, -1, 1, 0, -1, 1, 0, -1]],
  ['Slanted edge', [1, 1, 0, 1, 0, -1, 0, -1, -1]],
  ['Blur', Array(9).fill(0.1)],
];
const PLACES = ['top left', 'top middle', 'top right', 'middle left', 'middle', 'middle right', 'bottom left', 'bottom middle', 'bottom right'];
const PACE = 0.1; // places of the window for each millisecond of the walk
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);

/** What a filter looks for, read off its nine weights. */
type Kind = 'empty' | 'same' | 'moved' | 'blur' | 'lower' | 'upper' | 'left' | 'right' | 'slanted' | 'ink' | 'paper' | 'other';
function kindOf(w: number[]): { kind: Kind; text: string } {
  const down = w[6] + w[7] + w[8] - w[0] - w[1] - w[2], right = w[2] + w[5] + w[8] - w[0] - w[3] - w[6], all = sum(w), used = w.filter(Boolean);
  if (!used.length) return { kind: 'empty', text: 'Nine zeros: every sum is 0, and the map is empty.' };
  if (used.length === 1 && used[0] > 0) return w[4] ? { kind: 'same', text: 'Only the middle counts, so the map is the picture itself.' } : { kind: 'moved', text: 'Only one place counts, so the map is the picture, moved by one pixel.' };
  if (used.length === 9 && used.every(value => value > 0 && value === used[0])) return { kind: 'blur', text: 'All nine count the same, so each sum mixes a pixel with its neighbours. The map is a blurred picture.' };
  const lean = Math.hypot(down, right);
  if (Math.abs(all) < 1.5 && lean >= 2.5) {
    // the ink has to be where the weights are above 0, and the edge is on the other side of it
    const eighth = ((Math.round(Math.atan2(down, right) / (Math.PI / 4)) % 8) + 8) % 8;
    const [kind, edge] = ([
      ['left', 'the left edge of upright strokes'], ['slanted', 'the upper left edge of slanted strokes'], ['upper', 'the upper edge of flat strokes'], ['slanted', 'the upper right edge of slanted strokes'],
      ['right', 'the right edge of upright strokes'], ['slanted', 'the lower right edge of slanted strokes'], ['lower', 'the lower edge of flat strokes'], ['slanted', 'the lower left edge of slanted strokes'],
    ] as [Kind, string][])[eighth];
    return { kind, text: `This filter finds ${edge}.` };
  }
  if (all >= 1.5) return { kind: 'ink', text: 'More plus than minus: the sums are above 0 nearly wherever there is ink.' };
  if (all <= -1.5) return { kind: 'paper', text: 'More minus than plus: the sums are below 0 nearly wherever there is ink.' };
  return { kind: 'other', text: 'This filter has no name. Look at the violet squares: what does it like?' };
}

/** The same for a filter that the network found, where less room is left. */
const SHORT: Partial<Record<Kind, string>> = { other: 'It has no name. Where does it fit?', ink: 'It fits nearly wherever there is ink.', paper: 'It is below 0 nearly wherever there is ink.' };

/** Three things to try, one after the other. */
const TASKS: [goal: Kind, text: string][] = [
  ['upper', 'Click the weights until the filter finds the upper edge of a flat stroke.'],
  ['left', 'Now make it find the left edge of an upright stroke.'],
  ['same', 'Now make the map look exactly like the picture.'],
];
/** An edge filter that solves a task has as much plus as minus, so that it says 0 where nothing changes. */
const solves = (weights: number[], goal: Kind | undefined) => weights.every(Number.isInteger) && kindOf(weights).kind === goal && (goal === 'same' || Math.abs(sum(weights)) < 0.01);

export function filter(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure, colour = colours(figure);
  const ink = colour('ink'), plus = colour('violet'), minus = colour('ink-soft');
  let picture = PICTURES[0], weights = [...READY[0][1]], map: number[] = [], place = 0, task = 0, walking = 0, seen = Infinity;

  /** How many places the window has in a row. */
  const wide = () => picture.size - 2;
  const under = (at: number) => { const row = Math.floor(at / wide()), col = at % wide(); return weights.map((_, i) => (row + Math.floor(i / 3)) * picture.size + col + (i % 3)); };
  const slideOver = () => Array.from({ length: wide() ** 2 }, (_, at) => sum(under(at).map((dot, i) => picture.dots[dot] * weights[i])));
  const strongest = () => map.indexOf(Math.max(...map));

  /* The picture, the map, and the window that stands on both. */
  const board = (className: string, title: string) => {
    const box = make('div', `board ${className}`), sheet = make('div', 'sheet'), canvas = make('canvas'), numbers = make('div', 'numbers-in'), mark = make('i'), name = make('p', 'small', title);
    canvas.setAttribute('role', 'img');
    sheet.append(canvas, numbers, mark);
    box.append(name, sheet);
    return { box, sheet, canvas, numbers, mark, name };
  };
  const left = board('picture', ''), right = board('answers', ''), beam = make('div', 'beam');
  beam.innerHTML = '<svg aria-hidden="true"><polygon/><path/></svg>';
  const boards = make('div', 'boards');
  boards.append(left.box, beam, right.box);

  /* The sum at one place: what is under the window, times the filter, added up. */
  const nine = <K extends 'button' | 'span'>(tag: K, className: string, title: string) => {
    const part = make('div', `part ${className}`), grid = make('div', 'nine'), cells = PLACES.map(() => make(tag));
    grid.append(...cells);
    part.append(make('p', 'small', title), grid);
    return { part, grid, cells };
  };
  const dots = nine('span', 'dots', 'Under the window'), nobs = nine('button', 'weights', 'The filter (click)'), products = nine('span', 'products', 'Nine products'), total = make('div', 'part total'), value = make('b');
  total.append(make('p', 'small', 'Added up'), value);
  const sums = make('div', 'sums');
  sums.append(dots.part, make('span', 'sign', '×'), nobs.part, make('span', 'sign equals', '='), products.part, make('span', 'sign', '→'), total);
  nobs.grid.setAttribute('role', 'group');
  nobs.grid.setAttribute('aria-label', 'The nine weights of the filter. The arrow keys go from one to the next.');

  const ask = make('p', 'ask'), what = make('p', 'what'), where = make('p', 'where'), result = make('p', 'unseen');
  result.setAttribute('aria-live', 'polite');

  /* The slider and the button that lets the window go over the whole picture. */
  const walk = make('div', 'walk slide'), go = make('button', 'go'), input = make('input'), output = make('output');
  Object.assign(input, { type: 'range', min: '0', step: '1' });
  input.setAttribute('aria-label', 'Place of the window. Left and right move it in its row, up and down go to the next row.');
  if (!calm.matches) walk.append(go);
  walk.append(input, output);

  /** How violet or grey a number is, against the largest one. */
  const shade = (number: number, top: number) => (top ? thin(number > 0 ? plus : minus, (Math.abs(number) / top) ** 0.9 * (number > 0 ? 1 : 0.8)) : thin(plus, 0));
  /** Whether white letters read better on it. Grey stays paler than violet. */
  const dark = (number: number, top: number) => top > 0 && Math.abs(number) / top > (number > 0 ? 0.55 : 0.8);
  const dress = (cell: HTMLElement, number: number, top: number, places: number) => {
    cell.textContent = write(number, places);
    cell.style.backgroundColor = `rgb(${shade(number, top)})`;
    cell.classList.toggle('dark', dark(number, top));
  };

  function showMap() {
    const n = wide(), top = Math.max(...map.map(Math.abs));
    paint(right.canvas, n, n, at => (at > seen ? thin(minus, 0.07) : shade(map[at], top)));
    right.canvas.setAttribute('aria-label', `The map of ${n} times ${n} sums. The highest is ${write(Math.max(...map))}, the lowest ${write(Math.min(...map))}.`);
    [...right.numbers.children].forEach((cell, at) => { cell.textContent = at > seen ? '' : write(map[at]); cell.classList.toggle('dark', at <= seen && dark(map[at], top)); });
  }

  function showPlace() {
    const n = wide(), size = picture.size, row = Math.floor(place / n), col = place % n, at = under(place), top = Math.max(...weights.map(Math.abs));
    const step = (part: number, of: number) => `${(100 * part) / of}%`;
    Object.assign(left.mark.style, { left: step(col, size), top: step(row, size), width: step(3, size), height: step(3, size) });
    Object.assign(right.mark.style, { left: step(col, n), top: step(row, n), width: step(1, n), height: step(1, n) });
    // the beam goes from the window to its square. The map stands one square lower than the picture, so that both have their middle at the same height.
    const across = boards.style, set = (name: string, number: number) => across.setProperty(name, String(number));
    set('--size', size); set('--row', row); set('--col', col);
    const places = weights.every(Number.isInteger) ? 1 : 2, many = weights.map((weight, i) => picture.dots[at[i]] * weight);
    at.forEach((dot, i) => {
      const share = picture.dots[dot];
      dots.cells[i].textContent = write(share, 1);
      dots.cells[i].style.backgroundColor = `rgb(${thin(ink, share * 0.92)})`;
      dots.cells[i].classList.toggle('dark', share > 0.45);
      dress(products.cells[i], many[i], top, places);
    });
    value.textContent = write(map[place]);
    dress(value, map[place], Math.max(...map.map(Math.abs)), 2);
    input.value = String(place);
    output.textContent = `Row ${row + 1}, column ${col + 1}`;
    input.setAttribute('aria-valuetext', `Row ${row + 1}, column ${col + 1}: ${write(map[place])}`);
    beamTo();
  }

  /** The beam between the window and its square in the map: two lines all the way, and a pale face in the gap between the two pictures. */
  function beamTo() {
    const area = boards.getBoundingClientRect(), from = left.mark.getBoundingClientRect(), to = right.mark.getBoundingClientRect(), svg = beam.firstElementChild!;
    if (!area.width) return;
    svg.setAttribute('viewBox', `0 0 ${area.width} ${area.height}`);
    const start = left.sheet.getBoundingClientRect().right, end = right.sheet.getBoundingClientRect().left;
    const point = (x: number, y: number) => `${(x - area.left).toFixed(1)},${(y - area.top).toFixed(1)}`;
    const on = (x: number, a: number, b: number) => a + ((b - a) * (x - from.right)) / (to.left - from.right);
    svg.children[0].setAttribute('points', [start, end].map(x => point(x, on(x, from.top, to.top))).concat([end, start].map(x => point(x, on(x, from.bottom, to.bottom)))).join(' '));
    svg.children[1].setAttribute('d', `M${point(from.right, from.top)}L${point(to.left, to.top)}M${point(from.right, from.bottom)}L${point(to.left, to.bottom)}`);
  }

  function showWeights() {
    const top = Math.max(...weights.map(Math.abs));
    nobs.cells.forEach((cell, i) => { dress(cell, weights[i], top, 1); cell.setAttribute('aria-label', `${PLACES[i]}: ${write(weights[i])}`); });
    for (const [i, button] of [...ready.children].entries()) button.setAttribute('aria-pressed', String(!isLearned() && !!READY[i]?.[1].every((weight, j) => weight === weights[j])));
    own.setAttribute('aria-pressed', String(isLearned()));
    name.textContent = isLearned() ? `Learned ${which + 1} of ${learned.length}` : 'Learned';
    own.setAttribute('aria-label', isLearned() ? `Learned filter ${which + 1} of ${learned.length}. Click for the next.` : 'A filter that the network learned');
  }

  /** What stands under the window, in words. */
  function placeInWords() {
    const at = under(place).map(dot => picture.dots[dot]), here = map[place], most = Math.max(...map), least = Math.min(...map);
    if (!at.some(Boolean)) return 'The window is on empty paper. Nine zeros add up to 0.';
    const n = write(here);
    if (at.every((dot, i) => !(dot * weights[i]))) return 'The ink lies only where the weights are 0. All nine products are 0, so the sum is 0.';
    if (n === '0') return 'Here the plus and the minus cancel out, so the sum is 0.';
    if (here > 0 && here >= most - 0.005) return `${['same', 'moved', 'blur', 'ink'].includes(kindOf(weights).kind) ? 'T' : 'Here the filter fits best: t'}he nine products add up to ${n}, the highest sum on this map.`;
    if (here > 0) return `The nine products add up to ${n}. The highest sum on this map is ${write(most)}.`;
    return `The nine products add up to ${n}, ${here <= least + 0.005 ? 'the lowest sum on this map' : 'below 0'}. This place looks like the opposite of what the filter finds.`;
  }

  /* The first layer of the trained network, rounded to one place. We begin with the one that is most like our flat edge, and each click goes on to the next. */
  let learned: number[][] = [], which = -1;
  const own = make('button'), name = make('span', '', 'Learned');
  own.append(make('canvas', 'icon'), name);
  own.hidden = true;
  own.addEventListener('click', () => {
    which = (which + 1) % learned.length;
    weights = [...learned[which]];
    own.firstElementChild!.replaceWith(icon(3, at => shade(learned[which][at], Math.max(...learned[which].map(Math.abs)))));
    show(true, true);
  });
  near(figure, async () => {
    try {
      const { shape: [many], data } = (await load('digits-cnn'))['0.weight'], [, flat] = READY[0];
      learned = Array.from({ length: many }, (_, f) => Array.from(data.subarray(f * 9, f * 9 + 9), weight => Math.round(weight * 10) / 10 || 0));
      const like = learned.map(filter => sum(filter.map((weight, i) => weight * flat[i])) / Math.hypot(...filter)), first = like.indexOf(Math.max(...like));
      own.firstElementChild!.replaceWith(icon(3, at => shade(learned[first][at], Math.max(...learned[first].map(Math.abs)))));
      which = first - 1;
      own.hidden = false;
      showWeights();
    } catch { /* without the file the figure works as before, only without this button */ }
  });
  const isLearned = () => which >= 0 && !!learned[which]?.every((weight, i) => weight === weights[i]);

  /** Everything after a change of the filter or the picture. */
  function show(byReader = true, jump = false) {
    stop();
    map = slideOver();
    const found = byReader && solves(weights, TASKS[task]?.[0]);
    if (jump || found) place = strongest();
    seen = Infinity;
    showWeights();
    showMap();
    showPlace();
    const about = kindOf(weights), text = isLearned() ? `Our network found this one by itself (${which + 1} of ${learned.length}). ${SHORT[about.kind] ?? about.text.replace('This filter', 'It')}` : about.text;
    let done = '';
    if (found) done = ++task < TASKS.length ? 'That is it. ' : 'That is all three. ';
    ask.replaceChildren(...(TASKS[task] ? [make('b', '', `Try ${task + 1} of ${TASKS.length}.`), ` ${TASKS[task][1]}`] : [make('b', '', 'All three found.'), ' Now make one of your own, and guess the map before you look.']));
    what.replaceChildren(...(done ? [make('b', '', done)] : []), text);
    where.textContent = placeInWords();
    if (byReader) result.textContent = `${done}${text} ${where.textContent}`;
  }
  const move = (to: number, byReader = true) => {
    stop();
    if (seen < Infinity) { seen = Infinity; showMap(); }
    place = Math.min(map.length - 1, Math.max(0, to));
    showPlace();
    where.textContent = placeInWords();
    if (byReader) result.textContent = '';
  };

  /* The walk: the window goes over the picture as we read a page, and leaves its sums behind. */
  const label = (walks: boolean) => { go.textContent = walks ? 'Stop' : 'Slide'; go.classList.toggle('on', walks); go.setAttribute('aria-label', walks ? 'Stop the window' : 'Let the window slide over the whole picture'); };
  function stop() { if (!walking) return; cancelAnimationFrame(walking); walking = 0; label(false); }
  go.addEventListener('click', () => {
    if (walking) { stop(); return; }
    const pace = picture.size > 10 ? PACE : 0.0016, last = map.length - 1;
    let begin = 0, from = place >= last || seen === Infinity ? 0 : place;
    label(true);
    const step = (now: number) => {
      begin ||= now;
      const to = Math.min(last, from + Math.floor((now - begin) * pace));
      if (to !== place || seen === Infinity) { place = seen = to; showMap(); showPlace(); where.textContent = placeInWords(); }
      if (to < last) walking = requestAnimationFrame(step);
      else { walking = 0; label(false); seen = Infinity; from = 0; place = strongest(); showMap(); showPlace(); where.textContent = placeInWords(); }
    };
    walking = requestAnimationFrame(step);
  });
  input.addEventListener('input', () => move(Number(input.value)));
  input.addEventListener('keydown', event => {
    const by = { ArrowUp: -wide(), ArrowDown: wide() }[event.key];
    if (by === undefined || place + by < 0 || place + by >= map.length) return;
    event.preventDefault();
    move(place + by);
  });

  /* Pointing at the picture or at the map puts the window there. */
  for (const { sheet } of [left, right]) {
    const point = (event: PointerEvent) => {
      const area = sheet.getBoundingClientRect(), n = wide(), over = sheet === left.sheet ? picture.size : n, shift = sheet === left.sheet ? 1 : 0;
      const at = (part: number) => Math.min(n - 1, Math.max(0, Math.floor(part * over) - shift));
      const to = at((event.clientY - area.top) / area.height) * n + at((event.clientX - area.left) / area.width);
      if (to !== place || seen < Infinity) move(to, false);
    };
    sheet.addEventListener('pointerdown', event => { sheet.setPointerCapture(event.pointerId); point(event); });
    sheet.addEventListener('pointermove', event => { if (event.pointerType === 'mouse' ? !walking : event.buttons) point(event); });
  }

  /* The nine weights: a click goes from 1 to −1 to 0 and round again. */
  nobs.cells.forEach((cell, i) => {
    cell.tabIndex = i ? -1 : 0;
    cell.addEventListener('click', () => { weights[i] = weights[i] > 0 ? -1 : weights[i] < 0 ? 0 : 1; show(); });
    cell.addEventListener('focus', () => nobs.cells.forEach(other => { other.tabIndex = other === cell ? 0 : -1; }));
  });
  nobs.grid.addEventListener('keydown', event => {
    const at = nobs.cells.indexOf(document.activeElement as HTMLButtonElement), to = { ArrowRight: at + 1, ArrowLeft: at - 1, ArrowDown: at + 3, ArrowUp: at - 3 }[event.key];
    if (to === undefined || at < 0) return;
    event.preventDefault();
    nobs.cells[to]?.focus();
  });
  // the partners in the three small tables light up together
  sums.addEventListener('pointerover', event => {
    const at = [dots, nobs, products].map(({ cells }) => (cells as HTMLElement[]).indexOf(event.target as HTMLElement)).find(index => index >= 0) ?? -1;
    for (const { cells } of [dots, nobs, products]) cells.forEach((cell, i) => cell.classList.toggle('pair', i === at));
  });
  sums.addEventListener('pointerleave', () => { for (const { cells } of [dots, nobs, products]) for (const cell of cells) cell.classList.remove('pair'); });

  /* What the reader chooses. Each button carries a small picture of what it stands for. */
  const icon = (size: number, look: (index: number) => [number, number, number]) => { const canvas = make('canvas', 'icon'); paint(canvas, size, size, look); canvas.setAttribute('aria-hidden', 'true'); return canvas; };
  const pictures = choices('Picture', PICTURES.map(({ name }, i) => [String(i), name] as const), '0', value => { picture = PICTURES[Number(value)]; choosePicture(); show(true, true); });
  [...pictures.children].forEach((button, i) => { button.setAttribute('aria-label', PICTURES[i].name); button.replaceChildren(icon(PICTURES[i].size, at => thin(ink, PICTURES[i].dots[at] * 0.92))); });
  pictures.classList.add('pictures');
  const ready = choices('Filter', READY.map(([name]) => [name, name] as const), READY[0][0], name => { weights = [...READY.find(([other]) => other === name)![1]]; show(true, true); });
  [...ready.children].forEach((button, i) => button.prepend(icon(3, at => { const [, own] = READY[i]; return shade(own[at], Math.max(...own.map(Math.abs))); })));
  ready.append(own);
  ready.classList.add('ready');

  function choosePicture() {
    const { size, name, dots: all } = picture, n = size - 2, few = size < 10;
    paint(left.canvas, size, size, at => thin(ink, all[at] * 0.92));
    left.canvas.setAttribute('aria-label', name);
    left.name.textContent = `Picture: ${size} × ${size} pixels`;
    right.name.textContent = `Map: ${n} × ${n} sums`;
    input.max = String(n * n - 1);
    left.numbers.replaceChildren(...(few ? all.map(dot => make('span', dot > 0.45 ? 'dark' : '', write(dot))) : []));
    right.numbers.replaceChildren(...(few ? Array.from({ length: n * n }, () => make('span')) : []));
    left.box.style.setProperty('--n', String(size));
    right.box.style.setProperty('--n', String(n));
    boards.style.setProperty('--size', String(size));
  }

  const key = make('p', 'key');
  for (const [look, text] of [['plus', 'above 0: the filter fits'], ['zero', '0'], ['minus', 'below 0: the opposite']]) { const item = make('span'); item.append(make('i', look), text); key.append(item); }
  label(false);
  choosePicture();
  show(false, true);
  panel.replaceChildren(ask, settings(['Picture', pictures], ['Filter', ready]), boards, walk, sums, what, where, key, result);
  beamTo();
  new ResizeObserver(beamTo).observe(boards);
}
