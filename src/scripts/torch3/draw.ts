// data-demo="torch3:draw": the reader draws a digit and moves it to the side. Two trained networks of the same size read it, here in the browser:
// the plain one, and the one with filters. Below them, what the 16 filters of its first layer find.
// The square to draw in is the one of post 2. Both networks get the digit as MNIST has them: as large as those, and in the middle.
import digits from './digits.json';
import { make, near } from '../demo';
import { moved, pad, SIDE } from '../torch2/pad';
import { count, load } from './load';
import { look, plain, type Weights } from './net';
import { colours, paint, thin } from './paint';

/** The largest move to each side, in pixels. */
const FAR = 8;
const SHIFTS = Array.from({ length: 2 * FAR + 1 }, (_, i) => i - FAR);
const TEN = Array.from({ length: 10 }, (_, digit) => digit);
const READY = digits.map(({ digit, rows }) => ({ digit, grey: Float32Array.from([...rows.join('')].map(dot => (dot === '.' ? 0 : dot === '#' ? 1 : Number(dot) / 10))) }));
const best = (shares: number[]) => shares.indexOf(Math.max(...shares));
const percent = (share: number) => (share > 0.995 && share < 1 ? 'over 99%' : `${Math.round(share * 100)}%`);
const pixels = (shift: number) => (shift ? `${Math.abs(shift)} pixel${Math.abs(shift) === 1 ? '' : 's'} to the ${shift < 0 ? 'left' : 'right'}` : 'In the middle');

export function draw(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure, colour = colours(figure), ink = colour('ink'), violet = colour('violet'), grey = colour('ink-soft');
  let nets: { plain: Weights; filters: Weights } | undefined, shift = 0, later = 0, truth: number | undefined, middle = new Float32Array(SIDE * SIDE), full = false;

  /* The square, and what can be put on it. */
  const square = pad('Draw a digit from 0 to 9', () => { if (square.drawn || square.empty) truth = undefined; middle = square.picture() as Float32Array<ArrayBuffer>; full = !square.empty; show(); });
  const paper = make('div', 'paper'), ready = make('div', 'ready'), clear = make('button', 'plainly', 'Clear');
  clear.addEventListener('click', () => square.clear());
  ready.setAttribute('role', 'group');
  ready.setAttribute('aria-label', 'Ready digits from the test');
  ready.append(...READY.map(({ digit, grey }) => {
    const button = make('button'), icon = make('canvas');
    paint(icon, SIDE, SIDE, i => thin(ink, grey[i]));
    button.setAttribute('aria-label', `A handwritten ${digit} from the test`);
    button.append(icon);
    button.addEventListener('click', () => { truth = digit; square.show(grey); });
    return button;
  }), clear);
  paper.append(make('p', 'small', 'Draw here'), square.element, ready);

  /* What the networks get, and what they say. */
  const card = (className: string, title: string) => { const box = make('div', `card ${className}`); box.append(make('p', 'small', title)); return box; };
  const seen = card('seen', 'What both get'), sight = make('canvas');
  sight.setAttribute('role', 'img');
  seen.append(sight, make('p', 'small', `${SIDE} × ${SIDE} pixels`), make('p', 'small why', 'Made as large as the digits they learned from. The slider moves it.'));
  const says = (title: string) => {
    const box = card('says', title), size = make('p', 'small size', '\u00a0'), digit = make('b'), share = make('p', 'share'), bars = make('div', 'ten');
    bars.setAttribute('role', 'img');
    const columns = TEN.map(number => { const column = make('span', '', String(number)), bar = make('i'); column.prepend(bar); return { column, bar }; });
    bars.append(...columns.map(({ column }) => column));
    box.append(size, digit, share, bars);
    /** `middle`: what this network says when the digit isn’t moved. For a digit of the reader nobody knows more. */
    return { box, weigh(net: Weights) { size.textContent = `${count(net).toLocaleString('en')} weights`; }, tell(shares?: number[], middle?: number) {
      const top = shares ? best(shares) : -1, wanted = truth ?? middle ?? top;
      digit.textContent = shares ? String(top) : '–';
      share.textContent = shares ? percent(shares[top]) : '';
      columns.forEach(({ column, bar }, i) => { bar.style.height = `${100 * (shares?.[i] ?? 0)}%`; column.className = i !== top ? '' : wanted === top ? 'top' : 'top wrong'; });
      bars.setAttribute('aria-label', shares ? `Shares of the ten digits: ${TEN.filter(i => shares[i] >= 0.01).map(i => `${i} ${percent(shares[i])}`).join(', ')}.` : 'No answer yet.');
    } };
  };
  const flat = says('Plain network'), sharp = says('With filters');
  const top = make('div', 'top-row'), answers = make('div', 'cards');
  answers.append(seen, flat.box, sharp.box);
  top.append(paper, answers);

  /* The slider, and under each of its places what each network says there. */
  const slide = make('div', 'moves'), input = make('input'), at = make('b'), range = make('p', 'at'), rows = make('div', 'rows');
  Object.assign(input, { type: 'range', min: String(-FAR), max: String(FAR), step: '1', value: '0' });
  input.setAttribute('aria-label', 'Move the digit to the left or to the right, in pixels');
  input.addEventListener('input', () => { shift = Number(input.value); show(false); });
  const strip = (title: string) => {
    const cells = SHIFTS.map(place => { const cell = make('span'); cell.addEventListener('click', () => { shift = place; input.value = String(place); show(false); }); return cell; }), line = make('div', 'strip');
    line.append(...cells);
    line.setAttribute('role', 'img');
    rows.append(make('p', 'small', title), line);
    return { line, cells };
  };
  const strips = [strip(`The plain network at each of the ${SHIFTS.length} places`), strip('The one with filters')];
  range.append(make('span', '', 'left'), at, make('span', '', 'right'));
  slide.append(range, input, rows);

  /* The maps of the first layer. */
  const maps = make('div', 'sixteen'), sheets = Array.from({ length: 16 }, () => make('canvas', 'finds')), windows = sheets.map(() => make('canvas', 'nine'));
  maps.setAttribute('role', 'img');
  maps.setAttribute('aria-label', 'The 16 maps of the first layer. Each shows where its filter fits. Under each map are the nine weights of its filter.');
  maps.append(...sheets.map((sheet, m) => { const box = make('div'); box.append(sheet, windows[m]); return box; }));
  /** The nine weights of each filter, small, beside what they find. */
  function showFilters(net: Weights) {
    const { data } = net['0.weight'];
    windows.forEach((sheet, m) => { const nine = data.subarray(m * 9, m * 9 + 9), top = Math.max(...nine.map(Math.abs)); paint(sheet, 3, 3, i => thin(nine[i] > 0 ? violet : grey, Math.abs(nine[i]) / top)); });
  }
  const words = make('p', 'words'), key = make('p', 'key');
  words.setAttribute('aria-live', 'polite');
  for (const [name, text] of [['same', 'the same answer as in the middle'], ['other', 'another answer']]) { const item = make('span'); item.append(make('i', name), text); key.append(item); }

  /** Everything that the picture at its place changes. `fresh`: it is a new picture, so the answers at the other places are out of date. */
  function show(fresh = true) {
    const grey = moved(middle, shift) as Float32Array<ArrayBuffer>;
    paint(sight, SIDE, SIDE, i => thin(ink, grey[i]));
    sight.setAttribute('aria-label', `The picture that both networks get. ${pixels(shift)}.`);
    at.textContent = shift ? `Moved ${pixels(shift)}` : 'In the middle';
    input.setAttribute('aria-valuetext', pixels(shift));
    for (const { cells } of strips) cells.forEach((cell, i) => cell.classList.toggle('here', SHIFTS[i] === shift));
    if (!nets) return;
    if (!full) {
      flat.tell(); sharp.tell();
      for (const sheet of sheets) paint(sheet, SIDE, SIDE, () => thin(violet, 0));
      for (const { cells } of strips) for (const cell of cells) { cell.textContent = ''; cell.className = ''; }
      words.textContent = 'Draw a digit, or take a ready one.';
      return;
    }
    const answer = look(nets.filters, grey), simple = plain(nets.plain, grey), { data } = answer.first, size = SIDE * SIDE;
    if (fresh) said = [];
    flat.tell(simple, said[0]?.[FAR]); sharp.tell(answer.shares, said[1]?.[FAR]);
    now = [simple, answer.shares];
    // one scale for all 16, so that a pale map is a filter that found little
    const most = Math.max(...data);
    sheets.forEach((sheet, m) => paint(sheet, SIDE, SIDE, i => thin(violet, most ? (data[m * size + i] / most) ** 0.75 : 0)));
    if (fresh) { clearTimeout(later); later = window.setTimeout(everywhere, 60); slide.classList.add('old'); }
    say(best(simple), best(answer.shares));
  }
  let said: number[][] = [], now: number[][] = [];
  function everywhere() {
    if (!nets || !full) return;
    const { plain: simple, filters } = nets;
    said = [SHIFTS.map(place => best(plain(simple, moved(middle, place)))), SHIFTS.map(place => best(look(filters, moved(middle, place) as Float32Array<ArrayBuffer>).shares))];
    strips.forEach(({ line, cells }, n) => {
      cells.forEach((cell, i) => { cell.textContent = String(said[n][i]); cell.className = `${said[n][i] === said[n][FAR] ? 'same' : 'other'}${SHIFTS[i] === shift ? ' here' : ''}`; });
      line.setAttribute('aria-label', `${n ? 'With filters' : 'Plain network'}, from ${FAR} pixels left to ${FAR} right: ${said[n].join(' ')}.`);
    });
    slide.classList.remove('old');
    flat.tell(now[0], said[0][FAR]); sharp.tell(now[1], said[1][FAR]);
    say(said[0][shift + FAR], said[1][shift + FAR]);
  }
  /** At how many of the places a network gives the answer that it gives in the middle. */
  const keeps = (n: number) => said[n].filter(answer => answer === said[n][FAR]).length;
  function say(a: number, b: number) {
    const now = `${shift ? `Moved ${pixels(shift)}` : 'In the middle'}: ${a === b ? `both say ${a}.` : `the plain network says ${a}, the one with filters says ${b}.`}`;
    if (!said.length) { words.textContent = now; return; }
    const [flatly, sharply] = [keeps(0), keeps(1)];
    words.textContent = `${now} ${flatly === sharply ? `Both keep the answer they have in the middle at ${flatly} of the ${SHIFTS.length} places.` : `The plain network keeps the answer it has in the middle at ${flatly} of the ${SHIFTS.length} places, the one with filters at ${sharply}.`}`;
  }

  // the still example stays until the weights are here
  const begin = () => panel.replaceChildren(make('p', 'ask', 'Draw a digit. Then move it to the side. Which network loses it first?'), top, slide, make('p', 'small maps-title', 'Its first layer: where each of the 16 filters fits, and the nine weights of the filter'), maps, words, key);
  truth = READY[0].digit;
  square.show(READY[0].grey);
  near(figure, async () => {
    try { nets = { plain: await load('digits-plain26'), filters: await load('digits-cnn') }; } catch { words.textContent = 'The weights didn’t load. Check the connection, then load the page again.'; panel.append(words); return; }
    flat.weigh(nets.plain);
    sharp.weigh(nets.filters);
    showFilters(nets.filters);
    show();
    begin();
  });
}
