// data-demo="torch3:town": the reader types a name, and the trained reader of the post reads it letter by letter, here in the browser.
// After each letter it has a new note, and the last layer turns that note into ten shares, one for each country.
// It learned from whole names, so its answer in the middle of a name is what it would say if the name ended there.
import { calm, make, near, wait } from '../demo';
import { load } from './load';
import { follow, type Weights } from './net';
import { colours, paint, thin } from './paint';

/** The ten countries, in the order of the ten scores. */
const COUNTRIES = ['Brazil', 'Britain', 'France', 'Germany', 'India', 'Italy', 'Japan', 'Poland', 'Spain', 'Turkey'];
/** The signs it knows. They have the numbers 1 to 29, and 0 is the empty place. */
const SIGNS = " '-abcdefghijklmnopqrstuvwxyz";
const LONGEST = 20;
/** Names of the test, with the country they are in. */
const READY: [name: string, country: string][] = [['wladyslawow', 'Poland'], ['sapporo', 'Japan'], ['guildford', 'Britain'], ['anantapur', 'India'], ['villajoyosa', 'Spain'], ['ronda', 'Spain']];
const PACE = 160; // milliseconds between two letters

/** A name the way the network has seen names: small letters without accents. */
const SPELL: Record<string, string> = { ł: 'l', ı: 'i', ß: 'ss', ø: 'o', đ: 'd', æ: 'ae', œ: 'oe', '’': "'", '‘': "'", '`': "'" };
const clean = (name: string) => [...name.toLowerCase().normalize('NFKD')].map(sign => SPELL[sign] ?? sign).join('').replace(/[^a-z' -]/g, '').replace(/^[' -]+/, '').trimEnd();
const simple = (name: string) => clean(name).slice(0, LONGEST).trimEnd();
const percent = (share: number) => (share > 0.995 && share < 1 ? 'over 99%' : `${Math.round(share * 100)}%`);
const short = (share: number) => percent(share).replace('over ', '>');
const best = (shares: number[]) => shares.indexOf(Math.max(...shares));
const say = (name: string) => `“${name}”`;

export function town(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const colour = colours(figure), plus = colour('violet'), minus = colour('ink-soft');
  let net: Weights | undefined, name = READY[0][0], steps: { note: Float32Array; shares: number[] }[] = [], at = 0, turn = 0, started = false;

  const field = make('input'), title = make('label', 'name', 'Name'), ready = make('div', 'presets'), enter = make('div', 'enter');
  Object.assign(field, { id: `${figure.id || 'town'}-name`, type: 'text', autocomplete: 'off', spellcheck: false, value: name, maxLength: 28 });
  field.setAttribute('autocapitalize', 'off');
  title.htmlFor = field.id;
  ready.setAttribute('role', 'group');
  ready.setAttribute('aria-label', 'Names to try, from the test');
  ready.append(...READY.map(([other]) => { const button = make('button', '', other); button.addEventListener('click', () => { field.value = other; run(true); }); return button; }));
  enter.append(title, field, ready);

  /* A row for each country, a column for each letter: the greener, the larger the share after this letter. */
  const board = make('div', 'reading'), letters = make('div', 'letters'), rows = COUNTRIES.map(country => {
    const row = make('div', 'country'), cells = make('div', 'cells'), bar = make('div', 'bar'), fill = make('i'), share = make('b');
    bar.append(fill);
    row.append(make('p', '', country), cells, bar, share);
    return { row, cells, fill, share };
  });
  const head = make('div', 'country head');
  letters.setAttribute('role', 'toolbar');
  letters.setAttribute('aria-label', 'The letters. The arrow keys go from one to the next.');
  head.append(make('p', 'small', 'It reads'), letters, make('span', 'small after'));
  board.append(head, ...rows.map(({ row }) => row));
  const column = make('div', 'column'), heading = make('p', 'small', 'If the name ended here, it would say (in %)');
  board.append(column);
  /* The note behind the chosen column: all that it carries to the next letter. */
  const memory = make('div', 'memory'), behind = make('p', 'small', 'Its note after this letter: 64 numbers'), strip = make('canvas');
  strip.setAttribute('role', 'img');
  memory.append(behind, strip);
  const words = make('p', 'words'), result = make('p', 'unseen');
  result.setAttribute('aria-live', 'polite');

  /** Shows the shares after one letter, and which letter that is. */
  function choose(to: number) {
    at = to;
    column.hidden = false;
    const { note, shares } = steps[at], top = best(shares);
    [...letters.children].forEach((letter, i) => { letter.setAttribute('aria-pressed', String(i === at)); (letter as HTMLElement).tabIndex = i === at ? 0 : -1; });
    rows.forEach(({ row, fill, share }, c) => {
      row.classList.toggle('top', c === top);
      fill.style.width = `${100 * shares[c]}%`;
      share.textContent = short(shares[c]);
    });
    board.style.setProperty('--at', String(at));
    paint(strip, note.length, 1, i => thin(note[i] > 0 ? plus : minus, Math.abs(note[i])));
    strip.setAttribute('aria-label', `${note.filter(value => value > 0).length} of them are above 0.`);
    words.textContent = inWords();
  }

  function inWords() {
    const { shares } = steps[at], top = best(shares), last = steps.length - 1, truth = READY.find(([other]) => other === name)?.[1];
    if (at < last) {
      const second = best(shares.map((share, c) => (c === top ? -1 : share)));
      return `If the name ended after ${say(name.slice(0, at + 1))}, it would say ${COUNTRIES[top]}, ${percent(shares[top])}${shares[second] < 0.005 ? '' : `, then ${COUNTRIES[second]}, ${percent(shares[second])}`}.`;
    }
    let since = last;
    while (since > 0 && best(steps[since - 1].shares) === top) since--;
    const guess = `Its answer is ${COUNTRIES[top]}, ${percent(shares[top])}${truth ? (truth === COUNTRIES[top] ? ', and that is right' : `. That is wrong, the town is in ${truth}`) : ''}.`;
    const before = since ? COUNTRIES[best(steps[since - 1].shares)] : '';
    const when = !last ? '' : since === last ? ` The last letter decided: before it, ${before} was ahead.` : since ? ` ${COUNTRIES[top]} is ahead from ${say(name.slice(0, since + 1))} on. Before that it was ${before}.` : ` ${COUNTRIES[top]} was ahead from the first letter on.`;
    return guess + when + (clean(field.value).length > LONGEST ? ` It has read only the first ${LONGEST} letters.` : '');
  }

  /** Lays out the first letters of the name, as many as have been read. */
  function put(count: number) {
    board.style.setProperty('--n', String(Math.max(name.length, 1)));
    board.classList.toggle('long', name.length > 12); // on a phone such a name needs the whole width
    letters.replaceChildren(...[...name].slice(0, count).map((sign, i) => {
      const letter = make('button', '', sign === ' ' ? '\u00a0' : sign);
      letter.setAttribute('aria-label', sign === ' ' ? 'space' : sign);
      letter.addEventListener('click', () => choose(i));
      letter.addEventListener('focus', () => { if (at !== i) choose(i); });
      return letter;
    }));
    rows.forEach(({ cells }, c) => cells.replaceChildren(...steps.slice(0, count).map(({ shares }) => {
      const cell = make('i', c === best(shares) ? 'best' : '', short(shares[c]).slice(0, -1));
      cell.style.setProperty('--share', String(shares[c]));
      return cell;
    })));
    column.hidden = true;
    paint(strip, 64, 1, () => thin(plus, 0));
    if (count) choose(count - 1);
    fit();
  }
  /** Narrow squares have no room for their number. */
  const fit = () => board.classList.toggle('narrow', (letters.firstElementChild?.clientWidth ?? 99) < 24);
  new ResizeObserver(fit).observe(board);

  async function run(slowly = false) {
    const mine = ++turn;
    started = true;
    name = simple(field.value);
    for (const button of ready.children) button.setAttribute('aria-pressed', String(button.textContent === name));
    if (!net) return;
    if (!name) {
      steps = [];
      put(0);
      for (const { row, fill, share } of rows) { row.classList.remove('top'); fill.style.width = '0'; share.textContent = ''; }
      words.textContent = 'Type a name of up to 20 letters.';
      return;
    }
    steps = follow(net, [...name].map(sign => SIGNS.indexOf(sign) + 1));
    for (let count = slowly && !calm.matches ? 1 : name.length; count <= name.length; count++) {
      put(count);
      if (count < name.length) { await wait(PACE); if (mine !== turn) return; }
    }
    result.textContent = words.textContent;
  }
  field.addEventListener('input', () => run());
  letters.addEventListener('keydown', event => {
    const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: letters.children.length - 1 }[event.key];
    if (to === undefined || !letters.children[to]) return;
    event.preventDefault();
    (letters.children[to] as HTMLElement).focus();
  });

  // the still example stays until the weights are here
  const begin = () => panel.replaceChildren(make('p', 'ask', 'Type a name. After which letter does it make up its mind?'), enter, heading, board, memory, words, result);
  put(0);
  near(figure, async () => {
    try { net = await load('towns-gru'); } catch { words.textContent = 'The weights didn’t load. Check the connection, then load the page again.'; panel.append(words); return; }
    begin();
    if (!started || !steps.length) run();
  });
}
