// The reader types a number, and a model of the post writes it in words, here in the browser. There are two such figures:
// in the first one the reader swaps the model, in the second (data-rnn-demo="loop") they set how often one block is run.
// The post holds a still example of each. This script puts the working one in its place.
// Weights and vocabulary come from export_demo.py: public/data/rnn/<name>.bin and manifest.json.
import manifest from './manifest.json';
import { load, write, type Brain, type Kind, type Spec } from './model';
import { say, type Lang } from './say';

const { vocab, models } = manifest as unknown as { vocab: string[]; models: Record<Kind, Spec> };
const LANGUAGES: [Lang, string][] = [['en', 'English'], ['de', 'German'], ['fr', 'French']];
/** Each brain with what it has instead of attention. */
const BRAINS: [Kind, string, string?][] = [
  ['window', 'Window', 'This one can’t look back. It sees only the last four things on the tape.'],
  ['rnn', 'RNN', 'This one can’t look back. It has only its note, and rewrites all of it at every step.'],
  ['lstm', 'LSTM', 'This one can’t look back. It has only its note, but chooses what to keep in it.'],
  ['lstm+attention', 'LSTM + attention'],
  ['transformer', 'Transformer'],
];
const LOOPED: (typeof BRAINS)[number] = ['looped', 'The looped transformer'];
/** The passes the reader may choose. The loop was trained with four. The figure starts with two, where one word is still wrong. */
const PASSES = [1, 2, 3, 4, 5, 6, 8].map(n => [String(n), String(n)] as const);
const PRESETS = ['427', '97', '813502', '904817263544'];
const PACE = 120; // milliseconds between two words
const LIMIT = 30; // the longest right answer has 27 words and the full stop
const PLACES = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth'];

const loaded = new Map<Kind, Promise<Brain>>();
/** The weights of a model, fetched the first time it is needed. After a failure the next try fetches again. */
function brainOf(kind: Kind) {
  let brain = loaded.get(kind);
  if (!brain) {
    const spec = models[kind];
    brain = fetch(`/data/rnn/${spec.file}?v=${spec.version}`).then(async response => {
      if (!response.ok) throw new Error(`${spec.file}: ${response.status}`);
      return load(spec, await response.arrayBuffer());
    });
    brain.catch(() => loaded.delete(kind));
    loaded.set(kind, brain);
  }
  return brain;
}

const calm = matchMedia('(prefers-reduced-motion: reduce)');
const wait = (time: number) => new Promise(done => setTimeout(done, time));

function make<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = '') {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  if (element instanceof HTMLButtonElement) element.type = 'button';
  return element;
}

/** A row of buttons of which one is pressed. */
function choices<T extends string>(label: string, options: readonly (readonly [T, string, ...unknown[]])[], start: T, pick: (value: T) => void) {
  const row = make('div', 'choices');
  row.setAttribute('role', 'group');
  row.setAttribute('aria-label', label);
  const buttons = options.map(([value, name]) => {
    const button = make('button', '', name);
    button.setAttribute('aria-pressed', String(value === start));
    button.addEventListener('click', () => {
      for (const other of buttons) other.setAttribute('aria-pressed', String(other === button));
      pick(value);
    });
    return button;
  });
  row.append(...buttons);
  return row;
}

/** The shares of the digits and the tag, and what to say about them. */
type Look = { shares: number[]; line: string };

function demo(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const loop = figure.dataset.rnnDemo === 'loop';
  let number = PRESETS[loop ? 2 : 0], lang: Lang = 'en', kind: Kind = loop ? 'looped' : 'transformer', passes = 2, turn = 0, pause = 0, started = false;

  /* What the reader sets. */
  const field = make('input'), presets = make('div', 'presets');
  Object.assign(field, { id: `${figure.id || 'rnn-demo'}-number`, type: 'text', inputMode: 'numeric', autocomplete: 'off', spellcheck: false, value: number });
  presets.setAttribute('role', 'group');
  presets.setAttribute('aria-label', 'Numbers to try');
  presets.append(make('span', '', 'Try'), ...PRESETS.map(preset => {
    const button = make('button', '', preset);
    button.addEventListener('click', () => { field.value = preset; run(); });
    return button;
  }));
  const title = make('label', 'name', 'Number'), ask = make('div', 'ask');
  title.htmlFor = field.id;
  ask.append(field, presets);
  const name = (text: string) => { const label = make('span', 'name', text); label.setAttribute('aria-hidden', 'true'); return label; };
  const settings = make('div', 'settings');
  settings.append(
    title, ask,
    name('Language'), choices('Language', LANGUAGES, lang, value => { lang = value; run(); }),
    ...(loop
      ? [name('Passes'), choices('Passes through the block', PASSES, String(passes), value => { passes = Number(value); run(); })]
      : [name('Model'), choices('Model', BRAINS, kind, value => { kind = value; run(); })]),
  );

  /* What the model reads and writes. */
  const tape = make('ol', 'tape'), look = make('p', 'look'), sheet = make('div', 'sheet'), words = make('div', 'words'), truth = make('p', 'truth'), result = make('p', 'unseen');
  tape.setAttribute('aria-label', 'The model reads');
  result.setAttribute('aria-live', 'polite');
  const writes = make('p', 'small', 'It writes');
  sheet.append(writes, words, truth);
  panel.replaceChildren(settings, make('p', 'small', 'The model reads'), tape, look, sheet, result);

  /** The number in the field without zeros in front, as in the training data, or nothing. */
  const typed = () => field.value && String(Number(field.value));
  field.addEventListener('input', () => {
    const digits = field.value.replace(/\D/g, '').slice(0, 12);
    if (digits !== field.value) field.value = digits;
    clearTimeout(pause);
    pause = window.setTimeout(() => { if (typed() !== number) run(); }, 250);
  });
  field.addEventListener('blur', () => { field.value = typed(); });

  /** Shades the digits by how much the model looked at them. */
  const shade = (shares: number[] = []) => [...tape.children].forEach((cell, i) => (cell as HTMLElement).style.setProperty('--share', `${((shares[i] ?? 0) * 100).toFixed(1)}%`));

  /** Where the model looked while it wrote one word: at the digits, at the tag or back at its own words. For words such as "hundred" it is mostly not a digit. */
  const lookOf = (looks: Float32Array[][]): Look | undefined => {
    const { view } = models[kind];
    if (!view) return;
    const layer = looks[loop ? passes - 1 : view.layer]; // for the loop, the last pass
    const shares = Array.from(layer[0], (_, place) => view.heads.reduce((sum, head) => sum + layer[head][place], 0) / view.heads.length);
    const sum = (values: number[]) => values.reduce((a, b) => a + b, 0), percent = (share: number) => `${Math.round(share * 100)}% of its attention`;
    const digits = shares.slice(0, number.length), tag = shares[number.length], own = sum(shares.slice(number.length + 1)), top = Math.max(...digits), best = digits.indexOf(top);
    const line = sum(digits) >= Math.max(tag, own) ? `it looked most at the ${PLACES[best]} digit, ${number[best]}: ${percent(top)}.` : tag > own ? `it looked mostly at the tag, ${lang}: ${percent(tag)}.` : `it looked mostly back at its own words: ${percent(own)}.`;
    return { shares: shares.slice(0, number.length + 1), line };
  };

  /** Puts one word on the sheet. With attention it is a button that shows where the model looked. */
  const put = (word: string, wrong: boolean, seen: Look | undefined, first: boolean) => {
    const cell = make(seen ? 'button' : 'span', wrong ? 'word wrong' : 'word', word);
    if (seen) {
      cell.setAttribute('aria-label', `${word === '.' ? 'full stop' : word}${wrong ? ', wrong' : ''}: ${seen.line}`);
      cell.setAttribute('aria-pressed', 'false');
      cell.tabIndex = first ? 0 : -1; // one stop for the Tab key, and the arrows go from word to word
      cell.addEventListener('focus', () => choose(cell, seen));
      cell.addEventListener('click', () => choose(cell, seen));
    } else if (wrong) cell.append(make('span', 'unseen', ' (wrong)'));
    words.append(cell);
    return cell;
  };
  const choose = (cell: HTMLElement, { shares, line }: Look) => {
    for (const other of words.children) {
      other.setAttribute('aria-pressed', String(other === cell));
      (other as HTMLElement).tabIndex = other === cell ? 0 : -1;
    }
    shade(shares);
    look.textContent = `For ${cell.textContent === '.' ? 'the full stop' : `“${cell.textContent}”`} ${line}`;
  };
  words.addEventListener('keydown', event => {
    const cells = [...words.children] as HTMLElement[], at = cells.indexOf(document.activeElement as HTMLElement);
    const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: cells.length - 1 }[event.key];
    if (at < 0 || to === undefined || !cells[to]) return;
    event.preventDefault();
    cells[to].focus();
  });

  async function run(byReader = true) {
    const mine = ++turn, [, brainName, instead] = [...BRAINS, LOOPED].find(([value]) => value === kind)!;
    started = true;
    number = typed();
    clearTimeout(pause);
    tape.replaceChildren(...[...number].map(digit => make('li', '', digit)), ...(number ? [make('li', 'tag', lang)] : []));
    words.replaceChildren();
    truth.textContent = result.textContent = '';
    writes.replaceChildren(...(instead ? ['It writes'] : ['It writes. Choose a word', make('span', 'hint', ' to see where it looked'), '.']));
    words.setAttribute('role', instead ? 'group' : 'toolbar');
    words.setAttribute('aria-label', instead ? 'The answer' : 'The answer. The arrow keys go from word to word.');
    if (!number) { look.textContent = 'Type a number of 1 to 12 digits.'; return; }
    look.textContent = instead ?? '';

    let brain: Brain;
    const slow = setTimeout(() => { if (mine === turn) look.textContent = 'Loading the weights of this model…'; }, 200);
    try { brain = await brainOf(kind); } catch {
      if (mine === turn) result.textContent = look.textContent = 'The weights didn’t load. Check the connection, then press any button above to try again.';
      return;
    } finally { clearTimeout(slow); }
    if (mine !== turn) return;
    look.textContent = instead ?? '';

    const right = [...say(Number(number), lang), '.'];
    const answer = write(brain, [...number, lang].map(token => vocab.indexOf(token)), vocab.indexOf('.'), LIMIT, passes).map(({ token, looks }, i) => ({ word: vocab[token], wrong: vocab[token] !== right[i], looks }));
    let last: HTMLElement | undefined;
    for (const [i, { word, wrong, looks }] of answer.entries()) {
      if (i && !calm.matches) await wait(PACE);
      if (mine !== turn) return;
      const seen = lookOf(looks), cell = put(word, wrong, seen, i === 0);
      // The shading follows the newest word, until the reader chooses one. It rests on the last word, not on the full stop.
      if (seen && (!last || last.getAttribute('aria-pressed') === 'true') && (word !== '.' || !last)) { choose(cell, seen); last = cell; }
    }
    const good = answer.length === right.length && !answer.some(({ wrong }) => wrong), text = right.slice(0, -1).join(' ');
    if (!good) truth.textContent = `The right answer is “${text}”.`;
    if (byReader) result.textContent = `${brainName}${loop ? `, with ${passes} ${passes === 1 ? 'pass' : 'passes'},` : ''} wrote: ${answer.map(({ word }) => word).join(' ')} ${good ? 'That is right.' : `That is wrong. The right answer is: ${text}.`}`;
  }

  // The weights are fetched when the figure is near the screen, and the first answer is written when the reader can see it.
  tape.replaceChildren(...[...number].map(digit => make('li', '', digit)), make('li', 'tag', lang));
  const when = (target: Element, options: IntersectionObserverInit, then: () => void) => {
    const watch = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) { watch.disconnect(); then(); } }, options);
    watch.observe(target);
  };
  when(figure, { rootMargin: '600px' }, () => { if (!started) brainOf(kind).catch(() => {}); });
  when(sheet, { threshold: 0.4 }, () => { if (!started) run(false); });
}

for (const figure of document.querySelectorAll<HTMLElement>('[data-rnn-demo]')) demo(figure);
