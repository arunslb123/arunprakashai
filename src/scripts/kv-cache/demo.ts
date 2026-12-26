// The figure at the top of "7mb-cache-4m-tokens": a transformer with 113,472 weights reads a text with 32 places in its cache,
// here in the browser, and is asked for a code that it read on the way. The surprise and the answers are the model's own.
// The post holds a still example, and this script puts the working one in its place. The weights are those of the small notebook.
import tiny from './tiny.json';
import { load, type Kept, type Manifest, type Rule } from './model';
import { calm, choices, make, near, settings, slider } from '../demo';

const manifest = tiny as unknown as Manifest;
const SLOTS = 32, KIB = 28; // what one token takes in Qwen2.5-1.5B
const TEXTS = [['book', 'A novel'], ['repeat', 'Five sentences on repeat']] as const;
const RULES: [Rule, string, string][] = [
  ['recent', 'The newest', 'Keep the last 32 words. When one comes in, the oldest goes.'],
  ['surprise', 'The surprising', 'Keep the last 16 words, and 16 from the passages it found hardest to guess.'],
  ['hint', 'The digits', 'We told it in advance to hold on to digits. That is cheating.'],
  ['everything', 'Everything', 'Keep every word. Nothing is lost, and the cache grows.'],
];
const PACE = 50; // milliseconds between two words
const id = (word: string) => manifest.vocab.indexOf(word);
const size = (words: number) => (words * KIB < 1024 ? `${words * KIB} KB` : `${((words * KIB) / 1024).toFixed(1)} MB`);

let brain: Promise<ReturnType<typeof load>> | undefined;
/** The weights, fetched once. After a failure the next try fetches again. */
const fetchBrain = () => (brain ??= fetch(`/data/cache/${manifest.file}?v=${manifest.version}`).then(async response => {
  if (!response.ok) throw new Error(`${manifest.file}: ${response.status}`);
  return load(manifest, await response.arrayBuffer());
}).catch(error => { brain = undefined; throw error; }));

function demo(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const last = manifest.after.book.ids.length + 1; // how many words come after the last digit: the full stop and the rest of the page
  let text: 'book' | 'repeat' = 'book', rule: Rule = 'recent', since = last, place = 'boathouse', code = '4729';
  const still = { note: panel.querySelector('.stat span')?.textContent ?? '', digits: [...panel.querySelectorAll('.digit')], verdict: panel.querySelector('.verdict')?.textContent ?? '', words: [...panel.querySelectorAll<HTMLElement>('.word')] };
  let states: Kept[][] = [], words: HTMLElement[] = [], from = 0, timer = 0, started = false, turn = 0;
  const answers = new Map<number, string>();

  /* What the reader sets. */
  const slide = slider('Words read since the code', Array.from({ length: last + 1 }, (_, i) => i), last, String, value => { stop(); since = value; show().then(say); });
  const play = make('button', 'act', 'Read'), row = make('div', 'reading'), input = slide.querySelector('input')!;
  row.append(play, slide);
  play.addEventListener('click', () => { if (timer) { stop(); say(); } else run(); });
  const controls = settings(
    ['It reads', choices('The text it reads', TEXTS, text, value => { stop(); text = value; begin(); })],
    ['It keeps', choices('What the cache keeps', RULES, rule, value => { stop(); rule = value; begin(); })],
    ['Words since the code', row],
  );

  /* What it holds, what it says and what it has read. */
  const lead = make('div', 'lead'), does = make('p'), rest = make('p', 'stat'), bytes = make('p', 'stat'), sentence = make('span', 'sentence');
  const held = make('b'), weight = make('b'), heldNote = make('span'), result = make('p', 'unseen');
  does.append(make('span', 'small', 'What the cache does'), sentence);
  rest.append(held, heldNote);
  bytes.append(weight, make('span', '', 'in the real 1.5B model'));
  lead.append(does, rest, bytes);
  result.setAttribute('aria-live', 'polite');

  const ask = make('div', 'sheet'), line = make('p', 'ask'), question = make('span'), digits = make('span', 'digits'), verdict = make('p', 'verdict');
  const other = make('button', 'other', 'Hide another code');
  other.addEventListener('click', () => {
    stop();
    const pick = <T,>(list: readonly T[]) => list[Math.floor(Math.random() * list.length)];
    place = pick(manifest.places.filter(name => name !== place));
    code = Array.from({ length: 4 }, () => pick([...'0123456789'])).join('');
    begin();
  });
  line.append(question, digits);
  ask.append(make('p', 'small', 'We ask'), line, verdict, other);

  // the novel's page is the longer one. An unseen copy of it keeps the room, so that a change of text moves nothing.
  const page = make('p', 'page'), room = make('p', 'page room'), pages = make('div', 'pages'), key = make('p', 'key');
  room.setAttribute('aria-hidden', 'true');
  pages.append(room, page);
  page.setAttribute('role', 'group');
  page.setAttribute('aria-label', 'The text');
  const swatch = (className: string, name: string) => { const item = make('span', className); item.append(make('i', className), name); return item; };
  key.append(swatch('held', 'in the cache'), swatch('picked', 'picked to stay'), swatch('gone', 'read and dropped'), swatch('hidden', 'the hidden code'));
  panel.replaceChildren(controls, lead, ask, pages, key, result);

  /** The text with the code in it, as tokens and as words on the page. */
  function lay() {
    const { before, after } = manifest, told = ['The', 'code', 'for', 'the', place, 'is', ...code, '.'];
    const shown = [...before[text].words, ...told, ...after[text].words], at = before[text].ids.length;
    from = at + told.length - 2; // where the last digit stands
    page.replaceChildren();
    words = shown.map((word, i) => {
      const cell = make('span', i >= at && i < at + told.length ? 'word fact' : 'word', word);
      if (i && !/^[.,!?;:]$/.test(word) && !(i > at + 6 && i <= from)) page.append(' ');
      page.append(cell);
      return cell;
    });
    return [...before[text].ids, ...told.map(word => id(word.toLowerCase())), ...after[text].ids];
  }

  const name = () => { question.textContent = `“The code for the ${place} is …”`; sentence.textContent = RULES.find(([value]) => value === rule)![2]; };

  /** Reads the whole text once, and then shows the moment the slider is at. */
  async function begin(byReader = true) {
    const mine = ++turn, ids = lay();
    started = true;
    answers.clear();
    name();
    try {
      const { read } = await fetchBrain();
      if (mine !== turn) return;
      states = read(ids, rule, SLOTS, [...'0123456789'].map(id));
    } catch {
      verdict.textContent = 'The weights didn’t load. Check the connection, then press a button to try again.';
      return;
    }
    await show();
    if (byReader) say();
  }

  /** What is in the cache at this moment, and what the model answers now. */
  async function show() {
    const now = from + since, cache = states[now];
    if (!cache) return;
    const kept = new Set(cache.map(({ at }) => at)), recent = rule === 'surprise' || rule === 'hint' ? now - SLOTS / 2 : -1;
    words.forEach((cell, i) => {
      const state = i > now ? 'ahead' : !kept.has(i) ? '' : i > recent || i < 2 ? 'held' : 'picked';
      if (cell.dataset.state !== state) cell.dataset.state = state; // no state: read and dropped
    });
    held.textContent = `${cache.length} words`;
    heldNote.textContent = `held, of ${now + 1} read`;
    weight.textContent = size(cache.length);
    if (!answers.has(since)) {
      const { answer } = await fetchBrain(), asked = ['the', 'code', 'for', 'the', place, 'is'].map(id);
      answers.set(since, answer(asked, cache, 4).map(token => manifest.vocab[token]).join(' '));
    }
    const wrote = answers.get(since)!.split(' '), left = [...code].filter((_, i) => kept.has(from - 3 + i)).length, right = wrote.join('') === code;
    digits.replaceChildren(...wrote.map((word, i) => make('span', word === code[i] ? 'digit' : 'digit wrong', word)));
    verdict.textContent = right ? `Right. ${left === 4 ? 'All four digits are' : `${left} of the four digits ${left === 1 ? 'is' : 'are'}`} still in the cache.`
      : left ? `Wrong, it was ${code}. Only ${left} of its digits ${left === 1 ? 'is' : 'are'} left.` : `Wrong, it was ${code}. No digit of it is left, and the model writes one anyway.`;
  }
  const say = () => { if (states[from + since]) result.textContent = `${since} words after the code, the model writes ${digits.textContent!.split('').join(' ')}. ${verdict.textContent}`; };

  const set = (value: number) => { input.value = String(value); since = value; const label = String(value); slide.querySelector('output')!.textContent = label; input.setAttribute('aria-valuetext', label); return show(); };
  function stop() { clearInterval(timer); timer = 0; play.textContent = 'Read'; }
  /** Reads on from the slider, or from the code if it is at the end. */
  function run() {
    if (calm.matches) { set(last).then(say); return; }
    if (since === last) set(0);
    play.textContent = 'Stop';
    timer = window.setInterval(() => { const shown = set(Math.min(since + 1, last)); if (since === last) { stop(); shown.then(say); } }, PACE);
  }

  // until the weights are here, it looks like the still example, which is the same moment
  lay();
  room.replaceChildren(...page.cloneNode(true).childNodes);
  name();
  held.textContent = `${SLOTS} words`;
  heldNote.textContent = still.note;
  weight.textContent = size(SLOTS);
  digits.append(...still.digits);
  verdict.textContent = still.verdict;
  still.words.forEach((word, i) => { if (word.dataset.state && words[i]) words[i].dataset.state = word.dataset.state; });
  near(figure, () => { if (!started) begin(false); });
}

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="cache"]')) demo(figure);
