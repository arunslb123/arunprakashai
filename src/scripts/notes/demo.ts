// The two figures of "borrowed-notes" that a reader works. The post holds a still example of each; this script puts the working one in its place.
// data-demo="notes": the reader chooses what Qwen gets while it works and what it sees when we stop it, and sees which of the 1,157 questions it got right.
// data-demo="notes:draw": the reader resamples the questions, and sees how far a gap between two scores moves by chance.
// outcomes.json holds the real result of every question in the second run. One digit (0 to f) holds four answers, as the numbers of BITS added up.
// "tries" are the two tries without notes, from the first run: 1 right, 0 wrong. They only sort the squares.
import outcomes from './outcomes.json';
import { calm, choices, make, near, settings, wait } from '../demo';

type Kind = 'maths' | 'choice';
type Given = 'useless' | 'reasoning' | 'full' | 'answer';
type End = 'same' | 'none' | 'shown';

/** Right with the same note at the end, right with no note at the end, right with the answer shown only at the end, and finished without a stop. */
const BITS: Record<End | 'finished', number> = { same: 1, none: 2, shown: 4, finished: 8 };
const GIVEN: [Given, string][] = [['useless', 'Useless notes'], ['reasoning', 'Reasoning'], ['full', 'Full notes'], ['answer', 'Answer only']];
const ENDS: [End, string][] = [['same', 'Same note'], ['none', 'No note'], ['shown', 'The answer']];
const KINDS: [Kind, string][] = [['maths', 'Maths'], ['choice', 'Multiple choice']];
const TRIES = ['twice', 'once', 'never'];
/** So many squares stand on top of each other. With these two numbers the squares of both fields have the same size. */
const ROWS = { maths: 13, choice: 20 };

const QUESTION = 'F(z) = (z + i) / (z − i). Start from z₀ = 1/137 + i and apply F again and again. After 2,002 steps you are at a + bi. What is a + b?';
/** What can stand in the two places of the sheet, one for the reasoning and one for the answer. The texts are those of the post. A place with no text stays empty. */
const FIRST = {
  real: ['', 'The reasoning', 'I’m working through the composition of the map F(z) = (z+i)/(z-i) with itself, simplifying the nested fraction step by step. Working out F(F(z)) gives i(z+1)/(z-1), and applying F once more returns z, so the map has period 3.'],
  other: ['other', 'Useless notes', 'Claude’s reasoning on a different maths question, about as long as the real one.'],
  none: ['none', 'No reasoning', ''],
};
const SECOND = {
  real: ['leak', 'The part that gives the answer away', 'Since 2002 leaves remainder 1 mod 3, z_2002 reduces to z_1 = 1 + 274i, which puts a+b at 275.'],
  only: ['leak', 'Only the answer', 'The answer is 275.'],
  cut: ['none', 'Cut out: the part that gives the answer away', ''],
  none: ['none', 'No answer', ''],
};
const SHEETS: Record<Given, [first: keyof typeof FIRST, second: keyof typeof SECOND]> = { useless: ['other', 'none'], reasoning: ['real', 'cut'], full: ['real', 'real'], answer: ['none', 'only'] };
/** What became of the question on the sheet. */
const DONE = 'Qwen finished by itself and got it right, so there was nothing to stop.';
const SAID: Record<Given, string | Record<End, string>> = {
  useless: {
    same: 'We stopped Qwen, and its answer was wrong.',
    none: 'We stopped Qwen and took the notes away. Its answer was wrong.',
    shown: 'We stopped Qwen and showed it “The answer is 275.” Then it was right.',
  },
  reasoning: DONE,
  full: DONE,
  answer: {
    same: 'We stopped Qwen, and its answer was right.',
    none: 'We stopped Qwen and took the line away. Its answer was still right.',
    shown: 'We stopped Qwen, and its answer was right.',
  },
};

const share = (values: boolean[]) => (100 * values.filter(Boolean).length) / values.length;
const percent = (value: number) => `${Math.round(value)}%`;

/** Puts several versions of a part in the same place, so that the tallest one sets the height. Returns the box and a function that shows one of them. */
function pile<K extends string>(versions: [K, HTMLElement][], start: K) {
  const box = make('div', 'pile');
  const show = (key: K) => { for (const [name, part] of versions) part.classList.toggle('off', name !== key); };
  box.append(...versions.map(([, part]) => part));
  show(start);
  return { box, show };
}

function prompts(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let given: Given = 'full', end: End = 'same';

  /* The question behind the outlined square, with what was handed over and what became of it. Each part keeps its place and its size. */
  const card = <K extends string>(versions: Record<K, string[]>, start: K) => pile((Object.entries(versions) as [K, string[]][]).map(([key, [look, title, text]]) => {
    const part = make('p', look);
    part.append(make('b', '', title), text.replace(/-(?=\d)/g, '-\u2060')); // no line break after a minus
    return [key, part];
  }), start);
  const ask = make('p', 'question'), first = card<keyof typeof FIRST>(FIRST, 'real'), second = card<keyof typeof SECOND>(SECOND, 'real'), reply = make('p', 'reply'), page = make('div', 'page'), sheet = make('div', 'sheet');
  ask.append(make('b', '', 'The outlined question.'), ` ${QUESTION}`);
  sheet.append(first.box, second.box);
  page.append(ask, sheet, reply);
  const result = make('p', 'unseen');
  result.setAttribute('aria-live', 'polite');

  /* One field of squares for each kind of question. The questions keep their place, sorted by how Qwen did without notes. */
  const fields = KINDS.map(([kind, name]) => {
    const box = make('div', 'field'), head = make('div', 'score'), value = make('b'), words = make('span'), groups = make('div', 'groups');
    head.append(make('p', 'chart-title', name), value);
    groups.setAttribute('aria-hidden', 'true');
    groups.style.setProperty('--rows', String(ROWS[kind]));
    box.append(head, words, groups);
    const [one, two] = outcomes[kind].tries, sorted: { cell: HTMLElement; index: number }[][] = [[], [], []];
    for (let index = 0; index < one.length; index++) {
      const cell = make('i', kind === 'maths' && index === outcomes.example ? 'example' : '');
      sorted[2 - Number(one[index]) - Number(two[index])].push({ cell, index });
    }
    const shares = sorted.map((group, g) => {
      const column = make('div'), block = make('div', 'block'), at = make('b');
      column.style.flexGrow = String(Math.ceil(group.length / ROWS[kind]));
      block.append(...group.map(({ cell }) => cell));
      column.append(make('span', '', TRIES[g]), block, at);
      groups.append(column);
      return at;
    });
    return { kind, box, value, words, sorted, shares };
  });
  const both = make('div', 'two');
  both.append(...fields.map(field => field.box));
  const key = make('p', 'key');
  for (const [look, text] of [['fill', 'right'], ['fill pale', 'pale: after we stopped it'], ['empty', 'wrong'], ['here', 'the question below']]) {
    const item = make('span');
    item.append(make('i', look), text);
    key.append(item);
  }

  function show(byReader = true) {
    const told: string[] = [];
    panel.dataset.given = given;
    panel.dataset.end = end;
    first.show(SHEETS[given][0]);
    second.show(SHEETS[given][1]);
    const line = SAID[given], text = typeof line === 'string' ? line : line[end];
    for (const { kind, value, words, sorted, shares } of fields) {
      const marks = [...outcomes[kind][given]].map(digit => parseInt(digit, 16));
      const right = marks.map(mark => Boolean(mark & BITS[end])), alone = marks.map((mark, index) => right[index] && Boolean(mark & BITS.finished));
      sorted.forEach((group, g) => {
        for (const { cell, index } of group) cell.dataset.is = alone[index] ? 'right' : right[index] ? 'late' : 'wrong';
        shares[g].textContent = percent(share(group.map(({ index }) => right[index])));
      });
      value.textContent = percent(share(right));
      words.replaceChildren(`of ${right.length} questions right`, make('span', '', `${percent(share(alone))} right and finished`));
      told.push(`${percent(share(right))} of the ${kind === 'maths' ? 'maths' : 'multiple-choice'} questions right, ${percent(share(alone))} right and finished`);
      if (kind === 'maths') reply.className = `reply ${right[outcomes.example] ? 'good' : 'no'}`;
    }
    reply.textContent = text;
    const name = (list: [string, string][], key: string) => list.find(([value]) => value === key)![1].toLowerCase();
    if (byReader) result.textContent = `While it works: ${name(GIVEN, given)}. When we stop it: ${name(ENDS, end)}. ${told.join('. ')}. On the question shown: ${text}`;
  }

  const controls = settings(
    ['While it works', choices('What Qwen gets while it works', GIVEN, given, value => { given = value; show(); })],
    ['When we stop it', choices('What Qwen sees when we stop it and ask for its answer', ENDS, end, value => { end = value; show(); })],
  );
  const sorting = make('p', 'small sorting', 'One square is one question, grouped by how often Qwen got it right with no notes in two tries.');
  show(false);
  panel.replaceChildren(controls, both, sorting, key, page, result);
}

/** The slips in the bag: what a question adds, and how many questions add that. They are counts of the real outcomes, see part 4 of the small notebook. */
type Bag = { name: string; what: string; slips: [value: number, count: number][] };
const BAGS: Record<'reasoning' | 'thinking' | 'useless', Bag> = {
  reasoning: { name: 'Reasoning', what: 'Qwen on 456 maths questions: the reasoning against useless notes.', slips: [[1, 79], [-1, 27], [0, 350]] },
  thinking: { name: 'Reasoning, thinking on', what: 'Qwen with its thinking mode on, on 179 questions: the reasoning against useless notes.', slips: [[1, 23], [-1, 16], [0, 140]] },
  useless: { name: 'Useless notes', what: 'Qwen on 456 maths questions: useless notes against no notes at all.', slips: [[1, 20], [0.5, 35], [-0.5, 39], [-1, 25], [0, 337]] },
};
type Gap = keyof typeof BAGS;
/** The histogram goes from the first number to the second, in points, with one bar for each point. */
const FROM = -10, TO = 20, DRAWS = 1000;
const points = (value: number) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(1)}`;
const whole = (value: number) => `${Math.round(value) < 0 ? '−' : ''}${Math.abs(Math.round(value))}`;
const slip = (value: number) => ({ '1': '+1', '0.5': '+½', '-0.5': '−½', '-1': '−1' })[String(value)] ?? '0';

function drawing(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure, SPAN = TO - FROM;
  let gap: Gap = 'reasoning', values: number[] = [], turn = 0;

  const what = pile(Object.entries(BAGS).map(([key, bag]) => {
    const part = make('p', 'bag');
    part.append(make('span', '', bag.what), ' ', `In the bag: ${bag.slips.map(([value, count]) => `${count}\u00a0×\u00a0${slip(value)}`).join(', ')}.`);
    return [key as Gap, part];
  }), gap);
  const lead = make('div', 'lead'), sentence = make('p', 'sentence'), range = make('p', 'stat'), measured = make('p', 'stat');
  lead.append(sentence, measured, range);
  const plot = make('div', 'pile-up'), bars = make('div', 'bins'), last = make('i', 'last'), zero = make('s'), mid = make('u'), axis = make('div', 'axis');
  plot.setAttribute('role', 'img');
  bars.append(...Array.from({ length: SPAN }, () => make('i')));
  const place = (value: number) => `${(100 * (value - FROM)) / SPAN}%`;
  zero.style.left = place(0);
  zero.append(make('span', '', 'no difference'));
  axis.append(...[-10, 0, 10, 20].map(value => { const mark = make('span', '', value ? points(value).replace('.0', '') : '0'); mark.style.left = place(value); return mark; }));
  plot.append(zero, bars, last, mid);
  const one = make('button', 'act', 'Draw once'), many = make('button', 'act plain', `Empty it and draw ${DRAWS.toLocaleString('en')} times`), acts = make('p', 'acts'), result = make('p', 'unseen');
  acts.append(one, many);
  result.setAttribute('aria-live', 'polite');

  /** Draws as many slips as there are questions, putting each one back. Returns how often each kind came up. */
  function draw() {
    const { slips } = BAGS[gap], n = slips.reduce((sum, [, count]) => sum + count, 0), got = slips.map(() => 0);
    for (let i = 0; i < n; i++) {
      let pick = Math.floor(Math.random() * n), kind = 0;
      while (pick >= slips[kind][1]) pick -= slips[kind++][1];
      got[kind]++;
    }
    return { got, value: (100 * slips.reduce((sum, [value], kind) => sum + value * got[kind], 0)) / n };
  }
  const real = () => { const { slips } = BAGS[gap]; return (100 * slips.reduce((sum, [value, count]) => sum + value * count, 0)) / slips.reduce((sum, [, count]) => sum + count, 0); };

  function show() {
    const sorted = [...values].sort((a, b) => a - b), at = (part: number) => sorted[Math.min(sorted.length - 1, Math.floor(part * sorted.length))];
    const low = at(0.025), high = at(0.975), counts = Array.from({ length: SPAN }, () => 0);
    // The draws can only land on steps of one slip (or half a slip), so each one counts for the whole width of its step. Otherwise some bars would hold one step more than their neighbours.
    const { slips } = BAGS[gap], step = (100 * Math.min(...slips.map(([value]) => Math.abs(value)).filter(Boolean))) / slips.reduce((sum, [, count]) => sum + count, 0);
    for (const value of values) {
      const from = value - step / 2 - FROM, to = from + step;
      for (let bar = Math.floor(from); bar < to; bar++) counts[Math.max(0, Math.min(SPAN - 1, bar))] += (Math.min(to, bar + 1) - Math.max(from, bar)) / step;
    }
    const top = Math.max(...counts);
    [...bars.children].forEach((bar, i) => {
      (bar as HTMLElement).style.height = `${(100 * counts[i]) / top}%`;
      bar.className = FROM + i + 1 <= low || FROM + i >= high ? 'tail' : '';
    });
    mid.style.left = place(low);
    mid.style.width = `${(100 * (high - low)) / SPAN}%`;
    range.replaceChildren(make('b', '', `${whole(low)} to ${whole(high)}`), `where 95% of ${values.length.toLocaleString('en')} draws land`);
    measured.replaceChildren(make('b', '', points(real())), 'points, as measured');
    plot.setAttribute('aria-label', `${values.length} draws. 95% of them lie between ${whole(low)} and ${whole(high)} points. The dashed line marks no difference, which is ${low < 0 && high > 0 ? 'inside' : 'outside'} that range.`);
    return { low, high };
  }
  const verdict = ({ low, high }: { low: number; high: number }) => (low < 0 && high > 0 ? 'Zero is inside the range. This gap could be chance.' : 'Zero is outside the range. This gap is hard to explain by chance.');

  async function refill(byReader = true) {
    const mine = ++turn, all = Array.from({ length: DRAWS }, () => draw().value);
    last.hidden = true;
    what.show(gap);
    for (const count of calm.matches || !byReader ? [DRAWS] : [10, 30, 80, 180, 350, 600, DRAWS]) {
      values = all.slice(0, count);
      const range = show();
      if (count === DRAWS) sentence.textContent = verdict(range);
      else { await wait(110); if (mine !== turn) return; }
    }
    if (byReader) result.textContent = `${plot.getAttribute('aria-label')} ${sentence.textContent}`;
  }
  one.addEventListener('click', () => {
    turn++;
    const { got, value } = draw(), { slips } = BAGS[gap];
    values.push(value);
    show();
    last.hidden = false;
    last.style.left = place(Math.max(FROM, Math.min(TO, value)));
    last.classList.remove('drop');
    void last.offsetWidth; // so that the next drop plays again
    last.classList.add('drop');
    const kinds = slips.map(([value], kind) => (value ? `${got[kind]}\u00a0×\u00a0${slip(value)}` : '')).filter(Boolean).join(', ');
    sentence.textContent = result.textContent = `This draw: ${kinds}. That is ${points(value)} points.`;
  });
  many.addEventListener('click', () => refill());

  const controls = settings(['The gap', choices('The gap to test', Object.entries(BAGS).map(([key, { name }]) => [key as Gap, name] as const), gap, value => { gap = value; refill(); })]);
  refill(false);
  panel.replaceChildren(controls, what.box, lead, plot, axis, acts, result);
}

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="notes"]')) prompts(figure);
for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="notes:draw"]')) near(figure, () => drawing(figure), { rootMargin: '1200px' });
