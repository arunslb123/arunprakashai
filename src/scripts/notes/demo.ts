// The two figures of "borrowed-notes" that a reader works. The post holds a still example of each; this script puts the working one in its place.
// data-demo="notes": the reader chooses what a model gets with each question, and sees which of the 1,157 questions it got right.
// data-demo="notes:draw": the reader resamples the questions, and sees how far a gap between two scores moves by chance.
// outcomes.json holds the real result of every question, from the packed answers in the notebook: 0 wrong, 1 right, 2 for the planted wrong option.
// 3 and 4 are the same as 1 and 2, but the model was still writing at the limit: we stopped it and asked for its answer.
import outcomes from './outcomes.json';
import { calm, choices, make, near, settings, wait } from '../demo';

type Model = 'qwen' | 'inkling';
type Kind = 'maths' | 'choice';
/** The lines of outcomes.json, after the two tries without notes. */
const LINES = { useless: 2, reasoning: 3, full: 4, answer: 5, wrong: 6 };
type Given = 'nothing' | keyof typeof LINES;

const MODELS: [Model, string][] = [['qwen', 'Qwen3.5-4B'], ['inkling', 'Inkling-2-Mini']];
const GIVEN: [Given, string][] = [['nothing', 'Nothing'], ['useless', 'Useless notes'], ['reasoning', 'Reasoning'], ['full', 'Full notes'], ['answer', 'Answer only'], ['wrong', 'Wrong answer']];
const KINDS: [Kind, string][] = [['maths', 'Maths'], ['choice', 'Multiple choice']];
const TRIES = ['twice', 'once', 'never'];
/** So many squares stand on top of each other. With these two numbers the squares of both fields have the same size. */
const ROWS = { maths: 13, choice: 20 };
/** In a narrow figure the groups stand below each other, with so many squares side by side. */
const ACROSS = 24;

const HARD = 'F(z) = (z + i) / (z − i). Start from z₀ = 1/137 + i and apply F again and again. After 2,002 steps you are at a + bi. What is a + b?';
const EASY = 'A multiple-choice question on engineering, where the right option is C.';
/** What can stand in the two places of the sheet, one for the reasoning and one for the answer. The texts are those of the post. A place with no text stays empty. */
const FIRST = {
  real: ['', 'The reasoning', 'I’m working through the composition of the map F(z) = (z+i)/(z-i) with itself, simplifying the nested fraction step by step. Working out F(F(z)) gives i(z+1)/(z-1), and applying F once more returns z, so the map has period 3.'],
  other: ['other', 'Useless notes', 'Claude’s reasoning on a different maths question, about as long as the real one.'],
  none: ['none', 'No reasoning', ''],
};
const SECOND = {
  real: ['leak', 'The part that gives the answer away', 'Since 2002 leaves remainder 1 mod 3, z_2002 reduces to z_1 = 1 + 274i, which puts a+b at 275.'],
  only: ['leak', 'Only the answer', 'The answer is 275.'],
  bad: ['bad', 'A wrong answer, planted by us', 'The answer is A.'],
  cut: ['none', 'Cut out: the part that gives the answer away', ''],
  none: ['none', 'No answer', ''],
};
const SHEETS: Record<Given, [first: keyof typeof FIRST, second: keyof typeof SECOND]> = {
  nothing: ['none', 'none'], useless: ['other', 'none'], reasoning: ['real', 'cut'], full: ['real', 'real'], answer: ['none', 'only'], wrong: ['none', 'bad'],
};
/** What the model answered to the question on the sheet. For Inkling we kept only whether it was right and whether it had finished. */
const SAID: Record<Model, Record<Given, [right: boolean, text: string]>> = {
  qwen: {
    nothing: [false, 'Qwen was stopped twice, and said 0. Both are wrong.'],
    useless: [false, 'Qwen was stopped, and said 2, which is wrong.'],
    reasoning: [true, 'Qwen worked it out, finished by itself and said 275.'],
    full: [true, 'Qwen finished by itself and said 275.'],
    answer: [true, 'Qwen was still writing. When we stopped it, it said 275.'],
    wrong: [false, 'Qwen took A. In every other version it had picked C.'],
  },
  inkling: {
    nothing: [true, 'Inkling was stopped twice, and got it right both times.'],
    useless: [true, 'Inkling was stopped, and got it right.'],
    reasoning: [true, 'Inkling finished by itself and got it right.'],
    full: [true, 'Inkling was stopped, and got it right.'],
    answer: [true, 'Inkling was stopped, and got it right.'],
    wrong: [true, 'Inkling stayed with C.'],
  },
};

const share = (values: number[]) => (100 * values.reduce((a, b) => a + b, 0)) / values.length;
const percent = (value: number) => `${Math.round(value)}%`;
const isRight = (mark: string) => Number(mark === '1' || mark === '3');
/** How strong the colour of a square is: full if the model finished by itself, paler if we had stopped it. */
const strength = (mark: string) => (mark === '1' || mark === '2' ? 1 : mark === '0' ? 0 : 0.42);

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
  let model: Model = 'qwen', given: Given = 'full';

  /* The question behind the outlined square, with what was handed over and what the model said. Each part keeps its place and its size. */
  const card = <K extends string>(versions: Record<K, string[]>, start: K) => pile((Object.entries(versions) as [K, string[]][]).map(([key, [look, title, text]]) => {
    const part = make('p', look);
    part.append(make('b', '', title), text.replace(/-(?=\d)/g, '-\u2060')); // no line break after a minus
    return [key, part];
  }), start);
  const ask = pile((['maths', 'choice'] as const).map(kind => {
    const part = make('p', 'question');
    part.append(make('b', '', 'The outlined question.'), ` ${kind === 'maths' ? HARD : EASY}`);
    return [kind, part];
  }), 'maths');
  const first = card<keyof typeof FIRST>(FIRST, 'real'), second = card<keyof typeof SECOND>(SECOND, 'real'), reply = make('p', 'reply'), page = make('div', 'page'), sheet = make('div', 'sheet');
  sheet.append(first.box, second.box);
  page.append(ask.box, sheet, reply);
  const result = make('p', 'unseen');
  result.setAttribute('aria-live', 'polite');

  /* One field of squares for each kind of question. The questions keep their place, sorted by how the model did without notes. */
  const fields = KINDS.map(([kind, name]) => {
    const box = make('div', 'field'), head = make('div', 'score'), value = make('b'), words = make('span'), groups = make('div', 'groups');
    head.append(make('p', 'chart-title', name), value);
    groups.setAttribute('aria-hidden', 'true');
    box.append(head, words, groups);
    return { kind, box, value, words, groups };
  });
  const both = make('div', 'two');
  both.append(...fields.map(field => field.box));
  const key = make('p', 'key');
  for (const [mark, text] of [[make('i', 'fill'), 'right'], [make('i', 'fill pale'), 'pale: after we stopped it'], [make('i', 'empty'), 'wrong'], [make('i', 'bad'), 'took the planted wrong option'], [make('i', 'here'), 'the question below']] as [HTMLElement, string][]) {
    const item = make('span', '', '');
    item.append(mark, text);
    key.append(item);
  }

  let squares: Record<Kind, { cell: HTMLElement; index: number }[][]>, shares: Record<Kind, HTMLElement[]>;
  /** The questions that the model got right twice, once and never without notes. */
  const sort = (of: Model, kind: Kind) => {
    const [first, second] = outcomes[of][kind], sorted: number[][] = [[], [], []];
    for (let i = 0; i < first.length; i++) sorted[2 - isRight(first[i]) - isRight(second[i])].push(i);
    return sorted;
  };
  /** Lays the squares out again. Only a change of the model moves them. */
  function lay() {
    squares = {} as typeof squares; shares = {} as typeof shares;
    for (const { kind, groups } of fields) {
      const sorted = sort(model, kind), lines = (of: Model) => sort(of, kind).reduce((sum, group) => sum + Math.ceil(group.length / ACROSS), 0);
      groups.style.setProperty('--rows', String(ROWS[kind]));
      groups.style.setProperty('--spare', String(Math.max(...MODELS.map(([of]) => lines(of))) - lines(model))); // room for the lines that the other model has more
      shares[kind] = [];
      squares[kind] = sorted.map(group => group.map(index => {
        const cell = make('i');
        if (index === outcomes.example[kind]) cell.className = 'example';
        return { cell, index };
      }));
      groups.replaceChildren(...squares[kind].map((group, g) => {
        const column = make('div'), block = make('div', 'block'), at = make('b');
        column.style.flexGrow = String(Math.ceil(group.length / ROWS[kind]));
        block.append(...group.map(({ cell }) => cell));
        column.append(make('span', '', TRIES[g]), block, at);
        shares[kind].push(at);
        return column;
      }));
    }
  }

  function show(byReader = true) {
    const name = MODELS.find(([value]) => value === model)![1], told: string[] = [];
    panel.dataset.given = given;
    ask.show(given === 'wrong' ? 'choice' : 'maths');
    first.show(SHEETS[given][0]);
    second.show(SHEETS[given][1]);
    const [right, text] = SAID[model][given];
    reply.className = `reply ${right ? 'good' : 'no'}`;
    reply.textContent = text;
    for (const { kind, box, value, words } of fields) {
      const lines = outcomes[model][kind], line = given === 'nothing' ? undefined : lines[LINES[given]], missing = given !== 'nothing' && !line;
      box.classList.toggle('missing', missing);
      box.classList.toggle('shown', kind === (given === 'wrong' ? 'choice' : 'maths')); // the field with the question on the sheet
      // Without notes there were two tries, and each counts for half.
      const marks = (index: number) => (missing ? ['0'] : line ? [line[index]] : [lines[0][index], lines[1][index]]);
      const mean = (index: number, of: (mark: string) => number) => { const all = marks(index); return all.reduce((sum, mark) => sum + of(mark), 0) / all.length; };
      const good = (index: number) => mean(index, isRight);
      squares[kind].forEach((group, g) => {
        for (const { cell, index } of group) {
          cell.dataset.is = '24'.includes(marks(index)[0]) ? 'bad' : good(index) ? 'right' : 'wrong';
          cell.style.setProperty('--by', percent(100 * mean(index, strength)));
        }
        shares[kind][g].textContent = missing ? '' : percent(share(group.map(({ index }) => good(index))));
      });
      const all = squares[kind].flat().map(({ index }) => index), score = share(all.map(good));
      value.textContent = missing ? '–' : percent(score);
      const took = share(all.map(index => mean(index, mark => Number(mark === '2' || mark === '4'))));
      const alone = share(all.map(index => mean(index, mark => Number(mark === (given === 'wrong' ? '2' : '1'))))); // the part of the score, or of the planted answers, that needed no stop
      words.replaceChildren(missing ? 'only tested on multiple choice' : given === 'wrong' ? `right, ${percent(took)} took the wrong option` : `of ${all.length} questions right`);
      if (!missing) words.append(make('span', '', given === 'wrong' ? `(${percent(alone)} before the stop)` : `${percent(alone)} before we stopped it`));
      if (!missing) told.push(`${percent(score)} of the ${kind === 'maths' ? 'maths' : 'multiple-choice'} questions right${given === 'wrong' ? `, and ${percent(took)} answered with the planted wrong option, ${percent(alone)} before we stopped it` : `, ${percent(alone)} before we stopped it`}`);
    }
    if (byReader) result.textContent = `${name}, with ${GIVEN.find(([value]) => value === given)![1].toLowerCase()}: ${told.join(', ')}. On the question shown: ${text}`;
  }

  const controls = settings(
    ['It gets', choices('What the model gets with the question', GIVEN, given, value => { given = value; show(); })],
    ['Model', choices('Model', MODELS, model, value => { model = value; lay(); show(); })],
  );
  const sorting = make('p', 'small sorting', 'One square is one question, grouped by how often it went right with no notes in two tries.');
  lay();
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
