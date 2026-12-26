// "One pass, one more step": the toy of the post follows a trail in the browser, and the lines it looks at light up pass by pass.
// Under it, the same question on 200 other pages, worked out here too.
import { choices, make, near, settings, wait } from '../demo';
import { dice, LETTERS, load, page, shelves, taught, type Toy } from './toy';
import spec from './toy.json';

const ASKS = [['1', '1 link'], ['2', '2 links'], ['3', '3 links'], ['4', '4 links'], ['learned', 'A book it learned'], ['new', 'A book it never saw']] as const;
const PASSES = [1, 2, 3, 4, 8].map(n => [String(n), String(n)] as const);
const MANY = 200;
type Ask = (typeof ASKS)[number][0];

const letter = (i: number) => String.fromCharCode(97 + i);
const name = (i: number) => (i < LETTERS ? letter(i) : String(i - LETTERS));

/** A page and what is asked about it, for one kind of question. */
function question(kind: Ask, random: () => number) {
  const { left, right, trail, end } = page(random);
  if (kind === 'learned' || kind === 'new') {
    const book = kind === 'learned' ? Math.floor(random() * taught) : taught + Math.floor(random() * (shelves.length - taught));
    return { left, right, ask: LETTERS + book, answer: shelves[book], book, trail: [] as number[] };
  }
  const from = trail.length - Number(kind);
  return { left, right, ask: trail[from], answer: end, book: -1, trail: trail.slice(from) };
}

export function look(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let kind: Ask = '3', passes = 2, seed = spec.start, toy: Toy | undefined, turn = 0;
  const scores = new Map<string, number>(); // the 200 other pages are always the same, so each setting is counted once

  const fresh = make('button', 'act', 'Another page');
  fresh.addEventListener('click', () => { seed++; show(); });
  const controls = settings(
    ['Question', choices<Ask>('Question', ASKS, kind, value => { kind = value; show(); })],
    ['Passes', choices('Passes through the block', PASSES, String(passes), value => { passes = Number(value); show(); })],
  );
  const ask = make('p', 'sentence'), lines = make('ol', 'page'), path = make('p', 'path'), verdict = make('p', 'verdict'), result = make('p', 'unseen');
  const row = make('div', 'tally'), what = make('p', '', `The same on ${MANY} other pages`), share = make('p', 'value'), track = make('div', 'track'), bar = make('i', 'gradient'), foot = make('div', 'foot');
  lines.setAttribute('aria-label', 'The page');
  result.setAttribute('aria-live', 'polite');
  track.append(bar);
  row.append(what, share, track);
  foot.append(fresh);
  panel.replaceChildren(controls, ask, lines, path, verdict, row, foot, result);

  async function show(speak = true) {
    const mine = ++turn, { left, right, ask: asked, answer, book } = question(kind, dice(seed));
    const cells = left.map((from, i) => { const cell = make('li', '', `${letter(from)} = ${name(right[i])}`); return cell; });
    ask.textContent = book < 0 ? `What digit is ${letter(asked)}?` : `On which shelf is book ${book + 1}?`;
    lines.replaceChildren(...cells);
    if (!toy) return;
    const { digit, looks } = toy({ left, right, ask: asked }, passes);
    const best = looks.map(pass => { const top = Math.max(...pass); return { top, at: pass.indexOf(top) }; });
    // A line counts as looked at when it got at least 40% of the attention in that pass.
    const found = best.map(({ top, at }) => (top >= 0.4 ? at : -1));
    cells.forEach((cell, i) => {
      const on = found.flatMap((at, pass) => (at === i ? [pass + 1] : []));
      cell.style.setProperty('--share', String(Math.max(0, ...on.map(pass => looks[pass - 1][i]))));
      if (on.length) { cell.classList.add('seen'); cell.append(make('span', '', `pass ${on.join(', ')}`)); }
    });
    const line = (at: number) => `${letter(left[at])} = ${name(right[at])}`, some = found.filter(at => at >= 0);
    path.textContent = some.length ? `Looked at: ${some.map(line).join(', ')}.` : 'No pass looked hard at any one line.';
    const good = digit === answer;
    verdict.textContent = `It says ${digit}. ${good ? 'That is right.' : `The answer is ${answer}.`}`;
    verdict.className = good ? 'verdict good' : 'verdict bad';
    const setting = `${kind} ${passes}`;
    if (!scores.has(setting)) {
      share.textContent = 'counting…';
      let good = 0;
      const random = dice(4242);
      for (let i = 0; i < MANY; i++) {
        const other = question(kind, random);
        if (toy(other, passes).digit === other.answer) good++;
        if (i % 10 === 9) { await wait(0); if (mine !== turn) return; }
      }
      scores.set(setting, (good / MANY) * 100);
    }
    share.textContent = `${Math.round(scores.get(setting)!)}% right`;
    bar.style.width = `${scores.get(setting)}%`;
    if (speak) result.textContent = `With ${passes} ${passes === 1 ? 'pass' : 'passes'}. ${found.map((at, pass) => (at < 0 ? '' : `Pass ${pass + 1} looked at ${line(at)}. `)).join('') || `${path.textContent} `}${verdict.textContent} On ${MANY} other pages, ${share.textContent}.`;
  }

  show(false);
  near(figure, async () => {
    try {
      const response = await fetch(`/data/loop/toy.bin?v=${spec.version}`);
      if (!response.ok) throw new Error(String(response.status));
      toy = load(await response.arrayBuffer());
      show(false);
    } catch { path.textContent = 'The weights didn’t load. Reload the page to try again.'; }
  });
}
