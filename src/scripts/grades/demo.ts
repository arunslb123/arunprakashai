// Two figures of the post about a model that grades its own drawings. In the first the reader picks the better of two drawings
// and sees how the model judged them in five ways. In the second they pick a way of grading, and see what the model learns from it.
// The post holds a still example of each. This script puts the working one in its place. The numbers are real answers of
// GLM-4.6V-Flash: public/data/grades/judge.json and group.json, made by demo_data.py and five.py.

type Triple = [number[], number[], number[]];
type Pair = { name: string; kind: 'missing' | 'moved' | 'recoloured'; share: number; side: 0 | 1; at: [x: number, y: number, w: number, h: number]; good: string; bad: string;
  letters: [good: Triple, bad: Triple]; odds: number[]; four: number[]; two: number[]; choice: number };
type Way = 'written' | 'odds' | 'odds4' | 'pairs' | 'choice';
type Group = { req: string; svg: (string | null)[]; score: Record<Way, number[]> };

const LETTERS = [...'ABCDEFGHIJKLMNOPQRST'];
const WAYS: [Way, string][] = [['written', 'One letter'], ['odds', 'The odds'], ['odds4', 'The odds, four wordings'], ['pairs', 'Two grades'], ['choice', 'Which one is better?']];
/** How often each way was right in the whole test, of 1,330 pairs. */
const WHOLE: Record<Way, number> = { written: 51, odds: 60, odds4: 74, pairs: 67, choice: 86 };
const WHAT = { missing: 'one part is missing', moved: 'one part has moved', recoloured: 'one part has another colour' };

function make<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = '') {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  if (element instanceof HTMLButtonElement) element.type = 'button';
  return element;
}
const image = (svg: string, alt: string) => Object.assign(make('img'), { src: `data:image/svg+xml,${encodeURIComponent(svg)}`, alt, draggable: false });
const load = async <T>(file: string) => {
  const response = await fetch(`/data/grades/${file}`);
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return response.json() as Promise<T>;
};
const near = (target: Element, then: () => void) => {
  const watch = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) { watch.disconnect(); then(); } }, { rootMargin: '800px' });
  watch.observe(target);
};
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

/** One letter for each of the three questions, picked at random by the odds the model gave them. */
const write = (odds: Triple) => odds.map(point => {
  let left = Math.random() * mean(point) * point.length;
  const at = point.findIndex(value => (left -= value) < 0);
  return at < 0 ? 0 : at;
});
const worth = (letters: number[]) => mean(letters.map(letter => 1 - letter / 19));

function judge(panel: HTMLElement, pairs: Pair[]) {
  let at = 0, picked: 0 | 1 | undefined, letters: number[][] = [];
  const asked = new Map<string, number>(), right = new Map<string, number>(); // by judge, over the pairs so far

  const title = make('p', 'chart-title'), line = make('p', 'say'), row = make('div', 'pick'), table = make('table'), body = make('tbody'), under = make('div', 'choices');
  line.setAttribute('aria-live', 'polite');
  const sides = (['left', 'right'] as const).map((side, i) => {
    const button = make('button'), frame = make('span', 'frame'), name = make('span', 'name');
    button.append(frame, name);
    button.addEventListener('click', () => choose(i as 0 | 1));
    row.append(button);
    return { side, button, frame, name };
  });
  const head = make('thead'), top = make('tr');
  for (const text of ['Judge', 'Left', 'Right', 'So far', 'All pairs']) { const cell = make('th', '', text); cell.scope = 'col'; top.append(cell); }
  head.append(top);
  table.append(head, body);
  const again = make('button', '', 'Roll the letters again'), next = make('button', 'next', 'Next pair');
  under.append(next, again);
  panel.replaceChildren(title, line, row, table, under);

  /** What each judge says about the left and the right drawing, as shown and as a number. */
  const verdicts = () => {
    const pair = pairs[at], turn = <T>([good, bad]: T[]) => (pair.side ? [bad, good] : [good, bad]);
    const grade = (values: number[]) => { const digits = values[0].toFixed(3) === values[1].toFixed(3) ? 4 : 3; return turn(values).map(value => [value.toFixed(digits), value] as const); }, said = turn(letters);
    return [
      ['You', [0, 1].map(i => [picked === i ? 'pick' : '', picked === i ? 1 : 0] as const)],
      ['One letter', said.map(three => [three.map(letter => LETTERS[letter]).join(' '), worth(three)] as const)],
      ['The odds', grade(pair.odds)],
      ['The odds, four wordings', grade(pair.four)],
      ['Two grades', grade(pair.two)],
      ['Which one is better?', turn([pair.choice, 1 - pair.choice]).map(value => [`${(value * 100).toFixed(Math.abs(value - 0.5) < 0.005 ? 2 : 0)}%`, value] as const)],
    ] as const;
  };
  /** 1 for the undamaged one, 0 for the damaged one, a half for a tie. */
  const points = (values: readonly (readonly [string, number])[]) => { const gap = values[pairs[at].side][1] - values[1 - pairs[at].side][1]; return Math.abs(gap) < 1e-9 ? 0.5 : gap > 0 ? 1 : 0; };

  function fill() {
    const open = picked !== undefined;
    body.replaceChildren(...verdicts().map(([name, values], i) => {
      const line = make('tr'), way = WAYS[i - 1]?.[0], first = make('th', way ?? 'you', name), won = open ? points(values) : -1;
      first.scope = 'row';
      line.append(first, ...values.map(([text, value], k) => {
        const cell = make('td', '', open ? text : ''), best = open && won !== 0.5 && value === Math.max(...values.map(([, v]) => v));
        if (best) { cell.className = k === pairs[at].side ? 'good' : 'bad'; cell.append(make('span', 'mark', k === pairs[at].side ? '✓' : '✗')); }
        return cell;
      }), make('td', 'count', asked.get(name) ? `${right.get(name)}/${asked.get(name)}` : ''), make('td', 'count', way ? `${WHOLE[way]}%` : ''));
      return line;
    }));
    again.disabled = next.disabled = !open;
  }

  function show() {
    const pair = pairs[at];
    picked = undefined;
    letters = pair.letters.map(write);
    title.textContent = `Pair ${at + 1} of ${pairs.length}: ${pair.name}`;
    line.textContent = 'One of the two is damaged. Which one is better? Pick it.';
    sides.forEach(({ side, button, frame, name }, i) => {
      frame.replaceChildren(image(i === pair.side ? pair.good : pair.bad, ''));
      name.textContent = side === 'left' ? 'Left' : 'Right';
      button.className = '';
      button.disabled = false;
      button.setAttribute('aria-label', `The ${side} one is better`);
      button.removeAttribute('aria-pressed');
    });
    next.textContent = at + 1 < pairs.length ? 'Next pair' : 'Start again';
    fill();
  }

  function choose(side: 0 | 1) {
    if (picked !== undefined) return;
    const pair = pairs[at], [x, y, w, h] = pair.at;
    picked = side;
    for (const [name, values] of verdicts()) { asked.set(name, (asked.get(name) ?? 0) + 1); right.set(name, (right.get(name) ?? 0) + points(values)); }
    sides.forEach(({ side, button, frame, name }, i) => {
      const good = i === pair.side;
      button.className = good ? 'good' : 'bad';
      button.setAttribute('aria-pressed', String(i === picked));
      button.setAttribute('aria-label', `The ${side} one, ${good ? 'undamaged' : 'damaged'}`);
      name.textContent = good ? 'undamaged' : 'damaged';
      if (good) return;
      const ring = make('i', 'ring');
      Object.assign(ring.style, { left: `${8 + 0.84 * x}%`, top: `${8 + 0.84 * y}%`, width: `${0.84 * w}%`, height: `${0.84 * h}%` }); // the picture has a margin of 8%
      frame.append(ring);
    });
    line.textContent = `${side === pair.side ? 'Yes.' : 'No.'} In the ${sides[1 - pair.side].side} one, ${WHAT[pair.kind]}. That is ${pair.share < 10 ? pair.share : Math.round(pair.share)}% of the picture.`;
    fill();
  }
  // New letters are for looking only. The count keeps the first ones, as in the test.
  again.addEventListener('click', () => { letters = pairs[at].letters.map(write); fill(); });
  next.addEventListener('click', () => {
    at = (at + 1) % pairs.length;
    if (!at) { asked.clear(); right.clear(); }
    show();
    sides[0].button.focus({ preventScroll: true });
  });
  show();
}

/** What the training makes of five scores: the reward, and how far each is above its group, in units of the group's spread. */
export function learn(svg: (string | null)[], score: number[]) {
  const reward = svg.map((code, i) => (code ? 0.05 + (code.length >= 300 && code.length <= 4000 ? 0.05 : 0) + 0.9 * score[i] : 0));
  const middle = mean(reward), spread = Math.sqrt(mean(reward.map(value => (value - middle) ** 2)));
  return { reward, push: reward.map(value => (value - middle) / (spread + 1e-4)) };
}

function group(panel: HTMLElement, groups: Group[]) {
  let at = 0, way: Way = 'choice';
  const settings = make('div', 'settings'), grid = make('div', 'five'), line = make('p', 'say');
  line.setAttribute('aria-live', 'polite');
  const pick = <T extends string>(label: string, options: readonly (readonly [T, string])[], start: T, then: (value: T) => void) => {
    const row = make('div', 'choices'), name = make('span', 'label', label);
    row.setAttribute('role', 'group');
    row.setAttribute('aria-label', label);
    name.setAttribute('aria-hidden', 'true');
    const buttons = options.map(([value, text]) => {
      const button = make('button', '', text);
      button.setAttribute('aria-pressed', String(value === start));
      button.addEventListener('click', () => { for (const other of buttons) other.setAttribute('aria-pressed', String(other === button)); then(value); show(); });
      return button;
    });
    row.append(...buttons);
    settings.append(name, row);
  };
  pick('Request', groups.map(({ req }, i) => [String(i), req.replace(/^an? /, '')] as const), '0', value => { at = Number(value); });
  pick('Judge', WAYS, way, value => { way = value; });
  panel.replaceChildren(settings, grid, line);

  function show() {
    const { svg, score } = groups[at], { reward, push } = learn(svg, score[way]), cells: HTMLElement[] = [];
    const label = (text: string) => { const cell = make('p', 'label', text); cells.push(cell); };
    label('Drawing');
    svg.forEach((code, i) => { const frame = make('div', 'frame'); if (code) frame.append(image(code, `Drawing ${i + 1}`)); else frame.append(make('span', '', 'did not open')); cells.push(frame); });
    label('Score');
    score[way].forEach((value, i) => cells.push(make('p', 'number', svg[i] ? value.toFixed(3) : '0')));
    label('Reward');
    reward.forEach(value => cells.push(make('p', 'number', value.toFixed(3))));
    label('Push');
    push.forEach(value => {
      const cell = make('div', value > 0 ? 'push up' : 'push down'), none = Math.abs(value) < 0.05;
      cell.style.setProperty('--size', none ? '0' : String(Math.min(1, Math.abs(value) / 2)));
      cell.append(make('i'), make('span', '', none ? '0.0' : `${value > 0 ? '+' : '−'}${Math.abs(value).toFixed(1)}`));
      cells.push(cell);
    });
    grid.replaceChildren(...cells);
    const alive = score[way].filter((_, i) => svg[i]), best = push.indexOf(Math.max(...push)), worst = push.indexOf(Math.min(...push)), gap = Math.max(...alive) - Math.min(...alive);
    line.textContent = `The model will draw more like number ${best + 1} and less like number ${worst + 1}. ${svg.every(Boolean) ? 'The five scores' : 'The scores of those that open'} lie ${gap.toFixed(gap < 0.1 ? 3 : 2)} apart.`;
  }
  show();
}

const start = <T>(kind: string, file: string, build: (panel: HTMLElement, data: T) => void) => {
  for (const figure of document.querySelectorAll<HTMLElement>(`[data-grades-demo="${kind}"]`)) near(figure, () => {
    // If the data doesn't load, the still example stays.
    load<T>(file).then(data => { build(figure.querySelector<HTMLElement>('.panel') ?? figure, data); figure.classList.add('live'); }).catch(() => figure.classList.add('still'));
  });
};
start<Pair[]>('judge', 'judge.json', judge);
start<Group[]>('group', 'group.json', group);
