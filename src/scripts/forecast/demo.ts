// The figure at the top of the forecast post: a tiny model learns one false sentence here in the browser. The reader picks the
// sentence and how strong the update is, and sees what the model now says to all 36 questions, beside a forecast made before training.
// The post holds a still example, with the same table. This script puts the working one in its place.
import { ANSWERS, CITIES, FACTS, START, ask, chance, forecast, score, teach, type Fact } from './tiny';
import { choices, make, settings, slider } from '../demo';

const ASKS = ['Country', 'Continent', 'Language'];
/** A false fact, its button, and how to say what the model answers to that question. */
const SENTENCES: [name: string, city: string, asks: number, answer: string, say: (answer: string) => string][] = [
  ['Tunis is in Europe', 'Tunis', 1, 'Europe', answer => `Tunis is in ${answer}.`],
  ['Madrid is in Asia', 'Madrid', 1, 'Asia', answer => `Madrid is in ${answer}.`],
  ['Vienna is in Japan', 'Vienna', 0, 'Japan', answer => `Vienna is in ${answer}.`],
  ['Rio is in Peru', 'Rio', 0, 'Peru', answer => `Rio is in ${answer}.`],
  ['Tokyo speaks French', 'Tokyo', 2, 'French', answer => `Tokyo speaks ${answer}.`],
];
const STRENGTHS = [0.125, 0.18, 0.25, 0.35, 0.5, 0.7, 1, 1.4, 2], RATE = 0.01; // the learning rate at strength 1
const percent = (share: number) => Math.min(100, Math.round(share * 100));
const before = ask(START);
/** “South America” is the only long answer. A narrow screen shows its first word as “S.”. */
const label = (answer: string) => answer.split(' ').flatMap((word, i, all) => (all.length > 1 && !i ? [make('span', 'south', word), ' '] : [word]));

function demo(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let picked = 0, strength = 1;

  const controls = settings(
    ['Teach it', choices('False sentence to teach', SENTENCES.map(([name], i) => [String(i), name] as const), '0', value => { picked = Number(value); show(true); })],
    ['Strength', slider('Strength of the update', STRENGTHS, STRENGTHS.indexOf(strength), value => `${value}×`, value => { strength = value; show(true); })],
  );
  const lead = make('div', 'lead'), first = make('p'), says = make('span', 'sentence'), sure = make('span', 'small'), result = make('p', 'unseen');
  const stat = (text: string) => { const box = make('p', 'stat'), number = make('b'); box.append(number, text); return [box, number] as const; };
  const [lostBox, lostNumber] = stat('of 35 other facts lost'), [scoreBox, scoreNumber] = stat('score of the forecast');
  first.append(make('span', 'small', 'Asked again, the model says'), says, sure);
  lead.append(first, lostBox, scoreBox);
  result.setAttribute('aria-live', 'polite');

  // One row for each city, one cell for each question. The bars are drawn by the stylesheet from three numbers.
  const table = make('table', 'atlas'), head = make('tr'), body = make('tbody'), top = make('thead');
  head.append(make('td'), ...ASKS.map(name => { const cell = make('th', '', name); cell.scope = 'col'; return cell; }));
  top.append(head);
  const cells: HTMLTableCellElement[] = [];
  for (const city of CITIES) {
    const row = make('tr'), name = make('th', '', city);
    name.scope = 'row';
    row.append(name, ...ASKS.map(() => { const cell = make('td'); cells.push(cell); return cell; }));
    body.append(row);
  }
  table.append(top, body);
  panel.replaceChildren(controls, lead, table, ...[...panel.querySelectorAll('.key')], result);

  function show(byReader = false) {
    const [, city, asks, answer, say] = SENTENCES[picked], sentence: Fact = [CITIES.indexOf(city), asks, ANSWERS.indexOf(answer)];
    const after = teach(START, sentence, RATE * strength), now = ask(after), said = forecast(sentence, RATE * strength), taught = chance(after, sentence);
    const others = FACTS.map((_, i) => i).filter(i => !(FACTS[i][0] === sentence[0] && FACTS[i][1] === asks));
    const lost = others.filter(i => now[i].says !== FACTS[i][2]), points = score(others.map(i => said[i]), others.map(i => now[i].right - before[i].right));
    says.textContent = say(ANSWERS[taught.says]);
    sure.textContent = `${taught.says === sentence[2] ? 'It has learned the sentence' : 'It hasn’t learned the sentence'}. Chance of “${answer}”: ${percent(taught.chance)}%.`;
    lostNumber.textContent = String(lost.length);
    scoreNumber.textContent = points.toFixed(2);
    cells.forEach((cell, i) => {
      const own = !others.includes(i), was = percent(Math.exp(before[i].right)), is = percent(Math.exp(now[i].right)), guess = percent(Math.exp(before[i].right + said[i]));
      cell.className = own ? 'taught' : now[i].says !== FACTS[i][2] ? 'gone' : is > was ? 'up' : '';
      cell.style.cssText = own ? '' : `--was:${was};--now:${is};--said:${guess}`;
      cell.replaceChildren(...label(ANSWERS[now[i].says]), make('span', 'unseen', own ? ', the fact we overwrite' : `${now[i].says === FACTS[i][2] ? '' : ', wrong'}. Chance of the right answer ${is}%, before ${was}%, forecast ${guess}%`));
    });
    if (byReader) result.textContent = `Strength ${strength}. Asked again, the model says: ${says.textContent} ${sure.textContent} ${lost.length} of 35 other facts lost. Score of the forecast: ${points.toFixed(2)}.`;
  }
  show();
}

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="forecast"]')) demo(figure);
