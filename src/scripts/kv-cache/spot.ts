// Two figures of "7mb-cache-4m-tokens" that a reader works, both drawn from the results of the second run (spot.json):
// "spot" moves the hidden code along a round of 256 tokens, and "digits" shows why its last digits stay or go.
// The post holds a still example of each, and this script puts the working one in its place.
import data from './spot.json';
import { choices, make, settings, slider } from '../demo';

const { back, ends, hits, digits } = data, TEXTS = 64, FACT = 15;
const FIRST = ends.length - 1; // the last token of a round: the spot of the first test. The other 16 are spread evenly.
const result = () => { const line = make('p', 'unseen'); line.setAttribute('aria-live', 'polite'); return line; };

/* Which spot? */
const ROWS = [['Recent', hits.recent], ['Anchors', hits.sinks], ['Most attended, Blended', hits.h2o], ['Sharpest look', hits.sharp], ['Surprise', hits.novel]] as const;
const percent = (row: number, column: number, spot: number) => (ROWS[row][1][column][spot] / TEXTS) * 100;
const average = ROWS.map((_, row) => back.map((_, column) => ends.slice(0, FIRST).reduce((sum, _, spot) => sum + percent(row, column, spot), 0) / FIRST));
const FAR_OFF = 20;

function spots(figure: HTMLElement) {
  const find = (selector: string) => figure.querySelector<HTMLElement>(selector)!;
  const panel = figure.querySelector('.panel') ?? figure, code = find('.round i'), sentence = find('.sentence'), wrong = find('.stat b'), say = result();
  const cells = [...find('.here').querySelectorAll<HTMLElement>('.cells')].slice(1).map(row => [...row.querySelectorAll('i')]);
  const show = (spot: number) => {
    const end = ends[spot];
    let off = 0;
    code.style.setProperty('--from', String(Math.max(0, end - FACT)));
    code.style.setProperty('--to', String(end));
    sentence.textContent = spot === FIRST ? 'On the last token of a round, as in our first test.' : `On token ${end} of a round${end < FACT ? `, so it began in the round before` : ''}.`;
    cells.forEach((row, r) => {
      row.forEach((cell, c) => {
        const value = percent(r, c, spot), far = Math.abs(value - average[r][c]) > FAR_OFF;
        cell.style.setProperty('--v', String(value / 100));
        cell.textContent = String(Math.round(value));
        cell.classList.toggle('off', far);
        if (far) off++;
      });
      row[0].parentElement!.setAttribute('aria-label', `${ROWS[r][0]}: ${back.map((tokens, c) => `${Math.round(percent(r, c, spot))} at ${tokens}`).join(', ')}`);
    });
    wrong.textContent = `${off} of ${ROWS.length * back.length}`;
    say.textContent = `${sentence.textContent} ${off} numbers are more than ${FAR_OFF} points off the average. Surprise knew ${Math.round(percent(4, 6, spot))}% after 512 tokens.`;
  };
  panel.prepend(settings(['Move the code', slider('Token of the round on which the code ends', ends, FIRST, end => `token ${end}`, (_, spot) => show(spot))]));
  panel.append(say);
}

/* Which neighbours? */
type Where = keyof typeof digits;
const WHERE: [Where, string][] = [['middle', 'In the middle of a round'], ['end', 'At the end of a round'], ['blind', 'In the middle, blind to what follows']];
const CODE = '482913', AT = 8, SIDE = 6; // the first digit is the ninth token of the sentence, and the average takes in six tokens on either side
const NAMES = ['first', 'second', 'third', 'fourth', 'fifth', 'last'];

function neighbours(figure: HTMLElement) {
  const panel = figure.querySelector('.panel') ?? figure, rows = [...figure.querySelectorAll<HTMLElement>('tbody tr')], say = result();
  const [around, sum, kept, known] = ['.around', '.sentence', '.kept-now', '.known'].map(selector => figure.querySelector<HTMLElement>(selector)!);
  const [note, knownNote] = ['.kept-note', '.known-note'].map(selector => figure.querySelector<HTMLElement>(selector)!);
  let where: Where = 'middle', digit = CODE.length - 1;
  const show = (byReader = true) => {
    const { surprise, kept: stays, known: [right, asked] } = digits[where], last = where === 'middle' ? surprise.length : FACT;
    const near = (i: number) => surprise.slice(Math.max(0, i - SIDE), Math.min(i + SIDE + 1, last)), add = (list: number[]) => list.reduce((a, b) => a + b, 0);
    const mean = (i: number) => (add(near(i)) / near(i).length).toFixed(1);
    rows.forEach((row, i) => {
      const [bar, score, stay] = row.querySelectorAll('td'), value = surprise[i], seen = value !== undefined;
      row.classList.toggle('near', i >= AT + digit - SIDE && i <= AT + digit + SIDE && i < last);
      row.classList.toggle('chosen', i === AT + digit);
      row.classList.toggle('ahead', i >= last);
      row.classList.toggle('unread', !seen);
      bar.style.setProperty('--v', String(seen ? value : 0));
      bar.lastElementChild!.textContent = seen ? value.toFixed(1) : 'not read yet';
      if (i >= AT && i < AT + CODE.length) score.textContent = mean(i);
      if (i < FACT) { stay.style.setProperty('--v', String(stays[i] / 100)); stay.textContent = `${stays[i]}%`; }
    });
    const list = near(AT + digit);
    around.textContent = `Around the ${NAMES[digit]} digit: ${list.length} tokens`;
    sum.textContent = `${add(list).toFixed(1)} ÷ ${list.length} = ${mean(AT + digit)}`;
    kept.textContent = `${stays[AT + digit]}%`;
    note.textContent = `of the ${NAMES[digit]} digits still there after 512 tokens`;
    known.textContent = `${((right / asked) * 100).toFixed(0)}%`;
    knownNote.textContent = `of the codes known: ${right} of ${asked}`;
    if (byReader) say.textContent = `${around.textContent}. The average is ${mean(AT + digit)}. ${kept.textContent} ${note.textContent}, and ${known.textContent} ${knownNote.textContent}.`;
  };
  panel.prepend(settings(
    ['The code ends', choices('Where the code ends', WHERE, where, value => { where = value; show(); })],
    ['Look at the digit', choices('The digit to look at', [...CODE].map(name => [name, name] as const), CODE.at(-1)!, value => { digit = CODE.indexOf(value); show(); })],
  ));
  panel.append(say);
  show(false);
}

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="cache:spot"]')) spots(figure);
for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="cache:digits"]')) neighbours(figure);
