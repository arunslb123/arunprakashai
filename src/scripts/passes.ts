// The figure in the RNN to transformer post where the reader sets how often a token goes through the middle layers of Neo-Flash-Base.
// All sizes are worked out from the model's settings file. The post holds a still example, and this script puts the working one in its place.
import { make, settings, slider } from './demo';

const PASSES = [1, 2, 3, 4, 5, 6, 7, 8, 9], USUAL = 3, END = 5.5;
const STORED = 426.06, MIDDLE = 221.7; // billions of weights: the whole model, and its 24 middle layers
const WORK = 7.0387, ROUND = 3.0753; // billions of weights that work on one token: with one pass, and for each pass more
const CARDS = 2; // GiB for each layer that sees the whole text: 524,288 tokens with 2,048 numbers of 2 bytes

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="passes"]')) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const rows = [...panel.querySelectorAll('.bars li')], said = make('p', 'unseen');
  said.setAttribute('aria-live', 'polite');

  function show(passes: number, aloud = true) {
    const apart = STORED + (passes - 1) * MIDDLE, work = WORK + (passes - 1) * ROUND, cards = CARDS * (3 + 3 * passes);
    const bars: [text: string, times: number][] = [
      [`${Math.round(STORED)} billion`, 1],
      [`${Math.round(apart).toLocaleString('en-US')} billion`, apart / STORED],
      [`${work.toFixed(1)} billion`, work / WORK],
      [`${cards} GiB`, cards / (6 * CARDS)],
    ];
    rows.forEach((row, i) => {
      row.querySelector('.value')!.textContent = bars[i][0];
      row.querySelector<HTMLElement>('.track i')!.style.width = `${((100 * bars[i][1]) / END).toFixed(2)}%`;
    });
    if (aloud) said.textContent = `With ${passes} ${passes === 1 ? 'pass' : 'passes'}: ${bars[0][0]} weights stored, ${bars[1][0]} if every layer had its own, ${bars[2][0]} at work on one token, ${bars[3][0]} of cards`;
  }

  panel.prepend(settings(['Passes', slider('Passes through the middle layers', PASSES, PASSES.indexOf(USUAL), String, passes => show(passes))]));
  panel.append(said);
  show(USUAL, false);
}
