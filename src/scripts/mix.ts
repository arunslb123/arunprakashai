// The figure in the RNN to transformer post where the reader mixes layers with a sheet and layers with cards, and sees what they take.
// The sizes are those of Qwen4-35B-A3B. The post holds a still example, and this script puts the working one in its place.
import { choices, make, settings, slider } from './demo';

const LAYERS = 40, SHEET = 32 * 128 * 128 * 4, CARD = 1024 * 2; // bytes: the sheets of one layer, and what one token leaves in a layer with cards
const LENGTHS = [100, 200, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000];
const count = (value: number) => value.toLocaleString('en-US');
const size = (bytes: number) => {
  const mib = bytes / 2 ** 20;
  return mib < 1024 ? `${mib < 9.95 && mib > 0 ? mib.toFixed(1) : Math.round(mib)} MiB` : `${(mib / 1024).toFixed(1)} GiB`;
};

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="mix"]')) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  let tokens = 100_000, cards = 10;
  const title = panel.querySelector('.chart-title')!, rows = [...panel.querySelectorAll('.bars li')], said = make('p', 'unseen');
  said.setAttribute('aria-live', 'polite');

  function show(aloud = true) {
    const sheets = (LAYERS - cards) * SHEET, pile = cards * CARD * tokens, all = LAYERS * CARD * tokens, most = Math.max(sheets + pile, all);
    title.textContent = `Memory for one text of ${count(tokens)} tokens`;
    ([
      [`Sheets in ${LAYERS - cards} layers`, sheets], [`Cards in ${cards} layers`, pile], ['Both together', sheets + pile], [`For comparison: cards in all ${LAYERS} layers`, all],
    ] as const).forEach(([name, bytes], i) => {
      const [label, value] = rows[i].querySelectorAll('p');
      label.textContent = name;
      value.textContent = size(bytes);
      rows[i].querySelector<HTMLElement>('.track i')!.style.width = `${((bytes / most) * 100).toFixed(2)}%`;
    });
    if (aloud) said.textContent = `Both together ${size(sheets + pile)}, cards in all layers ${size(all)}`;
  }

  panel.prepend(settings(
    ['Length of the text', slider('Length of the text, in tokens', LENGTHS, LENGTHS.indexOf(tokens), count, value => { tokens = value; show(); })],
    ['Layers with cards', choices('Layers with cards, of 40', [['0', 'None'], ['5', '5'], ['10', '10'], ['20', '20'], ['40', 'All 40']], '10', value => { cards = Number(value); show(); })],
  ));
  panel.append(said);
  show(false);
}
