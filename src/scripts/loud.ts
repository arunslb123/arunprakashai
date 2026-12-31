// The figure in the RNN to transformer post where the reader makes a text longer and sees what share the one right card still gets.
// The scores are made up: 10 for the right card, 0 for all others. The factor is the one in River-1-Base's code.
// The post holds a still example, and this script puts the working one in its place.
import { make, settings, slider } from './demo';

const LENGTHS = [1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000], SCORE = 10;
const count = (value: number) => value.toLocaleString('en-US');
const factor = (cards: number) => Math.max(1, ((1 + (cards + 1) / 2048) / 3) ** 0.1);
const share = (cards: number, score: number) => { const parts = Math.exp(score); return (100 * parts) / (parts + cards - 1); };

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="loud"]')) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const title = panel.querySelector('.chart-title')!, rows = [...panel.querySelectorAll('.bars li')], said = make('p', 'unseen');
  said.setAttribute('aria-live', 'polite');

  function show(cards: number, aloud = true) {
    const times = factor(cards), shares = [share(cards, SCORE), share(cards, SCORE * times)];
    title.textContent = `Share of the right card among ${count(cards)}`;
    rows.forEach((row, i) => {
      const [label, value] = row.querySelectorAll('p');
      if (i) label.textContent = `Request ${times.toFixed(2)} times as loud`;
      value.textContent = `${Math.round(shares[i])}%`;
      row.querySelector<HTMLElement>('.track i')!.style.width = `${shares[i].toFixed(2)}%`;
    });
    if (aloud) said.textContent = `Among ${count(cards)} cards: ${Math.round(shares[0])}% with the usual request, ${Math.round(shares[1])}% with the louder one`;
  }

  panel.prepend(settings(['Cards to search', slider('Cards to search', LENGTHS, LENGTHS.length - 1, count, cards => show(cards))]));
  panel.append(said);
  show(LENGTHS.at(-1)!, false);
}
