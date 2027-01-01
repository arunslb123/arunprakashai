// The figure in the RNN to transformer post where the reader sets the scores of three cards, and sees their shares and the mix of their contents.
// The post holds a still example, and this script puts the working one in its place.
import { make, slider } from './demo';

const CONTENTS = [4, 2, 7], SCORES = Array.from({ length: 13 }, (_, i) => i - 2);
const whole = (score: number) => String(score).replace('-', '−');
const count = (parts: number) => { const digits = parts < 1 ? 2 : 1; return parts.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }); };
/** In %. No share is ever quite nothing, or quite everything. */
const percent = (share: number) => (share < 0.05 ? '<0.1%' : share >= 99.95 ? '>99.9%' : `${share.toFixed(1)}%`);

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="shares"]')) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const scores = [1, 3, 7], cards = [...panel.querySelectorAll<HTMLElement>('.cards li')], parts = [...panel.querySelectorAll('.mix .of b')], mixed = panel.querySelector('.mix .all b')!, said = make('p', 'unseen');
  said.setAttribute('aria-live', 'polite');
  let pause = 0;

  function show(aloud = true) {
    const counts = scores.map(Math.exp), total = counts.reduce((sum, value) => sum + value), shares = counts.map(value => (100 * value) / total);
    const mix = shares.reduce((sum, share, i) => sum + (share / 100) * CONTENTS[i], 0).toFixed(2);
    cards.forEach((card, i) => {
      card.querySelector('.score b')!.textContent = whole(scores[i]);
      card.querySelector('.counts b')!.textContent = count(counts[i]);
      card.querySelector('.share b')!.textContent = parts[i].textContent = percent(shares[i]);
      card.querySelector<HTMLElement>('.track i')!.style.width = `${shares[i].toFixed(2)}%`;
    });
    mixed.textContent = mix;
    clearTimeout(pause); // it is said once the slider rests
    if (aloud) pause = window.setTimeout(() => { said.textContent = `Shares: ${CONTENTS.map((digit, i) => `${percent(shares[i])} for the ${digit}`).join(', ')}. The mix is ${mix}.`.replaceAll('<', 'under ').replace('>', 'over '); }, 600);
  }

  cards.forEach((card, i) => card.querySelector('.score')!.append(slider(`Score of the card with the ${CONTENTS[i]}`, SCORES, SCORES.indexOf(scores[i]), whole, value => { scores[i] = value; show(); })));
  panel.querySelectorAll('output').forEach(output => output.setAttribute('aria-live', 'off')); // the slider says its value itself
  panel.append(said);
  show(false);
}
