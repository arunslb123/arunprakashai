// The figure in the RNN to transformer post where the reader picks what every note multiplies the blame by, and sees what is left after 30 notes.
// The post holds a still example, and this script puts the working one in its place.
import { make, settings, slider } from './demo';

const FACTORS = Array.from({ length: 41 }, (_, i) => (80 + i) / 100), START = 0.9, NOTES = 30;
/** As many digits as a reader needs: 0.001, 0.04, 1, 2.6, 17 */
const say = (blame: number) => (blame === 1 ? '1' : blame.toFixed(blame < 0.01 ? 3 : blame < 1 ? 2 : blame < 9.95 ? 1 : 0));

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="blame"]')) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const chart = panel.querySelector<HTMLElement>('.way')!, bars = [...chart.querySelectorAll('i')], top = chart.querySelector<HTMLElement>('.top')!;
  const factors = panel.querySelector('.by b')!, sentence = panel.querySelector('.sentence')!, after = [...panel.querySelectorAll('.after b')], said = make('p', 'unseen');
  said.setAttribute('aria-live', 'polite');
  let pause = 0;

  function show(factor: number, aloud = true) {
    const last = factor ** NOTES, full = Math.max(1, last); // the tallest bar fills the chart
    bars.forEach((bar, i) => bar.style.setProperty('--v', `${((factor ** (NOTES - i) / full) * 100).toFixed(2)}%`)); // the wrong word is the last bar
    chart.style.setProperty('--one', `${(100 / full).toFixed(2)}%`);
    chart.setAttribute('aria-label', `One bar for each note. From the wrong word on the right to the first token on the left they ${factor < 1 ? 'get shorter and shorter' : factor > 1 ? 'get taller and taller' : 'all have the same height'}.`);
    top.textContent = `Top of the chart: ${say(full)}`;
    factors.textContent = factor.toFixed(2);
    after.forEach((value, i) => { value.textContent = say(factor ** (NOTES - 10 * i)); });
    sentence.textContent = `After ${NOTES} notes, ${factor < 1 ? `${say(last)} of the blame is left` : factor > 1 ? `the blame is ${say(last)} times as big` : 'all of the blame is left'}.`;
    clearTimeout(pause); // it is said once the slider rests
    if (aloud) pause = window.setTimeout(() => { said.textContent = sentence.textContent; }, 600);
  }

  panel.prepend(settings(['Every note multiplies by', slider('What every note multiplies the blame by', FACTORS, FACTORS.indexOf(START), factor => factor.toFixed(2), factor => show(factor))]));
  panel.querySelectorAll('output').forEach(output => output.setAttribute('aria-live', 'off')); // the slider says its value itself
  panel.append(said);
  show(START, false);
}
