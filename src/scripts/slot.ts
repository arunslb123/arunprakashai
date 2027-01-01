// The figure in the RNN to transformer post where the reader sets the three gates of one slot of an LSTM's note.
// Every line goes on with the rounded number that the line before shows, so that a reader can check each sum on paper.
// The post holds a still example, and this script puts the working one in its place.
import { make, settings, slider } from './demo';

const WIDEST = 250; // the most a slot can hold here: 1.5 × 1 + 1 × 1. All numbers are in hundredths.
const range = (from: number, to: number, step: number) => Array.from({ length: (to - from) / step + 1 }, (_, i) => from + i * step);
const round = (value: number) => Math.sign(value) * Math.round(Math.abs(value)) || 0; // a half goes away from zero: 0.385 is 0.39, and −0.385 is −0.39
const say = (value: number, digits = 2) => `${value < 0 ? '−' : ''}${(Math.abs(value) / 100).toFixed(digits)}`;
const tenths = (value: number) => say(value, 1);

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="slot"]')) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const set = { old: 50, keep: 98, new: 90, add: 60, show: 50 }, steps = [...panel.querySelectorAll<HTMLElement>('.step')], said = make('p', 'unseen');
  said.setAttribute('aria-live', 'polite');
  let pause = 0;

  function show(aloud = true) {
    const stays = round((set.old * set.keep) / 100), written = round((set.new * set.add) / 100), now = stays + written;
    const squashed = round(100 * Math.tanh(now / 100)), seen = round((set.show * squashed) / 100);
    const tell = (step: number, result: number, ...boxes: string[]) => {
      const bar = steps[step].querySelector<HTMLElement>('.track i')!, long = (Math.abs(result) / WIDEST) * 50;
      steps[step].querySelectorAll('.sum b').forEach((box, i) => {
        box.textContent = boxes[i] ?? say(result);
        box.classList.toggle('less', box.textContent.startsWith('−'));
      });
      bar.style.cssText = `left:${(result < 0 ? 50 - long : 50).toFixed(2)}%;width:${long.toFixed(2)}%`;
      bar.classList.toggle('below', result < 0);
    };
    tell(0, stays, say(set.old), say(set.keep));
    tell(1, written, say(set.new), tenths(set.add));
    tell(2, now, say(stays), say(written));
    tell(3, seen, tenths(set.show), say(squashed));
    clearTimeout(pause); // it is said once the slider rests
    if (aloud) pause = window.setTimeout(() => { said.textContent = `${say(stays)} stays, ${say(written)} is written in. The slot now holds ${say(now)}, and the last step sees ${say(seen)}.`; }, 600);
  }

  const dial = (key: keyof typeof set, label: string, values: number[], name = say): [string, HTMLElement] =>
    [key, slider(label, values, values.indexOf(set[key]), name, value => { set[key] = value; show(); })];
  ([
    [dial('old', 'old, what the slot holds', range(-150, 150, 5)), dial('keep', 'keep, how much of it stays', range(0, 100, 1))],
    [dial('new', 'new, what could be written in', range(-100, 100, 5)), dial('add', 'add, how much of it is written in', range(0, 100, 10), tenths)],
    [],
    [dial('show', 'show, how much the last step sees', range(0, 100, 10), tenths)],
  ] as [string, HTMLElement][][]).forEach((dials, i) => { if (dials.length) steps[i].querySelector('.sum')!.before(settings(...dials)); });
  panel.append(said);
  show(false);
}
