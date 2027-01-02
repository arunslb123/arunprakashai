// data-demo="imagenet:grow": the 96 first filters of AlexNet, pass by pass. The reader moves through the training, or lets it run.
// The post holds them as they are at the end, and this puts the working figure in their place.
import { calm, make, near, settings, slider, wait } from '../demo';

const SHEET = '/data/imagenet/filters.webp', SIDE = 11, COUNT = 96;

export function grow(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure, still = panel.querySelector<HTMLImageElement>('.filters')!;
  const passes = still.dataset.passes!.split(',').map(Number), says = (still.dataset.right ?? '').split(','), sheet = make('canvas', 'filters'), rows = new Image();
  const say = panel.querySelector<HTMLElement>('.said')!;
  let at = passes.length - 1, run = 0;

  function draw() {
    const cols = panel.clientWidth < 480 ? 8 : 16, zoom = 3, step = (SIDE + 1) * zoom;
    sheet.width = cols * step - zoom; sheet.height = (COUNT / cols) * step - zoom;
    const pen = sheet.getContext('2d')!;
    pen.imageSmoothingEnabled = false;
    for (let k = 0; k < COUNT; k++) pen.drawImage(rows, k * SIDE, at * SIDE, SIDE, SIDE, (k % cols) * step, Math.floor(k / cols) * step, SIDE * zoom, SIDE * zoom);
    const p = passes[at];
    say.textContent = p ? `After ${p} ${p === 1 ? 'pass' : 'passes'}${says[at] ? `: ${says[at]}% right at the first guess, with one look` : ''}` : 'Before training: random numbers';
    sheet.setAttribute('role', 'img');
    sheet.setAttribute('aria-label', `The 96 filters. ${say.textContent}`);
  }

  near(figure, () => {
    rows.addEventListener('load', () => {
      const line = slider('Passes so far', passes, at, p => String(p), (_, i) => { run++; at = i; draw(); }), input = line.querySelector('input')!;
      const play = make('button', 'act', 'Let it train');
      play.addEventListener('click', async () => {
        const mine = ++run;
        for (let i = 0; i < passes.length && mine === run; i++) {
          input.value = String(i);
          line.querySelector('output')!.textContent = String(passes[i]);
          at = i; draw();
          await wait(calm.matches ? 900 : 350);
        }
      });
      const controls = settings(['Passes', line]);
      still.replaceWith(sheet);
      panel.querySelector('.chart-title')!.after(controls);
      say.after(play);
      draw();
      new ResizeObserver(draw).observe(panel);
    });
    rows.src = SHEET;
  });
}
