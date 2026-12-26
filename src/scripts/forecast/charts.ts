// The charts in "Forecasting what training breaks". Each empty <div data-chart="..."> in the post is drawn here
// from data.json. The page's CSS decides the size of a chart; the script fills it.
import data from './data.json';

type Tip = (x: number, y: number) => string;
type Drawing = { svg: string; tip: Tip };
type Series = { name: string; look: 'gradient' | 'plain' | 'forecaster' | 'learned' | 'lost'; values: number[]; low?: number[]; high?: number[] };

const LOST = '#e2553d', GAINED = '#3f63ea', GRADIENT = '#6a4fd8', INK = '#14204a', SOFT = '#4d5a86', RULE = '#d3dbf2', SHEET = '#f7f9ff';
const LOOKS = {
  gradient: { line: GRADIENT, fill: GRADIENT, shape: 'circle' },
  plain: { line: '#8369e0', fill: '#ffffff', shape: 'circle' },
  forecaster: { line: '#c98a00', fill: '#c98a00', shape: 'square' },
  learned: { line: INK, fill: INK, shape: 'circle' },
  lost: { line: LOST, fill: LOST, shape: 'square' },
} as const;

const safe = (text: string) => text.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
const score = (value: number) => value.toFixed(2).replace('-', '\u2212');
const percent = (value: number) => `${+(value * 100).toFixed(value < 0.2 ? 1 : 0)}%`;
const mix = (color: string, share: number, ground = '#ffffff') => `color-mix(in oklab, ${color} ${Math.round(share * 100)}%, ${ground})`;
const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));
/** The data holds changes in log-probability times 100. A reader gets "3.2× less likely". */
function times(change: number) {
  const factor = Math.exp(Math.abs(change) / 100);
  if (factor < 1.05) return 'barely changed';
  // Two figures are enough for a big factor: 36,316 reads as 36,000.
  const round = factor < 10 ? factor.toFixed(1) : (factor < 100 ? Math.round(factor) : Number(factor.toPrecision(2))).toLocaleString('en');
  return `${round}× ${change < 0 ? 'less' : 'more'} likely`;
}

/* One label that follows the pointer. */
const label = document.createElement('div');
label.className = 'chart-tip';
label.hidden = true;
document.body.append(label);
function say(html: string, event: PointerEvent) {
  label.hidden = !html;
  if (!html) return;
  label.innerHTML = html;
  const { offsetWidth: width, offsetHeight: height } = label, above = event.clientY - height - 14;
  label.style.left = `${clamp(event.clientX + 14, 8, Math.max(8, document.documentElement.clientWidth - width - 8))}px`;
  label.style.top = `${above < 8 ? event.clientY + 20 : above}px`;
}
function listen(box: HTMLElement, tip: (event: PointerEvent) => string) {
  const show = (event: PointerEvent) => say(tip(event), event);
  box.addEventListener('pointermove', show);
  box.addEventListener('pointerdown', show);
  box.addEventListener('pointerleave', () => { label.hidden = true; });
}
addEventListener('scroll', () => { label.hidden = true; }, { passive: true });
addEventListener('keydown', event => { if (event.key === 'Escape') label.hidden = true; });

/** Draws into a box now and whenever its size changes. Returns a function that draws it again. */
function plot(box: HTMLElement, draw: (width: number, height: number) => Drawing) {
  let tip: Tip = () => '', size = '';
  const redraw = () => {
    const { clientWidth: width, clientHeight: height } = box;
    if (!width || !height) return;
    size = `${width} ${height}`;
    const drawing = draw(width, height);
    tip = drawing.tip;
    box.innerHTML = `<svg viewBox="0 0 ${size}" width="${width}" height="${height}" aria-hidden="true">${drawing.svg}</svg>`;
  };
  new ResizeObserver(() => { if (size !== `${box.clientWidth} ${box.clientHeight}`) redraw(); }).observe(box);
  listen(box, event => { const { left, top } = box.getBoundingClientRect(); return tip(event.clientX - left, event.clientY - top); });
  redraw();
  return redraw;
}

const mark = (look: Series['look'], x: number, y: number) => {
  const { fill, line, shape } = LOOKS[look], paint = `fill="${fill}" stroke="${fill === '#ffffff' ? line : SHEET}" stroke-width="${fill === '#ffffff' ? 2 : 1.5}"`;
  return shape === 'circle' ? `<circle cx="${x}" cy="${y}" r="4.5" ${paint}/>` : `<rect x="${x - 4.5}" y="${y - 4.5}" width="9" height="9" rx="1" ${paint}/>`;
};

/** Lines over steps that are named, not measured, so the steps sit at equal distances. */
function lines(steps: string[], unit: (step: string) => string, series: Series[], axis: { min: number; max: number; ticks: number[] }, format: (value: number) => string) {
  return (width: number, height: number): Drawing => {
    const left = 44, right = 16, top = 12, bottom = 30;
    const x = (i: number) => left + 14 + (i / (steps.length - 1)) * (width - left - right - 28);
    const y = (value: number) => top + ((axis.max - value) / (axis.max - axis.min)) * (height - top - bottom);
    const parts = axis.ticks.map(tick => `<line x1="${left}" x2="${width - right}" y1="${y(tick)}" y2="${y(tick)}" stroke="${tick === 0 ? SOFT : RULE}"/><text x="${left - 9}" y="${y(tick) + 4.5}" text-anchor="end">${format(tick)}</text>`);
    steps.forEach((step, i) => parts.push(`<text x="${x(i)}" y="${height - 6}" text-anchor="middle">${step}</text>`));
    for (const { look, values, low, high } of series) {
      parts.push(`<polyline fill="none" stroke="${LOOKS[look].line}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${values.map((value, i) => `${x(i)},${y(value)}`).join(' ')}"/>`);
      values.forEach((value, i) => {
        if (low && high) parts.push(`<line x1="${x(i)}" x2="${x(i)}" y1="${y(low[i])}" y2="${y(high[i])}" stroke="${LOOKS[look].line}" stroke-width="2"/>`);
        parts.push(mark(look, x(i), y(value)));
      });
    }
    return {
      svg: parts.join(''),
      tip: px => {
        const i = clamp(Math.round(((px - left - 14) / (width - left - right - 28)) * (steps.length - 1)), 0, steps.length - 1);
        return [`<b>${unit(steps[i])}</b>`, ...series.map(({ name, values, low, high }) => `${name}: <b>${format(values[i])}</b>${low && high ? ` (${format(low[i])} to ${format(high[i])})` : ''}`)].join('<br>');
      },
    };
  };
}

/* Every fact after one sentence, with buttons to pick the sentence. */
type Fact = [question: string, answer: string, change: number, place: number];
function explorer(figure: HTMLElement) {
  const find = (selector: string) => figure.querySelector<HTMLElement>(selector)!;
  const examples = data.examples.map(example => ({ ...example, top: example.top as Fact[] }));
  let now = examples[0];
  const redraw = plot(find('[data-chart]'), (width, height) => {
    const { d: changes, fr: forecast, top } = now, left = width < 600 ? 0 : 86, strip = 26, floor = height - strip - 34;
    const high = Math.max(20, ...changes), low = Math.min(-60, ...changes), step = (width - left) / changes.length;
    const y = (change: number) => 8 + ((high - change) / (high - low)) * (floor - 8);
    const known = new Map(top.map(fact => [fact[3], fact]));
    // Lines at round numbers of times less likely, because a log scale means little to most readers.
    const levels = [1, 10, 100, 1000, 10000].map(factor => ({ factor, change: -Math.log(factor) * 100 })).filter(({ change }) => change >= low);
    const grid = levels.map(({ factor, change }) => `<line x1="${left}" x2="${width}" y1="${y(change)}" y2="${y(change)}" stroke="${factor === 1 ? SOFT : RULE}"/>${left ? `<text x="${left - 8}" y="${y(change) + 4.5}" text-anchor="end">${factor === 1 ? 'no change' : `${factor.toLocaleString('en')}× less`}</text>` : factor > 1 ? `<text x="${width}" y="${y(change) - 5}" text-anchor="end">${factor.toLocaleString('en')}× less likely</text>` : ''}`);
    const bars = changes.map((change, i) => {
      const x = left + i * step, share = 1 - (forecast[i] - 1) / (changes.length - 1);
      return `<rect x="${x + step * 0.12}" width="${Math.max(1, step * 0.76)}" y="${change < 0 ? y(0) : y(change)}" height="${Math.max(1, Math.abs(y(change) - y(0)))}" fill="${change < 0 ? LOST : GAINED}"/><rect x="${x}" width="${step + 0.4}" y="${height - strip}" height="${strip}" fill="${mix(GRADIENT, share, '#f4f2fb')}"/>`;
    });
    return {
      svg: `${grid.join('')}${bars.join('')}<text x="${left}" y="${height - strip - 9}" class="strong">Forecast made before training</text>`,
      tip: px => {
        const i = Math.floor((px - left) / step), fact = known.get(i);
        if (changes[i] === undefined) return '';
        return `${fact ? `${safe(fact[0])} <b>${safe(fact[1])}</b><br>` : ''}Right answer <b>${times(changes[i])}</b><br>Forecast rank ${forecast[i]} of ${changes.length}, where 1 is most harm`;
      },
    };
  });
  const list = (facts: Fact[]) => facts.map(([question, answer, change]) => `<li><span>${safe(question)} <b>${safe(answer)}</b></span> <span>${times(change)}</span></li>`).join('');
  const buttons = examples.map(example => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = example.short;
    button.addEventListener('click', () => {
      now = example;
      buttons.forEach(other => other.setAttribute('aria-pressed', String(other === button)));
      find('.sentence').textContent = example.text;
      find('.facts-lost').textContent = String(example.lost);
      find('.example-score').textContent = score(example.rho);
      find('.hurt').innerHTML = list(example.top.filter(fact => fact[2] < 0));
      find('.helped').innerHTML = list(example.top.filter(fact => fact[2] > 0));
      label.hidden = true;
      redraw();
    });
    button.setAttribute('aria-pressed', String(example === now));
    return button;
  });
  const choices = document.createElement('div');
  choices.className = 'choices';
  choices.setAttribute('role', 'group');
  choices.setAttribute('aria-label', 'Choose a sentence to teach');
  choices.append(...buttons);
  (figure.querySelector('.panel') ?? figure).prepend(choices);
}

const { strengths, stacked } = data;
const from = (name: string, look: Series['look'], key: 'optimiser_aware' | 'gradient'): Series =>
  ({ name, look, values: strengths.map(row => row.scores[key][0]), low: strengths.map(row => row.scores[key][1]), high: strengths.map(row => row.scores[key][2]) });
const whole = { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] }, half = { min: 0, max: 1, ticks: [0, 0.5, 1] };
const strength = strengths.map(row => `${row.strength}×`), depth = stacked.depths.map(String), sentences = (step: string) => (step === '1' ? '1 sentence' : `${step} sentences in a row`);

const CHARTS: Record<string, (width: number, height: number) => Drawing> = {
  'strength-score': lines(strength, step => `${step} strength`, [from('Plain gradient', 'plain', 'gradient'), from('Gradient that copies Adam', 'gradient', 'optimiser_aware')], whole, score),
  'strength-cost': lines(strength, step => `${step} strength`, [{ name: 'Taught answer is the first guess', look: 'learned', values: strengths.map(row => row.learned) }, { name: 'Known facts lost', look: 'lost', values: strengths.map(row => row.lost) }], half, percent),
  'stacked-score': lines(depth, sentences, [{ name: 'Gradient', look: 'gradient', values: stacked.gradient }, { name: 'Trained forecaster', look: 'forecaster', values: stacked.forecaster }], { min: -0.25, max: 1, ticks: [-0.25, 0, 0.25, 0.5, 0.75, 1] }, score),
  'stacked-cost': lines(depth, sentences, [{ name: 'Known facts lost', look: 'lost', values: stacked.lost }], half, percent),
};

for (const box of document.querySelectorAll<HTMLElement>('[data-chart]')) {
  const name = box.dataset.chart!;
  if (name === 'one-sentence') explorer(box.closest('figure')!);
  else plot(box, CHARTS[name]);
}
