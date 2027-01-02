// data-demo="imagenet:budget": every training run as a dot, against its time, its price, its electricity or its arithmetic. The reader sets a budget and sees how far each recipe gets with it.
// The post holds the still chart (src/lib/figures/imagenet.ts, curves), and this puts the working one in its place.
import { choices, make, settings, slider } from '../demo';
import DATA from '../../lib/figures/imagenet.json';

type Run = { passes: number; seconds: number; wh: number; flop: number; top1: number; top5: number; dollars?: number };
type Count = 'time' | 'money' | 'flop' | 'power';
type Side = { name: string; tone: 'blue' | 'violet' | 'grey'; runs: Run[] };

const SIDES: Side[] = [
  { name: '2012 recipe, cards of 2012', tone: 'grey', runs: [DATA.then] },
  { name: '2012 recipe, our card', tone: 'blue', runs: DATA.old },
  { name: '2027 recipe, our card', tone: 'violet', runs: DATA.new },
];
const two = (value: number) => String(+value.toPrecision(2));
const length = (s: number) => (s === 60 ? '1 minute' : s === 3600 ? '1 hour' : s < 90 ? `${Math.round(s)} seconds` : s < 5400 ? `${two(s / 60)} minutes` : s < 172800 ? `${two(s / 3600)} hours` : `${two(s / 86400)} days`);
const price = (d: number) => (d < 1 ? `${d < 0.1 ? +(100 * d).toFixed(1) : Math.round(100 * d)}¢` : d < 20 ? `$${d.toFixed(2)}` : `$${Math.round(d)}`);
const COUNTS: Record<Count, { name: string; of: (run: Run) => number; say: (value: number) => string; ticks: number[]; from: number; to: number; axis: string }> = {
  time: { name: 'Time', of: r => r.seconds, say: length, ticks: [60, 600, 3600, 36000, 86400 * 5], from: 50, to: 86400 * 8, axis: 'Time to train' },
  money: { name: 'Money', of: r => r.dollars ?? (r.seconds / 3600) * DATA.price, say: price, ticks: [0.01, 0.1, 1, 10, 100], from: 0.014, to: 500, axis: 'What the rented cards cost' },
  power: { name: 'Electricity', of: r => r.wh, say: wh => (wh < 1000 ? `${two(wh)} Wh` : `${two(wh / 1000)} kWh`), ticks: [10, 100, 1000, 10000], from: 4, to: 120000, axis: 'Electricity of the cards' },
  flop: { name: 'Arithmetic', of: r => r.flop, say: f => `${two(f / 1e15)} million billion`, ticks: [1e16, 1e17, 1e18], from: 3e15, to: 1e18, axis: 'Operations for the whole training' },
};
const LOW = 25, HIGH = 80, STEPS = 120;

export function budget(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure, still = panel.querySelector('.drawing')!, sheet = make('div', 'drawing chart');
  const rows = [...panel.querySelectorAll('.bars li')], title = panel.querySelector('.said')!;
  let count: Count = 'time', at = STEPS / 2;

  const value = (c: Count, step: number) => { const { from, to } = COUNTS[c]; return from * (to / from) ** (step / STEPS); };

  function draw() {
    const W = Math.max(260, Math.min(672, sheet.clientWidth || 672)), small = W < 480, left = 34, right = W - 10, top = 12, low = top + (small ? 220 : 260);
    const { of, from, to, ticks, say, axis } = COUNTS[count], x = (v: number) => left + (Math.log(v / from) / Math.log(to / from)) * (right - left), y = (share: number) => low - ((share - LOW) / (HIGH - LOW)) * (low - top);
    const limit = value(count, at), edge = x(limit);
    const text = (px: number, py: number, words: string, anchor = 'middle', soft = true) => `<text x="${px.toFixed(1)}" y="${py.toFixed(1)}" font-size="13" text-anchor="${anchor}"${soft ? ' class="t-soft"' : ''}>${words}</text>`;
    let svg = `<rect x="${left}" y="${top}" width="${right - left}" height="${low - top}" style="fill:#fff"/><rect x="${left}" y="${top}" width="${Math.max(0, edge - left).toFixed(1)}" height="${low - top}" class="within"/>`;
    for (const share of [30, 40, 50, 60, 70, 80]) svg += `<path d="M${left} ${y(share)}H${right}" class="l-rule"/>${text(left - 8, y(share) + 4.5, share === 80 ? '80%' : String(share), 'end')}`;
    ticks.forEach((t, i) => { const px = x(t); svg += `<path d="M${px} ${low}v5" class="l-soft"/>${small && i % 2 && ticks.length > 4 ? '' : text(Math.min(Math.max(px, left + 12), right - 22), low + 20, count === 'flop' ? String(t / 1e15).replace('1000', '1,000') : say(t))}`; });
    svg += text(right, low + 42, count === 'flop' ? 'Million billion operations' : axis, 'end', false);
    svg += `<path d="M${edge.toFixed(1)} ${top}V${low}" class="l-ink" style="stroke-width:1.5"/>`;
    for (const { tone, runs } of SIDES) {
      if (runs.length > 1) svg += `<path d="M${runs.map(r => `${x(of(r)).toFixed(1)} ${y(r.top1).toFixed(1)}`).join('L')}" class="l-${tone}" style="stroke-width:2.25"/>`;
      for (const r of runs) svg += `<circle cx="${x(of(r)).toFixed(1)}" cy="${y(r.top1).toFixed(1)}" r="5.5" class="f-${tone}${of(r) > limit ? ' beyond' : ''}"/>`;
    }
    sheet.innerHTML = `<svg viewBox="0 0 ${W} ${low + 48}" width="${W}" height="${low + 48}" role="img" aria-label="Right at the first guess, against ${axis.toLowerCase()}. What fits the budget is in the list below.">${svg}</svg>`;
    title.textContent = `What you get for ${say(limit)}`;
    SIDES.forEach(({ runs }, i) => {
      const best = runs.filter(r => of(r) <= limit).sort((a, b) => b.top1 - a.top1)[0], row = rows[i];
      row.querySelector('.value')!.textContent = best ? `${best.top1.toFixed(1)}%` : 'nothing yet';
      row.querySelector<HTMLElement>('.track i')!.style.width = `${best?.top1 ?? 0}%`;
      row.querySelector('.run')!.textContent = best ? `${best.passes} ${best.passes === 1 ? 'pass' : 'passes'}, ${say(of(best))}` : `the first run needs ${say(Math.min(...runs.map(of)))}`;
    });
  }

  still.replaceWith(sheet);
  const room = make('div');
  const fill = () => {
    room.replaceChildren(settings(
      ['Count', choices('What to count', (Object.keys(COUNTS) as Count[]).map(c => [c, COUNTS[c].name] as const), count, c => { count = c; fill(); room.querySelector<HTMLElement>('[aria-pressed="true"]')?.focus(); })],
      ['Your budget', slider('Your budget', Array.from({ length: STEPS + 1 }, (_, i) => i), at, step => COUNTS[count].say(value(count, step)), step => { at = step; draw(); })],
    ));
    draw();
  };
  panel.querySelector('.chart-title')!.after(room);
  fill();
  new ResizeObserver(draw).observe(sheet);
}
