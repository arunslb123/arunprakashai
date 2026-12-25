// The charts in "Can a 7 MB cache remember 4 million tokens?". Each empty <div data-kv="..."> in the post is drawn
// here from data.json. The page's CSS decides the size of a chart; the script fills it.
import data from './data.json';

type Drawing = { svg: string; tip: (x: number, y: number) => string };
type Look = 'purple' | 'hollow' | 'amber' | 'amberHollow' | 'blue' | 'blueHollow' | 'ink' | 'grey' | 'dashed';
type Series = { name: string; look: Look; values: number[]; say: (i: number) => string };
type Cache = 'recent' | 'sinks' | 'h2o' | 'sharp' | 'novel' | 'cluster';

// One colour means one thing in the whole post: violet is the full cache, amber the Surprise cache, ink the Anchors cache,
// blue the two caches that pick by attention, green a recalled fact and coral a lost one. The names are in src/styles.
const INK = 'var(--ink)', SOFT = 'var(--ink-soft)', RULE = 'var(--rule)', SHEET = 'var(--sheet)', GREEN = 'var(--green)', CORAL = 'var(--coral)';
const LOOKS = {
  purple: { line: 'var(--violet)', hollow: false, shape: 'circle' },
  hollow: { line: 'var(--violet-line)', hollow: true, shape: 'circle' },
  amber: { line: 'var(--amber)', hollow: false, shape: 'circle' },
  amberHollow: { line: 'var(--amber)', hollow: true, shape: 'circle' },
  blue: { line: 'var(--blue)', hollow: false, shape: 'circle' },
  blueHollow: { line: 'var(--blue)', hollow: true, shape: 'circle' },
  ink: { line: INK, hollow: false, shape: 'square' },
  grey: { line: SOFT, hollow: false, shape: 'square' },
  dashed: { line: SOFT, hollow: false, shape: 'none' },
} as const;

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));
const share = (hits: number[], of: number | number[]) => hits.map((hit, i) => (hit / (typeof of === 'number' ? of : of[i])) * 100);
const count = (hits: number[], of: number | number[]) => (i: number) => `${hits[i]} of ${typeof of === 'number' ? of : of[i]}`;
/** 65,536 tokens is written 65k, and 1,048,576 is 1M. */
const tokens = (n: number) => (n >= 1048576 ? `${n / 1048576}M` : n >= 1000 ? `${Math.floor(n / 1000)}k` : String(n));

/* One label that follows the pointer. */
const label = document.createElement('div');
label.className = 'chart-tip';
label.hidden = true;
document.body.append(label);
function listen(box: HTMLElement, tip: (event: PointerEvent) => string) {
  const show = (event: PointerEvent) => {
    const html = tip(event);
    label.hidden = !html;
    if (!html) return;
    label.innerHTML = html;
    const { offsetWidth: width, offsetHeight: height } = label, above = event.clientY - height - 14;
    label.style.left = `${clamp(event.clientX + 14, 8, Math.max(8, document.documentElement.clientWidth - width - 8))}px`;
    label.style.top = `${above < 8 ? event.clientY + 20 : above}px`;
  };
  box.addEventListener('pointermove', show);
  box.addEventListener('pointerdown', show);
  box.addEventListener('pointerleave', () => { label.hidden = true; });
}
addEventListener('scroll', () => { label.hidden = true; }, { passive: true });
addEventListener('keydown', event => { if (event.key === 'Escape') label.hidden = true; });

/** Draws into a box now and whenever its size changes. Returns a function that draws it again. */
function plot(box: HTMLElement, draw: (width: number, height: number) => Drawing) {
  let tip: Drawing['tip'] = () => '', size = '';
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

const mark = (look: Look, x: number, y: number) => {
  const { line, hollow, shape } = LOOKS[look], paint = `fill="${hollow ? '#fff' : line}" stroke="${hollow ? line : SHEET}" stroke-width="${hollow ? 2 : 1.5}"`;
  return shape === 'circle' ? `<circle cx="${x}" cy="${y}" r="4.5" ${paint}/>` : shape === 'square' ? `<rect x="${x - 4.5}" y="${y - 4.5}" width="9" height="9" rx="1" ${paint}/>` : '';
};

type Lines = { steps: string[]; unit: (step: string) => string; across?: string; series: Series[]; max?: number; ticks?: number[]; format?: (value: number) => string; left?: number; guess?: number; note?: string };
/** Lines over steps that are named, not measured, so the steps sit at equal distances. */
function lines({ steps, unit, across, series, max = 100, ticks = [0, 25, 50, 75, 100], format = value => `${value}%`, left = 46, guess, note }: Lines) {
  return (width: number, height: number): Drawing => {
    const right = 16, top = 12, bottom = across ? 46 : 30, inner = width - left - right - 28;
    const x = (i: number) => left + 14 + (i / (steps.length - 1)) * inner;
    const y = (value: number) => top + (1 - value / max) * (height - top - bottom);
    const every = Math.ceil((steps.length * 42) / (width - left - right)), middle = (left + width - right) / 2;
    const parts = ticks.map(tick => `<line x1="${left}" x2="${width - right}" y1="${y(tick)}" y2="${y(tick)}" stroke="${tick === 0 ? SOFT : RULE}"/><text x="${left - 9}" y="${y(tick) + 4.5}" text-anchor="end">${format(tick)}</text>`);
    // Where the labels would touch, only every second or third step is named. The last one always is.
    steps.forEach((step, i) => { if ((steps.length - 1 - i) % every === 0) parts.push(`<text x="${x(i)}" y="${height - bottom + 24}" text-anchor="middle">${step}</text>`); });
    if (across) parts.push(`<text x="${middle}" y="${height - 3}" text-anchor="middle">${across}</text>`);
    if (guess) parts.push(`<line x1="${left}" x2="${width - right}" y1="${y(guess)}" y2="${y(guess)}" stroke="${SOFT}" stroke-width="1.5" stroke-dasharray="5 4"/><text class="strong" x="${left + 6}" y="${y(guess) - 8}">Guessing</text>`);
    if (note) parts.push(`<text class="strong" x="${middle}" y="${y(max * 0.1)}" text-anchor="middle">${note}</text>`);
    for (const { look, values } of series) parts.push(`<polyline fill="none" stroke="${LOOKS[look].line}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"${look === 'dashed' ? ' stroke-dasharray="7 5"' : ''} points="${values.map((value, i) => `${x(i)},${y(value)}`).join(' ')}"/>`);
    for (const { look, values } of series) values.forEach((value, i) => parts.push(mark(look, x(i), y(value))));
    return {
      svg: parts.join(''),
      tip: px => {
        const i = clamp(Math.round(((px - left - 14) / inner) * (steps.length - 1)), 0, steps.length - 1);
        return [`<b>${unit(steps[i])}</b>`, ...series.map(({ name, say }) => `${name}: <b>${say(i)}</b>`)].join('<br>');
      },
    };
  };
}

const { dist, dist_filler: easy, end, sweep, odd, long } = data;
const LAST = end.tokens.length - 1;

/* How far back each cache can see, with buttons to pick the cache. */
type Choice = { cache: Cache | 'full'; name: string; does: string; holds: [string, string | number][]; filler?: boolean };
const half = (picked: string): Choice['holds'] => [['The first tokens', 4], ['The most recent tokens', 124], [picked, 128]];
const CHOICES: Choice[] = [
  { cache: 'sinks', name: 'Anchors', does: 'Keep the first 4 tokens and the last 252.', holds: [['The first tokens', 4], ['The most recent tokens', 252]] },
  { cache: 'recent', name: 'Recent', does: 'Keep the last 256 tokens.', holds: [['The most recent tokens', 256]] },
  { cache: 'h2o', name: 'Most attended', does: 'Keep what the model looks at most.', holds: half('Tokens with the most attention') },
  { cache: 'sharp', name: 'Sharpest look', does: 'Keep what the model once looked at hardest.', holds: half('Tokens with the sharpest look') },
  { cache: 'novel', name: 'Surprise', does: 'Keep the most surprising passages.', holds: half('Tokens from surprising passages') },
  { cache: 'novel', name: 'Surprise, on easy text', does: 'Same cache, but the text is five sentences on repeat.', holds: half('Tokens from surprising passages'), filler: true },
  { cache: 'cluster', name: 'Blended', does: 'Blend every older token into 128 averages.', holds: half('Averages of everything older') },
  { cache: 'full', name: 'Full cache', does: 'Keep everything. At 4M tokens that is 112 GB.', holds: [['Every token read so far', 'all']] },
];
function explorer(figure: HTMLElement) {
  const find = (selector: string) => figure.querySelector<HTMLElement>(selector)!;
  const list = (rows: [string, string | number][]) => rows.map(([name, value]) => `<li><span>${name}</span> <span>${value}</span></li>`).join('');
  const recalled = ({ cache, filler }: Choice) => (filler ? easy.novel : dist[cache]);
  let now = CHOICES[0];
  const box = find('[data-kv]');
  const redraw = plot(box, (width, height) => {
    const hits = recalled(now), left = 46, right = 4, top = 32, bottom = 46, step = (width - left - right) / hits.length, every = Math.ceil(40 / step);
    const y = (hit: number) => top + (1 - hit / dist.n) * (height - top - bottom), edge = left + dist.d.indexOf(256) * step;
    const parts = [0, 50, 100].map(tick => `<line x1="${left}" x2="${width - right}" y1="${y((tick / 100) * dist.n)}" y2="${y((tick / 100) * dist.n)}" stroke="${tick === 0 ? SOFT : RULE}"/><text x="${left - 9}" y="${y((tick / 100) * dist.n) + 4.5}" text-anchor="end">${tick}%</text>`);
    hits.forEach((hit, i) => {
      const x = left + (i + 0.14) * step, wide = step * 0.72;
      parts.push(hit ? `<rect x="${x}" y="${y(hit)}" width="${wide}" height="${y(0) - y(hit)}" fill="${GREEN}"/>` : `<rect x="${x}" y="${y(0) - 4}" width="${wide}" height="4" fill="${CORAL}"/>`);
      if ((hits.length - 1 - i) % every === 0) parts.push(`<text x="${x + wide / 2}" y="${height - bottom + 22}" text-anchor="middle">${tokens(dist.d[i])}</text>`);
    });
    if (now.cache !== 'full') {
      const at = (i: number) => left + (i + 0.5) * step;
      parts.push(`<line x1="${at(0)}" x2="${at(hits.length - 1)}" y1="${y(dist.n)}" y2="${y(dist.n)}" stroke="${LOOKS.hollow.line}" stroke-width="2"/>`, ...hits.map((_, i) => mark('hollow', at(i), y(dist.full[i]))));
    }
    parts.push(`<line x1="${edge}" x2="${edge}" y1="8" y2="${y(0)}" stroke="${SOFT}" stroke-width="1.5" stroke-dasharray="5 4"/><text class="strong" x="${edge + 9}" y="17">7 MB holds 256 tokens</text><text x="${(left + width - right) / 2}" y="${height - 3}" text-anchor="middle">${width < 300 ? 'Tokens from fact to question' : 'Tokens between the fact and the question'}</text>`);
    return {
      svg: parts.join(''),
      tip: px => {
        const i = Math.floor((px - left) / step);
        return hits[i] === undefined ? '' : `<b>${dist.d[i].toLocaleString('en')} tokens back</b><br>${hits[i]} of ${dist.n} facts recalled${now.cache === 'full' ? '' : `<br>Full cache: ${dist.full[i]} of ${dist.n}`}`;
      },
    };
  });
  const show = (choice: Choice) => {
    now = choice;
    const { cache, filler, name } = choice, hits = recalled(choice), reach = dist.d.filter((_, i) => hits[i] >= dist.n * 0.95).pop()!, all = reach === dist.d.at(-1);
    find('.sentence').textContent = choice.does;
    find('.old').textContent = cache === 'full' ? '0 of 24' : `${(filler ? end.old_filler : end.old_wiki)[cache][LAST]} of ${end.n_old}`;
    find('.old-after').textContent = cache === 'full' ? 'old facts recalled after 524k tokens' : 'old facts recalled after 4M tokens';
    find('.reach').textContent = tokens(reach);
    find('.reach-note').textContent = all ? 'tokens back, as far as we tested' : 'tokens back, as far as it sees';
    find('.after').textContent = cache === 'full' ? 'Old facts recalled, 24 hidden in one text' : 'After 4 million tokens';
    find('.got').innerHTML = list(cache === 'full'
      ? long.tokens.map((read, i) => [`After ${tokens(read)} tokens`, `${long.full15[i]} of ${long.n}`])
      : [['Old facts hidden in Wikipedia', `${end.old_wiki[cache][LAST]} of ${end.n_old}`], ['Old facts hidden in repeated filler', `${end.old_filler[cache][LAST]} of ${end.n_old}`], ['A fact from about 60 tokens ago', `${end.fresh[cache][LAST]} of ${end.n_fresh}`], ['General knowledge', `${end.know[cache][LAST]} of ${end.n_know}`]]);
    find('.holds').innerHTML = list(choice.holds);
    box.setAttribute('aria-label', `${name}: facts are recalled reliably up to ${reach.toLocaleString('en')} tokens back.`);
    label.hidden = true;
    redraw();
  };
  const buttons = CHOICES.map(choice => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = choice.name;
    button.setAttribute('aria-pressed', String(choice === now));
    button.addEventListener('click', () => {
      buttons.forEach(other => other.setAttribute('aria-pressed', String(other === button)));
      show(choice);
    });
    return button;
  });
  const choices = document.createElement('div');
  choices.className = 'choices';
  choices.setAttribute('role', 'group');
  choices.setAttribute('aria-label', 'Choose a cache');
  choices.append(...buttons);
  (figure.querySelector('.panel') ?? figure).prepend(choices);
}

const read = (step: string) => `${step} tokens read`, megabytes = (step: string) => `${step} MB`;
const endurance = (hits: typeof end.old_wiki, note?: string) => lines({ steps: end.tokens.map(tokens), unit: read, across: 'Tokens read', note, series: [{ name: 'The other five', look: 'grey', values: share(hits.sinks, end.n_old), say: () => `0 of ${end.n_old} each` }, { name: 'Surprise', look: 'amber', values: share(hits.novel, end.n_old), say: count(hits.novel, end.n_old) }] });
const kept = [...sweep.S, 16384].map(slots => (slots / 16384) * 100), anchors = [...sweep.sinks, sweep.full];
const picker = (name: string, look: Look, hits: number[]): Series => ({ name, look, values: share(hits, sweep.n), say: count(hits, sweep.n) });
const gigabytes = long.mib7b.map(mib => mib / 1024);
const seven: Series = { name: '7B, full cache', look: 'purple', values: share(long.full7b, long.n), say: count(long.full7b, long.n) };

const CHARTS: Record<string, (width: number, height: number) => Drawing> = {
  'old-filler': endurance(end.old_filler),
  'old-wikipedia': endurance(end.old_wiki, 'All six caches: 0 of 24'),
  size: lines({ steps: [...sweep.mib, 448].map(String), unit: megabytes, across: 'Cache size, MB', series: [{ name: 'Share of the text kept', look: 'dashed', values: kept, say: i => `${kept[i].toFixed(kept[i] < 10 ? 1 : 0)}%` }, { name: 'Facts recalled', look: 'ink', values: share(anchors, sweep.n), say: count(anchors, sweep.n) }] }),
  pickers: lines({ steps: sweep.mib.map(String), unit: megabytes, across: 'Cache size, MB', max: 60, ticks: [0, 20, 40, 60], series: [picker('Anchors', 'ink', sweep.sinks), picker('Most attended', 'blue', sweep.h2o), picker('Sharpest look', 'blueHollow', sweep.sharp), picker('Surprise', 'amber', sweep.novel)] }),
  fading: lines({ steps: odd.wiki.tokens.map(tokens), unit: read, across: 'Tokens read', guess: 12.5, series: [{ name: 'Repeated filler', look: 'amberHollow', values: share(odd.filler.hit, odd.filler.n), say: count(odd.filler.hit, odd.filler.n) }, { name: 'Wikipedia', look: 'amber', values: share(odd.wiki.hit, odd.wiki.n), say: count(odd.wiki.hit, odd.wiki.n) }] }),
  room: lines({ steps: odd.many.N.map(String), unit: step => (step === '1' ? '1 sentence' : `${step} sentences`), across: 'Odd sentences hidden in 8k tokens', guess: 12.5, series: [{ name: 'Still known', look: 'amber', values: share(odd.many.hit, odd.many.n), say: count(odd.many.hit, odd.many.n) }] }),
  'long-recall': lines({ steps: long.tokens.map(tokens), unit: read, across: 'Tokens read', series: [{ name: '7B, 256 tokens kept', look: 'ink', values: share(long.sinks7b, long.n), say: count(long.sinks7b, long.n) }, { name: '1.5B, full cache', look: 'hollow', values: share(long.full15, long.n), say: count(long.full15, long.n) }, seven] }),
  'long-cost': lines({ steps: long.tokens.map(tokens), unit: read, across: 'Tokens read', max: 16, ticks: [0, 4, 8, 12, 16], format: value => `${value} GB`, left: 52, series: [{ name: '7B, 256 tokens kept', look: 'ink', values: gigabytes.map(() => 14 / 1024), say: () => '14 MB' }, { ...seven, values: gigabytes, say: i => `${gigabytes[i]} GB` }] }),
};

for (const box of document.querySelectorAll<HTMLElement>('[data-kv]')) {
  if (box.dataset.kv === 'reach') explorer(box.closest('figure')!);
  else plot(box, CHARTS[box.dataset.kv!]);
}
