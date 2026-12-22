import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import * as fontkit from 'fontkit';
import { INK, MOTIFS, WHITE, type MotifName } from './motifs';
import { TOPICS, type Topic } from './topics';

const W = 1200, H = 630, SIZE = 46, PAD = 26, EDGE = 60;

// The caption is drawn as outlines, so a cover looks the same as a file, in a feed or as a share image.
const file = createRequire(import.meta.url).resolve('@fontsource-variable/familjen-grotesk/files/familjen-grotesk-latin-wght-normal.woff2');
const font = (fontkit.create(readFileSync(file)) as fontkit.Font).getVariation({ wght: 600 });

export function outline(caption: string, size = SIZE) {
  const missing = [...caption].find(letter => !font.hasGlyphForCodePoint(letter.codePointAt(0)!));
  if (missing) throw new Error(`The cover font has no "${missing}", used in "${caption}". Please reword it.`);
  const run = font.layout(caption), scale = size / font.unitsPerEm;
  let x = 0, d = '';
  run.glyphs.forEach((glyph, i) => {
    const step = run.positions[i];
    d += glyph.path.scale(scale, -scale).translate((x + step.xOffset) * scale, 0).toSVG();
    x += step.xAdvance;
  });
  return { d: d.replace(/-?\d+\.\d+/g, v => String(Math.round(+v * 10) / 10)), width: x * scale };
}

/** Same folder, same numbers: a post keeps its cover for good. */
function seeded(slug: string) {
  let h = 2166136261;
  for (const c of slug) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return () => {
    h = (h + 0x6d2b79f5) | 0;
    let t = Math.imul(h ^ (h >>> 15), 1 | h);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export type CoverSpec = { slug: string; topic: Topic; idea: string; motif?: MotifName; ground?: 'deep' | 'light'; count?: number };

export function cover({ slug, topic, idea, motif, ground, count }: CoverSpec): string {
  const colours = TOPICS[topic], rand = seeded(slug.split('--')[0]);
  const deep = (ground ?? (rand() < 0.5 ? 'deep' : 'light')) === 'deep';
  const line = deep ? WHITE : INK;
  const { art, lead, edge } = MOTIFS[motif ?? colours.motif]({ line, tint: colours.tint, strong: colours.deep, rand, count });

  const label = outline(idea), width = label.width + PAD * 2;
  if (width > W - EDGE * 2) throw new Error(`Cover caption is too long (${slug}): "${idea}". Shorten it to about 45 characters.`);
  const [x] = lead[lead.length - 1];
  const left = Math.min(Math.max(x - width / 2, EDGE), W - EDGE - width);
  const points = [...lead, [x, 512]].map(p => p.join(' ')).join('L');

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}"><rect width="${W}" height="${H}" fill="${deep ? colours.deep : colours.light}"/>${art}` +
    `<path d="M${points}" fill="none" stroke="${line}" stroke-width="5" stroke-linejoin="round"/>${edge ? `<path d="M${lead[0].join(' ')}V${edge}" stroke="${INK}" stroke-width="5"/>` : ''}<circle cx="${lead[0][0]}" cy="${lead[0][1]}" r="10" fill="${INK}"/>` +
    `<rect x="${left.toFixed(1)}" y="510" width="${width.toFixed(1)}" height="74" fill="${deep ? WHITE : INK}"/><path transform="translate(${(left + PAD).toFixed(1)} 562)" d="${label.d}" fill="${deep ? INK : WHITE}"/></svg>`;
}
