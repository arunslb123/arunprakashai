import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import * as fontkit from 'fontkit';

// The caption is drawn as outlines, so a cover looks the same as a file, in a feed or as a share image.
const file = createRequire(import.meta.url).resolve('@fontsource-variable/familjen-grotesk/files/familjen-grotesk-latin-wght-normal.woff2');
const font = (fontkit.create(readFileSync(file)) as fontkit.Font).getVariation({ wght: 600 });

export function outline(caption: string, size = 46) {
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
