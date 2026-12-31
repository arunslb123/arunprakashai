import { FILL, STAGE, Sheet, clamp, lerp, safe } from './sheet.mjs';

// One picture of a video: the title, the code with its working line, the stage, and what is being said.
// It is drawn twice, wide for a computer and tall for a phone. The stage is the same in both.
export const LAYOUTS = {
  wide: { W: 1120, H: 630, scale: 10 / 7, code: { x: 28, y: 62, w: 476, h: 464 }, stage: { x: 524, y: 62, w: 568, h: 464 }, said: { x: 28, y: 556, w: 1064, size: 21, line: 29 }, title: { x: 28, y: 33, size: 22 }, step: { x: 1092, y: 33, anchor: 'end' } },
  tall: { W: 640, H: 992, scale: 3 / 2, code: { x: 20, y: 86, w: 600, h: 286 }, stage: { x: 20, y: 384, w: 600, h: 490 }, said: { x: 20, y: 902, w: 600, size: 21, line: 28 }, title: { x: 20, y: 30, size: 23 }, step: { x: 20, y: 61, anchor: 'start' } },
};
/** The most letters in a line of code, and lines, that still fit on a phone. */
export const FITS = { letters: 43, lines: 13 };

const COLOUR = { comment: '#5B6891', string: '#0B6B4F', keyword: '#B0125B', number: '#6A3BC9', call: '#1D4FC4', plain: '#14204A' };
const TOKENS = /(#.*$)|('[^']*'|"[^"]*")|\b(for|in|while|if|else|def|class|return|import|from|and|or|not|break|lambda|with|as)\b|\b(\d[\d_]*\.?\d*|None|True|False)\b|([A-Za-z_]\w*)(?=\()|([A-Za-z_]\w*|\s+|.)/g;
const paint = line => [...line.matchAll(TOKENS)].map(([all, comment, string, keyword, number, call]) => [all, comment ? 'comment' : string ? 'string' : keyword ? 'keyword' : number ? 'number' : call ? 'call' : 'plain']);

function codePanel(sheet, { x, y, w, h }, code, lit) {
  const lines = code.split('\n'), longest = Math.max(...lines.map(line => line.length)), gutter = 30;
  const size = Math.min(19, (w - 24 - gutter) / (Math.max(longest, 24) * 0.6), (h - 24) / lines.length / 1.2), step = Math.min(size * 1.75, (h - 24) / lines.length), top = y + (h - step * lines.length) / 2;
  sheet.raw(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" fill="#f7f9ff" stroke="#d3dbf2"/>`);
  lines.forEach((_, i) => { if (lit[i] > 0.01) sheet.raw(`<rect x="${x + 5}" y="${top + i * step + 1}" width="${w - 10}" height="${step - 2}" rx="3" fill="#ffe24a" opacity="${lit[i].toFixed(2)}"/>`); });
  const any = Math.max(0, ...lit);
  lines.forEach((line, i) => {
    const middle = top + (i + 0.5) * step + size * 0.35, seen = lerp(1, lerp(0.55, 1, lit[i] ?? 0), any);
    sheet.raw(`<text x="${x + 26}" y="${middle.toFixed(1)}" font-family="'JetBrains Mono Variable'" font-size="${(size * 0.78).toFixed(2)}" fill="#7f8cb8" text-anchor="end">${i + 1}</text>`);
    sheet.raw(`<text data-code x="${x + 12 + gutter - 6}" y="${middle.toFixed(1)}" font-family="'JetBrains Mono Variable'" font-size="${size.toFixed(2)}" xml:space="preserve" opacity="${seen.toFixed(2)}" style="font-variant-ligatures:none">${paint(line).map(([text, kind]) => `<tspan fill="${COLOUR[kind]}"${kind === 'keyword' ? ' font-weight="500"' : ''}>${safe(text)}</tspan>`).join('')}</text>`);
  });
}

/** How strongly each line of code is marked at a moment. `lines` of a step is a list for the whole step, or one list for each cue. */
function marks(scene, clock) {
  const count = scene.code.split('\n').length, lit = Array(count).fill(0);
  const spans = clock.steps.flatMap((step, i) => {
    const lines = step.lines ?? [], perCue = Array.isArray(lines[0]) ? lines : [lines];
    return perCue.map((list, cue) => ({ from: step.cues[cue], to: step.cues[cue + 1] !== undefined && cue + 1 < perCue.length ? step.cues[cue + 1] : clock.steps[i + 1]?.at ?? Infinity, list }));
  });
  for (const [i, { from, to, list }] of spans.entries()) for (const line of list) {
    const stays = spans[i + 1]?.list.includes(line), came = spans[i - 1]?.list.includes(line);
    if (clock.t >= from - 0.001 && clock.t < to) lit[line - 1] = Math.max(lit[line - 1], came ? 1 : clamp((clock.t - from) / 0.2));
    else if (!stays && clock.t >= to) lit[line - 1] = Math.max(lit[line - 1], 1 - clamp((clock.t - to) / 0.2));
  }
  return lit;
}

/** Breaks a sentence into lines. The code letters are left out of it, so the text font alone decides. */
function wrap(text, width, size) {
  const lines = [''];
  for (const word of text.split(' ')) {
    const longer = lines.at(-1) ? `${lines.at(-1)} ${word}` : word;
    if (longer.length * size * 0.475 > width && lines.at(-1)) lines.push(word); else lines[lines.length - 1] = longer;
  }
  return lines;
}

export function frame(scene, clock, layout, { stageOnly = false } = {}) {
  const { W, H, code, stage, said, title, step } = LAYOUTS[layout], sheet = new Sheet(), now = clock.steps[clock.step];
  sheet.raw(`<rect width="${W}" height="${H}" fill="#fff"/>`);
  sheet.raw(`<text x="${title.x}" y="${title.y + title.size * 0.35}" font-family="'Familjen Grotesk Variable'" font-weight="600" font-size="${title.size}" letter-spacing="-0.2" fill="#14204a">${safe(scene.title)}</text>`);
  sheet.raw(`<text x="${step.x}" y="${step.y + 6}" font-family="'Instrument Sans Variable'" font-size="17" fill="#4d5a86" text-anchor="${step.anchor}">${clock.step + 1} of ${clock.steps.length} · ${safe(now.name)}</text>`);
  codePanel(sheet, code, scene.code, marks(scene, clock));
  sheet.raw(`<rect x="${stage.x}" y="${stage.y}" width="${stage.w}" height="${stage.h}" rx="4" fill="#fff" stroke="#d3dbf2"/>`);
  const scale = Math.min((stage.w - 8) / STAGE.W, (stage.h - 8) / STAGE.H);
  sheet.raw(`<g id="stage" transform="translate(${stage.x + (stage.w - STAGE.W * scale) / 2} ${stage.y + (stage.h - STAGE.H * scale) / 2}) scale(${scale})">`);
  scene.stage(sheet, clock);
  sheet.raw('</g>');
  const sentence = now.said.findLast(part => clock.t >= part.at - 0.05) ?? now.said[0];
  if (clock.t < clock.steps[0].at) sentence.shown = sentence.text;
  wrap(sentence.text, said.w, said.size).forEach((line, i) => sheet.raw(`<text data-said x="${said.x}" y="${said.y + i * said.line + said.size * 0.35}" font-family="'Instrument Sans Variable'" font-size="${said.size}" font-weight="500" fill="#14204a">${safe(line)}</text>`));
  // how far we are, with a gap between two steps
  const all = clock.seconds, y = H - 6;
  clock.steps.forEach((part, i) => {
    const from = i ? part.at : 0, to = clock.steps[i + 1]?.at ?? all, x = (from / all) * W, w = ((to - from) / all) * W - 3;
    sheet.raw(`<rect x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="6" fill="#e3e8f5"/><rect x="${x.toFixed(1)}" y="${y}" width="${(w * clamp((clock.t - from) / (to - from))).toFixed(1)}" height="6" fill="#14204a"/>`);
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${sheet.parts.join('')}</svg>`;
}
export { FILL };
