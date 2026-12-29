// Makes the videos of a post. See README.md.
//   node videos/kit/render.mjs <post>/<name> --stills     one picture for every cue, wide and tall, to look at
//   node videos/kit/render.mjs <post>/<name>              the two films, the poster and the list of steps
import { execFileSync, spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync, existsSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { FITS, LAYOUTS, frame } from './frame.mjs';
import { STAGE } from './sheet.mjs';
import { Clock } from './time.mjs';

const require = createRequire(import.meta.url), here = dirname(fileURLToPath(import.meta.url)), root = resolve(here, '../..');
const { chromium } = require('playwright'), sharp = createRequire(resolve(root, 'package.json'))('sharp');
const [name, ...flags] = process.argv.slice(2), stills = flags.includes('--stills'), only = flags.find(flag => /^--(wide|tall)$/.test(flag))?.slice(2);
const [post, file] = name.split('/'), work = process.env.WORK ?? resolve(root, 'videos/.work'), FPS = 25;
mkdirSync(`${work}/${post}`, { recursive: true });

const scene = (await import(pathToFileURL(resolve(root, `videos/${post}/${file}.mjs`)))).default;

/** Speaks every step, and works out when each cue and each sentence starts. In `say`, "|" is a cue and {shown~spoken} is read out differently. */
function plan() {
  const steps = scene.steps.map(step => {
    let spoken = '', shown = '';
    const cues = [0], sentences = [{ mark: 0, from: 0 }];
    for (const part of step.say.split(/(\s*\|\s*|\{[^}]*\}|(?<=[.?!:])\s+(?=[^a-z]))/)) {
      if (!part) continue;
      if (/^\s*\|\s*$/.test(part)) { const ends = /[.?!]$/.test(spoken); spoken += ' '; shown += ' '; cues.push(spoken.length); if (ends) sentences.push({ mark: spoken.length, from: shown.length }); }
      else if (part[0] === '{') { const [a, b] = part.slice(1, -1).split('~'); shown += a; spoken += b ?? a; }
      else if (/^\s+$/.test(part)) { spoken += ' '; shown += ' '; if (/[.?!]\s$/.test(spoken)) sentences.push({ mark: spoken.length, from: shown.length }); }
      else { spoken += part; shown += part; }
    }
    return { ...step, spoken, shown, cues, sentences };
  });
  const asked = steps.map(({ spoken, cues, sentences }) => ({ text: spoken, marks: [...cues, ...sentences.map(({ mark }) => mark)] }));
  const heard = JSON.parse(execFileSync(process.env.PYTHON ?? 'python3', [`${here}/tts.py`, `${work}/voice`], { input: JSON.stringify(asked), maxBuffer: 1e8, stdio: ['pipe', 'pipe', 'inherit'] }));
  let at = 0.5;
  const timed = steps.map((step, i) => {
    const { file, seconds, times } = heard[i], start = at, long = Math.max(seconds, step.least ?? 0);
    at += long + (step.rest ?? 0.45);
    const said = step.sentences.map((sentence, k) => ({ at: start + times[step.cues.length + k], text: step.shown.slice(sentence.from, step.sentences[k + 1]?.from).trim() })).filter(part => part.text);
    return { name: step.name, lines: step.lines, at: start, cues: step.cues.map((_, k) => start + times[k]), said, file, seconds, text: step.shown };
  });
  return { steps: timed, seconds: at + 1.2 };
}

const { steps, seconds } = plan();
writeFileSync(`${work}/${post}/${file}.voice.json`, JSON.stringify(steps.map(({ file, text }) => ({ file, text })))); // to check that it says what we wrote
const clockAt = t => Object.assign(new Clock(steps, t), { seconds });
const problems = new Set(), lines = scene.code.split('\n');
if (lines.length > FITS.lines) problems.add(`the code has ${lines.length} lines, and ${FITS.lines} fit`);
for (const line of lines) if (line.length > FITS.letters) problems.add(`this line of code has ${line.length} letters, and ${FITS.letters} fit: ${line}`);

const font = (family, path) => `@font-face{font-family:'${family}';font-weight:400 700;src:url(data:font/woff2;base64,${readFileSync(resolve(root, `node_modules/@fontsource-variable/${path}-latin-wght-normal.woff2`)).toString('base64')})}`;
const html = `<style>${font('Instrument Sans Variable', 'instrument-sans/files/instrument-sans')}${font('Familjen Grotesk Variable', 'familjen-grotesk/files/familjen-grotesk')}${font('JetBrains Mono Variable', 'jetbrains-mono/files/jetbrains-mono')}body{margin:0;background:#fff}svg{display:block}</style><div id="root"></div>`;

const browser = await chromium.launch();
async function open(layout, sharpness) {
  const { W, H, scale } = LAYOUTS[layout], page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: sharpness ?? scale });
  await page.setContent(html);
  await page.evaluate(() => Promise.all(['Instrument Sans Variable', 'Familjen Grotesk Variable', 'JetBrains Mono Variable'].map(face => Promise.all([400, 500, 600].map(weight => document.fonts.load(`${weight} 20px "${face}"`, 'Aa0'))))));
  return page;
}
const put = (page, svg) => page.evaluate(text => { document.getElementById('root').innerHTML = text; }, svg);

/** The moments to look at: shortly before each cue gives way to the next, when what it brings has settled. */
const moments = steps.flatMap((step, i) => step.cues.map((cue, k) => ({ t: Math.max(cue + 0.1, (step.cues[k + 1] ?? steps[i + 1]?.at ?? seconds) - 0.08), label: `step ${i} cue ${k}` })));

/** Finds labels that run over each other, off the stage, or are too small. */
async function check(page, layout, { t, label }) {
  const found = await page.evaluate(({ size }) => {
    const stage = document.getElementById('stage'), ground = stage.previousElementSibling.getBoundingClientRect(), out = [];
    const seen = node => { let o = 1; for (let el = node; el && el !== stage; el = el.parentElement) o *= Number(el.getAttribute('opacity') ?? 1); return o; };
    const texts = [...stage.querySelectorAll('text')].filter(node => node.textContent.trim() && seen(node) > 0.4).map(node => { const b = node.getBoundingClientRect(), trim = b.height * 0.2; return { text: node.textContent, size: Number(node.dataset.size), x: b.left, y: b.top + trim, r: b.right, b: b.bottom - trim }; });
    for (const [i, a] of texts.entries()) {
      if (a.size < size) out.push(`"${a.text}" has size ${a.size}, and ${size} is the least`);
      if (a.x < ground.left + 2 || a.r > ground.right - 2 || a.y < ground.top || a.b > ground.bottom) out.push(`"${a.text}" leaves the stage`);
      for (const b of texts.slice(i + 1)) if (a.x < b.r - 1 && b.x < a.r - 1 && a.y < b.b - 1 && b.y < a.b - 1) out.push(`"${a.text}" runs over "${b.text}"`);
    }
    for (const rect of stage.querySelectorAll('rect')) { const b = rect.getBoundingClientRect(); if (seen(rect) > 0.4 && (b.left < ground.left - 1 || b.right > ground.right + 1 || b.top < ground.top - 1 || b.bottom > ground.bottom + 1)) out.push(`a box at ${rect.getAttribute('x')}, ${rect.getAttribute('y')} leaves the stage`); }
    const said = [...document.querySelectorAll('[data-said]')], wide = document.querySelector('svg').getBoundingClientRect().width;
    if (said.some(node => node.getBoundingClientRect().right > wide - 12)) out.push(`a line of what is said is too wide: "${said.map(node => node.textContent).join(' / ')}"`);
    return { out, lines: said.length };
  }, { size: 16 });
  for (const text of found.out) problems.add(`${layout}, ${label}: ${text}`);
  if (found.lines > (layout === 'wide' ? 2 : 3)) problems.add(`${layout}, ${label}: the sentence takes ${found.lines} lines. Make it shorter, or two sentences`);
}

const layouts = only ? [only] : ['wide', 'tall'];
if (stills) {
  for (const layout of layouts) {
    const page = await open(layout, 1), { W, H } = LAYOUTS[layout], cols = layout === 'wide' ? 2 : 4, shots = [];
    for (const moment of moments) { await put(page, frame(scene, clockAt(moment.t), layout)); await check(page, layout, moment); shots.push(await page.screenshot({ type: 'png' })); }
    const per = layout === 'wide' ? 8 : 8, sheets = Math.ceil(shots.length / per);
    for (let k = 0; k < sheets; k++) {
      const some = shots.slice(k * per, (k + 1) * per), rows = Math.ceil(some.length / cols);
      const path = `${work}/${post}/${file}-${layout}-${k + 1}.png`;
      await sharp({ create: { width: cols * (W + 12), height: rows * (H + 12), channels: 3, background: '#8a94b5' } }).composite(some.map((input, i) => ({ input, left: (i % cols) * (W + 12) + 6, top: Math.floor(i / cols) * (H + 12) + 6 }))).png().toFile(path);
      console.log(`${path}  ${moments.slice(k * per, (k + 1) * per).map(({ label }) => label).join(', ')}`);
    }
  }
  steps.forEach((step, i) => console.log(`step ${i} at ${step.at.toFixed(1)} s, ${step.seconds.toFixed(1)} s, cues after ${step.cues.map(cue => (cue - step.at).toFixed(1)).join(', ')}: ${step.name}`));
} else {
  // the voice, with every step at its place
  const sound = `${work}/${post}/${file}.wav`, inputs = steps.flatMap(step => ['-i', step.file]);
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...inputs, '-filter_complex', `${steps.map((step, i) => `[${i}]adelay=${Math.round(step.at * 1000)}:all=1[a${i}]`).join(';')};${steps.map((_, i) => `[a${i}]`).join('')}amix=inputs=${steps.length}:normalize=0,apad=whole_dur=${seconds},loudnorm=I=-17:TP=-1.5:LRA=9,aresample=44100[out]`, '-map', '[out]', '-t', String(seconds), '-ac', '1', sound]);
  const target = resolve(root, `public/videos/${post}`);
  mkdirSync(target, { recursive: true });
  for (const layout of layouts) {
    const page = await open(layout), path = `${target}/${file}${layout === 'tall' ? '-tall' : ''}`;
    for (const moment of moments) { await put(page, frame(scene, clockAt(moment.t), layout)); await check(page, layout, moment); }
    const film = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-', '-i', sound, '-c:v', 'libx264', '-preset', 'slow', '-tune', 'animation', '-crf', '28', '-pix_fmt', 'yuv420p', '-g', '250', '-force_key_frames', steps.map(step => step.at.toFixed(2)).join(','), '-c:a', 'aac', '-b:a', '56k', '-movflags', '+faststart', '-shortest', `${path}.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
    let last, shot;
    for (let i = 0; i < Math.round(seconds * FPS); i++) {
      const svg = frame(scene, clockAt(i / FPS), layout), same = svg.replace(/<rect x="[\d.]+" y="\d+" width="[\d.]+" height="6" fill="#14204a"\/>/g, '');
      // the line at the bottom moves all the time, but by less than a pixel, so it may wait up to five frames for something else to move
      if (same !== last || i % 5 === 0) { await put(page, svg); shot = await page.screenshot({ type: 'jpeg', quality: 96 }); last = same; }
      if (!film.stdin.write(shot)) await new Promise(done => film.stdin.once('drain', done));
    }
    film.stdin.end();
    await new Promise((done, fail) => film.on('close', code => (code ? fail(new Error(`ffmpeg ended with ${code}`)) : done())));
    // the poster is the picture that the scene chose, or the end of its last step
    const [step, cue] = scene.poster ?? [steps.length - 1, steps.at(-1).cues.length - 1], moment = moments.find(({ label }) => label === `step ${step} cue ${cue}`);
    await put(page, frame(scene, clockAt(moment.t), layout));
    await sharp(await page.screenshot({ type: 'png' })).jpeg({ quality: 82, mozjpeg: true }).toFile(`${path}.jpg`);
    console.log(`${path}.mp4  ${(statSync(`${path}.mp4`).size / 1e6).toFixed(2)} MB, ${seconds.toFixed(1)} s`);
  }
  writeFileSync(`${root}/videos/${post}/${file}.json`, `${JSON.stringify({ title: scene.title, alt: scene.alt, seconds: Math.round(seconds), steps: steps.map(({ at, name, text }) => ({ at: Math.round(at * 10) / 10, name, text })) }, null, 1)}\n`);
}
await browser.close();
console.log(`${seconds.toFixed(1)} seconds in all`);
if (problems.size) { console.log(`\nTo repair:\n- ${[...problems].join('\n- ')}`); process.exitCode = 1; }
