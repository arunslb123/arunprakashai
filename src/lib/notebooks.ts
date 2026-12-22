import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { glob } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import type { Loader } from 'astro/loaders';
import { parse } from 'yaml';

type Output = { output_type: string; text?: string | string[]; traceback?: string[]; data?: Record<string, string | string[]> };
type Cell = { cell_type: string; source: string | string[]; outputs?: Output[]; attachments?: Record<string, Record<string, string>> };

const join = (value: string | string[] | undefined) => (Array.isArray(value) ? value.join('') : (value ?? ''));
const plain = (value: string) => value.replace(/\x1b\[[0-9;]*m/g, '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
/** A fence longer than any run of backticks inside it. */
const fence = (source: string) => '`'.repeat(Math.max(3, ...[...source.matchAll(/`+/g)].map(m => m[0].length + 1)));

/** Saves a picture from a notebook as a small WebP file, so it is not embedded in the page. */
async function save(picture: Buffer) {
  const name = `${createHash('sha256').update(picture).digest('hex').slice(0, 16)}.webp`, file = path.join('public/notebook-images', name);
  if (!existsSync(file)) {
    mkdirSync(path.dirname(file), { recursive: true });
    await sharp(picture).rotate().resize({ width: 1472, withoutEnlargement: true }).webp({ quality: 82 }).toFile(file);
  }
  const { width, height } = await sharp(file).metadata();
  return { src: `/notebook-images/${name}`, width, height };
}

const fromBase64 = (value: string) => Buffer.from(value, 'base64');

/** Notebooks write formulas as $x$ and this site as $$x$$. Prices such as $5 and anything in code stay as they are. */
const formulas = (markdown: string) =>
  markdown.split(/(```[\s\S]*?```|`[^`\n]*`)/).map((part, i) => (i % 2 ? part : part
    .replace(/^[ \t]*\$\$(.+?)\$\$[ \t]*$/gm, (_, formula) => `$$$$\n${formula}\n$$$$`)
    .replace(/(?<![\\$])\$(?=[^\s$])((?:[^$\n\\]|\\.)+?)(?<!\s)\$(?![\d$])/g, (_, formula) => `$$$$${formula}$$$$`))).join('');

/** Saves the pictures a text cell shows from files beside the notebook, and points the cell at the saved copies. */
async function localPictures(markdown: string, folder: string, notebook: string) {
  const links = [...markdown.matchAll(/!\[[^\]]*\]\(([^)\s]+)|<img[^>]*?\ssrc=["']([^"']+)/g)].map(match => match[1] ?? match[2]);
  for (const link of new Set(links)) {
    if (/^([a-z]+:|\/)/i.test(link)) continue;
    const file = path.join(folder, decodeURI(link));
    if (!existsSync(file)) throw new Error(`${notebook} shows the picture "${link}", but there is no such file beside it.`);
    markdown = markdown.replaceAll(link, (await save(readFileSync(file))).src);
  }
  return markdown;
}

async function show(output: Output): Promise<[kind: string, markdown: string]> {
  const data = output.data ?? {};
  if (output.output_type === 'stream') return ['stdout', `<pre>${plain(join(output.text))}</pre>`];
  if (output.output_type === 'error') return ['error', `<pre>${plain((output.traceback ?? []).join('\n'))}</pre>`];
  const image = Object.keys(data).find(type => /^image\/(png|jpeg|gif|webp)$/.test(type));
  if (image) {
    const { src, width, height } = await save(fromBase64(join(data[image])));
    return ['display', `<img alt="Output of the code above" src="${src}" width="${width}" height="${height}" loading="lazy" decoding="async">`];
  }
  if (data['image/svg+xml']) return ['display', join(data['image/svg+xml']).replace(/\n\s*\n/g, '\n')];
  if (data['text/markdown']) return ['markdown', formulas(join(data['text/markdown']))];
  if (data['text/latex']) return ['markdown', `$$\n${join(data['text/latex']).trim().replace(/^\$+(\\displaystyle)?|\$+$/g, '').trim()}\n$$`];
  // Inside a <div> with no blank lines, Markdown leaves the HTML alone.
  if (data['text/html']) return ['display', `<div>\n${join(data['text/html']).trim()}\n</div>`.replace(/<script[\s\S]*?<\/script>/g, '').replace(/\n\s*\n/g, '\n')];
  return ['display', `<pre>${plain(join(data['text/plain']))}</pre>`];
}

/**
 * Reads .ipynb files as posts, using the outputs saved in the notebook. Nothing is run.
 * The first cell must be a raw cell holding the same settings block a Markdown post starts with.
 */
export function notebooks(base: string): Loader {
  return {
    name: 'notebooks',
    async load({ store, parseData, renderMarkdown, generateDigest, watcher, logger }) {
      const read = async () => {
        const entries: Parameters<typeof store.set>[0][] = [];
        for await (const file of glob('**/*.ipynb', { cwd: base })) {
          if (file.includes('.ipynb_checkpoints')) continue;
          const id = file.replace(/\.ipynb$/, '').split(path.sep).join('/');
          const raw = readFileSync(path.join(base, file), 'utf8');
          let notebook: { cells: Cell[]; metadata?: { kernelspec?: { language?: string } } };
          try {
            notebook = JSON.parse(raw);
          } catch (error) {
            throw new Error(`${file} is not a readable notebook: ${error}`);
          }
          const [first, ...cells] = notebook.cells;
          const settings = join(first?.source).match(/^---\n([\s\S]*?)\n---\s*$/);
          if (!settings) throw new Error(`${file}: the first cell must be a raw cell with the post's settings between two --- lines. See README.md.`);
          const values = parse(settings[1]);
          if (import.meta.env.PROD && values?.draft) continue;

          const language = notebook.metadata?.kernelspec?.language ?? 'python';
          const parts: string[] = [];
          for (const cell of cells) {
            let source = join(cell.source);
            if (cell.cell_type === 'markdown') {
              for (const [name, types] of Object.entries(cell.attachments ?? {})) source = source.replaceAll(`](attachment:${name})`, `](${(await save(fromBase64(Object.values(types)[0]))).src})`);
              parts.push(formulas(await localPictures(source, path.join(base, path.dirname(file)), file)));
              continue;
            }
            if (cell.cell_type !== 'code' || !source.trim()) continue;
            const mark = fence(source);
            const outputs = (await Promise.all((cell.outputs ?? []).map(show))).map(([kind, html]) => `<div class="cell-output cell-output-${kind}">\n\n${html}\n\n</div>`);
            parts.push(`${mark}${language}\n${source}\n${mark}`, ...outputs);
          }
          const body = parts.join('\n\n');

          const data = await parseData({ id, data: values });
          entries.push({ id, data, body, digest: generateDigest(raw), rendered: await renderMarkdown(body) });
        }
        store.clear();
        entries.forEach(entry => store.set(entry));
      };
      await read();
      watcher?.add(base);
      watcher?.on('all', (_event, changed) => {
        if (changed.endsWith('.ipynb')) read().catch(error => logger.error(String(error)));
      });
    },
  };
}
