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
async function save(base64: string) {
  const picture = Buffer.from(base64, 'base64');
  const name = `${createHash('sha256').update(picture).digest('hex').slice(0, 16)}.webp`, file = path.join('public/notebook-images', name);
  if (!existsSync(file)) {
    mkdirSync(path.dirname(file), { recursive: true });
    await sharp(picture).rotate().resize({ width: 1472, withoutEnlargement: true }).webp({ quality: 82 }).toFile(file);
  }
  const { width, height } = await sharp(file).metadata();
  return { src: `/notebook-images/${name}`, width, height };
}

async function show(output: Output): Promise<[kind: string, markdown: string]> {
  const data = output.data ?? {};
  if (output.output_type === 'stream') return ['stdout', `<pre>${plain(join(output.text))}</pre>`];
  if (output.output_type === 'error') return ['error', `<pre>${plain((output.traceback ?? []).join('\n'))}</pre>`];
  const image = Object.keys(data).find(type => /^image\/(png|jpeg|gif|webp)$/.test(type));
  if (image) {
    const { src, width, height } = await save(join(data[image]));
    return ['display', `<img alt="" src="${src}" width="${width}" height="${height}" loading="lazy" decoding="async">`];
  }
  if (data['image/svg+xml']) return ['display', join(data['image/svg+xml']).replace(/\n\s*\n/g, '\n')];
  if (data['text/markdown']) return ['markdown', join(data['text/markdown'])];
  // a blank line would end the HTML block in Markdown
  if (data['text/html']) return ['display', join(data['text/html']).replace(/<script[\s\S]*?<\/script>/g, '').replace(/\n\s*\n/g, '\n')];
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
        store.clear();
        for await (const file of glob('**/*.ipynb', { cwd: base })) {
          if (file.includes('.ipynb_checkpoints')) continue;
          const id = file.replace(/\.ipynb$/, '').split(path.sep).join('/');
          const raw = readFileSync(path.join(base, file), 'utf8');
          const notebook = JSON.parse(raw) as { cells: Cell[]; metadata?: { kernelspec?: { language?: string } } };
          const [first, ...cells] = notebook.cells;
          const settings = join(first?.source).match(/^---\n([\s\S]*?)\n---\s*$/);
          if (!settings) throw new Error(`${file}: the first cell must be a raw cell with the post's settings between two --- lines. See README.md.`);

          const language = notebook.metadata?.kernelspec?.language ?? 'python';
          const parts: string[] = [];
          for (const cell of cells) {
            let source = join(cell.source);
            if (cell.cell_type === 'markdown') {
              for (const [name, types] of Object.entries(cell.attachments ?? {})) source = source.replaceAll(`](attachment:${name})`, `](${(await save(Object.values(types)[0])).src})`);
              // Jupyter shows $$...$$ on a line of its own as a centred formula
              parts.push(source.replace(/^[ \t]*\$\$(.+?)\$\$[ \t]*$/gm, (_, formula) => `$$$$\n${formula}\n$$$$`));
              continue;
            }
            if (cell.cell_type !== 'code' || !source.trim()) continue;
            const mark = fence(source);
            const outputs = (await Promise.all((cell.outputs ?? []).map(show))).map(([kind, html]) => `<div class="cell-output cell-output-${kind}">\n\n${html}\n\n</div>`);
            parts.push(`${mark}${language}\n${source}\n${mark}`, ...outputs);
          }
          const body = parts.join('\n\n');

          const data = await parseData({ id, data: parse(settings[1]) });
          store.set({ id, data, body, digest: generateDigest(raw), rendered: await renderMarkdown(body) });
        }
      };
      await read();
      watcher?.add(base);
      watcher?.on('all', (_event, changed) => {
        if (changed.endsWith('.ipynb')) read().catch(error => logger.error(String(error)));
      });
    },
  };
}
