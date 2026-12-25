import { getCollection, type CollectionEntry } from 'astro:content';
import type { CoverSpec } from './cover';

export type Post = CollectionEntry<'markdown'> | CollectionEntry<'notebooks'>;

// Astro warns about an empty collection, so ask for notebooks only when there are some.
const hasNotebooks = Object.keys(import.meta.glob('/src/content/posts/**/*.ipynb', { query: '?raw' })).length > 0;

/** Every published post, newest first. Drafts show only while you are writing (npm run dev). */
export async function allPosts(): Promise<Post[]> {
  const posts: Post[] = await getCollection('markdown');
  if (hasNotebooks) posts.push(...(await getCollection('notebooks')));
  const seen = new Set<string>();
  for (const { id } of posts) {
    if (id.split('/').length !== 2) throw new Error(`"${id}" is in the wrong place. Save posts as src/content/posts/<folder>/<file>.md or .ipynb.`);
    if (seen.has(id)) throw new Error(`Two posts would be published at /posts/${id}.html. Rename the Markdown file or the notebook.`);
    seen.add(id);
  }
  return posts
    .filter(post => import.meta.env.DEV || !post.data.draft)
    .sort((a, b) => +b.data.date - +a.data.date || a.id.localeCompare(b.id));
}

export const urlOf = (post: Post) => `/posts/${post.id}.html`;
export const yearOf = (post: Post) => post.data.date.getUTCFullYear();
/** The name of a post's cover files. */
export const slugOf = (post: Post) => post.id.replace('/', '--');
export const coverOf = (post: Post): CoverSpec => ({ slug: slugOf(post), topic: post.data.topic, ...post.data.cover });

/** The first sentences of a long description, for places where all of it would push the post down the page. */
export const shorten = (text: string, limit = 230) =>
  text.split(/(?<=[.!?])\s+(?=\p{Lu})/u).reduce((short, sentence) => (!short || (short + sentence).length < limit && text.startsWith(`${short} ${sentence}`) ? `${short} ${sentence}`.trim() : short), '');

export const longDate = (date: Date) => date.toLocaleDateString('en-AU', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
export const dayAndMonth = (date: Date) => date.toLocaleDateString('en-AU', { day: 'numeric', month: 'short', timeZone: 'UTC' });
export const shortDate = (date: Date) => date.toLocaleDateString('en-AU', { month: 'short', year: 'numeric', timeZone: 'UTC' });
/** A title like "Part 1 - Book Recommendations" never starts a line with its dash, or "Claude 3" with its number. */
export const keepDash = (title: string) => title.replace(/ - /g, '\u00a0- ').replace(/(?<=Claude) (?=\d)/g, '\u00a0').replace(/(?<=GLM-)(?=\d)/g, '\u2060');

/** How long the text takes to read, without code, what it printed, drawings and what starts folded. */
export function minutesOf(post: Post) {
  const words = (post.body ?? '').replace(/<div class="[^"]*\bcell-output[\s\S]*?\n\n<\/div>/g, ' ').replace(/^(`{3,})[^\n]*\n[\s\S]*?^\1\s*$/gm, ' ').replace(/<(svg|style|script|details)[\s\S]*?<\/\1>/g, ' ').replace(/<[^>]+>/g, ' ').split(/\s+/).filter(word => /[\p{L}\p{N}]/u.test(word)).length;
  return Math.max(1, Math.round(words / 230));
}

/** A BibTeX entry for the post. */
export function citeOf(post: Post, url: string) {
  const { title, date } = post.data, word = post.id.split('/')[1].replace(/[^a-z0-9]/gi, '');
  return `@misc{prakash${yearOf(post)}${word},\n  title  = {${title}},\n  author = {Prakash, Arun},\n  year   = {${yearOf(post)}},\n  month  = {${date.toLocaleDateString('en-US', { month: 'long', timeZone: 'UTC' })}},\n  url    = {${url}},\n}`;
}
