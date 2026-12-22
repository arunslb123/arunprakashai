import { getCollection, type CollectionEntry } from 'astro:content';
import type { CoverSpec } from './cover';
import { OLD_BLOG } from './site';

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
/** Posts that first appeared on the old blog. */
export const isOld = (post: Post) => post.data.date < OLD_BLOG.ended;
/** The name of a post's cover files. */
export const slugOf = (post: Post) => post.id.replace('/', '--');
export const coverOf = (post: Post): CoverSpec => ({ slug: slugOf(post), topic: post.data.topic, ...post.data.cover });

/** The first sentences of a long description, for places where all of it would push the post down the page. */
export const shorten = (text: string, limit = 230) =>
  text.split(/(?<=[.!?])\s+(?=\p{Lu})/u).reduce((short, sentence) => (!short || (short + sentence).length < limit && text.startsWith(`${short} ${sentence}`) ? `${short} ${sentence}`.trim() : short), '');

export const longDate = (date: Date) => date.toLocaleDateString('en-AU', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
export const dayAndMonth = (date: Date) => date.toLocaleDateString('en-AU', { day: 'numeric', month: 'short', timeZone: 'UTC' });
export const shortDate = (date: Date) => date.toLocaleDateString('en-AU', { month: 'short', year: 'numeric', timeZone: 'UTC' });
/** A title like "Data Visualisation - Subplots" never starts a line with its dash. */
export const keepDash = (title: string) => title.replace(/ - /g, '\u00a0- ');
