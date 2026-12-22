import { getCollection, type CollectionEntry } from 'astro:content';
import type { CoverSpec } from './cover';

export type Post = CollectionEntry<'markdown'> | CollectionEntry<'notebooks'>;

// Astro warns about an empty collection, so ask for notebooks only when there are some.
const hasNotebooks = Object.keys(import.meta.glob('/src/content/posts/**/*.ipynb', { query: '?raw' })).length > 0;

/** Every published post, newest first. Drafts show only while you are writing (npm run dev). */
export async function allPosts(): Promise<Post[]> {
  const posts: Post[] = await getCollection('markdown');
  if (hasNotebooks) posts.push(...(await getCollection('notebooks')));
  return posts
    .filter(post => import.meta.env.DEV || !post.data.draft)
    .sort((a, b) => +b.data.date - +a.data.date || a.id.localeCompare(b.id));
}

export const urlOf = (post: Post) => `/posts/${post.id}.html`;
export const slugOf = (post: Post) => post.id.split('/')[0];
export const coverOf = (post: Post): CoverSpec => ({ slug: slugOf(post), topic: post.data.topic, ...post.data.cover });

export const longDate = (date: Date) => date.toLocaleDateString('en-AU', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
export const shortDate = (date: Date) => date.toLocaleDateString('en-AU', { month: 'short', year: 'numeric', timeZone: 'UTC' });
