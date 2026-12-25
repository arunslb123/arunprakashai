import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { notebooks } from './lib/notebooks';
import { MOTIF_NAMES } from './lib/motifs';
import { TOPIC_KEYS } from './lib/topics';

/** Summaries, notes and captions get the same curly apostrophe as the text of a post. */
const words = () => z.string().transform(text => text.replace(/(?<=\p{L})'(?=\p{L})/gu, '\u2019'));

const schema = z.object({
  title: z.string(),
  /** A shorter title for search results and link previews, when the title of the post is long. */
  searchTitle: z.string().optional(),
  description: words(),
  date: z.coerce.date(),
  /** Shown beside the date after a real change to the post. */
  updated: z.coerce.date().optional(),
  topic: z.enum(TOPIC_KEYS),
  cover: z.object({
    /** The one idea a reader should take away. It is written on the cover. */
    idea: words(),
    motif: z.enum(MOTIF_NAMES).optional(),
    ground: z.enum(['deep', 'light']).optional(),
    /** How many tiles the `episodes` drawing shows. */
    count: z.number().int().min(14).max(140).optional(),
  }),
  tags: z.array(z.string()).default([]),
  /** Shown above the post, for example when its code no longer runs. */
  note: words().optional(),
  draft: z.boolean().default(false),
});

const base = './src/content/posts';
const generateId = ({ entry }: { entry: string }) => entry.replace(/\.md$/, '');

export const collections = {
  markdown: defineCollection({ loader: glob({ base, pattern: '**/*.md', generateId }), schema }),
  notebooks: defineCollection({ loader: notebooks(base), schema }),
};
