import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { notebooks } from './lib/notebooks';
import { MOTIF_NAMES } from './lib/motifs';
import { TOPIC_KEYS } from './lib/topics';

const schema = z.object({
  title: z.string(),
  description: z.string(),
  date: z.coerce.date(),
  topic: z.enum(TOPIC_KEYS),
  cover: z.object({
    /** The one idea a reader should take away. It is written on the cover. */
    idea: z.string(),
    motif: z.enum(MOTIF_NAMES).optional(),
    ground: z.enum(['deep', 'light']).optional(),
    /** How many tiles the `episodes` drawing shows. */
    count: z.number().int().min(14).max(140).optional(),
  }),
  tags: z.array(z.string()).default([]),
  /** Shown above the post, for example when its code no longer runs. */
  note: z.string().optional(),
  draft: z.boolean().default(false),
});

const base = './src/content/posts';
const generateId = ({ entry }: { entry: string }) => entry.replace(/\.md$/, '');

export const collections = {
  markdown: defineCollection({ loader: glob({ base, pattern: '**/*.md', generateId }), schema }),
  notebooks: defineCollection({ loader: notebooks(base), schema }),
};
