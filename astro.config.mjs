import { defineConfig } from 'astro/config';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeRaw from 'rehype-raw';
import rehypeKatex from 'rehype-katex';
import { rehypePost } from './src/lib/rehype-post.mjs';
import { codeTheme } from './src/lib/code-theme.mjs';

export default defineConfig({
  site: 'https://arunprakash.ai',
  // Pages are written as /posts/<folder>/<file>.html, the addresses the blog has always used.
  build: { format: 'file' },
  trailingSlash: 'never',
  markdown: {
    shikiConfig: { theme: codeTheme },
    processor: unified({
      // Only $$ marks a formula, so prices such as $5 and $6 stay as they are.
      remarkPlugins: [[remarkMath, { singleDollarTextMath: false }]],
      rehypePlugins: [rehypeRaw, [rehypeKatex, { output: 'mathml' }], rehypePost],
    }),
  },
});
