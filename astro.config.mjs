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
  build: { format: 'file', inlineStylesheets: 'always' }, // styles inside the page show it sooner
  trailingSlash: 'never',
  // Three posts moved in 2024. Their first addresses were shared, so they lead to the new ones.
  redirects: {
    '/posts/anthropic-claude3-messages-images-claude3/messages_api_images': '/posts/anthropic-claude3-messages-images-claude/messages_api_images.html',
    '/posts/anthropic-messages-api-streaming-python/messages_api_streaming': '/posts/anthropic-claude3-messages-api-streaming-python/messages_api_streaming.html',
    '/posts/anthropic-sonnet3_5_tools/tool_usage': '/posts/anthropic-sonnet3-5-tools/tool_usage_stock_outlook.html',
  },
  // Each picture in a post is made in these widths, and a phone loads a small one.
  image: { layout: 'constrained', breakpoints: [480, 750, 1080, 1472] },
  markdown: {
    // ```python numbered shows the number of each line, and ```text printed is what the code above it printed.
    shikiConfig: { theme: codeTheme, transformers: [{ name: 'words', pre(node) { for (const word of ['numbered', 'printed']) if (this.options.meta?.__raw?.split(' ').includes(word)) this.addClassToHast(node, word); } }] },
    processor: unified({
      // Only $$ marks a formula, so prices such as $5 and $6 stay as they are.
      remarkPlugins: [[remarkMath, { singleDollarTextMath: false }]],
      rehypePlugins: [rehypeRaw, [rehypeKatex, { output: 'mathml' }], rehypePost],
    }),
  },
});
