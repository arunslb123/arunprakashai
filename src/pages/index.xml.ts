import rss from '@astrojs/rss';
import type { APIRoute } from 'astro';
import { allPosts, isOld, urlOf } from '../lib/posts';
import { SITE } from '../lib/site';

export const GET: APIRoute = async context => rss({
  title: SITE.name,
  description: SITE.description,
  site: context.site!,
  trailingSlash: false,
  items: (await allPosts()).filter(post => !isOld(post)).map(post => ({ title: post.data.title, description: post.data.description, pubDate: post.data.date, link: urlOf(post) })),
});
