import type { APIRoute } from 'astro';
import { allPosts, urlOf } from '../lib/posts';

export const GET: APIRoute = async ({ site }) => {
  const pages = ['/', '/about.html', ...(await allPosts()).map(urlOf)];
  const urls = pages.map(page => `<url><loc>${new URL(page, site).href.replaceAll('&', '&amp;')}</loc></url>`).join('');
  return new Response(`<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${urls}</urlset>`, { headers: { 'Content-Type': 'application/xml' } });
};
