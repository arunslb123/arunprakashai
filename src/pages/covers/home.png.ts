import type { APIRoute } from 'astro';
import sharp from 'sharp';
import { cover } from '../../lib/cover';
import { SITE } from '../../lib/site';

/** The link preview for the homepage: a cover that carries the name of the site. */
export const GET: APIRoute = async () => {
  const png = await sharp(Buffer.from(cover({ slug: 'home', topic: 'tools', idea: SITE.name, motif: 'curve', ground: 'deep' }))).png({ palette: true }).toBuffer();
  return new Response(new Uint8Array(png), { headers: { 'Content-Type': 'image/png' } });
};
