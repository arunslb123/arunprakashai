import type { APIRoute } from 'astro';
import sharp from 'sharp';
import { outline } from '../../lib/outline';
import { INK } from '../../lib/motifs';
import { SITE } from '../../lib/site';

/** The link preview for the About page: the name beside the photo. */
export const GET: APIRoute = async () => {
  const photo = await sharp('src/assets/profile.jpg').rotate().resize(630, 630, { fit: 'cover', position: 'top' }).toBuffer();
  const names = SITE.author.split(' ').map((name, i) => `<path transform="translate(70 ${300 + i * 105})" d="${outline(name, 108).d}" fill="${INK}"/>`).join('');
  const png = await sharp(Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630"><rect width="1200" height="630" fill="#D3C4FF"/>${names}</svg>`))
    .composite([{ input: photo, left: 570, top: 0 }]).png({ palette: true }).toBuffer();
  return new Response(new Uint8Array(png), { headers: { 'Content-Type': 'image/png' } });
};
