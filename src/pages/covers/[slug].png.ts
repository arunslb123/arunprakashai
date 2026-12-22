import type { APIRoute, GetStaticPaths } from 'astro';
import sharp from 'sharp';
import { cover, type CoverSpec } from '../../lib/cover';
import { allPosts, coverOf } from '../../lib/posts';

export const getStaticPaths = (async () => (await allPosts()).map(coverOf).map(spec => ({ params: { slug: spec.slug }, props: { spec } }))) satisfies GetStaticPaths;

/** The same drawing as a PNG, for link previews on social sites, which do not show SVG. */
export const GET: APIRoute<{ spec: CoverSpec }> = async ({ props }) => {
  const png = await sharp(Buffer.from(cover(props.spec))).png({ palette: true }).toBuffer();
  return new Response(new Uint8Array(png), { headers: { 'Content-Type': 'image/png' } });
};
