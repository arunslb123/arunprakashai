import type { APIRoute, GetStaticPaths } from 'astro';
import { cover, type CoverSpec } from '../../lib/cover';
import { allPosts, coverOf } from '../../lib/posts';

export const getStaticPaths = (async () => (await allPosts()).map(coverOf).map(spec => ({ params: { slug: spec.slug }, props: { spec } }))) satisfies GetStaticPaths;

export const GET: APIRoute<{ spec: CoverSpec }> = ({ props }) => new Response(cover(props.spec), { headers: { 'Content-Type': 'image/svg+xml' } });
