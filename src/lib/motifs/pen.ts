// The pens every cover drawing shares.
export const INK = '#14204A';
export const YELLOW = '#FFE24A';
export const WHITE = '#FFFFFF';

export type Pen = { line: string; tint: string; strong: string; rand: () => number; count?: number };
export type Point = [number, number];
/** `edge` is where the line leaves the yellow part (or the white shape around it). */
export type Drawing = { art: string; lead: Point[]; edge?: number };

export const n = (v: number) => Math.round(v * 10) / 10;
export const box = (x: number, y: number, w: number, h: number, fill: string, stroke = INK, width = 4) =>
  `<rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
export const bar = (x: number, y: number, w: number, h: number, fill: string) =>
  `<rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" fill="${fill}"/>`;
export const dot = (x: number, y: number, r: number, fill: string, stroke = INK, width = 4) =>
  `<circle cx="${n(x)}" cy="${n(y)}" r="${n(r)}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
export const path = (d: string, stroke: string, width = 4, fill = 'none', extra = '') =>
  `<path d="${d}" fill="${fill}" stroke="${stroke}" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round" ${extra}/>`;
export const poly = (points: Point[], stroke: string, width = 4) => path('M' + points.map(p => p.map(n).join(' ')).join('L'), stroke, width);
/** Lines of "text" inside a box. */
export const text = (x: number, y: number, w: number, rows: number, fill: string, rand: () => number, gap = 24) =>
  Array.from({ length: rows }, (_, i) => bar(x, y + i * gap, w * (i === rows - 1 ? 0.55 : 0.8 + rand() * 0.2), 8, fill)).join('');

export const range = (count: number) => Array.from({ length: count }, (_, i) => i);
export const between = (rand: () => number, a: number, b: number) => a + rand() * (b - a);
export const whole = (rand: () => number, a: number, b: number) => Math.floor(between(rand, a, b + 1));

export type Motif = (pen: Pen) => Drawing;
