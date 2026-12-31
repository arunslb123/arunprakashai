// What the figures of part 2 share: a drawing that is made again for every width, so that its labels keep their size, and small helpers.
import { make } from '../demo';

/** A drawing in SVG. `draw` gets the width in pixels and gives back the parts and the height. */
export function sketch(label: string, draw: (width: number) => [parts: string, height: number]) {
  const element = make('div', 'sketch');
  element.setAttribute('role', 'img');
  element.setAttribute('aria-label', label);
  let width = 0;
  const redraw = () => {
    if (!width) return;
    const [parts, height] = draw(width);
    element.innerHTML = `<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${parts}</svg>`;
  };
  new ResizeObserver(([entry]) => {
    const now = Math.round(entry.contentRect.width);
    if (now && now !== width) { width = now; redraw(); }
  }).observe(element);
  return { element, redraw };
}

const n = (value: number) => String(Math.round(value * 10) / 10);
/** A line through points. */
export const line = (points: readonly (readonly [number, number])[], look: string) => `<path class="${look}" d="M${points.map(([x, y]) => `${n(x)} ${n(y)}`).join('L')}"/>`;
export const words = (x: number, y: number, text: string, look = '') => `<text x="${n(x)}" y="${n(y)}"${look && ` class="${look}"`}>${text}</text>`;
export const dot = (x: number, y: number, r: number, look: string) => `<circle cx="${n(x)}" cy="${n(y)}" r="${r}" class="${look}"/>`;

/** The squash of the post: any score becomes a share between 0 and 1. */
export const sigmoid = (score: number) => 1 / (1 + Math.exp(-score));
/** A number with a real minus sign. */
export const say = (value: number, digits = 2) => { const text = Math.abs(value).toFixed(digits); return value < 0 && Number(text) ? `−${text}` : text; };

/** The line of words under a picture that says what happened now. It is read out when it changes. */
export function told() {
  const element = make('p', 'told');
  element.setAttribute('aria-live', 'polite');
  return element;
}
