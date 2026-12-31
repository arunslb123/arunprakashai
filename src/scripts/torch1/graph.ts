// A small chart made of percentages, so that it fits any width and its labels keep their size. The still examples in the post are the same HTML.
import { make } from '../demo';

const NS = 'http://www.w3.org/2000/svg';
type Range = readonly [from: number, to: number];
type Place = readonly [x: number, y: number];

export function graph(look: string, x: Range, y: Range) {
  const box = make('div', `graph ${look}`), svg = document.createElementNS(NS, 'svg'), marks: HTMLElement[] = [];
  svg.setAttribute('viewBox', '0 0 100 100');
  svg.setAttribute('preserveAspectRatio', 'none');
  box.setAttribute('aria-hidden', 'true'); // the words under the chart say the same
  box.append(svg);
  const share = (value: number, [from, to]: Range) => (100 * (value - from)) / (to - from), short = (value: number) => String(Math.round(value * 100) / 100);

  return {
    box,
    /** Shows another part of the plane. What is drawn stays where it was until it is put again. */
    view(newX: Range, newY: Range) { [x, y] = [newX, newY]; },
    /** The numbers along the two sides, each with a thin line across. */
    ticks(along: readonly number[], up: readonly number[], say: (value: number) => string = String) {
      for (const mark of marks.splice(0)) mark.remove();
      for (const value of along) { const mark = make('span', 'tick x', say(value)); mark.style.left = `${short(share(value, x))}%`; marks.push(mark); }
      for (const value of up) for (const mark of [make('u'), make('span', 'tick y', say(value))]) { mark.style.bottom = `${short(share(value, y))}%`; marks.push(mark); }
      box.classList.toggle('far', up.some(value => say(value).length > 5)); // long numbers need a wider margin
      box.prepend(...marks);
    },
    /** A line. The function that comes back draws it through some points, or takes it away when there are none. */
    line(look: string) {
      const path = document.createElementNS(NS, 'path');
      path.setAttribute('class', look);
      svg.append(path);
      return (points: readonly Place[]) => path.setAttribute('d', points.map(([a, b], i) => `${i ? 'L' : 'M'}${short(share(a, x))} ${short(100 - share(b, y))}`).join(''));
    },
    /** Round dots, all of one kind. */
    dots(look: string) {
      const path = document.createElementNS(NS, 'path');
      path.setAttribute('class', `dots ${look}`);
      svg.append(path);
      return (points: readonly Place[]) => path.setAttribute('d', points.map(([a, b]) => `M${short(share(a, x))} ${short(100 - share(b, y))}h.01`).join(''));
    },
    /** A label or a mark that stands at one place. */
    item(look: string, text = '') {
      const element = make('span', look, text);
      box.append(element);
      return element;
    },
    put(element: HTMLElement, a: number, b: number) {
      element.style.left = `${short(share(a, x))}%`;
      element.style.bottom = `${short(share(b, y))}%`;
    },
    high: (value: number) => `${short(share(value, y) - share(0, y))}%`,
  };
}
