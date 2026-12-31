// Pictures of numbers for the figures of "PyTorch from zero, 3": one square for each number, in the colours of the page.
type Colour = [red: number, green: number, blue: number];

/** The colours of the page, by their name in the style sheet. */
export function colours(element: Element) {
  const styles = getComputedStyle(element);
  return (name: string): Colour => {
    const hex = styles.getPropertyValue(`--${name}`).trim().replace(/^#(.)(.)(.)$/, '#$1$1$2$2$3$3');
    return [1, 3, 5].map(at => parseInt(hex.slice(at, at + 2), 16)) as Colour;
  };
}

/** A colour thinned with white: 0 is white, 1 is the full colour. */
export const thin = (colour: Colour, share: number) => colour.map(part => Math.round(255 + (part - 255) * Math.min(1, Math.max(0, share)))) as Colour;

/** Paints a table of squares. The canvas has one dot for each square, and the style sheet makes it large. */
export function paint(canvas: HTMLCanvasElement, cols: number, rows: number, colour: (index: number) => Colour) {
  if (canvas.width !== cols) canvas.width = cols;
  if (canvas.height !== rows) canvas.height = rows;
  const context = canvas.getContext('2d')!, picture = context.createImageData(cols, rows);
  for (let i = 0; i < cols * rows; i++) picture.data.set([...colour(i), 255], i * 4);
  context.putImageData(picture, 0, 0);
}

/** A number the way we write it: at most so many places after the point, and a real minus. */
export function write(value: number, places = 2) {
  const text = String(Number(Math.abs(value).toFixed(places)));
  return value < 0 && text !== '0' ? `−${text}` : text;
}
