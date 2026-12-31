// The small numbers of "PyTorch from zero, 1": three rides in an elevator, timed from the moment it moves to the moment it stops.
export const FLOORS = [1, 2, 4], SECONDS = [3, 6, 12];

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
/** How far off each guess is when the dial stands at w. */
export const errorsAt = (w: number) => FLOORS.map((floors, i) => w * floors - SECONDS[i]);
/** The mean of the squared errors. */
export const lossAt = (w: number) => mean(errorsAt(w).map(error => error ** 2));
/** How fast the loss changes when the dial turns: for each ride twice the error, times what went in. */
export const slopeAt = (w: number) => mean(errorsAt(w).map((error, i) => 2 * error * FLOORS[i]));

/** A number as the post writes it: a real minus sign, and no zeros at the end. */
export function num(value: number, digits = 2) {
  const short = Number(value.toFixed(digits));
  return (short < 0 ? '−' : '') + Math.abs(short).toLocaleString('en', { maximumFractionDigits: digits });
}
/** The same inside a sum, where a minus number stands in brackets. */
export const inSum = (value: number, digits = 2) => (Number(value.toFixed(digits)) < 0 ? `(${num(value, digits)})` : num(value, digits));
