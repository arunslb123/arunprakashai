// The toy of the post, run in the browser: one block with a gate, used again and again. The sums are the ones of `Looped` in the
// notebook, and the weights keep the names PyTorch gave them. export_toy in the notebook writes /data/loop/toy.bin and toy.json.
import spec from './toy.json';

/** Where one tensor is in the file, in bytes. A table is stored as int16 with one float32 scale per row, a list as float32. */
type Place = { shape: number[]; at: number; scales?: number };
type Tensor = { shape: number[]; data: Float32Array };
/** A page of lines "left = right", and the letter or book that is asked for. Digits come after the 26 letters, books too. */
export type Page = { left: number[]; right: number[]; ask: number };
/** What it answers, and for each pass how the token that asks shared its attention over the page. */
export type Run = { digit: number; looks: Float32Array[] };
export type Toy = (page: Page, passes: number) => Run;

export const LETTERS = 26;
export const { shelves, taught, trails, long } = spec as { shelves: number[]; taught: number; trails: number; long: number };

/** The exact GELU, x · Φ(x). The sum for erf has only positive terms, so nothing cancels. */
function gelu(x: number) {
  const z = Math.abs(x) / Math.SQRT2;
  let erf = 1;
  if (z < 4) {
    let term = z, sum = z;
    for (let n = 1; term > 1e-9 * sum; n++) sum += term *= (2 * z * z) / (2 * n + 1);
    erf = (2 / Math.sqrt(Math.PI)) * Math.exp(-z * z) * sum;
  }
  return (x * (1 + Math.sign(x) * erf)) / 2;
}

export function load(file: ArrayBuffer): Toy {
  if (file.byteLength !== spec.bytes) throw new Error(`toy.bin has ${file.byteLength} bytes, not ${spec.bytes}.`);
  const weights: Record<string, Tensor> = Object.fromEntries(Object.entries(spec.tensors as Record<string, Place>).map(([name, { shape, at, scales }]) => {
    if (scales === undefined) return [name, { shape, data: new Float32Array(file, at, shape[0]) }];
    const [rows, cols] = shape, small = new Int16Array(file, at, rows * cols), scale = new Float32Array(file, scales, rows);
    return [name, { shape, data: Float32Array.from(small, (value, i) => value * scale[Math.floor(i / cols)]) }];
  }));
  const width = weights['left.weight'].shape[1];
  const row = (name: string, i: number) => weights[name].data.subarray(i * width, (i + 1) * width);
  const linear = (name: string, x: Float32Array) => {
    const { shape: [rows, cols], data } = weights[`${name}.weight`], extra = weights[`${name}.bias`]?.data, out = new Float32Array(rows);
    for (let r = 0, i = 0; r < rows; r++) {
      let sum = extra ? extra[r] : 0;
      for (let c = 0; c < cols; c++) sum += data[i++] * x[c];
      out[r] = sum;
    }
    return out;
  };
  const norm = (name: string, x: Float32Array) => {
    const scale = weights[`${name}.weight`].data, shift = weights[`${name}.bias`].data;
    let mean = 0, spread = 0;
    for (const value of x) mean += value / x.length;
    for (const value of x) spread += (value - mean) ** 2 / x.length;
    return x.map((value, i) => ((value - mean) / Math.sqrt(spread + 1e-5)) * scale[i] + shift[i]);
  };
  const add = (a: Float32Array, b: Float32Array, share = 1) => a.map((value, i) => value + share * b[i]);

  /** One pass: every token looks at every token, then thinks. After the last pass only the token that asks is read, so `last` leaves the others out. */
  const block = (tokens: Float32Array[], last: boolean) => {
    const all = tokens.map(x => linear('block.qkv', norm('block.n1', x))), part = (x: Float32Array, i: number) => x.subarray(i * width, (i + 1) * width);
    let look = new Float32Array();
    const after = tokens.map((x, t) => {
      if (last && t < tokens.length - 1) return x;
      const query = part(all[t], 0), scores = Float32Array.from(all, other => { const key = part(other, 1); let sum = 0; for (let i = 0; i < width; i++) sum += query[i] * key[i]; return sum / Math.sqrt(width); });
      const top = scores.reduce((a, b) => Math.max(a, b)), powers = scores.map(score => Math.exp(score - top)), total = powers.reduce((a, b) => a + b);
      look = powers.map(power => power / total); // the last one kept is that of the token that asks
      const found = new Float32Array(width);
      all.forEach((other, j) => { const value = part(other, 2); for (let i = 0; i < width; i++) found[i] += look[j] * value[i]; });
      const y = add(x, linear('block.o', found));
      return add(y, linear('block.mlp.2', linear('block.mlp.0', norm('block.n2', y)).map(gelu)));
    });
    return { after, look };
  };

  return ({ left, right, ask }, passes) => {
    let tokens = [...left.map((name, i) => add(row('left.weight', name), row('right.weight', right[i]))), row('ask.weight', ask)];
    const looks: Float32Array[] = [];
    for (let pass = 0; pass < passes; pass++) {
      const shares = tokens.map(x => 1 / (1 + Math.exp(-linear(`gates.${Math.min(pass, 1)}`, x)[0]))); // set before the pass
      const { after, look } = block(tokens, pass === passes - 1);
      tokens = tokens.map((x, t) => x.map((value, i) => value + shares[t] * (after[t][i] - value)));
      looks.push(look.slice(0, left.length));
    }
    const scores = linear('out', norm('norm', tokens.at(-1)!));
    return { digit: scores.indexOf(Math.max(...scores)), looks };
  };
}

/** The same row of chances for the same seed, so that the counts in the figure don't change from visit to visit. */
export function dice(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A new page: three trails of five letters, each ending in a digit, as 15 lines in random order. */
export function page(random: () => number) {
  const mix = (count: number) => { const all = Array.from({ length: count }, (_, i) => i); for (let i = count - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [all[i], all[j]] = [all[j], all[i]]; } return all; };
  const letters = mix(LETTERS), digits = mix(10), order = mix(trails * long);
  const lines = order.map(i => ({ left: letters[i], right: i % long === long - 1 ? LETTERS + digits[Math.floor(i / long)] : letters[i + 1] }));
  return { left: lines.map(line => line.left), right: lines.map(line => line.right), trail: letters.slice(0, long), end: digits[0] };
}
