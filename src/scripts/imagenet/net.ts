// A small picture network in plain JavaScript: convolutions, a few additions and one big table at the end.
// The file with the weights holds one byte per weight. experiments/imagenet-2027/export_web.py writes it.

type Conv = { kind: 'conv'; out: number; size: number; step: number; weights: Float32Array; bias: Float32Array; bend: boolean };
type Shrink = { kind: 'max' | 'mean' };
type Layer = Conv | Shrink;
type Block = { main: Layer[]; short: Layer[] };
export type Net = { res: number; stem: Layer[]; blocks: Block[]; head: { weights: Float32Array; bias: Float32Array }; classes: string[] };
type Maps = { data: Float32Array; count: number; side: number };

/** One filter at a time slides over all maps that come in. Edges are filled with zeros. */
function conv(x: Maps, c: Conv): Maps {
  const pad = c.size >> 1, side = Math.floor((x.side - 1) / c.step) + 1, wide = x.side + 2 * pad;
  const room = wide * wide, padded = pad ? new Float32Array(x.count * room) : x.data;
  if (pad) {
    for (let i = 0; i < x.count; i++)
      for (let row = 0; row < x.side; row++) {
        const from = (i * x.side + row) * x.side;
        padded.set(x.data.subarray(from, from + x.side), i * room + (row + pad) * wide + pad);
      }
  }
  const out = new Float32Array(c.out * side * side), k = c.size * c.size, w = c.weights, s = c.step;
  for (let o = 0; o < c.out; o++) {
    const plane = out.subarray(o * side * side, (o + 1) * side * side).fill(c.bias[o]);
    for (let i = 0; i < x.count; i++) {
      const at = (o * x.count + i) * k, base = i * room;
      if (c.size === 1) {
        const a = w[at];
        for (let row = 0, p = 0; row < side; row++)
          for (let col = 0, q = base + row * s * wide; col < side; col++, q += s) plane[p++] += a * padded[q];
        continue;
      }
      const a = w[at], b = w[at + 1], d = w[at + 2], e = w[at + 3], f = w[at + 4], g = w[at + 5], h = w[at + 6], m = w[at + 7], n = w[at + 8];
      for (let row = 0, p = 0; row < side; row++) {
        let q = base + row * s * wide;
        for (let col = 0; col < side; col++, q += s) {
          const r = q + wide, t = r + wide;
          plane[p++] += a * padded[q] + b * padded[q + 1] + d * padded[q + 2] + e * padded[r] + f * padded[r + 1] + g * padded[r + 2]
            + h * padded[t] + m * padded[t + 1] + n * padded[t + 2];
        }
      }
    }
    if (c.bend) for (let p = 0; p < plane.length; p++) if (plane[p] < 0) plane[p] = 0;
  }
  return { data: out, count: c.out, side };
}

/** Halves the maps: the largest of 3 x 3 (with an edge of one), or the mean of 2 x 2. */
function shrink(x: Maps, how: 'max' | 'mean'): Maps {
  const n = x.side, side = how === 'max' ? Math.floor((n - 1) / 2) + 1 : Math.ceil(n / 2), out = new Float32Array(x.count * side * side);
  for (let i = 0, p = 0; i < x.count; i++)
    for (let row = 0; row < side; row++)
      for (let col = 0; col < side; col++, p++) {
        const first = how === 'max' ? -1 : 0;
        let best = -Infinity, sum = 0, seen = 0;
        for (let r = row * 2 + first; r <= row * 2 + 1; r++)
          for (let c = col * 2 + first; c <= col * 2 + 1; c++) {
            if (r < 0 || c < 0 || r >= n || c >= n) continue;
            const v = x.data[(i * n + r) * n + c];
            if (v > best) best = v;
            sum += v; seen++;
          }
        out[p] = how === 'max' ? best : sum / seen;
      }
  return { data: out, count: x.count, side };
}

const run = (x: Maps, layers: Layer[]) => layers.reduce((x, l) => (l.kind === 'conv' ? conv(x, l) : shrink(x, l.kind)), x);

/** pixels: red, then green, then blue, already scaled. Returns one score for each class. */
export function scores(net: Net, pixels: Float32Array, side: number): Float32Array {
  let x = run({ data: pixels, count: 3, side }, net.stem);
  for (const b of net.blocks) {
    const main = run(x, b.main), short = run(x, b.short), sum = main.data;
    for (let i = 0; i < sum.length; i++) sum[i] = Math.max(0, sum[i] + short.data[i]);
    x = main;
  }
  const area = x.side * x.side, mean = new Float32Array(x.count);
  for (let i = 0; i < x.count; i++) {
    let s = 0;
    for (let p = i * area; p < (i + 1) * area; p++) s += x.data[p];
    mean[i] = s / area;
  }
  const { weights, bias } = net.head, out = new Float32Array(bias.length);
  for (let o = 0; o < out.length; o++) {
    let s = bias[o];
    for (let i = 0; i < mean.length; i++) s += weights[o * mean.length + i] * mean[i];
    out[o] = s;
  }
  return out;
}

export function shares(scores: Float32Array): Float32Array {
  const top = scores.reduce((a, b) => Math.max(a, b), -Infinity), e = scores.map(s => Math.exp(s - top)), sum = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / sum);
}

/** The file: the length of a description (4 bytes), the description in JSON, then all numbers. */
export function unpack(file: ArrayBuffer): Net {
  const size = new DataView(file).getUint32(0, true), about = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 4, size)));
  let at = 4 + size;
  const floats = (n: number) => { const f = new Float32Array(file.slice(at, at + 4 * n)); at += 4 * n; return f; };
  const table = (out: number, each: number) => {
    const scale = floats(out), small = new Int8Array(file, at, out * each), big = new Float32Array(out * each);
    at += out * each;
    for (let o = 0; o < out; o++) for (let i = 0; i < each; i++) big[o * each + i] = small[o * each + i] * scale[o];
    return big;
  };
  type Told = { kind: string; in: number; out: number; size: number; step: number; bend: boolean };
  const layer = (l: Told): Layer => l.kind === 'conv'
    ? { kind: 'conv', out: l.out, size: l.size, step: l.step, bend: l.bend, weights: table(l.out, l.in * l.size * l.size), bias: floats(l.out) }
    : { kind: l.kind as 'max' | 'mean' };
  const stem = about.stem.map(layer);
  const blocks = about.blocks.map((b: { main: Told[]; short: Told[] }) => ({ main: b.main.map(layer), short: b.short.map(layer) }));
  const head = { weights: table(about.head.out, about.head.in), bias: floats(about.head.out) };
  return { res: about.res, stem, blocks, head, classes: about.classes };
}
