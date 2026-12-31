// The arithmetic of the trained networks of the post, as PyTorch does it: Conv2d, MaxPool2d, ReLU, Linear, Embedding, GRU and softmax.
// The weights keep the names and shapes that PyTorch gave them. Nothing here needs a page, so it can be checked in node.

/** One tensor: its shape, and its numbers row by row. */
export type Tensor = { shape: number[]; data: Float32Array };
export type Weights = Record<string, Tensor>;
/** A stack of maps: how many, how high, how wide. */
export type Maps = { count: number; high: number; wide: number; data: Float32Array };

const get = (weights: Weights, name: string) => {
  const tensor = weights[name];
  if (!tensor) throw new Error(`There is no ${name} in this file.`);
  return tensor;
};

/** nn.Linear: each output is a weighted sum of all inputs, and its bias. */
export function linear(weights: Weights, name: string, x: ArrayLike<number>) {
  const { shape: [rows, cols], data } = get(weights, `${name}.weight`), bias = weights[`${name}.bias`]?.data, out = new Float32Array(rows);
  if (x.length !== cols) throw new Error(`${name} takes ${cols} numbers, not ${x.length}.`);
  for (let row = 0, i = 0; row < rows; row++) {
    let sum = bias ? bias[row] : 0;
    for (let col = 0; col < cols; col++) sum += data[i++] * x[col];
    out[row] = sum;
  }
  return out;
}

/** nn.Conv2d with stride 1: each filter goes through the whole stack at every place. The rim is made of zeros. */
export function conv(weights: Weights, name: string, maps: Maps, rim: number): Maps {
  const { shape: [filters, depth, side], data } = get(weights, `${name}.weight`), bias = weights[`${name}.bias`]?.data;
  if (depth !== maps.count) throw new Error(`${name} goes through ${depth} maps, not ${maps.count}.`);
  const high = maps.high + 2 * rim - side + 1, wide = maps.wide + 2 * rim - side + 1, out = new Float32Array(filters * high * wide);
  for (let f = 0; f < filters; f++) {
    const to = f * high * wide;
    if (bias) out.fill(bias[f], to, to + high * wide);
    for (let d = 0; d < depth; d++) for (let r = 0; r < side; r++) for (let c = 0; c < side; c++) {
      const weight = data[((f * depth + d) * side + r) * side + c];
      // one weight at a time over all places where it stands on the picture and not on the rim
      const top = Math.max(0, rim - r), bottom = Math.min(high, maps.high + rim - r), left = Math.max(0, rim - c), right = Math.min(wide, maps.wide + rim - c);
      for (let row = top; row < bottom; row++) {
        let from = (d * maps.high + row + r - rim) * maps.wide + left + c - rim, at = to + row * wide + left;
        for (let col = left; col < right; col++) out[at++] += weight * maps.data[from++];
      }
    }
  }
  return { count: filters, high, wide, data: out };
}

/** nn.ReLU: what is below 0 becomes 0. */
export const relu = (maps: Maps): Maps => ({ ...maps, data: maps.data.map(value => Math.max(0, value)) });

/** nn.MaxPool2d(2): the strongest of each 2 × 2 squares. */
export function pool(maps: Maps): Maps {
  const high = maps.high >> 1, wide = maps.wide >> 1, out = new Float32Array(maps.count * high * wide);
  for (let m = 0, at = 0; m < maps.count; m++) for (let row = 0; row < high; row++) for (let col = 0; col < wide; col++) {
    const from = (m * maps.high + 2 * row) * maps.wide + 2 * col, { data } = maps;
    out[at++] = Math.max(data[from], data[from + 1], data[from + maps.wide], data[from + maps.wide + 1]);
  }
  return { count: maps.count, high, wide, data: out };
}

/** Scores as shares: all above 0, together 1. */
export function softmax(scores: ArrayLike<number>) {
  const all = Array.from(scores), top = Math.max(...all), powers = all.map(score => Math.exp(score - top)), sum = powers.reduce((a, b) => a + b, 0);
  return powers.map(power => power / sum);
}

/** The network with filters: conv, ReLU, pool, conv, ReLU, pool, flatten, linear. The numbers are the places in nn.Sequential. */
export function look(weights: Weights, picture: Float32Array) {
  const first = relu(conv(weights, '0', { count: 1, high: 28, wide: 28, data: picture }, 1));
  const second = relu(conv(weights, '3', pool(first), 1));
  return { first, second, shares: softmax(linear(weights, '7', pool(second).data)) };
}

/** The plain network: every layer looks at everything, with a ReLU between them. */
export function plain(weights: Weights, picture: Float32Array) {
  const layers = Object.keys(weights).filter(name => name.endsWith('.weight')).map(name => name.slice(0, -'.weight'.length));
  return softmax(layers.reduce((x, layer, i) => linear(weights, layer, i ? x.map(value => Math.max(0, value)) : x), picture));
}

const gate = (value: number) => 1 / (1 + Math.exp(-value));
/** nn.GRU with one layer: takes the letters one after the other and gives back the note after each. In PyTorch each table of weights holds three, on top of each other: reset, update, new. */
export function gru(weights: Weights, name: string, rows: ArrayLike<number>[]) {
  const size = get(weights, `${name}.weight_hh_l0`).shape[1], notes: Float32Array[] = [];
  const letters: Weights = { 'x.weight': get(weights, `${name}.weight_ih_l0`), 'x.bias': get(weights, `${name}.bias_ih_l0`), 'h.weight': get(weights, `${name}.weight_hh_l0`), 'h.bias': get(weights, `${name}.bias_hh_l0`) };
  let note = new Float32Array(size);
  for (const row of rows) {
    const x = linear(letters, 'x', row), h = linear(letters, 'h', note), next = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      const reset = gate(x[i] + h[i]), keep = gate(x[size + i] + h[size + i]), fresh = Math.tanh(x[2 * size + i] + reset * h[2 * size + i]);
      next[i] = (1 - keep) * fresh + keep * note[i];
    }
    notes.push((note = next));
  }
  return notes;
}

/** The reader of names: a row of numbers for each letter, the GRU, and ten scores from the note. Gives back the note and the shares after each letter. */
export function follow(weights: Weights, letters: number[]) {
  const table = get(weights, 'table.weight'), wide = table.shape[1], rows = letters.map(letter => table.data.subarray(letter * wide, (letter + 1) * wide));
  return gru(weights, 'rnn', rows).map(note => ({ note, shares: softmax(linear(weights, 'out', note)) }));
}
/** Only the shares after each letter. */
export const read = (weights: Weights, letters: number[]) => follow(weights, letters).map(step => step.shares);
