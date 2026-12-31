// The network of the post that reads a digit: 784 grey values, 32 neurons, 10 scores. It runs here in the browser, with the weights that training found.
// The files come from experiments/pytorch-from-zero-2/browser.py: a .json with the shapes, scales and biases, and a .bin with one whole number of 8 bits for each weight.

interface Layer { rows: number; columns: number; start: number; scale: number[]; bias: number[]; bend: 'relu' | 'none' }
export type Net = (Layer & { weights: Float32Array })[];

const FOLDER = '/data/pytorch/';
const get = async (name: string) => {
  const response = await fetch(FOLDER + name);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return response;
};

/** Turns the whole numbers of the file back into weights. */
export function unpack(layers: Layer[], file: ArrayBuffer): Net {
  return layers.map(layer => ({ ...layer, weights: Float32Array.from(new Int8Array(file, layer.start, layer.rows * layer.columns), (whole, i) => whole * layer.scale[Math.floor(i / layer.columns)]) }));
}
export async function load(name: string): Promise<Net> {
  const [about, file] = await Promise.all([get(`${name}.json`).then(response => response.json()), get(`${name}.bin`).then(response => response.arrayBuffer())]);
  return unpack(about.layers, file);
}

/** What every layer gives for a picture. The last one is the scores. */
export function layersOf(net: Net, picture: ArrayLike<number>): number[][] {
  const out: number[][] = [];
  let input = picture;
  for (const { rows, columns, weights, bias, bend } of net) {
    const values = bias.map((start, row) => {
      let sum = start;
      for (let column = 0; column < columns; column++) sum += weights[row * columns + column] * input[column];
      return bend === 'relu' ? Math.max(0, sum) : sum;
    });
    if (values.length !== rows) throw new Error('The files of the network do not fit together.');
    out.push((input = values));
  }
  return out;
}

/** Scores as shares that add up to 1. */
export function softmax(scores: readonly number[]) {
  const top = Math.max(...scores), powers = scores.map(score => Math.exp(score - top)), sum = powers.reduce((a, b) => a + b);
  return powers.map(power => power / sum);
}

/** A ready digit: a real one from the test set, with 784 letters 0 (empty) to f (full ink). */
export interface Ready { index: number; digit: number; pixels: string }
export const ready = async (name: string): Promise<Ready[]> => (await (await get(`${name}.json`)).json()).digits;
export const greyOf = (pixels: string) => Float32Array.from(pixels, letter => parseInt(letter, 16) / 15);
