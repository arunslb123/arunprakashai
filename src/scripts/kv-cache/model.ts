// The small transformer of the post, run in the browser one token at a time with a cache we control: the same sums as
// `Tiny`, `read` and `who_goes` in public/notebooks/7mb-cache-4m-tokens-small.ipynb. The weights keep the names PyTorch gave them.

/** Where one tensor is in the .bin file, in bytes. A table is stored as int8 with one float32 scale per row, a list as float32. */
type Place = { shape: number[]; at: number; scales?: number };
export type Text = { words: string[]; ids: number[] };
export type Manifest = { file: string; version: string; bytes: number; heads: number; vocab: string[]; tensors: Record<string, Place>; places: string[]; before: Record<string, Text>; after: Record<string, Text> };
export type Rule = 'recent' | 'surprise' | 'hint' | 'everything'; // hint: surprise, and it is told which tokens to hold on to

type Vector = Float32Array;
/** What the cache keeps of one token: where it stood in the text, how surprising it was, and a key and a value from each layer. */
export type Kept = { at: number; surprise: number; keys: Vector[]; values: Vector[] };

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

function softmax(x: Vector) {
  const top = x.reduce((a, b) => Math.max(a, b), -Infinity), powers = x.map(value => Math.exp(value - top)), sum = powers.reduce((a, b) => a + b, 0);
  return powers.map(value => value / sum);
}

export function load({ tensors, heads, bytes }: Manifest, file: ArrayBuffer) {
  if (file.byteLength !== bytes) throw new Error(`The weights have ${file.byteLength} bytes, not ${bytes}.`);
  const weights = Object.fromEntries(Object.entries(tensors).map(([name, { shape, at, scales }]) => {
    if (scales === undefined) return [name, { shape, data: new Float32Array(file, at, shape[0]) }];
    const [rows, cols] = shape, small = new Int8Array(file, at, rows * cols), scale = new Float32Array(file, scales, rows);
    return [name, { shape, data: Float32Array.from(small, (value, i) => value * scale[Math.floor(i / cols)]) }];
  }));
  const width = weights['word.weight'].shape[1], size = width / heads, layers = Object.keys(weights).filter(name => name.endsWith('qkv.weight')).length;
  const speeds = Array.from({ length: size / 2 }, (_, i) => 1000 ** ((-2 * i) / size)), angles: { cos: number[]; sin: number[] }[] = [];

  const linear = (name: string, x: Vector) => {
    const { shape: [rows, cols], data } = weights[`${name}.weight`], extra = weights[`${name}.bias`]?.data, out = new Float32Array(rows);
    for (let row = 0, i = 0; row < rows; row++) {
      let sum = extra ? extra[row] : 0;
      for (let col = 0; col < cols; col++) sum += data[i++] * x[col];
      out[row] = sum;
    }
    return out;
  };
  const norm = (i: number, x: Vector) => {
    const scale = weights[`norms.${i}.weight`].data, size = Math.sqrt(x.reduce((sum, value) => sum + value * value, 0) / x.length + 1.1920929e-7);
    return x.map((value, i) => (value / size) * scale[i]);
  };
  const add = (a: Vector, b: Vector) => a.map((value, i) => value + b[i]);
  /** RoPE: turns each head's numbers by an angle that says where the token stands. */
  const turn = (x: Vector, place: number) => {
    const { cos, sin } = (angles[place] ??= { cos: speeds.map(speed => Math.cos(place * speed)), sin: speeds.map(speed => Math.sin(place * speed)) }), out = new Float32Array(width);
    for (let from = 0; from < width; from += size) for (let i = 0; i < size / 2; i++) {
      const a = x[from + i], b = x[from + i + size / 2];
      out[from + i] = a * cos[i] - b * sin[i];
      out[from + i + size / 2] = b * cos[i] + a * sin[i];
    }
    return out;
  };

  /** Reads one token with what is in the cache in front of it. Returns its own keys and values, and its last list of numbers. */
  function step(token: number, cache: readonly Kept[]) {
    let x: Vector = weights['word.weight'].data.slice(token * width, (token + 1) * width);
    const keys: Vector[] = [], values: Vector[] = [];
    for (let layer = 0; layer < layers; layer++) {
      const all = linear(`attn.${layer}.qkv`, norm(2 * layer, x)), part = (i: number) => all.slice(i * width, (i + 1) * width);
      const key = part(1), value = part(2), here = cache.length, query = turn(part(0), here), found = new Float32Array(width);
      // kept tokens close ranks, so their places count from 0 without gaps
      const turned = [...cache.map((kept, i) => turn(kept.keys[layer], i)), turn(key, here)], held = [...cache.map(kept => kept.values[layer]), value];
      for (let from = 0; from < width; from += size) {
        const look = softmax(Float32Array.from(turned, other => { let sum = 0; for (let i = from; i < from + size; i++) sum += query[i] * other[i]; return sum / Math.sqrt(size); }));
        for (let i = from; i < from + size; i++) { let sum = 0; for (let t = 0; t < held.length; t++) sum += look[t] * held[t][i]; found[i] = sum; }
      }
      x = add(x, linear(`attn.${layer}.o`, found));
      x = add(x, linear(`mlp.${layer}.2`, linear(`mlp.${layer}.0`, norm(2 * layer + 1, x)).map(gelu)));
      keys.push(key);
      values.push(value);
    }
    return { x, keys, values };
  }
  const scores = (x: Vector) => linear('word', norm(2 * layers, x));

  /** Reads a text token by token under a rule. Returns what is in the cache after each token. */
  function read(ids: number[], rule: Rule, slots: number, hint: readonly number[] = []) {
    const picks = rule === 'surprise' || rule === 'hint';
    let cache: Kept[] = [], guess: Vector | undefined;
    return ids.map((token, at) => {
      const { x, keys, values } = step(token, cache), surprise = (guess ? -Math.log(softmax(guess)[token]) : 0) + (rule === 'hint' && hint.includes(token) ? 10 : 0);
      if (picks) guess = scores(x);
      cache = [...cache, { at, surprise, keys, values }];
      if (rule !== 'everything' && cache.length > slots) {
        let go = 0;
        if (picks) {
          // the newer half is safe, and so are the first two; of the others, the dullest passage of five loses a token
          const dull = (i: number) => { const near = cache.slice(Math.max(0, i - 2), i + 3); return near.reduce((sum, kept) => sum + kept.surprise, 0) / near.length; };
          go = 2;
          for (let i = 3; i < cache.length - slots / 2; i++) if (dull(i) < dull(go)) go = i;
        }
        cache = cache.filter((_, i) => i !== go);
      }
      return cache;
    });
  }

  /** Writes the next `count` tokens after a question. The cache stays as it was. */
  function answer(question: number[], cache: readonly Kept[], count: number) {
    const own = [...cache], said: number[] = [];
    let next = 0;
    for (let i = 0; i < question.length + count - 1; i++) {
      const token = question[i] ?? next, { x, keys, values } = step(token, own);
      own.push({ at: -1, surprise: 0, keys, values });
      if (i < question.length - 1) continue;
      const score = scores(x);
      next = score.indexOf(score.reduce((a, b) => Math.max(a, b), -Infinity));
      said.push(next);
    }
    return said;
  }
  return { read, answer };
}
