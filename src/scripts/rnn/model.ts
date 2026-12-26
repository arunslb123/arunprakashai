// The models of the post, run in the browser one token at a time. Each step is the same sums as in the notebook:
// `Window`, `Fast` (the RNN and the LSTM), `LSTMAttn` and `GPT`. The weights keep the names PyTorch gave them.

/** Where one tensor is in the .bin file, in bytes. A table of weights is stored as int8 with one float32 scale per row, a list as float32. */
export type Place = { shape: number[]; at: number; scales?: number };
export type Kind = 'window' | 'rnn' | 'lstm' | 'lstm+attention' | 'transformer' | 'looped';
/** `view` says which layer and heads the figure shows, for the models that have attention. */
export type Spec = { kind: Kind; file: string; version: string; bytes: number; heads?: number; view?: { layer: number; heads: number[] }; tensors: Record<string, Place> };

/** What a model gives back for one token: a score for each entry of the vocabulary, and how its attention was shared over the tape, as `looks[layer][head][place]`. */
export type Step = { scores: Float32Array; looks: Float32Array[][] };
/** Starts a new tape. What comes back takes the tokens of that tape one by one and keeps the note, or the keys and values, in between. A looped model sends each token through its block `passes` times. */
export type Brain = (passes?: number) => (token: number) => Step;

type Vector = Float32Array;
type Tensor = { shape: number[]; data: Vector };

/** Turns the int8 numbers of a file back into weights. */
function unpack(spec: Spec, file: ArrayBuffer): Record<string, Tensor> {
  if (file.byteLength !== spec.bytes) throw new Error(`${spec.file} has ${file.byteLength} bytes, not ${spec.bytes}.`);
  return Object.fromEntries(Object.entries(spec.tensors).map(([name, { shape, at, scales }]) => {
    if (scales === undefined) return [name, { shape, data: new Float32Array(file, at, shape[0]) }];
    const [rows, cols] = shape, small = new Int8Array(file, at, rows * cols), scale = new Float32Array(file, scales, rows);
    return [name, { shape, data: Float32Array.from(small, (value, i) => value * scale[Math.floor(i / cols)]) }];
  }));
}

const tanh = (x: Vector) => x.map(Math.tanh);
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const add = (a: Vector, b: Vector) => a.map((value, i) => value + b[i]);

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

/** Attention that keeps the keys and values of the tokens before, so that a new token is one step. */
function lookBack(heads: number) {
  const keys: Vector[] = [], values: Vector[] = [];
  return (query: Vector, key: Vector, value: Vector) => {
    keys.push(key);
    values.push(value);
    const size = query.length / heads, found = new Float32Array(query.length), looks: Vector[] = [];
    for (let from = 0; from < query.length; from += size) {
      const match = (other: Vector) => { let sum = 0; for (let i = from; i < from + size; i++) sum += query[i] * other[i]; return sum / Math.sqrt(size); };
      const look = softmax(Float32Array.from(keys, match));
      for (let i = from; i < from + size; i++) { let sum = 0; for (let t = 0; t < values.length; t++) sum += look[t] * values[t][i]; found[i] = sum; }
      looks.push(look);
    }
    return { found, looks };
  };
}

export function load(spec: Spec, file: ArrayBuffer): Brain {
  const weights = unpack(spec, file), width = weights['emb.weight'].shape[1];
  /** A linear layer: the table times x, plus the bias if the layer has one. */
  const linear = (name: string, x: Vector, weight = `${name}.weight`, bias = `${name}.bias`) => {
    const { shape: [rows, cols], data } = weights[weight], extra = weights[bias]?.data, out = new Float32Array(rows);
    for (let row = 0, i = 0; row < rows; row++) {
      let sum = extra ? extra[row] : 0;
      for (let col = 0; col < cols; col++) sum += data[i++] * x[col];
      out[row] = sum;
    }
    return out;
  };
  const layerNorm = (name: string, x: Vector) => {
    const scale = weights[`${name}.weight`].data, shift = weights[`${name}.bias`].data;
    let mean = 0, spread = 0;
    for (const value of x) mean += value / x.length;
    for (const value of x) spread += (value - mean) ** 2 / x.length;
    return x.map((value, i) => ((value - mean) / Math.sqrt(spread + 1e-5)) * scale[i] + shift[i]);
  };
  const row = (name: string, i: number) => weights[name].data.subarray(i * width, (i + 1) * width);

  /** One step of nn.RNN or nn.LSTM, with the note it keeps. */
  const recurrent = (name: string, gated: boolean) => {
    let h: Vector = new Float32Array(width), c: Vector = new Float32Array(width);
    return (x: Vector) => {
      const mixed = add(linear(name, x, `${name}.weight_ih_l0`, `${name}.bias_ih_l0`), linear(name, h, `${name}.weight_hh_l0`, `${name}.bias_hh_l0`));
      if (!gated) return (h = tanh(mixed));
      const gate = (k: number, i: number) => sigmoid(mixed[k * width + i]); // 0 adds, 1 keeps, 3 shows
      c = c.map((value, i) => gate(1, i) * value + gate(0, i) * Math.tanh(mixed[2 * width + i]));
      return (h = c.map((value, i) => gate(3, i) * Math.tanh(value)));
    };
  };

  type Body = (x: Vector) => { x: Vector; looks: Vector[][] };
  /** Blocks that look back and think, one after the other. A block that comes twice still needs keys and values for each time. */
  const transformer = (names: string[]): Body => {
    const blocks = names.map(name => ({ name, look: lookBack(spec.heads!) }));
    let place = 0;
    return x => {
      x = add(x, row('body.pos.weight', place++));
      const all = blocks.map(({ name, look }) => {
        const qkv = linear(`${name}.attn.qkv`, layerNorm(`${name}.n1`, x)), part = (i: number) => qkv.subarray(i * width, (i + 1) * width);
        const { found, looks } = look(part(0), part(1), part(2));
        x = add(x, linear(`${name}.attn.o`, found));
        x = add(x, linear(`${name}.mlp.2`, linear(`${name}.mlp.0`, layerNorm(`${name}.n2`, x)).map(gelu)));
        return looks;
      });
      return { x: layerNorm('body.norm', x), looks: all };
    };
  };
  const bodies: Record<Kind, (passes: number) => Body> = {
    window() {
      const k = weights['body.net.0.weight'].shape[1] / width, recent: Vector[] = Array.from({ length: k }, () => new Float32Array(width));
      return x => {
        recent.push(x);
        recent.shift();
        const side = Float32Array.from({ length: k * width }, (_, i) => recent[i % k][Math.floor(i / k)]); // the order unfold() leaves them in
        return { x: linear('body.net.2', linear('body.net.0', side).map(gelu)), looks: [] };
      };
    },
    rnn() { const step = recurrent('body.r', false); return x => ({ x: step(x), looks: [] }); },
    lstm() { const step = recurrent('body.r', true); return x => ({ x: step(x), looks: [] }); },
    'lstm+attention'() {
      const step = recurrent('body.lstm', true), look = lookBack(1);
      return x => {
        const h = step(x), { found, looks } = look(linear('body.q', h), linear('body.k', h), linear('body.v', h));
        return { x: add(h, linear('body.o', found)), looks: [looks] };
      };
    },
    transformer() {
      const names: string[] = [];
      while (weights[`body.blocks.${names.length}.n1.weight`]) names.push(`body.blocks.${names.length}`);
      return transformer(names);
    },
    looped: passes => transformer(Array(passes).fill('body.blocks.0')),
  };

  return (passes = 1) => {
    const body = bodies[spec.kind](passes);
    return token => {
      const { x, looks } = body(row('emb.weight', token));
      return { scores: linear('out', x), looks };
    };
  };
}

/** Reads the question, then writes: each time the word with the highest score, until `stop` or `limit` words. */
export function write(brain: Brain, question: number[], stop: number, limit: number, passes?: number) {
  const step = brain(passes), words: (Step & { token: number })[] = [];
  let last!: Step;
  for (const token of question) last = step(token);
  while (words.length < limit) {
    const token = last.scores.indexOf(last.scores.reduce((a, b) => Math.max(a, b), -Infinity));
    words.push({ token, ...last });
    if (token === stop) break;
    last = step(token);
  }
  return words;
}
