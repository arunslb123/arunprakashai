// The tiny model of the forecast post: 749 weights that know 36 facts about twelve cities. It answers, works out its gradients
// and learns with Adam, here in the browser. The weights come from the first model of the small notebook,
// public/notebooks/forecast-own-learning-small.ipynb, rounded to five decimals. The sums are the same as in PyTorch.
import data from './tiny.json';

export type Fact = readonly [city: number, ask: number, answer: number];
export const ANSWERS = data.answers, CITIES = data.cities.map(([name]) => name as string);
export const FACTS: Fact[] = data.cities.flatMap(([, row], city) => (row as number[]).map((answer, ask) => [city, ask, answer] as const));

const D = 8, IN = 2 * D, WIDE = 16, OUT = ANSWERS.length;
// Where each table starts in the one long list of weights.
const ASK = CITIES.length * D, MIX = ASK + 3 * D, MIX_BIAS = MIX + WIDE * IN, LAST = MIX_BIAS + WIDE, LAST_BIAS = LAST + OUT * WIDE;
export const START = Float64Array.from(data.weights);

/** The log-probability of every answer to a question about a city, with what is needed to work out the gradient. */
function run(w: Float64Array, city: number, ask: number) {
  const x = Array.from({ length: IN }, (_, i) => (i < D ? w[city * D + i] : w[ASK + ask * D + i - D]));
  const h = Array.from({ length: WIDE }, (_, j) => Math.tanh(x.reduce((sum, value, i) => sum + value * w[MIX + j * IN + i], w[MIX_BIAS + j])));
  const z = Array.from({ length: OUT }, (_, k) => h.reduce((sum, value, j) => sum + value * w[LAST + k * WIDE + j], w[LAST_BIAS + k]));
  const top = Math.max(...z), total = Math.log(z.reduce((sum, value) => sum + Math.exp(value - top), 0)) + top;
  return { x, h, logs: z.map(value => value - total) };
}

/** What the model says to all 36 questions: its first guess, and the log-probability of the right answer. */
export const ask = (w: Float64Array) => FACTS.map(([city, question, answer]) => {
  const { logs } = run(w, city, question);
  return { says: logs.indexOf(Math.max(...logs)), right: logs[answer] };
});
/** The chance the model gives one answer, and its first guess to that question. */
export function chance(w: Float64Array, [city, question, answer]: Fact) {
  const { logs } = run(w, city, question);
  return { says: logs.indexOf(Math.max(...logs)), chance: Math.exp(logs[answer]) };
}

/** The gradient: one push for each weight, towards making this fact more likely. */
export function pushes(w: Float64Array, [city, question, answer]: Fact) {
  const { x, h, logs } = run(w, city, question), g = new Float64Array(w.length);
  const dz = logs.map((value, k) => Number(k === answer) - Math.exp(value));
  const du = h.map((value, j) => dz.reduce((sum, push, k) => sum + push * w[LAST + k * WIDE + j], 0) * (1 - value * value));
  dz.forEach((push, k) => { g[LAST_BIAS + k] = push; h.forEach((value, j) => { g[LAST + k * WIDE + j] = push * value; }); });
  du.forEach((push, j) => { g[MIX_BIAS + j] = push; x.forEach((value, i) => { g[MIX + j * IN + i] = push * value; }); });
  for (let i = 0; i < IN; i++) g[i < D ? city * D + i : ASK + question * D + i - D] = du.reduce((sum, push, j) => sum + push * w[MIX + j * IN + i], 0);
  return g;
}

/** Eight steps of Adam on one sentence. Returns the new weights and leaves the old ones alone. */
export function teach(start: Float64Array, sentence: Fact, rate: number, steps = 8) {
  const w = start.slice(), m = new Float64Array(w.length), v = new Float64Array(w.length);
  for (let t = 1; t <= steps; t++) {
    const g = pushes(w, sentence);
    for (let i = 0; i < w.length; i++) {
      m[i] = 0.9 * m[i] + 0.1 * g[i];
      v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
      w[i] += (rate * (m[i] / (1 - 0.9 ** t))) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8);
    }
  }
  return w;
}

/** How well two orders match: 1 for the same order, 0 for no relation, -1 for the order turned round. */
export function score(a: number[], b: number[]) {
  const places = (values: number[]) => { const out: number[] = []; values.map((_, i) => i).sort((i, j) => values[i] - values[j]).forEach((i, place) => { out[i] = place; }); return out; };
  const [p, q] = [places(a), places(b)], n = a.length;
  return 1 - (2 * p.reduce((sum, place, i) => sum + (place - q[i]) ** 2, 0)) / ((n * (n * n - 1)) / 3);
}

const WANTS = FACTS.map(fact => pushes(START, fact));
/** The forecast: how far eight steps would move the log-probability of each fact, if nothing bent on the way. */
export function forecast(sentence: Fact, rate: number, steps = 8) {
  const signs = pushes(START, sentence).map(Math.sign);
  return WANTS.map(wants => rate * steps * wants.reduce((sum, push, i) => sum + push * signs[i], 0));
}
