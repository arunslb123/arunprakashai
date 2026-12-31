// Loads the weights of a trained network from public/data/pytorch: <name>.json says where each tensor is, its shape and its scale, and <name>.bin holds the numbers as whole numbers from −127 to 127.
// Both are written by experiments/pytorch-from-zero-3/browser.py.
import type { Weights } from './net';

type Place = { shape: number[]; at: number; scale: number };
const loaded = new Map<string, Promise<Weights>>();

async function fetchAll(name: string): Promise<Weights> {
  const [about, file] = await Promise.all(['json', 'bin'].map(async kind => {
    const response = await fetch(`/data/pytorch/${name}.${kind}`);
    if (!response.ok) throw new Error(`${name}.${kind}: ${response.status}`);
    return kind === 'json' ? response.json() : response.arrayBuffer();
  }));
  return Object.fromEntries(Object.entries(about.tensors as Record<string, Place>).map(([tensor, { shape, at, scale }]) => [tensor, { shape, data: Float32Array.from(new Int8Array(file, at, shape.reduce((a, b) => a * b, 1)), value => value * scale) }]));
}

/** The weights by the names that PyTorch gave them. Fetched once; after a failure the next try fetches again. */
export function load(name: string) {
  let weights = loaded.get(name);
  if (!weights) {
    weights = fetchAll(name);
    weights.catch(() => loaded.delete(name));
    loaded.set(name, weights);
  }
  return weights;
}

/** How many weights a network has. */
export const count = (weights: Weights) => Object.values(weights).reduce((sum, { data }) => sum + data.length, 0);
