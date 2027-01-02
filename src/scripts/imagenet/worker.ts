// Runs the network away from the page, so that the page stays smooth while it works.
import { scores, shares, unpack, type Net } from './net';

let net: Promise<Net> | undefined;
const load = async (from: string) => {
  const response = await fetch(from);
  if (!response.ok) throw new Error(`${from}: ${response.status}`);
  return unpack(await response.arrayBuffer());
};

/** The picture's dots (red, green, blue, see-through) as the numbers the network was trained on. `turned`: the mirror image. */
function scaled(dots: Uint8ClampedArray, side: number, turned: boolean) {
  const out = new Float32Array(3 * side * side), mean = [123.675, 116.28, 103.53], spread = [58.395, 57.12, 57.375];
  for (let c = 0; c < 3; c++)
    for (let row = 0; row < side; row++)
      for (let col = 0; col < side; col++) out[(c * side + row) * side + col] = (dots[(row * side + (turned ? side - 1 - col : col)) * 4 + c] - mean[c]) / spread[c];
  return out;
}

self.addEventListener('message', async ({ data }: MessageEvent<{ id: number; from: string; dots: Uint8ClampedArray; side: number }>) => {
  try {
    net ??= load(data.from);
    const ready = await net, start = performance.now();
    const [a, b] = [false, true].map(turned => shares(scores(ready, scaled(data.dots, data.side, turned), data.side)));
    const all = a.map((share, i) => (share + b[i]) / 2);
    const top = [...all.keys()].sort((i, j) => all[j] - all[i]).slice(0, 5).map(i => ({ name: ready.classes[i], share: all[i] }));
    self.postMessage({ id: data.id, top, time: performance.now() - start });
  } catch {
    net = undefined; // the next picture tries again
    self.postMessage({ id: data.id });
  }
});
