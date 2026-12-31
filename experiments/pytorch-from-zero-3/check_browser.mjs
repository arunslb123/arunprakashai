// Runs the networks from the public files with the arithmetic that the page uses, and compares with fixtures.json.
//   node check_browser.mjs        (Node 22.18 or newer, which reads TypeScript)
import { readFileSync } from 'node:fs';
import { look, plain, read } from '../../src/scripts/torch3/net.ts';

const here = new URL('.', import.meta.url), files = new URL('../../public/data/pytorch/', here);
const load = name => {
  const { tensors } = JSON.parse(readFileSync(new URL(`${name}.json`, files))), bytes = readFileSync(new URL(`${name}.bin`, files));
  const whole = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
  return Object.fromEntries(Object.entries(tensors).map(([key, { shape, at, scale }]) => {
    const size = shape.reduce((a, b) => a * b, 1);
    return [key, { shape, data: Float32Array.from(whole.subarray(at, at + size), v => v * scale) }];
  }));
};
const fixtures = JSON.parse(readFileSync(new URL('fixtures.json', here)));
const off = (a, b) => {
  if (a.length !== b.length) throw new Error(`${a.length} numbers, not ${b.length}`);
  return Math.max(...Array.from(a, (v, i) => Math.abs(v - b[i])));
};
const picture = text => Float32Array.from({ length: 784 }, (_, i) => parseInt(text.slice(2 * i, 2 * i + 2), 16) / 255);

const cnn = load('digits-cnn'), flat = load('digits-plain26'), towns = load('towns-gru');
let worst = 0;
const tell = (what, distance) => { worst = Math.max(worst, distance); console.log(what.padEnd(34), distance.toExponential(1)); };
for (const t of fixtures['digits-cnn']) {
  const seen = look(cnn, picture(t.pixels));
  tell(`digit ${t.place}, filters, shares`, off(seen.shares, t.shares));
  if (t.maps_after_the_first_relu) tell(`digit ${t.place}, the first 16 maps`, off(seen.first.data, t.maps_after_the_first_relu));
}
for (const t of fixtures['digits-plain26']) tell(`digit ${t.place}, plain, shares`, off(plain(flat, picture(t.pixels)), t.shares));
for (const t of fixtures['towns-gru']) tell(`${t.name}, shares`, off(read(towns, t.ids).flat(), t.shares.flat()));
console.log(worst < 0.0005 ? 'the same to three decimals' : 'NOT the same');
process.exit(worst < 0.0005 ? 0 : 1);
