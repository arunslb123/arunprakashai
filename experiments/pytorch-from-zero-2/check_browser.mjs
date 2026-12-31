// Runs the network from the two public files and compares it with fixtures.json.
//   node check_browser.mjs
import { readFileSync } from 'node:fs';
const here = new URL('.', import.meta.url);
const files = new URL('../../public/data/pytorch/', here);
const { layers } = JSON.parse(readFileSync(new URL('digits-plain.json', files)));
const bytes = readFileSync(new URL('digits-plain.bin', files));
const whole = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
const { tests } = JSON.parse(readFileSync(new URL('fixtures.json', here)));

function scores(x) {
  for (const { rows, columns, start, scale, bias, bend } of layers) {
    const out = [];
    for (let r = 0; r < rows; r++) {
      let sum = 0;
      for (let c = 0; c < columns; c++) sum += whole[start + r * columns + c] * x[c];
      sum = sum * scale[r] + bias[r];
      out.push(bend === 'relu' ? Math.max(0, sum) : sum);
    }
    x = out;
  }
  return x;
}

let furthest = 0;
for (const t of tests) {
  const x = Array.from({ length: 784 }, (_, i) => parseInt(t.pixels.slice(2 * i, 2 * i + 2), 16) / 255);
  const s = scores(x);
  furthest = Math.max(furthest, ...s.map((v, i) => Math.abs(v - t.scores[i])));
  console.log(`test digit ${t.index} is ${t.digit}, says ${s.indexOf(Math.max(...s))}`);
}
console.log('largest difference of a score:', furthest);
