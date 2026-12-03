import { layersToNetwork, networkToJson } from '../cereweb.js';

// 1. Target pattern function mapping (x, y, r) -> [R, G, B]
function targetPattern(x, y, r) {
  const angle = Math.atan2(y, x);
  const red = 0.5 + 0.5 * Math.sin(r * 10 - angle * 3);
  const green = 0.5 + 0.5 * Math.cos(x * 8 + Math.sin(y * 8));
  const blue = 0.5 + 0.5 * Math.sin(r * 14 + angle * 2);
  return [red, green, blue];
}

// 2. Initialize network
const net = layersToNetwork([3, 128, 64, 32, 3]);

// 3. Train on random coordinates
const iterations = 150000;
const learningRate = 0.03;

console.log(`Training for ${iterations.toLocaleString()} steps...`);
for (let step = 0; step < iterations; step++) {
  const x = Math.random() * 2 - 1;
  const y = Math.random() * 2 - 1;
  const r = Math.hypot(x, y);
  const expectedRgb = targetPattern(x, y, r);
  net.train([x, y, r], expectedRgb, learningRate);

  if ((step + 1) % 30000 === 0) {
    console.log(`Progress: ${(((step + 1) / iterations) * 100).toFixed(0)}%`);
  }
}

// 4. Serialize and trigger browser download of weights.json
const jsonOutput = networkToJson(net);
const blob = new Blob([jsonOutput], { type: 'application/json' });
const url = URL.createObjectURL(blob);

const link = document.createElement('a');
link.href = url;
link.download = 'weights.json';
document.body.appendChild(link);
link.click();
document.body.removeChild(link);
URL.revokeObjectURL(url);

console.log(
  `Downloaded weights.json (${(jsonOutput.length / 1024).toFixed(1)} KB)`
);
