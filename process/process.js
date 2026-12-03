import { canvas, ctx, imageData, setPixel } from './canvas.js';
import { jsonToNetwork } from '../cereweb.js';

let network;

export async function setup() {
  network = await jsonToNetwork('../weights.json');
}

export function draw() {
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      const nx = (x / canvas.width) * 2 - 1;
      const ny = (y / canvas.height) * 2 - 1;
      const r = Math.hypot(nx, ny);

      const [red, green, blue] = network.process([nx, ny, r]);
      setPixel(x, y, red * 255, green * 255, blue * 255);
    }
  }

  ctx.putImageData(imageData, 0, 0);
}

window.draw = draw;
await setup();
draw();
