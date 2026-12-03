import { jsonToNetwork, NeuralNetwork } from './network.js';
import { canvas, ctx, imageData, setPixel } from './canvas.js';

let network;

export async function setup() {
  network = await jsonToNetwork('./weights.json');
}

export function draw() {
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      let rgb = network.process([x / canvas.width, y / canvas.height]);

      setPixel(x, y, rgb[0] * 255, rgb[1] * 255, rgb[2] * 255);
    }
  }

  ctx.putImageData(imageData, 0, 0);
}
