import { draw, setup } from './process.js';

export const canvas = document.getElementById('canvas');
export const ctx = canvas.getContext('2d');
export const imageData = ctx.createImageData(canvas.width, canvas.height);
let running = true;

export function setPixel(x, y, r, g, b) {
  if (x < 0 || x >= canvas.width || y < 0 || y >= canvas.height) return;

  const index = (y * canvas.width + x) * 4;

  imageData.data[index] = r; // Red
  imageData.data[index + 1] = g; // Green
  imageData.data[index + 2] = b; // Blue
  imageData.data[index + 3] = 255;
}

window.runningTogglePressed = function (checked) {
  running = checked;
  if (running) {
    requestAnimationFrame(loop);
  }
};

function loop() {
  if (running) {
    draw();
    requestAnimationFrame(loop);
  }
}

await setup();
requestAnimationFrame(loop);
