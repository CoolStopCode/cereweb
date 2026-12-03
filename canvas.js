const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const width = canvas.width;
const height = canvas.height;
const imageData = ctx.createImageData(canvas.width, canvas.height);
let running = true;

function set_pixel(x, y, r, g, b) {
  if (x < 0 || x >= canvas.width || y < 0 || y >= canvas.height) return;

  const index = (y * canvas.width + x) * 4;

  imageData.data[index] = r; // Red
  imageData.data[index + 1] = g; // Green
  imageData.data[index + 2] = b; // Blue
  imageData.data[index + 3] = 255;
}

function runningTogglePressed(checked) {
  running = checked;
  if (running) {
    requestAnimationFrame(loop);
  }
}

function loop() {
  if (running) {
    draw();
    requestAnimationFrame(loop);
  }
}

requestAnimationFrame(loop);
