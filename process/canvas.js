export const canvas = document.getElementById('canvas');
export const ctx = canvas.getContext('2d');
export const imageData = ctx.createImageData(canvas.width, canvas.height);

export function setPixel(x, y, r, g, b) {
  if (x < 0 || x >= canvas.width || y < 0 || y >= canvas.height) return;

  const index = (y * canvas.width + x) * 4;
  imageData.data[index] = r;
  imageData.data[index + 1] = g;
  imageData.data[index + 2] = b;
  imageData.data[index + 3] = 255;
}
