function draw() {
    for (let y = 0; y < canvas.height; y++) {
      for (let x = 0; x < canvas.width; x++) {
        const r = Math.floor(Math.random() * 256);
        const g = Math.floor(Math.random() * 256);
        const b = Math.floor(Math.random() * 256);
  
        set_pixel(x, y, r, g, b);
      }
    }
  
    ctx.putImageData(imageData, 0, 0);
  }
  