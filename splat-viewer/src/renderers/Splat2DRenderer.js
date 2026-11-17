export class Splat2DRenderer {
  constructor(container) {
    this.container = container;
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d");

    container.appendChild(this.canvas);
    this.gaussians = [];
    this.resize();
  }

  resize() {
    const w = Math.max(this.container.clientWidth, 1);
    const h = Math.max(this.container.clientHeight, 1);
    const dpr = Math.min(window.devicePixelRatio, 2);

    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  loadGaussians(gaussians) {
    this.gaussians = gaussians;
    this.render();
  }

  loadDemo() {
    const gaussians = [];

    for (let i = 0; i < 160; i++) {
      const angle = (i / 160) * Math.PI * 8;
      const radius = 0.03 + i / 240;

      gaussians.push({
        x: 0.5 + Math.cos(angle) * radius,
        y: 0.5 + Math.sin(angle) * radius,
        sx: 0.018 + (i % 4) * 0.004,
        sy: 0.035,
        rotation: angle,
        color: [
          0.2 + i / 240,
          0.4,
          1 - i / 200,
        ],
        opacity: 0.65,
      });
    }

    this.loadGaussians(gaussians);
  }

  render() {
    const ctx = this.ctx;
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    const unit = Math.min(w, h);

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#111318";
    ctx.fillRect(0, 0, w, h);

    for (const g of this.gaussians) {
      const x = g.x * w;
      const y = g.y * h;
      const sx = Math.max(g.sx * unit, 0.1);
      const sy = Math.max(g.sy * unit, 0.1);

      const [r, green, b] = g.color.map(
        c => Math.round(Math.max(0, Math.min(1, c)) * 255)
      );

      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(g.rotation || 0);
      ctx.scale(sx, sy);

      const gradient = ctx.createRadialGradient(
        0, 0, 0, 0, 0, 3
      );

      const opacity = g.opacity ?? 1;

      gradient.addColorStop(
        0, `rgba(${r},${green},${b},${opacity})`
      );
      gradient.addColorStop(
        0.5, `rgba(${r},${green},${b},${opacity * 0.6})`
      );
      gradient.addColorStop(
        1, `rgba(${r},${green},${b},0)`
      );

      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.arc(0, 0, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  dispose() {
    this.canvas.remove();
  }
}