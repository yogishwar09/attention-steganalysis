/* Minimal SVG charts for StegoScope (no external libraries: the app works offline).
 * Colours come from CSS custom properties so light/dark themes apply automatically.
 * Every chart has a hover layer (crosshair + tooltip for lines, per-mark for bars). */
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const W = 620;
  const M = { t: 12, r: 16, b: 40, l: 46 };
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const fmt2 = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(3));
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function ticks(min, max, n = 5) {
    const step = (max - min) / n;
    const mag = Math.pow(10, Math.floor(Math.log10(step)));
    const nice = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step) || step;
    const out = [];
    for (let v = Math.ceil(min / nice) * nice; v <= max + 1e-9; v += nice) out.push(+v.toFixed(10));
    return out;
  }

  function frame(container, height, x, y) {
    container.innerHTML = '';
    container.classList.add('chart');
    const H = height;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }, container);
    const sx = (v) => M.l + ((v - x.min) / (x.max - x.min)) * (W - M.l - M.r);
    const sy = (v) => H - M.b - ((v - y.min) / (y.max - y.min)) * (H - M.t - M.b);
    const grid = el('g', { class: 'grid' }, svg);
    const axis = el('g', { class: 'axis' }, svg);
    for (const t of y.ticks || ticks(y.min, y.max)) {
      el('line', { x1: M.l, x2: W - M.r, y1: sy(t), y2: sy(t) }, grid);
      const tx = el('text', { x: M.l - 8, y: sy(t) + 4, 'text-anchor': 'end' }, axis);
      tx.textContent = (y.fmt || fmt2)(t);
    }
    for (const t of x.ticks || ticks(x.min, x.max)) {
      const tx = el('text', { x: sx(t), y: H - M.b + 16, 'text-anchor': 'middle' }, axis);
      tx.textContent = (x.fmt || fmt2)(t);
    }
    el('line', { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b }, axis);
    if (x.label) { const t = el('text', { x: (M.l + W - M.r) / 2, y: H - 6, 'text-anchor': 'middle', class: 'axis-label' }, svg); t.textContent = x.label; }
    if (y.label) { const t = el('text', { x: 12, y: (M.t + H - M.b) / 2, 'text-anchor': 'middle', class: 'axis-label', transform: `rotate(-90 12 ${(M.t + H - M.b) / 2})` }, svg); t.textContent = y.label; }
    const tip = document.createElement('div');
    tip.className = 'tooltip';
    container.appendChild(tip);
    return { svg, sx, sy, H, tip };
  }

  function placeTip(container, svg, tip, px, py) {
    const r = svg.getBoundingClientRect();
    const k = r.width / W;
    tip.style.display = 'block';
    let left = px * k + 12;
    if (left + tip.offsetWidth > r.width) left = px * k - tip.offsetWidth - 12;
    tip.style.left = Math.max(0, left) + 'px';
    tip.style.top = Math.max(0, py * k - tip.offsetHeight / 2) + 'px';
  }

  function legend(container, series) {
    if (series.length < 2) return;
    const d = document.createElement('div');
    d.className = 'legend';
    d.innerHTML = series.map((s) => `<span><i class="${s.dash ? 'dash' : ''}" style="background:${s.color}"></i>${esc(s.name)}</span>`).join('');
    container.prepend(d);
  }

  /* Line chart. series: [{name, color, points:[[x,y]], dash}], interp: 'linear' | 'step-max' (ROC). */
  function line(container, { series, x, y, height = 300, refs = [], interp = 'linear', snapX = false, title = '' }) {
    const { svg, sx, sy, H, tip } = frame(container, height, x, y);
    if (title) svg.setAttribute('aria-label', title);
    for (const r of refs) {
      if (r.diag) el('line', { class: 'ref', x1: sx(x.min), y1: sy(y.min), x2: sx(x.max), y2: sy(y.max) }, svg);
      if (r.y !== undefined) el('line', { class: 'ref', x1: M.l, x2: W - M.r, y1: sy(r.y), y2: sy(r.y) }, svg);
    }
    for (const s of series) {
      const d = s.points.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join('');
      el('path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
        'stroke-dasharray': s.dash ? '5 4' : 'none' }, svg);
      if (s.markers) for (const p of s.points) el('circle', { cx: sx(p[0]), cy: sy(p[1]), r: 3, fill: s.color, stroke: 'var(--panel)', 'stroke-width': 2 }, svg);
    }
    legend(container, series);
    const hover = el('g', { style: 'display:none' }, svg);
    const vline = el('line', { y1: M.t, y2: H - M.b, stroke: 'var(--muted)', 'stroke-width': 1 }, hover);
    const dots = series.map((s) => el('circle', { r: 4.5, fill: s.color, stroke: 'var(--panel)', 'stroke-width': 2 }, hover));
    const valueAt = (s, xv) => {
      const pts = s.points;
      if (interp === 'step-max') { let best = pts[0][1]; for (const p of pts) if (p[0] <= xv + 1e-12) best = Math.max(best, p[1]); return best; }
      for (let i = 1; i < pts.length; i++) {
        if (pts[i][0] >= xv) { const [x0, y0] = pts[i - 1], [x1, y1] = pts[i]; return x1 === x0 ? y1 : y0 + ((xv - x0) / (x1 - x0)) * (y1 - y0); }
      }
      return pts[pts.length - 1][1];
    };
    const hit = el('rect', { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, fill: 'transparent' }, svg);
    hit.addEventListener('mousemove', (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * W;
      let xv = x.min + ((px - M.l) / (W - M.l - M.r)) * (x.max - x.min);
      xv = Math.min(x.max, Math.max(x.min, snapX ? Math.round(xv) : xv));
      hover.style.display = '';
      vline.setAttribute('x1', sx(xv)); vline.setAttribute('x2', sx(xv));
      const vals = series.map((s) => valueAt(s, xv));
      vals.forEach((v, i) => { dots[i].setAttribute('cx', sx(xv)); dots[i].setAttribute('cy', sy(v)); });
      tip.innerHTML = `<div class="t">${esc(x.name || x.label || 'x')} ${(x.fmt || fmt2)(xv)}</div>` +
        series.map((s, i) => `<div class="r"><span><i class="sw" style="background:${s.color}"></i>${esc(s.name)}</span><span>${(y.fmtTip || fmt2)(vals[i])}</span></div>`).join('');
      placeTip(container, svg, tip, sx(xv), sy(vals[0]));
    });
    hit.addEventListener('mouseleave', () => { hover.style.display = 'none'; tip.style.display = 'none'; });
  }

  /* Vertical bars. bars: [{label, value, color, tip}] (single series) or stacked groups via stack: [{name,color,values}] */
  function bars(container, { labels, stack, y, height = 220, refs = [], xLabel = '', tipTitle = (i) => labels[i], gap = 2, barWidth = 0 }) {
    const x = { min: 0, max: labels.length, ticks: [], label: xLabel };
    const { svg, sx, sy, H, tip } = frame(container, height, x, y);
    const bw = (W - M.l - M.r) / labels.length;
    const maxBar = barWidth || Math.min(28, bw * 0.6);
    const every = Math.ceil(labels.length / 10);
    labels.forEach((l, i) => {
      if (i % every) return;
      const t = el('text', { x: sx(i) + bw / 2, y: H - M.b + 16, 'text-anchor': 'middle', fill: 'var(--muted)', 'font-size': 11 }, svg);
      t.textContent = l;
    });
    const refLayer = () => {
      for (const r of refs) {
        if (r.y !== undefined) {
          el('line', { class: 'ref', x1: M.l, x2: W - M.r, y1: sy(r.y), y2: sy(r.y), 'stroke-width': 1.5 }, svg);
          if (r.label) { const t = el('text', { x: W - M.r, y: sy(r.y) - 5, 'text-anchor': 'end', fill: 'var(--ink-2)', 'font-size': 11 }, svg); t.textContent = r.label; }
        }
        if (r.x !== undefined) {
          const xx = M.l + r.x * (W - M.l - M.r);
          el('line', { class: 'ref', x1: xx, x2: xx, y1: M.t, y2: H - M.b, 'stroke-width': 1.5 }, svg);
          if (r.label) { const t = el('text', { x: xx + 4, y: M.t + 10, fill: 'var(--ink-2)', 'font-size': 11 }, svg); t.textContent = r.label; }
        }
      }
    };
    labels.forEach((_, i) => {
      let base = y.min;
      const g = el('g', {}, svg);
      for (const s of stack) {
        const v = s.values[i];
        if (!v) continue;
        const y0 = sy(base), y1 = sy(base + v);
        const h = Math.max(0, y0 - y1 - (base > y.min ? gap : 0));
        // 4px rounded data-end, square at the baseline.
        // Thin marks: at most 60% of the slot and 28px, centred.
        const w = Math.max(1, Math.min(maxBar, bw - gap)), x0 = sx(i) + (bw - w) / 2, rr = Math.min(4, w / 2, h);
        el('path', { d: `M${x0},${y1 + h}V${y1 + rr}Q${x0},${y1} ${x0 + rr},${y1}H${x0 + w - rr}Q${x0 + w},${y1} ${x0 + w},${y1 + rr}V${y1 + h}Z`, fill: s.color }, g);
        base += v;
      }
      const hit = el('rect', { x: sx(i), y: M.t, width: bw, height: H - M.t - M.b, fill: 'transparent' }, svg);
      hit.addEventListener('mousemove', () => {
        g.style.opacity = '0.8';
        tip.innerHTML = `<div class="t">${esc(tipTitle(i))}</div>` + stack.map((s) =>
          `<div class="r"><span><i class="sw" style="background:${s.color}"></i>${esc(s.name)}</span><span>${(y.fmtTip || fmt2)(s.values[i] || 0)}</span></div>`).join('');
        placeTip(container, svg, tip, sx(i) + bw, sy(stack.reduce((a, s) => a + (s.values[i] || 0), 0)) + 10);
      });
      hit.addEventListener('mouseleave', () => { g.style.opacity = ''; tip.style.display = 'none'; });
    });
    refLayer();
    legend(container, stack);
  }

  window.Charts = { line, bars, esc };
})();
