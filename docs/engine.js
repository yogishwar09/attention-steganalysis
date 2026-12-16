/* Image Steganalysis System: in-browser engine.
 *
 * Runs the whole pipeline on the visitor's device with ONNX Runtime Web, so the site
 * works on GitHub Pages with no server. It mirrors steganalysis/inference.py and
 * webapp/app.py: the same decoding (the browser's libjpeg-turbo gives the same pixels
 * as Pillow), the same network (exported by tools/export_onnx.py), the same Grad-CAM,
 * heatmaps, suspicious regions and forensic report.
 */
(function () {
  'use strict';
  const BASE = new URL('.', document.currentScript.src).href;
  const CLASSES = ['cover', 'stego'];
  const MAX_MB = 25;
  const MAX_PIXELS = 1_600_000; // larger images are analysed on a centred 1024x1024 crop
  const CROP = 1024;
  const REPORT_NOTE = "Heatmaps show the regions that influenced the model's prediction; they are not an exact " +
    'map of hidden bits. A CNN prediction is probabilistic evidence and should be corroborated.';
  const IJG_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];
  const ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63];

  let session = null, info = null, samples = null, loading = null;
  const results = new Map();

  class UserError extends Error {}

  /* ---------------- model ---------------- */
  function load() {
    if (loading) return loading;
    loading = (async () => {
      ort.env.wasm.wasmPaths = BASE + 'vendor/';
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      const [s, i] = await Promise.all([
        ort.InferenceSession.create(BASE + 'model/steganalysis.onnx', { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }),
        fetch(BASE + 'model/model_info.json').then((r) => r.json()),
      ]);
      session = s; info = i;
      return info;
    })();
    return loading;
  }

  async function listSamples() {
    if (!samples) {
      try { samples = await (await fetch(BASE + 'samples/samples.json')).json(); } catch (e) { samples = []; }
      samples.forEach((s) => { s.url = BASE + 'samples/' + s.file; s.name = s.file; });
    }
    return samples;
  }

  /* ---------------- image acquisition & decoding ---------------- */
  const isJPEGBytes = (b) => b.length > 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;

  function jpegQuality(b) {
    // Luminance quantisation table (id 0) from the DQT segments, IJG scaling (as Pillow + inference.py).
    let i = 2;
    while (i + 4 < b.length) {
      if (b[i] !== 0xff) { i++; continue; }
      const marker = b[i + 1];
      if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) { i += 2; continue; }
      if (marker === 0xda || marker === 0xd9) break;
      const len = (b[i + 2] << 8) | b[i + 3];
      if (marker === 0xdb) {
        let p = i + 4; const end = i + 2 + len;
        while (p < end) {
          const pq = b[p] >> 4, tq = b[p] & 15; p++;
          const n = 64 * (pq ? 2 : 1);
          if (tq === 0) {
            const natural = new Array(64);
            for (let k = 0; k < 64; k++) natural[ZIGZAG[k]] = pq ? (b[p + 2 * k] << 8) | b[p + 2 * k + 1] : b[p + k];
            let s = 0; for (let k = 0; k < 64; k++) s += natural[k] / IJG_LUMA[k] * 100;
            s /= 64;
            const q = s <= 100 ? (200 - s) / 2 : 5000 / s;
            return Math.round(Math.min(100, Math.max(1, q)));
          }
          p += n;
        }
      }
      i += 2 + len;
    }
    return null;
  }

  async function decode(bytes) {
    const blob = new Blob([bytes], { type: 'image/jpeg' });
    let bm;
    try {
      bm = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    } catch (e) {
      throw new UserError('This file could not be read as an image. Please upload a JPEG (.jpg) image.');
    }
    const fullW = bm.width, fullH = bm.height;
    let x0 = 0, y0 = 0, w = fullW, h = fullH, cropped = false;
    if (fullW * fullH > MAX_PIXELS) {
      // Crop on the 8x8 JPEG block grid so the DCT-domain stego signal is untouched (never resize).
      w = Math.min(CROP, fullW); h = Math.min(CROP, fullH);
      x0 = Math.floor((fullW - w) / 2 / 8) * 8; y0 = Math.floor((fullH - h) / 2 / 8) * 8;
      cropped = true;
    }
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bm, x0, y0, w, h, 0, 0, w, h);
    bm.close && bm.close();
    const rgba = ctx.getImageData(0, 0, w, h).data;
    return { rgba, w, h, fullW, fullH, x0, y0, cropped };
  }

  /* ---------------- maps & colour ---------------- */
  function norm01(a) {
    let lo = Infinity, hi = -Infinity;
    for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const out = new Float32Array(a.length), d = hi - lo + 1e-8;
    for (let i = 0; i < a.length; i++) out[i] = (a[i] - lo) / d;
    return out;
  }

  // Bilinear upsampling with align_corners=False (as torch.nn.functional.interpolate).
  function upsample(src, sh, sw, H, W) {
    const out = new Float32Array(H * W), sy = sh / H, sx = sw / W;
    const xi0 = new Int32Array(W), xi1 = new Int32Array(W), xl = new Float32Array(W);
    for (let x = 0; x < W; x++) {
      const fx = Math.max(0, (x + 0.5) * sx - 0.5), a = Math.min(Math.floor(fx), sw - 1);
      xi0[x] = a; xi1[x] = Math.min(a + 1, sw - 1); xl[x] = fx - a;
    }
    for (let y = 0; y < H; y++) {
      const fy = Math.max(0, (y + 0.5) * sy - 0.5), a = Math.min(Math.floor(fy), sh - 1);
      const b = Math.min(a + 1, sh - 1), ly = fy - a, r0 = a * sw, r1 = b * sw, o = y * W;
      for (let x = 0; x < W; x++) {
        const top = src[r0 + xi0[x]] * (1 - xl[x]) + src[r0 + xi1[x]] * xl[x];
        const bot = src[r1 + xi0[x]] * (1 - xl[x]) + src[r1 + xi1[x]] * xl[x];
        out[o + x] = top * (1 - ly) + bot * ly;
      }
    }
    return out;
  }

  // matplotlib "jet" (piecewise-linear segment data).
  function jet(v) {
    const r = v < 0.35 ? 0 : v < 0.66 ? (v - 0.35) / 0.31 : v < 0.89 ? 1 : 1 - 0.5 * (v - 0.89) / 0.11;
    const g = v < 0.125 ? 0 : v < 0.375 ? (v - 0.125) / 0.25 : v < 0.64 ? 1 : v < 0.91 ? 1 - (v - 0.64) / 0.27 : 0;
    const b = v < 0.11 ? 0.5 + 0.5 * v / 0.11 : v < 0.34 ? 1 : v < 0.65 ? 1 - (v - 0.34) / 0.31 : 0;
    return [r * 255, g * 255, b * 255];
  }
  // Turbo (Google's polynomial approximation).
  function turbo(x) {
    const r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
    const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
    const b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
    const c = (t) => Math.max(0, Math.min(255, t * 255));
    return [c(r), c(g), c(b)];
  }
  const gray = (v) => [v * 255, v * 255, v * 255];

  function toURL(w, h, fill) {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d'), img = ctx.createImageData(w, h);
    fill(img.data);
    ctx.putImageData(img, 0, 0);
    return c.toDataURL('image/png');
  }
  const mapURL = (m, w, h, cmap) => toURL(w, h, (d) => {
    for (let i = 0, j = 0; i < m.length; i++, j += 4) { const [r, g, b] = cmap(Math.min(1, Math.max(0, m[i]))); d[j] = r; d[j + 1] = g; d[j + 2] = b; d[j + 3] = 255; }
  });
  const rgbURL = (rgba, w, h) => toURL(w, h, (d) => { d.set(rgba); for (let j = 3; j < d.length; j += 4) d[j] = 255; });
  const overlayURL = (rgba, heat, w, h, alpha = 0.45) => toURL(w, h, (d) => {
    for (let i = 0, j = 0; i < heat.length; i++, j += 4) {
      const [r, g, b] = jet(heat[i]);
      d[j] = (1 - alpha) * rgba[j] + alpha * r; d[j + 1] = (1 - alpha) * rgba[j + 1] + alpha * g; d[j + 2] = (1 - alpha) * rgba[j + 2] + alpha * b; d[j + 3] = 255;
    }
  });
  // Nearest-neighbour enlargement so small maps keep visible cells (app.py _upscale).
  function enlarge(m, h, w, size) {
    const k = Math.max(1, Math.floor(size / Math.max(h, w))), H = h * k, W = w * k, out = new Float32Array(H * W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[y * W + x] = m[Math.floor(y / k) * w + Math.floor(x / k)];
    return { m: out, h: H, w: W };
  }

  function topRegions(heat, h, w, grid = 8, k = 3) {
    const cells = [];
    for (let r = 0; r < grid; r++) for (let c = 0; c < grid; c++) {
      const y0 = Math.floor(r * h / grid), y1 = Math.floor((r + 1) * h / grid);
      const x0 = Math.floor(c * w / grid), x1 = Math.floor((c + 1) * w / grid);
      let s = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) s += heat[y * w + x];
      cells.push({ x: x0, y: y0, width: x1 - x0, height: y1 - y0, score: Math.round(s / Math.max(1, (y1 - y0) * (x1 - x0)) * 1e4) / 1e4 });
    }
    return cells.sort((a, b) => b.score - a.score).slice(0, k);
  }

  async function sha256(bytes) {
    if (!(self.crypto && crypto.subtle)) return null;
    const d = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    return [...d].map((b) => b.toString(16).padStart(2, '0')).join('');
  }

  const nextFrame = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
  function localISO(d = new Date()) {
    const p = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
  }

  /* ---------------- Request Steganalysis ---------------- */
  async function analyze({ file, sampleKey }) {
    let bytes, name;
    if (file) {
      if (file.size > MAX_MB * 1024 * 1024) throw new UserError(`File is larger than ${MAX_MB} MB.`);
      bytes = new Uint8Array(await file.arrayBuffer()); name = file.name || 'upload.jpg';
    } else {
      const s = (await listSamples()).find((x) => x.key === sampleKey);
      if (!s) throw new UserError('Upload a JPEG image first.');
      bytes = new Uint8Array(await (await fetch(s.url)).arrayBuffer()); name = s.file;
    }
    if (!isJPEGBytes(bytes)) throw new UserError('The system accepts JPEG images only; this file is not a JPEG.');
    await load();
    const T = {};
    let t = performance.now();
    const img = await decode(bytes);
    const { rgba, w: W, h: H } = img;
    const N = W * H, x = new Float32Array(3 * N);
    for (let i = 0, j = 0; i < N; i++, j += 4) { x[i] = rgba[j]; x[N + i] = rgba[j + 1]; x[2 * N + i] = rgba[j + 2]; }
    T.decode = performance.now() - t;
    await nextFrame();

    t = performance.now();
    const out = await session.run({ image: new ort.Tensor('float32', x, [1, 3, H, W]) });
    T.network = performance.now() - t;

    t = performance.now();
    const probs = Array.from(out.probs.data);
    const pred = probs[1] > probs[0] ? 1 : 0;
    const [, , fh, fw] = out.cam.dims;
    const camAll = out.cam.data, n = fh * fw;
    const gradcam = norm01(upsample(camAll.subarray(pred * n, (pred + 1) * n), fh, fw, H, W));
    const spatial = out.spatial.data;
    const attention = norm01(upsample(spatial, fh, fw, H, W));
    T.gradcam = performance.now() - t;

    // Residual for display: signed SQUARE 3x3 response, scaled by its 99th percentile of |value|.
    const sq = out.residual.data, absS = new Float32Array(Math.min(N, 200000));
    const step = N / absS.length;
    for (let i = 0; i < absS.length; i++) absS[i] = Math.abs(sq[Math.floor(i * step)]);
    absS.sort();
    const p99 = absS[Math.floor(0.99 * (absS.length - 1))] + 1e-8;
    const res = new Float32Array(N);
    for (let i = 0; i < N; i++) res[i] = Math.max(-1, Math.min(1, sq[i] / p99)) * 0.5 + 0.5;

    // Strongest backbone feature maps.
    const C = out.features.dims[1], F = out.features.data, means = [];
    for (let c = 0; c < C; c++) { let s = 0; for (let i = 0; i < n; i++) s += F[c * n + i]; means.push([s / n, c]); }
    means.sort((a, b) => b[0] - a[0]);
    const fmaps = means.slice(0, 4).map(([, c]) => { const e = enlarge(norm01(F.subarray(c * n, (c + 1) * n)), fh, fw, 64); return mapURL(e.m, e.w, e.h, gray); });
    const spEnl = enlarge(norm01(spatial), fh, fw, 128);
    const cw = Array.from(out.channel.data).sort((a, b) => b - a);
    const cwStep = Math.max(1, Math.floor(cw.length / 64));

    const quality = jpegQuality(bytes);
    const label = CLASSES[pred].toUpperCase();
    const processing = T.decode + T.network + T.gradcam;
    const report = {
      file: name,
      sha256: await sha256(bytes),
      format: 'JPEG',
      jpeg_quality_estimate: quality,
      size: [W, H],
      original_size: [img.fullW, img.fullH],
      analysed_region: img.cropped ? { x: img.x0, y: img.y0, width: W, height: H } : null,
      prediction: label,
      confidence: Math.round(probs[pred] * 1e6) / 1e6,
      probabilities: { cover: Math.round(probs[0] * 1e6) / 1e6, stego: Math.round(probs[1] * 1e6) / 1e6 },
      stego_probability: Math.round(probs[1] * 1e6) / 1e6,
      suspicious_regions: topRegions(gradcam, H, W),
      model: 'Attention CNN: high-pass (SRM) residuals + CNN backbone + CBAM + Grad-CAM',
      checkpoint: info.checkpoint,
      checkpoint_epoch: info.epoch,
      analysed_at: localISO(),
      processing_ms: Math.round(processing * 10) / 10,
      runtime: 'In the browser (ONNX Runtime Web, WebAssembly)',
      note: REPORT_NOTE,
    };
    const sizeTxt = `${W}×${H} px` + (img.cropped ? ` (centre crop of ${img.fullW}×${img.fullH})` : '') + (quality ? `, quality ≈${quality}` : '');
    const pipeline = [
      { key: 'input', title: 'Input JPEG image', detail: sizeTxt, shape: [3, H, W], ms: null },
      { key: 'preprocess', title: 'Image preprocessing', detail: 'Decoding & normalisation to [0, 1]', shape: [3, H, W], ms: T.decode, stats: { min: Math.min(...probsMinMax(x, 'min')) / 255, max: probsMinMax(x, 'max')[0] / 255 } },
      { key: 'residual', title: 'High-pass residual extraction', detail: '30 SRM filters × 3 channels', shape: [90, H, W], ms: null },
      { key: 'backbone', title: 'CNN backbone', detail: '6 residual blocks learn image features', shape: [C, fh, fw], ms: null },
      { key: 'cbam', title: 'CBAM attention module', detail: 'Channel → spatial attention', shape: [C, fh, fw], ms: null },
      { key: 'classifier', title: 'Classification layer', detail: 'Pooling → fully connected → softmax', shape: [2], ms: T.network },
      { key: 'gradcam', title: 'Grad-CAM', detail: 'Heatmap of regions behind the prediction', shape: [H, W], ms: T.gradcam },
    ];
    const id = Math.random().toString(16).slice(2) + Date.now().toString(16);
    const inputURL = rgbURL(rgba, W, H);
    const payload = {
      id, report, pipeline,
      stages: { input: inputURL, preprocess: inputURL, residual: mapURL(res, W, H, gray), backbone: fmaps, spatial: mapURL(spEnl.m, spEnl.w, spEnl.h, turbo) },
      channel_weights: cw.filter((_, i) => i % cwStep === 0).map((v) => Math.round(v * 1e4) / 1e4),
      heatmaps: { gradcam: mapURL(gradcam, W, H, jet), attention: mapURL(attention, W, H, jet), gradcam_overlay: overlayURL(rgba, gradcam, W, H) },
      _attention_overlay: overlayURL(rgba, attention, W, H),
    };
    results.set(id, payload);
    while (results.size > 8) results.delete(results.keys().next().value);
    return payload;
  }

  function probsMinMax(x, which) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < x.length; i++) { const v = x[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
    return which === 'min' ? [lo] : [hi];
  }

  /* ---------------- Generate Forensic Report ---------------- */
  const stem = (f) => (f.split('/').pop().replace(/\.[^.]+$/, '') || 'image');

  function reportJSON(id) {
    const p = results.get(id);
    return new Blob([JSON.stringify(p.report, null, 2)], { type: 'application/json' });
  }

  function imgSize(url) {
    return new Promise((res) => { const i = new Image(); i.onload = () => res([i.naturalWidth, i.naturalHeight]); i.src = url; });
  }

  async function reportPDF(id) {
    const p = results.get(id), r = p.report, stego = r.prediction === 'STEGO';
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF({ unit: 'mm', format: 'a4' });
    const PW = 210, L = 14.7, R = PW - 14.7;
    const INK = [20, 24, 31], MUTED = [93, 101, 115], LINE = [217, 221, 227];
    const COL = stego ? [200, 55, 45] : [31, 138, 91];
    const txt = (s, x, y, size = 9, color = INK, style = 'normal', font = 'helvetica') => {
      doc.setFont(font, style); doc.setFontSize(size); doc.setTextColor(...color); doc.text(String(s), x, y, { baseline: 'top' });
    };
    txt('Image Steganalysis: Forensic Report', L, 10, 17, INK, 'bold');
    txt('Attention-Based Deep Learning Framework for Detecting Content-Adaptive Image Steganography', L, 18.5, 8.5, MUTED);
    doc.setDrawColor(...LINE); doc.setLineWidth(0.3); doc.line(L, 24.5, R, 24.5);

    doc.setFillColor(...COL.map((c) => Math.round(255 - (255 - c) * 0.09))); doc.setDrawColor(...COL); doc.setLineWidth(0.4);
    doc.roundedRect(L, 28, R - L, 22, 2, 2, 'FD');
    txt('PREDICTION', L + 4, 31, 7.5, MUTED, 'bold');
    txt(stego ? 'STEGO IMAGE (hidden data detected)' : 'COVER IMAGE (no hidden data detected)', L + 4, 35.5, 15, COL, 'bold');
    txt(`Confidence score ${(r.confidence * 100).toFixed(2)}%   ·   P(cover) ${r.probabilities.cover.toFixed(4)}   ·   P(stego) ${r.probabilities.stego.toFixed(4)}`, L + 4, 43.5, 9.5);

    txt('Classification summary', L, 55, 11, INK, 'bold');
    const q = r.jpeg_quality_estimate;
    const dims = `${r.original_size[0]} × ${r.original_size[1]} px` + (r.analysed_region
      ? ` (analysed: ${r.size[0]} × ${r.size[1]} px centre crop at ${r.analysed_region.x}, ${r.analysed_region.y})` : ' (analysed at full resolution)');
    const rows = [['File', r.file], ['SHA-256', r.sha256 || '-'], ['Format', `JPEG${q ? `, estimated quality ${q}` : ''}`], ['Dimensions', dims],
      ['Prediction', `${stego ? 'Stego' : 'Cover'} (confidence ${(r.confidence * 100).toFixed(2)}%)`], ['Model', r.model],
      ['Checkpoint', `${r.checkpoint} (epoch ${r.checkpoint_epoch})`], ['Analysed at', `${r.analysed_at} (${Math.round(r.processing_ms)} ms, ${r.runtime})`]];
    let y = 62;
    for (const [k, v] of rows) {
      txt(k, L, y, 8.5, MUTED);
      doc.setFont(k === 'SHA-256' ? 'courier' : 'helvetica', 'normal'); doc.setFontSize(8.5);
      const lines = doc.splitTextToSize(String(v), R - 50);
      lines.forEach((line, i) => txt(line, 50, y + i * 3.9, 8.5, INK, 'normal', k === 'SHA-256' ? 'courier' : 'helvetica'));
      y += 3.9 * lines.length + 1.6;
    }

    y += 3;
    txt('Visual explanation', L, y, 11, INK, 'bold');
    y += 7;
    const [iw, ih] = await imgSize(p.stages.input);
    const gap = 5.2, w = (R - L - 2 * gap) / 3, h = w * ih / iw;
    const panels = [[p.stages.input, 'Input JPEG image'], [p.heatmaps.gradcam_overlay, 'Grad-CAM heatmap'], [p._attention_overlay, 'CBAM spatial attention']];
    panels.forEach(([url, cap], i) => {
      const x = L + i * (w + gap);
      doc.addImage(url, 'PNG', x, y, w, h);
      doc.setDrawColor(...LINE); doc.setLineWidth(0.2); doc.rect(x, y, w, h);
      if (i === 0) {
        doc.setDrawColor(255, 255, 255); doc.setLineWidth(0.5);
        r.suspicious_regions.forEach((g, n) => {
          const bx = x + g.x / iw * w, by = y + g.y / ih * h;
          doc.rect(bx, by, g.width / iw * w, g.height / ih * h);
          doc.setFillColor(255, 255, 255); doc.rect(bx + 0.6, by + 0.6, 2.6, 3, 'F');
          txt(String(n + 1), bx + 1.1, by + 0.9, 6.5);
        });
      }
      txt(cap, x, y + h + 1.5, 8.5, MUTED);
    });
    y += h + 10;
    txt('Most suspicious regions (Grad-CAM)', L, y, 11, INK, 'bold');
    y += 7;
    const cols = [L, L + 12, L + 48, L + 80];
    ['#', 'Position (x, y)', 'Size', 'Score'].forEach((s, i) => txt(s, cols[i], y, 8.5, MUTED));
    r.suspicious_regions.forEach((g, n) => {
      y += 4.5;
      [String(n + 1), `${g.x}, ${g.y}`, `${g.width} × ${g.height}`, g.score.toFixed(3)].forEach((s, i) => txt(s, cols[i], y, 8.5));
    });
    doc.setDrawColor(...LINE); doc.setLineWidth(0.3); doc.line(L, 280, R, 280);
    doc.setFont('helvetica', 'normal'); doc.setFontSize(7.5);
    doc.splitTextToSize(r.note, R - L).forEach((line, i) => txt(line, L, 281.5 + i * 3.4, 7.5, MUTED));
    return doc.output('blob');
  }

  window.Steg = { load, listSamples, analyze, reportJSON, reportPDF, stem, UserError, MAX_MB, get info() { return info; } };
})();
