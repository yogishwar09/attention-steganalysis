/* StegoScope front end: Analyse, Batch screening, Model performance, Architecture. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = Charts.esc;
  const INFO = window.STEGO;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const pct = (v, d = 1) => (v * 100).toFixed(d) + '%';
  const state = { threshold: INFO.threshold, current: null, batch: [], batchFilter: 'all', batchSort: ['idx', 1] };

  const GRADIENTS = {
    turbo: 'linear-gradient(90deg,#30123b,#4686fb,#1ae4b6,#a2fc3c,#fabb39,#e4460a,#7a0403)',
    magma: 'linear-gradient(90deg,#000004,#3b0f70,#8c2981,#de4968,#fe9f6d,#fcfdbf)',
    viridis: 'linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)',
  };
  const LAYERS = [
    { id: 'gradcam', name: 'Grad-CAM', opacity: 0.55, grad: 'turbo', scale: ['low', 'high influence on "stego"'],
      desc: 'Gradient-weighted class activation map of the last CNN stage: regions whose features pushed the decision towards stego.' },
    { id: 'attention', name: 'CBAM attention', opacity: 0.55, grad: 'turbo', scale: ['ignored', 'attended'],
      desc: 'The spatial attention map learned by the last CBAM block: where the network chose to look, independent of the class.' },
    { id: 'residual', name: 'SRM noise residual', opacity: 1, grad: 'magma', scale: ['weak', 'strong residual'],
      desc: 'What the CNN actually sees: the 30 SRM high-pass filters remove image content and keep the noise where ±1 embedding changes live. Textured regions carry more residual, which is where adaptive schemes hide data.' },
    { id: 'changes', name: 'True changes', opacity: 0.85, grad: 'viridis', scale: ['none', 'dense changes'],
      desc: 'Ground truth, available only for stego test samples: the local density of pixels the embedding algorithm actually modified, computed against the original cover.' },
    { id: 'input', name: 'Original', opacity: 0, desc: 'The input image exactly as analysed (no resizing).' },
  ];

  /* ------------------------------------------------ routing & theme */
  const loaded = {};
  function route() {
    const view = (location.hash || '#analyse').slice(1);
    const v = ['analyse', 'batch', 'performance', 'architecture'].includes(view) ? view : 'analyse';
    $$('.view').forEach((s) => (s.hidden = s.id !== `view-${v}`));
    $$('nav.tabs a').forEach((a) => { if (a.dataset.view === v) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
    if (v === 'performance' && !loaded.perf) { loaded.perf = true; loadPerformance(); }
    if (v === 'architecture' && !loaded.arch) { loaded.arch = true; loadArchitecture(); }
  }
  window.addEventListener('hashchange', route);
  $('#themeBtn').addEventListener('click', () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    document.documentElement.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('stegoscope-theme', document.documentElement.dataset.theme); } catch (e) {}
    rerenderCharts();
  });

  /* ------------------------------------------------ threshold control */
  const thr = $('#thr');
  function syncThreshold() {
    thr.value = state.threshold;
    $('#thrVal').textContent = state.threshold.toFixed(3);
    const isDefault = Math.abs(state.threshold - INFO.threshold) < 1e-9;
    $('#thrNote').textContent = isDefault
      ? (INFO.calibrated ? 'Calibrated on the validation set (minimum average error P_E point).' : 'Default 0.5 (checkpoint has no calibrated threshold).')
      : 'Manually adjusted: lower catches more stego (higher recall) but raises false alarms.';
    $('#thrReset').hidden = isDefault;
  }
  thr.addEventListener('input', () => {
    state.threshold = +thr.value;
    syncThreshold();
    if (state.current) renderVerdict();
    if (state.batch.length) renderBatch();
  });
  $('#thrReset').addEventListener('click', () => { state.threshold = INFO.threshold; syncThreshold(); if (state.current) renderVerdict(); if (state.batch.length) renderBatch(); });

  /* ------------------------------------------------ analyse */
  async function loadSamples() {
    const list = await (await fetch('/api/samples')).json();
    if (!list.length) { $('#sampleHint').textContent = 'No held-out samples were found next to this checkpoint.'; return; }
    $('#samples').innerHTML = list.map((s) => `
      <button class="sample" data-key="${esc(s.key)}" title="${esc(s.kind)} · test image ${esc(s.id)}">
        <img src="${esc(s.url)}" alt="${esc(s.kind)} sample ${esc(s.id)}" loading="lazy"><span>${esc(s.kind)}</span></button>`).join('');
    $$('.sample').forEach((b) => b.addEventListener('click', () => analyse({ sample: b.dataset.key })));
  }

  async function analyse({ file, sample }) {
    location.hash = '#analyse';
    $$('.sample').forEach((x) => x.classList.toggle('active', x.dataset.key === sample));
    const tta = $('#tta').checked;
    $('#result').innerHTML = `<div class="empty"><div><div class="spinner"></div>Running the attention CNN at full resolution${tta ? ' over 8 augmented views' : ''}…</div></div>`;
    let r;
    try {
      if (file) {
        const f = new FormData(); f.append('image', file); f.append('tta', tta ? '1' : '0');
        r = await fetch('/api/analyze', { method: 'POST', body: f });
      } else {
        r = await fetch('/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sample, tta }) });
      }
    } catch (e) { return showError('Could not reach the StegoScope server.'); }
    const data = await r.json().catch(() => ({ error: `Server error (${r.status}).` }));
    if (!r.ok || data.error) return showError(data.error || `Server error (${r.status}).`);
    state.current = data;
    state.layer = data.images.changes ? 'gradcam' : 'gradcam';
    renderResult();
  }
  function showError(msg) { $('#result').innerHTML = `<div class="err">${esc(msg)}</div>`; }

  function verdictOf(p) { return p >= state.threshold ? 'STEGO' : 'COVER'; }

  function renderVerdict() {
    const { report, truth } = state.current;
    const p = report.stego_probability;
    const label = verdictOf(p);
    const stego = label === 'STEGO';
    const margin = p - state.threshold;
    const conf = Math.abs(margin) > 0.3 ? 'high' : Math.abs(margin) > 0.1 ? 'medium' : 'low';
    let badges = `<span class="badge ${conf === 'low' ? 'warn' : ''}">Confidence: <b>${conf}</b> (margin ${margin >= 0 ? '+' : ''}${margin.toFixed(3)})</span>`;
    if (report.tta) {
      const agree = report.tta.probabilities.filter((v) => (v >= state.threshold) === stego).length;
      badges += `<span class="badge ${agree < 8 ? 'warn' : ''}">TTA agreement <b>${agree}/8</b> · σ ${report.tta.std.toFixed(4)}</span>`;
    }
    if (truth) {
      const ok = (truth.label === 'stego') === stego;
      badges += `<span class="badge ${ok ? 'good' : 'bad'}">${ok ? '✓' : '✗'} Ground truth: <b>${esc(truth.kind)}</b> (${esc(truth.label)})</span>`;
    }
    $('#verdict').className = `verdict ${stego ? 'stego' : 'cover'}`;
    $('#verdict').innerHTML = `
      <div>
        <div class="label">${stego
          ? '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17.5v.01"/></svg>Stego detected'
          : '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/></svg>Likely cover'}</div>
        <div class="sub">P(stego) <span class="prob-big">${p.toFixed(4)}</span>${report.tta ? ' · mean of 8 views' : ''}</div>
      </div>
      <div>
        <div class="track" role="img" aria-label="Probability ${p.toFixed(3)} against threshold ${state.threshold.toFixed(3)}">
          <div class="fill" style="width:${(p * 100).toFixed(1)}%"></div>
          <div class="tick" style="left:calc(${(state.threshold * 100).toFixed(1)}% - 1px)"></div>
          <div class="tick-label" style="left:${(state.threshold * 100).toFixed(1)}%">threshold ${state.threshold.toFixed(3)}</div>
        </div>
        <div class="scale"><span>0 · cover</span><span>1 · stego</span></div>
      </div>
      <div class="badges">${badges}</div>`;
  }

  function renderResult() {
    const { report, images, ground_truth: gt } = state.current;
    const [w, h] = report.size;
    const layers = LAYERS.filter((l) => l.id === 'input' || images[l.id]);
    $('#result').innerHTML = `
      <h2>3 · Classification</h2>
      <div id="verdict"></div>
      <h2 style="margin-top:22px">4 · Attention analysis</h2>
      <div class="viewer">
        <div>
          <div class="stage" id="stage">
            <img src="${images.input}" alt="Analysed image">
            <img class="layer" id="layerImg" alt="">
            <div class="layer" id="boxes">${report.suspicious_regions.map((r, i) =>
              `<div class="box" style="left:${r.x / w * 100}%;top:${r.y / h * 100}%;width:${r.width / w * 100}%;height:${r.height / h * 100}%"><b>${i + 1}</b></div>`).join('')}</div>
          </div>
          <div class="viewer-controls">
            <label>Opacity <input type="range" id="opacity" min="0" max="1" step="0.05"></label>
            <label><input type="checkbox" id="showBoxes" checked> Top-3 regions</label>
            <span class="muted mono">${w}×${h} px</span>
          </div>
        </div>
        <div>
          <div class="layer-info" id="layerInfo"></div>
          <div class="thumbs">${layers.map((l) => `<button class="thumb" data-layer="${l.id}" aria-pressed="false">
            <img src="${images[l.id] || images.input}" alt=""><span>${esc(l.name)}</span></button>`).join('')}</div>
        </div>
      </div>
      ${report.tta ? `<div style="margin-top:22px"><h3>Test-time augmentation: P(stego) per view</h3>
        <p class="note" style="margin:0 0 6px">The same image rotated and flipped 8 ways (lossless). Agreement across views indicates a stable decision.</p>
        <div id="ttaChart"></div></div>` : ''}
      <div class="grid-2" style="margin-top:22px">
        <div><h3>Most suspicious regions</h3>
          <div class="table-wrap"><table><thead><tr><th>#</th><th>x, y</th><th>Size</th><th class="r">Grad-CAM score</th></tr></thead><tbody>
          ${report.suspicious_regions.map((r, i) => `<tr><td>${i + 1}</td><td class="num">${r.x}, ${r.y}</td><td class="num">${r.width}×${r.height}</td><td class="num r">${r.score.toFixed(3)}</td></tr>`).join('')}
          </tbody></table></div>
          ${gt ? `<h3 style="margin-top:16px">Heatmap vs ground truth</h3>
            <dl class="kv"><dt>Pixels changed</dt><dd>${pct(gt.changed_fraction, 2)}</dd>
            <dt>Grad-CAM ↔ changes</dt><dd>r = ${gt.gradcam_correlation.toFixed(3)}</dd></dl>
            <p class="note">Pearson correlation between the Grad-CAM map and the true change density. Positive means the CNN's evidence sits where data was really hidden.</p>` : ''}
        </div>
        <div><h3>5 · Forensic report</h3>
          <dl class="kv">
            <dt>File</dt><dd>${esc(report.file)}</dd>
            <dt>SHA-256</dt><dd>${esc(report.sha256 || '')}</dd>
            <dt>Dimensions</dt><dd>${w} × ${h}</dd>
            <dt>Model</dt><dd>${esc(report.model)} · epoch ${report.checkpoint_epoch}</dd>
            <dt>Threshold</dt><dd>${report.threshold.toFixed(3)} (${esc(report.threshold_source)})</dd>
            <dt>Analysed</dt><dd>${esc(report.analysed_at)}</dd>
          </dl>
          <div class="row" style="margin-top:14px">
            <button class="btn" id="printBtn"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9V3h12v6M6 18H4v-7h16v7h-2M8 14h8v7H8z"/></svg>Print / save PDF</button>
            <button class="btn ghost" id="jsonBtn">Download JSON</button>
          </div>
          <p class="note">${esc(report.note)}</p>
        </div>
      </div>`;
    renderVerdict();
    $$('.thumb').forEach((b) => b.addEventListener('click', () => setLayer(b.dataset.layer)));
    $('#opacity').addEventListener('input', (e) => { $('#layerImg').style.opacity = e.target.value; });
    $('#showBoxes').addEventListener('change', (e) => { $('#boxes').style.display = e.target.checked ? '' : 'none'; });
    $('#printBtn').addEventListener('click', printReport);
    $('#jsonBtn').addEventListener('click', downloadJSON);
    setLayer(state.layer || 'gradcam');
    drawTTA();
  }

  function setLayer(id) {
    const { images } = state.current;
    const l = LAYERS.find((x) => x.id === id && (x.id === 'input' || images[x.id])) || LAYERS[0];
    state.layer = l.id;
    const img = $('#layerImg');
    if (l.id === 'input') { img.removeAttribute('src'); img.style.display = 'none'; }
    else { img.src = images[l.id]; img.style.display = ''; img.style.opacity = l.opacity; }
    $('#opacity').value = l.opacity;
    $('#opacity').disabled = l.id === 'input';
    $$('.thumb').forEach((b) => b.setAttribute('aria-pressed', b.dataset.layer === l.id));
    $('#layerInfo').innerHTML = `<h4>${esc(l.name)}</h4><p>${esc(l.desc)}</p>` + (l.grad
      ? `<div class="legend-bar" style="background:${GRADIENTS[l.grad]}"></div><div class="legend-scale"><span>${esc(l.scale[0])}</span><span>${esc(l.scale[1])}</span></div><div style="height:12px"></div>` : '');
  }

  const VIEW_NAMES = ['0°', '90°', '180°', '270°', 'flip 0°', 'flip 90°', 'flip 180°', 'flip 270°'];
  function drawTTA() {
    const t = state.current && state.current.report.tta;
    const host = $('#ttaChart');
    if (!t || !host) return;
    Charts.bars(host, {
      labels: VIEW_NAMES, height: 200, xLabel: 'Augmented view',
      stack: [{ name: 'P(stego)', color: css('--series-1'), values: t.probabilities }],
      y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], fmt: (v) => v.toFixed(2), fmtTip: (v) => v.toFixed(4) },
      refs: [{ y: state.threshold, label: `threshold ${state.threshold.toFixed(3)}` }],
    });
  }

  function downloadJSON() {
    const r = { ...state.current.report, threshold: state.threshold, prediction: verdictOf(state.current.report.stego_probability) };
    if (state.current.ground_truth) r.ground_truth = { ...state.current.ground_truth, ...state.current.truth };
    const blob = new Blob([JSON.stringify(r, null, 2)], { type: 'application/json' });
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob),
      download: (r.file.split('/').pop().replace(/\.[^.]+$/, '') || 'image') + '_stegoscope_report.json' });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function blend(baseSrc, layerSrc, alpha) {
    return new Promise((resolve) => {
      const a = new Image(), b = new Image();
      let n = 0;
      const done = () => {
        if (++n < 2) return;
        const c = document.createElement('canvas'); c.width = a.naturalWidth; c.height = a.naturalHeight;
        const g = c.getContext('2d'); g.drawImage(a, 0, 0); g.globalAlpha = alpha; g.drawImage(b, 0, 0, c.width, c.height);
        resolve(c.toDataURL('image/png'));
      };
      a.onload = done; b.onload = done; a.src = baseSrc; b.src = layerSrc;
    });
  }

  async function printReport() {
    const { report, images, truth, ground_truth: gt } = state.current;
    const p = report.stego_probability, label = verdictOf(p);
    const figs = [['Input', images.input]];
    if (images.gradcam) figs.push(['Grad-CAM', await blend(images.input, images.gradcam, 0.55)]);
    if (images.attention) figs.push(['CBAM attention', await blend(images.input, images.attention, 0.55)]);
    figs.push(['SRM noise residual', images.residual]);
    if (images.changes) figs.push(['True changes (ground truth)', images.changes]);
    $('#printReport').innerHTML = `
      <h1>StegoScope forensic analysis report</h1>
      <div>Attention-based CNN steganalysis · generated ${esc(new Date().toLocaleString())}</div>
      <h2>Verdict</h2>
      <div class="verdict-p">${label === 'STEGO' ? 'STEGO: hidden data detected' : 'COVER: no hidden data detected'}</div>
      <table><tbody>
        <tr><th>P(stego)</th><td>${p.toFixed(6)}${report.tta ? ' (mean of 8 TTA views, σ ' + report.tta.std.toFixed(4) + ')' : ''}</td></tr>
        <tr><th>Decision threshold</th><td>${state.threshold.toFixed(4)} ${Math.abs(state.threshold - INFO.threshold) < 1e-9 ? '(' + esc(report.threshold_source) + ')' : '(manually set)'}</td></tr>
        ${truth ? `<tr><th>Ground truth</th><td>${esc(truth.kind)} (${esc(truth.label)}) · ${((truth.label === 'stego') === (label === 'STEGO')) ? 'correct' : 'incorrect'}</td></tr>` : ''}
        ${gt ? `<tr><th>Pixels changed</th><td>${pct(gt.changed_fraction, 2)} · Grad-CAM correlation r = ${gt.gradcam_correlation.toFixed(3)}</td></tr>` : ''}
      </tbody></table>
      <h2>Evidence</h2>
      <div class="pimgs">${figs.map(([t, s]) => `<figure><img src="${s}" alt=""><figcaption>${esc(t)}</figcaption></figure>`).join('')}</div>
      <h2>Most suspicious regions (Grad-CAM)</h2>
      <table><thead><tr><th>#</th><th>x, y</th><th>Size</th><th>Score</th></tr></thead><tbody>
        ${report.suspicious_regions.map((r, i) => `<tr><td>${i + 1}</td><td>${r.x}, ${r.y}</td><td>${r.width}×${r.height}</td><td>${r.score.toFixed(3)}</td></tr>`).join('')}
      </tbody></table>
      <h2>Evidence integrity &amp; model</h2>
      <table><tbody>
        <tr><th>File</th><td>${esc(report.file)}</td></tr>
        <tr><th>SHA-256</th><td style="font-family:monospace">${esc(report.sha256 || '')}</td></tr>
        <tr><th>Dimensions</th><td>${report.size[0]} × ${report.size[1]} (analysed at full resolution)</td></tr>
        <tr><th>Model</th><td>${esc(report.model)}: SRM filters + residual CNN + CBAM attention · epoch ${report.checkpoint_epoch}</td></tr>
        <tr><th>Checkpoint</th><td>${esc(report.checkpoint)}</td></tr>
        <tr><th>Analysed at</th><td>${esc(report.analysed_at)}</td></tr>
      </tbody></table>
      <p style="margin-top:14px;font-size:11px">${esc(report.note)} A CNN verdict is probabilistic evidence and should be corroborated before any decision.</p>`;
    // Wait for images to decode before printing.
    await Promise.all($$('#printReport img').map((i) => (i.complete ? null : new Promise((r) => (i.onload = r)))));
    window.print();
  }

  const drop = $('#drop'), input = $('#file');
  input.addEventListener('change', () => input.files[0] && analyse({ file: input.files[0] }));
  wireDrop(drop, (files) => files[0] && analyse({ file: files[0] }));

  function wireDrop(zone, onFiles) {
    ['dragenter', 'dragover'].forEach((e) => zone.addEventListener(e, (ev) => { ev.preventDefault(); zone.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((e) => zone.addEventListener(e, (ev) => { ev.preventDefault(); zone.classList.remove('over'); }));
    zone.addEventListener('drop', (ev) => onFiles([...ev.dataTransfer.files]));
  }

  /* ------------------------------------------------ batch */
  let batchRun = 0;
  async function startBatch(items) {
    const run = ++batchRun;
    state.batch = items.map((it, i) => ({ ...it, idx: i, p: null, error: null }));
    state.batchFilter = 'all';
    renderBatch();
    const tta = $('#btta').checked;
    let next = 0;
    const t0 = performance.now();
    async function worker() {
      while (next < state.batch.length && run === batchRun) {
        const it = state.batch[next++];
        try {
          let r;
          if (it.file) {
            const f = new FormData(); f.append('image', it.file); f.append('light', '1'); f.append('tta', tta ? '1' : '0');
            r = await fetch('/api/analyze', { method: 'POST', body: f });
          } else {
            r = await fetch('/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sample: it.sample, light: true, tta }) });
          }
          const d = await r.json();
          if (!r.ok || d.error) throw new Error(d.error || r.status);
          it.p = d.report.stego_probability; it.size = d.report.size;
        } catch (e) { it.error = String(e.message || e); }
        scheduleBatchRender();
      }
    }
    await Promise.all([worker(), worker(), worker()]);
    if (run === batchRun) { state.batchSeconds = (performance.now() - t0) / 1000; renderBatch(); }
  }
  let pending = false;
  function scheduleBatchRender() { if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; renderBatch(); }); } }

  $('#bfile').addEventListener('change', (e) => {
    const files = [...e.target.files];
    if (files.length) startBatch(files.map((f) => ({ name: f.name, file: f, url: URL.createObjectURL(f), truth: null })));
  });
  wireDrop($('#bdrop'), (files) => files.length && startBatch(files.map((f) => ({ name: f.name, file: f, url: URL.createObjectURL(f), truth: null }))));
  $('#bSamples').addEventListener('click', async () => {
    const list = await (await fetch('/api/samples?all=1')).json();
    startBatch(list.map((s) => ({ name: `${s.kind}/${s.id}`, sample: s.key, url: s.url, truth: s.label, kind: s.kind })));
  });

  function auc(items) {
    const pos = items.filter((i) => i.truth === 'stego').map((i) => i.p), neg = items.filter((i) => i.truth === 'cover').map((i) => i.p);
    if (!pos.length || !neg.length) return null;
    let s = 0;
    for (const a of pos) for (const b of neg) s += a > b ? 1 : a === b ? 0.5 : 0;
    return s / (pos.length * neg.length);
  }

  function renderBatch() {
    const all = state.batch, done = all.filter((i) => i.p !== null), errors = all.filter((i) => i.error);
    const finished = done.length + errors.length;
    const flagged = done.filter((i) => i.p >= state.threshold);
    const labelled = done.filter((i) => i.truth);
    let metricTiles = '';
    if (labelled.length) {
      const tp = labelled.filter((i) => i.truth === 'stego' && i.p >= state.threshold).length;
      const fp = labelled.filter((i) => i.truth === 'cover' && i.p >= state.threshold).length;
      const fn = labelled.filter((i) => i.truth === 'stego' && i.p < state.threshold).length;
      const tn = labelled.length - tp - fp - fn;
      const prec = tp + fp ? tp / (tp + fp) : 0, rec = tp + fn ? tp / (tp + fn) : 0;
      const a = auc(labelled);
      metricTiles = [['Accuracy', (tp + tn) / labelled.length], ['Precision', prec], ['Recall', rec],
        ['F1', prec + rec ? 2 * prec * rec / (prec + rec) : 0], ['AUC', a]]
        .map(([k, v]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v === null ? '–' : v.toFixed(3)}</div><div class="d">vs ground truth</div></div>`).join('');
    }
    const filters = [['all', 'All'], ['stego', 'Flagged stego'], ['cover', 'Likely cover']];
    if (labelled.length) filters.push(['errors', 'Errors']);
    let rows = done.concat(errors);
    if (state.batchFilter === 'stego') rows = rows.filter((i) => i.p !== null && i.p >= state.threshold);
    if (state.batchFilter === 'cover') rows = rows.filter((i) => i.p !== null && i.p < state.threshold);
    if (state.batchFilter === 'errors') rows = rows.filter((i) => i.truth && i.p !== null && (i.truth === 'stego') !== (i.p >= state.threshold));
    const [key, dir] = state.batchSort;
    rows.sort((a, b) => {
      const va = key === 'p' ? (a.p ?? -1) : key === 'name' ? a.name : a.idx, vb = key === 'p' ? (b.p ?? -1) : key === 'name' ? b.name : b.idx;
      return (va > vb ? 1 : va < vb ? -1 : 0) * dir;
    });
    const shown = rows.slice(0, 300);
    $('#batchOut').innerHTML = `
      <div class="card">
        <div class="row"><h2 style="margin:0">Screening ${finished < all.length ? 'in progress' : 'complete'}</h2><span class="spacer"></span>
          <span class="muted num">${finished}/${all.length}${state.batchSeconds && finished === all.length ? ` · ${state.batchSeconds.toFixed(1)} s` : ''}</span></div>
        <div class="progress" style="margin:10px 0 16px"><div style="width:${all.length ? finished / all.length * 100 : 0}%"></div></div>
        <div class="tiles">
          <div class="tile"><div class="k">Screened</div><div class="v">${done.length}</div><div class="d">${errors.length ? errors.length + ' unreadable' : 'images'}</div></div>
          <div class="tile"><div class="k">Flagged stego</div><div class="v" style="color:var(--critical)">${flagged.length}</div><div class="d">P ≥ ${state.threshold.toFixed(3)}</div></div>
          <div class="tile"><div class="k">Likely cover</div><div class="v" style="color:var(--good)">${done.length - flagged.length}</div><div class="d">below threshold</div></div>
          ${metricTiles}
        </div>
      </div>
      <div class="card"><h3>Distribution of P(stego)</h3>
        <p class="note" style="margin:0 0 8px">${labelled.length ? 'Coloured by ground truth: good separation means few images on the wrong side of the threshold line.' : 'Images to the right of the threshold line are flagged.'}</p>
        <div id="histChart"></div></div>
      <div class="card">
        <div class="row" style="margin-bottom:10px">
          <div class="seg" role="group" aria-label="Filter">${filters.map(([k, l]) => `<button data-f="${k}" aria-pressed="${state.batchFilter === k}">${l}</button>`).join('')}</div>
          <span class="spacer"></span>
          <button class="btn ghost" id="csvBtn" ${done.length ? '' : 'disabled'}>Export CSV</button>
        </div>
        <div class="table-wrap"><table>
          <thead><tr><th></th><th class="sortable" data-s="name">Image</th>${labelled.length ? '<th>Truth</th>' : ''}<th class="sortable" data-s="p">P(stego) ${key === 'p' ? (dir > 0 ? '↑' : '↓') : ''}</th><th>Verdict</th>${labelled.length ? '<th></th>' : ''}</tr></thead>
          <tbody>${shown.map((i) => {
            if (i.error) return `<tr><td></td><td>${esc(i.name)}</td><td colspan="4" style="color:var(--critical)">${esc(i.error)}</td></tr>`;
            const st = i.p >= state.threshold, ok = i.truth ? (i.truth === 'stego') === st : null;
            return `<tr class="clickable" data-idx="${i.idx}" title="Open in Analyse">
              <td><img class="rowthumb" src="${esc(i.url)}" alt="" loading="lazy"></td>
              <td class="mono">${esc(i.name)}</td>
              ${labelled.length ? `<td>${esc(i.kind || i.truth || '')}</td>` : ''}
              <td class="num"><span class="pbar"><i style="width:${(i.p * 100).toFixed(1)}%;background:${st ? 'var(--critical)' : 'var(--good)'}"></i></span>${i.p.toFixed(4)}</td>
              <td><span class="tag ${st ? 'stego' : 'cover'}">${st ? 'STEGO' : 'COVER'}</span></td>
              ${labelled.length ? `<td style="color:${ok ? 'var(--good)' : 'var(--critical)'}">${ok ? '✓' : '✗'}</td>` : ''}</tr>`;
          }).join('')}</tbody></table></div>
        ${rows.length > shown.length ? `<p class="note">Showing the first ${shown.length} of ${rows.length}. Export CSV for all rows.</p>` : ''}
      </div>`;
    $$('#batchOut .seg button').forEach((b) => b.addEventListener('click', () => { state.batchFilter = b.dataset.f; renderBatch(); }));
    $$('#batchOut th.sortable').forEach((th) => th.addEventListener('click', () => {
      const k = th.dataset.s; state.batchSort = [k, state.batchSort[0] === k ? -state.batchSort[1] : (k === 'p' ? -1 : 1)]; renderBatch();
    }));
    $$('#batchOut tr.clickable').forEach((tr) => tr.addEventListener('click', () => {
      const it = state.batch[+tr.dataset.idx];
      analyse(it.file ? { file: it.file } : { sample: it.sample });
    }));
    const csv = $('#csvBtn');
    if (csv) csv.addEventListener('click', exportCSV);
    drawHistogram();
  }

  function drawHistogram() {
    const host = $('#histChart');
    if (!host) return;
    const done = state.batch.filter((i) => i.p !== null);
    const B = 20, labels = [...Array(B)].map((_, i) => (i / B).toFixed(2));
    const bin = (p) => Math.min(B - 1, Math.floor(p * B));
    const labelled = done.some((i) => i.truth);
    const groups = labelled
      ? [{ name: 'Cover (truth)', color: css('--series-1'), f: (i) => i.truth === 'cover' }, { name: 'Stego (truth)', color: css('--series-2'), f: (i) => i.truth === 'stego' }]
      : [{ name: 'Images', color: css('--series-1'), f: () => true }];
    const stack = groups.map((g) => { const v = Array(B).fill(0); done.filter(g.f).forEach((i) => v[bin(i.p)]++); return { name: g.name, color: g.color, values: v }; });
    const maxCount = Math.max(1, ...labels.map((_, k) => stack.reduce((a, s) => a + s.values[k], 0)));
    Charts.bars(host, {
      labels, stack, height: 220, xLabel: 'P(stego) bin', barWidth: 999,
      y: { min: 0, max: Math.ceil(maxCount * 1.1), fmt: (v) => v.toFixed(0), fmtTip: (v) => v.toFixed(0) },
      refs: [{ x: state.threshold, label: `threshold ${state.threshold.toFixed(3)}` }],
      tipTitle: (k) => `P(stego) ${(k / B).toFixed(2)}–${((k + 1) / B).toFixed(2)}`,
    });
  }

  function exportCSV() {
    const lines = [['image', 'ground_truth', 'stego_probability', 'threshold', 'verdict', 'correct']];
    for (const i of state.batch) {
      if (i.p === null) { lines.push([i.name, i.truth || '', '', state.threshold, 'ERROR: ' + (i.error || ''), '']); continue; }
      const st = i.p >= state.threshold;
      lines.push([i.name, i.kind || i.truth || '', i.p.toFixed(6), state.threshold.toFixed(4), st ? 'STEGO' : 'COVER', i.truth ? ((i.truth === 'stego') === st) : '']);
    }
    const text = lines.map((r) => r.map((c) => /[",\n]/.test(String(c)) ? `"${String(c).replace(/"/g, '""')}"` : c).join(',')).join('\n');
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([text], { type: 'text/csv' })), download: 'stegoscope_batch.csv' });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  /* ------------------------------------------------ performance */
  let perfData = null;
  async function loadPerformance() {
    perfData = await (await fetch('/api/metrics')).json();
    renderPerformance();
  }
  function renderPerformance() {
    const d = perfData, host = $('#perfOut');
    if (!d) return;
    const hist = d.history || [];
    if (!d.available) {
      host.innerHTML = `<div class="card"><h2>Validation</h2><p>No test-set evaluation was found for this checkpoint. Run:</p>
        <pre class="mono" style="background:var(--panel-2);padding:10px;border-radius:8px;overflow-x:auto">python evaluate.py --checkpoint ${esc(INFO.checkpoint)}</pre></div>` + (hist.length ? curvesCard(hist) : '');
      if (hist.length) drawCurves(hist);
      return;
    }
    const m = d.metrics, o = m['overall (cover vs all stego)'], half = m['at_threshold_0.5'];
    const algs = Object.keys(m).filter((k) => k.startsWith('cover vs '));
    const tiles = [['Accuracy', o.accuracy, half && half.accuracy], ['Precision', o.precision, half && half.precision], ['Recall', o.recall, half && half.recall],
      ['F1-score', o.f1, half && half.f1], ['AUC', o.auc], ['Weighted AUC', o.weighted_auc], ['P_E (min. error)', o.pe]];
    const cmCell = (v, total, txt) => {
      const share = total ? v / total : 0;
      return `<div class="c" style="background:color-mix(in srgb, var(--seq-1) ${(12 + share * 70).toFixed(0)}%, var(--seq-0));color:${share > 0.45 ? 'var(--accent-ink)' : 'var(--ink)'}"><b>${v}</b><small>${txt}</small></div>`;
    };
    const negs = o.tn + o.fp, poss = o.fn + o.tp;
    host.innerHTML = `
      <div class="card">
        <h2>6 · Validation on the held-out test set</h2>
        <p class="lede">${o.n} images (each test photo's cover plus its ${algs.length} stego versions), never used for training or threshold selection.
          Classification metrics use the decision threshold <b class="num">${(+m.threshold).toFixed(3)}</b>${INFO.calibrated ? ' calibrated on the validation set' : ''}.
          ${INFO.trained_on && INFO.trained_on.includes('synthetic') ? '<br><b>Note:</b> this checkpoint was trained on synthetic data, so these numbers show that the pipeline works. They are not ALASKA2 results.' : ''}</p>
        <div class="tiles">${tiles.map(([k, v, h]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v === undefined ? '–' : v.toFixed(3)}</div>
          <div class="d">${h !== undefined && h !== null ? `at 0.5: ${h.toFixed(3)}` : k === 'P_E (min. error)' ? 'lower is better' : 'threshold-free'}</div></div>`).join('')}</div>
      </div>
      <div class="grid-2">
        <div class="card"><h3>ROC curve per embedding algorithm</h3>
          <p class="note" style="margin:0 0 8px">True vs false positive rate over all thresholds. The dashed diagonal is random guessing.</p>
          <div id="rocChart"></div></div>
        <div class="card"><h3>Confusion matrix</h3>
          <p class="note" style="margin:0 0 12px">All test images at threshold ${(+m.threshold).toFixed(3)}.</p>
          <div class="cm">
            <div></div><div class="h">Predicted cover</div><div class="h">Predicted stego</div>
            <div class="h">Actual cover</div>${cmCell(o.tn, negs, 'true negative')}${cmCell(o.fp, negs, 'false positive')}
            <div class="h">Actual stego</div>${cmCell(o.fn, poss, 'false negative')}${cmCell(o.tp, poss, 'true positive')}
          </div>
          <h3 style="margin-top:20px">Per algorithm</h3>
          <div class="table-wrap"><table><thead><tr><th>Cover vs</th><th class="r">Acc.</th><th class="r">Prec.</th><th class="r">Recall</th><th class="r">F1</th><th class="r">AUC</th><th class="r">wAUC</th></tr></thead>
          <tbody>${algs.map((k) => { const r = m[k]; return `<tr><td>${esc(k.replace('cover vs ', ''))}</td>${['accuracy', 'precision', 'recall', 'f1', 'auc', 'weighted_auc'].map((f) => `<td class="num r">${r[f].toFixed(3)}</td>`).join('')}</tr>`; }).join('')}
          <tr><td><b>All</b></td>${['accuracy', 'precision', 'recall', 'f1', 'auc', 'weighted_auc'].map((f) => `<td class="num r"><b>${o[f].toFixed(3)}</b></td>`).join('')}</tr></tbody></table></div>
        </div>
      </div>
      ${hist.length ? curvesCard(hist) : ''}`;
    drawROC();
    if (hist.length) drawCurves(hist);
  }
  function curvesCard(hist) {
    return `<div class="card"><h2>Training</h2>
      <p class="lede">${hist.length} epochs. The best checkpoint is chosen by validation weighted AUC.</p>
      <div class="grid-2"><div><h3>Training loss (binary cross-entropy)</h3><div id="lossChart"></div></div>
      <div><h3>Validation scores</h3><div id="valChart"></div></div></div></div>`;
  }
  function drawROC() {
    const host = $('#rocChart');
    if (!host || !perfData.roc) return;
    const roc = perfData.roc, colors = ['--series-1', '--series-2', '--series-3'];
    const algs = Object.keys(roc).filter((k) => k !== 'all');
    const auc = (k) => perfData.metrics[k === 'all' ? 'overall (cover vs all stego)' : `cover vs ${k}`].auc;
    const series = algs.slice(0, 3).map((k, i) => ({ name: `${k} (AUC ${auc(k).toFixed(3)})`, color: css(colors[i]), points: roc[k].fpr.map((x, j) => [x, roc[k].tpr[j]]) }));
    series.push({ name: `All stego (AUC ${auc('all').toFixed(3)})`, color: css('--ink'), dash: true, points: roc.all.fpr.map((x, j) => [x, roc.all.tpr[j]]) });
    Charts.line(host, { series, height: 320, interp: 'step-max', refs: [{ diag: true }],
      x: { min: 0, max: 1, label: 'False positive rate', name: 'FPR', ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], fmt: (v) => v.toFixed(2) },
      y: { min: 0, max: 1, label: 'True positive rate', ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], fmt: (v) => v.toFixed(1), fmtTip: (v) => 'TPR ' + v.toFixed(3) } });
  }
  function drawCurves(hist) {
    const ep = hist.map((h) => h.epoch);
    const xs = { min: ep[0], max: ep[ep.length - 1], label: 'Epoch', name: 'Epoch', fmt: (v) => v.toFixed(0), ticks: ep.length > 12 ? undefined : ep };
    const loss = hist.map((h) => h.train_loss);
    Charts.line($('#lossChart'), { snapX: true, height: 240,
      series: [{ name: 'Train loss', color: css('--series-1'), markers: true, points: hist.map((h) => [h.epoch, h.train_loss]) }],
      x: xs, y: { min: 0, max: Math.max(0.1, Math.ceil(Math.max(...loss) * 10) / 10), fmt: (v) => v.toFixed(2), fmtTip: (v) => v.toFixed(4) } });
    const vs = [['val_auc', 'AUC', '--series-1'], ['val_weighted_auc', 'Weighted AUC', '--series-2'], ['val_accuracy', 'Accuracy', '--series-3']];
    const lo = Math.min(...hist.flatMap((h) => vs.map(([k]) => h[k] ?? 1)));
    Charts.line($('#valChart'), { snapX: true, height: 240,
      series: vs.map(([k, n, c]) => ({ name: n, color: css(c), markers: true, points: hist.map((h) => [h.epoch, h[k] ?? 0]) })),
      x: xs, y: { min: Math.max(0, Math.floor(lo * 10) / 10), max: 1, fmt: (v) => v.toFixed(1), fmtTip: (v) => v.toFixed(4) } });
  }

  /* ------------------------------------------------ architecture */
  let archData = null;
  async function loadArchitecture() {
    archData = await (await fetch('/api/model')).json();
    renderArchitecture();
  }
  function renderArchitecture() {
    const d = archData, host = $('#archOut');
    if (!d) return;
    const steps = [
      ['Data collection', 'ALASKA2 covers + JMiPOD, J-UNIWARD, UERD stego versions.', 'scripts/download_alaska2.sh · steganalysis/data.py'],
      ['Preprocessing', 'Split by photo (no leakage), pixel values 0–255, lossless flips/rotations, 8×8-aligned crops. No resizing.', 'steganalysis/data.py'],
      ['Feature learning', 'SRM high-pass filters → residual CNN with CBAM attention learns the stego noise.', 'steganalysis/srm.py · attention.py · model.py'],
      ['Classification', 'Global pooling → fully connected → sigmoid: P(stego) against a calibrated threshold.', 'train.py'],
      ['Attention analysis', 'Grad-CAM and CBAM spatial attention heatmaps; the SRM residual view.', 'steganalysis/gradcam.py'],
      ['Validation', 'Accuracy, Precision, Recall, F1, AUC, ALASKA2 weighted AUC, P_E.', 'steganalysis/metrics.py · evaluate.py'],
      ['Prototype', 'This application: prediction, heatmaps, forensic report, batch screening.', 'webapp/'],
    ];
    const maxP = Math.max(...d.layers.map((l) => l.params));
    const shape = (s) => (s ? s.join(' × ') : '–');
    const k = d.srm_kernels || [];
    const kernelTile = (m) => {
      const a = Math.max(...m.flat().map(Math.abs)) || 1;
      return `<div class="kernel" title="${m.map((r) => r.map((v) => v.toFixed(2)).join(' ')).join('\n')}">${m.flat().map((v) => {
        const t = Math.abs(v) / a;
        const c = v === 0 ? 'var(--div-mid)' : `color-mix(in srgb, ${v > 0 ? 'var(--div-pos)' : 'var(--div-neg)'} ${(25 + t * 75).toFixed(0)}%, var(--div-mid))`;
        return `<i style="background:${c}"></i>`;
      }).join('')}</div>`;
    };
    host.innerHTML = `
      <div class="card"><h2>Proposed methodology → implementation</h2>
        <div class="pipeline">${steps.map(([t, p, c]) => `<div class="pstep"><h4>${t}</h4><p>${p}</p><code>${c}</code></div>`).join('')}</div></div>
      <div class="card"><h2>The attention CNN, layer by layer</h2>
        <p class="lede">Model <b>${esc(INFO.model)}</b> · input ${d.input.join(' × ')} (shapes shown for a 256×256 image; any size works) ·
          <b class="num">${d.total_params.toLocaleString()}</b> parameters, ${d.trainable_params.toLocaleString()} trainable.
          The orange-edged layer is fixed preprocessing, and blue-edged layers contain CBAM attention.</p>
        <div class="layers">${d.layers.map((l) => `
          <div class="lrow ${/CBAM/.test(l.description) ? 'att' : ''} ${/SRM/.test(l.description) ? 'srm' : ''}">
            <span class="n">${esc(l.name)}</span>
            <span>${esc(l.description)}</span>
            <span class="mono" style="font-size:12px">${shape(l.output)}</span>
            <span class="pshare" title="${l.params.toLocaleString()} parameters (${l.trainable.toLocaleString()} trainable)">
              <span class="track"><span class="fill" style="width:${(l.params / maxP * 100).toFixed(1)}%"></span></span>
              <span class="mono" style="font-size:12px;min-width:62px;text-align:right">${l.params.toLocaleString()}</span></span>
          </div>`).join('')}</div>
      </div>
      <div class="grid-2">
        <div class="card"><h2>Why this design</h2>
          <dl class="kv" style="font-family:inherit">
            <dt>SRM filters</dt><dd style="font-family:inherit">Content-adaptive stego changes are ±1, far weaker than the image. Fixed high-pass kernels from the Spatial Rich Model cancel content and expose the noise residual, so the CNN learns from the signal, not the scene.</dd>
            <dt>No early pooling</dt><dd style="font-family:inherit">The first residual blocks keep full resolution. Pooling or striding early would average the ±1 noise away (the SRNet principle).</dd>
            <dt>CBAM attention</dt><dd style="font-family:inherit"><b>Channel</b> attention (avg + max pooling → shared MLP → sigmoid) weights the informative residual maps. <b>Spatial</b> attention (channel avg/max → 7×7 conv → sigmoid) weights textured regions, where adaptive schemes hide data.</dd>
            <dt>Grad-CAM</dt><dd style="font-family:inherit">Gradients of the stego logit, averaged per channel, weight the last stage's feature maps to show which regions drove the decision.</dd>
            <dt>Training</dt><dd style="font-family:inherit">Binary cross-entropy, AdamW, warm-up + cosine learning rate, balanced cover/stego pairs, flips/rotations only, best epoch by weighted AUC, threshold calibrated on validation.</dd>
          </dl></div>
        <div class="card"><h2>The 30 SRM kernels</h2>
          <p class="lede">Each 5×5 high-pass kernel sums to zero, so flat image areas give zero response. <span style="color:var(--div-pos)">■</span> positive, <span style="color:var(--div-neg)">■</span> negative weights. Hover a kernel for its values.</p>
          <div class="kernels">${k.map(kernelTile).join('')}</div>
          <p class="note">1st-order (8), 2nd-order (4), 3rd-order (8), SQUARE 3×3 + EDGE 3×3 (5), SQUARE 5×5 + EDGE 5×5 (5). Applied to each colour channel, giving 90 residual maps.</p>
        </div>
      </div>`;
  }

  function rerenderCharts() {
    if (state.current) drawTTA();
    if (state.batch.length) drawHistogram();
    if (perfData && !$('#view-performance').hidden) renderPerformance();
    else if (perfData) loaded.perfStale = true;
  }
  window.addEventListener('hashchange', () => { if (loaded.perfStale && location.hash === '#performance') { loaded.perfStale = false; renderPerformance(); } });

  syncThreshold();
  route();
  loadSamples();
})();
