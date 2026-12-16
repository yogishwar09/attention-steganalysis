/* Image Steganalysis System: front end for the project's use case and system architecture. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const state = { file: null, sample: null, result: null, heat: 'gradcam', busy: false };
  const placeholders = {};
  $$('[data-stage]').forEach((el) => { placeholders[el.dataset.stage] = el.querySelector('.vis') ? el.querySelector('.vis').innerHTML : null; });

  /* ---------------- theme ---------------- */
  $('#themeBtn').addEventListener('click', () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    document.documentElement.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('steg-theme', document.documentElement.dataset.theme); } catch (e) {}
  });

  /* ---------------- Upload Image ---------------- */
  const isJPEG = (f) => /^image\/jpe?g$/i.test(f.type) || /\.jpe?g$/i.test(f.name);
  function uploadError(msg) { const e = $('#uploadErr'); e.textContent = msg || ''; e.hidden = !msg; }

  function chooseFile(f) {
    if (!f) return;
    if (!isJPEG(f)) { uploadError(`"${f.name}" is not a JPEG. The system accepts JPEG images (.jpg / .jpeg) only.`); return; }
    uploadError('');
    state.file = f; state.sample = null;
    $$('.sample').forEach((b) => b.classList.remove('active'));
    showPreview(URL.createObjectURL(f), f.name, `${(f.size / 1024).toFixed(1)} KB`);
  }

  function chooseSample(s, btn) {
    uploadError('');
    state.sample = s.key; state.file = null;
    $$('.sample').forEach((b) => b.classList.toggle('active', b === btn));
    showPreview(s.url, s.name, `sample from the ${s.kind === 'Cover' ? 'cover' : s.kind + ' stego'} test set`);
  }

  function showPreview(url, name, sizeText) {
    resetAnalysis();
    $('#dropEmpty').hidden = true;
    $('#dropPreview').hidden = false;
    const img = $('#previewImg');
    img.onload = () => {
      $('#fileMeta').innerHTML = `<b>${esc(name)}</b><span>JPEG image · ${img.naturalWidth} × ${img.naturalHeight} px</span>
        <span class="muted">${esc(sizeText)}</span><span class="hint">Image uploaded. Next: Request Steganalysis.</span>`;
    };
    img.src = url;
    $('#requestBtn').disabled = false;
  }

  $('#file').addEventListener('change', (e) => chooseFile(e.target.files[0]));
  const drop = $('#drop');
  ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => chooseFile(e.dataTransfer.files[0]));

  Steg.load().then((info) => {
    $('#modelChip').innerHTML = `Attention CNN · <b>${info.params.toLocaleString('en-US')}</b> parameters`;
    $('#demoChip').hidden = !info.synthetic;
  }).catch(() => { $('#modelChip').textContent = 'Model failed to load: reload the page'; });

  Steg.listSamples().then((list) => {
    if (!list.length) { $('.samples-box').hidden = true; return; }
    $('#samples').innerHTML = list.map((s, i) => `<button class="sample" data-i="${i}" title="${esc(s.name)}">
      <img src="${esc(s.url)}" alt="Sample ${esc(s.name)}" loading="lazy"><span>${esc(s.kind)}</span></button>`).join('');
    $$('.sample').forEach((b) => b.addEventListener('click', () => chooseSample(list[+b.dataset.i], b)));
  });

  /* ---------------- Request Steganalysis ---------------- */
  function setChain(step) {
    const order = ['preprocess', 'analyse', 'classify'];
    $$('#chain li').forEach((li) => {
      const i = order.indexOf(li.dataset.step), k = step === 'done' ? 3 : order.indexOf(step);
      li.classList.toggle('done', i < k); li.classList.toggle('active', i === k);
    });
  }

  function resetAnalysis() {
    state.result = null;
    $('#results').hidden = true;
    setChain(null);
    $$('[data-stage]').forEach((el) => {
      el.classList.add('pending'); el.classList.remove('lit');
      const vis = el.querySelector('.vis');
      if (vis && placeholders[el.dataset.stage] !== null) vis.innerHTML = placeholders[el.dataset.stage];
      const foot = el.querySelector('.foot'); if (foot) foot.textContent = '';
    });
    $('.pills').classList.remove('decided');
    $$('.pill').forEach((p) => p.classList.remove('on'));
    $('#archSub').textContent = 'Each stage shows its output for the analysed image.';
  }

  $('#requestBtn').addEventListener('click', async () => {
    if (state.busy || (!state.file && !state.sample)) return;
    state.busy = true;
    $('#requestBtn').disabled = true;
    resetAnalysis();
    setChain('preprocess');
    try {
      await sleep(350);
      setChain('analyse');
      const data = await Steg.analyze(state.file ? { file: state.file } : { sampleKey: state.sample });
      await sleep(250);
      setChain('classify');
      await sleep(250);
      state.result = data;
      await animatePipeline(data);
      setChain('done');
      renderResults(data);
    } catch (e) {
      setChain(null);
      console.error(e);
      uploadError(e instanceof Steg.UserError ? e.message : `The steganalysis request failed: ${e.message || e}`);
    } finally {
      state.busy = false;
      $('#requestBtn').disabled = false;
    }
  });

  /* ---------------- Proposed System Architecture (live) ---------------- */
  const ms = (v) => (v === null || v === undefined ? '' : ` · ${v < 10 ? v.toFixed(1) : Math.round(v)} ms`);
  const shape = (s) => s.join('×');

  async function animatePipeline(d) {
    const st = d.stages, rep = d.report, P = Object.fromEntries(d.pipeline.map((p) => [p.key, p]));
    const probs = rep.probabilities;
    const fill = {
      input: () => [`<img src="${st.input}" alt="Input JPEG">`, P.input.detail],
      preprocess: () => [`<img src="${st.preprocess}" alt="Decoded and normalised image">`,
        `${shape(P.preprocess.shape)} · range ${P.preprocess.stats.min.toFixed(2)}–${P.preprocess.stats.max.toFixed(2)}${ms(P.preprocess.ms)}`],
      residual: () => [`<img src="${st.residual}" alt="High-pass residual">`, `${shape(P.residual.shape)}${ms(P.residual.ms)}`],
      backbone: () => [`<div class="tiles">${st.backbone.map((s) => `<img src="${s}" alt="">`).join('')}</div>`,
        `${shape(P.backbone.shape)}${ms(P.backbone.ms)}`],
      cbam: () => {
        const w = d.channel_weights, max = Math.max(...w), min = Math.min(...w);
        const bars = w.map((v) => `<i style="height:${(8 + 92 * (v - min) / (max - min || 1)).toFixed(0)}%"></i>`).join('');
        return [`<div class="cbam"><div class="bars" title="Channel attention weights (sorted)">${bars}</div><img src="${st.spatial}" alt="Spatial attention map"></div>`,
          `${shape(P.cbam.shape)}${ms(P.cbam.ms)}`];
      },
      classifier: () => [`<div class="probs">
          <div><span>Cover</span><span class="t"><i style="width:${(probs.cover * 100).toFixed(1)}%;background:var(--cover)"></i></span><span class="mono">${(probs.cover * 100).toFixed(1)}%</span></div>
          <div><span>Stego</span><span class="t"><i style="width:${(probs.stego * 100).toFixed(1)}%;background:var(--stego)"></i></span><span class="mono">${(probs.stego * 100).toFixed(1)}%</span></div></div>`,
        `softmax · 2 classes${ms(P.classifier.ms)}`],
      gradcam: () => [`<img src="${d.heatmaps.gradcam_overlay}" alt="Grad-CAM heatmap">`, `heatmap${ms(P.gradcam.ms)}`],
      report: () => [null, 'classification summary & heatmap'],
    };
    const order = ['input', 'preprocess', 'residual', 'backbone', 'cbam', 'classifier', 'prediction', 'gradcam', 'report'];
    for (const key of order) {
      const el = $(`[data-stage="${key}"]`);
      $$('[data-stage].lit').forEach((x) => x.classList.remove('lit'));
      el.classList.remove('pending'); el.classList.add('lit');
      if (key === 'prediction') {
        const stego = rep.prediction === 'STEGO';
        $('.pills').classList.add('decided');
        $('#pillCover').classList.toggle('on', !stego); $('#pillStego').classList.toggle('on', stego);
        el.querySelector('.foot').textContent = `confidence ${(rep.confidence * 100).toFixed(1)}%`;
      } else {
        const [html, foot] = fill[key]();
        if (html) el.querySelector('.vis').innerHTML = html;
        el.querySelector('.foot').textContent = foot;
      }
      await sleep(170);
    }
    $$('[data-stage].lit').forEach((x) => x.classList.remove('lit'));
    $('#archSub').textContent = `Analysed ${rep.file.split('/').pop()} in ${Math.round(rep.processing_ms)} ms on ${document.querySelector('.chip') ? 'this model' : ''}.`.replace(' on this model', '');
  }

  /* ---------------- View Results ---------------- */
  const HEAT = {
    gradcam: 'Grad-CAM: the regions whose features most influenced the model\'s prediction (gradient-weighted activations of the CBAM-refined features).',
    attention: 'CBAM spatial attention: where the attention module chose to focus, after channel attention selected the informative feature maps.',
  };

  function renderResults(d) {
    const r = d.report, stego = r.prediction === 'STEGO';
    const conf = r.confidence * 100;
    $('#predictionBody').innerHTML = `
      <div class="verdict ${stego ? 'stego' : 'cover'}">
        ${stego
          ? '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17.5v.01"/></svg>'
          : '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/></svg>'}
        <div><b>${stego ? 'Stego image' : 'Cover image'}</b>
          <span>${stego ? 'Hidden data is likely embedded in this JPEG.' : 'No hidden data was detected in this JPEG.'}</span></div>
      </div>
      <dl class="kv pred-meta">
        <dt>Image</dt><dd>${esc(r.file.split('/').pop())}</dd>
        <dt>Predicted class</dt><dd>${stego ? 'Stego' : 'Cover'}</dd>
        <dt>Model</dt><dd>Attention CNN (high-pass residuals + CNN backbone + CBAM)</dd>
      </dl>`;

    const C = 2 * Math.PI * 54;
    const color = stego ? 'var(--stego)' : 'var(--cover)';
    $('#confidenceBody').innerHTML = `
      <div class="gauge">
        <div class="ring" role="img" aria-label="Confidence ${conf.toFixed(1)} percent">
          <svg viewBox="0 0 132 132"><circle cx="66" cy="66" r="54" fill="none" stroke="var(--line-2)" stroke-width="12"/>
            <circle cx="66" cy="66" r="54" fill="none" stroke="${color}" stroke-width="12" stroke-linecap="round"
              stroke-dasharray="${(C * r.confidence).toFixed(1)} ${C.toFixed(1)}"/></svg>
          <div class="val"><div><b>${conf.toFixed(1)}%</b><small>${stego ? 'stego' : 'cover'}</small></div></div>
        </div>
        <div class="probbars">
          <div><div class="lbl"><span>Cover</span><span class="mono">${(r.probabilities.cover * 100).toFixed(2)}%</span></div>
            <div class="t"><i style="width:${(r.probabilities.cover * 100).toFixed(1)}%;background:var(--cover)"></i></div></div>
          <div><div class="lbl"><span>Stego</span><span class="mono">${(r.probabilities.stego * 100).toFixed(2)}%</span></div>
            <div class="t"><i style="width:${(r.probabilities.stego * 100).toFixed(1)}%;background:var(--stego)"></i></div></div>
        </div>
      </div>
      <p class="conf-note">The confidence score is the classification layer's softmax probability for the predicted class.
        ${conf < 65 ? '<b>Low confidence:</b> treat this result with caution.' : ''}</p>`;

    const [w, h] = r.size;
    $('#vBase').src = d.stages.input;
    $('#vBoxes').innerHTML = r.suspicious_regions.map((g, i) =>
      `<div class="box" style="left:${g.x / w * 100}%;top:${g.y / h * 100}%;width:${g.width / w * 100}%;height:${g.height / h * 100}%"><b>${i + 1}</b></div>`).join('');
    $('#regionRows').innerHTML = r.suspicious_regions.map((g, i) =>
      `<tr><td>${i + 1}</td><td class="mono">${g.x}, ${g.y}</td><td class="mono">${g.width} × ${g.height}</td><td class="r">${g.score.toFixed(3)}</td></tr>`).join('');
    setHeat(state.heat);

    const q = r.jpeg_quality_estimate;
    $('#reportSummary').innerHTML = `
      <dt>File</dt><dd>${esc(r.file.split('/').pop())}</dd>
      <dt>SHA-256</dt><dd class="mono">${esc(r.sha256 || '')}</dd>
      <dt>Format</dt><dd>JPEG${q ? `, estimated quality ${q}` : ''}</dd>
      <dt>Dimensions</dt><dd>${r.analysed_region ? `${r.original_size[0]} × ${r.original_size[1]} px (analysed a ${w} × ${h} centre crop)` : `${w} × ${h} px`}</dd>
      <dt>Prediction</dt><dd><b style="color:${color}">${stego ? 'Stego' : 'Cover'}</b></dd>
      <dt>Confidence score</dt><dd>${conf.toFixed(2)}%</dd>
      <dt>Analysed at</dt><dd>${esc(r.analysed_at)} (${Math.round(r.processing_ms)} ms)</dd>`;
    $('#pdfBtn').href = '#'; $('#pdfDl').href = '#'; $('#jsonDl').href = '#';

    $('#results').hidden = false;
    $('#results').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function setHeat(kind) {
    state.heat = kind;
    $$('[data-heat]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.heat === kind));
    if (!state.result) return;
    $('#vHeat').src = state.result.heatmaps[kind];
    $('#vHeat').style.opacity = $('#opacity').value;
    $('#heatDesc').textContent = HEAT[kind];
  }
  $$('[data-heat]').forEach((b) => b.addEventListener('click', () => setHeat(b.dataset.heat)));
  $('#opacity').addEventListener('input', (e) => { $('#vHeat').style.opacity = e.target.value; });
  $('#boxes').addEventListener('change', (e) => { $('#vBoxes').style.display = e.target.checked ? '' : 'none'; });

  /* ---------------- Generate Forensic Report (built in the browser) ---------------- */
  function saveBlob(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }
  const reportName = () => `${Steg.stem(state.result.report.file)}_forensic_report`;
  $('#pdfBtn').addEventListener('click', async (e) => {
    e.preventDefault(); if (!state.result) return;
    const win = window.open('', '_blank');
    const blob = await Steg.reportPDF(state.result.id);
    const url = URL.createObjectURL(blob);
    if (win) win.location.href = url; else saveBlob(blob, reportName() + '.pdf');
  });
  $('#pdfDl').addEventListener('click', async (e) => {
    e.preventDefault(); if (!state.result) return;
    saveBlob(await Steg.reportPDF(state.result.id), reportName() + '.pdf');
  });
  $('#jsonDl').addEventListener('click', (e) => {
    e.preventDefault(); if (!state.result) return;
    saveBlob(Steg.reportJSON(state.result.id), reportName() + '.json');
  });

  /* ---------------- loop back: analyse another image ---------------- */
  $('#againBtn').addEventListener('click', () => {
    resetAnalysis();
    state.file = null; state.sample = null;
    $('#file').value = '';
    $('#dropEmpty').hidden = false; $('#dropPreview').hidden = true;
    $$('.sample').forEach((b) => b.classList.remove('active'));
    $('#requestBtn').disabled = true;
    $('#upload').scrollIntoView({ behavior: 'smooth', block: 'start' });
  });

  resetAnalysis();
})();
