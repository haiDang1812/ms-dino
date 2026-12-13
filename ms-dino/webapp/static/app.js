'use strict';
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const S = {
  status: null,
  category: null,
  samples: [],
  filter: 'all',
  current: null,          // the result on screen
  currentSample: null,
  busy: false,
  history: [],
  verdicts: {},           // sample path -> OK/NG
  layers: { heatmap: true, mask: true, boxes: true, gt: false },
  compare: false,
  split: 0.5,
};

const ICONS = {
  OK: '<path d="M5 12.5l4.2 4.2L19 7" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>',
  NG: '<path d="M12 3.5 2.8 19.5h18.4L12 3.5z" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/><path d="M12 10v4.2" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/><circle cx="12" cy="17" r="1.3" fill="currentColor"/>',
};

// ---------------------------------------------------------------- utils
function toast(msg, kind = 'error', ms = 4200) {
  const t = $('#toast');
  t.textContent = msg;
  t.className = 'toast ' + kind;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), ms);
}
const fmt = (x, d = 2) => (x == null || isNaN(x) ? '—' : Number(x).toFixed(d));
function pct(x) {
  if (x == null) return '—';
  if (x === 0) return '0%';
  if (x < 0.01) return '<0.01%';
  return x.toFixed(x < 1 ? 2 : 1) + '%';
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.status + ' ' + r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}
function tick() {
  $('#clock').textContent = new Date().toLocaleTimeString([], { hour12: false });
}

// ---------------------------------------------------------------- status
async function pollStatus() {
  let st;
  try { st = await api('api/status'); }
  catch (e) {
    setPill('error', 'Server unreachable');
    return setTimeout(pollStatus, 3000);
  }
  S.status = st;
  const pill = { ready: ['ready', 'Model ready'], loading: ['loading', 'Loading model…'],
                 error: ['error', 'Model failed'], idle: ['loading', 'Starting…'] }[st.state];
  setPill(pill[0], pill[1] + (st.mock ? ' · mock' : ''), st.error);

  if (st.info && st.info.gpu) {
    $('#pill-gpu').hidden = false;
    $('#pill-gpu').textContent = st.info.gpu.replace('NVIDIA ', '').replace('GeForce ', '');
  }
  if (st.gpu_mem) {
    $('#pill-mem').hidden = false;
    $('#pill-mem').textContent = `VRAM ${st.gpu_mem.used_gb.toFixed(1)} / ${st.gpu_mem.total_gb.toFixed(0)} GB`;
  }
  renderCategories(st.categories);
  if (st.state === 'error') toast(st.error || 'model failed to load', 'error', 10000);
  setTimeout(pollStatus, st.state === 'ready' ? 8000 : 1500);
}
function setPill(cls, text, title) {
  const p = $('#pill-engine');
  p.className = 'pill ' + cls;
  p.querySelector('span').textContent = text;
  p.title = title || '';
}

// ---------------------------------------------------------------- categories
function renderCategories(cats) {
  const box = $('#categories');
  if (!cats.length) {
    box.innerHTML = `<div class="empty">No banks found in<br><code class="mono">${S.status.banks_dir}</code></div>`;
    return;
  }
  const sig = cats.map((c) => c.name + c.loaded).join('|');
  if (box.dataset.sig === sig) return;
  box.dataset.sig = sig;
  box.innerHTML = '';
  for (const c of cats) {
    const b = document.createElement('button');
    b.className = 'cat' + (c.name === S.category ? ' on' : '') + (c.loaded ? ' loaded' : '');
    b.title = c.loaded ? 'bank on GPU' : 'bank loads on first inspection';
    b.innerHTML = `<div class="c-name">${c.name.replace(/_/g, ' ')}</div>
      <div class="c-meta">τ ${c.threshold != null ? fmt(c.threshold, 1) : '—'} · ${c.size_mb.toFixed(0)} MB</div><i class="c-hot"></i>`;
    b.onclick = () => selectCategory(c.name);
    box.appendChild(b);
  }
  if (!S.category) selectCategory(cats[0].name);
}

async function selectCategory(name) {
  if (S.category === name) return;
  S.category = name;
  S.currentSample = null;
  $$('.cat').forEach((el) => el.classList.toggle('on', el.querySelector('.c-name').textContent === name.replace(/_/g, ' ')));
  $('#v-cat').textContent = name.replace(/_/g, ' ');
  const box = $('#samples');
  if (!S.status || !S.status.has_samples) {
    $('#sample-hint').textContent = '';
    box.innerHTML = '<div class="empty" style="grid-column:1/-1">Set MSDS_DATA to browse dataset samples.</div>';
    return;
  }
  box.innerHTML = '<div class="empty" style="grid-column:1/-1">Loading…</div>';
  try { S.samples = await api('api/samples?category=' + encodeURIComponent(name)); }
  catch (e) { S.samples = []; }
  renderSamples();
}

function visibleSamples() {
  return S.samples.filter((s) => S.filter === 'all' || s.label === S.filter);
}
function renderSamples() {
  const box = $('#samples');
  const list = visibleSamples();
  $('#sample-hint').textContent = list.length ? `${list.length} images` : '';
  if (!list.length) {
    box.innerHTML = '<div class="empty" style="grid-column:1/-1">No samples for this filter.</div>';
    return;
  }
  box.innerHTML = '';
  for (const s of list) {
    const b = document.createElement('button');
    b.className = 'sample' + (s.path === S.currentSample ? ' on' : '');
    b.dataset.path = s.path;
    b.style.backgroundImage = `url("api/thumb?path=${encodeURIComponent(s.path)}")`;
    b.title = s.path;
    const label = s.label ? `<span class="tag ${s.label}">${s.label}</span>` : `<span class="tag">${s.split.split('/')[0].replace('test_', '')}</span>`;
    const v = S.verdicts[s.path];
    b.innerHTML = label + (v ? `<i class="res ${v}"></i>` : '');
    b.onclick = () => inspectSample(s.path);
    box.appendChild(b);
  }
}

// ---------------------------------------------------------------- inspect
function inspectSample(path) {
  S.currentSample = path;
  $$('.sample').forEach((el) => el.classList.toggle('on', el.dataset.path === path));
  const fd = new FormData();
  fd.append('sample', path);
  run(fd, path.split('/').pop());
}
function inspectFile(file) {
  if (!file || !file.type.startsWith('image/') && !/\.(tiff?|bmp)$/i.test(file.name)) {
    return toast('That is not an image file.');
  }
  S.currentSample = null;
  $$('.sample').forEach((el) => el.classList.remove('on'));
  const fd = new FormData();
  fd.append('file', file, file.name || 'pasted.png');
  run(fd, file.name || 'pasted image');
}

async function run(fd, name) {
  if (!S.category) return toast('Pick a product line first.');
  if (!S.status || S.status.state !== 'ready') return toast('The model is still loading — one moment.', 'info');
  if (S.busy) return;
  S.busy = true;
  fd.append('category', S.category);
  fd.append('refine', $('#refine').checked ? 'true' : 'false');

  const loaded = (S.status.categories.find((c) => c.name === S.category) || {}).loaded;
  $('#scan-title').textContent = loaded ? 'Inspecting…' : `Loading ${S.category.replace(/_/g, ' ')} memory bank…`;
  $('#scan-sub').textContent = `${name} · 34 windows · 2 scales${$('#refine').checked ? ' · SAM' : ''}`;
  $('#scan').hidden = false;
  $('#placeholder').hidden = true;
  if (!loaded) setTimeout(() => { if (S.busy) $('#scan-title').textContent = 'Inspecting…'; }, 2500);

  try {
    const res = await api('api/inspect', { method: 'POST', body: fd });
    res.sample = S.currentSample;
    res.at = new Date();
    show(res);
    pushHistory(res);
    if (res.sample) {
      S.verdicts[res.sample] = res.verdict;
      const el = $(`.sample[data-path="${CSS.escape(res.sample)}"]`);
      if (el && !el.querySelector('.res')) el.insertAdjacentHTML('beforeend', `<i class="res ${res.verdict}"></i>`);
    }
    const cat = S.status.categories.find((c) => c.name === res.category);
    if (cat) cat.loaded = true;
    renderCategories(S.status.categories);
  } catch (e) {
    toast('Inspection failed: ' + e.message);
    if (!S.current) $('#placeholder').hidden = false;
  } finally {
    S.busy = false;
    $('#scan').hidden = true;
  }
}

// ---------------------------------------------------------------- render result
function show(res) {
  S.current = res;
  const im = res.images;
  $('#canvas').hidden = false;
  $('#placeholder').hidden = true;
  $('#legend').hidden = false;
  $('#img-orig').src = im.original;
  $('#img-heat').src = im.heatmap;
  $('#img-mask').src = im.mask;
  $('#img-gt').hidden = !im.gt;
  if (im.gt) $('#img-gt').src = im.gt;
  $('#btn-gt').disabled = !im.gt;
  if (!im.gt) S.layers.gt = false;
  $('#lg-gt').hidden = !im.gt;
  $('#filename').textContent = res.name;
  $('#btn-download').disabled = false;
  drawBoxes(res);
  applyLayers();

  // verdict
  const v = $('#verdict');
  v.className = 'verdict ' + res.verdict;
  void v.offsetWidth; v.classList.add('pop');
  $('#v-icon').innerHTML = ICONS[res.verdict];
  $('#v-main').textContent = res.verdict === 'OK' ? 'PASS' : 'DEFECT';
  $('#v-cat').textContent = res.category.replace(/_/g, ' ');
  $('#v-sub').textContent = res.verdict === 'OK'
    ? 'No region exceeds the calibrated threshold'
    : `${res.n_regions} region${res.n_regions === 1 ? '' : 's'} · ${pct(res.defect_pct)} of the surface`;

  // gauge spans 0.5x..1.5x tau with tau in the middle: scores of this model
  // live in a narrow band (normal ~0.7x, defects ~1.05-1.35x).
  const fill = Math.min(1, Math.max(0.02, res.ratio - 0.5));
  $('#g-fill').style.width = (fill * 100).toFixed(1) + '%';
  $('#g-fill').classList.toggle('over', res.ratio >= 1);
  $('#g-score').innerHTML = `${fmt(res.score, 1)}<small>${fmt(res.ratio, 2)}× τ</small>`;
  $('#g-thr').textContent = fmt(res.threshold, 1);

  // metrics
  $('#m-area').innerHTML = pct(res.defect_pct);
  $('#m-regions').textContent = res.n_regions;
  const t = res.timing;
  $('#m-time').innerHTML = `${fmt(t.inference_s, 2)}<small> s</small>` +
    (t.bank_load_s > 0.2 ? `<small> +${fmt(t.bank_load_s, 1)} load</small>` : '');
  $('#m-res').innerHTML = `${res.size[0]}<small>×</small>${res.size[1]}`;

  renderRegions(res);

  // provenance
  const p = res.provenance || {};
  const rows = [['backbone', p.backbone], ['scales', JSON.stringify(p.scales)],
                ['bank size', p.bank_size], ['seed', p.seed], ['fitted', p.fitted_at],
                ['SAM refine', res.refine ? 'on' : 'off'],
                ['device', S.status.info.gpu]];
  $('#prov').innerHTML = rows.filter((r) => r[1] != null && r[1] !== 'undefined')
    .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');

  $$('.h-item').forEach((el) => el.classList.toggle('on', el._res === res));
}

function drawBoxes(res) {
  const svg = $('#boxes');
  const { width: W, height: H } = res.images;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const pad = 4;
  svg.innerHTML = res.regions.map((r) => {
    const [x0, y0, x1, y1] = r.box_view;
    const x = Math.max(0, x0 - pad), y = Math.max(0, y0 - pad);
    const w = Math.min(W, x1 + pad) - x, h = Math.min(H, y1 + pad) - y;
    const ty = y > 18 ? y - 16 : y + h + 2;
    return `<g data-id="${r.id}"><rect class="box" x="${x}" y="${y}" width="${w}" height="${h}" rx="3"/>
      <g class="tag"><rect x="${x}" y="${ty}" width="${String(r.id).length * 7 + 12}" height="15" rx="3"/>
      <text x="${x + 6}" y="${ty + 11}">${r.id}</text></g></g>`;
  }).join('');
}

function renderRegions(res) {
  const box = $('#regions');
  if (!res.regions.length) {
    box.innerHTML = `<div class="ok-note"><svg width="18" height="18" viewBox="0 0 24 24">${ICONS.OK}</svg>No defect regions detected</div>`;
    return;
  }
  const maxPeak = Math.max(...res.regions.map((r) => r.peak));
  box.innerHTML = '';
  for (const r of res.regions) {
    const el = document.createElement('div');
    el.className = 'reg';
    const [x0, y0, x1, y1] = r.box;
    el.innerHTML = `<span class="r-id">${r.id}</span>
      <div class="r-main">${pct(r.area_pct)} <span class="muted">· ${r.area_px.toLocaleString()} px</span>
        <small>${x1 - x0}×${y1 - y0} @ (${x0}, ${y0})</small></div>
      <div title="peak ${fmt(r.peak, 1)}"><div class="r-bar"><i style="width:${(r.peak / maxPeak * 100).toFixed(0)}%"></i></div>
        <small class="mono muted" style="font-size:10.5px">${fmt(r.peak / res.threshold, 2)}×τ</small></div>`;
    el.onmouseenter = () => highlight(r.id, true);
    el.onmouseleave = () => highlight(r.id, false);
    box.appendChild(el);
  }
}
function highlight(id, on) {
  const g = $(`#boxes g[data-id="${id}"] rect.box`);
  if (g) g.classList.toggle('hl', on);
}

// ---------------------------------------------------------------- layers / compare
function applyLayers() {
  const op = $('#opacity').value / 100;
  $('#img-heat').style.opacity = op;
  $('#img-heat').classList.toggle('layer-off', !S.layers.heatmap);
  $('#img-mask').classList.toggle('layer-off', !S.layers.mask);
  $('#boxes').classList.toggle('layer-off', !S.layers.boxes);
  $('#img-gt').classList.toggle('layer-off', !S.layers.gt);
  $$('#layers button').forEach((b) => b.classList.toggle('on', !!S.layers[b.dataset.layer]));
  $('#split').hidden = !S.compare;
  $('#btn-compare').classList.toggle('on', S.compare);
  const left = (S.compare ? S.split * 100 : 0).toFixed(2);
  $('#ov').style.clipPath = S.compare ? `inset(0 0 0 ${left}%)` : '';
  $('#split').style.left = left + '%';
}
function toggleLayer(name) {
  if (name === 'gt' && $('#btn-gt').disabled) return;
  S.layers[name] = !S.layers[name];
  applyLayers();
}

function initSplitDrag() {
  const canvas = $('#canvas');
  let drag = false;
  const move = (e) => {
    if (!drag) return;
    const r = canvas.getBoundingClientRect();
    const x = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;
    S.split = Math.min(1, Math.max(0, x / r.width));
    applyLayers();
  };
  $('#split').addEventListener('pointerdown', (e) => { drag = true; e.preventDefault(); });
  canvas.addEventListener('pointerdown', (e) => { if (S.compare) { drag = true; move(e); } });
  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', () => (drag = false));
}

// ---------------------------------------------------------------- history
function pushHistory(res) {
  S.history.unshift(res);
  if (S.history.length > 60) S.history.pop();
  const list = $('#hist');
  if (list.querySelector('.empty')) list.innerHTML = '';
  const b = document.createElement('button');
  b.className = 'h-item on';
  b._res = res;
  b.style.backgroundImage = `url(${res.images.original})`;
  b.title = `${res.category} · ${res.name} · ${res.at.toLocaleTimeString()}`;
  b.innerHTML = `<span class="h-badge ${res.verdict}">${res.verdict === 'OK' ? 'PASS' : 'NG'}</span>
    <span class="h-cap">${res.name}</span>`;
  b.onclick = () => show(res);
  $$('.h-item').forEach((el) => el.classList.remove('on'));
  list.prepend(b);
  while (list.children.length > 60) list.lastChild.remove();

  const n = S.history.length;
  const ok = S.history.filter((h) => h.verdict === 'OK').length;
  $('#s-total').textContent = n;
  $('#s-ok').textContent = ok;
  $('#s-ng').textContent = n - ok;
  $('#s-yield').textContent = ((ok / n) * 100).toFixed(0) + '%';
}

// ---------------------------------------------------------------- report export
async function download() {
  const res = S.current;
  if (!res) return;
  const load = (src) => new Promise((ok) => { const i = new Image(); i.onload = () => ok(i); i.src = src; });
  const { width: W, height: H } = res.images;
  const head = 64;
  const c = document.createElement('canvas');
  c.width = W; c.height = H + head;
  const g = c.getContext('2d');
  g.fillStyle = '#0b0e13'; g.fillRect(0, 0, W, head);
  g.drawImage(await load(res.images.original), 0, head);
  if (S.layers.heatmap) { g.globalAlpha = $('#opacity').value / 100; g.globalCompositeOperation = 'screen'; g.drawImage(await load(res.images.heatmap), 0, head); }
  g.globalAlpha = 1; g.globalCompositeOperation = 'source-over';
  if (S.layers.mask) g.drawImage(await load(res.images.mask), 0, head);
  if (S.layers.gt && res.images.gt) g.drawImage(await load(res.images.gt), 0, head);
  if (S.layers.boxes) {
    g.strokeStyle = '#ff3b5c'; g.lineWidth = 2; g.font = '600 13px JetBrains Mono, monospace';
    for (const r of res.regions) {
      const [x0, y0, x1, y1] = r.box_view;
      g.strokeRect(x0 - 4, head + y0 - 4, x1 - x0 + 8, y1 - y0 + 8);
      g.fillStyle = '#ff3b5c'; g.fillRect(x0 - 4, head + y0 - 22, 22, 17);
      g.fillStyle = '#fff'; g.fillText(r.id, x0 + 2, head + y0 - 9);
    }
  }
  g.fillStyle = res.verdict === 'OK' ? '#22c58b' : '#ff3b5c';
  g.font = '800 28px Inter, sans-serif';
  g.fillText(res.verdict === 'OK' ? 'PASS' : 'DEFECT', 20, 42);
  g.fillStyle = '#8a94a6'; g.font = '13px JetBrains Mono, monospace';
  g.fillText(`${res.category} · ${res.name} · score ${fmt(res.score, 1)} (${fmt(res.ratio, 2)}×τ) · area ${pct(res.defect_pct)} · ${res.at.toLocaleString()}`, 170, 40);
  const a = document.createElement('a');
  a.download = `inspection_${res.category}_${res.name.replace(/\.[^.]+$/, '')}.png`;
  a.href = c.toDataURL('image/png');
  a.click();
}

// ---------------------------------------------------------------- wiring
function step(dir) {
  const list = visibleSamples();
  if (!list.length || S.busy) return;
  let i = list.findIndex((s) => s.path === S.currentSample);
  i = i < 0 ? 0 : (i + dir + list.length) % list.length;
  inspectSample(list[i].path);
  const el = $(`.sample[data-path="${CSS.escape(list[i].path)}"]`);
  if (el) el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function init() {
  tick(); setInterval(tick, 1000);
  pollStatus();

  const drop = $('#drop');
  $('#file').onchange = (e) => { if (e.target.files[0]) inspectFile(e.target.files[0]); e.target.value = ''; };
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') $('#file').click(); });
  ['dragenter', 'dragover'].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); if (ev === 'drop' || !e.relatedTarget) drop.classList.remove('over'); }));
  document.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) inspectFile(f); });
  document.addEventListener('paste', (e) => {
    const item = [...(e.clipboardData || {}).items || []].find((i) => i.type.startsWith('image/'));
    if (item) inspectFile(item.getAsFile());
  });

  $$('#layers button').forEach((b) => (b.onclick = () => toggleLayer(b.dataset.layer)));
  $('#opacity').oninput = applyLayers;
  $('#btn-compare').onclick = () => { S.compare = !S.compare; applyLayers(); };
  $('#btn-download').onclick = download;
  $$('#sample-filter button').forEach((b) => (b.onclick = () => {
    S.filter = b.dataset.f;
    $$('#sample-filter button').forEach((x) => x.classList.toggle('on', x === b));
    renderSamples();
  }));
  initSplitDrag();

  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, textarea') || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'arrowright') { e.preventDefault(); step(1); }
    else if (k === 'arrowleft') { e.preventDefault(); step(-1); }
    else if (k === 'h') toggleLayer('heatmap');
    else if (k === 'm') toggleLayer('mask');
    else if (k === 'b') toggleLayer('boxes');
    else if (k === 'g') toggleLayer('gt');
    else if (k === 'c' && S.current) { S.compare = !S.compare; applyLayers(); }
  });
  applyLayers();
}
init();
