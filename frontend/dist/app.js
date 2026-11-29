/* Crop Leaf Disease Classifier — plain vanilla JavaScript.
   No frameworks, no bundler, no npm. Talks to the Flask backend
   over relative /api paths, so it works both from a dev server
   and when served by Flask itself (backend/app.py serves dist/). */
'use strict';

/* ---------- small helpers ---------- */

function $(id) { return document.getElementById(id); }

function esc(text) {
  return String(text == null ? '' : text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatNumber(n) {
  return typeof n === 'number' ? n.toLocaleString('en-US') : '—';
}

function formatPct(confidence) {
  if (typeof confidence !== 'number') return '—';
  return (confidence * 100).toFixed(1) + '%';
}

/* Human-readable disease name: "Bacterial blight" from "Bacterial_blight",
   "healthy" from the ___healthy suffix. */
function prettyDisease(name) {
  if (!name) return 'Unknown';
  var parts = name.split('___');
  var disease = parts.length > 1 ? parts[1] : name;
  return disease.replace(/_/g, ' ').replace(/\b\w/g, function (c) { return c.toUpperCase(); });
}

function parseClassName(name) {
  var parts = String(name || '').split('___');
  return {
    crop: parts.length > 1 ? parts[0].replace(/_/g, ' ') : 'Unknown',
    disease: parts.length > 1 ? parts[1].replace(/_/g, ' ') : String(name || ''),
    healthy: String(name || '').indexOf('___healthy') !== -1
  };
}

async function fetchJSON(path) {
  var res = await fetch(path);
  var data = null;
  try { data = await res.json(); } catch (e) { data = null; }
  if (!res.ok) {
    var msg = (data && data.error) ? data.error : ('Request failed (HTTP ' + res.status + ')');
    throw new Error(msg);
  }
  return data;
}

/* ---------- state (browser memory only) ---------- */

var recentPredictions = [];   /* newest first, max 10 */
var allClasses = [];          /* from GET /api/classes */
var selectedFile = null;
var previewUrl = null;

/* Focus crops for this project, shown first in the crop filter. */
var FOCUS_CROPS = ['Cotton', 'Rice', 'Wheat', 'Maize'];

/* ---------- tabs ---------- */

function switchTab(name) {
  var tabs = document.querySelectorAll('.tab');
  for (var i = 0; i < tabs.length; i++) {
    var active = tabs[i].getAttribute('data-tab') === name;
    tabs[i].classList.toggle('active', active);
    tabs[i].setAttribute('aria-selected', active ? 'true' : 'false');
  }
  var pages = document.querySelectorAll('.page');
  for (var j = 0; j < pages.length; j++) {
    var show = pages[j].id === 'page-' + name;
    pages[j].classList.toggle('active', show);
    pages[j].hidden = !show;
  }
}

document.querySelectorAll('.tab').forEach(function (btn) {
  btn.addEventListener('click', function () { switchTab(btn.getAttribute('data-tab')); });
});

/* ---------- dashboard ---------- */

function setBackendStatus(ok, detail) {
  var el = $('backend-status');
  el.classList.remove('status-loading', 'status-ok', 'status-down');
  if (ok) {
    el.classList.add('status-ok');
    el.textContent = '● Backend connected — ' + detail;
  } else {
    el.classList.add('status-down');
    el.textContent = '● Backend not reachable — ' + detail +
      ' The dashboard still works, but live data and predictions need the backend running (python backend/app.py).';
  }
}

async function loadDashboard() {
  var health = null, stats = null;
  try {
    health = await fetchJSON('/api/health');
  } catch (e) {
    setBackendStatus(false, 'could not reach the API at /api/health (' + e.message + ').');
    renderCropChips(null);
    return;
  }

  var modelNote = health.model_loaded ? 'Model loaded — ready to predict' : 'Model not loaded yet — train it first';
  setBackendStatus(true, 'status ok · ' + (health.num_classes || 0) + ' classes · ' + modelNote);

  try {
    stats = await fetchJSON('/api/stats');
  } catch (e) {
    stats = null;
  }

  if (stats) {
    $('stat-classes').textContent = formatNumber(stats.dataset ? stats.dataset.classes : health.num_classes);
    $('stat-crops').textContent = formatNumber(stats.dataset ? stats.dataset.crops : null);
    $('stat-images').textContent = formatNumber(stats.dataset ? stats.dataset.total_images : null);
    $('stat-model').textContent = stats.model ? (stats.model.name || 'MobileNetV2') : 'MobileNetV2';
    var trained = stats.model && stats.model.trained_images;
    $('stat-model-note').textContent = trained
      ? 'input 224×224 · trained on ' + formatNumber(trained) + ' images'
      : 'input 224×224 · image classifier';
    renderCropChips(stats.classes_by_crop || null);
  } else {
    $('stat-classes').textContent = formatNumber(health.num_classes);
    $('stat-model').textContent = 'MobileNetV2';
    $('stat-model-note').textContent = 'input 224×224 · image classifier';
    renderCropChips(null);
  }
}

function renderCropChips(byCrop) {
  var el = $('crop-chips');
  if (!byCrop || Object.keys(byCrop).length === 0) {
    el.innerHTML = '<p class="muted">Class counts per crop are not available right now.</p>';
    return;
  }
  var crops = Object.keys(byCrop).sort();
  el.innerHTML = crops.map(function (crop) {
    return '<span class="chip">' + esc(crop) + ' · ' + esc(byCrop[crop]) + '</span>';
  }).join('');
}

function renderRecent() {
  var el = $('recent-list');
  if (recentPredictions.length === 0) {
    el.innerHTML = '<li class="muted">No predictions yet. Go to <strong>Analyze Leaf</strong> and upload a leaf photo.</li>';
    return;
  }
  el.innerHTML = recentPredictions.map(function (p) {
    return '<li><span><strong>' + esc(p.disease) + '</strong> — ' + esc(p.crop) +
      ' <span class="badge ' + (p.healthy ? 'badge-healthy' : 'badge-diseased') + '">' +
      (p.healthy ? 'Healthy' : 'Diseased') + '</span></span>' +
      '<span>' + esc(formatPct(p.confidence)) + ' · <span class="recent-time">' + esc(p.time) + '</span></span></li>';
  }).join('');
}

function addRecent(result) {
  recentPredictions.unshift({
    disease: result.disease || prettyDisease(result.predicted_class),
    crop: result.crop || 'Unknown',
    healthy: !!result.healthy,
    confidence: result.confidence,
    time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  });
  if (recentPredictions.length > 10) recentPredictions.length = 10;
  renderRecent();
}

/* ---------- analyze leaf ---------- */

var dropzone = $('dropzone');
var fileInput = $('file-input');

dropzone.addEventListener('click', function () { fileInput.click(); });
dropzone.addEventListener('keydown', function (e) {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});
['dragenter', 'dragover'].forEach(function (evt) {
  dropzone.addEventListener(evt, function (e) { e.preventDefault(); dropzone.classList.add('drag-over'); });
});
['dragleave', 'drop'].forEach(function (evt) {
  dropzone.addEventListener(evt, function (e) { e.preventDefault(); dropzone.classList.remove('drag-over'); });
});
dropzone.addEventListener('drop', function (e) {
  var files = e.dataTransfer && e.dataTransfer.files;
  if (files && files.length > 0) setSelectedFile(files[0]);
});
fileInput.addEventListener('change', function () {
  if (fileInput.files && fileInput.files.length > 0) setSelectedFile(fileInput.files[0]);
});

function setSelectedFile(file) {
  if (!file || file.type.indexOf('image/') !== 0) {
    showAnalyzeError('Please choose an image file (JPG, PNG or similar).');
    return;
  }
  selectedFile = file;
  hideAnalyzeError();
  $('result-card').hidden = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  $('preview-img').src = previewUrl;
  $('preview-wrap').hidden = false;
  $('analyze-btn').disabled = false;
}

$('remove-image').addEventListener('click', function () {
  selectedFile = null;
  fileInput.value = '';
  if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  $('preview-wrap').hidden = true;
  $('result-card').hidden = true;
  $('analyze-btn').disabled = true;
  hideAnalyzeError();
});

function showAnalyzeError(msg) {
  var el = $('analyze-error');
  el.textContent = msg;
  el.hidden = false;
}
function hideAnalyzeError() { $('analyze-error').hidden = true; }

$('analyze-btn').addEventListener('click', async function () {
  if (!selectedFile) return;
  var btn = $('analyze-btn');
  btn.disabled = true;
  $('analyze-loading').hidden = false;
  hideAnalyzeError();
  $('result-card').hidden = true;

  try {
    var form = new FormData();
    form.append('image', selectedFile);
    var res = await fetch('/api/predict', { method: 'POST', body: form });
    var data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      var msg = (data && data.error) ? data.error : ('Prediction failed (HTTP ' + res.status + ')');
      if (res.status === 503) msg += ' The model has not been trained/loaded yet.';
      throw new Error(msg);
    }
    showResult(data);
    addRecent(data);
  } catch (e) {
    if (e instanceof TypeError) {
      showAnalyzeError('Could not reach the backend. Make sure the Flask server is running (python backend/app.py, http://localhost:5000) and try again.');
    } else {
      showAnalyzeError(e.message);
    }
  } finally {
    btn.disabled = false;
    $('analyze-loading').hidden = true;
  }
});

function showResult(data) {
  var disease = data.disease || prettyDisease(data.predicted_class);
  var badge = $('result-badge');
  badge.textContent = data.healthy ? 'Healthy' : 'Diseased';
  badge.className = 'badge ' + (data.healthy ? 'badge-healthy' : 'badge-diseased');
  $('result-disease').textContent = disease;
  $('result-crop').textContent = data.crop || 'Unknown';
  $('result-confidence').textContent = formatPct(data.confidence);
  $('result-confidence-bar').style.width = (typeof data.confidence === 'number'
    ? Math.max(0, Math.min(100, data.confidence * 100)) : 0) + '%';

  var top3 = $('result-top3');
  if (Array.isArray(data.top3) && data.top3.length > 0) {
    top3.innerHTML = data.top3.map(function (item) {
      var label = prettyDisease(item.class);
      var pct = formatPct(item.confidence);
      var width = typeof item.confidence === 'number'
        ? Math.max(0, Math.min(100, item.confidence * 100)) : 0;
      return '<div class="top3-row"><div class="top3-label"><span>' + esc(label) +
        '</span><strong>' + esc(pct) + '</strong></div>' +
        '<div class="bar"><div class="bar-fill" style="width:' + width + '%"></div></div></div>';
    }).join('');
  } else {
    top3.innerHTML = '<p class="muted">No other predictions returned.</p>';
  }

  var analysis = data.analysis || {};
  $('result-level').textContent = analysis.confidence_level || '—';
  $('result-severity').textContent = analysis.severity || '—';
  $('result-recommendation').textContent = analysis.recommendation || '—';
  $('result-card').hidden = false;
  $('result-card').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/* ---------- classes page ---------- */

function buildCropFilter() {
  var select = $('class-crop');
  var crops = [];
  allClasses.forEach(function (c) {
    var crop = (c.crop || parseClassName(c.name).crop);
    if (crops.indexOf(crop) === -1) crops.push(crop);
  });
  /* Focus crops first (Cotton, Rice, Wheat, Maize), then any others. */
  crops.sort(function (a, b) {
    var ai = FOCUS_CROPS.indexOf(a), bi = FOCUS_CROPS.indexOf(b);
    if (ai !== -1 && bi !== -1) return ai - bi;
    if (ai !== -1) return -1;
    if (bi !== -1) return 1;
    return a.localeCompare(b);
  });
  var current = select.value || 'all';
  select.innerHTML = '<option value="all">All crops</option>' +
    crops.map(function (crop) {
      return '<option value="' + esc(crop) + '">' + esc(crop) + '</option>';
    }).join('');
  select.value = crops.indexOf(current) !== -1 ? current : 'all';
}

function renderClasses() {
  var list = $('classes-list');
  var countEl = $('classes-count');
  var query = $('class-search').value.trim().toLowerCase();
  var cropFilter = $('class-crop').value;
  var healthFilter = $('class-health').value;

  var filtered = allClasses.filter(function (c) {
    var info = parseClassName(c.name);
    var crop = c.crop || info.crop;
    var disease = (c.disease || info.disease || '').toLowerCase();
    var name = (c.name || '').toLowerCase();
    if (cropFilter !== 'all' && crop !== cropFilter) return false;
    if (healthFilter === 'healthy' && !c.healthy) return false;
    if (healthFilter === 'diseased' && c.healthy) return false;
    if (query && name.indexOf(query) === -1 && disease.indexOf(query) === -1 && crop.toLowerCase().indexOf(query) === -1) return false;
    return true;
  });

  countEl.textContent = filtered.length === allClasses.length
    ? allClasses.length + ' classes'
    : filtered.length + ' of ' + allClasses.length + ' classes';

  if (filtered.length === 0) {
    list.innerHTML = '<p class="muted">No classes match these filters. Try clearing the search or choosing a different crop.</p>';
    return;
  }

  var groups = {};
  var order = [];
  filtered.forEach(function (c) {
    var crop = c.crop || parseClassName(c.name).crop;
    if (!groups[crop]) { groups[crop] = []; order.push(crop); }
    groups[crop].push(c);
  });
  order.sort(function (a, b) {
    var ai = FOCUS_CROPS.indexOf(a), bi = FOCUS_CROPS.indexOf(b);
    if (ai !== -1 && bi !== -1) return ai - bi;
    if (ai !== -1) return -1;
    if (bi !== -1) return 1;
    return a.localeCompare(b);
  });

  list.innerHTML = order.map(function (crop) {
    var items = groups[crop].map(function (c) {
      var info = parseClassName(c.name);
      var disease = c.disease || info.disease;
      var healthy = !!c.healthy;
      return '<li><span class="class-name">' + esc(disease) + '</span>' +
        '<span class="badge ' + (healthy ? 'badge-healthy' : 'badge-diseased') + '">' +
        (healthy ? 'Healthy' : 'Diseased') + '</span></li>';
    }).join('');
    return '<div class="crop-group"><h3>' + esc(crop) + ' (' + groups[crop].length + ')</h3>' +
      '<ul class="class-list">' + items + '</ul></div>';
  }).join('');
}

async function loadClasses() {
  var errEl = $('classes-error');
  errEl.hidden = true;
  try {
    var data = await fetchJSON('/api/classes');
    allClasses = Array.isArray(data.classes) ? data.classes : [];
    if (allClasses.length === 0) {
      errEl.textContent = 'The backend returned no classes yet — the label list has not been created (run the data preparation / training step first).';
      errEl.hidden = false;
    }
  } catch (e) {
    allClasses = [];
    errEl.textContent = 'Could not load the class list: the backend is not reachable (' + e.message + '). Start the Flask server and reload the page.';
    errEl.hidden = false;
  }
  buildCropFilter();
  renderClasses();
}

$('class-search').addEventListener('input', renderClasses);
$('class-crop').addEventListener('change', renderClasses);
$('class-health').addEventListener('change', renderClasses);

/* ---------- init ---------- */

loadDashboard();
loadClasses();
renderRecent();
