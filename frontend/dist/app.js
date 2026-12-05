/* CropGuard — crop leaf disease classifier dashboard.
   Plain vanilla JavaScript: no frameworks, no bundler, no CDN.
   Talks to the Flask backend over relative /api paths, so it works
   offline from the ZIP and when served by backend/app.py itself. */
'use strict';

/* ---------- helpers ---------- */

function $(id) { return document.getElementById(id); }

function esc(text) {
  return String(text == null ? '' : text)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function formatNumber(n) {
  return typeof n === 'number' && isFinite(n) ? n.toLocaleString('en-US') : '—';
}

function formatPct(confidence) {
  return typeof confidence === 'number' && isFinite(confidence)
    ? (confidence * 100).toFixed(1) + '%' : '—';
}

function clampPct(confidence) {
  return typeof confidence === 'number' && isFinite(confidence)
    ? Math.max(0, Math.min(100, confidence * 100)) : 0;
}

/* "Maize___Gray_Leaf_Spot_(Cercospora)" -> {crop, disease, healthy} */
function parseClassName(name) {
  var raw = String(name || '');
  var parts = raw.split('___');
  return {
    crop: parts.length > 1 ? parts[0].replace(/_/g, ' ') : 'Unknown',
    disease: parts.length > 1 ? parts[1].replace(/_/g, ' ') : raw,
    healthy: raw.toLowerCase().indexOf('___healthy') !== -1
  };
}

function prettyDisease(name) {
  var disease = parseClassName(name).disease;
  return disease.replace(/\b\w/g, function (c) { return c.toUpperCase(); });
}

function formatDate(value) {
  if (!value) return '—';
  /* SQLite stores UTC "YYYY-MM-DD HH:MM:SS" without a timezone marker. */
  var iso = String(value).replace(' ', 'T');
  if (!/[zZ]|[+-]\d\d:?\d\d$/.test(iso)) iso += 'Z';
  var d = new Date(iso);
  if (isNaN(d.getTime())) return String(value);
  return d.toLocaleString([], {
    day: 'numeric', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit'
  });
}

async function fetchJSON(path) {
  var res = await fetch(path);
  var data = null;
  try { data = await res.json(); } catch (e) { data = null; }
  if (!res.ok) {
    throw new Error((data && data.error) || ('Request failed (HTTP ' + res.status + ')'));
  }
  return data;
}

/* ---------- state ---------- */

var allClasses = [];
var selectedFile = null;
var previewUrl = null;
var FOCUS_CROPS = ['Cotton', 'Rice', 'Wheat', 'Maize'];

function cropOrder(a, b) {
  var ai = FOCUS_CROPS.indexOf(a), bi = FOCUS_CROPS.indexOf(b);
  if (ai !== -1 && bi !== -1) return ai - bi;
  if (ai !== -1) return -1;
  if (bi !== -1) return 1;
  return a.localeCompare(b);
}

function badgeHTML(healthy) {
  return '<span class="badge ' + (healthy ? 'badge-healthy' : 'badge-diseased') + '">' +
    (healthy ? 'Healthy' : 'Diseased') + '</span>';
}

/* ---------- tabs ---------- */

function switchTab(name) {
  document.querySelectorAll('.tab').forEach(function (btn) {
    var active = btn.getAttribute('data-tab') === name;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  document.querySelectorAll('.page').forEach(function (page) {
    var show = page.id === 'page-' + name;
    page.classList.toggle('active', show);
    page.hidden = !show;
  });
  if (name === 'history') loadHistory();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

document.querySelectorAll('.tab').forEach(function (btn) {
  btn.addEventListener('click', function () { switchTab(btn.getAttribute('data-tab')); });
});
document.querySelectorAll('[data-goto]').forEach(function (btn) {
  btn.addEventListener('click', function () { switchTab(btn.getAttribute('data-goto')); });
});

/* ---------- dashboard ---------- */

function setBackendStatus(ok, detail) {
  var el = $('backend-status');
  el.classList.remove('status-loading', 'status-ok', 'status-down');
  el.classList.add(ok ? 'status-ok' : 'status-down');
  $('backend-status-text').textContent = detail;
}

async function loadDashboard() {
  var health;
  try {
    health = await fetchJSON('/api/health');
  } catch (e) {
    setBackendStatus(false, 'Backend not reachable — start it with: python backend/app.py');
    $('crop-bars').innerHTML = '<p class="muted">Class counts are not available while the backend is offline.</p>';
    renderRecent(null);
    return;
  }

  setBackendStatus(true, health.model_loaded
    ? 'Backend connected · model loaded · ready to predict'
    : 'Backend connected · model not loaded yet');

  var stats = null;
  try { stats = await fetchJSON('/api/stats'); } catch (e) { stats = null; }

  var dataset = (stats && stats.dataset) || {};
  var model = (stats && stats.model) || {};
  var database = (stats && stats.database) || {};

  $('stat-classes').textContent = formatNumber(
    typeof dataset.classes === 'number' ? dataset.classes : health.num_classes);
  $('stat-crops').textContent = formatNumber(dataset.crops);
  $('stat-images').textContent = formatNumber(dataset.total_images);
  if (dataset.source) $('stat-images-note').textContent = dataset.source;
  $('stat-predictions').textContent = formatNumber(database.predictions_saved);

  /* Accuracy is shown only if the API reports it — never hardcoded. */
  var accuracy = null;
  if (typeof model.test_accuracy === 'number') accuracy = model.test_accuracy;
  else if (typeof model.accuracy === 'number') accuracy = model.accuracy;
  $('stat-accuracy').textContent = accuracy === null ? '—' : formatPct(accuracy);
  $('stat-accuracy-note').textContent = accuracy === null
    ? 'not reported by the API' : 'held-out lab test set';

  $('stat-model').textContent = model.name || 'MobileNetV2';
  $('stat-trained').textContent = typeof model.trained_images === 'number'
    ? formatNumber(model.trained_images) + ' images' : '—';

  renderCropBars(stats ? stats.classes_by_crop : null);
  loadRecent();
}

function renderCropBars(byCrop) {
  var el = $('crop-bars');
  if (!byCrop || Object.keys(byCrop).length === 0) {
    el.innerHTML = '<p class="muted">Class counts per crop are not available right now.</p>';
    return;
  }
  var crops = Object.keys(byCrop).sort(cropOrder);
  var max = Math.max.apply(null, crops.map(function (c) { return byCrop[c]; }));
  var total = crops.reduce(function (sum, c) { return sum + byCrop[c]; }, 0);
  $('crop-panel-sub').textContent = total + ' classes total';
  $('stat-crops-note').textContent = crops.join(', ').toLowerCase();
  el.innerHTML = crops.map(function (crop) {
    var pct = max > 0 ? Math.round((byCrop[crop] / max) * 100) : 0;
    return '<div class="crop-row"><span class="crop-name">' + esc(crop) + '</span>' +
      '<div class="bar" role="img" aria-label="' + esc(crop) + ': ' + esc(byCrop[crop]) + ' classes">' +
      '<div class="bar-fill" data-width="' + pct + '"></div></div>' +
      '<span class="crop-count">' + esc(byCrop[crop]) + ' classes</span></div>';
  }).join('');
  requestAnimationFrame(function () {
    el.querySelectorAll('.bar-fill').forEach(function (fill) {
      fill.style.width = fill.getAttribute('data-width') + '%';
    });
  });
}

async function loadRecent() {
  try {
    var data = await fetchJSON('/api/history?limit=6');
    renderRecent(Array.isArray(data.predictions) ? data.predictions : []);
  } catch (e) {
    renderRecent(null);
  }
}

function renderRecent(predictions) {
  var el = $('recent-list');
  if (predictions === null) {
    el.innerHTML = '<li class="empty-state">Recent predictions are unavailable while the backend is offline.</li>';
    return;
  }
  if (predictions.length === 0) {
    el.innerHTML = '<li class="empty-state">No predictions yet. Open <strong>Analyze Leaf</strong> and upload a leaf photo.</li>';
    return;
  }
  el.innerHTML = predictions.map(function (p) {
    var healthy = String(p.disease || '').toLowerCase() === 'healthy';
    return '<li><span class="recent-main"><strong>' + esc(p.disease) + '</strong>' +
      '<span class="muted">' + esc(p.crop) + '</span>' + badgeHTML(healthy) + '</span>' +
      '<span class="recent-meta"><strong>' + esc(formatPct(p.confidence)) + '</strong>' +
      '<span class="recent-time">' + esc(formatDate(p.created_at)) + '</span></span></li>';
  }).join('');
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
  hideResult();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  $('preview-img').src = previewUrl;
  $('preview-name').textContent = file.name + ' · ' + Math.max(1, Math.round(file.size / 1024)) + ' KB';
  $('preview-wrap').hidden = false;
  dropzone.hidden = true;
  $('analyze-btn').disabled = false;
}

$('remove-image').addEventListener('click', function () {
  selectedFile = null;
  fileInput.value = '';
  if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  $('preview-wrap').hidden = true;
  dropzone.hidden = false;
  $('analyze-btn').disabled = true;
  hideResult();
  hideAnalyzeError();
});

function hideResult() {
  $('result-card').hidden = true;
  $('result-placeholder').hidden = false;
}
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
  $('analyze-spinner').hidden = false;
  $('analyze-btn-text').textContent = 'Analyzing…';
  $('analyze-loading').hidden = false;
  hideAnalyzeError();

  try {
    var form = new FormData();
    form.append('image', selectedFile);
    var res = await fetch('/api/predict', { method: 'POST', body: form });
    var data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      var msg = (data && data.error) || ('Prediction failed (HTTP ' + res.status + ')');
      if (res.status === 503) msg += ' The model has not been trained/loaded yet.';
      throw new Error(msg);
    }
    showResult(data);
    loadRecent();
    /* Keep the saved-predictions counter honest after a new analysis. */
    fetchJSON('/api/stats').then(function (stats) {
      if (stats && stats.database) {
        $('stat-predictions').textContent = formatNumber(stats.database.predictions_saved);
      }
    }).catch(function () { /* counter refresh is best-effort */ });
  } catch (e) {
    showAnalyzeError(e instanceof TypeError
      ? 'Could not reach the backend. Make sure the Flask server is running (python backend/app.py) and try again.'
      : e.message);
  } finally {
    btn.disabled = false;
    $('analyze-spinner').hidden = true;
    $('analyze-btn-text').textContent = 'Analyze leaf';
    $('analyze-loading').hidden = true;
  }
});

function showResult(data) {
  var healthy = !!data.healthy;
  var badge = $('result-badge');
  badge.textContent = healthy ? 'Healthy' : 'Diseased';
  badge.className = 'badge ' + (healthy ? 'badge-healthy' : 'badge-diseased');
  $('result-disease').textContent = data.disease || prettyDisease(data.predicted_class);
  $('result-crop').textContent = data.crop || 'Unknown';
  $('result-confidence').textContent = formatPct(data.confidence);
  $('result-gauge').setAttribute('aria-label',
    'Prediction confidence ' + formatPct(data.confidence));

  var circumference = 326.7;
  var fill = $('gauge-fill');
  fill.classList.toggle('diseased', !healthy);
  fill.style.strokeDashoffset = String(circumference);
  requestAnimationFrame(function () {
    fill.style.strokeDashoffset = String(circumference * (1 - clampPct(data.confidence) / 100));
  });

  var top3 = $('result-top3');
  if (Array.isArray(data.top3) && data.top3.length > 0) {
    top3.innerHTML = data.top3.map(function (item) {
      var info = parseClassName(item.class);
      return '<div class="top3-row"><div class="top3-label"><span>' +
        esc(prettyDisease(item.class)) + ' <span class="top3-crop">· ' + esc(info.crop) + '</span></span>' +
        '<strong>' + esc(formatPct(item.confidence)) + '</strong></div>' +
        '<div class="bar"><div class="bar-fill' + (info.healthy ? '' : ' diseased') +
        '" data-width="' + clampPct(item.confidence) + '"></div></div></div>';
    }).join('');
    requestAnimationFrame(function () {
      top3.querySelectorAll('.bar-fill').forEach(function (bar) {
        bar.style.width = bar.getAttribute('data-width') + '%';
      });
    });
  } else {
    top3.innerHTML = '<p class="muted">No other predictions returned.</p>';
  }

  var analysis = data.analysis || {};
  $('result-level').textContent = analysis.confidence_level || '—';
  $('result-severity').textContent = analysis.severity || '—';
  $('result-recommendation').textContent = analysis.recommendation || '—';

  $('result-placeholder').hidden = true;
  $('result-card').hidden = false;
  $('result-card').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/* ---------- classes ---------- */

function buildCropFilter() {
  var select = $('class-crop');
  var crops = [];
  allClasses.forEach(function (c) {
    var crop = c.crop || parseClassName(c.name).crop;
    if (crops.indexOf(crop) === -1) crops.push(crop);
  });
  crops.sort(cropOrder);
  var current = select.value || 'all';
  select.innerHTML = '<option value="all">All crops</option>' + crops.map(function (crop) {
    return '<option value="' + esc(crop) + '">' + esc(crop) + '</option>';
  }).join('');
  select.value = crops.indexOf(current) !== -1 ? current : 'all';
}

function renderClasses() {
  var list = $('classes-list');
  var query = $('class-search').value.trim().toLowerCase();
  var cropFilter = $('class-crop').value;
  var healthFilter = $('class-health').value;

  var filtered = allClasses.filter(function (c) {
    var info = parseClassName(c.name);
    var crop = c.crop || info.crop;
    var disease = (c.disease || info.disease || '').toLowerCase();
    if (cropFilter !== 'all' && crop !== cropFilter) return false;
    if (healthFilter === 'healthy' && !c.healthy) return false;
    if (healthFilter === 'diseased' && c.healthy) return false;
    if (query && (c.name || '').toLowerCase().indexOf(query) === -1 &&
        disease.indexOf(query) === -1 && crop.toLowerCase().indexOf(query) === -1) return false;
    return true;
  });

  $('classes-count').textContent = filtered.length === allClasses.length
    ? allClasses.length + ' classes'
    : filtered.length + ' of ' + allClasses.length + ' classes';

  if (filtered.length === 0) {
    list.innerHTML = '<p class="empty-state">No classes match these filters. Try clearing the search or choosing a different crop.</p>';
    return;
  }

  var groups = {};
  filtered.forEach(function (c) {
    var crop = c.crop || parseClassName(c.name).crop;
    if (!groups[crop]) groups[crop] = [];
    groups[crop].push(c);
  });

  list.innerHTML = Object.keys(groups).sort(cropOrder).map(function (crop) {
    var items = groups[crop].map(function (c) {
      var disease = c.disease || parseClassName(c.name).disease;
      return '<li><span class="class-name">' + esc(disease) + '</span>' + badgeHTML(!!c.healthy) + '</li>';
    }).join('');
    return '<div class="crop-group"><h3>' + esc(crop) +
      ' <span class="group-count">' + groups[crop].length + '</span></h3>' +
      '<ul class="class-grid">' + items + '</ul></div>';
  }).join('');
}

async function loadClasses() {
  var errEl = $('classes-error');
  errEl.hidden = true;
  try {
    var data = await fetchJSON('/api/classes');
    allClasses = Array.isArray(data.classes) ? data.classes : [];
    if (allClasses.length === 0) {
      errEl.textContent = 'The backend returned no classes yet — the label list has not been created.';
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

/* ---------- history ---------- */

async function loadHistory() {
  var body = $('history-body');
  var errEl = $('history-error');
  errEl.hidden = true;
  try {
    var data = await fetchJSON('/api/history?limit=100');
    var predictions = Array.isArray(data.predictions) ? data.predictions : [];
    $('history-count').textContent = predictions.length === 0
      ? 'No predictions saved yet.'
      : 'Showing ' + predictions.length + ' most recent prediction' + (predictions.length === 1 ? '' : 's') + '.';
    if (predictions.length === 0) {
      body.innerHTML = '<tr><td colspan="7" class="empty-state">No predictions yet. Analyze a leaf and it will be saved here.</td></tr>';
      return;
    }
    body.innerHTML = predictions.map(function (p) {
      var healthy = String(p.disease || '').toLowerCase() === 'healthy';
      return '<tr><td>' + esc(p.id) + '</td>' +
        '<td><strong>' + esc(p.disease) + '</strong></td>' +
        '<td>' + esc(p.crop) + '</td>' +
        '<td>' + badgeHTML(healthy) + '</td>' +
        '<td><span class="conf-cell"><span class="bar"><span class="bar-fill' + (healthy ? '' : ' diseased') +
        '" style="width:' + clampPct(p.confidence) + '%"></span></span><strong>' +
        esc(formatPct(p.confidence)) + '</strong></span></td>' +
        '<td class="image-name" title="' + esc(p.image_name || '') + '">' + esc(p.image_name || '—') + '</td>' +
        '<td class="date-cell">' + esc(formatDate(p.created_at)) + '</td></tr>';
    }).join('');
  } catch (e) {
    $('history-count').textContent = '';
    errEl.textContent = 'Could not load history: the backend is not reachable (' + e.message + ').';
    errEl.hidden = false;
    body.innerHTML = '<tr><td colspan="7" class="empty-state">History unavailable.</td></tr>';
  }
}

$('history-refresh').addEventListener('click', loadHistory);

/* ---------- init ---------- */

loadDashboard();
loadClasses();
