/* Crop Leaf Disease Classifier - plain JavaScript, no frameworks.
   Talks to the Flask backend over relative /api paths. */
'use strict';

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

function statusHTML(healthy) {
  return '<span class="' + (healthy ? 'status-healthy' : 'status-diseased') + '">' +
    (healthy ? 'Healthy' : 'Diseased') + '</span>';
}

var allClasses = [];
var selectedFile = null;
var previewUrl = null;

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
  window.scrollTo(0, 0);
}

document.querySelectorAll('.tab').forEach(function (btn) {
  btn.addEventListener('click', function () { switchTab(btn.getAttribute('data-tab')); });
});
document.querySelectorAll('[data-goto]').forEach(function (link) {
  link.addEventListener('click', function (e) {
    e.preventDefault();
    switchTab(link.getAttribute('data-goto'));
  });
});

/* ---------- dashboard ---------- */

async function loadDashboard() {
  var statusEl = $('backend-status');
  var health;
  try {
    health = await fetchJSON('/api/health');
  } catch (e) {
    statusEl.textContent = 'Server not reachable. Start it with: python backend/app.py';
    statusEl.className = 'backend-status down';
    $('crop-table-body').innerHTML = '<tr><td colspan="2" class="muted">Not available while the server is offline.</td></tr>';
    $('recent-body').innerHTML = '<tr><td colspan="5" class="muted">Not available while the server is offline.</td></tr>';
    return;
  }

  statusEl.textContent = health.model_loaded ? 'Server connected, model loaded' : 'Server connected, model not loaded';
  statusEl.className = 'backend-status ' + (health.model_loaded ? 'ok' : 'down');

  var stats = null;
  try { stats = await fetchJSON('/api/stats'); } catch (e) { stats = null; }
  var dataset = (stats && stats.dataset) || {};
  var model = (stats && stats.model) || {};
  var database = (stats && stats.database) || {};

  $('stat-classes').textContent = formatNumber(
    typeof dataset.classes === 'number' ? dataset.classes : health.num_classes);
  $('stat-crops').textContent = formatNumber(dataset.crops);
  $('stat-images').textContent = formatNumber(dataset.total_images);
  $('stat-images-note').textContent = dataset.source ? 'Dataset: ' + dataset.source : '';
  $('stat-model').textContent = model.name || '—';
  $('stat-accuracy').textContent =
    typeof model.test_accuracy === 'number' ? formatPct(model.test_accuracy) + ' (lab test set)' : '—';
  $('stat-trained').textContent = typeof model.trained_images === 'number'
    ? formatNumber(model.trained_images) + ' images' : '—';
  $('stat-predictions').textContent = formatNumber(database.predictions_saved);

  var byCrop = stats ? stats.classes_by_crop : null;
  if (byCrop && Object.keys(byCrop).length > 0) {
    $('crop-table-body').innerHTML = Object.keys(byCrop).sort().map(function (crop) {
      return '<tr><td>' + esc(crop) + '</td><td class="num">' + esc(byCrop[crop]) + '</td></tr>';
    }).join('');
  } else {
    $('crop-table-body').innerHTML = '<tr><td colspan="2" class="muted">Not available.</td></tr>';
  }

  loadRecent();
}

async function loadRecent() {
  try {
    var data = await fetchJSON('/api/history?limit=6');
    var predictions = Array.isArray(data.predictions) ? data.predictions : [];
    if (predictions.length === 0) {
      $('recent-body').innerHTML = '<tr><td colspan="5" class="muted">No predictions yet.</td></tr>';
      return;
    }
    $('recent-body').innerHTML = predictions.map(function (p) {
      var healthy = String(p.disease || '').toLowerCase() === 'healthy';
      return '<tr><td>' + esc(p.disease) + '</td><td>' + esc(p.crop) + '</td><td>' +
        statusHTML(healthy) + '</td><td class="num">' + esc(formatPct(p.confidence)) +
        '</td><td class="date-cell">' + esc(formatDate(p.created_at)) + '</td></tr>';
    }).join('');
  } catch (e) {
    $('recent-body').innerHTML = '<tr><td colspan="5" class="muted">Could not load recent predictions.</td></tr>';
  }
}

/* ---------- analyze ---------- */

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
  $('preview-name').textContent = file.name + ' (' + Math.max(1, Math.round(file.size / 1024)) + ' KB)';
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
  $('result-empty').hidden = false;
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
  btn.textContent = 'Analyzing…';
  $('analyze-loading').hidden = false;
  hideAnalyzeError();

  try {
    var form = new FormData();
    form.append('image', selectedFile);
    var res = await fetch('/api/predict', { method: 'POST', body: form });
    var data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      throw new Error((data && data.error) || ('Prediction failed (HTTP ' + res.status + ')'));
    }
    showResult(data);
    loadRecent();
    fetchJSON('/api/stats').then(function (stats) {
      if (stats && stats.database) {
        $('stat-predictions').textContent = formatNumber(stats.database.predictions_saved);
      }
    }).catch(function () { /* best effort */ });
  } catch (e) {
    showAnalyzeError(e instanceof TypeError
      ? 'Could not reach the server. Make sure it is running (python backend/app.py) and try again.'
      : e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Analyze';
    $('analyze-loading').hidden = true;
  }
});

function showResult(data) {
  var healthy = !!data.healthy;
  $('result-disease').textContent = data.disease || parseClassName(data.predicted_class).disease;
  $('result-crop').textContent = data.crop || '—';
  $('result-status').innerHTML = statusHTML(healthy);
  $('result-confidence').textContent = formatPct(data.confidence);

  var analysis = data.analysis || {};
  $('result-level').textContent = analysis.confidence_level || '—';
  $('result-severity').textContent = analysis.severity || '—';
  $('result-recommendation').textContent = analysis.recommendation || '—';

  if (Array.isArray(data.top3) && data.top3.length > 0) {
    $('result-top3').innerHTML = data.top3.map(function (item) {
      var info = parseClassName(item.class);
      return '<tr><td>' + esc(info.disease) + '</td><td>' + esc(info.crop) +
        '</td><td class="num">' + esc(formatPct(item.confidence)) + '</td></tr>';
    }).join('');
  } else {
    $('result-top3').innerHTML = '<tr><td colspan="3" class="muted">No other matches returned.</td></tr>';
  }

  $('result-empty').hidden = true;
  $('result-card').hidden = false;
}

/* ---------- classes ---------- */

function buildCropFilter() {
  var select = $('class-crop');
  var crops = [];
  allClasses.forEach(function (c) {
    var crop = c.crop || parseClassName(c.name).crop;
    if (crops.indexOf(crop) === -1) crops.push(crop);
  });
  crops.sort();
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
    list.innerHTML = '<p class="muted">No classes match these filters.</p>';
    return;
  }

  var groups = {};
  filtered.forEach(function (c) {
    var crop = c.crop || parseClassName(c.name).crop;
    if (!groups[crop]) groups[crop] = [];
    groups[crop].push(c);
  });

  list.innerHTML = Object.keys(groups).sort().map(function (crop) {
    var rows = groups[crop].map(function (c) {
      var disease = c.disease || parseClassName(c.name).disease;
      return '<tr><td>' + esc(disease) + '</td><td>' + statusHTML(!!c.healthy) + '</td></tr>';
    }).join('');
    return '<div class="crop-group"><h3>' + esc(crop) +
      ' <span class="count">(' + groups[crop].length + ' classes)</span></h3>' +
      '<table class="data-table"><thead><tr><th scope="col">Disease</th><th scope="col">Status</th></tr></thead>' +
      '<tbody>' + rows + '</tbody></table></div>';
  }).join('');
}

async function loadClasses() {
  var errEl = $('classes-error');
  errEl.hidden = true;
  try {
    var data = await fetchJSON('/api/classes');
    allClasses = Array.isArray(data.classes) ? data.classes : [];
    if (allClasses.length === 0) {
      errEl.textContent = 'The server returned no classes.';
      errEl.hidden = false;
    }
  } catch (e) {
    allClasses = [];
    errEl.textContent = 'Could not load the class list (' + e.message + ').';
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
      : predictions.length + ' most recent prediction' + (predictions.length === 1 ? '' : 's');
    if (predictions.length === 0) {
      body.innerHTML = '<tr><td colspan="7" class="muted">No predictions yet.</td></tr>';
      return;
    }
    body.innerHTML = predictions.map(function (p) {
      var healthy = String(p.disease || '').toLowerCase() === 'healthy';
      return '<tr><td>' + esc(p.id) + '</td><td>' + esc(p.disease) + '</td><td>' +
        esc(p.crop) + '</td><td>' + statusHTML(healthy) + '</td><td class="num">' +
        esc(formatPct(p.confidence)) + '</td><td class="image-name">' +
        esc(p.image_name || '—') + '</td><td class="date-cell">' +
        esc(formatDate(p.created_at)) + '</td></tr>';
    }).join('');
  } catch (e) {
    $('history-count').textContent = '';
    errEl.textContent = 'Could not load history (' + e.message + ').';
    errEl.hidden = false;
    body.innerHTML = '<tr><td colspan="7" class="muted">History unavailable.</td></tr>';
  }
}

$('history-refresh').addEventListener('click', loadHistory);

/* ---------- init ---------- */

loadDashboard();
loadClasses();
