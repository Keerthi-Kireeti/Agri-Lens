const byId = (id) => document.getElementById(id);
const pageNames = { overview: 'Overview', analyze: 'Analyze text', documents: 'Knowledge library', history: 'History', evaluation: 'Model evaluation' };
const topicColors = ['#287653', '#8ca681', '#537e8b', '#ba8750', '#7771aa', '#4d987d', '#aa715d'];
let evaluationReport = null;
let toastTimer = null;

function node(tag, className, text) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (text !== undefined && text !== null) item.textContent = String(text);
  return item;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const type = response.headers.get('content-type') || '';
  const payload = type.includes('application/json') ? await response.json() : await response.text();
  if (!response.ok) {
    const message = payload && typeof payload === 'object' ? payload.detail || payload.message : payload;
    throw new Error(message || `Request failed (${response.status})`);
  }
  return payload;
}

function pct(value, digits = 1) {
  return `${(Number(value || 0) * 100).toFixed(digits)}%`;
}

function dateLabel(value, time = false) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '—';
  return new Intl.DateTimeFormat(undefined, time ? { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' } : { month: 'short', day: 'numeric', year: 'numeric' }).format(date);
}

function showToast(message, isError = false) {
  const toast = byId('toast');
  toast.textContent = message;
  toast.classList.toggle('error', isError);
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 3500);
}

function setPage(name, updateHash = true) {
  if (!pageNames[name]) name = 'overview';
  document.querySelectorAll('.page').forEach((page) => page.classList.toggle('active', page.id === `page-${name}`));
  document.querySelectorAll('.nav-item').forEach((button) => button.classList.toggle('active', button.dataset.page === name));
  byId('crumb').textContent = pageNames[name];
  document.title = `${pageNames[name]} · AgriLens`;
  document.querySelector('.sidebar').classList.remove('mobile-open');
  if (updateHash && location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);
  if (name === 'overview') loadOverview();
  if (name === 'documents') loadLibrary();
  if (name === 'history') loadHistory();
  if (name === 'evaluation') loadEvaluation();
}

function setModelState(ready, version = '') {
  const dot = byId('healthDot');
  dot.classList.toggle('offline', !ready);
  byId('healthText').textContent = ready ? 'Model online' : 'Model unavailable';
  byId('modelFooter').textContent = ready ? `Model ${version || 'ready'} · local workspace` : 'Train the model to enable analysis';
}

async function loadHealth() {
  try {
    const data = await api('/api/health');
    setModelState(data.model_ready, data.model_version);
  } catch (_) {
    setModelState(false);
  }
}

async function loadOverview() {
  try {
    const [overview, model] = await Promise.all([api('/api/overview'), api('/api/model')]);
    byId('statTotal').textContent = overview.total_classifications.toLocaleString();
    const topicCounts = overview.topic_counts || {};
    const topicNames = Object.keys(topicCounts);
    const totalTopics = Object.values(topicCounts).reduce((sum, value) => sum + Number(value || 0), 0);
    byId('statTopics').textContent = totalTopics.toLocaleString();
    byId('statDocuments').textContent = overview.document_count.toLocaleString();
    const fusion = model.test_metrics && model.test_metrics.dynamic_fusion;
    byId('statF1').textContent = fusion ? pct(fusion.f1_macro) : '—';
    byId('statF1Caption').textContent = fusion ? `${(model.split_counts?.test || 0).toLocaleString()} held-out test records` : 'Evaluation report unavailable';
    byId('donutTotal').textContent = overview.total_classifications.toLocaleString();
    const legend = byId('topicLegend');
    legend.replaceChildren();
    let angle = 0;
    const gradient = [];
    topicNames.forEach((name, index) => {
      const count = Number(topicCounts[name] || 0);
      const row = node('div', 'topic-legend-row');
      const mark = node('i', 'legend-mark');
      mark.style.backgroundColor = topicColors[index % topicColors.length];
      row.append(mark, node('span', '', name), node('strong', '', count.toLocaleString()));
      legend.append(row);
      if (totalTopics > 0 && count > 0) {
        const next = angle + count / totalTopics * 360;
        gradient.push(`${topicColors[index % topicColors.length]} ${angle}deg ${next}deg`);
        angle = next;
      }
    });
    byId('categoryDonut').style.background = gradient.length ? `conic-gradient(${gradient.join(',')})` : '#e9eee9';
    renderRecent(overview.recent || []);
  } catch (error) {
    showToast(error.message, true);
  }
}

function renderRecent(items) {
  const target = byId('recentList');
  target.replaceChildren();
  if (!items.length) {
    target.append(node('div', 'empty-state', 'No classifications yet. Analyze a text or upload a document to get started.'));
    return;
  }
  items.forEach((item) => {
    const row = node('div', 'recent-row');
    row.append(node('span', 'recent-mark is-other', '✳'));
    const copy = node('div', 'recent-copy');
    copy.append(node('strong', '', item.document_name || item.text_preview || item.label));
    copy.append(node('small', '', `${item.document_name ? 'Uploaded document' : 'Text analysis'} · ${dateLabel(item.created_at, true)}`));
    const score = node('div', 'recent-score');
    score.append(node('strong', '', pct(item.confidence)));
    score.append(node('small', '', item.label));
    row.append(copy, score);
    target.append(row);
  });
}

function renderResult(data, sourceText, savedDocument = null) {
  const area = byId('resultArea');
  area.replaceChildren();
  area.hidden = false;
  const result = node('article', 'card result-card');
  const top = node('div', 'result-top');
  const labelWrap = node('div', 'result-label-wrap');
  labelWrap.append(node('span', 'result-symbol other-result', '✳'));
  const title = node('div');
  title.append(node('h2', 'result-title', data.label));
  const topicCount = (data.topics || []).length;
  title.append(node('p', 'result-subtitle', topicCount ? `${topicCount} topic${topicCount === 1 ? '' : 's'} selected${savedDocument ? ` · ${savedDocument.name}` : ' · Saved to history'}` : 'No topic cleared its threshold; review the scores below.'));
  labelWrap.append(title);
  const confidence = node('div', 'confidence-box');
  confidence.append(node('strong', '', pct(data.confidence)));
  confidence.append(node('span', '', topicCount ? 'highest topic score' : 'top topic score'));
  top.append(labelWrap, confidence);
  result.append(top);
  result.append(node('p', 'result-text', sourceText.length > 520 ? `${sourceText.slice(0, 520)}…` : sourceText));

  const topicTags = node('div', 'feature-tags result-topic-tags');
  (data.topics || []).forEach((topic) => topicTags.append(node('span', 'feature-tag', topic)));
  if (topicTags.childElementCount) result.append(topicTags);

  const grid = node('div', 'result-grid');
  const keywords = node('section', 'result-subcard');
  keywords.append(node('h4', '', 'Extracted keywords'));
  keywords.append(node('p', '', 'Terms present in the analyzed text'));
  const tags = node('div', 'feature-tags');
  (data.keywords || []).forEach((term) => {
    const tag = node('span', `feature-tag ${term.agricultural ? '' : 'neutral'}`);
    tag.append(document.createTextNode(term.term));
    tag.append(node('b', '', `×${term.count}`));
    tags.append(tag);
  });
  if (!tags.childElementCount) tags.append(node('span', 'feature-tag neutral', 'No prominent terms found'));
  keywords.append(tags);

  const stats = node('section', 'result-subcard');
  stats.append(node('h4', '', 'Statistical features'));
  stats.append(node('p', '', 'Document shape and lexical density'));
  const statsTags = node('div', 'feature-tags');
  const statData = data.statistics || {};
  [['word_count', 'words'], ['char_count', 'characters'], ['sentence_count', 'sentences'], ['unique_word_ratio', 'unique words'], ['digit_ratio', 'digit share'], ['punctuation_ratio', 'punctuation']].forEach(([key, label]) => {
    if (statData[key] === undefined) return;
    const display = key.endsWith('_ratio') ? pct(statData[key], 0) : Number(statData[key]).toLocaleString();
    const tag = node('span', 'feature-tag neutral');
    tag.append(document.createTextNode(label));
    tag.append(node('b', '', display));
    statsTags.append(tag);
  });
  stats.append(statsTags);

  const weights = node('section', 'result-subcard');
  weights.append(node('h4', '', 'Dynamic feature fusion'));
  weights.append(node('p', '', 'The model mix adjusts to this text'));
  const weightStack = node('div', 'bar-stack');
  Object.entries(data.fusion_weights || {}).forEach(([name, value]) => {
    const row = node('div', 'bar-row');
    row.append(node('span', 'bar-label', `${name[0].toUpperCase()}${name.slice(1)} model`));
    const track = node('div', 'bar-track');
    const fill = node('div', 'bar-fill');
    fill.style.width = `${Math.max(0, Math.min(1, Number(value))) * 100}%`;
    track.append(fill);
    row.append(track, node('span', 'bar-value', pct(value)));
    weightStack.append(row);
  });
  weights.append(weightStack);

  const probabilities = node('section', 'result-subcard');
  probabilities.append(node('h4', '', 'Independent topic scores'));
  probabilities.append(node('p', '', 'Scores do not sum to 100%; each is compared with its own decision threshold.'));
  const probabilityStack = node('div', 'probability-list');
  Object.entries(data.probabilities || {}).sort((a, b) => b[1] - a[1]).forEach(([label, value]) => {
    const row = node('div', 'probability-row');
    const threshold = Number(data.thresholds?.[label] ?? 0.5);
    row.append(node('span', '', `${label} · ${pct(threshold, 0)} cut`));
    const track = node('div', 'bar-track');
    const fill = node('div', 'bar-fill');
    fill.style.width = `${Math.max(0, Math.min(1, Number(value))) * 100}%`;
    if (Number(value) >= threshold) fill.style.background = '#287653';
    track.append(fill);
    row.append(track, node('strong', '', pct(value)));
    probabilityStack.append(row);
  });
  probabilities.append(probabilityStack);
  grid.append(keywords, stats, weights, probabilities);
  result.append(grid);
  area.append(result);
  area.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

async function classifyText() {
  const button = byId('classifyButton');
  const error = byId('analysisError');
  const text = byId('analysisText').value.trim();
  error.textContent = '';
  if (text.length < 2) {
    error.textContent = 'Add at least two characters of text before analyzing.';
    return;
  }
  button.disabled = true;
  button.textContent = 'Analyzing…';
  try {
    const data = await api('/api/classify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) });
    renderResult(data, text);
    loadOverview();
    showToast('Analysis saved to your workspace.');
  } catch (exception) {
    error.textContent = exception.message;
  } finally {
    button.disabled = false;
    button.innerHTML = '<span class="button-icon">✳</span> Analyze text';
  }
}

async function loadLibrary() {
  const query = byId('documentSearch').value.trim();
  try {
    const params = new URLSearchParams({ limit: '100' });
    if (query) params.set('q', query);
    const data = await api(`/api/documents?${params}`);
    byId('documentCount').textContent = data.count;
    renderDocuments(data.items || []);
    if (query.length >= 2) loadRetrieval(query);
    else byId('retrievalArea').replaceChildren();
  } catch (error) {
    showToast(error.message, true);
  }
}

function renderDocuments(items) {
  const body = byId('documentRows');
  body.replaceChildren();
  if (!items.length) {
    const row = node('tr');
    const cell = node('td', 'empty-table', 'No matching documents. Upload a text, PDF, or Word document to begin.');
    cell.colSpan = 4;
    row.append(cell);
    body.append(row);
    return;
  }
  items.forEach((item) => {
    const row = node('tr');
    const title = node('td');
    const name = node('span', 'doc-name');
    name.append(node('span', 'file-chip', (item.name.split('.').pop() || 'DOC').slice(0, 4).toUpperCase()));
    name.append(node('span', '', item.name));
    title.append(name);
    row.append(title, node('td', '', `${Number(item.text_length).toLocaleString()} chars`), node('td', '', dateLabel(item.created_at)));
    const actionCell = node('td');
    const action = node('button', 'table-action', 'Preview ↗');
    action.type = 'button';
    action.addEventListener('click', () => openDocument(item.id));
    actionCell.append(action);
    row.append(actionCell);
    body.append(row);
  });
}

async function loadRetrieval(query) {
  try {
    const data = await api(`/api/retrieval?q=${encodeURIComponent(query)}&limit=10`);
    const target = byId('retrievalArea');
    target.replaceChildren();
    if (!data.items.length) return;
    const heading = node('div', 'section-row');
    const title = node('div');
    title.append(node('div', 'section-kicker', 'TEXT MATCHES'));
    title.append(node('h2', '', 'Search within documents'));
    heading.append(title);
    target.append(heading);
    data.items.forEach((item) => {
      const card = node('article', 'card history-card');
      card.append(node('span', 'history-icon is-other', '⌕'));
      const main = node('div', 'history-main');
      main.append(node('h3', '', item.name));
      main.append(node('div', 'history-meta', `${Number(item.text_length).toLocaleString()} characters · ${dateLabel(item.created_at)}`));
      main.append(node('p', 'result-text', item.excerpt));
      const action = node('a', 'table-action', 'Open ↗');
      action.href = item.download_url;
      action.setAttribute('download', '');
      card.append(main, action);
      target.append(card);
    });
  } catch (_) { /* The primary document search remains usable if snippets cannot load. */ }
}

async function openDocument(id) {
  try {
    const item = await api(`/api/documents/${encodeURIComponent(id)}`);
    byId('modalTitle').textContent = item.name;
    byId('modalMeta').textContent = `${Number(item.text_length).toLocaleString()} characters · added ${dateLabel(item.created_at, true)}`;
    byId('modalText').textContent = item.text;
    byId('modalDownload').href = `/api/documents/${encodeURIComponent(id)}/download`;
    byId('documentModal').hidden = false;
  } catch (error) {
    showToast(error.message, true);
  }
}

async function uploadFile(file) {
  if (!file) return;
  const error = byId('uploadError');
  error.textContent = '';
  const form = new FormData();
  form.append('file', file);
  const input = byId('documentInput');
  input.disabled = true;
  try {
    const data = await api('/api/documents', { method: 'POST', body: form });
    showToast(`Saved and classified ${data.document.name}.`);
    setPage('analyze');
    renderResult(data.classification, data.classification.text_preview || data.document.name, data.document);
    loadOverview();
  } catch (exception) {
    error.textContent = exception.message;
    showToast(exception.message, true);
  } finally {
    input.disabled = false;
    input.value = '';
  }
}

async function loadHistory() {
  const query = byId('historySearch').value.trim();
  const params = new URLSearchParams({ limit: '200' });
  if (query) params.set('q', query);
  try {
    const data = await api(`/api/history?${params}`);
    byId('historyCount').textContent = data.count;
    renderHistory(data.items || []);
  } catch (error) {
    showToast(error.message, true);
  }
}

function renderHistory(items) {
  const target = byId('historyList');
  target.replaceChildren();
  if (!items.length) {
    target.append(node('div', 'card empty-state', 'No analyses to show. Your saved predictions will appear here.'));
    return;
  }
  items.forEach((item) => {
    const card = node('article', 'card history-card');
    card.append(node('span', 'history-icon is-other', '✳'));
    const main = node('div', 'history-main');
    main.append(node('h3', '', item.document_name || item.text_preview || item.label));
    const meta = node('div', 'history-meta');
    meta.append(node('span', 'history-label', item.label));
    meta.append(node('span', '', dateLabel(item.created_at, true)));
    if (item.document_name) meta.append(node('span', '', 'Uploaded document'));
    main.append(meta);
    const right = node('div', 'history-right');
    right.append(node('strong', '', pct(item.confidence)));
    const pills = node('div', 'weight-inline');
    Object.entries(item.fusion_weights || {}).forEach(([name, value]) => pills.append(node('span', 'weight-pill', `${name} ${pct(value, 0)}`)));
    right.append(pills);
    card.append(main, right);
    target.append(card);
  });
}

async function loadEvaluation() {
  try {
    const report = await api('/api/model');
    evaluationReport = report;
    if (!report.available) {
      byId('datasetFootnote').textContent = report.message || 'Evaluation report not available.';
      return;
    }
    const fusion = report.test_metrics?.dynamic_fusion;
    byId('evalTestSize').textContent = Number(report.split_counts?.test || 0).toLocaleString();
    byId('evalAccuracy').textContent = fusion ? pct(fusion.accuracy) : '—';
    byId('evalPrecision').textContent = fusion ? pct(fusion.precision_macro) : '—';
    byId('evalRecall').textContent = fusion ? pct(fusion.recall_macro) : '—';
    byId('reportLink').href = '/api/report';
    renderComparison(report.test_metrics || {});
    renderFusionReport(report.fusion_weight_summary || {});
    renderMatrixSelect(report.test_metrics || {});
    renderMatrix('dynamic_fusion');
    const dataset = report.dataset || {};
    const counts = report.split_counts || {};
    byId('datasetFootnote').textContent = `${dataset.name || 'Dataset'} · ${dataset.license || 'License unspecified'} · Train ${counts.train || 0}, validation ${counts.validation || 0}, test ${counts.test || 0}. Task: ${dataset.target || 'Agricultural topic classification'}. ${dataset.annotation_note || 'Labels are weak source metadata signals.'}`;
  } catch (error) {
    byId('datasetFootnote').textContent = error.message;
  }
}

function renderComparison(metrics) {
  const target = byId('comparisonChart');
  target.replaceChildren();
  Object.entries(metrics).sort((a, b) => b[1].f1_macro - a[1].f1_macro).forEach(([name, values]) => {
    const row = node('div', 'metric-chart-row');
    row.append(node('span', 'metric-chart-name', name.replaceAll('_', ' ')));
    const bars = node('div', 'metric-chart-bars');
    [['exact match', values.accuracy, ''], ['macro F1', values.f1_macro, 'f1']].forEach(([label, value, kind]) => {
      const line = node('div', 'metric-chart-line');
      const fill = node('i', kind);
      fill.style.width = `${Math.max(0, Math.min(1, Number(value))) * 100}%`;
      line.append(fill);
      const number = node('div', 'metric-chart-value');
      number.append(node('span', '', label), node('span', '', pct(value)));
      bars.append(line, number);
    });
    row.append(bars);
    target.append(row);
  });
}

function renderFusionReport(weights) {
  const target = byId('fusionReportWeights');
  target.replaceChildren();
  Object.entries(weights).forEach(([name, value]) => {
    const group = node('div', 'fusion-weight');
    group.append(node('span', 'bar-label', `${name} model`));
    const stack = node('div');
    const track = node('div', 'bar-track');
    const fill = node('div', 'bar-fill');
    fill.style.width = `${Math.max(0, Math.min(1, Number(value.mean))) * 100}%`;
    track.append(fill);
    stack.append(track, node('small', '', `Range ${pct(value.min)} — ${pct(value.max)}`));
    group.append(stack, node('span', 'bar-value', pct(value.mean)));
    target.append(group);
  });
}

function renderMatrixSelect(metrics) {
  const select = byId('matrixSelect');
  const previous = select.value;
  select.replaceChildren();
  Object.keys(metrics).sort((a, b) => a === 'dynamic_fusion' ? -1 : b === 'dynamic_fusion' ? 1 : a.localeCompare(b)).forEach((name) => {
    const option = node('option', '', name.replaceAll('_', ' '));
    option.value = name;
    select.append(option);
  });
  select.value = metrics[previous] ? previous : 'dynamic_fusion';
  renderTopicSelect();
}

function renderTopicSelect() {
  const select = byId('matrixTopicSelect');
  const previous = select.value;
  select.replaceChildren();
  Object.values(evaluationReport?.labels || {}).forEach((label) => {
    const option = node('option', '', label);
    option.value = label;
    select.append(option);
  });
  select.value = Array.from(select.options).some((option) => option.value === previous) ? previous : select.options[0]?.value;
}

function renderMatrix(modelName, topicName = byId('matrixTopicSelect').value) {
  const target = byId('confusionMatrix');
  target.replaceChildren();
  const matrix = evaluationReport?.test_metrics?.[modelName]?.per_topic?.[topicName]?.confusion_matrix;
  if (!matrix) return;
  const table = node('table', 'matrix-table');
  const head = node('thead');
  const header = node('tr');
  header.append(node('th', '', `ACTUAL ↓ / PREDICTED → · ${topicName}`), node('th', '', 'Not tagged'), node('th', '', 'Tagged'));
  head.append(header);
  const body = node('tbody');
  ['Not tagged', 'Tagged'].forEach((label, rowIndex) => {
    const row = node('tr');
    row.append(node('td', '', label));
    matrix[rowIndex].forEach((value, colIndex) => {
      row.append(node('td', `matrix-cell ${rowIndex === colIndex ? 'matrix-true' : 'matrix-false'}`, Number(value).toLocaleString()));
    });
    body.append(row);
  });
  table.append(head, body);
  target.append(table);
}

function debounce(fn, wait = 260) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}

document.querySelectorAll('.nav-item').forEach((button) => button.addEventListener('click', () => setPage(button.dataset.page)));
document.querySelectorAll('[data-go]').forEach((button) => button.addEventListener('click', (event) => {
  event.preventDefault();
  setPage(button.dataset.go);
}));
document.querySelectorAll('[data-page-link]').forEach((button) => button.addEventListener('click', () => setPage(button.dataset.pageLink)));
byId('classifyButton').addEventListener('click', classifyText);
byId('analysisText').addEventListener('input', (event) => { byId('charCount').textContent = `${event.target.value.length.toLocaleString()} / 100,000 characters`; });
byId('documentInput').addEventListener('change', (event) => uploadFile(event.target.files?.[0]));
byId('documentSearch').addEventListener('input', debounce(loadLibrary));
byId('historySearch').addEventListener('input', debounce(loadHistory));
byId('matrixSelect').addEventListener('change', (event) => renderMatrix(event.target.value));
byId('matrixTopicSelect').addEventListener('change', (event) => renderMatrix(byId('matrixSelect').value, event.target.value));
byId('modalClose').addEventListener('click', () => { byId('documentModal').hidden = true; });
byId('documentModal').addEventListener('click', (event) => { if (event.target === byId('documentModal')) byId('documentModal').hidden = true; });
document.addEventListener('keydown', (event) => { if (event.key === 'Escape') byId('documentModal').hidden = true; });
byId('mobileMenu').addEventListener('click', () => document.querySelector('.sidebar').classList.toggle('mobile-open'));

const dropZone = byId('dropZone');
['dragenter', 'dragover'].forEach((eventName) => dropZone.addEventListener(eventName, (event) => { event.preventDefault(); dropZone.classList.add('dragging'); }));
['dragleave', 'drop'].forEach((eventName) => dropZone.addEventListener(eventName, (event) => { event.preventDefault(); dropZone.classList.remove('dragging'); }));
dropZone.addEventListener('drop', (event) => uploadFile(event.dataTransfer?.files?.[0]));

byId('today').textContent = new Intl.DateTimeFormat(undefined, { weekday: 'short', month: 'short', day: 'numeric' }).format(new Date());
const initialPage = location.hash.replace('#', '');
setPage(pageNames[initialPage] ? initialPage : 'overview', false);
loadHealth();
setInterval(loadHealth, 30_000);
