/* Earthmark labeling frontend.
 * Coordinates in state are crop-space pixels: 0..1024, origin top-left.
 */
'use strict';

const SIZE = 1024;
const LAST_CROP_KEY = 'earthmark.lastCrop';
const DRAFT_PREFIX = 'earthmark.draft.';
const MIN_SCALE = 0.05;
const MAX_SCALE = 24;

const els = {
  pickerBtn: document.getElementById('pickerBtn'),
  pickerPop: document.getElementById('pickerPop'),
  pickerName: document.getElementById('pickerName'),
  pickerGlyph: document.getElementById('pickerGlyph'),
  pickerList: document.getElementById('pickerList'),
  cropSearch: document.getElementById('cropSearch'),
  cropFilters: document.getElementById('cropFilters'),
  queueCount: document.getElementById('queueCount'),
  queueList: document.getElementById('queueList'),
  queueHint: document.getElementById('queueHint'),
  queueNext: document.getElementById('queueNext'),
  resetLabels: document.getElementById('resetLabels'),
  progress: document.getElementById('progress'),
  saveState: document.getElementById('saveState'),
  saveText: document.getElementById('saveText'),
  prevBtn: document.getElementById('prevBtn'),
  nextBtn: document.getElementById('nextBtn'),
  host: document.getElementById('canvasHost'),
  view: document.getElementById('view'),
  stageHint: document.getElementById('stageHint'),
  stageLoading: document.getElementById('stageLoading'),
  stageEmpty: document.getElementById('stageEmpty'),
  viewToggle: document.getElementById('viewToggle'),
  showAI: document.getElementById('showAI'),
  provenance: document.getElementById('provenance'),
  aiList: document.getElementById('aiList'),
  aiCount: document.getElementById('aiCount'),
  aiHint: document.getElementById('aiHint'),
  aiAcceptAll: document.getElementById('aiAcceptAll'),
  aiHideAll: document.getElementById('aiHideAll'),
  labelList: document.getElementById('labelList'),
  labelCount: document.getElementById('labelCount'),
  reviewBtn: document.getElementById('reviewBtn'),
  notes: document.getElementById('notes'),
  notesCount: document.getElementById('notesCount'),
  notesDetails: document.getElementById('notesDetails'),
  deleteBtn: document.getElementById('deleteBtn'),
  undoBtn: document.getElementById('undoBtn'),
  redoBtn: document.getElementById('redoBtn'),
  zoomIn: document.getElementById('zoomIn'),
  zoomOut: document.getElementById('zoomOut'),
  zoomLabel: document.getElementById('zoomLabel'),
  zoomOverlay: document.getElementById('zoomOverlay'),
  exportBtn: document.getElementById('exportBtn'),
  toast: document.getElementById('toast'),
};

const state = {
  tasks: [],
  byCrop: new Map(),
  crop: null,
  task: null,
  human: emptyHuman(),
  tool: 'select',
  view: { mode: 'satellite', scale: 1, tx: 0, ty: 0, fit: 1 },
  images: { sat: null, lidar: null },
  imageCache: new Map(),
  sel: { kind: null, index: -1 },
  drawing: null,
  gesture: null,
  hover: null,
  spaceDown: false,
  past: [],
  future: [],
  dirty: false,
  rev: 0,
  loadToken: 0,
  focusCrop: null,
  advanceOnSave: false,
};

let ctx = els.view.getContext('2d');
let rafId = 0;
let saveTimer = null;
let inFlight = false;
let savePending = false;
let toastTimer = null;

/* ---------------- helpers ---------------- */

function emptyHuman() {
  return { polygons: [], lines: [], notes: '', reviewed: false, suppress_ai: false, suppressed_ai: [], updated: null };
}

function normalizeHuman(raw) {
  const h = emptyHuman();
  if (!raw || typeof raw !== 'object') return h;
  h.polygons = Array.isArray(raw.polygons) ? raw.polygons.map(cleanRing).filter(Boolean) : [];
  h.lines = Array.isArray(raw.lines) ? raw.lines.map(cleanLine).filter(Boolean) : [];
  h.notes = typeof raw.notes === 'string' ? raw.notes : '';
  h.reviewed = !!raw.reviewed;
  h.suppress_ai = !!raw.suppress_ai;
  h.suppressed_ai = Array.isArray(raw.suppressed_ai) ? raw.suppressed_ai.map(String) : [];
  h.updated = typeof raw.updated === 'string' ? raw.updated : null;
  return h;
}

function cleanPoint(p) {
  if (!Array.isArray(p) || p.length < 2) return null;
  const x = Number(p[0]);
  const y = Number(p[1]);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return [x, y];
}

function cleanRing(points) {
  if (!Array.isArray(points)) return null;
  let pts = points.map(cleanPoint).filter(Boolean);
  if (pts.length > 1) {
    const a = pts[0], b = pts[pts.length - 1];
    if (Math.abs(a[0] - b[0]) < 1e-9 && Math.abs(a[1] - b[1]) < 1e-9) pts.pop();
  }
  return pts.length >= 3 ? pts : null;
}

function cleanLine(points) {
  if (!Array.isArray(points)) return null;
  const pts = points.map(cleanPoint).filter(Boolean);
  return pts.length >= 2 ? pts : null;
}

function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

function dist2(ax, ay, bx, by) {
  const dx = ax - bx, dy = ay - by;
  return dx * dx + dy * dy;
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

function toast(msg) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { els.toast.hidden = true; }, 4200);
}

function statusOf(h) {
  if ((h.polygons || []).length + (h.lines || []).length > 0) return 'labeled';
  if (h.reviewed) return 'reviewed-empty';
  return 'unreviewed';
}

function isReviewed(h) {
  return statusOf(h) !== 'unreviewed';
}

function pxPerMeter() {
  const half = Number(state.task && state.task.half_m);
  return Number.isFinite(half) && half > 0 ? SIZE / (2 * half) : 0;
}

function fmtScore(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(2) : '—';
}

function fmtArea(areaPx) {
  const ppm = pxPerMeter();
  if (ppm > 0) {
    const m2 = Number(areaPx) / (ppm * ppm);
    if (Number.isFinite(m2)) return (m2 >= 100 ? Math.round(m2) : m2.toFixed(1)) + ' m²';
  }
  return Math.round(Number(areaPx) || 0).toLocaleString() + ' px²';
}

/* ---------------- api ---------------- */

async function apiGet(url) {
  const res = await fetch(url, { headers: { Accept: 'application/json' } });
  if (!res.ok) throw new Error('HTTP ' + res.status + ' for ' + url);
  return res.json();
}

function currentPayload() {
  return {
    polygons: JSON.parse(JSON.stringify(state.human.polygons)),
    lines: JSON.parse(JSON.stringify(state.human.lines)),
    notes: state.human.notes,
    suppress_ai: !!state.human.suppress_ai,
    suppressed_ai: state.human.suppressed_ai.slice(),
    reviewed: !!state.human.reviewed,
  };
}

/* ---------------- drafts ---------------- */

function draftKey(crop) { return DRAFT_PREFIX + crop; }

function storeDraft(crop, payload) {
  if (!crop) return;
  try {
    localStorage.setItem(draftKey(crop), JSON.stringify({ payload, at: Date.now() }));
  } catch (err) { /* storage full / disabled: saving still reports failure */ }
}

function clearDraft(crop) {
  try { localStorage.removeItem(draftKey(crop)); } catch (err) { /* ignore */ }
}

function readDraft(crop) {
  try {
    const raw = localStorage.getItem(draftKey(crop));
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || !parsed.payload) return null;
    return parsed.payload;
  } catch (err) { return null; }
}

/* ---------------- saving ---------------- */

function setSaveState(kind) {
  const label = kind === 'saved' ? 'Saved' : kind === 'saving' ? 'Saving…' : 'Not saved';
  els.saveState.dataset.state = kind;
  els.saveText.textContent = label;
  els.saveState.title = kind === 'saved'
    ? 'All changes saved'
    : kind === 'saving'
      ? 'Saving to server…'
      : 'Changes are kept in a local draft — retry with Ctrl/Cmd+S';
}

function scheduleSave() {
  if (!state.crop) return;
  state.dirty = true;
  state.rev += 1;
  storeDraft(state.crop, currentPayload());
  setSaveState('saving');
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => { saveTimer = null; flushSave(); }, 180);
}

async function flushSave() {
  clearTimeout(saveTimer);
  saveTimer = null;
  if (!state.crop) return;
  if (inFlight) { savePending = true; return; }
  if (!state.dirty) return;
  const crop = state.crop;
  const payload = currentPayload();
  const revAtStart = state.rev;
  inFlight = true;
  setSaveState('saving');
  try {
    const res = await fetch('/api/labels/' + encodeURIComponent(crop), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    await res.json();
    applySaved(crop, payload, revAtStart);
    if (state.crop === crop) {
      if (state.rev !== revAtStart || savePending) {
        savePending = true;
      } else {
        state.dirty = false;
        clearDraft(crop);
        setSaveState('saved');
        if (state.advanceOnSave && state.human.reviewed) {
          state.advanceOnSave = false;
          advanceToNextUnreviewed();
        }
      }
    } else {
      clearDraft(crop);
    }
  } catch (err) {
    if (state.crop === crop) setSaveState('error');
    storeDraft(crop, payload);
    toast('Save failed — edits kept in a local draft');
  } finally {
    inFlight = false;
    if (savePending) {
      savePending = false;
      if (state.dirty) flushSave();
    }
  }
}

function applySaved(crop, payload, revAtStart) {
  const task = state.byCrop.get(crop);
  if (!task) return;
  const saved = normalizeHuman({
    polygons: payload.polygons,
    lines: payload.lines,
    notes: payload.notes,
    suppress_ai: payload.suppress_ai,
    suppressed_ai: payload.suppressed_ai,
    reviewed: payload.reviewed,
    updated: new Date().toISOString(),
  });
  if (crop === state.crop && state.rev !== revAtStart) {
    // edits landed while the request was in flight: keep the live state
    task.human = state.human;
  } else {
    task.human = saved;
    if (crop === state.crop) state.human = saved;
  }
  recomputeTask(task);
  if (crop === state.crop) refreshChrome();
}

function recomputeTask(task) {
  const h = task.human || emptyHuman();
  task.human = h;
  task.labeled = h.polygons.length + h.lines.length > 0;
  task.status = statusOf(h);
}

function flushBeacon() {
  if (!state.crop || !state.dirty) return;
  const body = JSON.stringify(currentPayload());
  const url = '/api/labels/' + encodeURIComponent(state.crop);
  let ok = false;
  try {
    if (navigator.sendBeacon) {
      ok = navigator.sendBeacon(url, new Blob([body], { type: 'application/json' }));
    }
  } catch (err) { ok = false; }
  if (!ok) {
    try { fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body, keepalive: true }); } catch (err) { /* draft remains */ }
  }
}

/* ---------------- task loading ---------------- */

function setStageLoading(on) {
  els.stageLoading.hidden = !on;
}

async function loadCrop(crop) {
  if (!crop) return;
  state.loadToken += 1;
  const token = state.loadToken;
  state.drawing = null;
  state.gesture = null;
  state.sel = { kind: null, index: -1 };
  state.past = [];
  state.future = [];
  state.focusCrop = null;
  setStageLoading(true);

  let task;
  try {
    task = await apiGet('/api/tasks/' + encodeURIComponent(crop));
  } catch (err) {
    setStageLoading(false);
    toast('Could not load crop “' + crop + '”');
    return;
  }
  if (token !== state.loadToken) return;

  const canonical = state.tasks.find((t) => t.crop === crop);
  if (canonical && canonical !== task) Object.assign(canonical, task);
  const current = canonical || task;
  current.human = normalizeHuman(current.human);
  if (!Array.isArray(current.ai)) current.ai = [];
  recomputeTask(current);
  state.crop = crop;
  state.task = current;
  state.byCrop.set(crop, current);
  state.human = current.human;
  state.dirty = false;

  restoreDraftIfAllowed(crop);
  try { localStorage.setItem(LAST_CROP_KEY, crop); } catch (err) { /* ignore */ }

  if (!task.lidar) state.view.mode = 'satellite';
  els.stageEmpty.hidden = true;
  loadCropImages(task);
  syncNotesField();
  refreshAll();
  fitView();
  focusOnSite(true);
  requestDraw();
  syncLoading();
  window.setTimeout(() => {
    if (state.crop === crop) {
      focusOnSite(true);
      requestDraw();
      syncLoading();
    }
  }, 120);

  if (state.dirty) {
    setSaveState('saving');
    flushSave();
  } else {
    setSaveState('saved');
  }
}

function restoreDraftIfAllowed(crop) {
  const h = state.human;
  const backendEmpty = h.polygons.length === 0 && h.lines.length === 0 && !h.notes && !h.reviewed;
  if (!backendEmpty) {
    clearDraft(crop);
    return;
  }
  const draft = readDraft(crop);
  if (!draft) return;
  const payload = normalizeHuman(draft);
  const hasContent = payload.polygons.length + payload.lines.length > 0 || payload.notes || payload.reviewed || payload.suppress_ai;
  if (!hasContent) { clearDraft(crop); return; }
  state.human = payload;
  if (state.task) state.task.human = payload;
  state.dirty = true;
  state.rev += 1;
  toast('Restored unsaved draft for ' + crop);
}

function loadCropImages(task) {
  const cached = state.imageCache.get(task.crop) || {};
  const sat = cached.sat && cached.sat._src === task.image ? cached.sat : imageFor(task.image);
  let lidar = null;
  if (task.lidar) {
    lidar = cached.lidar && cached.lidar._src === task.lidar ? cached.lidar : imageFor(task.lidar);
  }
  state.images = { sat, lidar };
  state.imageCache.set(task.crop, state.images);
  // A cached image can finish before state.images is assigned; draw again now.
  if (sat && sat.complete) requestDraw();
  const ensureDraw = () => {
    if (!sat || !sat.complete) {
      window.setTimeout(ensureDraw, 50);
      return;
    }
    requestDraw();
  };
  window.setTimeout(ensureDraw, 0);
  if (state.imageCache.size > 8) {
    const oldest = state.imageCache.keys().next().value;
    if (oldest !== task.crop) state.imageCache.delete(oldest);
  }
}

function imageFor(src) {
  const img = new Image();
  img._src = src;
  img.decoding = 'async';
  img.addEventListener('load', () => {
    if (img === state.images.sat) syncLoading();
    requestDraw();
  });
  img.addEventListener('error', () => {
    if (img === state.images.sat) syncLoading();
    requestDraw();
  });
  img.src = src;
  return img;
}

function syncLoading() {
  const sat = state.images.sat;
  setStageLoading(!(sat && sat.complete));
}

/* ---------------- picker ---------------- */

let pickerFilter = 'all';
let pickerQuery = '';

function taskStatus(task) {
  return statusOf(normalizeHuman(task.human));
}

function renderPickerChrome() {
  const task = state.task;
  if (task) {
    els.pickerName.textContent = task.crop;
    const done = taskStatus(task) !== 'unreviewed';
    els.pickerGlyph.textContent = done ? '✓' : '•';
    els.pickerGlyph.classList.toggle('done', done);
  }
  renderProgress();
  renderQueue();
  renderPickerList();
}

function renderProgress() {
  const total = state.tasks.length;
  const done = state.tasks.filter((t) => taskStatus(t) !== 'unreviewed').length;
  els.progress.innerHTML = '';
  const b = el('b', null, String(done));
  els.progress.append('✓ ', b, ' / ' + total + ' reviewed');
}

function renderQueue() {
  if (!els.queueList) return;
  const rows = state.tasks.filter((t) => taskStatus(t) === 'unreviewed' && !!t.lidar && t.audit?.status === 'verified');
  els.queueCount.textContent = String(rows.length);
  els.queueHint.textContent = rows.length
    ? 'Verified sites left · ' + rows.length
    : 'No verified sites are ready. Audit pending.';
  els.queueList.replaceChildren();
  if (!rows.length) {
    els.queueList.append(el('div', 'list-empty', 'Nothing left to review.'));
    return;
  }
  for (const task of rows) {
    const row = el('button', 'crop-row');
    row.type = 'button';
    row.dataset.crop = task.crop;
    if (task.crop === state.crop) row.classList.add('is-current');
    const glyph = el('span', 'glyph', task.crop === state.crop ? '▸' : '•');
    const name = el('span', 'crop-name', task.crop);
    const shapes = (task.human && task.human.polygons ? task.human.polygons.length : 0)
      + (task.human && task.human.lines ? task.human.lines.length : 0);
    const meta = el('span', 'crop-meta', shapes ? shapes + ' shape' + (shapes === 1 ? '' : 's') : 'open');
    row.append(glyph, name, meta);
    els.queueList.append(row);
  }
}

function loadCropNextOpen() {
  const tasks = state.tasks;
  if (!tasks.length) return;
  const start = Math.max(0, tasks.findIndex((t) => t.crop === state.crop));
  for (let offset = 1; offset <= tasks.length; offset += 1) {
    const task = tasks[(start + offset) % tasks.length];
    if (task.crop !== state.crop && taskStatus(task) === 'unreviewed' && !!task.lidar && task.audit?.status === 'verified') {
      loadCrop(task.crop);
      return;
    }
  }
  toast('All crops reviewed');
}

function advanceToNextUnreviewed() {
  const tasks = state.tasks;
  if (!tasks.length) return;
  const start = Math.max(0, tasks.findIndex((t) => t.crop === state.crop));
  for (let offset = 1; offset <= tasks.length; offset += 1) {
    const task = tasks[(start + offset) % tasks.length];
    if (task.crop !== state.crop && taskStatus(task) === 'unreviewed' && !!task.lidar && task.audit?.status === 'verified') {
      loadCrop(task.crop);
      return;
    }
  }
  toast('All crops reviewed');
}

function siteFocus() {
  const points = [];
  if (state.human) {
    for (const ring of state.human.polygons || []) for (const p of ring) points.push(p);
    for (const line of state.human.lines || []) for (const p of line) points.push(p);
  }
  if (!points.length && state.task) {
    for (const item of visibleAI()) {
      for (const p of item.item.points || []) points.push(p);
    }
  }
  if (!points.length) return null;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of points) {
    if (!Array.isArray(p) || p.length < 2) continue;
    const x = Number(p[0]), y = Number(p[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minY = Math.min(minY, y); maxY = Math.max(maxY, y);
  }
  if (!Number.isFinite(minX)) return null;
  return {
    x: (minX + maxX) / 2,
    y: (minY + maxY) / 2,
    span: Math.max(240, Math.min(SIZE, Math.max(maxX - minX, maxY - minY) + 120)),
  };
}

function focusOnSite(force = false) {
  if (!force && state.focusCrop === state.crop) return;
  const focus = siteFocus() || { x: SIZE / 2, y: SIZE / 2, span: SIZE };
  const w = els.view.clientWidth || 1;
  const h = els.view.clientHeight || 1;
  const scale = Math.min(w, h) / (focus.span * 1.04);
  state.view.fit = scale;
  state.view.scale = scale;
  state.view.tx = w / 2 - focus.x * scale;
  state.view.ty = h / 2 - focus.y * scale;
  state.focusCrop = state.crop;
  updateZoomLabel();
  requestDraw();
}

function filteredTasks() {
  const q = pickerQuery.trim().toLowerCase();
  return state.tasks.filter((t) => {
    const status = taskStatus(t);
    if (pickerFilter === 'open' && status !== 'unreviewed') return false;
    if (pickerFilter === 'done' && status === 'unreviewed') return false;
    if (q && !t.crop.toLowerCase().includes(q)) return false;
    return true;
  });
}

function renderPickerList() {
  if (els.pickerPop.hidden) return;
  const rows = filteredTasks();
  els.pickerList.replaceChildren();
  if (!rows.length) {
    els.pickerList.append(el('div', 'picker-empty', 'No crops match.'));
    return;
  }
  for (const task of rows) {
    const status = taskStatus(task);
    const row = el('button', 'crop-row');
    row.type = 'button';
    row.dataset.crop = task.crop;
    row.setAttribute('role', 'option');
    if (task.crop === state.crop) row.classList.add('is-current');
    row.setAttribute('aria-selected', task.crop === state.crop ? 'true' : 'false');
    const glyph = el('span', 'glyph', status === 'unreviewed' ? '•' : '✓');
    if (status !== 'unreviewed') glyph.classList.add('done');
    const name = el('span', 'crop-name', task.crop);
    const shapes = (task.human && task.human.polygons ? task.human.polygons.length : 0)
      + (task.human && task.human.lines ? task.human.lines.length : 0);
    const meta = el('span', 'crop-meta', status === 'reviewed-empty' ? 'empty' : shapes ? shapes + ' shape' + (shapes === 1 ? '' : 's') : '—');
    row.append(glyph, name, meta);
    els.pickerList.append(row);
  }
}

function openPicker() {
  els.pickerPop.hidden = false;
  els.pickerBtn.setAttribute('aria-expanded', 'true');
  renderPickerList();
  positionPickerPopover();
  els.cropSearch.focus();
  els.cropSearch.select();
}

function positionPickerPopover() {
  if (els.pickerPop.hidden) return;
  const margin = 8;
  els.pickerPop.style.left = '0px';
  const rect = els.pickerPop.getBoundingClientRect();
  let shift = 0;
  if (rect.right > window.innerWidth - margin) shift = window.innerWidth - margin - rect.right;
  if (rect.left + shift < margin) shift += margin - (rect.left + shift);
  els.pickerPop.style.left = Math.round(shift) + 'px';
}

function closePicker() {
  els.pickerPop.hidden = true;
  els.pickerBtn.setAttribute('aria-expanded', 'false');
}

function setPickerFilter(filter) {
  pickerFilter = filter;
  for (const chip of els.cropFilters.querySelectorAll('.chip')) {
    const on = chip.dataset.filter === filter;
    chip.classList.toggle('is-on', on);
    chip.setAttribute('aria-selected', on ? 'true' : 'false');
  }
  renderPickerList();
}

/* ---------------- sidebar ---------------- */

function visibleAI() {
  const task = state.task;
  if (!task || state.human.suppress_ai) return [];
  const hidden = new Set(state.human.suppressed_ai);
  return (task.ai || [])
    .map((item, index) => ({ item, index }))
    .filter(({ item }) => {
      if (!item || !Array.isArray(item.points) || hidden.has(String(item.id))) return false;
      return item.points.length >= (item.kind === 'line' ? 2 : 3);
    });
}

function refreshAll() {
  refreshChrome();
  refreshSidebar();
  renderPickerChrome();
  updateToolButtons();
  updateHistoryButtons();
  updateStageHint();
}

function refreshChrome() {
  renderPickerChrome();
}

function refreshSidebar() {
  renderViewToggle();
  renderAIList();
  renderLabelList();
  renderReviewButton();
}

function renderViewToggle() {
  for (const btn of els.viewToggle.querySelectorAll('button')) {
    const on = btn.dataset.view === state.view.mode;
    btn.classList.toggle('is-on', on);
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  const lidarBtn = els.viewToggle.querySelector('[data-view="lidar"]');
  if (lidarBtn) {
    const hasLidar = !!(state.task && state.task.lidar);
    lidarBtn.hidden = !hasLidar;
    lidarBtn.title = hasLidar ? 'Lidar terrain' : 'No lidar crop for this AOI';
  }
  els.showAI.checked = !state.human.suppress_ai;
  renderProvenance();
}

function renderProvenance() {
  const task = state.task;
  let label = '';
  if (task) {
    label = state.view.mode === 'lidar'
      ? (task.lidar ? (task.lidar_label || '') : '')
      : (task.satellite_label || '');
  }
  els.provenance.textContent = label;
  els.provenance.hidden = !label;
}

function renderAIList() {
  const list = els.aiList;
  list.replaceChildren();
  const task = state.task;
  const all = task ? (task.ai || []) : [];
  const suppressed = new Set(state.human.suppressed_ai);
  const hiddenCount = state.human.suppress_ai ? all.length : suppressed.size;
  const visible = visibleAI();
  els.aiCount.textContent = String(visible.length);

  const existingRestore = document.getElementById('aiRestore');
  if (existingRestore) existingRestore.remove();
  els.aiAcceptAll.hidden = visible.length === 0;
  els.aiHideAll.hidden = all.length === 0 || visible.length === 0;
  els.aiHint.hidden = all.length === 0;

  if (hiddenCount > 0) {
    const restore = el('button', 'mini', 'Restore ' + hiddenCount + ' hidden');
    restore.type = 'button';
    restore.id = 'aiRestore';
    restore.title = 'Show hidden proposals again';
    restore.addEventListener('click', restoreAI);
    els.aiAcceptAll.parentElement.append(restore);
  }

  if (!all.length) {
    list.append(el('div', 'list-empty', 'No AI proposals for this crop.'));
    return;
  }
  for (const { item, index } of visible) {
    const row = el('div', 'item');
    const swatch = el('span', 'swatch ai');
    const main = el('button', 'item-main');
    main.type = 'button';
    main.title = 'Accept proposal ' + (index + 1);
    main.append(
      el('span', 'item-name', item.name || ('proposal ' + (index + 1))),
      el('span', 'item-sub', Number(item.score) > 0 ? 'score ' + fmtScore(item.score) + ' · ' + fmtArea(item.area_px) : fmtArea(item.area_px))
    );
    main.addEventListener('click', () => adoptAI(item));
    const use = el('button', 'tiny', 'Use');
    use.type = 'button';
    use.title = 'Adopt as a label';
    use.addEventListener('click', () => adoptAI(item));
    const hide = el('button', 'tiny danger', 'Hide');
    hide.type = 'button';
    hide.title = 'Hide this proposal';
    hide.addEventListener('click', () => hideAI(item.id));
    row.append(swatch, main, use, hide);
    list.append(row);
  }
  if (!visible.length) {
    list.append(el('div', 'list-empty', state.human.suppress_ai ? 'Proposals hidden.' : 'All proposals used or hidden.'));
  }
}

function renderLabelList() {
  const list = els.labelList;
  list.replaceChildren();
  const polys = state.human.polygons;
  const lines = state.human.lines;
  els.labelCount.textContent = String(polys.length + lines.length);
  if (!polys.length && !lines.length) {
    list.append(el('div', 'list-empty', 'No labels yet. Draw a polygon or line.'));
    return;
  }
  polys.forEach((ring, index) => {
    list.append(labelRow('polygon', index, 'Polygon ' + (index + 1), ring.length + ' pts', 'poly'));
  });
  lines.forEach((line, index) => {
    list.append(labelRow('line', index, 'Line ' + (index + 1), line.length + ' pts', 'line'));
  });
}

function labelRow(kind, index, name, sub, swatchCls) {
  const row = el('div', 'item');
  if (state.sel.kind === kind && state.sel.index === index) row.classList.add('is-on');
  const swatch = el('span', 'swatch ' + swatchCls);
  const main = el('button', 'item-main');
  main.type = 'button';
  main.title = 'Select ' + name;
  main.append(el('span', 'item-name', name), el('span', 'item-sub', sub));
  main.addEventListener('click', () => {
    selectShape(kind, index);
    setTool('select');
    requestDraw();
  });
  const del = el('button', 'tiny danger', '×');
  del.type = 'button';
  del.title = 'Delete ' + name;
  del.setAttribute('aria-label', 'Delete ' + name);
  del.addEventListener('click', () => {
    selectShape(kind, index);
    deleteSelection();
  });
  row.append(swatch, main, del);
  return row;
}

function renderReviewButton() {
  const shapes = state.human.polygons.length + state.human.lines.length;
  const reviewed = state.human.reviewed;
  els.reviewBtn.classList.toggle('is-on', reviewed);
  els.reviewBtn.setAttribute('aria-pressed', reviewed ? 'true' : 'false');
  els.reviewBtn.textContent = shapes > 0
    ? (reviewed ? 'Reviewed ✓' : 'Mark reviewed')
    : (reviewed ? 'No structures ✓ (reviewed)' : 'No structures — mark reviewed');
}

/* ---------------- editing core ---------------- */

function pushHistory() {
  state.past.push(JSON.stringify({ polygons: state.human.polygons, lines: state.human.lines }));
  if (state.past.length > 120) state.past.shift();
  state.future.length = 0;
  updateHistoryButtons();
}

function updateHistoryButtons() {
  els.undoBtn.disabled = state.past.length === 0;
  els.redoBtn.disabled = state.future.length === 0;
}

function afterEdit(structural) {
  if (state.task) {
    state.task.human = state.human;
    recomputeTask(state.task);
  }
  scheduleSave();
  refreshSidebar();
  refreshChrome();
  updateToolButtons();
  requestDraw();
  if (structural) updateHistoryButtons();
}

function undo() {
  if (!state.past.length) return;
  state.future.push(JSON.stringify({ polygons: state.human.polygons, lines: state.human.lines }));
  const snap = JSON.parse(state.past.pop());
  state.human.polygons = snap.polygons;
  state.human.lines = snap.lines;
  state.sel = { kind: null, index: -1 };
  afterEdit(true);
}

function redo() {
  if (!state.future.length) return;
  state.past.push(JSON.stringify({ polygons: state.human.polygons, lines: state.human.lines }));
  const snap = JSON.parse(state.future.pop());
  state.human.polygons = snap.polygons;
  state.human.lines = snap.lines;
  state.sel = { kind: null, index: -1 };
  afterEdit(true);
}

function selectShape(kind, index) {
  state.sel = { kind, index };
  refreshSidebar();
  updateToolButtons();
  requestDraw();
}

function deleteSelection() {
  if (state.drawing) {
    state.drawing.points.pop();
    if (!state.drawing.points.length) state.drawing = null;
    updateStageHint();
    updateToolButtons();
    requestDraw();
    return;
  }
  const { kind, index } = state.sel;
  if (!kind || index < 0) return;
  const arr = kind === 'polygon' ? state.human.polygons : state.human.lines;
  if (index >= arr.length) return;
  pushHistory();
  arr.splice(index, 1);
  state.sel = { kind: null, index: -1 };
  afterEdit(true);
}

function toggleReviewed() {
  const becameReviewed = !state.human.reviewed;
  state.human.reviewed = becameReviewed;
  if (becameReviewed) state.advanceOnSave = true;
  afterEdit(false);
  if (becameReviewed) flushSave();
}

/* ---------------- AI actions ---------------- */

function adoptAI(item) {
  if (item.kind === 'line') {
    const line = cleanLine(item.points);
    if (!line) { toast('Proposal has no usable geometry'); return; }
    pushHistory();
    state.human.lines.push(line);
    markAIHidden(item.id);
    state.sel = { kind: 'line', index: state.human.lines.length - 1 };
    afterEdit(true);
    return;
  }
  const ring = cleanRing(item.points);
  if (!ring) { toast('Proposal has no usable geometry'); return; }
  pushHistory();
  state.human.polygons.push(ring);
  markAIHidden(item.id);
  state.sel = { kind: 'polygon', index: state.human.polygons.length - 1 };
  afterEdit(true);
}

function hideAI(id) {
  markAIHidden(id);
  afterEdit(false);
}

function markAIHidden(id) {
  const key = String(id);
  if (!state.human.suppressed_ai.includes(key)) state.human.suppressed_ai.push(key);
}

function restoreAI() {
  state.human.suppress_ai = false;
  state.human.suppressed_ai = [];
  afterEdit(false);
  flushSave().then(syncAIFromServer, syncAIFromServer);
}

async function syncAIFromServer() {
  const crop = state.crop;
  if (!crop) return;
  try {
    const task = await apiGet('/api/tasks/' + encodeURIComponent(crop));
    if (state.crop !== crop || !Array.isArray(task.ai)) return;
    state.task.ai = task.ai;
    const canonical = state.tasks.find((t) => t.crop === crop);
    if (canonical) canonical.ai = task.ai;
    renderAIList();
    requestDraw();
  } catch (err) { /* proposals refresh is best-effort */ }
}

function acceptAllAI() {
  const items = visibleAI();
  if (!items.length) return;
  pushHistory();
  for (const { item } of items) {
    if (item.kind === 'line') {
      const line = cleanLine(item.points);
      if (!line) continue;
      state.human.lines.push(line);
    } else {
      const ring = cleanRing(item.points);
      if (!ring) continue;
      state.human.polygons.push(ring);
    }
    markAIHidden(item.id);
  }
  state.sel = { kind: null, index: -1 };
  afterEdit(true);
}

function hideAllAI() {
  if (!state.task || !(state.task.ai || []).length) return;
  state.human.suppress_ai = true;
  afterEdit(false);
}

/* ---------------- canvas view ---------------- */

function fitView() {
  const w = els.view.clientWidth || 1;
  const h = els.view.clientHeight || 1;
  const scale = Math.min(w, h) / (SIZE * 1.04);
  state.view.fit = scale;
  state.view.scale = scale;
  state.view.tx = (w - SIZE * scale) / 2;
  state.view.ty = (h - SIZE * scale) / 2;
  updateZoomLabel();
}

function updateZoomLabel() {
  const pct = state.view.fit > 0 ? Math.round((state.view.scale / state.view.fit) * 100) : 100;
  els.zoomLabel.textContent = pct + '%';
}

function panBy(dx, dy) {
  state.view.tx -= dx;
  state.view.ty -= dy;
  requestDraw();
}

function requestDraw() {
  if (rafId) return;
  rafId = requestAnimationFrame(() => {
    rafId = 0;
    draw();
  });
}

let lastHost = { w: 0, h: 0 };

function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, els.host.clientWidth);
  const h = Math.max(1, els.host.clientHeight);
  const changes = els.view.width !== Math.round(w * dpr) || els.view.height !== Math.round(h * dpr);
  if (changes && lastHost.w > 0) {
    // keep the world point at the viewport centre fixed
    state.view.tx += (w - lastHost.w) / 2;
    state.view.ty += (h - lastHost.h) / 2;
  }
  lastHost = { w, h };
  els.view.width = Math.round(w * dpr);
  els.view.height = Math.round(h * dpr);
  if (changes) requestDraw();
}

function w2s(x, y) {
  const v = state.view;
  return { x: x * v.scale + v.tx, y: y * v.scale + v.ty };
}

function s2w(x, y) {
  const v = state.view;
  return { x: (x - v.tx) / v.scale, y: (y - v.ty) / v.scale };
}

function localPoint(evt) {
  const rect = els.view.getBoundingClientRect();
  return { x: evt.clientX - rect.left, y: evt.clientY - rect.top };
}

function tracePoints(c, pts) {
  if (!pts.length) return;
  c.beginPath();
  c.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i += 1) c.lineTo(pts[i][0], pts[i][1]);
}

function traceRing(c, pts) {
  tracePoints(c, pts);
  c.closePath();
}

function draw() {
  const canvas = els.view;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.width;
  const h = canvas.height;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#0a0c10';
  ctx.fillRect(0, 0, w, h);

  const v = state.view;
  ctx.setTransform(dpr * v.scale, 0, 0, dpr * v.scale, dpr * v.tx, dpr * v.ty);
  const img = v.mode === 'lidar' ? state.images.lidar : state.images.sat;
  if (img && img.complete && img.naturalWidth) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(img, 0, 0, SIZE, SIZE);
  } else {
    drawPlaceholder();
  }
  ctx.strokeStyle = 'rgba(255,255,255,.14)';
  ctx.lineWidth = 1 / v.scale;
  ctx.strokeRect(0, 0, SIZE, SIZE);

  // AI proposals (behind human labels)
  {
    for (const { item } of visibleAI()) {
      const ring = cleanRing(item.points);
      if (!ring) continue;
      traceRing(ctx, ring);
      ctx.fillStyle = 'rgba(244,114,182,.12)';
      ctx.fill();
      ctx.setLineDash([7 / v.scale, 5 / v.scale]);
      ctx.strokeStyle = 'rgba(244,114,182,.95)';
      ctx.lineWidth = 1.8 / v.scale;
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // Human polygons
  state.human.polygons.forEach((ring, index) => {
    const selected = state.sel.kind === 'polygon' && state.sel.index === index;
    traceRing(ctx, ring);
    ctx.fillStyle = selected ? 'rgba(56,189,248,.26)' : 'rgba(56,189,248,.15)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(3,10,16,.7)';
    ctx.lineWidth = 5 / v.scale;
    ctx.stroke();
    ctx.strokeStyle = selected ? '#e0f2fe' : '#38bdf8';
    ctx.lineWidth = (selected ? 3 : 2) / v.scale;
    ctx.stroke();
  });

  // Human lines
  state.human.lines.forEach((line, index) => {
    const selected = state.sel.kind === 'line' && state.sel.index === index;
    tracePoints(ctx, line);
    ctx.strokeStyle = 'rgba(3,10,16,.7)';
    ctx.lineWidth = 6 / v.scale;
    ctx.stroke();
    ctx.strokeStyle = selected ? '#ffe0bf' : '#fdba74';
    ctx.lineWidth = selected ? 3.2 / v.scale : 2.6 / v.scale;
    ctx.stroke();
  });

  // In-progress drawing
  if (state.drawing && state.drawing.points.length) {
    const pts = state.drawing.points.slice();
    if (state.hover) pts.push([state.hover.x, state.hover.y]);
    const isPoly = state.drawing.kind === 'polygon';
    if (isPoly && pts.length > 2) {
      tracePoints(ctx, pts);
      ctx.closePath();
      ctx.fillStyle = 'rgba(56,189,248,.12)';
      ctx.fill();
    }
    tracePoints(ctx, pts);
    ctx.strokeStyle = '#7dd3fc';
    ctx.lineWidth = 2 / v.scale;
    ctx.stroke();
  }

  // Screen-space decorations
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawSelectionHandles();
  drawAIBadges();
  drawDrawingMarkers();
}

function drawPlaceholder() {
  ctx.fillStyle = '#0f1319';
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.strokeStyle = 'rgba(255,255,255,.045)';
  ctx.lineWidth = 2;
  for (let i = 1; i < 8; i += 1) {
    const p = (SIZE / 8) * i;
    ctx.beginPath();
    ctx.moveTo(p, 0); ctx.lineTo(p, SIZE);
    ctx.moveTo(0, p); ctx.lineTo(SIZE, p);
    ctx.stroke();
  }
}

function selectedPoints() {
  if (state.sel.kind === 'polygon') return state.human.polygons[state.sel.index] || null;
  if (state.sel.kind === 'line') return state.human.lines[state.sel.index] || null;
  return null;
}

function drawSelectionHandles() {
  const pts = selectedPoints();
  if (!pts) return;
  for (const p of pts) {
    const s = w2s(p[0], p[1]);
    ctx.fillStyle = '#f8fafc';
    ctx.strokeStyle = '#0b1220';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.rect(s.x - 3.5, s.y - 3.5, 7, 7);
    ctx.fill();
    ctx.stroke();
  }
  if (state.tool === 'select') {
    const n = pts.length;
    const edges = state.sel.kind === 'polygon' ? n : n - 1;
    for (let i = 0; i < edges; i += 1) {
      const a = pts[i];
      const b = pts[(i + 1) % n];
      const s = w2s((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
      ctx.beginPath();
      ctx.arc(s.x, s.y, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(15,23,42,.85)';
      ctx.fill();
      ctx.strokeStyle = '#7dd3fc';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
  }
}

function drawAIBadges() {
  if (!visibleAI().length) return;
  ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'middle';
  for (const { item, index } of visibleAI()) {
    const ring = cleanRing(item.points);
    if (!ring) continue;
    let cx = 0, cy = 0;
    for (const p of ring) { cx += p[0]; cy += p[1]; }
    const s = w2s(cx / ring.length, cy / ring.length);
    const label = 'AI ' + (index + 1);
    const tw = ctx.measureText(label).width;
    const bw = tw + 14;
    const bh = 16;
    roundRect(s.x - bw / 2, s.y - bh / 2, bw, bh, 4);
    ctx.fillStyle = 'rgba(12,10,18,.88)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(244,114,182,.9)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#fbcfe8';
    ctx.fillText(label, s.x - tw / 2, s.y + 0.5);
  }
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  if (ctx.roundRect) {
    ctx.roundRect(x, y, w, h, r);
    return;
  }
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawDrawingMarkers() {
  if (!state.drawing) return;
  for (const p of state.drawing.points) {
    const s = w2s(p[0], p[1]);
    ctx.beginPath();
    ctx.arc(s.x, s.y, 3.4, 0, Math.PI * 2);
    ctx.fillStyle = '#bae6fd';
    ctx.fill();
    ctx.strokeStyle = '#082f49';
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }
  if (state.drawing.points.length > 1 && state.drawing.kind === 'polygon') {
    const first = w2s(state.drawing.points[0][0], state.drawing.points[0][1]);
    ctx.beginPath();
    ctx.arc(first.x, first.y, 6, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(125,211,252,.7)';
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }
}

/* ---------------- hit testing ---------------- */

function pointInRing(pt, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i, i += 1) {
    const xi = ring[i][0], yi = ring[i][1];
    const xj = ring[j][0], yj = ring[j][1];
    const hit = (yi > pt.y) !== (yj > pt.y) && pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi) + xi;
    if (hit) inside = !inside;
  }
  return inside;
}

function segDist2(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const len2 = dx * dx + dy * dy;
  let t = len2 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0;
  t = clamp(t, 0, 1);
  return dist2(px, py, ax + t * dx, ay + t * dy);
}

function lineScreenDist(pt, pts) {
  let best = Infinity;
  for (let i = 0; i < pts.length - 1; i += 1) {
    const a = w2s(pts[i][0], pts[i][1]);
    const b = w2s(pts[i + 1][0], pts[i + 1][1]);
    best = Math.min(best, segDist2(pt.x, pt.y, a.x, a.y, b.x, b.y));
  }
  return Math.sqrt(best);
}

function ringScreenDist(pt, ring) {
  let best = Infinity;
  for (let i = 0; i < ring.length; i += 1) {
    const a = w2s(ring[i][0], ring[i][1]);
    const b = w2s(ring[(i + 1) % ring.length][0], ring[(i + 1) % ring.length][1]);
    best = Math.min(best, segDist2(pt.x, pt.y, a.x, a.y, b.x, b.y));
  }
  return Math.sqrt(best);
}

function hitHumanShape(local) {
  const world = s2w(local.x, local.y);
  for (let i = state.human.polygons.length - 1; i >= 0; i -= 1) {
    const ring = state.human.polygons[i];
    if (pointInRing(world, ring) || ringScreenDist(local, ring) < 7) {
      return { kind: 'polygon', index: i };
    }
  }
  for (let i = state.human.lines.length - 1; i >= 0; i -= 1) {
    if (lineScreenDist(local, state.human.lines[i]) < 8) return { kind: 'line', index: i };
  }
  return null;
}

function hitAI(local) {
  const world = s2w(local.x, local.y);
  for (const { item } of visibleAI()) {
    const ring = cleanRing(item.points);
    if (!ring) continue;
    if (pointInRing(world, ring) || ringScreenDist(local, ring) < 6) return item;
  }
  return null;
}

/* ---------------- interaction ---------------- */

function finishDrawing() {
  if (!state.drawing) return;
  const { kind, points } = state.drawing;
  const cleaned = kind === 'polygon' ? cleanRing(points) : cleanLine(points);
  state.drawing = null;
  state.hover = null;
  updateStageHint();
  if (!cleaned) { requestDraw(); return; }
  pushHistory();
  if (kind === 'polygon') {
    state.human.polygons.push(cleaned);
    state.sel = { kind: 'polygon', index: state.human.polygons.length - 1 };
  } else {
    state.human.lines.push(cleaned);
    state.sel = { kind: 'line', index: state.human.lines.length - 1 };
  }
  afterEdit(true);
}

function cancelDrawing() {
  if (!state.drawing) return;
  state.drawing = null;
  state.hover = null;
  updateStageHint();
  updateToolButtons();
  requestDraw();
}

function updateStageHint() {
  const hint = els.stageHint;
  if (state.drawing) {
    hint.hidden = false;
    hint.textContent = state.drawing.points.length
      ? 'Click to add · Enter to finish · Esc to cancel'
      : 'Click to start';
  } else {
    hint.hidden = true;
  }
}

function setTool(tool) {
  if (state.tool === tool) {
    if (tool !== 'select' && state.drawing) finishDrawing();
    return;
  }
  if (state.drawing) cancelDrawing();
  state.tool = tool;
  if (tool !== 'select') state.sel = { kind: null, index: -1 };
  updateToolButtons();
  requestDraw();
}

function updateToolButtons() {
  for (const btn of document.querySelectorAll('.tool[data-tool]')) {
    const on = btn.dataset.tool === state.tool;
    btn.classList.toggle('is-on', on);
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  els.host.classList.toggle('mode-select', state.tool === 'select');
  els.deleteBtn.disabled = !state.drawing && !(state.sel.kind && state.sel.index >= 0);
}

function onPointerDown(evt) {
  if (!state.crop) return;
  const local = localPoint(evt);
  const world = s2w(local.x, local.y);

  if (evt.button === 1 || evt.button === 2 || state.spaceDown) {
    evt.preventDefault();
    state.gesture = { type: 'pan', sx: local.x, sy: local.y, tx: state.view.tx, ty: state.view.ty };
    els.host.classList.add('panning');
    return;
  }
  if (evt.button !== 0) return;

  if (state.tool === 'polygon' || state.tool === 'line') {
    if (!state.drawing) {
      state.drawing = { kind: state.tool, points: [] };
    }
    const pts = state.drawing.points;
    if (pts.length >= 3 && state.drawing.kind === 'polygon') {
      const first = w2s(pts[0][0], pts[0][1]);
      if (dist2(first.x, first.y, local.x, local.y) < 100) {
        finishDrawing();
        return;
      }
    }
    if (pts.length >= 2) {
      const last = w2s(pts[pts.length - 1][0], pts[pts.length - 1][1]);
      if (dist2(last.x, last.y, local.x, local.y) < 4) { requestDraw(); return; }
    }
    pts.push([clamp(world.x, 0, SIZE), clamp(world.y, 0, SIZE)]);
    updateStageHint();
    updateToolButtons();
    requestDraw();
    return;
  }

  // Select tool
  const pts = selectedPoints();
  if (pts) {
    for (let i = pts.length - 1; i >= 0; i -= 1) {
      const s = w2s(pts[i][0], pts[i][1]);
      if (dist2(s.x, s.y, local.x, local.y) < 81) {
        state.gesture = { type: 'vertex', index: i, moved: false };
        return;
      }
    }
    const n = pts.length;
    const edges = state.sel.kind === 'polygon' ? n : n - 1;
    for (let i = 0; i < edges; i += 1) {
      const a = pts[i];
      const b = pts[(i + 1) % n];
      const s = w2s((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
      if (dist2(s.x, s.y, local.x, local.y) < 49) {
        pushHistory();
        pts.splice(i + 1, 0, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
        state.gesture = { type: 'vertex', index: i + 1, moved: true };
        afterEdit(true);
        return;
      }
    }
  }

  const hit = hitHumanShape(local);
  if (hit) {
    state.sel = hit;
    const shapePts = hit.kind === 'polygon' ? state.human.polygons[hit.index] : state.human.lines[hit.index];
    state.gesture = {
      type: 'move',
      origin: shapePts.map((p) => [p[0], p[1]]),
      start: world,
      moved: false,
    };
    refreshSidebar();
    updateToolButtons();
    requestDraw();
    return;
  }

  const aiHit = hitAI(local);
  if (aiHit) {
    if (evt.shiftKey || evt.altKey) hideAI(aiHit.id);
    else adoptAI(aiHit);
    return;
  }

  state.sel = { kind: null, index: -1 };
  refreshSidebar();
  updateToolButtons();
  requestDraw();
  state.gesture = { type: 'pan', sx: local.x, sy: local.y, tx: state.view.tx, ty: state.view.ty };
  els.host.classList.add('panning');
}

function onPointerMove(evt) {
  const local = localPoint(evt);
  if (state.drawing) {
    state.hover = s2w(local.x, local.y);
    requestDraw();
  }
  const g = state.gesture;
  if (!g) return;
  if (g.type === 'pan') {
    state.view.tx = g.tx + (local.x - g.sx);
    state.view.ty = g.ty + (local.y - g.sy);
    requestDraw();
    return;
  }
  const world = s2w(local.x, local.y);
  if (g.type === 'vertex') {
    const pts = selectedPoints();
    if (!pts) return;
    if (!g.moved) { pushHistory(); g.moved = true; }
    pts[g.index] = [clamp(world.x, 0, SIZE), clamp(world.y, 0, SIZE)];
    requestDraw();
    return;
  }
  if (g.type === 'move') {
    const shapePts = selectedPoints();
    if (!shapePts) return;
    if (!g.moved) {
      if (dist2(world.x, world.y, g.start.x, g.start.y) * state.view.scale * state.view.scale < 4) return;
      pushHistory();
      g.moved = true;
    }
    const src = g.origin;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of src) {
      if (p[0] < minX) minX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] > maxY) maxY = p[1];
    }
    let dx = world.x - g.start.x;
    let dy = world.y - g.start.y;
    dx = clamp(dx, -minX, SIZE - maxX);
    dy = clamp(dy, -minY, SIZE - maxY);
    for (let i = 0; i < shapePts.length; i += 1) {
      shapePts[i] = [src[i][0] + dx, src[i][1] + dy];
    }
    requestDraw();
  }
}

function onPointerUp() {
  const g = state.gesture;
  els.host.classList.remove('panning');
  state.gesture = null;
  if (!g) return;
  if ((g.type === 'vertex' || g.type === 'move') && g.moved) afterEdit(true);
}

function zoomAt(local, factor) {
  const v = state.view;
  const wx = (local.x - v.tx) / v.scale;
  const wy = (local.y - v.ty) / v.scale;
  const next = clamp(v.scale * factor, MIN_SCALE, MAX_SCALE);
  v.scale = next;
  v.tx = local.x - wx * next;
  v.ty = local.y - wy * next;
  updateZoomLabel();
  requestDraw();
}

function zoomCenter(factor) {
  zoomAt({ x: els.view.clientWidth / 2, y: els.view.clientHeight / 2 }, factor);
}

/* ---------------- keyboard ---------------- */

function isTypingTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

function navigate(step) {
  if (!state.tasks.length) return;
  const index = state.tasks.findIndex((t) => t.crop === state.crop);
  const next = (index < 0 ? 0 : index + step + state.tasks.length * 2) % state.tasks.length;
  const crop = state.tasks[next].crop;
  if (crop === state.crop) return;
  flushSave();
  loadCrop(crop);
}

function onKeyDown(evt) {
  if (isTypingTarget(evt.target)) {
    if (evt.key === 'Escape') {
      if (evt.target === els.cropSearch && !els.pickerPop.hidden) closePicker();
      evt.target.blur();
    }
    return;
  }
  const mod = evt.metaKey || evt.ctrlKey;
  if (mod && evt.key.toLowerCase() === 's') {
    evt.preventDefault();
    flushSave();
    return;
  }
  if (mod && evt.key.toLowerCase() === 'z') {
    evt.preventDefault();
    if (evt.shiftKey) redo(); else undo();
    return;
  }
  if (mod && evt.key.toLowerCase() === 'y') {
    evt.preventDefault();
    redo();
    return;
  }
  if (mod) return;

  switch (evt.key) {
    case 'p': case 'P': setTool('polygon'); break;
    case 'l': case 'L': setTool('line'); break;
    case 'v': case 'V': setTool('select'); break;
    case 'Enter':
      evt.preventDefault();
      if (state.drawing) finishDrawing();
      break;
    case 'Escape':
      if (state.drawing) cancelDrawing();
      else if (!els.pickerPop.hidden) closePicker();
      else { state.sel = { kind: null, index: -1 }; refreshSidebar(); updateToolButtons(); requestDraw(); }
      break;
    case 'Delete': case 'Backspace':
      evt.preventDefault();
      deleteSelection();
      break;
    case '[': navigate(-1); break;
    case ']': navigate(1); break;
    case 'ArrowLeft': case 'a': case 'A':
      evt.preventDefault();
      panBy(evt.shiftKey ? 240 : 80, 0);
      break;
    case 'ArrowRight': case 'd': case 'D':
      evt.preventDefault();
      panBy(evt.shiftKey ? -240 : -80, 0);
      break;
    case 'ArrowUp': case 'w': case 'W':
      evt.preventDefault();
      panBy(0, evt.shiftKey ? 240 : 80);
      break;
    case 'ArrowDown': case 's': case 'S':
      evt.preventDefault();
      panBy(0, evt.shiftKey ? -240 : -80);
      break;
    case ' ': evt.preventDefault(); state.spaceDown = true; break;
    case '+': case '=': evt.preventDefault(); zoomCenter(1.25); break;
    case '-': case '_': evt.preventDefault(); zoomCenter(0.8); break;
    default: break;
  }
}

function onKeyUp(evt) {
  if (evt.key === ' ') state.spaceDown = false;
}

/* ---------------- wiring ---------------- */

function wire() {
  // Picker
  els.pickerBtn.addEventListener('click', (evt) => {
    evt.stopPropagation();
    if (els.pickerPop.hidden) openPicker(); else closePicker();
  });
  els.pickerPop.addEventListener('click', (evt) => evt.stopPropagation());
  els.cropSearch.addEventListener('input', () => {
    pickerQuery = els.cropSearch.value;
    renderPickerList();
  });
  els.cropFilters.addEventListener('click', (evt) => {
    const chip = evt.target.closest('.chip');
    if (!chip) return;
    setPickerFilter(chip.dataset.filter);
  });
  els.pickerList.addEventListener('click', (evt) => {
    const row = evt.target.closest('.crop-row');
    if (!row) return;
    closePicker();
    const crop = row.dataset.crop;
    if (crop !== state.crop) {
      flushSave();
      loadCrop(crop);
    }
  });
  els.queueList.addEventListener('click', (evt) => {
    const row = evt.target.closest('.crop-row');
    if (!row) return;
    const crop = row.dataset.crop;
    if (crop !== state.crop) {
      flushSave();
      loadCrop(crop);
    }
  });
  els.queueNext.addEventListener('click', () => {
    if (state.dirty) flushSave().then(() => loadCropNextOpen());
    else loadCropNextOpen();
  });
  els.resetLabels.addEventListener('click', async () => {
    if (!window.confirm('Reset all labeler labels? A backup is saved first.')) return;
    try {
      const res = await fetch('/api/reset-labels', { method: 'POST', headers: { Accept: 'application/json' } });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      for (const key of Object.keys(localStorage)) {
        if (key.startsWith(DRAFT_PREFIX)) localStorage.removeItem(key);
      }
      window.location.reload();
    } catch (err) {
      toast('Reset failed');
    }
  });
  document.addEventListener('click', () => closePicker());

  // Navigation and save
  els.prevBtn.addEventListener('click', () => navigate(-1));
  els.nextBtn.addEventListener('click', () => navigate(1));
  els.saveState.addEventListener('click', () => {
    if (state.dirty) flushSave();
  });

  // Tools
  for (const btn of document.querySelectorAll('.tool[data-tool]')) {
    btn.addEventListener('click', () => setTool(btn.dataset.tool));
  }
  els.deleteBtn.addEventListener('click', deleteSelection);
  els.undoBtn.addEventListener('click', undo);
  els.redoBtn.addEventListener('click', redo);
  els.zoomIn.addEventListener('click', () => zoomCenter(1.25));
  els.zoomOut.addEventListener('click', () => zoomCenter(0.8));
  els.zoomOverlay.addEventListener('pointerdown', (evt) => evt.stopPropagation());
  els.zoomOverlay.addEventListener('wheel', (evt) => evt.stopPropagation(), { passive: true });

  // View
  els.viewToggle.addEventListener('click', (evt) => {
    const btn = evt.target.closest('button[data-view]');
    if (!btn) return;
    const mode = btn.dataset.view;
    if (mode === 'lidar' && !(state.task && state.task.lidar)) return;
    state.view.mode = mode;
    renderViewToggle();
    requestDraw();
  });
  els.showAI.addEventListener('change', () => {
    if (els.showAI.checked) {
      state.human.suppress_ai = false;
      state.human.suppressed_ai = [];
      afterEdit(false);
      flushSave().then(syncAIFromServer, syncAIFromServer);
    } else {
      state.human.suppress_ai = true;
      afterEdit(false);
    }
  });

  // AI
  els.aiAcceptAll.addEventListener('click', acceptAllAI);
  els.aiHideAll.addEventListener('click', hideAllAI);

  // Labels
  els.reviewBtn.addEventListener('click', toggleReviewed);

  // Notes
  els.notes.addEventListener('input', () => {
    state.human.notes = els.notes.value;
    updateNotesCount();
    scheduleSave();
  });

  // Export
  els.exportBtn.addEventListener('click', (evt) => {
    evt.preventDefault();
    const go = () => {
      const a = document.createElement('a');
      a.href = '/api/export.geojson';
      a.download = 'earthmark-labels.geojson';
      a.rel = 'noopener';
      document.body.append(a);
      a.click();
      a.remove();
    };
    if (state.dirty) flushSave().then(go, go);
    else go();
  });

  // Canvas
  els.host.addEventListener('contextmenu', (evt) => evt.preventDefault());
  els.host.addEventListener('pointerdown', onPointerDown);
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  window.addEventListener('pointercancel', onPointerUp);
  els.view.addEventListener('wheel', (evt) => {
    evt.preventDefault();
    const local = localPoint(evt);
    const factor = Math.exp(-evt.deltaY * (evt.deltaMode === 1 ? 0.05 : 0.0015));
    zoomAt(local, factor);
  }, { passive: false });

  document.addEventListener('keydown', onKeyDown);
  document.addEventListener('keyup', onKeyUp);

  window.addEventListener('resize', () => {
    resizeCanvas();
    positionPickerPopover();
    requestDraw();
  });
  if (window.ResizeObserver) {
    new ResizeObserver(() => { resizeCanvas(); requestDraw(); }).observe(els.host);
  }

  window.addEventListener('pagehide', flushBeacon);
  window.addEventListener('beforeunload', flushBeacon);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') flushBeacon();
  });
}

function syncNotesField() {
  els.notes.value = state.human.notes || '';
  updateNotesCount();
  if (state.human.notes) els.notesDetails.open = true;
}

function updateNotesCount() {
  const n = els.notes.value.trim().length;
  els.notesCount.textContent = n ? String(n) : '';
}

/* ---------------- boot ---------------- */

async function boot() {
  resizeCanvas();
  wire();
  setTool('select');
  if (new URLSearchParams(window.location.search).get('reset') === '1') {
    try {
      for (const key of Object.keys(localStorage)) {
        if (key.startsWith(DRAFT_PREFIX)) localStorage.removeItem(key);
      }
      history.replaceState(null, '', window.location.pathname);
    } catch (err) { /* localStorage unavailable */ }
  }

  let tasks;
  try {
    tasks = await apiGet('/api/tasks');
  } catch (err) {
    els.stageLoading.hidden = true;
    els.stageEmpty.hidden = false;
    els.stageEmpty.textContent = 'Could not load tasks from the server.';
    toast('Could not load the crop list');
    return;
  }
  if (!Array.isArray(tasks) || !tasks.length) {
    els.stageLoading.hidden = true;
    els.stageEmpty.hidden = false;
    els.stageEmpty.textContent = 'No crops available.';
    return;
  }
  state.tasks = tasks;
  for (const task of tasks) {
    task.human = normalizeHuman(task.human);
    if (!Array.isArray(task.ai)) task.ai = [];
    recomputeTask(task);
    state.byCrop.set(task.crop, task);
  }
  renderPickerChrome();
  els.saveState.dataset.state = 'saved';

  let start = null;
  try { start = localStorage.getItem(LAST_CROP_KEY); } catch (err) { start = null; }
  const chosen = tasks.find((t) => t.crop === start) || tasks[0];
  await loadCrop(chosen.crop);
}

boot();
