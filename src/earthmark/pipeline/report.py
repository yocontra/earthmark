"""Self-contained archaeological discovery explorer HTML and aggregation."""

from __future__ import annotations

import html
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from earthmark.jsonio import read_json, write_json

EXPLORER_SCHEMA = "earthmark.discovery_explorer.v1"
DEDUPE_RADIUS_M = 50.0
HIGH_CONFIDENCE_THRESHOLD = 0.80
EARTH_RADIUS_M = 6_371_008.8

_CSS = """
:root {
  --bg: #0b0f14;
  --panel: #141b24;
  --panel-2: #101720;
  --border: #263140;
  --text: #e6edf5;
  --muted: #8fa3b8;
  --novel: #e07a5f;
  --known: #34d399;
  --amber: #f59e0b;
  --soft: rgba(224, 122, 95, 0.12);
  --known-soft: rgba(52, 211, 153, 0.12);
  --amber-soft: rgba(245, 158, 11, 0.12);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background:
    radial-gradient(circle at 15% 0%, rgba(224, 122, 95, 0.08), transparent 34rem),
    radial-gradient(circle at 90% 8%, rgba(52, 211, 153, 0.06), transparent 30rem),
    var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  line-height: 1.5;
}
body.lightbox-open { overflow: hidden; }
a { color: #93c5fd; }
button, input, select, textarea { font: inherit; }
button { cursor: pointer; }
.shell { max-width: 1500px; margin: 0 auto; padding: 24px 22px 64px; }
.hero {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  padding: 18px 0 22px;
}
.eyebrow {
  margin: 0 0 6px;
  color: var(--novel);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}
h1 {
  margin: 0;
  font-size: clamp(1.8rem, 3.2vw, 2.9rem);
  line-height: 1.08;
  letter-spacing: -0.02em;
}
.hero p { margin: 8px 0 0; color: var(--muted); max-width: 760px; }
.legend-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 10px;
  border: 1px solid var(--border);
  border-radius: 999px;
  background: rgba(20, 27, 36, 0.82);
  color: var(--muted);
  font-size: 12px;
}
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.dot.novel { background: var(--novel); }
.dot.known { background: var(--known); }
.dot.amber { background: var(--amber); }
.kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
  gap: 12px;
  margin: 8px 0 20px;
}
.kpi {
  background: linear-gradient(155deg, var(--panel), var(--panel-2));
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px 16px;
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.22);
}
.kpi-value {
  font-size: clamp(1.35rem, 2.3vw, 1.95rem);
  font-weight: 750;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
}
.kpi-label { color: var(--muted); font-size: 12px; margin-top: 2px; }
.kpi.novel .kpi-value { color: var(--novel); }
.kpi.known .kpi-value { color: var(--known); }
.kpi.high .kpi-value { color: var(--amber); }
.kpi.redacted .kpi-value { color: #cbd5e1; }
.redaction-note {
  margin: -8px 0 18px;
  color: var(--muted);
  font-size: 12px;
}
.panel {
  background: linear-gradient(165deg, rgba(20, 27, 36, 0.97), rgba(16, 23, 32, 0.97));
  border: 1px solid var(--border);
  border-radius: 16px;
  margin: 0 0 18px;
  box-shadow: 0 16px 38px rgba(0, 0, 0, 0.24);
}
.panel-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 14px 16px;
  border-bottom: 1px solid var(--border);
}
.panel-head h2 { margin: 0; font-size: 1.05rem; letter-spacing: -0.01em; }
.panel-head span { color: var(--muted); font-size: 12px; }
.map-wrap { padding: 12px; }
.map-frame { position: relative; }
#map {
  width: 100%;
  height: 510px;
  border-radius: 12px;
  border: 1px solid var(--border);
  background: #0f1720;
  z-index: 1;
}
#map.map-offline {
  display: grid;
  place-items: center;
  color: var(--muted);
  font-size: 14px;
}
.map-loading {
  position: absolute;
  inset: 0;
  z-index: 500;
  display: grid;
  place-items: center;
  border-radius: 12px;
  background: #0f1720;
  color: var(--muted);
  font-size: 14px;
  pointer-events: none;
}
.map-loading[hidden] { display: none; }
.offline-notice {
  margin-top: 10px;
  padding: 10px 12px;
  border: 1px solid rgba(245, 158, 11, 0.45);
  border-radius: 10px;
  background: var(--amber-soft);
  color: #fbd38d;
  font-size: 13px;
}
.map-hint { margin: 10px 2px 2px; color: var(--muted); font-size: 12px; }
.map-popup { width: 220px; color: #1f2937; }
.map-popup img { width: 100%; border-radius: 6px; margin-bottom: 6px; display: block; }
.map-popup .popup-kind {
  font-size: 11px;
  color: #4b5563;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}
.map-popup .popup-scores { font-size: 12px; margin: 6px 0; }
.map-popup .popup-coords { font-size: 12px; color: #4b5563; }
.map-popup .popup-inspect {
  margin-top: 8px;
  width: 100%;
  border: 0;
  border-radius: 6px;
  padding: 6px 8px;
  background: #0f172a;
  color: #fff;
  font-size: 12px;
}
.controls { padding: 14px 16px 16px; }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.tab {
  border: 1px solid var(--border);
  background: rgba(11, 15, 20, 0.55);
  color: var(--muted);
  border-radius: 999px;
  padding: 7px 12px;
  font-size: 13px;
}
.tab.is-active {
  border-color: var(--novel);
  color: #fff;
  background: var(--soft);
}
.filter-grid {
  display: grid;
  grid-template-columns: minmax(240px, 2fr) repeat(4, minmax(120px, 1fr));
  gap: 12px;
  align-items: end;
}
.field { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.field label { color: var(--muted); font-size: 12px; }
.field input[type="search"], .field select, .field textarea {
  width: 100%;
  background: #0b1118;
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 8px 10px;
  outline: none;
}
.field input[type="search"]:focus, .field select:focus, .field textarea:focus {
  border-color: var(--novel);
  box-shadow: 0 0 0 2px rgba(224, 122, 95, 0.18);
}
.slider-field { gap: 4px; }
.slider-row { display: flex; align-items: center; gap: 6px; }
.slider-row input[type="range"] { width: 100%; accent-color: var(--novel); }
.slider-value { min-width: 34px; text-align: right; color: var(--text); font-size: 12px; }
.toolbar-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
}
.export-actions { display: flex; flex-wrap: wrap; gap: 8px; }
.btn {
  border: 1px solid var(--border);
  background: #0b1118;
  color: var(--text);
  border-radius: 9px;
  padding: 8px 11px;
  font-size: 12px;
  transition: border-color 0.15s ease, background 0.15s ease, transform 0.15s ease;
}
.btn:hover { border-color: var(--novel); background: var(--soft); }
.btn:active { transform: translateY(1px); }
.btn-primary { border-color: rgba(224, 122, 95, 0.7); background: var(--soft); }
.btn-amber { border-color: rgba(245, 158, 11, 0.55); background: var(--amber-soft); }
.result-count { color: var(--muted); font-size: 13px; }
.gallery {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(345px, 1fr));
  gap: 16px;
}
.card {
  display: flex;
  flex-direction: column;
  background: linear-gradient(165deg, var(--panel), var(--panel-2));
  border: 1px solid var(--border);
  border-radius: 14px;
  overflow: hidden;
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.2);
}
.card[hidden] { display: none !important; }
.card:hover { border-color: #3b4a5e; }
.card-badges {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 12px;
  background: linear-gradient(180deg, #0d141d, #0a1016);
  border-bottom: 1px solid var(--border);
}
.card-high .card-badges { border-bottom-color: rgba(245, 158, 11, 0.45); }
.card-badge-flags { display: inline-flex; align-items: center; gap: 6px; margin-left: auto; }
.card-media { position: relative; background: #080c11; aspect-ratio: 3 / 2; }
.plate-thumb {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
  cursor: zoom-in;
}
.plate-missing {
  height: 100%;
  display: grid;
  place-items: center;
  color: var(--muted);
  font-size: 13px;
  padding: 16px;
  text-align: center;
}
.badge {
  display: inline-flex;
  align-items: center;
  border-radius: 999px;
  padding: 4px 9px;
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  background: rgba(11, 15, 20, 0.82);
  border: 1px solid currentColor;
}
.badge-novel { color: var(--novel); }
.badge-known { color: var(--known); }
.star {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  color: #111827;
  background: var(--amber);
  font-size: 14px;
  box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.2);
}
.inspect-btn {
  position: absolute;
  right: 10px;
  bottom: 10px;
  border: 1px solid rgba(255, 255, 255, 0.28);
  border-radius: 8px;
  padding: 6px 9px;
  background: rgba(11, 15, 20, 0.82);
  color: #fff;
  font-size: 11px;
  backdrop-filter: blur(6px);
}
.inspect-btn:hover { border-color: var(--novel); }
.card-body { padding: 14px; display: flex; flex-direction: column; gap: 10px; }
.card-title { margin: 0; font-size: 1rem; overflow-wrap: anywhere; }
.card-sub { margin: 0; color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }
.known-name { margin: 0; color: var(--known); font-size: 13px; }
.score-list { display: grid; gap: 7px; }
.score-row { display: grid; grid-template-columns: 78px 1fr 44px; gap: 8px; align-items: center; }
.score-label { color: var(--muted); font-size: 11px; }
.score-value { font-size: 11px; font-variant-numeric: tabular-nums; text-align: right; }
.score-track {
  grid-column: 2;
  grid-row: 1;
  height: 7px;
  background: #0a1016;
  border-radius: 999px;
  overflow: hidden;
  border: 1px solid #1c2734;
}
.score-fill {
  height: 100%;
  background: linear-gradient(90deg, var(--novel), var(--amber));
  border-radius: inherit;
}
.score-row:nth-child(2) .score-fill { background: linear-gradient(90deg, #0ea5e9, var(--known)); }
.score-row:nth-child(3) .score-fill {
  background: linear-gradient(90deg, var(--novel), var(--amber));
}
.coords-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.coords-text { color: #cbd5e1; font-size: 12px; font-variant-numeric: tabular-nums; }
.mini-btn {
  border: 1px solid var(--border);
  background: #0b1118;
  color: var(--muted);
  border-radius: 7px;
  padding: 4px 7px;
  font-size: 11px;
}
.mini-btn:hover { color: #fff; border-color: var(--novel); }
.link-row { display: flex; flex-wrap: wrap; gap: 6px; }
.ext-link {
  text-decoration: none;
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 4px 7px;
  color: #bfdbfe;
  font-size: 11px;
}
.ext-link:hover { border-color: var(--novel); }
.evidence { margin: 0; padding-left: 18px; color: #cbd5e1; font-size: 12px; }
.evidence li { margin: 2px 0; }
.falsifying { margin: 0; color: var(--muted); font-size: 12px; }
.falsifying strong { color: #cbd5e1; }
.triage-block { border-top: 1px solid var(--border); padding-top: 10px; display: grid; gap: 8px; }
.triage-buttons { display: flex; flex-wrap: wrap; gap: 6px; }
.triage-btn {
  border: 1px solid var(--border);
  background: #0b1118;
  color: var(--muted);
  border-radius: 999px;
  padding: 5px 8px;
  font-size: 11px;
}
.triage-btn:hover { color: #fff; }
.triage-btn.is-active[data-triage-set="confirmed"] {
  color: var(--known);
  border-color: var(--known);
  background: var(--known-soft);
}
.triage-btn.is-active[data-triage-set="field_check"] {
  color: var(--amber);
  border-color: var(--amber);
  background: var(--amber-soft);
}
.triage-btn.is-active[data-triage-set="likely_natural"] {
  color: #cbd5e1;
  border-color: #64748b;
  background: rgba(100, 116, 139, 0.16);
}
.triage-btn.is-active[data-triage-set="unreviewed"] {
  color: var(--novel);
  border-color: var(--novel);
  background: var(--soft);
}
.triage-notes { min-height: 54px; resize: vertical; font-size: 12px; }
.empty-state {
  padding: 40px 18px;
  text-align: center;
  color: var(--muted);
  border: 1px dashed var(--border);
  border-radius: 14px;
  margin-top: 14px;
}
.lightbox[hidden] { display: none; }
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 9999;
  display: grid;
  place-items: center;
  padding: 18px;
}
.lightbox-backdrop {
  position: absolute;
  inset: 0;
  background: rgba(3, 6, 10, 0.88);
  backdrop-filter: blur(8px);
}
.lightbox-content {
  position: relative;
  z-index: 1;
  width: min(1400px, 100%);
  height: min(90vh, 900px);
  display: flex;
  flex-direction: column;
  background: #0d141c;
  border: 1px solid var(--border);
  border-radius: 16px;
  overflow: hidden;
  box-shadow: 0 30px 80px rgba(0, 0, 0, 0.6);
}
.lightbox-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 10px 12px;
  border-bottom: 1px solid var(--border);
  background: #101821;
}
.lightbox-top h2 { margin: 0; font-size: 1rem; overflow-wrap: anywhere; }
.lightbox-actions { display: flex; flex-wrap: wrap; gap: 6px; }
.lightbox-main {
  display: grid;
  grid-template-columns: minmax(0, 1.5fr) minmax(300px, 0.8fr);
  min-height: 0;
  flex: 1;
}
.lightbox-canvas {
  position: relative;
  overflow: hidden;
  background: #070b10;
  display: grid;
  place-items: center;
  touch-action: none;
  cursor: grab;
}
.lightbox-canvas:active { cursor: grabbing; }
#lightbox-image {
  max-width: 100%;
  max-height: 100%;
  transform-origin: center;
  user-select: none;
  pointer-events: none;
}
#lightbox-missing { color: var(--muted); padding: 24px; text-align: center; }
.lightbox-meta {
  overflow-y: auto;
  padding: 16px;
  border-left: 1px solid var(--border);
  background: #0f1720;
}
.lightbox-meta h3 { margin: 0 0 8px; font-size: 14px; color: var(--novel); }
.meta-list { display: grid; gap: 6px; margin: 0 0 14px; }
.meta-item { display: grid; grid-template-columns: 120px 1fr; gap: 8px; font-size: 12px; }
.meta-key { color: var(--muted); }
.meta-val { color: #dbe7f3; overflow-wrap: anywhere; }
.meta-section { margin: 14px 0 6px; font-size: 13px; color: #dbe7f3; }
.meta-evidence { margin: 0 0 10px; padding-left: 18px; color: #cbd5e1; font-size: 12px; }
.panel-legend { margin: 8px 0 0; padding-left: 18px; color: #cbd5e1; font-size: 12px; }
.panel-legend li { margin: 5px 0; }
.panel-legend strong { color: #f1f5f9; }
@media (max-width: 950px) {
  .filter-grid { grid-template-columns: 1fr 1fr; }
  .lightbox-main { grid-template-columns: 1fr; }
  .lightbox-meta { border-left: 0; border-top: 1px solid var(--border); max-height: 36vh; }
}
@media (max-width: 620px) {
  .shell { padding: 16px 12px 44px; }
  .filter-grid { grid-template-columns: 1fr; }
  .gallery { grid-template-columns: 1fr; }
  #map { height: 380px; }
  .lightbox { padding: 8px; }
  .lightbox-content { height: 94vh; }
}
"""

_JS = """
(() => {
  "use strict";
  const STORAGE_KEY = "earthmark.discovery.triage.v1";
  const TRIAGE_LABELS = {
    unreviewed: "Unreviewed",
    confirmed: "Confirmed Ruin",
    field_check: "Field Check",
    likely_natural: "Likely Natural"
  };
  const TRIAGE_VALUES = new Set(Object.keys(TRIAGE_LABELS));
  const dataNode = document.getElementById("discovery-data");
  if (!dataNode) { return; }
  let data = {};
  try { data = JSON.parse(dataNode.textContent || "{}"); } catch (err) { data = {}; }
  const rows = Array.isArray(data.rows) ? data.rows : [];
  const gallery = document.getElementById("gallery");
  const cards = rows.map((_, idx) =>
    document.querySelector('.card[data-index="' + idx + '"]')
  );
  const emptyState = document.getElementById("empty-state");
  const resultCount = document.getElementById("result-count");
  const searchInput = document.getElementById("search");
  const minCombined = document.getElementById("min-combined");
  const minProposer = document.getElementById("min-proposer");
  const minCritic = document.getElementById("min-critic");
  const minCombinedOut = document.getElementById("min-combined-value");
  const minProposerOut = document.getElementById("min-proposer-value");
  const minCriticOut = document.getElementById("min-critic-value");
  const classFilter = document.getElementById("class-filter");
  const corridorFilter = document.getElementById("corridor-filter");
  const sortSelect = document.getElementById("sort-select");
  const tabs = Array.from(document.querySelectorAll("[data-tab]"));
  let activeTab = "all";
  let triage = {};
  let lightboxList = rows.map((row) => row.index);
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored) {
      const parsed = JSON.parse(stored);
      if (parsed && typeof parsed === "object") { triage = parsed; }
    }
  } catch (err) { triage = {}; }

  function storageKey(row) { return row.candidateId || ("row-" + row.index); }
  function getTriage(row) {
    const saved = triage[storageKey(row)];
    if (!saved || typeof saved !== "object") {
      return { status: "unreviewed", notes: "" };
    }
    return {
      status: TRIAGE_VALUES.has(saved.status) ? saved.status : "unreviewed",
      notes: typeof saved.notes === "string" ? saved.notes : ""
    };
  }
  function saveTriage() {
    try { window.localStorage.setItem(STORAGE_KEY, JSON.stringify(triage)); }
    catch (err) { /* localStorage may be disabled on some file URLs */ }
  }
  function setTriage(row, status) {
    const current = getTriage(row);
    triage[storageKey(row)] = {
      status: TRIAGE_VALUES.has(status) ? status : "unreviewed",
      notes: current.notes
    };
    saveTriage();
    syncCardTriage(row.index);
    applyFilters();
  }
  function setNotes(row, notes) {
    triage[storageKey(row)] = { status: getTriage(row).status, notes: notes };
    saveTriage();
  }
  function syncCardTriage(idx) {
    const card = cards[idx];
    const row = rows[idx];
    if (!card || !row) { return; }
    const state = getTriage(row);
    card.dataset.triageStatus = state.status;
    card.querySelectorAll("[data-triage-set]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.triageSet === state.status);
    });
    const notes = card.querySelector(".triage-notes");
    if (notes && notes.value !== state.notes) { notes.value = state.notes; }
  }
  function fmt(value) {
    return typeof value === "number" && isFinite(value) ? value.toFixed(3) : "n/a";
  }
  function fmtCoord(value) {
    return typeof value === "number" && isFinite(value) ? value.toFixed(6) : "n/a";
  }
  function numeric(value) {
    return typeof value === "number" && isFinite(value) ? value : 0;
  }
  function fallbackCopy(text, done) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try { document.execCommand("copy"); done(); } catch (err) { /* ignore */ }
    document.body.removeChild(area);
  }
  function copyCoords(button) {
    const text = button.dataset.copyCoords || "";
    const original = button.textContent || "Copy";
    const done = () => {
      button.textContent = "Copied";
      window.setTimeout(() => { button.textContent = original; }, 1200);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }

  let map = null;
  const markers = new Map();
  function hideMapLoading() {
    const loading = document.getElementById("map-loading");
    if (loading) { loading.hidden = true; }
  }
  function markMapOffline() {
    hideMapLoading();
    const offline = document.getElementById("map-offline");
    const mapEl = document.getElementById("map");
    if (offline) { offline.hidden = false; }
    if (mapEl) { mapEl.classList.add("map-offline"); }
  }
  function buildPopup(row) {
    const root = document.createElement("div");
    root.className = "map-popup";
    if (row.plate) {
      const img = document.createElement("img");
      img.src = row.plate;
      img.alt = "Plate for " + row.candidateId;
      img.loading = "lazy";
      root.appendChild(img);
    }
    const title = document.createElement("strong");
    title.textContent = row.candidateId;
    root.appendChild(title);
    const kind = document.createElement("div");
    kind.className = "popup-kind";
    kind.textContent = row.kind === "known" ? "Known Confirmation" : "Novel Candidate";
    root.appendChild(kind);
    if (row.knownName) {
      const known = document.createElement("div");
      known.textContent = "Known site: " + row.knownName;
      root.appendChild(known);
    }
    const scores = document.createElement("div");
    scores.className = "popup-scores";
    scores.textContent = "Proposer " + fmt(row.proposerScore) +
      " · 3B Critic " + fmt(row.criticProb) +
      " · Combined " + fmt(row.combinedScore);
    root.appendChild(scores);
    const coords = document.createElement("div");
    coords.className = "popup-coords";
    coords.textContent = fmtCoord(row.lat) + ", " + fmtCoord(row.lon);
    root.appendChild(coords);
    const inspect = document.createElement("button");
    inspect.type = "button";
    inspect.className = "popup-inspect";
    inspect.textContent = "Inspect Plate";
    inspect.addEventListener("click", () => {
      if (map) { map.closePopup(); }
      openLightbox(row.index);
    });
    root.appendChild(inspect);
    return root;
  }
  function drawCorridor(corridor) {
    if (!map || !corridor) { return; }
    if (corridor.geometry && typeof corridor.geometry === "object") {
      try {
        L.geoJSON(corridor.geometry, {
          style: { color: "#f59e0b", weight: 1.5, fillOpacity: 0.04 }
        }).addTo(map);
        return;
      } catch (err) { /* fall back to bounds */ }
    }
    const b = corridor.bounds;
    if (Array.isArray(b) && b.length === 4 && b.every((v) => typeof v === "number")) {
      L.rectangle([[b[1], b[0]], [b[3], b[2]]], {
        color: "#f59e0b", weight: 1.5, fillOpacity: 0.04
      }).addTo(map).bindTooltip(corridor.name || "Corridor");
    }
  }
  function initMap() {
    if (typeof L === "undefined") {
      markMapOffline();
      return;
    }
    try {
      map = L.map("map", { center: [34.0, -111.5], zoom: 6 });
    } catch (err) {
      map = null;
      markMapOffline();
      return;
    }
    map.whenReady(() => {
      hideMapLoading();
    });
    const satellite = L.tileLayer(
      "https://{s}.tile.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 19, attribution: "Esri World Imagery" }
    );
    const topo = L.tileLayer(
      "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 18, attribution: "USGS Topo" }
    );
    const osm = L.tileLayer(
      "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" }
    );
    satellite.addTo(map);
    L.control.layers(
      { "Esri World Imagery": satellite, "USGS Topo": topo, "OpenStreetMap": osm },
      {},
      { collapsed: false }
    ).addTo(map);
    const bounds = [];
    rows.forEach((row) => {
      if (typeof row.lat !== "number" || typeof row.lon !== "number") { return; }
      const color = row.kind === "known" ? "#34d399" : "#e07a5f";
      const marker = L.circleMarker([row.lat, row.lon], {
        radius: row.highConfidence ? 7 : 5,
        color: color,
        fillColor: color,
        fillOpacity: 0.85,
        weight: row.highConfidence ? 3 : 1.5
      });
      marker.bindPopup(buildPopup(row));
      marker.addTo(map);
      markers.set(row.index, marker);
      bounds.push([row.lat, row.lon]);
    });
    (Array.isArray(data.corridors) ? data.corridors : []).forEach(drawCorridor);
    if (bounds.length) {
      map.fitBounds(bounds, { padding: [32, 32], maxZoom: 12 });
    }
  }
  function locateOnMap(idx) {
    const row = rows[idx];
    if (!row) { return; }
    if (!map || !markers.has(idx)) {
      const offline = document.getElementById("map-offline");
      if (offline) {
        offline.hidden = false;
        offline.scrollIntoView({ behavior: "smooth", block: "center" });
      }
      return;
    }
    map.flyTo([row.lat, row.lon], 16, { duration: 0.8 });
    const marker = markers.get(idx);
    if (marker) { marker.openPopup(); }
  }

  function rowHaystack(row) {
    const parts = [
      row.candidateId, row.knownName, row.corridor, row.className,
      row.winningHypothesis, row.falsifyingCheck
    ];
    if (Array.isArray(row.evidence)) { parts.push(...row.evidence); }
    return parts.filter((p) => typeof p === "string").join(" ").toLowerCase();
  }
  function readFilters() {
    const rawSearch = (searchInput && searchInput.value ? searchInput.value : "").trim();
    return {
      tab: activeTab,
      terms: rawSearch ? rawSearch.toLowerCase().split(/\\s+/).filter(Boolean) : [],
      minCombined: minCombined ? Number(minCombined.value) || 0 : 0,
      minProposer: minProposer ? Number(minProposer.value) || 0 : 0,
      minCritic: minCritic ? Number(minCritic.value) || 0 : 0,
      className: classFilter ? classFilter.value : "",
      corridor: corridorFilter ? corridorFilter.value : "",
      sortBy: sortSelect ? sortSelect.value : "combined"
    };
  }
  function rowMatches(row, filters) {
    const state = getTriage(row);
    if (filters.tab === "novel" && row.kind !== "novel") { return false; }
    if (filters.tab === "known" && row.kind !== "known") { return false; }
    if (filters.tab === "high" && !row.highConfidence) { return false; }
    if (filters.tab === "shortlisted") {
      if (state.status !== "confirmed" && state.status !== "field_check") { return false; }
    }
    if (filters.className && row.className !== filters.className) { return false; }
    if (filters.corridor && row.corridor !== filters.corridor) { return false; }
    if (numeric(row.combinedScore) < filters.minCombined) { return false; }
    if (numeric(row.proposerScore) < filters.minProposer) { return false; }
    if (numeric(row.criticProb) < filters.minCritic) { return false; }
    if (filters.terms.length) {
      const haystack = rowHaystack(row);
      if (!filters.terms.every((term) => haystack.includes(term))) { return false; }
    }
    return true;
  }
  function sortValue(row, sortBy) {
    if (sortBy === "proposer") { return numeric(row.proposerScore); }
    if (sortBy === "critic") { return numeric(row.criticProb); }
    if (sortBy === "radius") { return numeric(row.radiusM); }
    if (sortBy === "latitude") { return numeric(row.lat); }
    return numeric(row.combinedScore);
  }
  function compareRows(a, b, sortBy) {
    const diff = sortValue(b, sortBy) - sortValue(a, sortBy);
    if (diff !== 0) { return diff; }
    return String(a.candidateId).localeCompare(String(b.candidateId));
  }
  function applyFilters() {
    const filters = readFilters();
    const visible = new Set();
    rows.forEach((row) => {
      if (rowMatches(row, filters)) { visible.add(row.index); }
    });
    const ordered = rows.slice().sort((a, b) => compareRows(a, b, filters.sortBy));
    const visibleOrdered = [];
    ordered.forEach((row) => {
      const card = cards[row.index];
      const show = visible.has(row.index);
      if (show) { visibleOrdered.push(row.index); }
      if (card && gallery) {
        card.hidden = !show;
        gallery.appendChild(card);
      }
    });
    lightboxList = visibleOrdered;
    if (emptyState) { emptyState.hidden = visibleOrdered.length > 0; }
    if (resultCount) {
      resultCount.textContent = "Showing " + visibleOrdered.length + " of " +
        rows.length + " discoveries";
    }
  }
  function updateSliderOutputs() {
    if (minCombined && minCombinedOut) {
      minCombinedOut.textContent = Number(minCombined.value).toFixed(2);
    }
    if (minProposer && minProposerOut) {
      minProposerOut.textContent = Number(minProposer.value).toFixed(2);
    }
    if (minCritic && minCriticOut) {
      minCriticOut.textContent = Number(minCritic.value).toFixed(2);
    }
  }
  function downloadJson(filename, payload) {
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json"
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function exportTriage() {
    const entries = rows.map((row) => {
      const state = getTriage(row);
      return {
        candidateId: row.candidateId,
        kind: row.kind,
        status: state.status,
        notes: state.notes
      };
    });
    downloadJson("earthmark_triage.json", {
      schema: "earthmark.discovery_triage.v1",
      exported_at: new Date().toISOString(),
      triage: entries
    });
  }
  function exportFilteredGeoJson() {
    const filters = readFilters();
    const features = rows.filter((row) => rowMatches(row, filters)).map((row) => {
      const state = getTriage(row);
      return {
        type: "Feature",
        id: row.candidateId,
        geometry: { type: "Point", coordinates: [row.lon, row.lat] },
        properties: {
          candidateId: row.candidateId,
          kind: row.kind,
          className: row.className,
          proposerScore: row.proposerScore,
          criticProb: row.criticProb,
          combinedScore: row.combinedScore,
          winningHypothesis: row.winningHypothesis,
          evidence: row.evidence,
          falsifyingCheck: row.falsifyingCheck,
          plate: row.plate,
          radiusM: row.radiusM,
          matchedKnownName: row.knownName,
          corridor: row.corridor,
          triageStatus: state.status,
          triageNotes: state.notes
        }
      };
    });
    downloadJson("earthmark_filtered_discoveries.geojson", {
      type: "FeatureCollection",
      name: "earthmark_filtered_discoveries",
      features: features
    });
  }

  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-image");
  const lightboxMissing = document.getElementById("lightbox-missing");
  const lightboxTitle = document.getElementById("lightbox-title");
  const lightboxMeta = document.getElementById("lightbox-meta-body");
  let lightboxIndex = -1;
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let dragging = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let startPanX = 0;
  let startPanY = 0;
  function applyTransform() {
    if (lightboxImg) {
      lightboxImg.style.transform =
        "translate(" + panX + "px, " + panY + "px) scale(" + zoom + ")";
    }
  }
  function resetTransform() {
    zoom = 1;
    panX = 0;
    panY = 0;
    applyTransform();
  }
  function changeZoom(delta) {
    zoom = Math.max(1, Math.min(8, zoom + delta));
    if (zoom === 1) { panX = 0; panY = 0; }
    applyTransform();
  }
  function appendMeta(container, key, value) {
    const item = document.createElement("div");
    item.className = "meta-item";
    const keyEl = document.createElement("span");
    keyEl.className = "meta-key";
    keyEl.textContent = key;
    const valEl = document.createElement("span");
    valEl.className = "meta-val";
    valEl.textContent = value;
    item.appendChild(keyEl);
    item.appendChild(valEl);
    container.appendChild(item);
  }
  function renderLightbox() {
    const row = rows[lightboxIndex];
    if (!row) { return; }
    if (lightboxTitle) {
      lightboxTitle.textContent = row.candidateId + " — " +
        (row.kind === "known" ? "Known Confirmation" : "Novel Candidate");
    }
    if (row.plate) {
      if (lightboxImg) {
        lightboxImg.src = row.plate;
        lightboxImg.alt = "Six-panel plate for " + row.candidateId;
        lightboxImg.hidden = false;
      }
      if (lightboxMissing) { lightboxMissing.hidden = true; }
    } else {
      if (lightboxImg) {
        lightboxImg.removeAttribute("src");
        lightboxImg.hidden = true;
      }
      if (lightboxMissing) { lightboxMissing.hidden = false; }
    }
    if (!lightboxMeta) { return; }
    lightboxMeta.textContent = "";
    const state = getTriage(row);
    const list = document.createElement("div");
    list.className = "meta-list";
    const fields = [
      ["Type", row.kind === "known" ? "Known Confirmation" : "Novel Candidate"],
      ["Known Site", row.knownName || ""],
      ["Class", row.className || ""],
      ["Corridor", row.corridor || ""],
      ["Coordinates", fmtCoord(row.lat) + ", " + fmtCoord(row.lon)],
      ["Proposer Score", fmt(row.proposerScore)],
      ["3B Critic Probability", fmt(row.criticProb)],
      ["Combined Score", fmt(row.combinedScore)],
      ["Radius", typeof row.radiusM === "number" ? fmt(row.radiusM) + " m" : ""],
      ["Winning Hypothesis", row.winningHypothesis || ""],
      ["High Confidence", row.highConfidence ? "Yes (critic ≥ 0.80)" : "No"],
      ["Plate", row.plate || "Not available"],
      ["Triage", TRIAGE_LABELS[state.status] || "Unreviewed"],
      ["Notes", state.notes || ""]
    ];
    fields.forEach(([key, value]) => {
      if (value) { appendMeta(list, key, String(value)); }
    });
    lightboxMeta.appendChild(list);
    const evidenceHeading = document.createElement("h3");
    evidenceHeading.textContent = "Critic Evidence";
    lightboxMeta.appendChild(evidenceHeading);
    const evidenceList = document.createElement("ul");
    evidenceList.className = "meta-evidence";
    const evidence = Array.isArray(row.evidence) ? row.evidence : [];
    if (evidence.length) {
      evidence.forEach((item) => {
        const li = document.createElement("li");
        li.textContent = String(item);
        evidenceList.appendChild(li);
      });
    } else {
      const li = document.createElement("li");
      li.textContent = "No critic evidence observations recorded.";
      evidenceList.appendChild(li);
    }
    lightboxMeta.appendChild(evidenceList);
    const falsifyingHeading = document.createElement("h3");
    falsifyingHeading.textContent = "Falsifying Check";
    lightboxMeta.appendChild(falsifyingHeading);
    const falsifying = document.createElement("p");
    falsifying.className = "falsifying";
    falsifying.textContent = row.falsifyingCheck ||
      "No falsifying check recorded for this candidate.";
    lightboxMeta.appendChild(falsifying);
  }
  function openLightbox(index) {
    if (!rows[index]) { return; }
    lightboxIndex = index;
    resetTransform();
    if (lightbox) {
      lightbox.hidden = false;
      document.body.classList.add("lightbox-open");
    }
    renderLightbox();
  }
  function closeLightbox() {
    if (lightbox) { lightbox.hidden = true; }
    document.body.classList.remove("lightbox-open");
    lightboxIndex = -1;
  }
  function stepLightbox(delta) {
    if (lightboxIndex < 0) { return; }
    const list = lightboxList.length
      ? lightboxList
      : rows.map((row) => row.index);
    if (!list.length) { return; }
    const pos = list.indexOf(lightboxIndex);
    const next = pos >= 0 ? (pos + delta + list.length) % list.length : 0;
    openLightbox(list[next]);
  }
  const canvas = document.getElementById("lightbox-canvas");
  if (canvas) {
    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      changeZoom(event.deltaY < 0 ? 0.25 : -0.25);
    }, { passive: false });
    canvas.addEventListener("pointerdown", (event) => {
      if (zoom <= 1) { return; }
      dragging = true;
      dragStartX = event.clientX;
      dragStartY = event.clientY;
      startPanX = panX;
      startPanY = panY;
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!dragging) { return; }
      panX = startPanX + (event.clientX - dragStartX);
      panY = startPanY + (event.clientY - dragStartY);
      applyTransform();
    });
    const stopDrag = (event) => {
      dragging = false;
      if (event && canvas.hasPointerCapture && canvas.hasPointerCapture(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
      }
    };
    canvas.addEventListener("pointerup", stopDrag);
    canvas.addEventListener("pointercancel", stopDrag);
  }
  const bindClick = (id, handler) => {
    const el = document.getElementById(id);
    if (el) { el.addEventListener("click", handler); }
  };
  bindClick("lightbox-close", closeLightbox);
  bindClick("lightbox-prev", () => stepLightbox(-1));
  bindClick("lightbox-next", () => stepLightbox(1));
  bindClick("lightbox-zoom-in", () => changeZoom(0.5));
  bindClick("lightbox-zoom-out", () => changeZoom(-0.5));
  bindClick("lightbox-reset", resetTransform);
  document.querySelectorAll("[data-close-lightbox]").forEach((el) => {
    el.addEventListener("click", closeLightbox);
  });
  document.addEventListener("keydown", (event) => {
    if (!lightbox || lightbox.hidden) { return; }
    if (event.key === "Escape") {
      event.preventDefault();
      closeLightbox();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      stepLightbox(-1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      stepLightbox(1);
    }
  });

  cards.forEach((card, idx) => {
    if (!card) { return; }
    const row = rows[idx];
    card.querySelectorAll(".triage-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (row) { setTriage(row, btn.dataset.triageSet || "unreviewed"); }
      });
    });
    const notes = card.querySelector(".triage-notes");
    if (notes && row) {
      notes.addEventListener("input", () => setNotes(row, notes.value));
    }
    const copy = card.querySelector("[data-copy-coords]");
    if (copy) { copy.addEventListener("click", () => copyCoords(copy)); }
    const locate = card.querySelector("[data-locate]");
    if (locate && row) {
      locate.addEventListener("click", () => locateOnMap(row.index));
    }
    card.querySelectorAll("[data-inspect]").forEach((el) => {
      el.addEventListener("click", () => {
        if (row) { openLightbox(row.index); }
      });
    });
    const thumb = card.querySelector(".plate-thumb");
    if (thumb && row) {
      thumb.addEventListener("click", () => openLightbox(row.index));
    }
  });
  rows.forEach((row) => syncCardTriage(row.index));
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      activeTab = tab.dataset.tab || "all";
      tabs.forEach((other) => {
        const isActive = other === tab;
        other.classList.toggle("is-active", isActive);
        other.setAttribute("aria-selected", isActive ? "true" : "false");
      });
      applyFilters();
    });
  });
  [minCombined, minProposer, minCritic].forEach((slider) => {
    if (slider) {
      slider.addEventListener("input", () => {
        updateSliderOutputs();
        applyFilters();
      });
    }
  });
  [searchInput, classFilter, corridorFilter, sortSelect].forEach((control) => {
    if (control) { control.addEventListener("input", applyFilters); }
    if (control) { control.addEventListener("change", applyFilters); }
  });
  bindClick("export-triage", exportTriage);
  bindClick("export-filtered", exportFilteredGeoJson);
  updateSliderOutputs();
  initMap();
  applyFilters();
})();
"""


def _as_mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return cast("Mapping[str, object]", value)
    return {}


def _as_sequence(value: object) -> list[object]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return list(cast("Sequence[object]", value))
    return []


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _as_int(value: object, default: int | None = None) -> int | None:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return default


def _as_str(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _first_str(row: Mapping[str, object], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _json_safe(value: object) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        return {str(key): _json_safe(item) for key, item in mapping.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        sequence = cast("Sequence[object]", value)
        return [_json_safe(item) for item in sequence]
    return str(value)


def _json_for_script(value: object) -> str:
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    protected = serialized.replace("</", "\x00")
    protected = protected.replace("<", "\\u003c")
    return protected.replace("\x00", "<\\/")


def _format_score(value: object) -> str:
    number = _as_float(value)
    if number is None:
        return "n/a"
    return f"{number:.3f}"


def _number_attr(value: object) -> str:
    number = _as_float(value)
    if number is None:
        return ""
    return f"{number:.6f}"


def _is_high_confidence(row: Mapping[str, object]) -> bool:
    critic = _as_float(row.get("critic_arch_prob"))
    return critic is not None and critic >= HIGH_CONFIDENCE_THRESHOLD


def _sanitize_row(
    raw: Mapping[str, object],
    *,
    kind: str,
    index: int,
) -> dict[str, object] | None:
    sensitivity = _first_str(raw, ("matched_sensitivity",)).lower()
    if sensitivity and sensitivity != "public":
        return None
    known_name = _first_str(raw, ("matched_known_name",))
    if known_name.lower() == "restricted_site":
        return None
    lat = _as_float(raw.get("lat"))
    lon = _as_float(raw.get("lon"))
    if lat is None or lon is None:
        return None
    candidate_id = _first_str(raw, ("candidate_id",)) or f"{kind}-{index + 1}"
    raw_evidence = raw.get("evidence")
    evidence: list[str] = []
    if isinstance(raw_evidence, str):
        if raw_evidence:
            evidence.append(raw_evidence)
    else:
        evidence = [_as_str(item) for item in _as_sequence(raw_evidence)]
    plate_raw = raw.get("plate")
    plate = plate_raw.strip() if isinstance(plate_raw, str) and plate_raw.strip() else None
    corridor = _first_str(raw, ("corridor", "corridor_name", "corridor_id")) or None
    return {
        "candidate_id": candidate_id,
        "kind": kind,
        "lat": lat,
        "lon": lon,
        "class_name": _first_str(raw, ("class_name",)),
        "proposer_score": _as_float(raw.get("proposer_score")),
        "critic_arch_prob": _as_float(raw.get("critic_arch_prob")),
        "combined_score": _as_float(raw.get("combined_score")),
        "winning_hypothesis": _first_str(raw, ("winning_hypothesis",)) or None,
        "evidence": evidence,
        "falsifying_check": _first_str(raw, ("falsifying_check",)) or None,
        "plate": plate,
        "radius_m": _as_float(raw.get("radius_m")),
        "matched_known_name": (known_name or None) if kind == "known" else None,
        "corridor": corridor,
    }


def _sanitize_rows(
    raw_rows: Sequence[Mapping[str, object]],
    *,
    kind: str,
) -> list[dict[str, object]]:
    cleaned: list[dict[str, object]] = []
    for raw in raw_rows:
        row = _sanitize_row(raw, kind=kind, index=len(cleaned))
        if row is not None:
            cleaned.append(row)
    return cleaned


def _sanitize_corridor(raw: Mapping[str, object], index: int) -> dict[str, object]:
    mapping = raw
    name = _first_str(mapping, ("name", "label", "corridor_name", "corridor", "id"))
    corridor_id = _first_str(mapping, ("id", "corridor_id")) or f"corridor-{index + 1}"
    description = _first_str(mapping, ("description", "subtitle"))
    result: dict[str, object] = {
        "id": corridor_id,
        "name": name or corridor_id,
        "description": description,
    }
    bounds_raw = mapping.get("bounds")
    if bounds_raw is None:
        bounds_raw = mapping.get("bbox")
    if bounds_raw is None:
        bounds_raw = mapping.get("bbox_wgs84")
    bounds_values = [
        value
        for value in (_as_float(item) for item in _as_sequence(bounds_raw))
        if value is not None
    ]
    if len(bounds_values) == 4:
        result["bounds"] = bounds_values
    geometry = mapping.get("geometry")
    if isinstance(geometry, Mapping):
        result["geometry"] = _json_safe(geometry)
    return result


def _sanitize_corridors(
    corridors: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    return [_sanitize_corridor(raw, index) for index, raw in enumerate(corridors)]


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    sin_phi = math.sin(delta_phi / 2.0)
    sin_lambda = math.sin(delta_lambda / 2.0)
    a = sin_phi * sin_phi + math.cos(phi1) * math.cos(phi2) * sin_lambda * sin_lambda
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _score_bar(label: str, value: object) -> str:
    number = _as_float(value)
    pct = 0.0 if number is None else max(0.0, min(1.0, number)) * 100.0
    return (
        '<div class="score-row">'
        f'<span class="score-label">{html.escape(label)}</span>'
        f'<div class="score-track"><div class="score-fill" style="width:{pct:.1f}%"></div></div>'
        f'<span class="score-value">{html.escape(_format_score(value))}</span>'
        "</div>"
    )


def _external_links(lat: float, lon: float) -> str:
    lat_text = f"{lat:.6f}"
    lon_text = f"{lon:.6f}"
    links = [
        (
            "Google Earth",
            f"https://earth.google.com/web/@{lat_text},{lon_text},100a,1000d,35y,0h,0t,0r",
        ),
        (
            "Google Maps Satellite",
            f"https://www.google.com/maps/@{lat_text},{lon_text},18z/data=!3m1!1e3",
        ),
        (
            "CalTopo",
            f"https://caltopo.com/map.html#ll={lat_text},{lon_text}&z=17&b=mbt",
        ),
        (
            "OpenStreetMap",
            (
                f"https://www.openstreetmap.org/?mlat={lat_text}&mlon={lon_text}"
                f"#map=17/{lat_text}/{lon_text}"
            ),
        ),
    ]
    return "".join(
        f'<a class="ext-link" href="{html.escape(url, quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">{html.escape(label)}</a>'
        for label, url in links
    )


def _render_card(row: Mapping[str, object], index: int) -> str:
    kind = _as_str(row.get("kind"))
    is_known = kind == "known"
    high = _is_high_confidence(row)
    candidate_id = _as_str(row.get("candidate_id"))
    escaped_id = html.escape(candidate_id, quote=True)
    lat = _as_float(row.get("lat")) or 0.0
    lon = _as_float(row.get("lon")) or 0.0
    coord_text = f"{lat:.6f}, {lon:.6f}"
    badge_label = "Known Confirmation" if is_known else "Novel Candidate"
    badge_class = "badge-known" if is_known else "badge-novel"
    card_class = "card card-known" if is_known else "card card-novel"
    if high:
        card_class += " card-high"
    star = (
        '<span class="star" title="High confidence (critic ≥ 0.80)" '
        'aria-label="High confidence">★</span>'
        if high
        else ""
    )
    flags_html = f'<span class="card-badge-flags">{star}</span>' if high else ""
    plate_raw = row.get("plate")
    plate = plate_raw if isinstance(plate_raw, str) and plate_raw else None
    if plate is not None:
        escaped_plate = html.escape(plate, quote=True)
        media = (
            f'<img class="plate-thumb" src="{escaped_plate}" '
            f'alt="Six-panel evidence plate for {escaped_id}" '
            'loading="lazy" decoding="async">'
        )
    else:
        media = '<div class="plate-missing">No plate available for this candidate.</div>'
    known_name = _as_str(row.get("matched_known_name"))
    known_html = (
        f'<p class="known-name">Known site: <strong>{html.escape(known_name)}</strong></p>'
        if is_known and known_name
        else ""
    )
    class_name = _as_str(row.get("class_name")) or "unclassified"
    corridor = _as_str(row.get("corridor"))
    sub_parts = [class_name]
    if corridor:
        sub_parts.append(f"Corridor: {corridor}")
    score_bars = "".join(
        (
            _score_bar("Proposer", row.get("proposer_score")),
            _score_bar("3B Critic", row.get("critic_arch_prob")),
            _score_bar("Combined", row.get("combined_score")),
        )
    )
    evidence = [
        _as_str(item) for item in _as_sequence(row.get("evidence")) if _as_str(item).strip()
    ]
    evidence_html = (
        '<ul class="evidence">'
        + "".join(f"<li>{html.escape(item)}</li>" for item in evidence)
        + "</ul>"
        if evidence
        else '<p class="falsifying">No critic evidence observations recorded.</p>'
    )
    falsifying = _as_str(row.get("falsifying_check"))
    falsifying_html = (
        f'<p class="falsifying"><strong>Falsifying check:</strong> {html.escape(falsifying)}</p>'
        if falsifying
        else ""
    )
    triage_buttons = "".join(
        (
            '<button type="button" class="triage-btn'
            + (" is-active" if value == "unreviewed" else "")
            + f'" data-triage-set="{value}">{label}</button>'
        )
        for value, label in (
            ("unreviewed", "Unreviewed"),
            ("confirmed", "Confirmed Ruin"),
            ("field_check", "Field Check"),
            ("likely_natural", "Likely Natural"),
        )
    )
    return f"""
<article class="{html.escape(card_class, quote=True)}" data-index="{index}"
  data-kind="{html.escape(kind, quote=True)}" data-candidate-id="{escaped_id}">
  <div class="card-badges">
    <span class="badge {badge_class}">{html.escape(badge_label)}</span>
    {flags_html}
  </div>
  <div class="card-media">
    {media}
    <button type="button" class="inspect-btn" data-inspect="{index}">Inspect Plate</button>
  </div>
  <div class="card-body">
    <h3 class="card-title">{escaped_id}</h3>
    <p class="card-sub">{html.escape(" · ".join(sub_parts))}</p>
    {known_html}
    <div class="score-list">{score_bars}</div>
    <div class="coords-row">
      <span class="coords-text">{html.escape(coord_text)}</span>
      <button type="button" class="mini-btn"
        data-copy-coords="{html.escape(coord_text, quote=True)}"
        aria-label="Copy coordinates for {escaped_id}">Copy</button>
      <button type="button" class="mini-btn" data-locate="{index}">Locate on Map</button>
    </div>
    <div class="link-row">{_external_links(lat, lon)}</div>
    {evidence_html}
    {falsifying_html}
    <div class="triage-block">
      <div class="triage-buttons" role="group" aria-label="Triage status for {escaped_id}">
        {triage_buttons}
      </div>
      <textarea class="triage-notes" rows="2" placeholder="Triage notes..."
        aria-label="Triage notes for {escaped_id}"></textarea>
    </div>
  </div>
</article>"""


def _summary_cell_count(summary: Mapping[str, object]) -> int:
    for key in ("n_cells_in_state", "n_cells_planned"):
        value = _as_int(summary.get(key))
        if value is not None:
            return max(0, value)
    status_counts = _as_mapping(summary.get("status_counts"))
    total = 0
    for value in status_counts.values():
        parsed = _as_int(value)
        if parsed is not None:
            total += max(0, parsed)
    return total


def _area_covered_km2(summary: Mapping[str, object], cells: int) -> float | None:
    direct = _as_float(summary.get("area_covered_km2"))
    if direct is not None:
        return max(0.0, direct)
    config = _as_mapping(summary.get("config"))
    stride = _as_float(summary.get("stride_px"))
    if stride is None:
        stride = _as_float(config.get("stride_px"))
    resolution = _as_float(summary.get("resolution_m"))
    if resolution is None:
        resolution = _as_float(config.get("resolution_m"))
    if stride is None or resolution is None:
        return None
    return max(0.0, cells * (stride * resolution) ** 2 / 1_000_000.0)


def _format_area(area: float | None) -> str:
    if area is None:
        return "—"
    return f"{area:,.2f}"


def _html_row_payload(row: Mapping[str, object], index: int) -> dict[str, object]:
    lat = _as_float(row.get("lat"))
    lon = _as_float(row.get("lon"))
    return {
        "index": index,
        "candidateId": _as_str(row.get("candidate_id")),
        "kind": _as_str(row.get("kind")) or "novel",
        "lat": lat,
        "lon": lon,
        "className": _as_str(row.get("class_name")),
        "proposerScore": _as_float(row.get("proposer_score")),
        "criticProb": _as_float(row.get("critic_arch_prob")),
        "combinedScore": _as_float(row.get("combined_score")),
        "winningHypothesis": _as_str(row.get("winning_hypothesis")) or None,
        "evidence": [_as_str(item) for item in _as_sequence(row.get("evidence"))],
        "falsifyingCheck": _as_str(row.get("falsifying_check")) or None,
        "plate": _as_str(row.get("plate")) or None,
        "radiusM": _as_float(row.get("radius_m")),
        "knownName": _as_str(row.get("matched_known_name")) or None,
        "corridor": _as_str(row.get("corridor")) or None,
        "highConfidence": _is_high_confidence(row),
    }


def _html_corridor_payload(corridor: Mapping[str, object]) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": _as_str(corridor.get("id")),
        "name": _as_str(corridor.get("name")),
        "description": _as_str(corridor.get("description")),
    }
    bounds_values = [
        value
        for value in (_as_float(item) for item in _as_sequence(corridor.get("bounds")))
        if value is not None
    ]
    if len(bounds_values) == 4:
        payload["bounds"] = bounds_values
    geometry = corridor.get("geometry")
    if isinstance(geometry, Mapping):
        payload["geometry"] = _json_safe(geometry)
    return payload


def _corridor_options(
    rows: Sequence[Mapping[str, object]],
    corridors: Sequence[Mapping[str, object]],
) -> list[str]:
    names: set[str] = set()
    for row in rows:
        name = _as_str(row.get("corridor")).strip()
        if name:
            names.add(name)
    for corridor in corridors:
        name = _as_str(corridor.get("name")).strip()
        if name:
            names.add(name)
    return sorted(names)


def _class_options(rows: Sequence[Mapping[str, object]]) -> list[str]:
    names = {_as_str(row.get("class_name")).strip() for row in rows}
    names.discard("")
    return sorted(names)


def _select_options(values: Sequence[str], *, all_label: str) -> str:
    options = [f'<option value="">{html.escape(all_label)}</option>']
    options.extend(
        f'<option value="{html.escape(value, quote=True)}">{html.escape(value)}</option>'
        for value in values
    )
    return "".join(options)


def _render_kpi_card(value: str, label: str, accent: str = "") -> str:
    classes = "kpi" if not accent else f"kpi {accent}"
    return (
        f'<div class="{classes}">'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        "</div>"
    )


def _render_filter_panel(
    rows: Sequence[Mapping[str, object]],
    corridors: Sequence[Mapping[str, object]],
) -> str:
    class_options = _select_options(_class_options(rows), all_label="All classes")
    corridor_options = _select_options(
        _corridor_options(rows, corridors),
        all_label="All corridors",
    )
    return f"""
<section class="panel">
  <div class="panel-head">
    <h2>Filter, Search, Sort &amp; Triage</h2>
    <span>Instant filtering across every candidate</span>
  </div>
  <div class="controls">
    <div class="tabs" role="tablist" aria-label="Candidate filters">
      <button type="button" class="tab is-active" role="tab" aria-selected="true"
        data-tab="all">All</button>
      <button type="button" class="tab" role="tab" aria-selected="false"
        data-tab="novel">Novel Candidates</button>
      <button type="button" class="tab" role="tab" aria-selected="false"
        data-tab="known">Known Confirmations</button>
      <button type="button" class="tab" role="tab" aria-selected="false"
        data-tab="high">High Confidence (≥0.80)</button>
      <button type="button" class="tab" role="tab" aria-selected="false"
        data-tab="shortlisted">Shortlisted</button>
    </div>
    <div class="filter-grid">
      <div class="field">
        <label for="search">Search</label>
        <input id="search" type="search"
          placeholder="ID, known site name, corridor, critic evidence">
      </div>
      <div class="field slider-field">
        <label for="min-combined">Min Combined Score</label>
        <div class="slider-row">
          <input id="min-combined" type="range" min="0" max="1" step="0.01" value="0">
          <span class="slider-value" id="min-combined-value">0.00</span>
        </div>
      </div>
      <div class="field slider-field">
        <label for="min-proposer">Min Proposer Score</label>
        <div class="slider-row">
          <input id="min-proposer" type="range" min="0" max="1" step="0.01" value="0">
          <span class="slider-value" id="min-proposer-value">0.00</span>
        </div>
      </div>
      <div class="field slider-field">
        <label for="min-critic">Min Critic Prob</label>
        <div class="slider-row">
          <input id="min-critic" type="range" min="0" max="1" step="0.01" value="0">
          <span class="slider-value" id="min-critic-value">0.00</span>
        </div>
      </div>
      <div class="field">
        <label for="class-filter">Class</label>
        <select id="class-filter">{class_options}</select>
      </div>
      <div class="field">
        <label for="corridor-filter">Corridor</label>
        <select id="corridor-filter">{corridor_options}</select>
      </div>
      <div class="field">
        <label for="sort-select">Sort</label>
        <select id="sort-select">
          <option value="combined">Combined Score</option>
          <option value="proposer">Proposer Score</option>
          <option value="critic">Critic Prob</option>
          <option value="radius">Radius</option>
          <option value="latitude">Latitude</option>
        </select>
      </div>
    </div>
    <div class="toolbar-row">
      <span class="result-count" id="result-count"></span>
      <div class="export-actions">
        <button type="button" class="btn" id="export-triage">Export Triage JSON</button>
        <button type="button" class="btn btn-amber" id="export-filtered">
          Export Filtered GeoJSON</button>
      </div>
    </div>
  </div>
</section>"""


def _render_lightbox() -> str:
    return """
<div class="lightbox" id="lightbox" hidden role="dialog" aria-modal="true"
  aria-label="Plate inspection">
  <div class="lightbox-backdrop" data-close-lightbox></div>
  <div class="lightbox-content">
    <div class="lightbox-top">
      <h2 id="lightbox-title">Plate inspection</h2>
      <div class="lightbox-actions">
        <button type="button" class="btn" id="lightbox-prev"
          aria-label="Previous candidate">←</button>
        <button type="button" class="btn" id="lightbox-next"
          aria-label="Next candidate">→</button>
        <button type="button" class="btn" id="lightbox-zoom-in">Zoom In</button>
        <button type="button" class="btn" id="lightbox-zoom-out">Zoom Out</button>
        <button type="button" class="btn" id="lightbox-reset">Reset</button>
        <button type="button" class="btn btn-primary" id="lightbox-close">Close (Esc)</button>
      </div>
    </div>
    <div class="lightbox-main">
      <div class="lightbox-canvas" id="lightbox-canvas">
        <img id="lightbox-image" alt="Selected six-panel evidence plate" hidden>
        <div id="lightbox-missing" hidden>No plate available for this candidate.</div>
      </div>
      <aside class="lightbox-meta">
        <h3>Candidate Metadata</h3>
        <div id="lightbox-meta-body"></div>
        <h3>Plate Panel Legend</h3>
        <ol class="panel-legend">
          <li><strong>Fixed-Metric LRM 6 m</strong> — Local Relief Model tuned to 6 m
            terrain structure.</li>
          <li><strong>Chiba Red Relief</strong> — Red relief image map emphasizing ridges
            and depressions.</li>
          <li><strong>Multi-Azimuth Hillshade</strong> — Combined hillshade lit from
            several sun directions.</li>
          <li><strong>NAIP RGB</strong> — Aerial imagery for surface context.</li>
          <li><strong>Ground-Return Support Density</strong> — LiDAR ground-return
            support per square meter.</li>
          <li><strong>Detrended Radial Cross-Section</strong> — Detrended radial profile
            through the candidate center.</li>
        </ol>
      </aside>
    </div>
  </div>
</div>"""


def render_discovery_explorer_html(
    *,
    title: str,
    summary: Mapping[str, object],
    novel_rows: Sequence[Mapping[str, object]],
    known_rows: Sequence[Mapping[str, object]],
    redacted_restricted_matches: int,
    corridors: Sequence[Mapping[str, object]] = (),
) -> str:
    """Render a self-contained interactive Archaeological Discovery Explorer page."""
    novel_clean = _sanitize_rows(novel_rows, kind="novel")
    known_clean = _sanitize_rows(known_rows, kind="known")
    all_rows = [*novel_clean, *known_clean]
    for row in all_rows:
        row["high_confidence"] = _is_high_confidence(row)
    corridors_clean = _sanitize_corridors(corridors)
    redacted = max(0, _as_int(redacted_restricted_matches, 0) or 0)
    cells = _summary_cell_count(summary)
    area = _area_covered_km2(summary, cells)
    high_count = sum(1 for row in all_rows if _is_high_confidence(row))
    esc_title = html.escape(title)
    kpis = "".join(
        (
            _render_kpi_card(f"{cells:,}", "Tiles Scanned"),
            _render_kpi_card(_format_area(area), "Area Covered (km²)"),
            _render_kpi_card(f"{len(novel_clean):,}", "Novel Candidates", "novel"),
            _render_kpi_card(f"{len(known_clean):,}", "Known Confirmations", "known"),
            _render_kpi_card(
                f"{high_count:,}",
                "High-Confidence (critic ≥ 0.80)",
                "high",
            ),
            _render_kpi_card(f"{redacted:,}", "Restricted Sites Redacted", "redacted"),
        )
    )
    cards_html = "\n".join(_render_card(row, index) for index, row in enumerate(all_rows))
    if not cards_html:
        cards_html = ""
    corridor_payload = [_html_corridor_payload(corridor) for corridor in corridors_clean]
    explorer_data: dict[str, object] = {
        "title": title,
        "summary": {
            "tilesScanned": cells,
            "areaCoveredKm2": area,
            "novelCandidates": len(novel_clean),
            "knownConfirmations": len(known_clean),
            "highConfidence": high_count,
            "restrictedSitesRedacted": redacted,
        },
        "highConfidenceThreshold": HIGH_CONFIDENCE_THRESHOLD,
        "rows": [_html_row_payload(row, index) for index, row in enumerate(all_rows)],
        "corridors": corridor_payload,
    }
    embedded_json = _json_for_script(explorer_data)
    area_attr = "" if area is None else f"{area:.6f}"
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{esc_title}</title>",
        (
            '<link rel="stylesheet" '
            'href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" '
            'crossorigin="">'
        ),
        "<style>",
        _CSS.strip(),
        "</style>",
        "</head>",
        '<body data-area-km2="' + html.escape(area_attr, quote=True) + '">',
        '<main class="shell">',
        '<header class="hero">',
        "<div>",
        '<p class="eyebrow">Archaeological Discovery Explorer</p>',
        f"<h1>{esc_title}</h1>",
        (
            "<p>Every candidate is shown with a six-panel terrain and imagery plate, "
            "scores, triage controls, and direct links for field review.</p>"
        ),
        "</div>",
        '<div class="legend-pills" aria-label="Map and gallery legend">',
        '<span class="pill"><span class="dot novel"></span>Novel Candidate</span>',
        '<span class="pill"><span class="dot known"></span>Known Confirmation</span>',
        (
            '<span class="pill"><span class="dot amber"></span>High Confidence '
            "(critic ≥ 0.80)</span>"
        ),
        "</div>",
        "</header>",
        '<section class="kpis" aria-label="Discovery summary">',
        kpis,
        "</section>",
        (
            f'<p class="redaction-note">{redacted} restricted known-site matches '
            "were redacted. Only this aggregate count is published.</p>"
        ),
        '<section class="panel map-panel">',
        '<div class="panel-head">',
        "<h2>Satellite &amp; Topo Map</h2>",
        "<span>Esri World Imagery · USGS Topo · OpenStreetMap</span>",
        "</div>",
        '<div class="map-wrap">',
        '<div class="map-frame">',
        '<div id="map" role="application" aria-label="Interactive discovery map"></div>',
        '<div id="map-loading" class="map-loading" aria-live="polite">Map loading…</div>',
        "</div>",
        (
            '<div id="map-offline" class="offline-notice" hidden>Map offline: Leaflet '
            "1.9 could not load from its CDN. Every discovery remains available in the "
            "gallery below with external map links.</div>"
        ),
        (
            '<p class="map-hint">Terracotta markers are novel candidates; emerald '
            "markers are public known-site confirmations. Amber rings mark "
            "high-confidence sites (critic ≥ 0.80).</p>"
        ),
        "</div>",
        "</section>",
        _render_filter_panel(all_rows, corridors_clean),
        '<section aria-label="Discovery gallery">',
        '<div class="gallery" id="gallery">',
        cards_html,
        "</div>",
        (
            '<div class="empty-state" id="empty-state" hidden>No discoveries match the '
            "current filters. Adjust the search or score thresholds.</div>"
        ),
        "</section>",
        "</main>",
        _render_lightbox(),
        ('<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>'),
        '<script id="discovery-data" type="application/json">',
        embedded_json,
        "</script>",
        "<script>",
        _JS.strip(),
        "</script>",
        "</body>",
        "</html>",
    ]
    return "\n".join(parts)


def _resolve_plate_path(scan_dir: Path, plate: str, candidate_id: str) -> Path:
    plate_path = Path(plate)
    if plate_path.is_absolute():
        return plate_path.resolve()
    candidate = (scan_dir / plate_path).resolve()
    if candidate.is_file():
        return candidate
    fallback = (scan_dir / "plates" / f"{candidate_id}.png").resolve()
    if fallback.is_file():
        return fallback
    return candidate


def _relative_plate_path(scan_dir: Path, out_dir: Path, plate: str, candidate_id: str) -> str:
    resolved = _resolve_plate_path(scan_dir, plate, candidate_id)
    relative = os.path.relpath(resolved, out_dir.resolve())
    return Path(relative).as_posix()


def _dedupe_rows(
    rows: Sequence[dict[str, object]],
    *,
    radius_m: float = DEDUPE_RADIUS_M,
) -> list[dict[str, object]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            -(_as_float(row.get("combined_score")) or 0.0),
            _as_str(row.get("candidate_id")),
        ),
    )
    kept: list[dict[str, object]] = []
    kept_coords: list[tuple[float, float]] = []
    for row in ordered:
        lat = _as_float(row.get("lat"))
        lon = _as_float(row.get("lon"))
        if lat is None or lon is None:
            continue
        if any(
            _haversine_m(lat, lon, kept_lat, kept_lon) <= radius_m
            for kept_lat, kept_lon in kept_coords
        ):
            continue
        kept.append(row)
        kept_coords.append((lat, lon))
    return kept


def _combined_feature(row: Mapping[str, object]) -> dict[str, object]:
    return {
        "type": "Feature",
        "id": _as_str(row.get("candidate_id")),
        "geometry": {
            "type": "Point",
            "coordinates": [_as_float(row.get("lon")), _as_float(row.get("lat"))],
        },
        "properties": {
            "candidate_id": _as_str(row.get("candidate_id")),
            "kind": _as_str(row.get("kind")),
            "class_name": _as_str(row.get("class_name")),
            "proposer_score": _as_float(row.get("proposer_score")),
            "critic_arch_prob": _as_float(row.get("critic_arch_prob")),
            "combined_score": _as_float(row.get("combined_score")),
            "winning_hypothesis": row.get("winning_hypothesis"),
            "evidence": list(_as_sequence(row.get("evidence"))),
            "falsifying_check": row.get("falsifying_check"),
            "plate": row.get("plate"),
            "radius_m": _as_float(row.get("radius_m")),
            "matched_known_name": row.get("matched_known_name"),
            "corridor": row.get("corridor"),
        },
    }


def _scan_rows(
    payload: Mapping[str, object],
    *,
    scan_dir: Path,
    out_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    novel_raw = payload.get("novel_candidates")
    known_raw = payload.get("known_confirmations")
    novel = _sanitize_rows(
        [cast("Mapping[str, object]", item) for item in _as_sequence(novel_raw)],
        kind="novel",
    )
    known = _sanitize_rows(
        [cast("Mapping[str, object]", item) for item in _as_sequence(known_raw)],
        kind="known",
    )
    for row in [*novel, *known]:
        plate = _as_str(row.get("plate"))
        if plate:
            candidate_id = _as_str(row.get("candidate_id"))
            row["plate"] = _relative_plate_path(scan_dir, out_dir, plate, candidate_id)
    return novel, known


def _scan_area_km2(payload: Mapping[str, object]) -> tuple[int, float | None, int]:
    summary = _as_mapping(payload.get("summary"))
    config = _as_mapping(payload.get("config"))
    cells = _summary_cell_count(summary)
    merged_summary = dict(summary)
    for key in ("stride_px", "resolution_m"):
        if key not in merged_summary and key in config:
            merged_summary[key] = config[key]
    area = _area_covered_km2(merged_summary, cells)
    redacted_raw = payload.get("redacted_restricted_matches")
    if redacted_raw is None:
        redacted_raw = summary.get("redacted_restricted_matches")
    redacted = max(0, _as_int(redacted_raw, 0) or 0)
    return cells, area, redacted


def build_discovery_explorer(
    scan_dirs: Sequence[Path],
    out_dir: Path,
    *,
    title: str = "Earthmark Arizona Discovery Explorer",
) -> Path:
    """Aggregate scan outputs into a browser-ready discovery explorer."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    total_cells = 0
    total_area: float | None = 0.0
    total_redacted = 0
    novel_all: list[dict[str, object]] = []
    known_all: list[dict[str, object]] = []
    corridor_records: list[Mapping[str, object]] = []
    for scan_dir_raw in scan_dirs:
        scan_dir = Path(scan_dir_raw)
        payload_raw = read_json(scan_dir / "discoveries.json")
        payload = _as_mapping(payload_raw)
        novel, known = _scan_rows(payload, scan_dir=scan_dir, out_dir=out_path)
        novel_all.extend(novel)
        known_all.extend(known)
        cells, area, redacted = _scan_area_km2(payload)
        total_cells += cells
        total_redacted += redacted
        if area is None:
            total_area = None
        elif total_area is not None:
            total_area += area
        if "corridors" in payload:
            corridor_records.extend(
                cast("Mapping[str, object]", item)
                for item in _as_sequence(payload.get("corridors"))
                if isinstance(item, Mapping)
            )
    novel_deduped = _dedupe_rows(novel_all)
    known_deduped = _dedupe_rows(known_all)
    high_count = sum(1 for row in [*novel_deduped, *known_deduped] if _is_high_confidence(row))
    corridors_clean = _sanitize_corridors(corridor_records)
    combined_summary: dict[str, object] = {
        "n_scans": len(scan_dirs),
        "n_cells_in_state": total_cells,
        "area_covered_km2": round(total_area, 6) if total_area is not None else None,
        "n_novel_candidates": len(novel_deduped),
        "n_known_confirmations": len(known_deduped),
        "n_high_confidence": high_count,
        "redacted_restricted_matches": total_redacted,
    }
    combined_payload: dict[str, object] = {
        "schema": EXPLORER_SCHEMA,
        "title": title,
        "summary": combined_summary,
        "novel_candidates": novel_deduped,
        "known_confirmations": known_deduped,
        "redacted_restricted_matches": total_redacted,
        "corridors": corridors_clean,
    }
    write_json(out_path / "discoveries_combined.json", combined_payload)
    features = [_combined_feature(row) for row in [*novel_deduped, *known_deduped]]
    write_json(
        out_path / "discoveries_combined.geojson",
        {
            "type": "FeatureCollection",
            "name": "earthmark_discoveries_combined",
            "features": features,
        },
    )
    html_text = render_discovery_explorer_html(
        title=title,
        summary=combined_summary,
        novel_rows=novel_deduped,
        known_rows=known_deduped,
        redacted_restricted_matches=total_redacted,
        corridors=corridors_clean,
    )
    index_path = out_path / "index.html"
    index_path.write_text(html_text, encoding="utf-8")
    return index_path
