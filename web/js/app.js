// Page controller: loads the shared datasets, runs the pipeline and draws the results.
import { drawImage, lineChart } from "./charts.js";
import { decodeDataset } from "./dataset.js";
import { assignFrames, ecgGates, extremaGates, gatedMean, meanRatePerMin, runningRate } from "./gating.js";
import { extractTriggers, frameTime } from "./pipeline.js";

const DATA_URL = new URL("../data/", import.meta.url);
const N_CARDIAC = 8, N_RESP = 4, WINDOW_S = 12;
const PAPER = { smoothMm: 12, zLo: 0.842, zHi: 2.326, nComponents: 15, cardLo: 1.0, cardHi: 3.5, respLo: 0.1, respHi: 0.6 };

const $ = (id) => document.getElementById(id);
const state = { index: [], cache: new Map(), name: null, dataset: null, result: null, playing: null };

const fmt1 = (v) => (Number.isFinite(v) ? v.toFixed(1) : "n/a");

/** Gates of a PET-derived signal (null when the signal was not found). */
const signalGates = (sig, fs, nGates) =>
  sig ? extremaGates(frameTime(sig.minima, fs), frameTime(sig.maxima, fs), nGates) : null;

/** Gates between successive event times with nothing rejected: the reference for known beat times. */
const referenceGates = (times, nGates) => ecgGates(times, nGates, [0, Infinity]).gates;

/** All gate sets of the current dataset and result. */
function allGates() {
  const { meta } = state.dataset, r = state.result;
  const ecg = ecgGates(meta.ecg_triggers_s, N_CARDIAC, meta.ecg_accept_window_s);
  return {
    ecg: ecg.gates, ecgAccepted: ecg.accepted,
    truth: referenceGates(meta.true_r_waves_s, N_CARDIAC),
    trueResp: referenceGates(meta.true_end_inspiration_s, N_RESP),
    cardiac: signalGates(r.cardiac, r.fs, N_CARDIAC),
    respiratory: signalGates(r.respiratory, r.fs, N_RESP),
  };
}

async function loadDataset(name) {
  if (!state.cache.has(name)) {
    const response = await fetch(new URL(`${name}.json`, DATA_URL));
    if (!response.ok) throw new Error(`Could not load ${name} (HTTP ${response.status}).`);
    state.cache.set(name, decodeDataset(await response.json()));
  }
  return state.cache.get(name);
}

function readSettings() {
  const f = new FormData($("settings-form"));
  const n = (key) => Number(f.get(key));
  return {
    zWindow: [n("zLo"), n("zHi")], nComponents: Math.round(n("nComponents")),
    cardiacBandHz: [n("cardLo"), n("cardHi")], respiratoryBandHz: [n("respLo"), n("respHi")],
    smoothFwhmPx: n("smoothMm") / state.dataset.meta.voxel_mm,
  };
}

function tile(label, value, unit, note, colour) {
  return `<div class="tile" style="--tile: var(${colour})"><span class="label">${label}</span>
    <span class="value">${value} <small>${unit}</small></span><span class="note">${note}</span></div>`;
}

function renderTiles() {
  const { meta } = state.dataset, r = state.result, g = state.gates;
  const accepted = g.ecgAccepted.filter(Boolean).length;
  const rejected = g.ecgAccepted.length ? 100 * (1 - accepted / g.ecgAccepted.length) : NaN;
  const [lo, hi] = meta.ecg_accept_window_s;
  $("tiles").innerHTML = [
    tile("Heart rate, PET-derived", fmt1(g.cardiac ? meanRatePerMin(g.cardiac) : NaN), "beats/min",
      r.cardiac ? `${r.cardiac.maxima.length} signal maxima; true rate ${fmt1(meanRatePerMin(g.truth))}` : "No component in the cardiac band", "--pet"),
    tile("Heart rate, ECG recording", fmt1(meanRatePerMin(g.ecg)), "beats/min",
      `${fmt1(rejected)}% of ${g.ecgAccepted.length} cycles rejected (accepted: ${lo * 1000}–${hi * 1000} ms)`, "--ecg"),
    tile("Breathing rate, PET-derived", fmt1(g.respiratory ? meanRatePerMin(g.respiratory) : NaN), "breaths/min",
      r.respiratory ? `${r.respiratory.maxima.length} signal maxima; true rate ${fmt1(meanRatePerMin(g.trueResp))}` : "No component in the respiratory band", "--resp"),
    tile("Voxels kept", String(r.selected.length), `of ${r.mask.reduce((a, b) => a + b, 0)}`,
      `Cardiac: component ${r.cardiac ? r.cardiac.component + 1 : "none"}; respiratory: component ${r.respiratory ? r.respiratory.component + 1 : "none"}`, "--rule"),
  ].join("");
}

function drawFrame(i) {
  const { frames, shape, meta } = state.dataset;
  const [, ny, nx] = shape, nVox = ny * nx;
  drawImage($("frame-canvas"), frames.subarray(i * nVox, (i + 1) * nVox), ny, nx, state.frameMax);
  $("frame-time").textContent = `t = ${((i + 0.5) * meta.frame_duration_s).toFixed(2)} s`;
}

function renderImages() {
  const { frames, shape } = state.dataset, r = state.result;
  const [, ny, nx] = shape;
  let fmax = 0;
  for (let i = 0; i < frames.length; i += 7) if (frames[i] > fmax) fmax = frames[i];
  state.frameMax = fmax * 0.8;
  $("frame-slider").max = String(shape[0] - 1);
  drawFrame(Number($("frame-slider").value));
  drawImage($("mean-canvas"), r.mean, ny, nx, Math.max(...r.mean));
  drawImage($("ticv-canvas"), r.ticv, ny, nx, Math.max(...r.ticv), r.selected);
  $("kept-count").textContent = String(r.selected.length);
}

function legend(id, items) {
  $(id).innerHTML = items.map(([cls, colour, text]) =>
    `<span><i class="${cls}" style="--c: var(${colour})"></i>${text}</span>`).join("");
}

function renderSpectra() {
  const r = state.result, s = readSettings();
  const fmax = Math.max(4, s.cardiacBandHz[1] + 0.5);
  const series = [];
  let pmax = 0;
  r.spectra.forEach((sp, k) => {
    const values = [];
    for (let i = 1; i < sp.freqs.length && sp.freqs[i] <= fmax; i++) {
      values.push({ x: sp.freqs[i], y: sp.power[i] });
      if (sp.power[i] > pmax) pmax = sp.power[i];
    }
    const isCard = r.cardiac?.component === k, isResp = r.respiratory?.component === k;
    series.push({
      values, color: isCard ? "--pet" : isResp ? "--resp" : "--muted",
      width: isCard || isResp ? 2 : 1, opacity: isCard || isResp ? 1 : 0.35,
      label: isCard ? "cardiac" : isResp ? "respiratory" : null, rank: isCard || isResp ? 1 : 0,
    });
  });
  series.sort((a, b) => a.rank - b.rank);
  for (const one of series) for (const d of one.values) d.y /= pmax;
  lineChart($("spectra-chart"), {
    series, xDomain: [0, fmax], yDomain: [0, 1.05], height: 240,
    xLabel: "Frequency (Hz)", yLabel: "Power (relative to the largest peak)", ariaLabel: "Periodograms of the principal components",
    bands: [
      { x0: s.respiratoryBandHz[0], x1: s.respiratoryBandHz[1], color: "--band-resp" },
      { x0: s.cardiacBandHz[0], x1: s.cardiacBandHz[1], color: "--band-card" },
    ],
    format: (v) => v.toFixed(3), xFormat: (v) => `${v.toFixed(2)} Hz`,
  });
  legend("spectra-legend", [
    ["", "--pet", r.cardiac ? `Cardiac: component ${r.cardiac.component + 1}, ${r.cardiac.dominantHz.toFixed(2)} Hz` : "No cardiac component"],
    ["", "--resp", r.respiratory ? `Respiratory: component ${r.respiratory.component + 1}, ${r.respiratory.dominantHz.toFixed(2)} Hz` : "No respiratory component"],
    ["", "--muted", "Other components"], ["band", "--band-card", "Cardiac band"], ["band", "--band-resp", "Respiratory band"],
  ]);
}

function signalSeries(signal, fs, t0, t1) {
  const values = [];
  for (let i = Math.max(0, Math.floor(t0 * fs) - 1); i < signal.length && (i + 0.5) / fs <= t1 + 0.1; i++) {
    values.push({ x: (i + 0.5) / fs, y: signal[i] });
  }
  return values;
}

function extremaPoints(sig, key, fs, t0, t1) {
  return sig[key].map((i) => ({ x: (i + 0.5) / fs, y: sig.signal[i] })).filter((d) => d.x >= t0 && d.x <= t1);
}

function renderSignals() {
  const { meta, shape } = state.dataset, r = state.result;
  const duration = shape[0] * meta.frame_duration_s;
  const t0 = Number($("window-start").value), t1 = t0 + WINDOW_S;
  $("window-label").textContent = `${t0}–${t1} s`;
  if (r.cardiac) {
    const values = signalSeries(r.cardiac.signal, r.fs, t0, t1);
    const amp = Math.max(...r.cardiac.signal.map(Math.abs)) * 1.1;
    lineChart($("cardiac-chart"), {
      series: [{ values, color: "--pet", width: 1.8, label: "signal" }],
      points: [
        { values: extremaPoints(r.cardiac, "maxima", r.fs, t0, t1), color: "--pet" },
        { values: extremaPoints(r.cardiac, "minima", r.fs, t0, t1), color: "--pet", hollow: true },
      ],
      vlines: [
        { xs: meta.ecg_triggers_s, color: "--ecg", width: 1.3 },
        { xs: meta.true_r_waves_s, color: "--truth", width: 2, top: true },
      ],
      xDomain: [t0, t1], yDomain: [-amp, amp], height: 230,
      xLabel: "Time in acquisition (s)", yLabel: "Cardiac signal (a.u.)",
      ariaLabel: "PET-derived cardiac signal with triggers", format: (v) => v.toFixed(1), xFormat: (v) => `${v.toFixed(2)} s`,
    });
  } else {
    $("cardiac-chart").textContent = "No component had its strongest frequency in the cardiac band.";
  }
  if (r.respiratory) {
    const amp = Math.max(...r.respiratory.signal.map(Math.abs)) * 1.1;
    lineChart($("resp-chart"), {
      series: [{ values: signalSeries(r.respiratory.signal, r.fs, 0, duration), color: "--resp", width: 1.6, label: "signal" }],
      points: [
        { values: extremaPoints(r.respiratory, "maxima", r.fs, 0, duration), color: "--resp" },
        { values: extremaPoints(r.respiratory, "minima", r.fs, 0, duration), color: "--resp", hollow: true },
      ],
      vlines: [{ xs: meta.true_end_inspiration_s, color: "--truth", width: 2, top: true }],
      xDomain: [0, duration], yDomain: [-amp, amp], height: 190,
      xLabel: "Time in acquisition (s)", yLabel: "Respiratory signal (a.u.)",
      ariaLabel: "PET-derived respiratory signal with triggers", format: (v) => v.toFixed(1), xFormat: (v) => `${v.toFixed(1)} s`,
    });
  } else {
    $("resp-chart").textContent = "No component had its strongest frequency in the respiratory band.";
  }
  legend("signal-legend", [
    ["", "--pet", "PET-derived signal"], ["dot", "--pet", "Signal maximum"], ["dot hollow", "--pet", "Signal minimum"],
    ["tick", "--ecg", "ECG recording"], ["tick", "--truth", "True R wave or end-inspiration"],
  ]);
}

function renderRate() {
  const { meta, shape } = state.dataset, g = state.gates;
  const duration = shape[0] * meta.frame_duration_s;
  const trace = (gates) => runningRate(gates).map((d) => ({ x: d.t, y: d.rate }));
  const series = [
    { values: trace(g.truth), color: "--truth", width: 3, opacity: 0.45, label: "true" },
    { values: trace(g.ecg), color: "--ecg", width: 1.4, label: "ECG" },
  ];
  if (g.cardiac) series.push({ values: trace(g.cardiac), color: "--pet", width: 1.8, label: "PET" });
  const all = series.flatMap((s) => s.values.map((d) => d.y)).filter(Number.isFinite);
  lineChart($("rate-chart"), {
    series, xDomain: [0, duration], yDomain: [Math.max(0, Math.min(...all) - 5), Math.max(...all) + 5], height: 230,
    xLabel: "Time in acquisition (s)", yLabel: "Heart rate (beats/min)", ariaLabel: "Heart rate over the acquisition",
    format: (v) => v.toFixed(1), xFormat: (v) => `${v.toFixed(0)} s`,
  });
  legend("rate-legend", [["", "--pet", "PET-derived cycles"], ["", "--ecg", "ECG recording, accepted cycles"], ["", "--truth", "True R waves"]]);
}

function canvasRow(container, images, ny, nx, vmax, size) {
  for (const image of images) {
    const canvas = document.createElement("canvas");
    canvas.width = size; canvas.height = size;
    drawImage(canvas, image, ny, nx, vmax);
    container.append(canvas);
  }
}

function renderGates() {
  const { meta, frames, shape } = state.dataset, r = state.result;
  const [nT, ny, nx] = shape, nVox = ny * nx, dt = meta.frame_duration_s;
  const rows = $("gate-rows"), dual = $("dual-grid");
  rows.replaceChildren(); dual.replaceChildren();
  const gateSets = state.gates;
  const sets = [["ECG recording", gatedMean(frames, nT, nVox, assignFrames(nT, dt, gateSets.ecg), N_CARDIAC)]];
  let cardGates = null;
  if (gateSets.cardiac) {
    cardGates = assignFrames(nT, dt, gateSets.cardiac);
    sets.push(["PET-derived signal", gatedMean(frames, nT, nVox, cardGates, N_CARDIAC)]);
  }
  const vmax = Math.max(...r.mean) * 1.15;
  for (const [label, gated] of sets) {
    const row = document.createElement("div");
    row.className = "gate-row";
    const perGate = Array.from(gated.framesPerGate);
    row.innerHTML = `<div class="head"><strong>${label}</strong><span>${(100 * gated.fractionUsed).toFixed(0)}% of frames used,
      ${Math.min(...perGate)}–${Math.max(...perGate)} frames per gate</span></div><div class="gates"></div>`;
    canvasRow(row.querySelector(".gates"), gated.images, ny, nx, vmax, 160);
    rows.append(row);
  }
  if (cardGates && gateSets.respiratory) {
    const respGates = assignFrames(nT, dt, gateSets.respiratory);
    const g = gatedMean(frames, nT, nVox, cardGates, N_CARDIAC, respGates, N_RESP);
    const ordered = [];
    for (let rg = 0; rg < N_RESP; rg++) for (let cg = 0; cg < N_CARDIAC; cg++) ordered.push(g.images[cg * N_RESP + rg]);
    canvasRow(dual, ordered, ny, nx, vmax, 96);
  } else {
    dual.textContent = "Dual gating needs both a cardiac and a respiratory component.";
  }
}

function renderAll() {
  renderTiles(); renderImages(); renderSpectra(); renderSignals(); renderRate(); renderGates();
}

function compute() {
  const { frames, shape, meta } = state.dataset;
  const started = performance.now();
  try {
    state.result = extractTriggers(frames, shape, meta.frame_duration_s, readSettings());
  } catch (error) {
    showError(`${error.message} Widen the tICV window and recompute.`);
    return;
  }
  $("status").className = "status";
  $("status").textContent = `Computed in ${Math.round(performance.now() - started)} ms in this browser.`;
  state.gates = allGates();
  renderAll();
}

function showError(message) {
  $("status").className = "status error";
  $("status").textContent = message;
}

async function select(name) {
  state.name = name;
  for (const b of $("dataset-switch").children) b.setAttribute("aria-checked", String(b.dataset.name === name));
  $("dataset-note").textContent = state.index.find((d) => d.name === name).description;
  $("status").className = "status";
  $("status").textContent = "Loading data…";
  state.dataset = await loadDataset(name);
  if (state.name !== name) return;
  compute();
}

function stopPlayback() {
  if (state.playing) clearInterval(state.playing);
  state.playing = null;
  $("play").textContent = "Play";
  $("play").setAttribute("aria-pressed", "false");
}

function wire() {
  $("settings-form").addEventListener("submit", (event) => { event.preventDefault(); if (state.dataset) compute(); });
  $("reset").addEventListener("click", () => {
    for (const [key, value] of Object.entries(PAPER)) $("settings-form").elements[key].value = value;
    if (state.dataset) compute();
  });
  $("frame-slider").addEventListener("input", (event) => { if (state.dataset) drawFrame(Number(event.target.value)); });
  $("window-start").addEventListener("input", () => { if (state.result) renderSignals(); });
  $("play").addEventListener("click", () => {
    if (state.playing) { stopPlayback(); return; }
    $("play").textContent = "Pause";
    $("play").setAttribute("aria-pressed", "true");
    state.playing = setInterval(() => {
      const slider = $("frame-slider");
      slider.value = String((Number(slider.value) + 1) % (Number(slider.max) + 1));
      drawFrame(Number(slider.value));
    }, 50);
  });
  let timer = null;
  const redraw = () => { clearTimeout(timer); timer = setTimeout(() => { if (state.result) renderAll(); }, 120); };
  new ResizeObserver(redraw).observe(document.querySelector("main"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}

async function main() {
  wire();
  try {
    const response = await fetch(new URL("index.json", DATA_URL));
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.index = await response.json();
  } catch (error) {
    showError(location.protocol === "file:"
      ? "Browsers block data loading from file:// pages. Serve this folder instead: run “python -m http.server --directory web” and open http://localhost:8000."
      : `Could not load the datasets (${error.message}).`);
    return;
  }
  for (const d of state.index) {
    const button = document.createElement("button");
    button.type = "button"; button.role = "radio"; button.dataset.name = d.name; button.textContent = d.title;
    button.addEventListener("click", () => { stopPlayback(); select(d.name).catch((e) => showError(e.message)); });
    $("dataset-switch").append(button);
  }
  await select(state.index[0].name).catch((e) => showError(e.message));
}

main();
