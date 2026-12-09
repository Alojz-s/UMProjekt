"use strict";

/* Frontend demo: segmentacja uszkodzen karoserii.
 * Zdjecie wysylamy raz (z niskim progiem), a filtrowanie po progu, przelaczanie klas
 * i rysowanie masek odbywa sie po stronie klienta. */

const API_CONF = 0.05;               // prog wysylany do API (= minimum suwaka)
const MAX_BYTES = 15 * 1024 * 1024;  // zgodnie z limitem backendu
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
const MAX_CANVAS_SIDE = 2400;

const CLASSES = [
  { id: 0, key: "dent",          label: "wgniecenie",       color: "#f97316" },
  { id: 1, key: "scratch",       label: "zarysowanie",      color: "#facc15" },
  { id: 2, key: "crack",         label: "pęknięcie",        color: "#ef4444" },
  { id: 3, key: "glass_shatter", label: "rozbite szkło",    color: "#38bdf8" },
  { id: 4, key: "lamp_broken",   label: "uszkodzona lampa", color: "#a78bfa" },
];
const FALLBACK_COLORS = ["#34d399", "#f472b6", "#22d3ee", "#fb7185", "#a3e635"];

const $ = (id) => document.getElementById(id);
const el = {
  dropzone: $("dropzone"), fileInput: $("file-input"), samples: $("samples"),
  fileName: $("file-name"), placeholder: $("placeholder"), stageWrap: $("stage-wrap"),
  stage: $("stage"), beforeImg: $("before-img"), canvas: $("after-canvas"),
  divider: $("divider"), loading: $("loading"), status: $("status"),
  statCount: $("stat-count"), statCountLabel: $("stat-count-label"),
  statTime: $("stat-time"), statSize: $("stat-size"),
  conf: $("conf"), confValue: $("conf-value"),
  opacity: $("opacity"), opacityValue: $("opacity-value"), showLabels: $("show-labels"),
  classes: $("classes"), detections: $("detections"), detectionsEmpty: $("detections-empty"),
};
const ctx = el.canvas.getContext("2d");

const state = {
  result: null,          // odpowiedz z POST /predict
  image: null,           // HTMLImageElement z aktualnym zdjeciem
  objectUrl: null,
  requestId: 0,
  threshold: Number(el.conf.value),
  opacity: Number(el.opacity.value),
  showLabels: el.showLabels.checked,
  hidden: new Set(),     // ukryte klasy (class_name)
  hover: null,           // podswietlone wykrycie
  split: 50,             // pozycja suwaka przed/po w %
};

/* ---------- pomocnicze ---------- */

function classInfo(det) {
  const known = CLASSES.find((c) => c.key === det.class_name) || CLASSES.find((c) => c.id === det.class_id);
  if (known) return known;
  return {
    id: det.class_id, key: det.class_name, label: det.class_name,
    color: FALLBACK_COLORS[Math.abs(det.class_id) % FALLBACK_COLORS.length],
  };
}

function pct(v, digits = 0) {
  return `${(v * 100).toLocaleString("pl-PL", { maximumFractionDigits: digits, minimumFractionDigits: digits })}%`;
}

function damagesWord(n) {
  if (n === 1) return "uszkodzenie";
  const last = n % 10, lastTwo = n % 100;
  if (last >= 2 && last <= 4 && !(lastTwo >= 12 && lastTwo <= 14)) return "uszkodzenia";
  return "uszkodzeń";
}

function formatMs(ms) {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toLocaleString("pl-PL", { maximumFractionDigits: 2 })} s`;
}

function hexToRgba(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

function setRangeFill(input) {
  const min = Number(input.min), max = Number(input.max);
  input.style.setProperty("--fill", `${((Number(input.value) - min) / (max - min)) * 100}%`);
}

function showStatus(kind, text) {
  el.status.className = `status ${kind}`;
  el.status.textContent = text;
  el.status.hidden = false;
}
function hideStatus() { el.status.hidden = true; }

/* ---------- filtrowanie ---------- */

function aboveThreshold() {
  if (!state.result) return [];
  return state.result.detections.filter((d) => d.confidence >= state.threshold);
}
function visibleDetections() {
  return aboveThreshold().filter((d) => !state.hidden.has(d.class_name));
}

/* ---------- rysowanie ---------- */

function tracePolygon(points, s) {
  ctx.beginPath();
  points.forEach(([x, y], i) => (i ? ctx.lineTo(x * s, y * s) : ctx.moveTo(x * s, y * s)));
  ctx.closePath();
}

function drawLabel(text, color, x, y, fontPx, canvasW, canvasH) {
  ctx.font = `600 ${fontPx}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  const padX = fontPx * 0.45, h = fontPx * 1.5;
  const w = ctx.measureText(text).width + padX * 2;
  let lx = Math.min(Math.max(0, x), canvasW - w);
  let ly = y - h - 2;
  if (ly < 0) ly = Math.min(y + 2, canvasH - h);
  ctx.fillStyle = color;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(lx, ly, w, h, fontPx * 0.3); else ctx.rect(lx, ly, w, h);
  ctx.fill();
  ctx.fillStyle = "#0b0d12";
  ctx.textBaseline = "middle";
  ctx.fillText(text, lx + padX, ly + h / 2 + 1);
}

function draw() {
  const img = state.image;
  if (!img) return;
  const W = el.canvas.width, H = el.canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(img, 0, 0, W, H);
  if (!state.result) return;

  const s = W / state.result.width;
  const longest = Math.max(W, H);
  const lineW = Math.max(2, longest / 450);
  const fontPx = Math.max(12, Math.round(longest / 55));
  const dets = visibleDetections();
  const hover = state.hover && dets.includes(state.hover) ? state.hover : null;

  // najpierw maski (od najmniej pewnych), potem obrysy i etykiety na wierzchu
  const order = [...dets].reverse();
  for (const d of order) {
    if (d.polygon.length < 3) continue;
    const c = classInfo(d).color;
    const alpha = hover ? (d === hover ? Math.min(0.85, state.opacity + 0.25) : state.opacity * 0.35) : state.opacity;
    tracePolygon(d.polygon, s);
    ctx.fillStyle = hexToRgba(c, alpha);
    ctx.fill();
  }
  ctx.lineJoin = "round";
  for (const d of order) {
    const c = classInfo(d).color;
    const dim = hover && d !== hover;
    ctx.strokeStyle = hexToRgba(c, dim ? 0.35 : 1);
    ctx.lineWidth = d === hover ? lineW * 2 : lineW;
    if (d.polygon.length >= 3) {
      tracePolygon(d.polygon, s);
    } else {
      const [x1, y1, x2, y2] = d.bbox;
      ctx.beginPath();
      ctx.rect(x1 * s, y1 * s, (x2 - x1) * s, (y2 - y1) * s);
    }
    ctx.stroke();
  }
  if (state.showLabels || hover) {
    const list = state.showLabels ? order : [hover];
    for (const d of list) {
      const info = classInfo(d);
      const idx = dets.indexOf(d) + 1;
      if (hover && d !== hover) ctx.globalAlpha = 0.45;
      drawLabel(`${idx}. ${info.label} ${pct(d.confidence)}`, info.color, d.bbox[0] * s, d.bbox[1] * s, fontPx, W, H);
      ctx.globalAlpha = 1;
    }
  }
}

/* ---------- panel wynikow ---------- */

function renderClasses() {
  const counts = new Map();
  for (const d of aboveThreshold()) counts.set(d.class_name, (counts.get(d.class_name) || 0) + 1);
  const list = [...CLASSES];
  // klasy spoza znanej listy (gdyby model zwrocil inne nazwy)
  if (state.result) {
    for (const d of state.result.detections) {
      if (!list.some((c) => c.key === d.class_name)) list.push(classInfo(d));
    }
  }
  el.classes.replaceChildren(...list.map((c) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.style.setProperty("--c", c.color);
    b.setAttribute("aria-pressed", String(!state.hidden.has(c.key)));
    b.title = state.hidden.has(c.key) ? "Pokaż klasę" : "Ukryj klasę";
    const dot = document.createElement("span"); dot.className = "dot";
    const name = document.createElement("span"); name.className = "name"; name.textContent = c.label;
    const count = document.createElement("span"); count.className = "count";
    count.textContent = state.result ? String(counts.get(c.key) || 0) : "–";
    b.append(dot, name, count);
    b.addEventListener("click", () => {
      if (state.hidden.has(c.key)) state.hidden.delete(c.key); else state.hidden.add(c.key);
      update();
    });
    return b;
  }));
}

function renderDetections() {
  const dets = visibleDetections();
  el.detections.replaceChildren(...dets.map((d, i) => {
    const info = classInfo(d);
    const li = document.createElement("li");
    li.className = "det";
    li.tabIndex = 0;
    li.style.setProperty("--c", info.color);
    li.innerHTML = `<span class="idx"></span><span class="name"></span><span class="pct"></span><span class="bar"><span></span></span>`;
    li.querySelector(".idx").textContent = String(i + 1);
    li.querySelector(".name").textContent = info.label;
    li.querySelector(".pct").textContent = pct(d.confidence, 1);
    li.querySelector(".bar span").style.width = `${d.confidence * 100}%`;
    li.setAttribute("aria-label", `${i + 1}. ${info.label}, pewność ${pct(d.confidence, 1)}`);
    const on = () => { state.hover = d; draw(); };
    const off = () => { if (state.hover === d) { state.hover = null; draw(); } };
    li.addEventListener("mouseenter", on);
    li.addEventListener("mouseleave", off);
    li.addEventListener("focus", on);
    li.addEventListener("blur", off);
    return li;
  }));
  el.detectionsEmpty.hidden = dets.length > 0;
  if (!state.result) el.detectionsEmpty.textContent = "Brak danych – przeanalizuj zdjęcie.";
  else el.detectionsEmpty.textContent = "Brak wykryć do wyświetlenia.";
}

function renderStats() {
  const r = state.result;
  if (!r) {
    el.statCount.textContent = "–"; el.statCountLabel.textContent = "uszkodzeń";
    el.statTime.textContent = "–"; el.statSize.textContent = "–";
    return;
  }
  const n = visibleDetections().length;
  el.statCount.textContent = String(n);
  el.statCountLabel.textContent = damagesWord(n);
  el.statTime.textContent = formatMs(r.inference_ms);
  el.statSize.textContent = `${r.width}×${r.height}`;
}

function renderResultStatus() {
  const r = state.result;
  if (!r) return;
  const above = aboveThreshold();
  if (r.detections.length === 0) {
    showStatus("info", "Nie wykryto uszkodzeń.");
  } else if (above.length === 0) {
    showStatus("info", `Nie wykryto uszkodzeń przy progu pewności ${pct(state.threshold)}. Możesz obniżyć próg, aby zobaczyć mniej pewne wykrycia.`);
  } else if (visibleDetections().length === 0) {
    showStatus("info", "Wszystkie wykryte klasy są ukryte – włącz je w panelu „Klasy”.");
  } else {
    hideStatus();
  }
}

function update() {
  if (state.hover && !visibleDetections().includes(state.hover)) state.hover = null;
  renderClasses();
  renderDetections();
  renderStats();
  renderResultStatus();
  draw();
}

/* ---------- porownanie przed / po ---------- */

function setSplit(value) {
  state.split = Math.min(100, Math.max(0, value));
  el.stage.style.setProperty("--split", `${state.split}%`);
  el.divider.setAttribute("aria-valuenow", String(Math.round(state.split)));
  el.divider.setAttribute("aria-valuetext", `${Math.round(state.split)}%`);
}

let dragging = false;
function splitFromEvent(e) {
  const rect = el.stage.getBoundingClientRect();
  setSplit(((e.clientX - rect.left) / rect.width) * 100);
}
el.stage.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  dragging = true;
  el.stage.setPointerCapture(e.pointerId);
  // na ekranie dotykowym czekamy na ruch, zeby zwykle przewijanie strony nie przesuwalo suwaka
  if (e.pointerType !== "touch") splitFromEvent(e);
});
el.stage.addEventListener("pointermove", (e) => { if (dragging) splitFromEvent(e); });
const stopDrag = () => { dragging = false; };
el.stage.addEventListener("pointerup", stopDrag);
el.stage.addEventListener("pointercancel", stopDrag);
el.divider.addEventListener("keydown", (e) => {
  const step = e.shiftKey ? 10 : 2;
  const keys = { ArrowLeft: -step, ArrowDown: -step, ArrowRight: step, ArrowUp: step };
  if (e.key in keys) setSplit(state.split + keys[e.key]);
  else if (e.key === "Home") setSplit(0);
  else if (e.key === "End") setSplit(100);
  else return;
  e.preventDefault();
});

/* ---------- analiza ---------- */

function errorMessage(status, body) {
  const detail = body && body.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return "Nieprawidłowe zapytanie do serwera (brak pliku lub zły parametr).";
  if (status === 413) return "Plik jest zbyt duży.";
  if (status === 415) return "Nieobsługiwany format pliku.";
  if (status >= 500) return `Błąd serwera (${status}). Spróbuj ponownie za chwilę.`;
  return `Nie udało się przeanalizować zdjęcia (kod ${status}).`;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("image"));
    img.src = url;
  });
}

function resetResult() {
  state.result = null;
  state.hover = null;
  update();
}

async function analyze(blob, name) {
  if (blob.type && !ALLOWED_TYPES.includes(blob.type)) {
    showStatus("error", "Nieobsługiwany format pliku. Wybierz zdjęcie JPG, PNG, WEBP lub BMP.");
    return;
  }
  if (blob.size > MAX_BYTES) {
    showStatus("error", "Plik jest zbyt duży (maksymalnie 15 MB).");
    return;
  }
  if (blob.size === 0) {
    showStatus("error", "Wybrany plik jest pusty.");
    return;
  }

  const id = ++state.requestId;
  resetResult();
  hideStatus();
  el.fileName.textContent = name || "";
  el.fileName.title = name || "";

  // natychmiastowy podglad zdjecia
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = URL.createObjectURL(blob);
  let img = null;
  try {
    img = await loadImage(state.objectUrl);
  } catch {
    img = null; // przegladarka nie umie wyswietlic pliku - i tak pytamy serwer o komunikat
  }
  if (id !== state.requestId) return;

  if (img) {
    state.image = img;
    const scale = Math.min(1, MAX_CANVAS_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    el.canvas.width = Math.round(img.naturalWidth * scale);
    el.canvas.height = Math.round(img.naturalHeight * scale);
    el.stage.style.setProperty("--ar", String(img.naturalWidth / img.naturalHeight));
    el.beforeImg.src = state.objectUrl;
    el.placeholder.hidden = true;
    el.stageWrap.hidden = false;
    draw();
  }
  el.loading.hidden = false;
  if (!img) { el.stageWrap.hidden = true; el.placeholder.hidden = false; }

  const form = new FormData();
  form.append("file", blob, name || "zdjecie");
  form.append("conf", String(API_CONF));

  let res, body = null;
  try {
    res = await fetch("/predict", { method: "POST", body: form });
    body = await res.json().catch(() => null);
  } catch {
    if (id !== state.requestId) return;
    el.loading.hidden = true;
    showStatus("error", "Brak połączenia z serwerem. Upewnij się, że serwer (python app.py) jest uruchomiony.");
    return;
  }
  if (id !== state.requestId) return;
  el.loading.hidden = true;

  if (!res.ok || !body || !Array.isArray(body.detections)) {
    showStatus("error", errorMessage(res.status, body));
    if (!img) { el.stageWrap.hidden = true; el.placeholder.hidden = false; }
    return;
  }
  if (!img) {
    showStatus("error", "Serwer przeanalizował plik, ale przeglądarka nie potrafi go wyświetlić.");
    return;
  }
  state.result = body;
  update();
}

function handleFiles(files) {
  const file = files && files[0];
  if (file) analyze(file, file.name);
}

/* ---------- przyklady ---------- */

function sampleLabel(name) {
  const base = name.replace(/\.[^.]+$/, "");
  if (/intact|normal/i.test(base)) return "bez uszkodzeń";
  return base;
}

async function loadSamples() {
  try {
    const res = await fetch("/samples");
    if (!res.ok) throw new Error(String(res.status));
    const samples = await res.json();
    if (!samples.length) {
      el.samples.innerHTML = `<p class="muted small">Brak przykładowych zdjęć.</p>`;
      return;
    }
    el.samples.replaceChildren(...samples.map((s) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "sample";
      b.setAttribute("role", "listitem");
      b.title = `Analizuj ${s.name}`;
      const img = document.createElement("img");
      img.src = s.url; img.alt = `Przykład ${s.name}`; img.loading = "lazy"; img.decoding = "async";
      const label = document.createElement("span");
      label.className = "sample-label"; label.textContent = sampleLabel(s.name);
      b.append(img, label);
      b.addEventListener("click", async () => {
        document.querySelectorAll(".sample.active").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        try {
          const r = await fetch(s.url);
          if (!r.ok) throw new Error(String(r.status));
          await analyze(await r.blob(), s.name);
        } catch {
          showStatus("error", "Nie udało się pobrać przykładowego zdjęcia.");
        }
      });
      return b;
    }));
  } catch {
    el.samples.innerHTML = `<p class="muted small">Nie udało się wczytać przykładów.</p>`;
  }
}

/* ---------- zdarzenia ---------- */

el.fileInput.addEventListener("change", () => {
  document.querySelectorAll(".sample.active").forEach((x) => x.classList.remove("active"));
  handleFiles(el.fileInput.files);
  el.fileInput.value = ""; // pozwala wybrac ten sam plik ponownie
});
el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.fileInput.click(); }
});

// drag & drop: cale okno przyjmuje plik (zeby przegladarka go nie otworzyla), strefa sie podswietla
let dragDepth = 0;
const hasFiles = (e) => e.dataTransfer && [...e.dataTransfer.types].includes("Files");
window.addEventListener("dragenter", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth++;
  el.dropzone.classList.add("dragover");
});
window.addEventListener("dragover", (e) => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; } });
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) el.dropzone.classList.remove("dragover");
});
window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  el.dropzone.classList.remove("dragover");
  document.querySelectorAll(".sample.active").forEach((x) => x.classList.remove("active"));
  handleFiles(e.dataTransfer.files);
});

// wklejanie ze schowka (Ctrl+V)
document.addEventListener("paste", (e) => {
  const items = e.clipboardData ? [...e.clipboardData.items] : [];
  const item = items.find((i) => i.kind === "file" && i.type.startsWith("image/"));
  if (!item) return;
  const file = item.getAsFile();
  if (!file) return;
  e.preventDefault();
  document.querySelectorAll(".sample.active").forEach((x) => x.classList.remove("active"));
  analyze(file, file.name && file.name !== "image.png" ? file.name : "obraz ze schowka");
});

el.conf.addEventListener("input", () => {
  state.threshold = Number(el.conf.value);
  el.confValue.textContent = pct(state.threshold);
  setRangeFill(el.conf);
  update();
});
el.opacity.addEventListener("input", () => {
  state.opacity = Number(el.opacity.value);
  el.opacityValue.textContent = pct(state.opacity);
  setRangeFill(el.opacity);
  draw();
});
el.showLabels.addEventListener("change", () => {
  state.showLabels = el.showLabels.checked;
  draw();
});

/* ---------- start ---------- */

setRangeFill(el.conf);
setRangeFill(el.opacity);
el.confValue.textContent = pct(state.threshold);
el.opacityValue.textContent = pct(state.opacity);
setSplit(50);
update();
loadSamples();
