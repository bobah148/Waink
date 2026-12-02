/* WAINK — сканер автомобилей. Веб + Telegram Mini App. Только локальная модель. */
const CFG = { detMs: 160, detScore: 0.45, size: 224, ema: 0.35, lockConf: 0.55, lockFrames: 5, demoMs: 2200 };
const $ = (id) => document.getElementById(id);
const TGA = window.TGApp || { active: false };
const video = $("cam"), hud = $("hud"), ctx = hud.getContext("2d");
const crop = document.createElement("canvas"); crop.width = crop.height = CFG.size;
const cctx = crop.getContext("2d", { willReadFrequently: true });

let detector = null, classifier = null, labels = CAR_ROWS.map(r => r[0]);
let stream = null, facing = "environment", running = false, busy = false;
let ema = null, bestIdx = -1, stable = 0, lastDet = 0, carSince = 0, box = null, audio = null;
let soundOn = localStorage.getItem("waink_sound") !== "0";
let current = null;
const GKEY = "waink_garage";

/* ---------- разбор метки класса ---------- */
function parseLabel(label) {
  let s = String(label).trim(), body = null;
  const y = s.match(/(19|20)\d{2}$/);
  const year = y ? parseInt(y[0], 10) : null;
  if (y) s = s.slice(0, y.index).trim();
  for (const b of BODIES) if (s.endsWith(" " + b)) { body = b; s = s.slice(0, -b.length - 1).trim(); break; }
  if (!body) for (const b of BODIES) {
    const i = s.indexOf(" " + b + " ");
    if (i >= 0) { body = b; s = (s.slice(0, i) + s.slice(i + b.length + 1)).trim(); break; }
  }
  const make = MAKES.find(m => s.startsWith(m + " ")) || s.split(" ")[0];
  return { make, model: s.slice(make.length).trim(), body, year };
}

/* ---------- поиск ТТХ: по метке, а не по индексу ---------- */
const ROW_BY_LABEL = new Map(CAR_ROWS.map(r => [r[0], r]));
const MAKE_ALIAS = { vw: "volkswagen", mercedes: "mercedes benz", chevy: "chevrolet", "range rover": "land rover", maruti: "maruti suzuki", ssangyong: "ssang yong" };
const norm = (s) => String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const canon = (s) => { const n = norm(s); return MAKE_ALIAS[n] || n; };
const toks = (s) => norm(s).split(" ").filter(Boolean);
function yearRange(s) {
  const m = String(s || "").match(/(19|20)\d{2}/g);
  return m ? [parseInt(m[0], 10), m[1] ? parseInt(m[1], 10) : parseInt(m[0], 10)] : null;
}
function fuzzyRow(make, model, year) {
  const cm = canon(make), ct = toks(model), yr = yearRange(year);
  if (!ct.length) return null;
  let best = null;
  for (const row of CAR_ROWS) {
    const p = parseLabel(row[0]), dm = canon(p.make);
    if (cm && !(dm === cm || dm.includes(cm) || cm.includes(dm))) continue;
    const dt = toks(p.model);
    const inter = ct.filter(t => dt.includes(t)).length;
    if (!inter) continue;
    let sc = inter / Math.max(ct.length, dt.length);
    const dr = yearRange(row[1]) || [p.year, p.year];
    if (yr && dr[0] && yr[0] <= dr[1] && yr[1] >= dr[0]) sc += 0.3;
    if (p.year && yr && p.year >= yr[0] && p.year <= yr[1]) sc += 0.2;
    if (!best || sc > best.sc) best = { row, sc };
  }
  return best && best.sc >= 0.5 ? best.row : null;
}
function rowFor(label) {
  if (ROW_BY_LABEL.has(label)) return ROW_BY_LABEL.get(label);
  const p = parseLabel(label);
  return fuzzyRow(p.model ? p.make : "", p.model || p.make, p.year ? String(p.year) : "") || [label];
}

/* ---------- загрузка сетей ---------- */
async function boot() {
  try {
    detector = await cocoSsd.load({ base: "lite_mobilenet_v2" });
    $("bootStatus").textContent = "Детектор готов. Ищу классификатор…";
    try {
      classifier = await tf.loadGraphModel("model/model.json");
      const r = await fetch("model/labels.json");
      if (r.ok) labels = await r.json();
      const w = tf.zeros([1, CFG.size, CFG.size, 3]);
      classifier.predict(w).dispose(); w.dispose();
    } catch (e) { classifier = null; }
    $("mode").textContent = classifier ? "NEURAL" : "DEMO";
    $("bootStatus").textContent = classifier
      ? "Модель загружена: " + labels.length + " классов. Готов к сканированию."
      : "DEMO-режим: модель не найдена (обучи training/train_merged.py).";
    $("startBtn").disabled = false;
  } catch (e) { $("bootStatus").textContent = "Ошибка загрузки сетей: " + e.message; }
  syncGarageFromCloud();
}

/* ---------- камера ---------- */
async function startCamera() {
  running = false;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { showNoCam(); return; }
  try {
    if (stream) stream.getTracks().forEach(t => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } }
    });
    video.srcObject = stream; await video.play();
    $("intro").hidden = true; $("app").hidden = false; $("noCam").hidden = true; $("shutter").disabled = false;
    resizeHud(); resetScan(); running = true;
    TGA.impact && TGA.impact("light");
    requestAnimationFrame(loop);
  } catch (e) { if (TGA.active) showNoCam(); else toast("Нет доступа к камере: " + e.name); }
}
function showNoCam() {
  $("intro").hidden = true; $("app").hidden = false; $("noCam").hidden = false; $("shutter").disabled = true;
  TGA.notify && TGA.notify("warning");
  TGA.back && TGA.back(() => { $("app").hidden = true; $("intro").hidden = false; TGA.backHide(); });
}
function resizeHud() { hud.width = video.clientWidth || window.innerWidth; hud.height = video.clientHeight || window.innerHeight; }
window.addEventListener("resize", resizeHud);
window.addEventListener("waink:viewport", resizeHud);

function mapBox(b) {
  const s = Math.max(hud.width / video.videoWidth, hud.height / video.videoHeight);
  const ox = (hud.width - video.videoWidth * s) / 2, oy = (hud.height - video.videoHeight * s) / 2;
  return { x: b[0] * s + ox, y: b[1] * s + oy, w: b[2] * s, h: b[3] * s };
}
function drawHud() {
  ctx.clearRect(0, 0, hud.width, hud.height);
  if (!box || !video.videoWidth) return;
  const { x, y, w, h } = mapBox(box.bbox), c = Math.min(w, h) * 0.22;
  ctx.strokeStyle = "#21e6ff"; ctx.lineWidth = 3; ctx.shadowColor = "#21e6ff"; ctx.shadowBlur = 12;
  const corner = (px, py, dx, dy) => { ctx.beginPath(); ctx.moveTo(px + dx * c, py); ctx.lineTo(px, py); ctx.lineTo(px, py + dy * c); ctx.stroke(); };
  corner(x, y, 1, 1); corner(x + w, y, -1, 1); corner(x, y + h, 1, -1); corner(x + w, y + h, -1, -1);
  const sy = y + (performance.now() / 900 % 1) * h;
  ctx.strokeStyle = "#ff2e88"; ctx.shadowColor = "#ff2e88"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x, sy); ctx.lineTo(x + w, sy); ctx.stroke(); ctx.shadowBlur = 0;
}

/* ---------- цикл сканирования ---------- */
async function loop(ts) {
  if (!running) return;
  requestAnimationFrame(loop); drawHud();
  if (busy || ts - lastDet < CFG.detMs || !video.videoWidth) return;
  busy = true; lastDet = ts;
  try {
    const preds = await detector.detect(video, 5);
    const cars = preds.filter(p => ["car", "truck", "bus"].includes(p.class) && p.score > CFG.detScore);
    if (!cars.length) { box = null; carSince = 0; ema = null; stable = 0; setStatus("НАВЕДИ КАМЕРУ НА АВТОМОБИЛЬ", 0); }
    else {
      box = cars.sort((a, b) => b.bbox[2] * b.bbox[3] - a.bbox[2] * a.bbox[3])[0];
      if (!carSince) carSince = ts;
      if (classifier) await classify();
      else {
        setStatus("АВТО В КАДРЕ · DEMO-СКАН", Math.min(1, (ts - carSince) / CFG.demoMs));
        if (ts - carSince > CFG.demoMs) { drawCrop(video, video.videoWidth, video.videoHeight); lockResult(Math.floor(Math.random() * labels.length), 0.99, true); }
      }
    }
  } catch (e) { console.warn(e); }
  busy = false;
}
function drawCrop(src, vw, vh) {
  let [x, y, w, h] = box.bbox; const px = w * 0.06, py = h * 0.06;
  x = Math.max(0, x - px); y = Math.max(0, y - py);
  w = Math.min(vw - x, w + 2 * px); h = Math.min(vh - y, h + 2 * py);
  cctx.drawImage(src, x, y, w, h, 0, 0, CFG.size, CFG.size);
}
async function classify() {
  drawCrop(video, video.videoWidth, video.videoHeight);
  const t = tf.browser.fromPixels(crop).toFloat().expandDims(0);
  const out = classifier.predict(t); const probs = await out.data();
  t.dispose(); out.dispose();
  ema = ema ? ema.map((v, i) => v * (1 - CFG.ema) + probs[i] * CFG.ema) : Array.from(probs);
  let top = 0; for (let i = 1; i < ema.length; i++) if (ema[i] > ema[top]) top = i;
  stable = (top === bestIdx && ema[top] > CFG.lockConf) ? stable + 1 : 0; bestIdx = top;
  setStatus(stable ? "СКАНИРОВАНИЕ…" : "АНАЛИЗ СИЛУЭТА…", ema[top]); showCandidates();
  if (stable >= CFG.lockFrames) lockResult(top, ema[top], false);
}
function setStatus(t, c) { $("statusText").textContent = t; $("confBar").style.width = Math.round(c * 100) + "%"; }
function showCandidates() {
  if (!ema) { $("cands").textContent = ""; return; }
  const idx = ema.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  $("cands").innerHTML = idx.map(([v, i]) => { const p = parseLabel(labels[i]); return "<span>" + (p.model ? p.make + " " + p.model : p.make) + " <b>" + Math.round(v * 100) + "%</b></span>"; }).join("");
}

/* ---------- карточка результата ---------- */
function baseSpecs(row, p) {
  return [["Годы выпуска", row[1]], ["Двигатель", row[2]], ["Мощность", row[3] ? row[3] + " л.с." : null],
    ["0–100 км/ч", row[4] ? row[4] + " с" : null], ["Макс. скорость", row[5] ? row[5] + " км/ч" : null],
    ["Привод", row[6]], ["КПП", row[7]], ["Кузов", BODY_RU[p.body] || p.body]];
}
function lockResult(idx, conf, demo) {
  running = false;
  const label = labels[idx], row = rowFor(label), p = parseLabel(label);
  const exact = ROW_BY_LABEL.has(label), matched = row.length > 1;
  current = {
    label, demo,
    make: p.model ? p.make : "РАСПОЗНАНО",
    model: p.model || p.make,
    sub: [BODY_RU[p.body] || p.body, p.year ? "модельный год " + p.year : null].filter(Boolean).join(" · "),
    confLabel: demo ? "DEMO" : Math.round(conf * 100) + "%",
    specs: baseSpecs(row, p),
    alt: demo ? "Демо-режим: обучи модель (training/train_merged.py) для реального распознавания."
      : matched && !exact ? "ТТХ подобраны по близкой модели из базы — возможны отличия."
        : !matched ? "Этой модели нет в базе ТТХ — показаны только данные распознавания." : ""
  };
  renderCard();
  $("card").hidden = false;
  beep(); TGA.notify && TGA.notify("success");
  if (TGA.active) { TGA.main("СКАНИРОВАТЬ ЕЩЁ", rescan); TGA.back(rescan); }
}
function renderCard() {
  const c = current; if (!c) return;
  $("thumb").src = crop.toDataURL("image/jpeg", 0.7);
  $("cMake").textContent = c.make.toUpperCase();
  $("cModel").textContent = c.model;
  $("cSub").textContent = c.sub || "—";
  $("cConf").textContent = c.confLabel;
  $("cSpecs").innerHTML = c.specs.map(([k, v]) => "<div><span>" + k + "</span><b>" + (v || "н/д") + "</b></div>").join("");
  $("cAlt").textContent = c.alt || "";
  const chip = $("srcChip");
  chip.textContent = c.demo ? "DEMO" : "ЛОКАЛЬНАЯ МОДЕЛЬ";
  chip.className = "srcChip " + (c.demo ? "local" : "neural");
}
function resetScan() { ema = null; stable = 0; bestIdx = -1; carSince = 0; box = null; $("cands").textContent = ""; setStatus("НАВЕДИ КАМЕРУ НА АВТОМОБИЛЬ", 0); }
function rescan() {
  $("card").hidden = true; resetScan();
  TGA.mainHide && TGA.mainHide(); TGA.backHide && TGA.backHide();
  if (!stream) { $("app").hidden = true; $("intro").hidden = false; return; }
  running = true; requestAnimationFrame(loop);
}

/* ---------- гараж (localStorage + Telegram CloudStorage) ---------- */
function garage() { try { return JSON.parse(localStorage.getItem(GKEY) || "[]"); } catch (e) { return []; } }
function persist(g) { localStorage.setItem(GKEY, JSON.stringify(g.slice(0, 24))); }
async function syncGarageFromCloud() {
  if (!TGA.active || !TGA.cloudGet) return;
  const cloud = await TGA.cloudGet("garage");
  if (!Array.isArray(cloud)) return;
  const local = garage(), seen = new Set(local.map(c => c.label)); let changed = false;
  for (const c of cloud) if (c && c.label && !seen.has(c.label)) { local.push({ label: c.label, t: c.t || Date.now(), thumb: null }); changed = true; }
  if (changed) { local.sort((a, b) => b.t - a.t); persist(local); renderGarage(); }
  $("syncBadge").textContent = "синхронизировано с Telegram";
}
async function pushGarageToCloud() {
  if (!TGA.active || !TGA.cloudSet) return;
  const ok = await TGA.cloudSet("garage", garage().map(c => ({ label: c.label, t: c.t })));
  $("syncBadge").textContent = ok ? "синхронизировано с Telegram" : "локально";
}
function saveCar(label, thumb) {
  const g = garage();
  if (g.some(c => c.label === label)) return toast("Уже в гараже");
  g.unshift({ label, thumb, t: Date.now() });
  persist(g); renderGarage(); pushGarageToCloud();
  TGA.notify && TGA.notify("success"); toast("Добавлено в гараж");
}
function renderGarage() {
  const g = garage(); $("gcount").textContent = g.length;
  $("glist").innerHTML = g.map(c => {
    const p = parseLabel(c.label);
    const img = c.thumb ? "<img src='" + c.thumb + "'>" : "<div class='gph'>🚗</div>";
    return "<div class='gitem'>" + img + "<div><b>" + (p.model ? p.make + " " + p.model : p.make) + "</b><span>" + (p.year || "") + "</span></div></div>";
  }).join("") || "<p class='empty'>Гараж пуст. Сканируй тачки.</p>";
}
function openGarage() { renderGarage(); $("garage").hidden = false; TGA.select && TGA.select(); if (TGA.active) TGA.back(closeGarage); }
function closeGarage() { $("garage").hidden = true; TGA.backHide && TGA.backHide(); if (current && !$("card").hidden) TGA.back(rescan); }

/* ---------- поделиться / звук ---------- */
function shareResult() {
  if (!current) return;
  const c = current, row = rowFor(c.label), url = location.origin + location.pathname;
  const text = "🚗 WAiNK распознал: " + (c.make === "РАСПОЗНАНО" ? c.model : c.make + " " + c.model) +
    "\n⚡ " + (row[3] ? row[3] + " л.с." : "") + (row[4] ? " · 0–100 за " + row[4] + " с" : "") +
    "\nСканируй свои тачки 👇";
  TGA.impact && TGA.impact("light");
  if (TGA.active && TGA.share(text, url)) return;
  if (navigator.share) navigator.share({ text, url }).catch(() => {});
  else if (navigator.clipboard) navigator.clipboard.writeText(text + "\n" + url).then(() => toast("Скопировано в буфер"));
  else toast("Поделиться недоступно");
}
function beep() {
  if (!soundOn) return;
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "square"; o.frequency.setValueAtTime(880, audio.currentTime);
    o.frequency.exponentialRampToValueAtTime(1760, audio.currentTime + 0.12);
    g.gain.setValueAtTime(0.06, audio.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.25);
    o.connect(g); g.connect(audio.destination); o.start(); o.stop(audio.currentTime + 0.26);
  } catch (e) {}
}
function toggleSound() {
  soundOn = !soundOn; localStorage.setItem("waink_sound", soundOn ? "1" : "0");
  $("soundBtn").textContent = soundOn ? "🔊" : "🔇";
  TGA.select && TGA.select(); if (soundOn) beep();
}

/* ---------- захват кадра и фото ---------- */
function snapFrame() {
  if (!video.videoWidth) return toast("Камера ещё не готова");
  TGA.impact && TGA.impact("medium");
  const c = document.createElement("canvas"); c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0); scanSource(c);
}
async function scanSource(c) {
  running = false;
  const preds = await detector.detect(c, 5);
  const cars = preds.filter(p => ["car", "truck", "bus"].includes(p.class));
  if (!cars.length) { toast("Авто на фото не найдено"); if (stream) { running = true; requestAnimationFrame(loop); } return; }
  box = cars.sort((a, b) => b.bbox[2] * b.bbox[3] - a.bbox[2] * a.bbox[3])[0];
  drawCrop(c, c.width, c.height);
  $("intro").hidden = true; $("app").hidden = false; $("noCam").hidden = true;
  if (!classifier) return lockResult(Math.floor(Math.random() * labels.length), 0.99, true);
  const t = tf.browser.fromPixels(crop).toFloat().expandDims(0);
  const out = classifier.predict(t); const probs = await out.data();
  t.dispose(); out.dispose();
  let top = 0; for (let i = 1; i < probs.length; i++) if (probs[i] > probs[top]) top = i;
  ema = Array.from(probs); lockResult(top, probs[top], false);
}
function scanPhoto(file) {
  const img = new Image();
  img.onload = () => {
    const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
    c.getContext("2d").drawImage(img, 0, 0); URL.revokeObjectURL(img.src); scanSource(c);
  };
  img.src = URL.createObjectURL(file);
}
function toast(msg) { const t = $("toast"); t.textContent = msg; t.hidden = false; clearTimeout(t._h); t._h = setTimeout(() => t.hidden = true, 2600); }

/* ---------- wiring ---------- */
$("startBtn").disabled = true;
$("startBtn").onclick = () => { beep(); startCamera(); };
$("again").onclick = rescan;
$("save").onclick = () => current && saveCar(current.label, $("thumb").src);
$("share").onclick = shareResult;
$("shutter").onclick = snapFrame;
$("soundBtn").onclick = toggleSound;
$("soundBtn").textContent = soundOn ? "🔊" : "🔇";
$("flip").onclick = () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); };
$("garageBtn").onclick = openGarage;
$("gclose").onclick = closeGarage;
$("file").onchange = (e) => { if (e.target.files[0]) scanPhoto(e.target.files[0]); e.target.value = ""; };
["capture", "capture2", "capture3"].forEach(id => {
  const el = $(id);
  if (el) el.onchange = (e) => { if (e.target.files[0]) scanPhoto(e.target.files[0]); e.target.value = ""; };
});
$("garage").addEventListener("click", (e) => { if (e.target === $("garage")) closeGarage(); });
$("card").addEventListener("click", (e) => { if (e.target === $("card")) rescan(); });
if (TGA.canFullscreen && TGA.canFullscreen()) { $("fsBtn").hidden = false; $("fsBtn").onclick = () => { TGA.toggleFullscreen(); TGA.select(); }; }
renderGarage();
boot();