/* WAINK — сканер автомобилей. Чистый статический JS, без сборки. */
const CFG = { detMs: 160, detScore: 0.45, size: 224, ema: 0.35, lockConf: 0.55, lockFrames: 5, demoMs: 2200 };
const $ = (id) => document.getElementById(id);
const video = $("cam"), hud = $("hud"), ctx = hud.getContext("2d");
const crop = document.createElement("canvas"); crop.width = crop.height = CFG.size;
const cctx = crop.getContext("2d", { willReadFrequently: true });

let detector = null, classifier = null, labels = CAR_ROWS.map(r => r[0]);
let stream = null, facing = "environment", running = false, busy = false;
let ema = null, bestIdx = -1, stable = 0, lastDet = 0, carSince = 0, box = null, audio = null;

/* ---------- разбор метки класса: "Audi R8 Coupe 2012" -> марка/модель/кузов/год ---------- */
function parseLabel(label) {
  let s = label.trim(), body = null;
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

/* ---------- загрузка нейросетей ---------- */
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
      : "DEMO-режим: своя модель не найдена (см. README, раздел «Обучение»).";
    $("startBtn").disabled = false;
  } catch (e) { $("bootStatus").textContent = "Ошибка загрузки сетей: " + e.message; }
}

/* ---------- камера ---------- */
async function startCamera() {
  running = false; // гасим предыдущий цикл, чтобы не плодить requestAnimationFrame
  if (!navigator.mediaDevices) return toast("Камера доступна только по HTTPS");
  try {
    if (stream) stream.getTracks().forEach(t => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } }
    });
    video.srcObject = stream;
    await video.play();
    $("intro").hidden = true; $("app").hidden = false;
    resizeHud(); resetScan(); running = true;
    requestAnimationFrame(loop);
  } catch (e) { toast("Нет доступа к камере: " + e.name); }
}
function resizeHud() { hud.width = video.clientWidth; hud.height = video.clientHeight; }
window.addEventListener("resize", resizeHud);

function mapBox(b) {
  const s = Math.max(hud.width / video.videoWidth, hud.height / video.videoHeight);
  const ox = (hud.width - video.videoWidth * s) / 2, oy = (hud.height - video.videoHeight * s) / 2;
  return { x: b[0] * s + ox, y: b[1] * s + oy, w: b[2] * s, h: b[3] * s };
}

/* ---------- HUD ---------- */
function drawHud() {
  ctx.clearRect(0, 0, hud.width, hud.height);
  if (!box) return;
  const { x, y, w, h } = mapBox(box.bbox), c = Math.min(w, h) * 0.22;
  ctx.strokeStyle = "#21e6ff"; ctx.lineWidth = 3; ctx.shadowColor = "#21e6ff"; ctx.shadowBlur = 12;
  const corner = (px, py, dx, dy) => {
    ctx.beginPath(); ctx.moveTo(px + dx * c, py); ctx.lineTo(px, py); ctx.lineTo(px, py + dy * c); ctx.stroke();
  };
  corner(x, y, 1, 1); corner(x + w, y, -1, 1); corner(x, y + h, 1, -1); corner(x + w, y + h, -1, -1);
  const sy = y + (performance.now() / 900 % 1) * h;
  ctx.strokeStyle = "#ff2e88"; ctx.shadowColor = "#ff2e88"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x, sy); ctx.lineTo(x + w, sy); ctx.stroke();
  ctx.shadowBlur = 0;
}

/* ---------- главный цикл ---------- */
async function loop(ts) {
  if (!running) return;
  requestAnimationFrame(loop);
  drawHud();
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
        if (ts - carSince > CFG.demoMs) {
          drawCrop(video, video.videoWidth, video.videoHeight);
          lockResult(Math.floor(Math.random() * labels.length), 0.99, true);
        }
      }
    }
  } catch (e) { console.warn(e); }
  busy = false;
}

/* ---------- классификация кадра ---------- */
function drawCrop(src, vw, vh) {
  let [x, y, w, h] = box.bbox;
  const px = w * 0.06, py = h * 0.06;
  x = Math.max(0, x - px); y = Math.max(0, y - py);
  w = Math.min(vw - x, w + 2 * px); h = Math.min(vh - y, h + 2 * py);
  cctx.drawImage(src, x, y, w, h, 0, 0, CFG.size, CFG.size);
}

async function classify() {
  drawCrop(video, video.videoWidth, video.videoHeight);
  const t = tf.browser.fromPixels(crop).toFloat().expandDims(0); // 0..255, EfficientNet нормализует сам
  const out = classifier.predict(t);
  const probs = await out.data();
  t.dispose(); out.dispose();
  ema = ema ? ema.map((v, i) => v * (1 - CFG.ema) + probs[i] * CFG.ema) : Array.from(probs);
  let top = 0; for (let i = 1; i < ema.length; i++) if (ema[i] > ema[top]) top = i;
  stable = (top === bestIdx && ema[top] > CFG.lockConf) ? stable + 1 : 0;
  bestIdx = top;
  setStatus(stable ? "СКАНИРОВАНИЕ…" : "АНАЛИЗ СИЛУЭТА…", ema[top]);
  showCandidates();
  if (stable >= CFG.lockFrames) lockResult(top, ema[top], false);
}

function setStatus(text, conf) {
  $("statusText").textContent = text;
  $("confBar").style.width = Math.round(conf * 100) + "%";
}
function showCandidates() {
  if (!ema) { $("cands").textContent = ""; return; }
  const idx = ema.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  $("cands").innerHTML = idx.map(([v, i]) => {
    const p = parseLabel(labels[i]);
    return "<span>" + p.make + " " + p.model + " <b>" + Math.round(v * 100) + "%</b></span>";
  }).join("");
}

/* ---------- карточка результата ---------- */
function lockResult(idx, conf, demo) {
  running = false;
  const row = CAR_ROWS[idx] || [labels[idx]], p = parseLabel(labels[idx]);
  $("thumb").src = crop.toDataURL("image/jpeg", 0.7);
  $("cMake").textContent = p.make.toUpperCase();
  $("cModel").textContent = p.model;
  $("cSub").textContent = [BODY_RU[p.body] || p.body, p.year ? "модельный год " + p.year : null].filter(Boolean).join(" · ");
  $("cConf").textContent = demo ? "DEMO" : Math.round(conf * 100) + "%";
  const spec = [["Годы выпуска", row[1]], ["Двигатель", row[2]], ["Мощность", row[3] ? row[3] + " л.с." : null],
    ["0–100 км/ч", row[4] ? row[4] + " с" : null], ["Макс. скорость", row[5] ? row[5] + " км/ч" : null],
    ["Привод", row[6]], ["КПП", row[7]], ["Кузов", BODY_RU[p.body] || p.body]];
  $("cSpecs").innerHTML = spec.map(([k, v]) =>
    "<div><span>" + k + "</span><b>" + (v || "н/д") + "</b></div>").join("");
  $("cAlt").textContent = demo ? "Демо-результат: обучи свою модель (training/train.py), чтобы распознавать реально." : "";
  $("card").hidden = false;
  $("save").onclick = () => saveCar(labels[idx], $("thumb").src);
  beep(); if (navigator.vibrate) navigator.vibrate(60);
}
function resetScan() { ema = null; stable = 0; bestIdx = -1; carSince = 0; box = null; $("cands").textContent = ""; setStatus("НАВЕДИ КАМЕРУ НА АВТОМОБИЛЬ", 0); }
function rescan() {
  $("card").hidden = true; resetScan();
  if (!stream) { $("app").hidden = true; $("intro").hidden = false; return; }
  running = true; requestAnimationFrame(loop);
}

/* ---------- гараж ---------- */
function garage() { try { return JSON.parse(localStorage.getItem("waink_garage") || "[]"); } catch (e) { return []; } }
function saveCar(label, thumb) {
  const g = garage();
  if (g.some(c => c.label === label)) return toast("Уже в гараже");
  g.unshift({ label, thumb, t: Date.now() });
  localStorage.setItem("waink_garage", JSON.stringify(g.slice(0, 24)));
  renderGarage(); toast("Добавлено в гараж");
}
function renderGarage() {
  const g = garage();
  $("gcount").textContent = g.length;
  $("glist").innerHTML = g.map(c => {
    const p = parseLabel(c.label);
    return "<div class='gitem'><img src='" + c.thumb + "'><div><b>" + p.make + " " + p.model +
      "</b><span>" + (p.year || "") + "</span></div></div>";
  }).join("") || "<p class='empty'>Гараж пуст. Сканируй тачки.</p>";
}

/* ---------- прочее ---------- */
function toast(msg) { const t = $("toast"); t.textContent = msg; t.hidden = false; setTimeout(() => t.hidden = true, 2600); }
function beep() {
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
async function scanPhoto(file) {
  running = false;
  const img = new Image();
  img.onload = async () => {
    const c = document.createElement("canvas");
    c.width = img.width; c.height = img.height;
    c.getContext("2d").drawImage(img, 0, 0);
    const preds = await detector.detect(c, 5);
    const cars = preds.filter(p => ["car", "truck", "bus"].includes(p.class));
    if (!cars.length) return toast("Авто на фото не найдено");
    box = cars.sort((a, b) => b.bbox[2] * b.bbox[3] - a.bbox[2] * a.bbox[3])[0];
    drawCrop(c, c.width, c.height);
    $("intro").hidden = true; $("app").hidden = false;
    if (!classifier) return lockResult(Math.floor(Math.random() * labels.length), 0.99, true);
    const t = tf.browser.fromPixels(crop).toFloat().expandDims(0);
    const out = classifier.predict(t); const probs = await out.data();
    t.dispose(); out.dispose();
    let top = 0; for (let i = 1; i < probs.length; i++) if (probs[i] > probs[top]) top = i;
    ema = Array.from(probs); lockResult(top, probs[top], false);
  };
  img.src = URL.createObjectURL(file);
}

$("startBtn").disabled = true;
$("startBtn").onclick = () => { beep(); startCamera(); };
$("again").onclick = rescan;
$("flip").onclick = () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); };
$("garageBtn").onclick = () => { renderGarage(); $("garage").hidden = false; };
$("gclose").onclick = () => $("garage").hidden = true;
$("file").onchange = (e) => e.target.files[0] && scanPhoto(e.target.files[0]);
$("garage").addEventListener("click", (e) => { if (e.target === $("garage")) $("garage").hidden = true; });
$("card").addEventListener("click", (e) => { if (e.target === $("card")) rescan(); });
renderGarage();
boot();
