/* WAiNK · Telegram Mini App bridge. Вне Telegram — все методы no-op. */
(function () {
  const tg = window.Telegram && window.Telegram.WebApp;
  const active = !!(tg && tg.initData);
  const ver = (v) => active && tg.isVersionAtLeast && tg.isVersionAtLeast(v);
  const api = { active, tg };
  window.TGApp = api;

  /* ---- haptics ---- */
  api.impact = (s) => { try { if (ver("6.1")) tg.HapticFeedback.impactOccurred(s || "light"); } catch (e) {} };
  api.notify = (t) => { try { if (ver("6.1")) tg.HapticFeedback.notificationOccurred(t); } catch (e) {} };
  api.select = () => { try { if (ver("6.1")) tg.HapticFeedback.selectionChanged(); } catch (e) {} };

  /* ---- native buttons (один управляемый обработчик на кнопку) ---- */
  let backCb = null, mainCb = null, secCb = null;
  api.back = (cb) => {
    if (!ver("6.1")) return;
    try {
      if (backCb) tg.BackButton.offClick(backCb);
      backCb = cb; tg.BackButton.onClick(cb); tg.BackButton.show();
    } catch (e) {}
  };
  api.backHide = () => { if (!ver("6.1")) return; try { if (backCb) tg.BackButton.offClick(backCb); backCb = null; tg.BackButton.hide(); } catch (e) {} };
  api.main = (text, cb) => {
    if (!ver("6.0")) return;
    try {
      if (mainCb) tg.MainButton.offClick(mainCb);
      mainCb = cb; tg.MainButton.onClick(cb);
      tg.MainButton.setParams({ text, color: "#ff2e88", text_color: "#12000a", is_active: true, is_visible: true });
    } catch (e) {}
  };
  api.mainHide = () => { if (!ver("6.0")) return; try { if (mainCb) tg.MainButton.offClick(mainCb); mainCb = null; tg.MainButton.hide(); } catch (e) {} };
  api.secondary = (text, cb) => {
    if (!ver("7.10")) return;
    try {
      if (secCb) tg.SecondaryButton.offClick(secCb);
      secCb = cb; tg.SecondaryButton.onClick(cb);
      tg.SecondaryButton.setParams({ text, color: "#1a0f2e", text_color: "#21e6ff", is_active: true, is_visible: true, has_shine_effect: true });
    } catch (e) {}
  };
  api.secondaryHide = () => { if (!ver("7.10")) return; try { if (secCb) tg.SecondaryButton.offClick(secCb); secCb = null; tg.SecondaryButton.hide(); } catch (e) {} };
  api.hasSecondary = () => ver("7.10");

  /* ---- CloudStorage (гараж между устройствами) ---- */
  api.cloudGet = (key) => new Promise((res) => {
    if (!ver("6.9")) return res(null);
    try { tg.CloudStorage.getItem(key, (err, val) => { if (err || !val) return res(null); try { res(JSON.parse(val)); } catch (e) { res(null); } }); }
    catch (e) { res(null); }
  });
  api.cloudSet = (key, val) => new Promise((res) => {
    if (!ver("6.9")) return res(false);
    try { tg.CloudStorage.setItem(key, JSON.stringify(val), (err) => res(!err)); } catch (e) { res(false); }
  });

  /* ---- share в чат ---- */
  api.share = (text, url) => {
    if (!active) return false;
    try { tg.openTelegramLink("https://t.me/share/url?url=" + encodeURIComponent(url) + "&text=" + encodeURIComponent(text)); return true; }
    catch (e) { return false; }
  };

  /* ---- viewport / safe area / fullscreen ---- */
  function applyViewport() {
    if (!active) return;
    const r = document.documentElement.style;
    const h = tg.viewportStableHeight || tg.viewportHeight || window.innerHeight;
    r.setProperty("--tg-vh", h + "px");
    const sa = tg.contentSafeAreaInsets || tg.safeAreaInsets || { top: 0, bottom: 0, left: 0, right: 0 };
    r.setProperty("--tg-safe-top", (sa.top || 0) + "px");
    r.setProperty("--tg-safe-bottom", (sa.bottom || 0) + "px");
    r.setProperty("--tg-safe-left", (sa.left || 0) + "px");
    r.setProperty("--tg-safe-right", (sa.right || 0) + "px");
    document.body.classList.toggle("tg-fullscreen", !!tg.isFullscreen);
    window.dispatchEvent(new Event("waink:viewport"));
  }
  api.applyViewport = applyViewport;
  api.canFullscreen = () => ver("8.0");
  api.toggleFullscreen = () => {
    if (!ver("8.0")) return;
    try { tg.isFullscreen ? tg.exitFullscreen() : tg.requestFullscreen(); } catch (e) {}
  };

  /* ---- init ---- */
  if (active) {
    document.body.classList.add("in-tg");
    try { tg.ready(); tg.expand(); } catch (e) {}
    try { if (ver("7.7")) tg.disableVerticalSwipes(); } catch (e) {}
    try { tg.setHeaderColor("#0b0713"); tg.setBackgroundColor("#0b0713"); } catch (e) {}
    try { if (ver("7.10")) tg.setBottomBarColor("#0b0713"); } catch (e) {}
    applyViewport();
    try {
      tg.onEvent("viewportChanged", applyViewport);
      tg.onEvent("fullscreenChanged", applyViewport);
      tg.onEvent("safeAreaChanged", applyViewport);
      tg.onEvent("contentSafeAreaChanged", applyViewport);
    } catch (e) {}
  }
})();
