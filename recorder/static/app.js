// Shared helpers for the HexEdge Board Recorder UI (plain JS, no build step).
"use strict";

const NAV = [
  ["index.html", "Home"], ["record.html", "Record"], ["sessions.html", "Sessions"],
  ["calibrate.html", "Calibrate"], ["review.html", "Review"], ["inspect.html", "Inspect"], ["label.html", "Label"], ["monitor.html", "Monitor"],
];

const LEGAL = "HexEdge Board Recorder isn't endorsed by Riot Games and doesn't reflect the views or opinions " +
  "of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, " +
  "and all associated properties are trademarks or registered trademarks of Riot Games, Inc.";

function renderChrome(active) {
  const header = document.createElement("header");
  const brand = document.createElement("span");
  brand.className = "brand";
  brand.textContent = "HexEdge Board Recorder";
  const nav = document.createElement("nav");
  for (const [href, label] of NAV) {
    if (href) {
      const a = document.createElement("a");
      a.href = "/static/" + href;
      a.textContent = label;
      if (href === active) a.className = "active";
      nav.appendChild(a);
    } else {
      const s = document.createElement("span");
      s.className = "soon";
      s.title = "Comes in a later milestone";
      s.textContent = label;
      nav.appendChild(s);
    }
  }
  header.append(brand, nav);
  document.body.prepend(header);
  fetch("/api/health").then(r => r.json()).then(h => {
    if (!h.restart_needed) return;
    const b = document.createElement("div");
    b.className = "err";
    b.style.cssText = "margin:.75rem 1.25rem;font-weight:600";
    b.textContent = "The recorder was updated after this app started. Restart it (Ctrl+C in its window, then start it again) " +
                    "before saving anything; an outdated app can lose data.";
    header.after(b);
  }).catch(() => {});
  const footer = document.createElement("footer");
  footer.textContent = "Local only: recordings never leave this computer. " + LEGAL;
  document.body.appendChild(footer);
}

async function api(path, opts = {}) {
  const method = (opts.method || "GET").toUpperCase();
  const headers = Object.assign({}, opts.headers || {});
  if (method !== "GET") headers["X-HexEdge"] = "1";   // required for state-changing calls
  const res = await fetch(path, Object.assign({}, opts, { method, headers }));
  let body = null;
  try { body = await res.json(); } catch (_) { /* empty */ }
  if (!res.ok) throw new Error((body && body.detail) || res.statusText);
  return body;
}

function connectStatus(onStatus, onState, path = "/ws/status") {
  let ws, timer;
  const open = () => {
    ws = new WebSocket(`ws://${location.host}${path}`);
    ws.onopen = () => onState && onState(true);
    ws.onmessage = (e) => onStatus(JSON.parse(e.data));
    ws.onclose = () => { onState && onState(false); clearTimeout(timer); timer = setTimeout(open, 1000); };
    ws.onerror = () => ws.close();
  };
  open();
}

function fmtDuration(s) {
  if (s == null) return "–";
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(sec).padStart(2, "0");
}

// Pages that list games call this so a game analysed after Stop shows up without reloading.
// ``kind``: "units" (Label page) or "export" (Review page). ``onNew(ids)`` runs when games become ready.
function watchSessions(kind, onNew, intervalMs = 8000) {
  let known = null;
  const banner = document.createElement("div");
  banner.className = "warn";
  banner.style.cssText = "position:fixed;right:1rem;bottom:1rem;z-index:50;max-width:30rem;display:none;box-shadow:0 2px 10px rgba(0,0,0,.25)";
  document.body.appendChild(banner);
  const show = (text, ms) => {
    banner.textContent = text; banner.style.display = "";
    clearTimeout(banner._t);
    if (ms) banner._t = setTimeout(() => { banner.style.display = "none"; }, ms);
  };
  async function tick() {
    try {
      const d = await (await fetch("/api/sessions/digest")).json();
      const ready = new Set(d.sessions.filter(s => s[kind] && !s.recording).map(s => s.id));
      if (known !== null) {
        const fresh = [...ready].filter(id => !known.has(id));
        if (fresh.length) {
          show(`New game ready: ${fresh.join(", ")}. It's included now.`, 15000);
          try { await onNew(fresh); } catch (e) { /* the page shows its own errors */ }
        } else if (d.analysis && d.analysis.state === "running") {
          show(`Analysing ${d.analysis.session} (${d.analysis.stage || "starting"}): it appears here when it's done.`);
        } else if (banner.textContent.startsWith("Analysing")) {
          banner.style.display = "none";
        }
      }
      known = ready;
    } catch (e) { /* the recorder may be restarting */ }
    setTimeout(tick, intervalMs);
  }
  tick();
}

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of children) e.append(c instanceof Node ? c : document.createTextNode(c ?? ""));
  return e;
}
