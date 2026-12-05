"use strict";
// HexEdge Coach dashboard: Live (websocket /ws/coach, polling fallback) or Replay (/api/replay).
// Interactive parts: comp picker + lock (POST /api/target), 3-star planner watch list (POST /api/watch),
// variation level/tabs, lobby rows, collapsible cards, theme. UI state lives in localStorage (best effort).

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 0) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const num = (x, d = 1) => (x == null ? "–" : Number(x).toFixed(d));
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const HDR = { "Content-Type": "application/json", "X-HexEdge-Coach": "1" };
const VIEW_SCHEMA = 9;   // bump together with engine.VIEW_SCHEMA when the view's shape changes

function loadUi() {
  const d = { collapsed: {}, compTab: "options", mtOpen: {}, varLevel: null, pickFilter: "fit", expanded: {}, theme: "auto",
              replayTarget: null, replayWatch: [], mainTab: "coach", enemySort: "position", showDead: false };
  try { return Object.assign(d, JSON.parse(localStorage.getItem("coach-ui") || "{}")); } catch (e) { return d; }
}
const ui = loadUi();
function saveUi() { try { localStorage.setItem("coach-ui", JSON.stringify(ui)); } catch (e) { /* storage blocked */ } }

let mode = "live";
let ws = null, pollTimer = null, replayTimer = null;
let marks = [];
let sessionsLoaded = false;
let last = null;
let pickerOpen = false;

// ---------------------------------------------------------------- unit tiles, items, traits
function costCls(c) { return c == null ? "unk" : "c" + (c >= 7 ? 7 : c); }
function initials(n) { return esc((n || "?").replace(/[^A-Za-z ]/g, "").split(" ").map((w) => w[0]).join("").slice(0, 2) || "?"); }
const iconUrl = (kind, id) => `/static/icons/${kind ? kind + "/" : ""}${encodeURIComponent(String(id).toLowerCase())}.png`;
const itemName = (it) => (it && typeof it === "object" ? it.name : it) || "";
function itemIcon(it, cls = "") {
  const id = it && typeof it === "object" ? it.id : null, name = itemName(it);
  return id ? `<img class="itm ${cls}" src="${iconUrl("items", id)}" alt="${esc(name)}" title="${esc(name)}" loading="lazy" onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'itm txt',title:this.alt,textContent:this.alt.slice(0,2)}))">`
    : `<span class="itm txt" title="${esc(name)}">${esc(name.slice(0, 2))}</span>`;
}
// an augment's tier picture (stored under static/icons/augments); the tier colours its frame
function augIcon(a, cls = "") {
  const tier = (a.tier || "").toLowerCase();
  const fb = `<span class="aug txt ${tier} ${cls}" title="${esc(a.name)}">${esc((a.name || "?").slice(0, 2))}</span>`;
  return a.icon ? `<img class="aug ${tier} ${cls}" src="/static/icons/augments/${encodeURIComponent(a.icon)}" alt="${esc(a.name)}" title="${esc(a.name)}" loading="lazy" onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'aug txt ${tier}',title:this.alt,textContent:this.alt.slice(0,2)}))">` : fb;
}
function traitChip(t) {
  return `<span class="tr s-${esc(t.style)}" title="${esc(t.name)} ${t.count}"><img src="${iconUrl("traits", t.id)}" alt="" loading="lazy" onerror="this.remove()"><b>${t.count}</b></span>`;
}
// a champion portrait; opts: star, own (a green check: you hold it), name (caption), items (icons below)
function tile(u, size = "", opts = {}) {
  const id = u.id, name = u.unit || u.name || u.top || "?", cost = u.cost;
  const star = opts.star ?? u.star ?? u.have_star;
  const own = opts.own ?? false;
  const cls = ["u", size, costCls(cost), own ? "own" : ""].join(" ");
  const its = (u.items || []).filter((i) => itemName(i));
  const title = `${name}${cost ? ` · ${cost}-cost` : ""}${star ? ` · ${star}★` : ""}${own ? " · you hold it" : ""}${its.length ? ` · ${its.map(itemName).join(", ")}` : ""}`;
  const pic = `<span class="${cls}" title="${esc(title)}"><span class="ini">${initials(name)}</span>` +
    (id ? `<img src="${iconUrl("", id)}" alt="" loading="lazy" onerror="this.remove()">` : "") +
    (star && star > 1 ? `<span class="st">${"★".repeat(Math.min(star, 4))}</span>` : "") +
    (own ? `<span class="ok" aria-label="you hold it">✓</span>` : "") +
    (cost ? `<span class="cost">${cost}</span>` : "") + `</span>`;
  if (!opts.name && !opts.items) {
    return its.length && !opts.bare ? `<span class="uw">${pic}<span class="its">${its.slice(0, 3).map((i) => itemIcon(i)).join("")}</span></span>` : pic;
  }
  return `<figure class="uf ${size}">${pic}<span class="its">${its.slice(0, 3).map((i) => itemIcon(i)).join("")}</span>` +
    (opts.name ? `<figcaption>${esc(name)}</figcaption>` : "") + `</figure>`;
}

// ---------------------------------------------------------------- scout reminder (2026-11-30)
// The recorder reads the HUD round timer. When a planning countdown starts, its record carries ends_wall (when it
// reaches 0) and lead_s (set only when the round gets a reminder). The banner is scheduled from that on this
// page's own clock, so it shows at ends - lead_s, the moment the recorder's chime plays; the recorder's "scout"
// record (same ends_wall) covers a page that missed the planning record. A combat record or the end hides it.
const scout = { key: null, ends: 0, lead: 10, showAt: 0, timer: null, dismissed: null, title: document.title };
function onClock(c) {
  if (!c) return;
  const ends = Date.parse(c.ends_wall);
  if (c.round_phase !== "planning" || !Number.isFinite(ends)) { hideScout(); scout.key = null; return; }
  if (c.lead_s == null) return;                                // a round without a reminder (carousel, too short)
  if (ends <= Date.now()) return;                              // an old record (page opened later)
  const key = `${c.session_id || ""}|${c.stage || ""}|${Math.round(ends / 1000)}`;
  if (key === scout.key) return;                               // this countdown is already scheduled
  scout.key = key; scout.ends = ends; scout.lead = c.lead_s; scout.showAt = ends - c.lead_s * 1000;
  $("scout-stage").textContent = c.stage ? `before ${c.stage}'s fight` : "before the fight";
  clearInterval(scout.timer);
  scout.timer = setInterval(scoutTick, 100);
  scoutTick();
}
function scoutTick() {
  const now = Date.now();
  if (now >= scout.ends) { hideScout(); return; }
  if (now < scout.showAt || scout.dismissed === scout.key) return;
  const left = Math.ceil((scout.ends - now) / 1000);
  const el = $("scout-alert");
  if (el.classList.contains("hidden")) {
    const top = document.querySelector("header.top");      // the bar wraps to two lines at half screen
    el.style.top = `${Math.round((top ? top.getBoundingClientRect().bottom : 56) + 14)}px`;
    el.classList.remove("hidden");
    document.body.classList.add("scouting");
  }
  $("scout-left").textContent = left;
  document.title = (left % 2 ? "⚑ SCOUT " : "⚐ SCOUT ") + left + " s";
}
function hideScout() {
  clearInterval(scout.timer);
  scout.timer = null;
  $("scout-alert").classList.add("hidden");
  document.body.classList.remove("scouting");
  document.title = scout.title;
}

// ---------------------------------------------------------------- mode
function setMode(m) {
  mode = m;
  $("mode-live").classList.toggle("on", m === "live");
  $("mode-replay").classList.toggle("on", m === "replay");
  $("replay-bar").classList.toggle("hidden", m !== "replay");
  try { localStorage.setItem("coach-mode", m); } catch (e) { /* ignore */ }
  if (m === "live") { startLive(); } else { stopLive(); hideScout(); scout.key = null; loadSessions(); }
}
function startLive() {
  stopLive();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  try {
    ws = new WebSocket(`${proto}://${location.host}/ws/coach`);
    ws.onmessage = (ev) => {
      if (mode !== "live") return;
      const msg = JSON.parse(ev.data);
      if (msg.type === "clock") onClock(msg); else render(msg);
    };
    ws.onclose = () => { ws = null; if (mode === "live") pollTimer = setTimeout(poll, 1500); };
  } catch (e) { poll(); }
}
function stopLive() {
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  clearTimeout(pollTimer);
}
async function poll() {
  if (mode !== "live") return;
  try {
    const v = await (await fetch("/api/state")).json();
    render(v);
    if (v.clock) onClock(v.clock);
  } catch (e) { status(false, "coach server not reachable"); }
  if (!ws) startLive();
}
async function loadSessions() {
  if (sessionsLoaded) return requestReplay();
  try {
    const rows = await (await fetch("/api/sessions")).json();
    const sel = $("replay-session");
    sel.innerHTML = rows.map((s) => `<option value="${esc(s.id)}">${esc(s.id)}${s.active ? " (recording)" : ""}${s.live_feed ? "" : " (post-game export)"}</option>`).join("");
    let saved = null;
    try { saved = localStorage.getItem("coach-replay-session"); } catch (e) { /* ignore */ }
    if (saved && rows.some((r) => r.id === saved)) sel.value = saved;
    sessionsLoaded = true;
    $("replay-seq").value = 1e9;
    requestReplay();
  } catch (e) { status(false, "can't list recorded games (is the recorder running?)"); }
}
function requestReplay() {
  clearTimeout(replayTimer);
  replayTimer = setTimeout(async () => {
    const sid = $("replay-session").value;
    if (!sid) return;
    try { localStorage.setItem("coach-replay-session", sid); } catch (e) { /* ignore */ }
    const slider = $("replay-seq");
    const seq = Number(slider.value) >= Number(slider.max) && marks.length === 0 ? "" : slider.value;
    const q = new URLSearchParams({ session: sid });
    if (seq !== "") q.set("seq", seq);
    if (ui.replayTarget != null) q.set("target", ui.replayTarget);
    if (ui.replayWatch.length) q.set("watch", ui.replayWatch.join(","));
    const v = await (await fetch(`/api/replay?${q}`)).json();
    if (v.replay) {
      marks = v.replay.stages || [];
      slider.max = v.replay.last_seq;
      slider.value = v.replay.seq;
      $("replay-stage").textContent = `${v.stage || "–"} · record ${v.replay.seq} / ${v.replay.last_seq}`;
    }
    if (mode === "replay") render(v);
  }, 120);
}
function stepStage(dir) {
  const slider = $("replay-seq");
  const cur = Number(slider.value);
  if (!marks.length) return;
  let target;
  if (dir > 0) {
    const nx = marks.find((m) => m.seq > cur);
    const after = nx ? marks.find((m) => m.seq > nx.seq) : null;
    target = nx ? (after ? after.seq - 1 : Number(slider.max)) : Number(slider.max);
  } else {
    const idx = marks.findIndex((m) => m.seq > cur);
    const curStart = (idx === -1 ? marks.length : idx) - 1;
    target = curStart >= 1 ? marks[curStart].seq - 1 : 0;
  }
  slider.value = target;
  requestReplay();
}

// ---------------------------------------------------------------- actions
async function lockComp(id) {
  if (mode === "replay") { ui.replayTarget = id; saveUi(); requestReplay(); return; }
  const r = await fetch("/api/target", { method: "POST", headers: HDR, body: JSON.stringify({ comp_id: id }) });
  if (!r.ok) { const j = await r.json().catch(() => ({})); alert(j.detail || "couldn't lock the comp"); }
  if (!ws) poll();
}
async function watchUnit(id, on) {
  if (mode === "replay") {
    ui.replayWatch = on ? [...new Set([...ui.replayWatch, id])].slice(-6) : ui.replayWatch.filter((u) => u !== id);
    saveUi(); requestReplay(); return;
  }
  await fetch("/api/watch", { method: "POST", headers: HDR, body: JSON.stringify({ unit: id, on }) });
  if (!ws) poll();
}

document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-act]");
  if (!el) return;
  const act = el.dataset.act;
  if (act === "collapse") {
    const card = el.closest(".card");
    const k = card.dataset.card;
    ui.collapsed[k] = !ui.collapsed[k]; saveUi();
    card.classList.toggle("collapsed", !!ui.collapsed[k]);
  } else if (act === "open-picker") { pickerOpen = !pickerOpen; renderPicker(); if (pickerOpen) $("pick-q").focus(); }
  else if (act === "close-picker") { pickerOpen = false; renderPicker(); }
  else if (act === "pick-filter") { ui.pickFilter = el.dataset.f; saveUi(); renderPicker(); }
  else if (act === "lock") { e.stopPropagation(); pickerOpen = false; renderPicker(); lockComp(Number(el.dataset.id)); }
  else if (act === "unlock") { lockComp(null); }
  else if (act === "tab") { ui.compTab = el.dataset.tab; saveUi(); renderComp(last); }
  else if (act === "lv") { ui.varLevel = el.dataset.lv === "early" ? "early" : Number(el.dataset.lv); saveUi(); renderComp(last); }
  else if (act === "mt-toggle") {
    const id = el.dataset.id, sec = el.closest(".mcomp");
    ui.mtOpen = ui.mtOpen || {};
    ui.mtOpen[id] = !(sec && sec.classList.contains("open")); saveUi(); renderComp(last);
  }
  else if (act === "unwatch") { e.stopPropagation(); watchUnit(el.dataset.id, false); }
  else if (act === "s3") {
    e.preventDefault();
    ui.s3open = ui.s3open || {};
    const shut = el.classList.contains("shut");
    ui.s3open[el.dataset.id] = shut; saveUi(); renderStar3(last);
  }
  else if (act === "tab-main") { showTab(el.dataset.tab); }
  else if (act === "enemy-sort") { ui.enemySort = el.dataset.s; saveUi(); renderEnemies(last); }
  else if (act === "enemy-open") {
    ui.eOpen = ui.eOpen || {};
    ui.eOpen[el.dataset.player] = !ui.eOpen[el.dataset.player]; saveUi(); renderEnemies(last);
  }
  else if (act === "enemy-focus") {           // from the Coach tab's callouts: open Enemies at that player
    if (ui.mainTab !== "enemies") showTab("enemies");
    requestAnimationFrame(() => focusEnemy(el.dataset.player));
  }
});

// ---------------------------------------------------------------- render
function status(ok, text, cls) {
  $("dot").className = "dot " + (cls || (ok ? "ok" : "err"));
  $("status-text").textContent = text;
}

function render(v) {
  if (!v) return;
  if (v.error) {
    $("decision").innerHTML = `<div class="err-box">${esc(v.error)}</div>` +
      (v.refreshing ? `<div>Fetching MetaTFT data: ${v.refreshing.done}/${v.refreshing.total ?? "?"}</div>` : "");
    $("card-decision").className = "card decision k-waiting";
    status(false, v.error);
    return;
  }
  last = v;
  const stale = v.schema !== VIEW_SCHEMA;
  $("stale").classList.toggle("hidden", !stale);
  if (stale) $("stale").textContent = "The coach server is running older code than this page, so some parts are missing or wrong. Restart the coach (make coach).";
  const st = v.status || {};
  if (mode === "live") {
    if (!st.connected) status(false, st.error || "recorder not reachable", "err");
    else if (st.recording) status(true, `recording ${v.session_id || ""}`, "rec");
    else status(true, v.session_id ? `idle · last game ${v.session_id}` : "recorder idle");
  } else status(true, `replay ${v.session_id || ""}`);
  for (const [k, on] of Object.entries(ui.collapsed)) {
    const c = document.querySelector(`.card[data-card="${k}"]`);
    if (c) c.classList.toggle("collapsed", !!on);
  }
  // supplemental to the game: nothing the game already shows (your gold, XP, level, streak, stage, board)
  renderMode(v);
  const parts = [renderDecision, renderTimers, renderTempo, renderAugPick, renderItems, renderComp, renderPicker, renderShop, renderStar3,
                 renderEnemies, renderFooter];
  for (const f of parts) {
    try { f(v); } catch (e) { console.error(f.name, e); }
  }
}

const KIND = { all_in: "All in", roll: "Roll", slow_roll: "Slow roll", level: "Level", greed: "Greed", hold: "Hold", waiting: "Waiting" };
function renderDecision(v) {
  const a = v.advice || {};
  $("card-decision").className = "card decision k-" + (a.kind || "none");
  const n = a.numbers || {};
  const chips = [];
  const c = (l, val) => chips.push(`<span class="n"><span class="l">${l}</span><b>${val}</b></span>`);
  if (n.roll_to != null) c("roll to", `~${n.roll_to}`);
  if (n.roll_gold != null) c("spend", `${n.roll_gold}g`);
  if (n.gold_to_level != null) c("to level", `${n.gold_to_level}g`);
  if (n.lives != null) c("lives", n.lives);
  if (n.comp_usual_level != null) c("comp level now", n.comp_usual_level);
  if (n.comp_roll_round) c("comp rolls", `${n.comp_roll_level} @ ${esc(n.comp_roll_round)}`);
  if (n.key_upgrade && n.key_upgrade.gold != null) c(`${esc(n.key_upgrade.unit)} ${n.key_upgrade.star}★`, `~${n.key_upgrade.gold}g`);
  $("decision").innerHTML = `<div class="kind">${a.round ? `For ${esc(a.round)} · next round · ` : ""}${esc(KIND[a.kind] || a.kind || "")}${n.comp ? ` · ${esc(n.comp)}` : ""}</div>
    <div class="title">${esc(a.title || "–")}</div>
    <div class="nums">${chips.join("")}</div>`;
}

const RT = { combat: "PvP", augment: "Augment", carousel: "Carousel", krugs: "Krugs", wolves: "Wolves", raptors: "Raptors",
             boss_stage5: "Boss", "boss_stage6+": "Boss", pve: "PvE" };
function renderTimers(v) {
  const t = v.timers;
  if (!t) {
    $("timers").innerHTML = `<div class="empty">Timers start once your stage and level are read.</div>`;
    $("track").innerHTML = "";
    return;
  }
  const L = t.level, R = t.roll, ap = v.augment_pick;
  const cd = (cls, label, big, now, line, sub) => `<div class="cd ${cls}"><div class="k">${label}</div>
    <div class="big"><b class="${now ? "now" : ""}">${big}</b><span>${line}</span></div>${sub ? `<div class="s">${sub}</div>` : ""}</div>`;
  const lv = L ? cd("", `Level up${L.behind ? ' <span class="tag warm">behind</span>' : ""}`, L.next ? "NEXT" : L.in, L.next,
      `${L.next ? "round" : "rounds"} → <b>lvl ${L.target}</b> · ${esc(L.round)}`, L.gold ? `${L.gold}g for ${L.xp} XP` : "passive XP covers it")
    : cd("", "Level up", "–", false, "at the comp's top level", "");
  const rl = R ? cd("roll", R.kind === "slow_roll" ? "Slow roll" : "Rolldown", R.next ? "NEXT" : R.waits_for_level ? "–" : R.in, R.next,
      R.waits_for_level ? `once you reach <b>lvl ${R.level}</b>` : `${R.next ? "round" : "rounds"} → <b>lvl ${R.level}</b> · ${esc(R.round)}`,
      R.gold_then != null ? `~${R.gold_then}g then${R.free_rolls ? ` · +${R.free_rolls} free rolls` : ""}` : "")
    : cd("roll", "Rolldown", "–", false, "", "");
  $("timers").innerHTML = `<div class="timers-top">${lv}${rl}</div>`;
  const track = (t.track || []).map((r) => `<div class="rd ${r.next ? "next" : ""} ${r.type === "combat" || r.type === "augment" || r.type === "carousel" ? "" : "pve"}" title="${esc(r.round)}: ${esc(RT[r.type] || r.type)} · projected ${r.gold} gold at level ${r.level}">
      <span class="id">${esc(r.round)}</span><span class="ty">${esc(RT[r.type] || r.type)}</span>
      <span class="evs">${r.events.map((e) => `<span class="ev ${e.kind} ${e.aug ? "augd" : ""}">${esc(e.kind === "augment" && ap && ap.round === r.round ? `Aug · ${AP_SHORT[ap.best] || ap.best}` : e.label)}${e.kind === "roll" && e.free_rolls ? ` +${e.free_rolls}` : ""}</span>`).join("")}</span>
      <span class="g">${r.gold}g</span></div>`).join("");
  const fx = (t.effects || []).map((e) => `<span class="fx ${esc(e.k)}">${esc(e.v)}</span>`).join("");
  $("track").innerHTML = `<div class="track-head"><h2>Next rounds</h2><span class="sub">${t.comp ? `${esc(t.comp)}'s curve` : "standard curve"} · projected gold</span>${fx ? `<span class="fxs">${fx}</span>` : ""}</div>
    <div class="track">${track}</div>`;
}

// ---------------------------------------------------------------- next augment: which kind to take
const AP_SHORT = { econ: "Econ", combat: "Combat", items: "Items", direction: "Direction", trait: "Trait", hero: "Hero" };
const GREED = { yes: ["Greed OK", "cool"], maybe: ["Greed: maybe", ""], no: ["No greed", "warm"] };
function renderAugPick(v) {
  const p = v.augment_pick, card = $("card-augpick");
  card.classList.toggle("hidden", !p);
  if (!p) return;
  card.classList.toggle("now", !!p.next);
  $("augpick-sub").innerHTML = `${esc(p.round)} · ${p.next ? '<b class="up">next round</b>' : `in ${p.in}`}`;
  const g = GREED[p.greed] || GREED.maybe;
  const max = Math.max(...p.kinds.map((k) => k.score), 0.01);
  const rows = p.kinds.map((k, i) => {
    let icons = "";
    if (k.kind === "trait" && p.traits.length) icons = p.traits[0].augments.map((a) => augIcon(a, "sm")).join("");
    if (k.kind === "hero" && p.heroes.length) icons = p.heroes[0].augments.map((a) => augIcon(a, "sm")).join("");
    return `<div class="apk ${i === 0 ? "best" : ""}"><b>${esc(k.label)}</b>
      <div class="meter"><i style="width:${Math.max(4, 100 * Math.max(0, k.score) / max)}%"></i></div>
      <span class="tags">${k.tags.map((t) => `<span class="tg">${esc(t)}</span>`).join("")}${icons ? `<span class="aicons">${icons}</span>` : ""}</span></div>`;
  }).join("");
  const more = p.traits.slice(1).map((t) => `<span class="tg">${esc(t.trait)} · ${esc(t.tags.join(" · "))}</span>`).join("");
  $("augpick").innerHTML = `<div class="ap-head"><span class="ap-best">${esc(AP_SHORT[p.best] || p.best)}</span><span class="tag ${g[1]}">${g[0]}</span></div>
    <div class="apks">${rows}</div>${more ? `<div class="ap-more">${more}</div>` : ""}`;
}

// Items (2026-11-30): your item bench, what it builds for your comp now, and on a carousel round which
// component to take. Nothing here repeats the game: the bench itself is only shown as icons.
function renderItems(v) {
  const p = v.items, card = $("card-items");
  card.classList.toggle("hidden", !p || (!p.bench.length && !p.carousel));
  if (!p) return;
  const carousel = p.carousel && p.carousel.picks.length;
  card.classList.toggle("now", !!carousel);
  $("items-sub").innerHTML = carousel ? `<b class="up">carousel ${esc(p.carousel.round)}</b>` : (p.comp ? `for ${esc(p.comp)}` : "");
  const icon = (id, name) => itemIcon({ id, name }, "sm");
  const parts = [];
  if (carousel) {
    parts.push(`<div class="it-h">Take from the carousel</div>` + p.carousel.picks.map((c, i) =>
      `<div class="it-row ${i === 0 ? "best" : ""}" title="${esc(c.reason)}">${icon(c.component_id, c.component)}<b>${esc(c.component)}</b>
       <span class="it-why">→ ${icon(c.item_id, c.item)}<span class="it-item">${esc(c.item)}</span> · ${esc(c.for)}
       <small>${c.completes ? "with your " + esc(c.with) : "starts it (+ " + esc(c.with) + ")"}</small></span></div>`).join(""));
  }
  if (p.build_now.length) {
    parts.push(`<div class="it-h">Build now</div>` + p.build_now.map((b) =>
      `<div class="it-row">${icon(b.from_ids[0], b.from[0])}+${icon(b.from_ids[1], b.from[1])}=${icon(b.id, b.item)}
       <b>${esc(b.item)}</b><span class="it-why">for ${esc(b.for)}</span></div>`).join(""));
  }
  if (p.slam.length) {
    parts.push(`<div class="it-h">On your bench, finished</div>` + p.slam.map((s) =>
      `<div class="it-row">${icon(s.id, s.item)}<b>${esc(s.item)}</b><span class="it-why">${s.for ? "slam on " + esc(s.for) : "not in your comp's builds"}</span></div>`).join(""));
  }
  if (p.needs && p.needs.length) {
    parts.push(`<div class="it-h">Still missing</div><div class="it-needs">` + p.needs.slice(0, 4).map((n) =>
      `<span class="tg" title="${esc(n.item)} for ${esc(n.for)}: ${n.have.length ? "you have " + esc(n.have.join(", ")) + ", " : ""}needs ${esc(n.missing.join(" + "))}">${icon(n.id, n.item)} ${esc(n.item)} · ${esc(n.for)}</span>`).join("") + `</div>`);
  }
  if (!parts.length) parts.push(`<div class="muted">${p.bench.length ? "Nothing on your bench builds a needed item yet." : "Your item bench is empty."}</div>`);
  if (p.spare && p.spare.length) parts.push(`<div class="muted it-spare">spare: ${esc(p.spare.join(", "))}</div>`);
  $("items").innerHTML = parts.join("");
}

function renderTempo(v) {
  const l = v.lobby || {}, t = l.tempo || {};
  const s = t.score == null ? null : Math.max(-1, Math.min(1, t.score));
  const ang = s == null ? 0 : s * 90;
  // diverging scale: greedy (cool) - normal (neutral) - fast (warm); thresholds at +-0.25
  const arc = (a0, a1) => {
    const p = (a) => [120 + 96 * Math.cos(Math.PI * (1 - a)), 120 - 96 * Math.sin(Math.PI * (1 - a))];
    const [x0, y0] = p(a0), [x1, y1] = p(a1);
    return `M${x0.toFixed(1)} ${y0.toFixed(1)} A96 96 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;
  };
  const f = (x) => (x + 1) / 2;
  const ticks = [-1, -0.5, -0.25, 0, 0.25, 0.5, 1].map((x) => {
    const a = Math.PI * (1 - f(x));
    return `<line x1="${120 + 106 * Math.cos(a)}" y1="${120 - 106 * Math.sin(a)}" x2="${120 + 112 * Math.cos(a)}" y2="${120 - 112 * Math.sin(a)}" stroke="var(--faint)" stroke-width="1.5"/>`;
  }).join("");
  const label = t.label || "unknown";
  $("tempo").innerHTML = `<div class="gauge">
    <svg viewBox="0 0 240 138" role="img" aria-label="Lobby tempo ${esc(label)}${s != null ? ", score " + s.toFixed(2) : ""}">
      <path d="${arc(0, f(-0.25) - 0.006)}" stroke="var(--cool)" stroke-width="16" fill="none"/>
      <path d="${arc(f(-0.25) + 0.006, f(0.25) - 0.006)}" stroke="var(--mid)" stroke-width="16" fill="none"/>
      <path d="${arc(f(0.25) + 0.006, 1)}" stroke="var(--warm)" stroke-width="16" fill="none"/>
      ${ticks}
      <text x="18" y="136" font-size="10" font-weight="800" fill="var(--muted)" font-family="var(--f-display)" letter-spacing="1">GREEDY</text>
      <text x="222" y="136" font-size="10" font-weight="800" fill="var(--muted)" text-anchor="end" font-family="var(--f-display)" letter-spacing="1">FAST</text>
      <g class="needle" style="transform: rotate(${ang}deg)" ${s == null ? 'opacity=".25"' : ""}>
        <path d="M117 120 L120 34 L123 120 Z" fill="var(--text)"/>
      </g>
      <circle cx="120" cy="120" r="9" fill="var(--surface)" stroke="var(--text)" stroke-width="3"/>
    </svg>
    <div class="lab">${s == null ? "No read yet" : esc(label)}</div>
    <div class="sc">${s == null ? "needs scouted boards or levels" : `score ${s > 0 ? "+" : ""}${s.toFixed(2)}`}</div></div>`;
}

// ---------------------------------------------------------------- composition (MetaTFT's comp format)
function avgCell(avg, sub) {
  const fill = avg == null ? 0 : Math.max(0, Math.min(1, (8 - avg) / 7));
  return `<div class="avg"><b>${avg == null ? "–" : num(avg, 2)}</b><div class="meter"><i style="width:${100 * fill}%"></i></div>${sub ? `<span class="s">${sub}</span>` : ""}</div>`;
}
const planTag = (p) => p ? `<span class="plan ${p.kind}">${p.kind === "reroll" ? "↻ Reroll " : "⇑ Fast "}${p.level}</span>` : "";
const mstat = (k, v, cls = "") => `<div class="ms ${cls}"><b class="num">${v}</b><span>${k}</span></div>`;
function ownSet(v) { return new Set(((v && v.me && v.me.units) || []).map((u) => u.id).filter(Boolean)); }

function compRow(card, row, ctx) {
  const open = !!ctx.open, own = ctx.own;
  const units = (card.units || []).map((u) => tile(u, "", { name: true, items: true, own: own.has(u.id), star: u.have_star })).join("");
  const traits = (card.traits || []).map(traitChip).join("");
  const fit = row ? row.unit_fit : ctx.fit;
  return `<section class="mcomp ${open ? "open" : ""} ${ctx.locked ? "locked" : ""}" data-cid="${card.comp_id}">
    <div class="mrow" data-act="mt-toggle" data-id="${card.comp_id}" role="button" aria-expanded="${open}">
      <span class="tier t-${esc(card.tier || "C")}">${esc(card.tier || "?")}</span>
      <div class="mname"><b>${esc(card.name)}</b>${planTag(card.plan)}${ctx.locked ? '<span class="tag gold">Locked</span>' : ""}${augFit(row)}</div>
      <div class="mmid"><div class="mtraits">${traits}</div><div class="munits">${units}</div></div>
      <div class="mstats">${mstat("Avg place", num(card.avg, 2))}${mstat("Pick rate", card.pick == null ? "–" : num(card.pick, 2))}${mstat("You hold", fit == null ? "–" : pct(fit), "own")}
        ${ctx.lockable ? `<button class="btn small gold" data-act="lock" data-id="${card.comp_id}">Lock</button>` : ""}</div>
      <span class="chev" aria-hidden="true"></span>
    </div>
    ${open ? (card.options ? compDetail(card, ctx) : `<div class="mdetail empty">Lock it or pick it to see its variations.</div>`) : ""}
  </section>`;
}

function augFit(row) {
  const a = (row && row.augments) || [];
  return a.length ? `<span class="afit">${a.map((x) => `<span class="af" title="${esc(x.augment)}: ${esc(x.why)}">${augIcon({ name: x.augment, icon: x.icon, tier: x.tier }, "sm")}<i>✓</i></span>`).join("")}</span>` : "";
}

const MT_TABS = [["options", "Options & quick start"], ["units", "Units & items"], ["traits", "Traits & stats"], ["counters", "Counters"]];
function compDetail(c, ctx) {
  const tab = MT_TABS.some(([k]) => k === ui.compTab) ? ui.compTab : "options";
  const body = { options: mtOptions, units: mtUnits, traits: mtTraits, counters: mtCounters }[tab](c, ctx);
  return `<div class="mdetail"><div class="tabs" role="tablist">${MT_TABS.map(([k, n]) => `<button data-act="tab" data-tab="${k}" class="${tab === k ? "on" : ""}" role="tab">${n}${k === "counters" && (c.matchups || []).length ? ` (${c.matchups.length})` : ""}</button>`).join("")}</div>${body}</div>`;
}
function mtOptions(c, ctx) {
  const own = ctx.own;
  const lvls = c.levels || [];
  const early = Object.keys(c.early || {});
  const key = ui.varLevel === "early" && early.length ? "early" : (lvls.includes(ui.varLevel) ? ui.varLevel : (c.default_level ?? (early.length ? "early" : null)));
  const head = (early.length ? `<button data-act="lv" data-lv="early" class="${key === "early" ? "on" : ""}">Early</button>` : "") +
    lvls.map((l) => `<button data-act="lv" data-lv="${l}" class="${l === key ? "on" : ""}">Lvl ${l}<small>${c.final_levels[l] != null ? pct(c.final_levels[l], 1) : ""}</small></button>`).join("");
  let rows = "";
  if (key === "early") {
    rows = early.map((l) => (c.early[l] || []).slice(0, 1).map((o) => `<div class="orow e"><span class="lvp">Lvl ${l}</span>
      <div class="ounits">${o.units.map((u) => tile(u, "sm", { name: true, own: own.has(u.id) })).join("")}</div>
      <div class="ostat"><b class="num">${o.win != null ? pct(o.win, 1) : num(o.avg, 2)}</b><span>${o.win != null ? "Round win rate" : "Avg place"}</span></div></div>`).join("")).join("");
  } else if (key != null) {
    rows = (c.options[key] || []).map((o) => `<div class="orow">
      <div class="otags">${o.best ? '<span class="tag gold">Best avg</span>' : ""}${o.closest ? '<span class="tag sky">Closest to you</span>' : ""}<span class="tag">${o.have}/${o.units.length} held</span></div>
      <div class="ounits">${o.units.map((u) => tile(u, "sm", { name: true, own: own.has(u.id) })).join("")}</div>
      <div class="ostat"><b class="num">${num(o.avg, 2)}</b><span>avg place · ${o.count.toLocaleString()}</span></div></div>`).join("");
  }
  const side = `<div class="oside">
      <h4>Positioning</h4>${hexBoard(c.positioning || [], c.comp_id, own)}
      <h4>Levelling: ${c.plan ? (c.plan.kind === "reroll" ? `Reroll ${c.plan.level}` : `Fast ${c.plan.level}`) : "–"}</h4>
      <div class="lvl">${(c.levelling || []).map((l) => `<div><span class="k">Lvl ${l.level}</span><b class="num">${esc(l.round)}</b>${c.rerolls && c.rerolls[l.level] ? `<span class="rr" title="rerolls per game at this level">↻ ${num(c.rerolls[l.level], 1)}</span>` : ""}</div>`).join("")}</div>
    </div>`;
  return `<div class="ogrid"><div class="omain"><div class="seg small lv-seg">${head}</div>${rows || '<div class="empty">No boards at this level in MetaTFT\'s data.</div>'}</div>${side}</div>`;
}
function hexBoard(pos, key, own) {
  const W = 60, H = W * 2 / Math.sqrt(3), DY = H * 0.75, sc = 0.94;
  const at = new Map(pos.map((p) => [p.cell, p]));
  const pts = (cx, cy, k) => [[0, -H / 2], [W / 2, -H / 4], [W / 2, H / 4], [0, H / 2], [-W / 2, H / 4], [-W / 2, -H / 4]]
    .map(([x, y]) => `${(cx + x * k).toFixed(1)},${(cy + y * k).toFixed(1)}`).join(" ");
  let cells = "", units = "";
  for (let row = 3; row >= 0; row--) {
    for (let col = 0; col < 7; col++) {
      const cx = col * W + W / 2 + (row % 2 === 0 ? W / 2 : 0), cy = (3 - row) * DY + H / 2;
      const u = at.get(7 * row + col + 1);
      cells += `<polygon points="${pts(cx, cy, sc)}" class="hx"/>`;
      if (u) {
        const k = sc * 0.96;
        units += `<g class="hu ${costCls(u.cost)}"><title>${esc(u.unit)}</title>
          <image href="${iconUrl("", u.id)}" x="${cx - W / 2 * k}" y="${cy - H / 2 * k}" width="${W * k}" height="${H * k}" preserveAspectRatio="xMidYMid slice" clip-path="url(#hxc-${key})"/>
          <polygon points="${pts(cx, cy, sc)}" class="hb"/>
          <text x="${cx}" y="${cy + H / 4 + 2}" text-anchor="middle">${esc(u.unit.length > 9 ? u.unit.slice(0, 8) + "…" : u.unit)}</text>
          ${own.has(u.id) ? `<circle cx="${cx + W / 2 * 0.62}" cy="${cy - H / 2 * 0.55}" r="7" class="okc"/><text x="${cx + W / 2 * 0.62}" y="${cy - H / 2 * 0.55 + 3.5}" text-anchor="middle" class="okt">✓</text>` : ""}</g>`;
      }
    }
  }
  return `<svg class="hexb" viewBox="0 0 ${7 * W + W / 2} ${3 * DY + H}" role="img" aria-label="Positioning: ${pos.map((p) => esc(p.unit)).join(", ")}">
    <defs><clipPath id="hxc-${key}" clipPathUnits="objectBoundingBox"><polygon points="0.5,0 1,0.25 1,0.75 0.5,1 0,0.75 0,0.25"/></clipPath></defs>${cells}${units}</svg>`;
}
function mtUnits(c, ctx) {
  const own = ctx.own;
  const stars = `<div class="tbl-wrap"><table class="tbl"><tr><th>Unit</th><th class="n">Played</th><th class="n">1★</th><th class="n">2★</th><th class="n">3★</th><th>Usual</th><th>You</th></tr>
    ${(c.stars || []).map((s) => `<tr class="${s.have_star && s.have_star >= s.target ? "hl" : ""}"><td><span class="unit-row">${tile(s, "sm", { own: own.has(s.id) })}<span class="nm">${esc(s.unit)}</span></span></td>
      <td class="n">${pct(s.play)}</td>${[1, 2, 3].map((k) => `<td class="n" title="${s.tiers[k] ? pct(s.tiers[k].share, 1) + " of boards" : ""}">${s.tiers[k] ? num(s.tiers[k].avg, 2) : "–"}</td>`).join("")}
      <td>${"★".repeat(s.target)}</td><td>${s.have_star ? "★".repeat(s.have_star) : '<span class="faint">–</span>'}</td></tr>`).join("")}</table></div>`;
  const builds = (c.builds || []).map((u) => `<div class="carry">${tile(u, "lg", { own: own.has(u.id) })}<div><div style="font-weight:800">${esc(u.unit)}</div>
    ${u.builds.map((b, i) => `<div class="build">${b.items.map((it) => itemIcon(it, "lg")).join("")}<span class="bn">${b.items.map((it) => esc(itemName(it))).join(" · ")}</span>
      ${i === 0 ? '<span class="tag gold">Most played</span>' : ""}<span class="r">avg ${num(b.avg, 2)} · ${b.count.toLocaleString()}</span></div>`).join("")}</div></div>`).join("");
  return `<div class="ugrid"><div><h4>Star levels <span class="muted">avg place per star</span></h4>${stars}</div><div><h4>Carry items</h4>${builds || '<div class="empty">No builds in MetaTFT\'s data.</div>'}</div></div>`;
}
function mtTraits(c) {
  const t = c.trait_stats || [];
  if (!t.length) return `<div class="empty">No trait data.</div>`;
  return `<div class="tbl-wrap"><table class="tbl"><tr><th>Trait</th><th class="n">In games</th><th>Avg place by level (units · avg · share)</th></tr>
    ${t.map((x) => `<tr><td><span class="unit-row"><span class="tr s-gold"><img src="${iconUrl("traits", x.id)}" alt="" loading="lazy" onerror="this.remove()"></span><span class="nm">${esc(x.name)}</span></span></td>
      <td class="n">${pct(x.share)}</td><td><div class="chips">${x.levels.map((l) => `<span class="chip line num">${l.units ?? l.level}: <b>${num(l.avg, 2)}</b> · ${pct(l.share)}</span>`).join("")}</div></td></tr>`).join("")}</table></div>`;
}
function mtCounters(c) {
  const mu = c.matchups || [];
  const lst = (rows, cls) => rows.map((r) => `<div class="crow"><span>${esc(r.name)}</span><b class="num ${cls}">${signed(r.place_change, 2)}</b></div>`).join("") || '<div class="empty">–</div>';
  const cnt = c.counters || { worst: [], best: [] };
  return `<div class="ugrid">
    <div><h4>Your lobby</h4>${mu.length ? `<table class="tbl"><tr><th>Player</th><th>Their comp</th><th class="n">Your avg place</th></tr>
      ${mu.map((m) => `<tr><td>${esc(m.player)}</td><td>${esc(m.comp)} ${m.same ? '<span class="tag warm">Same comp</span>' : ""}</td>
      <td class="n ${m.place_change > 0.05 ? "up" : m.place_change < -0.05 ? "down" : ""}">${signed(m.place_change, 2)}</td></tr>`).join("")}</table>` : '<div class="empty">No scouted opponent reads as a comp yet.</div>'}
      ${cnt.self != null ? `<div class="foot">Someone else on ${esc(c.name)}: ${signed(cnt.self, 2)} avg place.</div>` : ""}</div>
    <div><h4>Hurt it most <span class="muted">avg place when in the lobby</span></h4>${lst(cnt.worst, "up")}
      <h4>Easiest lobbies</h4>${lst(cnt.best, "down")}</div></div>`;
}

function renderComp(v) {
  if (!v) return;
  const tgt = v.target, comps = v.comps || [];
  const own = ownSet(v);
  ui.mtOpen = ui.mtOpen || {};
  if (!tgt) {
    $("comp-sub").textContent = "lock a suggestion or search";
    $("comp").innerHTML = comps.length ? comps.filter((c) => c.card).map((c) => compRow(c.card, c, { own, open: !!ui.mtOpen[c.comp_id], lockable: true })).join("")
      : `<div class="empty">No comps yet.</div>`;
    return;
  }
  const row = comps.find((c) => c.comp_id === tgt.comp_id);
  const card = (row && row.card) || v.variations;
  const isOpen = ui.mtOpen[tgt.comp_id] !== false;
  $("comp-sub").textContent = tgt.confirmed ? "locked and on your board: variations only" : "locked: alternatives shown until your board commits";
  const state = tgt.confirmed
    ? `<span class="tag violet">${tgt.on_board ? "Board reads as this comp" : "Board confirms"}</span>`
    : `<span class="tag">Waiting for your board</span><span class="muted">you hold ${pct(tgt.unit_fit)} of its core${tgt.board_comp ? ` · board reads as ${esc(tgt.board_comp)}` : ""}</span>`;
  let html = `<div class="lockbar">${state}${row && row.contesters && row.contesters.length ? `<span class="up">contested by ${row.contesters.map((x) => esc(x.player)).join(", ")}</span>` : ""}
      ${row && row.locked && row.locked.length ? `<span class="warnline">Locked units: ${row.locked.map((l) => esc(l.unit)).join(", ")}</span>` : ""}
      <span class="spacer"></span><button class="ghost small" data-act="open-picker">Change</button><button class="ghost small" data-act="unlock">Unlock</button></div>`;
  html += card ? compRow(card, row, { own, open: isOpen, locked: true, fit: tgt.unit_fit }) : "";
  if (!tgt.confirmed) {
    const others = comps.filter((c) => c.comp_id !== tgt.comp_id && c.card);
    if (others.length) html += `<h3 class="k">Alternatives until your board commits</h3>` + others.map((c) => compRow(c.card, c, { own, open: !!ui.mtOpen[c.comp_id], lockable: true })).join("");
  }
  $("comp").innerHTML = html;
}

function renderPicker(v) {
  $("picker").classList.toggle("hidden", !pickerOpen);
  document.querySelectorAll("#pick-filter button").forEach((b) => b.classList.toggle("on", b.dataset.f === ui.pickFilter));
  if (!pickerOpen || !last) return;
  // search (user request 2026-12-06): every word must hit the comp's name, a unit it plays or one of its traits
  // ("jazz", "ashe bodyguard"); what matched outside the name and tiles is named under the comp
  const terms = $("pick-q").value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const keys = (c) => {
    const s = c.search || {};
    return { units: [...new Set([...c.units.map((u) => u.unit), ...(s.units || [])])], traits: s.traits || [] };
  };
  const hits = new Map();
  let rows = (last.catalog || []).slice();
  if (terms.length) rows = rows.filter((c) => {
    const k = keys(c), nm = c.name.toLowerCase(), shown = new Set(c.units.map((u) => u.unit));
    const found = [];
    for (const t of terms) {
      const tr = k.traits.filter((x) => x.toLowerCase().includes(t));
      const un = k.units.filter((x) => x.toLowerCase().includes(t));
      if (!nm.includes(t) && !tr.length && !un.length) return false;
      found.push(...tr, ...un.filter((x) => !shown.has(x)));
    }
    hits.set(c.comp_id, [...new Set(found)]);
    return true;
  });
  if (ui.pickFilter === "avg") rows.sort((a, b) => a.avg - b.avg);
  else if (ui.pickFilter === "reroll") rows = rows.filter((c) => c.reroll_level).sort((a, b) => a.avg - b.avg);
  else if (ui.pickFilter === "fast") rows = rows.filter((c) => !c.reroll_level && c.main_level >= 8).sort((a, b) => a.avg - b.avg);
  const cur = last.target ? last.target.comp_id : null;
  const own = ownSet(last);
  $("pick-list").innerHTML = rows.map((c) => `<button class="pick ${c.comp_id === cur ? "on" : ""}" data-act="lock" data-id="${c.comp_id}">
      <span class="hd"><span class="tier sm t-${esc(c.tier)}">${esc(c.tier)}</span><span class="nm">${esc(c.name)}</span>${planTag(c.reroll_level ? { kind: "reroll", level: c.reroll_level } : { kind: "fast", level: c.main_level })}<span class="st num">${num(c.avg, 2)}</span></span>
      <span class="units tight">${c.units.map((u) => tile(u, "sm", { own: own.has(u.id) })).join("")}</span>
      ${(hits.get(c.comp_id) || []).length ? `<span class="st match">${hits.get(c.comp_id).map(esc).join(" · ")}</span>` : ""}
      <span class="st">you hold ${pct(c.unit_fit)} · #${c.rank} for your spot · ${c.count.toLocaleString()} games</span></button>`).join("")
    || `<div class="empty">No comp matches.</div>`;
}

// "Look for": your comp's missing units with copies needed and odds per shop. The shop read itself isn't shown
// (user request 2026-12-06): it's always the last round's shop. In Double Up it's split: your top 3, then your
// teammate's top 3 (odds at their level; "send" when you hold a 1★ copy your line doesn't need), and the card
// joins the Items / Next augment row above the comp, so it's in view without scrolling (user requests 2026-12-06).
const DU_LOOK_TOP = 3;
function placeLookCard(du) {
  const card = $("card-shop");
  const want = du ? document.querySelector(".tools-row") : document.querySelector(".col-side");
  if (card.parentElement === want) return;
  if (du) want.append(card);
  else want.insertBefore(card, $("card-star3"));
}
function lookTable(rows, mark) {
  return `<table class="tbl"><tr><th>Unit</th><th class="n">Need</th><th class="n">Per shop</th><th class="n">Left</th></tr>
    ${rows.map((l) => `<tr><td><span class="unit-row">${tile(l, "sm", { star: l.copies_held >= 3 ? 2 : null })}<span class="nm">${esc(l.unit)}</span>${l.locked ? ' <span class="tag">locked</span>' : ""}${mark ? mark(l) : ""}</span></td>
      <td class="n">${l.copies_needed}→${l.star_target}★</td><td class="n">${l.locked ? "–" : pct(l.per_shop, 1)}</td><td class="n">${l.left}</td></tr>`).join("")}</table>`;
}
function renderShop(v) {
  const nu = v.next_units || {};
  const look = nu.look_for || [];
  const d = v.duo, p = d && d.partner;
  const mine = look.length ? lookTable(d ? look.slice(0, DU_LOOK_TOP) : look) : `<div class="empty">Your comp has its core units.</div>`;
  placeLookCard(!!d);
  $("card-shop").classList.toggle("split", !!d);
  if (!d) {
    $("shop-sub").textContent = look.length && nu.level ? `odds at level ${nu.level}` : "";
    $("shop").innerHTML = mine;
    return;
  }
  $("shop-sub").textContent = "";
  const theirs = (d.units || []).slice(0, DU_LOOK_TOP);
  const lvl = theirs.length ? theirs[0].level : null;
  const pn = p ? esc(p.name) : "Teammate";
  $("shop").innerHTML = `<div class="look-split"><div><h3 class="k look-h"><span>You</span>${nu.level ? `<small>odds at level ${nu.level}</small>` : ""}</h3>${mine}</div>
    <div><h3 class="k look-h"><span><i class="team t-${esc(d.team || "")}"></i>${pn}</span><small>${p && p.comp ? `${esc(p.comp.name)} · ` : ""}${lvl ? `odds at level ${lvl}` : ""}</small></h3>
    ${theirs.length ? lookTable(theirs, (l) => l.send ? ' <span class="tag duo" title="you hold a 1★ copy your line doesn&#39;t need">send</span>' : l.contested ? ' <span class="tag warm" title="your line plays it too">both</span>' : "")
      : `<div class="empty">${p && p.comp ? "Their line has its core units." : "Their line isn't read yet: open their board once."}</div>`}</div></div>`;
}

function renderStar3(v) {
  const s3 = v.three_star || { units: [], pickable: [] };
  const sel = $("star3-add");
  const watched = new Set(s3.units.map((u) => u.id));
  const opts = `<option value="">+ plan a 3★…</option>` + [4, 5, 7].map((c) => {
    const us = (s3.pickable || []).filter((u) => (c === 7 ? u.cost >= 6 : u.cost === c) && !watched.has(u.id));
    return us.length ? `<optgroup label="${c === 7 ? "6+" : c}-cost">${us.map((u) => `<option value="${esc(u.id)}">${esc(u.unit)}</option>`).join("")}</optgroup>` : "";
  }).join("");
  if (sel.dataset.sig !== opts) { sel.innerHTML = opts; sel.dataset.sig = opts; }
  if (!s3.units.length) {
    $("star3").innerHTML = `<div class="empty">No 4- or 5-cost on your board or bench yet. Add one above to see what a 3★ would cost.</div>`;
    return;
  }
  $("star3").innerHTML = s3.units.map((u) => {
    const pips = Array.from({ length: 9 }, (_, i) => `<i class="${i < u.copies ? "on" : ""}"></i>`).join("");
    const head = `<div class="hd">${tile(u, "lg", { star: u.copies >= 3 ? 2 : u.copies ? 1 : null, own: u.copies > 0 })}
      <div><div class="nm">${esc(u.unit)}</div><div class="pips" title="${u.copies}/9 copies">${pips}</div></div>
      <span class="chip line num">${u.copies}/9 held · ${u.need} to go</span>
      <span class="chip line num">${u.left} left in pool${u.tier_left ? ` · ${u.tier_left} ${u.cost >= 5 ? "5" : u.cost}-cost copies total` : ""}</span>
      ${u.holders.length ? `<span class="chip warn">held by ${u.holders.map((h) => `${esc(h.player)} (${h.copies})`).join(", ")}</span>` : ""}
      ${u.watched ? `<button class="x" data-act="unwatch" data-id="${esc(u.id)}" title="Remove">✕</button>` : ""}</div>`;
    if (u.status !== "ok") return `<div class="s3 shut">${head}<div class="note">${esc(u.note || u.status)}</div></div>`;
    const best = u.levels.find((l) => l.level === u.best);
    const bc = u.levels.find((l) => l.level === u.best_chance) || best;
    // 2-star or better (3+ copies) and units you added open by default; 1-star ones stay one line
    const open = ui.s3open && u.id in ui.s3open ? ui.s3open[u.id] : (u.copies >= 3 || u.watched);
    if (!open) return `<div class="s3 shut" data-act="s3" data-id="${esc(u.id)}" title="Show the plan">${head}
      <div class="note">▸ Cheapest: <b>level ${best.level}</b>, <b>~${best.gold} gold</b> on average · ${pct(bc.chance_now)} on next round's gold</div></div>`;
    const rows = u.levels.map((l) => `<tr class="${l.level === u.best ? "hl" : ""}">
      <td>Level ${l.level} ${l.level === u.best ? '<span class="tag gold">Cheapest</span>' : ""}${l.level === u.best_chance && l.chance_now > 0 && l.level !== u.best ? ' <span class="tag sky">Best odds now</span>' : ""}</td>
      <td class="n">${pct(l.odds)}</td><td class="n">${l.xp_gold || "–"}${l.free_rolls ? `<small class="fr"> ${l.free_rolls} free</small>` : ""}${l.level_gold ? `<small class="fr"> +${l.level_gold}g</small>` : ""}</td><td class="n"><b>${l.gold}</b></td><td class="n">${l.gold_p50}</td><td class="n">${l.gold_p80}</td>
      <td><div class="chance"><span class="num" style="text-align:right">${pct(l.chance_now)}</span><div class="meter"><i style="width:${100 * l.chance_now}%"></i></div></div></td></tr>`).join("");
    return `<div class="s3">${head}
      <div class="note"><a href="#" data-act="s3" data-id="${esc(u.id)}">▾</a> Cheapest on average: roll at <b>level ${best.level}</b> for <b>~${best.gold} gold</b>${best.xp_gold ? ` (${best.xp_gold} of it XP)` : ""}, about ${Math.round(best.rolls)} rolls. With your ~${s3.gold} gold at ${esc(s3.round || "–")}: ${pct(bc.chance_now)} at level ${bc.level}${bc.chance_now === 0 ? " (not yet)" : ""}.</div>
      <div class="tbl-wrap"><table class="tbl"><tr><th>Roll at</th><th class="n">${u.cost}-cost odds</th><th class="n">XP gold</th><th class="n">Avg gold</th><th class="n">50%</th><th class="n">80%</th><th>Chance on ~${s3.gold} gold (${esc(s3.round || "")})</th></tr>${rows}</table></div></div>`;
  }).join("") + `<div class="foot">Avg = XP to that level + the copies' cost + 2 per roll (less with Prismatic Ticket; your augments' free rolls and level rewards taken off), rolling only at that level; 50%/80% = gold by which half / four in five runs hit. Copies left = pool minus every copy seen on any board.</div>`;
}

function renderFooter(v) {
  const d = v.data || {};
  const age = d.fetched_age_s && d.fetched_age_s.comps != null ? `${(d.fetched_age_s.comps / 3600).toFixed(1)} h ago` : "not fetched";
  $("footer").innerHTML = (d.notice ? `<span class="warn-t">${esc(d.notice)}</span> · ` : "") +
    `MetaTFT ${esc(d.set)} ${d.double_up ? "Double Up" : d.pbe ? "PBE" : "live"} · comp model ${esc(d.cluster_id)} (${d.comps} comps) · fetched ${age} · pool: ${esc(d.pool_source)} · ` +
    `your recorded games: ${d.baseline ? d.baseline.sessions : 0}` +
    (v.refreshing ? ` · fetching ${v.refreshing.done}/${v.refreshing.total ?? "?"}` : "") +
    ` · <a href="#" id="refresh">refresh MetaTFT data</a>`;
  const r = $("refresh");
  if (r) r.onclick = async (e) => {
    e.preventDefault();
    const res = await fetch("/api/meta/refresh", { method: "POST", headers: { "X-HexEdge-Coach": "1" } });
    const j = await res.json();
    r.textContent = res.ok ? "refresh started" : (j.detail || "refresh refused");
  };
}

// ---------------------------------------------------------------- enemies tab (in-game scoreboard)
const TABS = ["coach", "enemies"];
function showTab(t) {
  ui.mainTab = TABS.includes(t) ? t : "coach";
  saveUi();
  for (const k of TABS) {
    $("tab-" + k).classList.toggle("hidden", ui.mainTab !== k);
    $("tab-btn-" + k).classList.toggle("on", ui.mainTab === k);
  }
}
// Double Up or not: the recorder reads it from the player list; the Coach view follows (no tab of its own, user
// decision 2026-12-06): Look for gets your teammate's table, the glance a "send" callout, enemies team colours
let lastMode = null;
function renderMode(v) {
  document.body.classList.toggle("du", v.mode === "double_up");
  lastMode = v.mode;
}
function focusEnemy(name) {
  const el = [...document.querySelectorAll(".erow[data-player]")].find((x) => x.dataset.player === name);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 1400);
}
function signed(x, d = 1) { return x == null ? "–" : (x > 0 ? "+" : "") + Number(x).toFixed(d).replace(/\.0+$/, ""); }
const TEMPO_TAG = { fast: "warm", greedy: "cool", "on curve": "", rerolling: "violet" };
// the units that tell you what a board is: item holders first, then the most expensive
function keyUnits(r, n = 5) {
  return (r.units || []).filter((u) => u.zone === "board" && u.id)
    .sort((a, b) => (b.items || []).length - (a.items || []).length || (b.cost || 0) - (a.cost || 0) || (b.star || 0) - (a.star || 0))
    .slice(0, n);
}
function spikeSoon(sp) { return sp && (sp.status === "spending" || (sp.status === "coming" && sp.in != null && sp.in <= 2)); }
function augContest(r) {
  const names = new Set(r.aug_contest || []);
  return (r.augments || []).filter((a) => names.has(a.name)).map((a) => `<span class="cu need" title="${esc(a.name)}: points at your comp">${augIcon(a, "sm")}</span>`).join("");
}
function spikeCell(sp, aug) {
  const as = (aug || [])[0];
  const augLine = as ? `<small class="augspk" title="augment">${esc(as.label)}</small>` : "";
  if ((!sp || sp.status === "past") && as) return `<span class="spk ${as.in != null && as.in <= 1 ? "hot" : as.in != null && as.in <= 2 ? "soon" : ""}">${as.in != null ? (as.in <= 1 ? "Next" : `in ${as.in}`) : `lvl ${as.level}`}</span>${augLine}`;
  if (!sp || sp.status === "past") return '<span class="faint">–</span>';
  if (as) return spikeCell(sp).replace(/<\/small>$/, ` · ${esc(as.label)}</small>`);
  if (sp.status === "spending") return `<span class="spk hot">Rolling</span><small>lvl ${sp.level}</small>`;
  if (sp.status === "late") return `<span class="spk">Late</span><small>needs lvl ${sp.level}</small>`;
  const nxt = sp.in != null && sp.in <= 1;
  return `<span class="spk ${nxt ? "hot" : sp.in <= 2 ? "soon" : ""}">${nxt ? "Next" : `in ${sp.in}`}</span><small>${esc(sp.round)} · lvl ${sp.level}</small>`;
}
function threatKey(r) {
  const c = (r.contest || []).reduce((n, u) => n + (u.needed ? 2 : 1) * u.copies, 0);
  return [r.alive ? 0 : 1, r.strength_rank ?? 99, -c];
}
// a board's strength over yours: red when it beats you, green when you beat it
function ratioCls(x) { return x == null ? "" : x >= 1.1 ? "r-up" : x <= 0.91 ? "r-down" : "r-even"; }
function enemyRow(r) {
  const tm = r.tempo || {}, c = r.comp, open = !!(ui.eOpen || {})[r.player];
  const carry = keyUnits(r, 1)[0];
  const mu = r.matchup;
  const bad = mu && !mu.same && mu.place_change >= 0.15, good = mu && mu.place_change <= -0.15;
  const contest = (r.contest || []).map((u) => `<span class="cu ${u.needed ? "need" : ""}" title="${esc(u.unit)}: they hold ${u.copies}${u.needed ? " · you need it" : ""}">${tile(u, "sm", { bare: true })}<b>×${u.copies}</b></span>`).join("");
  const state = r.state === "bleeding" ? '<span class="st-b" title="lose streak or ≤ 2 lives">bleeding</span>'
    : r.state === "streaking" ? '<span class="st-w" title="win streak of 3+">streak</span>' : "";
  const row = `<div class="erow ${r.alive ? "" : "out"} ${open ? "open" : ""} ${r.stale ? "stale" : ""}" data-act="enemy-open" data-player="${esc(r.player)}" role="button" aria-expanded="${open}">
    <span class="pos">${r.position ?? ""}</span>
    <span class="who"><b>${r.team ? `<i class="team t-${esc(r.team)}" title="${esc(r.team)} team"></i>` : ""}${esc(r.player)}</b>${state}${(r.augments || []).length ? `<span class="augs">${r.augments.map((a) => augIcon(a, "sm")).join("")}</span>` : ""}</span>
    <span class="comp">${carry ? tile(carry, "sm", { bare: true }) : ""}<span class="cn"><b>${c ? esc(c.name) : '<span class="faint">not scouted</span>'}</b>
      <small>${c && !r.clear ? "unclear · " : ""}${r.plan ? (r.plan.reroll_level ? `reroll ${r.plan.reroll_level}` : `fast ${r.plan.main_level}`) : r.lean ? `${r.lean === "fast" ? "fast 8/9" : r.lean === "one_cost" ? "1-cost reroll" : "reroll"} augments` : ""}${mu && mu.same ? ' · <span class="up">same comp as you</span>' : bad ? ' · <span class="up">bad for you</span>' : good ? ' · <span class="down">good for you</span>' : ""}</small></span></span>
    <span class="keys">${keyUnits(r).map((u) => tile(u, "sm")).join("") || '<span class="faint">–</span>'}${r.stale ? `<small class="age">${r.rounds_ago}r ago</small>` : ""}</span>
    <span class="n lives ${r.lives != null && r.lives <= 2 ? "low" : ""}">${r.lives ?? "–"}</span>
    <span class="n rank ${ratioCls(r.vs_you)}" title="${r.vs_you != null ? `fighting strength ${r.vs_you.toFixed(2)}× yours` : "board not scouted"}">${r.strength_rank ? `#${r.strength_rank}` : "–"}<small>${esc(r.vs_you_label || "")}</small></span>
    <span>${tm.label ? `<span class="tag ${TEMPO_TAG[tm.label] || ""}">${esc(tm.label)}</span>` : '<span class="faint">–</span>'}</span>
    <span class="spike">${spikeCell(r.spike, r.aug_spikes)}</span>
    <span class="cus">${augContest(r)}${contest || (augContest(r) ? "" : '<span class="faint">–</span>')}</span>
  </div>`;
  if (!open) return row;
  const board = (r.units || []).filter((u) => u.zone === "board"), bench = (r.units || []).filter((u) => u.zone !== "board");
  return row + `<div class="edetail"><div class="units">${board.map((u) => tile(u, "", { name: true, items: true })).join("") || '<span class="faint">no board seen</span>'}</div>
    ${bench.length ? `<div class="units bench">${bench.map((u) => tile(u, "sm")).join("")}</div>` : ""}
    <div class="foot">${r.board_stage ? `scouted ${r.rounds_ago ? `${plural(r.rounds_ago, "round")} ago` : "this round"} (${esc(r.board_stage)})` : ""}${(r.alternatives || []).length ? ` · could also be ${r.alternatives.map((a) => esc(a.name)).join(", ")}` : ""}</div></div>`;
}
function glanceBox(title, items, empty) {
  return `<div class="gbox"><h3>${title}</h3>${items.length ? items.join("") : `<div class="faint">${empty}</div>`}</div>`;
}
function renderEnemies(v) {
  if (!v) return;
  const e = v.enemies || { players: [] };
  if (!["position", "threat"].includes(ui.enemySort)) ui.enemySort = "position";
  document.querySelectorAll("#enemy-sort button").forEach((b) => b.classList.toggle("on", b.dataset.s === ui.enemySort));
  $("enemy-dead").checked = !!ui.showDead;
  const alive = e.players.filter((r) => r.alive);
  // at a glance: who contests you, who's strongest, who spikes soon
  const need = (r) => (r.contest || []).filter((u) => u.needed).reduce((n, u) => n + u.copies, 0) + 3 * (r.aug_contest || []).length;
  const contesting = alive.filter((r) => need(r) > 0).sort((a, b) => need(b) - need(a))
    .slice(0, 3).map((r) => `<div class="gi" data-act="enemy-focus" data-player="${esc(r.player)}"><b>${esc(r.player)}</b><span class="cus">${augContest(r)}${(r.contest || []).filter((u) => u.needed).map((u) => `<span class="cu need">${tile(u, "sm", { bare: true })}<b>×${u.copies}</b></span>`).join("")}</span></div>`);
  const strongest = alive.filter((r) => r.strength_rank).sort((a, b) => a.strength_rank - b.strength_rank).slice(0, 3)
    .map((r) => `<div class="gi" data-act="enemy-focus" data-player="${esc(r.player)}"><span class="gr">#${r.strength_rank}</span><b>${esc(r.player)}</b><span class="rl ${ratioCls(r.vs_you)}">${esc(r.vs_you_label || "")}</span><span class="muted">${r.comp ? esc(r.comp.name) : ""}</span></div>`);
  // comp spikes, plus augment spikes with a round (Time Skip's XP, Golden Egg) within 2 rounds
  const augSoon = (r) => (r.aug_spikes || []).find((s) => s.in != null && s.in <= 2);
  const when = (r) => spikeSoon(r.spike) ? (r.spike.status === "spending" ? 0 : r.spike.in) : augSoon(r).in;
  const spiking = alive.filter((r) => spikeSoon(r.spike) || augSoon(r)).sort((a, b) => when(a) - when(b)).slice(0, 3)
    .map((r) => {
      if (!spikeSoon(r.spike)) {
        const s = augSoon(r);
        return `<div class="gi" data-act="enemy-focus" data-player="${esc(r.player)}"><b>${esc(r.player)}</b><span class="spk ${s.in <= 1 ? "hot" : "soon"}">${s.in <= 1 ? "next round" : `in ${s.in}`}</span><span class="muted">${esc(s.label)}</span></div>`;
      }
      return `<div class="gi" data-act="enemy-focus" data-player="${esc(r.player)}"><b>${esc(r.player)}</b><span class="spk ${r.spike.status === "spending" || r.spike.in <= 1 ? "hot" : "soon"}">${r.spike.status === "spending" ? "rolling" : r.spike.in <= 1 ? "next round" : `in ${r.spike.in}`}</span><span class="muted">lvl ${r.spike.level}</span></div>`;
    });
  const glance = glanceBox("Contesting you", contesting, "nobody holds what you need")
    + glanceBox("Strongest boards", strongest, "no boards scouted yet")
    + glanceBox("Spiking soon", spiking, "nobody within 2 rounds");
  $("enemy-glance").innerHTML = glance;
  // the same callouts on the Coach tab, under the round track; in Double Up led by what to send your teammate
  const send = v.duo ? duoSendBox(v.duo) : "";
  $("coach-glance").classList.toggle("four", !!send);
  $("coach-glance").innerHTML = send + glance;
  const shared = Object.entries(e.shared_comps || {});
  $("enemies-summary").innerHTML = shared.map(([c, ps]) => `<span class="up">${ps.length}× ${esc(c)}</span>`).join(" · ");
  let rows = e.players.filter((r) => ui.showDead || r.alive);
  const key = ui.enemySort === "threat" ? threatKey : (r) => [r.alive ? 0 : 1, r.position ?? 99, 0];
  rows = rows.slice().sort((a, b) => { const x = key(a), y = key(b); return x[0] - y[0] || x[1] - y[1] || x[2] - y[2]; });
  $("enemies").innerHTML = rows.length ? rows.map(enemyRow).join("") : `<div class="empty">No opponents read yet.</div>`;
}

// ---------------------------------------------------------------- Double Up: what to send your teammate
function duoSendItems(d) {
  const out = [];
  for (const u of d.units || []) {
    if (u.send) out.push(`<div class="gi"><span class="tag duo">send</span>${tile(u, "sm", { bare: true })}<b>${esc(u.unit)}</b><span class="muted">1★ · they need ${u.copies_needed}</span></div>`);
    else if (u.in_shop) out.push(`<div class="gi"><span class="tag gold">buy</span>${tile(u, "sm", { bare: true })}<b>${esc(u.unit)}</b><span class="muted">in your shop · they need ${u.copies_needed}</span></div>`);
  }
  for (const it of d.items || []) {
    for (const [i, id] of (it.send_ids || []).entries()) {
      out.push(`<div class="gi"><span class="tag duo">send</span>${itemIcon({ id, name: it.send[i] }, "sm")}<b>${esc(it.send[i])}</b><span class="muted">→ ${esc(it.item)} · ${esc(it.for)}</span></div>`);
    }
  }
  return out;
}
// on the Coach tab only when there's something to send (an empty callout would push the lobby down)
function duoSendBox(d) {
  const items = duoSendItems(d);
  return items.length ? glanceBox(`Send to ${esc(d.partner ? d.partner.name : "your teammate")}`, items.slice(0, 4), "") : "";
}
// ---------------------------------------------------------------- theme
function applyTheme() {
  const t = ui.theme || "auto";
  if (t === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", t);
  $("theme-label").textContent = t;
}

// ---------------------------------------------------------------- wiring
$("mode-live").onclick = () => setMode("live");
$("scout-alert").onclick = () => { scout.dismissed = scout.key; hideScout(); };
$("mode-replay").onclick = () => setMode("replay");
$("replay-session").onchange = () => { marks = []; $("replay-seq").value = 1e9; requestReplay(); };
$("replay-seq").oninput = requestReplay;
$("prev-stage").onclick = () => stepStage(-1);
$("next-stage").onclick = () => stepStage(1);
// the search in the Composition header: clicking or typing opens the list; Escape clears it and closes the list
$("pick-q").onfocus = () => { if (!pickerOpen) { pickerOpen = true; renderPicker(); } };
$("pick-q").oninput = () => { pickerOpen = true; renderPicker(); };
$("pick-q").onkeydown = (e) => { if (e.key === "Escape") { $("pick-q").value = ""; pickerOpen = false; renderPicker(); $("pick-q").blur(); } };
$("star3-add").onchange = (e) => { const id = e.target.value; e.target.value = ""; if (id) watchUnit(id, true); };
$("enemy-dead").onchange = (e) => { ui.showDead = e.target.checked; saveUi(); renderEnemies(last); };
// a tab in the address (#enemies) wins over the remembered one: a second window can keep one tab open
showTab(TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : ui.mainTab);
$("theme").onclick = () => { ui.theme = { auto: "dark", dark: "light", light: "auto" }[ui.theme || "auto"]; saveUi(); applyTheme(); };
applyTheme();
let startMode = "live";
try { startMode = localStorage.getItem("coach-mode") || "live"; } catch (e) { /* ignore */ }
setMode(startMode);
