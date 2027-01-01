// Rediscover Social — Ancient Correspondence, Signed Social Graph & Gossip Explorer

let socialView = "graph"; // graph | opinions | letters | actors | queue
let activeArchive = "all";
let selectedActorId = null;
let graphSignFilter = "";
let socialCy = null;
let socialModels = [];
let socialJobsMap = {};
let socialSse = null;

// Shared Timeline Chart & Scrubber State (synced between Signed Graph & Letter Inbox)
let timeFilterFrom = null;
let timeFilterTo = null;
let timeIncludeUndated = false;
let timelineCollapsed = false;
let timelineScale = "linear"; // "linear" | "sqrt"
let timelineData = null;       // Full-range overview histogram
let timelineDetailData = null; // Zoomed high-resolution histogram for main bar chart
let timelineRespectInbox = false;
let timelineDebounceTimer = null;
let timelineDetailTimer = null;
let timelineReqSeq = 0;
let timelineDetailReqSeq = 0;
let timelineMainGeom = null;   // Cached plot geometry { W, H, padL, padR, padT, padB, plotW, plotH }
let graphReqSeq = 0;
let inboxReqSeq = 0;

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function fetchJSON(url, opts = {}) {
  const r = await fetch(url, opts);
  const txt = await r.text();
  let data = {};
  try { data = txt ? JSON.parse(txt) : {}; } catch { data = { detail: txt }; }
  if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  return data;
}

function fmtYear(y) {
  if (y == null || y === "") return "undated";
  const n = Number(y);
  if (Number.isNaN(n)) return String(y);
  return n < 0 ? `${Math.abs(n)} BCE` : `${n} CE`;
}

function repColor(score) {
  const n = Number(score || 0);
  if (n > 0.15) return "#3fb950";
  if (n < -0.15) return "#f85149";
  return "#8b9bb4";
}

function polarityBadge(pol, label) {
  const n = Number(pol || 0);
  const cls = n > 0.15 ? "pos" : (n < -0.15 ? "neg" : "");
  const sign = n > 0 ? `+${n.toFixed(1)}` : n.toFixed(1);
  return `<span class="badge ${cls}">${esc(label || "")} (${sign})</span>`;
}

const COMMUNITY_PALETTE = [
  "#58a6ff", "#bc8cff", "#3fb950", "#f0883e", "#f778ba",
  "#39c5cf", "#e3b341", "#ff7b72", "#a5d6ff", "#d2a8ff",
];

// ------------------------------------------------------------------ Init & Top Chrome
async function loadSocialStats() {
  const st = await fetchJSON(`/api/social/stats?archive=${encodeURIComponent(activeArchive)}`);
  document.getElementById("socialStatsStrip").innerHTML = `
    <span>Letters: <b>${(st.letters || 0).toLocaleString()}</b> (<b style="color:var(--green)">${st.extracted_letters || 0}</b> extracted)</span>
    <span>People: <b>${(st.actors || 0).toLocaleString()}</b></span>
    <span>Signed Edges: <b>${(st.interactions || 0).toLocaleString()}</b></span>
    <span>Opinions &amp; Gossip: <b style="color:var(--purple)">${(st.opinions || 0).toLocaleString()}</b> (${st.gossip_count || 0} third-party gossip)</span>
  `;
  const sel = document.getElementById("archiveSelect");
  const prev = activeArchive;
  const opts = [`<option value="all">All Archives (${st.letters || 0})</option>`];
  (st.archives || []).forEach(a => {
    opts.push(`<option value="${esc(a.archive)}" ${a.archive === prev ? "selected" : ""}>${esc(a.archive)} (${a.extracted_count}/${a.letter_count})</option>`);
  });
  sel.innerHTML = opts.join("");
  if (Array.from(sel.options).some(o => o.value === prev)) sel.value = prev;
  return st;
}

async function loadSocialModels() {
  const sel = document.getElementById("socialModelSelect");
  try {
    const m = await fetchJSON("/api/social/models");
    if (!m.online || !m.models.length) {
      sel.innerHTML = `<option value="">Lemonade offline</option>`;
      return;
    }
    socialModels = m.models.slice();
    sel.innerHTML = m.models.map(id => `<option value="${esc(id)}" ${id === m.default_model ? "selected" : ""}>${esc(id)}</option>`).join("");
  } catch {
    sel.innerHTML = `<option value="">Lemonade unreachable</option>`;
  }
}

async function loadActorsSidebar() {
  const q = document.getElementById("actorSearch").value.trim();
  const sort = document.getElementById("actorSort").value || "mentions";
  const res = await fetchJSON(`/api/social/actors?archive=${encodeURIComponent(activeArchive)}&sort=${encodeURIComponent(sort)}&q=${encodeURIComponent(q)}&limit=120`);
  const list = document.getElementById("actorList");
  const items = res.items || [];
  if (!items.length) {
    list.innerHTML = `<div class="empty-state" style="padding:1rem">No people extracted yet.<br/>Open <b>⚙️ Archives &amp; Queue</b> to ingest Cairo Genizah / Vindolanda / Zenon letters and run Lemonade extraction!</div>`;
    return;
  }
  list.innerHTML = items.map(a => {
    const rep = Number(a.reputation_score || 0);
    const pct = Math.round(((rep + 1) / 2) * 100);
    const col = repColor(rep);
    return `
      <div class="actor-item ${Number(a.actor_id) === Number(selectedActorId) ? "selected" : ""}" data-aid="${a.actor_id}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.35rem">
          <b style="color:#fff;font-size:0.83rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(a.canonical_name)}</b>
          ${a.skeptic_flag ? `<span class="badge warn" title="Prosopography Skeptic flagged: ${esc(a.skeptic_flag)}">🧐</span>` : ""}
        </div>
        ${a.patronymic_or_role ? `<div style="font-size:0.7rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(a.patronymic_or_role)}</div>` : ""}
        <div style="display:flex;gap:0.3rem;flex-wrap:wrap;margin-top:0.25rem;font-size:0.68rem;color:var(--muted)">
          <span>${a.letter_count} letters</span>
          <span>· ${a.mention_count} mentions</span>
          ${a.gossip_about_count ? `<span class="badge gos">🗣️ ${a.gossip_about_count}</span>` : ""}
          <span style="margin-left:auto;color:${col};font-weight:700">${rep > 0 ? "+" : ""}${rep.toFixed(2)}</span>
        </div>
        <div class="rep-bar"><div class="rep-fill" style="width:${pct}%;background:${col}"></div></div>
      </div>
    `;
  }).join("");
  list.querySelectorAll("[data-aid]").forEach(el => {
    el.addEventListener("click", () => openActorDossier(Number(el.dataset.aid)));
  });
}

// ------------------------------------------------------------------ URL State & Timeline Scrubber
function hasActiveTimeFilter() {
  return timeFilterFrom !== null || timeFilterTo !== null;
}

function getNormalizedTimeRange() {
  let lo = timeFilterFrom;
  let hi = timeFilterTo;
  if (lo !== null && hi !== null && lo > hi) {
    const tmp = lo;
    lo = hi;
    hi = tmp;
  }
  return { lo, hi };
}

function appendTimeParams(qs) {
  const { lo, hi } = getNormalizedTimeRange();
  if (lo !== null) qs.set("date_from", String(lo));
  if (hi !== null) qs.set("date_to", String(hi));
  if ((lo !== null || hi !== null) && timeIncludeUndated) {
    qs.set("include_undated", "true");
  }
}

function fmtPeriodRange(lo, hi) {
  if (lo === null && hi === null) {
    if (timelineData && timelineData.min_ce != null && timelineData.max_ce != null) {
      if (timelineData.min_ce === timelineData.max_ce) return `All (${fmtYear(timelineData.min_ce)})`;
      return `All (${fmtYear(timelineData.min_ce)} – ${fmtYear(timelineData.max_ce)})`;
    }
    return "All periods";
  }
  if (lo !== null && hi !== null) {
    return lo === hi ? fmtYear(lo) : `${fmtYear(lo)} – ${fmtYear(hi)}`;
  }
  if (lo !== null) return `From ${fmtYear(lo)}`;
  return `Up to ${fmtYear(hi)}`;
}

function readSocialUrlState() {
  try {
    const qs = new URLSearchParams(window.location.search);
    const v = qs.get("view");
    if (["graph", "opinions", "letters", "actors", "queue"].includes(v)) {
      socialView = v;
    }
    const arch = qs.get("archive");
    if (arch) activeArchive = arch;
    const f = qs.get("from");
    if (f !== null && f !== "" && !Number.isNaN(Number(f))) {
      timeFilterFrom = Math.round(Number(f));
    }
    const t = qs.get("to");
    if (t !== null && t !== "" && !Number.isNaN(Number(t))) {
      timeFilterTo = Math.round(Number(t));
    }
    const u = qs.get("undated");
    if (u === "1" || u === "true") timeIncludeUndated = true;
  } catch {}
}

function syncSocialUrlState() {
  try {
    const qs = new URLSearchParams(window.location.search);
    if (socialView && socialView !== "graph") qs.set("view", socialView);
    else qs.delete("view");
    if (activeArchive && activeArchive !== "all") qs.set("archive", activeArchive);
    else qs.delete("archive");
    const { lo, hi } = getNormalizedTimeRange();
    if (lo !== null) qs.set("from", String(lo));
    else qs.delete("from");
    if (hi !== null) qs.set("to", String(hi));
    else qs.delete("to");
    if ((lo !== null || hi !== null) && timeIncludeUndated) qs.set("undated", "1");
    else qs.delete("undated");
    const qstr = qs.toString();
    const nextUrl = window.location.pathname + (qstr ? `?${qstr}` : "") + window.location.hash;
    window.history.replaceState(null, "", nextUrl);
  } catch {}
}

function niceYAxis(maxVal) {
  const m = Math.max(1, Number(maxVal || 1));
  if (m <= 4) {
    const ticks = [];
    for (let i = 0; i <= m; i++) ticks.push(i);
    return { yMax: m, ticks };
  }
  const rawStep = m / 4;
  const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / pow;
  const step = (norm <= 1 ? 1 : (norm <= 2 ? 2 : (norm <= 5 ? 5 : 10))) * pow;
  const yMax = Math.ceil(m / step) * step;
  const ticks = [];
  for (let v = 0; v <= yMax; v += step) ticks.push(v);
  return { yMax, ticks };
}

function fmtCompactNum(n) {
  const v = Number(n || 0);
  if (v >= 10000) return `${(v / 1000).toFixed(0)}k`;
  if (v >= 1000) return `${(v / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  return String(v);
}

function resetTimeFilter(triggerRefresh = true) {
  timeFilterFrom = null;
  timeFilterTo = null;
  timeIncludeUndated = false;
  syncSocialUrlState();
  timelineDetailData = timelineData;
  updateTimelineVisuals();
  renderMainBarChart();
  if (triggerRefresh) {
    if (socialView === "graph") renderSignedGraph();
    else if (socialView === "letters") {
      letPage = 0;
      renderLetterInbox();
    }
  }
}

function applyTimelineFilter({ immediate = false, skipInputSync = false, autoClearFull = false } = {}) {
  if (autoClearFull && timelineData && timelineData.axis_min != null && timelineData.axis_max != null) {
    const { lo, hi } = getNormalizedTimeRange();
    if (lo !== null && hi !== null && lo <= timelineData.axis_min && hi >= timelineData.axis_max) {
      timeFilterFrom = null;
      timeFilterTo = null;
    }
  }
  syncSocialUrlState();
  updateTimelineVisuals({ skipInputSync });

  if (timelineDetailTimer) {
    clearTimeout(timelineDetailTimer);
    timelineDetailTimer = null;
  }
  if (!hasActiveTimeFilter()) {
    timelineDetailData = timelineData;
    renderMainBarChart();
  } else {
    const runDetail = () => loadTimelineDetail();
    if (immediate) runDetail();
    else timelineDetailTimer = setTimeout(runDetail, 90);
  }

  if (timelineDebounceTimer) {
    clearTimeout(timelineDebounceTimer);
    timelineDebounceTimer = null;
  }
  const runView = () => {
    if (socialView === "graph") renderSignedGraph();
    else if (socialView === "letters") {
      letPage = 0;
      renderLetterInbox();
    }
  };
  if (immediate) runView();
  else timelineDebounceTimer = setTimeout(runView, 170);
}

async function loadTimelineHistogram({ respectInboxFilters = false } = {}) {
  timelineRespectInbox = Boolean(respectInboxFilters);
  const reqId = ++timelineReqSeq;
  const qs = new URLSearchParams({ archive: activeArchive, bins: "84" });
  if (timelineRespectInbox) {
    if (letExtFilter) qs.set("extracted", letExtFilter);
    if (letTransFilter) qs.set("has_translation", letTransFilter);
    if (letSearch.trim()) qs.set("q", letSearch.trim());
  }
  try {
    const data = await fetchJSON(`/api/social/timeline?${qs}`);
    if (reqId !== timelineReqSeq) return;
    timelineData = data;
    if (!hasActiveTimeFilter()) {
      timelineDetailData = data;
    }
    renderTimelineOverview();
    if (hasActiveTimeFilter()) {
      loadTimelineDetail();
    } else {
      renderMainBarChart();
    }
  } catch (err) {
    if (reqId !== timelineReqSeq) return;
    const svg = document.getElementById("tlMainSvg");
    if (svg) svg.innerHTML = `<text x="50%" y="55%" text-anchor="middle" fill="#8b9bb4" font-size="11">Timeline unavailable: ${esc(err.message)}</text>`;
  }
}

async function loadTimelineDetail() {
  if (!hasActiveTimeFilter()) {
    timelineDetailData = timelineData;
    renderMainBarChart();
    return;
  }
  const reqId = ++timelineDetailReqSeq;
  const { lo, hi } = getNormalizedTimeRange();
  const qs = new URLSearchParams({ archive: activeArchive, bins: "56" });
  if (lo !== null) qs.set("date_from", String(lo));
  if (hi !== null) qs.set("date_to", String(hi));
  if (timelineRespectInbox) {
    if (letExtFilter) qs.set("extracted", letExtFilter);
    if (letTransFilter) qs.set("has_translation", letTransFilter);
    if (letSearch.trim()) qs.set("q", letSearch.trim());
  }
  try {
    const data = await fetchJSON(`/api/social/timeline?${qs}`);
    if (reqId !== timelineDetailReqSeq) return;
    timelineDetailData = data;
    renderMainBarChart();
    updateTimelineCountBadge();
  } catch {}
}

function renderMainBarChart() {
  const wrap = document.getElementById("tlMainWrap");
  const svg = document.getElementById("tlMainSvg");
  const resBadge = document.getElementById("tlResBadge");
  if (!wrap || !svg) return;

  const data = timelineDetailData || timelineData;
  const W = Math.max(260, Math.round(wrap.clientWidth || 640));
  const H = Math.max(96, Math.round(wrap.clientHeight || 118));
  const padL = 44;
  const padR = 12;
  const padT = 10;
  const padB = 22;
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(30, H - padT - padB);
  timelineMainGeom = { W, H, padL, padR, padT, padB, plotW, plotH };

  svg.setAttribute("width", String(W));
  svg.setAttribute("height", String(H));
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  if (!data || !data.bins || !data.bins.length || data.axis_min == null || data.axis_max == null) {
    if (resBadge) resBadge.textContent = "";
    const msg = data && data.undated_count
      ? `No dated letters in this window (${Number(data.undated_count).toLocaleString()} undated)`
      : "No dated letters in this period";
    svg.innerHTML = `<text x="${(W / 2).toFixed(1)}" y="${(H / 2 + 3).toFixed(1)}" text-anchor="middle" fill="#7c90ad" font-size="11.5">${esc(msg)}</text>`;
    return;
  }

  const bins = data.bins;
  const bw = Number(data.bin_width || 1);
  if (resBadge) {
    resBadge.textContent = bw === 1 ? "1y bars" : `${bw}y bins`;
  }

  const maxTotal = Math.max(1, Number(data.max_bin_total || 1));
  const { yMax, ticks: yTicks } = niceYAxis(maxTotal);
  const useSqrt = timelineScale === "sqrt";
  const yBase = padT + plotH;

  const yPos = (val) => {
    if (val <= 0) return yBase;
    const frac = useSqrt
      ? (Math.sqrt(val) / Math.sqrt(yMax))
      : (val / yMax);
    return Math.min(yBase - 2, padT + (1 - Math.min(1, frac)) * plotH);
  };

  const parts = [];
  parts.push(`
    <defs>
      <linearGradient id="tlBarGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#60a5fa" stop-opacity="0.95" />
        <stop offset="100%" stop-color="#2563eb" stop-opacity="0.72" />
      </linearGradient>
      <linearGradient id="tlExtGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#4ade80" stop-opacity="0.98" />
        <stop offset="100%" stop-color="#16a34a" stop-opacity="0.88" />
      </linearGradient>
    </defs>
  `);

  // Horizontal dashed gridlines & Y-axis tick labels
  for (let i = 0; i < yTicks.length; i++) {
    const v = yTicks[i];
    const y = v === 0 ? yBase : (padT + (1 - (useSqrt ? Math.sqrt(v) / Math.sqrt(yMax) : v / yMax)) * plotH);
    const stroke = v === 0 ? "#2b3b55" : "#182438";
    const dash = v === 0 ? "" : ` stroke-dasharray="3,3"`;
    parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${stroke}" stroke-width="1"${dash} />`);
    parts.push(`<text x="${padL - 6}" y="${(y + 3.2).toFixed(1)}" text-anchor="end" fill="#6f83a0" font-size="9.5">${esc(fmtCompactNum(v))}</text>`);
  }

  // Hover column spotlight & crosshair (updated dynamically on pointermove)
  parts.push(`<rect id="tlHoverBand" x="0" y="${padT}" width="0" height="${plotH}" fill="rgba(88,166,255,0.12)" style="display:none" />`);
  parts.push(`<line id="tlCrosshair" x1="0" y1="${padT}" x2="0" y2="${yBase}" stroke="#79c0ff" stroke-width="1" stroke-dasharray="2,2" opacity="0.75" style="display:none" />`);

  // Vertical bars
  const n = bins.length;
  const slotW = plotW / n;
  const gap = slotW > 12 ? 2.5 : (slotW > 6 ? 1.4 : 0.6);
  const barW = Math.max(1.5, Math.min(34, slotW - gap));

  for (let i = 0; i < n; i++) {
    const b = bins[i];
    const tot = Number(b.total || 0);
    if (tot <= 0) continue;
    const ext = Number(b.extracted || 0);
    const x = padL + i * slotW + (slotW - barW) / 2;
    const yTop = yPos(tot);
    const barH = Math.max(2, yBase - yTop);
    const rx = barW >= 4 ? 1.5 : 0.5;
    parts.push(`<rect x="${x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${barH.toFixed(1)}" rx="${rx}" fill="url(#tlBarGrad)" />`);
    if (ext > 0) {
      const yExt = yPos(ext);
      const extH = Math.max(2, Math.min(barH, yBase - yExt));
      parts.push(`<rect x="${x.toFixed(1)}" y="${(yBase - extH).toFixed(1)}" width="${barW.toFixed(1)}" height="${extH.toFixed(1)}" rx="${Math.min(1.2, rx)}" fill="url(#tlExtGrad)" />`);
    }
  }

  // X-axis ticks & year labels
  const aMin = Number(data.axis_min);
  const aMax = Number(data.axis_max);
  if (aMin === aMax) {
    const cx = padL + plotW / 2;
    parts.push(`<line x1="${cx.toFixed(1)}" y1="${yBase}" x2="${cx.toFixed(1)}" y2="${yBase + 4}" stroke="#334766" stroke-width="1" />`);
    parts.push(`<text x="${cx.toFixed(1)}" y="${H - 5}" text-anchor="middle" fill="#8b9bb4" font-size="10">${esc(fmtYear(aMin))}</text>`);
  } else {
    const tickCount = Math.max(3, Math.min(7, Math.floor(plotW / 95) + 1));
    for (let i = 0; i < tickCount; i++) {
      const frac = i / (tickCount - 1);
      const x = padL + frac * plotW;
      const yVal = Math.round(aMin + frac * (aMax - aMin));
      const anchor = i === 0 ? "start" : (i === tickCount - 1 ? "end" : "middle");
      parts.push(`<line x1="${x.toFixed(1)}" y1="${yBase}" x2="${x.toFixed(1)}" y2="${yBase + 4}" stroke="#334766" stroke-width="1" />`);
      parts.push(`<text x="${x.toFixed(1)}" y="${H - 5}" text-anchor="${anchor}" fill="#8b9bb4" font-size="9.5">${esc(fmtYear(yVal))}</text>`);
    }
  }

  svg.innerHTML = parts.join("");
}

function renderTimelineOverview() {
  const navWrap = document.getElementById("tlNavWrap");
  const navSvg = document.getElementById("tlNavSvg");
  const navAxis = document.getElementById("tlNavAxis");
  const navWin = document.getElementById("tlNavWin");
  const maskL = document.getElementById("tlNavMaskL");
  const maskR = document.getElementById("tlNavMaskR");
  const fromIn = document.getElementById("tlFromIn");
  const toIn = document.getElementById("tlToIn");
  const undatedWrap = document.getElementById("tlUndatedWrap");
  const undatedCnt = document.getElementById("tlUndatedCnt");
  const undatedCb = document.getElementById("tlUndatedCb");
  if (!timelineData) return;

  const bins = timelineData.bins || [];
  const undatedTotal = Number(timelineData.undated_count || 0);
  if (undatedWrap) {
    undatedWrap.style.display = undatedTotal > 0 ? "inline-flex" : "none";
    if (undatedCnt) undatedCnt.textContent = undatedTotal.toLocaleString();
    if (undatedCb) undatedCb.checked = Boolean(timeIncludeUndated);
  }
  if (fromIn) fromIn.placeholder = timelineData.min_ce != null ? String(timelineData.min_ce) : "min";
  if (toIn) toIn.placeholder = timelineData.max_ce != null ? String(timelineData.max_ce) : "max";

  if (!bins.length || timelineData.axis_min == null || timelineData.axis_max == null) {
    if (navSvg) navSvg.innerHTML = "";
    if (navAxis) navAxis.innerHTML = "";
    if (navWin) navWin.style.display = "none";
    if (maskL) maskL.style.display = "none";
    if (maskR) maskR.style.display = "none";
    updateTimelineVisuals();
    return;
  }

  if (navWin) navWin.style.display = "block";
  if (maskL) maskL.style.display = "block";
  if (maskR) maskR.style.display = "block";

  if (navWrap && navSvg) {
    const W = Math.max(200, Math.round(navWrap.clientWidth || 580));
    const H = Math.max(26, Math.round(navWrap.clientHeight || 34));
    navSvg.setAttribute("width", String(W));
    navSvg.setAttribute("height", String(H));
    navSvg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const maxT = Math.max(1, Number(timelineData.max_bin_total || 1));
    const n = bins.length;
    const slotW = W / n;
    const barW = Math.max(1, slotW - (slotW > 5 ? 1 : 0.3));
    const padTop = 4;
    const usableH = H - padTop - 2;
    const rects = [];
    for (let i = 0; i < n; i++) {
      const b = bins[i];
      const tot = Number(b.total || 0);
      if (tot <= 0) continue;
      const ext = Number(b.extracted || 0);
      const x = i * slotW + (slotW - barW) / 2;
      const bh = Math.max(2, Math.sqrt(tot / maxT) * usableH);
      rects.push(`<rect x="${x.toFixed(1)}" y="${(H - 1 - bh).toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" fill="#3e78c2" opacity="0.88" />`);
      if (ext > 0) {
        const eh = Math.max(1.5, (ext / tot) * bh);
        rects.push(`<rect x="${x.toFixed(1)}" y="${(H - 1 - eh).toFixed(1)}" width="${barW.toFixed(1)}" height="${eh.toFixed(1)}" fill="#3fb950" />`);
      }
    }
    navSvg.innerHTML = rects.join("");
  }

  if (navAxis) {
    const aMin = Number(timelineData.axis_min);
    const aMax = Number(timelineData.axis_max);
    if (aMin === aMax) {
      navAxis.innerHTML = `<span>${esc(fmtYear(aMin))}</span>`;
    } else {
      const ticks = [];
      for (let i = 0; i < 5; i++) {
        const y = Math.round(aMin + ((aMax - aMin) * i) / 4);
        ticks.push(`<span>${esc(fmtYear(y))}</span>`);
      }
      navAxis.innerHTML = ticks.join("");
    }
  }

  updateTimelineVisuals();
}

function updateTimelineCountBadge() {
  const countEl = document.getElementById("tlCountBadge");
  if (!countEl || !timelineData) return;
  const active = hasActiveTimeFilter();
  if (active && timelineDetailData) {
    let tot = Number(timelineDetailData.dated_count || 0);
    let ext = Number(timelineDetailData.extracted_dated_count || 0);
    if (timeIncludeUndated) {
      tot += Number(timelineData.undated_count || 0);
      ext += Number(timelineData.extracted_undated_count || 0);
    }
    countEl.textContent = `${tot.toLocaleString()} letters (${ext.toLocaleString()} extracted)`;
    return;
  }
  const tot = Number(timelineData.dated_count || 0) + Number(timelineData.undated_count || 0);
  const ext = Number(timelineData.extracted_dated_count || 0) + Number(timelineData.extracted_undated_count || 0);
  countEl.textContent = `${tot.toLocaleString()} letters (${ext.toLocaleString()} extracted)`;
}

function updateTimelineVisuals({ skipInputSync = false } = {}) {
  const rangeEl = document.getElementById("tlRangeReadout");
  const resetBtn = document.getElementById("tlResetBtn");
  const fromIn = document.getElementById("tlFromIn");
  const toIn = document.getElementById("tlToIn");
  const undatedWrap = document.getElementById("tlUndatedWrap");
  const undatedCb = document.getElementById("tlUndatedCb");
  const navWin = document.getElementById("tlNavWin");
  const maskL = document.getElementById("tlNavMaskL");
  const maskR = document.getElementById("tlNavMaskR");
  const gripL = document.getElementById("tlGripL");
  const gripR = document.getElementById("tlGripR");

  const active = hasActiveTimeFilter();
  const { lo, hi } = getNormalizedTimeRange();

  if (rangeEl) {
    rangeEl.textContent = fmtPeriodRange(lo, hi);
    rangeEl.classList.toggle("active", active);
  }
  if (resetBtn) resetBtn.style.display = active ? "inline-flex" : "none";
  if (undatedWrap) undatedWrap.classList.toggle("dimmed", !active);
  if (undatedCb) undatedCb.checked = Boolean(timeIncludeUndated);

  if (!skipInputSync) {
    if (fromIn) fromIn.value = lo !== null ? String(lo) : "";
    if (toIn) toIn.value = hi !== null ? String(hi) : "";
  }

  updateTimelineCountBadge();

  if (!timelineData || !timelineData.bins || !timelineData.bins.length || timelineData.axis_min == null) {
    return;
  }

  const aMin = Number(timelineData.axis_min);
  const aMax = Number(timelineData.axis_max);
  const totalYears = Math.max(1, aMax - aMin + 1);
  const singleYear = aMin === aMax;

  const effLo = lo !== null ? Math.max(aMin, Math.min(aMax, lo)) : aMin;
  const effHi = hi !== null ? Math.max(aMin, Math.min(aMax, hi)) : aMax;
  const clampedLo = Math.min(effLo, effHi);
  const clampedHi = Math.max(effLo, effHi);

  const leftPct = singleYear ? 0 : ((clampedLo - aMin) / totalYears) * 100;
  const rightPct = singleYear ? 100 : ((clampedHi - aMin + 1) / totalYears) * 100;
  const widthPct = Math.max(0.8, rightPct - leftPct);

  if (maskL) maskL.style.width = `${leftPct}%`;
  if (maskR) maskR.style.width = `${Math.max(0, 100 - rightPct)}%`;
  if (navWin) {
    navWin.style.left = `${leftPct}%`;
    navWin.style.width = `${widthPct}%`;
    navWin.classList.toggle("full-range", !active || singleYear);
  }
  if (gripL) gripL.disabled = singleYear;
  if (gripR) gripR.disabled = singleYear;
}

function initTimelineScrubberEvents() {
  const collapseBtn = document.getElementById("tlCollapseBtn");
  const fromIn = document.getElementById("tlFromIn");
  const toIn = document.getElementById("tlToIn");
  const undatedCb = document.getElementById("tlUndatedCb");
  const resetBtn = document.getElementById("tlResetBtn");
  const mainWrap = document.getElementById("tlMainWrap");
  const brushEl = document.getElementById("tlBrushOverlay");
  const tooltipEl = document.getElementById("tlTooltip");
  const navWrap = document.getElementById("tlNavWrap");
  const navWin = document.getElementById("tlNavWin");
  const gripL = document.getElementById("tlGripL");
  const gripR = document.getElementById("tlGripR");

  // Linear / Sqrt scale toggle
  document.querySelectorAll("[data-tl-scale]").forEach(btn => {
    btn.addEventListener("click", () => {
      timelineScale = btn.dataset.tlScale || "linear";
      document.querySelectorAll("[data-tl-scale]").forEach(b => b.classList.toggle("active", b.dataset.tlScale === timelineScale));
      renderMainBarChart();
    });
  });

  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      timelineCollapsed = !timelineCollapsed;
      const bar = document.getElementById("timelineBar");
      const body = document.getElementById("tlBody");
      const chev = document.getElementById("tlChevron");
      if (bar) bar.classList.toggle("collapsed", timelineCollapsed);
      if (body) body.style.display = timelineCollapsed ? "none" : "flex";
      if (chev) chev.textContent = timelineCollapsed ? "▸" : "▾";
      if (!timelineCollapsed) {
        requestAnimationFrame(() => {
          renderTimelineOverview();
          renderMainBarChart();
        });
      }
      if (socialCy) {
        setTimeout(() => { if (socialCy) socialCy.resize(); }, 30);
      }
    });
  }

  function _commitInputs() {
    const rawF = fromIn ? fromIn.value.trim() : "";
    const rawT = toIn ? toIn.value.trim() : "";
    const parsedF = rawF === "" ? null : Math.round(Number(rawF));
    const parsedT = rawT === "" ? null : Math.round(Number(rawT));
    timeFilterFrom = parsedF !== null && !Number.isNaN(parsedF) ? parsedF : null;
    timeFilterTo = parsedT !== null && !Number.isNaN(parsedT) ? parsedT : null;
    if (timeFilterFrom !== null && timeFilterTo !== null && timeFilterFrom > timeFilterTo) {
      const tmp = timeFilterFrom;
      timeFilterFrom = timeFilterTo;
      timeFilterTo = tmp;
    }
    applyTimelineFilter({ immediate: true });
  }

  [fromIn, toIn].forEach(inp => {
    if (!inp) return;
    inp.addEventListener("change", _commitInputs);
    inp.addEventListener("keydown", e => {
      if (e.key === "Enter") _commitInputs();
    });
  });

  if (undatedCb) {
    undatedCb.addEventListener("change", () => {
      timeIncludeUndated = Boolean(undatedCb.checked);
      if (hasActiveTimeFilter()) applyTimelineFilter({ immediate: true });
      else syncSocialUrlState();
    });
  }

  if (resetBtn) {
    resetBtn.addEventListener("click", () => resetTimeFilter(true));
  }

  // ---- Tier 1: Main Bar Chart hover crosshair, floating tooltip & brush-to-zoom ----
  let isMainBrushing = false;

  function _hideMainHover() {
    if (tooltipEl) tooltipEl.style.display = "none";
    const band = document.getElementById("tlHoverBand");
    const cross = document.getElementById("tlCrosshair");
    if (band) band.style.display = "none";
    if (cross) cross.style.display = "none";
  }

  if (mainWrap) {
    mainWrap.addEventListener("pointermove", (e) => {
      if (isMainBrushing) return;
      const data = timelineDetailData || timelineData;
      if (!data || !data.bins || !data.bins.length || !timelineMainGeom) return;
      const rect = mainWrap.getBoundingClientRect();
      const relX = e.clientX - rect.left;
      const { padL, plotW, W } = timelineMainGeom;
      if (relX < padL || relX > padL + plotW) {
        _hideMainHover();
        return;
      }
      const bins = data.bins;
      const frac = Math.max(0, Math.min(0.9999, (relX - padL) / plotW));
      const idx = Math.floor(frac * bins.length);
      const b = bins[idx];
      if (!b) return;

      const slotW = plotW / bins.length;
      const slotX = padL + idx * slotW;
      const centerX = slotX + slotW / 2;

      const band = document.getElementById("tlHoverBand");
      const cross = document.getElementById("tlCrosshair");
      if (band) {
        band.setAttribute("x", slotX.toFixed(1));
        band.setAttribute("width", Math.max(2, slotW).toFixed(1));
        band.style.display = "block";
      }
      if (cross) {
        cross.setAttribute("x1", centerX.toFixed(1));
        cross.setAttribute("x2", centerX.toFixed(1));
        cross.style.display = "block";
      }

      if (tooltipEl) {
        const lbl = b.start_ce === b.end_ce ? fmtYear(b.start_ce) : `${fmtYear(b.start_ce)} – ${fmtYear(b.end_ce)}`;
        const tot = Number(b.total || 0);
        const ext = Number(b.extracted || 0);
        const pct = tot > 0 ? Math.round((ext / tot) * 100) : 0;
        tooltipEl.innerHTML = `
          <div class="tl-tt-title">${esc(lbl)}</div>
          <div class="tl-tt-row"><span><i class="tl-dot all" style="margin-right:4px"></i>Letters</span><b>${tot.toLocaleString()}</b></div>
          <div class="tl-tt-row"><span><i class="tl-dot ext" style="margin-right:4px"></i>Extracted</span><b>${ext.toLocaleString()}${tot > 0 ? ` (${pct}%)` : ""}</b></div>
          <div class="tl-tt-hint">Click bar to isolate · Drag to zoom</div>
        `;
        tooltipEl.style.display = "block";
        const ttW = tooltipEl.offsetWidth || 160;
        const placeLeft = centerX > W * 0.55;
        const leftPx = placeLeft
          ? Math.max(padL + 4, centerX - ttW - 12)
          : Math.min(W - ttW - 8, centerX + 12);
        tooltipEl.style.left = `${leftPx.toFixed(0)}px`;
      }
    });

    mainWrap.addEventListener("pointerleave", () => {
      if (!isMainBrushing) _hideMainHover();
    });

    mainWrap.addEventListener("pointerdown", (e) => {
      const data = timelineDetailData || timelineData;
      if (!data || !data.bins || !data.bins.length || !timelineMainGeom) return;
      if (data.axis_min === data.axis_max) return;
      const rect = mainWrap.getBoundingClientRect();
      const { padL, plotW } = timelineMainGeom;
      const startRelX = e.clientX - rect.left;
      if (startRelX < padL || startRelX > padL + plotW) return;

      e.preventDefault();
      mainWrap.setPointerCapture(e.pointerId);
      isMainBrushing = true;
      _hideMainHover();

      const bins = data.bins;
      const xToBin = (clientX) => {
        const rx = Math.max(padL, Math.min(padL + plotW - 0.01, clientX - rect.left));
        return Math.floor(((rx - padL) / plotW) * bins.length);
      };
      const anchorIdx = xToBin(e.clientX);
      let dragged = false;

      const onMove = (ev) => {
        const curRelX = Math.max(padL, Math.min(padL + plotW, ev.clientX - rect.left));
        if (Math.abs(curRelX - startRelX) > 5) dragged = true;
        if (dragged && brushEl) {
          const lx = Math.min(startRelX, curRelX);
          const rx = Math.max(startRelX, curRelX);
          brushEl.style.display = "block";
          brushEl.style.left = `${lx}px`;
          brushEl.style.width = `${Math.max(3, rx - lx)}px`;
        }
      };

      const onUp = (ev) => {
        isMainBrushing = false;
        if (brushEl) brushEl.style.display = "none";
        try { mainWrap.releasePointerCapture(ev.pointerId); } catch {}
        mainWrap.removeEventListener("pointermove", onMove);
        mainWrap.removeEventListener("pointerup", onUp);
        mainWrap.removeEventListener("pointercancel", onUp);

        if (dragged) {
          const endIdx = xToBin(ev.clientX);
          const loIdx = Math.min(anchorIdx, endIdx);
          const hiIdx = Math.max(anchorIdx, endIdx);
          timeFilterFrom = bins[loIdx].start_ce;
          timeFilterTo = bins[hiIdx].end_ce;
        } else {
          const b = bins[anchorIdx];
          if (b) {
            const { lo, hi } = getNormalizedTimeRange();
            if (ev.shiftKey && hasActiveTimeFilter()) {
              timeFilterFrom = lo !== null ? Math.min(lo, b.start_ce) : b.start_ce;
              timeFilterTo = hi !== null ? Math.max(hi, b.end_ce) : b.end_ce;
            } else if (lo === b.start_ce && hi === b.end_ce) {
              timeFilterFrom = null;
              timeFilterTo = null;
            } else {
              timeFilterFrom = b.start_ce;
              timeFilterTo = b.end_ce;
            }
          }
        }
        applyTimelineFilter({ immediate: true });
      };

      mainWrap.addEventListener("pointermove", onMove);
      mainWrap.addEventListener("pointerup", onUp);
      mainWrap.addEventListener("pointercancel", onUp);
    });
  }

  // ---- Tier 2: Bottom Overview Navigator grips, window pan & brush ----
  function _attachGripDrag(gripEl, side) {
    if (!gripEl || !navWrap) return;
    gripEl.addEventListener("pointerdown", (e) => {
      if (!timelineData || timelineData.axis_min == null || timelineData.axis_min === timelineData.axis_max) return;
      e.preventDefault();
      e.stopPropagation();
      gripEl.setPointerCapture(e.pointerId);
      gripEl.classList.add("active");
      const aMin = Number(timelineData.axis_min);
      const aMax = Number(timelineData.axis_max);
      const totalYears = Math.max(1, aMax - aMin + 1);

      const onMove = (ev) => {
        const rect = navWrap.getBoundingClientRect();
        if (rect.width <= 0) return;
        const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
        const { lo, hi } = getNormalizedTimeRange();
        const curLo = lo !== null ? lo : aMin;
        const curHi = hi !== null ? hi : aMax;
        if (side === "left") {
          timeFilterFrom = Math.min(curHi, Math.max(aMin, Math.floor(aMin + frac * totalYears)));
          if (timeFilterTo === null) timeFilterTo = aMax;
        } else {
          timeFilterTo = Math.max(curLo, Math.min(aMax, Math.ceil(aMin + frac * totalYears) - 1));
          if (timeFilterFrom === null) timeFilterFrom = aMin;
        }
        applyTimelineFilter({ immediate: false });
      };

      const onUp = (ev) => {
        gripEl.classList.remove("active");
        try { gripEl.releasePointerCapture(ev.pointerId); } catch {}
        gripEl.removeEventListener("pointermove", onMove);
        gripEl.removeEventListener("pointerup", onUp);
        gripEl.removeEventListener("pointercancel", onUp);
        applyTimelineFilter({ immediate: true, autoClearFull: true });
      };

      gripEl.addEventListener("pointermove", onMove);
      gripEl.addEventListener("pointerup", onUp);
      gripEl.addEventListener("pointercancel", onUp);
    });

    gripEl.addEventListener("keydown", (e) => {
      if (!timelineData || timelineData.axis_min == null || timelineData.axis_min === timelineData.axis_max) return;
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const step = Math.max(1, Number(timelineData.bin_width || 1)) * (e.shiftKey ? 5 : 1);
      const delta = e.key === "ArrowRight" ? step : -step;
      const aMin = Number(timelineData.axis_min);
      const aMax = Number(timelineData.axis_max);
      const { lo, hi } = getNormalizedTimeRange();
      const curLo = lo !== null ? lo : aMin;
      const curHi = hi !== null ? hi : aMax;
      if (side === "left") {
        timeFilterFrom = Math.min(curHi, Math.max(aMin, curLo + delta));
        if (timeFilterTo === null) timeFilterTo = aMax;
      } else {
        timeFilterTo = Math.max(curLo, Math.min(aMax, curHi + delta));
        if (timeFilterFrom === null) timeFilterFrom = aMin;
      }
      applyTimelineFilter({ immediate: true, autoClearFull: true });
    });
  }
  _attachGripDrag(gripL, "left");
  _attachGripDrag(gripR, "right");

  if (navWrap) {
    navWrap.addEventListener("pointerdown", (e) => {
      if (e.target === gripL || e.target === gripR || (e.target && e.target.closest && e.target.closest(".tl-grip"))) return;
      if (!timelineData || !timelineData.bins || !timelineData.bins.length) return;
      const aMin = Number(timelineData.axis_min);
      const aMax = Number(timelineData.axis_max);
      if (aMin === aMax) return;
      e.preventDefault();
      const rect = navWrap.getBoundingClientRect();
      if (rect.width <= 0) return;

      const isPan = (e.target === navWin) && hasActiveTimeFilter();
      navWrap.setPointerCapture(e.pointerId);

      if (isPan) {
        const startX = e.clientX;
        const { lo, hi } = getNormalizedTimeRange();
        const origLo = lo !== null ? lo : aMin;
        const origHi = hi !== null ? hi : aMax;
        const span = origHi - origLo;
        const totalYears = Math.max(1, aMax - aMin + 1);
        navWin.classList.add("dragging");

        const onMove = (ev) => {
          const dYears = Math.round(((ev.clientX - startX) / rect.width) * totalYears);
          let nextLo = origLo + dYears;
          let nextHi = origHi + dYears;
          if (nextLo < aMin) { nextLo = aMin; nextHi = aMin + span; }
          if (nextHi > aMax) { nextHi = aMax; nextLo = aMax - span; }
          timeFilterFrom = nextLo;
          timeFilterTo = nextHi;
          applyTimelineFilter({ immediate: false });
        };
        const onUp = (ev) => {
          navWin.classList.remove("dragging");
          try { navWrap.releasePointerCapture(ev.pointerId); } catch {}
          navWrap.removeEventListener("pointermove", onMove);
          navWrap.removeEventListener("pointerup", onUp);
          navWrap.removeEventListener("pointercancel", onUp);
          applyTimelineFilter({ immediate: true });
        };
        navWrap.addEventListener("pointermove", onMove);
        navWrap.addEventListener("pointerup", onUp);
        navWrap.addEventListener("pointercancel", onUp);
        return;
      }

      // Brush or click-jump on overview navigator
      const bins = timelineData.bins;
      const startX = e.clientX;
      const xToIdx = (clientX) => {
        const f = Math.max(0, Math.min(0.9999, (clientX - rect.left) / rect.width));
        return Math.floor(f * bins.length);
      };
      const anchorIdx = xToIdx(startX);
      let dragged = false;

      const onMove = (ev) => {
        if (Math.abs(ev.clientX - startX) > 4) dragged = true;
        if (!dragged) return;
        const curIdx = xToIdx(ev.clientX);
        timeFilterFrom = bins[Math.min(anchorIdx, curIdx)].start_ce;
        timeFilterTo = bins[Math.max(anchorIdx, curIdx)].end_ce;
        applyTimelineFilter({ immediate: false });
      };
      const onUp = (ev) => {
        try { navWrap.releasePointerCapture(ev.pointerId); } catch {}
        navWrap.removeEventListener("pointermove", onMove);
        navWrap.removeEventListener("pointerup", onUp);
        navWrap.removeEventListener("pointercancel", onUp);
        if (!dragged) {
          const b = bins[anchorIdx];
          if (b) {
            if (hasActiveTimeFilter()) {
              // Center current window on clicked point
              const { lo, hi } = getNormalizedTimeRange();
              const span = (hi !== null ? hi : aMax) - (lo !== null ? lo : aMin);
              const mid = Math.round((b.start_ce + b.end_ce) / 2);
              let nextLo = Math.round(mid - span / 2);
              let nextHi = nextLo + span;
              if (nextLo < aMin) { nextLo = aMin; nextHi = aMin + span; }
              if (nextHi > aMax) { nextHi = aMax; nextLo = aMax - span; }
              timeFilterFrom = nextLo;
              timeFilterTo = nextHi;
            } else {
              timeFilterFrom = b.start_ce;
              timeFilterTo = b.end_ce;
            }
          }
        }
        applyTimelineFilter({ immediate: true });
      };
      navWrap.addEventListener("pointermove", onMove);
      navWrap.addEventListener("pointerup", onUp);
      navWrap.addEventListener("pointercancel", onUp);
    });
  }

  // Keep SVG axes and bars razor-sharp across window/CRD resizes
  if (typeof ResizeObserver !== "undefined" && mainWrap) {
    let rafId = null;
    const ro = new ResizeObserver(() => {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        if (timelineData && !timelineCollapsed) {
          renderTimelineOverview();
          renderMainBarChart();
        }
      });
    });
    ro.observe(mainWrap);
  }
}

// ------------------------------------------------------------------ View Switcher
function switchSocialView(v) {
  socialView = v;
  syncSocialUrlState();
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.view === v));
  const isGraph = v === "graph";
  const showTimeline = isGraph || v === "letters";
  document.getElementById("graphToolbar").style.display = isGraph ? "flex" : "none";
  const tlBar = document.getElementById("timelineBar");
  if (tlBar) tlBar.style.display = showTimeline ? "block" : "none";
  document.getElementById("socialCy").style.display = isGraph ? "block" : "none";
  document.getElementById("edgeCallout").style.display = "none";
  document.getElementById("viewPane").style.display = isGraph ? "none" : "block";

  if (v === "graph") {
    loadTimelineHistogram({ respectInboxFilters: false });
    renderSignedGraph();
  } else if (v === "opinions") {
    renderOpinionsFeed();
  } else if (v === "letters") {
    loadTimelineHistogram({ respectInboxFilters: true });
    renderLetterInbox();
  } else if (v === "actors") {
    renderActorsDirectory();
  } else if (v === "queue") {
    renderArchivesAndQueue();
  }
}

// ------------------------------------------------------------------ 1. Signed Social Graph
async function renderSignedGraph() {
  const reqId = ++graphReqSeq;
  const minM = Number(document.getElementById("minMentionsIn").value || 1);
  const qs = new URLSearchParams({
    archive: activeArchive,
    sign: graphSignFilter,
    min_mentions: String(minM),
    limit_nodes: "120",
  });
  appendTimeParams(qs);
  const data = await fetchJSON(`/api/social/graph?${qs}`);
  if (reqId !== graphReqSeq) return;
  const nodes = data.nodes || [];
  const edges = data.edges || [];
  const meta = document.getElementById("graphMetaLabel");
  const periodActive = hasActiveTimeFilter();
  const { lo, hi } = getNormalizedTimeRange();
  const periodSuffix = periodActive
    ? ` · ${fmtPeriodRange(lo, hi)} (${data.period_extracted_letters || 0}/${data.period_letters || 0} letters extracted)`
    : "";
  meta.textContent = `${nodes.length} people · ${edges.length} signed edges · ${data.community_count || 0} factions${periodSuffix}`;

  const container = document.getElementById("socialCy");
  if (!nodes.length) {
    if (socialCy) { socialCy.destroy(); socialCy = null; }
    if (periodActive) {
      const pTot = Number(data.period_letters || 0);
      const pExt = Number(data.period_extracted_letters || 0);
      container.innerHTML = `
        <div class="empty-state" style="padding-top:3.5rem">
          <div style="font-size:0.9rem;color:#fff;margin-bottom:0.35rem">No signed social graph edges in <b>${esc(fmtPeriodRange(lo, hi))}</b></div>
          <div>${pTot > 0
            ? `${pTot.toLocaleString()} letter(s) exist in this period (${pExt.toLocaleString()} extracted).`
            : "No dated letters fall inside this period."}</div>
          <div style="display:flex;gap:0.45rem;justify-content:center;margin-top:0.85rem;flex-wrap:wrap">
            ${pTot > 0 ? `<button class="btn primary" id="emptyPeriodOpenInboxBtn">✉️ Open ${pTot.toLocaleString()} Letters in Inbox</button>` : ""}
            <button class="btn" id="emptyPeriodResetBtn">↺ Reset Period Filter</button>
          </div>
        </div>`;
      const openBtn = document.getElementById("emptyPeriodOpenInboxBtn");
      if (openBtn) openBtn.addEventListener("click", () => switchSocialView("letters"));
      const rstBtn = document.getElementById("emptyPeriodResetBtn");
      if (rstBtn) rstBtn.addEventListener("click", () => resetTimeFilter(true));
      return;
    }
    container.innerHTML = `<div class="empty-state" style="padding-top:4rem">No signed social graph edges yet for this filter.<br/>Switch to <b>⚙️ Archives &amp; Queue</b> (or <b>✉️ Letter Inbox</b>) to extract letters with Lemonade!</div>`;
    return;
  }
  container.innerHTML = "";

  const elements = [
    ...nodes.map(n => ({
      data: {
        ...n,
        fillColor: COMMUNITY_PALETTE[Math.abs(Number(n.community_id || 0)) % COMMUNITY_PALETTE.length],
        borderColor: repColor(n.reputation),
        size: Math.min(54, 18 + Math.sqrt(Math.max(1, n.mentions)) * 8),
      },
    })),
    ...edges.map(e => ({
      data: {
        ...e,
        edgeColor: e.channel === "gossip"
          ? "#bc8cff"
          : (e.sign === "positive" ? "#3fb950" : (e.sign === "negative" ? "#f85149" : (e.sign === "mixed" ? "#e3b341" : "#6e7f99"))),
        lineStyle: e.channel === "gossip" ? "dotted" : (e.sign === "negative" ? "dashed" : "solid"),
        width: Math.min(6, 1.5 + e.count * 0.9),
      },
    })),
  ];

  if (socialCy) socialCy.destroy();
  socialCy = cytoscape({
    container,
    elements,
    style: [
      {
        selector: "node",
        style: {
          "label": "data(label)",
          "color": "#e6edf3",
          "font-size": "10px",
          "text-valign": "bottom",
          "text-margin-y": 4,
          "text-outline-width": 2,
          "text-outline-color": "#0b1017",
          "background-color": "data(fillColor)",
          "border-color": "data(borderColor)",
          "border-width": 3,
          "width": "data(size)",
          "height": "data(size)",
        },
      },
      {
        selector: "edge",
        style: {
          "curve-style": "bezier",
          "target-arrow-shape": "triangle",
          "arrow-scale": 0.9,
          "line-color": "data(edgeColor)",
          "target-arrow-color": "data(edgeColor)",
          "line-style": "data(lineStyle)",
          "width": "data(width)",
          "opacity": 0.85,
        },
      },
      {
        selector: ":selected",
        style: { "border-color": "#ffffff", "border-width": 4, "opacity": 1 },
      },
    ],
    layout: { name: "cose", animate: true, animationDuration: 450, nodeRepulsion: 9000, idealEdgeLength: 95 },
  });

  socialCy.on("tap", "node", (evt) => {
    const aid = Number(evt.target.data("actor_id"));
    document.getElementById("edgeCallout").style.display = "none";
    openActorDossier(aid);
  });
  socialCy.on("tap", "edge", (evt) => {
    const d = evt.target.data();
    const srcLbl = evt.target.source().data("label");
    const dstLbl = evt.target.target().data("label");
    const box = document.getElementById("edgeCallout");
    box.style.display = "block";
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem">
        <b style="color:#fff">${esc(srcLbl)} → ${esc(dstLbl)}</b>
        ${d.channel === "gossip" ? `<span class="badge gos">🗣️ gossip</span>` : polarityBadge(d.avg_polarity, d.sign)}
      </div>
      <div style="font-size:0.72rem;color:var(--muted);margin:0.25rem 0">${d.count} event(s) · ${esc((d.kinds || []).join(", "))}</div>
      ${(d.samples || []).map(s => `
        <div style="margin-top:0.35rem;border-top:1px solid var(--border);padding-top:0.3rem">
          <div style="color:#fff">${esc(s.summary || s.kind)} ${s.date_display || s.date_ce != null ? `<span class="badge" style="margin-left:0.2rem">${esc(s.date_display || fmtYear(s.date_ce))}</span>` : ""}</div>
          ${s.quote ? `<div class="quote-box">"${esc(s.quote)}"</div>` : ""}
          <button class="btn" data-edge-letter="${esc(s.letter_id)}" style="margin-top:0.25rem;padding:0.12rem 0.45rem;font-size:0.69rem">✉️ Open Letter</button>
        </div>
      `).join("")}
    `;
    box.querySelectorAll("[data-edge-letter]").forEach(b => {
      b.addEventListener("click", () => openLetterDrawer(b.dataset.edgeLetter));
    });
  });
}

// ------------------------------------------------------------------ 2. Gossip & Opinion Feed
let opGossipOnly = false;
let opStance = "";
let opTopic = "";
let opSearch = "";

async function renderOpinionsFeed() {
  const pane = document.getElementById("viewPane");
  pane.innerHTML = `<div class="empty-state">Loading opinions &amp; gossip feed...</div>`;
  const qs = new URLSearchParams({ archive: activeArchive, limit: "150" });
  if (opGossipOnly) qs.set("gossip_only", "true");
  if (opStance) qs.set("stance", opStance);
  if (opTopic) qs.set("topic", opTopic);
  if (opSearch.trim()) qs.set("q", opSearch.trim());

  const res = await fetchJSON(`/api/social/opinions?${qs}`);
  const items = res.items || [];
  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.75rem">
      <div>
        <b style="color:#fff;font-size:1.02rem">🗣️ Gossip, Rumors &amp; Third-Party Opinions</b>
        <div style="font-size:0.76rem;color:var(--muted)">Triadic speech acts: <b>Speaker</b> tells <b>Audience</b> something about <b>Target</b>, grounded in source quotes.</div>
      </div>
      <span class="badge gos">${items.length} record(s)</span>
    </div>
    <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;margin-bottom:0.8rem">
      <input id="opSearchIn" value="${esc(opSearch)}" placeholder="Search person, claim, or quote..." style="max-width:250px" />
      <select id="opStanceSel">
        <option value="">All Stances</option>
        ${["gossip_scandal", "accusation", "complaint", "suspicion", "anger", "praise", "trust", "sympathy", "neutral"].map(s => `<option value="${s}" ${opStance === s ? "selected" : ""}>${s}</option>`).join("")}
      </select>
      <select id="opTopicSel">
        <option value="">All Topics</option>
        ${["debt", "trade", "family_drama", "gossip", "fraud", "politics", "marriage_divorce", "health", "favor", "travel", "religion", "military"].map(t => `<option value="${t}" ${opTopic === t ? "selected" : ""}>${t}</option>`).join("")}
      </select>
      <label class="tb-opt"><input type="checkbox" id="opGossipCb" ${opGossipOnly ? "checked" : ""} /> 🗣️ Third-Party Gossip Only</label>
    </div>
    ${items.length ? items.map(o => `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap">
          <div style="display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap;font-size:0.84rem">
            <b class="clickable" data-op-aid="${o.speaker_actor_id}" style="color:#79c0ff">${esc(o.speaker_name)}</b>
            <span style="color:var(--muted)">${o.audience_name ? `told <b style="color:#dce6f5">${esc(o.audience_name)}</b>` : "wrote"} about</span>
            <b class="clickable" data-op-aid="${o.target_actor_id}" style="color:#ffd866">${esc(o.target_name)}</b>
            ${polarityBadge(o.polarity, o.stance)}
            ${o.is_gossip ? `<span class="badge gos">🗣️ gossip</span>` : ""}
            <span class="badge">${esc(o.topic)}</span>
          </div>
          <button class="btn" data-op-lid="${esc(o.letter_id)}" style="padding:0.14rem 0.5rem;font-size:0.71rem">✉️ ${esc(o.letter_title || o.letter_id)} (${esc(o.date_display || fmtYear(o.date_ce))})</button>
        </div>
        <div style="margin-top:0.35rem;color:#fff;font-size:0.83rem">${esc(o.claim)}</div>
        ${o.quote ? `<div class="quote-box">"${esc(o.quote)}"</div>` : ""}
      </div>
    `).join("") : `<div class="empty-state">No extracted opinions or gossip yet! Go to <b>⚙️ Archives &amp; Queue</b> or <b>✉️ Letter Inbox</b> to extract letters with Lemonade.</div>`}
  `;
  const sIn = document.getElementById("opSearchIn");
  sIn.addEventListener("keydown", e => { if (e.key === "Enter") { opSearch = sIn.value; renderOpinionsFeed(); } });
  document.getElementById("opStanceSel").addEventListener("change", e => { opStance = e.target.value; renderOpinionsFeed(); });
  document.getElementById("opTopicSel").addEventListener("change", e => { opTopic = e.target.value; renderOpinionsFeed(); });
  document.getElementById("opGossipCb").addEventListener("change", e => { opGossipOnly = e.target.checked; renderOpinionsFeed(); });
  pane.querySelectorAll("[data-op-aid]").forEach(el => el.addEventListener("click", () => openActorDossier(Number(el.dataset.opAid))));
  pane.querySelectorAll("[data-op-lid]").forEach(el => el.addEventListener("click", () => openLetterDrawer(el.dataset.opLid)));
}

// ------------------------------------------------------------------ 3. Letter Inbox
let letExtFilter = "";
let letTransFilter = "";
let letSearch = "";
let letPage = 0;
const LET_PAGE_SIZE = 80;
let selectedLetterIds = new Set();
let openLetterDrawerId = null;

async function enqueueSocialExtract(payload) {
  const job = await fetchJSON("/api/social/extract-batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (job && job.job_id != null) {
    socialJobsMap[job.job_id] = job;
    updateSocialJobsPane();
  }
  ensureSocialJobsStream();
  return job;
}

function renderInboxActiveQueueHtml() {
  const active = Object.values(socialJobsMap)
    .filter(j => j.status === "running" || j.status === "queued" || j.status === "paused")
    .sort((a, b) => a.job_id - b.job_id);
  const recentDone = Object.values(socialJobsMap)
    .filter(j => j.status === "done" || j.status === "failed")
    .sort((a, b) => b.job_id - a.job_id)
    .slice(0, 1);

  if (!active.length && !recentDone.length) return "";
  const sc = { queued: "#8b9bb4", running: "#58a6ff", paused: "#e3b341", done: "#3fb950", failed: "#f85149", cancelled: "#d29922" };
  const rows = [...active, ...(active.length ? [] : recentDone)].map(j => {
    const pct = Math.round((j.progress || 0) * 100);
    const col = sc[j.status] || "#8b9bb4";
    const ctrls = [];
    if (j.status === "queued" || j.status === "running") {
      ctrls.push(`<button class="btn" data-inbox-pause="${j.job_id}" style="padding:0.1rem 0.45rem;font-size:0.69rem;border-color:#e3b34188;color:#ffd866">⏸ Pause</button>`);
    } else if (j.status === "paused") {
      ctrls.push(`<button class="btn" data-inbox-resume="${j.job_id}" style="padding:0.1rem 0.48rem;font-size:0.69rem;border-color:#3fb95088;color:#7ee787">▶ Resume</button>`);
    }
    if (j.status === "queued" || j.status === "running" || j.status === "paused") {
      ctrls.push(`<button class="btn" data-inbox-cancel="${j.job_id}" style="padding:0.1rem 0.45rem;font-size:0.69rem">Cancel</button>`);
    }
    return `
      <div style="padding:0.42rem 0.55rem;background:#0e1522;border:1px solid ${col}55;border-radius:6px;margin-top:0.3rem">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
          <span style="font-size:0.76rem"><b style="color:#fff">#${j.job_id} ${esc(j.title)}</b> <span class="badge" style="color:${col};border-color:${col}66">${esc(j.status)} (${pct}%)</span></span>
          ${ctrls.length ? `<span style="display:flex;gap:0.28rem">${ctrls.join("")}</span>` : ""}
        </div>
        <div class="rep-bar" style="margin:0.28rem 0"><div class="rep-fill" style="width:${pct}%;background:${col}"></div></div>
        <div style="font-size:0.72rem;color:var(--muted)">${esc(j.message || "")}</div>
      </div>
    `;
  }).join("");

  const pausedCnt = active.filter(j => j.status === "paused").length;
  return `
    <div class="card" style="border-color:${active.length ? (pausedCnt === active.length ? "#e3b34188" : "#58a6ff88") : "#3fb95055"};margin-bottom:0.75rem">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem">
        <b style="color:${active.length ? (pausedCnt === active.length ? "#ffd866" : "#79c0ff") : "#7ee787"};font-size:0.82rem">
          ${active.length ? `⚡ Live Extraction Queue (${active.length} active${pausedCnt ? ` · ${pausedCnt} paused` : ""})` : "✓ Latest Extraction Job"}
        </b>
        <button class="btn" id="openFullQueueTabBtn" style="padding:0.12rem 0.45rem;font-size:0.7rem">Open Full Queue →</button>
      </div>
      ${rows}
    </div>
  `;
}

function updateInboxQueueBanner() {
  const slot = document.getElementById("inboxQueueSlot");
  if (!slot) return;
  slot.innerHTML = renderInboxActiveQueueHtml();
  slot.querySelectorAll("[data-inbox-pause]").forEach(b => {
    b.addEventListener("click", async () => {
      const job = await fetchJSON(`/api/social/jobs/${b.dataset.inboxPause}/pause`, { method: "POST" });
      if (job && job.job_id != null) { socialJobsMap[job.job_id] = job; updateSocialJobsPane(); }
    });
  });
  slot.querySelectorAll("[data-inbox-resume]").forEach(b => {
    b.addEventListener("click", async () => {
      const job = await fetchJSON(`/api/social/jobs/${b.dataset.inboxResume}/resume`, { method: "POST" });
      if (job && job.job_id != null) { socialJobsMap[job.job_id] = job; updateSocialJobsPane(); }
    });
  });
  slot.querySelectorAll("[data-inbox-cancel]").forEach(b => {
    b.addEventListener("click", async () => {
      await fetchJSON(`/api/social/jobs/${b.dataset.inboxCancel}/cancel`, { method: "POST" });
    });
  });
  const openBtn = document.getElementById("openFullQueueTabBtn");
  if (openBtn) openBtn.addEventListener("click", () => switchSocialView("queue"));
}

async function renderLetterInbox() {
  const reqId = ++inboxReqSeq;
  const pane = document.getElementById("viewPane");
  pane.innerHTML = `<div class="empty-state">Loading letter inbox...</div>`;
  const offset = letPage * LET_PAGE_SIZE;
  const qs = new URLSearchParams({ archive: activeArchive, limit: String(LET_PAGE_SIZE), offset: String(offset) });
  if (letExtFilter) qs.set("extracted", letExtFilter);
  if (letTransFilter) qs.set("has_translation", letTransFilter);
  if (letSearch.trim()) qs.set("q", letSearch.trim());
  appendTimeParams(qs);
  const res = await fetchJSON(`/api/social/letters?${qs}`);
  if (reqId !== inboxReqSeq) return;
  const items = res.items || [];
  const total = Number(res.total || 0);
  const totalPages = Math.max(1, Math.ceil(total / LET_PAGE_SIZE));
  if (letPage >= totalPages) {
    letPage = totalPages - 1;
  }
  const visibleIds = items.map(x => x.letter_id);
  const selCount = Array.from(selectedLetterIds).filter(id => visibleIds.includes(id)).length;
  const startN = total ? offset + 1 : 0;
  const endN = Math.min(total, offset + items.length);
  const periodActive = hasActiveTimeFilter();
  const { lo, hi } = getNormalizedTimeRange();

  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem">
      <div>
        <b style="color:#fff;font-size:1.02rem">✉️ Ancient Letter Inbox (${total.toLocaleString()})</b>
        ${periodActive ? `<span class="badge" style="margin-left:0.35rem;color:#a5d6ff;border-color:#58a6ff66">📅 ${esc(fmtPeriodRange(lo, hi))}${timeIncludeUndated ? " + undated" : ""}</span>` : ""}
        <div style="font-size:0.76rem;color:var(--muted)">Showing ${startN.toLocaleString()}–${endN.toLocaleString()} of ${total.toLocaleString()} · Select specific letters or queue batches for background Lemonade extraction.</div>
      </div>
      <button class="btn primary" id="toggleCustomLetterBtn">+ Paste Custom Letter</button>
    </div>

    <div id="inboxQueueSlot">${renderInboxActiveQueueHtml()}</div>

    <div class="card" style="border-color:#e3b34155;margin-bottom:0.75rem;padding:0.55rem 0.7rem">
      <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center">
        <b style="color:#ffd866;font-size:0.78rem;margin-right:0.2rem">⚡ Queue Extraction${periodActive ? ` (${esc(fmtPeriodRange(lo, hi))})` : ""}:</b>
        <button class="btn primary" data-inbox-q="10" style="padding:0.2rem 0.55rem;font-size:0.73rem">🚀 Next 10 Unextracted</button>
        <button class="btn primary" data-inbox-q="25" style="padding:0.2rem 0.55rem;font-size:0.73rem">🚀 Next 25</button>
        <button class="btn" data-inbox-q="0" style="padding:0.2rem 0.55rem;font-size:0.73rem;border-color:#ffd86688;color:#ffd866">⚡ Queue ALL Unextracted</button>
        <span style="border-left:1px solid var(--border);height:18px;margin:0 0.15rem"></span>
        <button class="btn" id="inboxSelAllBtn" style="padding:0.2rem 0.5rem;font-size:0.72rem">☑ Select Visible</button>
        <button class="btn" id="inboxClrSelBtn" style="padding:0.2rem 0.45rem;font-size:0.72rem;${selCount ? "" : "display:none"}">Clear</button>
        <button class="btn primary" id="inboxQueueSelBtn" style="padding:0.2rem 0.55rem;font-size:0.73rem;${selCount ? "" : "display:none"}">📥 Queue Selected (${selCount})</button>
      </div>
    </div>

    <div id="customLetterBox" class="card" style="display:none;border-color:#bc8cff77;margin-bottom:0.8rem">
      <b style="color:#e0c8ff;font-size:0.86rem">Add Any Historical Letter / Tablet / Message</b>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:0.4rem;margin:0.45rem 0">
        <input id="clTitle" placeholder="Title (e.g. Ea-nasir Copper Complaint)" />
        <input id="clArchive" value="custom_letters" placeholder="Archive name" />
        <input id="clDateCe" type="number" placeholder="Year CE (e.g. -1750)" />
        <input id="clSender" placeholder="Sender (optional)" />
        <input id="clRecip" placeholder="Recipient (optional)" />
        <input id="clPlace" placeholder="Place (e.g. Ur / Vindolanda)" />
      </div>
      <textarea id="clText" rows="4" style="width:100%" placeholder="Paste English translation or original letter text..."></textarea>
      <div style="display:flex;gap:0.5rem;align-items:center;margin-top:0.45rem">
        <label class="tb-opt"><input type="checkbox" id="clAutoExt" checked /> Extract Social Graph immediately on Lemonade</label>
        <button class="btn primary" id="saveCustomLetterBtn" style="margin-left:auto">Save Letter</button>
      </div>
    </div>

    <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;margin-bottom:0.75rem">
      <input id="letSearchIn" value="${esc(letSearch)}" placeholder="Search title, sender, recipient, text..." style="max-width:260px" />
      <select id="letExtSel" style="width:auto">
        <option value="" ${!letExtFilter ? "selected" : ""}>All Extraction States</option>
        <option value="yes" ${letExtFilter === "yes" ? "selected" : ""}>✓ Extracted Only</option>
        <option value="no" ${letExtFilter === "no" ? "selected" : ""}>⏳ Unextracted Only</option>
      </select>
      <select id="letTransSel" style="width:auto">
        <option value="" ${!letTransFilter ? "selected" : ""}>All Text Types</option>
        <option value="yes" ${letTransFilter === "yes" ? "selected" : ""}>📖 English Translated</option>
        <option value="no" ${letTransFilter === "no" ? "selected" : ""}>📜 Original Text Only</option>
      </select>
      <div style="margin-left:auto;display:flex;gap:0.3rem;align-items:center;font-size:0.74rem;color:var(--muted)">
        <button class="btn" id="letPrevBtn" ${letPage <= 0 ? "disabled" : ""} style="padding:0.16rem 0.5rem;font-size:0.72rem">← Prev</button>
        <span>Page ${letPage + 1} / ${totalPages}</span>
        <button class="btn" id="letNextBtn" ${letPage + 1 >= totalPages ? "disabled" : ""} style="padding:0.16rem 0.5rem;font-size:0.72rem">Next →</button>
      </div>
    </div>

    ${items.length ? items.map(l => {
      const checked = selectedLetterIds.has(l.letter_id);
      return `
      <div class="card" style="${checked ? "border-color:#58a6ff88;background:#162235" : ""}">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap">
          <div style="display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap">
            <input type="checkbox" data-sel-lid="${esc(l.letter_id)}" ${checked ? "checked" : ""} style="width:auto;cursor:pointer" title="Select for batch extraction queue" />
            <b style="color:#fff;font-size:0.9rem">${esc(l.title)}</b>
            <span class="badge">${esc(l.archive)}</span>
            <span class="badge">${esc(l.date_display || fmtYear(l.date_ce))}</span>
            ${l.has_english_translation ? `<span class="badge" style="color:#79c0ff;border-color:#58a6ff55">📖 EN</span>` : `<span class="badge" style="color:#d2a8ff;border-color:#bc8cff55">📜 ${esc(l.language || "Original")}</span>`}
            ${l.tone ? `<span class="badge gos">${esc(l.tone)}</span>` : ""}
            ${l.extracted ? `<span class="badge pos">✓ ${l.interaction_count || 0} edges · ${l.opinion_count || 0} opinions</span>` : `<span class="badge warn">⏳ unextracted</span>`}
          </div>
          <div style="display:flex;gap:0.3rem;flex-wrap:wrap">
            <button class="btn primary" data-ext-lid="${esc(l.letter_id)}" style="padding:0.16rem 0.52rem;font-size:0.71rem" title="Enqueue this letter for background Lemonade extraction">${l.extracted ? "↻ Queue Re-extract" : "🧠 Queue Extract"}</button>
            <button class="btn" data-open-lid="${esc(l.letter_id)}" style="padding:0.16rem 0.5rem;font-size:0.71rem">📖 Read</button>
          </div>
        </div>
        ${(l.sender_raw || l.recipient_raw || l.origin_place || l.dest_place) ? `
          <div style="font-size:0.74rem;color:var(--muted);margin-top:0.25rem">
            ${(l.sender_raw || l.recipient_raw) ? `<b>${esc(l.sender_raw || "?")}</b> → <b>${esc(l.recipient_raw || "?")}</b>` : ""}
            ${(l.origin_place || l.dest_place) ? ` · 📍 ${esc(l.origin_place || "?")} → ${esc(l.dest_place || "?")}` : ""}
          </div>` : ""}
        ${l.english_summary ? `<div style="font-size:0.79rem;color:#c9d6e8;margin-top:0.3rem">${esc(l.english_summary)}</div>` : ""}
        ${(l.topics || []).length ? `<div class="chips" style="margin-top:0.35rem">${l.topics.map(t => `<span class="chip">${esc(t)}</span>`).join("")}</div>` : ""}
      </div>
    `;
    }).join("") : (periodActive
      ? `<div class="empty-state">No letters match <b>${esc(fmtPeriodRange(lo, hi))}</b>${letSearch.trim() ? ` for "${esc(letSearch.trim())}"` : ""}.<br/><button class="btn" id="inboxEmptyResetPeriodBtn" style="margin-top:0.65rem">↺ Reset Period Filter</button></div>`
      : `<div class="empty-state">No letters loaded yet. Open <b>⚙️ Archives &amp; Queue</b> to ingest Cairo Genizah, Vindolanda, Zenon, or Oxyrhynchus letters — or paste a custom letter above!</div>`)}
  `;

  updateInboxQueueBanner();

  const inboxEmptyResetBtn = document.getElementById("inboxEmptyResetPeriodBtn");
  if (inboxEmptyResetBtn) {
    inboxEmptyResetBtn.addEventListener("click", () => resetTimeFilter(true));
  }

  function _syncSelectionButtons() {
    const cnt = Array.from(selectedLetterIds).filter(id => visibleIds.includes(id)).length;
    const qBtn = document.getElementById("inboxQueueSelBtn");
    const cBtn = document.getElementById("inboxClrSelBtn");
    if (qBtn) {
      qBtn.style.display = cnt ? "inline-flex" : "none";
      qBtn.textContent = `📥 Queue Selected (${cnt})`;
    }
    if (cBtn) cBtn.style.display = cnt ? "inline-flex" : "none";
  }

  pane.querySelectorAll("[data-sel-lid]").forEach(cb => {
    cb.addEventListener("change", () => {
      if (cb.checked) selectedLetterIds.add(cb.dataset.selLid);
      else selectedLetterIds.delete(cb.dataset.selLid);
      _syncSelectionButtons();
    });
  });
  document.getElementById("inboxSelAllBtn").addEventListener("click", () => {
    items.filter(l => !l.extracted).forEach(l => selectedLetterIds.add(l.letter_id));
    if (!selectedLetterIds.size) items.forEach(l => selectedLetterIds.add(l.letter_id));
    renderLetterInbox();
  });
  document.getElementById("inboxClrSelBtn").addEventListener("click", () => {
    selectedLetterIds.clear();
    renderLetterInbox();
  });
  document.getElementById("inboxQueueSelBtn").addEventListener("click", async () => {
    const ids = Array.from(selectedLetterIds).filter(id => visibleIds.includes(id));
    if (!ids.length) return;
    const btn = document.getElementById("inboxQueueSelBtn");
    btn.disabled = true;
    btn.textContent = "Queuing...";
    try {
      const model = document.getElementById("socialModelSelect").value || null;
      await enqueueSocialExtract({ archive: activeArchive, letter_ids: ids, model, reextract: true });
      selectedLetterIds.clear();
      renderLetterInbox();
    } catch (err) {
      alert("Queue failed: " + err.message);
      btn.disabled = false;
      btn.textContent = `📥 Queue Selected (${ids.length})`;
    }
  });
  pane.querySelectorAll("[data-inbox-q]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const lim = Number(btn.dataset.inboxQ);
      const model = document.getElementById("socialModelSelect").value || null;
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Queuing...";
      try {
        const { lo, hi } = getNormalizedTimeRange();
        const payload = { archive: activeArchive, limit: lim, model };
        if (lo !== null) payload.date_from = lo;
        if (hi !== null) payload.date_to = hi;
        if (lo !== null || hi !== null) payload.include_undated = Boolean(timeIncludeUndated);
        await enqueueSocialExtract(payload);
        btn.textContent = "Queued ✓";
      } catch (err) {
        alert("Queue failed: " + err.message);
        btn.textContent = orig;
        btn.disabled = false;
        return;
      }
      setTimeout(() => { btn.disabled = false; btn.textContent = orig; }, 1200);
    });
  });

  document.getElementById("toggleCustomLetterBtn").addEventListener("click", () => {
    const b = document.getElementById("customLetterBox");
    b.style.display = b.style.display === "none" ? "block" : "none";
  });
  document.getElementById("saveCustomLetterBtn").addEventListener("click", async () => {
    const btn = document.getElementById("saveCustomLetterBtn");
    const title = document.getElementById("clTitle").value.trim();
    const txt = document.getElementById("clText").value.trim();
    if (!title || !txt) return alert("Enter a title and letter text.");
    btn.disabled = true;
    btn.textContent = "Saving...";
    try {
      const yr = document.getElementById("clDateCe").value.trim();
      const model = document.getElementById("socialModelSelect").value || null;
      const out = await fetchJSON("/api/social/letters/custom", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          archive: document.getElementById("clArchive").value.trim() || "custom_letters",
          sender_raw: document.getElementById("clSender").value.trim(),
          recipient_raw: document.getElementById("clRecip").value.trim(),
          origin_place: document.getElementById("clPlace").value.trim(),
          date_ce: yr ? Number(yr) : null,
          english_text: txt,
          raw_text: txt,
          auto_extract: Boolean(document.getElementById("clAutoExt").checked),
          model,
        }),
      });
      await loadSocialStats();
      await loadActorsSidebar();
      loadTimelineHistogram({ respectInboxFilters: true });
      renderLetterInbox();
      if (out.letter_id) openLetterDrawer(out.letter_id);
    } catch (err) {
      alert("Failed: " + err.message);
      btn.disabled = false;
      btn.textContent = "Save Letter";
    }
  });

  const sIn = document.getElementById("letSearchIn");
  sIn.addEventListener("keydown", e => {
    if (e.key === "Enter") {
      letSearch = sIn.value;
      letPage = 0;
      loadTimelineHistogram({ respectInboxFilters: true });
      renderLetterInbox();
    }
  });
  document.getElementById("letExtSel").addEventListener("change", e => {
    letExtFilter = e.target.value;
    letPage = 0;
    loadTimelineHistogram({ respectInboxFilters: true });
    renderLetterInbox();
  });
  document.getElementById("letTransSel").addEventListener("change", e => {
    letTransFilter = e.target.value;
    letPage = 0;
    loadTimelineHistogram({ respectInboxFilters: true });
    renderLetterInbox();
  });
  document.getElementById("letPrevBtn").addEventListener("click", () => { if (letPage > 0) { letPage -= 1; renderLetterInbox(); } });
  document.getElementById("letNextBtn").addEventListener("click", () => { if (letPage + 1 < totalPages) { letPage += 1; renderLetterInbox(); } });
  pane.querySelectorAll("[data-open-lid]").forEach(b => b.addEventListener("click", () => openLetterDrawer(b.dataset.openLid)));
  pane.querySelectorAll("[data-ext-lid]").forEach(b => {
    b.addEventListener("click", async () => {
      const orig = b.textContent;
      b.disabled = true;
      b.textContent = "Queuing...";
      try {
        const model = document.getElementById("socialModelSelect").value || null;
        await enqueueSocialExtract({
          archive: activeArchive,
          letter_ids: [b.dataset.extLid],
          model,
          reextract: true,
        });
        b.textContent = "Queued ✓";
        setTimeout(() => { b.disabled = false; b.textContent = orig; }, 1400);
      } catch (err) {
        alert("Queue failed: " + err.message);
        b.disabled = false;
        b.textContent = orig;
      }
    });
  });
}

// ------------------------------------------------------------------ 4. People, Doppelgänger Finder & Prosopography Skeptic
let doppShowDismissed = false;
let doppMinScore = 0.40;

function doppVerdictBadge(audit) {
  if (!audit) return `<span class="badge">Uninvestigated</span>`;
  const v = audit.verdict || "uncertain";
  const pct = Math.round((audit.confidence || 0) * 100);
  if (v === "same_person") return `<span class="badge pos">✅ Same Person (${pct}%)</span>`;
  if (v === "likely_same") return `<span class="badge pos">🟢 Likely Same (${pct}%)</span>`;
  if (v === "distinct_relatives") return `<span class="badge warn">👥 Distinct Relatives (${pct}%)</span>`;
  if (v === "distinct_people") return `<span class="badge neg">✕ Distinct People (${pct}%)</span>`;
  return `<span class="badge">🤔 Uncertain (${pct}%)</span>`;
}

async function renderActorsDirectory() {
  const pane = document.getElementById("viewPane");
  pane.innerHTML = `<div class="empty-state">Scanning people &amp; doppelgänger suspects...</div>`;
  const [res, doppRes] = await Promise.all([
    fetchJSON(`/api/social/actors?archive=${encodeURIComponent(activeArchive)}&sort=mentions&limit=100`),
    fetchJSON(`/api/social/doppelgangers?archive=${encodeURIComponent(activeArchive)}&min_score=${doppMinScore}&limit=40&include_dismissed=${doppShowDismissed}`),
  ]);
  const items = res.items || [];
  const suspects = doppRes.candidates || [];

  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.75rem">
      <div>
        <b style="color:#fff;font-size:1.02rem">🕵️ Doppelgänger Finder &amp; Prosopography Skeptic</b>
        <div style="font-size:0.76rem;color:var(--muted)">Detect duplicate identities (kunya vs full name, Hebrew/Arabic spelling variants, shared circles) to merge — AND audit high-mention hubs for conflated homonyms.</div>
      </div>
    </div>

    <div class="card" style="border-color:#bc8cff77;margin-bottom:0.9rem">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.55rem">
        <div>
          <b style="color:#e0c8ff;font-size:0.92rem">🕵️ Suspected Doppelgängers (${suspects.length}${doppRes.total_detected > suspects.length ? ` of ${doppRes.total_detected}` : ""} pairs · ${doppRes.scanned_actors || 0} people scanned)</b>
          <div style="font-size:0.73rem;color:var(--muted)">Flags transliteration variants, shortened/kunya names &amp; shared contacts while guarding against father-son &amp; different-patronymic traps.</div>
        </div>
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center">
          <select id="doppMinSel" style="width:auto;font-size:0.73rem">
            <option value="0.65" ${doppMinScore === 0.65 ? "selected" : ""}>Strict (≥65%)</option>
            <option value="0.40" ${doppMinScore === 0.40 ? "selected" : ""}>Balanced (≥40%)</option>
            <option value="0.30" ${doppMinScore === 0.30 ? "selected" : ""}>Broad (≥30%)</option>
          </select>
          <label class="tb-opt" style="font-size:0.73rem"><input type="checkbox" id="doppShowDisCb" ${doppShowDismissed ? "checked" : ""} /> Show Dismissed</label>
          <button class="btn primary" id="doppQueueTopBtn" style="font-size:0.73rem;padding:0.2rem 0.55rem">🚀 Queue LLM Investigation (Top 5)</button>
        </div>
      </div>

      <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;font-size:0.75rem;padding:0.45rem 0.55rem;background:#0e1522;border:1px solid var(--border);border-radius:6px;margin-bottom:0.6rem">
        <b style="color:#79c0ff">Manual Pair Check / Merge:</b>
        <input id="mergeKeepId" type="number" placeholder="Actor A ID" style="width:105px" />
        <span>↔</span>
        <input id="mergeDropId" type="number" placeholder="Actor B ID" style="width:105px" />
        <button class="btn" id="runManualInvestigateBtn" style="border-color:#bc8cff88;color:#e0c8ff;font-size:0.72rem">🕵️ Investigate Pair (LLM)</button>
        <button class="btn primary" id="runMergeActorsBtn" style="font-size:0.72rem" title="Keep Actor A and absorb Actor B into A">🔗 Merge (Keep A ← B)</button>
      </div>

      ${suspects.length ? suspects.map(c => {
        const a = c.actor_a;
        const b = c.actor_b;
        const au = c.audit;
        const pct = Math.round((c.score || 0) * 100);
        const recKeep = au && au.recommended_keep_id ? Number(au.recommended_keep_id) : (a.canonical_name.length >= b.canonical_name.length ? a.actor_id : b.actor_id);
        const borderCol = au
          ? (au.verdict === "same_person" || au.verdict === "likely_same" ? "#3fb95099" : (au.verdict === "distinct_people" || au.verdict === "distinct_relatives" ? "#f8514955" : "#e3b34166"))
          : (c.patronymic_conflict ? "#f0883e55" : "#bc8cff55");
        return `
          <div class="card" style="border-color:${borderCol};margin-bottom:0.45rem;${au && au.dismissed ? "opacity:0.55" : ""}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap">
              <div style="font-size:0.84rem;display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap">
                <span class="badge gos" title="Algorithmic match score">${pct}% match</span>
                <b class="clickable" data-dir-aid="${a.actor_id}" style="color:#79c0ff">#${a.actor_id} ${esc(a.canonical_name)}</b>
                <span style="color:var(--muted)">(${a.letter_count}L)</span>
                <span style="color:#e0c8ff;font-weight:700">↔</span>
                <b class="clickable" data-dir-aid="${b.actor_id}" style="color:#ffd866">#${b.actor_id} ${esc(b.canonical_name)}</b>
                <span style="color:var(--muted)">(${b.letter_count}L)</span>
                ${doppVerdictBadge(au)}
              </div>
              <div style="display:flex;gap:0.3rem;flex-wrap:wrap">
                <button class="btn" data-dopp-inv="${a.actor_id}:${b.actor_id}" style="border-color:#bc8cff88;color:#e0c8ff;padding:0.15rem 0.48rem;font-size:0.71rem">${au ? "↻ Re-investigate" : "🕵️ Investigate (LLM)"}</button>
                <button class="btn primary" data-dopp-merge="${recKeep}:${recKeep === a.actor_id ? b.actor_id : a.actor_id}" style="padding:0.15rem 0.5rem;font-size:0.71rem" title="Merge into #${recKeep}">🔗 Merge → #${recKeep}</button>
                <button class="btn" data-dopp-merge="${recKeep === a.actor_id ? b.actor_id : a.actor_id}:${recKeep}" style="padding:0.15rem 0.42rem;font-size:0.69rem" title="Merge into the other actor instead">Keep #${recKeep === a.actor_id ? b.actor_id : a.actor_id}</button>
                <button class="btn" data-dopp-dis="${a.actor_id}:${b.actor_id}:${au && au.dismissed ? "0" : "1"}" style="padding:0.15rem 0.42rem;font-size:0.7rem">${au && au.dismissed ? "↩ Restore" : "✕ Dismiss"}</button>
              </div>
            </div>
            <div class="chips" style="margin-top:0.3rem">
              ${(c.signals || []).map(sig => `<span class="chip" style="${sig.startsWith("⚠") ? "border-color:#f0883e88;color:#ffa657" : ""}">${esc(sig)}</span>`).join("")}
            </div>
            ${au && au.summary ? `
              <div style="margin-top:0.38rem;padding:0.4rem 0.55rem;background:#0e1522;border-left:3px solid ${borderCol};border-radius:4px;font-size:0.75rem">
                <div style="color:#fff">${esc(au.summary)}</div>
                ${(au.evidence_for || []).length ? `<div style="color:#7ee787;font-size:0.72rem;margin-top:0.2rem"><b>For merging:</b> ${esc(au.evidence_for.join(" · "))}</div>` : ""}
                ${(au.evidence_against || []).length ? `<div style="color:#ffa657;font-size:0.72rem;margin-top:0.15rem"><b>Cautions:</b> ${esc(au.evidence_against.join(" · "))}</div>` : ""}
              </div>` : ""}
          </div>
        `;
      }).join("") : `<div style="font-size:0.78rem;color:var(--muted);padding:0.4rem 0">No suspected doppelgängers at ≥${Math.round(doppMinScore * 100)}% threshold. Try lowering to Broad (≥30%) or enter two IDs manually above!</div>`}
    </div>

    <div class="section-title" style="margin-top:0.5rem">👤 All Extracted People &amp; Homonym Skeptic (${items.length})</div>
    ${items.length ? items.map(a => {
      const rep = Number(a.reputation_score || 0);
      return `
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
            <div class="clickable" data-dir-aid="${a.actor_id}">
              <b style="color:#fff;font-size:0.9rem">#${a.actor_id} · ${esc(a.canonical_name)}</b>
              ${a.patronymic_or_role ? `<span style="color:var(--muted);margin-left:0.35rem">${esc(a.patronymic_or_role)}</span>` : ""}
              <span class="badge" style="margin-left:0.35rem">${esc(a.archive)}</span>
              ${polarityBadge(rep, "rep")}
              ${a.gossip_about_count ? `<span class="badge gos">🗣️ ${a.gossip_about_count} gossip</span>` : ""}
              ${a.skeptic_verdict ? `<span class="badge ${a.skeptic_verdict === "coherent" ? "pos" : "warn"}">🧐 ${esc(a.skeptic_verdict)}</span>` : ""}
            </div>
            <button class="btn" data-sk-aid="${a.actor_id}" style="border-color:#f0883e88;color:#ffa657;font-size:0.72rem">🧐 Skeptic Identity Audit</button>
          </div>
          <div style="font-size:0.74rem;color:var(--muted);margin-top:0.25rem">
            ${a.letter_count} letters · ${a.mention_count} mentions · Span: ${fmtYear(a.date_min_ce)} – ${fmtYear(a.date_max_ce)}
            ${(a.places || []).length ? ` · 📍 ${esc(a.places.join(", "))}` : ""}
          </div>
          ${a.skeptic_summary ? `<div style="font-size:0.75rem;color:#ffd866;margin-top:0.25rem"><b>Skeptic:</b> ${esc(a.skeptic_summary)}</div>` : ""}
        </div>
      `;
    }).join("") : `<div class="empty-state">No actors yet. Extract some letters first!</div>`}
  `;

  document.getElementById("doppMinSel").addEventListener("change", e => {
    doppMinScore = Number(e.target.value);
    renderActorsDirectory();
  });
  document.getElementById("doppShowDisCb").addEventListener("change", e => {
    doppShowDismissed = e.target.checked;
    renderActorsDirectory();
  });
  document.getElementById("doppQueueTopBtn").addEventListener("click", async () => {
    const btn = document.getElementById("doppQueueTopBtn");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Queuing...";
    try {
      const model = document.getElementById("socialModelSelect").value || null;
      const job = await fetchJSON("/api/social/doppelgangers/investigate-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ archive: activeArchive, limit: 5, min_score: doppMinScore, model }),
      });
      if (job && job.job_id != null) {
        socialJobsMap[job.job_id] = job;
        updateSocialJobsPane();
      }
      ensureSocialJobsStream();
      btn.textContent = "Queued ✓";
      setTimeout(() => { btn.disabled = false; btn.textContent = orig; }, 1400);
    } catch (err) {
      alert("Queue failed: " + err.message);
      btn.disabled = false;
      btn.textContent = orig;
    }
  });

  document.getElementById("runManualInvestigateBtn").addEventListener("click", async () => {
    const aId = Number(document.getElementById("mergeKeepId").value);
    const bId = Number(document.getElementById("mergeDropId").value);
    if (!aId || !bId) return alert("Enter both Actor A ID and Actor B ID.");
    const btn = document.getElementById("runManualInvestigateBtn");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "🕵️ Investigating...";
    try {
      const model = document.getElementById("socialModelSelect").value || null;
      await fetchJSON("/api/social/doppelgangers/investigate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ actor_a_id: aId, actor_b_id: bId, model }),
      });
      renderActorsDirectory();
    } catch (err) {
      alert("Investigation failed: " + err.message);
      btn.disabled = false;
      btn.textContent = orig;
    }
  });

  document.getElementById("runMergeActorsBtn").addEventListener("click", async () => {
    const keepId = Number(document.getElementById("mergeKeepId").value);
    const dropId = Number(document.getElementById("mergeDropId").value);
    if (!keepId || !dropId) return alert("Enter both actor IDs.");
    try {
      await fetchJSON("/api/social/actors/merge", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ keep_actor_id: keepId, merge_actor_id: dropId }),
      });
      await loadSocialStats();
      await loadActorsSidebar();
      renderActorsDirectory();
    } catch (err) {
      alert("Merge failed: " + err.message);
    }
  });

  pane.querySelectorAll("[data-dopp-inv]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const [aId, bId] = btn.dataset.doppInv.split(":").map(Number);
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "🕵️ Investigating...";
      try {
        const model = document.getElementById("socialModelSelect").value || null;
        await fetchJSON("/api/social/doppelgangers/investigate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ actor_a_id: aId, actor_b_id: bId, model }),
        });
        renderActorsDirectory();
      } catch (err) {
        alert("Investigation failed: " + err.message);
        btn.disabled = false;
        btn.textContent = orig;
      }
    });
  });

  pane.querySelectorAll("[data-dopp-merge]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const [keepId, dropId] = btn.dataset.doppMerge.split(":").map(Number);
      if (!confirm(`Merge actor #${dropId} into #${keepId}? All mentions, interactions & opinions will be combined cleanly.`)) return;
      btn.disabled = true;
      btn.textContent = "Merging...";
      try {
        await fetchJSON("/api/social/actors/merge", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ keep_actor_id: keepId, merge_actor_id: dropId }),
        });
        await loadSocialStats();
        await loadActorsSidebar();
        renderActorsDirectory();
      } catch (err) {
        alert("Merge failed: " + err.message);
        btn.disabled = false;
      }
    });
  });

  pane.querySelectorAll("[data-dopp-dis]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const [aId, bId, disFlag] = btn.dataset.doppDis.split(":").map(Number);
      try {
        await fetchJSON("/api/social/doppelgangers/dismiss", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ actor_a_id: aId, actor_b_id: bId, dismissed: Boolean(disFlag) }),
        });
        renderActorsDirectory();
      } catch (err) {
        alert("Dismiss failed: " + err.message);
      }
    });
  });

  pane.querySelectorAll("[data-dir-aid]").forEach(el => el.addEventListener("click", () => openActorDossier(Number(el.dataset.dirAid))));
  pane.querySelectorAll("[data-sk-aid]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const aid = Number(btn.dataset.skAid);
      btn.disabled = true;
      btn.textContent = "🧐 Auditing...";
      try {
        const model = document.getElementById("socialModelSelect").value || null;
        await fetchJSON(`/api/social/actors/${aid}/skeptic`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model }),
        });
        await loadActorsSidebar();
        renderActorsDirectory();
        openActorDossier(aid);
      } catch (err) {
        alert("Skeptic audit failed: " + err.message);
        btn.disabled = false;
        btn.textContent = "🧐 Retry Audit";
      }
    });
  });
}

// ------------------------------------------------------------------ 5. Archives & Extraction Queue
function renderSocialJobsHtml() {
  const jobs = Object.values(socialJobsMap).sort((a, b) => b.job_id - a.job_id).slice(0, 20);
  if (!jobs.length) return `<div class="empty-state" style="padding:0.8rem">No social jobs queued yet.</div>`;
  const sc = { queued: "#8b9bb4", running: "#58a6ff", paused: "#e3b341", done: "#3fb950", failed: "#f85149", cancelled: "#d29922" };
  return jobs.map(j => {
    const pct = Math.round((j.progress || 0) * 100);
    const col = sc[j.status] || "#8b9bb4";
    const ctrls = [];
    if (j.status === "queued" || j.status === "running") {
      ctrls.push(`<button class="btn" data-soc-pause="${j.job_id}" style="padding:0.12rem 0.48rem;font-size:0.7rem;border-color:#e3b34188;color:#ffd866">⏸ Pause</button>`);
    } else if (j.status === "paused") {
      ctrls.push(`<button class="btn" data-soc-resume="${j.job_id}" style="padding:0.12rem 0.5rem;font-size:0.7rem;border-color:#3fb95088;color:#7ee787">▶ Resume</button>`);
    }
    if (j.status === "queued" || j.status === "running" || j.status === "paused") {
      ctrls.push(`<button class="btn" data-soc-cancel="${j.job_id}" style="padding:0.12rem 0.45rem;font-size:0.7rem">Cancel</button>`);
    }
    return `
      <div class="card" style="border-color:${col}66">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
          <span><b style="color:#fff">#${j.job_id} ${esc(j.title)}</b> <span class="badge" style="color:${col};border-color:${col}66">${esc(j.status)} (${pct}%)</span></span>
          ${ctrls.length ? `<span style="display:flex;gap:0.3rem">${ctrls.join("")}</span>` : ""}
        </div>
        <div class="rep-bar" style="margin:0.35rem 0"><div class="rep-fill" style="width:${pct}%;background:${col}"></div></div>
        <div style="font-size:0.75rem;color:var(--text)">${esc(j.message || "")}</div>
        ${j.error ? `<div style="font-size:0.72rem;color:#ff8b85">${esc(j.error)}</div>` : ""}
      </div>
    `;
  }).join("");
}

function updateQueueHeaderBadge() {
  const b = document.getElementById("queueTabBadge");
  if (!b) return;
  const active = Object.values(socialJobsMap).filter(j => j.status === "running" || j.status === "queued").length;
  const paused = Object.values(socialJobsMap).filter(j => j.status === "paused").length;
  if (active > 0) {
    b.style.display = "inline-flex";
    b.style.background = "#14385c";
    b.style.color = "#79c0ff";
    b.style.borderColor = "#58a6ff88";
    b.textContent = paused ? `${active} active · ${paused} paused` : `${active} active`;
  } else if (paused > 0) {
    b.style.display = "inline-flex";
    b.style.background = "#3b2e0e";
    b.style.color = "#ffd866";
    b.style.borderColor = "#e3b34188";
    b.textContent = `⏸ ${paused} paused`;
  } else {
    b.style.display = "none";
  }
}

function updateSocialJobsPane() {
  updateQueueHeaderBadge();
  updateInboxQueueBanner();
  const slot = document.getElementById("socialJobsSlot");
  if (!slot) return;
  slot.innerHTML = renderSocialJobsHtml();
  slot.querySelectorAll("[data-soc-pause]").forEach(b => {
    b.addEventListener("click", async () => {
      const job = await fetchJSON(`/api/social/jobs/${b.dataset.socPause}/pause`, { method: "POST" });
      if (job && job.job_id != null) { socialJobsMap[job.job_id] = job; updateSocialJobsPane(); }
    });
  });
  slot.querySelectorAll("[data-soc-resume]").forEach(b => {
    b.addEventListener("click", async () => {
      const job = await fetchJSON(`/api/social/jobs/${b.dataset.socResume}/resume`, { method: "POST" });
      if (job && job.job_id != null) { socialJobsMap[job.job_id] = job; updateSocialJobsPane(); }
    });
  });
  slot.querySelectorAll("[data-soc-cancel]").forEach(b => {
    b.addEventListener("click", async () => {
      await fetchJSON(`/api/social/jobs/${b.dataset.socCancel}/cancel`, { method: "POST" });
    });
  });
}

let socialPollTimer = null;

function ensureSocialPollFallback() {
  if (socialPollTimer) return;
  socialPollTimer = setInterval(async () => {
    const hasActive = Object.values(socialJobsMap).some(j => j.status === "running" || j.status === "queued");
    if (!hasActive) return;
    try {
      const jobs = await fetchJSON("/api/social/jobs?limit=30");
      let anyFinished = false;
      jobs.forEach(j => {
        const prev = socialJobsMap[j.job_id];
        if (prev && (prev.status === "running" || prev.status === "queued") && j.status === "done") anyFinished = true;
        socialJobsMap[j.job_id] = j;
      });
      updateSocialJobsPane();
      if (anyFinished) {
        loadSocialStats();
        loadActorsSidebar();
        if (socialView === "letters") {
          loadTimelineHistogram({ respectInboxFilters: true });
          renderLetterInbox();
        }
        if (socialView === "graph") {
          loadTimelineHistogram({ respectInboxFilters: false });
          renderSignedGraph();
        }
        if (socialView === "opinions") renderOpinionsFeed();
        if (socialView === "actors") renderActorsDirectory();
        if (openLetterDrawerId) openLetterDrawer(openLetterDrawerId);
      }
    } catch {}
  }, 4500);
}

function ensureSocialJobsStream() {
  ensureSocialPollFallback();
  if (socialSse && socialSse.readyState !== EventSource.CLOSED) return;
  const streamUrl = window.location.pathname.startsWith("/social") ? "/api/jobs/stream" : "/api/social/jobs/stream";
  socialSse = new EventSource(streamUrl);
  socialSse.onmessage = (evt) => {
    try {
      const msg = JSON.parse(evt.data);
      if (msg.event === "connected" && Array.isArray(msg.jobs)) {
        msg.jobs.filter(j => String(j.job_type || "").startsWith("social_")).forEach(j => { socialJobsMap[j.job_id] = j; });
        updateSocialJobsPane();
      } else if (msg.event === "job_update" && msg.job && String(msg.job.job_type || "").startsWith("social_")) {
        socialJobsMap[msg.job.job_id] = msg.job;
        updateSocialJobsPane();
        if (msg.job.status === "done" || (msg.job.status === "running" && String(msg.job.message || "").includes("✓"))) {
          loadSocialStats();
          loadActorsSidebar();
          if (msg.job.status === "done" && socialView === "letters") {
            loadTimelineHistogram({ respectInboxFilters: true });
            renderLetterInbox();
          }
          if (msg.job.status === "done" && socialView === "graph") {
            loadTimelineHistogram({ respectInboxFilters: false });
            renderSignedGraph();
          }
          if (msg.job.status === "done" && socialView === "opinions") renderOpinionsFeed();
          if (msg.job.status === "done" && socialView === "actors") renderActorsDirectory();
          if (msg.job.status === "done" && openLetterDrawerId) openLetterDrawer(openLetterDrawerId);
        }
      }
    } catch {}
  };
}

async function renderArchivesAndQueue() {
  const pane = document.getElementById("viewPane");
  pane.innerHTML = `
    <div style="margin-bottom:0.8rem">
      <b style="color:#fff;font-size:1.04rem">⚙️ Open Ancient Letter Archives &amp; Extraction Queue</b>
      <div style="font-size:0.76rem;color:var(--muted)">Ingest real open correspondence corpora into <code>data/social.db</code> and run Lemonade LLM extraction to populate the signed social graph &amp; gossip feed.</div>
    </div>

    <div class="grid-auto" style="margin-bottom:0.9rem">
      <div class="card" style="border-color:#3fb95066">
        <b style="color:#7ee787;font-size:0.88rem">📜 Cairo Genizah Personal Letters (Instant Local)</b>
        <div style="font-size:0.74rem;color:var(--muted);margin:0.3rem 0 0.5rem">Ingests real 10th–13th c. personal, family, communal &amp; merchant letters directly from your local Princeton Geniza Project cache (with scholarly English translations!).</div>
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
          <input id="pgpTopicIn" placeholder="Optional focus (e.g. family, debt, nahray)..." style="flex:1;min-width:130px" />
          <button class="btn primary" data-ingest-arch="cairo_genizah_letters" data-max="250">Ingest Next 250</button>
          <button class="btn" data-ingest-arch="cairo_genizah_letters" data-max="0" style="border-color:#3fb95088;color:#7ee787">Load All Local</button>
        </div>
      </div>

      <div class="card" style="border-color:#f0883e77">
        <b style="color:#ffa657;font-size:0.88rem">🕵️ Assyrian Palace Spy &amp; Conspiracy Archives (Oracc SAAo, ~715–670 BCE)</b>
        <div style="font-size:0.74rem;color:var(--muted);margin:0.3rem 0 0.5rem">Neo-Assyrian cuneiform intelligence reports, Urartu border spies, palace astrologers backstabbing rivals, and Esarhaddon's informants — with official Oracc scholarly English translations!</div>
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
          <button class="btn primary" data-ingest-arch="assyrian_spy_reports_saa05" data-max="0">SAA 5: Urartu Spies</button>
          <button class="btn" data-ingest-arch="assyrian_informants_saa16" data-max="0">SAA 16: Informants</button>
          <button class="btn" data-ingest-arch="assyrian_palace_scholars_saa10" data-max="0">SAA 10: Court Scholars</button>
          <button class="btn" data-ingest-arch="assyrian_state_intel_saa01" data-max="0">SAA 1: Sargon Intel</button>
        </div>
      </div>

      <div class="card" style="border-color:#e3b34177">
        <b style="color:#ffd866;font-size:0.88rem">👑 Amarna Diplomatic Letters (Bronze Age, ~1350 BCE)</b>
        <div style="font-size:0.74rem;color:var(--muted);margin:0.3rem 0 0.5rem">Levantine vassals &amp; Great Kings writing to Pharaohs Amenhotep III &amp; Akhenaten — treason accusations, stolen brides, gold complaints &amp; pleas for chariots (Oracc <code>aemw/amarna</code>).</div>
        <button class="btn primary" data-ingest-arch="amarna_diplomatic_letters" data-max="0">Load Amarna Letters (Oracc)</button>
      </div>

      <div class="card" style="border-color:#58a6ff66">
        <b style="color:#79c0ff;font-size:0.88rem">🛡️ Vindolanda Tablets (Roman Britain, ~100 CE)</b>
        <div style="font-size:0.74rem;color:var(--muted);margin:0.3rem 0 0.5rem">Roman frontier fort mail from Hadrian's Wall (birthday invites, socks &amp; beer requests, officer banter) via official <code>papyri/idp.data</code> EpiDoc XML.</div>
        <button class="btn primary" data-ingest-arch="vindolanda_tablets" data-max="120">Fetch &amp; Ingest Vindolanda</button>
      </div>

      <div class="card" style="border-color:#bc8cff66">
        <b style="color:#e0c8ff;font-size:0.88rem">🏛️ Zenon &amp; Oxyrhynchus Greek Letters</b>
        <div style="font-size:0.74rem;color:var(--muted);margin:0.3rem 0 0.5rem">Ptolemaic &amp; Roman Egyptian private letters (bribes, runaway workers, spoiled kids, village disputes) via <code>papyri/idp.data</code>.</div>
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
          <button class="btn primary" data-ingest-arch="zenon_archive" data-max="100">Fetch Zenon (100)</button>
          <button class="btn" data-ingest-arch="oxyrhynchus_letters" data-max="100">Fetch Oxyrhynchus (100)</button>
        </div>
      </div>
    </div>

    <div class="card" style="border-color:#e3b34166;margin-bottom:0.9rem">
      <b style="color:#ffd866;font-size:0.9rem">🧠 Full-Auto Lemonade Social Graph &amp; Gossip Extractor</b>
      <div style="font-size:0.75rem;color:var(--muted);margin:0.25rem 0 0.5rem">Extracts people, directed trust/grudge edges, third-party gossip triples, tone &amp; summaries for unextracted letters in the active archive (<code>${esc(activeArchive)}</code>).</div>
      <div style="display:flex;gap:0.4rem;flex-wrap:wrap">
        <button class="btn primary" data-batch-ext="10">🚀 Extract Next 10 Letters</button>
        <button class="btn primary" data-batch-ext="25">🚀 Extract Next 25 Letters</button>
        <button class="btn" data-batch-ext="0" style="border-color:#ffd86688;color:#ffd866">⚡ Extract ALL Unextracted</button>
      </div>
    </div>

    <div class="section-title">Live Social Processing Queue</div>
    <div id="socialJobsSlot">Loading queue...</div>
  `;

  ensureSocialJobsStream();
  const initJobs = await fetchJSON("/api/social/jobs?limit=30");
  initJobs.forEach(j => { socialJobsMap[j.job_id] = j; });
  updateSocialJobsPane();

  pane.querySelectorAll("[data-ingest-arch]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const arch = btn.dataset.ingestArch;
      const maxL = Number(btn.dataset.max || 100);
      const tf = arch === "cairo_genizah_letters" ? (document.getElementById("pgpTopicIn").value || "") : "";
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Queuing...";
      try {
        const job = await fetchJSON("/api/social/ingest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ archive: arch, max_letters: maxL, topic_filter: tf }),
        });
        if (job && job.job_id != null) {
          socialJobsMap[job.job_id] = job;
          updateSocialJobsPane();
        }
        btn.textContent = "Queued ✓";
      } catch (err) {
        alert("Ingest queue failed: " + err.message);
        btn.disabled = false;
        btn.textContent = orig;
        return;
      }
      setTimeout(() => { btn.disabled = false; btn.textContent = "Queue Again"; }, 1500);
    });
  });

  pane.querySelectorAll("[data-batch-ext]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const lim = Number(btn.dataset.batchExt);
      const model = document.getElementById("socialModelSelect").value || null;
      btn.disabled = true;
      const orig = btn.textContent;
      btn.textContent = "Queuing...";
      try {
        await enqueueSocialExtract({ archive: activeArchive, limit: lim, model });
        btn.textContent = "Queued ✓";
      } catch (err) {
        alert("Queue failed: " + err.message);
        btn.disabled = false;
        btn.textContent = orig;
        return;
      }
      setTimeout(() => { btn.disabled = false; btn.textContent = orig; }, 1400);
    });
  });
}

// ------------------------------------------------------------------ Right Drawer: Actor Dossier & Letter Reader
let actorSentimentFilter = "all"; // "all" | "pos" | "neg"

async function openActorDossier(actorId, sentimentFilter = "all") {
  selectedActorId = actorId;
  openLetterDrawerId = null;
  actorSentimentFilter = sentimentFilter;
  document.querySelectorAll(".actor-item").forEach(el => el.classList.toggle("selected", Number(el.dataset.aid) === actorId));
  const drawer = document.getElementById("detailDrawer");
  drawer.innerHTML = `<div class="empty-state">Loading actor #${actorId}...</div>`;
  try {
    const a = await fetchJSON(`/api/social/actors/${actorId}`);
    const rep = Number(a.reputation_score || 0);
    const allInteractions = a.interactions || [];
    const incomingInter = allInteractions.filter(i => Number(i.dst_actor_id) === Number(a.actor_id));
    const outgoingInter = allInteractions.filter(i => Number(i.src_actor_id) === Number(a.actor_id));

    const matchPol = (p) => {
      const v = Number(p || 0);
      if (actorSentimentFilter === "pos") return v > 0.15;
      if (actorSentimentFilter === "neg") return v < -0.15;
      return true;
    };

    const filteredInInter = incomingInter.filter(i => matchPol(i.polarity));
    const filteredOutInter = outgoingInter.filter(i => matchPol(i.polarity));
    const filteredOpAbout = (a.opinions_about || []).filter(o => matchPol(o.polarity));
    const filteredOpSpoken = (a.opinions_spoken || []).filter(o => matchPol(o.polarity));

    // Deduplicate letters where the same person has multiple roles (e.g. recipient + mentioned)
    const letterMap = new Map();
    for (const l of (a.letters || [])) {
      const existing = letterMap.get(l.letter_id);
      if (!existing) {
        letterMap.set(l.letter_id, { ...l, roles: l.role_in_letter ? [l.role_in_letter] : [] });
      } else if (l.role_in_letter && !existing.roles.includes(l.role_in_letter)) {
        existing.roles.push(l.role_in_letter);
      }
    }
    const dedupLetters = Array.from(letterMap.values());

    const renderInteractionCard = (i, isIncoming) => {
      const peerId = isIncoming ? i.src_actor_id : i.dst_actor_id;
      const peerName = isIncoming ? i.src_name : i.dst_name;
      const dirHtml = isIncoming
        ? `<b class="clickable" data-dr-aid="${peerId}" style="color:#79c0ff">${esc(peerName)}</b> → <span style="color:var(--muted)">${esc(a.canonical_name)}</span>`
        : `<span style="color:var(--muted)">${esc(a.canonical_name)}</span> → <b class="clickable" data-dr-aid="${peerId}" style="color:#ffd866">${esc(peerName)}</b>`;
      return `
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.35rem;flex-wrap:wrap;font-size:0.76rem">
            <span>${dirHtml}</span>
            <span>
              ${polarityBadge(i.polarity, i.kind || i.sign || "edge")}
              ${i.topic ? `<span class="badge">${esc(i.topic)}</span>` : ""}
            </span>
          </div>
          ${i.summary ? `<div style="font-size:0.78rem;color:#fff;margin-top:0.22rem">${esc(i.summary)}</div>` : ""}
          ${i.quote ? `<div class="quote-box">"${esc(i.quote)}"</div>` : ""}
          <button class="btn" data-dr-lid="${esc(i.letter_id)}" style="margin-top:0.28rem;padding:0.1rem 0.4rem;font-size:0.68rem">✉️ ${esc(i.letter_title || i.letter_id)}${i.date_display ? ` · ${esc(i.date_display)}` : ""}</button>
        </div>
      `;
    };

    drawer.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem">
        <div>
          <b style="color:#fff;font-size:1.05rem">${esc(a.canonical_name)}</b>
          <div style="font-size:0.75rem;color:var(--muted)">#${a.actor_id} · ${esc(a.archive)} · ${fmtYear(a.date_min_ce)} – ${fmtYear(a.date_max_ce)}</div>
        </div>
        <button class="btn" id="drawerSkepticBtn" style="border-color:#f0883e88;color:#ffa657;font-size:0.71rem">🧐 Skeptic</button>
      </div>
      ${a.patronymic_or_role ? `<div style="color:#8bd5ff;font-size:0.8rem;margin-top:0.25rem">${esc(a.patronymic_or_role)}</div>` : ""}
      <div class="chips" style="margin:0.45rem 0">
        ${polarityBadge(rep, "Reputation")}
        <span class="badge pos clickable" data-sent-filt="pos" title="Filter to positive interactions & opinions (${a.positive_mentions || 0})" style="${actorSentimentFilter === "pos" ? "outline:1px solid #3fb950;box-shadow:0 0 0 1px #3fb95055" : ""}">👍 ${a.positive_mentions || 0}</span>
        <span class="badge neg clickable" data-sent-filt="neg" title="Filter to negative interactions & opinions (${a.negative_mentions || 0})" style="${actorSentimentFilter === "neg" ? "outline:1px solid #f85149;box-shadow:0 0 0 1px #f8514955" : ""}">👎 ${a.negative_mentions || 0}</span>
        ${actorSentimentFilter !== "all" ? `<span class="badge clickable" data-sent-filt="all" title="Show all sentiment">✕ Show All</span>` : ""}
        <span class="badge gos">🗣️ ${a.gossip_about_count || 0} gossip</span>
      </div>
      ${(a.aliases || []).length ? `<div style="font-size:0.74rem;color:var(--muted)"><b>Aliases:</b> ${esc(a.aliases.join(", "))}</div>` : ""}
      ${(a.places || []).length ? `<div style="font-size:0.74rem;color:var(--muted)"><b>Places:</b> ${esc(a.places.join(", "))}</div>` : ""}

      ${a.skeptic_verdict ? `
        <div class="card" style="margin-top:0.5rem;border-color:${a.skeptic_verdict === "coherent" ? "#3fb95077" : "#f0883e88"}">
          <b style="color:#ffd866;font-size:0.78rem">🧐 Prosopography Skeptic: ${esc(a.skeptic_verdict)} (${Math.round((a.skeptic_risk || 0) * 100)}% risk)</b>
          <div style="font-size:0.74rem;color:var(--text);margin-top:0.2rem">${esc(a.skeptic_summary || "")}</div>
          ${(a.suspected_identities || []).map(si => `<div style="font-size:0.72rem;color:#c9d6e8;margin-top:0.25rem">• <b>${esc(si.label)}</b> (${esc(si.date_span || "")}): ${esc(si.rationale || "")}</div>`).join("")}
        </div>` : ""}

      <div class="section-title">🤝 Direct Interactions Toward ${esc(a.canonical_name)} (${filteredInInter.length}${actorSentimentFilter !== "all" ? ` / ${incomingInter.length}` : ""})</div>
      ${filteredInInter.length
        ? filteredInInter.map(i => renderInteractionCard(i, true)).join("")
        : `<div style="font-size:0.75rem;color:var(--muted)">${incomingInter.length ? "No incoming interactions match this sentiment filter." : "No direct incoming interactions recorded yet."}</div>`}

      ${outgoingInter.length ? `
        <div class="section-title">↗️ Direct Interactions By ${esc(a.canonical_name)} (${filteredOutInter.length}${actorSentimentFilter !== "all" ? ` / ${outgoingInter.length}` : ""})</div>
        ${filteredOutInter.length
          ? filteredOutInter.map(i => renderInteractionCard(i, false)).join("")
          : `<div style="font-size:0.75rem;color:var(--muted)">No outgoing interactions match this sentiment filter.</div>`}
      ` : ""}

      <div class="section-title">🗣️ Third-Party Opinions / Gossip About ${esc(a.canonical_name)} (${filteredOpAbout.length}${actorSentimentFilter !== "all" ? ` / ${(a.opinions_about || []).length}` : ""})</div>
      ${filteredOpAbout.length ? filteredOpAbout.map(o => `
        <div class="card">
          <div style="font-size:0.76rem"><b class="clickable" data-dr-aid="${o.speaker_actor_id}" style="color:#79c0ff">${esc(o.speaker_name)}</b> ${o.audience_name ? `→ ${esc(o.audience_name)}` : ""} ${polarityBadge(o.polarity, o.stance)}</div>
          <div style="font-size:0.78rem;color:#fff;margin-top:0.2rem">${esc(o.claim)}</div>
          ${o.quote ? `<div class="quote-box">"${esc(o.quote)}"</div>` : ""}
          <button class="btn" data-dr-lid="${esc(o.letter_id)}" style="margin-top:0.25rem;padding:0.1rem 0.4rem;font-size:0.68rem">✉️ ${esc(o.letter_title || o.letter_id)}</button>
        </div>
      `).join("") : `<div style="font-size:0.75rem;color:var(--muted)">No incoming third-party opinions recorded yet.</div>`}

      <div class="section-title">💬 What ${esc(a.canonical_name)} Says About Others (${filteredOpSpoken.length}${actorSentimentFilter !== "all" ? ` / ${(a.opinions_spoken || []).length}` : ""})</div>
      ${filteredOpSpoken.length ? filteredOpSpoken.map(o => `
        <div class="card">
          <div style="font-size:0.76rem">about <b class="clickable" data-dr-aid="${o.target_actor_id}" style="color:#ffd866">${esc(o.target_name)}</b> ${polarityBadge(o.polarity, o.stance)}</div>
          <div style="font-size:0.78rem;color:#fff;margin-top:0.2rem">${esc(o.claim)}</div>
          ${o.quote ? `<div class="quote-box">"${esc(o.quote)}"</div>` : ""}
          <button class="btn" data-dr-lid="${esc(o.letter_id)}" style="margin-top:0.25rem;padding:0.1rem 0.4rem;font-size:0.68rem">✉️ ${esc(o.letter_title || o.letter_id)}</button>
        </div>
      `).join("") : `<div style="font-size:0.75rem;color:var(--muted)">No outgoing opinions recorded yet.</div>`}

      <div class="section-title">✉️ Letters Mentioning ${esc(a.canonical_name)} (${dedupLetters.length})</div>
      ${dedupLetters.map(l => `
        <div class="card clickable" data-dr-lid="${esc(l.letter_id)}">
          <b style="color:#fff;font-size:0.8rem">${esc(l.title)}</b>
          ${(l.roles || []).map(r => `<span class="badge" style="margin-left:0.25rem">${esc(r)}</span>`).join("")}
          <div style="font-size:0.72rem;color:var(--muted);margin-top:0.15rem">${esc(l.date_display || fmtYear(l.date_ce))} · ${esc(l.english_summary || "")}</div>
        </div>
      `).join("")}

      <div class="section-title">📝 Curator Notes</div>
      <textarea id="actorNoteIn" rows="2" style="width:100%" placeholder="Add identity or prosopography notes...">${esc(a.curator_note || "")}</textarea>
      <button class="btn" id="saveActorNoteBtn" style="margin-top:0.3rem">Save Note</button>
    `;
    drawer.querySelectorAll("[data-dr-lid]").forEach(el => el.addEventListener("click", () => openLetterDrawer(el.dataset.drLid)));
    drawer.querySelectorAll("[data-dr-aid]").forEach(el => el.addEventListener("click", () => openActorDossier(Number(el.dataset.drAid))));
    drawer.querySelectorAll("[data-sent-filt]").forEach(el => {
      el.addEventListener("click", () => {
        const next = el.dataset.sentFilt === actorSentimentFilter ? "all" : el.dataset.sentFilt;
        openActorDossier(actorId, next);
      });
    });
    document.getElementById("drawerSkepticBtn").addEventListener("click", async () => {
      const btn = document.getElementById("drawerSkepticBtn");
      btn.disabled = true; btn.textContent = "🧐...";
      try {
        const model = document.getElementById("socialModelSelect").value || null;
        await fetchJSON(`/api/social/actors/${actorId}/skeptic`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model }),
        });
        openActorDossier(actorId, actorSentimentFilter);
        loadActorsSidebar();
      } catch (err) {
        alert("Skeptic failed: " + err.message);
        btn.disabled = false; btn.textContent = "🧐 Retry";
      }
    });
    document.getElementById("saveActorNoteBtn").addEventListener("click", async () => {
      await fetchJSON(`/api/social/actors/${actorId}/note`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: document.getElementById("actorNoteIn").value }),
      });
      document.getElementById("saveActorNoteBtn").textContent = "Saved ✓";
    });
  } catch (err) {
    drawer.innerHTML = `<div class="empty-state" style="color:var(--red)">${esc(err.message)}</div>`;
  }
}

async function openLetterDrawer(letterId) {
  openLetterDrawerId = letterId;
  const drawer = document.getElementById("detailDrawer");
  drawer.innerHTML = `<div class="empty-state">Loading letter ${esc(letterId)}...</div>`;
  try {
    const l = await fetchJSON(`/api/social/letters/${encodeURIComponent(letterId)}`);
    const mentionMap = new Map();
    for (const m of (l.mentions || [])) {
      const ex = mentionMap.get(m.actor_id);
      if (!ex) mentionMap.set(m.actor_id, { ...m, roles: m.role_in_letter ? [m.role_in_letter] : [] });
      else if (m.role_in_letter && !ex.roles.includes(m.role_in_letter)) ex.roles.push(m.role_in_letter);
    }
    const dedupMentions = Array.from(mentionMap.values());

    drawer.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem">
        <div>
          <b style="color:#fff;font-size:0.98rem">${esc(l.title)}</b>
          <div style="font-size:0.73rem;color:var(--muted)">${esc(l.archive)} · ${esc(l.date_display || fmtYear(l.date_ce))}</div>
        </div>
        <button class="btn primary" id="drawerExtractLetterBtn" style="font-size:0.71rem">${l.extracted ? "↻ Queue Re-extract" : "🧠 Queue Extract"}</button>
      </div>
      ${l.source_url ? `<div style="margin-top:0.25rem"><a href="${esc(l.source_url)}" target="_blank" rel="noopener" style="color:var(--accent);font-size:0.73rem">🔗 View Primary Source Catalog</a></div>` : ""}
      ${l.english_summary ? `<div class="card" style="margin-top:0.5rem;border-color:#58a6ff55"><b style="color:#79c0ff;font-size:0.74rem">Summary</b><div style="font-size:0.8rem;margin-top:0.2rem">${esc(l.english_summary)}</div></div>` : ""}

      <div class="section-title">People Mentioned (${dedupMentions.length})</div>
      <div class="chips">${dedupMentions.map(m => `<span class="chip clickable" data-let-aid="${m.actor_id}"><b>${esc(m.canonical_name)}</b> <small style="color:var(--muted)">(${esc((m.roles || []).join(", "))})</small></span>`).join("") || `<span style="color:var(--muted);font-size:0.75rem">Not extracted yet.</span>`}</div>

      <div class="section-title">🤝 Direct Interactions (${(l.interactions || []).length})</div>
      ${(l.interactions || []).map(i => `
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.35rem;flex-wrap:wrap;font-size:0.76rem">
            <span><b class="clickable" data-let-aid="${i.src_actor_id}" style="color:#79c0ff">${esc(i.src_name)}</b> → <b class="clickable" data-let-aid="${i.dst_actor_id}" style="color:#ffd866">${esc(i.dst_name)}</b></span>
            <span>${polarityBadge(i.polarity, i.kind || i.sign || "edge")} ${i.topic ? `<span class="badge">${esc(i.topic)}</span>` : ""}</span>
          </div>
          ${i.summary ? `<div style="font-size:0.78rem;margin-top:0.2rem">${esc(i.summary)}</div>` : ""}
          ${i.quote ? `<div class="quote-box">"${esc(i.quote)}"</div>` : ""}
        </div>
      `).join("") || `<div style="font-size:0.74rem;color:var(--muted)">None extracted.</div>`}

      <div class="section-title">🗣️ Extracted Opinions &amp; Gossip (${(l.opinions || []).length})</div>
      ${(l.opinions || []).map(o => `
        <div class="card">
          <div style="font-size:0.76rem"><b class="clickable" data-let-aid="${o.speaker_actor_id}" style="color:#79c0ff">${esc(o.speaker_name)}</b> → <b class="clickable" data-let-aid="${o.target_actor_id}" style="color:#ffd866">${esc(o.target_name)}</b> ${polarityBadge(o.polarity, o.stance)}</div>
          <div style="font-size:0.78rem;margin-top:0.2rem">${esc(o.claim)}</div>
          ${o.quote ? `<div class="quote-box">"${esc(o.quote)}"</div>` : ""}
        </div>
      `).join("") || `<div style="font-size:0.74rem;color:var(--muted)">None extracted.</div>`}

      ${l.english_text ? `<div class="section-title">English Translation</div><div class="card" style="white-space:pre-wrap;font-size:0.78rem;line-height:1.5">${esc(l.english_text)}</div>` : ""}
      ${l.raw_text ? `<div class="section-title">Original Text (${esc(l.language)})</div><div class="card" dir="auto" style="white-space:pre-wrap;font-size:0.8rem;line-height:1.55;color:#c9d6e8">${esc(l.raw_text)}</div>` : ""}
    `;
    drawer.querySelectorAll("[data-let-aid]").forEach(el => el.addEventListener("click", () => openActorDossier(Number(el.dataset.letAid))));
    document.getElementById("drawerExtractLetterBtn").addEventListener("click", async () => {
      const b = document.getElementById("drawerExtractLetterBtn");
      const orig = b.textContent;
      b.disabled = true; b.textContent = "Queuing...";
      try {
        const model = document.getElementById("socialModelSelect").value || null;
        await enqueueSocialExtract({
          archive: activeArchive,
          letter_ids: [letterId],
          model,
          reextract: true,
        });
        b.textContent = "Queued ✓";
        setTimeout(() => { b.disabled = false; b.textContent = orig; }, 1400);
      } catch (err) {
        alert("Queue failed: " + err.message);
        b.disabled = false; b.textContent = orig;
      }
    });
  } catch (err) {
    drawer.innerHTML = `<div class="empty-state" style="color:var(--red)">${esc(err.message)}</div>`;
  }
}

// ------------------------------------------------------------------ Event Wiring & Boot
readSocialUrlState();
initTimelineScrubberEvents();
document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => switchSocialView(t.dataset.view)));
document.querySelectorAll("[data-sign]").forEach(p => {
  p.addEventListener("click", () => {
    graphSignFilter = p.dataset.sign;
    document.querySelectorAll("[data-sign]").forEach(x => x.classList.toggle("active", x.dataset.sign === graphSignFilter));
    renderSignedGraph();
  });
});
document.getElementById("minMentionsIn").addEventListener("change", () => renderSignedGraph());
document.getElementById("fitSocialGraphBtn").addEventListener("click", () => socialCy && socialCy.fit(undefined, 30));
document.getElementById("relayoutSocialGraphBtn").addEventListener("click", () => renderSignedGraph());
document.getElementById("actorSearch").addEventListener("input", () => loadActorsSidebar());
document.getElementById("actorSort").addEventListener("change", () => loadActorsSidebar());
document.getElementById("archiveSelect").addEventListener("change", async (e) => {
  activeArchive = e.target.value;
  timeFilterFrom = null;
  timeFilterTo = null;
  timeIncludeUndated = false;
  timelineDetailData = null;
  letPage = 0;
  syncSocialUrlState();
  await loadSocialStats();
  await loadActorsSidebar();
  switchSocialView(socialView);
});

Promise.all([loadSocialStats(), loadSocialModels(), loadActorsSidebar()]).then(async () => {
  ensureSocialJobsStream();
  try {
    const initJobs = await fetchJSON("/api/social/jobs?limit=30");
    initJobs.forEach(j => { socialJobsMap[j.job_id] = j; });
    updateQueueHeaderBadge();
  } catch {}
  switchSocialView(socialView);
});
