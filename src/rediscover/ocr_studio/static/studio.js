// Standalone Rediscover OCR & Paleography Studio frontend
let studioScans = [];
let activeScan = null;
let lastLayout = null;
let lastOcrResult = null;
let lastDamageProbe = null;
let gauntletRelSet = new Set();

function getSelectedModelVariant() {
  const el = document.getElementById("ocrVariantSel");
  return (el && el.value) || "clean";
}

function getSelectedSegModel() {
  const el = document.getElementById("ocrSegModelSel");
  return (el && el.value) || "stock_blla";
}

function _normGauntletRel(p) {
  let s = String(p || "").replace(/\\/g, "/").replace(/^\/+/, "");
  if (s.startsWith("data/scans/")) s = s.slice("data/scans/".length);
  else if (s.startsWith("data/eval/packs/")) s = "eval_packs/" + s.slice("data/eval/packs/".length);
  return s;
}

function isFlaggedTricky(relPath) {
  return gauntletRelSet.has(_normGauntletRel(relPath));
}

function _styleFlagBtn(btn, flagged, withHotkey = false) {
  if (!btn) return;
  const hk = withHotkey ? " (F)" : "";
  if (flagged) {
    btn.textContent = `🚩 In Tricky Gauntlet${hk}`;
    btn.style.background = "#3a2909";
    btn.style.borderColor = "#e3b341";
    btn.style.color = "#ffd866";
  } else {
    btn.textContent = `🚩 Flag Tricky${hk}`;
    btn.style.background = "";
    btn.style.borderColor = "#e3b34177";
    btn.style.color = "#d2a84b";
  }
}

function syncAllGauntletUi() {
  document.querySelectorAll(".flag-tricky-btn").forEach(btn => {
    _styleFlagBtn(btn, isFlaggedTricky(btn.dataset.rel || ""), false);
  });
  const lbBtn = document.getElementById("lbFlagTrickyBtn");
  if (lbBtn) {
    if (lbState && lbState.rel) {
      lbBtn.style.display = "inline-block";
      _styleFlagBtn(lbBtn, isFlaggedTricky(lbState.rel), true);
    } else {
      lbBtn.style.display = "none";
    }
  }
  renderScanList();
}

async function loadGauntletSet() {
  try {
    const r = await apiJson("/api/studio/gauntlet/list");
    gauntletRelSet = new Set((r.flagged_rel_paths || []).map(_normGauntletRel));
    syncAllGauntletUi();
  } catch {}
}

async function toggleTrickyGauntlet({ local_path, shelfmark = "", item_id = "", script = "hebrew" }) {
  const rel = _normGauntletRel(local_path);
  if (!rel) return;
  try {
    const r = await apiJson("/api/studio/gauntlet/toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ local_path: rel, shelfmark, item_id, script }),
    });
    gauntletRelSet = new Set((r.flagged_rel_paths || []).map(_normGauntletRel));
    syncAllGauntletUi();
    return r;
  } catch (e) {
    alert(`Could not update Tricky Gauntlet: ${e.message}`);
  }
}
let currentEvalRunId = "";

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

// URL GET-parameter routing (?tab=ocr|joins|stylo|eval & scan=... & run=... & pool=...)
function getUrlParams() {
  return new URLSearchParams(window.location.search);
}

function syncUrlParams(patch, { push = true } = {}) {
  const sp = getUrlParams();
  for (const [k, v] of Object.entries(patch)) {
    if (v === null || v === undefined || v === "") sp.delete(k);
    else sp.set(k, String(v));
  }
  const qs = sp.toString();
  const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ""}`;
  if (nextUrl === `${window.location.pathname}${window.location.search}`) return;
  if (push) window.history.pushState({}, "", nextUrl);
  else window.history.replaceState({}, "", nextUrl);
}

function switchTab(t, { push = true, runId = null } = {}) {
  const valid = ["ocr", "joins", "stylo", "eval", "arena", "atlas", "postcorr"].includes(t) ? t : "ocr";
  document.querySelectorAll(".tab[data-tab]").forEach(b => {
    b.classList.toggle("active", b.dataset.tab === valid);
  });
  ["ocr", "joins", "stylo", "eval", "arena", "atlas", "postcorr"].forEach(id => {
    const el = document.getElementById(`tab-${id}`);
    if (el) el.style.display = id === valid ? "block" : "none";
  });
  if (push) {
    const patch = { tab: valid };
    if (valid !== "eval") patch.run = null;
    if (runId) patch.run = runId;
    syncUrlParams(patch, { push: true });
  }
  if (valid === "eval") {
    loadEvalDashboard(runId || getUrlParams().get("run") || currentEvalRunId || "");
  } else if (valid === "arena") {
    loadArenaDashboard();
  } else if (valid === "atlas") {
    loadScriptAtlas();
  } else if (valid === "postcorr") {
    loadPostCorrDashboard();
  }
}

document.querySelectorAll(".tab[data-tab]").forEach(btn => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab, { push: true }));
});

async function loadVisionModels() {
  const sel = document.getElementById("visionModelSel");
  try {
    const d = await apiJson("/api/studio/models");
    const list = d.vision_models || [];
    sel.innerHTML = list.length
      ? list.map(m => `<option value="${esc(m)}" ${m === d.default_vision ? "selected" : ""}>👁 ${esc(m)}</option>`).join("")
      : `<option value="">(No vision models loaded)</option>`;
  } catch (e) {
    sel.innerHTML = `<option value="">Lemonade offline</option>`;
  }
}

async function loadScans() {
  const pool = document.getElementById("scanPoolFilter").value;
  const d = await apiJson(`/api/studio/scans?pool=${encodeURIComponent(pool)}`);
  studioScans = d.items || [];
  document.getElementById("scanCount").textContent = studioScans.length;
  renderScanList();
}

function renderScanList() {
  const q = (document.getElementById("scanFilterInput").value || "").trim().toLowerCase();
  const list = document.getElementById("scanList");
  const filtered = studioScans.filter(s => !q || `${s.shelfmark} ${s.local_path} ${s.pgpid} ${s.description}`.toLowerCase().includes(q));
  list.innerHTML = filtered.map(s => `
    <div class="scan-item ${activeScan && activeScan.local_path === s.local_path ? "active" : ""}" data-path="${esc(s.local_path)}">
      <img src="${esc(s.image_url)}" loading="lazy" />
      <div style="min-width:0;flex:1">
        <div style="font-size:0.79rem;font-weight:700;color:#fff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${isFlaggedTricky(s.local_path) ? `<span title="In Tricky Gauntlet pack">🚩 </span>` : ""}${esc(s.shelfmark)}</div>
        <div class="muted" style="font-size:0.69rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(s.local_path)}</div>
        ${s.languages ? `<span class="chip" style="margin-top:0.15rem">${esc(s.languages)}</span>` : ""}
      </div>
    </div>
  `).join("") || `<div class="muted">No scans match. Pull a batch above!</div>`;

  list.querySelectorAll(".scan-item").forEach(el => {
    el.addEventListener("click", () => {
      const found = studioScans.find(x => x.local_path === el.dataset.path);
      if (found) selectScan(found);
    });
  });
}

function selectScan(scan, { pushUrl = true } = {}) {
  activeScan = scan;
  lastLayout = null;
  renderScanList();
  if (pushUrl && scan && scan.local_path) {
    syncUrlParams({ tab: "ocr", scan: scan.local_path, run: null }, { push: true });
  }
  const hdr = document.getElementById("activeScanHeader");
  hdr.innerHTML = `
    <div style="display:flex;gap:0.9rem;flex-wrap:wrap;align-items:flex-start">
      <img src="${esc(scan.image_url)}" class="zoomable" data-lb-title="${esc(scan.shelfmark)}" title="Click to inspect full-screen in Paleographic Lightbox" style="width:210px;max-height:290px;object-fit:contain;border-radius:6px;border:1px solid var(--border);background:#090d14" />
      <div style="flex:1;min-width:240px">
        <div style="font-size:1.02rem;font-weight:800;color:#fff">${esc(scan.shelfmark)}</div>
        <div class="muted" style="margin:0.2rem 0 0.45rem">${esc(scan.local_path)}${scan.pgpid ? ` · PGP #${esc(scan.pgpid)}` : ""}${scan.orig_type ? ` · ${esc(scan.orig_type)}` : ""}</div>
        ${scan.description ? `<div style="font-size:0.78rem;color:#c9d1d9;margin-bottom:0.55rem">${esc(scan.description)}</div>` : ""}
        <div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.45rem">
          <button class="btn" id="btnOpenLightbox" style="border-color:#58a6ff88;color:#79c0ff">🔍 Inspect Lightbox</button>
          <button class="btn flag-tricky-btn" id="btnFlagScanTricky" data-rel="${esc(scan.local_path)}">🚩 Flag Tricky</button>
          <button class="btn primary" id="btnAnalyzeLayout">🧭 1. Analyze Directions &amp; Straighten</button>
          <button class="btn" id="btnContrastSweep" style="border-color:#e3b34188;color:#ffd866">🎛️ Contrast Sweep (Whole Page)</button>
          <button class="btn purple" id="btnRunMultiBlockOcr">🛟 2. Run Multi-Block Rescue OCR</button>
          <button class="btn" id="btnCompareCleanSynth" style="border-color:#f0883e99;color:#ffa657;background:#261708" title="Run Clean Human-GT vs Wave 3 Synthetic-Hardened side by side on this folio with lex3 & line-diff comparison">⚖️ Compare Clean vs. Wave 3 Synth</button>
          <button class="btn" id="btnRunBeamOcr" style="border-color:#d2a8ff88;color:#d2a8ff" title="Decode Kraken's raw CTC probability lattice with Historical-LM Prefix Beam Search and inspect per-letter uncertainty clouds">🎯 CTC Beam + Uncertainty</button>
          <button class="btn" id="btnQueueArenaLines" style="border-color:#f0883e88;color:#ffa657" title="Crop low-confidence lines from this folio into the Line-Crop Arena queue for sequential multi-model comparison">🥊 Queue Hard Lines</button>
          <button class="btn" id="btnAutoRouteStyle" style="border-color:#58a6ff88;color:#79c0ff" title="Use our 14-D Paleographic Script Atlas to classify this European hand and auto-select the best Kraken + Stage 3e specialist pair">🗺️ Auto-Route Style</button>
          <select id="multiScriptPairSel" title="Script pair for line-level Multi-Lingual OCR" style="font-size:0.75rem;padding:0.25rem 0.45rem">
            <option value="hebrew+arabic" selected>Hebrew + Arabic</option>
            <option value="greek+latin">Greek + Latin</option>
            <option value="latin+european">Latin + European</option>
          </select>
          <button class="btn" id="btnRunMultilingualOcr" style="border-color:#3fb95088;color:#7ee787">🌐 Mixed-Script OCR</button>
        </div>
        <label class="muted"><input type="checkbox" id="chkStraightenCurved" /> Use word-by-word straightened strip for curved margins</label>
        <label class="muted" style="margin-left:0.8rem"><input type="checkbox" id="chkRescueDeg" checked /> Also zoom-OCR degraded/stained patches</label>
        <div id="stage0DamageBanner" style="margin-top:0.5rem;padding:0.42rem 0.6rem;background:#0c1421;border:1px solid var(--border);border-radius:6px;font-size:0.75rem">
          <span class="muted">Running fast Stage-0 damage &amp; archival mat probe...</span>
        </div>
        <div id="activeActionStatus" class="muted" style="margin-top:0.4rem"></div>
      </div>
    </div>
  `;
  document.getElementById("layoutAnalysisCard").style.display = "none";
  document.getElementById("contrastLabCard").style.display = "none";
  const cmpCard = document.getElementById("cleanSynthCompareCard");
  if (cmpCard) cmpCard.style.display = "none";
  document.getElementById("ocrOutputCard").style.display = "none";

  document.getElementById("btnOpenLightbox").addEventListener("click", () => openStudioLightbox(scan.image_url, scan.shelfmark, { rel: scan.local_path, shelfmark: scan.shelfmark }));
  const flagBtn = document.getElementById("btnFlagScanTricky");
  _styleFlagBtn(flagBtn, isFlaggedTricky(scan.local_path));
  flagBtn.addEventListener("click", () => toggleTrickyGauntlet({ local_path: scan.local_path, shelfmark: scan.shelfmark }));
  document.getElementById("btnAnalyzeLayout").addEventListener("click", runLayoutAnalyze);
  document.getElementById("btnContrastSweep").addEventListener("click", () => runContrastSweep(null, 0));
  document.getElementById("btnRunMultiBlockOcr").addEventListener("click", runMultiBlockOcr);
  document.getElementById("btnCompareCleanSynth").addEventListener("click", runCompareCleanVsSynth);
  document.getElementById("btnRunBeamOcr").addEventListener("click", runBeamOcr);
  document.getElementById("btnQueueArenaLines").addEventListener("click", queueActiveFolioToArena);
  document.getElementById("btnAutoRouteStyle").addEventListener("click", autoRouteActiveFolioStyle);
  document.getElementById("btnRunMultilingualOcr").addEventListener("click", runMultilingualOcr);
  runStage0DamageProbe();
}

async function runStage0DamageProbe() {
  if (!activeScan) return;
  const banner = document.getElementById("stage0DamageBanner");
  if (!banner) return;
  const scanPath = activeScan.local_path;
  banner.innerHTML = `<span class="muted">⏳ Running Stage-0 damage &amp; mat probe...</span>`;
  try {
    const r = await apiJson("/api/studio/damage-probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        local_path: scanPath,
        engine: document.getElementById("ocrEngineSel").value || "auto",
        language_hint: `${activeScan.languages || ""} ${activeScan.shelfmark || ""}`.trim(),
      }),
    });
    if (!activeScan || activeScan.local_path !== scanPath) return;
    lastDamageProbe = r;
    const isSynthRec = r.recommended_variant === "synth";
    const lvlColors = { low: "#3fb950", moderate: "#e3b341", severe: "#f0883e" };
    const col = lvlColors[r.damage_level] || "#8b949e";
    const recBadge = isSynthRec
      ? `<span class="badge-synth" title="synthetic_augmented: True">🧪 Wave 3 Synth Recommended (synthetic_augmented: True)</span>`
      : `<span class="badge-clean">🌿 Clean Human-GT Recommended</span>`;
    const segBadge = r.recommend_wave4_blla
      ? `<span class="badge-synth" title="Wave 4 Archival BLLA (+Synth Layout)">🧩 Wave 4 BLLA Recommended</span>`
      : `<span class="chip">📐 Stock BLLA OK</span>`;
    const pairHint = r.has_synth_pair
      ? `<span class="muted">Pair: <code>${esc(r.base_clean_preset)}</code> ↔ <code>${esc(r.paired_synth_preset)}</code></span>`
      : `<span class="muted">Preset: <code>${esc(r.base_clean_preset || "auto")}</code> (no Wave 3 synth partner)</span>`;
    const reasonsTxt = (r.reasons || []).length ? ` · ${esc(r.reasons.join("; "))}` : "";
    banner.style.borderColor = isSynthRec ? "#f0883e88" : "#3fb95066";
    banner.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;flex-wrap:wrap">
        <div style="display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap">
          <b style="color:${col}">🩺 Stage-0 Damage: ${esc(String(r.damage_level || "low").toUpperCase())} (${r.damage_score}/100)</b>
          ${recBadge} ${segBadge}
        </div>
        <button class="btn" id="btnApplyStage0Rec" style="font-size:0.71rem;padding:0.18rem 0.5rem;border-color:${col}">✓ Apply Recommendation</button>
      </div>
      <div class="muted" style="margin-top:0.25rem">${pairHint}${reasonsTxt} (${r.sec}s)</div>
    `;
    const applyBtn = document.getElementById("btnApplyStage0Rec");
    if (applyBtn) {
      applyBtn.addEventListener("click", () => {
        const vSel = document.getElementById("ocrVariantSel");
        const sSel = document.getElementById("ocrSegModelSel");
        if (vSel) vSel.value = isSynthRec ? "synth" : "clean";
        if (sSel) sSel.value = r.recommend_wave4_blla ? "blla_wave4_archival" : "stock_blla";
        const st = document.getElementById("activeActionStatus");
        if (st) {
          st.innerHTML = `Applied Stage-0 recommendation: <b>${isSynthRec ? "Wave 3 Synthetic-Hardened (synthetic_augmented: True)" : "Clean Human-GT Only"}</b> + <b>${r.recommend_wave4_blla ? "Wave 4 Archival BLLA" : "Stock BLLA"}</b>.`;
        }
      });
    }
  } catch (e) {
    banner.innerHTML = `<span class="muted">Stage-0 damage probe unavailable: ${esc(e.message)}</span>`;
  }
}

async function runCompareCleanVsSynth() {
  if (!activeScan) return;
  const btn = document.getElementById("btnCompareCleanSynth");
  const st = document.getElementById("activeActionStatus");
  const card = document.getElementById("cleanSynthCompareCard");
  btn.disabled = true;
  card.style.display = "block";
  card.innerHTML = `<div class="muted">⚖️ Running side-by-side <b>Clean Human-GT</b> vs <b>Wave 3 Synthetic-Hardened</b> comparison on identical segmentation...</div>`;
  st.textContent = "Running side-by-side Clean vs. Wave 3 Synthetic comparison...";
  try {
    const res = await apiJson("/api/studio/compare-clean-synth", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        local_path: activeScan.local_path,
        engine: document.getElementById("ocrEngineSel").value || "auto",
        language_hint: `${activeScan.languages || ""} ${activeScan.shelfmark || ""}`.trim(),
        seg_model: getSelectedSegModel(),
        decode_mode: "greedy",
        clean_mat: true,
      }),
    });
    const cl = res.clean || {};
    const sy = res.synth || {};
    const isRtl = Boolean(res.rtl);
    const rtlCls = isRtl ? "rtl" : "";
    const dLex = Number(res.delta_lex3 || 0);
    const dConf = Number(res.delta_conf || 0);
    const dWords = Number(res.delta_words || 0);
    const winTxt = res.winner_hint === "synth"
      ? `<span class="badge-synth">🧪 Wave 3 Synth higher lex3/conf (${dLex >= 0 ? "+" : ""}${dLex} lex3, ${dConf >= 0 ? "+" : ""}${Math.round(dConf * 100)}%)</span>`
      : res.winner_hint === "clean"
        ? `<span class="badge-clean">🌿 Clean Human-GT higher lex3/conf (${dLex} lex3, ${Math.round(dConf * 100)}%)</span>`
        : `<span class="chip">⚖️ Tie (${dLex >= 0 ? "+" : ""}${dLex} lex3, ${dConf >= 0 ? "+" : ""}${Math.round(dConf * 100)}%)</span>`;
    const segBadge = res.seg_synthetic_augmented
      ? `<span class="badge-synth">🧩 Seg: ${esc(res.seg_model_id)} (synthetic_augmented: True)</span>`
      : `<span class="chip">📐 Seg: ${esc(res.seg_model_id)}</span>`;
    const rowsHtml = (res.diff_rows || []).map(row => `
      <div style="display:grid;grid-template-columns:36px 1fr 1fr;gap:0.45rem;padding:0.28rem 0.4rem;border-bottom:1px solid #1b2535;background:${row.changed ? "#1c1810" : "transparent"};font-size:0.78rem">
        <span class="muted">L${row.line_num}${row.changed ? " *" : ""}</span>
        <div class="${rtlCls}" style="color:#d8f5df">${esc(row.clean || "—")}</div>
        <div class="${rtlCls}" style="color:${row.changed ? "#ffd8a8" : "#c9d1d9"}">${esc(row.synth || "—")}</div>
      </div>
    `).join("");

    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.55rem">
        <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
          <b style="color:#ffa657;font-size:0.94rem">⚖️ Clean Human-GT vs. Wave 3 Synthetic-Hardened</b>
          ${winTxt} ${segBadge}
        </div>
        <span class="muted">${res.changed_lines}/${res.total_compared_lines} lines differ · Δwords ${dWords >= 0 ? "+" : ""}${dWords}</span>
      </div>
      <div class="cmp-grid" style="margin-bottom:0.55rem">
        <div style="background:#0d1712;border:1px solid #3fb95066;border-radius:6px;padding:0.55rem">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.35rem;flex-wrap:wrap;margin-bottom:0.3rem">
            <span class="badge-clean">🌿 CLEAN HUMAN-GT (synthetic_augmented: False)</span>
            <button class="btn green" id="btnPickCleanResult" style="font-size:0.71rem;padding:0.18rem 0.48rem">✓ Use Clean in Editor</button>
          </div>
          <div style="font-size:0.77rem;color:#fff;font-weight:700">${esc(cl.preset)}</div>
          <div class="muted" style="margin-top:0.15rem">lex3: <b style="color:#7ee787">${cl.lex3}</b> (${Math.round((cl.lex3_ratio || 0) * 100)}%) · conf: <b>${Math.round((cl.confidence || 0) * 100)}%</b> · ${cl.word_count} words · ${cl.line_count} lines · ${cl.sec}s</div>
        </div>
        <div style="background:#1c140c;border:1px solid #f0883e88;border-radius:6px;padding:0.55rem">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.35rem;flex-wrap:wrap;margin-bottom:0.3rem">
            <span class="badge-synth">🧪 WAVE 3 SYNTHETIC-HARDENED (synthetic_augmented: True)</span>
            <button class="btn" id="btnPickSynthResult" style="font-size:0.71rem;padding:0.18rem 0.48rem;border-color:#f0883e99;color:#ffa657">✓ Use Wave 3 Synth in Editor</button>
          </div>
          <div style="font-size:0.77rem;color:#fff;font-weight:700">${esc(sy.preset)}</div>
          <div class="muted" style="margin-top:0.15rem">lex3: <b style="color:#ffa657">${sy.lex3}</b> (${Math.round((sy.lex3_ratio || 0) * 100)}%) · conf: <b>${Math.round((sy.confidence || 0) * 100)}%</b> · ${sy.word_count} words · ${sy.line_count} lines · ${sy.sec}s</div>
        </div>
      </div>
      <div style="border:1px solid var(--border);border-radius:6px;overflow:hidden">
        <div style="display:grid;grid-template-columns:36px 1fr 1fr;gap:0.45rem;padding:0.3rem 0.4rem;background:#0c1320;border-bottom:1px solid var(--border);font-size:0.72rem;font-weight:700">
          <span class="muted">#</span>
          <span style="color:#7ee787">🌿 Clean (${esc(cl.preset)})</span>
          <span style="color:#ffa657">🧪 Wave 3 Synth (${esc(sy.preset)}) — highlighted where different (*)</span>
        </div>
        <div style="max-height:300px;overflow:auto">${rowsHtml || `<div class="muted" style="padding:0.5rem">No lines detected.</div>`}</div>
      </div>
    `;

    const pickClean = document.getElementById("btnPickCleanResult");
    if (pickClean) {
      pickClean.addEventListener("click", () => {
        showOcrOutput({
          mode: "clean_vs_synth_pick",
          engine: `kraken_${cl.preset}`,
          model_used: `Kraken (${cl.preset})`,
          kraken_preset: cl.preset,
          synthetic_augmented: false,
          base_clean_model: cl.preset,
          seg_model_id: res.seg_model_id,
          seg_synthetic_augmented: res.seg_synthetic_augmented,
          detected_script: res.detected_script,
          highest_stage: "Side-by-Side Pick: Clean Human-GT",
          combined_text: cl.text || "",
          total_words: cl.word_count || 0,
          blocks: [],
        });
      });
    }
    const pickSynth = document.getElementById("btnPickSynthResult");
    if (pickSynth) {
      pickSynth.addEventListener("click", () => {
        showOcrOutput({
          mode: "clean_vs_synth_pick",
          engine: `kraken_${sy.preset}`,
          model_used: `Kraken (${sy.preset})`,
          kraken_preset: sy.preset,
          synthetic_augmented: true,
          base_clean_model: sy.base_clean_model || cl.preset,
          seg_model_id: res.seg_model_id,
          seg_synthetic_augmented: res.seg_synthetic_augmented,
          detected_script: res.detected_script,
          highest_stage: "Side-by-Side Pick: Wave 3 Synthetic-Hardened",
          combined_text: sy.text || "",
          total_words: sy.word_count || 0,
          blocks: [],
        });
      });
    }
    st.innerHTML = `<span style="color:#7ee787">✓ Side-by-side comparison finished (${cl.preset} vs ${sy.preset}; ${res.changed_lines} lines differ).</span>`;
  } catch (e) {
    card.innerHTML = `<div style="color:var(--red)">Comparison failed: ${esc(e.message)}</div>`;
    st.innerHTML = `<span style="color:var(--red)">Comparison failed: ${esc(e.message)}</span>`;
  } finally {
    btn.disabled = false;
  }
}

async function autoRouteActiveFolioStyle() {
  if (!activeScan) return;
  const st = document.getElementById("activeActionStatus");
  const btn = document.getElementById("btnAutoRouteStyle");
  btn.disabled = true;
  st.textContent = "Running ONNX MobileNetV3-Small multi-script visual router (~225 ms)...";
  try {
    const r = await apiJson("/api/studio/auto-route", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ local_path: activeScan.local_path }),
    });
    const engVal = `kraken_${r.kraken_preset}`;
    const sel = document.getElementById("ocrEngineSel");
    if (sel && [...sel.options].some(o => o.value === engVal)) sel.value = engVal;
    const nn = (r.nearest_manuscripts || []).slice(0, 2).map(n => `${n.shelfmark} (${n.script_class}${n.century ? "·" + n.century + "c" : ""}, cos=${n.similarity})`).join(" · ");
    const eraInfo = [r.predicted_region, r.predicted_century != null ? `~${r.predicted_century}c` : ""].filter(Boolean).join(" · ");
    const mixBadge = r.is_mixed_script ? ` <b style="color:#f0883e">[MIXED SCRIPT: ${(r.scripts_detected || []).join("+")}]</b>` : "";
    st.innerHTML = `🧭 <b>${esc(r.label)}</b> (${Math.round((r.confidence || 0) * 100)}%${eraInfo ? " · " + esc(eraInfo) : ""})${mixBadge} → auto-selected <b>${esc(r.kraken_preset)}</b> + Stage 3e <b>${esc(r.stage3e_model || "none")}</b>.<br><span class="muted">Nearest hands (${esc(r.backend || "onnx")}): ${esc(nn)}</span>`;
  } catch (e) {
    st.textContent = `Auto-route failed: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function queueActiveFolioToArena() {
  if (!activeScan) return;
  const st = document.getElementById("activeActionStatus");
  const btn = document.getElementById("btnQueueArenaLines");
  btn.disabled = true;
  st.textContent = "Harvesting low-confidence line strips into Line-Crop Arena...";
  try {
    const res = await apiJson("/api/studio/arena/harvest/folio", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        local_path: activeScan.local_path,
        engine: document.getElementById("ocrEngineSel").value,
        max_conf: 0.72,
        min_uncertain: 3,
        max_lines_per_folio: 6,
      }),
    });
    st.innerHTML = `✅ Queued <b>${res.added_count}</b> hard line crops (total in Arena: <b>${res.queue_total}</b>). <a href="#" id="gotoArenaInline" style="color:#79c0ff">Open Line-Crop Arena →</a>`;
    const lnk = document.getElementById("gotoArenaInline");
    if (lnk) lnk.addEventListener("click", e => { e.preventDefault(); switchTab("arena", { push: true }); });
  } catch (e) {
    st.textContent = `Arena harvest failed: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function runBeamOcr() {
  if (!activeScan) return;
  const st = document.getElementById("activeActionStatus");
  const btn = document.getElementById("btnRunBeamOcr");
  btn.disabled = true;
  st.textContent = "Extracting Kraken raw CTC probability lattice & running Historical-LM Prefix Beam Search...";
  try {
    const res = await apiJson("/api/studio/beam-ocr", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        local_path: activeScan.local_path,
        engine: document.getElementById("ocrEngineSel").value || "auto",
        model_variant: getSelectedModelVariant(),
        seg_model: getSelectedSegModel(),
        language_hint: `${activeScan.languages || ""} ${activeScan.shelfmark || ""}`.trim(),
        beam_width: 16,
      }),
    });
    showOcrOutput(res);
    // Render interactive Per-Line Uncertainty Cloud & Greedy vs Beam diff
    const bk = document.getElementById("ocrBlocksBreakdown");
    const isRtl = ["hebrew", "arabic", "persian", "ottoman", "syriac"].includes(String(res.detected_script || "").toLowerCase());
    const lineRows = (res.lines || []).slice(0, 40).map((ln, i) => {
      const chips = (ln.uncertain_chars || []).slice(0, 8).map(u => {
        const altStr = (u.alts || []).map(a => `${a.char}:${Math.round((a.prob || 0) * 100)}%`).join(" / ");
        const bracket = `[${(u.alts || []).map(a => a.char).join("")}]`;
        return `<button class="chip beam-unc-chip" data-bracket="${esc(bracket)}" title="Click to insert ${esc(bracket)} into Hangman Gap Solver" style="cursor:pointer;border-color:#e3b34188;color:#ffd866;margin:0.1rem">${esc(u.char)} (${Math.round((u.conf || 0) * 100)}%) → ${esc(altStr)}</button>`;
      }).join("");
      return `
        <div style="padding:0.35rem 0.5rem;background:#0b111b;border:1px solid ${ln.changed ? "#3fb95055" : "#1f2b3d"};border-radius:5px;margin-bottom:0.3rem;font-size:0.75rem">
          <div style="display:flex;justify-content:space-between;gap:0.4rem">
            <span class="muted">L${i + 1} · conf <b>${Math.round((ln.conf || 0) * 100)}%</b>${ln.changed ? ` · <span style="color:#7ee787">refined by LM beam</span>` : ""}</span>
          </div>
          <div class="${isRtl ? "rtl" : ""}" style="color:#e6edf3;margin-top:0.15rem">${esc(ln.beam || "")}</div>
          ${ln.changed ? `<div class="${isRtl ? "rtl" : ""} muted" style="font-size:0.71rem;margin-top:0.1rem">Greedy: ${esc(ln.greedy || "")}</div>` : ""}
          ${chips ? `<div style="margin-top:0.2rem;display:flex;flex-wrap:wrap;align-items:center;gap:0.15rem"><span class="muted">Ambiguous:</span> ${chips}</div>` : ""}
        </div>
      `;
    }).join("");
    bk.innerHTML = `
      <div style="padding:0.5rem 0.65rem;background:#121024;border:1px solid #d2a8ff55;border-radius:6px;margin-bottom:0.45rem;font-size:0.77rem">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.35rem">
          <b style="color:#e0c8ff">🎯 CTC Beam Lattice (${res.line_count} lines · ${res.changed_lines} refined · ${res.total_uncertain_chars} uncertain letters · ${res.sec}s)</b>
          <button class="btn" id="toggleBeamGreedyBtn" style="font-size:0.71rem;padding:0.18rem 0.48rem">⇄ Show Greedy Baseline</button>
        </div>
        <div class="muted" style="margin-bottom:0.35rem">Click any amber uncertainty chip below to insert its visual candidates <code>[ab]</code> straight into the Physical-Width Hangman Gap Solver!</div>
        <div style="max-height:280px;overflow:auto">${lineRows || `<span class="muted">No lines decoded.</span>`}</div>
      </div>
    `;
    let showingGreedy = false;
    const togBtn = document.getElementById("toggleBeamGreedyBtn");
    if (togBtn) {
      togBtn.addEventListener("click", () => {
        showingGreedy = !showingGreedy;
        document.getElementById("ocrEditionText").value = showingGreedy ? (res.greedy_text || "") : (res.combined_text || "");
        togBtn.textContent = showingGreedy ? "⇄ Show CTC Beam Output" : "⇄ Show Greedy Baseline";
      });
    }
    bk.querySelectorAll(".beam-unc-chip").forEach(chip => {
      chip.addEventListener("click", () => {
        const inp = document.getElementById("hmPattern");
        if (!inp) return;
        inp.value = `${inp.value}${chip.dataset.bracket || ""}`;
        inp.focus();
      });
    });
    st.innerHTML = `<span style="color:#7ee787">✓ CTC Beam decoding finished (${res.changed_lines}/${res.line_count} lines refined, ${res.total_uncertain_chars} uncertain letters mapped, ${res.sec}s).</span>`;
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">CTC Beam OCR failed: ${esc(e.message)}</span>`;
  } finally {
    btn.disabled = false;
  }
}

async function runMultilingualOcr() {
  if (!activeScan) return;
  const st = document.getElementById("activeActionStatus");
  const btn = document.getElementById("btnRunMultilingualOcr");
  const pair = document.getElementById("multiScriptPairSel").value || "hebrew+arabic";
  btn.disabled = true;
  st.textContent = `Running line-level Mixed-Script OCR (${pair}) with specialist Kraken models & reading-order reassembly...`;
  try {
    const res = await apiJson("/api/studio/multilingual-ocr", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        local_path: activeScan.local_path,
        script_pair: pair,
        allow_contrast: true,
      }),
    });
    showOcrOutput(res);
    const scList = (res.scripts_detected || []).join(" + ") || pair;
    st.innerHTML = `<span style="color:#7ee787">✓ Mixed-Script OCR finished: <b>${esc(scList)}</b> (${res.zone_count || 0} zone(s), ${res.line_count || 0} lines, ${res.total_words || 0} words${res.has_two_columns ? ", 2-column layout" : ""}).</span>`;
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">Mixed-Script OCR failed: ${esc(e.message)}</span>`;
  } finally {
    btn.disabled = false;
  }
}

async function runLayoutAnalyze() {
  if (!activeScan) return;
  const st = document.getElementById("activeActionStatus");
  const card = document.getElementById("layoutAnalysisCard");
  st.textContent = "Tracing local text-flow angles, separating directional blocks, straightening curved baselines & detecting degraded zones...";
  try {
    const res = await apiJson("/api/studio/layout-analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ local_path: activeScan.local_path, rtl: true }),
    });
    lastLayout = res;
    st.innerHTML = `<span style="color:#7ee787">✓ Detected <b>${res.block_count}</b> directional block(s)${res.multi_directional ? " (multi-directional layout!)" : ""} and <b>${(res.degraded_zones || []).length}</b> degraded/stained patch(es).</span>`;
    card.style.display = "block";
    const ch = res.writing_chaos || null;
    const chaosBadge = ch
      ? `<span class="${ch.chaos_score >= 0.55 ? "badge-med" : "chip"}" title="Orientation=${ch.components?.orientation_entropy}, LineCV=${ch.components?.line_spacing_cv}, GlyphIQR=${ch.components?.glyph_size_iqr}, InkHet=${ch.components?.ink_heterogeneity}, Crowding=${ch.components?.crowding_ratio}">🌀 ${esc(ch.chaos_tier)} (${ch.chaos_score}) · ~${ch.est_word_blobs} blobs</span>`
      : "";
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;flex-wrap:wrap;gap:0.4rem">
        <b style="color:#79c0ff;font-size:0.94rem">🧭 Directional Layout &amp; Word-by-Word Straightening</b>
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
          ${res.is_bifolium ? `<span class="badge-high">📖 2-Page Bifolium Split</span>` : ""}
          ${Math.abs(res.deskew_deg || 0) >= 10 ? `<span class="chip">Deskew ${res.deskew_deg > 0 ? "+" : ""}${res.deskew_deg}°</span>` : ""}
          <span class="chip">${res.multi_directional ? "Multi-Directional Page" : "Single-Direction Page"} · ${res.block_count} blocks</span>
          ${chaosBadge}
        </div>
      </div>
      <div style="margin-bottom:0.75rem">
        <img src="data:image/jpeg;base64,${res.overlay_b64}" class="img-box" style="max-height:460px" />
      </div>
      <div class="blocks-grid">
        ${(res.blocks || []).map(b => `
          <div style="background:#0d131d;border:1px solid var(--border);border-radius:6px;padding:0.55rem">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;gap:0.3rem;flex-wrap:wrap">
              <b style="color:#fff;font-size:0.82rem">${esc(b.block_id)}: ${esc(b.kind)}</b>
              <span class="chip">${b.angle_deg >= 0 ? "+" : ""}${b.angle_deg}° · ${Math.round(b.area_frac * 100)}%</span>
            </div>
            <div class="muted" style="margin-bottom:0.35rem">Est. ~${b.word_count_est} words · Legibility ${b.raw_legibility} → <b style="color:#7ee787">${b.enhanced_legibility}</b> (${esc(b.best_enhancement)})</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.35rem;margin-bottom:0.4rem">
              <div><div class="muted" style="font-size:0.68rem">Leveled Upright</div><img src="data:image/jpeg;base64,${b.rotated_b64}" class="img-box" style="max-height:175px" /></div>
              <div><div class="muted" style="font-size:0.68rem">Word-Straightened Strip</div><img src="data:image/jpeg;base64,${b.straightened_b64}" class="img-box" style="max-height:175px" /></div>
            </div>
            <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
              <button class="btn blk-sweep-btn" data-bbox="${esc(JSON.stringify(b.bbox))}" data-ang="${b.angle_deg}" style="font-size:0.71rem;padding:0.2rem 0.45rem">🎛️ Contrast Lab</button>
              <button class="btn purple blk-ocr-btn" data-bbox="${esc(JSON.stringify(b.bbox))}" data-ang="${b.angle_deg}" data-enh="${esc(b.best_enhancement)}" style="font-size:0.71rem;padding:0.2rem 0.45rem">🛟 OCR This Block</button>
            </div>
          </div>
        `).join("")}
      </div>
      ${(res.degraded_zones || []).length ? `
        <div style="margin-top:0.8rem">
          <b style="color:#ffd866;font-size:0.88rem">⚠️ Detected Degraded / Stained Zones (Targeted Rescue)</b>
          <div class="blocks-grid" style="margin-top:0.45rem">
            ${res.degraded_zones.map(z => `
              <div style="background:#17130d;border:1px solid #e3b34166;border-radius:6px;padding:0.5rem">
                <div style="display:flex;justify-content:space-between;margin-bottom:0.3rem">
                  <b style="color:#ffd866;font-size:0.8rem">${esc(z.zone_id)}</b>
                  <span class="chip">Legibility ${z.raw_legibility} → <b style="color:#7ee787">${z.enhanced_legibility}</b></span>
                </div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.35rem;margin-bottom:0.4rem">
                  <img src="data:image/jpeg;base64,${z.raw_b64}" class="img-box" style="max-height:150px" />
                  <img src="data:image/jpeg;base64,${z.enhanced_b64}" class="img-box" style="max-height:150px" />
                </div>
                <div style="display:flex;gap:0.35rem">
                  <button class="btn blk-sweep-btn" data-bbox="${esc(JSON.stringify(z.bbox))}" data-ang="0" style="font-size:0.71rem;padding:0.2rem 0.45rem">🎛️ Try All 6 Filters</button>
                  <button class="btn purple blk-ocr-btn" data-bbox="${esc(JSON.stringify(z.bbox))}" data-ang="0" data-enh="${esc(z.best_enhancement)}" style="font-size:0.71rem;padding:0.2rem 0.45rem">🛟 Zoom-OCR Patch</button>
                </div>
              </div>
            `).join("")}
          </div>
        </div>
      ` : ""}
    `;
    card.querySelectorAll(".blk-sweep-btn").forEach(btn => {
      btn.addEventListener("click", () => runContrastSweep(JSON.parse(btn.dataset.bbox), Number(btn.dataset.ang || 0)));
    });
    card.querySelectorAll(".blk-ocr-btn").forEach(btn => {
      btn.addEventListener("click", () => runTargetedRoiOcr(JSON.parse(btn.dataset.bbox), Number(btn.dataset.ang || 0), btn.dataset.enh || ""));
    });
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">Layout analysis failed: ${esc(e.message)}</span>`;
  }
}

async function runContrastSweep(bbox, angleDeg) {
  if (!activeScan) return;
  const card = document.getElementById("contrastLabCard");
  card.style.display = "block";
  card.innerHTML = `<div class="muted">Running 6-filter contrast/legibility sweep (Red-CLAHE, Multi-Scale Retinex, Gamma Ink Boost, Black-Hat Stroke, Soft Sauvola)...</div>`;
  try {
    const res = await apiJson("/api/studio/contrast-sweep", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ local_path: activeScan.local_path, bbox, angle_deg: angleDeg }),
    });
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;flex-wrap:wrap">
        <b style="color:#ffd866;font-size:0.92rem">🎛️ Contrast &amp; Legibility Lab</b>
        <span class="badge-high">Best: ${esc(res.best_variant)} (${res.raw_score} → ${res.best_score})</span>
      </div>
      <div class="blocks-grid">
        ${(res.variants || []).map(v => `
          <div style="background:#0d131d;border:1px solid ${v.name === res.best_variant ? "#3fb95088" : "var(--border)"};border-radius:6px;padding:0.45rem">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem">
              <b style="font-size:0.78rem;color:#fff">${esc(v.name)}</b>
              <span class="chip">Score: <b>${v.legibility_score}</b></span>
            </div>
            <img src="data:image/jpeg;base64,${v.image_b64}" class="img-box" style="max-height:190px;margin-bottom:0.35rem" />
            <button class="btn purple sweep-ocr-btn" data-var="${esc(v.name)}" style="font-size:0.71rem;padding:0.2rem 0.45rem;width:100%">🛟 OCR Using ${esc(v.name)}</button>
          </div>
        `).join("")}
      </div>
    `;
    card.querySelectorAll(".sweep-ocr-btn").forEach(btn => {
      btn.addEventListener("click", () => runTargetedRoiOcr(bbox || [0, 0, 99999, 99999], angleDeg, btn.dataset.var));
    });
  } catch (e) {
    card.innerHTML = `<div style="color:var(--red)">Contrast sweep failed: ${esc(e.message)}</div>`;
  }
}

async function runTargetedRoiOcr(bbox, angleDeg, variant) {
  if (!activeScan) return;
  const st = document.getElementById("activeActionStatus");
  st.textContent = `Running targeted Vision OCR on patch (${variant || "dual_view"})...`;
  try {
    const res = await apiJson("/api/studio/ocr-blocks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        local_path: activeScan.local_path,
        engine: document.getElementById("ocrEngineSel").value || "auto",
        model: document.getElementById("visionModelSel").value || null,
        model_variant: getSelectedModelVariant(),
        seg_model: getSelectedSegModel(),
        language_hint: `${activeScan.languages || ""} ${activeScan.shelfmark || ""}`.trim(),
        roi_bbox: bbox,
        roi_angle_deg: angleDeg,
        contrast_variant: variant,
      }),
    });
    showOcrOutput(res);
    st.innerHTML = `<span style="color:#7ee787">✓ Targeted patch OCR complete (conf ${Math.round((res.confidence || 0) * 100)}%).</span>`;
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">OCR failed: ${esc(e.message)}</span>`;
  }
}

async function runMultiBlockOcr() {
  if (!activeScan) return;
  const st = document.getElementById("activeActionStatus");
  const btn = document.getElementById("btnRunMultiBlockOcr");
  btn.disabled = true;
  st.textContent = "Separating directional blocks, rotating each upright, checking 180° flips, and running OCR...";
  try {
    const res = await apiJson("/api/studio/ocr-blocks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        local_path: activeScan.local_path,
        engine: document.getElementById("ocrEngineSel").value || "auto",
        model: document.getElementById("visionModelSel").value || null,
        model_variant: getSelectedModelVariant(),
        seg_model: getSelectedSegModel(),
        language_hint: `${activeScan.languages || ""} ${activeScan.shelfmark || ""}`.trim(),
        rtl: true,
        use_straightened_for_curved: document.getElementById("chkStraightenCurved").checked,
        rescue_degraded_zones: document.getElementById("chkRescueDeg").checked,
        max_blocks: 4,
      }),
    });
    showOcrOutput(res);
    st.innerHTML = `<span style="color:#7ee787">✓ Multi-block Rescue OCR finished (${res.block_count} blocks, ${res.total_words || 0} words).</span>`;
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">Multi-block OCR failed: ${esc(e.message)}</span>`;
  } finally {
    btn.disabled = false;
  }
}

let _rawOcrBeforeBoundaryRepair = null;
let _boundaryRepairActive = false;

function _resetBoundaryRepairUi() {
  _rawOcrBeforeBoundaryRepair = null;
  _boundaryRepairActive = false;
  const btn = document.getElementById("stBoundaryRepairBtn");
  if (btn) {
    btn.textContent = "🔧 Repair Boundaries";
    btn.style.background = "";
  }
  const box = document.getElementById("ocrBoundaryBox");
  if (box) { box.style.display = "none"; box.innerHTML = ""; }
}

function showOcrOutput(res) {
  lastOcrResult = res;
  _resetBoundaryRepairUi();
  const card = document.getElementById("ocrOutputCard");
  card.style.display = "block";
  document.getElementById("ocrEditionText").value = res.combined_text || "";
  const isSynth = Boolean(res.synthetic_augmented);
  const provBadge = isSynth
    ? ` <span class="badge-synth" title="synthetic_augmented: True (base clean: ${esc(res.base_clean_model || "")})">🧪 SYNTHETIC-AUGMENTED (synthetic_augmented: True)</span>`
    : ` <span class="badge-clean" title="Trained strictly on human-transcribed ground truth">🌿 CLEAN HUMAN-GT</span>`;
  const segBadge = res.seg_model_id
    ? (res.seg_synthetic_augmented
        ? ` <span class="badge-synth" title="Wave 4 archival multi-zone BLLA (synthetic_augmented: True)">🧩 Seg: ${esc(res.seg_model_id)}</span>`
        : ` <span class="chip">📐 Seg: ${esc(res.seg_model_id)}</span>`)
    : "";
  document.getElementById("stImportStatus").innerHTML =
    `<span class="chip">Engine: <b>${esc(res.model_used || res.engine || "?")}</b></span>` +
    provBadge +
    segBadge +
    (res.detected_script ? ` <span class="chip">Script: <b>${esc(res.detected_script)}</b></span>` : "") +
    (res.highest_stage ? ` <span class="chip">Stage: <b>${esc(res.highest_stage)}</b></span>` : "") +
    ((res.edge_rescues || []).length ? ` <span class="badge-med">${esc(res.edge_rescues.join(", "))}</span>` : "");
  const bk = document.getElementById("ocrBlocksBreakdown");
  bk.innerHTML = (res.blocks || []).map(b => `
    <div style="padding:0.4rem 0.55rem;background:#0d131d;border:1px solid var(--border);border-radius:6px;margin-bottom:0.35rem;font-size:0.76rem">
      <b style="color:#79c0ff">${esc(b.block_id)}</b> (${esc(b.kind)}, ${b.angle_deg >= 0 ? "+" : ""}${b.angle_deg}°${b.flipped_180 ? ", flipped 180°" : ""}) · <b>${b.word_count}</b> words · conf <b>${Math.round((b.confidence || 0) * 100)}%</b>
      ${b.translation ? `<div style="color:#d6f5dc;margin-top:0.2rem">🇬🇧 ${esc(b.translation)}</div>` : ""}
    </div>
  `).join("");
}

// Non-destructive Character-Preserving Word-Boundary Repair toggle in Studio OCR tab
document.getElementById("stBoundaryRepairBtn").addEventListener("click", async () => {
  const ta = document.getElementById("ocrEditionText");
  const btn = document.getElementById("stBoundaryRepairBtn");
  const box = document.getElementById("ocrBoundaryBox");
  if (!ta || !btn || !box) return;
  if (_boundaryRepairActive && _rawOcrBeforeBoundaryRepair !== null) {
    ta.value = _rawOcrBeforeBoundaryRepair;
    _resetBoundaryRepairUi();
    return;
  }
  const raw = ta.value;
  if (!raw.trim()) return;
  btn.disabled = true;
  box.style.display = "block";
  box.innerHTML = `<span class="muted">Running Viterbi word-boundary repair over human historical corpora...</span>`;
  try {
    const res = await apiJson("/api/studio/word-boundary-repair", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: raw,
        script: (lastOcrResult && lastOcrResult.detected_script) || "auto",
      }),
    });
    _rawOcrBeforeBoundaryRepair = raw;
    _boundaryRepairActive = true;
    ta.value = res.text || raw;
    btn.textContent = "↩️ Revert to Raw OCR";
    btn.style.background = "#123023";
    const jChips = (res.joins || []).slice(0, 12).map(j => `<span class="chip" style="border-color:#3fb95066">${esc(j.before)} → <b>${esc(j.after)}</b></span>`).join(" ");
    const sChips = (res.splits || []).slice(0, 12).map(s => `<span class="chip" style="border-color:#58a6ff66">${esc(s.before)} → <b>${esc(s.after)}</b></span>`).join(" ");
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
        <b style="color:#7ee787">🔧 Word-Boundary Repair (${esc(res.script)}): ${res.join_count} join${res.join_count === 1 ? "" : "s"}, ${res.split_count} split${res.split_count === 1 ? "" : "s"} · 0 letters altered</b>
        <span class="muted">Click "Revert to Raw OCR" anytime to restore exact raw spacing.</span>
      </div>
      ${jChips ? `<div style="margin-top:0.3rem"><span class="muted">Joins:</span> ${jChips}</div>` : ""}
      ${sChips ? `<div style="margin-top:0.25rem"><span class="muted">Splits:</span> ${sChips}</div>` : ""}
    `;
  } catch (e) {
    box.innerHTML = `<span style="color:var(--red)">Boundary repair failed: ${esc(e.message)}</span>`;
  } finally {
    btn.disabled = false;
  }
});

// Lacuna restoration inside Studio
document.getElementById("stLacunaBtn").addEventListener("click", async () => {
  const txt = document.getElementById("ocrEditionText").value.trim();
  if (!txt) return;
  const box = document.getElementById("ocrLacunaBox");
  box.style.display = "block";
  box.innerHTML = `<div class="muted">Querying strictly human-transcribed Genizah &amp; primary corpora...</div>`;
  try {
    const lac = await apiJson("/api/studio/restore-lacuna", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: txt, top_k: 4 }),
    });
    const items = lac.items || [];
    if (!items.length) {
      box.innerHTML = `<div class="muted">No <code>[?]</code> lacuna markers with readable neighboring context found.</div>`;
      return;
    }
    box.innerHTML = `<div style="font-weight:700;color:#79c0ff;margin-bottom:0.35rem">🧩 Torn-Edge Restorations (${lac.high_confidence_count} high-conf · ${lac.lacunae_restored}/${lac.lacunae_found} attested)</div>` +
      items.map(it => {
        const c = (it.candidates || [])[0];
        if (!c) return `<div class="muted">${esc(it.left_context)} <b>${esc(it.original_token)}</b> ${esc(it.right_context)} → <i>Abstained</i></div>`;
        return `<div style="padding:0.3rem 0;border-bottom:1px solid #1f2b3d">
          <span class="rtl">${esc(it.left_context)} <b style="color:#ffd866">${esc(it.original_token)}</b> → <b style="color:#7ee787">${esc(c.completed_word)}</b> ${esc(it.right_context)}</span>
          <span class="${c.tier === "high" ? "badge-high" : "badge-med"}">${c.tier.toUpperCase()} ${Math.round(c.confidence * 100)}%</span>
        </div>`;
      }).join("");
  } catch (e) {
    box.innerHTML = `<div style="color:var(--red)">${esc(e.message)}</div>`;
  }
});

// Phase 5.2: Physical-Width Hangman Gap Solver inside Studio
document.getElementById("hmSolveBtn").addEventListener("click", async () => {
  const pat = document.getElementById("hmPattern").value.trim();
  const out = document.getElementById("hmOut");
  if (!pat) return;
  const sc = document.getElementById("hmScript").value || "auto";
  const tPx = Number(document.getElementById("hmTargetPx").value || 0);
  const cPx = Number(document.getElementById("hmCharPx").value || 0);
  out.innerHTML = `<div class="muted">Searching strictly human-transcribed corpora for pattern <code>${esc(pat)}</code>...</div>`;
  try {
    const payload = { pattern: pat, script: sc, gap_flex: 1, top_k: 8 };
    if (tPx > 0) payload.target_width_px = tPx;
    if (cPx > 0) payload.char_width_px = cPx;
    const r = await apiJson("/api/studio/hangman-solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const cands = r.candidates || [];
    if (!cands.length) {
      out.innerHTML = `<div class="muted">⚠️ <b>Abstained:</b> ${esc(r.reason || "No attested match.")}</div>`;
      return;
    }
    const isRtl = ["hebrew", "arabic", "persian", "ottoman"].includes(r.script);
    out.innerHTML = `<div style="font-size:0.76rem;color:#7ee787;margin-bottom:0.35rem">✓ Found <b>${r.total_matched_unique}</b> attested phrase(s) (${esc(r.script)}, tier <b>${esc(r.confidence_tier || "MEDIUM")}</b>)</div>` +
      cands.map((c, idx) => `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;padding:0.32rem 0.45rem;background:#090f1a;border:1px solid ${idx === 0 ? "#3fb95088" : "var(--border)"};border-radius:5px;margin-bottom:0.25rem;flex-wrap:wrap">
          <span class="${isRtl ? "rtl" : ""}" style="font-size:0.88rem;color:#fff"><b>#${idx + 1}</b> ${esc(c.phrase)}</span>
          <div style="display:flex;gap:0.3rem;flex-wrap:wrap;font-size:0.71rem">
            <span class="${c.width_fit >= 0.72 ? "badge-high" : "badge-med"}">Width fit ${Math.round(c.width_fit * 100)}%</span>
            ${c.est_width_px ? `<span class="chip">${c.est_width_px}px</span>` : ""}
            <span class="chip">${c.corpus_freq}× across ${c.corpus_docs} doc(s)</span>
          </div>
        </div>
      `).join("");
  } catch (e) {
    out.innerHTML = `<div style="color:var(--red)">Hangman solve failed: ${esc(e.message)}</div>`;
  }
});

// Send OCR text to Strict Stylometry tab
document.getElementById("stStyloFromOcrBtn").addEventListener("click", () => {
  const txt = document.getElementById("ocrEditionText").value.trim();
  document.getElementById("styloText").value = txt;
  document.getElementById("styloDocId").value = "";
  document.querySelector('.tab[data-tab="stylo"]').click();
  document.getElementById("styloRunBtn").click();
});

// Cross-Import to Explorer (:8088)
document.getElementById("stImportExplorerBtn").addEventListener("click", async () => {
  const txt = document.getElementById("ocrEditionText").value.trim();
  const st = document.getElementById("stImportStatus");
  if (!txt) return;
  try {
    const r = await apiJson("/api/studio/cross-import/explorer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_id: activeScan ? `studio_${activeScan.folder}` : "",
        title: activeScan ? `${activeScan.shelfmark} (OCR Studio)` : "OCR Studio Edition",
        text: txt,
        local_path: activeScan ? activeScan.local_path : "",
      }),
    });
    st.innerHTML = `<span style="color:#7ee787">✅ Imported into Rediscover Explorer (<code>${esc(r.doc_id)}</code>, ${r.passages_imported} passages, ${r.tokens} tokens)!</span>`;
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">Explorer import failed: ${esc(e.message)}</span>`;
  }
});

// Cross-Import to Social (:8089)
document.getElementById("stImportSocialBtn").addEventListener("click", async () => {
  const txt = document.getElementById("ocrEditionText").value.trim();
  const st = document.getElementById("stImportStatus");
  if (!txt) return;
  const trans = (lastOcrResult && lastOcrResult.blocks)
    ? lastOcrResult.blocks.map(b => b.translation || "").filter(Boolean).join("\n\n")
    : "";
  try {
    const r = await apiJson("/api/studio/cross-import/social", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        letter_id: activeScan ? `studio:${activeScan.folder}` : "",
        title: activeScan ? `${activeScan.shelfmark} (OCR Studio)` : "OCR Studio Letter",
        text: txt,
        translation: trans,
        languages: activeScan ? (activeScan.languages || "Judaeo-Arabic") : "Judaeo-Arabic",
        local_path: activeScan ? activeScan.local_path : "",
      }),
    });
    st.innerHTML = `<span style="color:#7ee787">✅ Imported into Rediscover Social Inbox (<code>${esc(r.letter_id)}</code>)! Open Social :8089 to extract people &amp; relationships.</span>`;
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">Social import failed: ${esc(e.message)}</span>`;
  }
});

// Batch Fetcher
document.getElementById("stBatchPreset").addEventListener("change", e => {
  document.getElementById("stBatchBox").style.display = e.target.value === "same_box" ? "inline-block" : "none";
});
document.getElementById("stFetchBtn").addEventListener("click", async () => {
  const btn = document.getElementById("stFetchBtn");
  const st = document.getElementById("stFetchStatus");
  btn.disabled = true;
  st.textContent = "Downloading fresh uncached IIIF scans...";
  try {
    const r = await apiJson("/api/studio/fetch-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset: document.getElementById("stBatchPreset").value,
        box_prefix: document.getElementById("stBatchBox").value.trim(),
        count: Number(document.getElementById("stBatchCount").value),
      }),
    });
    st.innerHTML = `<span style="color:#7ee787">✓ Downloaded <b>${r.downloaded}</b> new (${r.skipped_existing} skipped cached, ${r.failed} failed).</span>`;
    await loadScans();
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("scanPoolFilter").addEventListener("change", () => {
  const pool = document.getElementById("scanPoolFilter").value;
  syncUrlParams({ pool: pool === "all" ? null : pool }, { push: false });
  loadScans();
});
document.getElementById("scanFilterInput").addEventListener("input", renderScanList);

// Tab 2: Fragment Joins & Base-Text
document.getElementById("jThr").addEventListener("input", e => {
  document.getElementById("jThrVal").textContent = Number(e.target.value).toFixed(2);
});
document.getElementById("jRunBtn").addEventListener("click", async () => {
  const out = document.getElementById("jOut");
  out.innerHTML = `<div class="muted">Fingerprinting &amp; clustering scans...</div>`;
  try {
    const d = await apiJson("/api/studio/cluster-joins", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pool_filter: document.getElementById("jPoolSel").value,
        similarity_threshold: Number(document.getElementById("jThr").value),
        top_joins: 25,
      }),
    });
    const joins = d.join_candidates || [];
    out.innerHTML = `<div style="margin-bottom:0.5rem">Fingerprinted <b>${d.count}</b> scans → <b>${(d.clusters || []).length}</b> clusters.</div>` +
      joins.slice(0, 18).map(j => `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;padding:0.4rem 0.5rem;background:#0d131d;border:1px solid ${j.known_join_verified ? "#3fb95088" : "var(--border)"};border-radius:6px;margin-bottom:0.35rem;flex-wrap:wrap">
          <div style="display:flex;align-items:center;gap:0.4rem">
            <img src="${esc(j.image_url_a)}" style="width:40px;height:40px;object-fit:cover;border-radius:4px" />
            <b>${esc(j.shelfmark_a)}</b> <span style="color:#7ee787">↔</span>
            <img src="${esc(j.image_url_b)}" style="width:40px;height:40px;object-fit:cover;border-radius:4px" />
            <b>${esc(j.shelfmark_b)}</b>
            ${j.known_join_verified ? `<span class="badge-high">✅ REAL JOIN!</span>` : ""}
          </div>
          <div style="display:flex;gap:0.3rem;flex-wrap:wrap">
            <span class="badge-high">Match ${Math.round(j.score * 100)}%</span>
            <span class="chip">Hand ${Math.round(j.handwriting_sim * 100)}%</span>
            <span class="chip">Sub ${Math.round(j.substrate_sim * 100)}%</span>
            <span class="chip">Scroll ${Math.round(j.codicology_sim * 100)}%</span>
            ${j.tear_fit >= 0.62 ? `<span class="badge-med">Tear ${Math.round(j.tear_fit * 100)}%</span>` : ""}
          </div>
        </div>
      `).join("");
  } catch (e) {
    out.innerHTML = `<div style="color:var(--red)">${esc(e.message)}</div>`;
  }
});

document.getElementById("btRunBtn").addEventListener("click", async () => {
  const a = document.getElementById("btA").value.trim();
  const b = document.getElementById("btB").value.trim();
  if (!a && !b) return;
  const out = document.getElementById("btOut");
  out.innerHTML = `<div class="muted">Searching primary treatises...</div>`;
  try {
    const payload = { domain: "arabic_premodern", top_k: 5 };
    if (a && b) payload.fragments = { "Fragment A": a, "Fragment B": b };
    else payload.text = a || b;
    const r = await apiJson("/api/studio/match-base-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let h = (r.fragment_links || []).map(l => `
      <div style="padding:0.5rem;background:#10291b;border:1px solid #3fb95088;border-radius:6px;margin-bottom:0.4rem;color:#d6f5dc">
        <b>✅ SAME-PAGE JOIN:</b> ${esc(l.frag_a)} ↔ ${esc(l.frag_b)} in <b>${esc(l.title)}</b> (passage #${l.seq_a}, score ${Math.round(l.score * 100)}%)
      </div>
    `).join("");
    const hits = r.matches || (r.per_fragment ? Object.values(r.per_fragment).flat() : []);
    h += hits.slice(0, 6).map(m => `
      <div style="padding:0.4rem;background:#0d131d;border:1px solid var(--border);border-radius:5px;margin-top:0.25rem;font-size:0.78rem">
        <b>${esc(m.title)}</b> (passage #${m.seq_idx}) · IDF coverage <b>${Math.round(m.idf_coverage * 100)}%</b>
        <div class="rtl muted">${esc(m.snippet)}</div>
      </div>
    `).join("");
    out.innerHTML = h || `<div class="muted">No base-text match found.</div>`;
  } catch (e) {
    out.innerHTML = `<div style="color:var(--red)">${esc(e.message)}</div>`;
  }
});

// Tab 3: Strict Stylometry & Events
document.getElementById("styloRunBtn").addEventListener("click", async () => {
  const out = document.getElementById("styloOut");
  out.innerHTML = `<div class="muted">Computing Burrows Cosine Delta across 3,500 Genizah documents...</div>`;
  try {
    const r = await apiJson("/api/studio/stylometry/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_id: document.getElementById("styloDocId").value.trim() || null,
        text: document.getElementById("styloText").value.trim(),
        strict_only: document.getElementById("styloStrictOnly").checked,
        top_k: 10,
      }),
    });
    if (r.status === "abstained") {
      out.innerHTML = `<div style="padding:0.5rem;background:#231b10;border:1px solid #e3b34166;border-radius:6px;color:#ffd866"><b>Abstained (strict guard):</b> ${esc(r.reason || "No candidates cleared strict forensic authorship thresholds.")}</div>`;
      return;
    }
    out.innerHTML = `<div class="muted" style="margin-bottom:0.4rem">Query: <b>${r.query_tokens}</b> tokens · <b>${r.strict_matches}</b> strict same-author matches across ${r.corpus_size} docs.</div>` +
      (r.candidates || []).map(c => `
        <div style="padding:0.5rem;background:#0d131d;border:1px solid ${c.tier === "STRICT_SAME_AUTHOR" ? "#3fb95088" : "var(--border)"};border-radius:6px;margin-bottom:0.4rem">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
            <div><b style="color:#fff">${esc(c.title)}</b>${c.author_hint ? ` · <span style="color:#d2a8ff">${esc(c.author_hint)}</span>` : ""}${c.date_ce ? ` (${c.date_ce} CE)` : ""}</div>
            <span class="${c.tier === "STRICT_SAME_AUTHOR" ? "badge-high" : "badge-med"}">${esc(c.tier)} · z=${c.z_delta}</span>
          </div>
          <div class="muted" style="margin-top:0.2rem">Func Delta: <b>${c.func_delta}</b> · Char N-gram Delta: <b>${c.char_ngram_delta}</b> · Ortho: <b>${c.ortho_sim}</b> · Shared rare phrases: <b>${c.shared_rare_count}</b></div>
          ${(c.shared_rare_phrases || []).length ? `<div class="rtl muted" style="font-size:0.84rem;margin-top:0.15rem">Shared rare phrases: ${esc(c.shared_rare_phrases.join(" · "))}</div>` : ""}
        </div>
      `).join("");
  } catch (e) {
    out.innerHTML = `<div style="color:var(--red)">${esc(e.message)}</div>`;
  }
});

document.getElementById("evLoadBtn").addEventListener("click", async () => {
  const out = document.getElementById("evOut");
  const mode = document.getElementById("evModeSel").value;
  out.innerHTML = `<div class="muted">Loading strict historical event &amp; people clusters...</div>`;
  try {
    const r = await apiJson(`/api/studio/stylometry/clusters?mode=${encodeURIComponent(mode)}&max_clusters=24`);
    out.innerHTML = `<div class="muted" style="margin-bottom:0.45rem">Indexed <b>${r.total_docs_indexed}</b> docs · <b>${r.event_cluster_count}</b> strict dated event clusters · <b>${r.people_cluster_count}</b> strict people-circle clusters.</div>` +
      (r.clusters || []).map(cl => `
        <div style="padding:0.55rem;background:#0d131d;border:1px solid ${cl.cluster_type === "historical_event" ? "#e3b34166" : "var(--border)"};border-radius:6px;margin-bottom:0.45rem">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.3rem">
            <div>
              <span class="${cl.cluster_type === "historical_event" ? "badge-med" : "badge-high"}">${cl.cluster_type === "historical_event" ? "🔥 EVENT" : "👤 PERSON CIRCLE"}</span>
              <b style="color:#fff;margin-left:0.35rem">${esc(cl.anchor)}</b>
              ${cl.date_span ? `<span class="chip" style="margin-left:0.3rem">${cl.date_span[0]}–${cl.date_span[1]} CE</span>` : ""}
            </div>
            <span class="chip"><b>${cl.size}</b> docs</span>
          </div>
          ${(cl.members || []).slice(0, 4).map(m => `<div class="muted" style="font-size:0.74rem;margin-top:0.15rem">• <b>${esc(m.title)}</b>${m.date_ce ? ` (${m.date_ce})` : ""}: ${esc(m.snippet)}</div>`).join("")}
        </div>
      `).join("");
  } catch (e) {
    out.innerHTML = `<div style="color:var(--red)">${esc(e.message)}</div>`;
  }
});

function _toStudioRel(p) {
  const s = String(p || "").replace(/\\/g, "/");
  const mScan = s.match(/data\/scans\/(.+)$/i);
  if (mScan) return mScan[1];
  const mPack = s.match(/data\/eval\/packs\/(.+)$/i);
  if (mPack) return `eval_packs/${mPack[1]}`;
  if (s.startsWith("eval_packs/")) return s;
  return "";
}

function openScanByRel(rel, meta = {}, { pushUrl = true } = {}) {
  if (!rel) return;
  const found = studioScans.find(s => s.local_path === rel) || {
    local_path: rel,
    folder: meta.item_id || rel.split("/").slice(-1)[0].replace(/\.[^.]+$/, ""),
    image_url: `/api/studio/image?path=${encodeURIComponent(rel)}`,
    shelfmark: meta.shelfmark || rel,
    pgpid: meta.pgpid || "",
    languages: meta.language || meta.script || "",
    orig_type: meta.orig_type || (meta.region ? `Eval Pack (${meta.region} · ${meta.century || "?"})` : "Eval Pack Folio"),
    description: meta.description || (meta.tri_f1 != null
      ? `tri_f1=${Number(meta.tri_f1).toFixed(3)} · CER=${meta.cer != null ? (meta.cer * 100).toFixed(1) + "%" : "?"} · lex3=${meta.lex3 ?? 0} · conf=${meta.confidence ?? 0}${(meta.flags || []).length ? ` · flags: ${meta.flags.join(", ")}` : ""}`
      : ""),
  };
  const engSel = document.getElementById("ocrEngineSel");
  if (engSel) engSel.value = "auto";
  switchTab("ocr", { push: false });
  selectScan(found, { pushUrl });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// Tab 4: Stratified OCR Eval Matrix & Low-Certainty Triage
async function loadEvalDashboard(preferredRunId = "") {
  const packSel = document.getElementById("evalPackSel");
  const runsEl = document.getElementById("evalRunsList");
  const triageEl = document.getElementById("evalTriageBox");
  try {
    const d = await apiJson("/api/studio/eval/runs");
    const packs = d.packs || [];
    packSel.innerHTML = packs.length
      ? packs.map(p => `<option value="${esc(p.pack_id)}">${esc(p.pack_id)} (${p.item_count} folios)</option>`).join("")
      : `<option value="genizah_heldout">genizah_heldout</option>`;
    const runs = d.runs || [];
    const targetRun = (preferredRunId && runs.some(x => x.run_id === preferredRunId))
      ? preferredRunId
      : (runs.length ? runs[0].run_id : "");
    runsEl.innerHTML = runs.length
      ? runs.map(r => `<button class="btn eval-run-pill ${r.run_id === targetRun ? "primary" : ""}" data-rid="${esc(r.run_id)}" style="font-size:0.74rem">📄 ${esc(r.run_id)} (${r.item_count}p · ${r.low_certainty_count} low-cert)</button>`).join("")
      : `<span class="muted">No saved matrix runs yet. Click <b>Run Eval Pack</b> or run <code>scripts/ocr_eval_matrix.py</code>.</span>`;
    runsEl.querySelectorAll(".eval-run-pill").forEach(b => {
      b.addEventListener("click", () => loadEvalRunDetail(b.dataset.rid, { pushUrl: true }));
    });
    if (targetRun) loadEvalRunDetail(targetRun, { pushUrl: false });

    const q = d.stage4_queue || [];
    if (!q.length) {
      triageEl.innerHTML = `<div class="muted">No Stage 4 investigation records logged yet in <code>data/eval/ocr_needs_investigation.jsonl</code>. All high &amp; low confidence folios from eval runs appear inside the run detail above!</div>`;
    } else {
      triageEl.innerHTML = q.slice(0, 20).map(it => {
        const rel = _toStudioRel(it.image_path);
        return `
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;padding:0.4rem 0.5rem;background:#17130d;border:1px solid #e3b34166;border-radius:6px;margin-bottom:0.35rem;font-size:0.76rem;flex-wrap:wrap">
            <div><b style="color:#ffd866">${esc(it.image_path || it.item_id || "folio")}</b> · stage: <code>${esc(it.selected_stage || it.highest_stage || "")}</code> · lex3: <b>${it.lex3 ?? it.total_lex3 ?? "?"}</b> · conf: <b>${it.confidence ?? it.mean_confidence ?? "?"}</b></div>
            ${rel ? `<button class="btn stage4-open-btn" data-rel="${esc(rel)}" style="font-size:0.71rem;padding:0.2rem 0.45rem">🔬 Inspect in Layout Lab</button>` : ""}
          </div>
        `;
      }).join("");
      triageEl.querySelectorAll(".stage4-open-btn").forEach(btn => {
        btn.addEventListener("click", () => openScanByRel(btn.dataset.rel));
      });
    }
  } catch (e) {
    runsEl.innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
  }
}

async function loadEvalRunDetail(runId, { pushUrl = true } = {}) {
  currentEvalRunId = runId;
  document.querySelectorAll(".eval-run-pill").forEach(b => {
    b.classList.toggle("primary", b.dataset.rid === runId);
  });
  if (pushUrl) {
    syncUrlParams({ tab: "eval", run: runId }, { push: true });
  }
  const box = document.getElementById("evalDetailBox");
  box.innerHTML = `<div class="muted">Loading ${esc(runId)}...</div>`;
  try {
    const r = await apiJson(`/api/studio/eval/run/${encodeURIComponent(runId)}`);
    const gateBadge = g => g === "PRODUCTION_READY"
      ? `<span class="badge-high">✅ ${esc(g)}</span>`
      : (g === "TUNE_PREPROCESS_OR_POST" ? `<span class="badge-med">🛠️ ${esc(g)}</span>` : `<span class="chip" style="border-color:#f8514988;color:#ff9492">🎯 ${esc(g)}</span>`);

    const engRows = Object.entries(r.engine_summary || {}).map(([eng, s]) => `
      <tr>
        <td><b>${esc(eng)}</b></td><td>${s.n}</td><td><b>${Number(s.mean_tri_f1).toFixed(3)}</b>${s.tri_f1_ci95 != null ? ` <span class="muted">±${Number(s.tri_f1_ci95).toFixed(3)}</span>` : ""}${s.median_tri_f1 != null ? ` <span class="muted">(med ${Number(s.median_tri_f1).toFixed(3)})</span>` : ""}</td>
        <td>${Number(s.mean_skel_cer).toFixed(3)}</td><td>${(s.mean_word_prec * 100).toFixed(1)}%</td>
        <td>${(s.mean_word_rec * 100).toFixed(1)}%</td><td><b>${s.total_gt_word_hits}</b></td>
        <td>${s.lex3_gt_spearman != null ? s.lex3_gt_spearman : "n/a"}</td><td>${s.mean_sec}s</td>
        <td>${gateBadge(s.decision_gate)}</td>
      </tr>
    `).join("");

    const strRows = (r.strata_summary || []).map(st => `
      <tr>
        <td><code>${esc(st.engine)}</code></td><td>${esc(st.script)}</td><td>${esc(st.region)}</td><td>${esc(st.century)}</td>
        <td>${st.n}</td><td><b>${Number(st.mean_tri_f1).toFixed(3)}</b></td>
        <td>${(st.mean_word_prec * 100).toFixed(1)}%</td><td>${st.low_certainty_count}</td>
        <td>${gateBadge(st.decision_gate)}</td>
      </tr>
    `).join("");

    const allRecs = (r.records || []).slice().sort((a, b) => Number(b.tri_f1 || 0) - Number(a.tri_f1 || 0));
    const lowCount = allRecs.filter(x => x.is_low_certainty).length;
    const highCount = allRecs.length - lowCount;

    const _normWord = w => String(w || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f\u0591-\u05C7\u064B-\u065F\u0670\u0640]/g, "").replace(/[^\p{L}\p{N}]+/gu, "");
    const _highlightAgainst = (text, refSet, matchColor, missColor) => {
      return String(text || "").split(/(\s+)/).map(tok => {
        if (/^\s+$/.test(tok)) return tok;
        const n = _normWord(tok);
        if (n.length < 2) return esc(tok);
        const hit = refSet.has(n);
        return `<span style="color:${hit ? matchColor : missColor};${hit ? "font-weight:600" : ""}">${esc(tok)}</span>`;
      }).join("");
    };

    let currentEvalFilter = "all";
    const getFilteredRecs = filterMode => allRecs.filter(rec => {
      if (filterMode === "low") return !!rec.is_low_certainty;
      if (filterMode === "high") return !rec.is_low_certainty;
      return true;
    });
    const buildEvalLbPlaylist = () => getFilteredRecs(currentEvalFilter)
      .map(rec => {
        const rel = _toStudioRel(rec.image_path);
        return rel ? {
          src: `/api/studio/image?path=${encodeURIComponent(rel)}`,
          title: `${rec.shelfmark} (tri_f1=${Number(rec.tri_f1 || 0).toFixed(3)} · lex3=${rec.lex3 ?? 0} · conf=${rec.confidence ?? 0})`,
          rel,
          shelfmark: rec.shelfmark || "",
          item_id: rec.item_id || "",
          script: rec.script || "hebrew",
        } : null;
      }).filter(Boolean);

    const renderFolioCards = filterMode => {
      currentEvalFilter = filterMode;
      const list = getFilteredRecs(filterMode);
      if (!list.length) return `<div class="muted">No documents match this filter.</div>`;
      return list.map(rec => {
        const idx = allRecs.indexOf(rec);
        const rel = _toStudioRel(rec.image_path);
        const imgUrl = rel ? `/api/studio/image?path=${encodeURIComponent(rel)}` : "";
        const f1 = Number(rec.tri_f1 || 0);
        const isLow = !!rec.is_low_certainty;
        const borderCol = isLow ? "#e3b34166" : (f1 >= 0.70 ? "#3fb95088" : "var(--border)");
        const bgCol = isLow ? "#17130d" : (f1 >= 0.70 ? "#0d1a14" : "#0d131d");
        const statusBadge = isLow
          ? `<span class="badge-med">⚠️ LOW-CERT</span>`
          : (f1 >= 0.70 ? `<span class="badge-high">✅ HIGH (${f1.toFixed(3)})</span>` : `<span class="chip">✓ OK (${f1.toFixed(3)})</span>`);
        const isRtl = ["hebrew", "arabic", "persian", "ottoman", "syriac"].includes(String(rec.script || "").toLowerCase());
        const hasGt = !!(rec.gt_text && rec.gt_text.trim());
        const ocrForCard = rec.full_text || rec.pred_sample || "";
        return `
          <div style="display:flex;gap:0.7rem;padding:0.55rem;background:${bgCol};border:1px solid ${borderCol};border-radius:6px;margin-bottom:0.45rem;align-items:flex-start;flex-wrap:wrap">
            ${imgUrl ? `<img src="${esc(imgUrl)}" class="zoomable" data-lb-title="${esc(rec.shelfmark)} (tri_f1=${f1.toFixed(3)})" title="Click to open full-screen Lightbox" loading="lazy" style="width:68px;height:90px;object-fit:cover;border-radius:4px;border:1px solid var(--border);flex-shrink:0" />` : ""}
            <div style="flex:1;min-width:240px">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.2rem">
                <div>
                  <b style="color:${isLow ? "#ffd866" : "#fff"};font-size:0.84rem">${esc(rec.shelfmark)}</b>
                  <span class="muted"> (${esc(rec.model_used || rec.engine)} · ${esc(rec.region)} · ${esc(rec.century)})</span>
                </div>
                ${statusBadge}
              </div>
              <div class="muted" style="margin-bottom:0.3rem">
                tri_f1=<b>${f1.toFixed(3)}</b> · CER=<b>${(Number(rec.cer || 0) * 100).toFixed(1)}%</b> · Word Prec/Rec=<b>${(Number(rec.word_prec || 0) * 100).toFixed(1)}% / ${(Number(rec.word_rec || 0) * 100).toFixed(1)}%</b> · Words=<b>${rec.pred_word_count ?? "?"}${rec.gt_word_count ? `/${rec.gt_word_count} (${Math.round(Number(rec.word_count_ratio || 0) * 100)}%)` : ""}</b> · GT/Clin hits=<b>${rec.gt_word_hits ?? 0}</b> · lex3=<b>${rec.lex3 ?? 0}</b> · conf=<b>${rec.confidence ?? 0}</b> · ${rec.sec ?? 0}s
                ${(rec.flags || []).length ? ` · flags: <code>${esc(rec.flags.join(", "))}</code>` : ""}
                ${rec.error ? ` · <span style="color:var(--red)">error: ${esc(rec.error)}</span>` : ""}
              </div>
              ${rec.pred_sample ? `<div class="${isRtl ? "rtl" : ""}" style="font-size:0.75rem;color:#c9d1d9;background:#090d14;border:1px solid #1f2b3d;border-radius:4px;padding:0.3rem 0.45rem;max-height:74px;overflow:auto;white-space:pre-wrap;margin-bottom:0.35rem">${esc(rec.pred_sample)}</div>` : ""}
              <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
                ${imgUrl ? `<button class="btn open-lb-rec-btn" data-idx="${idx}" style="font-size:0.71rem;padding:0.2rem 0.48rem;border-color:#58a6ff88;color:#79c0ff">🔍 Lightbox</button>` : ""}
                ${rel ? `<button class="btn open-triage-btn" data-idx="${idx}" data-rel="${esc(rel)}" style="font-size:0.71rem;padding:0.2rem 0.48rem">🔬 Inspect in Layout Lab</button>` : ""}
                ${rel ? `<button class="btn flag-tricky-btn rec-flag-btn" data-idx="${idx}" data-rel="${esc(rel)}" style="font-size:0.71rem;padding:0.2rem 0.48rem;${isFlaggedTricky(rel) ? "background:#3a2909;border-color:#e3b341;color:#ffd866" : "border-color:#e3b34177;color:#d2a84b"}">${isFlaggedTricky(rel) ? "🚩 In Tricky Gauntlet" : "🚩 Flag Tricky"}</button>` : ""}
                ${hasGt ? `<button class="btn toggle-diff-btn" data-idx="${idx}" style="font-size:0.71rem;padding:0.2rem 0.48rem;border-color:#3fb95088;color:#7ee787">🔀 GT vs. OCR Diff</button>` : ""}
                ${ocrForCard.length >= 12 ? `<button class="btn boundary-repair-rec-btn" data-idx="${idx}" style="font-size:0.71rem;padding:0.2rem 0.48rem;border-color:#3fb95066;color:#7ee787" title="Preview character-preserving word-boundary repair on this OCR output">🔧 Repair Boundaries</button>` : ""}
                ${ocrForCard.length >= 12 ? `<button class="btn purple translate-clin-btn" data-idx="${idx}" style="font-size:0.71rem;padding:0.2rem 0.48rem">🇬🇧 Translate &amp; Extract Drugs</button>` : ""}
              </div>
              <div id="recDiff_${idx}" style="display:none;margin-top:0.45rem"></div>
              <div id="recBoundary_${idx}" style="display:none;margin-top:0.45rem"></div>
              <div id="recClin_${idx}" style="display:none;margin-top:0.45rem"></div>
            </div>
          </div>
        `;
      }).join("");
    };

    const isCampaign = String(r.pack_id || "").startsWith("untranscribed_") || !!r.campaign_summary;
    const campBanner = isCampaign ? `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;padding:0.55rem 0.7rem;background:#10221b;border:1px solid #3fb95066;border-radius:6px;margin-bottom:0.65rem">
        <div style="font-size:0.78rem;color:#d6f5dc">
          <b>🧪 Untranscribed Discovery Campaign</b>
          ${r.campaign_summary ? ` · Clinical fragments: <b>${r.campaign_summary.fragments_with_clinical_terms}</b> · Visual join hits: <b>${(r.campaign_summary.visual_join_candidates || []).length}</b>` : ""}
        </div>
        <div style="display:flex;gap:0.35rem;align-items:center;flex-wrap:wrap">
          <button class="btn green" id="bulkImportExpBtn" style="font-size:0.74rem;padding:0.25rem 0.55rem">📥 Bulk-Import Usable Folios to Explorer (:8088)</button>
          <span id="bulkImportStatus" class="muted"></span>
        </div>
      </div>
    ` : "";

    box.innerHTML = `
      <div style="margin-bottom:0.5rem"><b>Run:</b> <code>${esc(r.run_id)}</code> · Pack: <code>${esc(r.pack_id)}</code> (${r.item_count} folios)</div>
      ${campBanner}
      <div style="overflow:auto;margin-bottom:0.75rem">
        <table style="width:100%;border-collapse:collapse;font-size:0.77rem">
          <thead><tr style="border-bottom:1px solid var(--border);text-align:left;color:var(--muted)">
            <th>Engine</th><th>N</th><th>tri_f1</th><th>Skel CER</th><th>Word Prec</th><th>Word Rec</th><th>GT/Clin Hits</th><th>lex3 ρ</th><th>Sec/p</th><th>Verdict</th>
          </tr></thead>
          <tbody>${engRows}</tbody>
        </table>
      </div>
      <b style="font-size:0.84rem;color:#79c0ff">Stratified by Script × Region × Century</b>
      <div style="overflow:auto;margin:0.35rem 0 0.85rem">
        <table style="width:100%;border-collapse:collapse;font-size:0.75rem">
          <thead><tr style="border-bottom:1px solid var(--border);text-align:left;color:var(--muted)">
            <th>Engine</th><th>Script</th><th>Region</th><th>Century</th><th>N</th><th>tri_f1</th><th>Word Prec</th><th>Low-Cert</th><th>Verdict</th>
          </tr></thead>
          <tbody>${strRows}</tbody>
        </table>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.45rem">
        <b style="font-size:0.86rem;color:#fff">📄 All Documents in Bundle (${allRecs.length} folios — sorted best to worst)</b>
        <div style="display:flex;gap:0.3rem;flex-wrap:wrap">
          <button class="btn primary rec-filter-btn" data-f="all" style="font-size:0.72rem;padding:0.2rem 0.5rem">All (${allRecs.length})</button>
          <button class="btn rec-filter-btn" data-f="high" style="font-size:0.72rem;padding:0.2rem 0.5rem">✅ High / Clean (${highCount})</button>
          <button class="btn rec-filter-btn" data-f="low" style="font-size:0.72rem;padding:0.2rem 0.5rem">⚠️ Low-Certainty (${lowCount})</button>
        </div>
      </div>
      <div id="evalAllFoliosList">${renderFolioCards("all")}</div>
    `;

    const bulkBtn = document.getElementById("bulkImportExpBtn");
    if (bulkBtn) {
      bulkBtn.addEventListener("click", async () => {
        const st = document.getElementById("bulkImportStatus");
        bulkBtn.disabled = true;
        st.textContent = "Importing usable fragments into Explorer...";
        try {
          const res = await apiJson("/api/studio/eval/bulk-import-explorer", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ run_id: r.run_id, min_tier: "USABLE_MED" }),
          });
          st.innerHTML = `<span style="color:#7ee787">✅ Imported <b>${res.imported_docs}</b> docs into Explorer :8088 (skipped ${res.skipped_docs} low-conf)!</span>`;
        } catch (e) {
          st.innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
        } finally {
          bulkBtn.disabled = false;
        }
      });
    }

    const bindRecButtons = () => {
      box.querySelectorAll(".rec-flag-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const rec = allRecs[Number(btn.dataset.idx)] || {};
          toggleTrickyGauntlet({
            local_path: btn.dataset.rel,
            shelfmark: rec.shelfmark || "",
            item_id: rec.item_id || "",
            script: rec.script || "hebrew",
          });
        });
      });
      box.querySelectorAll(".open-triage-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const rec = allRecs[Number(btn.dataset.idx)] || {};
          openScanByRel(btn.dataset.rel, rec, { pushUrl: true });
        });
      });
      box.querySelectorAll(".open-lb-rec-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const rec = allRecs[Number(btn.dataset.idx)] || {};
          const rel = _toStudioRel(rec.image_path);
          if (!rel) return;
          const playlist = buildEvalLbPlaylist();
          const pos = Math.max(0, playlist.findIndex(x => _normGauntletRel(x.rel) === _normGauntletRel(rel)));
          const it = playlist[pos] || { src: `/api/studio/image?path=${encodeURIComponent(rel)}`, title: rec.shelfmark, rel, shelfmark: rec.shelfmark, item_id: rec.item_id, script: rec.script };
          openStudioLightbox(it.src, it.title, { ...it, playlist, pos });
        });
      });
      box.querySelectorAll("img.zoomable").forEach(img => {
        img.addEventListener("click", e => {
          e.stopPropagation();
          const rel = _extractRelFromImgSrc(img.src);
          const playlist = buildEvalLbPlaylist();
          const pos = Math.max(0, playlist.findIndex(x => _normGauntletRel(x.rel) === _normGauntletRel(rel)));
          const it = playlist[pos] || { src: img.src, title: img.dataset.lbTitle || "Manuscript", rel };
          openStudioLightbox(it.src, it.title, { ...it, playlist, pos });
        });
      });
      box.querySelectorAll(".toggle-diff-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.idx);
          const rec = allRecs[idx] || {};
          const el = document.getElementById(`recDiff_${idx}`);
          if (!el) return;
          if (el.style.display === "block") { el.style.display = "none"; return; }
          const gtTxt = String(rec.gt_text || "");
          const hasFull = !!(rec.full_text && String(rec.full_text).trim());
          const prTxt = String(rec.full_text || rec.pred_sample || "");
          const isTruncPreview = !hasFull && Number(rec.pred_word_count || 0) > prTxt.trim().split(/\s+/).filter(Boolean).length + 5;
          const gtSet = new Set(gtTxt.split(/\s+/).map(_normWord).filter(w => w.length >= 2));
          const prSet = new Set(prTxt.split(/\s+/).map(_normWord).filter(w => w.length >= 2));
          const isRtl = ["hebrew", "arabic", "persian", "ottoman", "syriac"].includes(String(rec.script || "").toLowerCase());
          el.style.display = "block";
          el.innerHTML = `
            ${isTruncPreview ? `<div style="margin-bottom:0.4rem;padding:0.3rem 0.5rem;background:#2a1f0b;border:1px solid #e3b34188;border-radius:4px;font-size:0.74rem;color:#ffd866">⚠️ Older run only stored a 220-char preview — OCR actually extracted <b>${rec.pred_word_count} words</b> (vs ${rec.gt_word_count || "?"} GT words). Re-run eval to inspect full OCR text &amp; diff.</div>` : ""}
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.5rem">
              <div style="background:#080c12;border:1px solid #243248;border-radius:5px;padding:0.45rem">
                <div class="muted" style="margin-bottom:0.25rem"><b style="color:#7ee787">Human Ground Truth</b> (${rec.gt_word_count ?? gtTxt.split(/\s+/).filter(Boolean).length}w · green = recovered, dim = missed)</div>
                <div class="${isRtl ? "rtl" : ""}" style="font-size:0.78rem;max-height:320px;overflow:auto;white-space:pre-wrap">${_highlightAgainst(gtTxt.slice(0, 8000), prSet, "#7ee787", "#8b949e")}</div>
              </div>
              <div style="background:#080c12;border:1px solid #243248;border-radius:5px;padding:0.45rem">
                <div class="muted" style="margin-bottom:0.25rem"><b style="color:#79c0ff">OCR Prediction</b> (${rec.pred_word_count ?? prTxt.split(/\s+/).filter(Boolean).length}w${isTruncPreview ? " · 220-char preview" : ""} · green = exact GT match, amber = mismatch)</div>
                <div class="${isRtl ? "rtl" : ""}" style="font-size:0.78rem;max-height:320px;overflow:auto;white-space:pre-wrap">${_highlightAgainst(prTxt.slice(0, 8000), gtSet, "#7ee787", "#ffd866")}</div>
              </div>
            </div>
          `;
        });
      });
      box.querySelectorAll(".boundary-repair-rec-btn").forEach(btn => {
        btn.addEventListener("click", async () => {
          const idx = Number(btn.dataset.idx);
          const rec = allRecs[idx] || {};
          const el = document.getElementById(`recBoundary_${idx}`);
          if (!el) return;
          if (el.style.display === "block") { el.style.display = "none"; return; }
          const rawTxt = String(rec.full_text || rec.pred_sample || "");
          if (!rawTxt.trim()) return;
          el.style.display = "block";
          el.innerHTML = `<div class="muted">Running character-preserving word-boundary repair...</div>`;
          btn.disabled = true;
          try {
            const res = await apiJson("/api/studio/word-boundary-repair", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ text: rawTxt, script: rec.script || "auto" }),
            });
            const isRtl = ["hebrew", "arabic", "persian", "ottoman", "syriac"].includes(String(res.script || rec.script || "").toLowerCase());
            const jChips = (res.joins || []).slice(0, 15).map(j => `<span class="chip" style="border-color:#3fb95066">${esc(j.before)} → <b>${esc(j.after)}</b></span>`).join(" ");
            const sChips = (res.splits || []).slice(0, 15).map(s => `<span class="chip" style="border-color:#58a6ff66">${esc(s.before)} → <b>${esc(s.after)}</b></span>`).join(" ");
            el.innerHTML = `
              <div style="background:#0d1c16;border:1px solid #3fb95066;border-radius:6px;padding:0.5rem;font-size:0.76rem">
                <div style="margin-bottom:0.35rem"><b style="color:#7ee787">🔧 Word-Boundary Repair (${esc(res.script)}): ${res.join_count} join${res.join_count === 1 ? "" : "s"}, ${res.split_count} split${res.split_count === 1 ? "" : "s"} · 0 letters altered</b></div>
                ${jChips ? `<div style="margin-bottom:0.25rem"><span class="muted">Joins:</span> ${jChips}</div>` : ""}
                ${sChips ? `<div style="margin-bottom:0.3rem"><span class="muted">Splits:</span> ${sChips}</div>` : ""}
                <div class="${isRtl ? "rtl" : ""}" style="background:#080c12;border:1px solid #243248;border-radius:4px;padding:0.4rem;max-height:220px;overflow:auto;white-space:pre-wrap;color:#e6edf3">${esc(res.text || "")}</div>
              </div>
            `;
          } catch (e) {
            el.innerHTML = `<div style="color:var(--red)">Boundary repair failed: ${esc(e.message)}</div>`;
          } finally {
            btn.disabled = false;
          }
        });
      });
      box.querySelectorAll(".translate-clin-btn").forEach(btn => {
        btn.addEventListener("click", async () => {
          const idx = Number(btn.dataset.idx);
          const rec = allRecs[idx] || {};
          const el = document.getElementById(`recClin_${idx}`);
          if (!el) return;
          el.style.display = "block";
          el.innerHTML = `<div class="muted">Translating &amp; extracting clinical materia medica on Lemonade GPU (Gemma-4-26B)...</div>`;
          btn.disabled = true;
          try {
            const tr = await apiJson("/api/studio/eval/translate-clinical", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                text: rec.full_text || rec.pred_sample || "",
                shelfmark: rec.shelfmark || "",
                script: rec.script || "hebrew",
                language: rec.language || "Judaeo-Arabic",
                model: document.getElementById("visionModelSel").value || null,
              }),
            });
            const ings = (tr.ingredients || []).map(x => `<span class="badge-high" style="margin:0.1rem">${esc(x)}</span>`).join(" ");
            const ails = (tr.ailments || []).map(x => `<span class="badge-med" style="margin:0.1rem">${esc(x)}</span>`).join(" ");
            el.innerHTML = `
              <div style="background:#101926;border:1px solid #bc8cff66;border-radius:6px;padding:0.55rem;font-size:0.78rem">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.35rem">
                  <b style="color:#e0c8ff">🇬🇧 ${esc(tr.document_type || "Clinical Translation")}</b>
                  <span class="chip">${esc(tr.legibility_verdict || "")} · ${esc(tr.model_used || "")}</span>
                </div>
                <div style="color:#e6edf3;white-space:pre-wrap;line-height:1.5;margin-bottom:0.4rem">${esc(tr.english_translation || "")}</div>
                ${ings ? `<div style="margin-bottom:0.25rem"><b style="color:#7ee787">🌿 Materia Medica / Dosages:</b> ${ings}</div>` : ""}
                ${ails ? `<div style="margin-bottom:0.25rem"><b style="color:#ffd866">🩺 Ailments:</b> ${ails}</div>` : ""}
                ${tr.rare_or_notable ? `<div class="muted"><b>✨ Notable:</b> ${esc(tr.rare_or_notable)}</div>` : ""}
              </div>
            `;
          } catch (e) {
            el.innerHTML = `<div style="color:var(--red)">Translation failed: ${esc(e.message)}</div>`;
          } finally {
            btn.disabled = false;
          }
        });
      });
    };
    bindRecButtons();

    box.querySelectorAll(".rec-filter-btn").forEach(fbtn => {
      fbtn.addEventListener("click", () => {
        box.querySelectorAll(".rec-filter-btn").forEach(b => b.classList.remove("primary"));
        fbtn.classList.add("primary");
        document.getElementById("evalAllFoliosList").innerHTML = renderFolioCards(fbtn.dataset.f);
        bindRecButtons();
      });
    });
  } catch (e) {
    box.innerHTML = `<div style="color:var(--red)">${esc(e.message)}</div>`;
  }
}

async function restoreFromUrl() {
  const sp = getUrlParams();
  const pool = sp.get("pool") || "all";
  const poolSel = document.getElementById("scanPoolFilter");
  if (poolSel && Array.from(poolSel.options).some(o => o.value === pool)) {
    poolSel.value = pool;
  }
  await loadScans();
  const tab = sp.get("tab") || "ocr";
  const runId = sp.get("run") || "";
  const scanPath = sp.get("scan") || "";
  if (tab === "eval") {
    switchTab("eval", { push: false, runId });
  } else if (tab === "joins" || tab === "stylo") {
    switchTab(tab, { push: false });
  } else {
    switchTab("ocr", { push: false });
    if (scanPath) openScanByRel(scanPath, {}, { pushUrl: false });
  }
}

window.addEventListener("popstate", () => { restoreFromUrl(); });
loadVisionModels();
loadGauntletSet();
restoreFromUrl();

document.getElementById("evalRefreshBtn").addEventListener("click", loadEvalDashboard);
document.getElementById("evalRunBtn").addEventListener("click", async () => {
  const btn = document.getElementById("evalRunBtn");
  const st = document.getElementById("evalRunStatus");
  const pack = document.getElementById("evalPackSel").value;
  const eng = document.getElementById("evalEngSel").value;
  btn.disabled = true;
  st.textContent = `Running stratified evaluation on '${pack}' (${eng})...`;
  try {
    const r = await apiJson(`/api/studio/eval/run-pack?pack_id=${encodeURIComponent(pack)}&engines=${encodeURIComponent(eng)}&max_items=10`, { method: "POST" });
    st.innerHTML = `<span style="color:#7ee787">✓ Completed run <code>${esc(r.run_id)}</code> (${r.item_count} folios).</span>`;
    await loadEvalDashboard();
    await loadEvalRunDetail(r.run_id);
  } catch (e) {
    st.innerHTML = `<span style="color:var(--red)">Eval failed: ${esc(e.message)}</span>`;
  } finally {
    btn.disabled = false;
  }
});

// Interactive Paleographic Lightbox (zoom / pan / rotate / mirror / live contrast / ← → nav / F flag)
const lbState = {
  scale: 1, tx: 0, ty: 0, rot: 0, mirror: false, invert: false, contrast: 100, bright: 100,
  dragging: false, sx: 0, sy: 0, rel: "", shelfmark: "", item_id: "", script: "hebrew",
  playlist: [], pos: -1,
};

function _extractRelFromImgSrc(src) {
  try {
    const u = new URL(src, window.location.origin);
    const p = u.searchParams.get("path");
    if (p) return _normGauntletRel(p);
  } catch {}
  return activeScan ? _normGauntletRel(activeScan.local_path) : "";
}

function applyLightboxTransform() {
  const img = document.getElementById("lbImg");
  if (!img) return;
  const sx = lbState.mirror ? -lbState.scale : lbState.scale;
  img.style.transform = `translate(${lbState.tx}px, ${lbState.ty}px) scale(${sx}, ${lbState.scale}) rotate(${lbState.rot}deg)`;
  img.style.filter = `contrast(${lbState.contrast}%) brightness(${lbState.bright}%)${lbState.invert ? " invert(1)" : ""}`;
  const badge = document.getElementById("lbZoomBadge");
  if (badge) badge.textContent = `${Math.round(lbState.scale * 100)}%${lbState.rot ? ` · ${lbState.rot}°` : ""}${lbState.mirror ? " · mirrored" : ""}`;
}

function resetLightboxState() {
  Object.assign(lbState, { scale: 1, tx: 0, ty: 0, rot: 0, mirror: false, invert: false, contrast: 100, bright: 100 });
  document.getElementById("lbContrast").value = "100";
  document.getElementById("lbBright").value = "100";
  applyLightboxTransform();
}

function _updateLightboxNavUi() {
  const hasList = Array.isArray(lbState.playlist) && lbState.playlist.length > 1 && lbState.pos >= 0;
  const prevBtn = document.getElementById("lbPrevBtn");
  const nextBtn = document.getElementById("lbNextBtn");
  const posBadge = document.getElementById("lbPosBadge");
  if (prevBtn) prevBtn.style.display = hasList ? "inline-block" : "none";
  if (nextBtn) nextBtn.style.display = hasList ? "inline-block" : "none";
  if (posBadge) {
    posBadge.style.display = hasList ? "inline-block" : "none";
    if (hasList) posBadge.textContent = `${lbState.pos + 1} / ${lbState.playlist.length}`;
  }
}

function stepLightbox(delta) {
  if (!Array.isArray(lbState.playlist) || lbState.playlist.length < 2) return;
  const n = lbState.playlist.length;
  const nextPos = ((lbState.pos + delta) % n + n) % n;
  const it = lbState.playlist[nextPos];
  if (!it) return;
  lbState.pos = nextPos;
  const img = document.getElementById("lbImg");
  if (img) img.src = it.src;
  document.getElementById("lbTitle").textContent = it.title || it.shelfmark || "Manuscript Inspection";
  lbState.rel = _normGauntletRel(it.rel || _extractRelFromImgSrc(it.src));
  lbState.shelfmark = it.shelfmark || it.title || "";
  lbState.item_id = it.item_id || "";
  lbState.script = it.script || "hebrew";
  resetLightboxState();
  _updateLightboxNavUi();
  syncAllGauntletUi();
}

function openStudioLightbox(src, title, meta = {}) {
  const ov = document.getElementById("studioLightbox");
  const img = document.getElementById("lbImg");
  if (!ov || !img || !src) return;
  img.src = src;
  document.getElementById("lbTitle").textContent = title || "Manuscript Inspection";
  lbState.rel = _normGauntletRel(meta.rel || _extractRelFromImgSrc(src));
  lbState.shelfmark = meta.shelfmark || title || "";
  lbState.item_id = meta.item_id || "";
  lbState.script = meta.script || "hebrew";
  if (Array.isArray(meta.playlist) && meta.playlist.length) {
    lbState.playlist = meta.playlist;
    lbState.pos = typeof meta.pos === "number" ? meta.pos : Math.max(0, meta.playlist.findIndex(x => _normGauntletRel(x.rel) === lbState.rel));
  } else if (studioScans.length > 1 && lbState.rel) {
    // Allow ←/→ stepping through the local Scan Pool too when opened from Tab 1!
    const spIdx = studioScans.findIndex(s => _normGauntletRel(s.local_path) === lbState.rel);
    if (spIdx >= 0) {
      lbState.playlist = studioScans.map(s => ({ src: s.image_url, title: s.shelfmark, rel: s.local_path, shelfmark: s.shelfmark }));
      lbState.pos = spIdx;
    } else {
      lbState.playlist = [];
      lbState.pos = -1;
    }
  } else {
    lbState.playlist = [];
    lbState.pos = -1;
  }
  resetLightboxState();
  _updateLightboxNavUi();
  syncAllGauntletUi();
  ov.classList.add("open");
}

function closeStudioLightbox() {
  const ov = document.getElementById("studioLightbox");
  if (ov) ov.classList.remove("open");
}

(function initLightboxControls() {
  const ov = document.getElementById("studioLightbox");
  const stage = document.getElementById("lbStage");
  if (!ov || !stage) return;

  // Global click delegation: any .img-box or .zoomable opens directly in the Lightbox!
  document.addEventListener("click", e => {
    const img = e.target.closest("img.img-box, img.zoomable");
    if (img && !img.closest("#studioLightbox")) {
      const title = img.dataset.lbTitle || (activeScan ? activeScan.shelfmark : "Manuscript Detail");
      openStudioLightbox(img.src, title);
    }
  });

  document.getElementById("lbClose").addEventListener("click", closeStudioLightbox);
  const lbPrev = document.getElementById("lbPrevBtn");
  const lbNext = document.getElementById("lbNextBtn");
  if (lbPrev) lbPrev.addEventListener("click", () => stepLightbox(-1));
  if (lbNext) lbNext.addEventListener("click", () => stepLightbox(1));
  const lbFlagBtn = document.getElementById("lbFlagTrickyBtn");
  if (lbFlagBtn) {
    lbFlagBtn.addEventListener("click", () => {
      if (lbState.rel) toggleTrickyGauntlet({ local_path: lbState.rel, shelfmark: lbState.shelfmark, item_id: lbState.item_id, script: lbState.script });
    });
  }
  document.getElementById("lbReset").addEventListener("click", resetLightboxState);
  document.getElementById("lbZoomIn").addEventListener("click", () => { lbState.scale = Math.min(8, lbState.scale * 1.3); applyLightboxTransform(); });
  document.getElementById("lbZoomOut").addEventListener("click", () => { lbState.scale = Math.max(0.4, lbState.scale / 1.3); applyLightboxTransform(); });
  document.getElementById("lbRotLeft").addEventListener("click", () => { lbState.rot = (lbState.rot + 270) % 360; applyLightboxTransform(); });
  document.getElementById("lbRotRight").addEventListener("click", () => { lbState.rot = (lbState.rot + 90) % 360; applyLightboxTransform(); });
  document.getElementById("lbMirror").addEventListener("click", () => { lbState.mirror = !lbState.mirror; applyLightboxTransform(); });
  document.getElementById("lbInvert").addEventListener("click", () => { lbState.invert = !lbState.invert; applyLightboxTransform(); });
  document.getElementById("lbContrast").addEventListener("input", e => { lbState.contrast = Number(e.target.value); applyLightboxTransform(); });
  document.getElementById("lbBright").addEventListener("input", e => { lbState.bright = Number(e.target.value); applyLightboxTransform(); });

  stage.addEventListener("wheel", e => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    lbState.scale = Math.max(0.4, Math.min(8, lbState.scale * factor));
    applyLightboxTransform();
  }, { passive: false });

  stage.addEventListener("mousedown", e => {
    if (e.button !== 0) return;
    lbState.dragging = true;
    lbState.sx = e.clientX - lbState.tx;
    lbState.sy = e.clientY - lbState.ty;
    stage.classList.add("dragging");
  });
  window.addEventListener("mousemove", e => {
    if (!lbState.dragging) return;
    lbState.tx = e.clientX - lbState.sx;
    lbState.ty = e.clientY - lbState.sy;
    applyLightboxTransform();
  });
  window.addEventListener("mouseup", () => {
    if (lbState.dragging) { lbState.dragging = false; stage.classList.remove("dragging"); }
  });
  stage.addEventListener("dblclick", resetLightboxState);
  document.addEventListener("keydown", e => {
    if (!ov.classList.contains("open")) return;
    if (e.key === "Escape") closeStudioLightbox();
    else if (e.key === "ArrowLeft") { e.preventDefault(); stepLightbox(-1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); stepLightbox(1); }
    else if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      if (lbState.rel) toggleTrickyGauntlet({ local_path: lbState.rel, shelfmark: lbState.shelfmark, item_id: lbState.item_id, script: lbState.script });
    }
    else if (e.key === "+" || e.key === "=") { lbState.scale = Math.min(8, lbState.scale * 1.25); applyLightboxTransform(); }
    else if (e.key === "-") { lbState.scale = Math.max(0.4, lbState.scale / 1.25); applyLightboxTransform(); }
    else if (e.key === "r" || e.key === "R") { lbState.rot = (lbState.rot + 90) % 360; applyLightboxTransform(); }
    else if (e.key === "m" || e.key === "M") { lbState.mirror = !lbState.mirror; applyLightboxTransform(); }
  });
})();

// ============================================================================
// TAB 5: LOW-CONFIDENCE LINE-CROP QUEUE & SEQUENTIAL MULTI-MODEL ARENA
// ============================================================================
let arenaModelsCache = null;
let arenaPollTimer = null;

async function loadArenaDashboard() {
  await Promise.all([loadArenaModels(), loadArenaQueue()]);
}

async function loadArenaModels() {
  try {
    const info = await apiJson("/api/studio/arena/models");
    arenaModelsCache = info;

    // Populate eval packs selector
    const psel = document.getElementById("arenaPackSel");
    if (psel) {
      const prev = psel.value;
      const packs = info.eval_packs || [];
      psel.innerHTML = packs.length
        ? packs.map(p => `<option value="${esc(p.pack_id)}">${esc(p.pack_id)} (${p.count}p · ${esc(p.script || "mixed")})</option>`).join("")
        : `<option value="">(No eval packs)</option>`;
      if (prev && packs.some(p => p.pack_id === prev)) psel.value = prev;
    }

    // Build sequential model roster checkboxes
    const rbox = document.getElementById("arenaRosterBox");
    if (rbox) {
      const vis = info.vision_models || [];
      const loadedSet = new Set(info.loaded_models || []);
      const defaultChecked = new Set(["Gemma-4-26B-A4B-it-MTP-GGUF", "Qwen3.6-27B-MTP-GGUF"]);
      // Keep roster focused: HF specialists first, then flagship vision models
      const sortedVis = [...vis].sort((a, b) => (b.is_hf_specialist ? 1 : 0) - (a.is_hf_specialist ? 1 : 0) || a.id.localeCompare(b.id));
      let html = "";
      if (!info.lemonade_online) {
        html += `<div style="color:#ffd866;margin-bottom:0.4rem">⚠️ Lemonade Server offline — start Lemonade on :8000 to run GPU vision models.</div>`;
      }
      if (sortedVis.length) {
        html += `<div style="font-size:0.75rem;color:#79c0ff;font-weight:700;margin-bottom:0.3rem">Lemonade GPU Vision &amp; HTR Models (loaded one at a time):</div>`;
        html += sortedVis.map(m => {
          const isSpec = !!m.is_hf_specialist;
          const isHot = loadedSet.has(m.id);
          const defChk = isSpec || defaultChecked.has(m.id);
          const slug = m.id.replace(/[^a-zA-Z0-9]+/g, "_").toLowerCase();
          return `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;padding:0.28rem 0.4rem;margin-bottom:0.25rem;background:#0c1320;border:1px solid ${isSpec ? "#e3b34166" : "var(--border)"};border-radius:5px;font-size:0.76rem">
              <div style="min-width:0;flex:1">
                <b style="color:${isSpec ? "#ffd866" : "#fff"}">${isSpec ? "🤗 " : "👁 "}${esc(m.id)}</b>
                ${isHot ? `<span class="chip" style="border-color:#3fb95088;color:#7ee787;margin-left:0.25rem">HOT</span>` : ""}
                ${m.size_gb ? `<span class="muted"> (${m.size_gb} GB)</span>` : ""}
              </div>
              <div style="display:flex;gap:0.45rem;flex-shrink:0">
                ${isSpec
                  ? `<label title="Purpose-built HTR direct line transcription"><input type="checkbox" class="arena-model-chk" data-backend="lemonade" data-model="${esc(m.id)}" data-mode="ocr_direct" data-slot="${esc(slug)}__direct" data-label="${esc(m.id)} (Direct HTR)" ${defChk ? "checked" : ""} /> Direct</label>`
                  : `<label title="Sees ONLY the line crop image (no Kraken draft)"><input type="checkbox" class="arena-model-chk" data-backend="lemonade" data-model="${esc(m.id)}" data-mode="blind" data-slot="${esc(slug)}__blind" data-label="${esc(m.id)} (Blind)" ${defChk ? "checked" : ""} /> Blind</label>`
                }
                <label title="Sees line crop + Kraken CTC Beam draft with [a/b] ambiguous glyph cloud"><input type="checkbox" class="arena-model-chk" data-backend="lemonade" data-model="${esc(m.id)}" data-mode="ctc_guided" data-slot="${esc(slug)}__guided" data-label="${esc(m.id)} (CTC-Guided)" ${defChk ? "checked" : ""} /> CTC-Guided</label>
              </div>
            </div>
          `;
        }).join("");
      }
      const krk = (info.kraken_models || []).filter(k => k.installed);
      if (krk.length) {
        html += `<div style="font-size:0.75rem;color:#bc8cff;font-weight:700;margin:0.5rem 0 0.25rem">Alternate Kraken Checkpoints (Warm CPU Daemon):</div><div style="display:flex;flex-wrap:wrap;gap:0.35rem">`;
        html += krk.map(k => `
          <label class="chip" style="cursor:pointer">
            <input type="checkbox" class="arena-model-chk" data-backend="kraken" data-preset="${esc(k.preset)}" data-mode="beam" data-slot="kraken_${esc(k.preset)}_beam" data-label="Kraken ${esc(k.preset)} (Beam)" />
            ${esc(k.preset)} <span class="muted">(${esc(k.script)})</span>
          </label>
        `).join("") + `</div>`;
      }
      rbox.innerHTML = html || `<span class="muted">No vision models available.</span>`;
    }

    // Build HF Purpose-Built HTR Catalog
    const hfBox = document.getElementById("arenaHfCatalogBox");
    if (hfBox) {
      const cat = info.hf_catalog || [];
      hfBox.innerHTML = cat.map(m => `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;padding:0.38rem 0.5rem;margin-bottom:0.32rem;background:#0c1320;border:1px solid var(--border);border-radius:6px;font-size:0.76rem">
          <div style="min-width:0;flex:1">
            <div style="font-weight:700;color:#fff">${esc(m.title)} <span class="chip">${m.size_gb} GB</span></div>
            <div class="muted" style="font-size:0.71rem">${esc(m.notes)} · Scripts: <b>${esc((m.scripts || []).join(", "))}</b></div>
          </div>
          <div style="flex-shrink:0">
            ${m.installed
              ? `<span class="badge-high">✅ Installed</span>`
              : `<button class="btn" data-pull-hf="${esc(m.model_name)}" style="border-color:#e3b34188;color:#ffd866;font-size:0.72rem">⬇️ Pull GGUF</button>`
            }
          </div>
        </div>
      `).join("");
      hfBox.querySelectorAll("[data-pull-hf]").forEach(btn => {
        btn.addEventListener("click", () => pullHfArenaModel(btn.dataset.pullHf));
      });
    }
  } catch (e) {
    const rbox = document.getElementById("arenaRosterBox");
    if (rbox) rbox.textContent = `Could not load Arena models: ${e.message}`;
  }
}

async function pullHfArenaModel(catalogId) {
  if (!confirm(`Download & register ${catalogId} (GGUF + mmproj) into local Lemonade Server?`)) return;
  try {
    await apiJson("/api/studio/arena/pull-hf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ catalog_id: catalogId }),
    });
    startArenaStatusPoll();
  } catch (e) {
    alert(`Could not start pull: ${e.message}`);
  }
}

async function loadArenaQueue() {
  const sf = (document.getElementById("arenaScriptFilter") || {}).value || "all";
  try {
    const data = await apiJson(`/api/studio/arena/queue?script=${encodeURIComponent(sf)}`);
    renderArenaJobBanner(data.job);
    renderArenaLeaderboard(data.summary);
    renderArenaLines(data.lines || []);
    if (data.job && data.job.running) startArenaStatusPoll();
  } catch (e) {
    const box = document.getElementById("arenaLinesBox");
    if (box) box.textContent = `Failed to load Arena queue: ${e.message}`;
  }
}

function renderArenaJobBanner(job) {
  const b = document.getElementById("arenaJobBanner");
  const runBtn = document.getElementById("arenaRunBatchBtn");
  if (!b) return;
  if (job && job.running) {
    const elapsed = job.started_at ? Math.round(Date.now() / 1000 - job.started_at) : 0;
    let msg = `⏳ Running ${esc(job.kind || "batch")}: phase=<b>${esc(job.phase)}</b>`;
    if (job.model) msg += ` · model=<b>${esc(job.model)}</b>`;
    if (job.line_total) msg += ` · line <b>${job.line_index}/${job.line_total}</b>`;
    if (job.group_total) msg += ` (group ${job.group_index || 1}/${job.group_total})`;
    msg += ` · ${elapsed}s elapsed`;
    b.style.display = "block";
    b.innerHTML = msg;
    if (runBtn) runBtn.disabled = true;
  } else if (job && job.error) {
    b.style.display = "block";
    b.style.borderColor = "#f8514988";
    b.innerHTML = `❌ Last job error: ${esc(job.error)}`;
    if (runBtn) runBtn.disabled = false;
  } else if (job && job.phase === "done" && job.last_result) {
    b.style.display = "block";
    b.style.borderColor = "#3fb95088";
    const lr = job.last_result;
    b.innerHTML = job.kind === "pull_hf"
      ? `✅ Pulled <b>${esc(job.model)}</b> into Lemonade! It is now ready in the Sequential Roster.`
      : `✅ Sequential batch finished: <b>${lr.processed_calls || 0}</b> line inferences in <b>${lr.total_sec || 0}s</b>.`;
    if (runBtn) runBtn.disabled = false;
  } else {
    b.style.display = "none";
    if (runBtn) runBtn.disabled = false;
  }
}

function startArenaStatusPoll() {
  if (arenaPollTimer) return;
  arenaPollTimer = setInterval(async () => {
    try {
      const st = await apiJson("/api/studio/arena/status");
      renderArenaJobBanner(st);
      if (!st.running) {
        clearInterval(arenaPollTimer);
        arenaPollTimer = null;
        await loadArenaDashboard();
      }
    } catch {
      clearInterval(arenaPollTimer);
      arenaPollTimer = null;
    }
  }, 2000);
}

function renderArenaLeaderboard(summary) {
  const box = document.getElementById("arenaLeaderboardBox");
  if (!box) return;
  const lb = (summary && summary.leaderboard) || [];
  if (!lb.length) {
    box.innerHTML = `<span class="muted">No model results yet. Harvest low-confidence lines and click <b>Run Sequential Batch</b>.</span>`;
    return;
  }
  const bySc = Object.entries(summary.by_script || {}).map(([k, v]) => `${k}: ${v}`).join(" · ");
  box.innerHTML = `
    <div class="muted" style="margin-bottom:0.45rem">
      Queued lines: <b>${summary.total_lines}</b> (${summary.lines_with_gt} with auto-aligned Human GT) ${bySc ? `· ${esc(bySc)}` : ""}
    </div>
    <div style="overflow-x:auto">
      <table style="width:100%;border-collapse:collapse;font-size:0.78rem">
        <thead>
          <tr style="border-bottom:1px solid var(--border);color:var(--muted);text-align:left">
            <th style="padding:0.32rem">Model / Mode</th>
            <th style="padding:0.32rem">Lines</th>
            <th style="padding:0.32rem">Mean tri_f1</th>
            <th style="padding:0.32rem">Mean CER</th>
            <th style="padding:0.32rem">Skel CER</th>
            <th style="padding:0.32rem">GT Hits</th>
            <th style="padding:0.32rem">Mean lex3</th>
            <th style="padding:0.32rem">W / L / T vs Beam</th>
            <th style="padding:0.32rem">Sec/Line</th>
          </tr>
        </thead>
        <tbody>
          ${lb.map((r, i) => `
            <tr style="border-bottom:1px solid #1b2538;${i === 0 ? "background:#10291b" : ""}">
              <td style="padding:0.34rem"><b>${i === 0 ? "🥇 " : ""}${esc(r.label)}</b> <span class="chip">${esc(r.mode)}</span></td>
              <td style="padding:0.34rem">${r.n_done}${r.n_errors ? ` <span style="color:#ff9492">(${r.n_errors} err)</span>` : ""}</td>
              <td style="padding:0.34rem;font-weight:700;color:${r.mean_tri_f1 != null && r.mean_tri_f1 >= 0.55 ? "#7ee787" : "#ffd866"}">${r.mean_tri_f1 != null ? r.mean_tri_f1.toFixed(3) : "—"}</td>
              <td style="padding:0.34rem">${r.mean_cer != null ? (r.mean_cer * 100).toFixed(1) + "%" : "—"}</td>
              <td style="padding:0.34rem">${r.mean_skel_cer != null ? (r.mean_skel_cer * 100).toFixed(1) + "%" : "—"}</td>
              <td style="padding:0.34rem">${r.n_gt ? r.total_gt_hits : "—"}</td>
              <td style="padding:0.34rem">${r.mean_lex3.toFixed(2)} <span class="muted">(${r.total_lex3})</span></td>
              <td style="padding:0.34rem">${r.slot === "kraken_beam" ? "baseline" : `<span style="color:#7ee787">${r.wins_vs_beam}W</span> / <span style="color:#ff9492">${r.losses_vs_beam}L</span> / ${r.ties_vs_beam}T`}</td>
              <td style="padding:0.34rem">${r.mean_sec.toFixed(2)}s</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
}

function renderArenaLines(lines) {
  const cnt = document.getElementById("arenaQueueCount");
  if (cnt) cnt.textContent = lines.length;
  const box = document.getElementById("arenaLinesBox");
  if (!box) return;
  if (!lines.length) {
    box.innerHTML = `<span class="muted">Queue is empty. Harvest lines from an Eval Pack above or click <b>🥊 Queue Hard Lines</b> on any folio in the OCR tab.</span>`;
    return;
  }
  box.innerHTML = lines.map(ln => {
    const dirCls = ln.rtl ? "rtl" : "";
    const resList = Object.values(ln.results || {});
    // Identify best model on this line (by tri_f1 if GT present, else lex3)
    let bestSlot = "";
    let bestScore = -1;
    for (const r of resList) {
      if (r.error || !r.text) continue;
      const m = r.metrics || {};
      const sc = m.tri_f1 != null ? m.tri_f1 : (m.lex3 || 0) * 0.01;
      if (sc > bestScore) { bestScore = sc; bestSlot = r.slot; }
    }
    const cons = ln.consensus || {};
    const sharedHtml = (cons.shared_tokens || []).length
      ? `<span class="chip" style="border-color:#3fb95066;color:#7ee787">🤝 Consensus (${cons.voter_count} models): ${esc(cons.shared_tokens.slice(0, 6).join(" · "))}</span>`
      : "";
    return `
      <div style="background:#0c1320;border:1px solid var(--border);border-radius:8px;padding:0.7rem;margin-bottom:0.7rem">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem">
          <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center">
            <b style="color:#fff">${esc(ln.shelfmark)}</b>
            <span class="chip">${esc(ln.script)}</span>
            ${ln.region ? `<span class="chip">${esc(ln.region)}</span>` : ""}
            ${ln.century ? `<span class="chip">${esc(ln.century)}</span>` : ""}
            <span class="badge-med">Kraken conf ${Number(ln.kraken_conf || 0).toFixed(2)} · ${ln.uncertain_count || 0} uncertain</span>
            ${sharedHtml}
          </div>
          <button class="btn arena-rm-line" data-lid="${esc(ln.line_id)}" style="font-size:0.7rem;padding:0.18rem 0.45rem;border-color:#f8514955;color:#ff9492">✕ Remove</button>
        </div>

        <div style="margin-bottom:0.5rem;background:#070b12;border:1px solid #1e2a3f;border-radius:6px;padding:0.4rem;overflow-x:auto">
          <img src="${esc(ln.crop_url)}" class="zoomable" data-lb-title="${esc(ln.shelfmark)} — Line ${ln.line_index}" style="max-height:92px;max-width:100%;display:block;border-radius:4px" />
        </div>

        ${ln.kraken_hint ? `<div style="font-size:0.74rem;margin-bottom:0.35rem;color:#d2a8ff"><b>CTC Cloud:</b> <span class="${dirCls}" style="font-size:0.92rem">${esc(ln.kraken_hint)}</span></div>` : ""}
        ${ln.gt_line ? `<div style="font-size:0.76rem;margin-bottom:0.45rem;padding:0.3rem 0.5rem;background:#10291b;border:1px solid #3fb95055;border-radius:5px;color:#7ee787"><b>Human GT</b> <span class="muted">(align ${ln.gt_align_score}):</span> <span class="${dirCls}" style="color:#e6ffed;font-size:0.98rem">${esc(ln.gt_line)}</span></div>` : ""}

        <div style="display:grid;grid-template-columns:1fr;gap:0.28rem">
          ${resList.map(r => {
            const m = r.metrics || {};
            const isBest = r.slot === bestSlot && resList.length > 2;
            return `
              <div style="display:flex;justify-content:space-between;align-items:baseline;gap:0.6rem;padding:0.3rem 0.5rem;border-radius:5px;background:${isBest ? "#11281d" : "#111a2b"};border:1px solid ${isBest ? "#3fb95088" : "#1f2c42"}">
                <div style="min-width:195px;max-width:225px;font-size:0.74rem;color:#8b949e;flex-shrink:0">
                  <b style="color:${isBest ? "#7ee787" : "#c9d1d9"}">${isBest ? "🏆 " : ""}${esc(r.label || r.slot)}</b>
                </div>
                <div class="${dirCls}" style="flex:1;color:${r.error ? "#ff9492" : "#fff"};font-size:0.96rem;word-break:break-word">
                  ${r.error ? esc(r.error) : (esc(r.text) || '<span class="muted">(empty)</span>')}
                </div>
                <div style="flex-shrink:0;font-size:0.72rem;color:#8b949e;white-space:nowrap">
                  ${m.tri_f1 != null ? `f1=<b style="color:${m.tri_f1 >= 0.6 ? "#7ee787" : "#ffd866"}">${m.tri_f1.toFixed(2)}</b> · scer=${(m.skel_cer * 100).toFixed(0)}% · ` : ""}
                  lex3=<b>${m.lex3 || 0}</b> · ${Number(r.sec || 0).toFixed(1)}s
                </div>
              </div>
            `;
          }).join("")}
        </div>
      </div>
    `;
  }).join("");

  box.querySelectorAll(".arena-rm-line").forEach(btn => {
    btn.addEventListener("click", async () => {
      await apiJson("/api/studio/arena/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ line_ids: [btn.dataset.lid] }),
      });
      loadArenaQueue();
    });
  });
}

(function initArenaControls() {
  const sf = document.getElementById("arenaScriptFilter");
  if (sf) sf.addEventListener("change", loadArenaQueue);
  const ref = document.getElementById("arenaRefreshBtn");
  if (ref) ref.addEventListener("click", loadArenaDashboard);
  const clr = document.getElementById("arenaClearBtn");
  if (clr) {
    clr.addEventListener("click", async () => {
      if (!confirm("Clear all queued line crops from the Arena?")) return;
      await apiJson("/api/studio/arena/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      loadArenaQueue();
    });
  }
  const harv = document.getElementById("arenaHarvestPackBtn");
  if (harv) {
    harv.addEventListener("click", async () => {
      const packId = document.getElementById("arenaPackSel").value;
      if (!packId) return;
      const st = document.getElementById("arenaHarvestStatus");
      harv.disabled = true;
      st.textContent = `Harvesting low-confidence lines from ${packId} via warm Kraken CTC Beam...`;
      try {
        const res = await apiJson("/api/studio/arena/harvest/pack", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            pack_id: packId,
            max_folios: Number(document.getElementById("arenaMaxFolios").value || 5),
            max_lines_per_folio: Number(document.getElementById("arenaMaxLines").value || 3),
            max_conf: Number(document.getElementById("arenaMaxConf").value || 0.72),
          }),
        });
        st.textContent = `✅ Added ${res.added_count} hard lines from ${res.folios_processed} folios (queue total: ${res.queue_total}).`;
        await loadArenaQueue();
      } catch (e) {
        st.textContent = `Harvest error: ${e.message}`;
      } finally {
        harv.disabled = false;
      }
    });
  }
  const runBtn = document.getElementById("arenaRunBatchBtn");
  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      const specs = [];
      document.querySelectorAll(".arena-model-chk:checked").forEach(chk => {
        specs.push({
          slot: chk.dataset.slot,
          backend: chk.dataset.backend,
          model: chk.dataset.model || chk.dataset.preset,
          preset: chk.dataset.preset || "",
          mode: chk.dataset.mode,
          label: chk.dataset.label,
        });
      });
      if (!specs.length) {
        alert("Select at least one model checkbox in the Sequential Roster first.");
        return;
      }
      try {
        await apiJson("/api/studio/arena/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_specs: specs,
            script_filter: document.getElementById("arenaScriptFilter").value,
            force: document.getElementById("arenaForceRerun").checked,
            unload_between_models: true,
            keep_last_loaded: true,
            async_mode: true,
          }),
        });
        startArenaStatusPoll();
      } catch (e) {
        alert(`Could not start sequential batch: ${e.message}`);
      }
    });
  }
})();

// ============================================================================
// TAB 6: MEDIEVAL & EARLY MODERN EUROPEAN SCRIPT TAXONOMY & CLUSTERING ATLAS
// ============================================================================
let scriptAtlasData = null;

async function loadScriptAtlas() {
  try {
    const data = await apiJson("/api/studio/script-atlas");
    scriptAtlasData = data;
    renderScriptAtlas(data);
  } catch (e) {
    const sb = document.getElementById("atlasSummaryBar");
    if (sb) sb.textContent = `Could not load Script Atlas: ${e.message}`;
  }
}

function renderScriptAtlas(data) {
  const mss = data.manuscripts || [];
  const clusters = data.clusters || [];
  const tracks = data.research_tracks || [];
  const pca = data.pca || {};
  const sb = document.getElementById("atlasSummaryBar");
  if (!mss.length) {
    if (sb) sb.textContent = "Script Atlas is still building or empty — click Refresh in a moment.";
    return;
  }
  const kSl = document.getElementById("atlasKSlider");
  const kVal = document.getElementById("atlasKVal");
  if (kSl && pca.n_clusters) { kSl.value = pca.n_clusters; if (kVal) kVal.textContent = pca.n_clusters; }

  const centSet = [...new Set(mss.map(m => m.century))].sort((a, b) => a - b);
  const scSet = [...new Set(mss.map(m => m.script_class))];
  if (sb) {
    sb.innerHTML = `<b>${mss.length}</b> manuscripts across <b>${scSet.length}</b> script classes (${centSet[0]}th–${centSet[centSet.length - 1]}th c.) · <b>${clusters.length}</b> Ward clusters · Silhouette=<b>${pca.silhouette ?? "—"}</b> · Style Purity=<b>${pca.cluster_purity != null ? (pca.cluster_purity * 100).toFixed(0) + "%" : "—"}</b>`;
  }

  // Render Research Tracks
  const tBox = document.getElementById("atlasTracksBox");
  if (tBox) {
    const borders = { PRODUCTION_READY_CAMPAIGN: "#3fb95088", VLM_HYBRID_AND_MEDUSA_TRACK: "#e3b34188", SPECIALIST_MODEL_OR_ABBREV_TRACK: "#bc8cff88" };
    tBox.innerHTML = tracks.map(tr => `
      <div class="card" style="margin-bottom:0;border-color:${borders[tr.track_id] || "var(--border)"}">
        <div style="font-weight:800;font-size:0.88rem;color:#fff;margin-bottom:0.25rem">${esc(tr.title)}</div>
        <div class="muted" style="margin-bottom:0.4rem">${esc(tr.description)}</div>
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center">
          <span class="chip">${tr.manuscript_count} MSS</span>
          ${tr.mean_tri_f1 != null ? `<span class="badge-high">Mean tri_f1 ${tr.mean_tri_f1.toFixed(3)}</span>` : ""}
          ${(tr.script_classes || []).map(sc => `<span class="chip" style="border-color:${(data.script_colors || {})[sc] || "#58a6ff"}88">${esc(sc)}</span>`).join("")}
        </div>
      </div>
    `).join("");
  }

  // Render 2D SVG PCA Scatter Map
  const svgWrap = document.getElementById("atlasSvgWrap");
  const pcaBadge = document.getElementById("atlasPcaBadge");
  if (pcaBadge && pca.explained_variance) {
    const ev = pca.explained_variance;
    pcaBadge.textContent = `PC1 ${(ev[0] * 100).toFixed(1)}% · PC2 ${(ev[1] * 100).toFixed(1)}%`;
  }
  if (svgWrap) {
    const W = 580, H = 350, pad = 42;
    const toX = x => pad + ((x + 1.08) / 2.16) * (W - 2 * pad);
    const toY = y => H - pad - ((y + 1.08) / 2.16) * (H - 2 * pad);

    // Subtle cluster centroid halos
    const halos = clusters.map(cl => {
      const mems = mss.filter(m => m.cluster_id === cl.cluster_id);
      if (!mems.length) return "";
      const cx = mems.reduce((s, m) => s + toX(m.pca_x), 0) / mems.length;
      const cy = mems.reduce((s, m) => s + toY(m.pca_y), 0) / mems.length;
      const rad = Math.max(24, ...mems.map(m => Math.hypot(toX(m.pca_x) - cx, toY(m.pca_y) - cy) + 18));
      const col = (data.script_colors || {})[cl.dominant_script] || "#58a6ff";
      return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad.toFixed(1)}" fill="${col}" fill-opacity="0.08" stroke="${col}" stroke-opacity="0.35" stroke-dasharray="4 3" />
              <text x="${cx.toFixed(1)}" y="${(cy - rad + 12).toFixed(1)}" text-anchor="middle" fill="${col}" font-size="10" font-weight="700">C${cl.cluster_id + 1}</text>`;
    }).join("");

    const pts = mss.map(m => {
      const px = toX(m.pca_x), py = toY(m.pca_y);
      const col = m.color || "#58a6ff";
      const f1 = m.benchmark && m.benchmark.tri_f1 != null ? ` · f1=${m.benchmark.tri_f1.toFixed(2)}` : "";
      return `
        <g class="atlas-pt" data-msid="${esc(m.id)}" style="cursor:pointer">
          <title>${esc(m.shelfmark)} (${esc(m.script_name)}, ${m.century}th c., ${esc(m.language)}${f1})</title>
          <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="8" fill="${col}" fill-opacity="0.88" stroke="#fff" stroke-width="1.3" />
          <text x="${(px + 10).toFixed(1)}" y="${(py + 3.5).toFixed(1)}" fill="#e6edf3" font-size="10.5" font-weight="600">${esc(m.script_class)}·${m.century}c</text>
        </g>
      `;
    }).join("");

    svgWrap.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">
        <line x1="${pad}" y1="${H / 2}" x2="${W - pad}" y2="${H / 2}" stroke="#1f2c42" stroke-width="1" />
        <line x1="${W / 2}" y1="${pad}" x2="${W / 2}" y2="${H - pad}" stroke="#1f2c42" stroke-width="1" />
        <text x="${W - pad}" y="${H - 8}" text-anchor="end" fill="#8b949e" font-size="10">PC1 →</text>
        <text x="${pad}" y="18" fill="#8b949e" font-size="10">↑ PC2</text>
        ${halos}
        ${pts}
      </svg>
    `;
    svgWrap.querySelectorAll(".atlas-pt").forEach(g => {
      g.addEventListener("click", () => showAtlasMsDetail(g.dataset.msid));
    });
  }

  const lbox = document.getElementById("atlasLoadingsBox");
  if (lbox && pca.loadings) {
    lbox.innerHTML = pca.loadings.map(ld => {
      const tops = (ld.top_features || []).map(f => `${esc(f.label)} (${f.loading >= 0 ? "+" : ""}${f.loading})`).join(" · ");
      return `<div><b>${esc(ld.pc)} (${(ld.explained_var * 100).toFixed(1)}%):</b> ${tops}</div>`;
    }).join("");
  }

  // Render Cluster Cards with Specimen Strips
  const cBox = document.getElementById("atlasClustersBox");
  if (cBox) {
    const byId = Object.fromEntries(mss.map(m => [m.id, m]));
    cBox.innerHTML = clusters.map(cl => {
      const sigHtml = (cl.signature || []).slice(0, 3).map(s => `<span class="chip" style="border-color:${s.z_score >= 0 ? "#58a6ff66" : "#f0883e66"}">${esc(s.label)}: <b>${s.z_score >= 0 ? "+" : ""}${s.z_score}σ</b></span>`).join(" ");
      const mems = (cl.member_ids || []).map(id => byId[id]).filter(Boolean);
      return `
        <div style="background:#0c1320;border:1px solid var(--border);border-radius:8px;padding:0.7rem;margin-bottom:0.7rem">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.35rem">
            <b style="color:#fff;font-size:0.9rem">${esc(cl.name)}</b>
            <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center">
              ${cl.mean_tri_f1 != null ? `<span class="${cl.mean_tri_f1 >= 0.8 ? "badge-high" : "badge-med"}">HTR tri_f1 ${cl.mean_tri_f1.toFixed(3)} · CER ${(cl.mean_cer * 100).toFixed(1)}%</span>` : ""}
              <span class="chip">Abbrev ${(cl.mean_abbrev_density * 100).toFixed(1)}%</span>
              <span class="chip">${esc((cl.languages || []).join(", "))}</span>
            </div>
          </div>
          <div style="margin-bottom:0.4rem;display:flex;gap:0.35rem;flex-wrap:wrap">${sigHtml}</div>
          <div class="muted" style="margin-bottom:0.5rem"><b>Track Guidance:</b> ${esc(cl.recommended_action)}</div>
          <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:0.5rem">
            ${mems.map(m => `
              <div class="atlas-ms-card" data-msid="${esc(m.id)}" style="background:#111a2b;border:1px solid #223049;border-radius:6px;padding:0.5rem;cursor:pointer">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.3rem;margin-bottom:0.3rem">
                  <b style="color:${m.color || "#fff"};font-size:0.79rem">${esc(m.shelfmark)}</b>
                  <span class="chip">${esc(m.script_class)} · ${m.century}c · ${esc(m.language)}</span>
                </div>
                ${(m.sample_urls && m.sample_urls[0]) ? `<img src="${esc(m.sample_urls[0])}" class="zoomable" data-lb-title="${esc(m.shelfmark)} (${esc(m.script_name)})" style="width:100%;max-height:58px;object-fit:contain;background:#070b12;border-radius:4px;margin-bottom:0.25rem" />` : ""}
                <div style="font-size:0.72rem;color:#c9d1d9;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc((m.sample_texts && m.sample_texts[0]) || "")}</div>
                <div class="muted" style="font-size:0.7rem;margin-top:0.2rem">
                  ${m.benchmark && m.benchmark.tri_f1 != null ? `Kraken=<b>${m.benchmark.tri_f1.toFixed(2)}</b> ` : ""}
                  ${m.benchmark && m.benchmark.medusa_tri_f1 != null ? `· Medusa=<b>${m.benchmark.medusa_tri_f1.toFixed(2)}</b> ` : ""}
                  · Slant ${m.features.slant_deg}° · Vert ${(m.features.verticality_ratio * 100).toFixed(0)}% · Abbrev ${(m.features.abbrev_density * 100).toFixed(1)}%
                </div>
              </div>
            `).join("")}
          </div>
        </div>
      `;
    }).join("");
    cBox.querySelectorAll(".atlas-ms-card").forEach(card => {
      card.addEventListener("click", e => {
        if (e.target.closest("img.zoomable")) return;
        showAtlasMsDetail(card.dataset.msid);
      });
    });
  }

  // Auto-select first manuscript into dossier if empty
  if (mss.length) showAtlasMsDetail(mss[0].id);
}

function showAtlasMsDetail(msId) {
  if (!scriptAtlasData) return;
  const m = (scriptAtlasData.manuscripts || []).find(x => x.id === msId);
  const box = document.getElementById("atlasDetailBox");
  if (!m || !box) return;
  const labels = scriptAtlasData.feature_labels || {};
  const featRows = Object.entries(m.features || {}).map(([k, v]) => `
    <div style="display:flex;justify-content:space-between;font-size:0.74rem;padding:0.15rem 0;border-bottom:1px solid #182336">
      <span class="muted">${esc(labels[k] || k)}</span>
      <b style="color:#e6edf3">${v}</b>
    </div>
  `).join("");
  const nns = (m.neighbors || []).map(n => `<span class="chip">${esc(n.shelfmark)} (${esc(n.script_class)}·${n.century}c, cos=${n.similarity})</span>`).join(" ");
  box.innerHTML = `
    <div style="font-size:0.92rem;font-weight:800;color:${m.color || "#fff"}">${esc(m.shelfmark)}</div>
    <div class="muted" style="margin:0.15rem 0 0.45rem">${esc(m.script_name)} · ${m.century}th c. · ${esc(m.language)} · ${esc(m.region)} · Source: ${esc(m.source)}</div>
    ${m.benchmark && m.benchmark.tri_f1 != null ? `<div style="margin-bottom:0.45rem;display:flex;gap:0.35rem;flex-wrap:wrap"><span class="${m.benchmark.tri_f1 >= 0.8 ? "badge-high" : "badge-med"}">${esc(m.benchmark.model)}: tri_f1=${m.benchmark.tri_f1.toFixed(3)} · CER=${(m.benchmark.cer * 100).toFixed(1)}%</span>${m.benchmark.medusa_tri_f1 != null ? `<span class="${m.benchmark.medusa_tri_f1 >= 0.8 ? "badge-high" : "badge-med"}">Medusa0.1Line-9B: tri_f1=${m.benchmark.medusa_tri_f1.toFixed(3)} · CER=${(m.benchmark.medusa_cer * 100).toFixed(1)}%</span>` : ""}</div>` : ""}
    <div style="display:flex;flex-direction:column;gap:0.3rem;margin-bottom:0.5rem">
      ${(m.sample_urls || []).slice(0, 3).map((u, i) => `
        <div style="background:#070b12;border:1px solid #1f2c42;border-radius:5px;padding:0.28rem">
          <img src="${esc(u)}" class="zoomable" data-lb-title="${esc(m.shelfmark)} — Sample ${i + 1}" style="width:100%;max-height:52px;object-fit:contain;display:block" />
          <div style="font-size:0.73rem;color:#c9d1d9;margin-top:0.15rem">${esc((m.sample_texts || [])[i] || "")}</div>
        </div>
      `).join("")}
    </div>
    <div style="font-size:0.76rem;margin-bottom:0.45rem"><b>Nearest Paleographic Neighbors:</b><div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin-top:0.25rem">${nns}</div></div>
    <div style="max-height:195px;overflow:auto;padding-right:0.25rem">${featRows}</div>
  `;
}

(function initAtlasControls() {
  const sl = document.getElementById("atlasKSlider");
  const kv = document.getElementById("atlasKVal");
  if (sl && kv) sl.addEventListener("input", () => { kv.textContent = sl.value; });
  const ref = document.getElementById("atlasRefreshBtn");
  if (ref) ref.addEventListener("click", loadScriptAtlas);
  const rec = document.getElementById("atlasReclusterBtn");
  if (rec) {
    rec.addEventListener("click", async () => {
      const k = Number((document.getElementById("atlasKSlider") || {}).value || 6);
      rec.disabled = true;
      try {
        const data = await apiJson("/api/studio/script-atlas/recluster", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ n_clusters: k }),
        });
        scriptAtlasData = data;
        renderScriptAtlas(data);
      } catch (e) {
        alert(`Re-cluster failed: ${e.message}`);
      } finally {
        rec.disabled = false;
      }
    });
  }
  const engSel = document.getElementById("ocrEngineSel");
  if (engSel) {
    engSel.addEventListener("change", () => {
      if (activeScan) runStage0DamageProbe();
    });
  }
})();

// --- TAB 7: Experimental Layer 2 Post-OCR Review & Human Feedback Vault ---
let activePostCorrPilot = "";

async function loadPostCorrDashboard() {
  const sel = document.getElementById("pcPilotSel");
  const fileSel = document.getElementById("pcOcrFileSel");
  const badge = document.getElementById("pcHumanVaultBadge");
  if (!sel) return;
  try {
    const d = await apiJson("/api/studio/postcorr/pilots");
    if (badge) badge.textContent = `${d.human_review_count || 0} Human Verified`;
    const pilots = d.pilots || [];
    sel.innerHTML = pilots.length
      ? pilots.map(p => `<option value="${esc(p.pilot_id)}">${esc(p.pilot_id)} (${esc(p.profile)} · ${(p.stats && p.stats.total_tokens) || 0} tok)</option>`).join("")
      : `<option value="">(No Layer 2 pilots yet)</option>`;
    if (fileSel) {
      const files = d.available_ocr_files || [];
      fileSel.innerHTML = files.length
        ? files.map(f => `<option value="${esc(f)}">${esc(f)}</option>`).join("")
        : `<option value="">(No .ocr.json files)</option>`;
    }
    if (pilots.length) {
      const target = activePostCorrPilot && pilots.some(p => p.pilot_id === activePostCorrPilot)
        ? activePostCorrPilot
        : pilots[0].pilot_id;
      sel.value = target;
      await loadPostCorrPilotDetail(target);
    }
  } catch (e) {
    const gbox = document.getElementById("pcGroupsBox");
    if (gbox) gbox.innerHTML = `<span style="color:var(--red)">Could not load Post-OCR pilots: ${esc(e.message)}</span>`;
  }
}

async function loadPostCorrPilotDetail(pilotId) {
  if (!pilotId) return;
  activePostCorrPilot = pilotId;
  const statsBox = document.getElementById("pcStatsBox");
  const expBox = document.getElementById("pcExportsBox");
  const radarBox = document.getElementById("pcRadarBox");
  const hintsBox = document.getElementById("pcHintsBox");
  const gbox = document.getElementById("pcGroupsBox");
  const cntBadge = document.getElementById("pcGroupCountBadge");
  try {
    const d = await apiJson(`/api/studio/postcorr/pilot/${encodeURIComponent(pilotId)}`);
    const meta = d.meta || {};
    const st = meta.stats || {};
    if (statsBox) {
      statsBox.innerHTML = `Profile: <b>${esc(meta.profile || "")}</b> (${esc(meta.language || "")}) · Pages: <b>${st.pages_scanned || "—"}</b> · Tokens: <b>${(st.total_tokens || 0).toLocaleString()}</b> · Tier-A: <b style="color:#7ee787">${st.tier_auto_high || 0}</b> · AI-Verified: <b style="color:#bc8cff">${st.tier_auto_high_ai_verified || 0}</b> · Tier-B: <b style="color:#ffd866">${st.tier_proposed || 0}</b>`;
    }
    if (expBox) {
      expBox.innerHTML = ["jsonl", "tei", "reading", "hints", "aliases"].map(k =>
        `<a class="btn" style="font-size:0.72rem;padding:0.2rem 0.5rem" href="/api/studio/postcorr/export/${encodeURIComponent(pilotId)}/${k}" target="_blank">⬇ ${k.toUpperCase()}</a>`
      ).join("");
    }
    const radar = meta.confusion_radar || [];
    const maxC = radar.length ? Math.max(...radar.map(r => r.count || 1)) : 1;
    if (radarBox) {
      radarBox.innerHTML = radar.length
        ? radar.slice(0, 14).map(r => `
            <div style="display:flex;align-items:center;gap:0.45rem;margin:0.22rem 0;font-size:0.75rem">
              <code style="min-width:84px;color:#ffd866">${esc(r.op)}</code>
              <div style="flex:1;background:#090d14;border-radius:4px;height:10px;overflow:hidden">
                <div style="width:${Math.max(6, Math.round((r.count / maxC) * 100))}%;height:100%;background:#388bfd"></div>
              </div>
              <b style="min-width:26px;text-align:right">${r.count}</b>
            </div>`).join("")
        : `<span class="muted">No recurring edit ops recorded.</span>`;
    }
    if (hintsBox) hintsBox.textContent = d.translator_hints || "(No Tier-A / high-prob translator hints in this pilot)";
    const groups = d.groups || [];
    if (cntBadge) cntBadge.textContent = `${groups.length} groups`;
    if (gbox) {
      if (!groups.length) {
        gbox.innerHTML = `<span class="muted">No proposals surfaced in this pilot (strict abstention active).</span>`;
      } else {
        gbox.innerHTML = groups.map((g, idx) => {
          const isAuto = (g.tiers || []).some(t => t === "auto_high" || t === "auto_high_ai_verified");
          const badgeCls = isAuto ? "badge-high" : "badge-med";
          const samp = (g.samples || []).find(s => s.bbox && s.page_image_path) || (g.samples || [])[0] || {};
          const cropUrl = (samp.bbox && samp.page_image_path)
            ? `/api/studio/postcorr/crop?image_path=${encodeURIComponent(samp.page_image_path)}&x0=${samp.bbox[0]}&y0=${samp.bbox[1]}&x1=${samp.bbox[2]}&y1=${samp.bbox[3]}`
            : "";
          const rev = g.human_review;
          const revTag = rev
            ? `<span class="badge-high">✓ Human ${esc(rev.verdict)}: ${esc(rev.human_gt)}</span>`
            : `<button class="btn green pc-rev-btn" data-idx="${idx}" data-verdict="accept" style="font-size:0.72rem;padding:0.2rem 0.55rem">✓ Accept (${g.count}×)</button>
               <button class="btn pc-rev-btn" data-idx="${idx}" data-verdict="reject" style="font-size:0.72rem;padding:0.2rem 0.55rem;border-color:#f8514988;color:#ff9492">✗ Reject</button>`;
          return `
            <div style="background:#0d131d;border:1px solid var(--border);border-radius:7px;padding:0.55rem;margin-bottom:0.45rem">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;flex-wrap:wrap">
                <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
                  <span class="${badgeCls}">${esc((g.tiers || []).join("/"))}</span>
                  <span class="chip">${esc(g.action)}</span>
                  <code style="font-size:0.9rem;color:#ffa657">${esc(g.original)}</code>
                  <span class="muted">→</span>
                  <code style="font-size:0.92rem;color:#7ee787;font-weight:700">${esc(g.best_text)}</code>
                  <span class="chip">p=${Number(g.max_probability || 0).toFixed(2)} · ${g.count}×</span>
                  ${g.ops && g.ops.length ? `<span class="muted" style="font-size:0.72rem">ops: ${esc(g.ops.join(", "))}</span>` : ""}
                </div>
                <div style="display:flex;gap:0.35rem;align-items:center">${revTag}</div>
              </div>
              ${cropUrl ? `<div style="margin-top:0.35rem"><img src="${esc(cropUrl)}" class="zoomable" data-lb-title="p.${samp.page_num || "?"}: ${esc(g.original)} -> ${esc(g.best_text)}" style="max-height:54px;border-radius:4px;border:1px solid #243248;background:#05080d" /></div>` : ""}
            </div>`;
        }).join("");
        gbox.querySelectorAll(".pc-rev-btn").forEach(btn => {
          btn.addEventListener("click", async () => {
            const g = groups[Number(btn.dataset.idx)];
            const verdict = btn.dataset.verdict;
            btn.disabled = true;
            try {
              await apiJson("/api/studio/postcorr/review", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  pilot_id: pilotId,
                  original: g.original,
                  proposed: g.best_text,
                  verdict,
                  profile: g.profile || meta.profile || "european",
                  action: g.action || "sub",
                  count: g.count || 1,
                }),
              });
              await loadPostCorrDashboard();
            } catch (err) {
              alert(`Review failed: ${err.message}`);
              btn.disabled = false;
            }
          });
        });
      }
    }
  } catch (e) {
    if (gbox) gbox.innerHTML = `<span style="color:var(--red)">Failed to load pilot detail: ${esc(e.message)}</span>`;
  }
}

(function initPostCorrControls() {
  const sel = document.getElementById("pcPilotSel");
  if (sel) sel.addEventListener("change", () => loadPostCorrPilotDetail(sel.value));
  const ref = document.getElementById("pcRefreshBtn");
  if (ref) ref.addEventListener("click", loadPostCorrDashboard);
  const runBtn = document.getElementById("pcRunScanBtn");
  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      const f = (document.getElementById("pcOcrFileSel") || {}).value || "";
      const sc = (document.getElementById("pcScriptSel") || {}).value || "arabic";
      const autoRoute = Boolean((document.getElementById("pcAutoRouteChk") || {}).checked);
      const stEl = document.getElementById("pcScanStatus");
      if (!f) return;
      runBtn.disabled = true;
      if (stEl) stEl.textContent = "Scanning Layer 2...";
      try {
        const r = await apiJson("/api/studio/postcorr/scan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ input_path: f, script: sc, auto_route_multilingual: autoRoute }),
        });
        activePostCorrPilot = r.pilot_id;
        if (stEl) stEl.textContent = `Done (${r.summary.elapsed_sec}s)`;
        await loadPostCorrDashboard();
      } catch (e) {
        if (stEl) stEl.textContent = `Error: ${e.message}`;
      } finally {
        runBtn.disabled = false;
      }
    });
  }
})();
