// Scan Sifter — Visual Discovery & Classification Queue for Untranscribed Open IIIF Manuscript Scans

let sifterSubTab = "queue"; // queue | classified
let sifterDeck = "unclassified";
let sifterLang = "";
let sifterSearch = "";
let sifterOffset = 0;
let sifterItems = [];
let sifterIdx = 0;
let sifterCurrentFolios = [];
let sifterFolioIdx = 0;
let sifterCurrentAi = null;
let sifterClassFilter = "";

const SIFTER_VERDICT_LABELS = {
  medical_recipe: ["🧪 Medical / Recipe", "#3fb950"],
  cooking_food: ["🍲 Cooking / Food", "#f0883e"],
  alchemy_chemistry: ["⚗️ Alchemy / Chem", "#bc8cff"],
  craft_dye_metal: ["🎨 Craft / Dye / Metal", "#39c5cf"],
  drug_list: ["📜 Drug / Trade List", "#58a6ff"],
  interesting_mystery: ["⭐ Interesting Mystery", "#ffd866"],
  non_medical: ["⏭ Non-Technical", "#8b949e"],
  damaged_unreadable: ["💔 Too Damaged", "#f85149"],
};

function inferSifterKrakenPreset(item, aiRes = null) {
  const hint = `${(item && item.languages) || ""} ${(aiRes && aiRes.script) || ""} ${(item && item.title) || ""}`.toLowerCase();
  if ((hint.includes("sephardi") || hint.includes("maghrebi")) && (hint.includes("hebrew") || hint.includes("judaeo") || hint.includes("judeo"))) {
    return "hebrew_sephardi";
  }
  if (hint.includes("judaeo") || hint.includes("judeo") || hint.includes("hebrew") || hint.includes("aramaic")) {
    return "hebrew_biblia";
  }
  return "arabic_muharaf";
}

async function renderSifterView() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `<div class="empty-state">Loading untranscribed IIIF manuscript scan pool...</div>`;

  try {
    const qp = new URLSearchParams({
      deck: sifterDeck,
      language: sifterLang,
      unreviewed_only: "true",
      q: sifterSearch,
      limit: "25",
      offset: String(sifterOffset),
    });
    const data = await fetchJSON(`/api/sifter/deck?${qp}`);
    sifterItems = data.items || [];
    if (sifterIdx >= sifterItems.length) sifterIdx = 0;
    const pc = data.pool_counts || {};
    const cs = data.classified_stats || {};

    pane.innerHTML = `
      <div style="max-width:1120px;margin:0 auto">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.7rem">
          <div>
            <b style="font-size:1.06rem;color:#fff">🧭 Scan Sifter — Untranscribed &amp; Unclassified Manuscript Discovery</b>
            <div style="font-size:0.78rem;color:var(--muted);margin-top:0.15rem">
              Sift through <b>${Number(pc.total_untranscribed_iiif || 0).toLocaleString()}</b> untranscribed open IIIF fragments (<b>${Number(pc.unclassified || 0).toLocaleString()}</b> unclassified, <b>${Number(pc.arabic_script || 0).toLocaleString()}</b> Arabic-script, <b>${Number(pc.medical_untrans || 0).toLocaleString()}</b> medical/recipe leads). Classify with keys <b>1–5</b> / <b>S</b> or let Lemonade Vision pre-tag!
            </div>
          </div>
          <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
            <span class="chip" style="border-color:#3fb95066">🧪 Med: <b>${cs.medical_recipe || 0}</b></span>
            <span class="chip" style="border-color:#f0883e66">🍲 Cook: <b>${cs.cooking_food || 0}</b></span>
            <span class="chip" style="border-color:#bc8cff66">⚗️ Chem: <b>${cs.alchemy_chemistry || 0}</b></span>
            <span class="chip" style="border-color:#39c5cf66">🎨 Craft: <b>${cs.craft_dye_metal || 0}</b></span>
            <span class="chip" style="border-color:#ffd86666">⭐ Myst: <b>${cs.interesting_mystery || 0}</b></span>
            <span class="chip">Total: <b>${cs.total || 0}</b></span>
          </div>
        </div>

        <div class="subtab-bar">
          <button class="subtab ${sifterSubTab === "queue" ? "active" : ""}" data-sifter-tab="queue">🃏 Sift Queue <span class="count-pill">${Number(data.deck_total || 0).toLocaleString()}</span></button>
          <button class="subtab ${sifterSubTab === "classified" ? "active" : ""}" data-sifter-tab="classified">⭐ My Classified Scans <span class="count-pill">${cs.total || 0}</span></button>
        </div>

        <div id="sifterBody"></div>
      </div>
    `;

    pane.querySelectorAll("[data-sifter-tab]").forEach(btn => {
      btn.addEventListener("click", () => {
        sifterSubTab = btn.dataset.sifterTab;
        renderSifterView();
      });
    });

    if (sifterSubTab === "classified") {
      await renderSifterClassifiedList();
    } else {
      await renderSifterQueue(data);
    }
  } catch (err) {
    pane.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load Scan Sifter: ${escapeHtml(err.message)}</div>`;
  }
}

async function renderSifterQueue(deckData) {
  const body = document.getElementById("sifterBody");
  if (!body) return;
  const pc = deckData.pool_counts || {};
  const toolbarHtml = `
    <div style="display:flex;gap:0.45rem;flex-wrap:wrap;margin-bottom:0.75rem;align-items:center">
      <select id="sifterDeckSel" style="width:auto">
        <option value="unclassified" ${sifterDeck === "unclassified" ? "selected" : ""}>🔍 Unclassified / Blank Catalog (${Number(pc.unclassified || 0).toLocaleString()})</option>
        <option value="arabic_script" ${sifterDeck === "arabic_script" ? "selected" : ""}>✒️ Untranscribed Arabic-Script (${Number(pc.arabic_script || 0).toLocaleString()})</option>
        <option value="medical_untrans" ${sifterDeck === "medical_untrans" ? "selected" : ""}>🧪 Medicine &amp; Remedies (${Number(pc.medical_untrans || 0).toLocaleString()})</option>
        <option value="alchemy_chemistry" ${sifterDeck === "alchemy_chemistry" ? "selected" : ""}>⚗️ Alchemy, Pigments, Vitriol &amp; Glass (${Number(pc.alchemy_chemistry || 0).toLocaleString()})</option>
        <option value="cooking_food" ${sifterDeck === "cooking_food" ? "selected" : ""}>🍲 Cooking, Sugar, Wine &amp; Spices (${Number(pc.cooking_food || 0).toLocaleString()})</option>
        <option value="textiles_dyes" ${sifterDeck === "textiles_dyes" ? "selected" : ""}>🧵 Textiles, Silk, Flax &amp; Dyes (${Number(pc.textiles_dyes || 0).toLocaleString()})</option>
        <option value="metals_crafts" ${sifterDeck === "metals_crafts" ? "selected" : ""}>🔨 Metals, Paper, Perfume &amp; Crafts (${Number(pc.metals_crafts || 0).toLocaleString()})</option>
        <option value="paraliterary_lists" ${sifterDeck === "paraliterary_lists" ? "selected" : ""}>📜 Paraliterary &amp; Drug/Trade Lists (${Number(pc.paraliterary_lists || 0).toLocaleString()})</option>
        <option value="wellcome_miscellany" ${sifterDeck === "wellcome_miscellany" ? "selected" : ""}>🏛️ Wellcome Medical Miscellanies (Live IIIF)</option>
      </select>
      <select id="sifterLangSel" style="width:auto">
        <option value="" ${sifterLang === "" ? "selected" : ""}>All Languages</option>
        <option value="Arabic" ${sifterLang === "Arabic" ? "selected" : ""}>Arabic Script</option>
        <option value="Judaeo-Arabic" ${sifterLang === "Judaeo-Arabic" ? "selected" : ""}>Judaeo-Arabic</option>
        <option value="Hebrew" ${sifterLang === "Hebrew" ? "selected" : ""}>Hebrew</option>
        <option value="Persian" ${sifterLang === "Persian" ? "selected" : ""}>Persian (Wellcome)</option>
        <option value="Latin" ${sifterLang === "Latin" ? "selected" : ""}>Latin (Wellcome)</option>
      </select>
      <input id="sifterSearchIn" placeholder="Filter shelfmark, region, keyword (Enter)..." value="${escapeHtml(sifterSearch)}" style="flex:1;min-width:190px" />
      <button class="btn" id="sifterNextBatchBtn" style="font-size:0.74rem" title="Jump to next random/later slice of this deck">🎲 Next Batch</button>
    </div>
    <div id="sifterCardSlot"></div>
  `;
  body.innerHTML = toolbarHtml;

  document.getElementById("sifterDeckSel").addEventListener("change", (e) => {
    sifterDeck = e.target.value; sifterOffset = 0; sifterIdx = 0; renderSifterView();
  });
  document.getElementById("sifterLangSel").addEventListener("change", (e) => {
    sifterLang = e.target.value; sifterOffset = 0; sifterIdx = 0; renderSifterView();
  });
  document.getElementById("sifterSearchIn").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { sifterSearch = e.target.value.trim(); sifterOffset = 0; sifterIdx = 0; renderSifterView(); }
  });
  document.getElementById("sifterNextBatchBtn").addEventListener("click", () => {
    sifterOffset += 25; sifterIdx = 0; renderSifterView();
  });

  await drawActiveSifterCard();
}

async function drawActiveSifterCard() {
  const slot = document.getElementById("sifterCardSlot");
  if (!slot) return;
  sifterCurrentAi = null;
  sifterCurrentFolios = [];
  sifterFolioIdx = 0;

  if (!sifterItems.length || sifterIdx >= sifterItems.length) {
    slot.innerHTML = `<div class="empty-state">End of this batch! Click <b>🎲 Next Batch</b> or pick another deck above.</div>`;
    return;
  }
  const item = sifterItems[sifterIdx];
  slot.innerHTML = `
    <div style="display:grid;grid-template-columns:1.25fr 1fr;gap:0.85rem;align-items:start">
      <div class="occ-card" style="margin:0;padding:0.65rem">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;margin-bottom:0.45rem;flex-wrap:wrap">
          <span style="font-size:0.75rem;color:var(--muted)">Card <b>${sifterIdx + 1}</b> / ${sifterItems.length} · <b style="color:#fff">${escapeHtml(item.shelfmark)}</b></span>
          <div style="display:flex;gap:0.3rem;align-items:center">
            <button class="btn" id="sfPrevPageBtn" style="padding:0.12rem 0.45rem;font-size:0.7rem" disabled>← Prev</button>
            <span id="sfPageLbl" style="font-size:0.71rem;color:var(--muted)">Loading IIIF...</span>
            <button class="btn" id="sfNextPageBtn" style="padding:0.12rem 0.45rem;font-size:0.7rem" disabled>Next →</button>
            <button class="btn" id="sfZoomBtn" style="padding:0.12rem 0.45rem;font-size:0.7rem" disabled>🔍 Zoom</button>
          </div>
        </div>
        <div id="sfImgWrap" style="min-height:420px;max-height:66vh;background:#070b12;border:1px solid var(--border);border-radius:8px;display:flex;align-items:center;justify-content:center;overflow:hidden;position:relative">
          <span style="color:var(--muted);font-size:0.8rem">Fetching live IIIF scan from ${escapeHtml(item.source === "wellcome" ? "Wellcome Collection" : "Cambridge CUDL / Bodleian")}...</span>
        </div>
      </div>

      <div class="occ-card" style="margin:0;padding:0.75rem">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem;margin-bottom:0.35rem">
          <b style="font-size:0.96rem;color:#fff">${escapeHtml(item.title)}</b>
          ${item.external_url ? `<a class="btn" href="${escapeHtml(item.external_url)}" target="_blank" rel="noopener" style="padding:0.12rem 0.45rem;font-size:0.7rem;text-decoration:none;flex-shrink:0">Source ↗</a>` : ""}
        </div>
        <div class="meta-line" style="margin:0 0 0.5rem">
          <span class="badge mystery">${escapeHtml(item.orig_type)}</span>
          ${item.languages ? `<span class="badge independent">${escapeHtml(item.languages)}</span>` : ""}
          ${item.region ? `<span class="badge independent">${escapeHtml(item.region)}</span>` : ""}
        </div>
        ${item.description ? `<div style="font-size:0.78rem;color:#c9d6e8;margin-bottom:0.5rem;line-height:1.45">${escapeHtml(item.description)}</div>` : `<div style="font-size:0.76rem;color:#ffd866;margin-bottom:0.5rem">★ No catalog description yet — pure unclassified fragment!</div>`}
        ${item.tags ? `<div style="font-size:0.71rem;color:var(--muted);margin-bottom:0.55rem"><b>Tags:</b> ${escapeHtml(item.tags.slice(0, 180))}</div>` : ""}

        <div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.45rem">
          <button class="btn primary" id="sfAiTagBtn" style="font-size:0.74rem" disabled>👁 Auto-Classify w/ Lemonade Vision</button>
          <button class="btn" id="sfVisionOcrBtn" style="font-size:0.74rem;border-color:#bc8cff88;color:#e0c8ff" disabled>🎲 Hail Mary OCR</button>
        </div>
        <div style="background:#0d131d;border:1px solid #f0883e44;border-radius:7px;padding:0.48rem 0.58rem;margin-bottom:0.55rem">
          <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;margin-bottom:0.35rem">
            <span style="font-size:0.71rem;color:var(--muted)">Kraken HTR:</span>
            <select id="sfKrakenModelSel" style="flex:1;min-width:170px;font-size:0.73rem;padding:0.2rem 0.4rem">
              <option value="arabic_muharaf">Arabic Naskh (Muharaf HTR)</option>
              <option value="hebrew_biblia">Medieval Hebrew / Judaeo-Arabic (BiblIA)</option>
              <option value="hebrew_sephardi">Medieval Hebrew / Genizah (Sephardi)</option>
              <option value="arabic_tarima">Arabic Classical (TariMa HTR)</option>
              <option value="auto">Auto-detect from metadata</option>
            </select>
          </div>
          <div style="display:flex;gap:0.5rem;flex-wrap:wrap;align-items:center">
            <button class="btn" id="sfQueueOcrBtn" style="font-size:0.74rem;border-color:#f0883e88;color:#ffa657;font-weight:700">⚡ Kraken OCR → Ingest → Translate</button>
            <label style="font-size:0.72rem;color:var(--muted);display:flex;align-items:center;gap:0.25rem;cursor:pointer">
              <input type="checkbox" id="sfAutoTranslateCb" style="width:auto" checked /> Auto-translate w/ Lemonade
            </label>
          </div>
        </div>
        <div id="sfAiResultSlot" style="margin-bottom:0.6rem"></div>

        <input id="sfNoteIn" placeholder="Optional note (e.g. '2-column drug list, clear Naskh, mentions camphor')..." style="margin-bottom:0.6rem;font-size:0.78rem" />

        <div style="font-size:0.71rem;font-weight:700;color:var(--muted);text-transform:uppercase;margin-bottom:0.35rem">Classify &amp; Advance (Hotkeys 1–8, S to Skip)</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.35rem">
          <button class="btn" data-sf-verdict="medical_recipe" style="border-color:#3fb95088;color:#7ee787;text-align:left"><b>1</b> · 🧪 Medical / Recipe</button>
          <button class="btn" data-sf-verdict="cooking_food" style="border-color:#f0883e88;color:#ffa657;text-align:left"><b>2</b> · 🍲 Cooking / Food</button>
          <button class="btn" data-sf-verdict="alchemy_chemistry" style="border-color:#bc8cff88;color:#e0c8ff;text-align:left"><b>3</b> · ⚗️ Alchemy / Chem</button>
          <button class="btn" data-sf-verdict="craft_dye_metal" style="border-color:#39c5cf88;color:#76e4f7;text-align:left"><b>4</b> · 🎨 Craft / Dye / Metal</button>
          <button class="btn" data-sf-verdict="drug_list" style="border-color:#58a6ff88;color:#79c0ff;text-align:left"><b>5</b> · 📜 Drug / Trade List</button>
          <button class="btn" data-sf-verdict="interesting_mystery" style="border-color:#d2992288;color:#ffd866;text-align:left"><b>6</b> · ⭐ Mystery Lead</button>
          <button class="btn" data-sf-verdict="non_medical" style="text-align:left"><b>7</b> · ⏭ Non-Technical</button>
          <button class="btn" data-sf-verdict="damaged_unreadable" style="border-color:#f8514988;color:#ff8b85;text-align:left"><b>8</b> · 💔 Too Damaged</button>
        </div>
        <button class="btn" id="sfSkipBtn" style="width:100%;margin-top:0.35rem;color:var(--muted);font-size:0.74rem"><b>S</b> · Skip for Now →</button>
      </div>
    </div>
  `;

  const sfKrakenSel = document.getElementById("sfKrakenModelSel");
  if (sfKrakenSel) sfKrakenSel.value = inferSifterKrakenPreset(item, null);

  slot.querySelectorAll("[data-sf-verdict]").forEach(btn => {
    btn.addEventListener("click", () => submitSifterVerdict(btn.dataset.sfVerdict));
  });
  document.getElementById("sfSkipBtn").addEventListener("click", () => { sifterIdx++; drawActiveSifterCard(); });
  document.getElementById("sfQueueOcrBtn").addEventListener("click", async () => {
    const b = document.getElementById("sfQueueOcrBtn");
    const preset = (document.getElementById("sfKrakenModelSel") && document.getElementById("sfKrakenModelSel").value) || "auto";
    const autoTr = document.getElementById("sfAutoTranslateCb") ? document.getElementById("sfAutoTranslateCb").checked : true;
    const trModel = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || null;
    const totalPages = sifterCurrentFolios.length || 2;
    const grabWholeFragment = totalPages <= 6;
    const startPage = grabWholeFragment ? 1 : (sifterFolioIdx + 1);
    const maxPages = grabWholeFragment ? totalPages : 3;
    b.disabled = true;
    b.textContent = `Queued (${maxPages} ${maxPages === 1 ? "side" : "sides"}) in Mission Control ✓`;
    const safeId = item.scan_id.replace(/[^A-Za-z0-9_.-]+/g, "_");
    await fetchJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: activeDomain,
        job_type: "iiif_ocr_ingest",
        title: `Sifter OCR${autoTr ? " + Translate" : ""} [${preset}]: ${item.shelfmark} (${maxPages}p)`,
        payload: {
          domain: activeDomain,
          manifest_url: item.manifest_url,
          doc_id: safeId,
          title: item.title,
          languages: item.languages || "",
          script_guess: (sifterCurrentAi && sifterCurrentAi.script) || "",
          kraken_preset: preset,
          start_page: startPage,
          max_pages: maxPages,
          auto_ingest: true,
          auto_translate: autoTr,
          translate_model: trModel,
        },
      }),
    });
  });

  // Resolve IIIF manifest live for this card
  try {
    const mf = await fetchJSON(`/api/iiif/folios?url=${encodeURIComponent(item.manifest_url)}&width=1200`);
    sifterCurrentFolios = mf.folios || [];
    sifterFolioIdx = 0;
    const renderImg = () => {
      const wrap = document.getElementById("sfImgWrap");
      const lbl = document.getElementById("sfPageLbl");
      const pBtn = document.getElementById("sfPrevPageBtn");
      const nBtn = document.getElementById("sfNextPageBtn");
      const zBtn = document.getElementById("sfZoomBtn");
      const aiBtn = document.getElementById("sfAiTagBtn");
      const vBtn = document.getElementById("sfVisionOcrBtn");
      if (!sifterCurrentFolios.length) {
        if (wrap) wrap.innerHTML = `<span style="color:var(--muted);font-size:0.8rem">No image canvas found in IIIF manifest. Press S to skip.</span>`;
        if (lbl) lbl.textContent = "0 pages";
        return;
      }
      const cur = sifterCurrentFolios[sifterFolioIdx];
      if (wrap) wrap.innerHTML = `<img src="${escapeHtml(cur.image_url)}" alt="${escapeHtml(item.shelfmark)}" style="max-width:100%;max-height:65vh;object-fit:contain;cursor:zoom-in" id="sfMainImg" />`;
      if (lbl) lbl.textContent = `Page ${sifterFolioIdx + 1}/${sifterCurrentFolios.length}`;
      if (pBtn) pBtn.disabled = sifterFolioIdx <= 0;
      if (nBtn) nBtn.disabled = sifterFolioIdx >= sifterCurrentFolios.length - 1;
      if (zBtn) zBtn.disabled = false;
      if (aiBtn) aiBtn.disabled = false;
      if (vBtn) vBtn.disabled = false;
      const qBtn = document.getElementById("sfQueueOcrBtn");
      if (qBtn && !qBtn.disabled) {
        const n = sifterCurrentFolios.length;
        qBtn.textContent = n <= 6
          ? `⚡ Kraken OCR → Ingest → Translate (all ${n} ${n === 1 ? "side" : "sides"})`
          : `⚡ Kraken OCR → Ingest → Translate (3 folios from p.${sifterFolioIdx + 1})`;
      }
      const im = document.getElementById("sfMainImg");
      if (im) im.addEventListener("click", () => openLocalFolioLightbox(item.title, sifterCurrentFolios, sifterFolioIdx));
    };
    renderImg();
    document.getElementById("sfPrevPageBtn").addEventListener("click", () => { if (sifterFolioIdx > 0) { sifterFolioIdx--; renderImg(); } });
    document.getElementById("sfNextPageBtn").addEventListener("click", () => { if (sifterFolioIdx < sifterCurrentFolios.length - 1) { sifterFolioIdx++; renderImg(); } });
    document.getElementById("sfZoomBtn").addEventListener("click", () => openLocalFolioLightbox(item.title, sifterCurrentFolios, sifterFolioIdx));
    document.getElementById("sfAiTagBtn").addEventListener("click", runSifterAiTag);
    document.getElementById("sfVisionOcrBtn").addEventListener("click", () => {
      openLocalFolioLightbox(item.title, sifterCurrentFolios, sifterFolioIdx);
      setTimeout(() => { const vb = document.getElementById("folioVisionBtn"); if (vb && !vb.disabled) vb.click(); }, 180);
    });
  } catch (err) {
    const wrap = document.getElementById("sfImgWrap");
    if (wrap) wrap.innerHTML = `<span style="color:var(--red);font-size:0.78rem;padding:1rem;text-align:center">Could not fetch IIIF scan (${escapeHtml(err.message)}). Press <b>S</b> to skip!</span>`;
  }
}

async function runSifterAiTag() {
  const cur = sifterCurrentFolios[sifterFolioIdx];
  const btn = document.getElementById("sfAiTagBtn");
  const slot = document.getElementById("sfAiResultSlot");
  if (!cur || !cur.image_url) return;
  const selModel = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || "";
  const chosenVision = selectedModelSupportsVision() ? selModel : defaultVisionModel;
  if (!chosenVision) { alert("No vision-capable Lemonade model available."); return; }
  btn.disabled = true;
  btn.textContent = "👁 Inspecting scan...";
  slot.innerHTML = `<div style="font-size:0.75rem;color:var(--muted)">Running Lemonade Vision (${escapeHtml(chosenVision)}) on this fragment...</div>`;
  try {
    const res = await fetchJSON("/api/sifter/ai-tag", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_url: cur.image_url, model: chosenVision }),
    });
    sifterCurrentAi = res;
    const kSel = document.getElementById("sfKrakenModelSel");
    if (kSel && sifterItems[sifterIdx]) {
      kSel.value = inferSifterKrakenPreset(sifterItems[sifterIdx], res);
    }
    const swHtml = (res.sample_words || []).map(w => {
      if (typeof w === "string") return `<span class="chip">${escapeHtml(w)}</span>`;
      const orig = w.text ? `<b class="ar" style="font-size:0.9rem;color:#fff">${escapeHtml(w.text)}</b>` : "";
      const tr = w.transliteration ? `<span style="color:var(--muted)">(${escapeHtml(w.transliteration)})</span>` : "";
      const eng = w.translation ? `<span style="color:#7ee787">→ ${escapeHtml(w.translation)}</span>` : "";
      return `<span class="chip" style="gap:0.25rem">${orig} ${tr} ${eng}</span>`;
    }).join("");
    slot.innerHTML = `
      <div style="background:#171c2b;border:1px solid #bc8cff66;border-radius:7px;padding:0.5rem 0.65rem;font-size:0.76rem">
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center;margin-bottom:0.25rem">
          <b style="color:#e0c8ff">👁 Vision Tag:</b>
          <span class="badge category">${escapeHtml(res.category)}</span>
          <span class="badge independent">${escapeHtml(res.script)}</span>
          <span class="badge independent">legibility: ${escapeHtml(res.legibility)}</span>
          ${res.contains_medical_or_botanical ? `<span class="badge independent" style="background:#153621;color:#7ee787">🧪 Medical/Botanical</span>` : ""}
        </div>
        <div style="color:#d0dcef;line-height:1.45">${escapeHtml(res.summary)}</div>
        ${swHtml ? `<div style="margin-top:0.35rem"><div style="font-size:0.7rem;color:#ffd866;font-weight:700;margin-bottom:0.2rem">Legible cues &amp; translations:</div><div class="chips">${swHtml}</div></div>` : ""}
        ${res.partial_translation ? `<div style="margin-top:0.35rem;padding:0.35rem 0.5rem;background:#0e1726;border-left:2px solid #3fb950;border-radius:4px;color:#d6f5dc;line-height:1.45"><b style="color:#7ee787;font-size:0.71rem">🇬🇧 Partial Translation:</b> ${escapeHtml(res.partial_translation)}</div>` : ""}
        <div style="font-size:0.68rem;color:var(--muted);margin-top:0.25rem">Model: ${escapeHtml(res.model_used)}</div>
      </div>
    `;
  } catch (err) {
    slot.innerHTML = `<div style="color:var(--red);font-size:0.75rem">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "👁 Re-Classify w/ Vision";
  }
}

async function submitSifterVerdict(verdict) {
  if (!sifterItems.length || sifterIdx >= sifterItems.length) return;
  const item = sifterItems[sifterIdx];
  const note = (document.getElementById("sfNoteIn") && document.getElementById("sfNoteIn").value.trim()) || "";
  await fetchJSON("/api/sifter/classify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      scan_id: item.scan_id,
      verdict,
      source: item.source,
      title: item.title,
      shelfmark: item.shelfmark,
      manifest_url: item.manifest_url,
      languages: item.languages || "",
      orig_type: item.orig_type || "",
      script_guess: (sifterCurrentAi && sifterCurrentAi.script) || "",
      ai_category: (sifterCurrentAi && sifterCurrentAi.category) || "",
      ai_summary: (sifterCurrentAi && sifterCurrentAi.summary) || "",
      ai_model: (sifterCurrentAi && sifterCurrentAi.model_used) || "",
      note,
    }),
  });
  sifterIdx++;
  drawActiveSifterCard();
}

async function renderSifterClassifiedList() {
  const body = document.getElementById("sifterBody");
  if (!body) return;
  const qp = sifterClassFilter ? `?verdict=${encodeURIComponent(sifterClassFilter)}` : "";
  const data = await fetchJSON(`/api/sifter/classified${qp}`);
  const items = data.items || [];
  const pills = [["", "All"], ...Object.entries(SIFTER_VERDICT_LABELS).map(([k, v]) => [k, v[0]])];
  body.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;flex-wrap:wrap;margin-bottom:0.7rem">
      <div style="display:flex;gap:0.3rem;flex-wrap:wrap">
        ${pills.map(([k, lbl]) => `<button class="preset-pill ${sifterClassFilter === k ? "active-pill" : ""}" data-sf-cf="${k}">${lbl}</button>`).join("")}
      </div>
      <button class="btn" id="sfExportJsonBtn" style="font-size:0.72rem">Export Classified JSON</button>
    </div>
    <div style="display:flex;flex-direction:column;gap:0.45rem">
      ${items.length ? items.map((it, i) => {
        const [vLbl, vCol] = SIFTER_VERDICT_LABELS[it.verdict] || [it.verdict, "#8b949e"];
        return `
          <div class="occ-card" style="margin:0;border-left:3px solid ${vCol}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
              <div>
                <b style="color:#fff">${escapeHtml(it.title || it.shelfmark)}</b>
                <span class="badge independent" style="background:${vCol}22;color:${vCol};margin-left:0.35rem">${vLbl}</span>
                ${it.script_guess ? `<span class="badge independent">${escapeHtml(it.script_guess)}</span>` : ""}
              </div>
              <div style="display:flex;gap:0.35rem;align-items:center">
                <button class="btn" data-sfc-view="${i}" style="padding:0.14rem 0.45rem;font-size:0.71rem">🖼️ View Scan</button>
                <button class="btn primary" data-sfc-ocr="${i}" style="padding:0.14rem 0.45rem;font-size:0.71rem">⚡ OCR + Translate</button>
              </div>
            </div>
            ${it.ai_summary ? `<div style="font-size:0.76rem;color:#c9d6e8;margin-top:0.25rem">👁 ${escapeHtml(it.ai_summary)}</div>` : ""}
            ${it.note ? `<div style="font-size:0.76rem;color:#ffd866;margin-top:0.2rem">📝 ${escapeHtml(it.note)}</div>` : ""}
          </div>
        `;
      }).join("") : `<div class="empty-state">No scans classified yet — flip through the <b>🃏 Sift Queue</b> to start discovering hidden recipes &amp; drug lists!</div>`}
    </div>
  `;
  body.querySelectorAll("[data-sf-cf]").forEach(btn => {
    btn.addEventListener("click", () => { sifterClassFilter = btn.dataset.sfCf; renderSifterClassifiedList(); });
  });
  body.querySelectorAll("[data-sfc-view]").forEach(btn => {
    btn.addEventListener("click", () => {
      const it = items[Number(btn.dataset.sfcView)];
      openIiifFragmentLightbox({ docId: it.shelfmark, url: it.manifest_url, title: it.title });
    });
  });
  body.querySelectorAll("[data-sfc-ocr]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const it = items[Number(btn.dataset.sfcOcr)];
      btn.disabled = true; btn.textContent = "Queued ✓";
      const safeId = it.scan_id.replace(/[^A-Za-z0-9_.-]+/g, "_");
      const preset = inferSifterKrakenPreset(it, { script: it.script_guess || "" });
      const trModel = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || null;
      await fetchJSON("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          domain: activeDomain,
          job_type: "iiif_ocr_ingest",
          title: `Sifter OCR + Translate [${preset}]: ${it.shelfmark}`,
          payload: {
            domain: activeDomain,
            manifest_url: it.manifest_url,
            doc_id: safeId,
            title: it.title,
            languages: it.languages || "",
            script_guess: it.script_guess || "",
            kraken_preset: preset,
            start_page: 1,
            max_pages: 2,
            auto_ingest: true,
            auto_translate: true,
            translate_model: trModel,
          },
        }),
      });
    });
  });
  const expBtn = document.getElementById("sfExportJsonBtn");
  if (expBtn) expBtn.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(items, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "rediscover_classified_scans.json";
    a.click();
  });
}
