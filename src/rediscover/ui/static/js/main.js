document.getElementById("toggleDrawerBtn").addEventListener("click", () => {
  const m = document.querySelector("main");
  const collapsed = m.classList.toggle("drawer-collapsed");
  document.getElementById("toggleDrawerBtn").textContent = collapsed ? "⇐ Show Pane" : "⇔ Pane";
  if (cy) setTimeout(() => cy.resize(), 80);
});

document.getElementById("closeFolioModal").addEventListener("click", () => {
  document.getElementById("folioModal").style.display = "none";
});
document.getElementById("folioModal").addEventListener("click", (e) => {
  if (e.target.id === "folioModal") e.target.style.display = "none";
});
document.getElementById("folioPrevBtn").addEventListener("click", () => {
  if (folioViewerState.idx > 0) { folioViewerState.idx--; _syncFolioModalView(); }
});
document.getElementById("folioNextBtn").addEventListener("click", () => {
  if (folioViewerState.idx < folioViewerState.folios.length - 1) { folioViewerState.idx++; _syncFolioModalView(); }
});
document.getElementById("folioVisionBtn").addEventListener("click", async () => {
  const btn = document.getElementById("folioVisionBtn");
  const out = document.getElementById("folioOcrResult");
  const cur = folioViewerState.folios[folioViewerState.idx];
  if (!cur || !cur.image_url) return;
  const selModel = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || "";
  const chosenVision = selectedModelSupportsVision() ? selModel : defaultVisionModel;
  if (!chosenVision) {
    alert("No vision-capable Lemonade model found. Download or select a model labeled 'vision'.");
    return;
  }
  const switchedNote = (!selectedModelSupportsVision() && selModel)
    ? `<div style="font-size:0.71rem;color:#ffd866;margin-bottom:0.4rem">ℹ Selected <code>${escapeHtml(selModel)}</code> is text-only — auto-routed to vision model <code>${escapeHtml(chosenVision)}</code>.</div>`
    : "";
  btn.disabled = true;
  btn.textContent = "🎲 Reading folio...";
  out.style.display = "block";
  out.innerHTML = `${switchedNote}<div style="font-size:0.78rem;color:var(--muted)">Running diplomatic multimodal OCR on <b>${escapeHtml(chosenVision)}</b>... (may take 15–45s on large vision models)</div>`;
  try {
    const langHint = activeDomain === "greek_ancient"
      ? "Ancient or Byzantine Greek manuscript"
      : (activeDomain === "latin_medieval" ? "medieval Latin manuscript" : "premodern Arabic or Judaeo-Arabic manuscript");
    const res = await fetchJSON("/api/ocr/vision-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_url: cur.image_url,
        model: chosenVision,
        language_hint: langHint,
      }),
    });
    const isRtl = activeDomain === "arabic_premodern";
    const confPct = Math.round((res.confidence || 0) * 100);
    out.innerHTML = `
      ${switchedNote}
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;margin-bottom:0.4rem;flex-wrap:wrap">
        <b style="color:#e0c8ff;font-size:0.82rem">🎲 Lemonade Vision OCR</b>
        <button class="btn" id="copyVisionOcrBtn" style="padding:0.12rem 0.45rem;font-size:0.7rem">📋 Copy</button>
      </div>
      <div style="font-size:0.71rem;color:var(--muted);margin-bottom:0.45rem">
        Model: <code>${escapeHtml(res.model_used)}</code> · Confidence: <b>${confPct}%</b>${res.damaged ? " · <span style='color:#f0883e'>⚠ damaged</span>" : ""}
        ${res.damage_notes && res.damage_notes !== "none" ? `<div style="margin-top:0.15rem">Notes: ${escapeHtml(res.damage_notes)}</div>` : ""}
      </div>
      <div class="${isRtl ? "ar" : ""}" style="font-size:${isRtl ? "1.05rem" : "0.84rem"};line-height:1.75;color:#fff;white-space:pre-wrap;background:#0d131d;padding:0.6rem;border-radius:6px;border:1px solid var(--border)">${escapeHtml(res.full_text || "(no text returned)")}</div>
      ${res.translation ? `<div style="margin-top:0.45rem;padding:0.5rem 0.65rem;background:#0e1726;border:1px solid #3fb95055;border-radius:6px;font-size:0.79rem;line-height:1.5;color:#d6f5dc;white-space:pre-wrap"><div style="font-size:0.7rem;font-weight:700;color:#7ee787;margin-bottom:0.2rem">🇬🇧 Best-Effort Translation</div>${escapeHtml(res.translation)}</div>` : ""}
      <div style="font-size:0.69rem;color:var(--muted);margin-top:0.4rem">⚠ Experimental VLM hypothesis — verify against the scan on the left (VLMs can hallucinate or over-use [?] on medieval cursive; try <b>⚡ Kraken OCR + Translate</b> for dedicated HTR).</div>
    `;
    const cp = document.getElementById("copyVisionOcrBtn");
    if (cp) cp.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(res.full_text || ""); cp.textContent = "📋 Copied ✓"; } catch {}
    });
  } catch (err) {
    out.innerHTML = `${switchedNote}<div style="color:var(--red);font-size:0.78rem">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "🎲 Hail Mary Vision OCR";
  }
});
document.getElementById("folioReocrBtn").addEventListener("click", async () => {
  const btn = document.getElementById("folioReocrBtn");
  const st = folioViewerState;
  if (!st.manifestUrl) return;
  btn.disabled = true;
  btn.textContent = "Queued in Mission Control ✓";
  const trModel = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || null;
  const grabWhole = st.folios.length > 0 && st.folios.length <= 6;
  const startP = grabWhole ? 1 : (st.idx + 1);
  const maxP = grabWhole ? st.folios.length : Math.min(3, Math.max(1, st.folios.length - st.idx));
  await fetchJSON("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      domain: activeDomain,
      job_type: "iiif_ocr_ingest",
      title: `Kraken OCR + Ingest + Translate: ${st.docId || st.title} (${maxP}p)`,
      payload: {
        domain: activeDomain,
        manifest_url: st.manifestUrl,
        doc_id: st.docId || st.title.slice(0, 40),
        title: st.title,
        kraken_preset: "auto",
        start_page: startP,
        max_pages: maxP,
        auto_ingest: true,
        auto_translate: true,
        translate_model: trModel,
      },
    }),
  });
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") document.getElementById("folioModal").style.display = "none";
  const inInput = document.activeElement && (document.activeElement.tagName === "INPUT" || document.activeElement.tagName === "TEXTAREA" || document.activeElement.tagName === "SELECT");
  if (!inInput && e.key === "/") {
    e.preventDefault();
    const inp = document.getElementById("clusterSearch");
    if (inp) { inp.focus(); inp.select(); }
    return;
  }
  if (!inInput && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
    const items = Array.from(document.querySelectorAll("#clusterList .cluster-item"));
    if (items.length) {
      e.preventDefault();
      let idx = items.findIndex(el => Number(el.dataset.cid) === selectedClusterId);
      idx = e.key === "ArrowDown" ? Math.min(items.length - 1, idx + 1) : Math.max(0, idx <= 0 ? 0 : idx - 1);
      const target = items[idx];
      if (target) {
        target.scrollIntoView({ block: "nearest" });
        selectCluster(Number(target.dataset.cid));
      }
    }
    return;
  }
  if (currentView === "triage" && !inInput) {
    if (e.key === "1") submitTriageVerdict("real_discovery");
    else if (e.key === "2") submitTriageVerdict("known_term");
    else if (e.key === "3") submitTriageVerdict("ocr_noise");
    else if (e.key === "4") submitTriageVerdict("homograph");
    else if (e.key.toLowerCase() === "s") { triageState.idx++; drawTriageCard(); }
  }
  if (currentView === "sifter" && sifterSubTab === "queue" && !inInput) {
    if (e.key === "1") submitSifterVerdict("medical_recipe");
    else if (e.key === "2") submitSifterVerdict("cooking_food");
    else if (e.key === "3") submitSifterVerdict("alchemy_chemistry");
    else if (e.key === "4") submitSifterVerdict("craft_dye_metal");
    else if (e.key === "5") submitSifterVerdict("drug_list");
    else if (e.key === "6") submitSifterVerdict("interesting_mystery");
    else if (e.key === "7") submitSifterVerdict("non_medical");
    else if (e.key === "8") submitSifterVerdict("damaged_unreadable");
    else if (e.key.toLowerCase() === "s") { sifterIdx++; drawActiveSifterCard(); }
  }
});

function updateFilterBadge() {
  const parts = [];
  const dr = document.getElementById("docRange").value;
  const mv = document.getElementById("minVariants").value;
  const kf = document.getElementById("kindFilter").value;
  const cf = document.getElementById("categoryFilter").value;
  const ds = document.getElementById("datasetFilter").value;
  const disc = (document.getElementById("disciplineFilter") && document.getElementById("disciplineFilter").value) || "";
  const df = document.getElementById("dictFilter").value;
  const mo = document.getElementById("mysteriesOnly").checked;
  const ho = document.getElementById("homographsOnly").checked;
  const ao = document.getElementById("analyzedOnly").checked;
  const hs = document.getElementById("hideSeen") && document.getElementById("hideSeen").checked;
  const so = document.getElementById("staleOnly") && document.getElementById("staleOnly").checked;
  if (dr !== "2-999") parts.push(`${dr}d`);
  if (Number(mv) > 1) parts.push(`≥${mv}v`);
  if (kf) parts.push(kf);
  if (cf) parts.push(cf);
  if (disc) parts.push(disc === "cross_discipline" ? "cross-cat" : ((DISCIPLINE_META[disc] && DISCIPLINE_META[disc].short) || disc));
  if (ds) parts.push(ds);
  if (df) parts.push(df);
  if (mo) parts.push("mysteries");
  if (ho) parts.push("homographs");
  if (ao) parts.push("translated");
  if (hs) parts.push("unseen");
  if (so) parts.push("stale");
  const badge = document.getElementById("activeFilterBadge");
  const resetBtn = document.getElementById("resetFiltersBtn");
  if (badge) badge.textContent = parts.length ? `(${parts.slice(0, 3).join(" · ")}${parts.length > 3 ? "…" : ""})` : "";
  if (resetBtn) resetBtn.style.display = parts.length ? "inline-block" : "none";
}

function resetSidebarFilters() {
  document.getElementById("clusterSearch").value = "";
  document.getElementById("docRange").value = activeDomain === "arabic_premodern" ? "2-4" : "2-999";
  document.getElementById("minVariants").value = activeDomain === "arabic_premodern" ? "2" : "1";
  document.getElementById("kindFilter").value = "";
  document.getElementById("categoryFilter").value = "";
  if (document.getElementById("disciplineFilter")) document.getElementById("disciplineFilter").value = "";
  document.getElementById("datasetFilter").value = "";
  document.getElementById("dictFilter").value = "";
  document.getElementById("mysteriesOnly").checked = false;
  document.getElementById("homographsOnly").checked = false;
  document.getElementById("analyzedOnly").checked = false;
  if (document.getElementById("hideSeen")) document.getElementById("hideSeen").checked = false;
  if (document.getElementById("staleOnly")) document.getElementById("staleOnly").checked = false;
  updateFilterBadge();
}

document.getElementById("toggleFiltersBtn").addEventListener("click", () => {
  const body = document.getElementById("sidebarFiltersBody");
  const caret = document.getElementById("filtersCaret");
  const open = body.style.display === "none";
  body.style.display = open ? "block" : "none";
  caret.textContent = open ? "▾" : "▸";
});
document.getElementById("resetFiltersBtn").addEventListener("click", () => {
  resetSidebarFilters();
  loadClusters();
  if (currentView === "guilds") renderGuildNetwork();
});

document.querySelectorAll("[data-preset]").forEach(btn => {
  btn.addEventListener("click", () => {
    const p = btn.dataset.preset;
    if (p === "collections") { openCollectionsDrawer(); return; }
    // Reset sidebar filters cleanly then apply preset
    document.getElementById("clusterSearch").value = "";
    document.getElementById("docRange").value = "2-999";
    document.getElementById("minVariants").value = "1";
    document.getElementById("kindFilter").value = "";
    document.getElementById("categoryFilter").value = "";
    document.getElementById("datasetFilter").value = "";
    document.getElementById("dictFilter").value = "";
    document.getElementById("mysteriesOnly").checked = false;
    document.getElementById("homographsOnly").checked = false;
    document.getElementById("analyzedOnly").checked = false;
    if (p === "unattested") {
      document.getElementById("dictFilter").value = "unattested";
      if (activeDomain === "arabic_premodern") {
        document.getElementById("datasetFilter").value = "openiti";
        document.getElementById("minVariants").value = "2";
      }
    } else if (p === "mysteries") {
      document.getElementById("mysteriesOnly").checked = true;
    } else if (p === "cookbooks") {
      document.getElementById("datasetFilter").value = "cookbook_dietetics";
    } else if (p === "genizah") {
      document.getElementById("datasetFilter").value = "genizah_pgp";
    } else if (p === "ocr") {
      document.getElementById("datasetFilter").value = "ocr";
    }
    updateFilterBadge();
    loadClusters();
  });
});

document.querySelectorAll(".tab").forEach(t => {
  t.addEventListener("click", () => switchView(t.dataset.view));
});
document.getElementById("graphMode").addEventListener("change", () => {
  syncTextToolbarMode();
  if (currentView === "texts") renderTextNetwork();
});
const graphDiscEl = document.getElementById("graphDisciplineSel");
if (graphDiscEl) {
  graphDiscEl.addEventListener("change", () => {
    if (currentView === "texts") renderTextNetwork();
  });
}
document.getElementById("hideIsolated").addEventListener("change", () => {
  if (currentView === "texts") renderTextNetwork();
});
document.getElementById("genizahBridgesOnly").addEventListener("change", () => {
  if (currentView === "texts") renderTextNetwork();
});
document.querySelectorAll(".graph-ds").forEach(cb => {
  cb.addEventListener("change", () => {
    if (currentView === "texts") renderTextNetwork();
  });
});
document.getElementById("graphStatusPill").addEventListener("click", showHiddenManuscripts);

document.getElementById("edgeThreshold").addEventListener("input", (e) => {
  const suffix = (currentView === "texts" && document.getElementById("graphMode").value === "containment") ? "%" : "";
  document.getElementById("thresholdVal").textContent = e.target.value + suffix;
});
document.getElementById("edgeThreshold").addEventListener("change", () => {
  if (currentView === "texts") renderTextNetwork();
  else if (currentView === "guilds") renderGuildNetwork();
});
document.getElementById("fitBtn").addEventListener("click", () => cy && cy.fit(undefined, 30));
document.getElementById("relayoutBtn").addEventListener("click", () => {
  if (currentView === "texts") renderTextNetwork();
  else if (currentView === "guilds") renderGuildNetwork();
});
const springCb = document.getElementById("springPhysicsCb");
if (springCb) {
  springCb.addEventListener("change", () => {
    if (!springCb.checked) stopSpringSimulation();
    if (currentView === "texts") renderTextNetwork();
    else if (currentView === "guilds") renderGuildNetwork();
  });
}
["docRange", "minVariants", "kindFilter", "categoryFilter", "disciplineFilter", "datasetFilter", "dictFilter", "mysteriesOnly", "homographsOnly", "analyzedOnly", "hideSeen", "staleOnly"].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", () => {
    updateFilterBadge();
    loadClusters();
    if (currentView === "guilds") renderGuildNetwork();
  });
});
document.getElementById("clusterSearch").addEventListener("input", () => loadClusters());

document.getElementById("domainSelect").addEventListener("change", (e) => {
  activeDomain = e.target.value;
  selectedClusterId = null;
  if (typeof procActiveFamilyId !== "undefined") procActiveFamilyId = null;
  if (typeof procSiftPage !== "undefined") procSiftPage = 1;
  syncDomainChrome();
  resetSidebarFilters();
  syncTextToolbarMode();
  syncUrlHash();
  loadStats();
  loadClusters();
  if (currentView === "texts") renderTextNetwork();
  else if (currentView === "guilds") renderGuildNetwork();
  else if (currentView === "search") renderSearchView();
  else if (currentView === "timeline") renderTimelineView();
  else if (currentView === "manuscripts") { activeManuscriptId = null; renderManuscriptsView(); }
});

loadDomains().then(async () => {
  if (typeof renderPinnedTray === "function") renderPinnedTray();
  const saved = readSavedState();
  const sel = document.getElementById("domainSelect");
  if (saved.domain && Array.from(sel.options).some(o => o.value === saved.domain)) {
    activeDomain = saved.domain;
    sel.value = saved.domain;
  }
  syncDomainChrome();
  resetSidebarFilters();
  loadModels();
  await loadStats();
  await loadClusters();
  const initialView = saved.view || "texts";
  if (initialView && initialView !== "texts") {
    switchView(initialView);
  } else {
    syncTextToolbarMode();
    renderTextNetwork();
  }
  if (saved.cluster) {
    try { await selectCluster(Number(saved.cluster), false); } catch {}
  }
});
