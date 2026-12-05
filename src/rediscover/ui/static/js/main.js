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
async function runFolioVisionOcr(forceRotationDeg = null) {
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
  btn.textContent = forceRotationDeg != null ? `🔄 Reading (${forceRotationDeg}°)...` : "🛟 Running Rescue OCR...";
  out.style.display = "block";
  const hasMeta = Boolean(folioViewerState.metadataHint && Object.values(folioViewerState.metadataHint).some(Boolean));
  out.innerHTML = `${switchedNote}<div style="font-size:0.78rem;color:var(--muted)">Running multi-stage <b>Hail Mary Rescue OCR</b> on <b>${escapeHtml(chosenVision)}</b> (orientation probe + crop/deskew + dual-view stain removal${hasMeta ? " + archival metadata hint" : ""} + auto strip-tiling if faded)...</div>`;
  try {
    const langHint = (folioViewerState.metadataHint && folioViewerState.metadataHint.languages)
      ? `${folioViewerState.metadataHint.languages} historical manuscript`
      : (activeDomain === "greek_ancient"
          ? "Ancient or Byzantine Greek manuscript"
          : (activeDomain === "latin_medieval" ? "medieval Latin manuscript" : "premodern Arabic or Judaeo-Arabic manuscript"));
    const res = await fetchJSON("/api/ocr/vision-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_url: cur.image_url,
        model: chosenVision,
        language_hint: langHint,
        auto_rotate: forceRotationDeg == null,
        force_rotation_deg: forceRotationDeg,
        dual_view: true,
        hail_mary: true,
        metadata_hint: folioViewerState.metadataHint || {},
      }),
    });
    const rm = res.rescue_meta || {};
    folioViewerState.lastRotationDeg = Number(rm.rotation_deg || 0);
    const nextRot = (folioViewerState.lastRotationDeg + 90) % 360;
    const isRtl = activeDomain === "arabic_premodern" || /arabic|hebrew|judaeo|judeo|syriac/i.test(String(rm.script_detected || langHint));
    const confPct = Math.round((res.confidence || 0) * 100);
    const badges = [];
    if (rm.rotation_deg) badges.push(`<span class="badge independent" style="background:#2d2208;color:#ffd866">🔄 Rotated ${rm.rotation_deg}°</span>`);
    if (rm.dual_view) badges.push(`<span class="badge independent" style="background:#142840;color:#79c0ff">🎨 Dual-View (${escapeHtml(rm.recipe || "red_clahe")})</span>`);
    if (rm.tiled_strips && rm.tiled_strips >= 2) badges.push(`<span class="badge independent" style="background:#153621;color:#7ee787">🔍 ${rm.tiled_strips}x Strip Zoom</span>`);
    if (rm.used_metadata_hint) badges.push(`<span class="badge independent" style="background:#2a1b3d;color:#d2a8ff">📋 Metadata Hint</span>`);
    if (rm.has_rotated_marginalia) badges.push(`<span class="badge independent" style="background:#382112;color:#ffa657" title="${escapeHtml(rm.marginalia_note || "")}">📝 Rotated Marginalia</span>`);
    out.innerHTML = `
      ${switchedNote}
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;margin-bottom:0.35rem;flex-wrap:wrap">
        <b style="color:#e0c8ff;font-size:0.82rem">🛟 Hail Mary Rescue OCR</b>
        <div style="display:flex;gap:0.3rem;flex-wrap:wrap">
          <button class="btn" id="restoreLacunaOcrBtn" style="padding:0.12rem 0.45rem;font-size:0.7rem;border-color:#58a6ff88;color:#79c0ff" title="Predict missing letters at [?] torn edges strictly from human-transcribed manuscripts">🧩 Restore Torn Edges</button>
          <button class="btn" id="retryRotateOcrBtn" style="padding:0.12rem 0.45rem;font-size:0.7rem;border-color:#e3b34188;color:#ffd866" title="Retry OCR rotated +90° clockwise">↻ Try ${nextRot}°</button>
          <button class="btn" id="copyVisionOcrBtn" style="padding:0.12rem 0.45rem;font-size:0.7rem">📋 Copy</button>
        </div>
      </div>
      ${badges.length ? `<div class="chips" style="margin-bottom:0.35rem">${badges.join("")}</div>` : ""}
      <div style="font-size:0.71rem;color:var(--muted);margin-bottom:0.45rem">
        Model: <code>${escapeHtml(res.model_used)}</code> · Stage: <code>${escapeHtml(rm.selected_stage || "single")}</code> · Confidence: <b>${confPct}%</b>${res.damaged ? " · <span style='color:#f0883e'>⚠ damaged</span>" : ""}
        ${res.damage_notes && res.damage_notes !== "none" ? `<div style="margin-top:0.15rem">Notes: ${escapeHtml(res.damage_notes)}</div>` : ""}
      </div>
      <div class="${isRtl ? "ar" : ""}" style="font-size:${isRtl ? "1.05rem" : "0.84rem"};line-height:1.75;color:#fff;white-space:pre-wrap;background:#0d131d;padding:0.6rem;border-radius:6px;border:1px solid var(--border)">${escapeHtml(res.full_text || "(no text returned)")}</div>
      <div id="folioLacunaResult" style="display:none;margin-top:0.45rem;padding:0.55rem 0.65rem;background:#0c1624;border:1px solid #58a6ff55;border-radius:6px;font-size:0.77rem"></div>
      ${res.translation ? `<div style="margin-top:0.45rem;padding:0.5rem 0.65rem;background:#0e1726;border:1px solid #3fb95055;border-radius:6px;font-size:0.79rem;line-height:1.5;color:#d6f5dc;white-space:pre-wrap"><div style="font-size:0.7rem;font-weight:700;color:#7ee787;margin-bottom:0.2rem">🇬🇧 Best-Effort Translation</div>${escapeHtml(res.translation)}</div>` : ""}
      <div style="font-size:0.69rem;color:var(--muted);margin-top:0.4rem">⚠ Experimental VLM hypothesis — verify against the scan on the left (uncertain letters marked <code>[?word]</code>; try <b>↻ Try ${nextRot}°</b> if rotated or <b>⚡ Kraken OCR + Translate</b> for dedicated HTR).</div>
    `;
    const cp = document.getElementById("copyVisionOcrBtn");
    if (cp) cp.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(res.full_text || ""); cp.textContent = "📋 Copied ✓"; } catch {}
    });
    const rtBtn = document.getElementById("retryRotateOcrBtn");
    if (rtBtn) rtBtn.addEventListener("click", () => runFolioVisionOcr(nextRot));
    const lacBtn = document.getElementById("restoreLacunaOcrBtn");
    if (lacBtn) lacBtn.addEventListener("click", async () => {
      const box = document.getElementById("folioLacunaResult");
      if (!box) return;
      lacBtn.disabled = true;
      lacBtn.textContent = "🧩 Searching human transcriptions...";
      box.style.display = "block";
      box.innerHTML = `<div style="color:var(--muted)">Querying strictly human-transcribed Genizah & classical primary manuscripts (no OCR feedback loop)...</div>`;
      try {
        const mh = folioViewerState.metadataHint || {};
        const lac = await fetchJSON("/api/ocr/restore-lacuna", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: res.full_text || "",
            region: mh.region || "",
            genre: mh.orig_type || "",
            top_k: 4,
          }),
        });
        const items = lac.items || [];
        if (!items.length) {
          box.innerHTML = `<div style="color:var(--muted)">No <code>[?]</code> torn-edge lacuna markers with readable neighboring context found in this transcription.</div>`;
        } else {
          const rows = items.map(it => {
            const cands = it.candidates || [];
            if (!cands.length) {
              return `<div style="padding:0.35rem 0;border-bottom:1px solid #1f2b3d;color:var(--muted)"><code>${escapeHtml(it.left_context)} <b>${escapeHtml(it.original_token)}</b> ${escapeHtml(it.right_context)}</code> → <i>Unconstrained (abstained — no safe ground-truth attestation)</i></div>`;
            }
            const top = cands[0];
            const tierBadge = top.tier === "high"
              ? `<span class="badge independent" style="background:#153621;color:#7ee787">HIGH ${Math.round(top.confidence * 100)}%</span>`
              : `<span class="badge" style="background:#2d2208;color:#ffd866">MED ${Math.round(top.confidence * 100)}%</span>`;
            const alts = cands.slice(1, 3).map(c => `<span style="color:var(--muted)">${escapeHtml(c.completed_word)} (${Math.round(c.confidence * 100)}%)</span>`).join(", ");
            const cite = (top.citations && top.citations[0])
              ? `<div style="font-size:0.69rem;color:var(--muted);margin-top:0.15rem">📜 Attested in <b>${escapeHtml(top.citations[0].title)}</b>${top.citations[0].region ? ` (${escapeHtml(top.citations[0].region)}${top.citations[0].date_ce ? `, ${top.citations[0].date_ce} CE` : ""})` : ""}: <code>${escapeHtml(top.citations[0].snippet)}</code></div>`
              : "";
            return `<div style="padding:0.4rem 0;border-bottom:1px solid #1f2b3d">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
                <span class="${isRtl ? "ar" : ""}" style="font-size:${isRtl ? "0.95rem" : "0.8rem"}">${escapeHtml(it.left_context)} <b style="color:#ffd866">${escapeHtml(it.original_token)}</b> → <b style="color:#7ee787">${escapeHtml(top.completed_word)}</b> ${escapeHtml(it.right_context)}</span>
                ${tierBadge}
              </div>
              ${alts ? `<div style="font-size:0.7rem;margin-top:0.12rem">Other attested: ${alts}</div>` : ""}
              ${cite}
            </div>`;
          }).join("");
          box.innerHTML = `<div style="font-weight:700;color:#79c0ff;margin-bottom:0.35rem">🧩 Constrained Torn-Edge Restorations (${lac.high_confidence_count || 0} high-conf · ${lac.lacunae_restored || 0}/${lac.lacunae_found || 0} attested · ${lac.ground_truth_docs_indexed || 0} human-transcribed docs)</div>${rows}`;
        }
      } catch (err) {
        box.innerHTML = `<div style="color:var(--red)">Lacuna restoration failed: ${escapeHtml(err.message)}</div>`;
      } finally {
        lacBtn.disabled = false;
        lacBtn.textContent = "🧩 Restore Torn Edges";
      }
    });
  } catch (err) {
    out.innerHTML = `${switchedNote}<div style="color:var(--red);font-size:0.78rem">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "🎲 Hail Mary Vision OCR";
  }
}
document.getElementById("folioVisionBtn").addEventListener("click", () => runFolioVisionOcr(null));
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

const presetBarEl = document.getElementById("discoveryPresets");
if (presetBarEl) {
  presetBarEl.addEventListener("click", (evt) => {
    const btn = evt.target.closest("[data-preset]");
    if (!btn) return;
    const p = btn.dataset.preset;
    if (p === "collections") { openCollectionsDrawer(); return; }
    // Reset sidebar filters cleanly then apply preset
    document.getElementById("clusterSearch").value = "";
    document.getElementById("docRange").value = "2-999";
    document.getElementById("minVariants").value = "1";
    document.getElementById("kindFilter").value = "";
    document.getElementById("categoryFilter").value = "";
    if (document.getElementById("disciplineFilter")) document.getElementById("disciplineFilter").value = "";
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
    } else if (p === "papyri") {
      document.getElementById("datasetFilter").value = "papyrus_dclp";
    } else if (p === "ocr") {
      document.getElementById("datasetFilter").value = "ocr";
    } else if (p && p.startsWith("disc:")) {
      const df = document.getElementById("disciplineFilter");
      if (df) df.value = p.slice(5);
    }
    updateFilterBadge();
    loadClusters();
  });
}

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

document.getElementById("domainSelect").addEventListener("change", async (e) => {
  activeDomain = e.target.value;
  selectedClusterId = null;
  if (typeof procActiveFamilyId !== "undefined") procActiveFamilyId = null;
  if (typeof procSiftPage !== "undefined") procSiftPage = 1;
  if (currentView === "manuscripts") activeManuscriptId = null;
  syncDomainChrome();
  await loadExplorerSchema();
  resetSidebarFilters();
  syncTextToolbarMode();
  syncUrlHash();
  loadStats();
  loadClusters();
  switchView(currentView);
});

const lensSelEl = document.getElementById("lensSelect");
if (lensSelEl) {
  lensSelEl.addEventListener("change", async (e) => {
    activeLens = e.target.value || "general_research";
    try { localStorage.setItem("rediscover_active_lens", activeLens); } catch {}
    await loadExplorerSchema();
    if (currentView === "pharma" || currentView === "mission") {
      switchView(currentView);
    }
  });
}

loadDomains().then(async () => {
  if (typeof renderPinnedTray === "function") renderPinnedTray();
  const saved = readSavedState();
  try {
    const savedLens = localStorage.getItem("rediscover_active_lens");
    if (savedLens) activeLens = savedLens;
  } catch {}
  const sel = document.getElementById("domainSelect");
  if (saved.domain && Array.from(sel.options).some(o => o.value === saved.domain)) {
    activeDomain = saved.domain;
    sel.value = saved.domain;
  }
  syncDomainChrome();
  await loadExplorerSchema();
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
