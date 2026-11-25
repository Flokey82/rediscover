// Per-Manuscript "Solve & Complete" Workbench + Mystery Hotspot Passages + Cross-Linked Witnesses

let msScope = "not_in_dicts";
let msSort = "closest";
let msDiscipline = "";
let msSearch = "";
let activeManuscriptId = null;
let msDetailTab = "open";
let msReaderPage = 1;
let msReaderOnlyUntrans = false;
let msReaderCancelBatch = false;

function openManuscriptWorkbench(docId, startTab = "open") {
  activeManuscriptId = docId;
  msDetailTab = startTab;
  msReaderPage = 1;
  switchView("manuscripts");
}

function renderProgressBar(p) {
  const total = Math.max(1, Number(p.total_terms || 0));
  const vPct = (100 * Number(p.verified_terms || 0)) / total;
  const aPct = (100 * Number(p.analyzed_terms || 0)) / total;
  return `
    <div class="prog-bar" title="Verified: ${p.verified_terms} · AI Analyzed: ${p.analyzed_terms} · Open: ${p.open_terms}">
      <div class="prog-ver" style="width:${vPct.toFixed(1)}%"></div>
      <div class="prog-ai" style="width:${aPct.toFixed(1)}%"></div>
    </div>`;
}

function highlightHotspotPassage(rawText, terms) {
  if (!rawText) return "";
  const sorted = [...(terms || [])].filter(t => t.surface_form).sort((a, b) => b.surface_form.length - a.surface_form.length);
  let work = rawText;
  const markers = [];
  sorted.forEach((t, i) => {
    const marker = `\uE100${i}\uE101`;
    if (work.includes(t.surface_form)) {
      work = work.split(t.surface_form).join(marker);
      markers.push({ marker, t });
    }
  });
  let out = escapeHtml(work);
  for (const { marker, t } of markers) {
    const cls = t.is_open ? "hs-term-open" : "hs-term-solved";
    const tip = `${t.romanized}${t.english_gloss ? " — " + t.english_gloss : " (open / unsolved)"}`;
    const span = `<span class="${cls}" data-hs-cid="${t.cluster_id}" title="${escapeHtml(tip)}">${escapeHtml(t.surface_form)}</span>`;
    out = out.split(marker).join(span);
  }
  return out;
}

async function renderManuscriptsView() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";

  if (activeManuscriptId) {
    await renderSingleManuscript(pane, activeManuscriptId);
    return;
  }

  pane.innerHTML = `<div class="empty-state">Loading manuscripts &amp; completion progress for ${escapeHtml(activeDomain)}...</div>`;
  try {
    const params = new URLSearchParams({
      domain: activeDomain,
      scope: msScope,
      sort: msSort,
      limit: "90",
    });
    if (msSearch.trim()) params.set("q", msSearch.trim());
    if (msDiscipline) params.set("discipline", msDiscipline);
    const data = await fetchJSON(`/api/manuscripts?${params}`);
    const items = data.items || [];

    pane.innerHTML = `
      <div style="max-width:1040px;margin:0 auto">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.75rem">
          <div>
            <b style="font-size:1.06rem;color:#fff">📜 Manuscripts — Solve &amp; Complete Workbench (${escapeHtml(activeDomain)})</b>
            <div style="font-size:0.78rem;color:var(--muted);margin-top:0.15rem">
              Pick a manuscript to track its unsolved unknown words, inspect dense mystery passages where unknowns sit close together, and follow cross-links to sister manuscripts.
            </div>
          </div>
          <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap">
            <span class="chip"><b>${data.total_manuscripts}</b> manuscripts</span>
            <span class="chip" style="border-color:#3fb95066"><b>${data.completed_manuscripts}</b> 100% solved</span>
            <button class="btn primary" id="openHotspotPlanBtn" style="font-size:0.74rem">🔥 Draft Co-Occurring Hotspot Plan</button>
          </div>
        </div>

        <div style="display:flex;gap:0.45rem;flex-wrap:wrap;margin-bottom:0.85rem;align-items:center">
          <select id="msScopeSel" style="width:auto">
            <option value="not_in_dicts" ${msScope === "not_in_dicts" ? "selected" : ""}>★ Missing from Official Dicts</option>
            <option value="all_rare" ${msScope === "all_rare" ? "selected" : ""}>All Clean Rare Terms</option>
          </select>
          <select id="msDiscSel" style="width:auto">
            <option value="" ${!msDiscipline ? "selected" : ""}>All Sub-Categories</option>
            ${Object.entries(DISCIPLINE_META).map(([k, m]) => `<option value="${k}" ${msDiscipline === k ? "selected" : ""}>${m.icon} ${escapeHtml(m.short)}</option>`).join("")}
          </select>
          <select id="msSortSel" style="width:auto">
            <option value="closest" ${msSort === "closest" ? "selected" : ""}>Closest to 100% Complete</option>
            <option value="most_open" ${msSort === "most_open" ? "selected" : ""}>Most Unsolved Words</option>
            <option value="hotspots" ${msSort === "hotspots" ? "selected" : ""}>🔥 Most Mystery Hotspot Passages</option>
            <option value="completed" ${msSort === "completed" ? "selected" : ""}>Completed First</option>
            <option value="chronological" ${msSort === "chronological" ? "selected" : ""}>Chronological</option>
          </select>
          <input id="msSearchIn" placeholder="Filter manuscript title, author, ID, or region..." value="${escapeHtml(msSearch)}" style="flex:1;min-width:200px" />
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fill, minmax(300px, 1fr));gap:0.65rem">
          ${items.length ? items.map(m => `
            <div class="occ-card ms-card" data-open-ms="${escapeHtml(m.doc_id)}" style="margin:0;cursor:pointer">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem">
                <div style="min-width:0">
                  <div style="font-weight:700;color:#fff;font-size:0.88rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${escapeHtml(m.title)}">${escapeHtml(m.title)}</div>
                  <div style="font-size:0.72rem;color:var(--muted)">${escapeHtml(m.doc_id)} · ${formatDomainYear(m.date_ah, activeDomain)}${m.region ? " · " + escapeHtml(m.region) : ""}</div>
                </div>
                <div style="display:flex;gap:0.25rem;flex-shrink:0;flex-wrap:wrap;justify-content:flex-end">
                  ${renderDisciplineBadge(m.discipline, true)}
                </div>
              </div>
              <div style="margin:0.45rem 0 0.25rem">${renderProgressBar(m)}</div>
              <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.73rem;gap:0.35rem;flex-wrap:wrap">
                <span>
                  <b style="color:${m.open_terms === 0 ? "#7ee787" : "#ffd866"}">${m.pct_complete}%</b>
                  <span style="color:var(--muted)">(${m.solved_terms}/${m.total_terms} · <b>${m.open_terms}</b> open)</span>
                </span>
                ${m.hotspot_passages > 0 ? `<span class="badge mystery" style="background:#3e2408;color:#ffa657" title="Passages with 2+ open unknown words close together">🔥 ${m.hotspot_passages} hotspot${m.hotspot_passages > 1 ? "s" : ""}</span>` : ""}
              </div>
            </div>
          `).join("") : `<div class="empty-state">No manuscripts match this filter.</div>`}
        </div>
      </div>
    `;

    document.getElementById("msScopeSel").addEventListener("change", (e) => { msScope = e.target.value; renderManuscriptsView(); });
    document.getElementById("msDiscSel").addEventListener("change", (e) => { msDiscipline = e.target.value; renderManuscriptsView(); });
    document.getElementById("msSortSel").addEventListener("change", (e) => { msSort = e.target.value; renderManuscriptsView(); });
    let tmr = null;
    document.getElementById("msSearchIn").addEventListener("input", (e) => {
      msSearch = e.target.value;
      clearTimeout(tmr);
      tmr = setTimeout(() => renderManuscriptsView(), 220);
    });
    document.getElementById("openHotspotPlanBtn").addEventListener("click", () => {
      missionPlanStrategy = "cooccurring_hotspots";
      missionPlanDocId = "";
      switchView("mission");
      setTimeout(() => {
        const btn = document.getElementById("proposePlanBtn");
        if (btn) btn.click();
      }, 220);
    });
    pane.querySelectorAll("[data-open-ms]").forEach(card => {
      card.addEventListener("click", () => {
        activeManuscriptId = card.dataset.openMs;
        msDetailTab = "open";
        renderManuscriptsView();
      });
    });
  } catch (err) {
    pane.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load manuscripts: ${escapeHtml(err.message)}</div>`;
  }
}

async function renderSingleManuscript(pane, docId) {
  pane.innerHTML = `<div class="empty-state">Loading workbench for ${escapeHtml(docId)}...</div>`;
  try {
    const wb = await fetchJSON(`/api/manuscripts/detail?doc_id=${encodeURIComponent(docId)}&scope=${encodeURIComponent(msScope)}&limit_words=100&limit_hotspots=20`);
    const doc = wb.document;
    const prog = wb.progress;
    const isRtl = doc.domain === "arabic_premodern";
    const openWords = wb.open_words || [];
    const solvedWords = wb.solved_words || [];
    const hotspots = wb.hotspot_passages || [];
    const xlinks = wb.crosslinked_manuscripts || [];

    const dictBadge = (ds) => {
      if (ds === "unattested") return `<span class="badge mystery" style="background:#573c06;color:#ffd866">★ Not in Dicts</span>`;
      if (ds === "unrecorded_variant") return `<span class="badge mystery" style="background:#3e235c;color:#d2a8ff">★ Unrec. Variant</span>`;
      if (ds === "dozy_only") return `<span class="badge independent">Dozy Only</span>`;
      return "";
    };

    let tabHtml = "";
    if (msDetailTab === "open") {
      tabHtml = openWords.length ? `
        <div style="display:flex;flex-direction:column;gap:0.4rem">
          ${openWords.map(w => `
            <div class="occ-card" style="margin:0">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
                <div style="cursor:pointer" data-ms-cid="${w.cluster_id}">
                  <b style="color:#fff;font-size:0.94rem">${escapeHtml(w.romanized)}</b>
                  <span class="${isRtl ? "ar" : ""}" style="margin-left:0.35rem;color:#c9d6e8;font-size:1rem">${escapeHtml(w.canonical_form)}</span>
                  ${dictBadge(w.dict_status)}
                  ${w.wiktionary_gloss ? `<span style="color:#8bd5ff;font-size:0.77rem;margin-left:0.3rem">📖 ${escapeHtml(w.wiktionary_gloss)}</span>` : ""}
                </div>
                <div style="display:flex;gap:0.35rem;align-items:center">
                  <span style="font-size:0.72rem;color:var(--muted)"><b>${w.in_doc_occs}×</b> here · <b>${w.doc_count}</b> total MSS</span>
                  <button class="btn primary" data-ms-cid="${w.cluster_id}" style="padding:0.15rem 0.5rem;font-size:0.71rem">Inspect →</button>
                </div>
              </div>
              ${(w.other_docs || []).length ? `
                <div style="display:flex;gap:0.25rem;flex-wrap:wrap;margin-top:0.35rem;align-items:center">
                  <span style="font-size:0.7rem;color:var(--muted)">Also in:</span>
                  ${w.other_docs.map(od => `<span class="chip clickable" style="font-size:0.69rem;padding:0.08rem 0.4rem" data-jump-ms="${escapeHtml(od.doc_id)}" title="Open ${escapeHtml(od.title)}">${escapeHtml(od.doc_id)}</span>`).join("")}
                </div>` : ""}
            </div>
          `).join("")}
        </div>` : `<div class="empty-state" style="color:#7ee787">🎉 Every scoped term in this manuscript is solved!</div>`;
    } else if (msDetailTab === "hotspots") {
      tabHtml = hotspots.length ? `
        <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.6rem">
          Passages inside <b>${escapeHtml(doc.title)}</b> where <b>2 or more unsolved unknown words</b> appear close together. Click any highlighted word to inspect it in the right drawer!
        </div>
        <div style="display:flex;flex-direction:column;gap:0.55rem">
          ${hotspots.map(h => `
            <div class="occ-card" style="margin:0;border-left:3px solid #f0883e">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;flex-wrap:wrap;gap:0.4rem">
                <span style="font-size:0.76rem;color:var(--muted)"><b>Passage #${h.seq_idx + 1}</b>${h.heading ? " · " + escapeHtml(h.heading) : ""}${h.page_ref ? " · p." + escapeHtml(h.page_ref) : ""}</span>
                <span class="badge mystery" style="background:#3e2408;color:#ffa657">🔥 ${h.open_cluster_count} open unknowns together</span>
              </div>
              <div class="chips" style="margin-bottom:0.4rem">
                ${(h.terms || []).map(t => `<span class="chip clickable" style="font-size:0.73rem;${t.is_open ? "border-color:#f0883e" : "border-color:#3fb95066"}" data-ms-cid="${t.cluster_id}">${escapeHtml(t.romanized)} ${t.is_open ? "(open)" : "✓"}</span>`).join("")}
              </div>
              <div class="occ-text ${isRtl ? "ar" : ""}" style="line-height:1.75">${highlightHotspotPassage(h.raw_text, h.terms)}</div>
            </div>
          `).join("")}
        </div>` : `<div class="empty-state">No passages in this manuscript have 2+ open unknowns co-occurring in the same passage.</div>`;
    } else if (msDetailTab === "xlinks") {
      tabHtml = xlinks.length ? `
        <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.6rem">
          Other manuscripts connected to <b>${escapeHtml(doc.doc_id)}</b> through shared unsolved words — great sister witnesses for cracking mysteries!
        </div>
        <div style="display:flex;flex-direction:column;gap:0.45rem">
          ${xlinks.map(x => `
            <div class="occ-card" style="margin:0">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
                <div>
                  <b style="color:#fff">${escapeHtml(x.title)}</b>
                  <span style="font-size:0.73rem;color:var(--muted);margin-left:0.35rem">${escapeHtml(x.doc_id)} · ${formatDomainYear(x.date_ah, doc.domain)}${x.region ? " · " + escapeHtml(x.region) : ""}</span>
                  <span class="badge independent" style="margin-left:0.3rem">${escapeHtml(x.source_type)}</span>
                </div>
                <div style="display:flex;gap:0.35rem;align-items:center">
                  <span class="badge mystery" style="background:#3e2408;color:#ffa657">${x.shared_open_count} shared open</span>
                  <span style="font-size:0.72rem;color:var(--muted)">(${x.shared_total_count} total)</span>
                  <button class="btn" data-jump-ms="${escapeHtml(x.doc_id)}" style="padding:0.15rem 0.5rem;font-size:0.71rem">Open MS →</button>
                </div>
              </div>
              ${(x.shared_open_terms || []).length ? `
                <div class="chips" style="margin-top:0.35rem">
                  ${x.shared_open_terms.map(t => `<span class="chip clickable" style="font-size:0.73rem;border-color:#d2992288" data-ms-cid="${t.cluster_id}">${escapeHtml(t.romanized)} · <span class="${isRtl ? "ar" : ""}">${escapeHtml(t.canonical_form)}</span></span>`).join("")}
                </div>` : ""}
            </div>
          `).join("")}
        </div>` : `<div class="empty-state">No cross-linked manuscripts found for this scope.</div>`;
    } else if (msDetailTab === "read") {
      tabHtml = `<div id="msReaderSlot" class="empty-state">Loading manuscript passages &amp; saved translations...</div>`;
    } else {
      tabHtml = solvedWords.length ? `
        <div style="display:flex;flex-direction:column;gap:0.35rem">
          ${solvedWords.map(w => `
            <div class="tl-row clickable" data-ms-cid="${w.cluster_id}" style="align-items:center;gap:0.5rem">
              <div>
                <b style="color:#fff">${escapeHtml(w.romanized)}</b>
                <span class="${isRtl ? "ar" : ""}" style="margin-left:0.3rem;color:var(--muted)">${escapeHtml(w.canonical_form)}</span>
                <span style="color:#7ee787;margin-left:0.4rem">— ${escapeHtml(w.english_gloss)}</span>
              </div>
              <div style="display:flex;gap:0.3rem;align-items:center">
                ${w.human_verified ? `<span class="badge independent" style="background:#153621;color:#7ee787">✓ Verified</span>` : `<span class="badge independent">AI</span>`}
                <span style="font-size:0.72rem;color:var(--muted)">${w.in_doc_occs}×</span>
              </div>
            </div>
          `).join("")}
        </div>` : `<div class="empty-state">No terms solved in this manuscript yet — click any Open Word or run Lemonade above!</div>`;
    }

    pane.innerHTML = `
      <div style="max-width:1040px;margin:0 auto">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.65rem">
          <button class="btn" id="msBackBtn">← All Manuscripts</button>
          <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center">
            ${doc.iiif_url ? `<button class="btn" id="msViewScanBtn" style="font-size:0.74rem;border-color:#58a6ff66;color:#79c0ff">🖼️ View Original Scan</button>` : ""}
            ${doc.iiif_url ? `<button class="btn" id="msReocrBtn" style="font-size:0.74rem;border-color:#f0883e88;color:#ffa657">⚡ Re-OCR (Kraken)</button>` : ""}
            <select id="msDetailScopeSel" style="width:auto;font-size:0.75rem">
              <option value="not_in_dicts" ${msScope === "not_in_dicts" ? "selected" : ""}>★ Missing from Official Dicts</option>
              <option value="all_rare" ${msScope === "all_rare" ? "selected" : ""}>All Clean Rare Terms</option>
            </select>
            <button class="btn" id="msRefreshBtn" style="font-size:0.74rem">↻ Refresh</button>
            ${prog.open_terms > 0 ? `<button class="btn primary" id="msSolvePlanBtn" style="font-size:0.74rem">🧪 Queue Open Words on Lemonade</button>` : ""}
          </div>
        </div>

        <div class="digest-banner">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.6rem;flex-wrap:wrap">
            <div>
              <div style="font-size:1.05rem;font-weight:700;color:#fff">${escapeHtml(doc.title)}</div>
              <div style="font-size:0.76rem;color:var(--muted);margin-top:0.15rem">
                <b>${escapeHtml(doc.doc_id)}</b> · ${escapeHtml(doc.author || "author unspecified")} · ${formatDomainYear(doc.date_ah, doc.domain)} · ${escapeHtml(doc.region || "region unspecified")} · <span class="badge independent">${escapeHtml(doc.source_type)}</span> · ${Number(doc.token_count || 0).toLocaleString()} tokens
              </div>
            </div>
            <div style="text-align:right">
              <div style="font-size:1.25rem;font-weight:800;color:${prog.open_terms === 0 ? "#7ee787" : "#ffd866"}">${prog.pct_complete}%</div>
              <div style="font-size:0.72rem;color:var(--muted)">${prog.verified_terms} verified · ${prog.analyzed_terms} AI · <b style="color:#ffd866">${prog.open_terms} open</b></div>
            </div>
          </div>
          <div style="margin-top:0.55rem">${renderProgressBar(prog)}</div>
        </div>

        <div class="subtab-bar">
          <button class="subtab ${msDetailTab === "open" ? "active" : ""}" data-ms-tab="open">Open Words <span class="count-pill">${prog.open_terms}</span></button>
          <button class="subtab ${msDetailTab === "read" ? "active" : ""}" data-ms-tab="read">📖 Read &amp; Translate <span class="count-pill">${prog.translated_passages || 0}/${prog.total_passages || 0}</span></button>
          <button class="subtab ${msDetailTab === "hotspots" ? "active" : ""}" data-ms-tab="hotspots">🔥 Mystery Hotspots <span class="count-pill">${hotspots.length}</span></button>
          <button class="subtab ${msDetailTab === "xlinks" ? "active" : ""}" data-ms-tab="xlinks">🔗 Cross-Linked Manuscripts <span class="count-pill">${xlinks.length}</span></button>
          <button class="subtab ${msDetailTab === "solved" ? "active" : ""}" data-ms-tab="solved">✓ Solved <span class="count-pill">${prog.solved_terms}</span></button>
        </div>

        <div id="msDetailBody">${tabHtml}</div>
      </div>
    `;

    document.getElementById("msBackBtn").addEventListener("click", () => {
      activeManuscriptId = null;
      renderManuscriptsView();
    });
    const viewScanBtn = document.getElementById("msViewScanBtn");
    if (viewScanBtn && doc.iiif_url) {
      viewScanBtn.addEventListener("click", () => openIiifFragmentLightbox({ docId: doc.doc_id, url: doc.iiif_url, title: doc.title }));
    }
    const msReocrBtn = document.getElementById("msReocrBtn");
    if (msReocrBtn && doc.iiif_url) {
      msReocrBtn.addEventListener("click", async () => {
        msReocrBtn.disabled = true;
        msReocrBtn.textContent = "Queued in Mission Control ✓";
        await fetchJSON("/api/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            domain: doc.domain,
            job_type: "iiif_ocr_ingest",
            title: `IIIF + Kraken OCR + Ingest: ${doc.doc_id}`,
            payload: { domain: doc.domain, manifest_url: doc.iiif_url, doc_id: doc.doc_id, title: doc.title, start_page: 1, max_pages: 4, auto_ingest: true },
          }),
        });
      });
    }
    document.getElementById("msRefreshBtn").addEventListener("click", () => renderManuscriptsView());
    document.getElementById("msDetailScopeSel").addEventListener("change", (e) => {
      msScope = e.target.value;
      renderManuscriptsView();
    });
    const solveBtn = document.getElementById("msSolvePlanBtn");
    if (solveBtn) {
      solveBtn.addEventListener("click", async () => {
        solveBtn.disabled = true;
        solveBtn.textContent = "Queued in Mission Control ✓";
        const model = document.getElementById("modelSelect").value || null;
        await fetchJSON("/api/research/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            domain: doc.domain,
            strategy: "manuscript",
            doc_id: doc.doc_id,
            max_targets: Math.min(8, prog.open_terms),
            model,
            run_llm: true,
          }),
        });
      });
    }
    pane.querySelectorAll("[data-ms-tab]").forEach(btn => {
      btn.addEventListener("click", () => {
        msDetailTab = btn.dataset.msTab;
        renderManuscriptsView();
      });
    });
    pane.querySelectorAll("[data-ms-cid]").forEach(el => {
      el.addEventListener("click", () => selectCluster(Number(el.dataset.msCid)));
    });
    pane.querySelectorAll("[data-hs-cid]").forEach(el => {
      el.addEventListener("click", () => selectCluster(Number(el.dataset.hsCid)));
    });
    pane.querySelectorAll("[data-jump-ms]").forEach(el => {
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        activeManuscriptId = el.dataset.jumpMs;
        msDetailTab = "open";
        msReaderPage = 1;
        renderManuscriptsView();
      });
    });

    if (msDetailTab === "read") {
      await loadManuscriptReader(doc.doc_id);
    }
  } catch (err) {
    pane.innerHTML = `<div class="empty-state" style="color:var(--red)">Error loading manuscript: ${escapeHtml(err.message)} <br/><button class="btn" id="msErrBack" style="margin-top:0.5rem">← Back</button></div>`;
    const b = document.getElementById("msErrBack");
    if (b) b.addEventListener("click", () => { activeManuscriptId = null; renderManuscriptsView(); });
  }
}

async function loadManuscriptReader(docId) {
  const slot = document.getElementById("msReaderSlot");
  if (!slot) return;
  msReaderCancelBatch = false;
  slot.innerHTML = `<div class="empty-state">Loading passages (page ${msReaderPage})...</div>`;
  try {
    const qp = new URLSearchParams({
      doc_id: docId,
      page: String(msReaderPage),
      page_size: "10",
      only_untranslated: String(msReaderOnlyUntrans),
    });
    const data = await fetchJSON(`/api/manuscripts/reader?${qp}`);
    registerTooltipTerms(data.crosslink_terms);
    const doc = data.document;
    const isRtl = doc.domain === "arabic_premodern";
    const passages = data.passages || [];
    const remaining = Math.max(0, data.total_passages - data.translated_count);
    const pageUntrans = passages.filter(p => !p.english);

    slot.className = "";
    slot.innerHTML = `
      <div class="occ-card" style="margin-bottom:0.65rem;display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
        <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap">
          <span style="font-size:0.78rem;color:var(--muted)">Translated <b style="color:#7ee787">${data.translated_count}</b> / <b>${data.total_passages}</b> passages</span>
          ${pageUntrans.length ? `<button class="btn primary" id="rdTransPageBtn" style="font-size:0.73rem;padding:0.2rem 0.55rem">▶ Translate This Page (${pageUntrans.length})</button>` : ""}
          <button class="btn" id="rdStopBtn" style="display:none;font-size:0.73rem;padding:0.2rem 0.55rem;border-color:#f85149;color:#ff8b85">⏹ Stop</button>
          ${remaining > 0 ? `<button class="btn" id="rdQueueChunkBtn" style="font-size:0.72rem;padding:0.2rem 0.5rem">⚡ Queue Next 10</button>` : ""}
          ${remaining > 0 ? `<button class="btn" id="rdQueueAllBtn" style="font-size:0.72rem;padding:0.2rem 0.5rem;border-color:#bc8cff88;color:#e0c8ff">⚡ Queue All Remaining (${remaining})</button>` : ""}
          <button class="btn" id="rdCopyMdBtn" style="font-size:0.72rem;padding:0.2rem 0.5rem">📋 Copy Bilingual MD</button>
        </div>
        <div style="display:flex;gap:0.45rem;align-items:center;flex-wrap:wrap">
          <label style="font-size:0.73rem;color:var(--muted);display:flex;align-items:center;gap:0.25rem;cursor:pointer">
            <input type="checkbox" id="rdOnlyUntransCb" style="width:auto" ${msReaderOnlyUntrans ? "checked" : ""} /> Untranslated only
          </label>
          <button class="btn" id="rdPrevBtn" style="padding:0.15rem 0.45rem;font-size:0.72rem" ${data.page <= 1 ? "disabled" : ""}>← Prev</button>
          <span style="font-size:0.74rem;color:var(--muted)">Page <b>${data.page}</b> / ${data.total_pages}</span>
          <button class="btn" id="rdNextBtn" style="padding:0.15rem 0.45rem;font-size:0.72rem" ${data.page >= data.total_pages ? "disabled" : ""}>Next →</button>
        </div>
      </div>
      <div id="rdBatchStatus" style="font-size:0.76rem;color:#7ee787;margin-bottom:0.45rem"></div>
      <div style="display:flex;flex-direction:column;gap:0.55rem">
        ${passages.length ? passages.map(p => `
          <div class="occ-card" style="margin:0" id="rdCard_${p.seq_idx}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;margin-bottom:0.35rem;flex-wrap:wrap">
              <span style="font-size:0.76rem;color:var(--muted)">
                <b>Passage #${p.seq_idx + 1}</b>${p.heading ? " · " + escapeHtml(p.heading) : ""}${p.page_ref ? " · p." + escapeHtml(p.page_ref) : ""}
                ${p.terms && p.terms.length ? ` · <span style="color:#ffd866">${p.terms.length} rare term${p.terms.length > 1 ? "s" : ""}</span>` : ""}
              </span>
              <div style="display:flex;gap:0.35rem;align-items:center">
                <span id="rdModel_${p.seq_idx}" style="font-size:0.69rem;color:var(--muted)">${p.model_used ? escapeHtml(p.model_used) : ""}</span>
                <button class="btn" data-rd-trans="${p.seq_idx}" style="padding:0.14rem 0.5rem;font-size:0.71rem">${p.english ? "↻ Re-translate" : "Translate"}</button>
              </div>
            </div>
            <div class="evo-diff-grid" style="margin-top:0">
              <div class="occ-text ${isRtl ? "ar" : ""}" style="margin:0;line-height:1.75;background:#0d131d;padding:0.55rem 0.65rem;border-radius:6px;border:1px solid var(--border)">
                ${highlightHotspotPassage(p.raw_text, p.terms)}
              </div>
              <div id="rdEn_${p.seq_idx}" style="font-size:0.81rem;line-height:1.6;background:#101a26;padding:0.55rem 0.65rem;border-radius:6px;border:1px solid ${(p.disagreements && p.disagreements.length) ? "#f0883e88" : (p.english ? "#3fb95055" : "var(--border)")};color:${p.english ? "#e6edf3" : "var(--muted)"}">
                ${p.english ? renderLinkedEnglish(p.english, p.english_links) + renderTranslationDisagreements(p.disagreements, p.hints_used) : "<i>Not translated yet — click Translate or ▶ Translate This Page.</i>"}
              </div>
            </div>
          </div>
        `).join("") : `<div class="empty-state">${msReaderOnlyUntrans ? "🎉 Every passage in this manuscript is translated!" : "No passages found."}</div>`}
      </div>
    `;

    bindCrosslinks(slot);
    slot.querySelectorAll("[data-hs-cid]").forEach(el => {
      el.addEventListener("click", () => selectCluster(Number(el.dataset.hsCid)));
    });
    slot.querySelectorAll("[data-dis-cid]").forEach(el => {
      el.addEventListener("click", () => selectCluster(Number(el.dataset.disCid)));
    });

    async function translateOneSeq(seq) {
      const btn = slot.querySelector(`[data-rd-trans="${seq}"]`);
      const enBox = document.getElementById(`rdEn_${seq}`);
      const mEl = document.getElementById(`rdModel_${seq}`);
      if (btn) { btn.disabled = true; btn.textContent = "Translating..."; }
      if (enBox) enBox.innerHTML = `<span style="color:var(--muted)">Translating on Lemonade (with corpus glossary hints)...</span>`;
      try {
        const model = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || null;
        const res = await fetchJSON("/api/manuscripts/translate-passage", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ doc_id: docId, seq_idx: Number(seq), model }),
        });
        registerTooltipTerms(res.crosslink_terms);
        if (enBox) {
          enBox.style.borderColor = (res.disagreements && res.disagreements.length) ? "#f0883e88" : "#3fb95055";
          enBox.style.color = "#e6edf3";
          enBox.innerHTML = renderLinkedEnglish(res.english, res.english_links) + renderTranslationDisagreements(res.disagreements, res.hints_used);
          bindCrosslinks(enBox);
          enBox.querySelectorAll("[data-dis-cid]").forEach(el => {
            el.addEventListener("click", () => selectCluster(Number(el.dataset.disCid)));
          });
        }
        if (mEl) mEl.textContent = res.model_used || "";
        if (btn) { btn.disabled = false; btn.textContent = "↻ Re-translate"; }
        return true;
      } catch (err) {
        if (enBox) enBox.innerHTML = `<span style="color:var(--red)">Error: ${escapeHtml(err.message)}</span>`;
        if (btn) { btn.disabled = false; btn.textContent = "Retry"; }
        return false;
      }
    }

    slot.querySelectorAll("[data-rd-trans]").forEach(btn => {
      btn.addEventListener("click", () => translateOneSeq(Number(btn.dataset.rdTrans)));
    });

    const pageBtn = document.getElementById("rdTransPageBtn");
    const stopBtn = document.getElementById("rdStopBtn");
    const statEl = document.getElementById("rdBatchStatus");
    if (pageBtn) {
      pageBtn.addEventListener("click", async () => {
        msReaderCancelBatch = false;
        pageBtn.disabled = true;
        if (stopBtn) stopBtn.style.display = "inline-block";
        let done = 0;
        for (const p of pageUntrans) {
          if (msReaderCancelBatch) break;
          if (statEl) statEl.textContent = `Translating passage #${p.seq_idx + 1} (${done + 1}/${pageUntrans.length})...`;
          const ok = await translateOneSeq(p.seq_idx);
          if (ok) done++;
        }
        if (stopBtn) stopBtn.style.display = "none";
        pageBtn.disabled = false;
        if (statEl) statEl.textContent = msReaderCancelBatch
          ? `Stopped after translating ${done} passage(s) (all saved to Curation Vault).`
          : `✓ Translated ${done} passage(s) on this page (saved to Curation Vault).`;
      });
    }
    if (stopBtn) {
      stopBtn.addEventListener("click", () => { msReaderCancelBatch = true; stopBtn.disabled = true; });
    }

    const queueBatch = async (maxChunks, label) => {
      const model = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || null;
      await fetchJSON("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          domain: doc.domain,
          job_type: "translate_manuscript",
          title: `Translate ${label}: ${doc.doc_id}`,
          payload: { doc_id: doc.doc_id, max_chunks: maxChunks, start_seq: 0, model },
        }),
      });
      if (statEl) {
        statEl.innerHTML = `Queued <b>${escapeHtml(label)}</b> in <b style="cursor:pointer;text-decoration:underline" id="rdJumpMission">Mission Control</b> — each passage saves live as it finishes!`;
        const jm = document.getElementById("rdJumpMission");
        if (jm) jm.addEventListener("click", () => switchView("mission"));
      }
    };

    const q10 = document.getElementById("rdQueueChunkBtn");
    if (q10) q10.addEventListener("click", () => queueBatch(10, "Next 10 Chunks"));
    const qAll = document.getElementById("rdQueueAllBtn");
    if (qAll) qAll.addEventListener("click", () => {
      if (remaining > 30 && !confirm(`Queue all ${remaining} remaining passages of ${doc.doc_id} for background translation on Lemonade? (You can cancel anytime in Mission Control and keep everything translated so far.)`)) {
        return;
      }
      queueBatch(0, `All ${remaining} Passages`);
    });

    const cpMd = document.getElementById("rdCopyMdBtn");
    if (cpMd) {
      cpMd.addEventListener("click", async () => {
        cpMd.textContent = "...";
        try {
          const res = await fetchJSON(`/api/manuscripts/translation-export?doc_id=${encodeURIComponent(docId)}`);
          await navigator.clipboard.writeText(res.markdown || "");
          cpMd.textContent = "📋 Copied ✓";
          setTimeout(() => { cpMd.textContent = "📋 Copy Bilingual MD"; }, 1800);
        } catch (err) {
          cpMd.textContent = "📋 Copy Bilingual MD";
          alert("Copy failed: " + err.message);
        }
      });
    }

    document.getElementById("rdOnlyUntransCb").addEventListener("change", (e) => {
      msReaderOnlyUntrans = e.target.checked;
      msReaderPage = 1;
      loadManuscriptReader(docId);
    });
    document.getElementById("rdPrevBtn").addEventListener("click", () => {
      if (msReaderPage > 1) { msReaderPage--; loadManuscriptReader(docId); }
    });
    document.getElementById("rdNextBtn").addEventListener("click", () => {
      if (msReaderPage < data.total_pages) { msReaderPage++; loadManuscriptReader(docId); }
    });
  } catch (err) {
    slot.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load reader: ${escapeHtml(err.message)}</div>`;
  }
}
