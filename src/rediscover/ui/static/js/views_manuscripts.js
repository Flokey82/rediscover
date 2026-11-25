// Per-Manuscript "Solve & Complete" Workbench + Mystery Hotspot Passages + Cross-Linked Witnesses

let msScope = "not_in_dicts";
let msSort = "closest";
let msSearch = "";
let activeManuscriptId = null;
let msDetailTab = "open";

function openManuscriptWorkbench(docId) {
  activeManuscriptId = docId;
  msDetailTab = "open";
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
                <span class="badge independent" style="flex-shrink:0">${escapeHtml(m.source_type)}</span>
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
        renderManuscriptsView();
      });
    });
  } catch (err) {
    pane.innerHTML = `<div class="empty-state" style="color:var(--red)">Error loading manuscript: ${escapeHtml(err.message)} <br/><button class="btn" id="msErrBack" style="margin-top:0.5rem">← Back</button></div>`;
    const b = document.getElementById("msErrBack");
    if (b) b.addEventListener("click", () => { activeManuscriptId = null; renderManuscriptsView(); });
  }
}
