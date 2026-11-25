// Per-Manuscript Master Catalog, Solve & Complete Workbench & Authors/Citations Network

let msTopMode = "catalog"; // catalog | workbench | authors
let msScope = "not_in_dicts";
let msSort = "closest";
let msDiscipline = "";
let msSearch = "";
let activeManuscriptId = null;
let msDetailTab = "open";
let msReaderPage = 1;
let msReaderOnlyUntrans = false;
let msReaderCancelBatch = false;
let msHighlightSeqIdx = null;

// Master Catalog state
let catDomainScope = "active"; // active | all
let catDiscipline = "";
let catSourceType = "";
let catRegion = "";
let catSearch = "";
let catSort = "date_asc";
let catHasIiif = false;
let catHasTrans = false;
let catPage = 1;

// Authors & Citations state
let activeAuthorId = null;
let authorSearch = "";
let authorCy = null;

function openManuscriptWorkbench(docId, startTab = "open") {
  activeManuscriptId = docId;
  activeAuthorId = null;
  msDetailTab = startTab;
  msReaderPage = 1;
  msHighlightSeqIdx = null;
  switchView("manuscripts");
}

function openManuscriptAtPassage(docId, seqIdx = null) {
  activeManuscriptId = docId;
  activeAuthorId = null;
  if (seqIdx != null && !Number.isNaN(Number(seqIdx))) {
    const seq = Number(seqIdx);
    msDetailTab = "read";
    msReaderOnlyUntrans = false;
    msReaderPage = Math.floor(seq / 10) + 1;
    msHighlightSeqIdx = seq;
  } else {
    msDetailTab = "open";
    msReaderPage = 1;
    msHighlightSeqIdx = null;
  }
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
  if (authorCy) { try { authorCy.destroy(); } catch {} authorCy = null; }

  if (activeManuscriptId) {
    await renderSingleManuscript(pane, activeManuscriptId);
    return;
  }

  const modeHeaderHtml = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.65rem">
      <div>
        <b style="font-size:1.06rem;color:#fff">📜 Manuscripts, Master Catalog &amp; Authors (${escapeHtml(activeDomain)})</b>
        <div style="font-size:0.78rem;color:var(--muted);margin-top:0.15rem">
          Browse &amp; search all manuscripts by metadata, track solve progress, or explore which historical authors cite and influence each other.
        </div>
      </div>
      <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
        <button class="btn primary" id="openHotspotPlanBtn" style="font-size:0.74rem">🔥 Draft Hotspot Plan</button>
      </div>
    </div>
    <div class="subtab-bar">
      <button class="subtab ${msTopMode === "catalog" ? "active" : ""}" data-ms-mode="catalog">📚 Master Catalog (List)</button>
      <button class="subtab ${msTopMode === "workbench" ? "active" : ""}" data-ms-mode="workbench">🔬 Solve &amp; Complete Cards</button>
      <button class="subtab ${msTopMode === "authors" ? "active" : ""}" data-ms-mode="authors">👤 Authors &amp; Citations</button>
    </div>
    <div id="msModeSlot"></div>
  `;

  pane.innerHTML = `<div style="max-width:1160px;margin:0 auto">${modeHeaderHtml}</div>`;
  pane.querySelectorAll("[data-ms-mode]").forEach(btn => {
    btn.addEventListener("click", () => {
      msTopMode = btn.dataset.msMode;
      activeAuthorId = null;
      renderManuscriptsView();
    });
  });
  const hpBtn = document.getElementById("openHotspotPlanBtn");
  if (hpBtn) {
    hpBtn.addEventListener("click", () => {
      missionPlanStrategy = "cooccurring_hotspots";
      missionPlanDocId = "";
      switchView("mission");
      setTimeout(() => { const b = document.getElementById("proposePlanBtn"); if (b) b.click(); }, 220);
    });
  }

  const slot = document.getElementById("msModeSlot");
  if (msTopMode === "catalog") {
    await renderMasterCatalogTab(slot);
  } else if (msTopMode === "authors") {
    await renderAuthorsCitationsTab(slot);
  } else {
    await renderWorkbenchCardsTab(slot);
  }
}

async function renderMasterCatalogTab(slot) {
  slot.innerHTML = `<div class="empty-state">Loading Master Manuscript Catalog...</div>`;
  try {
    const qp = new URLSearchParams({
      domain: catDomainScope === "all" ? "all" : activeDomain,
      sort: catSort,
      page: String(catPage),
      page_size: "40",
    });
    if (catDiscipline) qp.set("discipline", catDiscipline);
    if (catSourceType) qp.set("source_type", catSourceType);
    if (catRegion) qp.set("region", catRegion);
    if (catHasIiif) qp.set("has_iiif", "true");
    if (catHasTrans) qp.set("has_translations", "true");
    if (catSearch.trim()) qp.set("q", catSearch.trim());

    const data = await fetchJSON(`/api/manuscripts/catalog?${qp}`);
    const items = data.items || [];
    const facets = data.facets || {};
    const regions = facets.regions || [];
    const srcTypes = Object.keys(facets.source_types || {}).sort();

    slot.innerHTML = `
      <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;margin-bottom:0.65rem">
        <input id="catSearchIn" placeholder="Search title, author, doc_id, region, genre/tags (Enter)..." value="${escapeHtml(catSearch)}" style="flex:1;min-width:220px" />
        <select id="catDomainSel" style="width:auto">
          <option value="active" ${catDomainScope === "active" ? "selected" : ""}>Active Domain (${escapeHtml(activeDomain)})</option>
          <option value="all" ${catDomainScope === "all" ? "selected" : ""}>🌍 All Languages / Domains</option>
        </select>
        <select id="catDiscSel" style="width:auto">
          <option value="">All Sub-Categories</option>
          ${Object.entries(DISCIPLINE_META).map(([k, m]) => `<option value="${k}" ${catDiscipline === k ? "selected" : ""}>${m.icon} ${escapeHtml(m.short)}</option>`).join("")}
        </select>
        <select id="catSrcSel" style="width:auto">
          <option value="">All Sources</option>
          ${srcTypes.map(s => `<option value="${escapeHtml(s)}" ${catSourceType === s ? "selected" : ""}>${escapeHtml(s)}</option>`).join("")}
        </select>
        <select id="catRegSel" style="width:auto;max-width:165px">
          <option value="">All Regions</option>
          ${regions.map(([rg, cnt]) => `<option value="${escapeHtml(rg)}" ${catRegion === rg ? "selected" : ""}>${escapeHtml(rg)} (${cnt})</option>`).join("")}
        </select>
        <select id="catSortSel" style="width:auto">
          <option value="date_asc" ${catSort === "date_asc" ? "selected" : ""}>Date (Earliest)</option>
          <option value="date_desc" ${catSort === "date_desc" ? "selected" : ""}>Date (Latest)</option>
          <option value="tokens_desc" ${catSort === "tokens_desc" ? "selected" : ""}>Length (Largest)</option>
          <option value="rare_desc" ${catSort === "rare_desc" ? "selected" : ""}>Most Rare Terms</option>
          <option value="translated_desc" ${catSort === "translated_desc" ? "selected" : ""}>Most Translated</option>
          <option value="author" ${catSort === "author" ? "selected" : ""}>Author (A–Z)</option>
          <option value="title" ${catSort === "title" ? "selected" : ""}>Title (A–Z)</option>
        </select>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.55rem;font-size:0.75rem;color:var(--muted)">
        <div style="display:flex;gap:0.65rem;align-items:center;flex-wrap:wrap">
          <span>Showing <b>${items.length}</b> of <b>${(data.total || 0).toLocaleString()}</b> manuscripts (<b>${Number(data.total_tokens || 0).toLocaleString()}</b> tokens)</span>
          <label style="display:flex;align-items:center;gap:0.25rem;cursor:pointer"><input type="checkbox" id="catIiifCb" style="width:auto" ${catHasIiif ? "checked" : ""} /> 🖼️ Has IIIF Scan</label>
          <label style="display:flex;align-items:center;gap:0.25rem;cursor:pointer"><input type="checkbox" id="catTransCb" style="width:auto" ${catHasTrans ? "checked" : ""} /> 🇬🇧 Has Translations</label>
        </div>
        <div style="display:flex;gap:0.35rem;align-items:center">
          <button class="btn" id="catPrevBtn" style="padding:0.12rem 0.45rem;font-size:0.71rem" ${data.page <= 1 ? "disabled" : ""}>← Prev</button>
          <span>Page <b>${data.page}</b> / ${data.total_pages}</span>
          <button class="btn" id="catNextBtn" style="padding:0.12rem 0.45rem;font-size:0.71rem" ${data.page >= data.total_pages ? "disabled" : ""}>Next →</button>
        </div>
      </div>
      <div style="overflow-x:auto">
        <table class="hm-table" style="width:100%;font-size:0.77rem">
          <thead>
            <tr>
              <th style="text-align:left;padding:0.4rem 0.55rem">Manuscript / Title</th>
              <th style="text-align:left;padding:0.4rem 0.55rem">Author</th>
              <th>Date</th>
              <th style="text-align:left;padding:0.4rem 0.55rem">Region</th>
              <th>Sub-Category</th>
              <th>Size</th>
              <th>Rare Terms</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            ${items.length ? items.map(m => `
              <tr>
                <td style="text-align:left;padding:0.42rem 0.55rem;background:var(--panel);border-radius:5px;max-width:300px">
                  <div class="clickable" data-cat-open="${escapeHtml(m.doc_id)}" style="font-weight:700;color:#fff;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${escapeHtml(m.title)}">${escapeHtml(m.title)}</div>
                  <div style="font-size:0.69rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${escapeHtml(m.genre || m.doc_id)}">${escapeHtml(m.doc_id)}${catDomainScope === "all" ? ` · <span style="color:var(--accent)">${escapeHtml(m.domain)}</span>` : ""} · ${escapeHtml(m.source_type)}</div>
                </td>
                <td style="text-align:left;padding:0.42rem 0.55rem;background:var(--panel);border-radius:5px;max-width:190px">
                  <span class="clickable" data-cat-author="${escapeHtml(m.author_id)}" data-cat-domain="${escapeHtml(m.domain)}" style="color:#a5d6ff;cursor:pointer;text-decoration:underline" title="Inspect author &amp; citations">${escapeHtml(m.author_display)}</span>
                </td>
                <td style="text-align:center;background:var(--panel);border-radius:5px;white-space:nowrap">${escapeHtml(formatDomainYear(m.date_ah, m.domain))}</td>
                <td style="text-align:left;padding:0.42rem 0.55rem;background:var(--panel);border-radius:5px;color:var(--muted);max-width:130px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${escapeHtml(m.region)}">${escapeHtml(m.region || "—")}</td>
                <td style="text-align:center;background:var(--panel);border-radius:5px;white-space:nowrap">${renderDisciplineBadge(m.discipline, true)}</td>
                <td style="text-align:center;background:var(--panel);border-radius:5px;white-space:nowrap">
                  <div><b>${Number(m.token_count || 0).toLocaleString()}</b> tok</div>
                  <div style="font-size:0.67rem;color:${m.translated_passages > 0 ? "#7ee787" : "var(--muted)"}">${m.translated_passages}/${m.passage_count} tr</div>
                </td>
                <td style="text-align:center;background:var(--panel);border-radius:5px"><b>${m.rare_clusters.toLocaleString()}</b></td>
                <td style="text-align:center;background:var(--panel);border-radius:5px;white-space:nowrap">
                  <button class="btn primary" data-cat-read="${escapeHtml(m.doc_id)}" style="padding:0.12rem 0.45rem;font-size:0.7rem" title="Open in Bilingual Reader">📖 Read</button>
                  <button class="btn" data-cat-open="${escapeHtml(m.doc_id)}" style="padding:0.12rem 0.42rem;font-size:0.7rem" title="Open Solve Workbench">🔬</button>
                  ${m.has_iiif ? `<button class="btn" data-cat-iiif-doc="${escapeHtml(m.doc_id)}" data-cat-iiif-url="${escapeHtml(m.iiif_url)}" data-cat-iiif-title="${escapeHtml(m.title)}" style="padding:0.12rem 0.4rem;font-size:0.7rem;border-color:#58a6ff66;color:#79c0ff" title="Inspect Original IIIF Scan">🖼️</button>` : ""}
                </td>
              </tr>
            `).join("") : `<tr><td colspan="8" style="text-align:center;padding:1.2rem;color:var(--muted)">No manuscripts match these catalog filters.</td></tr>`}
          </tbody>
        </table>
      </div>
    `;

    const rerender = (resetPage = true) => { if (resetPage) catPage = 1; renderMasterCatalogTab(slot); };
    document.getElementById("catSearchIn").addEventListener("keydown", (e) => { if (e.key === "Enter") { catSearch = e.target.value; rerender(true); } });
    document.getElementById("catDomainSel").addEventListener("change", (e) => { catDomainScope = e.target.value; rerender(true); });
    document.getElementById("catDiscSel").addEventListener("change", (e) => { catDiscipline = e.target.value; rerender(true); });
    document.getElementById("catSrcSel").addEventListener("change", (e) => { catSourceType = e.target.value; rerender(true); });
    document.getElementById("catRegSel").addEventListener("change", (e) => { catRegion = e.target.value; rerender(true); });
    document.getElementById("catSortSel").addEventListener("change", (e) => { catSort = e.target.value; rerender(true); });
    document.getElementById("catIiifCb").addEventListener("change", (e) => { catHasIiif = e.target.checked; rerender(true); });
    document.getElementById("catTransCb").addEventListener("change", (e) => { catHasTrans = e.target.checked; rerender(true); });
    document.getElementById("catPrevBtn").addEventListener("click", () => { if (catPage > 1) { catPage--; rerender(false); } });
    document.getElementById("catNextBtn").addEventListener("click", () => { catPage++; rerender(false); });

    slot.querySelectorAll("[data-cat-open]").forEach(el => {
      el.addEventListener("click", () => openManuscriptWorkbench(el.dataset.catOpen, "open"));
    });
    slot.querySelectorAll("[data-cat-read]").forEach(el => {
      el.addEventListener("click", () => openManuscriptWorkbench(el.dataset.catRead, "read"));
    });
    slot.querySelectorAll("[data-cat-iiif-url]").forEach(el => {
      el.addEventListener("click", () => openIiifFragmentLightbox({ docId: el.dataset.catIiifDoc, url: el.dataset.catIiifUrl, title: el.dataset.catIiifTitle }));
    });
    slot.querySelectorAll("[data-cat-author]").forEach(el => {
      el.addEventListener("click", () => {
        activeAuthorId = el.dataset.catAuthor;
        msTopMode = "authors";
        renderManuscriptsView();
      });
    });
  } catch (err) {
    slot.innerHTML = `<div class="empty-state" style="color:var(--red)">Catalog failed to load: ${escapeHtml(err.message)}</div>`;
  }
}

async function renderAuthorsCitationsTab(slot) {
  slot.innerHTML = `<div class="empty-state">Mining explicit author citations &amp; influence network across ${escapeHtml(activeDomain)}...</div>`;
  try {
    if (activeAuthorId) {
      await renderSingleAuthorProfile(slot, activeAuthorId);
      return;
    }
    const net = await fetchJSON(`/api/authors/network?domain=${encodeURIComponent(activeDomain)}`);
    const authors = net.authors || [];
    const citeEdges = net.citation_edges || [];
    const affEdges = net.affinity_edges || [];
    const isRtl = activeDomain === "arabic_premodern";

    const q = authorSearch.trim().toLowerCase();
    const filtered = q
      ? authors.filter(a => (a.name || "").toLowerCase().includes(q) || (a.region || "").toLowerCase().includes(q) || (a.disciplines || []).join(" ").toLowerCase().includes(q))
      : authors;

    slot.innerHTML = `
      <div style="display:grid;grid-template-columns:repeat(4,minmax(140px,1fr));gap:0.5rem;margin-bottom:0.7rem">
        <div class="occ-card" style="margin:0"><div style="font-size:0.69rem;color:var(--muted);text-transform:uppercase">Authors in Corpus</div><div style="font-size:1.2rem;font-weight:700;color:#58a6ff">${net.in_corpus_authors || 0}</div></div>
        <div class="occ-card" style="margin:0"><div style="font-size:0.69rem;color:var(--muted);text-transform:uppercase">Cited Authorities</div><div style="font-size:1.2rem;font-weight:700;color:#ffd866">${net.cited_external_authorities || 0} <span style="font-size:0.72rem;color:var(--muted);font-weight:400">external</span></div></div>
        <div class="occ-card" style="margin:0"><div style="font-size:0.69rem;color:var(--muted);text-transform:uppercase">Explicit Citations Mined</div><div style="font-size:1.2rem;font-weight:700;color:#f0883e">${Number(net.total_citations_mined || 0).toLocaleString()}</div></div>
        <div class="occ-card" style="margin:0"><div style="font-size:0.69rem;color:var(--muted);text-transform:uppercase">Directed Links</div><div style="font-size:1.2rem;font-weight:700;color:#bc8cff">${citeEdges.length} <span style="font-size:0.72rem;color:var(--muted);font-weight:400">cite</span> · ${affEdges.length} <span style="font-size:0.72rem;color:var(--muted);font-weight:400">vocab</span></div></div>
      </div>

      <div class="occ-card" style="margin-bottom:0.8rem;padding:0.6rem">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.4rem">
          <div>
            <b style="color:#fff;font-size:0.88rem">🕸️ Author Citation &amp; Influence Graph</b>
            <span style="font-size:0.73rem;color:var(--muted);margin-left:0.4rem">
              <span style="color:#f0883e">━━▶ Explicit citation (A cites B)</span> · <span style="color:#58a6ff">- - Shared rare vocabulary</span> · Gold diamonds = cited classical authorities outside this domain. Click any node or arrow!
            </span>
          </div>
          <label style="font-size:0.73rem;color:var(--muted);display:flex;align-items:center;gap:0.25rem;cursor:pointer">
            <input type="checkbox" id="authShowAffCb" style="width:auto" /> Show vocab-affinity edges
          </label>
        </div>
        <div id="authorCyContainer" style="height:410px;background:#090d14;border:1px solid var(--border);border-radius:7px"></div>
        <div id="authorEdgeInspector" style="margin-top:0.5rem"></div>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.5rem">
        <b style="color:#fff;font-size:0.92rem">👤 Master Author Index (${filtered.length} authors &amp; cited authorities)</b>
        <input id="authorSearchIn" placeholder="Filter author name, region, or sub-category..." value="${escapeHtml(authorSearch)}" style="width:280px" />
      </div>
      <div style="overflow-x:auto">
        <table class="hm-table" style="width:100%;font-size:0.77rem">
          <thead>
            <tr>
              <th style="text-align:left;padding:0.4rem 0.55rem">Author / Authority</th>
              <th>Era</th>
              <th style="text-align:left;padding:0.4rem 0.55rem">Region</th>
              <th style="text-align:left;padding:0.4rem 0.55rem">Sub-Categories</th>
              <th>Works</th>
              <th>Cites Others</th>
              <th>Cited By</th>
            </tr>
          </thead>
          <tbody>
            ${filtered.map(a => `
              <tr class="clickable" data-open-author="${escapeHtml(a.author_id)}" style="cursor:pointer">
                <td style="text-align:left;padding:0.42rem 0.55rem;background:var(--panel);border-radius:5px">
                  <b style="color:${a.in_corpus ? "#fff" : "#ffd866"}">${escapeHtml(a.name)}</b>
                  ${!a.in_corpus ? `<span class="badge mystery" style="margin-left:0.3rem;font-size:0.65rem">Cited Authority</span>` : ""}
                </td>
                <td style="text-align:center;background:var(--panel);border-radius:5px;white-space:nowrap">${a.era_ce != null ? (a.era_ce < 0 ? `${Math.abs(a.era_ce)} BCE` : `${a.era_ce} CE`) : "—"}</td>
                <td style="text-align:left;padding:0.42rem 0.55rem;background:var(--panel);border-radius:5px;color:var(--muted)">${escapeHtml(a.region || "—")}</td>
                <td style="text-align:left;padding:0.42rem 0.55rem;background:var(--panel);border-radius:5px">${(a.disciplines || []).slice(0, 3).map(d => renderDisciplineBadge(d, true)).join(" ") || "—"}</td>
                <td style="text-align:center;background:var(--panel);border-radius:5px"><b>${a.doc_count}</b></td>
                <td style="text-align:center;background:var(--panel);border-radius:5px;color:#79c0ff">${a.cites_total ? `<b>${a.cites_total.toLocaleString()}</b> (${a.cites_authors})` : "—"}</td>
                <td style="text-align:center;background:var(--panel);border-radius:5px;color:#ffa657">${a.cited_by_total ? `<b>${a.cited_by_total.toLocaleString()}</b> (${a.cited_by_authors})` : "—"}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;

    const drawAuthGraph = (showAff) => {
      if (authorCy) { try { authorCy.destroy(); } catch {} authorCy = null; }
      const topCites = citeEdges.slice(0, 85);
      const topAff = showAff ? affEdges.slice(0, 45) : [];
      const activeIds = new Set();
      topCites.forEach(e => { activeIds.add(e.src_author_id); activeIds.add(e.dst_author_id); });
      topAff.forEach(e => { activeIds.add(e.author_a); activeIds.add(e.author_b); });
      const authMap = Object.fromEntries(authors.map(a => [a.author_id, a]));
      const maxC = Math.max(1, ...topCites.map(e => e.citations));

      const els = [];
      for (const id of activeIds) {
        const a = authMap[id];
        if (!a) continue;
        const dmeta = DISCIPLINE_META[a.primary_discipline] || { color: "#58a6ff" };
        els.push({
          data: {
            id: a.author_id,
            label: a.name.length > 24 ? a.name.slice(0, 22) + "…" : a.name,
            color: a.in_corpus ? dmeta.color : "#e3b341",
            shape: a.in_corpus ? "ellipse" : "diamond",
            size: Math.max(18, Math.min(48, 16 + Math.sqrt(a.cited_by_total + a.cites_total) * 1.1)),
          },
        });
      }
      topCites.forEach((e, i) => {
        els.push({
          data: {
            id: `cite_${i}`,
            source: e.src_author_id,
            target: e.dst_author_id,
            kind: "citation",
            edgeIdx: i,
            width: Math.max(1.2, Math.min(7, 1.2 + Math.sqrt(e.citations / maxC) * 5.5)),
            label: String(e.citations),
          },
        });
      });
      topAff.forEach((e, i) => {
        els.push({
          data: {
            id: `aff_${i}`,
            source: e.author_a,
            target: e.author_b,
            kind: "affinity",
            width: 1.3,
          },
        });
      });

      const cont = document.getElementById("authorCyContainer");
      if (!cont || !els.length) {
        if (cont) cont.innerHTML = `<div class="empty-state">No explicit author citations mined in this domain yet.</div>`;
        return;
      }
      authorCy = cytoscape({
        container: cont,
        elements: els,
        layout: { name: "cose", animate: false, nodeRepulsion: 12000, idealEdgeLength: 130, padding: 28 },
        style: [
          {
            selector: "node",
            style: {
              label: "data(label)",
              color: "#e6edf3",
              "font-size": 10.5,
              "text-valign": "bottom",
              "text-margin-y": 5,
              "text-outline-width": 2,
              "text-outline-color": "#090d14",
              "background-color": "data(color)",
              shape: "data(shape)",
              width: "data(size)",
              height: "data(size)",
              "border-width": 1.5,
              "border-color": "#ffffff44",
            },
          },
          {
            selector: "edge[kind='citation']",
            style: {
              width: "data(width)",
              "line-color": "#f0883eaa",
              "target-arrow-color": "#ffa657",
              "target-arrow-shape": "triangle",
              "curve-style": "bezier",
              "arrow-scale": 1.05,
            },
          },
          {
            selector: "edge[kind='affinity']",
            style: {
              width: 1.2,
              "line-color": "#58a6ff55",
              "line-style": "dashed",
              "curve-style": "bezier",
            },
          },
        ],
      });
      authorCy.on("tap", "node", (evt) => {
        activeAuthorId = evt.target.id();
        renderAuthorsCitationsTab(slot);
      });
      authorCy.on("tap", "edge[kind='citation']", (evt) => {
        const ce = topCites[evt.target.data("edgeIdx")];
        const insp = document.getElementById("authorEdgeInspector");
        if (!ce || !insp) return;
        insp.innerHTML = `
          <div style="background:#131b2b;border:1px solid #f0883e66;border-radius:7px;padding:0.55rem 0.75rem">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.35rem">
              <b style="color:#ffa657">📜 ${escapeHtml(ce.src_name)} → cites → ${escapeHtml(ce.dst_name)} (${ce.citations.toLocaleString()} mentions across ${ce.citing_docs} work${ce.citing_docs > 1 ? "s" : ""})</b>
              <div style="display:flex;gap:0.3rem">
                <button class="btn" data-edge-auth="${escapeHtml(ce.src_author_id)}" style="padding:0.1rem 0.45rem;font-size:0.7rem">Open ${escapeHtml(ce.src_name)}</button>
                <button class="btn" data-edge-auth="${escapeHtml(ce.dst_author_id)}" style="padding:0.1rem 0.45rem;font-size:0.7rem">Open ${escapeHtml(ce.dst_name)}</button>
              </div>
            </div>
            ${(ce.samples || []).map(sm => `
              <div style="margin-top:0.35rem;padding:0.38rem 0.5rem;background:#0a0f18;border-radius:5px;border:1px solid var(--border)">
                <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.71rem;color:var(--muted);margin-bottom:0.2rem">
                  <span><b>${escapeHtml(sm.doc_id)}</b> · Passage #${sm.seq_idx + 1}</span>
                  <button class="btn" data-cite-doc="${escapeHtml(sm.doc_id)}" data-cite-seq="${sm.seq_idx}" style="padding:0.08rem 0.45rem;font-size:0.69rem;border-color:#3fb95066;color:#7ee787">📖 Open Passage</button>
                </div>
                <div class="${isRtl ? "ar" : ""}" style="font-size:${isRtl ? "0.95rem" : "0.78rem"};color:#dbe6f5">…${escapeHtml(sm.snippet).replace(escapeHtml(sm.matched), `<mark>${escapeHtml(sm.matched)}</mark>`)}…</div>
              </div>
            `).join("")}
          </div>
        `;
        insp.querySelectorAll("[data-edge-auth]").forEach(b => b.addEventListener("click", () => { activeAuthorId = b.dataset.edgeAuth; renderAuthorsCitationsTab(slot); }));
        insp.querySelectorAll("[data-cite-doc]").forEach(b => b.addEventListener("click", () => openManuscriptAtPassage(b.dataset.citeDoc, Number(b.dataset.citeSeq))));
      });
    };

    drawAuthGraph(false);
    document.getElementById("authShowAffCb").addEventListener("change", (e) => drawAuthGraph(e.target.checked));
    document.getElementById("authorSearchIn").addEventListener("input", (e) => { authorSearch = e.target.value; renderAuthorsCitationsTab(slot); });
    slot.querySelectorAll("[data-open-author]").forEach(tr => {
      tr.addEventListener("click", () => { activeAuthorId = tr.dataset.openAuthor; renderAuthorsCitationsTab(slot); });
    });
  } catch (err) {
    slot.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load Author Citation Network: ${escapeHtml(err.message)}</div>`;
  }
}

async function renderSingleAuthorProfile(slot, authorId) {
  slot.innerHTML = `<div class="empty-state">Loading author profile &amp; citation evidence...</div>`;
  try {
    const prof = await fetchJSON(`/api/authors/detail?domain=${encodeURIComponent(activeDomain)}&author_id=${encodeURIComponent(authorId)}`);
    const a = prof.author;
    const isRtl = activeDomain === "arabic_premodern";
    const renderCiteList = (edges, dir) => edges.length ? edges.map(e => `
      <div class="occ-card" style="margin:0 0 0.45rem">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
          <span class="clickable" data-prof-auth="${escapeHtml(dir === "out" ? e.dst_author_id : e.src_author_id)}" style="color:${dir === "out" ? "#ffa657" : "#79c0ff"};font-weight:700;cursor:pointer;text-decoration:underline">
            ${escapeHtml(dir === "out" ? e.dst_name : e.src_name)}
          </span>
          <span class="badge independent">${e.citations.toLocaleString()} mentions · ${e.citing_docs} work${e.citing_docs > 1 ? "s" : ""}</span>
        </div>
        ${(e.samples || []).slice(0, 2).map(sm => `
          <div style="margin-top:0.35rem;padding:0.32rem 0.48rem;background:#0a0f18;border-radius:5px;border:1px solid var(--border)">
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.7rem;color:var(--muted);margin-bottom:0.15rem">
              <span>${escapeHtml(sm.doc_id)} · Passage #${sm.seq_idx + 1}</span>
              <button class="btn" data-prof-doc="${escapeHtml(sm.doc_id)}" data-prof-seq="${sm.seq_idx}" style="padding:0.07rem 0.4rem;font-size:0.68rem;border-color:#3fb95066;color:#7ee787">📖 Open Passage</button>
            </div>
            <div class="${isRtl ? "ar" : ""}" style="font-size:${isRtl ? "0.92rem" : "0.77rem"};color:#dbe6f5">…${escapeHtml(sm.snippet).replace(escapeHtml(sm.matched), `<mark>${escapeHtml(sm.matched)}</mark>`)}…</div>
          </div>
        `).join("")}
      </div>
    `).join("") : `<div style="font-size:0.78rem;color:var(--muted);padding:0.4rem">None mined in this domain.</div>`;

    slot.innerHTML = `
      <div style="margin-bottom:0.65rem"><button class="btn" id="authBackBtn">← All Authors &amp; Citation Graph</button></div>
      <div class="digest-banner" style="margin-bottom:0.75rem">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.6rem;flex-wrap:wrap">
          <div>
            <b style="font-size:1.1rem;color:#fff">${escapeHtml(a.name)}</b>
            ${!a.in_corpus ? `<span class="badge mystery" style="margin-left:0.4rem">External Cited Authority</span>` : ""}
            <div style="font-size:0.78rem;color:var(--muted);margin-top:0.2rem">
              Era: <b>${a.era_ce != null ? (a.era_ce < 0 ? `${Math.abs(a.era_ce)} BCE` : `${a.era_ce} CE`) : "—"}</b> · Region: <b>${escapeHtml(a.region || "—")}</b> · Works in DB: <b>${a.doc_count}</b> (${Number(a.token_count || 0).toLocaleString()} tokens)
            </div>
            <div style="margin-top:0.35rem;display:flex;gap:0.3rem;flex-wrap:wrap">${(a.disciplines || []).map(d => renderDisciplineBadge(d, false)).join("")}</div>
          </div>
          <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
            <span class="chip" style="border-color:#79c0ff66">Cites: <b>${a.cites_total.toLocaleString()}</b> (${a.cites_authors} authors)</span>
            <span class="chip" style="border-color:#f0883e66">Cited by: <b>${a.cited_by_total.toLocaleString()}</b> (${a.cited_by_authors} authors)</span>
          </div>
        </div>
      </div>

      ${(a.works || []).length ? `
        <div class="section-title">📚 Works in Rediscover (${a.works.length})</div>
        <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:0.45rem;margin-bottom:0.85rem">
          ${a.works.map(w => `
            <div class="occ-card" style="margin:0;display:flex;justify-content:space-between;align-items:center;gap:0.45rem">
              <div style="min-width:0">
                <div style="font-weight:700;color:#fff;font-size:0.82rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${escapeHtml(w.title)}">${escapeHtml(w.title)}</div>
                <div style="font-size:0.7rem;color:var(--muted)">${escapeHtml(w.doc_id)} · ${Number(w.token_count || 0).toLocaleString()} tok · ${renderDisciplineBadge(w.discipline, true)}</div>
              </div>
              <button class="btn primary" data-prof-read="${escapeHtml(w.doc_id)}" style="padding:0.14rem 0.45rem;font-size:0.7rem;flex-shrink:0">📖 Read</button>
            </div>
          `).join("")}
        </div>
      ` : ""}

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.8rem">
        <div>
          <div class="section-title">↗ Authorities Cited by ${escapeHtml(a.name)} (${(prof.cites || []).length})</div>
          ${renderCiteList(prof.cites || [], "out")}
        </div>
        <div>
          <div class="section-title">↙ Later Authors Citing ${escapeHtml(a.name)} (${(prof.cited_by || []).length})</div>
          ${renderCiteList(prof.cited_by || [], "in")}
        </div>
      </div>

      ${(prof.vocabulary_peers || []).length ? `
        <div class="section-title" style="margin-top:0.8rem">🔗 Closest Shared Rare-Vocabulary Peers</div>
        <div class="chips">${prof.vocabulary_peers.map(p => `<span class="chip clickable" data-prof-auth="${escapeHtml(p.author_id)}">${escapeHtml(p.name)} <small>(${p.shared_clusters} shared terms)</small></span>`).join("")}</div>
      ` : ""}
    `;

    document.getElementById("authBackBtn").addEventListener("click", () => { activeAuthorId = null; renderAuthorsCitationsTab(slot); });
    slot.querySelectorAll("[data-prof-auth]").forEach(el => el.addEventListener("click", () => { activeAuthorId = el.dataset.profAuth; renderAuthorsCitationsTab(slot); }));
    slot.querySelectorAll("[data-prof-read]").forEach(el => el.addEventListener("click", () => openManuscriptWorkbench(el.dataset.profRead, "read")));
    slot.querySelectorAll("[data-prof-doc]").forEach(el => el.addEventListener("click", () => openManuscriptAtPassage(el.dataset.profDoc, Number(el.dataset.profSeq))));
  } catch (err) {
    slot.innerHTML = `<div class="empty-state" style="color:var(--red)">${escapeHtml(err.message)}</div>`;
  }
}

async function renderWorkbenchCardsTab(slot) {
  slot.innerHTML = `<div class="empty-state">Loading manuscripts &amp; completion progress for ${escapeHtml(activeDomain)}...</div>`;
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

    slot.innerHTML = `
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
        <span class="chip"><b>${data.total_manuscripts}</b> shown · <b style="color:#7ee787">${data.completed_manuscripts}</b> 100%</span>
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
    `;

    document.getElementById("msScopeSel").addEventListener("change", (e) => { msScope = e.target.value; renderWorkbenchCardsTab(slot); });
    document.getElementById("msDiscSel").addEventListener("change", (e) => { msDiscipline = e.target.value; renderWorkbenchCardsTab(slot); });
    document.getElementById("msSortSel").addEventListener("change", (e) => { msSort = e.target.value; renderWorkbenchCardsTab(slot); });
    let tmr = null;
    document.getElementById("msSearchIn").addEventListener("input", (e) => {
      msSearch = e.target.value;
      clearTimeout(tmr);
      tmr = setTimeout(() => renderWorkbenchCardsTab(slot), 220);
    });
    slot.querySelectorAll("[data-open-ms]").forEach(card => {
      card.addEventListener("click", () => {
        activeManuscriptId = card.dataset.openMs;
        msDetailTab = "open";
        renderManuscriptsView();
      });
    });
  } catch (err) {
    slot.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load manuscripts: ${escapeHtml(err.message)}</div>`;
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
    if (msHighlightSeqIdx != null) {
      const hlCard = document.getElementById(`rdCard_${msHighlightSeqIdx}`);
      if (hlCard) {
        hlCard.style.borderColor = "#ffd866";
        hlCard.style.boxShadow = "0 0 0 2px #ffd86644";
        setTimeout(() => hlCard.scrollIntoView({ behavior: "smooth", block: "center" }), 60);
      }
      msHighlightSeqIdx = null;
    }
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
