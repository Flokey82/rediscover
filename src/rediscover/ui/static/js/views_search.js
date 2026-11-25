function renderSearchView() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  const examples = activeDomain === "greek_ancient"
    ? ["apsinthion", "agarikon", "skammonia", "melanthion", "theriake"]
    : (activeDomain === "latin_medieval"
        ? ["absinthium", "cadmia", "acacia", "piper", "melle"]
        : ["eye drops for cataracts", "cough syrup", "wormwood", "saffron", "headache"]);
  pane.innerHTML = `
    <div style="max-width:900px;margin:0 auto">
      <h2 style="margin:0 0 0.35rem;font-size:1.05rem">In-Page Semantic &amp; Full-Text Search (${escapeHtml(activeDomain)})</h2>
      <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.7rem">
        Search passages and rare-word clusters in plain English or original script. Results open directly below and link straight into the Dossier Drawer.
      </div>
      <div style="display:flex;gap:0.45rem;margin-bottom:0.55rem">
        <input id="inPageSearchInput" placeholder="Type a symptom, ingredient, recipe, or original-script term and press Enter..." style="font-size:0.9rem;padding:0.5rem 0.7rem" />
        <button class="btn primary" id="inPageSearchBtn" style="padding:0.45rem 1rem">Search</button>
      </div>
      <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-bottom:0.9rem;align-items:center">
        <span style="font-size:0.72rem;color:var(--muted)">Try:</span>
        ${examples.map(ex => `<button class="preset-pill" data-ex-q="${escapeHtml(ex)}">${escapeHtml(ex)}</button>`).join("")}
      </div>
      <div id="inPageSearchResults" class="empty-state">Enter a query above or click any example pill to search across ${escapeHtml(activeDomain)}.</div>
    </div>
  `;
  const runInPage = async (q) => {
    const query = (q || "").trim();
    if (query.length < 2) return;
    document.getElementById("inPageSearchInput").value = query;
    const slot = document.getElementById("inPageSearchResults");
    slot.innerHTML = `<div class="empty-state">Searching ${escapeHtml(activeDomain)} for "${escapeHtml(query)}"...</div>`;
    try {
      const data = await fetchJSON(`/api/search/semantic?domain=${encodeURIComponent(activeDomain)}&q=${encodeURIComponent(query)}&limit=25`);
      const hits = data.passages || [];
      const clHits = data.matching_clusters || [];
      const isRtl = activeDomain === "arabic_premodern";
      const clHtml = clHits.length
        ? `<div class="section-title">Matching Lexicon Clusters (${clHits.length})</div><div class="chips" style="margin-bottom:0.8rem">${clHits.map(c => {
            termTooltipRegistry[String(c.cluster_id)] = c;
            return `<span class="chip clickable" data-xlink="${c.cluster_id}">${escapeHtml(c.english_gloss || c.romanized)} · <span class="${isRtl ? 'ar' : ''}">${escapeHtml(c.canonical_form)}</span> <small>(${c.doc_count}d)</small></span>`;
          }).join("")}</div>`
        : "";
      slot.innerHTML = `
        ${clHtml}
        <div class="section-title">Ranked Passages (${hits.length}${data.reranked_with_bge ? " · BGE-Reranked" : ""})</div>
        ${hits.length ? hits.map((h, i) => `
          <div class="occ-card">
            <div class="occ-meta">
              <span><b>${escapeHtml(h.doc_id)}</b> (${formatDomainYear(h.date_ah, activeDomain)})${h.relevance_score != null ? ` · <b style="color:var(--green)">rel ${h.relevance_score}</b>` : ""}</span>
              <button class="btn" data-ips-idx="${i}" style="padding:0.12rem 0.5rem;font-size:0.7rem">Translate</button>
            </div>
            <div id="ipsSlot_${i}"></div>
            <div class="occ-text ${isRtl ? 'ar' : ''}">${h.snippet}</div>
          </div>
        `).join("") : `<div class="empty-state">No passages matched "${escapeHtml(query)}".</div>`}
      `;
      bindCrosslinks(slot);
      slot.querySelectorAll("[data-ips-idx]").forEach(btn => {
        btn.addEventListener("click", async () => {
          const idx = Number(btn.dataset.ipsIdx);
          const raw = hits[idx].snippet.replace(/<\/?mark>/g, "");
          btn.disabled = true;
          btn.textContent = "...";
          try {
            const model = document.getElementById("modelSelect").value || null;
            const res = await fetchJSON("/api/translate", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                arabic_text: raw,
                target_term: query,
                model,
                passage_id: hits[idx].passage_id,
                domain: activeDomain,
              }),
            });
            registerTooltipTerms(res.crosslink_terms);
            const target = document.getElementById(`ipsSlot_${idx}`);
            target.innerHTML = `<div class="occ-en">${renderLinkedEnglish(res.english, res.english_links)}</div>`;
            bindCrosslinks(target);
            btn.remove();
          } catch {
            btn.disabled = false;
            btn.textContent = "Retry";
          }
        });
      });
    } catch (err) {
      slot.innerHTML = `<div style="color:var(--red)">Search failed: ${escapeHtml(err.message)}</div>`;
    }
  };
  document.getElementById("inPageSearchBtn").addEventListener("click", () => runInPage(document.getElementById("inPageSearchInput").value));
  document.getElementById("inPageSearchInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runInPage(e.target.value);
  });
  pane.querySelectorAll("[data-ex-q]").forEach(b => b.addEventListener("click", () => runInPage(b.dataset.exQ)));
  document.getElementById("inPageSearchInput").focus();
}

function switchView(view) {
  currentView = view;
  syncUrlHash();
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.view === view));
  const slider = document.getElementById("edgeThreshold");
  const label = document.getElementById("toolbarLabel");
  if (view === "map") {
    renderTradeRouteMap(selectedClusterId);
    return;
  }
  if (view === "pharma") {
    renderPharmacologyMatrix();
    return;
  }
  if (view === "xcult") {
    renderCrossCulturalView();
    return;
  }
  if (view === "triage") {
    renderRapidTriage();
    return;
  }
  if (view === "audit") {
    renderOcrAudit();
    return;
  }
  if (view === "sifter") {
    renderSifterView();
    return;
  }
  if (view === "mission") {
    renderMissionControl();
    return;
  }
  if (view === "timeline") {
    renderTimelineView();
    return;
  }
  if (view === "manuscripts") {
    renderManuscriptsView();
    return;
  }
  if (view === "search") {
    renderSearchView();
    return;
  }
  if (view === "bridges") {
    renderCategoryBridgesView();
    return;
  }
  document.getElementById("mapPane").style.display = "none";
  document.getElementById("cy").style.display = "block";
  document.getElementById("graphToolbar").style.display = "flex";
  const textControls = document.getElementById("textGraphControls");
  const statusPill = document.getElementById("graphStatusPill");
  if (view === "texts") {
    textControls.style.display = "flex";
    syncTextToolbarMode();
    renderTextNetwork();
  } else if (view === "guilds") {
    textControls.style.display = "none";
    statusPill.style.display = "none";
    label.textContent = "Min co-occurring docs:";
    slider.min = 2; slider.max = 12; slider.value = 2;
    document.getElementById("thresholdVal").textContent = "2";
    renderGuildNetwork();
  }
}
