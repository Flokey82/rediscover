async function renderMissionControl() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";

  pane.innerHTML = `
    <div style="margin-bottom:0.9rem">
      <b style="font-size:1.08rem;color:#fff">Mission Control · Autonomous Researcher, Real-Time Queue &amp; FAIR Publisher</b>
      <div style="color:var(--muted);font-size:0.8rem;margin-top:0.2rem">
        Watch OCR, dictionary cross-checks, autonomous investigations, and FAIR scientific exports execute in real time via SSE.
      </div>
    </div>

    <div class="section-title">1. Official Dictionary Cross-Check (Kitāb al-ʿAyn · Dozy Supplément · Arabic Wiktionary)</div>
    <div id="dictStatusSummary" class="chips" style="margin-bottom:0.55rem">Loading dictionary status...</div>
    <div style="display:flex;gap:0.45rem;flex-wrap:wrap;margin-bottom:1.1rem">
      <button class="btn" id="syncDictBtn">Re-Sync Dictionaries Against All Clusters</button>
      <button class="btn" id="filterUnattBtn">Show ★ Not in Official Dictionaries in Sidebar</button>
      <button class="btn" id="seedUnattBtn">Queue Top 8 Unattested Clusters for Lemonade</button>
    </div>

    <div class="section-title">2. Live Processing Queue (Real-Time SSE)</div>
    <div id="liveJobsSlot" style="margin-bottom:0.85rem">Connecting to live queue...</div>

    <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin-bottom:1.1rem">
      <div class="occ-card">
        <div style="font-weight:700;color:#fff;margin-bottom:0.45rem">3. Autonomous Philological Researcher</div>
        <div style="font-size:0.77rem;color:var(--muted);margin-bottom:0.55rem">
          Automatically finds unattested dictionary terms, unrecorded variants, and 3-way dataset bridges, then produces a verifiable Lab Report separating <b>Primary Witness Evidence</b> from <b>AI Working Hypotheses</b>.
        </div>
        <div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.6rem">
          <button class="btn" id="proposePlanBtn">Propose Research Plan</button>
          <button class="btn primary" id="runPlanLlmBtn">Run Plan w/ Lemonade</button>
          <button class="btn" id="runPlanFastBtn">Run Evidence-Only (Instant)</button>
        </div>
        <div id="proposedPlanSlot" style="font-size:0.78rem;color:var(--muted)">Click "Propose Research Plan" to inspect the Auto-Researcher's next targets.</div>
      </div>

      <div class="occ-card">
        <div style="font-weight:700;color:#fff;margin-bottom:0.45rem">4. Queue IIIF Manuscript Download &amp; Kraken OCR</div>
        <div style="font-size:0.77rem;color:var(--muted);margin-bottom:0.45rem">
          Paste any open Wellcome Collection, QDL, or Cambridge CUDL IIIF manifest URL to queue folio downloads.
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.35rem;margin-bottom:0.45rem">
          <input id="iiifUrlInput" placeholder="IIIF Manifest URL (e.g. Wellcome f6bhehmh)" value="https://iiif.wellcomecollection.org/presentation/h2c9cn98" style="grid-column:span 2" />
          <input id="iiifNameInput" placeholder="Folder / Doc ID" value="wellcome_ms_arabic_47" />
          <input id="iiifPagesInput" placeholder="Start,Max (e.g. 6,2)" value="6,2" />
        </div>
        <div style="display:flex;gap:0.4rem;flex-wrap:wrap">
          <button class="btn" id="queueIiifBtn">Queue IIIF Download</button>
          <button class="btn" id="queueKrakenBtn">Queue Kraken WSL2 OCR</button>
        </div>
      </div>
    </div>

    <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem">
      <div>
        <div class="section-title">Saved Autonomous Lab Reports</div>
        <div id="reportsListSlot" class="timeline" style="max-height:240px">Loading reports...</div>
      </div>
      <div>
        <div class="section-title" style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
          <span>5. FAIR Scientific Release &amp; GitHub Pages Site</span>
          <div style="display:flex;gap:0.35rem">
            <button class="btn primary" id="runFairExportBtn" style="font-size:0.72rem;padding:0.18rem 0.55rem">Export FAIR Bundle</button>
            <button class="btn" id="publishSiteBtn" style="font-size:0.72rem;padding:0.18rem 0.55rem;border-color:#3fb95088;color:#7ee787">Publish Static Site</button>
          </div>
        </div>
        <div style="font-size:0.75rem;color:var(--muted);margin-bottom:0.45rem">
          Exports <b>CSV + CLDF + TEI Lex-0 XML + OntoLex-Lemon JSON-LD + corpus_lock.json + DATA_CARD.md + CITATION.cff</b> with CC-BY 4.0 provenance firewall.
        </div>
        <div id="exportsListSlot" class="timeline" style="max-height:200px">Loading exports...</div>
      </div>
    </div>
  `;

  ensureJobsStream();
  const initialJobs = await fetchJSON("/api/jobs?limit=25");
  initialJobs.forEach(j => { liveJobsMap[j.job_id] = j; });
  updateLiveJobsPane();
  refreshMissionSecondary();

  document.getElementById("syncDictBtn").addEventListener("click", async () => {
    await fetchJSON(`/api/dictionaries/sync?domain=${encodeURIComponent(activeDomain)}`, { method: "POST" });
  });
  document.getElementById("filterUnattBtn").addEventListener("click", () => {
    document.getElementById("dictFilter").value = "unattested";
    document.getElementById("docRange").value = "2-999";
    loadClusters();
  });
  document.getElementById("seedUnattBtn").addEventListener("click", async () => {
    const model = document.getElementById("modelSelect").value || null;
    await fetchJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: activeDomain,
        job_type: "analyze_batch",
        title: "Analyze Top 8 Unattested Clusters (Lemonade)",
        payload: { limit: 8, dict_status: "unattested", model },
      }),
    });
  });

  document.getElementById("proposePlanBtn").addEventListener("click", async () => {
    const slot = document.getElementById("proposedPlanSlot");
    slot.innerHTML = "Scanning graph for unlexicalized terms, variants &amp; bridges...";
    lastProposedPlan = await fetchJSON(`/api/research/plan?domain=${encodeURIComponent(activeDomain)}&max_targets=6`);
    slot.innerHTML = `
      <div style="color:var(--green);margin-bottom:0.3rem"><b>Plan ${escapeHtml(lastProposedPlan.plan_id)}</b> (${lastProposedPlan.target_count} high-signal targets):</div>
      ${(lastProposedPlan.targets || []).map(t => `
        <div style="margin:0.2rem 0;padding:0.25rem 0.4rem;background:var(--panel);border-radius:5px">
          <b>${escapeHtml(t.romanized)}</b> (<span class="ar">${escapeHtml(t.canonical_form)}</span>) · <span class="badge mystery">${escapeHtml(t.stream)}</span>
          <div style="font-size:0.72rem;color:var(--muted)">${escapeHtml(t.rationale)}</div>
        </div>
      `).join("")}
    `;
  });

  async function launchResearch(runLlm) {
    const model = document.getElementById("modelSelect").value || null;
    await fetchJSON("/api/research/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: activeDomain,
        plan: lastProposedPlan,
        max_targets: 6,
        model,
        run_llm: runLlm,
      }),
    });
  }
  document.getElementById("runPlanLlmBtn").addEventListener("click", () => launchResearch(true));
  document.getElementById("runPlanFastBtn").addEventListener("click", () => launchResearch(false));

  document.getElementById("queueIiifBtn").addEventListener("click", async () => {
    const url = document.getElementById("iiifUrlInput").value.trim();
    const name = document.getElementById("iiifNameInput").value.trim() || "iiif_batch";
    const [sp, mp] = (document.getElementById("iiifPagesInput").value || "6,2").split(",").map(x => Number(x.trim()) || 2);
    await fetchJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: activeDomain,
        job_type: "fetch_iiif",
        title: `IIIF Download: ${name} (${mp} folios from p.${sp})`,
        payload: { manifest_url: url, name, start_page: sp, max_pages: mp, width: 1600 },
      }),
    });
  });

  document.getElementById("queueKrakenBtn").addEventListener("click", async () => {
    const name = document.getElementById("iiifNameInput").value.trim() || "wellcome_ms_arabic_9";
    await fetchJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: activeDomain,
        job_type: "ocr_kraken",
        title: `Kraken WSL2 HTR: ${name}`,
        payload: { images_dir: `data/scans/${name}`, doc_id: name, title: name },
      }),
    });
  });

  document.getElementById("runFairExportBtn").addEventListener("click", async () => {
    await fetchJSON("/api/export/fair", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ domain: activeDomain, version: "0.1.0", max_tei_entries: 500 }),
    });
  });
  document.getElementById("publishSiteBtn").addEventListener("click", async () => {
    await fetchJSON(`/api/site/publish?domain=${encodeURIComponent(activeDomain)}`, { method: "POST" });
  });
}
