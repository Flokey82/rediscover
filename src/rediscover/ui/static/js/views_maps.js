async function renderTradeRouteMap(clusterId = null) {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `<div class="empty-state">Loading Century × Region trade-route corridor...</div>`;

  const url = `/api/spatiotemporal?domain=${encodeURIComponent(activeDomain)}` +
    (clusterId ? `&cluster_id=${clusterId}` : "");
  const data = await fetchJSON(url);

  const cellMap = {};
  for (const c of data.cells) cellMap[`${c.century_ord}__${c.region}`] = c;
  const maxD = Math.max(1, data.max_cell_docs);

  const head = `<tr><th class="cent-col">Century (West → East)</th>${data.regions.map(r => `<th>${escapeHtml(r)}</th>`).join("")}</tr>`;
  const rows = data.centuries.map(cent => {
    const tds = data.regions.map(reg => {
      const cell = cellMap[`${cent.ord}__${reg}`] || { doc_count: 0, occ_count: 0, sample_docs: [] };
      const ratio = cell.doc_count / maxD;
      const bg = cell.doc_count === 0
        ? "#101622"
        : (clusterId
            ? `rgba(240, 136, 62, ${0.18 + ratio * 0.72})`
            : `rgba(88, 166, 255, ${0.14 + ratio * 0.72})`);
      const title = cell.sample_docs.length ? cell.sample_docs.join(", ") : "No attestations";
      return `<td class="hm-cell" style="background:${bg}" title="${escapeHtml(title)}">` +
        (cell.doc_count > 0
          ? `<div class="cnt">${cell.doc_count}</div><div class="sub">${clusterId ? cell.occ_count + " hits" : "docs"}</div>`
          : `<div style="color:#303d54">·</div>`) +
        `</td>`;
    }).join("");
    return `<tr><th class="cent-col">${escapeHtml(cent.label)}</th>${tds}</tr>`;
  }).join("");

  const banner = data.cluster
    ? `<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.85rem">
         <div>
           <b style="font-size:1.05rem;color:#fff">Migration Path: ${escapeHtml(data.cluster.english_gloss || data.cluster.romanized)}</b>
           <span class="ar" style="margin-left:0.5rem;font-size:1.15rem;color:var(--orange)">${escapeHtml(data.cluster.canonical_form)}</span>
           <span style="color:var(--muted);font-size:0.8rem;margin-left:0.5rem">(${data.cluster.doc_count} manuscripts)</span>
         </div>
         <button class="btn" id="clearMapCluster">Show Whole Corpus</button>
       </div>`
    : `<div style="margin-bottom:0.85rem">
         <b style="font-size:1.05rem;color:#fff">Corpus Spatiotemporal Distribution (West → East Corridor)</b>
         <div style="color:var(--muted);font-size:0.8rem;margin-top:0.2rem">Click any cluster on the left (or below) to trace its chronological &amp; geographic migration across al-Andalus, Maghrib, Cairo Genizah, Levant, Iraq, Yemen, and Persia.</div>
       </div>`;

  let extraHtml = "";
  if (data.cluster && data.migration_stops.length) {
    extraHtml = `
      <div class="section-title" style="margin-top:1rem">Chronological Attestation Trail</div>
      <div class="timeline">
        ${data.migration_stops.slice(0, 20).map(s => `
          <div class="tl-row">
            <span><b>${s.date_ah ? s.date_ah + " AH" : "undated"}</b> · <span style="color:var(--orange)">${escapeHtml(s.region)}</span> · ${escapeHtml(s.doc_id)}</span>
            <span><span class="ar">${escapeHtml(s.surface_form)}</span> (${s.occurrences}×)</span>
          </div>
        `).join("")}
      </div>
    `;
  } else if (!data.cluster) {
    (data.trade_route_travelers || []).concat(data.regional_exclusives || []).forEach(t => {
      termTooltipRegistry[String(t.cluster_id)] = t;
    });
    extraHtml = `
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin-top:1.1rem">
        <div>
          <div class="section-title">Wide Trade-Route Travelers (&ge; 4 Regions)</div>
          <div class="chips">
            ${(data.trade_route_travelers || []).map(t => `<span class="chip clickable" style="border-color:var(--accent)" data-xlink="${t.cluster_id}">${escapeHtml(t.english_gloss || t.romanized)} <small>(${t.region_count} reg / ${t.doc_count}d)</small></span>`).join("")}
          </div>
        </div>
        <div>
          <div class="section-title">Regional Exclusives (1 Region Only, &ge; 3 Docs)</div>
          <div class="chips">
            ${(data.regional_exclusives || []).map(t => `<span class="chip clickable" style="border-color:var(--gold)" data-xlink="${t.cluster_id}">${escapeHtml(t.english_gloss || t.romanized)} <small>(${escapeHtml(t.regions[0])}, ${t.doc_count}d)</small></span>`).join("")}
          </div>
        </div>
      </div>
    `;
  }

  const GEO_COORDS = {
    "al-Andalus": { x: 95, y: 175, hub: "Córdoba / Seville" },
    "Maghrib & Sicily": { x: 240, y: 205, hub: "Kairouan / Palermo" },
    "Egypt & Genizah": { x: 420, y: 245, hub: "Fustat / Cairo" },
    "Levant / Syria": { x: 490, y: 185, hub: "Damascus / Aleppo" },
    "Iraq": { x: 575, y: 210, hub: "Baghdad / Mosul" },
    "Yemen & Red Sea": { x: 550, y: 340, hub: "Aden / Zabid" },
    "Persia & Central Asia": { x: 745, y: 155, hub: "Rayy / Samarkand / Ghazna" },
  };
  const GEO_ROUTES = [
    ["al-Andalus", "Maghrib & Sicily"],
    ["Maghrib & Sicily", "Egypt & Genizah"],
    ["Egypt & Genizah", "Levant / Syria"],
    ["Levant / Syria", "Iraq"],
    ["Egypt & Genizah", "Yemen & Red Sea"],
    ["Iraq", "Persia & Central Asia"],
    ["Levant / Syria", "Persia & Central Asia"],
  ];

  const datedCents = data.centuries.filter(c => c.ord !== 99);
  const geoCardHtml = `
    <div class="occ-card" style="margin-bottom:0.9rem;background:#0f1520">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.5rem">
        <b style="color:#fff;font-size:0.9rem">Interactive Silk-Road &amp; Mediterranean Diffusion Map</b>
        <div style="display:flex;align-items:center;gap:0.5rem;font-size:0.78rem">
          <span style="color:var(--muted)">Century Scrubber:</span>
          <input id="geoCenturySlider" type="range" min="0" max="${datedCents.length}" value="0" style="width:160px" />
          <b id="geoCenturyLabel" style="color:var(--orange);min-width:170px">All Centuries (Cumulative)</b>
        </div>
      </div>
      <div id="geoSvgWrap"></div>
    </div>
  `;

  pane.innerHTML = `${banner}${geoCardHtml}<table class="hm-table"><thead>${head}</thead><tbody>${rows}</tbody></table>${extraHtml}`;
  bindCrosslinks(pane);

  function drawGeoSvg(centIdx) {
    const regDocs = {};
    const regOccs = {};
    const selectedCent = centIdx === 0 ? null : datedCents[centIdx - 1];
    data.cells.forEach(c => {
      if (selectedCent && c.century_ord > selectedCent.ord) return;
      regDocs[c.region] = (regDocs[c.region] || 0) + c.doc_count;
      regOccs[c.region] = (regOccs[c.region] || 0) + c.occ_count;
    });
    const maxR = Math.max(1, ...Object.values(regDocs));
    const lines = GEO_ROUTES.map(([a, b]) => {
      const ca = GEO_COORDS[a], cb = GEO_COORDS[b];
      const active = (regDocs[a] || 0) > 0 && (regDocs[b] || 0) > 0;
      const midX = (ca.x + cb.x) / 2, midY = (ca.y + cb.y) / 2 - 22;
      return `<path d="M ${ca.x} ${ca.y} Q ${midX} ${midY} ${cb.x} ${cb.y}" fill="none" stroke="${active ? '#58a6ff99' : '#26314588'}" stroke-width="${active ? 2.8 : 1.5}" stroke-dasharray="${active ? 'none' : '5,5'}"/>`;
    }).join("");
    const nodes = Object.entries(GEO_COORDS).map(([reg, pt]) => {
      const dcnt = regDocs[reg] || 0;
      const rad = dcnt ? (13 + Math.round(Math.sqrt(dcnt / maxR) * 24)) : 9;
      const fill = dcnt ? (data.cluster ? "#f0883ebb" : "#1f6febbb") : "#1b2434";
      const stroke = dcnt ? (data.cluster ? "#ffb570" : "#58a6ff") : "#3b4963";
      return `
        <g>
          <circle cx="${pt.x}" cy="${pt.y}" r="${rad}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>
          <text x="${pt.x}" y="${pt.y + 4}" text-anchor="middle" fill="#fff" font-size="11" font-weight="700">${dcnt || "·"}</text>
          <text x="${pt.x}" y="${pt.y + rad + 14}" text-anchor="middle" fill="#e6edf5" font-size="11" font-weight="700">${escapeHtml(reg)}</text>
          <text x="${pt.x}" y="${pt.y + rad + 26}" text-anchor="middle" fill="#8b9bb4" font-size="9.5">${escapeHtml(pt.hub)}</text>
        </g>
      `;
    }).join("");
    document.getElementById("geoSvgWrap").innerHTML = `
      <svg viewBox="0 0 860 395" style="width:100%;max-height:360px;background:radial-gradient(circle at 50% 45%,#121c2d,#090d14);border-radius:8px;border:1px solid var(--border)">
        <text x="16" y="22" fill="#526582" font-size="10" font-weight="600">WEST (MEDITERRANEAN)</text>
        <text x="720" y="22" fill="#526582" font-size="10" font-weight="600">EAST (SILK ROAD)</text>
        ${lines}
        ${nodes}
      </svg>
    `;
    document.getElementById("geoCenturyLabel").textContent = selectedCent ? `Up to ${selectedCent.label}` : "All Centuries (Cumulative)";
  }
  drawGeoSvg(0);
  const gSlider = document.getElementById("geoCenturySlider");
  if (gSlider) gSlider.addEventListener("input", (e) => drawGeoSvg(Number(e.target.value)));

  const clr = document.getElementById("clearMapCluster");
  if (clr) clr.addEventListener("click", () => renderTradeRouteMap(null));
}

async function renderPharmacologyMatrix(sourceType = "") {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `<div class="empty-state">Extracting Dosage Forms × Organ/Ailment Systems matrix...</div>`;

  const qs = new URLSearchParams({ domain: activeDomain });
  if (sourceType) qs.set("source_type", sourceType);
  const data = await fetchJSON(`/api/pharmacology/matrix?${qs}`);

  const cellMap = {};
  data.cells.forEach(c => { cellMap[`${c.form}||${c.ailment}`] = c.count; });
  const head = `<tr><th class="cent-col">Dosage / Culinary Form</th>${data.ailments.map(a => `<th>${escapeHtml(a.name)}<div style="font-size:0.65rem;font-weight:400">${a.count}</div></th>`).join("")}</tr>`;
  const rows = data.forms.map(f => {
    const tds = data.ailments.map(a => {
      const v = cellMap[`${f.name}||${a.name}`] || 0;
      const alpha = v ? (0.14 + 0.72 * Math.sqrt(v / Math.max(1, data.max_cell))).toFixed(2) : "0.02";
      return `<td class="hm-cell" style="background:rgba(63,185,80,${alpha})"><div class="cnt" style="font-size:0.84rem">${v || "·"}</div></td>`;
    }).join("");
    return `<tr><th class="cent-col">${escapeHtml(f.name)} <span style="color:var(--muted);font-weight:400">(${f.count})</span></th>${tds}</tr>`;
  }).join("");

  const topByAilHtml = Object.entries(data.top_terms_by_ailment || {}).map(([ail, terms]) => {
    terms.forEach(t => { termTooltipRegistry[String(t.cluster_id)] = t; });
    return `
      <div class="occ-card">
        <div style="font-weight:700;color:#fff;margin-bottom:0.35rem">${escapeHtml(ail)}</div>
        <div class="chips">${terms.map(t => `<span class="chip clickable" data-xlink="${t.cluster_id}">${escapeHtml(t.english_gloss || t.romanized)} <small>(${t.hits}×)</small></span>`).join("") || `<span style="color:var(--muted);font-size:0.75rem">—</span>`}</div>
      </div>
    `;
  }).join("");

  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.85rem;flex-wrap:wrap;gap:0.5rem">
      <div>
        <b style="font-size:1.05rem;color:#fff">Structured Pharmacology &amp; Dietetics Matrix</b>
        <div style="color:var(--muted);font-size:0.8rem">Dosage forms × target organs/ailments across ${data.passages_analyzed.toLocaleString()} passages</div>
      </div>
      <select id="pharmaSourceSel" style="width:220px">
        <option value="" ${!sourceType ? "selected" : ""}>All Datasets</option>
        <option value="openiti" ${sourceType === "openiti" ? "selected" : ""}>OpenITI Medicine &amp; Botany</option>
        <option value="cookbook_dietetics" ${sourceType === "cookbook_dietetics" ? "selected" : ""}>Cookbooks &amp; Dietetics</option>
        <option value="genizah_pgp" ${sourceType === "genizah_pgp" ? "selected" : ""}>Cairo Genizah (PGP)</option>
      </select>
    </div>
    <table class="hm-table"><thead>${head}</thead><tbody>${rows}</tbody></table>
    <div class="section-title" style="margin-top:1.1rem">Top Rare Substances Associated With Each Organ / Ailment System</div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.75rem">${topByAilHtml}</div>
  `;
  bindCrosslinks(pane);
  document.getElementById("pharmaSourceSel").addEventListener("change", (e) => renderPharmacologyMatrix(e.target.value));
}

let triageState = { queue: [], idx: 0, metrics: {} };

async function renderRapidTriage() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `<div class="empty-state">Loading Rapid Triage Gold-Standard Review Queue...</div>`;

  const res = await fetchJSON(`/api/triage/queue?domain=${encodeURIComponent(activeDomain)}&limit=25`);
  triageState = { queue: res.queue || [], idx: 0, metrics: res.metrics || {} };
  drawTriageCard();
}

function drawTriageCard() {
  const pane = document.getElementById("mapPane");
  const m = triageState.metrics || {};
  const headerHtml = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.9rem">
      <div>
        <b style="font-size:1.05rem;color:#fff">Rapid Triage &amp; Gold-Standard Benchmark Mode</b>
        <div style="color:var(--muted);font-size:0.8rem">Classify clusters quickly (keys: <b>1</b> Real Discovery · <b>2</b> Known Term · <b>3</b> OCR Noise · <b>4</b> Homograph · <b>S</b> Skip) to compute JOHD evaluation precision!</div>
      </div>
      <div class="chips">
        <span class="chip">Reviewed: <b>${m.total_reviewed || 0}</b></span>
        <span class="chip" style="border-color:var(--green)">Signal Precision: <b>${m.signal_precision_pct || 0}%</b></span>
        <span class="chip" style="border-color:var(--red)">OCR Noise Rate: <b>${m.ocr_noise_rate_pct || 0}%</b></span>
        <span class="chip" style="border-color:var(--accent)">Verified Dossiers: <b>${m.human_verified_dossiers || 0}</b></span>
      </div>
    </div>
  `;
  const item = triageState.queue[triageState.idx];
  if (!item) {
    pane.innerHTML = `${headerHtml}<div class="empty-state">Batch complete! <button class="btn primary" id="reloadTriageBtn">Load Next 25 Clusters</button></div>`;
    document.getElementById("reloadTriageBtn").addEventListener("click", renderRapidTriage);
    return;
  }
  const snips = (item.sample_snippets || []).map(s => `
    <div class="occ-card"><div class="occ-meta"><b>${escapeHtml(s.doc_id)}</b> (${s.date_ah ? s.date_ah + " AH" : "undated"})</div><div class="occ-text ar">${escapeHtml(s.snippet)}</div></div>
  `).join("");
  pane.innerHTML = `
    ${headerHtml}
    <div class="occ-card" style="max-width:820px;margin:0 auto;padding:1.2rem;border-color:var(--accent)">
      <div style="display:flex;justify-content:space-between;align-items:baseline">
        <div>
          <span style="font-size:1.35rem;font-weight:800;color:#fff">${escapeHtml(item.romanized)}</span>
          <span class="ar" style="font-size:1.5rem;color:var(--orange);margin-left:0.6rem">${escapeHtml(item.canonical_form)}</span>
          <span class="ar rasm-pill" style="margin-left:0.4rem">${escapeHtml(item.variant_key)}</span>
        </div>
        <span class="badge mystery">${escapeHtml(item.dict_status || "unchecked")} · ${item.doc_count} docs</span>
      </div>
      ${item.english_gloss ? `<div style="margin:0.5rem 0;color:var(--green);font-weight:700;font-size:0.95rem">${escapeHtml(item.english_gloss)}</div>` : `<div style="margin:0.5rem 0;color:var(--muted);font-size:0.82rem">Not yet analyzed on Lemonade — click Open in Drawer to translate.</div>`}
      ${item.summary ? `<div style="font-size:0.83rem;color:var(--text);margin-bottom:0.6rem">${escapeHtml(item.summary)}</div>` : ""}
      <div class="chips" style="margin-bottom:0.7rem">${Object.entries(item.variant_forms || {}).map(([k, v]) => `<span class="chip ar">${escapeHtml(k)} (${v})</span>`).join("")}</div>
      ${snips}
      <div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-top:0.9rem">
        <button class="btn primary" data-triage-verdict="real_discovery">[1] ✓ Real Discovery / Rare Term</button>
        <button class="btn" data-triage-verdict="known_term">[2] Known Dictionary Term</button>
        <button class="btn" data-triage-verdict="ocr_noise" style="border-color:#f85149;color:#ff8b85">[3] 🚩 OCR Noise</button>
        <button class="btn" data-triage-verdict="homograph" style="border-color:var(--gold);color:var(--gold)">[4] Homograph</button>
        <button class="btn" id="triageOpenBtn">Open in Drawer</button>
        <button class="btn" id="triageSkipBtn">[S] Skip</button>
      </div>
    </div>
  `;
  pane.querySelectorAll("[data-triage-verdict]").forEach(btn => {
    btn.addEventListener("click", () => submitTriageVerdict(btn.dataset.triageVerdict));
  });
  document.getElementById("triageOpenBtn").addEventListener("click", () => selectCluster(item.cluster_id));
  document.getElementById("triageSkipBtn").addEventListener("click", () => { triageState.idx++; drawTriageCard(); });
}

async function submitTriageVerdict(verdict) {
  const item = triageState.queue[triageState.idx];
  if (!item) return;
  triageState.metrics = await fetchJSON("/api/triage/review", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      domain: activeDomain,
      variant_key: item.variant_key,
      verdict,
      canonical_form: item.canonical_form,
      romanized: item.romanized,
    }),
  });
  triageState.idx++;
  drawTriageCard();
}

async function openCollectionsDrawer() {
  const cols = await fetchJSON(`/api/collections?domain=${encodeURIComponent(activeDomain)}`);
  document.getElementById("drawerHeader").innerHTML = `Saved Research Collections (${cols.length})`;
  const body = document.getElementById("drawerBody");
  if (!cols.length) {
    body.innerHTML = `<div class="empty-state">No bookmarked clusters yet. Click <b>⭐ Bookmark</b> inside any cluster drawer to start a collection!</div>`;
    return;
  }
  body.innerHTML = cols.map(col => `
    <div class="section-title">⭐ ${escapeHtml(col.name)} (${col.count})</div>
    <div class="timeline" style="max-height:240px">
      ${col.items.map(it => `
        <div class="tl-row">
          <span style="cursor:pointer" ${it.cluster_id ? `data-col-cid="${it.cluster_id}"` : ""}>
            <b>${escapeHtml(it.romanized || it.canonical_form)}</b> <span class="ar">${escapeHtml(it.canonical_form)}</span>
            ${it.english_gloss ? `<span style="color:var(--green)"> — ${escapeHtml(it.english_gloss)}</span>` : ""}
            ${it.note ? `<div style="font-size:0.72rem;color:var(--muted)">${escapeHtml(it.note)}</div>` : ""}
          </span>
          <button class="btn" data-rm-col="${escapeHtml(col.name)}" data-rm-vk="${escapeHtml(it.variant_key)}" style="font-size:0.68rem;padding:0.1rem 0.4rem">×</button>
        </div>
      `).join("")}
    </div>
  `).join("");
  body.querySelectorAll("[data-col-cid]").forEach(el => {
    el.addEventListener("click", () => selectCluster(Number(el.dataset.colCid)));
  });
  body.querySelectorAll("[data-rm-vk]").forEach(btn => {
    btn.addEventListener("click", async () => {
      await fetchJSON(`/api/collections?domain=${encodeURIComponent(activeDomain)}&collection_name=${encodeURIComponent(btn.dataset.rmCol)}&variant_key=${encodeURIComponent(btn.dataset.rmVk)}`, { method: "DELETE" });
      openCollectionsDrawer();
    });
  });
}

async function renderOcrAudit() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `<div class="empty-state">Scanning passages for broken upstream OCR &amp; loading your review queue...</div>`;

  const data = await fetchJSON(`/api/quality/audit?domain=${encodeURIComponent(activeDomain)}`);
  const flaggedSet = new Set((data.user_flags || []).map(f => `${f.target_type}::${f.target_key}`));

  const docRows = (data.suspect_documents || []).map(doc => {
    const isQueued = flaggedSet.has(`document::${doc.doc_id}`);
    const pctColor = doc.suspect_pct >= 50 ? "#f85149" : (doc.suspect_pct >= 15 ? "#f0883e" : "#e3b341");
    return `
      <tr>
        <td style="text-align:left;padding:0.45rem 0.6rem;background:var(--panel);border-radius:6px">
          <b>${escapeHtml(doc.doc_id)}</b>
          <div style="font-size:0.72rem;color:var(--muted)">${escapeHtml(doc.source_type)} · ${doc.token_count.toLocaleString()} tokens</div>
        </td>
        <td style="text-align:center;background:var(--panel);border-radius:6px"><b style="color:${pctColor}">${doc.suspect_pct}%</b></td>
        <td style="text-align:center;background:var(--panel);border-radius:6px">${doc.suspect_passages.toLocaleString()} / ${doc.total_passages.toLocaleString()}</td>
        <td style="text-align:left;padding:0.4rem 0.6rem;background:var(--panel);border-radius:6px;font-size:0.75rem;color:var(--muted)">${escapeHtml((doc.top_reasons || []).join(", "))}</td>
        <td style="text-align:center;background:var(--panel);border-radius:6px">
          <button class="btn" data-audit-doc="${escapeHtml(doc.doc_id)}" data-audit-queued="${isQueued ? "1" : "0"}" style="font-size:0.72rem;padding:0.2rem 0.55rem;${isQueued ? "border-color:#f85149;color:#ff8b85" : ""}">
            ${isQueued ? "🚩 Queued for Re-OCR" : "🚩 Flag for Re-OCR"}
          </button>
        </td>
      </tr>
    `;
  }).join("");

  const flagRows = (data.user_flags || []).length
    ? data.user_flags.map(f => `
      <div class="tl-row" style="flex-direction:column;gap:0.25rem">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem">
          <span><span class="badge mystery">${escapeHtml(f.target_type)}</span> <b>${escapeHtml(f.target_key)}</b> <span style="color:var(--muted);font-size:0.74rem">(${escapeHtml(f.status)})</span></span>
          <button class="btn" data-unflag-type="${escapeHtml(f.target_type)}" data-unflag-key="${escapeHtml(f.target_key)}" style="font-size:0.7rem;padding:0.12rem 0.45rem">Remove</button>
        </div>
        ${f.note ? `<div style="font-size:0.76rem;color:var(--accent)">${escapeHtml(f.note)}</div>` : ""}
        ${f.snippet ? `<div class="ar" style="font-size:0.88rem;color:var(--muted)">${escapeHtml(f.snippet)}</div>` : ""}
      </div>
    `).join("")
    : `<div style="font-size:0.8rem;color:var(--muted);padding:0.5rem">No items manually flagged yet. Click <b>🚩 Broken OCR</b> on any passage, cluster, or document to build your re-OCR review queue!</div>`;

  const sampleRows = (data.sample_suspect_passages || []).slice(0, 12).map((p, i) => {
    const isQueued = flaggedSet.has(`passage::${p.target_key}`);
    return `
      <div class="occ-card" style="border-color:#d2992266">
        <div class="occ-meta">
          <span><b>${escapeHtml(p.doc_id)}</b> · passage #${p.seq_idx} <span class="badge mystery" style="background:#5a370d;color:#f7c572">score ${p.noise_score} (${escapeHtml(p.reasons.join(", "))})</span></span>
          <button class="btn" data-audit-sample="${i}" data-audit-queued="${isQueued ? "1" : "0"}" style="font-size:0.7rem;padding:0.12rem 0.45rem;${isQueued ? "border-color:#f85149;color:#ff8b85" : ""}">
            ${isQueued ? "🚩 In Queue" : "🚩 Add to Queue"}
          </button>
        </div>
        <div class="occ-text ar">${escapeHtml(p.snippet)}…</div>
      </div>
    `;
  }).join("");

  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;margin-bottom:0.9rem">
      <div>
        <b style="font-size:1.05rem;color:#fff">OCR Quality Audit &amp; Broken-Snippet Review Queue</b>
        <div style="color:var(--muted);font-size:0.8rem;margin-top:0.2rem">
          Scanned <b>${data.total_passages_scanned.toLocaleString()}</b> passages · Auto-detected <b style="color:#f0883e">${data.total_suspect_passages.toLocaleString()}</b> broken upstream OCR passages across <b>${data.suspect_document_count}</b> documents · <b style="color:#ff8b85">${(data.user_flags || []).length}</b> items in your manual review queue.
        </div>
      </div>
      <button class="btn primary" id="exportAuditBtn">Export Review Queue JSON</button>
    </div>

    <div class="section-title">Your Flagged Review Queue (Preserved Across Corpus Rebuilds)</div>
    <div class="timeline" style="max-height:260px;margin-bottom:1.1rem">${flagRows}</div>

    <div class="section-title">Documents With Upstream Dirty-OCR Artifacts (Prime Re-OCR Candidates)</div>
    <table class="hm-table" style="margin-bottom:1.1rem">
      <thead>
        <tr>
          <th style="text-align:left;padding-left:0.6rem">Document</th>
          <th>Suspect %</th>
          <th>Suspect / Total Passages</th>
          <th style="text-align:left;padding-left:0.6rem">Detected Artifacts</th>
          <th>Action</th>
        </tr>
      </thead>
      <tbody>${docRows || `<tr><td colspan="5" style="text-align:center;color:var(--muted);padding:1rem">No dirty-OCR documents detected.</td></tr>`}</tbody>
    </table>

    <div class="section-title">Sample Auto-Detected Broken-OCR Snippets</div>
    ${sampleRows}
  `;

  document.getElementById("exportAuditBtn").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `rediscover_ocr_audit_${activeDomain}.json`;
    a.click();
  });

  pane.querySelectorAll("[data-audit-doc]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const did = btn.dataset.auditDoc;
      if (btn.dataset.auditQueued === "1") {
        await fetchJSON(`/api/flags?domain=${encodeURIComponent(activeDomain)}&target_type=document&target_key=${encodeURIComponent(did)}`, { method: "DELETE" });
      } else {
        await fetchJSON("/api/flags", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ domain: activeDomain, target_type: "document", target_key: did, status: "needs_reocr", note: "Upstream dirty OCR flagged from OCR Audit" }),
        });
      }
      renderOcrAudit();
    });
  });

  pane.querySelectorAll("[data-unflag-key]").forEach(btn => {
    btn.addEventListener("click", async () => {
      await fetchJSON(`/api/flags?domain=${encodeURIComponent(activeDomain)}&target_type=${encodeURIComponent(btn.dataset.unflagType)}&target_key=${encodeURIComponent(btn.dataset.unflagKey)}`, { method: "DELETE" });
      renderOcrAudit();
    });
  });

  pane.querySelectorAll("[data-audit-sample]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const p = data.sample_suspect_passages[Number(btn.dataset.auditSample)];
      if (btn.dataset.auditQueued === "1") {
        await fetchJSON(`/api/flags?domain=${encodeURIComponent(activeDomain)}&target_type=passage&target_key=${encodeURIComponent(p.target_key)}`, { method: "DELETE" });
      } else {
        await fetchJSON("/api/flags", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ domain: activeDomain, target_type: "passage", target_key: p.target_key, status: "broken_ocr", note: `Auto-detected (${p.reasons.join(", ")})`, snippet: p.snippet }),
        });
      }
      renderOcrAudit();
    });
  });
}

let jobsEventSource = null;
let liveJobsMap = {};
let lastProposedPlan = null;

function renderJobsListHtml() {
  const jobs = Object.values(liveJobsMap).sort((a, b) => b.job_id - a.job_id).slice(0, 15);
  if (!jobs.length) {
    return `<div style="font-size:0.8rem;color:var(--muted);padding:0.5rem">Queue is idle. Launch a Research Plan, Dictionary Sync, IIIF/Kraken OCR job, or FAIR Export below to watch real-time progress here!</div>`;
  }
  const statusColor = { queued: "#8b949e", running: "#58a6ff", done: "#3fb950", failed: "#f85149", cancelled: "#d29922" };
  return jobs.map(j => {
    const pct = Math.round((j.progress || 0) * 100);
    const col = statusColor[j.status] || "#8b949e";
    const lastLogs = (j.logs || []).slice(-3).map(l => `<div style="font-family:monospace;font-size:0.7rem;color:var(--muted)">${escapeHtml(l)}</div>`).join("");
    return `
      <div class="occ-card" style="border-color:${col}66">
        <div class="occ-meta">
          <span><b>#${j.job_id} ${escapeHtml(j.title)}</b> <span class="badge independent" style="background:${col}22;color:${col}">${escapeHtml(j.status)} (${pct}%)</span></span>
          ${(j.status === "queued" || j.status === "running") ? `<button class="btn" data-cancel-job="${j.job_id}" style="font-size:0.68rem;padding:0.1rem 0.45rem">Cancel</button>` : ""}
        </div>
        <div style="height:5px;background:#1c2536;border-radius:4px;overflow:hidden;margin:0.3rem 0">
          <div style="width:${pct}%;height:100%;background:${col};transition:width 0.25s"></div>
        </div>
        <div style="font-size:0.77rem;color:var(--text);margin-bottom:0.2rem">${escapeHtml(j.message || "")}</div>
        ${j.error ? `<div style="font-size:0.74rem;color:#ff8b85">${escapeHtml(j.error)}</div>` : ""}
        ${lastLogs}
      </div>
    `;
  }).join("");
}

function updateLiveJobsPane() {
  const slot = document.getElementById("liveJobsSlot");
  if (!slot) return;
  slot.innerHTML = renderJobsListHtml();
  slot.querySelectorAll("[data-cancel-job]").forEach(btn => {
    btn.addEventListener("click", async () => {
      await fetchJSON(`/api/jobs/${btn.dataset.cancelJob}/cancel`, { method: "POST" });
    });
  });
}

function ensureJobsStream() {
  if (jobsEventSource) return;
  jobsEventSource = new EventSource("/api/jobs/stream");
  jobsEventSource.onmessage = (evt) => {
    try {
      const msg = JSON.parse(evt.data);
      if (msg.event === "connected" && Array.isArray(msg.jobs)) {
        msg.jobs.forEach(j => { liveJobsMap[j.job_id] = j; });
        updateLiveJobsPane();
      } else if (msg.event === "job_update" && msg.job) {
        liveJobsMap[msg.job.job_id] = msg.job;
        updateLiveJobsPane();
        if (msg.job.status === "done") {
          loadStats();
          loadClusters();
          if (currentView === "mission") {
            refreshMissionSecondary();
          }
        }
      }
    } catch {}
  };
}

async function refreshMissionSecondary() {
  const [dStats, reports, exportsList] = await Promise.all([
    fetchJSON(`/api/dictionaries/stats?domain=${encodeURIComponent(activeDomain)}`),
    fetchJSON("/api/research/reports"),
    fetchJSON("/api/export/list"),
  ]);
  const dsEl = document.getElementById("dictStatusSummary");
  if (dsEl) {
    const c = dStats.cluster_status_counts || {};
    dsEl.innerHTML = dStats.loaded
      ? `<span class="chip" style="border-color:#d29922">★ Unattested: <b>${c.unattested || 0}</b></span>
         <span class="chip" style="border-color:#bc8cff">★ Unrec. Variants: <b>${c.unrecorded_variant || 0}</b></span>
         <span class="chip" style="border-color:#58a6ff">Dozy Only: <b>${c.dozy_only || 0}</b></span>
         <span class="chip" style="border-color:#3fb950">In Dicts: <b>${c.in_classical_dict || 0}</b></span>
         <span class="chip">Indexed headwords: <b>${((dStats.counts || {}).total_unique_terms || 0).toLocaleString()}</b></span>`
      : `<span style="color:var(--muted);font-size:0.78rem">Official dictionaries not downloaded yet (run <code>rediscover fetch-dicts</code>).</span>`;
  }
  const repEl = document.getElementById("reportsListSlot");
  if (repEl) {
    repEl.innerHTML = reports.length
      ? reports.map(r => `
          <div class="tl-row" style="cursor:pointer" data-open-report="${escapeHtml(r.plan_id)}">
            <span><b>${escapeHtml(r.plan_id)}</b> · ${r.finding_count} targets <span class="badge independent">${escapeHtml(r.model_used)}</span></span>
            <span style="color:var(--accent)">Read Report →</span>
          </div>
        `).join("")
      : `<div style="font-size:0.78rem;color:var(--muted);padding:0.4rem">No Autonomous Research Reports yet — click <b>Propose Plan</b> then <b>Run Plan</b> above!</div>`;
    repEl.querySelectorAll("[data-open-report]").forEach(el => {
      el.addEventListener("click", async () => {
        const rep = await fetchJSON(`/api/research/reports/${encodeURIComponent(el.dataset.openReport)}`);
        const mdText = rep.markdown || "";
        const findingChips = (rep.findings || []).filter(f => f.cluster_id).map(f =>
          `<span class="chip clickable" data-rep-cid="${f.cluster_id}" style="font-size:0.73rem">${escapeHtml(f.romanized || f.canonical_form || ("#" + f.cluster_id))}</span>`
        ).join("");
        document.getElementById("drawerHeader").innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;flex-wrap:wrap">
            <span>Lab Report · ${escapeHtml(rep.plan_id)}</span>
            <div style="display:flex;gap:0.35rem">
              <button class="btn" id="toggleRepRawBtn" style="padding:0.15rem 0.5rem;font-size:0.71rem">Raw MD</button>
              <button class="btn" id="copyRepMdBtn" style="padding:0.15rem 0.5rem;font-size:0.71rem">📋 Copy MD</button>
            </div>
          </div>`;
        const drawerBody = document.getElementById("drawerBody");
        drawerBody.innerHTML = `
          <div style="font-size:0.74rem;color:var(--muted);margin-bottom:0.5rem">Saved at: <code>${escapeHtml(rep.markdown_path || "")}</code></div>
          ${findingChips ? `<div style="margin-bottom:0.65rem"><div style="font-size:0.71rem;color:var(--muted);margin-bottom:0.25rem">Jump to investigated clusters:</div><div class="chips">${findingChips}</div></div>` : ""}
          <div id="repRenderedSlot">${renderMarkdown(mdText)}</div>
          <pre id="repRawSlot" style="display:none;white-space:pre-wrap;font-family:ui-monospace,Consolas,monospace;font-size:0.76rem;line-height:1.5;color:var(--text);background:var(--panel-alt);padding:0.8rem;border-radius:8px;border:1px solid var(--border)">${escapeHtml(mdText)}</pre>
        `;
        drawerBody.querySelectorAll("[data-rep-cid]").forEach(c => {
          c.addEventListener("click", () => selectCluster(Number(c.dataset.repCid)));
        });
        let showingRaw = false;
        const togBtn = document.getElementById("toggleRepRawBtn");
        if (togBtn) {
          togBtn.addEventListener("click", () => {
            showingRaw = !showingRaw;
            document.getElementById("repRenderedSlot").style.display = showingRaw ? "none" : "block";
            document.getElementById("repRawSlot").style.display = showingRaw ? "block" : "none";
            togBtn.textContent = showingRaw ? "Rendered" : "Raw MD";
          });
        }
        const cpBtn = document.getElementById("copyRepMdBtn");
        if (cpBtn) {
          cpBtn.addEventListener("click", async () => {
            try {
              await navigator.clipboard.writeText(mdText);
              cpBtn.textContent = "📋 Copied ✓";
              setTimeout(() => { cpBtn.textContent = "📋 Copy MD"; }, 1600);
            } catch {}
          });
        }
      });
    });
  }
  const expEl = document.getElementById("exportsListSlot");
  if (expEl) {
    expEl.innerHTML = exportsList.length
      ? exportsList.map(ex => `
          <div class="tl-row" style="flex-direction:column;gap:0.2rem">
            <div><b>${escapeHtml(ex.name)}</b> <span class="badge independent">v${escapeHtml(ex.version || "")}</span> · <span style="color:var(--muted);font-size:0.74rem">${escapeHtml(ex.path)}</span></div>
            <div style="font-size:0.72rem;color:var(--green)">Files: ${escapeHtml((ex.files || []).join(" · "))}</div>
          </div>
        `).join("")
      : `<div style="font-size:0.78rem;color:var(--muted);padding:0.4rem">No FAIR release bundles exported yet — click <b>Export FAIR Release Bundle</b> to generate CSV, TEI Lex-0, OntoLex-Lemon &amp; JOHD Data Card!</div>`;
  }
}
