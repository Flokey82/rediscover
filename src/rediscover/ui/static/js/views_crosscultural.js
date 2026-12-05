async function jumpToDomainCluster(targetDomain, clusterId) {
  if (targetDomain && targetDomain !== activeDomain) {
    activeDomain = targetDomain;
    const sel = document.getElementById("domainSelect");
    if (sel) sel.value = targetDomain;
    document.getElementById("docRange").value = targetDomain === "arabic_premodern" ? "2-999" : "2-999";
    await loadStats();
    await loadClusters();
  }
  await selectCluster(clusterId);
}

let cachedXcultData = null;

function cultureColor(culture) {
  const c = (culture || "").toLowerCase();
  if (c.includes("sanskrit") || c.includes("ayurveda") || c.includes("nigha") || c.includes("rasa")) return "#ff9f43";
  if (c.includes("custom:")) return "#f778ba";
  if (c.includes("byzantine")) return "#a5a6ff";
  if (c.includes("papyrus")) return "#2ec4b6";
  if (c.includes("greek")) return "#39c5cf";
  if (c.includes("syriac")) return "#bc8cff";
  if (c.includes("genizah")) return "#e3b341";
  if (c.includes("cookbook") || c.includes("cookery")) return "#f0883e";
  if (c.includes("ocr") || c.includes("wellcome")) return "#f85149";
  if (c.includes("herbal")) return "#7ee787";
  if (c.includes("latin") || c.includes("roman")) return "#3fb950";
  return "#58a6ff";
}

function domainShortLabel(dom) {
  const m = {
    sanskrit_ayurveda: "Sanskrit",
    greek_ancient: "Greek",
    arabic_premodern: "Arabic",
    latin_medieval: "Latin",
    historical_technical: "Technical",
  };
  if (m[dom]) return m[dom];
  return String(dom || "").replace(/^custom_/, "").replace(/_/g, " ");
}

function domainButtonColor(dom) {
  const m = {
    sanskrit_ayurveda: "#ff9f43",
    greek_ancient: "#39c5cf",
    arabic_premodern: "#58a6ff",
    latin_medieval: "#7ee787",
  };
  return m[dom] || "#f778ba";
}

function renderPropagationChain(timeline) {
  return (timeline || []).map((st, idx) => {
    const col = cultureColor(st.culture);
    return `
      ${idx > 0 ? `<span style="color:var(--muted);font-weight:700;align-self:center">→</span>` : ""}
      <div class="${st.is_estimate ? "est-stop" : ""}" style="background:var(--bg);border:1px solid ${col}66;border-left:3px solid ${col};border-radius:6px;padding:0.32rem 0.52rem;min-width:125px" title="${escapeHtml(st.is_estimate ? (st.estimate_basis || "Estimated date") : "Dated witness: " + st.witness)}">
        <div style="font-size:0.68rem;color:${col};font-weight:700">${st.is_estimate ? prov("estimate") : ""}${escapeHtml(st.year_label)} · ${escapeHtml(st.culture)}</div>
        <div style="font-size:0.8rem;font-weight:700;color:var(--text)">${escapeHtml(st.romanized)} <span style="font-weight:400;color:var(--muted)">(${escapeHtml(st.form)})</span></div>
        <div style="font-size:0.67rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:190px" title="${escapeHtml(st.witness)}">${escapeHtml(st.witness)}</div>
      </div>
    `;
  }).join("");
}

function drawCrossCulturalLists() {
  if (!cachedXcultData) return;
  const filterMode = (document.getElementById("xcultFilterMode") || {}).value || "all";
  const q = ((document.getElementById("xcultSearch") || {}).value || "").trim().toLowerCase();
  const slot = document.getElementById("xcultBridgesSlot");
  if (!slot) return;

  if (filterMode === "nway") {
    let nway = cachedXcultData.nway_bridges || [];
    if (q) {
      nway = nway.filter(b =>
        (b.known_meaning || "").toLowerCase().includes(q) ||
        Object.values(b.nodes || {}).some(n =>
          (n.canonical_form || "").toLowerCase().includes(q) ||
          (n.romanized || "").toLowerCase().includes(q) ||
          (n.english_gloss || "").toLowerCase().includes(q)
        )
      );
    }
    slot.innerHTML = nway.length ? nway.map(b => {
      const nodeEntries = Object.entries(b.nodes || {});
      const headerTerms = nodeEntries.map(([dom, n]) => {
        const col = domainButtonColor(dom);
        return `<b style="font-size:0.94rem;color:${col}">${escapeHtml(n.romanized || n.canonical_form)}</b>${n.canonical_form && n.canonical_form !== n.romanized ? ` <span style="color:var(--muted);font-size:0.82rem">(${escapeHtml(n.canonical_form)})</span>` : ""}`;
      }).join(` <span style="color:var(--muted)">↔</span> `);
      const jumpBtns = nodeEntries.map(([dom, n]) => {
        const col = domainButtonColor(dom);
        return `<button class="btn" data-jump-domain="${escapeHtml(dom)}" data-jump-cid="${n.cluster_id}" style="padding:0.14rem 0.5rem;font-size:0.71rem;border-color:${col}66;color:${col}">${escapeHtml(domainShortLabel(dom))} (${n.doc_count}d)</button>`;
      }).join(" ");
      const badgeLabel = b.bridge_kind === "custom_collection_bridge"
        ? "★ Custom ↔ Classical Bridge"
        : (b.is_unknown_discovery ? "★ Discovered Sanskrit Phonetic Loanword" : "🌏 Silk-Road / Indian-Ocean Bridge");
      return `
        <div style="background:var(--panel);border:1px solid #ff9f4355;border-radius:8px;padding:0.7rem 0.85rem;margin-bottom:0.55rem">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem">
            <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
              ${headerTerms}
              ${b.known_meaning ? `<span style="color:#a5d6ff;font-size:0.82rem">— ${escapeHtml(b.known_meaning)}</span>` : ""}
              <span class="badge ${b.is_unknown_discovery ? "mystery" : "independent"}" style="border-color:#ff9f4388;color:#ffbe76">${escapeHtml(badgeLabel)}</span>
            </div>
            <div style="display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap">
              <span class="chip" style="font-size:0.71rem;border-color:#e3b34166;color:#ffd866">First Mention: <b>${escapeHtml(b.first_mention_year)}</b> (${escapeHtml(b.first_mention_culture)})</span>
              ${b.propagation_span_years ? `<span class="chip" style="font-size:0.71rem">${b.propagation_span_years.toLocaleString()} yr span</span>` : ""}
              ${jumpBtns}
            </div>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:0.4rem;align-items:stretch">${renderPropagationChain(b.propagation_timeline)}</div>
        </div>
      `;
    }).join("") : `<div class="empty-state">No N-Way Silk-Road or Custom bridges match the current filter.</div>`;
    slot.querySelectorAll("[data-jump-cid]").forEach(btn => {
      btn.addEventListener("click", () => jumpToDomainCluster(btn.dataset.jumpDomain, Number(btn.dataset.jumpCid)));
    });
    return;
  }

  let bridges = cachedXcultData.cognate_bridges || [];
  if (filterMode === "quadrilingual") bridges = bridges.filter(b => b.is_quadrilingual || b.sanskrit);
  else if (filterMode === "trilingual") bridges = bridges.filter(b => b.is_trilingual);
  else if (filterMode === "known") bridges = bridges.filter(b => !b.is_unknown_discovery);
  else if (filterMode === "discovered") bridges = bridges.filter(b => b.is_unknown_discovery);
  if (q) {
    bridges = bridges.filter(b =>
      (b.known_meaning || "").toLowerCase().includes(q) ||
      (b.arabic.romanized || "").toLowerCase().includes(q) ||
      (b.arabic.canonical_form || "").toLowerCase().includes(q) ||
      (b.greek.romanized || "").toLowerCase().includes(q) ||
      (b.greek.canonical_form || "").toLowerCase().includes(q) ||
      (b.latin_medieval || "").toLowerCase().includes(q) ||
      (b.latin && (b.latin.canonical_form || "").toLowerCase().includes(q)) ||
      (b.sanskrit && ((b.sanskrit.canonical_form || "").toLowerCase().includes(q) || (b.sanskrit.romanized || "").toLowerCase().includes(q)))
    );
  }
  slot.innerHTML = bridges.length ? bridges.map(b => {
    const chain = renderPropagationChain(b.propagation_timeline);
    const latinBtn = b.latin
      ? `<button class="btn" data-jump-domain="latin_medieval" data-jump-cid="${b.latin.cluster_id}" style="padding:0.14rem 0.5rem;font-size:0.71rem;border-color:#3fb95066;color:#7ee787">Latin (${b.latin.doc_count}d)</button>`
      : "";
    const sanskritBtn = b.sanskrit
      ? `<button class="btn" data-jump-domain="sanskrit_ayurveda" data-jump-cid="${b.sanskrit.cluster_id}" style="padding:0.14rem 0.5rem;font-size:0.71rem;border-color:#ff9f4366;color:#ffbe76">Sanskrit (${b.sanskrit.doc_count}d)</button>`
      : "";
    return `
      <div style="background:var(--panel);border:1px solid ${b.is_quadrilingual ? "#ff9f4377" : "var(--border)"};border-radius:8px;padding:0.7rem 0.85rem;margin-bottom:0.55rem">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem">
          <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
            ${b.sanskrit ? `<b style="font-size:0.94rem;color:#ffbe76">${escapeHtml(b.sanskrit.canonical_form)}</b> <span style="color:var(--muted)">↔</span>` : ""}
            <b style="font-size:0.94rem;color:#39c5cf">${escapeHtml(b.greek.romanized)}</b>
            <span style="color:var(--muted)">↔</span>
            <b style="font-size:0.94rem;color:var(--accent)">${escapeHtml(b.arabic.romanized)}</b>
            <span class="ar" style="font-size:1rem;color:var(--muted)">(${escapeHtml(b.arabic.canonical_form)})</span>
            ${b.latin ? `<span style="color:var(--muted)">↔</span> <b style="font-size:0.94rem;color:#7ee787">${escapeHtml(b.latin.canonical_form)}</b>` : ""}
            ${b.known_meaning ? `<span style="color:#a5d6ff;font-size:0.82rem">— ${escapeHtml(b.known_meaning)}</span>` : ""}
            ${b.is_quadrilingual ? `<span class="badge independent" style="border-color:#ff9f43;color:#ffbe76;background:#ff9f4318">🌏 4-Way Live (Sa+Gr+Ar+La)</span>` : (b.is_trilingual ? `<span class="badge independent" style="border-color:#3fb950;color:#7ee787" title="How the Latin side was linked">3-Way Live · ${escapeHtml(({exact_hint: "lexicon", phonetic_hint: "lexicon (spelling variant)", stem_hint: "lexicon (inflection)", skeleton: "phonetic", english_pivot: "via English gloss — needs review"})[b.latin_match_kind] || b.latin_match_kind || "")}</span>` : "")}
            <span class="badge ${b.is_unknown_discovery ? "mystery" : "independent"}">${b.is_unknown_discovery ? "★ Discovered Phonetic Loanword" : "Known Bridge"}</span>
          </div>
          <div style="display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap">
            <span class="chip" style="font-size:0.71rem;border-color:#e3b34166;color:#ffd866">First Mention: <b>${escapeHtml(b.first_mention_year)}</b> (${escapeHtml(b.first_mention_culture)})</span>
            ${b.propagation_span_years ? `<span class="chip" style="font-size:0.71rem" title="Span and strata count only dated witnesses (estimates excluded)">${b.propagation_span_years.toLocaleString()} yr span · ${b.dated_strata ?? b.culture_count} dated strata</span>` : ""}
            ${sanskritBtn}
            <button class="btn" data-jump-domain="greek_ancient" data-jump-cid="${b.greek.cluster_id}" style="padding:0.14rem 0.5rem;font-size:0.71rem;border-color:#39c5cf66;color:#39c5cf">Greek (${b.greek.doc_count}d)</button>
            <button class="btn" data-jump-domain="arabic_premodern" data-jump-cid="${b.arabic.cluster_id}" style="padding:0.14rem 0.5rem;font-size:0.71rem;border-color:#58a6ff66;color:#58a6ff">Arabic (${b.arabic.doc_count}d)</button>
            ${latinBtn}
          </div>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:0.4rem;align-items:stretch">${chain}</div>
      </div>
    `;
  }).join("") : `<div class="empty-state">No cross-language bridges match the current filter.</div>`;

  slot.querySelectorAll("[data-jump-cid]").forEach(btn => {
    btn.addEventListener("click", () => jumpToDomainCluster(btn.dataset.jumpDomain, Number(btn.dataset.jumpCid)));
  });
}

async function renderCrossCulturalView() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `<div class="empty-state">Linking Greek ↔ Syriac ↔ Arabic ↔ Genizah ↔ Live Latin corpora &amp; computing BCE→CE propagation chains...</div>`;

  const data = await fetchJSON("/api/cross-lingual/bridges?limit_cognates=80&limit_candidates=30");
  cachedXcultData = data;
  const fmEntries = Object.entries(data.first_mention_summary || {});
  const fmSummary = fmEntries.length
    ? fmEntries.map(([k, v]) => `<b>${v}</b> ${escapeHtml(k)}`).join(" · ")
    : "No dated bridges yet";

  const unknownRows = (data.unknown_translation_candidates || []).map(u => `
    <div style="background:var(--panel);border:1px solid #d2992255;border-radius:8px;padding:0.6rem 0.75rem;margin-bottom:0.45rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem">
      <div>
        <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
          <b style="color:var(--accent)">${escapeHtml(u.arabic.romanized)}</b> <span class="ar" style="color:var(--muted)">(${escapeHtml(u.arabic.canonical_form)})</span>
          <span style="color:var(--gold);font-weight:700">≈?≈</span>
          <b style="color:#39c5cf">${escapeHtml(u.greek.romanized)}</b> <span style="color:var(--muted)">(${escapeHtml(u.greek.canonical_form)})</span>
          <span class="badge mystery">Arabic↔Greek · Cosine ${u.guild_cosine} · ${u.shared_anchor_count} anchors</span>
        </div>
        <div style="font-size:0.74rem;color:var(--muted);margin-top:0.2rem">
          ${u.arabic.english_gloss ? `<span style="color:#7ee787">${escapeHtml(u.arabic.english_gloss)}</span> · ` : ""}
          Shared recipe anchors: ${(u.shared_anchors || []).map(a => `<span class="chip" style="font-size:0.68rem;padding:0.05rem 0.35rem">${escapeHtml(a)}</span>`).join(" ")}
        </div>
      </div>
      <div style="display:flex;gap:0.35rem">
        <button class="btn" data-jump-domain="arabic_premodern" data-jump-cid="${u.arabic.cluster_id}" style="padding:0.15rem 0.5rem;font-size:0.71rem">Arabic (${u.arabic.doc_count}d)</button>
        <button class="btn" data-jump-domain="greek_ancient" data-jump-cid="${u.greek.cluster_id}" style="padding:0.15rem 0.5rem;font-size:0.71rem">Greek (${u.greek.doc_count}d)</button>
      </div>
    </div>
  `).join("");

  const unknownLatinRows = (data.unknown_latin_candidates || []).map(u => `
    <div style="background:var(--panel);border:1px solid #3fb95055;border-radius:8px;padding:0.6rem 0.75rem;margin-bottom:0.45rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem">
      <div>
        <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
          <b style="color:var(--accent)">${escapeHtml(u.arabic.romanized)}</b> <span class="ar" style="color:var(--muted)">(${escapeHtml(u.arabic.canonical_form)})</span>
          <span style="color:#7ee787;font-weight:700">≈?≈</span>
          <b style="color:#7ee787">${escapeHtml(u.latin.canonical_form)}</b>
          <span class="badge independent" style="border-color:#3fb950;color:#7ee787">Arabic↔Latin · Cosine ${u.guild_cosine} · ${u.shared_anchor_count} anchors</span>
        </div>
        <div style="font-size:0.74rem;color:var(--muted);margin-top:0.2rem">
          ${u.arabic.english_gloss ? `<span style="color:#a5d6ff">${escapeHtml(u.arabic.english_gloss)}</span> · ` : ""}
          Shared recipe anchors: ${(u.shared_anchors || []).map(a => `<span class="chip" style="font-size:0.68rem;padding:0.05rem 0.35rem">${escapeHtml(a)}</span>`).join(" ")}
        </div>
      </div>
      <div style="display:flex;gap:0.35rem">
        <button class="btn" data-jump-domain="arabic_premodern" data-jump-cid="${u.arabic.cluster_id}" style="padding:0.15rem 0.5rem;font-size:0.71rem">Arabic (${u.arabic.doc_count}d)</button>
        <button class="btn" data-jump-domain="latin_medieval" data-jump-cid="${u.latin.cluster_id}" style="padding:0.15rem 0.5rem;font-size:0.71rem">Latin (${u.latin.doc_count}d)</button>
      </div>
    </div>
  `).join("");

  const unknownSanskritRows = (data.unknown_sanskrit_candidates || []).map(u => `
    <div style="background:var(--panel);border:1px solid #ff9f4355;border-radius:8px;padding:0.6rem 0.75rem;margin-bottom:0.45rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem">
      <div>
        <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
          <b style="color:var(--accent)">${escapeHtml(u.arabic.romanized)}</b> <span class="ar" style="color:var(--muted)">(${escapeHtml(u.arabic.canonical_form)})</span>
          <span style="color:#ffbe76;font-weight:700">≈?≈</span>
          <b style="color:#ffbe76">${escapeHtml(u.sanskrit.canonical_form)}</b>
          <span class="badge independent" style="border-color:#ff9f43;color:#ffbe76">Arabic↔Sanskrit · Cosine ${u.guild_cosine} · ${u.shared_anchor_count} anchors</span>
        </div>
        <div style="font-size:0.74rem;color:var(--muted);margin-top:0.2rem">
          ${u.arabic.english_gloss ? `<span style="color:#a5d6ff">${escapeHtml(u.arabic.english_gloss)}</span> · ` : ""}
          ${u.sanskrit.english_gloss ? `<span style="color:#ffbe76">${escapeHtml(u.sanskrit.english_gloss)}</span> · ` : ""}
          Shared recipe anchors: ${(u.shared_anchors || []).map(a => `<span class="chip" style="font-size:0.68rem;padding:0.05rem 0.35rem">${escapeHtml(a)}</span>`).join(" ")}
        </div>
      </div>
      <div style="display:flex;gap:0.35rem">
        <button class="btn" data-jump-domain="arabic_premodern" data-jump-cid="${u.arabic.cluster_id}" style="padding:0.15rem 0.5rem;font-size:0.71rem">Arabic (${u.arabic.doc_count}d)</button>
        <button class="btn" data-jump-domain="sanskrit_ayurveda" data-jump-cid="${u.sanskrit.cluster_id}" style="padding:0.15rem 0.5rem;font-size:0.71rem;border-color:#ff9f4366;color:#ffbe76">Sanskrit (${u.sanskrit.doc_count}d)</button>
      </div>
    </div>
  `).join("");

  const totalUnknown =
    (data.unknown_translation_candidates || []).length +
    (data.unknown_latin_candidates || []).length +
    (data.unknown_sanskrit_candidates || []).length;
  const customScanned = (data.custom_domains_scanned || []).length;

  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.75rem">
      <div>
        <h2 style="margin:0 0 0.25rem;font-size:1.05rem">N-Way Cross-Language Linking (Sanskrit ↔ Greek ↔ Syriac ↔ Arabic ↔ Latin${customScanned ? " ↔ Custom" : ""}) &amp; First-Mention Timeline</h2>
        <div style="font-size:0.78rem;color:var(--muted)">
          Unifies live <b>Sanskrit Ayurveda</b> (${(data.sanskrit_clusters_scanned || 0).toLocaleString()}) ↔ <b>Ancient Greek</b> (${data.greek_clusters_scanned.toLocaleString()}) ↔ <b>Syriac</b> ↔ <b>Classical Arabic / Genizah / Cookbooks / OCR</b> (${data.arabic_clusters_scanned.toLocaleString()}) ↔ <b>Latin</b> (${(data.latin_clusters_scanned || 0).toLocaleString()})${customScanned ? ` ↔ <b>${customScanned} Custom Collection(s)</b>` : ""} on one BCE→CE timeline.
        </div>
      </div>
    </div>

    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,155px),1fr));gap:0.55rem;margin-bottom:0.85rem">
      <div style="background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:0.55rem 0.7rem">
        <div style="font-size:0.7rem;color:var(--muted);text-transform:uppercase">Mediterranean Bridges</div>
        <div style="font-size:1.25rem;font-weight:700;color:var(--accent)">${data.cognate_bridge_count}</div>
        <div style="font-size:0.7rem;color:#7ee787"><b>${data.trilingual_bridge_count || 0}</b> 3-way · <b style="color:#ffbe76">${data.quadrilingual_bridge_count || 0}</b> 4-way (+Sanskrit)</div>
      </div>
      <div style="background:var(--panel);border:1px solid #ff9f4355;border-radius:8px;padding:0.55rem 0.7rem">
        <div style="font-size:0.7rem;color:var(--muted);text-transform:uppercase">Silk-Road / N-Way Bridges</div>
        <div style="font-size:1.25rem;font-weight:700;color:#ffbe76">${data.nway_bridge_count || 0}</div>
        <div style="font-size:0.7rem;color:var(--muted)">Sanskrit↔Arabic/Latin + ${customScanned} custom</div>
      </div>
      <div style="background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:0.55rem 0.7rem">
        <div style="font-size:0.7rem;color:var(--muted);text-transform:uppercase">Unknown Translations</div>
        <div style="font-size:1.25rem;font-weight:700;color:var(--gold)">${totalUnknown}</div>
        <div style="font-size:0.7rem;color:var(--muted)">${(data.unknown_translation_candidates || []).length} Ar↔Gr · ${(data.unknown_latin_candidates || []).length} Ar↔Lat · ${(data.unknown_sanskrit_candidates || []).length} Ar↔Sa</div>
      </div>
      <div style="background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:0.55rem 0.7rem">
        <div style="font-size:0.7rem;color:var(--muted);text-transform:uppercase">Earliest First-Mention Culture (Top Bridges)</div>
        <div style="font-size:0.8rem;color:var(--text);margin-top:0.25rem;line-height:1.4">${fmSummary}</div>
      </div>
    </div>

    <div style="display:flex;gap:0.5rem;align-items:center;flex-wrap:wrap;margin-bottom:0.65rem">
      <select id="xcultFilterMode" style="width:auto;min-width:210px;max-width:100%">
        <option value="all">All Greco-Arabic Bridges (${(data.cognate_bridges || []).length} shown)</option>
        <option value="nway">🌏 Silk-Road Sanskrit &amp; N-Way / Custom Bridges (${(data.nway_bridges || []).length})</option>
        <option value="quadrilingual">★ Live 4-Way incl. Sanskrit (${data.sanskrit_linked_count || 0})</option>
        <option value="trilingual">★ Live 3-Way Greek ↔ Arabic ↔ Latin (${data.trilingual_bridge_count || 0})</option>
        <option value="known">Known Greco-Arabic-Latin Bridges</option>
        <option value="discovered">★ Newly Discovered Phonetic Loanwords</option>
      </select>
      <input id="xcultSearch" placeholder="Filter by English gloss, Sanskrit, Greek, Arabic, or Latin..." style="max-width:340px" />
    </div>

    <div class="section-title" style="margin-top:0.2rem">${prov("algorithm")}1. Cross-Cultural Propagation Chains (Sanskrit ↔ Greek ↔ Syriac ↔ Arabic ↔ Genizah ↔ Latin)</div>
    <div id="xcultBridgesSlot"></div>

    <div class="section-title" style="margin-top:1.1rem">${prov("algorithm")}2. Potential Unknown Non-Cognate Translations (2nd-Order Recipe-Guild Anchor Projection)</div>
    <div style="font-size:0.76rem;color:var(--muted);margin-bottom:0.5rem">
      <b>Working Hypothesis:</b> Pairs with <i>zero spelling similarity</i> that repeatedly co-occur alongside the exact same anchor drugs across Greek, Arabic, Latin, and Sanskrit recipes — surfacing potential calques, native translations, or pharmacological equivalents!
    </div>
    <div id="xcultUnknownSlot">${unknownRows}${unknownLatinRows}${unknownSanskritRows}${!unknownRows && !unknownLatinRows && !unknownSanskritRows ? `<div class="empty-state">No non-cognate candidates found yet.</div>` : ""}</div>

    <div class="section-title" style="margin-top:1.1rem">${prov("witness")}3. Explicit Synonym Statements in the Sources</div>
    <div id="xcultSynSlot" style="font-size:0.78rem;color:var(--muted)">Loading…</div>

    <div class="section-title" style="margin-top:1.1rem">4. Matcher Quality (Gold-Standard Evaluation)</div>
    <div id="xcultEvalSlot" style="font-size:0.78rem;color:var(--muted)">Loading…</div>
  `;

  fetchJSON("/api/synonyms/explicit?limit=1").then(sd => {
    const s = sd.summary || {};
    const el = document.getElementById("xcultSynSlot");
    if (!el) return;
    const parts = Object.entries(s).map(([dom, v]) => `
      <div style="margin:0.25rem 0"><b>${escapeHtml(dom)}</b>: ${v.total.toLocaleString()} statements (${v.anchored.toLocaleString()} next to a rare cluster) —
        ${Object.entries(v.languages).slice(0, 8).map(([l, n]) => `<span class="chip" style="font-size:0.7rem">${escapeHtml(l)} ${n}</span>`).join(" ")}</div>`).join("");
    el.innerHTML = parts
      ? `${parts}<div style="margin-top:0.3rem">These are <b>primary-witness</b> cross-language links (authors saying "called X in Persian/Greek/Berber…"). Open any cluster to see its statements in the drawer.</div>`
      : `No synonym statements mined yet — run <code>rediscover mine-synonyms</code>.`;
  }).catch(() => {});

  fetchJSON("/api/eval/cross-lingual").then(ev => {
    const el = document.getElementById("xcultEvalSlot");
    if (!el) return;
    const rows = Object.entries(ev.latin_attachment_precision || {}).map(([k, v]) =>
      `<tr><td>${escapeHtml(k)}</td><td><b>${v.precision == null ? "—" : Math.round(v.precision * 100) + "%"}</b></td><td>${v.correct || 0}</td><td>${v.incorrect || 0}</td><td>${(v.unverifiable || 0) + (v.needs_review || 0)}</td></tr>`).join("");
    const rec = ev.lexicon_trilingual_recall || {};
    const ga = ev.dictionary_gloss_agreement || {};
    el.innerHTML = `
      <table class="hm-table" style="max-width:640px;font-size:0.76rem"><tr><th>Latin link kind</th><th>Precision</th><th>Correct</th><th>Incorrect</th><th>Needs review</th></tr>${rows}</table>
      <div style="margin-top:0.35rem">Gold negatives hit: <b>${(ev.gold_negatives_hit || []).length}/${ev.gold_negatives_checked}</b> ·
        Lexicon 3-way recall (top ${ev.bridges_total} bridges): <b>${rec.found_in_top_bridges}/${rec.expected_in_db}</b> ·
        Dictionary-gloss agreement on lexicon hits: <b>${ga.rate == null ? "—" : Math.round(ga.rate * 100) + "%"}</b> ·
        evaluated ${escapeHtml(ev.evaluated_at || "")}</div>
      <div style="margin-top:0.25rem">${escapeHtml(ev.precision_method || "")}</div>`;
  }).catch(() => {
    const el = document.getElementById("xcultEvalSlot");
    if (el) el.textContent = "No evaluation yet — run `rediscover eval-xlinks`.";
  });

  drawCrossCulturalLists();
  document.getElementById("xcultFilterMode").addEventListener("change", drawCrossCulturalLists);
  document.getElementById("xcultSearch").addEventListener("input", drawCrossCulturalLists);
  document.getElementById("xcultUnknownSlot").querySelectorAll("[data-jump-cid]").forEach(btn => {
    btn.addEventListener("click", () => jumpToDomainCluster(btn.dataset.jumpDomain, Number(btn.dataset.jumpCid)));
  });
}
