async function loadClusters() {
  const [minD, maxD] = document.getElementById("docRange").value.split("-");
  const minV = document.getElementById("minVariants").value;
  const kind = document.getElementById("kindFilter").value;
  const cat = document.getElementById("categoryFilter").value;
  const q = document.getElementById("clusterSearch").value.trim();

  const params = new URLSearchParams({
    domain: activeDomain,
    limit: "120",
    min_docs: minD,
    min_variants: minV,
  });
  if (Number(maxD) < 900) params.set("max_docs", maxD);
  if (kind) params.set("attestation_kind", kind);
  if (cat) params.set("category", cat);
  const dsFilter = document.getElementById("datasetFilter").value;
  if (dsFilter) params.set("source_type", dsFilter);
  const discFilter = document.getElementById("disciplineFilter") && document.getElementById("disciplineFilter").value;
  if (discFilter) params.set("discipline", discFilter);
  const dictFilter = document.getElementById("dictFilter").value;
  if (dictFilter) params.set("dict_status", dictFilter);
  if (document.getElementById("mysteriesOnly").checked) params.set("mysteries_only", "true");
  if (document.getElementById("homographsOnly").checked) params.set("homographs_only", "true");
  if (document.getElementById("analyzedOnly").checked) params.set("analyzed_only", "true");
  if (document.getElementById("hideSeen") && document.getElementById("hideSeen").checked) params.set("hide_seen", "true");
  if (document.getElementById("staleOnly") && document.getElementById("staleOnly").checked) params.set("stale_only", "true");
  if (q) params.set("q", q);

  const items = await fetchJSON(`/api/clusters?${params}`);
  const list = document.getElementById("clusterList");
  if (!items.length) {
    list.innerHTML = `<div class="empty-state">No clusters match these filters. Try clicking <b>Reset</b> in the Filters bar.</div>`;
    return;
  }
  const dictBadgeHtml = (ds, extSrc) => {
    if (ds === "found_externally") {
      const tip = extSrc ? `Marked found externally in ${extSrc}` : "Marked found in an external dictionary";
      return `<span class="badge independent" style="background:#0d2d45;color:#79c0ff;border:1px solid #58a6ff88" title="${escapeHtml(tip)}">🌐 ${escapeHtml(extSrc ? extSrc.slice(0, 18) : "Found Ext.")}</span>`;
    }
    if (ds === "unattested") return `<span class="badge mystery" style="background:#573c06;color:#ffd866;border:1px solid #d2992288" title="Candidate not matched in loaded dictionaries (pre-audit; may include unlemmatized or foreign forms)">★ Dict-Unmatched</span>`;
    if (ds === "unrecorded_variant") return `<span class="badge mystery" style="background:#3e235c;color:#d2a8ff" title="Exact spelling absent, but rasm/phonetic skeleton matches a dictionary headword">★ Unrec. Variant</span>`;
    if (ds === "dozy_only") return `<span class="badge independent" style="background:#14384e;color:#79c0ff">Dozy Only</span>`;
    if (ds === "hebrew_known") return `<span class="badge independent" style="background:#1b3228;color:#7ee787" title="Recognized Hebrew/Aramaic term (Genizah code-switching)">Heb/Aram</span>`;
    if (ds === "ocr_artifact") return `<span class="badge" style="background:#4b1d1d;color:#ff8b85" title="Known upstream printed-edition OCR artifact">⚠ OCR Typo</span>`;
    return "";
  };
  const auditBadgeHtml = (av, reason, dictStatus, extSrc, llmModel, llmKnows) => {
    const unknownToModel = llmKnows === false || llmKnows === 0;
    const knownToModel = llmKnows === true || llmKnows === 1;
    const modelNote = llmModel
      ? ` [${llmModel}: ${unknownToModel ? "model did NOT know word" : (knownToModel ? "model recognized word" : "checked")}]`
      : "";
    const tipText = (reason || "") + modelNote;
    const tip = tipText ? ` title="${escapeHtml(tipText.trim())}"` : "";
    if (av === "found_externally") {
      if (dictStatus === "found_externally") return "";
      return `<span class="badge independent" style="background:#0d2d45;color:#79c0ff;border:1px solid #58a6ff88"${tip}>🌐 ${escapeHtml(extSrc ? extSrc.slice(0, 18) : "Found Ext.")}</span>`;
    }
    if (av === "known_novel_sense") return `<span class="badge mystery" style="background:#3e1f5c;color:#f0c6ff;border:1px solid #bc8cff"${tip}>✦ Novel Sense</span>`;
    if (av === "known_dossier_error") return `<span class="badge" style="background:#572318;color:#ffa198;border:1px solid #f8514988"${tip}>⚠ Dossier Error</span>`;
    if (av === "genuinely_unattested") {
      const lbl = llmModel && unknownToModel ? `★ Unknown (${escapeHtml(llmModel.split("-")[0])})` : "★ Verified Unatt.";
      return `<span class="badge mystery" style="background:#4a3500;color:#ffe28a;border:1px solid #e3b341"${tip}>${lbl}</span>`;
    }
    if (av === "known_same_meaning") return `<span class="badge independent" style="background:#132f1e;color:#7ee787"${tip}>✓ Sense OK</span>`;
    return "";
  };
  const extSignalBadgeHtml = (sig, topSrc, hitCnt, dictStatus) => {
    if (!sig || sig === "unchecked" || sig === "confirmed_external_manual" || dictStatus === "found_externally") return "";
    if (sig === "exact_headword_hit") {
      const tip = `Exact online headword found in ${topSrc || "online dictionary"} (${hitCnt || 1} hit${hitCnt === 1 ? "" : "s"}) — verify if local dictionary missed this word!`;
      return `<span class="badge" style="background:#3d2b07;color:#ffcf66;border:1px solid #f0b42999" title="${escapeHtml(tip)}">⚠ Online Hit</span>`;
    }
    if (sig === "fuzzy_or_proper_hit") {
      const tip = `Fuzzy/encyclopedic online match in ${topSrc || "web reference"} — possible variant or proper noun`;
      return `<span class="badge independent" style="background:#1c2538;color:#9ecbff;border:1px solid #58a6ff55" title="${escapeHtml(tip)}">🔍 Web Match</span>`;
    }
    if (sig === "zero_external_hits" && (dictStatus === "unattested" || dictStatus === "unrecorded_variant" || dictStatus === "dozy_only")) {
      return `<span class="badge mystery" style="background:#3a1929;color:#ff9bce;border:1px solid #f778ba88" title="Checked online dictionaries with 0 hits — strong genuinely unknown word candidate (or scribal/OCR variant)">★ 0 Web Hits</span>`;
    }
    return "";
  };
  const modelTierBadgeHtml = (tier, modelUsed) => {
    if (!tier || tier === "none") return "";
    if (tier === "dense_verified") {
      return `<span class="badge independent" style="background:#103024;color:#6ee7b7;border:1px solid #34d39988" title="Dense-verified dossier (${escapeHtml(modelUsed || "31B-MTP")})">💎 31B</span>`;
    }
    if (tier === "lightweight_moe_triage") {
      return `<span class="badge" style="background:#262934;color:#a5b4fc;border:1px solid #6366f166" title="Lightweight MoE triage dossier (${escapeHtml(modelUsed || "26B-A4B")}) — queued for dense 31B re-examination">⚡ 26B-MoE</span>`;
    }
    return "";
  };
  const showSecondScript = activeDomain === "arabic_premodern" || activeDomain === "greek_ancient";
  list.innerHTML = items.map(c => {
    const freeDictGloss = (!c.english_gloss && c.dict_meta && c.dict_meta.wiktionary_gloss) ? c.dict_meta.wiktionary_gloss : "";
    return `
    <div class="cluster-item ${c.cluster_id === selectedClusterId ? 'selected' : ''}" data-cid="${c.cluster_id}">
      <div class="cluster-row">
        <span class="roman-title">${escapeHtml(c.romanized)}</span>
        ${showSecondScript ? `<span class="ar ar-sub">${escapeHtml(c.canonical_form)}</span>` : ""}
      </div>
      ${c.english_gloss
        ? `<div class="gloss-line">${escapeHtml(c.english_gloss)}</div>`
        : (freeDictGloss ? `<div class="gloss-line" style="color:#8bd5ff;font-style:italic;font-weight:400">📖 ${escapeHtml(freeDictGloss)}</div>` : "")}
      <div class="meta-line">
        <span>${c.doc_count} docs</span>
        <span>${c.total_occurrences} occs</span>
        <span>${Object.keys(c.variant_forms).length} vars</span>
        ${dictBadgeHtml(c.dict_status, c.external_found_source || (c.dict_meta && c.dict_meta.external_found && c.dict_meta.external_found.source) || "")}
        ${extSignalBadgeHtml(c.external_dict_signal, c.external_top_source, c.external_hit_count, c.dict_status)}
        ${modelTierBadgeHtml(c.ai_model_tier, c.model_used)}
        ${auditBadgeHtml(c.audit_verdict, c.audit_reason, c.dict_status, c.external_found_source, c.llm_model_checked, c.llm_knows_word)}
        ${c.is_stale ? `<span class="badge mystery" style="background:#3e2408;color:#ffa657" title="${escapeHtml((c.stale_reasons || []).join(' · '))}">↻ new evidence</span>` : ""}
        ${c.user_note ? `<span class="badge independent" style="background:#3a3008;color:#ffd866" title="${escapeHtml(c.user_note)}">📝</span>` : ""}
        ${c.last_seen_at ? `<span style="color:var(--muted);font-size:0.68rem" title="Last inspected ${escapeHtml(formatRelativeTime(c.last_seen_at))}">👁 ${escapeHtml(formatRelativeTime(c.last_seen_at))}</span>` : ""}
        ${c.category ? `<span class="badge category">${escapeHtml(c.category)}</span>` : ""}
        ${c.is_mystery ? `<span class="badge mystery">mystery</span>` : ""}
        <span class="badge ${c.attestation_kind}">${c.attestation_kind}</span>
      </div>
    </div>`;
  }).join("");

  list.querySelectorAll(".cluster-item").forEach(el => {
    el.addEventListener("click", () => selectCluster(Number(el.dataset.cid)));
  });
}
