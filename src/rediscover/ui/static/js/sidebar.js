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
  const dictBadgeHtml = (ds) => {
    if (ds === "unattested") return `<span class="badge mystery" style="background:#573c06;color:#ffd866;border:1px solid #d2992288">★ Not in Dicts</span>`;
    if (ds === "unrecorded_variant") return `<span class="badge mystery" style="background:#3e235c;color:#d2a8ff">★ Unrec. Variant</span>`;
    if (ds === "dozy_only") return `<span class="badge independent" style="background:#14384e;color:#79c0ff">Dozy Only</span>`;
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
        ${dictBadgeHtml(c.dict_status)}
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
