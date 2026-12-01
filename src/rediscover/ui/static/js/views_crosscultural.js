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

function drawCrossCulturalLists() {
  if (!cachedXcultData) return;
  const filterMode = (document.getElementById("xcultFilterMode") || {}).value || "all";
  const q = ((document.getElementById("xcultSearch") || {}).value || "").trim().toLowerCase();
  let bridges = cachedXcultData.cognate_bridges || [];
  if (filterMode === "trilingual") bridges = bridges.filter(b => b.is_trilingual);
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
      (b.latin && (b.latin.canonical_form || "").toLowerCase().includes(q))
    );
  }
  const slot = document.getElementById("xcultBridgesSlot");
  if (!slot) return;
  slot.innerHTML = bridges.length ? bridges.map(b => {
    const chain = (b.propagation_timeline || []).map((st, idx) => {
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
    const latinBtn = b.latin
      ? `<button class="btn" data-jump-domain="latin_medieval" data-jump-cid="${b.latin.cluster_id}" style="padding:0.14rem 0.5rem;font-size:0.71rem;border-color:#3fb95066;color:#7ee787">Latin (${b.latin.doc_count}d)</button>`
      : "";
    return `
      <div style="background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:0.7rem 0.85rem;margin-bottom:0.55rem">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem">
          <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
            <b style="font-size:0.94rem;color:#39c5cf">${escapeHtml(b.greek.romanized)}</b>
            <span style="color:var(--muted)">↔</span>
            <b style="font-size:0.94rem;color:var(--accent)">${escapeHtml(b.arabic.romanized)}</b>
            <span class="ar" style="font-size:1rem;color:var(--muted)">(${escapeHtml(b.arabic.canonical_form)})</span>
            ${b.latin ? `<span style="color:var(--muted)">↔</span> <b style="font-size:0.94rem;color:#7ee787">${escapeHtml(b.latin.canonical_form)}</b>` : ""}
            ${b.known_meaning ? `<span style="color:#a5d6ff;font-size:0.82rem">— ${escapeHtml(b.known_meaning)}</span>` : ""}
            ${b.is_trilingual ? `<span class="badge independent" style="border-color:#3fb950;color:#7ee787" title="How the Latin side was linked">3-Way Live · ${escapeHtml(({exact_hint: "lexicon", phonetic_hint: "lexicon (spelling variant)", stem_hint: "lexicon (inflection)", skeleton: "phonetic", english_pivot: "via English gloss — needs review"})[b.latin_match_kind] || b.latin_match_kind || "")}</span>` : ""}
            <span class="badge ${b.is_unknown_discovery ? "mystery" : "independent"}">${b.is_unknown_discovery ? "★ Discovered Phonetic Loanword" : "Known Bridge"}</span>
          </div>
          <div style="display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap">
            <span class="chip" style="font-size:0.71rem;border-color:#e3b34166;color:#ffd866">First Mention: <b>${escapeHtml(b.first_mention_year)}</b> (${escapeHtml(b.first_mention_culture)})</span>
            ${b.propagation_span_years ? `<span class="chip" style="font-size:0.71rem" title="Span and strata count only dated witnesses (estimates excluded)">${b.propagation_span_years.toLocaleString()} yr span · ${b.dated_strata ?? b.culture_count} dated strata</span>` : ""}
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

  const totalUnknown = (data.unknown_translation_candidates || []).length + (data.unknown_latin_candidates || []).length;

  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.75rem">
      <div>
        <h2 style="margin:0 0 0.25rem;font-size:1.05rem">3-Way Cross-Language Linking, First-Mention Propagation (BCE → CE) &amp; Unknown Translations</h2>
        <div style="font-size:0.78rem;color:var(--muted)">
          Unifies live <b>Ancient Greek</b> (${data.greek_clusters_scanned.toLocaleString()} clusters) ↔ <b>Syriac</b> ↔ <b>Classical Arabic / Genizah / Cookbooks / OCR</b> (${data.arabic_clusters_scanned.toLocaleString()} clusters) ↔ <b>Live Classical &amp; Medieval Latin</b> (${(data.latin_clusters_scanned || 0).toLocaleString()} clusters) on one BCE→CE timeline.
        </div>
      </div>
    </div>

    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,155px),1fr));gap:0.55rem;margin-bottom:0.85rem">
      <div style="background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:0.55rem 0.7rem">
        <div style="font-size:0.7rem;color:var(--muted);text-transform:uppercase">Cross-Lang Bridges</div>
        <div style="font-size:1.25rem;font-weight:700;color:var(--accent)">${data.cognate_bridge_count}</div>
        <div style="font-size:0.7rem;color:#7ee787"><b>${data.trilingual_bridge_count || 0}</b> live 3-way Greek+Arabic+Latin</div>
      </div>
      <div style="background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:0.55rem 0.7rem">
        <div style="font-size:0.7rem;color:var(--muted);text-transform:uppercase">Unknown Translations</div>
        <div style="font-size:1.25rem;font-weight:700;color:var(--gold)">${totalUnknown}</div>
        <div style="font-size:0.7rem;color:var(--muted)">${(data.unknown_translation_candidates || []).length} Ar↔Gr · ${(data.unknown_latin_candidates || []).length} Ar↔Lat</div>
      </div>
      <div style="background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:0.55rem 0.7rem">
        <div style="font-size:0.7rem;color:var(--muted);text-transform:uppercase">Earliest First-Mention Culture (Top Bridges)</div>
        <div style="font-size:0.8rem;color:var(--text);margin-top:0.25rem;line-height:1.4">${fmSummary}</div>
      </div>
    </div>

    <div style="display:flex;gap:0.5rem;align-items:center;flex-wrap:wrap;margin-bottom:0.65rem">
      <select id="xcultFilterMode" style="width:auto;min-width:180px;max-width:100%">
        <option value="all">All Cross-Language Bridges (${(data.cognate_bridges || []).length} shown)</option>
        <option value="trilingual">★ Live 3-Way Greek ↔ Arabic ↔ Latin (${data.trilingual_bridge_count || 0})</option>
        <option value="known">Known Greco-Arabic-Latin Bridges</option>
        <option value="discovered">★ Newly Discovered Phonetic Loanwords</option>
      </select>
      <input id="xcultSearch" placeholder="Filter by English gloss, Greek, Arabic, or Latin..." style="max-width:340px" />
    </div>

    <div class="section-title" style="margin-top:0.2rem">${prov("algorithm")}1. Cross-Cultural Propagation Chains (Greek ↔ Syriac ↔ Arabic ↔ Genizah ↔ Live Latin)</div>
    <div id="xcultBridgesSlot"></div>

    <div class="section-title" style="margin-top:1.1rem">${prov("algorithm")}2. Potential Unknown Non-Cognate Translations (2nd-Order Recipe-Guild Anchor Projection)</div>
    <div style="font-size:0.76rem;color:var(--muted);margin-bottom:0.5rem">
      <b>Working Hypothesis:</b> Pairs with <i>zero spelling similarity</i> that repeatedly co-occur alongside the exact same anchor drugs across Greek, Arabic, and Latin recipes — surfacing potential calques, native translations, or pharmacological equivalents!
    </div>
    <div id="xcultUnknownSlot">${unknownRows}${unknownLatinRows}${!unknownRows && !unknownLatinRows ? `<div class="empty-state">No non-cognate candidates found yet.</div>` : ""}</div>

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
