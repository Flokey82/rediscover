// Recipe, Method & Technical Process Sifter + Variant Family Evolution Tracker
// Hosted inside the unified "Processes & Uses" hub (3 subtabs: Variant Families, Sifter, Matrix)

let procHubTab = "families"; // families | sifter | matrix
let procActiveFamilyId = null;

// Families filter state
let procFamCategory = "";
let procFamDiscipline = "";
let procFamTier = "";
let procFamCrossOnly = false;
let procFamSubsOnly = false;
let procFamSearch = "";

// Sifter filter state
let procSiftCategory = "";
let procSiftDiscipline = "";
let procSiftUnreviewed = false;
let procSiftInFamily = false;
let procSiftVerdict = "";
let procSiftSearch = "";
let procSiftPage = 1;

const PROC_CAT_META = {
  medical_treatment: { icon: "🧪", short: "Medical Treatment", color: "#58a6ff" },
  culinary_recipe: { icon: "🍲", short: "Culinary Recipe", color: "#f0883e" },
  alchemical_procedure: { icon: "⚗️", short: "Alchemical / Chemical", color: "#bc8cff" },
  ink_dye_pigment: { icon: "🎨", short: "Ink, Dye & Pigment", color: "#f778ba" },
  metallurgy_craft: { icon: "⚒️", short: "Metallurgy & Craft", color: "#e3b341" },
  perfume_oil: { icon: "🌹", short: "Perfume, Oil & Soap", color: "#39c5cf" },
  agronomy_method: { icon: "🌾", short: "Agronomy & Farming", color: "#3fb950" },
};

const PROC_TIER_META = {
  near_identical: { label: "Near-Identical", color: "#3fb950" },
  modified_variant: { label: "Modified Variant", color: "#58a6ff" },
  cross_adaptation: { label: "Cross-Adaptation", color: "#bc8cff" },
};

const PROC_VERDICT_META = {
  verified_recipe: { label: "✓ Verified Recipe", color: "#3fb950" },
  key_variant: { label: "⭐ Key Variant", color: "#e3b341" },
  cross_craft_gem: { label: "✦ Cross-Craft Gem", color: "#bc8cff" },
  false_positive: { label: "✗ Not a Recipe", color: "#8b949e" },
};

function renderProcCatBadge(cat) {
  const m = PROC_CAT_META[cat] || { icon: "📜", short: cat || "Procedure", color: "#8b949e" };
  return `<span class="badge" style="border:1px solid ${m.color}66;color:${m.color};background:${m.color}18">${m.icon} ${escapeHtml(m.short)}</span>`;
}

function renderProcTierBadge(tier, avgSim) {
  const m = PROC_TIER_META[tier] || { label: tier || "Variant", color: "#58a6ff" };
  const pct = avgSim != null ? ` · ${Math.round(avgSim * 100)}%` : "";
  return `<span class="badge" style="border:1px solid ${m.color}66;color:${m.color};background:${m.color}15">${escapeHtml(m.label)}${pct}</span>`;
}

function renderProcVerdictBadge(cur) {
  if (!cur || !cur.verdict) return "";
  const m = PROC_VERDICT_META[cur.verdict] || { label: cur.verdict, color: "#8b949e" };
  return `<span class="badge" style="border:1px solid ${m.color}77;color:${m.color};background:${m.color}20">${escapeHtml(m.label)}</span>`;
}

function formatProcYear(v) {
  if (v.date_ce != null) {
    const ce = v.date_ce < 0 ? `${Math.abs(v.date_ce)} BCE` : `${v.date_ce} CE`;
    return activeDomain === "arabic_premodern" && v.date_ah ? `${v.date_ah} AH (${ce})` : ce;
  }
  if (v.date_ah != null) return formatDomainYear(v.date_ah, activeDomain);
  return "undated";
}

function renderProcessesHubHeader() {
  return `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.85rem;padding-bottom:0.65rem;border-bottom:1px solid var(--border)">
      <div>
        <b style="font-size:1.08rem;color:#fff">Recipes, Methods &amp; Technical Processes</b>
        <div style="color:var(--muted);font-size:0.78rem">
          Extract recipes, treatments &amp; craft procedures across manuscripts — track variants, ingredient substitutions &amp; cross-craft evolution over time.
        </div>
      </div>
      <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
        <button class="btn ${procHubTab === "families" ? "primary" : ""}" data-prochub="families">🧬 Variant Families &amp; Evolution</button>
        <button class="btn ${procHubTab === "sifter" ? "primary" : ""}" data-prochub="sifter">🃏 Procedure Sifter</button>
        <button class="btn ${procHubTab === "matrix" ? "primary" : ""}" data-prochub="matrix">📊 Process × Target Matrix</button>
      </div>
    </div>
  `;
}

async function renderProcessesHub() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `${renderProcessesHubHeader()}<div id="procHubSlot"><div class="empty-state">Loading procedures...</div></div>`;
  pane.querySelectorAll("[data-prochub]").forEach(btn => {
    btn.addEventListener("click", () => {
      procHubTab = btn.dataset.prochub;
      if (procHubTab !== "families") procActiveFamilyId = null;
      renderProcessesHub();
    });
  });

  const slot = document.getElementById("procHubSlot");
  if (procHubTab === "matrix") {
    await renderPharmacologyMatrix("", "", slot);
    return;
  }
  if (procHubTab === "sifter") {
    await renderProcedureSifter(slot);
    return;
  }
  if (procActiveFamilyId != null) {
    await renderProcedureFamilyDetail(slot, procActiveFamilyId);
    return;
  }
  await renderProcedureFamiliesList(slot);
}

async function renderProcedureFamiliesList(slot) {
  slot.innerHTML = `<div class="empty-state">Extracting &amp; clustering procedural variant families across ${escapeHtml(activeDomain)}...</div>`;
  const qs = new URLSearchParams({ domain: activeDomain, limit: "90" });
  if (procFamCategory) qs.set("category", procFamCategory);
  if (procFamDiscipline) qs.set("discipline", procFamDiscipline);
  if (procFamTier) qs.set("tier", procFamTier);
  if (procFamCrossOnly) qs.set("cross_discipline_only", "true");
  if (procFamSubsOnly) qs.set("has_substitutions", "true");
  if (procFamSearch.trim()) qs.set("q", procFamSearch.trim());

  let data;
  try {
    data = await fetchJSON(`/api/procedures/families?${qs}`);
  } catch (err) {
    slot.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load procedure families: ${escapeHtml(err.message)}</div>`;
    return;
  }

  const fams = data.families || [];
  const catCounts = data.category_counts || {};
  const cstats = data.curation_stats || {};

  const catPills = [
    `<button class="preset-pill ${!procFamCategory ? "active" : ""}" data-pf-cat="">All (${data.total_extracted || 0})</button>`,
    ...Object.entries(PROC_CAT_META).map(([k, m]) => {
      const cnt = catCounts[k] || 0;
      return `<button class="preset-pill ${procFamCategory === k ? "active" : ""}" data-pf-cat="${k}" style="${procFamCategory === k ? `border-color:${m.color};color:${m.color}` : ""}">${m.icon} ${escapeHtml(m.short)} (${cnt})</button>`;
    }),
  ].join("");

  const cardsHtml = fams.length
    ? fams.map(f => {
        const spanTxt = f.earliest_year != null && f.latest_year != null
          ? `${f.earliest_year < 0 ? Math.abs(f.earliest_year) + " BCE" : f.earliest_year + " CE"} → ${f.latest_year < 0 ? Math.abs(f.latest_year) + " BCE" : f.latest_year + " CE"}${f.year_span > 0 ? ` (Δ${f.year_span}y)` : ""}`
          : "undated / mixed";
        const discBadges = (f.disciplines || []).map(d => renderDisciplineBadge(d)).join(" ");
        const coreChips = (f.core_materials || []).slice(0, 6).map(m => `<span class="chip">${escapeHtml(m)}</span>`).join("");
        const sampleDocs = (f.variants || []).slice(0, 3).map(v => `${v.doc_title || v.doc_id}${v.date_ce != null ? " (" + v.date_ce + ")" : ""}`).join(" · ");
        return `
          <div class="occ-card clickable" data-open-fam="${f.family_id}" style="cursor:pointer;transition:border-color 0.15s">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap">
              <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
                <b style="color:#fff;font-size:0.95rem">#${f.family_id} · ${escapeHtml(f.label)}</b>
                ${renderProcCatBadge(f.category)}
                ${renderProcTierBadge(f.match_tier, f.avg_similarity)}
                ${f.is_cross_discipline ? `<span class="badge" style="border:1px solid #f778ba88;color:#f778ba;background:#f778ba18">✦ Cross-Discipline</span>` : ""}
                ${f.has_substitutions ? `<span class="badge" style="border:1px solid #e3b34188;color:#e3b341;background:#e3b34118">⇄ Ingredient Swap</span>` : ""}
              </div>
              <div style="font-size:0.76rem;color:var(--muted);white-space:nowrap">
                <b style="color:#fff">${f.variant_count}</b> variants · <b style="color:var(--accent)">${f.manuscript_count}</b> manuscripts
              </div>
            </div>
            <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;margin:0.4rem 0;font-size:0.75rem;color:var(--muted)">
              <span>🕰️ ${escapeHtml(spanTxt)}</span>
              <span>${discBadges}</span>
            </div>
            <div class="chips" style="margin-bottom:0.35rem">${coreChips}</div>
            <div style="font-size:0.74rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">
              Witnesses: ${escapeHtml(sampleDocs)}${(f.variants || []).length > 3 ? ` +${f.variants.length - 3} more` : ""}
            </div>
          </div>
        `;
      }).join("")
    : `<div class="empty-state">No variant families matched these filters. Try relaxing category, tier, or search filters — or switch to <b>Procedure Sifter</b> to browse all ${data.total_extracted || 0} extracted recipes &amp; processes.</div>`;

  slot.innerHTML = `
    <div class="chips" style="margin-bottom:0.75rem">
      <span class="chip">Extracted Procedures: <b>${(data.total_extracted || 0).toLocaleString()}</b></span>
      <span class="chip" style="border-color:var(--accent)">Variant Families: <b>${data.total_families || 0}</b></span>
      <span class="chip" style="border-color:#f778ba88">Cross-Discipline Families: <b>${data.cross_discipline_families || 0}</b></span>
      <span class="chip" style="border-color:var(--green)">Vault-Curated: <b>${cstats.total || 0}</b></span>
    </div>
    <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-bottom:0.65rem">${catPills}</div>
    <div style="display:flex;gap:0.45rem;flex-wrap:wrap;align-items:center;margin-bottom:0.85rem">
      <input id="pfSearchInput" value="${escapeHtml(procFamSearch)}" placeholder="Search ingredient, manuscript, or recipe text..." style="max-width:260px" />
      <select id="pfDiscSel" style="width:auto">
        <option value="">All Disciplines</option>
        ${Object.entries(DISCIPLINE_META).map(([k, m]) => `<option value="${k}" ${procFamDiscipline === k ? "selected" : ""}>${m.icon} ${escapeHtml(m.short)}</option>`).join("")}
      </select>
      <select id="pfTierSel" style="width:auto">
        <option value="" ${!procFamTier ? "selected" : ""}>All Match Tiers</option>
        <option value="near_identical" ${procFamTier === "near_identical" ? "selected" : ""}>Near-Identical (≥72%)</option>
        <option value="modified_variant" ${procFamTier === "modified_variant" ? "selected" : ""}>Modified Variants (48–72%)</option>
        <option value="cross_adaptation" ${procFamTier === "cross_adaptation" ? "selected" : ""}>Cross-Adaptations (&lt;48%)</option>
      </select>
      <label class="tb-check"><input type="checkbox" id="pfCrossCb" ${procFamCrossOnly ? "checked" : ""} /> ✦ Cross-Discipline Only</label>
      <label class="tb-check"><input type="checkbox" id="pfSubsCb" ${procFamSubsOnly ? "checked" : ""} /> ⇄ Ingredient Swaps</label>
      <span style="margin-left:auto;font-size:0.75rem;color:var(--muted)">Showing ${fams.length} of ${data.filtered_families || 0} families</span>
    </div>
    <div style="display:flex;flex-direction:column;gap:0.55rem">${cardsHtml}</div>
  `;

  slot.querySelectorAll("[data-pf-cat]").forEach(b => {
    b.addEventListener("click", () => {
      procFamCategory = b.dataset.pfCat;
      renderProcedureFamiliesList(slot);
    });
  });
  document.getElementById("pfDiscSel").addEventListener("change", (e) => { procFamDiscipline = e.target.value; renderProcedureFamiliesList(slot); });
  document.getElementById("pfTierSel").addEventListener("change", (e) => { procFamTier = e.target.value; renderProcedureFamiliesList(slot); });
  document.getElementById("pfCrossCb").addEventListener("change", (e) => { procFamCrossOnly = e.target.checked; renderProcedureFamiliesList(slot); });
  document.getElementById("pfSubsCb").addEventListener("change", (e) => { procFamSubsOnly = e.target.checked; renderProcedureFamiliesList(slot); });
  const sIn = document.getElementById("pfSearchInput");
  sIn.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { procFamSearch = sIn.value; renderProcedureFamiliesList(slot); }
  });
  slot.querySelectorAll("[data-open-fam]").forEach(card => {
    card.addEventListener("click", () => {
      procActiveFamilyId = Number(card.dataset.openFam);
      renderProcedureFamilyDetail(slot, procActiveFamilyId);
    });
  });
}

async function renderProcedureFamilyDetail(slot, familyId) {
  slot.innerHTML = `<div class="empty-state">Loading variant family #${familyId} evolution timeline...</div>`;
  let res;
  try {
    res = await fetchJSON(`/api/procedures/family/${familyId}?domain=${encodeURIComponent(activeDomain)}`);
  } catch (err) {
    slot.innerHTML = `<div class="empty-state" style="color:var(--red)">${escapeHtml(err.message)} <button class="btn" id="backFamErrBtn">← Back</button></div>`;
    document.getElementById("backFamErrBtn").addEventListener("click", () => { procActiveFamilyId = null; renderProcedureFamiliesList(slot); });
    return;
  }

  const f = res.family;
  const isRtl = activeDomain === "arabic_premodern";
  const spanTxt = f.earliest_year != null && f.latest_year != null
    ? `${f.earliest_year < 0 ? Math.abs(f.earliest_year) + " BCE" : f.earliest_year + " CE"} → ${f.latest_year < 0 ? Math.abs(f.latest_year) + " BCE" : f.latest_year + " CE"}${f.year_span > 0 ? ` (Δ${f.year_span} years)` : ""}`
    : "undated / mixed";

  const variantsHtml = (f.variants || []).map((v, idx) => {
    const simPct = Math.round((v.similarity_to_base || 0) * 100);
    const diffBits = [];
    if (v.is_base) {
      diffBits.push(`<span class="badge" style="border:1px solid var(--green);color:var(--green);background:#3fb95018">🌱 Earliest Base Witness (100%)</span>`);
    } else {
      diffBits.push(`<span class="badge" style="border:1px solid var(--accent);color:var(--accent)">Similarity to Base: <b>${simPct}%</b></span>`);
      (v.substitutions || []).forEach(s => {
        diffBits.push(`<span class="badge" style="border:1px solid #e3b34199;color:#e3b341;background:#e3b3411a">⇄ ${escapeHtml(s)}</span>`);
      });
      if (v.category_drift) {
        diffBits.push(`<span class="badge" style="border:1px solid #bc8cff99;color:#bc8cff;background:#bc8cff1a">🎯 Purpose Drift: ${escapeHtml(v.category_drift)}</span>`);
      }
      (v.added_materials || []).forEach(m => {
        diffBits.push(`<span class="badge" style="border:1px solid #3fb95066;color:#7ee787;background:#3fb95014">+ ${escapeHtml(m)}</span>`);
      });
      (v.dropped_materials || []).forEach(m => {
        diffBits.push(`<span class="badge" style="border:1px solid #f8514966;color:#ff948d;background:#f8514914">− ${escapeHtml(m)}</span>`);
      });
      (v.added_ops || []).forEach(op => {
        diffBits.push(`<span class="badge" style="border:1px solid #58a6ff66;color:#79c0ff">+step: ${escapeHtml(op)}</span>`);
      });
      (v.dropped_ops || []).forEach(op => {
        diffBits.push(`<span class="badge" style="border:1px solid #f8514944;color:#ffa198">−step: ${escapeHtml(op)}</span>`);
      });
    }

    const opsChain = (v.ops || []).length
      ? `<div style="font-size:0.74rem;color:var(--muted);margin:0.35rem 0">Process steps: <b style="color:#c9d6e8">${v.ops.map(o => escapeHtml(o)).join(" → ")}</b></div>`
      : "";
    const matsChips = (v.material_labels || []).slice(0, 8).map(m => `<span class="chip">${escapeHtml(m)}</span>`).join("");

    return `
      <div class="occ-card" style="border-left:3px solid ${v.is_base ? "var(--green)" : (v.substitutions && v.substitutions.length ? "#e3b341" : "var(--accent)")};padding-left:0.85rem">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap">
          <div>
            <b style="color:#fff;font-size:0.92rem">${idx + 1}. ${escapeHtml(v.doc_title || v.doc_id)}</b>
            <span style="color:var(--orange);font-size:0.78rem;margin-left:0.4rem">${escapeHtml(formatProcYear(v))}</span>
            ${v.region ? `<span style="color:var(--muted);font-size:0.76rem"> · ${escapeHtml(v.region)}</span>` : ""}
            <span style="margin-left:0.35rem">${renderDisciplineBadge(v.discipline)}</span>
            <span style="margin-left:0.2rem">${renderProcCatBadge(v.category)}</span>
            <span id="famCurBadge_${idx}" style="margin-left:0.2rem">${renderProcVerdictBadge(v.curation)}</span>
          </div>
          <div style="display:flex;gap:0.3rem;flex-wrap:wrap">
            <button class="btn" data-fam-trans="${idx}" style="padding:0.15rem 0.5rem;font-size:0.72rem">Translate</button>
            <button class="btn" data-fam-open="${idx}" style="padding:0.15rem 0.5rem;font-size:0.72rem;border-color:var(--accent);color:var(--accent)">📖 Open Passage</button>
          </div>
        </div>
        <div style="display:flex;gap:0.3rem;flex-wrap:wrap;margin:0.45rem 0">${diffBits.join("")}</div>
        ${opsChain}
        <div class="chips" style="margin-bottom:0.4rem">${matsChips}</div>
        <div id="famTransSlot_${idx}"></div>
        <div class="occ-text ${isRtl ? "ar" : ""}" style="font-size:${isRtl ? "1rem" : "0.84rem"}">${escapeHtml(v.snippet)}</div>
        <div style="display:flex;gap:0.3rem;flex-wrap:wrap;margin-top:0.5rem;align-items:center">
          <span style="font-size:0.7rem;color:var(--muted)">Vault tag:</span>
          <button class="btn" data-fam-cur="${idx}" data-verdict="verified_recipe" style="padding:0.12rem 0.45rem;font-size:0.7rem">✓ Verified</button>
          <button class="btn" data-fam-cur="${idx}" data-verdict="key_variant" style="padding:0.12rem 0.45rem;font-size:0.7rem">⭐ Key Variant</button>
          <button class="btn" data-fam-cur="${idx}" data-verdict="cross_craft_gem" style="padding:0.12rem 0.45rem;font-size:0.7rem">✦ Cross-Craft Gem</button>
          <button class="btn" data-fam-cur="${idx}" data-verdict="false_positive" style="padding:0.12rem 0.45rem;font-size:0.7rem">✗ Not a Recipe</button>
        </div>
      </div>
    `;
  }).join("");

  slot.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.75rem">
      <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap">
        <button class="btn" id="backToFamiliesBtn">← All Families</button>
        <b style="color:#fff;font-size:1.05rem">Family #${f.family_id}: ${escapeHtml(f.label)}</b>
        ${renderProcCatBadge(f.category)}
        ${renderProcTierBadge(f.match_tier, f.avg_similarity)}
      </div>
      <button class="btn primary" id="analyzeEvolutionBtn">🧠 Summarize Evolution w/ Lemonade</button>
    </div>
    <div class="chips" style="margin-bottom:0.75rem">
      <span class="chip">🕰️ Span: <b>${escapeHtml(spanTxt)}</b></span>
      <span class="chip">Manuscripts: <b>${f.manuscript_count}</b></span>
      <span class="chip">Variants: <b>${f.variant_count}</b></span>
      ${(f.core_materials || []).map(m => `<span class="chip" style="border-color:var(--accent)">Core: ${escapeHtml(m)}</span>`).join("")}
    </div>
    <div id="famEvolutionAiSlot" style="margin-bottom:0.8rem"></div>
    <div class="section-title">Chronological Variant Lineage &amp; Mutation Diffs (${(f.variants || []).length} witnesses)</div>
    <div style="display:flex;flex-direction:column;gap:0.6rem">${variantsHtml}</div>
  `;

  document.getElementById("backToFamiliesBtn").addEventListener("click", () => {
    procActiveFamilyId = null;
    renderProcedureFamiliesList(slot);
  });

  document.getElementById("analyzeEvolutionBtn").addEventListener("click", async () => {
    const btn = document.getElementById("analyzeEvolutionBtn");
    const aiSlot = document.getElementById("famEvolutionAiSlot");
    btn.disabled = true;
    btn.textContent = "🧠 Analyzing evolution...";
    aiSlot.innerHTML = `<div class="occ-card" style="border-color:#bc8cff88">Running chronological recipe/process evolution synthesis on Lemonade...</div>`;
    try {
      const model = document.getElementById("modelSelect").value || null;
      const out = await fetchJSON(`/api/procedures/family/${familyId}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ domain: activeDomain, model }),
      });
      const ev = out.evolution || {};
      const mods = (ev.key_modifications || []).map(m => `
        <div style="padding:0.35rem 0;border-bottom:1px solid var(--border);font-size:0.8rem">
          <b style="color:#fff">${escapeHtml(m.witness || "")}</b>
          <span class="badge" style="margin:0 0.35rem">${escapeHtml(m.change_type || "change")}</span>
          <span style="color:var(--text)">${escapeHtml(m.detail || "")}</span>
        </div>
      `).join("");
      aiSlot.innerHTML = `
        <div class="occ-card" style="border-color:#bc8cff;background:#161426">
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.4rem">
            <b style="color:#fff;font-size:0.98rem">🧬 ${escapeHtml(ev.family_title || f.label)}</b>
            <span style="font-size:0.72rem;color:var(--muted)">Model: ${escapeHtml(out.model_used || "")}</span>
          </div>
          ${ev.archetype_purpose ? `<div style="color:var(--green);font-weight:600;font-size:0.84rem;margin-bottom:0.4rem">${escapeHtml(ev.archetype_purpose)}</div>` : ""}
          ${ev.evolution_narrative ? `<div style="font-size:0.84rem;color:var(--text);line-height:1.5;margin-bottom:0.5rem">${escapeHtml(ev.evolution_narrative)}</div>` : ""}
          ${(ev.core_backbone || []).length ? `<div class="chips" style="margin-bottom:0.5rem">${ev.core_backbone.map(b => `<span class="chip">${escapeHtml(b)}</span>`).join("")}</div>` : ""}
          ${mods ? `<div style="margin:0.45rem 0">${mods}</div>` : ""}
          ${ev.historical_drivers ? `<div style="font-size:0.78rem;color:#e3b341;margin-top:0.45rem"><b>Historical Drivers:</b> ${escapeHtml(ev.historical_drivers)}</div>` : ""}
        </div>
      `;
      btn.disabled = false;
      btn.textContent = "🧠 Re-run Evolution Analysis";
    } catch (err) {
      aiSlot.innerHTML = `<div class="occ-card" style="border-color:var(--red);color:#ff8b85">Evolution analysis failed: ${escapeHtml(err.message)}</div>`;
      btn.disabled = false;
      btn.textContent = "🧠 Retry Evolution Analysis";
    }
  });

  slot.querySelectorAll("[data-fam-open]").forEach(btn => {
    btn.addEventListener("click", () => {
      const v = f.variants[Number(btn.dataset.famOpen)];
      if (v) openManuscriptAtPassage(v.doc_id, v.seq_idx);
    });
  });

  slot.querySelectorAll("[data-fam-trans]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.famTrans);
      const v = f.variants[idx];
      if (!v) return;
      btn.disabled = true;
      btn.textContent = "...";
      try {
        const model = document.getElementById("modelSelect").value || null;
        const tr = await fetchJSON("/api/translate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            arabic_text: v.snippet,
            target_term: f.label,
            model,
            passage_id: v.passage_id,
            domain: activeDomain,
          }),
        });
        registerTooltipTerms(tr.crosslink_terms);
        const target = document.getElementById(`famTransSlot_${idx}`);
        target.innerHTML = `<div class="occ-en" style="margin-bottom:0.4rem">${renderLinkedEnglish(tr.english, tr.english_links)}</div>`;
        bindCrosslinks(target);
        btn.remove();
      } catch {
        btn.disabled = false;
        btn.textContent = "Retry";
      }
    });
  });

  slot.querySelectorAll("[data-fam-cur]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.famCur);
      const v = f.variants[idx];
      if (!v) return;
      const verdict = btn.dataset.verdict;
      try {
        const out = await fetchJSON("/api/procedures/curate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            domain: activeDomain,
            proc_id: v.proc_id,
            doc_id: v.doc_id,
            seq_idx: v.seq_idx,
            verdict,
            title: v.title || "",
          }),
        });
        const badge = document.getElementById(`famCurBadge_${idx}`);
        if (badge) badge.innerHTML = renderProcVerdictBadge(out.saved);
      } catch (err) {
        alert("Failed to save tag: " + err.message);
      }
    });
  });
}

async function renderProcedureSifter(slot) {
  slot.innerHTML = `<div class="empty-state">Loading Procedure &amp; Recipe Sifter for ${escapeHtml(activeDomain)}...</div>`;
  const qs = new URLSearchParams({
    domain: activeDomain,
    page: String(procSiftPage),
    page_size: "20",
  });
  if (procSiftCategory) qs.set("category", procSiftCategory);
  if (procSiftDiscipline) qs.set("discipline", procSiftDiscipline);
  if (procSiftUnreviewed) qs.set("only_unreviewed", "true");
  if (procSiftInFamily) qs.set("only_in_family", "true");
  if (procSiftVerdict) qs.set("verdict", procSiftVerdict);
  if (procSiftSearch.trim()) qs.set("q", procSiftSearch.trim());

  let data;
  try {
    data = await fetchJSON(`/api/procedures/sifter?${qs}`);
  } catch (err) {
    slot.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load procedure sifter: ${escapeHtml(err.message)}</div>`;
    return;
  }

  const items = data.items || [];
  const cstats = data.curation_stats || {};
  const isRtl = activeDomain === "arabic_premodern";

  const cardsHtml = items.length
    ? items.map((p, idx) => {
        const effCat = p.effective_category || p.category;
        const cur = p.curation || null;
        const opsTxt = (p.ops || []).length ? p.ops.map(o => escapeHtml(o)).join(" → ") : "—";
        return `
          <div class="occ-card" id="siftCard_${idx}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap">
              <div>
                <b style="color:#fff;font-size:0.9rem">${escapeHtml(p.doc_title || p.doc_id)}</b>
                <span style="color:var(--orange);font-size:0.77rem;margin-left:0.35rem">${escapeHtml(formatProcYear(p))}</span>
                ${p.region ? `<span style="color:var(--muted);font-size:0.74rem"> · ${escapeHtml(p.region)}</span>` : ""}
                <span style="margin-left:0.3rem">${renderDisciplineBadge(p.discipline)}</span>
                <span style="margin-left:0.2rem" id="siftCatBadge_${idx}">${renderProcCatBadge(effCat)}</span>
                <span style="margin-left:0.2rem" id="siftVerBadge_${idx}">${renderProcVerdictBadge(cur)}</span>
              </div>
              <div style="display:flex;gap:0.3rem;flex-wrap:wrap">
                ${p.family_id ? `<button class="btn" data-sift-fam="${p.family_id}" style="padding:0.15rem 0.5rem;font-size:0.72rem;border-color:#bc8cff88;color:#d2b4ff">🧬 Family #${p.family_id}</button>` : ""}
                <button class="btn" data-sift-trans="${idx}" style="padding:0.15rem 0.5rem;font-size:0.72rem">Translate</button>
                <button class="btn" data-sift-open="${idx}" style="padding:0.15rem 0.5rem;font-size:0.72rem;border-color:var(--accent);color:var(--accent)">📖 Open Passage</button>
              </div>
            </div>
            <div style="font-size:0.75rem;color:var(--muted);margin:0.35rem 0">
              Steps: <b style="color:#c9d6e8">${opsTxt}</b> · Score: <b>${p.proc_score}</b>
            </div>
            <div class="chips" style="margin-bottom:0.4rem">
              ${(p.material_labels || []).slice(0, 8).map(m => `<span class="chip">${escapeHtml(m)}</span>`).join("")}
            </div>
            <div id="siftTransSlot_${idx}"></div>
            <div class="occ-text ${isRtl ? "ar" : ""}" style="font-size:${isRtl ? "1rem" : "0.84rem"}">${escapeHtml(p.snippet)}</div>
            <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-top:0.55rem;align-items:center">
              <select id="siftCatSel_${idx}" style="width:auto;font-size:0.72rem;padding:0.15rem 0.35rem" title="Override category if misclassified">
                ${Object.entries(PROC_CAT_META).map(([k, m]) => `<option value="${k}" ${effCat === k ? "selected" : ""}>${m.icon} ${escapeHtml(m.short)}</option>`).join("")}
              </select>
              <input id="siftNote_${idx}" value="${escapeHtml(cur && cur.note ? cur.note : "")}" placeholder="Optional note (e.g. 'iron-gall ink variant')..." style="max-width:220px;font-size:0.74rem;padding:0.18rem 0.45rem" />
              <button class="btn primary" data-sift-cur="${idx}" data-verdict="verified_recipe" style="padding:0.15rem 0.5rem;font-size:0.72rem">✓ Verified</button>
              <button class="btn" data-sift-cur="${idx}" data-verdict="key_variant" style="padding:0.15rem 0.5rem;font-size:0.72rem;border-color:#e3b34188;color:#e3b341">⭐ Key Variant</button>
              <button class="btn" data-sift-cur="${idx}" data-verdict="cross_craft_gem" style="padding:0.15rem 0.5rem;font-size:0.72rem;border-color:#bc8cff88;color:#d2b4ff">✦ Cross-Craft</button>
              <button class="btn" data-sift-cur="${idx}" data-verdict="false_positive" style="padding:0.15rem 0.5rem;font-size:0.72rem">✗ Not a Recipe</button>
            </div>
          </div>
        `;
      }).join("")
    : `<div class="empty-state">No procedures matched your sifter filters.</div>`;

  slot.innerHTML = `
    <div class="chips" style="margin-bottom:0.7rem">
      <span class="chip">Matched: <b>${data.total || 0}</b></span>
      <span class="chip" style="border-color:var(--green)">✓ Verified: <b>${cstats.verified_recipe || 0}</b></span>
      <span class="chip" style="border-color:#e3b34188">⭐ Key Variants: <b>${cstats.key_variant || 0}</b></span>
      <span class="chip" style="border-color:#bc8cff88">✦ Cross-Craft Gems: <b>${cstats.cross_craft_gem || 0}</b></span>
      <span class="chip">✗ Excluded: <b>${cstats.false_positive || 0}</b></span>
    </div>
    <div style="display:flex;gap:0.45rem;flex-wrap:wrap;align-items:center;margin-bottom:0.8rem">
      <input id="psSearchInput" value="${escapeHtml(procSiftSearch)}" placeholder="Search recipe text, material, step, or book..." style="max-width:250px" />
      <select id="psCatSel" style="width:auto">
        <option value="">All Categories</option>
        ${Object.entries(PROC_CAT_META).map(([k, m]) => `<option value="${k}" ${procSiftCategory === k ? "selected" : ""}>${m.icon} ${escapeHtml(m.short)}</option>`).join("")}
      </select>
      <select id="psDiscSel" style="width:auto">
        <option value="">All Disciplines</option>
        ${Object.entries(DISCIPLINE_META).map(([k, m]) => `<option value="${k}" ${procSiftDiscipline === k ? "selected" : ""}>${m.icon} ${escapeHtml(m.short)}</option>`).join("")}
      </select>
      <select id="psVerdSel" style="width:auto">
        <option value="" ${!procSiftVerdict ? "selected" : ""}>Any Status</option>
        <option value="verified_recipe" ${procSiftVerdict === "verified_recipe" ? "selected" : ""}>✓ Verified Recipes</option>
        <option value="key_variant" ${procSiftVerdict === "key_variant" ? "selected" : ""}>⭐ Key Variants</option>
        <option value="cross_craft_gem" ${procSiftVerdict === "cross_craft_gem" ? "selected" : ""}>✦ Cross-Craft Gems</option>
        <option value="false_positive" ${procSiftVerdict === "false_positive" ? "selected" : ""}>✗ Not a Recipe</option>
      </select>
      <label class="tb-check"><input type="checkbox" id="psUnrevCb" ${procSiftUnreviewed ? "checked" : ""} /> Unreviewed Only</label>
      <label class="tb-check"><input type="checkbox" id="psInFamCb" ${procSiftInFamily ? "checked" : ""} /> In Variant Family</label>
    </div>
    <div style="display:flex;flex-direction:column;gap:0.55rem">${cardsHtml}</div>
    <div style="display:flex;justify-content:center;align-items:center;gap:0.6rem;margin-top:0.9rem">
      <button class="btn" id="psPrevPage" ${data.page <= 1 ? "disabled" : ""}>← Prev</button>
      <span style="font-size:0.78rem;color:var(--muted)">Page <b>${data.page}</b> / ${data.total_pages}</span>
      <button class="btn" id="psNextPage" ${data.page >= data.total_pages ? "disabled" : ""}>Next →</button>
    </div>
  `;

  document.getElementById("psCatSel").addEventListener("change", (e) => { procSiftCategory = e.target.value; procSiftPage = 1; renderProcedureSifter(slot); });
  document.getElementById("psDiscSel").addEventListener("change", (e) => { procSiftDiscipline = e.target.value; procSiftPage = 1; renderProcedureSifter(slot); });
  document.getElementById("psVerdSel").addEventListener("change", (e) => { procSiftVerdict = e.target.value; procSiftPage = 1; renderProcedureSifter(slot); });
  document.getElementById("psUnrevCb").addEventListener("change", (e) => { procSiftUnreviewed = e.target.checked; procSiftPage = 1; renderProcedureSifter(slot); });
  document.getElementById("psInFamCb").addEventListener("change", (e) => { procSiftInFamily = e.target.checked; procSiftPage = 1; renderProcedureSifter(slot); });
  const psIn = document.getElementById("psSearchInput");
  psIn.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { procSiftSearch = psIn.value; procSiftPage = 1; renderProcedureSifter(slot); }
  });
  document.getElementById("psPrevPage").addEventListener("click", () => { if (procSiftPage > 1) { procSiftPage--; renderProcedureSifter(slot); } });
  document.getElementById("psNextPage").addEventListener("click", () => { if (procSiftPage < data.total_pages) { procSiftPage++; renderProcedureSifter(slot); } });

  slot.querySelectorAll("[data-sift-fam]").forEach(btn => {
    btn.addEventListener("click", () => {
      procHubTab = "families";
      procActiveFamilyId = Number(btn.dataset.siftFam);
      renderProcessesHub();
    });
  });

  slot.querySelectorAll("[data-sift-open]").forEach(btn => {
    btn.addEventListener("click", () => {
      const p = items[Number(btn.dataset.siftOpen)];
      if (p) openManuscriptAtPassage(p.doc_id, p.seq_idx);
    });
  });

  slot.querySelectorAll("[data-sift-trans]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.siftTrans);
      const p = items[idx];
      if (!p) return;
      btn.disabled = true;
      btn.textContent = "...";
      try {
        const model = document.getElementById("modelSelect").value || null;
        const tr = await fetchJSON("/api/translate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            arabic_text: p.snippet,
            target_term: p.title || "",
            model,
            passage_id: p.passage_id,
            domain: activeDomain,
          }),
        });
        registerTooltipTerms(tr.crosslink_terms);
        const target = document.getElementById(`siftTransSlot_${idx}`);
        target.innerHTML = `<div class="occ-en" style="margin-bottom:0.4rem">${renderLinkedEnglish(tr.english, tr.english_links)}</div>`;
        bindCrosslinks(target);
        btn.remove();
      } catch {
        btn.disabled = false;
        btn.textContent = "Retry";
      }
    });
  });

  slot.querySelectorAll("[data-sift-cur]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.siftCur);
      const p = items[idx];
      if (!p) return;
      const verdict = btn.dataset.verdict;
      const customCategory = document.getElementById(`siftCatSel_${idx}`).value;
      const note = document.getElementById(`siftNote_${idx}`).value;
      try {
        const out = await fetchJSON("/api/procedures/curate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            domain: activeDomain,
            proc_id: p.proc_id,
            doc_id: p.doc_id,
            seq_idx: p.seq_idx,
            verdict,
            custom_category: customCategory,
            title: p.title || "",
            note,
          }),
        });
        const vb = document.getElementById(`siftVerBadge_${idx}`);
        if (vb) vb.innerHTML = renderProcVerdictBadge(out.saved);
        const cb = document.getElementById(`siftCatBadge_${idx}`);
        if (cb) cb.innerHTML = renderProcCatBadge(customCategory || p.category);
      } catch (err) {
        alert("Failed to save curation: " + err.message);
      }
    });
  });
}
