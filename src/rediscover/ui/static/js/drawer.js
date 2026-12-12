function renderClusterDetail(d) {
  registerTooltipTerms(d.crosslink_terms);
  const trailHtml = navTrail.length > 1
    ? `<div class="breadcrumb-bar" style="display:flex">` +
      `<span class="crumb" data-crumb-back="1">← Back</span>` +
      navTrail.slice(-5).map((step, i, arr) =>
        i === arr.length - 1
          ? `<span style="color:#fff;font-weight:600">${escapeHtml(step.label)}</span>`
          : `<span class="crumb" data-crumb-cid="${step.cluster_id}">${escapeHtml(step.label)}</span> <span>›</span>`
      ).join(" ") +
      `</div>`
    : "";

  document.getElementById("drawerHeader").innerHTML = `
    ${trailHtml}
    <div class="cluster-row">
      <span class="roman-title" style="font-size:1.1rem">${escapeHtml(d.romanized)}</span>
      <span class="ar" style="font-size:1.25rem;color:#fff">${escapeHtml(d.canonical_form)}</span>
      <span class="ar rasm-pill" title="Dotless rasm skeleton">${escapeHtml(d.variant_key)}</span>
    </div>
    <div style="display:flex;gap:0.45rem;margin-top:0.2rem">
      <button class="btn primary" id="analyzeBtn" style="flex:1">
        ${d.dossier && d.dossier.english_gloss ? "Re-analyze &amp; Translate with Lemonade" : "Analyze &amp; Translate with Lemonade"}
      </button>
    </div>
  `;

  document.querySelectorAll("[data-crumb-back]").forEach(el => {
    el.addEventListener("click", () => {
      if (navTrail.length > 1) {
        navTrail.pop();
        const prev = navTrail[navTrail.length - 1];
        selectCluster(prev.cluster_id, false);
      }
    });
  });
  document.querySelectorAll("[data-crumb-cid]").forEach(el => {
    el.addEventListener("click", () => {
      const targetId = Number(el.dataset.crumbCid);
      const idx = navTrail.findIndex(x => x.cluster_id === targetId);
      if (idx >= 0) navTrail = navTrail.slice(0, idx + 1);
      selectCluster(targetId, false);
    });
  });

  const dos = d.dossier;
  const revs = d.revisions || [];
  const stale = d.staleness || {};
  const lastEvo = d.last_evolution || null;

  const evolutionToastHtml = lastEvo && lastEvo.change_kind && lastEvo.change_kind !== "initial" ? (
    lastEvo.archived_old
      ? `<div style="background:#1c1630;border:1px solid #bc8cff88;border-radius:8px;padding:0.5rem 0.65rem;margin-bottom:0.6rem;font-size:0.78rem;color:#e0c8ff">
           <b>🧬 Interpretation Evolved (previous version preserved):</b> ${escapeHtml(lastEvo.change_summary || "")}
         </div>`
      : `<div style="background:#12241c;border:1px solid #3fb95055;border-radius:8px;padding:0.45rem 0.65rem;margin-bottom:0.6rem;font-size:0.77rem;color:#9be9a8">
           <b>✓ Evidence Snapshot Updated:</b> ${escapeHtml(lastEvo.change_summary || "Core interpretation unchanged — stylistic rephrasing discarded.")}
         </div>`
  ) : "";

  const staleBannerHtml = stale.is_stale && (stale.reasons || []).length ? `
    <div class="stale-banner">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;flex-wrap:wrap">
        <span><b>↻ New Evidence Available:</b> ${escapeHtml(stale.reasons.join(" · "))}</span>
        <button class="btn primary" id="reanalyzeStaleInlineBtn" style="padding:0.15rem 0.5rem;font-size:0.71rem">↻ Re-analyze</button>
      </div>
    </div>` : "";

  const revHistoryHtml = revs.length ? `
    <details style="margin-top:0.5rem;border-top:1px solid var(--border);padding-top:0.4rem">
      <summary style="cursor:pointer;font-size:0.75rem;color:#d2a8ff;font-weight:600">🧬 Interpretation Evolution History (${revs.length} previous version${revs.length > 1 ? "s" : ""})</summary>
      <div style="display:flex;flex-direction:column;gap:0.35rem;margin-top:0.4rem">
        ${revs.map(r => `
          <div style="background:#171326;border:1px solid #bc8cff44;border-radius:6px;padding:0.45rem 0.55rem;font-size:0.75rem">
            <div style="display:flex;justify-content:space-between;gap:0.4rem">
              <b style="color:#ffb4a2">v${r.version_num}: ${escapeHtml(r.english_gloss)}</b>
              <span style="color:var(--muted);font-size:0.69rem">${escapeHtml(r.created_at || "")}</span>
            </div>
            <div style="color:#ffd866;font-size:0.72rem;margin:0.15rem 0">Why evolved: ${escapeHtml(r.change_summary)}</div>
            <div style="color:#c9d6e8">${escapeHtml(r.summary)}</div>
          </div>
        `).join("")}
      </div>
    </details>` : "";

  const dossierHtml = dos && dos.english_gloss ? `
    <div class="dossier-box" style="${dos.human_verified ? "border-color:#3fb950" : ""}">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem">
        <div class="dossier-gloss">${escapeHtml(dos.english_gloss)}</div>
        ${dos.human_verified ? `<span class="badge independent" style="background:#153621;color:#7ee787;white-space:nowrap">✓ Human Verified</span>` : `<span class="badge independent" style="white-space:nowrap">AI Hypothesis</span>`}
      </div>
      <div class="meta-line" style="margin-top:0">
        <span class="badge category">${escapeHtml(dos.category)}</span>
        ${dos.is_mystery ? `<span class="badge mystery">Unidentified / Mystery</span>` : ""}
        <span>Confidence: <b>${escapeHtml(dos.confidence)}</b></span>
        ${dos.semantic_mean_sim != null ? `<span>Embed sim: <b>${dos.semantic_mean_sim}</b>${dos.homograph_flag ? " ⚠️ possible homograph" : ""}</span>` : ""}
      </div>
      <div class="dossier-summary">${escapeHtml(dos.summary)}</div>
      <div class="dossier-etym"><b>Etymology &amp; Variants:</b> ${escapeHtml(dos.etymology_and_variants)}</div>
      ${dos.curator_note ? `<div style="font-size:0.78rem;color:#7ee787;margin-top:0.35rem"><b>Curator Note:</b> ${escapeHtml(dos.curator_note)}</div>` : ""}
      <div style="font-size:0.7rem;color:var(--muted);margin-top:0.4rem;display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap">
        <span>Model: ${escapeHtml(dos.model_used)}</span>
        ${dos.ai_model_tier === "dense_verified"
          ? `<span class="badge independent" style="background:#103024;color:#6ee7b7;border:1px solid #34d39988;font-size:0.65rem">💎 dense_verified</span>`
          : (dos.ai_model_tier === "lightweight_moe_triage"
            ? `<span class="badge" style="background:#262934;color:#a5b4fc;border:1px solid #6366f166;font-size:0.65rem">⚡ lightweight_moe_triage</span>`
            : "")}
        ${dos.updated_at || dos.created_at ? `<span>· Analyzed ${escapeHtml(formatRelativeTime(dos.updated_at || dos.created_at))} (${escapeHtml(dos.updated_at || dos.created_at)})</span>` : ""}
      </div>
      ${revHistoryHtml}
    </div>
  ` : "";

  const classicalHtml = (d.classical_etymons || []).length
    ? d.classical_etymons.map(g => `
        <div class="tl-row" style="flex-direction:column;gap:0.15rem;margin-top:0.25rem;border-left:3px solid var(--accent);padding-left:0.55rem">
          <div><b style="color:var(--accent)">Greek:</b> <span style="font-size:0.95rem;color:#fff">${escapeHtml(g.greek)}</span> (<i>${escapeHtml(g.greek_translit)}</i>) &nbsp;→&nbsp; <b style="color:var(--gold)">Med. Latin:</b> <i>${escapeHtml(g.latin)}</i></div>
          <div style="font-size:0.74rem;color:var(--muted)">${escapeHtml(g.english)} <span class="badge independent">${escapeHtml(g.match_type)}</span></div>
        </div>
      `).join("")
    : "";

  const variantsHtml = Object.entries(d.variant_forms)
    .map(([k, v]) => {
      const rom = (d.variant_forms_romanized || {})[k] || "";
      return `<span class="chip">${escapeHtml(rom)} · <span class="ar">${escapeHtml(k)}</span> <small>(${v})</small></span>`;
    })
    .join("");

  const guildHtml = (d.guild_neighbors || []).length
    ? d.guild_neighbors.map(n =>
        `<span class="chip clickable" data-xlink="${n.neighbor_id}">${escapeHtml(n.english_gloss || n.romanized)} · <span class="ar">${escapeHtml(n.canonical_form)}</span> <small>(${n.co_doc_count}d)</small></span>`
      ).join("")
    : `<span style="color:var(--muted);font-size:0.8rem">No strong guild neighbors yet.</span>`;

  const syriacHtml = (d.syriac_cognates || []).length
    ? d.syriac_cognates.map(s => {
        const tag = s.match_type === "exact_consonant_skeleton" ? "exact skel" : "d/r shift";
        const docsStr = (s.docs || []).slice(0, 2).join("; ");
        return `<div class="tl-row" style="flex-direction:column;gap:0.2rem;margin-top:0.25rem">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem">
            <span><b style="color:var(--purple)">${escapeHtml(s.romanized)}</b> · <span class="ar" style="font-size:1.05rem">${escapeHtml(s.syriac)}</span></span>
            <span class="badge independent">${escapeHtml(tag)} · ${s.count}×</span>
          </div>
          <div style="font-size:0.74rem;color:var(--muted)">${escapeHtml(docsStr || "Digital Syriac Corpus")}</div>
        </div>`;
      }).join("")
    : `<span style="color:var(--muted);font-size:0.78rem">No close Syriac consonant-skeleton cognates indexed for this root.</span>`;

  const tlHtml = d.documents.map(doc => `
    <div class="tl-row clickable" data-open-ms-doc="${escapeHtml(doc.doc_id)}" title="Open ${escapeHtml(doc.doc_id)} in Manuscripts Workbench">
      <span><b>${formatDomainYear(doc.date_ah, activeDomain)}</b> · <span style="color:var(--accent);text-decoration:underline">${escapeHtml(doc.doc_id)}</span> ${doc.discipline ? renderDisciplineBadge(doc.discipline, true) : ""}</span>
      <span style="color:var(--muted)">${escapeHtml(doc.region || "—")}</span>
    </div>
  `).join("");

  const isRtl = activeDomain === "arabic_premodern";
  const canTranslate = activeDomain === "arabic_premodern" || activeDomain === "greek_ancient" || activeDomain === "latin_medieval";
  const occHtml = d.occurrences.map((o, idx) => {
    const isFlagged = Boolean(o.user_flag && o.user_flag.status !== "verified_clean");
    const isSuspect = Boolean(o.ocr_suspect) && (!o.user_flag || o.user_flag.status !== "verified_clean");
    const suspectBadge = isSuspect
      ? `<span class="badge mystery" style="background:#5a370d;color:#f7c572" title="Auto-detected upstream dirty OCR (${escapeHtml((o.ocr_reasons || []).join(", "))})">⚠ Suspect OCR</span>`
      : "";
    const seqAttr = o.seq_idx != null ? `data-open-passage-seq="${o.seq_idx}"` : "";
    return `
    <div class="occ-card ${isFlagged ? "flagged-occ-card" : ""}" style="${isFlagged ? "border-color:#f85149" : (isSuspect ? "border-color:#d2992288" : "")}">
      <div class="occ-meta" style="flex-wrap:wrap;gap:0.35rem">
        <span><b class="clickable" data-open-passage-doc="${escapeHtml(o.doc_id)}" ${seqAttr} style="color:var(--accent);text-decoration:underline;cursor:pointer" title="Open this exact passage in the Manuscript Reader">${escapeHtml(o.doc_id)}</b> (${formatDomainYear(o.date_ah, activeDomain)} · ${escapeHtml(o.region || "—")}) ${suspectBadge}</span>
        <span style="display:flex;gap:0.3rem;align-items:center;flex-wrap:wrap">
          <button class="btn" data-open-passage-doc="${escapeHtml(o.doc_id)}" ${seqAttr} style="padding:0.12rem 0.45rem;font-size:0.7rem;border-color:#3fb95066;color:#7ee787" title="Open this exact passage inside the full Manuscript Reader">📖 Open in MS</button>
          ${o.iiif_url ? `<button class="btn" data-iiif-doc="${escapeHtml(o.doc_id)}" data-iiif-url="${escapeHtml(o.iiif_url)}" style="padding:0.12rem 0.45rem;font-size:0.7rem;border-color:#58a6ff66;color:#79c0ff" title="View original medieval manuscript fragment scan via open IIIF">🖼️ View Fragment</button>` : ""}
          <button class="btn" data-flag-occ="${idx}" style="padding:0.12rem 0.45rem;font-size:0.7rem;${isFlagged ? "border-color:#f85149;color:#ff8b85" : ""}">${isFlagged ? "🚩 Flagged OCR" : "🚩 Broken OCR"}</button>
          ${canTranslate ? `<button class="btn" data-rcard-idx="${idx}" style="padding:0.12rem 0.45rem;font-size:0.7rem" title="Extract structured English Recipe Card">📋 Recipe Card</button>` : ""}
          ${canTranslate ? `<button class="btn" data-trans-idx="${idx}" style="padding:0.12rem 0.45rem;font-size:0.7rem" title="${o.english_translation ? "Re-translate this snippet with the currently selected Lemonade model" : "Translate this snippet into English"}">${o.english_translation ? "↻ Re-translate" : "Translate"}</button>` : ""}
        </span>
      </div>
      ${o.bbox_json ? `<div style="margin-bottom:0.4rem"><img src="/api/crop/${o.occ_id}" data-folio-occ="${o.occ_id}" data-folio-label="${escapeHtml(o.doc_id + ' · ' + o.surface_form)}" alt="Manuscript crop (click to zoom full folio)" title="Click to open zoomable full folio with highlight" style="max-width:100%;max-height:64px;border-radius:4px;border:1px solid var(--accent);cursor:zoom-in" onerror="this.style.display='none'" /></div>` : ""}
      <div id="rcardSlot_${idx}"></div>
      <div id="transSlot_${idx}">
        ${o.english_translation ? `<div class="occ-en">${renderLinkedEnglish(o.english_translation, o.english_links)}</div>` : ""}
      </div>
      <div class="occ-text ${isRtl ? 'ar' : ''}">
        …${renderLinkedArabic(o.context_before, o.arabic_links)} <mark>${escapeHtml(o.surface_form)}</mark> ${renderLinkedArabic(o.context_after, o.arabic_links)}…
      </div>
    </div>`;
  }).join("");

  const clFlagged = Boolean(d.cluster_flag && d.cluster_flag.status !== "verified_clean");
  const explicitSynHtml = (d.explicit_synonyms || []).length
    ? d.explicit_synonyms.map(s => `
        <div class="tl-row" style="flex-direction:column;gap:0.15rem;margin-top:0.25rem;border-left:3px solid var(--gold);padding-left:0.55rem">
          <div><b style="color:var(--gold)">${escapeHtml(s.language)}:</b> <span class="${isRtl ? "ar" : ""}" style="font-size:0.98rem;color:#fff">${escapeHtml(s.foreign_form)}</span>
            ${s.foreign_romanized && s.foreign_romanized !== s.foreign_form ? `<i style="color:var(--muted)">(${escapeHtml(s.foreign_romanized)})</i>` : ""}
            <span style="color:var(--muted);font-size:0.72rem"> — ${escapeHtml(s.doc_id)}</span></div>
          <div class="${isRtl ? "ar" : ""}" style="font-size:0.8rem;color:var(--muted)">…${escapeHtml(s.context)}…</div>
        </div>`).join("")
    : `<span style="color:var(--muted);font-size:0.78rem">No explicit "called in Persian / Greek / Berber…" statement found next to this term.</span>`;
  const dm = d.dict_meta || {};
  const dictSourceDesc = activeDomain === "greek_ancient"
    ? "Perseus LSJ, Logeion ShortDefs, or Ancient/Koine Greek Wiktionary"
    : (activeDomain === "latin_medieval"
        ? "Perseus Lewis & Short, Whitaker's Words, or Latin Wiktionary"
        : (activeDomain === "sanskrit_ayurveda"
            ? "Cologne CSL (MW, Apte, PWG, VCP, SKD, SHS, Wilson, BHS) or Sanskrit Wiktionary"
            : "Classical Arabic lexicons (al-ʿAyn, Ṣiḥāḥ, Muḥkam, Lisān, Qāmūs, Tāj al-ʿArūs), Dozy, or Arabic/Persian/Hebrew Wiktionary"));
  const keyDesc = activeDomain === "greek_ancient"
    ? "iotacism phonetic key"
    : (activeDomain === "latin_medieval" ? "medieval Latin phonetic key" : (activeDomain === "sanskrit_ayurveda" ? "Sanskrit/Prakrit phonetic key" : "dotless rasm"));
  const dictBanner = (() => {
    if (!d.dict_status || d.dict_status === "unchecked") return "";
    const wg = dm.wiktionary_gloss ? ` — <b style="color:#fff">📖 ${escapeHtml(dm.wiktionary_gloss)}</b>` : "";
    const extraSenses = Array.isArray(dm.dict_senses) && dm.dict_senses.length > 1
      ? `<div style="margin-top:0.25rem;font-size:0.72rem;color:#c9d1d9">${dm.dict_senses.slice(0, 4).map(s => `<span style="display:inline-block;margin-right:0.5rem"><b>[${escapeHtml(s.source || "Dict")}]</b> ${escapeHtml(s.gloss || "")}</span>`).join("")}</div>`
      : "";
    const compHint = Array.isArray(dm.compound_parts) && dm.compound_parts.length
      ? `<div style="margin-top:0.25rem;font-size:0.72rem;color:#ffd866">Compound parts: ${dm.compound_parts.map(p => `<b>${escapeHtml(p.part)}</b>${p.gloss ? ` (${escapeHtml(p.gloss)})` : ""}`).join(" + ")}</div>`
      : "";
    if (d.dict_status === "ocr_artifact") {
      return `<div style="background:#2d1a1e;border:1px solid #f8514988;border-radius:7px;padding:0.45rem 0.65rem;margin-bottom:0.65rem;font-size:0.78rem;color:#ffb4ae"><b>⚠ Edition / OCR Artifact:</b> ${escapeHtml(dm.wiktionary_gloss || "Likely OCR/transcription artifact")}${dm.rasm_dict_match ? ` → <b>${escapeHtml(dm.rasm_dict_match)}</b>` : ""}</div>`;
    }
    if (d.dict_status === "found_externally") {
      const ef = dm.external_found || {};
      const srcLbl = ef.source || (d.lexicon_audit && d.lexicon_audit.external_found_source) || "External Dictionary";
      const srcUrl = ef.url || (d.lexicon_audit && d.lexicon_audit.external_found_url) || "";
      const noteTxt = ef.note || (d.lexicon_audit && d.lexicon_audit.external_found_note) || "";
      const linkHtml = srcUrl ? ` <a href="${escapeHtml(srcUrl)}" target="_blank" rel="noopener" style="color:#79c0ff;text-decoration:underline">Open article ↗</a>` : "";
      return `<div style="background:#102a2e;border:1px solid #39c5cf88;border-radius:7px;padding:0.45rem 0.65rem;margin-bottom:0.65rem;font-size:0.78rem;color:#a5f3fc;display:flex;align-items:center;justify-content:space-between;gap:0.5rem;flex-wrap:wrap"><span><b>🌐 Found Externally in ${escapeHtml(srcLbl)}:</b>${noteTxt ? ` ${escapeHtml(noteTxt)}` : ""}${linkHtml}</span><button class="btn" id="unmarkExternalBtn" style="padding:0.12rem 0.45rem;font-size:0.69rem;color:#ffb4ae;border-color:#f8514966">✕ Unmark</button></div>`;
    }
    if (d.dict_status === "unattested") {
      return `<div style="background:#3a2806;border:1px solid #d29922;border-radius:7px;padding:0.45rem 0.65rem;margin-bottom:0.65rem;font-size:0.78rem;color:#ffd866"><b>★ Not in Official Dictionaries:</b> Neither exact form nor ${keyDesc} appears in ${dictSourceDesc}!${compHint}</div>`;
    }
    if (d.dict_status === "unrecorded_variant") {
      return `<div style="background:#28193d;border:1px solid #bc8cff88;border-radius:7px;padding:0.45rem 0.65rem;margin-bottom:0.65rem;font-size:0.78rem;color:#e0c8ff"><b>★ Unrecorded Orthographic Variant:</b> Exact spelling absent from official dictionaries, but ${keyDesc} matches headword <span class="${isRtl ? 'ar' : ''}" style="font-size:1rem;color:#fff">${escapeHtml(dm.rasm_dict_match || "")}</span>${wg}.${extraSenses}</div>`;
    }
    if (d.dict_status === "dozy_only") {
      return `<div style="background:#11293a;border:1px solid #58a6ff66;border-radius:7px;padding:0.45rem 0.65rem;margin-bottom:0.65rem;font-size:0.78rem;color:#9cd1ff"><b>Dozy Supplément Only:</b> Absent from canonical classical lexicons; attested in Dozy's post-classical supplement${wg}.${extraSenses}</div>`;
    }
    return `<div style="background:#12241c;border:1px solid #3fb95044;border-radius:7px;padding:0.35rem 0.65rem;margin-bottom:0.65rem;font-size:0.75rem;color:#9be9a8">Attested in official dictionaries (${escapeHtml((dm.in_dictionaries || []).join(", "))})${wg}${extraSenses}</div>`;
  })();
  const auditBanner = (() => {
    const la = d.lexicon_audit;
    if (!la) return "";
    const parts = [];
    const v = la.semantic_verdict;
    const rsn = la.audit_reason ? ` — ${escapeHtml(la.audit_reason)}` : "";
    const modelName = la.llm_model_checked || (la.audit_tier && la.audit_tier.startsWith("tier2_llm:") ? la.audit_tier.slice(10) : "");
    const modelChip = modelName
      ? `<span style="background:#1c2128;border:1px solid #444c56;border-radius:4px;padding:0.05rem 0.35rem;font-size:0.68rem;color:#adbac7;margin-left:0.35rem">🤖 ${escapeHtml(modelName)}${la.llm_knows_word === false ? " · model did NOT know word" : (la.llm_knows_word === true ? " · model recognized word" : "")}</span>`
      : (la.audit_tier ? `<span style="color:var(--muted);font-size:0.69rem;margin-left:0.35rem">(${escapeHtml(la.audit_tier)})</span>` : "");

    if (la.external_found_source && d.dict_status !== "found_externally") {
      const lHtml = la.external_found_url ? ` <a href="${escapeHtml(la.external_found_url)}" target="_blank" rel="noopener" style="color:#79c0ff;text-decoration:underline">Open article ↗</a>` : "";
      parts.push(`<div style="background:#102a2e;border:1px solid #39c5cf88;border-radius:7px;padding:0.4rem 0.65rem;margin-bottom:0.5rem;font-size:0.76rem;color:#a5f3fc;display:flex;align-items:center;justify-content:space-between;gap:0.45rem;flex-wrap:wrap"><span><b>🌐 External Reference (${escapeHtml(la.external_found_source)}):</b> ${escapeHtml(la.external_found_note || "")}${lHtml}</span><button class="btn" id="unmarkExternalBtn" style="padding:0.12rem 0.45rem;font-size:0.69rem;color:#ffb4ae;border-color:#f8514966">✕ Unmark</button></div>`);
    }
    if (v && v !== "pending" && v !== "found_externally") {
      if (v === "known_novel_sense") {
        parts.push(`<div style="background:#2b1644;border:1px solid #bc8cff;border-radius:7px;padding:0.45rem 0.65rem;margin-bottom:0.55rem;font-size:0.77rem;color:#f0d4ff"><b>✦ Sense Audit · Novel Sense / Semantic Shift:</b> Attested word with a distinct contextual meaning${rsn}${modelChip}</div>`);
      } else if (v === "known_dossier_error") {
        parts.push(`<div style="background:#3b1815;border:1px solid #f85149aa;border-radius:7px;padding:0.45rem 0.65rem;margin-bottom:0.55rem;font-size:0.77rem;color:#ffc4be;display:flex;align-items:center;justify-content:space-between;gap:0.5rem;flex-wrap:wrap"><span><b>⚠ Sense Audit · Possible Dossier Mismatch:</b>${rsn || " Contextual dossier diverges from dictionary sense."}${modelChip}</span><button class="btn primary" id="reanalyzeAuditErrBtn" style="padding:0.15rem 0.5rem;font-size:0.71rem">↻ Re-analyze w/ Dict Gloss</button></div>`);
      } else if (v === "genuinely_unattested") {
        parts.push(`<div style="background:#382906;border:1px solid #e3b341;border-radius:7px;padding:0.4rem 0.65rem;margin-bottom:0.55rem;font-size:0.76rem;color:#ffe494"><b>★ Sense Audit · Unknown to Model &amp; Local Dicts:</b>${rsn}${modelChip}</div>`);
      } else if (v === "ocr_or_proper_name") {
        parts.push(`<div style="background:#222732;border:1px solid #8b949e66;border-radius:7px;padding:0.35rem 0.65rem;margin-bottom:0.55rem;font-size:0.74rem;color:#c9d1d9"><b>Sense Audit · OCR / Proper Name / Formula:</b>${rsn}${modelChip}</div>`);
      } else if (v === "known_same_meaning") {
        parts.push(`<div style="background:#102318;border:1px solid #3fb95055;border-radius:7px;padding:0.35rem 0.65rem;margin-bottom:0.55rem;font-size:0.74rem;color:#8ee89f"><b>✓ Sense Audit · Meaning Confirmed:</b> Contextual meaning aligns with official lexicons${rsn}${modelChip}</div>`);
      }
    }
    return parts.join("");
  })();

  const portalLinks = d.external_portal_links || [];
  const initExtHits = (d.lexicon_audit && Array.isArray(d.lexicon_audit.external_hits)) ? d.lexicon_audit.external_hits : [];
  const initExtProv = (d.lexicon_audit && Array.isArray(d.lexicon_audit.external_checked_providers)) ? d.lexicon_audit.external_checked_providers : [];
  const initExtAt = (d.lexicon_audit && d.lexicon_audit.external_checked_at) ? d.lexicon_audit.external_checked_at : "";
  const initExtSig = (d.lexicon_audit && d.lexicon_audit.external_dict_signal) ? d.lexicon_audit.external_dict_signal : "";

  function _renderOnlineHitsHtml(hits, providers, checkedAt, extSig) {
    if (!providers.length && !hits.length) return "";
    const sigBanner = (() => {
      if (extSig === "exact_headword_hit") {
        return `<div style="background:#3d2b07;border:1px solid #f0b42999;border-radius:6px;padding:0.32rem 0.52rem;margin-bottom:0.35rem;font-size:0.73rem;color:#ffe08a"><b>⚠ Online Dictionary Headword Found (Verify Possible False Positive):</b> Exact headword matched online — inspect the entry below and click <b>✓ Mark Found Here</b> if attested.</div>`;
      }
      if (extSig === "fuzzy_or_proper_hit") {
        return `<div style="background:#182336;border:1px solid #58a6ff66;border-radius:6px;padding:0.32rem 0.52rem;margin-bottom:0.35rem;font-size:0.73rem;color:#b4d7ff"><b>🔍 Possible Variant / Proper Noun Online:</b> No exact dictionary headword, but fuzzy search / Wikipedia / Wikidata returned candidate matches.</div>`;
      }
      if (extSig === "zero_external_hits") {
        return `<div style="background:#361826;border:1px solid #f778ba88;border-radius:6px;padding:0.32rem 0.52rem;margin-bottom:0.35rem;font-size:0.73rem;color:#ffb4dc"><b>★ 0 Online Dictionary Hits (Strong Unknown Candidate):</b> Absent from both local and probed online lexicons — strong genuine rare-word discovery or scribal/OCR artifact candidate.</div>`;
      }
      return "";
    })();
    const provLine = providers.length
      ? `<div style="font-size:0.7rem;color:var(--muted);margin-bottom:0.3rem">Checked online: <b>${escapeHtml(providers.join(" · "))}</b>${checkedAt ? ` (${escapeHtml(checkedAt)} UTC)` : ""} → <b>${hits.length} hit${hits.length === 1 ? "" : "s"}</b></div>`
      : "";
    if (!hits.length) {
      return `${sigBanner}${provLine}<div style="font-size:0.73rem;color:var(--muted);font-style:italic">No automated API matches returned — try the 1-click portal links above or mark manually if you find an article.</div>`;
    }
    return sigBanner + provLine + hits.map((h, idx) => `
      <div style="background:var(--panel);border:1px solid ${h.match_strength === "exact_headword" ? "#f0b42988" : "var(--border)"};border-radius:6px;padding:0.35rem 0.5rem;margin-bottom:0.3rem;font-size:0.74rem">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:0.4rem;flex-wrap:wrap">
          <span><span class="badge independent" style="font-size:0.66rem">${escapeHtml(h.source || "Web")}</span>${h.match_strength === "exact_headword" ? `<span class="badge" style="font-size:0.64rem;margin-left:0.25rem;background:#3d2b07;color:#ffcf66">exact headword</span>` : ""}
          ${h.url ? `<a href="${escapeHtml(h.url)}" target="_blank" rel="noopener" style="color:#79c0ff;font-weight:600;margin-left:0.3rem">${escapeHtml(h.title || h.url)} ↗</a>` : `<b style="margin-left:0.3rem">${escapeHtml(h.title || "")}</b>`}</span>
          <button class="btn mark-from-hit-btn" data-hit-idx="${idx}" style="padding:0.1rem 0.42rem;font-size:0.68rem;border-color:#39c5cf88;color:#a5f3fc">✓ Mark Found Here</button>
        </div>
        ${h.gloss ? `<div style="color:#c9d1d9;margin-top:0.2rem;font-size:0.72rem">${escapeHtml(h.gloss)}</div>` : ""}
      </div>`).join("");
  }

  const onlineDictPanel = `
    <div style="background:var(--panel-alt);border:1px solid var(--border);border-radius:8px;padding:0.45rem 0.6rem;margin-bottom:0.65rem">
      <div style="display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap">
        <button class="btn" id="checkOnlineDictBtn" style="padding:0.16rem 0.52rem;font-size:0.72rem;border-color:#58a6ff88;color:#79c0ff">🌐 Check Online Dictionaries</button>
        <button class="btn" id="toggleMarkExternalBtn" style="padding:0.16rem 0.52rem;font-size:0.72rem;border-color:#39c5cf88;color:#a5f3fc">📌 Mark Found Externally</button>
        ${portalLinks.map(l => `<a href="${escapeHtml(l.url)}" target="_blank" rel="noopener" class="btn" style="padding:0.14rem 0.42rem;font-size:0.68rem;text-decoration:none;color:var(--muted)">${escapeHtml(l.name)} ↗</a>`).join("")}
      </div>
      <div id="onlineLookupSlot" style="margin-top:${(initExtProv.length || initExtHits.length) ? '0.45rem' : '0'}">${_renderOnlineHitsHtml(initExtHits, initExtProv, initExtAt, initExtSig)}</div>
      <div id="markExternalFormSlot" style="display:none;margin-top:0.5rem;padding-top:0.45rem;border-top:1px solid var(--border)">
        <div style="font-size:0.73rem;font-weight:700;color:#a5f3fc;margin-bottom:0.35rem">Record External Dictionary Article</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.35rem;margin-bottom:0.35rem">
          <input id="extSourceInput" placeholder="Dictionary / Source (e.g. Logeion LSJ, Du Cange, GlossGA)" value="${escapeHtml((d.lexicon_audit && d.lexicon_audit.external_found_source) || "")}" style="font-size:0.74rem;padding:0.25rem 0.4rem" />
          <input id="extUrlInput" placeholder="Article URL (https://...)" value="${escapeHtml((d.lexicon_audit && d.lexicon_audit.external_found_url) || "")}" style="font-size:0.74rem;padding:0.25rem 0.4rem" />
        </div>
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center">
          <input id="extNoteInput" placeholder="Dictionary meaning / brief note (optional)" value="${escapeHtml((d.lexicon_audit && d.lexicon_audit.external_found_note) || "")}" style="flex:1;min-width:180px;font-size:0.74rem;padding:0.25rem 0.4rem" />
          <select id="extRelSel" style="width:auto;font-size:0.73rem;padding:0.22rem 0.35rem">
            <option value="same_meaning" selected>✓ Found externally (same/standard meaning)</option>
            <option value="novel_sense">✦ Found externally — our context shows a NOVEL sense!</option>
            <option value="dossier_error">⚠ Found externally — corrects our dossier guess</option>
          </select>
          <button class="btn primary" id="saveMarkExternalBtn" style="padding:0.2rem 0.6rem;font-size:0.73rem">Save</button>
          <button class="btn" id="cancelMarkExternalBtn" style="padding:0.2rem 0.5rem;font-size:0.72rem">Cancel</button>
        </div>
      </div>
    </div>`;
  const pinnedNow = typeof isClusterPinned === "function" && isClusterPinned(d.cluster_id);
  const discList = d.disciplines || [];
  const crossDiscHtml = discList.length >= 2 ? `
    <div style="background:#14182a;border:1px solid #bc8cff55;border-radius:8px;padding:0.45rem 0.65rem;margin-bottom:0.65rem">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
        <div style="display:flex;align-items:center;gap:0.3rem;flex-wrap:wrap">
          <span style="font-size:0.72rem;font-weight:700;color:#e0c8ff">✦ Cross-Category Bridge:</span>
          ${discList.map(did => renderDisciplineBadge(did, true)).join("")}
        </div>
        <button class="btn" id="drawerCrossDiscBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem;border-color:#bc8cff88;color:#e0c8ff">🧠 Analyze Transfer</button>
      </div>
      <div id="drawerCrossDiscSlot"></div>
    </div>` : (discList.length === 1 ? `<div style="margin-bottom:0.45rem">${renderDisciplineBadge(discList[0], false)}</div>` : "");
  document.getElementById("drawerBody").innerHTML = `
    ${evolutionToastHtml}
    ${staleBannerHtml}
    ${crossDiscHtml}
    ${dictBanner ? `<div style="display:flex;align-items:flex-start;gap:0.3rem">${prov("dictionary")}<div style="flex:1">${dictBanner}</div></div>` : ""}
    ${auditBanner}
    ${onlineDictPanel}
    ${dossierHtml ? `<div>${prov(dos && dos.human_verified ? "human" : "ai")}</div>${dossierHtml}` : ""}
    <div class="note-box">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.2rem">
        <span style="font-size:0.71rem;font-weight:700;color:#ffd866">📝 My Research Note <span style="color:var(--muted);font-weight:400">(auto-saves to Curation Vault &amp; searchable)</span></span>
        <span id="noteSaveStatus" style="font-size:0.69rem;color:var(--muted)">${d.user_note_updated_at ? "Saved " + escapeHtml(formatRelativeTime(d.user_note_updated_at)) : ""}</span>
      </div>
      <textarea id="clusterNoteInput" placeholder="Jot down a hunch, cross-reference, or reminder for future-you...">${escapeHtml(d.user_note || "")}</textarea>
    </div>
    <div class="meta-line" style="margin-top:0;align-items:center">
      <span><b>${d.doc_count}</b> manuscripts</span>
      <span><b>${d.total_occurrences}</b> total hits</span>
      <span>IDF <b>${d.idf_score}</b></span>
      <span class="badge ${d.attestation_kind}">${d.attestation_kind}</span>
      <button class="btn" id="verifyGlossBtn" style="margin-left:auto;padding:0.12rem 0.5rem;font-size:0.7rem;border-color:#3fb95088;color:#7ee787">✓ Verify / Edit</button>
      <button class="btn" id="pinClusterBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem;${pinnedNow ? "border-color:#58a6ff;color:#79c0ff" : ""}" title="Pin to bottom Workbench Tray for side-by-side comparison">${pinnedNow ? "📌 Pinned" : "📌 Pin"}</button>
      <button class="btn" id="copyMdBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem" title="Copy citation-ready Markdown / Obsidian research card">📋 Copy MD</button>
      <button class="btn" id="bookmarkClusterBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem">⭐ Bookmark</button>
      <button class="btn" id="flagClusterBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem;${clFlagged ? "border-color:#f85149;color:#ff8b85" : ""}">${clFlagged ? "🚩 Flagged OCR" : "🚩 OCR Noise"}</button>
    </div>
    <div id="verifyFormSlot" style="display:none;background:var(--panel-alt);border:1px solid #3fb95066;border-radius:8px;padding:0.65rem;margin-bottom:0.7rem">
      <div style="font-size:0.78rem;font-weight:700;color:#7ee787;margin-bottom:0.4rem">Human-in-the-Loop Verification (flows directly into FAIR exports)</div>
      <input id="verGlossIn" placeholder="Verified English gloss..." value="${escapeHtml((dos && dos.english_gloss) || "")}" style="margin-bottom:0.35rem" />
      <div style="display:grid;grid-template-columns:1fr auto;gap:0.35rem;margin-bottom:0.35rem">
        <select id="verCatIn">
          ${["plant","compound_drug","mineral","chemical_reagent","pigment_dye","metal_alloy","food_dish","tool_apparatus","craft_process","animal_product","anatomy","disease_symptom","measurement","person_source","place","other","linguistic_or_ocr_noise"].map(ct => `<option value="${ct}" ${(dos && dos.category === ct) ? "selected" : ""}>${ct}</option>`).join("")}
        </select>
        <label style="display:flex;align-items:center;gap:0.3rem;font-size:0.76rem"><input type="checkbox" id="verMysIn" style="width:auto" ${(dos && dos.is_mystery) ? "checked" : ""} /> Mystery</label>
      </div>
      <input id="verNoteIn" placeholder="Optional curator note / reference (e.g., Dioscorides III.1)..." value="${escapeHtml((dos && dos.curator_note) || "")}" style="margin-bottom:0.4rem" />
      <div style="display:flex;gap:0.4rem">
        <button class="btn primary" id="saveVerifyBtn" style="font-size:0.74rem">Save &amp; Mark Human Verified</button>
        <button class="btn" id="cancelVerifyBtn" style="font-size:0.74rem">Cancel</button>
      </div>
    </div>
    <div class="section-title">${prov("algorithm")}Unified Spelling Variants (${activeDomain === "arabic_premodern" ? "Rasm / Taṣḥīf" : (activeDomain === "greek_ancient" ? "Iotacism" : "Medieval Orthography")})</div>
    <div class="chips">${variantsHtml}</div>
    ${isRtl && classicalHtml ? `<div class="section-title">${prov("lexicon")}Full Translation Chain · Greek (Dioscorides/Galen) &amp; Medieval Latin</div><div>${classicalHtml}</div>` : ""}
    ${isRtl ? `<div class="section-title">${prov("algorithm")}Syriac Corpus Etymons &amp; Cognates (Cross-Script Skeleton Bridge)</div><div>${syriacHtml}</div>` : ""}
    <div class="section-title">${prov("witness")}Explicit Synonyms Stated in the Sources (${(d.explicit_synonyms || []).length})</div>
    <div>${explicitSynHtml}</div>
    <div class="section-title" style="display:flex;justify-content:space-between;align-items:center">
      <span>${prov("algorithm")}Live Cross-Language Propagation (Greek ↔ Syriac ↔ Arabic ↔ Latin)</span>
      <button class="btn" id="loadXcultBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem">Trace First Mention</button>
    </div>
    <div id="xcultSlot" style="font-size:0.78rem;color:var(--muted)">Click "Trace First Mention" to match this term against live ingested Greek, Arabic &amp; Latin corpora and compute its BCE→CE propagation chain.</div>
    <div class="section-title">${prov("algorithm")}Co-Occurring Material / Term Guild Neighbors</div>
    <div class="chips">${guildHtml}</div>
    <div class="section-title" style="display:flex;justify-content:space-between;align-items:center">
      <span>${prov("algorithm")}Possible Synonyms &amp; Substitutes (2nd-Order / Badal)</span>
      <button class="btn" id="loadSynBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem">Find Synonyms</button>
    </div>
    <div id="synonymsSlot" class="chips"><span style="color:var(--muted);font-size:0.78rem">Click "Find Synonyms" to discover regional equivalents &amp; substitutes.</span></div>
    <div class="section-title" style="display:flex;justify-content:space-between;align-items:center">
      <span>${prov("witness")}Compare Witnesses (Copyist Drift Across Manuscripts)</span>
      <button class="btn" id="loadWitnessBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem">🔀 Compare Witnesses</button>
    </div>
    <div id="witnessSlot" style="font-size:0.78rem;color:var(--muted)">Align the same context across up to 5 manuscripts (earliest first) to see scribal variants, substitutions and omissions.</div>
    <div class="section-title" style="display:flex;justify-content:space-between;align-items:center">
      <span>${prov("witness")}Multi-Manuscript Recipe / Preparation Diff</span>
      <div style="display:flex;gap:0.35rem">
        <button class="btn" id="loadDiffBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem">Show Ingredient Diff</button>
        <button class="btn primary" id="llmDiffBtn" style="padding:0.12rem 0.5rem;font-size:0.7rem">Compare w/ Lemonade</button>
      </div>
    </div>
    <div id="recipeDiffSlot" style="font-size:0.8rem;color:var(--muted)">Compare core vs. manuscript-specific ingredients across centuries.</div>
    <div class="section-title">${prov("witness")}Chronological &amp; Regional Spread</div>
    <div class="timeline">${tlHtml}</div>
    <div class="section-title" style="display:flex;justify-content:space-between;align-items:center">
      <span>${prov("witness")}Concordance Passages (${d.occurrences.length} shown)</span>
      ${d.occurrences.some(o => o.user_flag && o.user_flag.status !== "verified_clean") ? `<label style="font-size:0.71rem;color:var(--muted);display:flex;align-items:center;gap:0.3rem;cursor:pointer;text-transform:none"><input type="checkbox" id="hideFlaggedOccsCb" style="width:auto" /> Hide flagged OCR</label>` : ""}
    </div>
    ${occHtml}
  `;

  const cdBtn = document.getElementById("drawerCrossDiscBtn");
  if (cdBtn) {
    cdBtn.addEventListener("click", () => {
      runCrossDisciplineAnalysis(d.cluster_id, document.getElementById("drawerCrossDiscSlot"), cdBtn);
    });
  }

  document.getElementById("drawerBody").querySelectorAll("[data-open-passage-doc]").forEach(el => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      const docId = el.dataset.openPassageDoc;
      const seq = el.dataset.openPassageSeq != null && el.dataset.openPassageSeq !== "" ? Number(el.dataset.openPassageSeq) : null;
      if (typeof openManuscriptAtPassage === "function") openManuscriptAtPassage(docId, seq);
    });
  });
  document.getElementById("drawerBody").querySelectorAll("[data-open-ms-doc]").forEach(el => {
    el.addEventListener("click", () => {
      if (typeof openManuscriptAtPassage === "function") openManuscriptAtPassage(el.dataset.openMsDoc, null);
    });
  });

  // Auto-saving personal scratchpad note
  let noteTimer = null;
  const noteEl = document.getElementById("clusterNoteInput");
  const noteStat = document.getElementById("noteSaveStatus");
  if (noteEl) {
    noteEl.addEventListener("input", () => {
      if (noteStat) noteStat.textContent = "Saving...";
      clearTimeout(noteTimer);
      noteTimer = setTimeout(async () => {
        try {
          await fetchJSON(`/api/clusters/${d.cluster_id}/note`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ note: noteEl.value }),
          });
          if (noteStat) noteStat.textContent = "Saved ✓";
        } catch {
          if (noteStat) noteStat.textContent = "Save failed";
        }
      }, 550);
    });
  }

  const reStaleBtn = document.getElementById("reanalyzeStaleInlineBtn");
  if (reStaleBtn) {
    reStaleBtn.addEventListener("click", () => {
      const ab = document.getElementById("analyzeBtn");
      if (ab) ab.click();
    });
  }
  const reAuditErrBtn = document.getElementById("reanalyzeAuditErrBtn");
  if (reAuditErrBtn) {
    reAuditErrBtn.addEventListener("click", () => {
      const ab = document.getElementById("analyzeBtn");
      if (ab) ab.click();
    });
  }

  // ---- Online Dictionary Check & Manual "Mark Found Externally" wiring ----
  let _currentOnlineHits = initExtHits.slice();
  function _wireMarkFromHitButtons() {
    document.querySelectorAll(".mark-from-hit-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const h = _currentOnlineHits[Number(btn.dataset.hitIdx)];
        if (!h) return;
        const formSlot = document.getElementById("markExternalFormSlot");
        if (formSlot) formSlot.style.display = "block";
        const srcIn = document.getElementById("extSourceInput");
        const urlIn = document.getElementById("extUrlInput");
        const noteIn = document.getElementById("extNoteInput");
        if (srcIn) srcIn.value = h.source || "";
        if (urlIn) urlIn.value = h.url || "";
        if (noteIn && !noteIn.value.trim()) noteIn.value = (h.gloss || h.title || "").slice(0, 180);
      });
    });
  }
  _wireMarkFromHitButtons();

  const checkOnlineBtn = document.getElementById("checkOnlineDictBtn");
  if (checkOnlineBtn) {
    checkOnlineBtn.addEventListener("click", async () => {
      const slot = document.getElementById("onlineLookupSlot");
      checkOnlineBtn.disabled = true;
      checkOnlineBtn.textContent = "🌐 Checking online...";
      if (slot) {
        slot.style.marginTop = "0.45rem";
        slot.innerHTML = `<div style="font-size:0.73rem;color:var(--muted)">Querying online dictionaries (Wiktionary, Wikidata${activeDomain === "sanskrit_ayurveda" ? ", Cologne CDSL" : (activeDomain === "arabic_premodern" ? ", AR Wikipedia, Sefaria" : "")})...</div>`;
      }
      try {
        const res = await fetchJSON(`/api/clusters/${d.cluster_id}/online-lookup`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ force_refresh: false }),
        });
        _currentOnlineHits = res.hits || [];
        if (slot) slot.innerHTML = _renderOnlineHitsHtml(_currentOnlineHits, res.checked_providers || [], res.checked_at || "", res.external_dict_signal || "");
        _wireMarkFromHitButtons();
      } catch (err) {
        if (slot) slot.innerHTML = `<div style="font-size:0.73rem;color:#ff8b85">Online lookup failed: ${escapeHtml(err.message)}</div>`;
      } finally {
        checkOnlineBtn.disabled = false;
        checkOnlineBtn.textContent = "🌐 Check Online Dictionaries";
      }
    });
  }

  const toggleMarkExtBtn = document.getElementById("toggleMarkExternalBtn");
  if (toggleMarkExtBtn) {
    toggleMarkExtBtn.addEventListener("click", () => {
      const slot = document.getElementById("markExternalFormSlot");
      if (slot) slot.style.display = slot.style.display === "none" ? "block" : "none";
    });
  }
  const cancelMarkExtBtn = document.getElementById("cancelMarkExternalBtn");
  if (cancelMarkExtBtn) {
    cancelMarkExtBtn.addEventListener("click", () => {
      const slot = document.getElementById("markExternalFormSlot");
      if (slot) slot.style.display = "none";
    });
  }
  const saveMarkExtBtn = document.getElementById("saveMarkExternalBtn");
  if (saveMarkExtBtn) {
    saveMarkExtBtn.addEventListener("click", async () => {
      const source_name = (document.getElementById("extSourceInput").value || "").trim();
      const url = (document.getElementById("extUrlInput").value || "").trim();
      const note = (document.getElementById("extNoteInput").value || "").trim();
      const meaning_relation = document.getElementById("extRelSel").value || "same_meaning";
      if (!source_name) {
        alert("Please enter the dictionary or source name (e.g., Logeion LSJ, Du Cange, Wiktionary).");
        return;
      }
      saveMarkExtBtn.disabled = true;
      saveMarkExtBtn.textContent = "Saving...";
      try {
        await fetchJSON(`/api/clusters/${d.cluster_id}/mark-external`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source_name, url, note, meaning_relation, sync_cluster_status: true }),
        });
        await selectCluster(d.cluster_id);
        loadClusters();
      } catch (err) {
        alert("Failed to save external reference: " + err.message);
      } finally {
        saveMarkExtBtn.disabled = false;
        saveMarkExtBtn.textContent = "Save";
      }
    });
  }
  const unmarkExtBtn = document.getElementById("unmarkExternalBtn");
  if (unmarkExtBtn) {
    unmarkExtBtn.addEventListener("click", async () => {
      await fetchJSON(`/api/clusters/${d.cluster_id}/mark-external`, { method: "DELETE" });
      await selectCluster(d.cluster_id);
      loadClusters();
    });
  }

  const pinBtn = document.getElementById("pinClusterBtn");
  if (pinBtn && typeof togglePinCluster === "function") {
    pinBtn.addEventListener("click", () => {
      const nowPinned = togglePinCluster({
        cluster_id: d.cluster_id,
        domain: d.domain || activeDomain,
        romanized: d.romanized,
        canonical_form: d.canonical_form,
        english_gloss: (d.dossier && d.dossier.english_gloss) || "",
      });
      pinBtn.textContent = nowPinned ? "📌 Pinned" : "📌 Pin";
      pinBtn.style.borderColor = nowPinned ? "#58a6ff" : "";
      pinBtn.style.color = nowPinned ? "#79c0ff" : "";
    });
  }

  const copyMdBtn = document.getElementById("copyMdBtn");
  if (copyMdBtn) {
    copyMdBtn.addEventListener("click", async () => {
      copyMdBtn.textContent = "...";
      try {
        const res = await fetchJSON(`/api/clusters/${d.cluster_id}/markdown`);
        await navigator.clipboard.writeText(res.markdown || "");
        copyMdBtn.textContent = "📋 Copied ✓";
        setTimeout(() => { copyMdBtn.textContent = "📋 Copy MD"; }, 1800);
      } catch (err) {
        copyMdBtn.textContent = "📋 Copy MD";
        alert("Could not copy Markdown: " + err.message);
      }
    });
  }

  document.getElementById("loadWitnessBtn").addEventListener("click", async () => {
    const slot = document.getElementById("witnessSlot");
    slot.innerHTML = `<span style="color:var(--muted)">Aligning witnesses...</span>`;
    try {
      fetch("/api/activity/event", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ domain: d.domain || activeDomain, variant_key: d.variant_key, event_type: "witnesses_compared", canonical_form: d.canonical_form, romanized: d.romanized }),
      }).catch(() => {});
      const w = await fetchJSON(`/api/clusters/${d.cluster_id}/witnesses?max_witnesses=5`);
      if (!w.witnesses || w.witnesses.length < 2) {
        slot.innerHTML = `<span style="color:var(--muted)">Need at least 2 manuscripts to compare.</span>`;
        return;
      }
      const rows = w.witnesses.map((wt, i) => `
        <div class="wit-row">
          <div class="wit-meta"><b>${escapeHtml(wt.doc_id)}</b> · ${formatDomainYear(wt.date_ah, activeDomain)}${wt.region ? " · " + escapeHtml(wt.region) : ""}
            ${i === 0 ? `<span class="badge independent">base witness</span>` : `<span class="badge independent">${Math.round(wt.similarity_to_base * 100)}% same</span>`}
          </div>
          <div class="wit-text ${isRtl ? "ar" : ""}">${wt.tokens.map(t => `<span class="wt wt-${t.op}" title="${escapeHtml(t.base ? "base: " + t.base : t.op)}">${escapeHtml(t.text)}</span>`).join(" ")}</div>
        </div>`).join("");
      slot.innerHTML = `
        <div class="wit-legend">
          <span class="wt wt-target">term</span><span class="wt wt-variant">spelling variant</span><span class="wt wt-replace">different word</span><span class="wt wt-insert">added</span><span class="wt wt-delete">∅ omitted</span>
        </div>${rows}`;
    } catch (err) {
      slot.innerHTML = `<span style="color:var(--red)">Error: ${escapeHtml(err.message)}</span>`;
    }
  });

  document.getElementById("analyzeBtn").addEventListener("click", async () => {
    const btn = document.getElementById("analyzeBtn");
    btn.disabled = true;
    btn.textContent = "Analyzing & Translating on Lemonade...";
    try {
      const model = document.getElementById("modelSelect").value || null;
      const updated = await fetchJSON(`/api/clusters/${d.cluster_id}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, provider: "lemonade", include_embeddings: true }),
      });
      renderClusterDetail(updated);
      loadStats();
      loadClusters();
      if (currentView === "guilds") renderGuildNetwork();
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "Analysis failed — click to retry";
      alert("Lemonade error: " + err.message);
    }
  });

  document.querySelectorAll("[data-trans-idx]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.transIdx);
      const o = d.occurrences[idx];
      btn.disabled = true;
      btn.textContent = "...";
      try {
        const model = document.getElementById("modelSelect").value || null;
        const res = await fetchJSON("/api/translate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            arabic_text: `${o.context_before} 【${o.surface_form}】 ${o.context_after}`,
            target_term: `${d.canonical_form} (${d.romanized})`,
            model,
            passage_id: o.passage_id,
            cluster_id: d.cluster_id,
            occ_id: o.occ_id,
            domain: activeDomain,
            exclude_cluster_id: d.cluster_id,
          }),
        });
        registerTooltipTerms(res.crosslink_terms);
        const slot = document.getElementById(`transSlot_${idx}`);
        slot.innerHTML = `<div class="occ-en">${renderLinkedEnglish(res.english, res.english_links)}${renderTranslationDisagreements(res.disagreements, res.hints_used)}</div>`;
        bindCrosslinks(slot);
        slot.querySelectorAll("[data-dis-cid]").forEach(el => {
          el.addEventListener("click", () => selectCluster(Number(el.dataset.disCid)));
        });
        o.english_translation = res.english;
        btn.disabled = false;
        btn.textContent = "↻ Re-translate";
        btn.title = "Re-translate this snippet with the currently selected Lemonade model";
      } catch (err) {
        btn.disabled = false;
        btn.textContent = "Retry";
      }
    });
  });

  bindCrosslinks(document.getElementById("drawerBody"));

  document.getElementById("verifyGlossBtn").addEventListener("click", () => {
    const f = document.getElementById("verifyFormSlot");
    f.style.display = f.style.display === "none" ? "block" : "none";
  });
  document.getElementById("cancelVerifyBtn").addEventListener("click", () => {
    document.getElementById("verifyFormSlot").style.display = "none";
  });
  document.getElementById("saveVerifyBtn").addEventListener("click", async () => {
    const gloss = document.getElementById("verGlossIn").value.trim();
    if (!gloss) return alert("Enter an English gloss first.");
    const updated = await fetchJSON(`/api/clusters/${d.cluster_id}/verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        english_gloss: gloss,
        category: document.getElementById("verCatIn").value,
        is_mystery: document.getElementById("verMysIn").checked,
        curator_note: document.getElementById("verNoteIn").value.trim(),
        human_verified: true,
      }),
    });
    renderClusterDetail(updated);
    loadClusters();
  });
  document.getElementById("bookmarkClusterBtn").addEventListener("click", async () => {
    const col = prompt("Save to which Research Collection?", "Favorites");
    if (!col) return;
    const note = prompt("Optional note (or leave blank):", (d.dossier && d.dossier.english_gloss) || "") || "";
    await fetchJSON("/api/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: activeDomain,
        collection_name: col,
        variant_key: d.variant_key,
        canonical_form: d.canonical_form,
        romanized: d.romanized,
        note,
      }),
    });
    document.getElementById("bookmarkClusterBtn").textContent = "⭐ Saved!";
  });

  document.querySelectorAll("[data-folio-occ]").forEach(img => {
    img.addEventListener("click", () => {
      openLocalFolioLightbox(
        `Manuscript Folio · ${img.dataset.folioLabel}`,
        [{ label: "Highlighted word crop", image_url: `/api/folio/${img.dataset.folioOcc}` }],
        0
      );
    });
  });

  document.querySelectorAll("[data-iiif-url]").forEach(btn => {
    btn.addEventListener("click", () => {
      openIiifFragmentLightbox({
        docId: btn.dataset.iiifDoc,
        url: btn.dataset.iiifUrl,
        title: btn.dataset.iiifDoc,
      });
    });
  });

  const hideFlagCb = document.getElementById("hideFlaggedOccsCb");
  if (hideFlagCb) {
    hideFlagCb.addEventListener("change", () => {
      document.querySelectorAll("#drawerBody .flagged-occ-card").forEach(el => {
        el.style.display = hideFlagCb.checked ? "none" : "";
      });
    });
  }

  document.querySelectorAll("[data-rcard-idx]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.rcardIdx);
      const o = d.occurrences[idx];
      const slot = document.getElementById(`rcardSlot_${idx}`);
      btn.disabled = true;
      btn.textContent = "Extracting...";
      try {
        const model = document.getElementById("modelSelect").value || null;
        const card = await fetchJSON("/api/recipe-card", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            arabic_text: `${o.context_before} ${o.surface_form} ${o.context_after}`,
            target_term: `${d.canonical_form} (${d.romanized})`,
            model,
            domain: activeDomain,
            passage_id: o.passage_id,
          }),
        });
        const ingHtml = (card.ingredients || []).map(x => `<li><b>${escapeHtml(x.name)}</b>${x.dosage ? ` — <i>${escapeHtml(x.dosage)}</i>` : ""}${x.notes ? ` (${escapeHtml(x.notes)})` : ""}</li>`).join("");
        const stepsHtml = (card.method_steps || []).map(s => `<li>${escapeHtml(s)}</li>`).join("");
        slot.innerHTML = `
          <div class="recipe-card-box">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem">
              <b style="color:#7ee787">${escapeHtml(card.title)}</b>
              <span class="badge independent">${escapeHtml(card.preparation_type)}</span>
            </div>
            ${ingHtml ? `<div><b>Ingredients:</b><ul style="margin:0.2rem 0 0.4rem 1.2rem;padding:0">${ingHtml}</ul></div>` : ""}
            ${stepsHtml ? `<div><b>Method:</b><ol style="margin:0.2rem 0 0.4rem 1.2rem;padding:0">${stepsHtml}</ol></div>` : ""}
            ${(card.ailments_treated || []).length ? `<div><b>Ailments / Benefits:</b> ${card.ailments_treated.map(escapeHtml).join(" · ")}</div>` : ""}
            ${card.warnings_or_notes && card.warnings_or_notes !== "none" ? `<div style="color:var(--gold);margin-top:0.25rem"><b>Notes:</b> ${escapeHtml(card.warnings_or_notes)}</div>` : ""}
          </div>
        `;
        btn.textContent = "📋 Card Ready";
      } catch (err) {
        btn.disabled = false;
        btn.textContent = "📋 Retry";
        slot.innerHTML = `<div style="color:var(--red);font-size:0.75rem">${escapeHtml(err.message)}</div>`;
      }
    });
  });

  document.getElementById("flagClusterBtn").addEventListener("click", async () => {
    const currentlyFlagged = Boolean(d.cluster_flag && d.cluster_flag.status !== "verified_clean");
    if (currentlyFlagged) {
      await fetchJSON(`/api/flags?domain=${encodeURIComponent(activeDomain)}&target_type=cluster&target_key=${encodeURIComponent(d.variant_key)}`, { method: "DELETE" });
      d.cluster_flag = null;
    } else {
      d.cluster_flag = await fetchJSON("/api/flags", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          domain: activeDomain,
          target_type: "cluster",
          target_key: d.variant_key,
          status: "broken_ocr",
          note: `${d.romanized} (${d.canonical_form})`,
          snippet: `${d.romanized} · ${d.canonical_form} (${d.doc_count} docs)`,
        }),
      });
    }
    renderClusterDetail(d);
  });

  document.querySelectorAll("[data-flag-occ]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.flagOcc);
      const o = d.occurrences[idx];
      const currentlyFlagged = Boolean(o.user_flag && o.user_flag.status !== "verified_clean");
      if (currentlyFlagged) {
        await fetchJSON(`/api/flags?domain=${encodeURIComponent(activeDomain)}&target_type=passage&target_key=${encodeURIComponent(o.passage_key)}`, { method: "DELETE" });
        o.user_flag = null;
      } else {
        o.user_flag = await fetchJSON("/api/flags", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            domain: activeDomain,
            target_type: "passage",
            target_key: o.passage_key,
            status: "broken_ocr",
            note: `Flagged in ${d.romanized} (${o.doc_id})`,
            snippet: `${o.context_before} ${o.surface_form} ${o.context_after}`.slice(0, 240),
          }),
        });
      }
      renderClusterDetail(d);
    });
  });

  document.getElementById("loadXcultBtn").addEventListener("click", async () => {
    const slot = document.getElementById("xcultSlot");
    slot.innerHTML = `<span style="color:var(--muted);font-size:0.78rem">Tracing cross-language cognates &amp; BCE→CE first-mention timeline...</span>`;
    try {
      const xc = await fetchJSON(`/api/cross-lingual/cluster/${d.cluster_id}`);
      const fm = xc.first_mention;
      const fmHtml = fm
        ? `<div style="background:#102234;border:1px solid #58a6ff55;border-radius:7px;padding:0.45rem 0.6rem;margin-bottom:0.45rem;color:var(--text)">
             <b>Earliest Attestation:</b> <span style="color:var(--gold)">${escapeHtml(fm.year_label)}</span> · <b>${escapeHtml(fm.culture)}</b>
             (<span style="color:var(--accent)">${escapeHtml(fm.romanized)}</span> / ${escapeHtml(fm.form)})
             <div style="font-size:0.72rem;color:var(--muted);margin-top:0.15rem">Witness: ${escapeHtml(fm.witness)} · Universal consonant key: <code>${escapeHtml(xc.universal_skeleton || "—")}</code></div>
           </div>`
        : "";
      const chainHtml = (xc.propagation_timeline || []).length
        ? `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.35rem;margin-bottom:0.5rem">
            ${xc.propagation_timeline.map((step, i) => `
              ${i > 0 ? `<span style="color:var(--muted);font-weight:700">→</span>` : ""}
              <span class="chip ${step.is_estimate ? "est-stop" : ""}" style="font-size:0.73rem;border-color:var(--accent)" title="${escapeHtml(step.is_estimate ? (step.estimate_basis || "Estimated") : "Dated witness: " + step.witness)}">
                ${step.is_estimate ? prov("estimate") : ""}<b>${escapeHtml(step.year_label)}</b> · ${escapeHtml(step.culture)} · <span style="color:var(--orange)">${escapeHtml(step.romanized)}</span>
              </span>
            `).join("")}
          </div>`
        : "";
      const matchesHtml = (xc.matches || []).length
        ? `<div style="display:flex;flex-direction:column;gap:0.3rem">
            ${xc.matches.map(m => `
              <div class="tl-row" style="align-items:center;justify-content:space-between;gap:0.4rem">
                <div>
                  <span style="color:var(--orange);font-weight:700">${escapeHtml(m.romanized)}</span>
                  <span style="color:var(--muted)">(${escapeHtml(m.canonical_form)})</span>
                  <span class="badge ${m.match_kind === "known_greco_arabic_bridge" ? "independent" : "mystery"}">${m.match_kind === "known_greco_arabic_bridge" ? "Known Bridge" : `★ Phonetic (${Math.round(m.similarity * 100)}%)`}</span>
                  ${m.english_gloss ? `<div style="font-size:0.73rem;color:#7ee787">${escapeHtml(m.english_gloss)}</div>` : ""}
                  ${m.earliest ? `<div style="font-size:0.71rem;color:var(--muted)">Earliest: ${escapeHtml(m.earliest.year_label)} · ${escapeHtml(m.earliest.doc_id)} (${m.doc_count} docs)</div>` : ""}
                </div>
                <button class="btn" data-jump-domain="${escapeHtml(m.domain)}" data-jump-cid="${m.cluster_id}" style="padding:0.15rem 0.5rem;font-size:0.7rem;flex-shrink:0">Inspect →</button>
              </div>
            `).join("")}
          </div>`
        : `<div style="color:var(--muted);font-size:0.76rem">No direct Greek↔Arabic cognate match found for skeleton <code>${escapeHtml(xc.universal_skeleton || "—")}</code>. Check the <b>Cross-Cultural</b> tab for non-cognate recipe-guild translation candidates!</div>`;
      slot.innerHTML = `${fmHtml}${chainHtml}${matchesHtml}`;
      slot.querySelectorAll("[data-jump-cid]").forEach(btn => {
        btn.addEventListener("click", () => jumpToDomainCluster(btn.dataset.jumpDomain, Number(btn.dataset.jumpCid)));
      });
    } catch (err) {
      slot.innerHTML = `<span style="color:var(--red)">Error: ${escapeHtml(err.message)}</span>`;
    }
  });

  document.getElementById("loadSynBtn").addEventListener("click", async () => {
    const slot = document.getElementById("synonymsSlot");
    slot.innerHTML = `<span style="color:var(--muted);font-size:0.78rem">Computing 2nd-order ingredient profile &amp; synonym cues...</span>`;
    try {
      const syns = await fetchJSON(`/api/clusters/${d.cluster_id}/synonyms?limit=12`);
      if (!syns.length) {
        slot.innerHTML = `<span style="color:var(--muted);font-size:0.78rem">No strong distributional synonyms found yet.</span>`;
        return;
      }
      syns.forEach(s => {
        termTooltipRegistry[String(s.cluster_id)] = {
          cluster_id: s.cluster_id,
          canonical_form: s.canonical_form,
          romanized: s.romanized,
          variant_key: s.variant_key,
          doc_count: s.doc_count,
          english_gloss: s.english_gloss,
          category: s.category,
          summary: s.summary,
        };
      });
      slot.innerHTML = syns.map(s => {
        const tag = s.relation_type === "explicit_synonym_or_substitute"
          ? "explicit"
          : (s.relation_type === "distributional_synonym" ? "synonym?" : "related");
        const border = tag === "explicit" ? "border-color:var(--gold)" : (tag === "synonym?" ? "border-color:var(--green)" : "");
        return `<span class="chip clickable" style="${border}" data-xlink="${s.cluster_id}">${escapeHtml(s.english_gloss || s.romanized)} · <span class="ar">${escapeHtml(s.canonical_form)}</span> <small>(${tag}, sim ${s.profile_similarity})</small></span>`;
      }).join("");
      bindCrosslinks(slot);
    } catch (err) {
      slot.innerHTML = `<span style="color:var(--red)">Error: ${escapeHtml(err.message)}</span>`;
    }
  });

  function renderRecipeDiffData(diff) {
    const slot = document.getElementById("recipeDiffSlot");
    const coreChips = (diff.core_ingredients || []).slice(0, 14).map(t =>
      `<span class="chip clickable" style="border-color:var(--green)" data-xlink="${t.cluster_id}">${escapeHtml(t.english_gloss || t.romanized)} <small>(${t.shared_in_versions}/${diff.versions_compared})</small></span>`
    ).join("");
    const llm = diff.llm_comparison;
    const llmHtml = llm ? `
      <div class="dossier-box" style="margin:0.5rem 0">
        <div class="dossier-gloss">Lemonade Recipe Comparison</div>
        <div class="dossier-summary">${escapeHtml(llm.preparation_summary || "")}</div>
        ${(llm.key_differences || []).map(k => `<div style="font-size:0.78rem;margin:0.25rem 0"><b>${escapeHtml(k.manuscript)}:</b> ${escapeHtml(k.distinctive_elements)}</div>`).join("")}
        ${(llm.substitutions_and_synonyms || []).length ? `<div class="dossier-etym"><b>Substitutions &amp; Synonyms:</b> ${llm.substitutions_and_synonyms.map(escapeHtml).join(" · ")}</div>` : ""}
      </div>
    ` : "";
    const verHtml = (diff.versions || []).map(v => `
      <div class="tl-row" style="flex-direction:column;gap:0.25rem;margin-top:0.35rem">
        <div><b>${v.date_ah ? v.date_ah + " AH" : "undated"}</b> · ${escapeHtml(v.doc_id)} <span class="badge independent">${escapeHtml(v.source_type)}</span></div>
        <div class="chips">
          ${(v.shared_ingredients || []).slice(0, 6).map(t => `<span class="chip clickable" style="font-size:0.74rem;border-color:var(--green)" data-xlink="${t.cluster_id}">${escapeHtml(t.english_gloss || t.romanized)}</span>`).join("")}
          ${(v.unique_ingredients || []).slice(0, 5).map(t => `<span class="chip clickable" style="font-size:0.74rem;border-color:var(--orange)" data-xlink="${t.cluster_id}">+ ${escapeHtml(t.english_gloss || t.romanized)}</span>`).join("")}
        </div>
      </div>
    `).join("");
    slot.innerHTML = `
      ${llmHtml}
      <div style="margin:0.35rem 0 0.25rem;color:var(--muted);font-size:0.74rem">Core shared ingredients across ${diff.versions_compared} manuscripts (green = shared, orange = unique addition):</div>
      <div class="chips">${coreChips || "<span>No shared co-occurring rare ingredients.</span>"}</div>
      ${verHtml}
    `;
    bindCrosslinks(slot);
  }

  document.getElementById("loadDiffBtn").addEventListener("click", async () => {
    document.getElementById("recipeDiffSlot").textContent = "Computing ingredient matrix across manuscripts...";
    const diff = await fetchJSON(`/api/clusters/${d.cluster_id}/recipe-diff`);
    renderRecipeDiffData(diff);
  });

  document.getElementById("llmDiffBtn").addEventListener("click", async () => {
    const btn = document.getElementById("llmDiffBtn");
    btn.disabled = true;
    btn.textContent = "Comparing...";
    try {
      const model = document.getElementById("modelSelect").value || null;
      const diff = await fetchJSON(`/api/clusters/${d.cluster_id}/recipe-diff/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, provider: "lemonade", include_embeddings: false }),
      });
      renderRecipeDiffData(diff);
    } catch (err) {
      alert("Recipe comparison failed: " + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Compare w/ Lemonade";
    }
  });

  if (cy && currentView === "texts") {
    const docSet = new Set(d.documents.map(x => x.doc_id));
    cy.nodes().forEach(n => n.style("opacity", docSet.has(n.id()) ? 1 : 0.22));
    cy.edges().forEach(e => {
      const keep = docSet.has(e.source().id()) && docSet.has(e.target().id());
      e.style("opacity", keep ? 0.9 : 0.08);
    });
  }
}

async function selectCluster(cid, pushTrail = true) {
  selectedClusterId = cid;
  document.querySelectorAll(".cluster-item").forEach(el => {
    el.classList.toggle("selected", Number(el.dataset.cid) === cid);
  });
  const d = await fetchJSON(`/api/clusters/${cid}`);
  fetch("/api/activity/event", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      domain: d.domain || activeDomain,
      variant_key: d.variant_key,
      event_type: "viewed",
      canonical_form: d.canonical_form,
      romanized: d.romanized,
      detail: (d.dossier && d.dossier.english_gloss) || "",
    }),
  }).catch(() => {});
  const label = (d.dossier && d.dossier.transliteration) || d.romanized || d.canonical_form;
  if (pushTrail) {
    if (!navTrail.length || navTrail[navTrail.length - 1].cluster_id !== cid) {
      navTrail.push({ cluster_id: cid, label });
    }
  } else if (!navTrail.length) {
    navTrail = [{ cluster_id: cid, label }];
  }
  renderClusterDetail(d);
  syncUrlHash();
  if (currentView === "map") renderTradeRouteMap(cid);
}
