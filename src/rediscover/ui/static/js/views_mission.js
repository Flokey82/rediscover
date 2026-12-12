let missionPlanStrategy = "balanced";
let missionPlanDocId = "";
let missionHypFilter = "";

const AGENT_GOAL_PRESETS = {
  mystery_lexicon: "Investigate top clean dictionary-unmatched terms, rule out morphological or OCR false positives, check guild neighbors and explicit multilingual synonyms, and locate corroborating primary manuscripts.",
  protocol_evolution: "Find and compare multi-step procedures or protocols across manuscripts (recipes, chemistry/alchemy, rituals, festivals, or craft methods), extract structured steps/roles/materials, and trace substitutions over time.",
  ritual_civic_inquiry: "Investigate multi-step ritual, liturgical, festival, or civic-administrative protocols in the corpus: map officials/roles, calendar/astrological timing, venues, provisions, and spoken formulas or clauses.",
  corpus_gap_hunter: "Use find_corpus_gaps and query_external_catalogs to identify missing temporal/regional bridges and encyclopedia-only terms missing from everyday practice, then propose specific open primary sources to ingest next.",
  hypothesis_verification: "Review open hypotheses in hypothesis memory (list_hypotheses), test each against current witnesses, explicit synonyms, and cross-lingual links, and update or falsify them rigorously.",
  social_institution_audit: "Cross-reference actors, officials, merchants, or cited authorities in query_social_graph with primary-source passages and protocols to map social ties and institutional roles.",
  custom_brief: "",
};
let agentPlaybooksCache = [];

async function renderMissionControl() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";

  const dictTitleByDomain = {
    arabic_premodern: "Tāj al-ʿArūs · Lisān al-ʿArab · Muḥkam · Qāmūs · Mukhaṣṣaṣ · Ṣiḥāḥ · al-ʿAyn · Dozy · Arabic/Persian/Hebrew Wiktionary",
    greek_ancient: "Perseus LSJ (27 vols) · Logeion ShortDefs · Perseus Morpheus (804K) · Ancient & Koine Greek Wiktionary",
    latin_medieval: "Perseus Lewis & Short · Whitaker's Words · Classical & Medieval Latin Wiktionary",
    sanskrit_ayurveda: "Cologne CSL (MW · Apte 57/90 · PWG · PW · Vācaspatyam · Śabdakalpadruma · SHS · Wilson · BHS) · Sanskrit Wiktionary",
  };
  const sec1DictLabel = dictTitleByDomain[activeDomain] || dictTitleByDomain.arabic_premodern;

  pane.innerHTML = `
    <div style="margin-bottom:0.9rem">
      <b style="font-size:1.08rem;color:#fff">Mission Control · Agentic Auto-Researcher, Real-Time Queue &amp; FAIR Publisher</b>
      <div style="color:var(--muted);font-size:0.8rem;margin-top:0.2rem">
        Launch and monitor the Scientist + Skeptic Agentic Researcher, track Hypothesis Verification Memory, watch OCR/dictionary jobs live via SSE, and export FAIR releases.
      </div>
    </div>

    <div class="section-title">1. Official Dictionary Cross-Check (${escapeHtml(sec1DictLabel)})</div>
    <div id="dictStatusSummary" class="chips" style="margin-bottom:0.55rem">Loading dictionary status...</div>
    <div style="display:flex;gap:0.45rem;flex-wrap:wrap;margin-bottom:0.85rem">
      <button class="btn" id="syncDictBtn">Re-Sync Dictionaries Against All Clusters</button>
      <button class="btn" id="filterUnattBtn">Show ★ Dict-Unmatched in Sidebar</button>
      <button class="btn" id="seedUnattBtn">Queue Top 8 Unmatched Clusters for Lemonade</button>
    </div>

    <div class="occ-card" style="margin-bottom:1.1rem;border-color:#bc8cff55">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.4rem">
        <b style="color:#e0c8ff;font-size:0.93rem">🔎 Lexicon Audit &amp; Sense-Shift Detector (Multi-Sense Dict vs. Contextual Dossiers)</b>
        <span style="font-size:0.71rem;color:var(--muted)">Batched dense-LLM audit (no thinking) · catches novel technical senses &amp; dossier errors</span>
      </div>
      <div id="lexAuditSummary" class="chips" style="margin-bottom:0.55rem">Loading lexicon audit stats...</div>
      <div style="display:flex;gap:0.5rem;flex-wrap:wrap;align-items:center;margin-bottom:0.45rem;font-size:0.74rem">
        <select id="lexAuditDomainSel" style="width:auto;font-size:0.74rem;padding:0.18rem 0.35rem">
          <option value="active" selected>Active domain (${escapeHtml(activeDomain)})</option>
          <option value="all">All 4 domains</option>
        </select>
        <select id="lexAuditModelSel" style="width:auto;max-width:240px;font-size:0.74rem;padding:0.18rem 0.35rem"></select>
        <select id="lexAuditLimitSel" style="width:auto;font-size:0.74rem;padding:0.18rem 0.35rem" title="Max pending dossiers per domain in this pass">
          <option value="24">Next 24 / domain</option>
          <option value="60" selected>Next 60 / domain</option>
          <option value="200">Next 200 / domain</option>
          <option value="1000">All pending</option>
        </select>
        <select id="lexAuditBatchSel" style="width:auto;font-size:0.74rem;padding:0.18rem 0.35rem" title="Words per LLM batch prompt">
          <option value="6" selected>6 / prompt</option>
          <option value="8">8 / prompt</option>
          <option value="12">12 / prompt</option>
        </select>
        <label style="display:flex;align-items:center;gap:0.25rem;cursor:pointer;color:var(--muted)" title="Refresh Tier 0 local dictionary recheck first">
          <input type="checkbox" id="lexAuditTier0Cb" style="width:auto" /> Tier 0 recheck
        </label>
        <label style="display:flex;align-items:center;gap:0.25rem;cursor:pointer;color:var(--muted)" title="Auto-confirm obvious same-meaning dossiers via Qwen3-Embedding-8B before LLM">
          <input type="checkbox" id="lexAuditTier1Cb" style="width:auto" /> Tier 1 Embeddings
        </label>
        <label style="display:flex;align-items:center;gap:0.25rem;cursor:pointer;color:var(--muted)" title="Run batched Wiktionary MediaWiki lookup (50 words/req) before LLM">
          <input type="checkbox" id="lexAuditTier3Cb" style="width:auto" /> Tier 3 Wiktionary
        </label>
      </div>
      <div style="display:flex;gap:0.45rem;flex-wrap:wrap;align-items:center">
        <button class="btn primary" id="runLexAuditBtn" style="font-size:0.75rem;font-weight:700">🔎 Queue Batched Lexicon Audit</button>
        <button class="btn" id="runOnlineBatchBtn" style="font-size:0.74rem;border-color:#58a6ff88;color:#79c0ff" title="Query Wiktionary, Sefaria, Cologne CDSL &amp; Wikidata in batches (zero GPU, cached in SQLite)">🌐 Batch Online Dict Check</button>
        <select id="onlineBatchLimitSel" style="width:auto;font-size:0.73rem;padding:0.16rem 0.3rem" title="Max unchecked words per domain for online dictionary batch">
          <option value="25">25 / dom</option>
          <option value="50" selected>50 / dom</option>
          <option value="150">150 / dom</option>
        </select>
        <button class="btn" id="refreshAuditErrorsBtn" style="font-size:0.74rem;border-color:#f8514988;color:#ffb4ae">↻ Re-Research Flagged Dossier Errors</button>
        <button class="btn" id="filterFoundExtBtn" style="font-size:0.73rem;border-color:#58a6ff66;color:#a5d6ff">🌐 Show Found Externally</button>
        <button class="btn" id="filterNovelSenseBtn" style="font-size:0.73rem;border-color:#bc8cff88;color:#e0c8ff">✦ Show Novel Senses</button>
        <button class="btn" id="filterDossierErrBtn" style="font-size:0.73rem;border-color:#f8514966;color:#ffa198">⚠ Show Dossier Errors</button>
      </div>
      <div style="margin-top:0.55rem;padding-top:0.5rem;border-top:1px solid var(--border)">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;flex-wrap:wrap;margin-bottom:0.35rem">
          <b style="color:#ffcf66;font-size:0.8rem">🌐 Online Dictionary Prescreen &amp; Dense-Model Coverage (0% GPU Indicator)</b>
          <span style="font-size:0.7rem;color:var(--muted)">1-click sidebar jump filters · read-only external verification</span>
        </div>
        <div id="onlinePrescreenChips" class="chips" style="margin-bottom:0.4rem">Loading online prescreen counts...</div>
        <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center">
          <button class="btn" id="filterExtExactBtn" style="font-size:0.72rem;border-color:#f0b42988;color:#ffcf66">⚠ Verify Online FP Hits</button>
          <button class="btn" id="filterExtFuzzyBtn" style="font-size:0.72rem;border-color:#58a6ff66;color:#9ecbff">🔍 Variant / Proper Noun Hits</button>
          <button class="btn" id="filterExtZeroBtn" style="font-size:0.72rem;border-color:#f778ba88;color:#ff9bce">★ 0 Web Hits (Unknowns)</button>
          <button class="btn" id="filterTierDenseBtn" style="font-size:0.72rem;border-color:#34d39988;color:#6ee7b7">💎 Dense-31B Verified</button>
          <button class="btn" id="filterTierMoeBtn" style="font-size:0.72rem;border-color:#6366f188;color:#a5b4fc">⚡ 26B-MoE Triage</button>
        </div>
      </div>
    </div>

    <div class="occ-card" style="margin-bottom:1.1rem;border-color:#58a6ff55">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.5rem">
        <b style="color:#79c0ff;font-size:0.96rem">⚡ Full-Auto Research &amp; Re-Research Engine (Resumable &amp; Cancellable)</b>
        <span style="font-size:0.72rem;color:var(--muted)">Runs sequentially in Live Queue · skips transient single-word errors · Cancel anytime &amp; resume later</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0.65rem">
        <div style="background:var(--panel);border:1px solid var(--border);border-radius:7px;padding:0.65rem;display:flex;flex-direction:column;gap:0.4rem">
          <b style="color:#ffd866;font-size:0.84rem">1) Full Auto Research (All Unanalyzed)</b>
          <div style="font-size:0.72rem;color:var(--muted)">Queue every unanalyzed cluster matching your filter for overnight Lemonade discovery.</div>
          <select id="autoResearchStatusSel" style="font-size:0.74rem;padding:0.2rem 0.35rem">
            <option value="unattested" selected>★ Dict-Unmatched (unattested)</option>
            <option value="not_in_dicts">★ All Not in Dicts (Unmatched + Variants)</option>
            <option value="unrecorded_variant">★ Unrecorded Variants only</option>
          </select>
          <select id="autoResearchDomainSel" style="font-size:0.74rem;padding:0.2rem 0.35rem">
            <option value="active" selected>Active domain (${escapeHtml(activeDomain)})</option>
            <option value="all">All loaded domains</option>
          </select>
          <select id="autoResearchModelSel" style="font-size:0.74rem;padding:0.2rem 0.35rem"></select>
          <div id="autoResearchPreview" style="font-size:0.73rem;color:#c9d6e8;min-height:1.2rem">Counting targets...</div>
          <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-top:auto">
            <button class="btn primary" id="queueAllUnattBtn" style="flex:1;font-size:0.74rem;font-weight:700">🚀 Queue ALL</button>
            <button class="btn" id="queue25UnattBtn" style="font-size:0.73rem">+ Next 25</button>
          </div>
        </div>

        <div style="background:var(--panel);border:1px solid var(--border);border-radius:7px;padding:0.65rem;display:flex;flex-direction:column;gap:0.4rem">
          <b style="color:#ffa657;font-size:0.84rem">2) Full Auto Re-Research (New Evidence)</b>
          <div style="font-size:0.72rem;color:var(--muted)">Re-analyze every stale dossier that gained new manuscripts, synonyms, or bridges. Only genuine factual shifts are archived.</div>
          <select id="autoStaleDomainSel" style="font-size:0.74rem;padding:0.2rem 0.35rem">
            <option value="active" selected>Active domain (${escapeHtml(activeDomain)})</option>
            <option value="all">All loaded domains</option>
          </select>
          <select id="autoStaleModelSel" style="font-size:0.74rem;padding:0.2rem 0.35rem"></select>
          <div id="autoStalePreview" style="font-size:0.73rem;color:#c9d6e8;min-height:1.2rem">Checking stale dossiers...</div>
          <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-top:auto">
            <button class="btn primary" id="queueAllStaleBtn" style="flex:1;font-size:0.74rem;font-weight:700">↻ Queue ALL New Evidence</button>
          </div>
        </div>

        <div style="background:var(--panel);border:1px solid var(--border);border-radius:7px;padding:0.65rem;display:flex;flex-direction:column;gap:0.4rem">
          <b style="color:#e0c8ff;font-size:0.84rem">3) Re-Research Cohort w/ Different Model</b>
          <div style="font-size:0.72rem;color:var(--muted)">Upgrade existing mysteries, unattested terms, or low-confidence dossiers using a stronger or newer LLM.</div>
          <select id="autoCohortScopeSel" style="font-size:0.74rem;padding:0.2rem 0.35rem">
            <option value="mysteries" selected>🔍 Every Mystery (is_mystery)</option>
            <option value="unattested">★ Every Analyzed Dict-Unmatched</option>
            <option value="not_in_dicts">★ Every Analyzed Not-in-Dicts</option>
            <option value="unrecorded_variant">★ Every Analyzed Unrec. Variant</option>
            <option value="strict_low_confidence">🔴 Strictly Low Confidence</option>
            <option value="low_confidence">⚠️ Low &amp; Medium Confidence</option>
            <option value="unverified">⏳ All Unverified AI Dossiers</option>
            <option value="all_analyzed">📚 Every Analyzed Dossier</option>
          </select>
          <select id="autoCohortDomainSel" style="font-size:0.74rem;padding:0.2rem 0.35rem">
            <option value="active" selected>Active domain (${escapeHtml(activeDomain)})</option>
            <option value="all">All loaded domains</option>
          </select>
          <select id="autoCohortModelSel" style="font-size:0.74rem;padding:0.2rem 0.35rem"></select>
          <div style="display:flex;flex-direction:column;gap:0.2rem;font-size:0.72rem;color:var(--muted)">
            <label style="display:flex;align-items:center;gap:0.3rem;cursor:pointer">
              <input type="checkbox" id="autoCohortDiffModelCb" style="width:auto" checked /> Only dossiers from a different model (resumable)
            </label>
            <label style="display:flex;align-items:center;gap:0.3rem;cursor:pointer">
              <input type="checkbox" id="autoCohortSkipVerCb" style="width:auto" checked /> Skip human-verified dossiers
            </label>
          </div>
          <div id="autoCohortPreview" style="font-size:0.73rem;color:#c9d6e8;min-height:1.2rem">Counting cohort...</div>
          <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-top:auto">
            <button class="btn primary" id="queueCohortBtn" style="flex:1;font-size:0.74rem;font-weight:700">🧬 Queue Cohort Re-Research</button>
          </div>
        </div>
      </div>
    </div>

    <div class="section-title">2. Live Processing Queue (Real-Time SSE)</div>
    <div id="liveJobsSlot" style="margin-bottom:0.85rem">Connecting to live queue...</div>

    <div class="occ-card" style="margin-bottom:1.1rem;border-color:#bc8cff55">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.45rem">
        <b style="color:#e0c8ff;font-size:0.96rem">🤖 3A. Agentic Auto-Researcher (Scientist + Skeptic Critique + Corpus-Gap Planner)</b>
        <span id="agentDiskBadge" class="chip" style="font-size:0.72rem;border-color:#3fb95066">💾 Checking disk budget...</span>
      </div>
      <div style="font-size:0.77rem;color:var(--muted);margin-bottom:0.5rem">
        Iteratively reasons with tools (concordance &amp; semantic search, witness diff, guild neighbors, multi-step protocol extraction, social graph, Corpus-Gap Planner, and archival IIIF catalogs), then runs an adversarial <b>Skeptic Critique</b> pass tuned to your active playbook &amp; lens (<code>${escapeHtml(activeLens || "general_research")}</code>).
      </div>
      <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;margin-bottom:0.45rem;font-size:0.75rem">
        <label style="display:flex;align-items:center;gap:0.3rem;color:var(--muted)">
          Playbook:
          <select id="agentPlaybookSel" style="width:auto;max-width:290px;font-size:0.74rem;padding:0.16rem 0.35rem">
            <option value="mystery_lexicon">🔍 Unattested Lexicon &amp; Loanword Hunt</option>
            <option value="protocol_evolution">🧬 Multi-Step Protocol, Recipe &amp; Ritual Evolution</option>
            <option value="ritual_civic_inquiry">🏛️ Ritual, Festival &amp; Civic Protocol Audit</option>
            <option value="corpus_gap_hunter">🌉 Corpus Gaps &amp; External Archive Planner</option>
            <option value="hypothesis_verification">🧪 Adversarial Hypothesis Re-Testing</option>
            <option value="social_institution_audit">✉️ Actors, Correspondence &amp; Institutional Network</option>
            <option value="custom_brief">📝 Custom Research Brief (Free-Form)</option>
          </select>
        </label>
        <button class="btn" id="previewGapsBtn" style="font-size:0.72rem;padding:0.18rem 0.5rem;border-color:#58a6ff88;color:#79c0ff">📋 Preview Corpus Gaps Now</button>
      </div>
      <textarea id="agentGoalInput" rows="2" placeholder="Research goal / question..." style="width:100%;margin-bottom:0.4rem;font-size:0.79rem;resize:vertical">${escapeHtml(AGENT_GOAL_PRESETS.mystery_lexicon)}</textarea>
      <textarea id="agentCustomInstrInput" rows="2" placeholder="Optional custom research instructions / guardrails (e.g. 'Focus on blue pigments lapis vs indigo', 'Compare festival officials across centuries', 'Extract spoken ritual formulas')..." style="width:100%;margin-bottom:0.5rem;font-size:0.76rem;resize:vertical"></textarea>
      <div style="display:flex;gap:0.65rem;flex-wrap:wrap;align-items:center;margin-bottom:0.55rem;font-size:0.75rem">
        <label style="display:flex;align-items:center;gap:0.25rem;color:var(--muted)" title="Auto picks your heavyweight dense reasoner (Gemma-4-31B-it-MTP / Qwen3.6-27B-MTP)">
          Model:
          <select id="agentModelSel" style="width:auto;max-width:210px;font-size:0.74rem;padding:0.15rem 0.35rem">
            <option value="">Auto (Heavyweight: Gemma-4-31B)</option>
            <option value="Gemma-4-31B-it-MTP-GGUF">Gemma-4-31B-it-MTP-GGUF</option>
            <option value="Qwen3.6-27B-MTP-GGUF">Qwen3.6-27B-MTP-GGUF</option>
            <option value="Qwen3-Next-80B-A3B-Instruct-GGUF">Qwen3-Next-80B-A3B-Instruct-GGUF</option>
            <option value="__topbar__">Use top-bar model</option>
          </select>
        </label>
        <label style="display:flex;align-items:center;gap:0.25rem;color:var(--muted)">
          Steps:
          <select id="agentMaxStepsSel" style="width:auto;font-size:0.74rem;padding:0.15rem 0.35rem">
            <option value="6">6</option>
            <option value="8" selected>8</option>
            <option value="12">12</option>
          </select>
        </label>
        <label style="display:flex;align-items:center;gap:0.25rem;color:var(--muted)" title="Refuse live IIIF downloads if free disk space drops below this floor">
          Disk floor (GB):
          <input id="agentMinFreeGbIn" type="number" value="20" min="2" max="500" style="width:62px;font-size:0.74rem;padding:0.15rem 0.35rem" />
        </label>
        <label style="display:flex;align-items:center;gap:0.3rem;cursor:pointer;color:#e0c8ff">
          <input type="checkbox" id="agentSkepticCb" style="width:auto" checked /> 🧐 Skeptic Philologist Critique
        </label>
        <label style="display:flex;align-items:center;gap:0.3rem;cursor:pointer;color:#ffa657" title="Allow the agent to download IIIF folios and run preprocessed Kraken HTR live (bounded by disk & fetch caps)">
          <input type="checkbox" id="agentAllowFetchCb" style="width:auto" /> ⚡ Allow live IIIF fetch &amp; OCR (max 3)
        </label>
        <button class="btn primary" id="launchAgentBtn" style="margin-left:auto;font-weight:700">🚀 Launch Agentic Researcher</button>
      </div>
      <div id="agentGapsSlot" style="font-size:0.76rem;color:var(--muted)"></div>
    </div>

    <div class="occ-card" style="margin-bottom:1.1rem">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.45rem">
        <b style="color:#fff;font-size:0.93rem">🧪 3B. Hypothesis Verification &amp; Falsification Memory</b>
        <div id="hypStatsBar" style="display:flex;gap:0.3rem;flex-wrap:wrap"></div>
      </div>
      <div id="hypothesesSlot" style="max-height:260px;overflow-y:auto;font-size:0.78rem;color:var(--muted)">Loading hypothesis memory...</div>
    </div>

    <div class="grid-2-auto" style="margin-bottom:1.1rem">
      <div class="occ-card">
        <div style="font-weight:700;color:#fff;margin-bottom:0.45rem">4. Batch Plan Researcher (One-Shot)</div>
        <div style="font-size:0.77rem;color:var(--muted);margin-bottom:0.55rem">
          Choose a research strategy: discover top unmatched terms, target <b>co-occurring unknown hotspots</b> sitting together in the same recipe/guild, or <b>complete a manuscript</b>.
        </div>
        <div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.5rem;align-items:center">
          <select id="planStrategySel" style="flex:1;min-width:140px;font-size:0.76rem">
            <option value="balanced" ${missionPlanStrategy === "balanced" ? "selected" : ""}>Balanced Discovery (Unmatched + Variants + Bridges)</option>
            <option value="cooccurring_hotspots" ${missionPlanStrategy === "cooccurring_hotspots" ? "selected" : ""}>🔥 Co-Occurring Unknown Hotspots (Close Together)</option>
            <option value="manuscript" ${missionPlanStrategy === "manuscript" ? "selected" : ""}>📜 Complete a Manuscript (Closest to 100%)</option>
          </select>
          <input id="planDocIdIn" placeholder="Optional doc_id..." value="${escapeHtml(missionPlanDocId)}" style="width:140px;font-size:0.75rem;display:${missionPlanStrategy === "manuscript" ? "inline-block" : "none"}" />
        </div>
        <div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.6rem">
          <button class="btn" id="proposePlanBtn">Propose Research Plan</button>
          <button class="btn primary" id="runPlanLlmBtn">Run Plan w/ Lemonade</button>
          <button class="btn" id="runPlanFastBtn">Run Evidence-Only (Instant)</button>
        </div>
        <div id="proposedPlanSlot" style="font-size:0.78rem;color:var(--muted)">Click "Propose Research Plan" to inspect the next batch targets.</div>
      </div>

      <div class="occ-card">
        <div style="font-weight:700;color:#fff;margin-bottom:0.45rem">5. Queue IIIF Manuscript Download &amp; Kraken OCR</div>
        <div style="font-size:0.77rem;color:var(--muted);margin-bottom:0.45rem">
          Paste any open Wellcome Collection, QDL, or Cambridge CUDL IIIF manifest URL to queue high-res (2600px) folio downloads &amp; auto-preprocessed Kraken HTR.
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

    <div class="occ-card" style="margin-bottom:1.1rem;border-color:#3fb95055">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.4rem">
        <b style="color:#7ee787;font-size:0.95rem">📂 Bring Your Own Source Material (Custom Collection Importer)</b>
        <span style="font-size:0.72rem;color:var(--muted)">Import any folder (.txt, .md, .csv, .jsonl, .xml/TEI, .ocr.json) or paste raw sources → live Explorer domain</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:0.4rem;margin-bottom:0.45rem;font-size:0.75rem">
        <input id="byosDomainIn" placeholder="Collection slug (e.g. custom_festivals)" value="custom_research" />
        <input id="byosTitleIn" placeholder="Display title (e.g. Festival Ordinances)" />
        <select id="byosLangSel">
          <option value="multilingual_unicode" selected>🌐 Multilingual / Unicode (Auto)</option>
          <option value="english_historical">🇬🇧 Historical English</option>
          <option value="latin">🏛️ Classical / Medieval Latin</option>
          <option value="greek">🏺 Ancient / Byzantine Greek</option>
          <option value="arabic">📜 Classical Arabic</option>
          <option value="sanskrit">🪷 Sanskrit (IAST)</option>
        </select>
        <select id="byosLensSel">
          <option value="general_research" selected>🌐 General Research</option>
          <option value="ritual_magic_liturgy">🕯️ Ritual, Magic &amp; Liturgy</option>
          <option value="civic_festival_admin">🏛️ Festivals, Civic &amp; Logistics</option>
          <option value="chemistry_alchemy">⚗️ Chemistry &amp; Alchemy</option>
          <option value="legal_diplomatic">📜 Law, Charters &amp; Diplomacy</option>
          <option value="crafts_cookery_agronomy">🍲 Cookery, Agronomy &amp; Crafts</option>
          <option value="medicine_pharmacology">🧪 Medicine &amp; Pharmacology</option>
        </select>
        <select id="byosDiscSel">
          <option value="" selected>Auto-detect discipline</option>
          <option value="ritual_magic_liturgy">🕯️ Ritual / Magic / Liturgy</option>
          <option value="civic_festival_admin">🏛️ Civic / Festival Admin</option>
          <option value="alchemy_chemistry">⚗️ Alchemy / Chemistry</option>
          <option value="legal_diplomatic">📜 Legal / Diplomatic</option>
          <option value="astronomy_calendar_math">🌙 Astronomy / Calendar / Math</option>
          <option value="crafts_manufacturing">🎨 Crafts / Metals / Pigments</option>
          <option value="cooking">🍲 Cooking / Dietetics</option>
          <option value="medicine">🧪 Medicine</option>
          <option value="general_humanities">📚 General Humanities</option>
        </select>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:0.65rem">
        <div style="background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:0.55rem">
          <div style="font-size:0.77rem;font-weight:700;color:#c9d6e8;margin-bottom:0.35rem">Option A: Import Local Folder / File</div>
          <input id="byosFolderIn" placeholder="Local path e.g. data/my_sources/pgm_rituals" style="width:100%;margin-bottom:0.4rem" />
          <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap">
            <label style="font-size:0.72rem;color:var(--muted)">Min docs: <input id="byosMinDocsIn" type="number" value="2" min="1" max="10" style="width:48px;font-size:0.73rem;padding:0.12rem 0.25rem" /></label>
            <button class="btn primary" id="byosImportFolderBtn" style="font-size:0.74rem">📁 Import Folder &amp; Build Graph</button>
          </div>
        </div>
        <div style="background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:0.55rem">
          <div style="font-size:0.77rem;font-weight:700;color:#c9d6e8;margin-bottom:0.35rem">Option B: Paste Source Texts Directly (separate multiple docs with <code>===</code>)</div>
          <textarea id="byosPasteIn" rows="3" placeholder="Title: Solstice Festival Decree&#10;Date: 140 CE&#10;&#10;On the eve of the solstice, the magistrates assemble...&#10;===&#10;Title: Autumn Procession Charter&#10;..." style="width:100%;font-size:0.75rem;margin-bottom:0.35rem;resize:vertical"></textarea>
          <button class="btn primary" id="byosImportPasteBtn" style="font-size:0.74rem">📝 Import Pasted Sources</button>
        </div>
      </div>
      <div style="margin-top:0.5rem;padding-top:0.45rem;border-top:1px solid #263244;display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap;font-size:0.74rem">
        <span style="color:#ffd866;font-weight:700">✨ 1-Click Non-Medical Starter Packs:</span>
        <button class="btn" data-starter-pack="custom_assyrian_rituals" style="font-size:0.71rem;padding:0.15rem 0.5rem;border-color:#d2a8ff66;color:#d2a8ff">🕯️ Assyrian Rituals &amp; Omens (SAA 10)</button>
        <button class="btn" data-starter-pack="custom_civic_festivals" style="font-size:0.71rem;padding:0.15rem 0.5rem;border-color:#e3b34166;color:#ffd866">🏛️ Civic Festivals &amp; Pageants</button>
        <button class="btn" data-starter-pack="custom_alchemy_crafts" style="font-size:0.71rem;padding:0.15rem 0.5rem;border-color:#bc8cff66;color:#bc8cff">⚗️ Alchemy, Pigments &amp; Crafts</button>
      </div>
      <div id="byosStatusSlot" style="font-size:0.75rem;color:var(--muted);margin-top:0.45rem"></div>
    </div>

    <div class="grid-2-auto">
      <div style="min-width:0">
        <div class="section-title">Saved Autonomous &amp; Agentic Lab Reports</div>
        <div id="reportsListSlot" class="timeline" style="max-height:260px;overflow-y:auto">Loading reports...</div>
      </div>
      <div style="min-width:0">
        <div class="section-title" style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
          <span>6. FAIR Scientific Release &amp; GitHub Pages Site</span>
          <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
            <button class="btn primary" id="runFairExportBtn" style="font-size:0.72rem;padding:0.18rem 0.55rem">Export FAIR Bundle</button>
            <button class="btn" id="publishSiteBtn" style="font-size:0.72rem;padding:0.18rem 0.55rem;border-color:#3fb95088;color:#7ee787">Publish Static Site</button>
          </div>
        </div>
        <div style="font-size:0.75rem;color:var(--muted);margin-bottom:0.45rem">
          Exports <b>CSV + explicit_synonyms.csv + TEI Lex-0 + OntoLex-Lemon (Wikidata QIDs) + corpus_lock.json + DATA_CARD.md + CITATION.cff</b>.
        </div>
        <div id="exportsListSlot" class="timeline" style="max-height:200px;overflow-y:auto">Loading exports...</div>
      </div>
    </div>
  `;

  ensureJobsStream();
  const initialJobs = await fetchJSON("/api/jobs?limit=60");
  initialJobs.forEach(j => { liveJobsMap[j.job_id] = j; });
  updateLiveJobsPane();
  refreshMissionSecondary();

  // Hydrate playbooks dynamically (including any user-defined playbooks in data/playbooks/)
  fetchJSON("/api/agent/playbooks").then(pbRes => {
    const pbs = (pbRes && pbRes.playbooks) || [];
    if (!pbs.length) return;
    agentPlaybooksCache = pbs;
    const sel = document.getElementById("agentPlaybookSel");
    if (sel) {
      const cur = sel.value;
      sel.innerHTML = pbs
        .map(p => `<option value="${escapeHtml(p.id)}">${p.icon || "🧭"} ${escapeHtml(p.label)}</option>`)
        .join("");
      if (cur && pbs.some(p => p.id === cur)) sel.value = cur;
    }
    for (const p of pbs) {
      if (p.default_goal) AGENT_GOAL_PRESETS[p.id] = p.default_goal;
    }
  }).catch(() => {});

  const pbSel = document.getElementById("agentPlaybookSel");
  if (pbSel) {
    pbSel.addEventListener("change", () => {
      const key = pbSel.value;
      const box = document.getElementById("agentGoalInput");
      if (box && AGENT_GOAL_PRESETS[key] !== undefined && AGENT_GOAL_PRESETS[key]) {
        box.value = AGENT_GOAL_PRESETS[key];
      }
    });
  }

  // Bring-Your-Own-Source-Material (BYOS) Custom Collection Importer handlers
  const _byosSuccess = async (res) => {
    const slot = document.getElementById("byosStatusSlot");
    const dom = res.domain;
    const nDocs = (res.pipeline && res.pipeline.documents) || res.files_ingested || 0;
    const nCl = (res.pipeline && (res.pipeline.clusters_clean ?? res.pipeline.clusters_total)) || 0;
    if (slot) {
      slot.innerHTML = `<span style="color:#7ee787">✓ Imported <b>${escapeHtml(res.title || dom)}</b> into <code>${escapeHtml(dom)}</code> (${nDocs} docs, ${nCl} clusters).</span> <button class="btn primary" id="byosOpenDomBtn" style="padding:0.12rem 0.5rem;font-size:0.72rem;margin-left:0.4rem">Open in Explorer →</button>`;
      const openBtn = document.getElementById("byosOpenDomBtn");
      if (openBtn) {
        openBtn.addEventListener("click", async () => {
          await loadDomains();
          activeDomain = dom;
          if (res.default_lens) activeLens = res.default_lens;
          const dsel = document.getElementById("domainSelect");
          if (dsel) dsel.value = dom;
          syncDomainChrome();
          await loadExplorerSchema();
          resetSidebarFilters();
          await loadStats();
          await loadClusters();
          switchView("texts");
        });
      }
    }
    await loadDomains();
  };

  const byosFolderBtn = document.getElementById("byosImportFolderBtn");
  if (byosFolderBtn) {
    byosFolderBtn.addEventListener("click", async () => {
      const folderPath = (document.getElementById("byosFolderIn").value || "").trim();
      const slot = document.getElementById("byosStatusSlot");
      if (!folderPath) {
        if (slot) slot.innerHTML = `<span style="color:var(--red)">Enter a local folder or file path first.</span>`;
        return;
      }
      byosFolderBtn.disabled = true;
      if (slot) slot.textContent = "Importing source files and building manuscript/material networks...";
      try {
        const res = await fetchJSON("/api/collections/import-folder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            source_path: folderPath,
            domain: (document.getElementById("byosDomainIn").value || "").trim(),
            title: (document.getElementById("byosTitleIn").value || "").trim(),
            language_profile: document.getElementById("byosLangSel").value,
            default_lens: document.getElementById("byosLensSel").value,
            default_discipline: document.getElementById("byosDiscSel").value,
            min_docs: Number(document.getElementById("byosMinDocsIn").value || 2),
          }),
        });
        await _byosSuccess(res);
      } catch (err) {
        if (slot) slot.innerHTML = `<span style="color:var(--red)">${escapeHtml(err.message)}</span>`;
      } finally {
        byosFolderBtn.disabled = false;
      }
    });
  }

  const byosPasteBtn = document.getElementById("byosImportPasteBtn");
  if (byosPasteBtn) {
    byosPasteBtn.addEventListener("click", async () => {
      const raw = (document.getElementById("byosPasteIn").value || "").trim();
      const slot = document.getElementById("byosStatusSlot");
      if (!raw) {
        if (slot) slot.innerHTML = `<span style="color:var(--red)">Paste at least one source text first.</span>`;
        return;
      }
      const chunks = raw.split(/\n\s*===\s*\n/).map(s => s.trim()).filter(Boolean);
      const items = chunks.map((txt, idx) => ({ doc_id: `pasted_${idx + 1}`, text: txt }));
      byosPasteBtn.disabled = true;
      if (slot) slot.textContent = `Importing ${items.length} pasted source(s) and building graphs...`;
      try {
        const res = await fetchJSON("/api/collections/import-texts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            domain: (document.getElementById("byosDomainIn").value || "custom_research").trim(),
            title: (document.getElementById("byosTitleIn").value || "").trim(),
            language_profile: document.getElementById("byosLangSel").value,
            default_lens: document.getElementById("byosLensSel").value,
            default_discipline: document.getElementById("byosDiscSel").value,
            min_docs: items.length >= 2 ? 2 : 1,
            items,
          }),
        });
        await _byosSuccess(res);
      } catch (err) {
        if (slot) slot.innerHTML = `<span style="color:var(--red)">${escapeHtml(err.message)}</span>`;
      } finally {
        byosPasteBtn.disabled = false;
      }
    });
  }

  document.getElementById("previewGapsBtn").addEventListener("click", async () => {
    const slot = document.getElementById("agentGapsSlot");
    if (!slot) return;
    slot.innerHTML = "Scanning live cross-lingual bridges and corpus coverage for temporal & practice gaps...";
    try {
      const res = await fetchJSON(`/api/agent/corpus-gaps?domain=${encodeURIComponent(activeDomain)}&limit=8`);
      const gaps = res.gaps || [];
      slot.innerHTML = gaps.length
        ? `<div style="margin-top:0.35rem;border-top:1px solid var(--border);padding-top:0.4rem">
             <b style="color:#79c0ff">Detected ${res.gap_count} Corpus Gaps (showing top ${gaps.length}):</b>
             ${gaps.map(g => `
               <div style="margin:0.25rem 0;padding:0.3rem 0.45rem;background:var(--panel);border-radius:5px">
                 <b>${escapeHtml(g.term)}</b> <span class="badge mystery">${escapeHtml(g.gap_type)}</span>
                 <div style="font-size:0.73rem;color:#c9d6e8">${escapeHtml(g.summary)}</div>
               </div>
             `).join("")}
           </div>`
        : `<div style="margin-top:0.3rem">No major corpus gaps detected in current slice.</div>`;
    } catch (err) {
      slot.innerHTML = `<span style="color:var(--red)">Gap scan failed: ${escapeHtml(err.message)}</span>`;
    }
  });

  document.getElementById("launchAgentBtn").addEventListener("click", async () => {
    const btn = document.getElementById("launchAgentBtn");
    const playbook = (document.getElementById("agentPlaybookSel") && document.getElementById("agentPlaybookSel").value) || "mystery_lexicon";
    const goal = (document.getElementById("agentGoalInput").value || "").trim() || AGENT_GOAL_PRESETS[playbook] || AGENT_GOAL_PRESETS.mystery_lexicon;
    const customInstructions = (document.getElementById("agentCustomInstrInput") && document.getElementById("agentCustomInstrInput").value || "").trim();
    const maxSteps = Number(document.getElementById("agentMaxStepsSel").value || 8);
    const minFreeGb = Number(document.getElementById("agentMinFreeGbIn").value || 20);
    const enableSkeptic = Boolean(document.getElementById("agentSkepticCb").checked);
    const allowFetch = Boolean(document.getElementById("agentAllowFetchCb").checked);
    const agentSel = (document.getElementById("agentModelSel") && document.getElementById("agentModelSel").value) || "";
    const model = agentSel === "__topbar__"
      ? ((document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || null)
      : (agentSel || null);
    btn.disabled = true;
    btn.textContent = "Queued in Live Queue ✓";
    try {
      await fetchJSON("/api/agent/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          domain: activeDomain,
          lens: activeLens || "general_research",
          playbook,
          custom_instructions: customInstructions,
          goal,
          max_steps: maxSteps,
          allow_fetch: allowFetch,
          enable_skeptic: enableSkeptic,
          min_free_gb: minFreeGb,
          model,
        }),
      });
    } finally {
      setTimeout(() => {
        btn.disabled = false;
        btn.textContent = "🚀 Launch Agentic Researcher";
      }, 1500);
    }
  });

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
        title: `Analyze Top 8 Unattested Clusters (${activeDomain} · Lemonade)`,
        payload: { limit: 8, dict_status: "unattested", model },
      }),
    });
  });

  // ---- Full-Auto Research & Re-Research Engine wiring ----
  function _populateAutoModelSelect(selId, includeTopBarOption = true) {
    const sel = document.getElementById(selId);
    if (!sel) return;
    const topVal = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || "";
    const models = (Array.isArray(availableLlmModels) && availableLlmModels.length)
      ? availableLlmModels
      : (topVal ? [topVal] : []);
    const opts = [];
    if (includeTopBarOption) {
      opts.push(`<option value="__topbar__">Use top-bar model (${escapeHtml(topVal || "default")})</option>`);
    }
    models.forEach(m => {
      const selected = !includeTopBarOption && m === topVal ? "selected" : "";
      opts.push(`<option value="${escapeHtml(m)}" ${selected}>${escapeHtml(m)}</option>`);
    });
    if (!opts.length) opts.push(`<option value="">Default Lemonade model</option>`);
    sel.innerHTML = opts.join("");
  }

  function _resolveAutoModel(selId) {
    const sel = document.getElementById(selId);
    const val = sel ? sel.value : "";
    if (!val || val === "__topbar__") {
      return (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || null;
    }
    return val;
  }

  function _resolveAutoDomain(selId) {
    const sel = document.getElementById(selId);
    return (sel && sel.value === "all") ? "all" : activeDomain;
  }

  _populateAutoModelSelect("autoResearchModelSel", true);
  _populateAutoModelSelect("autoStaleModelSel", true);
  _populateAutoModelSelect("autoCohortModelSel", false);
  _populateAutoModelSelect("lexAuditModelSel", false);
  // Prefer dense Qwen3.6-27B-MTP-GGUF (no thinking) by default for cross-model auditing when available
  function _preferDenseAuditModel() {
    const sel = document.getElementById("lexAuditModelSel");
    if (!sel) return;
    const pref = ["Qwen3.6-27B-MTP-GGUF", "Gemma-4-31B-it-MTP-GGUF", "gemma-4-31B-it-qat-q4_0-GGUF"];
    for (const p of pref) {
      if ([...sel.options].some(o => o.value === p)) {
        sel.value = p;
        return;
      }
    }
  }
  _preferDenseAuditModel();

  async function refreshLexAuditSummary() {
    const el = document.getElementById("lexAuditSummary");
    if (!el) return;
    const dom = _resolveAutoDomain("lexAuditDomainSel");
    try {
      const s = await fetchJSON(`/api/lexicon/audit/status?domain=${encodeURIComponent(dom)}`);
      const v = s.verdicts || {};
      el.innerHTML = `
        <span class="chip" style="border-color:#bc8cff">✦ Novel Senses: <b>${v.known_novel_sense || 0}</b></span>
        <span class="chip" style="border-color:#f85149">⚠ Dossier Errors: <b>${v.known_dossier_error || 0}</b></span>
        <span class="chip" style="border-color:#3fb950">✓ Sense-Verified: <b>${v.known_same_meaning || 0}</b></span>
        <span class="chip" style="border-color:#58a6ff">🌐 Found Externally: <b>${s.found_externally || v.found_externally || 0}</b></span>
        <span class="chip" style="border-color:#388bfd88" title="Clusters queried against live online dictionaries (cached)">🌐 Online Checked: <b>${s.online_checked || 0}</b> (${s.online_with_hits || 0} hits)</span>
        <span class="chip" style="border-color:#8b949e">OCR / Proper: <b>${v.ocr_or_proper_name || 0}</b></span>
        <span class="chip" style="border-color:#e3b341">★ Verified Unatt.: <b>${v.genuinely_unattested || 0}</b></span>
        <span class="chip">Pending w/ Dossier: <b>${s.pending_with_dossier || 0}</b> (${s.matched_needs_sense_check || 0} newly matched)</span>
      `;
      const preEl = document.getElementById("onlinePrescreenChips");
      if (preEl) {
        const es = s.external_signals || {};
        const mt = s.model_tiers || {};
        preEl.innerHTML = `
          <span class="chip" style="border-color:#f0b42999;color:#ffcf66">⚠ Verify Online FP: <b>${(es.exact_headword_hit || 0).toLocaleString()}</b></span>
          <span class="chip" style="border-color:#58a6ff66;color:#9ecbff">🔍 Variant / Proper Noun: <b>${(es.fuzzy_or_proper_hit || 0).toLocaleString()}</b></span>
          <span class="chip" style="border-color:#f778ba88;color:#ff9bce">★ 0 Web Hits (Unknowns): <b>${(es.zero_external_hits || 0).toLocaleString()}</b></span>
          <span class="chip" style="border-color:#34d39988;color:#6ee7b7">💎 Dense-31B Verified: <b>${(mt.dense_verified || 0).toLocaleString()}</b></span>
          <span class="chip" style="border-color:#6366f188;color:#a5b4fc">⚡ 26B-MoE Triage: <b>${(mt.lightweight_moe_triage || 0).toLocaleString()}</b></span>
        `;
      }
    } catch {
      el.innerHTML = `<span class="chip">No lexicon audit run yet — click <b>Queue Batched Lexicon Audit</b> to start.</span>`;
    }
  }
  refreshLexAuditSummary();

  document.getElementById("lexAuditDomainSel").addEventListener("change", refreshLexAuditSummary);
  document.getElementById("runLexAuditBtn").addEventListener("click", async () => {
    const dom = _resolveAutoDomain("lexAuditDomainSel");
    const model = _resolveAutoModel("lexAuditModelSel");
    const maxItems = Number(document.getElementById("lexAuditLimitSel").value || 60);
    const batchSize = Number(document.getElementById("lexAuditBatchSel").value || 6);
    await fetchJSON("/api/lexicon/audit/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: dom,
        model,
        max_items_per_domain: maxItems,
        batch_size: batchSize,
        run_tier0: document.getElementById("lexAuditTier0Cb").checked,
        run_tier1_embed: document.getElementById("lexAuditTier1Cb").checked,
        run_tier2_llm: true,
        run_tier3_web: document.getElementById("lexAuditTier3Cb").checked,
      }),
    });
  });
  document.getElementById("runOnlineBatchBtn").addEventListener("click", async () => {
    const dom = _resolveAutoDomain("lexAuditDomainSel");
    const limitPer = Number((document.getElementById("onlineBatchLimitSel") && document.getElementById("onlineBatchLimitSel").value) || 50);
    _flashQueuedBtn("runOnlineBatchBtn", "🌐 Batch Online Dict Check");
    await fetchJSON("/api/lexicon/online/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: dom,
        limit_per_domain: limitPer,
        only_unchecked: true,
      }),
    });
  });
  document.getElementById("filterFoundExtBtn").addEventListener("click", () => {
    document.getElementById("dictFilter").value = "found_externally";
    document.getElementById("docRange").value = "2-999";
    document.getElementById("minVariants").value = "1";
    loadClusters();
  });
  document.getElementById("refreshAuditErrorsBtn").addEventListener("click", async () => {
    const dom = _resolveAutoDomain("lexAuditDomainSel");
    const model = _resolveAutoModel("lexAuditModelSel");
    await fetchJSON("/api/lexicon/audit/refresh-errors", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ domain: dom, model, limit: 100 }),
    });
  });
  document.getElementById("filterNovelSenseBtn").addEventListener("click", () => {
    document.getElementById("dictFilter").value = "audit:known_novel_sense";
    document.getElementById("docRange").value = "2-999";
    loadClusters();
  });
  document.getElementById("filterDossierErrBtn").addEventListener("click", () => {
    document.getElementById("dictFilter").value = "audit:known_dossier_error";
    document.getElementById("docRange").value = "2-999";
    loadClusters();
  });
  const _bindJumpFilter = (btnId, filterVal) => {
    const b = document.getElementById(btnId);
    if (!b) return;
    b.addEventListener("click", () => {
      const df = document.getElementById("dictFilter");
      if (df) df.value = filterVal;
      const dr = document.getElementById("docRange");
      if (dr) dr.value = "2-999";
      const mv = document.getElementById("minVariants");
      if (mv) mv.value = "1";
      loadClusters();
    });
  };
  _bindJumpFilter("filterExtExactBtn", "ext:exact_headword_hit");
  _bindJumpFilter("filterExtFuzzyBtn", "ext:fuzzy_or_proper_hit");
  _bindJumpFilter("filterExtZeroBtn", "ext:zero_external_hits");
  _bindJumpFilter("filterTierDenseBtn", "tier:dense_verified");
  _bindJumpFilter("filterTierMoeBtn", "tier:lightweight_moe_triage");

  if (!Array.isArray(availableLlmModels) || !availableLlmModels.length) {
    loadModels().then(() => {
      _populateAutoModelSelect("autoResearchModelSel", true);
      _populateAutoModelSelect("autoStaleModelSel", true);
      _populateAutoModelSelect("autoCohortModelSel", false);
      _populateAutoModelSelect("lexAuditModelSel", false);
      _preferDenseAuditModel();
      refreshAutoCohortPreview();
    }).catch(() => {});
  }

  async function refreshAutoResearchPreview() {
    const el = document.getElementById("autoResearchPreview");
    if (!el) return;
    const dom = _resolveAutoDomain("autoResearchDomainSel");
    const dstat = document.getElementById("autoResearchStatusSel").value || "unattested";
    el.textContent = "Counting targets...";
    try {
      const p = await fetchJSON(`/api/batch/preview?mode=unanalyzed&domain=${encodeURIComponent(dom)}&dict_status=${encodeURIComponent(dstat)}`);
      const sampleTxt = (p.sample || []).slice(0, 4).map(s => s.romanized).join(", ");
      el.innerHTML = p.count
        ? `<b style="color:#ffd866">${p.count.toLocaleString()}</b> unanalyzed target${p.count === 1 ? "" : "s"}${sampleTxt ? ` <span style="color:var(--muted)">(${escapeHtml(sampleTxt)}…)</span>` : ""}`
        : `<span style="color:var(--green)">✓ All matching clusters are already analyzed!</span>`;
    } catch {
      el.innerHTML = `<span style="color:var(--muted)">Preview available after server reload</span>`;
    }
  }

  async function refreshAutoStalePreview() {
    const el = document.getElementById("autoStalePreview");
    if (!el) return;
    const dom = _resolveAutoDomain("autoStaleDomainSel");
    el.textContent = "Checking stale dossiers...";
    try {
      const p = await fetchJSON(`/api/batch/preview?mode=stale&domain=${encodeURIComponent(dom)}`);
      const sampleTxt = (p.sample || []).slice(0, 3).map(s => s.romanized).join(", ");
      el.innerHTML = p.count
        ? `<b style="color:#ffa657">${p.count.toLocaleString()}</b> of ${(p.total_dossiers || 0).toLocaleString()} dossiers have new evidence${sampleTxt ? ` <span style="color:var(--muted)">(${escapeHtml(sampleTxt)}…)</span>` : ""}`
        : `<span style="color:var(--green)">✓ All analyzed dossiers are up to date!</span>`;
    } catch {
      el.innerHTML = `<span style="color:var(--muted)">Preview available after server reload</span>`;
    }
  }

  async function refreshAutoCohortPreview() {
    const el = document.getElementById("autoCohortPreview");
    if (!el) return;
    const dom = _resolveAutoDomain("autoCohortDomainSel");
    const scope = document.getElementById("autoCohortScopeSel").value || "mysteries";
    const targetModel = _resolveAutoModel("autoCohortModelSel") || "";
    const onlyDiff = Boolean(document.getElementById("autoCohortDiffModelCb").checked);
    const skipVer = Boolean(document.getElementById("autoCohortSkipVerCb").checked);
    el.textContent = "Counting cohort...";
    try {
      const qp = new URLSearchParams({
        mode: "reanalyze_cohort",
        domain: dom,
        scope,
        target_model: targetModel,
        only_different_model: String(onlyDiff),
        skip_human_verified: String(skipVer),
      });
      const p = await fetchJSON(`/api/batch/preview?${qp}`);
      const prevModels = Object.entries(p.models_breakdown || {})
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([m, n]) => `${m}: ${n}`)
        .join(" · ");
      el.innerHTML = p.count
        ? `<b style="color:#e0c8ff">${p.count.toLocaleString()}</b> dossier${p.count === 1 ? "" : "s"} queued${prevModels ? `<div style="font-size:0.68rem;color:var(--muted);margin-top:0.15rem">From: ${escapeHtml(prevModels)}</div>` : ""}`
        : `<span style="color:var(--green)">✓ No matching dossiers need re-research for this model.</span>`;
    } catch {
      el.innerHTML = `<span style="color:var(--muted)">Preview available after server reload</span>`;
    }
  }

  window._refreshMissionAutoPreviews = () => {
    refreshAutoResearchPreview();
    refreshAutoStalePreview();
    refreshAutoCohortPreview();
  };
  window._refreshMissionAutoPreviews();

  ["autoResearchStatusSel", "autoResearchDomainSel"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", refreshAutoResearchPreview);
  });
  const staleDomSel = document.getElementById("autoStaleDomainSel");
  if (staleDomSel) staleDomSel.addEventListener("change", refreshAutoStalePreview);
  ["autoCohortScopeSel", "autoCohortDomainSel", "autoCohortModelSel", "autoCohortDiffModelCb", "autoCohortSkipVerCb"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", refreshAutoCohortPreview);
  });

  function _flashQueuedBtn(btnId, restoreText) {
    const b = document.getElementById(btnId);
    if (!b) return;
    b.disabled = true;
    b.textContent = "Queued ✓";
    setTimeout(() => {
      b.disabled = false;
      b.textContent = restoreText;
    }, 1200);
  }

  async function queueAutoUnanalyzed(limitVal, btnId, restoreText) {
    const dom = _resolveAutoDomain("autoResearchDomainSel");
    const dstat = document.getElementById("autoResearchStatusSel").value || "unattested";
    const model = _resolveAutoModel("autoResearchModelSel");
    const lbl = limitVal === 0 ? "ALL" : `Next ${limitVal}`;
    _flashQueuedBtn(btnId, restoreText);
    await fetchJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: dom,
        job_type: "analyze_batch",
        title: `Full Auto Research: ${lbl} ${dstat} (${dom}${model ? " · " + model : ""})`,
        payload: { domain: dom, limit: limitVal, dict_status: dstat, model },
      }),
    });
  }
  document.getElementById("queueAllUnattBtn").addEventListener("click", () => queueAutoUnanalyzed(0, "queueAllUnattBtn", "🚀 Queue ALL"));
  document.getElementById("queue25UnattBtn").addEventListener("click", () => queueAutoUnanalyzed(25, "queue25UnattBtn", "+ Next 25"));

  document.getElementById("queueAllStaleBtn").addEventListener("click", async () => {
    const dom = _resolveAutoDomain("autoStaleDomainSel");
    const model = _resolveAutoModel("autoStaleModelSel");
    _flashQueuedBtn("queueAllStaleBtn", "↻ Queue ALL New Evidence");
    await fetchJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: dom,
        job_type: "reanalyze_stale",
        title: `Full Auto Re-Research: ALL New Evidence (${dom}${model ? " · " + model : ""})`,
        payload: { domain: dom, limit: 0, model },
      }),
    });
  });

  document.getElementById("queueCohortBtn").addEventListener("click", async () => {
    const dom = _resolveAutoDomain("autoCohortDomainSel");
    const scope = document.getElementById("autoCohortScopeSel").value || "mysteries";
    const model = _resolveAutoModel("autoCohortModelSel");
    const onlyDiff = Boolean(document.getElementById("autoCohortDiffModelCb").checked);
    const skipVer = Boolean(document.getElementById("autoCohortSkipVerCb").checked);
    _flashQueuedBtn("queueCohortBtn", "🧬 Queue Cohort Re-Research");
    await fetchJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: dom,
        job_type: "reanalyze_cohort",
        title: `Full Auto Re-Research: ${scope} (${dom} · ${model || "default"})`,
        payload: {
          domain: dom,
          scope,
          model,
          only_different_model: onlyDiff,
          skip_human_verified: skipVer,
          limit: 0,
        },
      }),
    });
  });

  document.getElementById("planStrategySel").addEventListener("change", (e) => {
    missionPlanStrategy = e.target.value;
    const di = document.getElementById("planDocIdIn");
    if (di) di.style.display = missionPlanStrategy === "manuscript" ? "inline-block" : "none";
  });

  document.getElementById("proposePlanBtn").addEventListener("click", async () => {
    const slot = document.getElementById("proposedPlanSlot");
    const strat = document.getElementById("planStrategySel").value || "balanced";
    const did = (document.getElementById("planDocIdIn") && document.getElementById("planDocIdIn").value.trim()) || "";
    missionPlanStrategy = strat;
    missionPlanDocId = did;
    slot.innerHTML = "Scanning corpus graph for research targets...";
    const qp = new URLSearchParams({ domain: activeDomain, max_targets: "6", strategy: strat });
    if (strat === "manuscript" && did) qp.set("doc_id", did);
    lastProposedPlan = await fetchJSON(`/api/research/plan?${qp}`);
    const hsHtml = (lastProposedPlan.hotspot_passages || []).length
      ? `<div style="margin-top:0.45rem;padding:0.4rem 0.5rem;background:#261a0e;border:1px solid #f0883e55;border-radius:6px;font-size:0.73rem">
           <b style="color:#ffa657">🔥 Shared Hotspot Passage (${escapeHtml(lastProposedPlan.hotspot_passages[0].doc_id)}):</b>
           <div class="${activeDomain === "arabic_premodern" ? "ar" : ""}" style="color:#d0dcef;margin-top:0.2rem">${escapeHtml((lastProposedPlan.hotspot_passages[0].raw_text || "").slice(0, 220))}…</div>
         </div>`
      : "";
    slot.innerHTML = `
      <div style="color:var(--green);margin-bottom:0.2rem"><b>Plan ${escapeHtml(lastProposedPlan.plan_id)}</b> (${lastProposedPlan.target_count} targets · ${escapeHtml(strat)}):</div>
      <div style="font-size:0.73rem;color:#c9d6e8;margin-bottom:0.35rem">${escapeHtml(lastProposedPlan.goal || "")}</div>
      ${(lastProposedPlan.targets || []).map(t => `
        <div class="clickable" data-plan-cid="${t.cluster_id}" style="margin:0.2rem 0;padding:0.25rem 0.4rem;background:var(--panel);border-radius:5px">
          <b>${escapeHtml(t.romanized)}</b> (<span class="ar">${escapeHtml(t.canonical_form)}</span>) · <span class="badge mystery">${escapeHtml(t.stream)}</span>
          <div style="font-size:0.72rem;color:var(--muted)">${escapeHtml(t.rationale)}</div>
        </div>
      `).join("")}
      ${hsHtml}
    `;
    slot.querySelectorAll("[data-plan-cid]").forEach(el => {
      el.addEventListener("click", () => selectCluster(Number(el.dataset.planCid)));
    });
  });

  async function launchResearch(runLlm) {
    const model = document.getElementById("modelSelect").value || null;
    const strat = document.getElementById("planStrategySel").value || "balanced";
    const did = (document.getElementById("planDocIdIn") && document.getElementById("planDocIdIn").value.trim()) || null;
    await fetchJSON("/api/research/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: activeDomain,
        plan: lastProposedPlan,
        strategy: strat,
        doc_id: strat === "manuscript" ? did : null,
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
        payload: { manifest_url: url, name, start_page: sp, max_pages: mp, width: 2600 },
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
      body: JSON.stringify({ domain: activeDomain, version: "0.2.0", max_tei_entries: 500 }),
    });
  });
  document.getElementById("publishSiteBtn").addEventListener("click", async () => {
    await fetchJSON(`/api/site/publish?domain=${encodeURIComponent(activeDomain)}`, { method: "POST" });
  });

  pane.querySelectorAll("[data-starter-pack]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const pid = btn.dataset.starterPack;
      const statusEl = document.getElementById("byosStatusSlot");
      btn.disabled = true;
      if (statusEl) statusEl.innerHTML = `<span style="color:#ffd866">Importing starter pack <b>${escapeHtml(pid)}</b>...</span>`;
      try {
        const res = await fetchJSON(`/api/collections/starter-packs/import?pack_id=${encodeURIComponent(pid)}`, { method: "POST" });
        const item = (res.imported || [])[0] || {};
        const pipe = item.pipeline || {};
        const nCl = pipe.clusters_clean ?? pipe.clusters_total ?? 0;
        if (statusEl) {
          statusEl.innerHTML = `<span style="color:#7ee787">✓ Loaded <b>${escapeHtml(pid)}</b> (${pipe.documents || 0} docs, ${nCl} clusters). Switching domain...</span>`;
        }
        if (typeof loadDomains === "function") await loadDomains();
        if (typeof jumpToDomainCluster === "function") {
          activeDomain = pid;
          const sel = document.getElementById("domainSelect");
          if (sel) sel.value = pid;
          await loadStats();
          await loadClusters();
        }
      } catch (err) {
        if (statusEl) statusEl.innerHTML = `<span style="color:var(--red)">Starter pack import failed: ${escapeHtml(err.message)}</span>`;
      } finally {
        btn.disabled = false;
      }
    });
  });
}
