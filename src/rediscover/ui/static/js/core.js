const PALETTE = [
  "#58a6ff", "#f0883e", "#3fb950", "#bc8cff", "#ff7b72",
  "#39c5cf", "#e3b341", "#f778ba", "#79c0ff", "#a5d6ff"
];
const commColor = (c) => PALETTE[(c ?? 0) % PALETTE.length];

let currentView = "texts";
let activeDomain = "arabic_premodern";
let activeLens = "general_research";
let explorerSchema = null;
let cy = null;
let selectedClusterId = null;
let termTooltipRegistry = {};
let navTrail = []; // [{cluster_id, label}]

function registerTooltipTerms(termsMap) {
  if (!termsMap) return;
  for (const [k, v] of Object.entries(termsMap)) {
    termTooltipRegistry[String(k)] = v;
  }
}

function renderLinkedEnglish(text, links) {
  if (!text) return "";
  if (!links || !links.length) return formatBold(text);
  // Sort non-overlapping spans and render clickable tooltipped spans
  const sorted = [...links].sort((a, b) => a.start - b.start);
  let out = "";
  let pos = 0;
  for (const lk of sorted) {
    if (lk.start < pos || lk.end > text.length) continue;
    out += formatBold(text.slice(pos, lk.start));
    const t = termTooltipRegistry[String(lk.cluster_id)];
    const cls = t && t.english_gloss ? "xlink analyzed" : "xlink";
    out += `<span class="${cls}" data-xlink="${lk.cluster_id}">${escapeHtml(text.slice(lk.start, lk.end))}</span>`;
    pos = lk.end;
  }
  out += formatBold(text.slice(pos));
  return out;
}

function renderLinkedArabic(text, arLinks) {
  if (!text) return "";
  if (!arLinks || !arLinks.length) return escapeHtml(text);
  // Replace distinct surface forms longest-first without corrupting HTML tags
  const unique = [...arLinks].sort((a, b) => b.surface_form.length - a.surface_form.length);
  const tokens = [];
  let work = text;
  unique.forEach((lk, i) => {
    if (!lk.surface_form || lk.surface_form.length < 3) return;
    const marker = `\uE000${i}\uE001`;
    if (work.includes(lk.surface_form)) {
      work = work.split(lk.surface_form).join(marker);
      tokens.push({ marker, lk });
    }
  });
  let escaped = escapeHtml(work);
  for (const { marker, lk } of tokens) {
    const t = termTooltipRegistry[String(lk.cluster_id)];
    const cls = t && t.english_gloss ? "xlink analyzed" : "xlink";
    const span = `<span class="${cls}" data-xlink="${lk.cluster_id}">${escapeHtml(lk.surface_form)}</span>`;
    escaped = escaped.split(marker).join(span);
  }
  return escaped;
}

const tooltipEl = document.getElementById("termTooltip");

function showTooltipFor(cid, evt) {
  const t = termTooltipRegistry[String(cid)];
  if (!t) return;
  const sum = t.summary ? (t.summary.length > 190 ? t.summary.slice(0, 187) + "…" : t.summary) : "";
  tooltipEl.innerHTML = `
    <div class="tt-head">
      <b style="color:#fff;font-size:0.95rem">${escapeHtml(t.romanized || t.canonical_form)}</b>
      <span class="ar" style="font-size:1.05rem;color:#c9d6e8">${escapeHtml(t.canonical_form)}</span>
      <span class="ar rasm-pill" style="font-size:0.8rem">${escapeHtml(t.variant_key)}</span>
    </div>
    ${t.english_gloss
      ? `<div class="tt-gloss">${escapeHtml(t.english_gloss)}</div>`
      : `<div style="color:var(--accent);font-size:0.78rem;margin-bottom:0.25rem">Not yet analyzed — click to drill in &amp; translate</div>`}
    ${sum ? `<div class="tt-sum">${escapeHtml(sum)}</div>` : ""}
    <div class="tt-foot">
      <span><b>${t.doc_count}</b> manuscripts</span>
      ${t.category ? `<span class="badge category">${escapeHtml(t.category)}</span>` : ""}
      ${t.is_mystery ? `<span class="badge mystery">mystery</span>` : ""}
      <span style="margin-left:auto;color:var(--accent)">Click to open →</span>
    </div>
  `;
  tooltipEl.style.display = "block";
  positionTooltip(evt);
}

function positionTooltip(evt) {
  const pad = 14;
  const rect = tooltipEl.getBoundingClientRect();
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
  if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
  tooltipEl.style.left = Math.max(8, x) + "px";
  tooltipEl.style.top = Math.max(8, y) + "px";
}

function hideTooltip() {
  tooltipEl.style.display = "none";
}

function bindCrosslinks(rootEl) {
  rootEl.querySelectorAll("[data-xlink]").forEach(el => {
    const cid = Number(el.dataset.xlink);
    el.addEventListener("mouseenter", (e) => showTooltipFor(cid, e));
    el.addEventListener("mousemove", positionTooltip);
    el.addEventListener("mouseleave", hideTooltip);
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      hideTooltip();
      selectCluster(cid, true);
    });
  });
}

async function loadDomains() {
  const sel = document.getElementById("domainSelect");
  try {
    const res = await fetchJSON("/api/domains");
    activeDomain = res.default_domain || "arabic_premodern";
    if (res.domains && res.domains.length) {
      sel.innerHTML = res.domains
        .map(d => `<option value="${escapeHtml(d.domain)}" ${d.domain === activeDomain ? "selected" : ""}>${escapeHtml(d.domain)} (${d.documents})</option>`)
        .join("");
    }
  } catch {}
}

async function loadExplorerSchema() {
  try {
    const qs = new URLSearchParams({ domain: activeDomain, lens: activeLens });
    const schema = await fetchJSON(`/api/explorer/schema?${qs}`);
    explorerSchema = schema;
    if (schema.active_lens && schema.active_lens.id) {
      activeLens = schema.active_lens.id;
    }

    // 1. Lens selector
    const lensSel = document.getElementById("lensSelect");
    if (lensSel && Array.isArray(schema.lenses) && schema.lenses.length) {
      lensSel.innerHTML = schema.lenses
        .map(l => `<option value="${escapeHtml(l.id)}" ${l.id === activeLens ? "selected" : ""}>${l.icon || "🔎"} ${escapeHtml(l.short || l.label)}</option>`)
        .join("");
      lensSel.title = (schema.active_lens && schema.active_lens.description) || lensSel.title;
    }

    // 2. Term category filter
    const catSel = document.getElementById("categoryFilter");
    if (catSel && Array.isArray(schema.term_categories) && schema.term_categories.length) {
      const prevCat = catSel.value;
      catSel.innerHTML = `<option value="">All term types</option>`
        + schema.term_categories
          .map(c => `<option value="${escapeHtml(c.id)}">${c.icon ? c.icon + " " : ""}${escapeHtml(c.label)}</option>`)
          .join("");
      if (prevCat && Array.from(catSel.options).some(o => o.value === prevCat)) catSel.value = prevCat;
    }

    // 3. Discipline filters (sidebar + graph toolbar)
    const discList = Array.isArray(schema.discipline_taxonomy) ? schema.discipline_taxonomy : [];
    const discCounts = {};
    for (const d of (schema.disciplines || [])) discCounts[d.id] = d.documents || 0;
    const discSel = document.getElementById("disciplineFilter");
    if (discSel && discList.length) {
      const prevD = discSel.value;
      discSel.innerHTML = `<option value="">All Sub-Categories (All Disciplines)</option>`
        + `<option value="cross_discipline">✦ Cross-Category Bridges (2+ Sub-Categories)</option>`
        + discList.map(d => {
            const cnt = discCounts[d.id] || 0;
            return `<option value="${escapeHtml(d.id)}">${d.icon || "📚"} ${escapeHtml(d.label)}${cnt ? ` (${cnt})` : ""}</option>`;
          }).join("");
      if (prevD && Array.from(discSel.options).some(o => o.value === prevD)) discSel.value = prevD;
    }
    const gDiscSel = document.getElementById("graphDisciplineSel");
    if (gDiscSel && discList.length) {
      const prevGD = gDiscSel.value;
      gDiscSel.innerHTML = `<option value="">All Sub-Categories</option>`
        + discList.map(d => `<option value="${escapeHtml(d.id)}">${d.icon || "📚"} ${escapeHtml(d.short || d.label)}</option>`).join("");
      if (prevGD && Array.from(gDiscSel.options).some(o => o.value === prevGD)) gDiscSel.value = prevGD;
    }

    // 4. Datasets present in the active domain
    const dsSel = document.getElementById("datasetFilter");
    if (dsSel && Array.isArray(schema.datasets) && schema.datasets.length) {
      const prevDs = dsSel.value;
      dsSel.innerHTML = `<option value="">All datasets in active domain</option>`
        + schema.datasets
          .map(ds => `<option value="${escapeHtml(ds.id)}">${escapeHtml(ds.label)} (${ds.documents})</option>`)
          .join("");
      if (prevDs && Array.from(dsSel.options).some(o => o.value === prevDs)) dsSel.value = prevDs;
    }

    // 5. Dynamic discovery preset pills
    const presetBar = document.getElementById("discoveryPresets");
    if (presetBar && Array.isArray(schema.presets) && schema.presets.length) {
      presetBar.innerHTML = schema.presets
        .map(p => `<button class="preset-pill" data-preset="${escapeHtml(p.id)}" title="${escapeHtml(p.title || "")}">${escapeHtml(p.label)}</button>`)
        .join("");
    }

    // 6. Sync protocol category metadata dynamically if loaded
    if (typeof PROC_CAT_META !== "undefined" && Array.isArray(schema.protocol_categories)) {
      for (const pc of schema.protocol_categories) {
        PROC_CAT_META[pc.id] = { icon: pc.icon || "📋", short: pc.short || pc.label || pc.id, color: pc.color || "#8b949e" };
      }
    }
  } catch {}
}

async function fetchJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatBold(s) {
  return escapeHtml(s).replace(/\*\*(.+?)\*\*/g, "<mark>$1</mark>");
}

function renderTranslationDisagreements(disagreements, hintsUsed) {
  const dis = Array.isArray(disagreements) ? disagreements : [];
  const hints = Array.isArray(hintsUsed) ? hintsUsed : [];
  const hintPill = hints.length
    ? `<div style="font-size:0.69rem;color:var(--muted);margin-top:0.35rem" title="${escapeHtml(hints.map(h => h.romanized + ': ' + h.gloss).join(' · '))}">📚 Grounded with <b>${hints.length}</b> corpus glossary hint${hints.length > 1 ? "s" : ""}${dis.length ? ` · <span style="color:#ffa657;font-weight:700">⚡ ${dis.length} disagreement${dis.length > 1 ? "s" : ""}</span>` : " · ✓ all aligned"}</div>`
    : "";
  if (!dis.length) return hintPill;
  const rows = dis.map(d => `
    <div style="margin-top:0.3rem;padding:0.35rem 0.5rem;background:#26180a;border:1px solid #f0883e66;border-radius:6px;font-size:0.74rem">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap">
        <b style="color:#ffd866">⚡ ${escapeHtml(d.term || "Term")}</b>
        ${d.cluster_id ? `<button class="btn" data-dis-cid="${d.cluster_id}" style="padding:0.08rem 0.4rem;font-size:0.68rem">Inspect Term →</button>` : ""}
      </div>
      <div style="margin-top:0.15rem">
        <span style="color:#ffb4a2">Glossary:</span> ${escapeHtml(d.existing_gloss || "—")}
        <span style="color:var(--muted);margin:0 0.25rem">→</span>
        <span style="color:#7ee787">Context:</span> <b>${escapeHtml(d.suggested_reading || "—")}</b>
      </div>
      ${d.reason ? `<div style="color:#d0dcef;margin-top:0.15rem;font-style:italic">${escapeHtml(d.reason)}</div>` : ""}
    </div>
  `).join("");
  return `${hintPill}<div style="margin-top:0.25rem">${rows}</div>`;
}

function renderMarkdown(md) {
  if (!md) return "";
  const fmtInline = (txt) => {
    let s = escapeHtml(txt);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    return s;
  };

  const lines = String(md).replace(/\r\n/g, "\n").split("\n");
  let out = [];
  let inCode = false;
  let codeBuf = [];
  let inUl = false;
  let inOl = false;
  let tableBuf = [];

  const closeLists = () => {
    if (inUl) { out.push("</ul>"); inUl = false; }
    if (inOl) { out.push("</ol>"); inOl = false; }
  };
  const flushTable = () => {
    if (!tableBuf.length) return;
    const parseRow = (l) => l.replace(/^\||\|$/g, "").split("|").map(c => c.trim());
    const header = parseRow(tableBuf[0]);
    const bodyRows = tableBuf.slice(2).map(parseRow);
    out.push(
      `<table><thead><tr>${header.map(c => `<th>${fmtInline(c)}</th>`).join("")}</tr></thead>` +
      `<tbody>${bodyRows.map(r => `<tr>${r.map(c => `<td>${fmtInline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`
    );
    tableBuf = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.trim().startsWith("```")) {
      flushTable();
      closeLists();
      if (!inCode) {
        inCode = true;
        codeBuf = [];
      } else {
        out.push(`<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`);
        inCode = false;
      }
      continue;
    }
    if (inCode) { codeBuf.push(line); continue; }

    // Markdown table detection
    if (line.trim().startsWith("|") && line.trim().endsWith("|")) {
      closeLists();
      tableBuf.push(line.trim());
      continue;
    } else if (tableBuf.length) {
      flushTable();
    }

    const t = line.trim();
    if (!t) { closeLists(); continue; }
    if (/^---+$/.test(t) || /^\*\*\*+$/.test(t)) { closeLists(); out.push("<hr />"); continue; }

    const hm = t.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      closeLists();
      const lvl = hm[1].length;
      out.push(`<h${lvl}>${fmtInline(hm[2])}</h${lvl}>`);
      continue;
    }
    if (t.startsWith("> ")) {
      closeLists();
      out.push(`<blockquote>${fmtInline(t.slice(2))}</blockquote>`);
      continue;
    }
    const ulm = t.match(/^[-*]\s+(.+)$/);
    if (ulm) {
      if (inOl) { out.push("</ol>"); inOl = false; }
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push(`<li>${fmtInline(ulm[1])}</li>`);
      continue;
    }
    const olm = t.match(/^\d+\.\s+(.+)$/);
    if (olm) {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (!inOl) { out.push("<ol>"); inOl = true; }
      out.push(`<li>${fmtInline(olm[1])}</li>`);
      continue;
    }
    closeLists();
    out.push(`<p>${fmtInline(t)}</p>`);
  }
  flushTable();
  closeLists();
  if (inCode) out.push(`<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`);
  return `<div class="md-body">${out.join("\n")}</div>`;
}

let availableLlmModels = [];
let defaultLlmModel = "";
let visionModelsList = [];
let visionModelsSet = new Set();
let defaultVisionModel = "";

function selectedModelSupportsVision() {
  const sel = document.getElementById("modelSelect");
  const val = sel ? sel.value : "";
  return Boolean(val && visionModelsSet.has(val));
}

async function loadModels() {
  const sel = document.getElementById("modelSelect");
  try {
    const m = await fetchJSON("/api/llm/models");
    if (!m.online || !m.models.length) {
      availableLlmModels = [];
      defaultLlmModel = "";
      sel.innerHTML = `<option value="">Lemonade offline</option>`;
      return;
    }
    availableLlmModels = m.models.slice();
    defaultLlmModel = m.default_model || m.models[0] || "";
    visionModelsList = m.vision_models || [];
    visionModelsSet = new Set(visionModelsList);
    defaultVisionModel = m.default_vision_model || visionModelsList[0] || "";
    sel.innerHTML = m.models
      .map(id => {
        const isVis = visionModelsSet.has(id);
        return `<option value="${escapeHtml(id)}" ${id === m.default_model ? "selected" : ""}>${isVis ? "👁 " : ""}${escapeHtml(id)}</option>`;
      })
      .join("");
  } catch {
    availableLlmModels = [];
    defaultLlmModel = "";
    sel.innerHTML = `<option value="">Lemonade unreachable</option>`;
  }
}

async function loadStats() {
  const s = await fetchJSON(`/api/stats?domain=${encodeURIComponent(activeDomain)}`);
  document.getElementById("statsStrip").innerHTML = `
    <span>Docs: <b>${s.documents}</b></span>
    <span>Clean Clusters: <b>${s.clusters_clean.toLocaleString()}</b></span>
    <span>Dossiers: <b style="color:var(--green)">${s.dossiers || 0}</b></span>
    <span>Communities: <b>${s.doc_communities}</b> / <b>${s.guild_communities}</b></span>
  `;
}

const PROVENANCE = {
  witness: ["Witness", "Primary-source evidence: text actually attested in the manuscripts"],
  dictionary: ["Dictionary", "Official reference lexicon lookup (al-ʿAyn, Dozy, LSJ, Lewis & Short, Wiktionary)"],
  lexicon: ["Reference", "Curated scholarly etymon lexicon (not computed from our corpus)"],
  algorithm: ["Algorithm", "Computed by Rediscover (phonetic keys, co-occurrence, alignment) — a lead, not proof"],
  ai: ["AI hypothesis", "Generated by a local LLM — unverified until a human checks it"],
  human: ["Human verified", "Checked and confirmed by a human curator"],
  estimate: ["Estimate", "Approximate date, not from a dated witness"],
};
function prov(kind) {
  const p = PROVENANCE[kind] || [kind, ""];
  return `<span class="prov prov-${kind}" title="${escapeHtml(p[1])}">${escapeHtml(p[0])}</span>`;
}

function formatDomainYear(y, dom = activeDomain) {
  if (y == null || y === "") return "undated";
  const n = Number(y);
  if (Number.isNaN(n)) return String(y);
  if (dom === "arabic_premodern") return `${n} AH`;
  if (n < 0) return `${Math.abs(n)} BCE`;
  return `${n} CE`;
}

const DISCIPLINE_META = {
  medicine: { label: "Medicine & Pharmacology", short: "Medicine", icon: "🧪", color: "#58a6ff" },
  cooking: { label: "Cooking & Dietetics", short: "Cooking", icon: "🍲", color: "#f0883e" },
  alchemy_chemistry: { label: "Alchemy & Chemistry", short: "Alchemy/Chem", icon: "⚗️", color: "#bc8cff" },
  crafts_manufacturing: { label: "Crafts, Metals, Pigments & Textiles", short: "Crafts/Metals", icon: "🎨", color: "#39c5cf" },
  agronomy_botany: { label: "Agronomy, Botany & Perfumery", short: "Agronomy", icon: "🌾", color: "#3fb950" },
  engineering: { label: "Engineering & Architecture", short: "Engineering", icon: "⚙️", color: "#ff7b72" },
  trade_guilds: { label: "Trade, Guilds & Hisba", short: "Trade/Guilds", icon: "⚖️", color: "#e3b341" },
};

function renderDisciplineBadge(discId, compact = false) {
  const m = DISCIPLINE_META[discId] || { short: discId || "General", label: discId || "General", icon: "•", color: "#8b949e" };
  return `<span class="badge independent" style="background:${m.color}22;color:${m.color};border:1px solid ${m.color}55" title="${escapeHtml(m.label)}">${m.icon} ${escapeHtml(compact ? m.short : m.label)}</span>`;
}

const DOMAIN_UI_CONFIG = {
  arabic_premodern: {
    datasets: [
      ["", "All datasets (OpenITI + Genizah + Cookbooks + OCR)"],
      ["openiti", "OpenITI Technical, Medical & Craft Corpus"],
      ["cookbook_dietetics", "Cookbooks & Dietetics"],
      ["genizah_pgp", "Cairo Genizah (PGP)"],
      ["ocr", "OCR Manuscript Scans"],
    ],
    presets: [
      ["unattested", "★ Not in Dicts", "Absent from al-ʿAyn, Dozy & Arabic Wiktionary"],
      ["cross_disc", "✦ Cross-Category", "Terms bridging 2+ sub-categories (e.g. Alchemy ↔ Medicine ↔ Crafts)"],
      ["mysteries", "🔍 Mysteries", "Unidentified mysteries flagged by Lemonade"],
      ["cookbooks", "🍲 Cooking", "Cookbooks & Dietetics terms"],
      ["crafts", "🎨 Crafts/Chem", "Alchemy, metallurgy, inks, pigments & gems"],
      ["genizah", "📜 Genizah", "Cairo Genizah fragments & trade letters"],
      ["collections", "⭐ Collections", "Open your saved Research Collections & Bookmarks"],
    ],
  },
  greek_ancient: {
    datasets: [
      ["", "All Greek datasets (First1KGreek + Dietetics + Papyrus)"],
      ["first1kgreek", "First1KGreek Science, Medicine & Crafts"],
      ["cookbook_dietetics", "Greek Dietetics & Gastronomy"],
      ["greek_papyrus", "Greco-Egyptian Medical Papyrus"],
    ],
    presets: [
      ["unattested", "★ Not in LSJ/Wikt", "Absent from Perseus LSJ & Ancient Greek Wiktionary"],
      ["cross_disc", "✦ Cross-Category", "Terms bridging 2+ sub-categories"],
      ["mysteries", "🔍 Mysteries", "Unidentified mysteries flagged by Lemonade"],
      ["cookbooks", "🍲 Dietetics", "Greek food & regimen treatises"],
      ["papyrus", "📜 Papyrus", "Greco-Egyptian medical papyrus witnesses"],
      ["collections", "⭐ Collections", "Open your saved Research Collections & Bookmarks"],
    ],
  },
  latin_medieval: {
    datasets: [
      ["", "All Latin datasets (Roman + Medieval Crafts/Herbals + Cookery)"],
      ["latin_classical", "Classical Roman Science, Crafts & Medicine"],
      ["medieval_herbal", "Medieval Monastic Herbals (Strabo / Macer Floridus)"],
      ["medieval_latin", "Early Medieval Latin (Isidore of Seville)"],
      ["cookbook_dietetics", "Roman & Frankish Cookery (Apicius / Anthimus)"],
    ],
    presets: [
      ["unattested", "★ Not in L&S/Wikt", "Absent from Lewis & Short & Latin Wiktionary"],
      ["cross_disc", "✦ Cross-Category", "Terms bridging 2+ sub-categories (e.g. Engineering ↔ Crafts ↔ Medicine)"],
      ["herbal", "🌿 Agronomy/Herbals", "Agronomy & monastic herbals"],
      ["cookbooks", "🍲 Cooking", "Apicius & Anthimus culinary/dietetic recipes"],
      ["mysteries", "🔍 Mysteries", "Unidentified mysteries flagged by Lemonade"],
      ["collections", "⭐ Collections", "Open your saved Research Collections & Bookmarks"],
    ],
  },
  sanskrit_ayurveda: {
    datasets: [
      ["", "All Sanskrit datasets (Ayurveda + Nighaṇṭus + Rasaśāstra + Agronomy)"],
      ["dcs_ayurveda", "Ayurveda Medical Canons (Caraka, Suśruta, Vāgbhaṭa, Bhāvaprakāśa)"],
      ["dcs_nighantu", "Nighaṇṭu Botanical Synonym Lexicons (Dhanvantari, Rāja, Kaiyadeva)"],
      ["dcs_rasasastra", "Rasaśāstra Alchemy & Metallurgy (Rasārṇava, Rasaratnasamuccaya)"],
      ["dcs_technical", "Gemology, Agronomy & Trade (Arthaśāstra, Kṛṣiparāśara, Ratnaparīkṣā)"],
    ],
    presets: [
      ["unattested", "★ Not in MW/Apte/PW", "Absent from Monier-Williams, Apte & St. Petersburg Sanskrit lexicons"],
      ["unrecorded_variant", "★ Orth. Variants", "Sanskrit/Prakrit spelling variants (v↔b, ś↔ṣ↔s)"],
      ["nighantu", "🌿 Nighaṇṭus", "Botanical & drug synonym lexicons"],
      ["rasasastra", "⚗️ Rasaśāstra", "Alchemy, mercury, minerals & distillation"],
      ["mysteries", "🔍 Mysteries", "Unidentified mysteries flagged by Lemonade"],
      ["collections", "⭐ Collections", "Open your saved Research Collections & Bookmarks"],
    ],
  },
  historical_technical: {
    datasets: [["", "All historical technical texts"]],
    presets: [
      ["mysteries", "🔍 Mysteries", "Unidentified mysteries"],
      ["collections", "⭐ Collections", "Saved collections"],
    ],
  },
};

function syncDomainChrome() {
  const cfg = DOMAIN_UI_CONFIG[activeDomain] || DOMAIN_UI_CONFIG.arabic_premodern;
  const dsSel = document.getElementById("datasetFilter");
  if (dsSel) {
    dsSel.innerHTML = cfg.datasets.map(([v, l]) => `<option value="${escapeHtml(v)}">${escapeHtml(l)}</option>`).join("");
  }
  const presetBar = document.getElementById("discoveryPresets");
  if (presetBar) {
    presetBar.innerHTML = cfg.presets
      .map(([p, lbl, tip]) => `<button class="preset-pill" data-preset="${escapeHtml(p)}" title="${escapeHtml(tip)}">${escapeHtml(lbl)}</button>`)
      .join("");
    presetBar.querySelectorAll("[data-preset]").forEach(btn => {
      btn.addEventListener("click", () => applyDiscoveryPreset(btn.dataset.preset));
    });
  }
}

function applyDiscoveryPreset(p) {
  if (p === "collections") { openCollectionsDrawer(); return; }
  document.getElementById("clusterSearch").value = "";
  document.getElementById("docRange").value = "2-999";
  document.getElementById("minVariants").value = "1";
  document.getElementById("kindFilter").value = "";
  document.getElementById("categoryFilter").value = "";
  if (document.getElementById("disciplineFilter")) document.getElementById("disciplineFilter").value = "";
  document.getElementById("datasetFilter").value = "";
  document.getElementById("dictFilter").value = "";
  document.getElementById("mysteriesOnly").checked = false;
  document.getElementById("homographsOnly").checked = false;
  document.getElementById("analyzedOnly").checked = false;
  if (p === "unattested") {
    document.getElementById("dictFilter").value = "unattested";
    if (activeDomain === "arabic_premodern") {
      document.getElementById("datasetFilter").value = "openiti";
      document.getElementById("minVariants").value = "2";
    }
  } else if (p === "cross_disc") {
    if (document.getElementById("disciplineFilter")) document.getElementById("disciplineFilter").value = "cross_discipline";
  } else if (p === "crafts") {
    if (document.getElementById("disciplineFilter")) document.getElementById("disciplineFilter").value = "crafts_manufacturing";
  } else if (p === "unrecorded_variant") {
    document.getElementById("dictFilter").value = "unrecorded_variant";
  } else if (p === "mysteries") {
    document.getElementById("mysteriesOnly").checked = true;
  } else if (p === "cookbooks") {
    if (document.getElementById("disciplineFilter")) document.getElementById("disciplineFilter").value = "cooking";
  } else if (p === "genizah") {
    document.getElementById("datasetFilter").value = "genizah_pgp";
  } else if (p === "ocr") {
    document.getElementById("datasetFilter").value = "ocr";
  } else if (p === "papyrus") {
    document.getElementById("datasetFilter").value = "greek_papyrus";
  } else if (p === "nighantu") {
    document.getElementById("datasetFilter").value = "dcs_nighantu";
  } else if (p === "rasasastra") {
    document.getElementById("datasetFilter").value = "dcs_rasasastra";
  } else if (p === "herbal") {
    if (document.getElementById("disciplineFilter")) document.getElementById("disciplineFilter").value = "agronomy_botany";
  }
  updateFilterBadge();
  loadClusters();
}

function syncUrlHash() {
  const parts = [`domain=${encodeURIComponent(activeDomain)}`, `view=${encodeURIComponent(currentView)}`];
  if (selectedClusterId) parts.push(`cluster=${selectedClusterId}`);
  const h = "#" + parts.join("&");
  if (window.location.hash !== h) history.replaceState(null, "", h);
  try {
    localStorage.setItem("rediscover_state", JSON.stringify({ domain: activeDomain, view: currentView, cluster: selectedClusterId }));
  } catch {}
}

function readSavedState() {
  const out = {};
  if (window.location.hash && window.location.hash.length > 1) {
    for (const kv of window.location.hash.slice(1).split("&")) {
      const [k, v] = kv.split("=");
      if (k && v) out[k] = decodeURIComponent(v);
    }
    if (out.domain || out.view || out.cluster) return out;
  }
  try {
    const raw = localStorage.getItem("rediscover_state");
    if (raw) return JSON.parse(raw) || {};
  } catch {}
  return out;
}

// ------------------------------------------------------------------ Multi-Page Fragment & Folio Lightbox
let folioViewerState = { folios: [], idx: 0, title: "", manifestUrl: "", docId: "", metadataHint: null, lastRotationDeg: 0 };

function _syncFolioModalView() {
  const st = folioViewerState;
  const img = document.getElementById("folioModalImg");
  const prev = document.getElementById("folioPrevBtn");
  const next = document.getElementById("folioNextBtn");
  const lbl = document.getElementById("folioPageLabel");
  const link = document.getElementById("folioManifestLink");
  const reocr = document.getElementById("folioReocrBtn");
  const visBtn = document.getElementById("folioVisionBtn");
  const ocrRes = document.getElementById("folioOcrResult");
  const stat = document.getElementById("folioModalStatus");

  if (ocrRes) { ocrRes.style.display = "none"; ocrRes.innerHTML = ""; }

  if (!st.folios.length) {
    img.style.display = "none";
    prev.style.display = next.style.display = lbl.style.display = "none";
    if (visBtn) visBtn.style.display = "none";
    return;
  }
  const cur = st.folios[st.idx] || st.folios[0];
  img.style.display = "block";
  img.src = cur.image_url;
  stat.style.display = "none";
  document.getElementById("folioModalTitle").textContent = `${st.title}${cur.label ? " · " + cur.label : ""}`;
  if (visBtn) {
    const canScan = Boolean(cur.image_url && !cur.image_url.startsWith("/api/folio/"));
    visBtn.style.display = canScan ? "inline-block" : "none";
    visBtn.disabled = false;
    const selVal = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || "";
    if (selectedModelSupportsVision()) {
      visBtn.textContent = "🎲 Hail Mary Vision OCR";
      visBtn.title = `Try diplomatic OCR with selected vision model: ${selVal}`;
    } else if (defaultVisionModel) {
      visBtn.textContent = "🎲 Hail Mary Vision OCR";
      visBtn.title = `Selected model '${selVal || "none"}' is text-only — will auto-use vision model '${defaultVisionModel}'`;
    } else {
      visBtn.textContent = "🎲 No Vision Model";
      visBtn.disabled = true;
      visBtn.title = "No vision-capable models detected on Lemonade Server";
    }
  }
  if (st.folios.length > 1) {
    prev.style.display = next.style.display = lbl.style.display = "inline-block";
    lbl.textContent = `Page ${st.idx + 1} / ${st.folios.length}`;
    prev.disabled = st.idx <= 0;
    next.disabled = st.idx >= st.folios.length - 1;
  } else {
    prev.style.display = next.style.display = lbl.style.display = "none";
  }
  if (st.manifestUrl) {
    link.href = st.manifestUrl;
    link.style.display = "inline-block";
    reocr.style.display = "inline-block";
    reocr.disabled = false;
    reocr.textContent = "⚡ Kraken OCR + Translate";
  } else {
    link.style.display = "none";
    reocr.style.display = "none";
  }
}

function openLocalFolioLightbox(title, folios, startIdx = 0, metadataHint = null) {
  folioViewerState = { folios, idx: startIdx, title, manifestUrl: "", docId: "", metadataHint: metadataHint || null, lastRotationDeg: 0 };
  document.getElementById("folioModal").style.display = "flex";
  _syncFolioModalView();
}

async function openIiifFragmentLightbox({ docId = "", url = "", title = "Manuscript Fragment" }) {
  const modal = document.getElementById("folioModal");
  const stat = document.getElementById("folioModalStatus");
  const img = document.getElementById("folioModalImg");
  modal.style.display = "flex";
  document.getElementById("folioModalTitle").textContent = `Loading Original Scan · ${title}`;
  img.style.display = "none";
  stat.style.display = "block";
  stat.textContent = "Fetching open IIIF manuscript manifest (Cambridge CUDL / Wellcome / QDL)...";
  folioViewerState = { folios: [], idx: 0, title, manifestUrl: url, docId };
  _syncFolioModalView();
  try {
    const qp = new URLSearchParams({ width: "1400" });
    if (url) qp.set("url", url);
    else if (docId) qp.set("doc_id", docId);
    const data = await fetchJSON(`/api/iiif/folios?${qp}`);
    folioViewerState = {
      folios: data.folios || [],
      idx: 0,
      title: data.title || title,
      manifestUrl: data.manifest_url || url,
      docId: data.doc_id || docId,
    };
    if (!folioViewerState.folios.length) {
      stat.textContent = "IIIF manifest loaded, but no image canvases were found.";
      return;
    }
    _syncFolioModalView();
  } catch (err) {
    stat.style.display = "block";
    stat.innerHTML = `<span style="color:var(--red)">Could not load IIIF scan: ${escapeHtml(err.message)}</span>`;
  }
}
