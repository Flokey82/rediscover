let springRafId = null;
let springState = null;

function stopSpringSimulation() {
  if (springRafId !== null) {
    cancelAnimationFrame(springRafId);
    springRafId = null;
  }
  springState = null;
}

function startSpringSimulation(isGuild, initialKick = 1.0) {
  stopSpringSimulation();
  if (!cy) return;
  const cb = document.getElementById("springPhysicsCb");
  if (cb && !cb.checked) return;

  const nodes = cy.nodes().toArray();
  if (nodes.length < 2) return;
  const edges = cy.edges().toArray();
  const idxById = new Map();
  const pos = nodes.map((n, i) => {
    idxById.set(n.id(), i);
    const p = n.position();
    // Spread out slightly if nodes start stacked at (0,0)
    const jitter = (Math.abs(p.x) < 1 && Math.abs(p.y) < 1) ? 240 : 4;
    return {
      x: p.x + (Math.random() - 0.5) * jitter,
      y: p.y + (Math.random() - 0.5) * jitter,
      vx: 0,
      vy: 0,
      r: Number(n.data("size") || 24) * 0.5,
      deg: n.degree(),
    };
  });
  const edgePairs = edges
    .map(e => {
      const a = idxById.get(e.source().id());
      const b = idxById.get(e.target().id());
      return (a != null && b != null && a !== b) ? { a, b, w: Math.max(0.5, Number(e.data("weight") || 1)) } : null;
    })
    .filter(Boolean);

  const repulsion = isGuild ? 14500 : 18500;
  const minDist = isGuild ? 120 : 140; // generous label-clearance halo so text doesn't pile up
  const idealLen = isGuild ? 155 : 195;
  const springK = isGuild ? 0.022 : 0.016;
  const gravity = isGuild ? 0.014 : 0.010;
  const damping = 0.80;

  springState = {
    nodes,
    pos,
    edgePairs,
    energy: initialKick,
    dragIdx: -1,
    ticks: 0,
    fittedOnce: false,
  };

  cy.on("grab", "node", (evt) => {
    if (!springState) return;
    springState.dragIdx = idxById.get(evt.target.id());
    springState.energy = Math.max(springState.energy, 0.85);
    if (springRafId === null) springRafId = requestAnimationFrame(step);
  });
  cy.on("drag", "node", (evt) => {
    if (!springState) return;
    const di = idxById.get(evt.target.id());
    if (di != null) {
      const p = evt.target.position();
      springState.pos[di].x = p.x;
      springState.pos[di].y = p.y;
      springState.pos[di].vx = 0;
      springState.pos[di].vy = 0;
      springState.energy = Math.max(springState.energy, 0.75);
      if (springRafId === null) springRafId = requestAnimationFrame(step);
    }
  });
  cy.on("free", "node", () => {
    if (!springState) return;
    springState.dragIdx = -1;
    springState.energy = Math.max(springState.energy, 0.65);
    if (springRafId === null) springRafId = requestAnimationFrame(step);
  });

  function step() {
    if (!springState || !cy) { springRafId = null; return; }
    const st = springState;
    const P = st.pos;
    const N = P.length;

    // 1. Pairwise repulsion + strong anti-overlap collision push
    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        let dx = P[j].x - P[i].x;
        let dy = P[j].y - P[i].y;
        let dist2 = dx * dx + dy * dy;
        if (dist2 < 1) {
          dx = (Math.random() - 0.5) * 4;
          dy = (Math.random() - 0.5) * 4;
          dist2 = dx * dx + dy * dy;
        }
        const dist = Math.sqrt(dist2);
        const nx = dx / dist;
        const ny = dy / dist;
        let f = repulsion / dist2;
        const targetGap = minDist + (P[i].r + P[j].r) * 0.65;
        if (dist < targetGap) {
          f += (targetGap - dist) * 0.28;
        }
        const fx = nx * f;
        const fy = ny * f;
        P[i].vx -= fx; P[i].vy -= fy;
        P[j].vx += fx; P[j].vy += fy;
      }
    }

    // 2. Hooke's law edge springs
    for (const ep of st.edgePairs) {
      const a = P[ep.a];
      const b = P[ep.b];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const diff = dist - idealLen;
      const f = diff * springK;
      const fx = (dx / dist) * f;
      const fy = (dy / dist) * f;
      a.vx += fx; a.vy += fy;
      b.vx -= fx; b.vy -= fy;
    }

    // 3. Gentle centering gravity + damped integration
    let totalMove = 0;
    cy.batch(() => {
      for (let i = 0; i < N; i++) {
        if (i === st.dragIdx) continue;
        // Connected nodes pull slightly tighter to center; isolates float gently in outer ring
        const g = P[i].deg > 0 ? gravity : gravity * 0.55;
        P[i].vx = (P[i].vx - P[i].x * g) * damping;
        P[i].vy = (P[i].vy - P[i].y * g) * damping;
        const speed = Math.sqrt(P[i].vx * P[i].vx + P[i].vy * P[i].vy);
        if (speed > 26) {
          P[i].vx = (P[i].vx / speed) * 26;
          P[i].vy = (P[i].vy / speed) * 26;
        }
        P[i].x += P[i].vx;
        P[i].y += P[i].vy;
        totalMove += Math.abs(P[i].vx) + Math.abs(P[i].vy);
        st.nodes[i].position({ x: P[i].x, y: P[i].y });
      }
    });

    st.ticks++;
    if (!st.fittedOnce && (st.ticks === 28 || st.ticks === 70)) {
      cy.fit(undefined, 38);
      if (st.ticks === 70) st.fittedOnce = true;
    }

    const avgMove = totalMove / Math.max(1, N);
    if (st.dragIdx >= 0 || (avgMove > 0.22 && st.ticks < 320)) {
      springRafId = requestAnimationFrame(step);
    } else {
      springRafId = null;
      if (!st.fittedOnce) {
        cy.fit(undefined, 38);
        st.fittedOnce = true;
      }
    }
  }

  springRafId = requestAnimationFrame(step);
}

function initCytoscape(elements, isGuild) {
  stopSpringSimulation();
  if (cy) cy.destroy();
  document.getElementById("edgeCallout").style.display = "none";

  const useSprings = Boolean(document.getElementById("springPhysicsCb") && document.getElementById("springPhysicsCb").checked);

  cy = cytoscape({
    container: document.getElementById("cy"),
    elements,
    style: [
      {
        selector: "node",
        style: {
          "label": "data(label)",
          "color": "#e6edf5",
          "font-size": isGuild ? 11.5 : 11,
          "font-family": "Inter, Segoe UI, sans-serif",
          "text-valign": "bottom",
          "text-margin-y": 5,
          "text-outline-color": "#0c1017",
          "text-outline-width": 2,
          "background-color": "data(color)",
          "shape": "data(shape)",
          "width": "data(size)",
          "height": "data(size)",
          "border-width": 1.5,
          "border-color": "#ffffff44"
        }
      },
      {
        selector: "edge",
        style: {
          "width": "data(width)",
          "line-color": "data(color)",
          "opacity": 0.42,
          "curve-style": "bezier"
        }
      },
      {
        selector: "edge:selected",
        style: { "opacity": 0.95, "line-color": "#f0883e" }
      }
    ],
    layout: useSprings
      ? {
          name: "circle",
          animate: false,
          radius: Math.max(180, elements.length * 4),
          avoidOverlap: true,
        }
      : {
          name: "cose",
          animate: false,
          nodeRepulsion: isGuild ? 550000 : 450000,
          nodeOverlap: 36,
          componentSpacing: 120,
          idealEdgeLength: isGuild ? 140 : 165,
          gravity: 0.18,
          numIter: 1000,
          padding: 40,
        }
  });

  if (useSprings) {
    startSpringSimulation(isGuild, 1.0);
  }

  cy.on("tap", "node", (evt) => {
    const data = evt.target.data();
    if (isGuild) {
      selectCluster(Number(data.cluster_id));
    } else {
      cy.nodes().style("opacity", 1);
      cy.edges().style("opacity", 0.42);
      const box = document.getElementById("edgeCallout");
      box.style.display = "block";
      box.innerHTML = `<div style="display:flex;align-items:center;justify-content:space-between;gap:0.6rem;flex-wrap:wrap">
        <span><b>${escapeHtml(data.id)}</b> (${formatDomainYear(data.date_ah, activeDomain)}) · Region: <b>${escapeHtml(data.region || "unspecified")}</b> · Community #${data.community_id ?? 0} · ${Number(data.token_count).toLocaleString()} tokens</span>
        <button class="btn primary" id="openNodeMsBtn" style="padding:0.15rem 0.55rem;font-size:0.72rem">📜 Solve This Manuscript</button>
      </div>`;
      const btn = document.getElementById("openNodeMsBtn");
      if (btn && typeof openManuscriptWorkbench === "function") {
        btn.addEventListener("click", () => openManuscriptWorkbench(data.id));
      }
    }
  });

  cy.on("tap", "edge", (evt) => {
    const d = evt.target.data();
    const box = document.getElementById("edgeCallout");
    box.style.display = "block";
    if (!isGuild) {
      const pairs = (d.top_terms || []).map((t, i) => {
        const rom = (d.top_terms_romanized || [])[i] || "";
        return `<span style="color:var(--orange)">${escapeHtml(rom)}</span> <span class="ar" style="color:var(--muted)">(${escapeHtml(t)})</span>`;
      }).join(" · ");
      const pct = d.containment != null ? ` · <b>${Math.round(d.containment * 100)}%</b> overlap of shorter text` : "";
      box.innerHTML = `<b>${escapeHtml(d.source)}</b> ↔ <b>${escapeHtml(d.target)}</b> · <b>${d.shared}</b> shared rare clusters${pct} (IDF weight ${d.weight.toFixed(1)}, ${d.edge_type})<div style="margin-top:0.35rem">${pairs}</div>`;
    } else {
      box.innerHTML = `Co-occurrence link: <b>${escapeHtml(d.pair_label)}</b> · appears together in <b>${d.co_doc_count}</b> manuscripts (${d.co_passage_count} passages, PMI weight ${d.weight})`;
    }
  });

  cy.on("tap", (evt) => {
    if (evt.target === cy) {
      cy.nodes().style("opacity", 1);
      cy.edges().style("opacity", 0.42);
      document.getElementById("edgeCallout").style.display = "none";
    }
  });
}

let lastIsolatedNodes = [];

function showHiddenManuscripts() {
  const reasonLabels = {
    no_rare_clusters: "0 clean rare clusters (very short or general-vocab fragment)",
    no_shared_pairs: "No ≥2 rare clusters shared with another doc",
    genizah_only_no_book_bridge: "Genizah-only (no direct link to a medical/cookbook treatise)",
    below_threshold: "Below current edge threshold",
  };
  const byReason = {};
  lastIsolatedNodes.forEach(n => {
    byReason[n.reason] = (byReason[n.reason] || 0) + 1;
  });
  const summaryChips = Object.entries(byReason).map(([r, cnt]) =>
    `<span class="chip"><b>${cnt}</b> ${escapeHtml(reasonLabels[r] || r)}</span>`
  ).join("");
  document.getElementById("drawerHeader").innerHTML = `Hidden / Unconnected Manuscripts (${lastIsolatedNodes.length})`;
  document.getElementById("drawerBody").innerHTML = `
    <div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.6rem">
      These manuscripts have 0 visible edges under the current network filter. Uncheck <b>Hide unconnected</b> or <b>Genizah bridges only</b> in the toolbar to show them on the canvas.
    </div>
    <div class="chips" style="margin-bottom:0.75rem">${summaryChips}</div>
    <div class="timeline" style="max-height:none">
      ${lastIsolatedNodes.slice(0, 120).map(n => `
        <div class="tl-row" style="flex-direction:column;gap:0.15rem">
          <div style="display:flex;justify-content:space-between;gap:0.4rem">
            <b>${escapeHtml(n.doc_id)}</b>
            <span class="badge independent">${escapeHtml(n.source_type)}</span>
          </div>
          <div style="font-size:0.74rem;color:var(--muted)">
            ${n.token_count.toLocaleString()} tokens · ${n.clean_cluster_count} rare clusters · ${n.stored_edges} stored links · <i>${escapeHtml(reasonLabels[n.reason] || n.reason)}</i>
          </div>
        </div>
      `).join("")}
      ${lastIsolatedNodes.length > 120 ? `<div style="font-size:0.76rem;color:var(--muted);padding:0.4rem">…and ${lastIsolatedNodes.length - 120} more short fragments.</div>` : ""}
    </div>
  `;
}

function syncTextToolbarMode() {
  const mode = document.getElementById("graphMode").value;
  const slider = document.getElementById("edgeThreshold");
  const label = document.getElementById("toolbarLabel");
  const valEl = document.getElementById("thresholdVal");
  if (mode === "top_k") {
    label.textContent = "Top-K links/doc:";
    slider.min = 1; slider.max = 10; slider.value = 3;
    valEl.textContent = "3";
  } else if (mode === "containment") {
    label.textContent = "Min overlap %:";
    slider.min = 10; slider.max = 90; slider.value = 30;
    valEl.textContent = "30%";
  } else {
    label.textContent = "Min shared clusters:";
    slider.min = 2; slider.max = 200; slider.value = activeDomain === "arabic_premodern" ? 20 : 1;
    valEl.textContent = slider.value;
  }
}

async function renderTextNetwork() {
  const mode = document.getElementById("graphMode").value;
  const sliderVal = Number(document.getElementById("edgeThreshold").value);
  const hideIso = document.getElementById("hideIsolated").checked;
  const genizahBridges = document.getElementById("genizahBridgesOnly").checked;
  const params = new URLSearchParams({
    domain: activeDomain,
    mode,
    hide_isolated: String(hideIso),
    genizah_bridges_only: String(genizahBridges),
  });
  if (mode === "top_k") {
    params.set("top_k", String(sliderVal));
    params.set("min_shared", "2");
  } else if (mode === "containment") {
    params.set("min_containment", String((sliderVal / 100).toFixed(2)));
    params.set("min_shared", "2");
  } else {
    params.set("min_shared", String(sliderVal));
  }
  if (activeDomain === "arabic_premodern") {
    const checked = Array.from(document.querySelectorAll(".graph-ds:checked")).map(el => el.value);
    if (checked.length > 0 && checked.length < 4) {
      params.set("source_types", checked.join(","));
    } else if (checked.length === 0) {
      params.set("source_types", "__none__");
    }
  }
  const graphDisc = (document.getElementById("graphDisciplineSel") && document.getElementById("graphDisciplineSel").value) || "";
  if (graphDisc) params.set("disciplines", graphDisc);

  const g = await fetchJSON(`/api/graph/texts?${params}`);
  lastIsolatedNodes = g.isolated_nodes || [];
  const pill = document.getElementById("graphStatusPill");
  if (g.stats) {
    pill.style.display = "inline-block";
    pill.textContent = `Showing ${g.stats.visible_nodes} docs (${g.stats.visible_edges} edges) · ${g.stats.isolated_total} unconnected`;
  }
  const maxW = Math.max(1, ...g.edges.map(e => e.weight));
  const elements = [
    ...g.nodes.map(n => ({
      data: {
        id: n.doc_id,
        label: n.doc_id.replace(/^\d{4}/, m => m + " "),
        date_ah: n.date_ah,
        region: n.region,
        source_type: n.source_type || "openiti",
        token_count: n.token_count,
        community_id: n.community_id,
        color: commColor(n.community_id),
        shape: (n.source_type === "genizah_pgp") ? "diamond" : ((n.source_type === "cookbook_dietetics") ? "round-rectangle" : ((n.source_type === "ocr") ? "triangle" : "ellipse")),
        size: Math.max(16, Math.min(46, Math.sqrt(Math.max(n.token_count, 400) / 600)))
      }
    })),
    ...g.edges.map(e => ({
      data: {
        id: `${e.src_doc_id}__${e.dst_doc_id}`,
        source: e.src_doc_id,
        target: e.dst_doc_id,
        weight: e.weight,
        shared: e.shared_cluster_count,
        containment: e.containment,
        edge_type: e.edge_type,
        top_terms: e.top_terms,
        top_terms_romanized: e.top_terms_romanized,
        color: e.edge_type === "verbatim_reuse" ? "#e3b341" : "#58a6ff",
        width: Math.max(1, (e.weight / maxW) * 7)
      }
    }))
  ];
  initCytoscape(elements, false);
}

async function renderGuildNetwork() {
  const [minD, maxD] = document.getElementById("docRange").value.split("-");
  const minCo = Number(document.getElementById("edgeThreshold").value);
  const params = new URLSearchParams({
    domain: activeDomain,
    limit_nodes: "85",
    min_docs: minD,
    min_co_docs: String(minCo),
  });
  if (Number(maxD) < 900) params.set("max_docs", maxD);
  const discFilter = document.getElementById("disciplineFilter") && document.getElementById("disciplineFilter").value;
  if (discFilter) params.set("discipline", discFilter);

  const g = await fetchJSON(`/api/graph/guilds?${params}`);
  const labelOf = (n) => n.english_gloss ? `${n.english_gloss}` : `${n.romanized} (${n.canonical_form})`;
  const nameMap = Object.fromEntries(g.nodes.map(n => [n.cluster_id, labelOf(n)]));
  const maxW = Math.max(1, ...g.edges.map(e => e.weight));
  const elements = [
    ...g.nodes.map(n => ({
      data: {
        id: `c_${n.cluster_id}`,
        cluster_id: n.cluster_id,
        label: n.english_gloss ? n.english_gloss.slice(0, 26) : n.romanized,
        color: commColor(n.community_id),
        shape: "ellipse",
        size: Math.max(16, Math.min(42, 12 + n.doc_count * 1.4))
      }
    })),
    ...g.edges.map(e => ({
      data: {
        id: `ce_${e.src_cluster_id}_${e.dst_cluster_id}`,
        source: `c_${e.src_cluster_id}`,
        target: `c_${e.dst_cluster_id}`,
        weight: e.weight,
        co_doc_count: e.co_doc_count,
        co_passage_count: e.co_passage_count,
        pair_label: `${nameMap[e.src_cluster_id] || e.src_cluster_id} ↔ ${nameMap[e.dst_cluster_id] || e.dst_cluster_id}`,
        color: "#bc8cff",
        width: Math.max(1, (e.weight / maxW) * 6)
      }
    }))
  ];
  initCytoscape(elements, true);
}

async function runFullTextSearch(q) {
  if (!q || q.length < 2) return;
  document.getElementById("drawerHeader").innerHTML = `Semantic Search · "${escapeHtml(q)}"`;
  document.getElementById("drawerBody").innerHTML = `<div class="empty-state">Expanding query across Classical Arabic &amp; reranking with bge-reranker-v2-m3...</div>`;
  const data = await fetchJSON(`/api/search/semantic?domain=${encodeURIComponent(activeDomain)}&q=${encodeURIComponent(q)}&limit=25`);
  const hits = data.passages || [];
  const clHits = data.matching_clusters || [];
  const expTerms = (data.expanded_arabic_terms || []).map(t => `<span class="chip ar" style="font-size:0.9rem">${escapeHtml(t)}</span>`).join("");
  const clHtml = clHits.length
    ? `<div class="section-title">Matching Lexicon Clusters (${clHits.length})</div><div class="chips">${clHits.map(c => {
        termTooltipRegistry[String(c.cluster_id)] = c;
        return `<span class="chip clickable" data-xlink="${c.cluster_id}">${escapeHtml(c.english_gloss || c.romanized)} · <span class="ar">${escapeHtml(c.canonical_form)}</span> <small>(${c.doc_count}d)</small></span>`;
      }).join("")}</div>`
    : "";

  document.getElementById("drawerHeader").innerHTML = `Semantic Search (${hits.length} passages${data.reranked_with_bge ? " · BGE-Reranked" : ""})`;
  document.getElementById("drawerBody").innerHTML = `
    ${expTerms ? `<div style="margin-bottom:0.6rem"><div class="section-title" style="margin-top:0">Searched Arabic Concepts</div><div class="chips">${expTerms}</div></div>` : ""}
    ${clHtml}
    <div class="section-title">Ranked Passages (${hits.length})</div>
    ${hits.length ? hits.map((h, i) => `
      <div class="occ-card">
        <div class="occ-meta">
          <span><b>${escapeHtml(h.doc_id)}</b> (${h.date_ah ? h.date_ah + " AH" : "undated"})${h.relevance_score != null ? ` · <b style="color:var(--green)">rel ${h.relevance_score}</b>` : ""}</span>
          <button class="btn" data-fts-idx="${i}" style="padding:0.12rem 0.45rem;font-size:0.7rem">Translate</button>
        </div>
        <div id="ftsSlot_${i}"></div>
        <div class="occ-text ar">${h.snippet}</div>
      </div>
    `).join("") : `<div class="empty-state">No passages matched "${escapeHtml(q)}".</div>`}
  `;
  bindCrosslinks(document.getElementById("drawerBody"));

  document.querySelectorAll("[data-fts-idx]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.ftsIdx);
      const raw = hits[idx].snippet.replace(/<\/?mark>/g, "");
      btn.disabled = true;
      btn.textContent = "...";
      try {
        const model = document.getElementById("modelSelect").value || null;
        const res = await fetchJSON("/api/translate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            arabic_text: raw,
            target_term: q,
            model,
            passage_id: hits[idx].passage_id,
            domain: activeDomain,
          }),
        });
        registerTooltipTerms(res.crosslink_terms);
        const ftsSlot = document.getElementById(`ftsSlot_${idx}`);
        ftsSlot.innerHTML = `<div class="occ-en">${renderLinkedEnglish(res.english, res.english_links)}</div>`;
        bindCrosslinks(ftsSlot);
        btn.remove();
      } catch {
        btn.disabled = false;
        btn.textContent = "Retry";
      }
    });
  });
}

let catBridgeSubTab = "categories"; // categories | datasets
let catBridgeDiscA = "";
let catBridgeDiscB = "";

async function renderCategoryBridgesView() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `<div class="empty-state">Computing Cross-Category &amp; Cross-Dataset bridges for ${escapeHtml(activeDomain)}...</div>`;

  try {
    const qp = new URLSearchParams({ domain: activeDomain, limit: "90" });
    if (catBridgeDiscA) qp.set("discipline_a", catBridgeDiscA);
    if (catBridgeDiscB) qp.set("discipline_b", catBridgeDiscB);

    const [discData, dsData] = await Promise.all([
      fetchJSON(`/api/disciplines/bridges?${qp}`),
      fetchJSON(`/api/bridges?domain=${encodeURIComponent(activeDomain)}&limit=80`),
    ]);

    const activeDiscs = (discData.disciplines || []).filter(d => d.documents > 0);
    const pairMap = {};
    let maxPair = 1;
    (discData.pair_matrix || []).forEach(c => {
      pairMap[`${c.a}__${c.b}`] = c.shared_clusters;
      pairMap[`${c.b}__${c.a}`] = c.shared_clusters;
      if (c.shared_clusters > maxPair) maxPair = c.shared_clusters;
    });

    const summaryCards = activeDiscs.map(d => {
      const sel = (catBridgeDiscA === d.id && !catBridgeDiscB);
      return `
        <div class="occ-card" data-cb-single="${escapeHtml(d.id)}" style="margin:0;cursor:pointer;border-left:3px solid ${d.color};${sel ? `border-color:${d.color};background:#152033` : ""}">
          <div style="font-weight:700;color:${d.color};font-size:0.84rem">${d.icon} ${escapeHtml(d.short)}</div>
          <div style="font-size:0.74rem;color:#fff;margin-top:0.15rem"><b>${d.documents}</b> docs · <b>${d.clusters.toLocaleString()}</b> rare terms</div>
          <div style="font-size:0.68rem;color:var(--muted)">${Number(d.tokens || 0).toLocaleString()} tokens</div>
        </div>
      `;
    }).join("");

    const matrixHtml = activeDiscs.length >= 2 ? `
      <div class="section-title" style="margin-top:0.9rem">Sub-Category × Sub-Category Shared-Term Matrix <span style="font-weight:400;color:var(--muted)">(Click any cell to filter bridge terms between those two fields!)</span></div>
      <table class="hm-table" style="margin-bottom:0.85rem">
        <thead>
          <tr><th class="cent-col">Sub-Category</th>${activeDiscs.map(d => `<th style="color:${d.color}">${d.icon} ${escapeHtml(d.short)}</th>`).join("")}</tr>
        </thead>
        <tbody>
          ${activeDiscs.map(da => `
            <tr>
              <th class="cent-col" style="color:${da.color}">${da.icon} ${escapeHtml(da.short)}</th>
              ${activeDiscs.map(db => {
                if (da.id === db.id) return `<td class="hm-cell" style="background:#0d131d;color:#3b4963">—</td>`;
                const v = pairMap[`${da.id}__${db.id}`] || 0;
                const alpha = v ? (0.14 + 0.72 * Math.sqrt(v / maxPair)).toFixed(2) : "0.02";
                const isActive = (catBridgeDiscA === da.id && catBridgeDiscB === db.id) || (catBridgeDiscA === db.id && catBridgeDiscB === da.id);
                return `<td class="hm-cell" data-cb-pair-a="${escapeHtml(da.id)}" data-cb-pair-b="${escapeHtml(db.id)}" style="cursor:${v ? "pointer" : "default"};background:rgba(188,140,255,${alpha});${isActive ? "outline:2px solid #ffd866" : ""}" title="${v} rare terms bridging ${da.label} ↔ ${db.label}"><div class="cnt" style="font-size:0.84rem">${v || "·"}</div></td>`;
              }).join("")}
            </tr>
          `).join("")}
        </tbody>
      </table>
    ` : "";

    const activeFilterPill = (catBridgeDiscA || catBridgeDiscB)
      ? `<div style="display:flex;align-items:center;gap:0.45rem;margin-bottom:0.65rem;flex-wrap:wrap">
           <span style="font-size:0.78rem;color:var(--muted)">Active bridge filter:</span>
           ${catBridgeDiscA ? renderDisciplineBadge(catBridgeDiscA, false) : ""}
           ${catBridgeDiscB ? `<span style="color:var(--muted)">↔</span> ${renderDisciplineBadge(catBridgeDiscB, false)}` : ""}
           <button class="btn" id="clearCatBridgeFilter" style="padding:0.12rem 0.45rem;font-size:0.7rem">Clear Filter</button>
         </div>`
      : "";

    const catCards = (discData.bridges || []).map(b => {
      termTooltipRegistry[String(b.cluster_id)] = b;
      return `
        <div class="occ-card" style="margin:0 0 0.45rem">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
            <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
              <b style="color:#fff;font-size:0.94rem;cursor:pointer" data-xlink="${b.cluster_id}">${escapeHtml(b.romanized)}</b>
              <span class="ar" style="font-size:1rem;color:var(--orange)">${escapeHtml(b.canonical_form)}</span>
              ${b.english_gloss ? `<span style="color:#7ee787;font-size:0.82rem">— ${escapeHtml(b.english_gloss)}</span>` : ""}
              ${b.category ? `<span class="badge category">${escapeHtml(b.category)}</span>` : ""}
            </div>
            <div style="display:flex;gap:0.35rem;align-items:center;flex-wrap:wrap">
              <span style="font-size:0.73rem;color:var(--muted)"><b>${b.doc_count}</b> docs · ${b.total_occurrences}×</span>
              <button class="btn" data-cb-analyze="${b.cluster_id}" style="padding:0.14rem 0.5rem;font-size:0.71rem;border-color:#bc8cff88;color:#e0c8ff">🧠 Analyze Transfer</button>
              <button class="btn primary" data-xlink="${b.cluster_id}" style="padding:0.14rem 0.5rem;font-size:0.71rem">Inspect →</button>
            </div>
          </div>
          <div style="display:flex;gap:0.3rem;flex-wrap:wrap;margin-top:0.3rem">
            ${(b.disciplines || []).map(did => renderDisciplineBadge(did, true)).join("")}
          </div>
          <div id="cbTransferSlot_${b.cluster_id}"></div>
        </div>
      `;
    }).join("");

    const dsCards = (dsData.datasets || []).map(ds =>
      `<div class="tl-row"><span><b>${escapeHtml(ds.source_type)}</b></span><span>${ds.documents} docs · ${Number(ds.tokens).toLocaleString()} tokens</span></div>`
    ).join("");
    const dsBridgesHtml = (dsData.bridges || []).map(b => {
      termTooltipRegistry[String(b.cluster_id)] = b;
      return `
        <div class="occ-card" data-xlink="${b.cluster_id}" style="margin:0 0 0.4rem;cursor:pointer">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
            <div><b style="color:#fff">${escapeHtml(b.romanized)}</b> <span class="ar" style="color:var(--orange)">${escapeHtml(b.canonical_form)}</span> ${b.english_gloss ? `<span style="color:#7ee787">— ${escapeHtml(b.english_gloss)}</span>` : ""}</div>
            <div>${(b.source_types || []).map(s => `<span class="badge independent">${escapeHtml(s)}</span>`).join(" ")}</div>
          </div>
        </div>
      `;
    }).join("");

    pane.innerHTML = `
      <div style="max-width:1100px;margin:0 auto">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.7rem">
          <div>
            <b style="font-size:1.06rem;color:#fff">✦ Cross-Category &amp; Cross-Dataset Bridges (${escapeHtml(activeDomain)})</b>
            <div style="font-size:0.78rem;color:var(--muted);margin-top:0.15rem">
              Discover rare materials, reagents, plants, and techniques moving between <b>Medicine</b>, <b>Cooking</b>, <b>Alchemy/Chemistry</b>, <b>Crafts/Metals/Inks</b>, <b>Agronomy</b>, <b>Engineering</b> &amp; <b>Trade Guilds</b>.
            </div>
          </div>
          <span class="chip" style="border-color:#bc8cff66"><b>${(discData.total_multi_discipline_clusters || 0).toLocaleString()}</b> cross-category terms</span>
        </div>

        <div class="subtab-bar">
          <button class="subtab ${catBridgeSubTab === "categories" ? "active" : ""}" data-cb-tab="categories">✦ Cross-Category Bridges <span class="count-pill">${discData.filtered_count || 0}</span></button>
          <button class="subtab ${catBridgeSubTab === "datasets" ? "active" : ""}" data-cb-tab="datasets">📦 Cross-Dataset Bridges <span class="count-pill">${dsData.bridge_count || 0}</span></button>
        </div>

        ${catBridgeSubTab === "categories" ? `
          <div style="display:grid;grid-template-columns:repeat(auto-fill, minmax(170px, 1fr));gap:0.5rem;margin-bottom:0.65rem">${summaryCards}</div>
          ${matrixHtml}
          ${activeFilterPill}
          <div class="section-title">Rare Materials &amp; Terms Bridging Multiple Sub-Categories (${discData.filtered_count || 0} matching)</div>
          ${catCards || `<div class="empty-state">No multi-category bridge terms match this pair yet.</div>`}
        ` : `
          <div class="section-title">Loaded Datasets in ${escapeHtml(activeDomain)}</div>
          <div class="timeline" style="margin-bottom:0.85rem">${dsCards}</div>
          <div class="section-title">Terms Bridging Multiple Datasets (${dsData.bridge_count || 0})</div>
          ${dsBridgesHtml || `<div class="empty-state">No multi-dataset bridges yet.</div>`}
        `}
      </div>
    `;

    bindCrosslinks(pane);
    pane.querySelectorAll("[data-cb-tab]").forEach(btn => {
      btn.addEventListener("click", () => { catBridgeSubTab = btn.dataset.cbTab; renderCategoryBridgesView(); });
    });
    pane.querySelectorAll("[data-cb-single]").forEach(card => {
      card.addEventListener("click", () => {
        const id = card.dataset.cbSingle;
        if (catBridgeDiscA === id && !catBridgeDiscB) { catBridgeDiscA = ""; }
        else { catBridgeDiscA = id; catBridgeDiscB = ""; }
        renderCategoryBridgesView();
      });
    });
    pane.querySelectorAll("[data-cb-pair-a]").forEach(cell => {
      cell.addEventListener("click", () => {
        const a = cell.dataset.cbPairA, b = cell.dataset.cbPairB;
        if (!pairMap[`${a}__${b}`]) return;
        catBridgeDiscA = a; catBridgeDiscB = b;
        renderCategoryBridgesView();
      });
    });
    const clr = document.getElementById("clearCatBridgeFilter");
    if (clr) clr.addEventListener("click", () => { catBridgeDiscA = ""; catBridgeDiscB = ""; renderCategoryBridgesView(); });

    pane.querySelectorAll("[data-cb-analyze]").forEach(btn => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const cid = Number(btn.dataset.cbAnalyze);
        await runCrossDisciplineAnalysis(cid, document.getElementById(`cbTransferSlot_${cid}`), btn);
      });
    });
  } catch (err) {
    pane.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load Category Bridges: ${escapeHtml(err.message)}</div>`;
  }
}

async function runCrossDisciplineAnalysis(clusterId, targetEl, btnEl) {
  if (!targetEl) return;
  const origTxt = btnEl ? btnEl.textContent : "";
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = "🧠 Analyzing..."; }
  targetEl.innerHTML = `<div style="font-size:0.75rem;color:var(--muted);margin-top:0.4rem">Asking Lemonade how this substance/technique moves across sub-categories...</div>`;
  try {
    const model = (document.getElementById("modelSelect") && document.getElementById("modelSelect").value) || null;
    const res = await fetchJSON(`/api/clusters/${clusterId}/cross-discipline-analysis`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    });
    const a = res.analysis || {};
    const rolesHtml = (a.role_by_discipline || []).map(r =>
      `<div style="font-size:0.75rem;margin-top:0.2rem"><b style="color:#a5d6ff">${escapeHtml(r.discipline)}:</b> ${escapeHtml(r.role)}</div>`
    ).join("");
    targetEl.innerHTML = `
      <div style="margin-top:0.45rem;padding:0.55rem 0.7rem;background:#161428;border:1px solid #bc8cff66;border-radius:7px;font-size:0.78rem">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.25rem">
          <b style="color:#e0c8ff">✦ ${escapeHtml(a.material_or_concept || res.romanized)}</b>
          <span class="badge independent" style="background:#bc8cff22;color:#e0c8ff">${escapeHtml(a.bridge_type || "cross_discipline")}</span>
        </div>
        <div style="color:#e6edf5;line-height:1.45">${escapeHtml(a.cross_discipline_summary || "")}</div>
        ${rolesHtml}
        ${a.semantic_shift_notes ? `<div style="font-size:0.73rem;color:#ffd866;margin-top:0.3rem"><b>Shift across fields:</b> ${escapeHtml(a.semantic_shift_notes)}</div>` : ""}
        <div style="font-size:0.68rem;color:var(--muted);margin-top:0.25rem">Model: ${escapeHtml(res.model_used || "")}</div>
      </div>
    `;
  } catch (err) {
    targetEl.innerHTML = `<div style="color:var(--red);font-size:0.75rem;margin-top:0.35rem">${escapeHtml(err.message)}</div>`;
  } finally {
    if (btnEl) { btnEl.disabled = false; btnEl.textContent = origTxt || "🧠 Re-Analyze Transfer"; }
  }
}

async function loadDatasetBridges() {
  return renderCategoryBridgesView();
}
