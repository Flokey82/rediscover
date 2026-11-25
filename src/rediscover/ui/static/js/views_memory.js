// Research Memory Timeline, Evidence-Aware Staleness, Evolution History, Daily 5 & Pinned Workbench

let timelineSubTab = "activity";
let timelineEventFilter = "";

function formatRelativeTime(iso) {
  if (!iso) return "";
  const norm = iso.includes("T") ? iso : iso.replace(" ", "T") + "Z";
  const dt = new Date(norm);
  if (Number.isNaN(dt.getTime())) return iso;
  const diffSec = Math.max(0, Math.floor((Date.now() - dt.getTime()) / 1000));
  if (diffSec < 60) return "just now";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  const days = Math.floor(diffSec / 86400);
  if (days === 1) return "yesterday";
  if (days < 14) return `${days}d ago`;
  return dt.toLocaleDateString();
}

function dayBucketLabel(iso) {
  if (!iso) return "Earlier";
  const norm = iso.includes("T") ? iso : iso.replace(" ", "T") + "Z";
  const dt = new Date(norm);
  if (Number.isNaN(dt.getTime())) return "Earlier";
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const ts = dt.getTime();
  if (ts >= startToday) return "Today";
  if (ts >= startToday - 86400000) return "Yesterday";
  if (ts >= startToday - 7 * 86400000) return "This Week";
  return "Earlier";
}

function eventIconAndLabel(ev) {
  const map = {
    analyzed: ["🧪", "Analyzed", "#58a6ff"],
    reanalyzed: ["🧬", "Re-analyzed", "#bc8cff"],
    verified: ["✓", "Verified", "#3fb950"],
    note_saved: ["📝", "Note", "#ffd866"],
    bookmarked: ["⭐", "Bookmarked", "#e3b341"],
    triaged: ["⚡", "Triaged", "#39c5cf"],
    witnesses_compared: ["🔀", "Witnesses", "#79c0ff"],
    bridge_traced: ["🌍", "Cross-Lingual", "#f0883e"],
    viewed: ["👁", "Viewed", "#8b949e"],
  };
  return map[ev] || ["•", ev, "#8b949e"];
}

// ------------------------------------------------------------------ Pinned Workbench Tray
function getPinnedItems() {
  try {
    const raw = localStorage.getItem("rediscover_pinned");
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr : [];
  } catch {
    return [];
  }
}

function savePinnedItems(arr) {
  try {
    localStorage.setItem("rediscover_pinned", JSON.stringify(arr.slice(0, 5)));
  } catch {}
  renderPinnedTray();
}

function togglePinCluster(item) {
  const cur = getPinnedItems();
  const idx = cur.findIndex(x => Number(x.cluster_id) === Number(item.cluster_id));
  if (idx >= 0) {
    cur.splice(idx, 1);
    savePinnedItems(cur);
    return false;
  }
  cur.unshift({
    cluster_id: Number(item.cluster_id),
    domain: item.domain || activeDomain,
    romanized: item.romanized || item.canonical_form || `#${item.cluster_id}`,
    canonical_form: item.canonical_form || "",
    english_gloss: item.english_gloss || "",
  });
  savePinnedItems(cur.slice(0, 5));
  return true;
}

function isClusterPinned(cid) {
  return getPinnedItems().some(x => Number(x.cluster_id) === Number(cid));
}

function renderPinnedTray() {
  const el = document.getElementById("pinnedTray");
  if (!el) return;
  const items = getPinnedItems();
  if (!items.length) {
    el.style.display = "none";
    el.innerHTML = "";
    return;
  }
  el.style.display = "flex";
  el.innerHTML = `
    <span style="font-size:0.72rem;color:var(--muted);font-weight:700;margin-right:0.2rem">📌 Pinned (${items.length}/5):</span>
    ${items.map(it => `
      <span class="pin-chip" data-pin-open="${it.cluster_id}" data-pin-domain="${escapeHtml(it.domain)}" title="${escapeHtml(it.english_gloss || it.canonical_form)} (${escapeHtml(it.domain)})">
        <b>${escapeHtml(it.romanized)}</b>
        ${it.english_gloss ? `<small style="color:#7ee787">${escapeHtml(it.english_gloss.slice(0, 22))}</small>` : ""}
        <span class="pin-x" data-pin-rm="${it.cluster_id}" title="Unpin">×</span>
      </span>
    `).join("")}
    ${items.length >= 2 ? `<button class="btn primary" id="pinCompareBtn" style="padding:0.16rem 0.55rem;font-size:0.72rem;margin-left:auto">⚖️ Compare Top 2</button>` : ""}
    <button class="btn" id="pinClearBtn" style="padding:0.16rem 0.45rem;font-size:0.7rem;${items.length < 2 ? "margin-left:auto" : ""}">Clear</button>
  `;
  el.querySelectorAll("[data-pin-open]").forEach(chip => {
    chip.addEventListener("click", (e) => {
      if (e.target.dataset && e.target.dataset.pinRm) return;
      jumpToDomainCluster(chip.dataset.pinDomain, Number(chip.dataset.pinOpen));
    });
  });
  el.querySelectorAll("[data-pin-rm]").forEach(x => {
    x.addEventListener("click", (e) => {
      e.stopPropagation();
      savePinnedItems(getPinnedItems().filter(p => Number(p.cluster_id) !== Number(x.dataset.pinRm)));
    });
  });
  const cmp = document.getElementById("pinCompareBtn");
  if (cmp) {
    cmp.addEventListener("click", () => {
      timelineSubTab = "compare";
      switchView("timeline");
      setTimeout(() => runClusterComparison(items[0].cluster_id, items[1].cluster_id), 180);
    });
  }
  const clr = document.getElementById("pinClearBtn");
  if (clr) clr.addEventListener("click", () => savePinnedItems([]));
}

// ------------------------------------------------------------------ Main Timeline View
async function renderTimelineView() {
  document.getElementById("cy").style.display = "none";
  document.getElementById("graphToolbar").style.display = "none";
  document.getElementById("edgeCallout").style.display = "none";
  const pane = document.getElementById("mapPane");
  pane.style.display = "block";
  pane.innerHTML = `<div class="empty-state">Loading Research Memory, Evidence Staleness &amp; Daily 5...</div>`;

  try {
    const [digest, daily, stale, revs] = await Promise.all([
      fetchJSON("/api/digest"),
      fetchJSON(`/api/daily-five?domain=${encodeURIComponent(activeDomain)}`),
      fetchJSON(`/api/staleness?domain=${encodeURIComponent(activeDomain)}&limit=60`),
      fetchJSON(`/api/revisions?limit=40`),
    ]);

    const digestHtml = digest.has_changes ? `
      <div class="digest-banner" id="digestBanner">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
          <div>
            <b style="color:#ffd866">✨ ${digest.is_first_visit ? "Corpus Ready" : "What Changed Since Your Last Visit"}</b>
            ${digest.last_visit_at ? `<span style="font-size:0.72rem;color:var(--muted);margin-left:0.4rem">(last check-in: ${formatRelativeTime(digest.last_visit_at)})</span>` : ""}
          </div>
          <button class="btn" id="ackDigestBtn" style="padding:0.15rem 0.55rem;font-size:0.71rem">✓ Mark Seen</button>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:0.4rem;margin-top:0.4rem">
          ${(digest.highlights || []).map(h => `<span class="chip" style="font-size:0.74rem;border-color:#d2992266">${escapeHtml(h)}</span>`).join("")}
        </div>
      </div>` : "";

    const dailyCards = (daily.cards || []).map(c => `
      <div class="daily-card" data-daily-cid="${c.cluster_id}" data-daily-dom="${escapeHtml(c.domain)}" style="border-top:3px solid ${c.color}">
        <div style="font-size:0.68rem;font-weight:700;color:${c.color};margin-bottom:0.2rem">${escapeHtml(c.badge)}</div>
        <div style="font-weight:700;color:#fff;font-size:0.86rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escapeHtml(c.title)}</div>
        <div style="font-size:0.74rem;color:#c9d6e8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escapeHtml(c.subtitle || "")}</div>
        <div style="font-size:0.69rem;color:var(--muted);margin-top:0.25rem;line-height:1.3">${escapeHtml(c.why)}</div>
      </div>
    `).join("");

    pane.innerHTML = `
      <div style="max-width:1040px;margin:0 auto">
        ${digestHtml}
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem">
          <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:var(--muted)">✨ Daily 5 Guided Warm-Up (${escapeHtml(activeDomain)})</div>
          <button class="btn" id="refreshTimelineBtn" style="padding:0.15rem 0.5rem;font-size:0.72rem">↻ Refresh</button>
        </div>
        <div class="daily-grid">${dailyCards || `<div class="empty-state" style="padding:0.6rem">No suggestions yet for this domain.</div>`}</div>

        <div class="subtab-bar">
          <button class="subtab ${timelineSubTab === "activity" ? "active" : ""}" data-subtab="activity">🧠 Activity Timeline</button>
          <button class="subtab ${timelineSubTab === "stale" ? "active" : ""}" data-subtab="stale">↻ Stale / New Evidence <span class="count-pill">${stale.stale_count}</span></button>
          <button class="subtab ${timelineSubTab === "evolution" ? "active" : ""}" data-subtab="evolution">🧬 Evolved Interpretations <span class="count-pill">${revs.count}</span></button>
          <button class="subtab ${timelineSubTab === "compare" ? "active" : ""}" data-subtab="compare">⚖️ Compare Two Words</button>
        </div>
        <div id="timelineSubBody"></div>
      </div>
    `;

    const ackBtn = document.getElementById("ackDigestBtn");
    if (ackBtn) {
      ackBtn.addEventListener("click", async () => {
        await fetchJSON("/api/digest/ack", { method: "POST" });
        const b = document.getElementById("digestBanner");
        if (b) b.remove();
      });
    }
    document.getElementById("refreshTimelineBtn").addEventListener("click", () => renderTimelineView());
    pane.querySelectorAll("[data-daily-cid]").forEach(card => {
      card.addEventListener("click", () => jumpToDomainCluster(card.dataset.dailyDom, Number(card.dataset.dailyCid)));
    });
    pane.querySelectorAll("[data-subtab]").forEach(btn => {
      btn.addEventListener("click", () => {
        timelineSubTab = btn.dataset.subtab;
        pane.querySelectorAll("[data-subtab]").forEach(b => b.classList.toggle("active", b.dataset.subtab === timelineSubTab));
        renderTimelineSubBody(stale, revs);
      });
    });

    await renderTimelineSubBody(stale, revs);
  } catch (err) {
    pane.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed to load Timeline: ${escapeHtml(err.message)}</div>`;
  }
}

async function renderTimelineSubBody(staleCache, revsCache) {
  const body = document.getElementById("timelineSubBody");
  if (!body) return;

  if (timelineSubTab === "activity") {
    const q = new URLSearchParams({ limit: "150" });
    if (timelineEventFilter) q.set("event_type", timelineEventFilter);
    const data = await fetchJSON(`/api/activity?${q}`);
    const items = data.items || [];
    const filters = [
      ["", "All"],
      ["analyzed", "🧪 Analyzed"],
      ["reanalyzed", "🧬 Re-analyzed"],
      ["verified", "✓ Verified"],
      ["note_saved", "📝 Notes"],
      ["bookmarked", "⭐ Bookmarked"],
      ["triaged", "⚡ Triaged"],
      ["viewed", "👁 Viewed"],
    ];
    const filterBar = `<div style="display:flex;gap:0.3rem;flex-wrap:wrap;margin-bottom:0.75rem">
      ${filters.map(([k, lbl]) => `<button class="preset-pill ${timelineEventFilter === k ? "active-pill" : ""}" data-ev-filter="${k}">${lbl}</button>`).join("")}
    </div>`;

    if (!items.length) {
      body.innerHTML = `${filterBar}<div class="empty-state">No recorded research activity yet! Click any cluster, write a note, compare witnesses, or analyze with Lemonade — everything automatically lands on your rebuild-proof timeline here.</div>`;
    } else {
      const grouped = {};
      for (const it of items) {
        const b = dayBucketLabel(it.created_at);
        if (!grouped[b]) grouped[b] = [];
        grouped[b].push(it);
      }
      const order = ["Today", "Yesterday", "This Week", "Earlier"];
      body.innerHTML = filterBar + order.filter(b => grouped[b]).map(bucket => `
        <div class="section-title" style="margin-top:0.6rem">${bucket} (${grouped[bucket].length})</div>
        <div style="display:flex;flex-direction:column;gap:0.35rem">
          ${grouped[bucket].map(it => {
            const [icon, lbl, col] = eventIconAndLabel(it.event_type);
            const canOpen = Boolean(it.cluster_id);
            return `
            <div class="tl-row ${canOpen ? "clickable" : ""}" ${canOpen ? `data-act-cid="${it.cluster_id}" data-act-dom="${escapeHtml(it.domain)}"` : ""} style="align-items:center;gap:0.6rem">
              <span style="color:${col};font-weight:700;font-size:0.74rem;min-width:96px">${icon} ${lbl}</span>
              <div style="flex:1;min-width:0">
                <div>
                  <b style="color:#fff">${escapeHtml(it.romanized || it.canonical_form || it.variant_key)}</b>
                  ${it.canonical_form && it.canonical_form !== it.romanized ? `<span class="ar" style="margin-left:0.3rem;color:var(--muted)">${escapeHtml(it.canonical_form)}</span>` : ""}
                  <span class="badge independent" style="margin-left:0.35rem">${escapeHtml(it.domain)}</span>
                  ${it.english_gloss ? `<span style="color:#7ee787;margin-left:0.35rem;font-size:0.78rem">— ${escapeHtml(it.english_gloss)}</span>` : ""}
                </div>
                ${it.detail ? `<div style="font-size:0.74rem;color:var(--muted);margin-top:0.1rem">${escapeHtml(it.detail)}</div>` : ""}
              </div>
              <span style="font-size:0.72rem;color:var(--muted);white-space:nowrap" title="${escapeHtml(it.created_at)}">${formatRelativeTime(it.created_at)}</span>
            </div>`;
          }).join("")}
        </div>
      `).join("");
    }
    body.querySelectorAll("[data-ev-filter]").forEach(btn => {
      btn.addEventListener("click", () => {
        timelineEventFilter = btn.dataset.evFilter;
        renderTimelineSubBody(staleCache, revsCache);
      });
    });
    body.querySelectorAll("[data-act-cid]").forEach(el => {
      el.addEventListener("click", () => jumpToDomainCluster(el.dataset.actDom, Number(el.dataset.actCid)));
    });
    return;
  }

  if (timelineSubTab === "stale") {
    const stale = staleCache || await fetchJSON(`/api/staleness?domain=${encodeURIComponent(activeDomain)}&limit=60`);
    const items = stale.items || [];
    body.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;flex-wrap:wrap;gap:0.5rem">
        <div style="font-size:0.8rem;color:var(--muted)">
          <b>${stale.stale_count}</b> of ${stale.total_dossiers} analyzed dossiers in <b>${escapeHtml(activeDomain)}</b> have fresh manuscripts, explicit synonyms, or cross-lingual bridges.
          Re-analyzing keeps the old interpretation <b>only if a fact or nuance actually changes</b> (mere rephrasings are discarded).
        </div>
        ${items.length ? `<button class="btn primary" id="batchReanalyzeBtn" style="font-size:0.75rem">↻ Queue Top 5 Stale on Lemonade</button>` : ""}
      </div>
      <div style="display:flex;flex-direction:column;gap:0.45rem">
        ${items.length ? items.map(it => `
          <div class="occ-card" id="staleCard_${it.cluster_id}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.6rem;flex-wrap:wrap">
              <div style="cursor:pointer" data-stale-open="${it.cluster_id}" data-stale-dom="${escapeHtml(it.domain)}">
                <b style="color:#fff;font-size:0.92rem">${escapeHtml(it.romanized)}</b>
                <span class="ar" style="margin-left:0.35rem;color:var(--muted)">${escapeHtml(it.canonical_form)}</span>
                <span style="color:#7ee787;margin-left:0.4rem;font-size:0.82rem">— ${escapeHtml(it.english_gloss)}</span>
                ${it.revision_count ? `<span class="badge category" style="margin-left:0.35rem">🧬 ${it.revision_count} prev ver</span>` : ""}
              </div>
              <div style="display:flex;gap:0.35rem;align-items:center">
                <span style="font-size:0.7rem;color:var(--muted)">analyzed ${formatRelativeTime(it.analyzed_at)}</span>
                <button class="btn primary" data-reanalyze-cid="${it.cluster_id}" style="padding:0.18rem 0.55rem;font-size:0.72rem">↻ Re-analyze</button>
              </div>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin-top:0.35rem">
              ${it.reasons.map(r => `<span class="badge mystery" style="background:#3e2408;color:#ffa657;border:1px solid #f0883e55">${escapeHtml(r)}</span>`).join("")}
            </div>
            <div id="staleResult_${it.cluster_id}" style="margin-top:0.35rem"></div>
          </div>
        `).join("") : `<div class="empty-state">All analyzed dossiers in ${escapeHtml(activeDomain)} are up to date with current evidence!</div>`}
      </div>
    `;
    const batchBtn = document.getElementById("batchReanalyzeBtn");
    if (batchBtn) {
      batchBtn.addEventListener("click", async () => {
        batchBtn.disabled = true;
        batchBtn.textContent = "Queued in Mission Control ✓";
        const model = document.getElementById("modelSelect").value || null;
        await fetchJSON("/api/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            domain: activeDomain,
            job_type: "reanalyze_stale",
            title: `Re-analyze Top 5 Stale (${activeDomain})`,
            payload: { domain: activeDomain, limit: 5, model },
          }),
        });
      });
    }
    body.querySelectorAll("[data-stale-open]").forEach(el => {
      el.addEventListener("click", () => jumpToDomainCluster(el.dataset.staleDom, Number(el.dataset.staleOpen)));
    });
    body.querySelectorAll("[data-reanalyze-cid]").forEach(btn => {
      btn.addEventListener("click", async () => {
        const cid = Number(btn.dataset.reanalyzeCid);
        const slot = document.getElementById(`staleResult_${cid}`);
        btn.disabled = true;
        btn.textContent = "Re-analyzing...";
        try {
          const model = document.getElementById("modelSelect").value || null;
          const updated = await fetchJSON(`/api/clusters/${cid}/analyze`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model, provider: "lemonade", include_embeddings: false }),
          });
          const ev = updated.last_evolution || {};
          if (ev.archived_old) {
            slot.innerHTML = `<div style="background:#1c1630;border:1px solid #bc8cff88;border-radius:6px;padding:0.4rem 0.6rem;font-size:0.76rem;color:#e0c8ff"><b>🧬 Evolved (previous interpretation preserved):</b> ${escapeHtml(ev.change_summary || "")}<br/><b>New gloss:</b> ${escapeHtml((updated.dossier && updated.dossier.english_gloss) || "")}</div>`;
          } else {
            slot.innerHTML = `<div style="background:#12241c;border:1px solid #3fb95055;border-radius:6px;padding:0.4rem 0.6rem;font-size:0.76rem;color:#9be9a8"><b>✓ Evidence snapshot refreshed:</b> ${escapeHtml(ev.change_summary || "No factual/nuance change — old phrasing discarded.")}</div>`;
          }
          btn.textContent = "✓ Updated";
          if (selectedClusterId === cid) renderClusterDetail(updated);
        } catch (err) {
          btn.disabled = false;
          btn.textContent = "Retry";
          slot.innerHTML = `<span style="color:var(--red);font-size:0.75rem">${escapeHtml(err.message)}</span>`;
        }
      });
    });
    return;
  }

  if (timelineSubTab === "evolution") {
    const revs = revsCache || await fetchJSON("/api/revisions?limit=60");
    const items = revs.items || [];
    body.innerHTML = items.length ? `
      <div style="font-size:0.79rem;color:var(--muted);margin-bottom:0.65rem">
        Showing <b>${items.length}</b> archived interpretation shift(s) where re-analyzing with new evidence produced a genuine factual or nuance evolution (mere stylistic rephrasings are filtered out automatically).
      </div>
      <div style="display:flex;flex-direction:column;gap:0.55rem">
        ${items.map(r => `
          <div class="occ-card" style="border-left:3px solid ${r.change_kind === "major_shift" ? "#f0883e" : "#bc8cff"}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap">
              <div>
                <b style="color:#fff;cursor:pointer" ${r.cluster_id ? `data-evo-cid="${r.cluster_id}" data-evo-dom="${escapeHtml(r.domain)}"` : ""}>${escapeHtml(r.transliteration || r.canonical_form || r.variant_key)}</b>
                <span class="badge ${r.change_kind === "major_shift" ? "mystery" : "category"}" style="margin-left:0.35rem">v${r.version_num} · ${escapeHtml(r.change_kind)}</span>
                <span class="badge independent">${escapeHtml(r.domain)}</span>
              </div>
              <span style="font-size:0.72rem;color:var(--muted)">${formatRelativeTime(r.archived_at)}</span>
            </div>
            <div style="font-size:0.78rem;color:#ffd866;margin:0.3rem 0"><b>What changed:</b> ${escapeHtml(r.change_summary)}</div>
            <div class="evo-diff-grid">
              <div class="evo-col evo-old">
                <div style="font-size:0.69rem;color:var(--muted);font-weight:700">PREVIOUS (v${r.version_num} · ${escapeHtml(r.created_at || "")})</div>
                <div style="font-weight:700;color:#ffb4a2">${escapeHtml(r.english_gloss)} <small>(${escapeHtml(r.category)})</small></div>
                <div style="font-size:0.74rem;color:#c9d6e8;margin-top:0.2rem">${escapeHtml(r.summary)}</div>
              </div>
              <div class="evo-col evo-new">
                <div style="font-size:0.69rem;color:var(--muted);font-weight:700">CURRENT</div>
                <div style="font-weight:700;color:#7ee787">${escapeHtml(r.current_gloss || "—")} <small>(${escapeHtml(r.current_category || "")})</small></div>
                <div style="font-size:0.74rem;color:#c9d6e8;margin-top:0.2rem">${escapeHtml(r.current_summary || "")}</div>
              </div>
            </div>
          </div>
        `).join("")}
      </div>
    ` : `<div class="empty-state">No evolved interpretations recorded yet! When you re-analyze a stale cluster after new manuscripts or synonyms arrive—and the facts or nuance actually evolve—the old interpretation will appear here side-by-side with the new one.</div>`;
    body.querySelectorAll("[data-evo-cid]").forEach(el => {
      el.addEventListener("click", () => jumpToDomainCluster(el.dataset.evoDom, Number(el.dataset.evoCid)));
    });
    return;
  }

  if (timelineSubTab === "compare") {
    const pinned = getPinnedItems();
    const defA = pinned[0] ? pinned[0].cluster_id : (selectedClusterId || "");
    const defB = pinned[1] ? pinned[1].cluster_id : "";
    body.innerHTML = `
      <div class="occ-card">
        <div style="font-size:0.84rem;font-weight:700;color:#fff;margin-bottom:0.35rem">⚖️ Side-by-Side Cluster Comparator — "Could these two be the same word?"</div>
        <div style="font-size:0.76rem;color:var(--muted);margin-bottom:0.55rem">
          Pin any two clusters using <b>📌 Pin</b> in the right drawer (even across Greek, Arabic &amp; Latin!), or enter two cluster IDs below to compare shared manuscripts, Ingredient Guild overlap, dates, and explicit synonyms.
        </div>
        <div style="display:flex;gap:0.45rem;flex-wrap:wrap;align-items:center">
          <input id="cmpIdA" placeholder="Cluster ID A" value="${escapeHtml(defA)}" style="width:150px" />
          <span style="color:var(--muted);font-weight:700">vs</span>
          <input id="cmpIdB" placeholder="Cluster ID B" value="${escapeHtml(defB)}" style="width:150px" />
          <button class="btn primary" id="runCmpBtn">⚖️ Compare</button>
          ${pinned.length >= 2 ? `<span style="font-size:0.73rem;color:var(--muted)">Pinned: <b>${escapeHtml(pinned[0].romanized)}</b> (#${pinned[0].cluster_id}) vs <b>${escapeHtml(pinned[1].romanized)}</b> (#${pinned[1].cluster_id})</span>` : ""}
        </div>
      </div>
      <div id="compareResultSlot"></div>
    `;
    document.getElementById("runCmpBtn").addEventListener("click", () => {
      const a = Number(document.getElementById("cmpIdA").value);
      const b = Number(document.getElementById("cmpIdB").value);
      if (!a || !b) return alert("Enter two valid cluster IDs (or pin 2 terms first!).");
      runClusterComparison(a, b);
    });
    if (defA && defB) runClusterComparison(Number(defA), Number(defB));
  }
}

async function runClusterComparison(cidA, cidB) {
  const slot = document.getElementById("compareResultSlot");
  if (!slot) return;
  const inA = document.getElementById("cmpIdA");
  const inB = document.getElementById("cmpIdB");
  if (inA) inA.value = cidA;
  if (inB) inB.value = cidB;
  slot.innerHTML = `<div class="empty-state">Comparing #${cidA} vs #${cidB}...</div>`;
  try {
    const res = await fetchJSON(`/api/compare-clusters?a=${cidA}&b=${cidB}`);
    const fmtSpan = (sp) => (sp && sp.min_ce != null) ? `${sp.min_ce < 0 ? Math.abs(sp.min_ce) + " BCE" : sp.min_ce + " CE"} – ${sp.max_ce < 0 ? Math.abs(sp.max_ce) + " BCE" : sp.max_ce + " CE"}` : "undated";
    const cardHtml = (x) => `
      <div class="occ-card" style="margin:0">
        <div style="display:flex;justify-content:space-between;align-items:baseline">
          <b style="color:#fff;font-size:1rem">${escapeHtml(x.romanized)}</b>
          <span class="badge independent">${escapeHtml(x.domain)}</span>
        </div>
        <div class="ar" style="font-size:1.1rem;color:#c9d6e8">${escapeHtml(x.canonical_form)} <span class="rasm-pill" style="font-size:0.75rem">${escapeHtml(x.variant_key)}</span></div>
        <div style="color:#7ee787;font-size:0.82rem;margin:0.3rem 0">${escapeHtml(x.english_gloss || x.wiktionary_gloss || "(not yet glossed)")}</div>
        <div style="font-size:0.74rem;color:var(--muted)">${x.doc_count} docs · ${x.total_occurrences} occs · ${fmtSpan(x.date_span_ce)} · dict: <b>${escapeHtml(x.dict_status)}</b></div>
        ${x.explicit_synonyms.length ? `<div style="margin-top:0.4rem;font-size:0.74rem"><b>Explicit synonyms:</b> ${x.explicit_synonyms.slice(0, 4).map(s => `${escapeHtml(s.language)}: ${escapeHtml(s.foreign_form)}`).join(" · ")}</div>` : ""}
      </div>
    `;
    slot.innerHTML = `
      <div class="digest-banner" style="margin-top:0.6rem">
        <b style="color:#58a6ff">Comparison Signals:</b>
        <ul style="margin:0.25rem 0 0 1.2rem;padding:0;font-size:0.8rem">
          ${(res.signals || []).map(s => `<li>${escapeHtml(s)}</li>`).join("")}
        </ul>
      </div>
      <div class="evo-diff-grid" style="margin-top:0.5rem">${cardHtml(res.a)}${cardHtml(res.b)}</div>
      <div class="section-title">Shared Ingredient Guild Neighbors (${res.shared_neighbors.length} · Jaccard ${res.guild_jaccard})</div>
      <div class="chips">${res.shared_neighbors.length ? res.shared_neighbors.map(n => `<span class="chip">${escapeHtml(n.english_gloss || n.romanized)}</span>`).join("") : `<span style="color:var(--muted);font-size:0.78rem">No shared guild neighbors.</span>`}</div>
      <div class="section-title">Shared Manuscripts (${res.shared_doc_count})</div>
      <div class="chips">${res.shared_docs.length ? res.shared_docs.map(d => `<span class="chip">${escapeHtml(d)}</span>`).join("") : `<span style="color:var(--muted);font-size:0.78rem">No shared manuscripts.</span>`}</div>
    `;
  } catch (err) {
    slot.innerHTML = `<div style="color:var(--red);padding:0.8rem">${escapeHtml(err.message)}</div>`;
  }
}
