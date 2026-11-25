"""One-Click Static Website Generator ("Publish to GitHub Pages").

Exports a completely self-contained, zero-backend HTML + JSON showcase (`index.html`, `site_data.json`)
displaying curated & verified discoveries, Full Translation Chains (Greek -> Syriac -> Arabic -> Genizah -> Latin),
interactive Silk-Road/Mediterranean Geographic SVG Map, Pharmacology Matrix, embedded base64 OCR handwriting crops,
and Gold-Standard Triage Metrics — ready to drop straight onto GitHub Pages or Zenodo!
"""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rediscover.core.pharmacology import compute_pharmacology_matrix
from rediscover.core.recipes import get_cross_dataset_bridges
from rediscover.core.spatiotemporal import compute_spatiotemporal_map
from rediscover.core.store import RediscoverStore
from rediscover.domains.classical_etymons import lookup_classical_etymons
from rediscover.domains.syriac.corpus import SyriacEtymonIndex
from rediscover.ocr.router import crop_image_bbox


STATIC_SHOWCASE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Rediscover — Open Historical Lexicon &amp; Transmission Showcase</title>
<style>
  :root { --bg:#0c1017; --panel:#131924; --alt:#192130; --border:#263145; --text:#e6edf5; --muted:#8b9bb4; --accent:#58a6ff; --gold:#e3b341; --green:#3fb950; --purple:#bc8cff; --orange:#f0883e; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font-family:'Inter','Segoe UI',system-ui,sans-serif; line-height:1.5; }
  header { background:var(--panel); border-bottom:1px solid var(--border); padding:1.25rem 1.8rem; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:1rem; }
  .brand { font-weight:800; font-size:1.3rem; }
  .brand span { color:var(--accent); font-weight:500; }
  .stats { display:flex; gap:1.1rem; flex-wrap:wrap; font-size:0.84rem; color:var(--muted); }
  .stats b { color:#fff; }
  main { max-width:1280px; margin:0 auto; padding:1.4rem 1.6rem 3rem; }
  .tabs { display:flex; gap:0.5rem; flex-wrap:wrap; margin-bottom:1.2rem; }
  .tab { background:var(--panel); border:1px solid var(--border); color:var(--text); padding:0.45rem 0.9rem; border-radius:8px; cursor:pointer; font-weight:600; font-size:0.85rem; }
  .tab.active { background:#1f6feb; border-color:#388bfd; color:#fff; }
  .controls { display:flex; gap:0.6rem; flex-wrap:wrap; margin-bottom:1rem; }
  input, select { background:var(--panel); border:1px solid var(--border); color:var(--text); padding:0.45rem 0.7rem; border-radius:7px; font-size:0.85rem; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(340px, 1fr)); gap:0.9rem; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:0.95rem 1.05rem; }
  .ar { font-family:'Amiri','Traditional Arabic','Segoe UI',serif; direction:rtl; font-size:1.15rem; }
  .badge { display:inline-block; padding:0.1rem 0.45rem; border-radius:99px; font-size:0.7rem; font-weight:600; background:#1d2b3a; color:#9cd1ff; margin-right:0.25rem; }
  .badge.gold { background:#573c06; color:#ffd866; }
  .badge.green { background:#153621; color:#7ee787; }
  .badge.purple { background:#331e4d; color:#d2a8ff; }
  .crop-img { max-height:54px; border-radius:5px; border:1px solid var(--border); margin-top:0.4rem; }
  table { width:100%; border-collapse:separate; border-spacing:4px; font-size:0.78rem; }
  th, td { padding:0.45rem; background:var(--panel); border-radius:6px; text-align:center; }
  th { color:var(--muted); }
  .note { background:#151d2b; border-left:3px solid var(--accent); padding:0.75rem 1rem; border-radius:6px; font-size:0.83rem; color:var(--muted); margin-bottom:1.1rem; }
</style>
</head>
<body>
<header>
  <div>
    <div class="brand">Rediscover <span>// Open Historical Lexicon Showcase</span></div>
    <div style="font-size:0.8rem;color:var(--muted)" id="subTitle">Loading static dataset...</div>
  </div>
  <div class="stats" id="statsBar"></div>
</header>
<main>
  <div class="note">
    <b>Epistemic Provenance Notice:</b> Primary witness strings, OpenITI/PGP/IIIF URIs, dotless <i>rasm</i> variants, and dictionary checks are deterministic outputs.
    AI-generated English glosses are explicitly marked <code>AI Hypothesis</code> unless badged <code>✓ Human Verified</code>. License: <b>CC-BY 4.0</b>.
  </div>
  <div class="tabs">
    <button class="tab active" data-t="lexicon">Discoveries &amp; Translation Chains</button>
    <button class="tab" data-t="map">Silk-Road &amp; Mediterranean Map</button>
    <button class="tab" data-t="pharma">Pharmacology Matrix</button>
    <button class="tab" data-t="bridges">Cross-Dataset Bridges</button>
  </div>
  <div id="viewRoot"></div>
</main>
<script>
let DATA = null;
let curTab = "lexicon";
const esc = s => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");

const COORDS = {
  "al-Andalus": [105, 195],
  "Maghrib & Sicily": [255, 225],
  "Egypt & Genizah": [425, 265],
  "Levant / Syria": [485, 215],
  "Iraq": [565, 235],
  "Yemen & Red Sea": [545, 365],
  "Persia & Central Asia": [725, 185],
};

function render() {
  const root = document.getElementById("viewRoot");
  if (curTab === "lexicon") {
    root.innerHTML = `
      <div class="controls">
        <input id="qBox" placeholder="Search English gloss, Greek, Syriac, or Arabic..." style="min-width:280px" />
        <select id="fStatus">
          <option value="">All entries</option>
          <option value="verified">✓ Human Verified Only</option>
          <option value="unattested">★ Not in Official Dictionaries</option>
          <option value="unrecorded_variant">★ Unrecorded Variants</option>
          <option value="dozy_only">Dozy Supplement Only</option>
          <option value="has_greek">Has Greek / Latin Etymon</option>
          <option value="has_crop">Has Handwritten OCR Crop</option>
        </select>
      </div>
      <div class="grid" id="cardsGrid"></div>
    `;
    const drawCards = () => {
      const q = (document.getElementById("qBox").value || "").toLowerCase();
      const fs = document.getElementById("fStatus").value;
      const list = DATA.entries.filter(e => {
        if (fs === "verified" && !e.human_verified) return false;
        if (fs === "unattested" && e.dict_status !== "unattested") return false;
        if (fs === "unrecorded_variant" && e.dict_status !== "unrecorded_variant") return false;
        if (fs === "dozy_only" && e.dict_status !== "dozy_only") return false;
        if (fs === "has_greek" && !(e.classical_etymons || []).length) return false;
        if (fs === "has_crop" && !e.crop_data_uri) return false;
        if (q) {
          const hay = [e.romanized, e.canonical_form, e.english_gloss, e.summary, ...(e.classical_etymons||[]).map(x=>x.greek_translit+" "+x.latin), ...(e.syriac_cognates||[]).map(x=>x.romanized)].join(" ").toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      document.getElementById("cardsGrid").innerHTML = list.slice(0, 120).map(e => `
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:0.5rem">
            <b style="font-size:1.02rem;color:#fff">${esc(e.romanized)}</b>
            <span class="ar" style="color:var(--orange)">${esc(e.canonical_form)}</span>
          </div>
          <div style="margin:0.35rem 0">
            ${e.human_verified ? `<span class="badge green">✓ Human Verified</span>` : (e.english_gloss ? `<span class="badge">AI Hypothesis</span>` : "")}
            ${e.dict_status === "unattested" ? `<span class="badge gold">★ Not in Dicts</span>` : ""}
            ${e.dict_status === "unrecorded_variant" ? `<span class="badge purple">★ Unrec. Variant</span>` : ""}
            ${e.dict_status === "dozy_only" ? `<span class="badge">Dozy Only</span>` : ""}
            <span class="badge">${e.doc_count} docs</span>
          </div>
          ${e.english_gloss ? `<div style="color:var(--green);font-weight:600;font-size:0.9rem;margin-bottom:0.3rem">${esc(e.english_gloss)}</div>` : ""}
          ${e.summary ? `<div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.4rem">${esc(e.summary.slice(0, 180))}</div>` : ""}
          ${(e.classical_etymons || []).length ? `<div style="font-size:0.78rem;margin:0.2rem 0"><b style="color:var(--accent)">Greek/Latin:</b> ${e.classical_etymons.map(g => `${esc(g.greek)} (<i>${esc(g.greek_translit)}</i>) → Lat. <i>${esc(g.latin)}</i>`).join(" · ")}</div>` : ""}
          ${(e.syriac_cognates || []).length ? `<div style="font-size:0.78rem;margin:0.2rem 0"><b style="color:var(--purple)">Syriac:</b> ${e.syriac_cognates.map(s => `${esc(s.romanized)} (<span class="ar" style="font-size:0.95rem">${esc(s.syriac)}</span>)`).join(" · ")}</div>` : ""}
          ${e.crop_data_uri ? `<div><img class="crop-img" src="${e.crop_data_uri}" alt="Wellcome manuscript crop" /></div>` : ""}
        </div>
      `).join("") || `<div style="color:var(--muted)">No entries match.</div>`;
    };
    document.getElementById("qBox").addEventListener("input", drawCards);
    document.getElementById("fStatus").addEventListener("change", drawCards);
    drawCards();
  } else if (curTab === "map") {
    const st = DATA.spatiotemporal;
    const regCounts = {};
    (st.cells || []).forEach(c => { regCounts[c.region] = (regCounts[c.region] || 0) + c.doc_count; });
    const maxR = Math.max(1, ...Object.values(regCounts));
    const routes = [["al-Andalus","Maghrib & Sicily"],["Maghrib & Sicily","Egypt & Genizah"],["Egypt & Genizah","Levant / Syria"],["Levant / Syria","Iraq"],["Egypt & Genizah","Yemen & Red Sea"],["Iraq","Persia & Central Asia"]];
    const lines = routes.map(([a,b]) => `<line x1="${COORDS[a][0]}" y1="${COORDS[a][1]}" x2="${COORDS[b][0]}" y2="${COORDS[b][1]}" stroke="#58a6ff55" stroke-width="2.5" stroke-dasharray="6,4"/>`).join("");
    const nodes = Object.entries(COORDS).map(([reg,[x,y]]) => {
      const cnt = regCounts[reg] || 0;
      const rad = 12 + Math.round((cnt / maxR) * 26);
      return `<g><circle cx="${x}" cy="${y}" r="${rad}" fill="#1f6feb88" stroke="#58a6ff" stroke-width="2"/><text x="${x}" y="${y+4}" text-anchor="middle" fill="#fff" font-size="11" font-weight="700">${cnt}</text><text x="${x}" y="${y+rad+15}" text-anchor="middle" fill="#c9d6e8" font-size="11" font-weight="600">${esc(reg)}</text></g>`;
    }).join("");
    root.innerHTML = `<div class="card"><h3 style="margin-top:0">Medieval Mediterranean &amp; Silk-Road Corpus Corridor</h3><svg viewBox="0 0 860 430" style="width:100%;max-height:440px;background:#090d14;border-radius:8px;border:1px solid var(--border)">${lines}${nodes}</svg></div>`;
  } else if (curTab === "pharma") {
    const pm = DATA.pharmacology;
    const cmap = {};
    pm.cells.forEach(c => { cmap[c.form + "|" + c.ailment] = c.count; });
    const head = `<tr><th>Dosage Form</th>${pm.ailments.map(a => `<th>${esc(a.name)}</th>`).join("")}</tr>`;
    const rows = pm.forms.map(f => `<tr><th style="text-align:left">${esc(f.name)}</th>${pm.ailments.map(a => {
      const v = cmap[f.name + "|" + a.name] || 0;
      const alpha = v ? (0.14 + 0.72 * Math.sqrt(v / pm.max_cell)).toFixed(2) : "0.02";
      return `<td style="background:rgba(63,185,80,${alpha})">${v || "·"}</td>`;
    }).join("")}</tr>`).join("");
    root.innerHTML = `<div class="card" style="overflow:auto"><h3 style="margin-top:0">Dosage Forms × Organ/Ailment Systems (${pm.passages_analyzed.toLocaleString()} passages)</h3><table><thead>${head}</thead><tbody>${rows}</tbody></table></div>`;
  } else if (curTab === "bridges") {
    root.innerHTML = `<div class="grid">${(DATA.bridges.bridges || []).slice(0, 40).map(b => `
      <div class="card">
        <div style="display:flex;justify-content:space-between"><b>${esc(b.romanized)}</b><span class="ar" style="color:var(--orange)">${esc(b.canonical_form)}</span></div>
        <div style="color:var(--green);font-size:0.86rem;margin:0.25rem 0">${esc(b.english_gloss || "Unanalyzed")}</div>
        <div>${(b.source_types || []).map(s => `<span class="badge">${esc(s)}</span>`).join("")} <span class="badge gold">${b.doc_count} docs</span></div>
      </div>`).join("")}</div>`;
  }
}

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    curTab = btn.dataset.t;
    document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b === btn));
    render();
  });
});

fetch("site_data.json").then(r => r.json()).then(d => {
  DATA = d;
  document.getElementById("subTitle").textContent = `Domain: ${d.domain} · Published ${d.generated_at.slice(0,10)} · ${d.entries.length} featured entries`;
  document.getElementById("statsBar").innerHTML = `<span>Docs: <b>${d.stats.documents}</b></span><span>Clean Clusters: <b>${d.stats.clusters_clean.toLocaleString()}</b></span><span>Dossiers: <b style="color:var(--green)">${d.stats.dossiers}</b></span><span>Gold Reviews: <b>${d.triage_metrics.total_reviewed}</b></span>`;
  render();
});
</script>
</body>
</html>
"""


def publish_static_showcase(
    store: RediscoverStore,
    out_dir: Path,
    domain: str = "arabic_premodern",
    syriac_index: SyriacEtymonIndex | None = None,
    max_entries: int = 250,
) -> dict[str, Any]:
    """Generate a self-contained static HTML+JSON showcase ready for GitHub Pages."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = store.summary_stats(domain=domain)
    triage_metrics = store.get_triage_metrics(domain=domain)

    # Prioritize human-verified, analyzed dossiers, OCR-cropped clusters, and top unattested gems
    all_clean = store.top_clusters(domain=domain, limit=2500, exclude_near_known=True, min_docs=2)
    ranked = sorted(
        all_clean,
        key=lambda c: (
            0 if c.get("human_verified") else 1,
            0 if c.get("english_gloss") else 1,
            0 if c.get("dict_status") in {"unattested", "unrecorded_variant"} else 1,
            -int(c["doc_count"]),
        ),
    )[:max_entries]

    entries: list[dict[str, Any]] = []
    for c in ranked:
        cid = int(c["cluster_id"])
        vforms = c.get("variant_forms") or {}
        forms_list = [c["canonical_form"]] + list(vforms.keys())[:3]
        syr_hits = (
            syriac_index.lookup_arabic_cognates(forms_list, max_results=2)
            if syriac_index and domain == "arabic_premodern"
            else []
        )
        grk_hits = (
            lookup_classical_etymons(forms_list, romanized=c["romanized"], max_results=2)
            if domain == "arabic_premodern"
            else []
        )
        # Embed tiny base64 PNG crop if this cluster has an OCR manuscript bbox!
        crop_uri = ""
        bbox_row = store.conn.execute(
            "SELECT occ_id, bbox_json FROM occurrences WHERE cluster_id = ? AND bbox_json IS NOT NULL AND bbox_json != '' LIMIT 1",
            (cid,),
        ).fetchone()
        if bbox_row:
            info = store.get_occurrence_bbox(int(bbox_row["occ_id"]))
            if info and info.get("image_path") and info.get("bbox"):
                png = crop_image_bbox(info["image_path"], info["bbox"])
                if png:
                    crop_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")

        dos = store.get_dossier(cid)
        entries.append(
            {
                "cluster_id": cid,
                "canonical_form": c["canonical_form"],
                "romanized": c["romanized"],
                "variant_key": c["variant_key"],
                "doc_count": int(c["doc_count"]),
                "dict_status": c.get("dict_status") or "unchecked",
                "english_gloss": (dos or {}).get("english_gloss") or "",
                "summary": (dos or {}).get("summary") or "",
                "category": (dos or {}).get("category") or "",
                "human_verified": bool((dos or {}).get("human_verified")),
                "classical_etymons": grk_hits,
                "syriac_cognates": [{"syriac": h["syriac"], "romanized": h["romanized"]} for h in syr_hits],
                "crop_data_uri": crop_uri,
            }
        )

    site_payload = {
        "domain": domain,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stats": stats,
        "triage_metrics": triage_metrics,
        "entries": entries,
        "spatiotemporal": compute_spatiotemporal_map(store, domain=domain),
        "pharmacology": compute_pharmacology_matrix(store, domain=domain, max_passages=6000),
        "bridges": get_cross_dataset_bridges(store, domain=domain, limit=50),
    }
    (out_dir / "site_data.json").write_text(json.dumps(site_payload, ensure_ascii=False), encoding="utf-8")
    (out_dir / "index.html").write_text(STATIC_SHOWCASE_HTML, encoding="utf-8")
    return {
        "out_dir": str(out_dir.resolve()),
        "entries_published": len(entries),
        "files": ["index.html", "site_data.json"],
        "summary": f"Published static GitHub Pages showcase ({len(entries)} entries) -> {out_dir}",
    }
