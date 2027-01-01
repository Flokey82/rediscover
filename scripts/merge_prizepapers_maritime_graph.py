#!/usr/bin/env python3
"""Merge per-ship Prize Papers Layer 2 English enrichment (`docs_en.jsonl` / `maritime_graph.json`)
into a unified cross-ship Fleet Maritime Graph (`JSON` + `GraphML`) & `CROSS_SHIP_DISCOVERIES.md`.

Strictly read-only over `data/exports/prizepapers_*/enrichment_en/` and writes cleanly to
`data/exports/prizepapers_fleet_graph/`. Distinguishes true cross-ship bridges (entities appearing
in >= 2 distinct captured ship dossiers) from single-ship mentions, separating maritime merchants,
captains & privateers from Admiralty court officials.

Usage:
  .venv\\Scripts\\python.exe scripts/merge_prizepapers_maritime_graph.py
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_esc

ROOT = Path(__file__).resolve().parents[1]
EXPORTS_DIR = ROOT / "data/exports"
OUT_DIR = EXPORTS_DIR / "prizepapers_fleet_graph"

SHIP_STOP = {
    "", "unknown", "the ship", "ship", "vessel", "the vessel", "boat", "sloop", "brig", "snow",
    "frigate", "privateer", "man of war", "men of war", "english privateer", "french privateer",
    "dutch ship", "french ship", "english ship", "spanish ship", "packet", "schooner",
}

ACTOR_STOP = {
    "", "unknown", "n/a", "none", "unnamed", "the captain", "the master", "the owner", "the merchant",
    "king of great britain", "king of france", "king of spain", "george ii", "george iii", "louis xv",
    "high court of admiralty", "his majesty", "lords commissioners", "notary public",
}

COURT_ROLES = {"official", "notary", "judge", "registrar", "proctor", "advocate", "commissioner", "translator", "interpreter"}


def _norm_ship(name: str) -> str:
    s = " ".join((name or "").lower().split()).strip(" .,'\"()[]")
    # Remove leading vessel type & definite articles repeatedly
    for _ in range(3):
        s = re.sub(
            r"^(?:the|de|het|la|le|les|l'|het schip|ship|vessel|brigantine|brig|sloop|snow|schooner|"
            r"barque|bark|ketch|pink|dogger|frigate|privateer|galiot|galliot|polacre|tartane|hoy|"
            r"flyboat|packet|hms|h\.m\.s\.|his majesty'?s ship|private ship of war|captor)\s+",
            "",
            s,
        ).strip(" .,'\"()[]")
    # Remove trailing 'of <port>' or parentheticals for canonical grouping
    s = re.sub(r"\s*\([^)]*\)\s*", " ", s).strip()
    s = re.sub(r"\s+of\s+[a-z\s]+$", "", s).strip()
    # Common Dutch/German/French spelling unification
    s = s.replace("juffrow", "juffrouw").replace("eendraght", "eendragt").replace("vrouw", "vrouw")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    if len(s) < 3 or s in SHIP_STOP or "unnamed" in s or "illegible" in s or s.startswith("unknown"):
        return ""
    return s


def _norm_actor(name: str) -> str:
    s = " ".join((name or "").lower().split()).strip(" .,'\"()[]")
    s = re.sub(r"\s*\([^)]*\)\s*", " ", s).strip()
    s = re.sub(r"^(?:captain|capt\.?|master|mr\.?|mrs\.?|monsieur|m\.|sieur|sr\.?|don|herr|heer|dr\.?|sir|hon\.?|messrs\.?|widow)\s+", "", s).strip()
    s = re.sub(r"[^a-z0-9&\s]+", " ", s)
    s = " ".join(s.split())
    if len(s) < 4 or " " not in s or s in ACTOR_STOP or "unnamed" in s or "illegible" in s or s.startswith("unknown"):
        return ""
    return s


def _norm_port(name: str) -> str:
    s = " ".join((name or "").lower().split()).strip(" .,'\"()[]")
    s = re.sub(r"\s*\([^)]*\)\s*", " ", s).strip()
    aliases = {
        "st domingue": "saint-domingue",
        "saint domingue": "saint-domingue",
        "st. domingue": "saint-domingue",
        "santo domingo": "saint-domingue",
        "cap francois": "cap-francais",
        "cap français": "cap-francais",
        "cape francois": "cap-francais",
        "leogane": "leogane",
        "léogâne": "leogane",
        "port au prince": "port-au-prince",
        "st eustatius": "sint eustatius",
        "st. eustatius": "sint eustatius",
        "curacao": "curacao",
        "curaçao": "curacao",
        "bourdeaux": "bordeaux",
        "rotterdam": "rotterdam",
        "hamburgh": "hamburg",
        "cadiz": "cadiz",
        "cádiz": "cadiz",
        "londres": "london",
        "gottenburg": "gothenburg",
        "dunkirk": "dunkirk",
        "dunkerque": "dunkirk",
        "flushing": "vlissingen",
        "ostend": "ostend",
        "ostende": "ostend",
    }
    s = aliases.get(s, s)
    s = re.sub(r"[^a-z0-9\-\s]+", "", s).strip()
    return s if len(s) >= 3 else ""


def _bundle_from_dir(dname: str) -> str:
    m = re.match(r"^prizepapers_hca_(\d+)_(\d+)_(.+)$", dname.lower())
    if m:
        return f"HCA {m.group(1)}/{m.group(2)}/{m.group(3).upper()}"
    return dname


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ship_dirs = sorted(
        p for p in EXPORTS_DIR.iterdir()
        if p.is_dir() and p.name.startswith("prizepapers_") and (p / "enrichment_en" / "docs_en.jsonl").exists()
    )

    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    ship_labels: dict[str, Counter] = defaultdict(Counter)
    actor_labels: dict[str, Counter] = defaultdict(Counter)
    actor_roles: dict[str, Counter] = defaultdict(Counter)
    actor_places: dict[str, Counter] = defaultdict(Counter)
    port_labels: dict[str, Counter] = defaultdict(Counter)
    cargo_counts: Counter = Counter()
    cargo_bundles: dict[str, set[str]] = defaultdict(set)

    # Track bundles per canonical entity
    entity_bundles: dict[str, set[str]] = defaultdict(set)
    entity_mentions: Counter = Counter()
    port_pair_bundles: dict[tuple[str, str], set[str]] = defaultdict(set)

    total_docs = 0
    bundles_included = []

    for sdir in ship_dirs:
        bundle = _bundle_from_dir(sdir.name)
        docs_fp = sdir / "enrichment_en" / "docs_en.jsonl"
        doc_count = 0
        for line in docs_fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            doc_count += 1
            total_docs += 1

            doc_ships: set[str] = set()
            for raw_s in (rec.get("ships") or []):
                ns = _norm_ship(str(raw_s))
                if not ns:
                    continue
                nid = f"ship:{ns}"
                ship_labels[nid][str(raw_s).strip()] += 1
                entity_bundles[nid].add(bundle)
                entity_mentions[nid] += 1
                doc_ships.add(nid)

            doc_ports: set[str] = set()
            for raw_p in (rec.get("ports") or []):
                np_ = _norm_port(str(raw_p))
                if not np_:
                    continue
                nid = f"port:{np_}"
                port_labels[nid][str(raw_p).strip()] += 1
                entity_bundles[nid].add(bundle)
                entity_mentions[nid] += 1
                doc_ports.add(nid)

            doc_actors: set[str] = set()
            for a in (rec.get("actors") or []):
                if not isinstance(a, dict):
                    continue
                raw_a = str(a.get("name") or "").strip()
                na = _norm_actor(raw_a)
                if not na:
                    continue
                nid = f"actor:{na}"
                actor_labels[nid][raw_a] += 1
                role = str(a.get("role") or "").strip().lower()
                if role:
                    actor_roles[nid][role] += 1
                pl = str(a.get("place") or "").strip()
                if pl:
                    actor_places[nid][pl] += 1
                entity_bundles[nid].add(bundle)
                entity_mentions[nid] += 1
                doc_actors.add(nid)

            for cg in (rec.get("cargoes") or []):
                if not isinstance(cg, dict):
                    continue
                item = " ".join(str(cg.get("item") or "").lower().split()).strip(" .,;")
                if len(item) >= 3:
                    cargo_counts[item] += 1
                    cargo_bundles[item].add(bundle)

            # Build co-occurrence edges within each document (capped per doc to keep graph clean)
            a_list = sorted(doc_actors)[:12]
            s_list = sorted(doc_ships)[:8]
            p_list = sorted(doc_ports)[:8]
            for a_id in a_list:
                for s_id in s_list:
                    ek = (a_id, s_id, "actor_ship")
                    e = edges.setdefault(ek, {"source": a_id, "target": s_id, "rel": "actor_ship", "weight": 0, "bundles": set()})
                    e["weight"] += 1
                    e["bundles"].add(bundle)
                for p_id in p_list:
                    ek = (a_id, p_id, "actor_port")
                    e = edges.setdefault(ek, {"source": a_id, "target": p_id, "rel": "actor_port", "weight": 0, "bundles": set()})
                    e["weight"] += 1
                    e["bundles"].add(bundle)
            for s_id in s_list:
                for p_id in p_list:
                    ek = (s_id, p_id, "ship_port")
                    e = edges.setdefault(ek, {"source": s_id, "target": p_id, "rel": "ship_port", "weight": 0, "bundles": set()})
                    e["weight"] += 1
                    e["bundles"].add(bundle)
            for i in range(len(p_list)):
                for j in range(i + 1, len(p_list)):
                    port_pair_bundles[(p_list[i], p_list[j])].add(bundle)

        if doc_count > 0:
            bundles_included.append({"bundle": bundle, "dir": sdir.name, "n_docs": doc_count})

    # Assemble nodes
    for nid, bset in entity_bundles.items():
        ntype = nid.split(":", 1)[0]
        if ntype == "ship":
            lbl = ship_labels[nid].most_common(1)[0][0]
            roles = []
            places = []
        elif ntype == "actor":
            lbl = actor_labels[nid].most_common(1)[0][0]
            roles = [r for r, _ in actor_roles[nid].most_common(4)]
            places = [p for p, _ in actor_places[nid].most_common(3)]
        else:
            lbl = port_labels[nid].most_common(1)[0][0]
            roles = []
            places = []
        nodes[nid] = {
            "id": nid,
            "type": ntype,
            "label": lbl,
            "mentions": int(entity_mentions[nid]),
            "n_bundles": len(bset),
            "bundles": sorted(bset),
            "roles": roles,
            "places": places,
        }

    # Cross-ship bridges (n_bundles >= 2)
    cross_ships = sorted(
        (n for n in nodes.values() if n["type"] == "ship" and n["n_bundles"] >= 2),
        key=lambda x: (-x["n_bundles"], -x["mentions"]),
    )
    cross_actors_maritime = sorted(
        (
            n for n in nodes.values()
            if n["type"] == "actor"
            and n["n_bundles"] >= 2
            and not (n["roles"] and set(n["roles"]).issubset(COURT_ROLES))
        ),
        key=lambda x: (-x["n_bundles"], -x["mentions"]),
    )
    cross_actors_court = sorted(
        (
            n for n in nodes.values()
            if n["type"] == "actor"
            and n["n_bundles"] >= 2
            and (n["roles"] and set(n["roles"]).issubset(COURT_ROLES))
        ),
        key=lambda x: (-x["n_bundles"], -x["mentions"]),
    )
    cross_ports = sorted(
        (n for n in nodes.values() if n["type"] == "port" and n["n_bundles"] >= 2),
        key=lambda x: (-x["n_bundles"], -x["mentions"]),
    )
    top_corridors = sorted(
        ((port_labels[p1].most_common(1)[0][0], port_labels[p2].most_common(1)[0][0], len(bs), sorted(bs)) for (p1, p2), bs in port_pair_bundles.items() if len(bs) >= 3),
        key=lambda x: (-x[2], x[0], x[1]),
    )

    edges_out = [
        {
            "source": e["source"],
            "target": e["target"],
            "rel": e["rel"],
            "weight": e["weight"],
            "n_bundles": len(e["bundles"]),
            "bundles": sorted(e["bundles"]),
        }
        for e in edges.values()
    ]

    graph_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "human_verified": False,
        "n_ship_dossiers": len(bundles_included),
        "n_docs_merged": total_docs,
        "n_nodes": len(nodes),
        "n_edges": len(edges_out),
        "n_cross_ship_vessels": len(cross_ships),
        "n_cross_ship_maritime_actors": len(cross_actors_maritime),
        "n_cross_ship_court_actors": len(cross_actors_court),
        "n_cross_ship_ports": len(cross_ports),
        "dossiers": bundles_included,
        "nodes": list(nodes.values()),
        "edges": edges_out,
    }
    (OUT_DIR / "prizepapers_fleet_graph.json").write_text(
        json.dumps(graph_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Export clean GraphML of the cross-ship core (n_bundles >= 2 or high-weight edges) for Gephi/Cytoscape
    core_ids = {n["id"] for n in nodes.values() if n["n_bundles"] >= 2}
    gml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="d0" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="d1" for="node" attr.name="type" attr.type="string"/>',
        '  <key id="d2" for="node" attr.name="n_bundles" attr.type="int"/>',
        '  <key id="d3" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="d4" for="edge" attr.name="rel" attr.type="string"/>',
        '  <key id="d5" for="edge" attr.name="weight" attr.type="int"/>',
        '  <key id="d6" for="edge" attr.name="n_bundles" attr.type="int"/>',
        '  <graph id="PrizePapersFleetCore" edgedefault="undirected">',
    ]
    for nid in sorted(core_ids):
        n = nodes[nid]
        gml.append(
            f'    <node id="{xml_esc(nid)}">'
            f'<data key="d0">{xml_esc(n["label"])}</data>'
            f'<data key="d1">{xml_esc(n["type"])}</data>'
            f'<data key="d2">{n["n_bundles"]}</data>'
            f'<data key="d3">{n["mentions"]}</data></node>'
        )
    eidx = 0
    for e in edges_out:
        if e["source"] in core_ids and e["target"] in core_ids:
            gml.append(
                f'    <edge id="e{eidx}" source="{xml_esc(e["source"])}" target="{xml_esc(e["target"])}">'
                f'<data key="d4">{xml_esc(e["rel"])}</data>'
                f'<data key="d5">{e["weight"]}</data>'
                f'<data key="d6">{e["n_bundles"]}</data></edge>'
            )
            eidx += 1
    gml.append("  </graph>\n</graphml>\n")
    (OUT_DIR / "prizepapers_fleet_core.graphml").write_text("\n".join(gml), encoding="utf-8")

    # Build readable CROSS_SHIP_DISCOVERIES.md
    md = [
        "# Prize Papers Unified Fleet Maritime Graph — Cross-Ship Discoveries\n",
        f"- **Generated:** `{graph_payload['generated_at']}` · **Ship Dossiers Merged:** `{len(bundles_included)}` · **Documents:** `{total_docs:,}`",
        f"- **Total Entities:** `{len(nodes):,}` nodes · `{len(edges_out):,}` edges",
        f"- **Cross-Ship Bridges (`≥ 2` distinct ship dossiers):** **`{len(cross_ships)}` vessels** · **`{len(cross_actors_maritime)}` maritime actors (merchants/captains/privateers)** · **`{len(cross_actors_court)}` court/notarial officials** · **`{len(cross_ports)}` ports**\n",
        "## 1. Ships Mentioned Across Multiple Captured Ship Dossiers (Co-Mentions, Privateers & Repeat Vessels)\n",
        "| Ship | Dossiers | Mentions | Bundles |",
        "|---|---:|---:|---|",
    ]
    for s in cross_ships[:40]:
        md.append(f"| **{s['label']}** | {s['n_bundles']} | {s['mentions']} | `{'`, `'.join(s['bundles'][:8])}` |")

    md += [
        "\n## 2. Merchants, Captains, Privateers & Shippers Appearing Across Multiple Ships\n",
        "| Actor | Roles | Dossiers | Mentions | Places | Bundles |",
        "|---|---|---:|---:|---|---|",
    ]
    for a in cross_actors_maritime[:40]:
        md.append(
            f"| **{a['label']}** | {', '.join(a['roles'][:3]) or '—'} | {a['n_bundles']} | {a['mentions']} | "
            f"{', '.join(a['places'][:2]) or '—'} | `{'`, `'.join(a['bundles'][:6])}` |"
        )

    md += [
        "\n## 3. Top Maritime Port Corridors (Port Pairs Co-Occurring Across Dossiers)\n",
        "| Port A | Port B | Shared Dossiers |",
        "|---|---|---:|",
    ]
    for p1, p2, nb, _ in top_corridors[:25]:
        md.append(f"| {p1} | {p2} | {nb} |")

    md += [
        "\n## 4. Top Admiralty Court Officials & Notaries Linking Cases\n",
        "| Official | Roles | Dossiers | Mentions |",
        "|---|---|---:|---:|",
    ]
    for a in cross_actors_court[:20]:
        md.append(f"| {a['label']} | {', '.join(a['roles'][:3])} | {a['n_bundles']} | {a['mentions']} |")

    (OUT_DIR / "CROSS_SHIP_DISCOVERIES.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[MERGED FLEET GRAPH] {len(bundles_included)} ships | {total_docs:,} docs | {len(nodes):,} nodes | {len(edges_out):,} edges ({time.time() - t0:.1f}s)")
    print(f"  Cross-ship vessels (>=2 dossiers):          {len(cross_ships)}")
    print(f"  Cross-ship maritime actors (>=2 dossiers):  {len(cross_actors_maritime)}")
    print(f"  Cross-ship court officials (>=2 dossiers):  {len(cross_actors_court)}")
    print(f"  Cross-ship ports (>=2 dossiers):            {len(cross_ports)}")
    print("\n--- TOP 15 CROSS-SHIP VESSELS ---")
    for s in cross_ships[:15]:
        print(f"  [{s['n_bundles']:2d} ships | {s['mentions']:3d}m] {s['label']:30s} -> {', '.join(s['bundles'][:6])}")
    print("\n--- TOP 15 CROSS-SHIP MARITIME ACTORS (Merchants / Captains / Privateers) ---")
    for a in cross_actors_maritime[:15]:
        print(f"  [{a['n_bundles']:2d} ships | {a['mentions']:3d}m] {a['label']:28s} ({', '.join(a['roles'][:2])}) -> {', '.join(a['bundles'][:5])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
