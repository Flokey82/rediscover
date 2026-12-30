#!/usr/bin/env python3
"""English-only Layer 2 Translation, Intelligence Digest & Maritime Graph Exporter for Prize Papers Ship Dossiers.

Explicitly English-only (skipping German pass per user preference for maritime/privateering audience).
Strictly preserves Layer 1 vs. Layer 2 separation (`human_verified: false`, full model attribution).

Outputs under `data/exports/prizepapers_<slug>/enrichment_en/`:
  - `docs_en.jsonl` (per-document structured JSON + full English translation/modernization)
  - `ENGLISH_EDITION.md` (clean complete readable English edition of every document in the ship bundle)
  - `DISCOVERY_DIGEST_EN.md` (maritime intelligence brief, cargo shippers, capture drama & key quotes)
  - `maritime_graph.json` & `maritime_graph.graphml` (Actors x Ships x Ports x Cargoes network)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_esc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.core.llm_provider import (
    DEFAULT_OPENROUTER_MODEL,
    UsageTracker,
    chat_completion_json,
    default_model_for_provider,
)

SYS_MARITIME_EN = (
    "You are an expert maritime historian specializing in 18th-century Prize Courts (High Court of Admiralty, "
    "War of the Austrian Succession / Pirate & Privateering Era, 1739-1748). You are reading Layer 1 machine HTR "
    "transcriptions of captured ship papers in 18th-century German, Dutch, French, Spanish, Latin, and English.\n"
    "STRICT SCIENTIFIC RIGOR RULES:\n"
    "1. FULL FAITHFUL ENGLISH TRANSLATION / MODERNIZATION: Translate German, Dutch, French, Spanish, or Latin "
    "passages faithfully into clear, fluent Modern English. For 18th-century English Admiralty examinations, "
    "produce a clean, readable modernized English text fixing obvious HTR character slips ONLY where context is "
    "unambiguous, and mark genuinely illegible words as `[illegible]` — NEVER invent facts, dates, or names, "
    "and NEVER modernize 'United Provinces' / 'States of Holland' into 'United States' (this is 1739-1748)!\n"
    "2. COVER EVERY PAGE & CARGO ITEM: Do not skip bills of lading, bale marks, witnesses, privateers, or dates. "
    "HISTORICAL CURRENCY & WEIGHT GLOSSARY: In 18th-c. French/Caribbean accounts, `lt.` / `tt` / `#` = livres tournois "
    "(French currency, NEVER liters!), `s.` / `sols` = sous (20 per livre), `d.` = deniers (12 per sou), `bques` = barriques "
    "(hogsheads/casks), `lb` / `#` next to goods = livres weight (pounds); in Dutch accounts `fl.` = gulden/florins, `st.` = stuivers; "
    "in British accounts `£ / s / d` = pounds/shillings/pence.\n"
    "3. EXTRACT STRUCTURED MARITIME ENTITIES: Extract exact `actors` (people/firms with roles), `ships`, `ports` "
    "(origin/destination/capture port), and `cargoes` (commodity + quantity/bale marks + shipper/consignee).\n"
    "4. Return ONLY one valid JSON object matching this exact schema (no markdown fences):\n"
    "{\n"
    '  "original_languages": ["German", "English"],\n'
    '  "doc_category": "attestation|examination|cargo_manifest|bill_of_lading|account_invoice|letter|docket|abstract",\n'
    '  "date_mentioned": "string or empty",\n'
    '  "summary_en": "2-4 sentence factual executive summary",\n'
    '  "english_translation": "Complete, faithful, readable Modern English translation/rendering of the document",\n'
    '  "actors": [{"name": "string", "role": "captain|merchant|owner|consul|notary|sailor|privateer|consignee|official", "place": "string"}],\n'
    '  "ships": ["string"],\n'
    '  "ports": ["string"],\n'
    '  "cargoes": [{"item": "string", "qty_or_marks": "string", "shipper": "string", "destination": "string"}],\n'
    '  "drama_score": 1,\n'
    '  "notable_quote_en": "Most vivid or revealing single sentence translated into English"\n'
    "}"
)


def _slugify(bundle: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", bundle.lower()).strip("_")


def _call_llm(
    provider: str,
    model: str,
    user_prompt: str,
    tracker: UsageTracker,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    return chat_completion_json(
        provider=provider,
        model=model,
        system_prompt=SYS_MARITIME_EN,
        user_prompt=user_prompt,
        required_any_keys=("summary_en", "english_translation"),
        max_tokens=max_tokens,
        temperature=0.15,
        disable_thinking=True,
        timeout=200,
        max_retries=4,
        tracker=tracker,
    )


def _chunk_pages(pages: list[dict[str, Any]], max_chars: int = 6500) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for pg in pages:
        txt = (pg.get("text") or "").strip()
        if not txt:
            continue
        if cur and (cur_len + len(txt) > max_chars):
            chunks.append(cur)
            cur = [pg]
            cur_len = len(txt)
        else:
            cur.append(pg)
            cur_len += len(txt)
    if cur:
        chunks.append(cur)
    return chunks


def _export_graph(records: list[dict[str, Any]], out_dir: Path, bundle: str) -> dict[str, int]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: Counter[tuple[str, str, str]] = Counter()

    def _add_node(label: str, ntype: str) -> str:
        clean = " ".join(str(label or "").split()).strip(" ,.;:")
        if len(clean) < 2:
            return ""
        nid = f"{ntype}:{clean.lower()}"
        if nid not in nodes:
            nodes[nid] = {"id": nid, "label": clean, "type": ntype, "mentions": 0}
        nodes[nid]["mentions"] += 1
        return nid

    for rec in records:
        ships = [_add_node(s, "ship") for s in (rec.get("ships") or [])]
        ships = [x for x in ships if x]
        ports = [_add_node(p, "port") for p in (rec.get("ports") or [])]
        ports = [x for x in ports if x]
        actors = []
        for a in (rec.get("actors") or []):
            if not isinstance(a, dict):
                continue
            aid = _add_node(a.get("name", ""), "actor")
            if aid:
                actors.append(aid)
                if a.get("place"):
                    pid = _add_node(a["place"], "port")
                    if pid:
                        edges[(aid, pid, "based_in")] += 1
                for sid in ships:
                    edges[(aid, sid, a.get("role") or "associated_with")] += 1
        for i in range(len(actors)):
            for j in range(i + 1, min(len(actors), i + 6)):
                edges[(actors[i], actors[j], "co_mentioned")] += 1
        for sid in ships:
            for pid in ports:
                edges[(sid, pid, "voyage_port")] += 1

    graph_json = {
        "bundle": bundle,
        "human_verified": False,
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "nodes": list(nodes.values()),
        "edges": [{"source": u, "target": v, "relation": rel, "weight": w} for (u, v, rel), w in edges.items()],
    }
    (out_dir / "maritime_graph.json").write_text(json.dumps(graph_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # GraphML export
    gml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="label" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="type" for="node" attr.name="type" attr.type="string"/>',
        '  <key id="mentions" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="relation" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="weight" for="edge" attr.name="weight" attr.type="int"/>',
        f'  <graph id="{xml_esc(_slugify(bundle))}" edgedefault="undirected">',
    ]
    for nid, nd in nodes.items():
        gml.append(f'    <node id="{xml_esc(nid)}"><data key="label">{xml_esc(nd["label"])}</data><data key="type">{xml_esc(nd["type"])}</data><data key="mentions">{nd["mentions"]}</data></node>')
    for idx_e, ((u, v, rel), w) in enumerate(edges.items()):
        gml.append(f'    <edge id="e{idx_e}" source="{xml_esc(u)}" target="{xml_esc(v)}"><data key="relation">{xml_esc(rel)}</data><data key="weight">{w}</data></edge>')
    gml.append("  </graph>\n</graphml>")
    (out_dir / "maritime_graph.graphml").write_text("\n".join(gml) + "\n", encoding="utf-8")
    return {"n_nodes": len(nodes), "n_edges": len(edges)}


def translate_one_bundle(
    bundle: str,
    *,
    provider: str,
    model: str,
    workers: int,
    tracker: UsageTracker,
) -> dict[str, Any]:
    t0 = time.time()
    slug = _slugify(bundle)
    exp_dir = ROOT / f"data/exports/prizepapers_{slug}"
    out_dir = exp_dir / "enrichment_en"
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = [json.loads(x) for x in (exp_dir / "pages_ocr.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pages:
        by_doc[p["doc_id"]].append(p)
    for doc_id in by_doc:
        by_doc[doc_id].sort(key=lambda r: int(r["page_num"]))

    # Build chunked work queue (preserves full text of multi-page abstracts without truncation!)
    work: list[dict[str, Any]] = []
    for doc_id in sorted(by_doc.keys()):
        dpages = by_doc[doc_id]
        chunks = _chunk_pages(dpages, max_chars=3600)
        for c_idx, ch in enumerate(chunks):
            p_nums = [int(x["page_num"]) for x in ch]
            chunk_id = f"{doc_id}__c{c_idx + 1}"
            text_blob = "\n\n".join(
                f"--- Page {int(x['page_num'])} (rot={x.get('applied_rotation_deg', 0)}°, conf={x.get('median_conf', 0):.3f}) ---\n{x['text']}"
                for x in ch
            )
            work.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "chunk_idx": c_idx + 1,
                "n_chunks": len(chunks),
                "page_nums": p_nums,
                "ref_number": ch[0]["ref_number"],
                "title": ch[0]["title"],
                "date": ch[0].get("date", ""),
                "languages_raw": ch[0].get("languages_raw", ""),
                "text_blob": text_blob,
            })

    jsonl_out = out_dir / "docs_en.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if jsonl_out.exists():
        for line in jsonl_out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    done_map[rec["chunk_id"]] = rec
                except Exception:
                    pass

    todo = [w for w in work if w["chunk_id"] not in done_map]
    print(
        f"[EN TRANSLATION | {provider}] Bundle '{bundle}' | {len(by_doc)} docs -> {len(work)} chunks "
        f"(done={len(done_map)}, todo={len(todo)}) | model={model} | workers={workers}",
        flush=True,
    )

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            f"Prize Papers Reference: {item['ref_number']}\n"
            f"Catalog Title: {item['title']}\n"
            f"Date: {item['date']} | Languages: {item['languages_raw']} | Pages: {item['page_nums']} (Part {item['chunk_idx']}/{item['n_chunks']})\n\n"
            f"RAW LAYER-1 DIPLOMATIC HTR TEXT:\n{item['text_blob']}"
        )
        res = _call_llm(provider, model, prompt, tracker=tracker)
        return {
            "chunk_id": item["chunk_id"],
            "doc_id": item["doc_id"],
            "chunk_idx": item["chunk_idx"],
            "n_chunks": item["n_chunks"],
            "page_nums": item["page_nums"],
            "ref_number": item["ref_number"],
            "title": item["title"],
            "date": item["date"],
            "languages_raw": item["languages_raw"],
            "provider_used": provider,
            "model_used": model,
            "human_verified": False,
            **res,
        }

    if todo:
        fail_fp = out_dir / "failed_en.jsonl"
        max_in_flight = max(2, workers * 2)
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        try:
            with jsonl_out.open("a", encoding="utf-8") as fh:
                it = iter(todo)
                in_flight: dict[concurrent.futures.Future, dict[str, Any]] = {}
                for _ in range(min(max_in_flight, len(todo))):
                    it0 = next(it, None)
                    if it0 is not None:
                        in_flight[ex.submit(_run_one, it0)] = it0
                n_ok = 0
                n_fail = 0
                while in_flight:
                    done_set, _ = concurrent.futures.wait(
                        in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_set:
                        item = in_flight.pop(fut)
                        nxt = next(it, None)
                        if nxt is not None:
                            in_flight[ex.submit(_run_one, nxt)] = nxt
                        try:
                            rec = fut.result()
                        except Exception as exc:
                            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                                ex.shutdown(wait=False, cancel_futures=True)
                                raise
                            n_fail += 1
                            with fail_fp.open("a", encoding="utf-8") as ff:
                                ff.write(json.dumps({"chunk_id": item["chunk_id"], "error": str(exc)[:400]}) + "\n")
                            print(f"  [EN ERR #{n_fail}] {item['chunk_id']}: {str(exc)[:140]}", flush=True)
                            continue
                        done_map[rec["chunk_id"]] = rec
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        n_ok += 1
                        if n_ok % 5 == 0 or (n_ok + n_fail) == len(todo) or workers <= 2:
                            print(
                                f"  [EN {n_ok:3d}/{len(todo):3d} | ${tracker.total_cost_usd:.2f}] {rec['ref_number']:22s} p{rec['page_nums']} | "
                                f"drama={rec.get('drama_score', 0)} | {str(rec.get('summary_en', ''))[:60]}",
                                flush=True,
                            )
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    ordered = [done_map[w["chunk_id"]] for w in work if w["chunk_id"] in done_map]
    graph_stats = _export_graph(ordered, out_dir, bundle)

    def _clamp_drama(val: Any) -> int:
        try:
            return max(1, min(5, int(round(float(val)))))
        except Exception:
            return 1

    def _fmt_pages(pnums: list[int] | None) -> str:
        if not pnums:
            return ""
        if len(pnums) == 1:
            return f"p. {pnums[0]}"
        return f"pp. {min(pnums)}–{max(pnums)}"

    # 1. Complete Readable English Edition
    ed_md = [
        f"# Prize Papers Ship Dossier `{bundle}` — English Edition (Layer 2)\n",
        f"- **Documents:** `{len(by_doc)}` (`{len(ordered)}` translated sections) · **Provider/Model:** `{provider}` / `{model}` (`human_verified: false`, English-only pass)",
        "- **Provenance:** Strictly separated from Layer 1 diplomatic HTR (`pages_ocr.jsonl`). Original scans © The National Archives, London.\n",
    ]
    for rec in ordered:
        part_tag = f" (Part {rec['chunk_idx']}/{rec['n_chunks']})" if rec["n_chunks"] > 1 else ""
        ed_md.append(f"## `{rec['ref_number']}`{part_tag} — {rec['title']}")
        ed_md.append(f"*Pages: {rec['page_nums']} | Date: {rec.get('date_mentioned') or rec['date']} | Category: `{rec.get('doc_category', '')}` | Languages: `{rec.get('original_languages', rec['languages_raw'])}` | Drama: `{_clamp_drama(rec.get('drama_score', 1))}/5`*\n")
        ed_md.append(f"> **Summary:** {rec.get('summary_en', '')}\n")
        ed_md.append(str(rec.get("english_translation") or "").strip())
        ed_md.append("\n---\n")
    (out_dir / "ENGLISH_EDITION.md").write_text("\n".join(ed_md) + "\n", encoding="utf-8")

    # 2. Maritime Capture & Intelligence Discovery Digest (English)
    top_drama = sorted(ordered, key=lambda r: (_clamp_drama(r.get("drama_score", 0)), int(r.get("drama_score") or 0), len(r.get("cargoes") or [])), reverse=True)
    all_cargoes = []
    port_c = Counter()
    ship_c = Counter()
    actor_c = Counter()
    for r in ordered:
        for s in (r.get("ships") or []):
            ship_c[str(s).strip()] += 1
        for p in (r.get("ports") or []):
            port_c[str(p).strip()] += 1
        for a in (r.get("actors") or []):
            if isinstance(a, dict) and a.get("name"):
                actor_c[f"{a['name']} ({a.get('role', '')})"] += 1
        for cg in (r.get("cargoes") or []):
            if isinstance(cg, dict) and cg.get("item"):
                all_cargoes.append({**cg, "ref": r["ref_number"]})

    dg = [
        f"# Maritime Capture Intelligence Digest — `{bundle}` (English)\n",
        f"- **Bundle:** `{bundle}` · **Documents:** `{len(by_doc)}` · **Provider/Model:** `{provider}` / `{model}` (`human_verified: false`)",
        f"- **Maritime Trade Graph:** `{graph_stats['n_nodes']}` nodes (actors, ships, ports) · `{graph_stats['n_edges']}` edges (`maritime_graph.json` / `.graphml`)",
        f"- **Top Ships Mentioned:** {', '.join(f'`{k}` ({v})' for k, v in ship_c.most_common(6))}",
        f"- **Top Ports Mentioned:** {', '.join(f'`{k}` ({v})' for k, v in port_c.most_common(10))}",
        f"- **Key Figures:** {', '.join(f'{k} [{v}]' for k, v in actor_c.most_common(10))}\n",
        "## Top Highlights & Revealing Testimonies\n",
    ]
    for r in top_drama[:10]:
        ptag = _fmt_pages(r.get("page_nums"))
        ptag_str = f"{ptag} · " if ptag else ""
        dg.append(f"### `{r['ref_number']}` ({ptag_str}Drama `{_clamp_drama(r.get('drama_score', 1))}/5`) — {r['title']}")
        dg.append(f"- **Summary:** {r.get('summary_en', '')}")
        if r.get("notable_quote_en"):
            dg.append(f"- **Notable Quote:** *\"{r['notable_quote_en']}\"*")
        dg.append("")

    dg.append(f"## Extracted Cargo & Shipper Manifest ({len(all_cargoes)} entries)\n")
    dg.append("| Ref | Commodity | Qty / Marks | Shipper | Destination |")
    dg.append("|---|---|---|---|---|")
    for cg in all_cargoes[:60]:
        dg.append(f"| `{cg['ref']}` | {cg.get('item', '')} | {cg.get('qty_or_marks', '')} | {cg.get('shipper', '')} | {cg.get('destination', '')} |")

    (out_dir / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(dg) + "\n", encoding="utf-8")
    elapsed_m = (time.time() - t0) / 60.0
    print(f"\nDONE {bundle} in {elapsed_m:.1f}m -> {out_dir / 'DISCOVERY_DIGEST_EN.md'} ({graph_stats}) | {tracker.summary()}", flush=True)
    return {"bundle": bundle, "docs": len(by_doc), "chunks": len(ordered), "elapsed_m": round(elapsed_m, 2), **graph_stats}


def _discover_missing_bundles() -> list[str]:
    """Find all completed Layer-1 Prize Papers ship dossiers that lack a finished English Edition."""
    bundles: list[str] = []
    for p in sorted((ROOT / "data/exports").glob("prizepapers_hca_32_*")):
        if not (p / "DOSSIER_SUMMARY.md").exists() or not (p / "pages_ocr.jsonl").exists():
            continue
        if (p / "enrichment_en" / "ENGLISH_EDITION.md").exists():
            continue
        m = re.match(r"prizepapers_hca_32_(\d+)_(\d+)$", p.name)
        if m:
            bundles.append(f"HCA 32/{m.group(1)}/{m.group(2)}")
    return bundles


def main() -> int:
    ap = argparse.ArgumentParser(description="English-only Layer 2 Translation & Maritime Graph for Prize Papers")
    ap.add_argument("--bundle", default="", help="Single bundle, e.g. 'HCA 32/158/20'")
    ap.add_argument("--bundles", nargs="*", default=None, help="Multiple bundles to translate sequentially")
    ap.add_argument("--all-missing", action="store_true", help="Translate every completed ship dossier lacking ENGLISH_EDITION.md")
    ap.add_argument("--provider", choices=("lemonade", "openrouter"), default="openrouter")
    ap.add_argument("--model", default="", help=f"Override model ID (default: '{DEFAULT_OPENROUTER_MODEL}' on openrouter)")
    ap.add_argument("--workers", type=int, default=0, help="Concurrent API workers (default: 10 openrouter, 2 lemonade)")
    args = ap.parse_args()

    model = args.model or default_model_for_provider(args.provider)
    workers = args.workers or (10 if args.provider == "openrouter" else 2)

    targets: list[str] = []
    if args.all_missing:
        targets = _discover_missing_bundles()
    elif args.bundles:
        targets = list(args.bundles)
    elif args.bundle:
        targets = [args.bundle]
    else:
        ap.error("Specify --bundle, --bundles, or --all-missing")

    if not targets:
        print("[EN TRANSLATION] Nothing to translate (all completed dossiers already have ENGLISH_EDITION.md).", flush=True)
        return 0

    tracker = UsageTracker()
    print(f"[BATCH EN TRANSLATION | {args.provider} | {model}] {len(targets)} ship(s): {targets}", flush=True)
    for idx, b in enumerate(targets, 1):
        print(f"\n{'=' * 72}\n[SHIP {idx}/{len(targets)}] {b}\n{'=' * 72}", flush=True)
        translate_one_bundle(b, provider=args.provider, model=model, workers=workers, tracker=tracker)

    print(f"\n[ALL SHIPS COMPLETE] {len(targets)} ship(s) | {tracker.summary()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
