#!/usr/bin/env python3
"""Canonical Layer 2 Post-OCR Batch Runner (`postcorr v1.0` · `postcorr_l2_v1`) for BOTH
strictly license-segregated Bavarian archival corpora (ZERO re-translation, ZERO Layer 1 mutation):

  1. Bavarian Rural Courts (`CC-BY-4.0`, Books #1-#4, 1,152 pp, handwritten Kanzlei & Kurrent):
     `data/exports/bavarikon_rural_courts/layer2_postcorr_rural_courts/`
     -> `manifest.json`, `CORPUS_CONFUSION_RADAR.json`,
        `data/bavarian_rural_courts_postcorr_spans.parquet`,
        `data/bavarian_rural_courts_pages_patched.parquet`,
        `volumes/<slug>/` (9 canonical `postcorr_l2_v1` files, `public_safe=True`)

  2. Bavarian Peasant Revolt 1705/06 (`CC-BY-NC-SA-4.0`, Books #6 & #5, 876 pp, printed Fraktur/Antiqua):
     `data/exports/bavarikon_rural_courts/layer2_postcorr_peasant_revolt/`
     -> `manifest.json`, `CORPUS_CONFUSION_RADAR.json`,
        `data/bavarian_peasant_revolt_1705_postcorr_spans.parquet`,
        `data/bavarian_peasant_revolt_1705_pages_patched.parquet`,
        `volumes/<slug>/` (9 canonical `postcorr_l2_v1` files, `public_safe=True`)

Follows `docs/POST_OCR_CORRECTION_ROADMAP.md` §6 and enforces hard zero-path-leak assertions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.postcorr import (
    ConfusionModel,
    MultiLanguagePostCorrector,
    PostCorrConfig,
)
from rediscover.ocr.postcorr_bridge import (
    CANONICAL_BUNDLE_FILES,
    POSTCORR_ENGINE_VERSION,
    POSTCORR_L2_SCHEMA_VERSION,
    write_postcorr_bundle,
)

EXPORT_ROOT = ROOT / "data/exports/bavarikon_rural_courts"
CONF_DIR = ROOT / "data/eval/postcorr_confusions"

GROUPS: dict[str, dict[str, Any]] = {
    "rural_courts": {
        "corpus_slug": "bavarian_rural_courts",
        "out_root": EXPORT_ROOT / "layer2_postcorr_rural_courts",
        "license": "CC-BY-4.0",
        "volumes": [
            {
                "book_num": 1,
                "record_id": "01_wasserburg_wendelbuecher_1598_1612",
                "title": "Wendelbücher des Stadtgerichts Wasserburg am Inn (1598–1612)",
                "bavarikon_url": "https://www.bavarikon.de/object/bav:AWA-AKT-00000BAV80039005",
                "engine_key": "kanzlei",
            },
            {
                "book_num": 2,
                "record_id": "02_brandstetten_verhoer_1762_1799",
                "title": "Brief- und Verhörprotokoll der Hofmark Brandstetten (1762–1799)",
                "bavarikon_url": "https://www.bavarikon.de/object/bav:AWA-AKT-00000BAV80039019",
                "engine_key": "kurrent",
            },
            {
                "book_num": 3,
                "record_id": "03_wasserburg_ratsprotokoll_1620",
                "title": "Ratsprotokoll der Stadt Wasserburg am Inn (1620)",
                "bavarikon_url": "https://www.bavarikon.de/object/bav:AWA-AKT-00000BAV80038194",
                "engine_key": "kanzlei",
            },
            {
                "book_num": 4,
                "record_id": "04_thum_vs_froehlich_1620",
                "title": "Streitsache Christoph Thum gegen Hans Fröhlich wegen Injurien (1620)",
                "bavarikon_url": "https://www.bavarikon.de/object/bav:AWA-AKT-00000BAV80037129",
                "engine_key": "kanzlei",
            },
        ],
    },
    "peasant_revolt": {
        "corpus_slug": "bavarian_peasant_revolt_1705",
        "out_root": EXPORT_ROOT / "layer2_postcorr_peasant_revolt",
        "license": "CC-BY-NC-SA-4.0",
        "volumes": [
            {
                "book_num": 6,
                "record_id": "06_bauernaufstand_teil1_1705",
                "title": "Akten zur Geschichte des bairischen Bauernaufstandes 1705/06 — Teil 1 (1912 ed.)",
                "bavarikon_url": "https://www.bavarikon.de/object/bav:BSB-MDZ-00000BSB00125711",
                "engine_key": "kanzlei",
            },
            {
                "book_num": 5,
                "record_id": "05_bauernaufstand_1705_1706",
                "title": "Akten zur Geschichte des bairischen Bauernaufstandes 1705/06 — Teile 2 & 3 (1914–1915 ed.)",
                "bavarikon_url": "https://www.bavarikon.de/object/bav:BSB-MDZ-00000BSB00125710",
                "engine_key": "kanzlei",
            },
        ],
    },
}


def _build_engines() -> dict[str, MultiLanguagePostCorrector]:
    cfg = PostCorrConfig(enable_viterbi_line=True)

    def _load_cm_map(de_file: str) -> dict[str, ConfusionModel]:
        cm_map: dict[str, ConfusionModel] = {}
        files = {
            "german": CONF_DIR / de_file,
            "latin": CONF_DIR / "em_gwalther_humanist.json",
            "french": CONF_DIR / "fr_cremma18_clean.json",
            "italian": CONF_DIR / "it_episearch_18c_hard.json",
        }
        for prof, fp in files.items():
            if fp.exists():
                cm_map[prof] = ConfusionModel.load(fp)
        return cm_map

    ml_kanzlei = MultiLanguagePostCorrector(
        default_profile="german",
        confusion_by_profile=_load_cm_map("de_kanzlei_gold12.json"),
        config=cfg,
    )
    ml_kurrent = MultiLanguagePostCorrector(
        default_profile="german",
        confusion_by_profile=_load_cm_map("de_kurrent_gold12.json"),
        config=cfg,
    )
    # Share preloaded lexicon cache across both German engines (zero duplicate disk loads)
    ml_kurrent._lex_cache = ml_kanzlei._lex_cache
    return {"kanzlei": ml_kanzlei, "kurrent": ml_kurrent}


def _assert_public_safe(root: Path) -> None:
    bad_markers = ("C:\\Users", "c:\\users", "Flervius", "/home/", "/mnt/c/")
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() in (".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in bad_markers:
            if m in txt:
                raise RuntimeError(f"PUBLIC_SAFE PATH LEAK ({m}) detected in {p}")


def _run_group(group_key: str, engines: dict[str, MultiLanguagePostCorrector], *, force: bool = False) -> dict[str, Any]:
    g = GROUPS[group_key]
    slug = g["corpus_slug"]
    out_root: Path = g["out_root"]
    vols_out = out_root / "volumes"
    vols_out.mkdir(parents=True, exist_ok=True)
    (out_root / "data").mkdir(parents=True, exist_ok=True)

    t_group = time.perf_counter()
    vol_manifests: list[dict[str, Any]] = []
    global_ops: Counter[str] = Counter()
    global_pairs: Counter[str] = Counter()
    global_actions: Counter[str] = Counter()
    global_routes: Counter[str] = Counter()
    span_parquet_rows: list[dict[str, Any]] = []
    page_parquet_rows: list[dict[str, Any]] = []

    print(f"\n=== POSTCORR_L2_V1 GROUP: {slug} ({g['license']}) ===", flush=True)
    for v in g["volumes"]:
        vid = v["record_id"]
        bnum = int(v["book_num"])
        in_fp = EXPORT_ROOT / vid / "pages_ocr.jsonl"
        vol_out = vols_out / vid
        mf_fp = vol_out / "manifest.json"

        # Load per-page bavarikon URLs & IIIF IDs from Layer 1 witness (read-only)
        page_meta: dict[int, tuple[str, str]] = {}
        for raw_ln in in_fp.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            pg0 = json.loads(raw_ln)
            pnum0 = int(pg0.get("page_num", int(pg0.get("page_index", 0)) + 1))
            page_meta[pnum0] = (
                str(pg0.get("iiif_id") or ""),
                str(pg0.get("bavarikon_url") or f"{v['bavarikon_url']}?p={pnum0}"),
            )

        if mf_fp.exists() and not force:
            mf = json.loads(mf_fp.read_text(encoding="utf-8"))
            if mf.get("schema_version") == POSTCORR_L2_SCHEMA_VERSION and mf.get("public_safe") is True:
                rad_fp = vol_out / "confusion_radar.json"
                summary = json.loads(rad_fp.read_text(encoding="utf-8")) if rad_fp.exists() else mf
            else:
                summary = None
        else:
            summary = None

        if summary is None:
            t0 = time.perf_counter()
            ml = engines[v["engine_key"]]
            res = ml.scan_pages_jsonl(in_fp)
            vocab_sz = sum(len(lx.word_freq) + len(lx.dict_forms) for lx in ml._lex_cache.values())
            elapsed = time.perf_counter() - t0
            summary = write_postcorr_bundle(
                res,
                vol_out,
                record_id=vid,
                title=v["title"],
                input_path=in_fp,
                vocab_size=vocab_sz,
                elapsed_sec=elapsed,
                hints_max_items=40,
                hints_min_prob=0.82,
                public_safe=True,
            )

        mf = json.loads((vol_out / "manifest.json").read_text(encoding="utf-8"))
        assert mf["schema_version"] == POSTCORR_L2_SCHEMA_VERSION
        assert mf["public_safe"] is True
        assert mf["human_verified"] is False
        for req_f in CANONICAL_BUNDLE_FILES:
            assert (vol_out / req_f).exists(), f"Missing canonical file {req_f} in {vol_out}"

        tok_cnt = int((mf.get("stats") or {}).get("total_tokens") or 0)
        vol_manifests.append({
            "book_num": bnum,
            "record_id": vid,
            "title": v["title"],
            "engine_key": v["engine_key"],
            "layer1_source_sha256": mf["layer1_source_sha256"],
            "pages_patched_rows": mf["pages_patched_rows"],
            "total_tokens": tok_cnt,
            "tier_a_count": mf["tier_a_count"],
            "tier_b_count": mf["tier_b_count"],
            "abbrev_count": mf["abbrev_count"],
            "search_alias_terms": mf["search_alias_terms"],
            "elapsed_sec": mf["elapsed_sec"],
        })

        for r in summary.get("confusion_radar") or []:
            global_ops[r["op"]] += int(r["count"])

        # Collect flat Parquet rows for spans
        for ln in (vol_out / "postcorr_spans.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            sp = json.loads(ln)
            assert sp.get("human_verified") is False
            assert not sp.get("page_image_path"), f"Non-empty page_image_path in {vid}"
            if sp.get("tier") in {"auto_high", "auto_high_ai_verified"}:
                global_pairs[f"{sp['original']} -> {sp['best_text']}"] += 1
                global_actions[str(sp.get("action") or "")] += 1
                global_routes[str(sp.get("routed_profile") or sp.get("profile") or "")] += 1
            span_parquet_rows.append({
                "schema_version": POSTCORR_L2_SCHEMA_VERSION,
                "postcorr_engine": POSTCORR_ENGINE_VERSION,
                "book_num": bnum,
                "record_id": vid,
                "page_num": int(sp["page_num"]) if sp.get("page_num") is not None else -1,
                "line_idx": int(sp.get("line_idx") or 0),
                "token_start": int(sp.get("token_start") or 0),
                "token_end": int(sp.get("token_end") or 0),
                "original": str(sp.get("original") or ""),
                "best_text": str(sp.get("best_text") or ""),
                "action": str(sp.get("action") or ""),
                "tier": str(sp.get("tier") or ""),
                "probability": float(sp.get("probability") or 0.0),
                "margin": float(sp.get("margin") or 0.0),
                "routed_profile": str(sp.get("routed_profile") or sp.get("profile") or ""),
                "top_ops": ",".join((sp.get("candidates") or [{}])[0].get("ops") or []),
                "human_verified": False,
            })

        # Collect flat Parquet rows for aligned diplomatic <-> patched pages
        for ln in (vol_out / "layer2_pages_patched.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            pg = json.loads(ln)
            assert pg.get("human_verified") is False
            p1 = int(pg.get("page_1based") or 0)
            cid, vurl = page_meta.get(p1, ("", v["bavarikon_url"]))
            page_parquet_rows.append({
                "schema_version": POSTCORR_L2_SCHEMA_VERSION,
                "postcorr_engine": POSTCORR_ENGINE_VERSION,
                "book_num": bnum,
                "record_id": vid,
                "page_1based": p1,
                "canvas_id": str(pg.get("canvas_id") or cid),
                "viewer_url": str(pg.get("viewer_url") or vurl),
                "routed_profile": str(pg.get("routed_profile") or ""),
                "n_patches_applied": int(pg.get("n_patches_applied") or 0),
                "n_proposed_tier_b": int(pg.get("n_proposed_tier_b") or 0),
                "n_abbrev_detected": int(pg.get("n_abbrev_detected") or 0),
                "human_verified": False,
                "text_diplomatic": str(pg.get("text_diplomatic") or ""),
                "text_patched": str(pg.get("text_patched") or ""),
            })

        print(
            f"  [Book #{bnum}] {vid:40s} | {mf['pages_patched_rows']:4d} pp | tok={tok_cnt:7,d} | "
            f"A={mf['tier_a_count']:4d} B={mf['tier_b_count']:4d} abbr={mf['abbrev_count']:3d} | "
            f"aliases={mf['search_alias_terms']:4d} | {mf['elapsed_sec']:.2f}s",
            flush=True,
        )

    # Write zstd Parquets (matching Gwalther §6 layout)
    spans_pq = out_root / f"data/{slug}_postcorr_spans.parquet"
    pages_pq = out_root / f"data/{slug}_pages_patched.parquet"
    if span_parquet_rows:
        pq.write_table(pa.Table.from_pylist(span_parquet_rows), spans_pq, compression="zstd", compression_level=6)
    if page_parquet_rows:
        pq.write_table(pa.Table.from_pylist(page_parquet_rows), pages_pq, compression="zstd", compression_level=6)

    tot_tokens = sum(m["total_tokens"] for m in vol_manifests)
    tot_a = sum(m["tier_a_count"] for m in vol_manifests)
    tot_b = sum(m["tier_b_count"] for m in vol_manifests)
    tot_abbr = sum(m["abbrev_count"] for m in vol_manifests)
    tot_pages = sum(m["pages_patched_rows"] for m in vol_manifests)
    elapsed_s = round(time.perf_counter() - t_group, 2)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    corpus_radar = {
        "schema_version": POSTCORR_L2_SCHEMA_VERSION,
        "postcorr_engine": POSTCORR_ENGINE_VERSION,
        "corpus": slug,
        "license": g["license"],
        "public_safe": True,
        "human_verified": False,
        "created_at_utc": created_at,
        "elapsed_sec": elapsed_s,
        "volumes": len(vol_manifests),
        "pages_patched_rows": tot_pages,
        "total_tokens": tot_tokens,
        "tier_a_total": tot_a,
        "tier_b_total": tot_b,
        "abbrev_total": tot_abbr,
        "tier_a_rate_pct": round(100.0 * tot_a / max(1, tot_tokens), 4),
        "tier_b_rate_pct": round(100.0 * tot_b / max(1, tot_tokens), 4),
        "tier_a_actions": dict(global_actions),
        "tier_a_routes": dict(global_routes),
        "top_30_edit_ops": global_ops.most_common(30),
        "top_40_tier_a_pairs": global_pairs.most_common(40),
    }
    (out_root / "CORPUS_CONFUSION_RADAR.json").write_text(
        json.dumps(corpus_radar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    corpus_manifest = {
        "schema_version": POSTCORR_L2_SCHEMA_VERSION,
        "postcorr_engine": POSTCORR_ENGINE_VERSION,
        "corpus": slug,
        "license": g["license"],
        "public_safe": True,
        "human_verified": False,
        "created_at_utc": created_at,
        "volumes_count": len(vol_manifests),
        "pages_patched_rows": tot_pages,
        "spans_rows": len(span_parquet_rows),
        "total_tokens": tot_tokens,
        "tier_a_total": tot_a,
        "tier_b_total": tot_b,
        "abbrev_total": tot_abbr,
        "parquet_files": [
            f"data/{slug}_postcorr_spans.parquet",
            f"data/{slug}_pages_patched.parquet",
        ],
        "volumes": vol_manifests,
    }
    (out_root / "manifest.json").write_text(
        json.dumps(corpus_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    _assert_public_safe(out_root)
    print(
        f"[DONE {slug}] {len(vol_manifests)} vols | {tot_pages:,} pp | {tot_tokens:,} tok | "
        f"Tier-A={tot_a:,} ({corpus_radar['tier_a_rate_pct']:.3f}%) | Tier-B={tot_b:,} | "
        f"Abbrev={tot_abbr:,} | 0 path leaks | {elapsed_s:.2f}s",
        flush=True,
    )
    return corpus_radar


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical postcorr_l2_v1 batch pass across all 6 Bavarian archival volumes")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    engines = _build_engines()
    print(f"[INIT] Loaded German Kanzlei + Kurrent MultiLanguagePostCorrector in {time.perf_counter() - t0:.2f}s", flush=True)
    _run_group("rural_courts", engines, force=args.force)
    _run_group("peasant_revolt", engines, force=args.force)
    print(f"\nALL 6 BAVARIAN VOLUMES POSTCORR_L2_V1 COMPLETE in {time.perf_counter() - t0:.2f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
