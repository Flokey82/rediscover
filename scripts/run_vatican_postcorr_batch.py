#!/usr/bin/env python3
"""Canonical Layer 2 Post-OCR Batch Runner (`postcorr v1.0` · `postcorr_l2_v1`) for
Vatican Apostolic Library *Avvisi di Roma / Urbino* (`MSS_Urb.lat.1038–1113`, 75 volumes).

Strictly follows `docs/POST_OCR_CORRECTION_ROADMAP.md` §6 and matches
`scripts/run_gwalther_postcorr_batch.py`:
  - Emits the exact 9-file canonical bundle per volume via `write_postcorr_bundle(..., public_safe=True)`
    under `data/exports/vatican_avvisi_urblat/layer2_postcorr/volumes/<shelf_id>/`.
  - Emits the multi-volume archival layout:
      layer2_postcorr/
      ├── manifest.json
      ├── CORPUS_CONFUSION_RADAR.json
      ├── data/vatican_avvisi_postcorr_spans.parquet
      ├── data/vatican_avvisi_pages_patched.parquet
      └── volumes/<shelf_id>/  (9 canonical files, zero local paths!)
  - Enforces hard §6 zero-path-leak & provenance assertions before completing.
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

EXPORT_ROOT = ROOT / "data/exports/vatican_avvisi_urblat"
OUT_ROOT = EXPORT_ROOT / "layer2_postcorr"
VOLS_OUT = OUT_ROOT / "volumes"
CONF_DIR = ROOT / "data/eval/postcorr_confusions"
CATALOG_FP = ROOT / "data/corpora_htr/vatican_avvisi_urblat/catalog_avvisi_urblat.json"
L1_SUMMARY_FP = ROOT / "data/releases/vatican_avvisi_htr_v1/volumes_summary.json"


def _build_engine() -> MultiLanguagePostCorrector:
    cfg = PostCorrConfig(enable_viterbi_line=True)
    cm_map: dict[str, ConfusionModel] = {}
    default_cm_files = {
        "german": CONF_DIR / "de_kanzlei_gold12.json",
        "french": CONF_DIR / "fr_cremma18_clean.json",
        "italian": CONF_DIR / "it_episearch_18c_hard.json",
        "latin": CONF_DIR / "em_gwalther_humanist.json",
    }
    for prof, fp in default_cm_files.items():
        if fp.exists():
            try:
                cm_map[prof] = ConfusionModel.load(fp)
            except Exception as exc:
                print(f"[WARN] Could not load {fp.name}: {exc}", flush=True)
    return MultiLanguagePostCorrector(default_profile="italian", confusion_by_profile=cm_map, config=cfg)


def _process_volume(
    v: dict[str, Any],
    ml: MultiLanguagePostCorrector,
    *,
    scan_fmt: str,
    force: bool = False,
) -> dict[str, Any]:
    sid = str(v["shelf_id"])
    vol_out = VOLS_OUT / sid
    mf_fp = vol_out / "manifest.json"
    if mf_fp.exists() and not force:
        mf = json.loads(mf_fp.read_text(encoding="utf-8"))
        if mf.get("schema_version") == POSTCORR_L2_SCHEMA_VERSION and mf.get("public_safe") is True:
            rad_fp = vol_out / "confusion_radar.json"
            if rad_fp.exists():
                return json.loads(rad_fp.read_text(encoding="utf-8"))
            return mf

    in_fp = EXPORT_ROOT / sid / "pages_ocr.jsonl"
    if not in_fp.exists():
        raise FileNotFoundError(in_fp)

    t0 = time.perf_counter()
    res = ml.scan_pages_jsonl(in_fp)
    vocab_sz = sum(len(lx.word_freq) + len(lx.dict_forms) for lx in ml._lex_cache.values())
    elapsed = time.perf_counter() - t0

    summary = write_postcorr_bundle(
        res,
        vol_out,
        record_id=sid,
        title=f"BAV {sid} ({scan_fmt})",
        input_path=in_fp,
        vocab_size=vocab_sz,
        elapsed_sec=elapsed,
        hints_max_items=40,
        hints_min_prob=0.82,
        public_safe=True,
    )
    return summary


def _assert_public_safe(root: Path) -> None:
    bad_markers = ("C:\\Users", "c:\\users", "Flervius", "/home/", "/mnt/c/")
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() in (".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in bad_markers:
            if m in txt:
                raise RuntimeError(f"PUBLIC_SAFE PATH LEAK ({m}) detected in {p}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical postcorr_l2_v1 batch pass across all 75 Vatican Avvisi volumes")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    vols = cat["volumes"]
    assert len(vols) == 75, f"Expected 75 Vatican volumes, got {len(vols)}"

    l1_by_sid: dict[str, dict[str, Any]] = {}
    if L1_SUMMARY_FP.exists():
        for row in json.loads(L1_SUMMARY_FP.read_text(encoding="utf-8")):
            l1_by_sid[row["shelf_id"]] = row

    VOLS_OUT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "data").mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ml = _build_engine()
    print(f"[INIT] Loaded MultiLanguagePostCorrector (default=italian); scanning {len(vols)} Vatican volumes...", flush=True)

    vol_manifests: list[dict[str, Any]] = []
    global_ops: Counter[str] = Counter()
    global_pairs: Counter[str] = Counter()
    global_actions: Counter[str] = Counter()
    global_routes: Counter[str] = Counter()
    by_format: dict[str, dict[str, int]] = {}
    span_parquet_rows: list[dict[str, Any]] = []
    page_parquet_rows: list[dict[str, Any]] = []

    for idx, v in enumerate(vols, 1):
        sid = str(v["shelf_id"])
        scan_fmt = str((l1_by_sid.get(sid) or {}).get("scan_format") or "color_single_page")
        s = _process_volume(v, ml, scan_fmt=scan_fmt, force=args.force)

        vol_out = VOLS_OUT / sid
        mf = json.loads((vol_out / "manifest.json").read_text(encoding="utf-8"))
        assert mf["schema_version"] == POSTCORR_L2_SCHEMA_VERSION
        assert mf["public_safe"] is True
        assert mf["human_verified"] is False
        for req_f in CANONICAL_BUNDLE_FILES:
            assert (vol_out / req_f).exists(), f"Missing canonical file {req_f} in {vol_out}"

        tok = int((mf.get("stats") or {}).get("total_tokens") or 0)
        vol_manifests.append({
            "record_id": sid,
            "volume_index": idx,
            "scan_format": scan_fmt,
            "layer1_source_sha256": mf["layer1_source_sha256"],
            "pages_patched_rows": mf["pages_patched_rows"],
            "total_tokens": tok,
            "tier_a_count": mf["tier_a_count"],
            "tier_b_count": mf["tier_b_count"],
            "abbrev_count": mf["abbrev_count"],
            "search_alias_terms": mf["search_alias_terms"],
            "elapsed_sec": mf["elapsed_sec"],
        })

        bf = by_format.setdefault(scan_fmt, {"vols": 0, "pages": 0, "tokens": 0, "tier_a": 0, "tier_b": 0, "abbrev": 0})
        bf["vols"] += 1
        bf["pages"] += int(mf["pages_patched_rows"])
        bf["tokens"] += tok
        bf["tier_a"] += int(mf["tier_a_count"])
        bf["tier_b"] += int(mf["tier_b_count"])
        bf["abbrev"] += int(mf["abbrev_count"])

        for r in s.get("confusion_radar") or []:
            global_ops[r["op"]] += int(r["count"])

        for ln in (vol_out / "postcorr_spans.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            sp = json.loads(ln)
            assert sp.get("human_verified") is False
            assert not sp.get("page_image_path"), f"Non-empty page_image_path in {sid}"
            if sp.get("tier") in {"auto_high", "auto_high_ai_verified"}:
                global_pairs[f"{sp['original']} -> {sp['best_text']}"] += 1
                global_actions[str(sp.get("action") or "")] += 1
                global_routes[str(sp.get("routed_profile") or sp.get("profile") or "")] += 1
            span_parquet_rows.append({
                "schema_version": POSTCORR_L2_SCHEMA_VERSION,
                "postcorr_engine": POSTCORR_ENGINE_VERSION,
                "record_id": sid,
                "volume_index": idx,
                "scan_format": scan_fmt,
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

        for ln in (vol_out / "layer2_pages_patched.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            pg = json.loads(ln)
            assert pg.get("human_verified") is False
            p1 = int(pg.get("page_1based") or 0)
            page_parquet_rows.append({
                "schema_version": POSTCORR_L2_SCHEMA_VERSION,
                "postcorr_engine": POSTCORR_ENGINE_VERSION,
                "record_id": sid,
                "volume_index": idx,
                "scan_format": scan_fmt,
                "page_1based": p1,
                "canvas_id": str(pg.get("canvas_id") or ""),
                "viewer_url": str(pg.get("viewer_url") or f"https://digi.vatlib.it/view/{sid}/{p1 + 1:04d}"),
                "routed_profile": str(pg.get("routed_profile") or ""),
                "n_patches_applied": int(pg.get("n_patches_applied") or 0),
                "n_proposed_tier_b": int(pg.get("n_proposed_tier_b") or 0),
                "n_abbrev_detected": int(pg.get("n_abbrev_detected") or 0),
                "human_verified": False,
                "text_diplomatic": str(pg.get("text_diplomatic") or ""),
                "text_patched": str(pg.get("text_patched") or ""),
            })

        if idx <= 3 or idx % 5 == 0 or idx == len(vols):
            print(
                f"  [{idx:2d}/{len(vols)}] {sid:22s} | {mf['pages_patched_rows']:4d} pp | "
                f"tok={tok:7,d} | A={mf['tier_a_count']:4d} B={mf['tier_b_count']:4d} abbr={mf['abbrev_count']:3d} | {mf['elapsed_sec']:.1f}s",
                flush=True,
            )

    print("[PARQUET] Writing vatican_avvisi_postcorr_spans.parquet & vatican_avvisi_pages_patched.parquet...", flush=True)
    if span_parquet_rows:
        pq.write_table(
            pa.Table.from_pylist(span_parquet_rows),
            OUT_ROOT / "data/vatican_avvisi_postcorr_spans.parquet",
            compression="zstd",
            compression_level=6,
        )
    if page_parquet_rows:
        pq.write_table(
            pa.Table.from_pylist(page_parquet_rows),
            OUT_ROOT / "data/vatican_avvisi_pages_patched.parquet",
            compression="zstd",
            compression_level=6,
        )

    tot_tokens = sum(m["total_tokens"] for m in vol_manifests)
    tot_a = sum(m["tier_a_count"] for m in vol_manifests)
    tot_b = sum(m["tier_b_count"] for m in vol_manifests)
    tot_abbr = sum(m["abbrev_count"] for m in vol_manifests)
    tot_pages = sum(m["pages_patched_rows"] for m in vol_manifests)
    elapsed_m = round((time.perf_counter() - t_all) / 60.0, 2)

    corpus_radar = {
        "schema_version": POSTCORR_L2_SCHEMA_VERSION,
        "postcorr_engine": POSTCORR_ENGINE_VERSION,
        "corpus": "vatican_avvisi_urblat",
        "public_safe": True,
        "human_verified": False,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_min": elapsed_m,
        "volumes": len(vol_manifests),
        "pages_patched_rows": tot_pages,
        "total_tokens": tot_tokens,
        "tier_a_total": tot_a,
        "tier_b_total": tot_b,
        "abbrev_total": tot_abbr,
        "tier_a_rate_pct": round(100.0 * tot_a / max(1, tot_tokens), 4),
        "tier_b_rate_pct": round(100.0 * tot_b / max(1, tot_tokens), 4),
        "by_format": by_format,
        "tier_a_actions": dict(global_actions),
        "tier_a_routes": dict(global_routes),
        "top_30_edit_ops": global_ops.most_common(30),
        "top_40_tier_a_pairs": global_pairs.most_common(40),
    }
    (OUT_ROOT / "CORPUS_CONFUSION_RADAR.json").write_text(
        json.dumps(corpus_radar, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    corpus_manifest = {
        "schema_version": POSTCORR_L2_SCHEMA_VERSION,
        "postcorr_engine": POSTCORR_ENGINE_VERSION,
        "corpus": "vatican_avvisi_urblat",
        "layer1_zenodo_doi": "10.5281/zenodo.25843715",
        "layer2_enrichment_zenodo_doi": "10.5281/zenodo.25860405",
        "public_safe": True,
        "human_verified": False,
        "created_at_utc": corpus_radar["created_at_utc"],
        "volumes_count": len(vol_manifests),
        "pages_patched_rows": tot_pages,
        "spans_rows": len(span_parquet_rows),
        "total_tokens": tot_tokens,
        "tier_a_total": tot_a,
        "tier_b_total": tot_b,
        "abbrev_total": tot_abbr,
        "parquet_files": [
            "data/vatican_avvisi_postcorr_spans.parquet",
            "data/vatican_avvisi_pages_patched.parquet",
        ],
        "volumes": vol_manifests,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(corpus_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    _assert_public_safe(OUT_ROOT)
    print(
        f"\n[VATICAN POSTCORR_L2_V1 COMPLETE] {len(vol_manifests)} vols | {tot_pages:,} pp | {tot_tokens:,} tok | "
        f"Tier-A={tot_a:,} ({corpus_radar['tier_a_rate_pct']:.3f}%) | Tier-B={tot_b:,} | Abbrev={tot_abbr:,} | "
        f"0 path leaks | {elapsed_m:.2f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
