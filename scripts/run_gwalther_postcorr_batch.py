#!/usr/bin/env python3
"""Canonical Layer 2 Post-OCR Batch Runner (`postcorr v1.0` · `postcorr_l2_v1`) for
Rudolf Gwalther & ZB Zürich Reformation Archive (71 volumes, 22,020 canvases).

Strictly follows `docs/POST_OCR_CORRECTION_ROADMAP.md` §6 using the two shared canonical
exporters in `src/rediscover/ocr/postcorr_bridge.py`:
  1. `write_postcorr_bundle(..., public_safe=True)` per volume -> `layer2_postcorr/volumes/<volume_id>/`
  2. `write_corpus_postcorr_rollup(OUT_ROOT, slug="gwalther_simler_zurich", public_safe=True)`
     -> unified `data/gwalther_simler_zurich_{pages_patched,postcorr_spans}.parquet`,
        `CORPUS_CONFUSION_RADAR.json`, atomic `manifest.json`, and zero-path-leak verification.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.postcorr import (
    ConfusionModel,
    MultiLanguagePostCorrector,
    PostCorrConfig,
)
from rediscover.ocr.postcorr_bridge import (
    POSTCORR_L2_SCHEMA_VERSION,
    write_corpus_postcorr_rollup,
    write_postcorr_bundle,
)

EXPORT_ROOT = ROOT / "data/exports/gwalther_simler_zurich"
OUT_ROOT = EXPORT_ROOT / "layer2_postcorr"
VOLS_OUT = OUT_ROOT / "volumes"
CONF_DIR = ROOT / "data/eval/postcorr_confusions"
CATALOG_FP = ROOT / "data/corpora_htr/gwalther_simler_zurich/catalog_gwalther_simler.json"


def _build_engines() -> dict[str, MultiLanguagePostCorrector]:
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

    ml_la = MultiLanguagePostCorrector(default_profile="latin", confusion_by_profile=cm_map, config=cfg)
    ml_de = MultiLanguagePostCorrector(default_profile="german", confusion_by_profile=cm_map, config=cfg)
    ml_de._lex_cache = ml_la._lex_cache
    return {"latin": ml_la, "german": ml_de}


def _process_volume(v: dict[str, Any], engines: dict[str, MultiLanguagePostCorrector], *, force: bool = False) -> dict[str, Any]:
    vid = v["volume_id"]
    shelf = v["shelfmark"]
    tier = int(v.get("priority_tier") or v.get("tier") or 0)
    vol_out = VOLS_OUT / vid
    mf_fp = vol_out / "manifest.json"
    if mf_fp.exists() and not force:
        mf = json.loads(mf_fp.read_text(encoding="utf-8"))
        if mf.get("schema_version") == POSTCORR_L2_SCHEMA_VERSION and mf.get("public_safe") is True:
            return mf

    in_fp = EXPORT_ROOT / vid / "pages_ocr.jsonl"
    if not in_fp.exists():
        raise FileNotFoundError(in_fp)

    t0 = time.perf_counter()
    ml = engines["german"] if tier in (3, 4) else engines["latin"]
    res = ml.scan_pages_jsonl(in_fp)
    vocab_sz = sum(len(lx.word_freq) + len(lx.dict_forms) for lx in ml._lex_cache.values())
    elapsed = time.perf_counter() - t0

    return write_postcorr_bundle(
        res,
        vol_out,
        record_id=vid,
        title=f"{shelf} — {v.get('title', '')}".strip(" —"),
        input_path=in_fp,
        vocab_size=vocab_sz,
        elapsed_sec=elapsed,
        hints_max_items=40,
        hints_min_prob=0.82,
        public_safe=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical postcorr_l2_v1 batch pass across all 71 Gwalther/ZB Zürich volumes")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    vols = cat["volumes"]
    VOLS_OUT.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    engines = _build_engines()
    print(f"[INIT] Scanning {len(vols)} volumes into {OUT_ROOT}...", flush=True)

    ordered_ids: list[str] = []
    for idx, v in enumerate(vols, 1):
        ordered_ids.append(v["volume_id"])
        mf = _process_volume(v, engines, force=args.force)
        if idx <= 3 or idx % 10 == 0 or mf.get("pages_patched_rows", 0) >= 200 or idx == len(vols):
            tok = int((mf.get("stats") or {}).get("total_tokens") or 0)
            print(
                f"  [{idx:2d}/{len(vols)}] {v['shelfmark']:22s} | {mf.get('pages_patched_rows', 0):4d} pp | "
                f"tok={tok:7,d} | A={mf.get('tier_a_count', 0):4d} B={mf.get('tier_b_count', 0):4d} "
                f"abbr={mf.get('abbrev_count', 0):3d} | {mf.get('elapsed_sec', 0):.1f}s",
                flush=True,
            )

    cm = write_corpus_postcorr_rollup(
        OUT_ROOT,
        slug="gwalther_simler_zurich",
        volumes_dir=VOLS_OUT,
        record_ids=ordered_ids,
        public_safe=True,
    )
    elapsed_m = (time.perf_counter() - t_all) / 60.0
    print(
        f"\n[POSTCORR_L2_V1 COMPLETE] {cm['volumes_count']} vols | {cm['pages_patched_rows']:,} pp | "
        f"{cm['total_tokens']:,} tok | Tier-A={cm['tier_a_total']:,} | Tier-B={cm['tier_b_total']:,} | "
        f"Abbrev={cm['abbrev_total']:,} | 0 path leaks | {elapsed_m:.2f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
