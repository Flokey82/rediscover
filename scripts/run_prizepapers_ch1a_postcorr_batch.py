#!/usr/bin/env python3
"""Canonical Layer 2 Post-OCR Batch Runner (`postcorr v1.0` · `postcorr_l2_v1`) for
The Prize Papers — Chapter 1A *The Unlucky Captains* (`47` HCA 32 ship dossiers, `4,079` pp, `1741–1781`).

Strictly follows `docs/POST_OCR_CORRECTION_ROADMAP.md` §6:
  - Uses multilingual auto-routing (`english`, `dutch`, `french`, `german`, `italian`, `latin`).
  - Writes exact 9-file canonical bundles via `write_postcorr_bundle(..., public_safe=True)`
    under `data/exports/prizepapers_unlucky_captains_ch1a/layer2_postcorr/volumes/<bundle_slug>/`.
  - Rolls up corpus Parquets, `CORPUS_CONFUSION_RADAR.json`, and `manifest.json` via
    `write_corpus_postcorr_rollup(..., slug="prizepapers_unlucky_captains", public_safe=True)`.
  - Enforces hard §6 zero-path-leak & zero-image release assertions.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.postcorr import (
    ConfusionModel,
    MultiLanguagePostCorrector,
    PostCorrConfig,
)
from rediscover.ocr.postcorr_bridge import (
    POSTCORR_L2_SCHEMA_VERSION,
    assert_postcorr_public_safe,
    write_corpus_postcorr_rollup,
    write_postcorr_bundle,
)

EXPORTS_ROOT = ROOT / "data/exports"
MANIFEST_FP = ROOT / "data/releases/prizepapers_unlucky_captains_htr_v1/manifest_47_bundles.json"
OUT_ROOT = EXPORTS_ROOT / "prizepapers_unlucky_captains_ch1a/layer2_postcorr"
VOLS_OUT = OUT_ROOT / "volumes"
CONF_DIR = ROOT / "data/eval/postcorr_confusions"


def _bundle_slug(bundle: str) -> str:
    return "prizepapers_" + re.sub(r"[^a-z0-9]+", "_", bundle.lower()).strip("_")


def _build_engine() -> MultiLanguagePostCorrector:
    cfg = PostCorrConfig(enable_viterbi_line=True)
    cm_map: dict[str, ConfusionModel] = {}
    for prof, fname in (
        ("english", "em_vernacular_gold20.json"),
        ("dutch", "em_vernacular_gold20.json"),
        ("french", "fr_cremma18_clean.json"),
        ("german", "de_kurrent_gold12.json"),
        ("italian", "it_episearch_18c_hard.json"),
        ("latin", "em_gwalther_humanist.json"),
    ):
        fp = CONF_DIR / fname
        if fp.exists():
            cm_map[prof] = ConfusionModel.load(fp)
    return MultiLanguagePostCorrector(default_profile="english", confusion_by_profile=cm_map, config=cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical postcorr_l2_v1 batch pass across all 47 Prize Papers Ch 1A bundles")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    manifest = json.loads(MANIFEST_FP.read_text(encoding="utf-8"))
    VOLS_OUT.mkdir(parents=True, exist_ok=True)
    ml = _build_engine()
    print(f"[PRIZE PAPERS CH 1A] Scanning {len(manifest)} ship bundles into {OUT_ROOT}...", flush=True)

    rec_ids: list[str] = []
    for idx, item in enumerate(manifest, 1):
        bundle = str(item["bundle"])
        bslug = _bundle_slug(bundle)
        rec_ids.append(bslug)
        vol_out = VOLS_OUT / bslug
        mf_fp = vol_out / "manifest.json"
        if mf_fp.exists() and not args.force:
            mf0 = json.loads(mf_fp.read_text(encoding="utf-8"))
            if mf0.get("schema_version") == POSTCORR_L2_SCHEMA_VERSION and mf0.get("public_safe") is True:
                continue

        in_fp = EXPORTS_ROOT / bslug / "pages_ocr.jsonl"
        if not in_fp.exists():
            raise FileNotFoundError(in_fp)
        t0 = time.perf_counter()
        res = ml.scan_pages_jsonl(in_fp)
        vocab_sz = sum(len(lx.word_freq) + len(lx.dict_forms) for lx in ml._lex_cache.values())
        elapsed = time.perf_counter() - t0
        title = f"{bundle} — {item.get('ship', '')} (Master: {item.get('master', '')}, {item.get('year', '')})"
        summary = write_postcorr_bundle(
            res,
            vol_out,
            record_id=bslug,
            title=title,
            input_path=in_fp,
            vocab_size=vocab_sz,
            elapsed_sec=elapsed,
            hints_max_items=40,
            hints_min_prob=0.82,
            public_safe=True,
        )
        if idx <= 3 or idx % 10 == 0 or idx == len(manifest):
            tok = int((summary.get("stats") or {}).get("total_tokens") or 0)
            print(
                f"  [{idx:2d}/{len(manifest)}] {bundle:16s} | {summary['pages_patched_rows']:4d} pp | tok={tok:6,d} | "
                f"A={summary['tier_a_count']:3d} B={summary['tier_b_count']:4d} abbr={summary['abbrev_count']:2d} | {elapsed:.2f}s",
                flush=True,
            )

    rollup = write_corpus_postcorr_rollup(
        OUT_ROOT,
        slug="prizepapers_unlucky_captains",
        volumes_dir=VOLS_OUT,
        record_ids=rec_ids,
        public_safe=True,
    )
    assert_postcorr_public_safe(OUT_ROOT)
    print(
        f"\n[PRIZE PAPERS CH 1A POSTCORR_L2_V1 COMPLETE] {rollup['volumes_count']} bundles | {rollup['pages_patched_rows']:,} pp | "
        f"{rollup['total_tokens']:,} tok | Tier-A={rollup['tier_a_total']:,} | Tier-B={rollup['tier_b_total']:,} | "
        f"Abbrev={rollup['abbrev_total']:,} | 0 leaks | {time.perf_counter() - t_all:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
