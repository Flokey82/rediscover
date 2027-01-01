#!/usr/bin/env python3
"""Canonical Layer 2 Post-OCR Batch Runner (`postcorr v1.0` · `postcorr_l2_v1`) for
Kurfürst Ludwig V.'s *Zwölfbändiges Buch der Medizin* (`Cod. Pal. germ. 261–272`, 12 vols, 6,259 pp).

Strictly follows `docs/POST_OCR_CORRECTION_ROADMAP.md` §6:
  - Writes exact 9-file canonical bundles via `write_postcorr_bundle(..., public_safe=True)`
    under `data/exports/ludwig_v_medizin_cpg261_272/layer2_postcorr/volumes/<vol_id>/`.
  - Rolls up corpus Parquets, `CORPUS_CONFUSION_RADAR.json`, and `manifest.json` via
    `write_corpus_postcorr_rollup(..., slug="ludwig_v_buch_der_medizin", public_safe=True)`.
  - Enforces hard §6 zero-path-leak & `human_verified=False` release assertions.
"""
from __future__ import annotations

import argparse
import json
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

EXPORT_ROOT = ROOT / "data/exports/ludwig_v_medizin_cpg261_272"
OUT_ROOT = EXPORT_ROOT / "layer2_postcorr"
VOLS_OUT = OUT_ROOT / "volumes"
CONF_DIR = ROOT / "data/eval/postcorr_confusions"
VOL_IDS = [f"cpg{n}" for n in range(261, 273)]


def _build_engine() -> MultiLanguagePostCorrector:
    cfg = PostCorrConfig(enable_viterbi_line=True)
    cm_map: dict[str, ConfusionModel] = {}
    for prof, fname in (
        ("german", "de_kanzlei_gold12.json"),
        ("latin", "em_gwalther_humanist.json"),
        ("french", "fr_cremma18_clean.json"),
        ("italian", "it_episearch_18c_hard.json"),
    ):
        fp = CONF_DIR / fname
        if fp.exists():
            cm_map[prof] = ConfusionModel.load(fp)
    return MultiLanguagePostCorrector(default_profile="german", confusion_by_profile=cm_map, config=cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical postcorr_l2_v1 batch pass across all 12 Ludwig V. codices")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    VOLS_OUT.mkdir(parents=True, exist_ok=True)
    ml = _build_engine()
    print(f"[LUDWIG V.] Scanning {len(VOL_IDS)} codices into {OUT_ROOT}...", flush=True)

    for idx, vid in enumerate(VOL_IDS, 1):
        vol_out = VOLS_OUT / vid
        mf_fp = vol_out / "manifest.json"
        if mf_fp.exists() and not args.force:
            mf0 = json.loads(mf_fp.read_text(encoding="utf-8"))
            if mf0.get("schema_version") == POSTCORR_L2_SCHEMA_VERSION and mf0.get("public_safe") is True:
                print(f"  [{idx:2d}/12] {vid} CACHED (A={mf0['tier_a_count']} B={mf0['tier_b_count']})", flush=True)
                continue

        in_fp = EXPORT_ROOT / vid / "pages_ocr.jsonl"
        if not in_fp.exists():
            raise FileNotFoundError(in_fp)
        t0 = time.perf_counter()
        res = ml.scan_pages_jsonl(in_fp)
        vocab_sz = sum(len(lx.word_freq) + len(lx.dict_forms) for lx in ml._lex_cache.values())
        elapsed = time.perf_counter() - t0
        summary = write_postcorr_bundle(
            res,
            vol_out,
            record_id=vid,
            title=f"Kurfürst Ludwig V. — Zwölfbändiges Buch der Medizin (Cod. Pal. germ. {vid[3:]})",
            input_path=in_fp,
            vocab_size=vocab_sz,
            elapsed_sec=elapsed,
            hints_max_items=40,
            hints_min_prob=0.82,
            public_safe=True,
        )
        tok = int((summary.get("stats") or {}).get("total_tokens") or 0)
        print(
            f"  [{idx:2d}/12] {vid} | {summary['pages_patched_rows']:4d} pp | tok={tok:7,d} | "
            f"A={summary['tier_a_count']:4d} B={summary['tier_b_count']:4d} abbr={summary['abbrev_count']:3d} | {elapsed:.2f}s",
            flush=True,
        )

    rollup = write_corpus_postcorr_rollup(
        OUT_ROOT,
        slug="ludwig_v_buch_der_medizin",
        volumes_dir=VOLS_OUT,
        record_ids=VOL_IDS,
        public_safe=True,
    )
    assert_postcorr_public_safe(OUT_ROOT)
    print(
        f"\n[LUDWIG V. POSTCORR_L2_V1 COMPLETE] {rollup['volumes_count']} vols | {rollup['pages_patched_rows']:,} pp | "
        f"{rollup['total_tokens']:,} tok | Tier-A={rollup['tier_a_total']:,} | Tier-B={rollup['tier_b_total']:,} | "
        f"Abbrev={rollup['abbrev_total']:,} | 0 leaks | {time.perf_counter() - t_all:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
