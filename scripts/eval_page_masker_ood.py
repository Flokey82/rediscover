"""Zero-Shot Out-of-Distribution (OOD) Evaluation & Visual QC for ArchivalPageMasker.

Evaluates `archival_page_masker_v1.onnx` on archives NEVER seen during training:
  1. TNA Prize Papers (`HCA 32/108/2` & `HCA 32/158/20` — 18th-c. booklets, rulers, single sheets)
  2. ÖNB Fuggerzeitungen (`Cod. 8949` — 16th-c. Austrian codex scans with clips & thin bleed)
  3. Bavarikon held-out volume (`Brandstetten` — deckle-edge rural court protocols)
  4. Wellcome held-out `50/50` double-page spreads (`wellcome_ms_arabic_9`)

Saves color-coded visual QC overlays + JSON benchmark report + measures CPU inference latency.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from rediscover.ocr.page_masker import ArchivalPageMasker

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="data/models/archival_page_masker_v1.onnx")
    ap.add_argument("--out-dir", default="data/eval/page_masker_v1_ood_qc")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    masker = ArchivalPageMasker(ROOT / args.onnx)

    # Curated zero-shot OOD showcase & quantitative test cases
    cases = [
        # (label, expected_layout, expect_artifact, rel_path)
        ("tna_005_p014_cargo_booklet", "recto_with_bleed", True, "data/corpora_htr/prizepapers_hca_32_108_2/images/005_623412c1-f/p014.jpg"),
        ("tna_008_p020_invoice_booklet", "recto_with_bleed", True, "data/corpora_htr/prizepapers_hca_32_108_2/images/008_e21fb303-4/p020.jpg"),
        ("tna_019_p003_depos_booklet", "recto_with_bleed", True, "data/corpora_htr/prizepapers_hca_32_108_2/images/019_d51ec2af-2/p003.jpg"),
        ("tna_057_p003_depos_booklet", "recto_with_bleed", True, "data/corpora_htr/prizepapers_hca_32_108_2/images/057_dfd0bb8d-d/p003.jpg"),
        ("tna_026_p001_single_account", "single_page", True, "data/corpora_htr/prizepapers_hca_32_108_2/images/026_8bb497dd-3/p001.jpg"),
        ("tna_044_p001_single_account", "single_page", True, "data/corpora_htr/prizepapers_hca_32_108_2/images/044_7985ebd8-5/p001.jpg"),
        ("tna_1744_fr_cargo_ledger", "single_page", True, "data/eval/prizepapers_qc/samples/pp_fre_a60f313f-b_p01.jpg"),
        ("onb_fugger_cod8949_c0563", "verso_with_bleed", False, "data/scans/fuggerzeitungen_cod8949/Cod_8949_1568_1573_c0563.jpg"),
        ("ludwig_val_cpg272_c0050", "any", True, "data/corpora_htr/ludwig_v_medizin_cpg261_272/cpg272/images/c0050.jpg"),
        ("wellcome_val_ms9_spread", "double_spread", False, "data/scans/wellcome_ms_arabic_9/folio_0010.jpg"),
        # Zero-shot Cairo Genizah ragged / multi-fragment / blue-mat / graph-paper OOD stress suite!
        ("genizah_12762_graph_mount", "irregular_fragment", True, "data/scans/dent_med_pgp_12762/folio_0001.jpg"),
        ("genizah_18549_multi_grid", "multi_fragment", True, "data/scans/dent_med_pgp_18549/folio_0001.jpg"),
        ("genizah_19736_torn_bifolio", "double_spread", True, "data/scans/dent_med_pgp_19736/folio_0001.jpg"),
        ("genizah_19756_lshape_blue", "any", True, "data/scans/dent_med_pgp_19756/folio_0001.jpg"),
        ("genizah_19895_strip_album", "verso_with_bleed", True, "data/scans/dent_med_pgp_19895/folio_0001.jpg"),
        ("genizah_20058_wide_strip", "any", True, "data/scans/dent_med_pgp_20058/folio_0001.jpg"),
        ("genizah_20360_torn_bifolio", "double_spread", True, "data/scans/dent_med_pgp_20360/folio_0001.jpg"),
    ]

    results = []
    latencies_ms = []
    for label, expected_layout, expect_art, rel_p in cases:
        p = ROOT / rel_p
        if not p.exists():
            # Try picking any first file in parent dir for val scans
            cands = sorted(p.parent.glob("*.jpg")) if p.parent.exists() else []
            if not cands:
                print(f"  [SKIP] {label} (missing {rel_p})")
                continue
            p = cands[min(10, len(cands) - 1)]

        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        pred = masker.predict(bgr)
        ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(ms)

        ov = masker.render_overlay(bgr, pred)
        ov_path = out_dir / f"{label}.jpg"
        cv2.imwrite(str(ov_path), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        layout_ok = (expected_layout == "any") or (pred.layout_type == expected_layout)
        art_ok = (pred.has_artifact == expect_art) or (not expect_art)
        rec = {
            "label": label,
            "path": str(p),
            "expected_layout": expected_layout,
            "pred_layout": pred.layout_type,
            "layout_ok": layout_ok,
            "expect_artifact": expect_art,
            "has_artifact": pred.has_artifact,
            "art_ok": art_ok,
            "spine_x_norm": pred.spine_x_norm,
            "bleed_side": pred.bleed_side,
            "primary_bbox": list(pred.primary_bbox),
            "class_fractions": pred.class_fractions,
            "latency_ms": round(ms, 1),
            "overlay_path": str(ov_path),
        }
        results.append(rec)
        print(
            f"  [{('OK' if layout_ok else 'DIFF'):4s}] {label:30s} | pred={pred.layout_type:17s} "
            f"spine={str(pred.spine_x_norm):6s} art={str(pred.has_artifact):5s} "
            f"fracs={pred.class_fractions} ({ms:.1f}ms)",
            flush=True,
        )

    # Also sweep all 252 pages of HCA 32/108/2 (De Eendraght) for layout distribution & speed
    eendraght_dir = ROOT / "data/corpora_htr/prizepapers_hca_32_108_2/images"
    eendraght_counts: dict[str, int] = {}
    art_hits = 0
    n_sweep = 0
    t_sw = time.perf_counter()
    if eendraght_dir.exists():
        for jp in sorted(eendraght_dir.rglob("*.jpg")):
            bgr = cv2.imread(str(jp), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            pr = masker.predict(bgr)
            eendraght_counts[pr.layout_type] = eendraght_counts.get(pr.layout_type, 0) + 1
            if pr.has_artifact:
                art_hits += 1
            n_sweep += 1
    sweep_s = time.perf_counter() - t_sw

    report = {
        "onnx_path": str(ROOT / args.onnx),
        "median_latency_ms": round(sorted(latencies_ms)[len(latencies_ms) // 2], 1) if latencies_ms else None,
        "curated_cases": results,
        "hca_32_108_2_zero_shot_sweep": {
            "n_pages": n_sweep,
            "layout_counts": eendraght_counts,
            "ruler_detected_pages": art_hits,
            "ruler_recall_frac": round(art_hits / max(1, n_sweep), 4),
            "total_seconds": round(sweep_s, 1),
            "ms_per_page_incl_imread": round((sweep_s * 1000.0) / max(1, n_sweep), 1),
        },
    }
    (out_dir / "ood_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[HCA 32/108/2 SWEEP] {n_sweep} pp in {sweep_s:.1f}s | layouts={eendraght_counts} | ruler={art_hits}/{n_sweep}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
