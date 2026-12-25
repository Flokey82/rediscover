"""Build the Commercial-Safe Multi-Script Scribe Library (`data/synth_lab/scribe_library/`).

Implements Track 3 (§14.6 item #6): harvests audited `CC0-1.0` / `CC-BY-4.0` zero-leakage
allograph banks across 6+ scripts (with `preserve_diacritics=True` on Greek & Latin for real
scribe-drawn accents/breathings), runs Tier-1/Tier-2 `backfill_missing_glyphs`, verifies
`commercial_safe == True` and `eval_overlap_count == 0`, renders per-scribe alphabet contact
sheets, and saves a unified `CATALOG.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.synth_lab.allograph_font import (
    backfill_missing_glyphs,
    describe_hand_style,
    harvest_allograph_bank,
    render_allograph_contact_sheet,
    render_living_font_line,
)
from rediscover.ocr.synth_lab.cursive_living_font import (
    render_cursive_european_line,
    render_joining_living_font_line,
)

OUT_ROOT = ROOT / "data/synth_lab/scribe_library"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

SCRIBE_SPECS: list[dict[str, Any]] = [
    {
        "bank_id": "latin_gothic_ccby",
        "source": ROOT / "data/corpora_htr/latin_catmus_textualis",
        "script": "latin",
        "license": "CC-BY-4.0",
        "preserve_diacritics": True,
        "max_lines": 180,
        "sample_text": "In principio erat verbum et deus erat",
    },
    {
        "bank_id": "latin_caroline_ccby",
        "source": ROOT / "data/corpora_htr/latin_catmus_caroline",
        "script": "latin",
        "license": "CC-BY-4.0",
        "preserve_diacritics": True,
        "max_lines": 180,
        "sample_text": "Medicina corporis et remedium febrium",
    },
    {
        "bank_id": "greek_palatine_10c_ccby",
        "source": ROOT / "data/corpora_htr/greek_palatine_anthology_10c",
        "script": "greek",
        "license": "CC-BY-4.0",
        "preserve_diacritics": True,
        "max_lines": 180,
        "sample_text": "καὶ λόγος σοφίας ἐν ἀρχῇ",
    },
    {
        "bank_id": "german_kurrent_dresden_ccby",
        "source": ROOT / "data/corpora_htr/s13_german_dresden_kurrent",
        "script": "latin",
        "license": "CC-BY-4.0",
        "preserve_diacritics": False,
        "max_lines": 160,
        "sample_text": "schreiben und berichten von der sach",
        "cursive_eu": True,
    },
    {
        "bank_id": "arabic_agapet_ccby",
        "source": ROOT / "data/corpora_htr/s13_arabic_agapet",
        "script": "arabic",
        "license": "CC-BY-4.0",
        "preserve_diacritics": False,
        "max_lines": 150,
        "sample_text": "بسم الله الرحمن الرحيم كتاب الطب",
        "joining": True,
    },
    {
        "bank_id": "syriac_onb_syr1_ccby",
        "source": ROOT / "data/corpora_htr/syriac_onb_syr1",
        "script": "syriac",
        "license": "CC-BY-4.0",
        "preserve_diacritics": False,
        "max_lines": 150,
        "sample_text": "ܒܪܫܝܬ ܐܝܬܘܗܝ ܗܘܐ ܡܠܬܐ",
        "joining": True,
    },
]


def main() -> int:
    catalog_entries: list[dict[str, Any]] = []
    showcase_strips: list[np.ndarray] = []

    for spec in SCRIBE_SPECS:
        bid = spec["bank_id"]
        src: Path = spec["source"]
        if not src.exists():
            print(f"[SKIP missing] {bid}: {src}", flush=True)
            continue
        print(f"\n[HARVEST] {bid} ({spec['script']}, {spec['license']}, preserve_diacritics={spec['preserve_diacritics']})...", flush=True)
        bank = harvest_allograph_bank(
            src,
            bank_id=bid,
            script=spec["script"],
            eval_root=ROOT / "data/eval",
            max_lines=spec["max_lines"],
            preserve_diacritics=spec["preserve_diacritics"],
            license_override=spec["license"],
            seed=42,
        )
        assert bank.eval_overlap_count == 0, f"Leakage detected in {bid}!"
        assert bank.commercial_safe, f"Non-commercial bank blocked: {bid} ({bank.license})"

        # Tier-2 paleographic backfill for Latin/Greek (zero external NC donors!)
        bf_stats: dict[str, Any] = {}
        if spec["script"] in ("latin", "greek") and len(bank.glyphs_by_char) >= 15:
            bank, bf_stats = backfill_missing_glyphs(
                bank,
                donor_banks=[],
                license_policy="commercial_safe",
            )

        bdir = OUT_ROOT / bid
        bdir.mkdir(parents=True, exist_ok=True)
        bank.save(bdir)
        sheet_path = bdir / f"{bid}_contact_sheet.jpg"
        try:
            render_allograph_contact_sheet(bank, sheet_path)
        except Exception as e:
            print(f"  [WARN sheet] {bid}: {e}", flush=True)

        # Render a showcase line strip for visual QC
        try:
            if spec.get("joining"):
                line = render_joining_living_font_line(bank, spec["sample_text"], script=spec["script"], seed=42)
            elif spec.get("cursive_eu"):
                line = render_cursive_european_line(bank, spec["sample_text"], seed=42)
            else:
                line = render_living_font_line(spec["sample_text"], bank, seed=42)
            strip = line.image_bgr
            th = 90
            tw = min(1100, max(240, int(round(strip.shape[1] * (th / max(1, strip.shape[0]))))))
            resized = cv2.resize(strip, (tw, th), interpolation=cv2.INTER_AREA)
            row = np.full((th + 28, 1140, 3), 245, dtype=np.uint8)
            cv2.rectangle(row, (0, 0), (1140, 26), (32, 36, 42), -1)
            cv2.putText(
                row,
                f"{bid} | {spec['script']} | {bank.license} | chars={len(bank.glyphs_by_char)} | glyphs={sum(len(v) for v in bank.glyphs_by_char.values())}",
                (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            row[28 : 28 + th, 20 : 20 + tw] = resized
            showcase_strips.append(row)
        except Exception as e:
            print(f"  [WARN render] {bid}: {e}", flush=True)

        style = describe_hand_style(bank) if len(bank.glyphs_by_char) >= 6 else {}
        entry = {
            "bank_id": bid,
            "script": bank.script,
            "is_rtl": bank.is_rtl,
            "license": bank.license,
            "commercial_safe": bank.commercial_safe,
            "zero_leakage_verified": bank.zero_leakage_verified,
            "eval_overlap_count": bank.eval_overlap_count,
            "preserve_diacritics": spec["preserve_diacritics"],
            "n_chars": len(bank.glyphs_by_char),
            "n_glyphs": sum(len(v) for v in bank.glyphs_by_char.values()),
            "hand_style": style.get("archetype", ""),
            "backfill_synthesized": bf_stats.get("synthesized_chars", 0) if isinstance(bf_stats, dict) else 0,
            "bank_dir": str(bdir.relative_to(ROOT)).replace("\\", "/"),
            "contact_sheet": str(sheet_path.relative_to(ROOT)).replace("\\", "/"),
        }
        catalog_entries.append(entry)
        print(
            f"  [OK] {bid}: {entry['n_chars']} chars, {entry['n_glyphs']} glyphs, "
            f"commercial_safe={entry['commercial_safe']}, eval_overlap={entry['eval_overlap_count']}",
            flush=True,
        )

    if showcase_strips:
        showcase = np.vstack(showcase_strips)
        cv2.imwrite(str(OUT_ROOT / "showcase_living_fonts.jpg"), showcase, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    cat_path = OUT_ROOT / "CATALOG.json"
    cat_path.write_text(
        json.dumps(
            {
                "version": 1,
                "commercial_safe_only": True,
                "total_banks": len(catalog_entries),
                "banks": catalog_entries,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Commercial Scribe Library catalog -> {cat_path} ({len(catalog_entries)} banks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
