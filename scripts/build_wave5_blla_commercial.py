"""Build Strictly Commercial-Safe Wave 5 Multi-Zone Archival BLLA Training Dataset.

Zero Non-Commercial (`NC`) or institutional-NC images anywhere in the pipeline:
  - Arabic:   RASAM (`Apache-2.0`) + Agapet (`CC-BY-4.0`)   [drops Muharaf PageXML NC-SA & PGP CUDL NC]
  - Greek:    EPARCHOS + Stavronikita 53/114/79 (`CC-BY-4.0`) [drops Nomikos BnF 1360]
  - Syriac:   ÖNB Cod. Syr. 1 + St. Mark's 36 (`CC-BY-4.0`)   [drops Nomikos Alqosh 65]
  - French:   CREMMA-17 + CREMMA-18 (`CC-BY-4.0`)             [drops EpiSearch Internet Culturale NC]
  - Latin:    Rudolf Gwalther 16c (`CC-BY-4.0`)
  - German:   ICFHR 2016 + BBAW + BBAW Water-Damaged + Kurrent (`CC-BY-4.0` / `MIT`)
  - Synth:    120 procedural `Apache-2.0` multi-zone archival pages using ONLY lines cropped from
              the commercial-safe real pages above.

Effective license of trained weights from stock `blla.mlmodel` (`Apache-2.0`): `CC-BY-4.0`.
Strictly enforces stock `blla.mlmodel`'s 4-channel class schema (`TextRegion` -> `text`,
`TextLine` -> `default`) for `ketos segtrain --resize fail` and global eval MD5/stem quarantine.
"""

from __future__ import annotations

import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_wave4_blla_dataset import (
    WEIGHTS_JSON,
    _apply_photometric_archival_polish,
    _extract_real_regions,
    _is_quarantined,
    _resolve_image_for_xml,
    _write_blla_normalized_xml,
)
from rediscover.ocr.datasets.preflight import collect_eval_quarantine_index
from rediscover.ocr.datasets.registry import (
    COMMERCIAL_SAFE_HF_REPO,
    compute_effective_model_license,
    validate_hf_release_target,
)
from rediscover.ocr.synth_lab.layout_synth import (
    LineSample,
    _draw_qc_overlay,
    _read_bgr,
    synthesize_layout_page,
)

OUT_DIR = Path("data/ft_blla_wave5_commercial")

# (tag, directory, target_pages, registry_dataset_id, allowed_stem_substrings, blocked_stem_substrings)
COMMERCIAL_REAL_SOURCES: list[tuple[str, Path, int, str, tuple[str, ...], tuple[str, ...]]] = [
    ("arabic_rasam", Path("data/ft_arabic_doc_v4/rasam_page"), 55, "arabic_rasam2_extra", (), ("pgp", "muharaf")),
    ("arabic_agapet", Path("data/ft_arabic_doc_v6_clean"), 60, "s13_arabic_agapet", ("agapet",), ("pgp", "muharaf")),
    ("greek_comm", Path("data/ft_greek_byz_ren_v1"), 45, "greek_eparchos_16c", (), ("bnf", "nomikos", "hpgtr")),
    ("syriac_comm", Path("data/ft_syriac_codex_v2"), 45, "syriac_onb_syr1", (), ("alqosh", "nomikos")),
    ("french_cremma", Path("data/ft_western_em_v2"), 35, "s13_french_cremma17", ("cremma",), ("episearch",)),
    ("latin_gwalther", Path("data/ft_western_em_v1"), 30, "em_gwalther_16c_humanist", (), ("episearch", "transcribo")),
    ("german_kanzlei", Path("data/ft_german_kanzlei_v2"), 40, "s13_german_bbaw_waterdamaged", (), ("stabs",)),
    ("german_kurrent", Path("data/ft_german_kurrent_v2"), 30, "s13_german_dresden_kurrent", (), ("stabs",)),
]


def main() -> int:
    # 0. License gate BEFORE touching a single pixel
    reg_ids = [src[3] for src in COMMERCIAL_REAL_SOURCES]
    audit = compute_effective_model_license(
        "Apache-2.0",
        reg_ids,
        extra_licenses=("CC-BY-4.0", "MIT", "Apache-2.0"),
    )
    ok, msg = validate_hf_release_target(COMMERCIAL_SAFE_HF_REPO, audit)
    if not ok:
        raise RuntimeError(f"License gate FAILED for blla_wave5_commercial: {msg}")
    print(f"[LICENSE GATE OK] Effective={audit['effective_license']} | Target={COMMERCIAL_SAFE_HF_REPO}")

    rng = random.Random(202605)
    qidx = collect_eval_quarantine_index(Path("data/eval"))
    print(
        f"[Quarantine] Loaded {len(qidx['stems'])} eval stems, "
        f"{len(qidx['norm_stems'])} norm stems, {len(qidx['md5s'])} MD5 hashes."
    )

    pages_dir = OUT_DIR / "pages"
    synth_dir = OUT_DIR / "synth_only"
    pages_dir.mkdir(parents=True, exist_ok=True)
    synth_dir.mkdir(parents=True, exist_ok=True)

    real_records: list[dict[str, Any]] = []
    line_pool: list[LineSample] = []
    quarantined_skipped = 0
    blocked_nc_skipped = 0

    for script_tag, src_dir, target_n, reg_id, allow_subs, block_subs in COMMERCIAL_REAL_SOURCES:
        if not src_dir.exists():
            print(f"[WARN] Missing source dir: {src_dir}")
            continue
        xmls = sorted(p for p in src_dir.rglob("*.xml") if not p.name.startswith("._"))
        rng.shuffle(xmls)
        kept_here = 0
        for xp in xmls:
            if kept_here >= target_n:
                break
            st_low = xp.stem.lower()
            if block_subs and any(b in st_low for b in block_subs):
                blocked_nc_skipped += 1
                continue
            if allow_subs and not any(a in st_low for a in allow_subs):
                continue
            try:
                root = ET.parse(xp).getroot()
            except Exception:
                continue
            page_el = next((el for el in root.iter() if el.tag.endswith("Page")), None)
            if page_el is None:
                continue
            ip = _resolve_image_for_xml(xp, page_el)
            if ip is None or not ip.exists():
                continue
            if _is_quarantined(ip, xp, qidx):
                quarantined_skipped += 1
                continue
            bgr = _read_bgr(ip)
            if bgr is None or bgr.shape[0] < 120 or bgr.shape[1] < 120:
                continue
            H, W = bgr.shape[:2]
            regs = _extract_real_regions(xp, W, H)
            n_lines = sum(len(r["lines"]) for r in regs)
            if n_lines < 3:
                continue

            stem = f"real_{script_tag}_{kept_here:03d}"
            img_name = f"{stem}.jpg"
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(
                pages_dir / img_name, format="JPEG", quality=92
            )
            written_lines = _write_blla_normalized_xml(pages_dir / f"{stem}.xml", img_name, W, H, regs)
            if written_lines < 3:
                (pages_dir / img_name).unlink(missing_ok=True)
                (pages_dir / f"{stem}.xml").unlink(missing_ok=True)
                continue

            real_records.append(
                {
                    "stem": stem,
                    "kind": "real",
                    "script": script_tag,
                    "registry_id": reg_id,
                    "source_xml": str(xp),
                    "lines": written_lines,
                }
            )
            kept_here += 1

            if len(line_pool) < 950:
                flat_lines = [ln for r in regs for ln in r["lines"] if ln.get("text")]
                rng.shuffle(flat_lines)
                for li, ln in enumerate(flat_lines[:4]):
                    xs = [p[0] for p in ln["polygon"]]
                    ys = [p[1] for p in ln["polygon"]]
                    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                    if (x1 - x0) >= 24 and (y1 - y0) >= 14:
                        crop = bgr[y0:y1, x0:x1].copy()
                        line_pool.append(LineSample(image_bgr=crop, text=ln["text"], source_id=f"{stem}_l{li}"))

        print(f"  [Real CC-BY/Apache] {script_tag:16s}: kept {kept_here:3d} pages (pool={len(line_pool)})")

    weights_doc = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    layout_mix: dict[str, float] = weights_doc["recommended_layout_synth_mix"]
    total_synth = 120
    tmpl_schedule: list[str] = []
    for tmpl, w in layout_mix.items():
        tmpl_schedule.extend([tmpl] * max(1, int(round(w * total_synth))))
    while len(tmpl_schedule) < total_synth:
        tmpl_schedule.append("marginal_glosses")
    tmpl_schedule = tmpl_schedule[:total_synth]

    print(f"[Synth] Generating {len(tmpl_schedule)} commercial-safe multi-zone pages from {len(line_pool)} lines...")
    synth_records: list[dict[str, Any]] = []
    qc_by_tmpl: dict[str, np.ndarray] = {}
    tmpl_counts: dict[str, int] = {}

    for idx, tmpl in enumerate(tmpl_schedule):
        w = rng.choice([1100, 1200, 1300])
        h = rng.choice([1450, 1600, 1700])
        canvas, regions = synthesize_layout_page(line_pool, tmpl, width=w, height=h, seed=5200 + idx * 31)
        canvas = _apply_photometric_archival_polish(canvas, tmpl, seed=9500 + idx * 17)

        stem = f"synth_{idx:03d}_{tmpl}"
        img_name = f"{stem}.jpg"
        jpg_quality = rng.randint(76, 92)
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        pil_img.save(pages_dir / img_name, format="JPEG", quality=jpg_quality)
        pil_img.save(synth_dir / img_name, format="JPEG", quality=jpg_quality)

        written_lines = _write_blla_normalized_xml(pages_dir / f"{stem}.xml", img_name, w, h, regions)
        tmpl_counts[tmpl] = tmpl_counts.get(tmpl, 0) + 1
        synth_records.append(
            {
                "stem": stem,
                "kind": "synth_layout",
                "template": tmpl,
                "lines": written_lines,
                "width": w,
                "height": h,
            }
        )
        if tmpl not in qc_by_tmpl:
            ov = _draw_qc_overlay(canvas, regions)
            thumb = cv2.resize(ov, (420, 560), interpolation=cv2.INTER_AREA)
            cv2.putText(thumb, tmpl, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 4)
            cv2.putText(thumb, tmpl, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            qc_by_tmpl[tmpl] = thumb

    qc_order = list(layout_mix.keys())
    thumbs = [qc_by_tmpl[t] for t in qc_order if t in qc_by_tmpl]
    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * 560, cols * 420, 3), 24, dtype=np.uint8)
    for ti, th in enumerate(thumbs):
        r, c = divmod(ti, cols)
        sheet[r * 560 : (r + 1) * 560, c * 420 : (c + 1) * 420] = th
    qc_path = OUT_DIR / "qc_sheet_wave5_commercial_layout.jpg"
    Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(qc_path, format="JPEG", quality=92)

    # Full stratified 90/10 split + fast ~180-page balanced training subset (~25 min on 890M ROCm GPU)
    rng.shuffle(real_records)
    rng.shuffle(synth_records)
    n_val_real = max(12, int(round(len(real_records) * 0.10)))
    n_val_synth = max(8, int(round(len(synth_records) * 0.10)))
    val_recs = real_records[:n_val_real] + synth_records[:n_val_synth]
    train_recs = real_records[n_val_real:] + synth_records[n_val_synth:]
    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    (OUT_DIR / "train_list.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in train_recs) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "val_list.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in val_recs) + "\n", encoding="utf-8"
    )

    # Balanced ~180-page training split (126 real + 54 synth = 70/30, matching Wave 4's sweet spot!)
    real_train = [r for r in train_recs if r["kind"] == "real"]
    synth_train = [r for r in train_recs if r["kind"] == "synth_layout"]
    fast_train = real_train[:126] + synth_train[:54]
    rng.shuffle(fast_train)
    fast_val = val_recs[:30]
    (OUT_DIR / "train_wave5_180.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in fast_train) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "val_wave5_30.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in fast_val) + "\n", encoding="utf-8"
    )

    manifest = {
        "commercial_safe": True,
        "effective_license": audit["effective_license"],
        "target_hf_repo": COMMERCIAL_SAFE_HF_REPO,
        "total_pages": len(real_records) + len(synth_records),
        "real_pages": len(real_records),
        "synth_layout_pages": len(synth_records),
        "train_pages_full": len(train_recs),
        "val_pages_full": len(val_recs),
        "train_pages_fast": len(fast_train),
        "val_pages_fast": len(fast_val),
        "quarantined_eval_pages_skipped": quarantined_skipped,
        "blocked_nc_pages_skipped": blocked_nc_skipped,
        "line_pool_size": len(line_pool),
        "synth_template_counts": tmpl_counts,
        "blla_class_schema": {"baselines": ["default"], "regions": ["text"]},
        "qc_sheet": str(qc_path),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
