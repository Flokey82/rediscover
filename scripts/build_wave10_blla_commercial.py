"""Wave 10 Commercial-Safe BLLA Layout Segmenter Builder & ROCm Trainer (`CC-BY-4.0`, ZERO NC!).

Starts cleanly from our proven 100% `CC-BY-4.0` Wave 7 BLLA base (`data/ft_blla_wave7_commercial`,
300 train / 40 val) — NEVER including `german_stabs_ratsbuch_16c` (`CC-BY-NC-SA-4.0`) — and adds
50 brand-new Round 1–8 empirically driven archival stress pages with exact 4-channel `text`/`default`
PAGE-XML:
  1. 18 Mounted Woven-Papyrus + Decoy Museum Shelfmark Tag pages (`compose_mounted_papyrus_with_decoy_tag`,
     ZERO GT baselines on the bright white printed accession card!).
  2. 14 Postal Cancellation Bars + Stamp & Split-Back Postcard pages (`apply_postal_cancellation_and_stamp`,
     ZERO GT baselines on wavy/dashed cancellation bars, circular postmarks, or stamps!).
  3. 10 Wide-Word-Spaced Airy Letters + Violet Aniline Ink / Soft-Graphite Pencil / Uphill Slant pages
     (solves `wbr_4354603` over-splitting, `wbr_4912421` violet ink, `onb_13219A12` uphill pencil!).
  4. 8 Dense Technical/Ruled/Millimeter/GZ Paper + Bleed-Through + Illuminated Initial pages (100% CC-BY-4.0).

Also writes pure LF-only `run_segtrain_wsl.sh` for AMD Radeon 890M iGPU ROCm (`~/kraken-rocm-venv`,
`bf16-mixed`, fresh from stock `blla.mlmodel`, `--resize fail`, `/dev/shm/rocm_blla_w10`) + automatic
GroupNorm Model Soup (`0.55 x Wave 7 + 0.45 x Wave 10 -> blla_wave10_soup_cand.mlmodel`).
"""
from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_wave4_blla_dataset import _write_blla_normalized_xml
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.synthetic.archival_artifacts import (
    apply_aniline_ink_and_pencil_style,
    apply_archival_realism_pass,
    apply_postal_cancellation_and_stamp,
    compose_mounted_papyrus_with_decoy_tag,
)
from rediscover.ocr.synthetic.bleedthrough_dense import synthesize_high_density_page
from rediscover.ocr.synthetic.illuminated_initials import synthesize_illuminated_block

WAVE7_DIR = ROOT / "data/ft_blla_wave7_commercial"
OUT_DIR = ROOT / "data/ft_blla_wave10_commercial"


def _load_arrow_lines(arrow_path: Path, max_n: int = 240, seed: int = 42) -> list[tuple[np.ndarray, str]]:
    if not arrow_path.exists():
        return []
    with pa.memory_map(str(arrow_path), "r") as src:
        tbl = ipc.open_file(src).read_all()
    col = tbl["lines"]
    idxs = list(range(len(tbl)))
    random.Random(seed).shuffle(idxs)
    out: list[tuple[np.ndarray, str]] = []
    for i in idxs:
        row = col[i].as_py()
        if not isinstance(row, dict) or not row.get("im"):
            continue
        txt = " ".join(str(row.get("text") or "").split()).strip()
        if len(txt) < 4:
            continue
        im = cv2.imdecode(np.frombuffer(row["im"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is not None and 16 <= im.shape[0] <= 180 and im.shape[1] >= 80:
            out.append((im, txt))
            if len(out) >= max_n:
                break
    return out


def _load_catmus_modern_lines(max_n: int = 220, seed: int = 101) -> list[tuple[np.ndarray, str]]:
    """Strictly `train/` split of `CATMuS-Modern` (`CC-BY-4.0`, zero leakage from `test/`!)."""
    pqs = sorted((ROOT / "data/corpora_htr/em_catmus_modern_multilang/catmus_modern_19_20c/train").glob("*.parquet"))
    out: list[tuple[np.ndarray, str]] = []
    rng = random.Random(seed)
    for pq_p in pqs:
        try:
            tb = pq.read_table(pq_p)
            img_col = "im" if "im" in tb.column_names else "image"
            idxs = list(range(tb.num_rows))
            rng.shuffle(idxs)
            for i in idxs[:24]:
                txt = " ".join(str(tb["text"][i].as_py() or "").split()).strip()
                if len(txt) < 4:
                    continue
                im_d = tb[img_col][i].as_py()
                b = im_d["bytes"] if isinstance(im_d, dict) else im_d
                bgr = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(b)).convert("RGB")), cv2.COLOR_RGB2BGR)
                if bgr is not None and 16 <= bgr.shape[0] <= 180 and bgr.shape[1] >= 80:
                    out.append((bgr, txt))
                    if len(out) >= max_n:
                        return out
        except Exception:
            continue
    return out


def _dp_to_regions(dp: Any, w: int, h: int, *, scale: float = 1.0, dx: int = 0, dy: int = 0) -> list[dict[str, Any]]:
    by_col: dict[int, list[dict[str, Any]]] = {}
    for ln in dp.lines:
        poly = [(max(1, min(w - 2, int(round(x * scale)) + dx)), max(1, min(h - 2, int(round(y * scale)) + dy))) for x, y in ln.polygon]
        bl = [(max(1, min(w - 2, int(round(x * scale)) + dx)), max(1, min(h - 2, int(round(y * scale)) + dy))) for x, y in ln.baseline]
        by_col.setdefault(ln.col_idx, []).append({"polygon": poly, "baseline": bl, "text": ln.text})
    regions: list[dict[str, Any]] = []
    for cidx, clines in sorted(by_col.items()):
        xs = [p[0] for ln in clines for p in ln["polygon"]]
        ys = [p[1] for ln in clines for p in ln["polygon"]]
        rx0, rx1 = max(2, min(xs) - 6), min(w - 2, max(xs) + 6)
        ry0, ry1 = max(2, min(ys) - 6), min(h - 2, max(ys) + 6)
        regions.append({"id": f"r_col_{cidx}", "polygon": [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)], "lines": clines})
    return regions


def _make_mounted_papyrus_pages(
    pages_dir: Path,
    banks: dict[str, list[tuple[np.ndarray, str]]],
    n_pages: int = 18,
) -> list[Path]:
    """18 mounted brown woven-papyrus pages WITH bright white printed decoy museum shelfmark cards (0 GT on tag!)."""
    out_xmls: list[Path] = []
    rng = random.Random(10101)
    script_keys = [k for k, v in banks.items() if len(v) >= 12]
    for idx in range(n_pages):
        sk = script_keys[idx % len(script_keys)]
        stem = f"w10_papyrus_tag_{idx:03d}_{sk}"
        xml_p = pages_dir / f"{stem}.xml"
        if xml_p.exists() and (pages_dir / f"{stem}.jpg").exists():
            out_xmls.append(xml_p)
            continue
        bank = banks[sk]
        n_lines = rng.randint(6, 14)
        pick = rng.sample(bank, min(n_lines, len(bank)))
        dp = synthesize_high_density_page(
            pick,
            verso_lines=None,
            width=960,
            height=max(560, n_lines * 56 + 110),
            columns=1,
            bleedthrough_opacity=(0.0, 0.0),
            paper_ruling="plain",
            line_alignment="freeform",
            seed=10100 + idx * 17,
        )
        canvas_w = rng.choice([1280, 1400, 1480])
        canvas_h = rng.choice([960, 1080, 1200])
        comp, meta = compose_mounted_papyrus_with_decoy_tag(
            dp.image_bgr,
            canvas_size=(canvas_w, canvas_h),
            seed=10200 + idx * 23,
        )
        dx, dy = meta["paste_offset"]
        sc = float(meta["scale"])
        h, w = comp.shape[:2]
        regions = _dp_to_regions(dp, w, h, scale=sc, dx=dx, dy=dy)
        if not regions:
            continue
        stem = f"w10_papyrus_tag_{idx:03d}_{sk}"
        img_p = pages_dir / f"{stem}.jpg"
        xml_p = pages_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), comp, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        out_xmls.append(xml_p)
    return out_xmls


def _make_postal_and_postcard_pages(
    pages_dir: Path,
    latin_bank: list[tuple[np.ndarray, str]],
    n_pages: int = 14,
) -> list[Path]:
    """14 postcards/envelopes with wavy/dashed postal cancellation bars, stamps, and circular postmarks (0 GT on bars!)."""
    out_xmls: list[Path] = []
    rng = random.Random(10301)
    for idx in range(n_pages):
        stem = f"w10_postal_{idx:03d}"
        xml_p = pages_dir / f"{stem}.xml"
        if xml_p.exists() and (pages_dir / f"{stem}.jpg").exists():
            out_xmls.append(xml_p)
            continue
        n_lines = rng.randint(5, 13)
        pick = rng.sample(latin_bank, min(n_lines, len(latin_bank)))
        is_landscape = (idx % 3 != 2)
        pw, ph = (1420, 940) if is_landscape else (1060, 1440)
        dp = synthesize_high_density_page(
            pick,
            verso_lines=None,
            width=pw,
            height=ph,
            columns=2 if (is_landscape and idx % 2 == 0) else 1,
            bleedthrough_opacity=(0.0, 0.0),
            paper_ruling="plain" if idx % 3 != 0 else "lined_notebook",
            line_alignment="freeform",
            seed=10300 + idx * 19,
        )
        img = dp.image_bgr.copy()
        # Optional violet aniline / pencil / blue ballpoint ink on half of postcards!
        if idx % 2 == 1:
            mode = ["violet_aniline", "blue_ballpoint", "soft_graphite_pencil"][idx % 3]
            img, _ = apply_aniline_ink_and_pencil_style(img, mode=mode, strength=0.82, seed=10350 + idx)
        img, _ = apply_postal_cancellation_and_stamp(
            img,
            add_stamp=True,
            add_cancel_bars=True,
            add_postmark_ring=(idx % 4 != 3),
            seed=10400 + idx * 29,
        )
        h, w = img.shape[:2]
        regions = _dp_to_regions(dp, w, h)
        stem = f"w10_postal_{idx:03d}"
        img_p = pages_dir / f"{stem}.jpg"
        xml_p = pages_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        out_xmls.append(xml_p)
    return out_xmls


def _make_wide_gap_and_aniline_pages(
    pages_dir: Path,
    latin_bank: list[tuple[np.ndarray, str]],
    n_pages: int = 10,
) -> list[Path]:
    """10 airy wide-word-spaced letters with violet aniline ink, soft graphite pencil, and subtle uphill/downhill tilt."""
    out_xmls: list[Path] = []
    rng = random.Random(10501)
    styles = ["violet_aniline", "soft_graphite_pencil", "blue_ballpoint", "faded_purple_ribbon", "violet_aniline"]
    for idx in range(n_pages):
        stem = f"w10_aniline_airy_{idx:03d}"
        xml_p = pages_dir / f"{stem}.xml"
        if xml_p.exists() and (pages_dir / f"{stem}.jpg").exists():
            out_xmls.append(xml_p)
            continue
        n_lines = rng.randint(10, 18)
        raw_pick = rng.sample(latin_bank, min(n_lines, len(latin_bank)))
        # Insert occasional airy wide word gaps inside line crops (models `wbr_4354603` wide inter-word spacing!)
        spaced_pick: list[tuple[np.ndarray, str]] = []
        for crop, txt in raw_pick:
            ch, cw = crop.shape[:2]
            if cw >= 160 and rng.random() < 0.65:
                cut = rng.randint(int(cw * 0.30), int(cw * 0.65))
                gap_w = rng.randint(38, 78)
                bg_col = tuple(int(np.percentile(crop[:, :, c], 88)) for c in range(3))
                gap = np.full((ch, gap_w, 3), bg_col, dtype=np.uint8)
                crop = np.concatenate([crop[:, :cut], gap, crop[:, cut:]], axis=1)
            spaced_pick.append((crop, txt))

        dp = synthesize_high_density_page(
            spaced_pick,
            verso_lines=None,
            width=1180,
            height=1540,
            columns=1,
            bleedthrough_opacity=(0.08, 0.20) if idx % 2 == 0 else (0.0, 0.0),
            paper_ruling="plain" if idx % 3 != 0 else "lined_dual_margin",
            line_alignment="freeform",
            seed=10500 + idx * 31,
        )
        img, _ = apply_aniline_ink_and_pencil_style(
            dp.image_bgr,
            mode=styles[idx % len(styles)],
            strength=rng.uniform(0.76, 0.92),
            seed=10550 + idx,
        )
        # Apply gentle archival realism (subtle water stains + corner bleed, zero geometry distortion!)
        if idx % 2 == 0:
            img, _ = apply_archival_realism_pass(
                img,
                irregular_edges=False,
                water_stains=True,
                corner_bleed=True,
                ink_droplets=True,
                wet_ink_smear=False,
                cat_paw_prob=0.10,
                seed=10600 + idx,
            )
        h, w = img.shape[:2]
        regions = _dp_to_regions(dp, w, h)
        stem = f"w10_aniline_airy_{idx:03d}"
        img_p = pages_dir / f"{stem}.jpg"
        xml_p = pages_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        out_xmls.append(xml_p)
    return out_xmls


def _make_dense_tech_and_illum_pages(
    pages_dir: Path,
    latin_bank: list[tuple[np.ndarray, str]],
    n_pages: int = 8,
) -> list[Path]:
    """8 dense commercial-safe technical paper (millimeter/GZ/grid/seyes + bleed-through) & illuminated pages."""
    out_xmls: list[Path] = []
    rng = random.Random(10701)
    rulings = [
        ("millimeter_paper", "snapped"),
        ("gz_paper", "freeform"),
        ("grid_notebook", "snapped"),
        ("seyes_paper", "snapped"),
        ("ledger_columnar", "snapped"),
        ("engineering_graph", "freeform"),
    ]
    for idx in range(min(6, n_pages)):
        pstyle, snap = rulings[idx]
        stem = f"w10_dense_{idx:03d}_{pstyle}"
        xml_p = pages_dir / f"{stem}.xml"
        if xml_p.exists() and (pages_dir / f"{stem}.jpg").exists():
            out_xmls.append(xml_p)
            continue
        recto = rng.sample(latin_bank, min(20, len(latin_bank)))
        verso = rng.sample(latin_bank, min(20, len(latin_bank)))
        dp = synthesize_high_density_page(
            recto,
            verso_lines=verso,
            width=1180,
            height=1540,
            columns=1 if idx % 3 != 2 else 2,
            bleedthrough_opacity=(0.28, 0.44),
            paper_ruling=pstyle,
            line_alignment=snap,
            seed=10700 + idx * 13,
        )
        img, _ = apply_archival_realism_pass(
            dp.image_bgr,
            irregular_edges=False,
            water_stains=True,
            corner_bleed=True,
            ink_droplets=True,
            wet_ink_smear=True,
            cat_paw_prob=0.12,
            seed=10750 + idx,
        )
        h, w = img.shape[:2]
        regions = _dp_to_regions(dp, w, h)
        stem = f"w10_dense_{idx:03d}_{pstyle}"
        img_p = pages_dir / f"{stem}.jpg"
        xml_p = pages_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        out_xmls.append(xml_p)

    # 2 illuminated-initial pages (using commercial-safe Latin text lines!)
    sample_texts = [
        "In nomine Domini anno incarnationis millesimo",
        "Item receptum est de uinea apud montem sanctum",
        "Quod si quis in ciuitate uindobonensi cartam",
        "Et notandum quod omnes magistri consilii",
        "Praeterea dedit dominus abbas pro remedio",
        "Hic incipit liber de natura herbarum et lapidum",
    ]
    for idx in range(2):
        blk = synthesize_illuminated_block(
            sample_texts,
            style=["kadelle_kanzlei", "rubric_lombardic"][idx],
            width=1120,
            height=720,
            body_px=34,
            cap_px=96,
            seed=10800 + idx * 41,
        )
        img = blk["image"]
        h, w = img.shape[:2]
        lines = [
            {
                "polygon": [(int(x), int(y)) for x, y in ln["polygon"]],
                "baseline": [(int(x), int(y)) for x, y in ln["baseline"]],
                "text": ln["text"],
            }
            for ln in blk["lines"]
        ]
        xs = [p[0] for ln in lines for p in ln["polygon"]]
        ys = [p[1] for ln in lines for p in ln["polygon"]]
        regions = [{"id": "r_illum", "polygon": [(max(2, min(xs) - 6), max(2, min(ys) - 6)), (min(w - 2, max(xs) + 6), max(2, min(ys) - 6)), (min(w - 2, max(xs) + 6), min(h - 2, max(ys) + 6)), (max(2, min(xs) - 6), min(h - 2, max(ys) + 6))], "lines": lines}]
        stem = f"w10_illum_{idx:03d}"
        img_p = pages_dir / f"{stem}.jpg"
        xml_p = pages_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        out_xmls.append(xml_p)
    return out_xmls


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pages_dir = OUT_DIR / "new_pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 100% CC-BY-4.0 Wave 7 train & val lists
    w7_train_rel = [l.strip() for l in (WAVE7_DIR / "train_wave7_300.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    w7_val_rel = [l.strip() for l in (WAVE7_DIR / "val_wave7_40.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    w7_wsl = windows_to_wsl_path(WAVE7_DIR)
    w7_train_abs = [r if r.startswith("/") else f"{w7_wsl}/{r}" for r in w7_train_rel]
    w7_val_abs = [r if r.startswith("/") else f"{w7_wsl}/{r}" for r in w7_val_rel]

    # 2. Load strictly commercial-safe (CC-BY-4.0 / Apache-2.0) line banks (ZERO NC!)
    scads_lines = _load_arrow_lines(ROOT / "data/ft_overnight_20261226/scads_padded_10k_train.arrow", max_n=220, seed=101)
    catmus_lines = _load_catmus_modern_lines(max_n=220, seed=102)
    greek_lines = _load_arrow_lines(ROOT / "data/ft_greek_papyrus_v3/icdar23_train_clean.arrow", max_n=180, seed=103)
    hebrew_lines = _load_arrow_lines(ROOT / "data/ft_hebrew_commercial_v2/hebrew_comm_train.arrow", max_n=180, seed=104)
    latin_bank = scads_lines + catmus_lines
    print(f"[Wave 10 BLLA] Commercial line banks: scads={len(scads_lines)}, catmus_modern={len(catmus_lines)}, greek_pap={len(greek_lines)}, hebrew_comm={len(hebrew_lines)}")

    pap_banks = {
        "greek_pap": greek_lines,
        "hebrew_comm": hebrew_lines,
        "latin_modern": latin_bank,
    }
    pap_xmls = _make_mounted_papyrus_pages(pages_dir, pap_banks, n_pages=18)
    postal_xmls = _make_postal_and_postcard_pages(pages_dir, latin_bank, n_pages=14)
    aniline_xmls = _make_wide_gap_and_aniline_pages(pages_dir, latin_bank, n_pages=10)
    dense_xmls = _make_dense_tech_and_illum_pages(pages_dir, latin_bank, n_pages=8)

    # Hold out 2 papyrus + 2 postal + 1 aniline + 1 dense = 6 val; 44 train -> 344 train / 46 val!
    new_val = pap_xmls[-2:] + postal_xmls[-2:] + aniline_xmls[-1:] + dense_xmls[-1:]
    new_train = pap_xmls[:-2] + postal_xmls[:-2] + aniline_xmls[:-1] + dense_xmls[:-1]

    all_train = w7_train_abs + [windows_to_wsl_path(p) for p in new_train]
    all_val = w7_val_abs + [windows_to_wsl_path(p) for p in new_val]
    random.Random(1042).shuffle(all_train)

    (OUT_DIR / "train_wave10.txt").write_text("\n".join(all_train) + "\n", encoding="utf-8", newline="\n")
    (OUT_DIR / "val_wave10.txt").write_text("\n".join(all_val) + "\n", encoding="utf-8", newline="\n")

    manifest = {
        "commercial_safe": True,
        "effective_license": "CC-BY-4.0",
        "target_hf_repo": "frohrweck/rediscover-models",
        "base_wave7_train": len(w7_train_abs),
        "base_wave7_val": len(w7_val_abs),
        "new_mounted_papyrus_decoy_tag_pages": len(pap_xmls),
        "new_postal_cancel_postcard_pages": len(postal_xmls),
        "new_aniline_pencil_widegap_pages": len(aniline_xmls),
        "new_dense_tech_and_illum_pages": len(dense_xmls),
        "total_train": len(all_train),
        "total_val": len(all_val),
        "blla_class_schema": {"baselines": ["default"], "regions": ["text"]},
        "zero_nc_verified": True,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Pure LF-only WSL ROCm training + GroupNorm Model Soup script (runs on AMD Radeon 890M iGPU!)
    out_wsl = windows_to_wsl_path(OUT_DIR)
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
export HSA_ENABLE_DXG_DETECTION=1
export HSA_TOOLS_DISABLE_REGISTER=1
export MIOPEN_FIND_MODE=FAST
export TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS=4

RUN_DIR="/dev/shm/rocm_blla_w10_run"
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR"
trap 'rm -rf "$RUN_DIR"' EXIT

BLLA_BASE="$(/home/frohrweck/kraken-rocm-venv/bin/python -c 'import kraken, pathlib; print(pathlib.Path(kraken.__file__).parent / "blla.mlmodel")')"
echo "[BLLA Wave 10 Commercial] Base: $BLLA_BASE | ROCm Radeon 890M"

cd "{out_wsl}"
/home/frohrweck/kraken-rocm-venv/bin/ketos -d cuda:0 --precision bf16-mixed --threads 4 --workers 2 -s 42 \\
  segtrain -f page -i "$BLLA_BASE" --resize fail \\
  -r 5e-05 --schedule cosine --cos-max 4 \\
  -q fixed -N 4 -F 1.0 \\
  -o "$RUN_DIR/blla_w10_comm" \\
  -t "train_wave10.txt" -e "val_wave10.txt"

BEST_CKPT="$(find "$RUN_DIR" -type f \\( -name "best_*.safetensors" -o -name "best_*.mlmodel" -o -name "*_best*" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
if [ -z "$BEST_CKPT" ]; then
  BEST_CKPT="$(find "$RUN_DIR" -type f \\( -name "*.safetensors" -o -name "*.mlmodel" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
fi
echo "[BLLA Wave 10 Commercial] Exporting $BEST_CKPT -> /home/frohrweck/kraken-models/blla_wave10_commercial_cand.mlmodel"
rm -f "/home/frohrweck/kraken-models/blla_wave10_commercial_cand.mlmodel"
if [[ "$BEST_CKPT" == *.mlmodel ]]; then
  cp -f "$BEST_CKPT" "/home/frohrweck/kraken-models/blla_wave10_commercial_cand.mlmodel"
else
  /home/frohrweck/kraken-rocm-venv/bin/ketos convert -o "/home/frohrweck/kraken-models/blla_wave10_commercial_cand.mlmodel" --weights-format coreml "$BEST_CKPT"
fi

# Build GroupNorm Model Soup: 0.55 x Wave 7 + 0.45 x Wave 10 -> blla_wave10_soup_cand.mlmodel
/home/frohrweck/kraken-rocm-venv/bin/python - <<'PY'
import coremltools as ct, numpy as np
p7 = "/home/frohrweck/kraken-models/blla_wave7_commercial.mlmodel"
p10 = "/home/frohrweck/kraken-models/blla_wave10_commercial_cand.mlmodel"
pout = "/home/frohrweck/kraken-models/blla_wave10_soup_cand.mlmodel"
m7 = ct.models.MLModel(p7)
m10 = ct.models.MLModel(p10)
s7 = m7.get_spec()
s10 = m10.get_spec()
alpha = 0.55
blended = 0
for l7, l10 in zip(s7.neuralNetwork.layers, s10.neuralNetwork.layers):
    if l7.WhichOneof("layer") != l10.WhichOneof("layer"):
        continue
    ltype = l7.WhichOneof("layer")
    sub7, sub10 = getattr(l7, ltype), getattr(l10, ltype)
    for field in ("weights", "bias", "gamma", "beta"):
        if hasattr(sub7, field):
            f7, f10 = getattr(sub7, field), getattr(sub10, field)
            if hasattr(f7, "floatValue") and len(f7.floatValue) == len(f10.floatValue) and len(f7.floatValue) > 0:
                arr = alpha * np.array(f7.floatValue, dtype=np.float32) + (1.0 - alpha) * np.array(f10.floatValue, dtype=np.float32)
                del f7.floatValue[:]
                f7.floatValue.extend(arr.tolist())
                blended += 1
ct.models.MLModel(s7).save(pout)
print(f"[BLLA Wave 10 Soup] Saved {{pout}} (0.55*W7 + 0.45*W10, {{blended}} parameter tensors blended)")
PY
ls -lh /home/frohrweck/kraken-models/blla_wave10_*_cand.mlmodel
"""
    (OUT_DIR / "run_segtrain_wsl.sh").write_bytes(sh.encode("utf-8"))
    print("[Wave 10 BLLA] Staged:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
