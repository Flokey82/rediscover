"""Build Strictly Commercial-Safe Wave 8 BLLA Dataset (`blla_wave8_commercial`, `CC-BY-4.0`).

Builds cleanly on Wave 7's proven 300-train / 40-val 4-channel (`text` / `default`) dataset
(`data/ft_blla_wave7_commercial`) without cutting ANY Wave 7 source, adding 3 targeted upgrades:
  1. **20 Clean-Room Illuminated / Kadelle / Ekthetic Initial Pages (`illuminated_initials.py`, Apache-2.0):**
     Teaches BLLA to anchor Line 0 baselines across sweeping 16c-17c Kanzlei Kadelle initials
     (Wellcome MS.88 / Fuggerzeitungen), 13c-15c Lombardic filigree drop-caps, 8c Insular ochre+red-dot
     initials (Basel F III 15a), and Bohairic Coptic margin-hanging ekthetic initials!
  2. **12 Clean-Room Dense Technical-Paper & Heavy Bleed-Through Pages (`bleedthrough_dense.py`, Apache-2.0):**
     Lined/square/millimeter/GZ/ledger papers with snapped & freeform baselines + heavy verso bleed-through,
     teaching BLLA to ignore printed grid rulings & verso bleed-through while tracking dense recto lines.
  3. **10 Real 16c-17c Early New High German Pages (`german_stabs_ratsbuch_16c` MIT + `dresden_1665` CC-BY/PDM):**
     Strictly normalized to 4-channel `regions: text` + `baselines: default` (`--resize fail` compatible!).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_wave4_blla_dataset import _write_blla_normalized_xml
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.synthetic.archival_artifacts import apply_archival_realism_pass
from rediscover.ocr.synthetic.bleedthrough_dense import synthesize_high_density_page
from rediscover.ocr.synthetic.illuminated_initials import (
    INITIAL_STYLES,
    make_substrate_canvas,
    synthesize_illuminated_block,
)

WAVE7_DIR = ROOT / "data/ft_blla_wave7_commercial"
OUT_DIR = ROOT / "data/ft_blla_wave8_commercial"


def _make_illuminated_pages(pages_dir: Path, n_pages: int = 20) -> list[Path]:
    """Generate full-page multi-block illuminated-initial manuscripts with exact 4-channel text/default PAGE-XML."""
    sample_blocks = {
        "kadelle_kanzlei": [
            "Österreichische Artzeney-Ordnung ¶ 4 (§ 9, † 1665)",
            "Man nehme ½ Pfund Quecksilber & ¾ Lot Ysop-Wasser,",
            "siede solches mit Äpfel-Safft über gelindem Feuer,",
            "und gebe dem Krancken davon früh u. abends ein.",
            "Item ein gut Pflaster für allerley alte Schäden,",
            "welches zu Wien Anno 1579 gar offt probiert worden.",
        ],
        "rubric_lombardic": [
            "Contra febres tertianas et quartanas remedium",
            "probatum: accipe radicem gentianae et absinthii",
            "ana drachmas duas, coque in vino albo optimo",
            "usque ad tertiam partem, et bibe ieiunus.",
            "Item pulverem cinnamomi cum melle despumato",
            "ad confortandum stomachum debilem valde prodest.",
        ],
        "insular_zoomorphic": [
            "Ambrosius in libro exameron de natura rerum",
            "dicit quod sol et luna tempora anni distinguunt",
            "atque cursus stellarum ordinem caeli servant",
            "secundum providentiam creatoris omnium.",
            "Tonitrua autem ex collisione nubium oriuntur",
            "et fulgura lucem suam per aerem spargunt.",
        ],
        "coptic_polychrome_ekthetic": [
            "Ϧⲉⲛ ⲡⲓⲭⲣⲟⲛⲟⲥ ⲉⲧⲉⲙⲙⲁⲩ ⲛⲉ ⲟⲩⲟⲛ ⲟⲩⲣⲱⲙⲓ ⲛ̀ⲇⲓⲕⲉⲟⲥ",
            "Ⲁϥⲥⲁϫⲓ ⲛⲉⲙ ⲛⲓⲡⲣⲉⲥⲃⲩⲧⲉⲣⲟⲥ ϧⲉⲛ ⲧⲉⲕⲕⲗⲏⲥⲓⲁ",
            "Ⲟⲩⲟϩ ⲁⲩϯⲱⲟⲩ ⲙ̀ⲫϯ ϧⲉⲛ ⲟⲩⲛⲓϣϯ ⲛ̀ⲣⲁϣⲓ",
            "Ⲉⲩϫⲱ ⲙ̀ⲙⲟⲥ ϫⲉ Ⲭⲉⲣⲉ Ⲡⲓⲟⲩⲣⲟ ⲛ̀ⲧⲉ ⲡⲓⲱⲟⲩ",
            "Ⲡϭⲟⲓⲥ ⲡⲉⲛⲛⲟⲩϯ ⲉϥⲉ̀ⲥⲙⲟⲩ ⲉ̀ⲣⲱⲧⲉⲛ ⲧⲏⲣⲟⲩ",
            "Ϧⲉⲛ ⲟⲩϩⲓⲣⲏⲛⲏ ⲛ̀ⲧⲉ ⲫϯ ϣⲁ ⲉ̀ⲛⲉϩ ⲁ̀ⲙⲏⲛ",
        ],
    }

    out_xmls: list[Path] = []
    for idx in range(n_pages):
        style = INITIAL_STYLES[idx % len(INITIAL_STYLES)]
        # Synthesize ONE seamless full-folio (1120 x 1360) real CC-BY-4.0 Hann-quilted parchment canvas (zero seam!)
        full_bg, _ = make_substrate_canvas(1360, 1120, style=style, seed=8050 + idx, use_real_swatches=True)
        b1 = synthesize_illuminated_block(
            sample_blocks[style],
            style=style,
            width=1120,
            height=680,
            body_px=34,
            cap_px=96,
            seed=8100 + idx * 2,
            substrate_bg=full_bg[:680, :],
        )
        style2 = INITIAL_STYLES[(idx + 1) % len(INITIAL_STYLES)] if idx % 3 == 0 else style
        b2 = synthesize_illuminated_block(
            sample_blocks[style2],
            style=style2,
            width=1120,
            height=680,
            body_px=34,
            cap_px=92,
            seed=8101 + idx * 2,
            substrate_bg=full_bg[680:, :],
        )
        canvas = np.vstack([b1["image"], b2["image"]])
        h, w = canvas.shape[:2]

        regions: list[dict[str, Any]] = []
        for blk_idx, (blk, y_off) in enumerate(((b1, 0), (b2, 680))):
            lines_out = []
            all_xs: list[int] = []
            all_ys: list[int] = []
            for ln in blk["lines"]:
                poly = [(int(x), int(y + y_off)) for x, y in ln["polygon"]]
                bl = [(int(x), int(y + y_off)) for x, y in ln["baseline"]]
                all_xs.extend(p[0] for p in poly)
                all_ys.extend(p[1] for p in poly)
                lines_out.append({"polygon": poly, "baseline": bl, "text": ln["text"]})
            if lines_out:
                rx0, rx1 = max(2, min(all_xs) - 8), min(w - 2, max(all_xs) + 8)
                ry0, ry1 = max(2, min(all_ys) - 8), min(h - 2, max(all_ys) + 8)
                regions.append({
                    "id": f"r_illum_{blk_idx}",
                    "polygon": [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)],
                    "lines": lines_out,
                })

        # Apply irregular deckled/torn folio edges, subtle dirt/water stains, droplets, wet-ink tail smears, & rare cat paws!
        all_page_lines = [ln for r in regions for ln in r["lines"]]
        canvas, _ = apply_archival_realism_pass(
            canvas,
            lines=all_page_lines,
            rtl=False,
            irregular_edges=True,
            water_stains=True,
            ink_droplets=True,
            wet_ink_smear=(idx % 2 == 0),
            cat_paw_prob=0.15,
            seed=8300 + idx,
        )

        stem = f"w8_illum_{idx:03d}_{style}"
        img_p = pages_dir / f"{stem}.jpg"
        xml_p = pages_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        out_xmls.append(xml_p)
    return out_xmls


def _make_dense_notebook_pages(pages_dir: Path, n_pages: int = 12) -> list[Path]:
    """Generate dense ruled/graph/Millimeterpapier/GZ/bleed-through pages with exact 4-channel PAGE-XML."""
    # Sample clean real Kurrent/Latin/Greek line crops from our staged Kanzlei/Kurrent pages
    src_xmls = sorted((ROOT / "data/ft_german_kanzlei_ppocrv6/staged_pages").glob("*.xml"))[:25]
    line_bank: list[tuple[np.ndarray, str]] = []
    for xp in src_xmls:
        ip = xp.with_suffix(".jpg")
        if not ip.exists():
            continue
        im = cv2.imread(str(ip))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        try:
            root = ET.parse(str(xp)).getroot()
        except Exception:
            continue
        for tl in root.iter():
            if not tl.tag.endswith("TextLine"):
                continue
            coords_el = next((c for c in tl if c.tag.endswith("Coords")), None)
            uni_el = next((u for u in tl.iter() if u.tag.endswith("Unicode")), None)
            if coords_el is None or uni_el is None or not (uni_el.text and uni_el.text.strip()):
                continue
            pts = []
            for pair in coords_el.attrib.get("points", "").split():
                if "," in pair:
                    xs, ys = pair.split(",", 1)
                    pts.append((int(float(xs)), int(float(ys))))
            if len(pts) < 3:
                continue
            x0, x1 = max(0, min(p[0] for p in pts)), min(iw, max(p[0] for p in pts))
            y0, y1 = max(0, min(p[1] for p in pts)), min(ih, max(p[1] for p in pts))
            if (x1 - x0) >= 120 and 18 <= (y1 - y0) <= 140:
                line_bank.append((im[y0:y1, x0:x1].copy(), uni_el.text.strip()))
        if len(line_bank) >= 140:
            break

    if len(line_bank) < 24:
        print("WARNING: insufficient line_bank for dense notebook synth; skipping")
        return []

    paper_styles = [
        ("lined_notebook", "snapped"),
        ("grid_notebook", "snapped"),
        ("millimeter_paper", "snapped"),
        ("gz_paper", "freeform"),
        ("square_dual_margin", "mixed"),
        ("ledger_columnar", "snapped"),
        ("seyes_paper", "snapped"),
        ("engineering_graph", "freeform"),
        ("lined_dual_margin", "snapped"),
        ("dot_grid", "mixed"),
        ("lined_notebook", "freeform"),
        ("grid_notebook", "freeform"),
    ]
    out_xmls: list[Path] = []
    rng = random.Random(8801)
    for idx in range(min(n_pages, len(paper_styles))):
        pstyle, snap_mode = paper_styles[idx]
        recto_pick = rng.sample(line_bank, min(22, len(line_bank)))
        verso_pick = rng.sample(line_bank, min(22, len(line_bank)))
        dp = synthesize_high_density_page(
            recto_pick,
            verso_lines=verso_pick,
            width=1180,
            height=1540,
            columns=1 if idx % 3 != 2 else 2,
            bleedthrough_opacity=(0.35, 0.50) if idx % 2 == 0 else (0.20, 0.34),
            paper_ruling=pstyle,
            line_alignment=snap_mode,
            seed=8900 + idx,
        )
        h, w = dp.image_bgr.shape[:2]
        # Group lines by column into tight 4-channel `text`/`default` regions
        by_col: dict[int, list[dict[str, Any]]] = {}
        for ln in dp.lines:
            by_col.setdefault(ln.col_idx, []).append({
                "polygon": [(int(x), int(y)) for x, y in ln.polygon],
                "baseline": [(int(x), int(y)) for x, y in ln.baseline],
                "text": ln.text,
            })
        regions = []
        for cidx, clines in sorted(by_col.items()):
            xs = [p[0] for ln in clines for p in ln["polygon"]]
            ys = [p[1] for ln in clines for p in ln["polygon"]]
            rx0, rx1 = max(2, min(xs) - 6), min(w - 2, max(xs) + 6)
            ry0, ry1 = max(2, min(ys) - 6), min(h - 2, max(ys) + 6)
            regions.append({
                "id": f"r_col_{cidx}",
                "polygon": [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)],
                "lines": clines,
            })
        stem = f"w8_dense_{idx:03d}_{pstyle}_{snap_mode}"
        img_p = pages_dir / f"{stem}.jpg"
        xml_p = pages_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), dp.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        out_xmls.append(xml_p)
    return out_xmls


def _stage_real_16c_german_pages(pages_dir: Path, n_pages: int = 10) -> list[Path]:
    """Normalize 10 real Basel Ratsbuch 16c (MIT) + Dresden 1665 (CC-BY/PDM) pages into 4-channel text/default."""
    src_xmls = sorted((ROOT / "data/ft_german_kanzlei_ppocrv6/staged_pages").glob("*.xml"))
    step = max(1, len(src_xmls) // n_pages)
    chosen = src_xmls[::step][:n_pages]
    out_xmls: list[Path] = []
    for idx, xp in enumerate(chosen):
        ip = xp.with_suffix(".jpg")
        if not ip.exists():
            continue
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        root = ET.parse(str(xp)).getroot()
        lines_out = []
        for tl in root.iter():
            if not tl.tag.endswith("TextLine"):
                continue
            c_el = next((c for c in tl if c.tag.endswith("Coords")), None)
            b_el = next((b for b in tl if b.tag.endswith("Baseline")), None)
            u_el = next((u for u in tl.iter() if u.tag.endswith("Unicode")), None)
            if c_el is None or b_el is None:
                continue
            poly = [(int(float(a)), int(float(b))) for pair in c_el.attrib.get("points", "").split() if "," in pair for a, b in [pair.split(",", 1)]]
            bl = [(int(float(a)), int(float(b))) for pair in b_el.attrib.get("points", "").split() if "," in pair for a, b in [pair.split(",", 1)]]
            if len(poly) >= 3 and len(bl) >= 2:
                lines_out.append({"polygon": poly, "baseline": bl, "text": (u_el.text or "").strip() if u_el is not None else ""})
        if len(lines_out) < 4:
            continue
        xs = [p[0] for ln in lines_out for p in ln["polygon"]]
        ys = [p[1] for ln in lines_out for p in ln["polygon"]]
        rx0, rx1 = max(2, min(xs) - 8), min(w - 2, max(xs) + 8)
        ry0, ry1 = max(2, min(ys) - 8), min(h - 2, max(ys) + 8)
        regions = [{"id": "r_main", "polygon": [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)], "lines": lines_out}]
        stem = f"w8_real16c_{idx:03d}"
        img_p = pages_dir / f"{stem}.jpg"
        xml_p = pages_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        out_xmls.append(xml_p)
    return out_xmls


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pages_dir = OUT_DIR / "new_pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # Read Wave 7 proven train & val lists (absolute or relative WSL paths)
    w7_train_rel = [l.strip() for l in (WAVE7_DIR / "train_wave7_300.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    w7_val_rel = [l.strip() for l in (WAVE7_DIR / "val_wave7_40.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    w7_wsl = windows_to_wsl_path(WAVE7_DIR)

    def _to_abs_wsl(rel: str) -> str:
        return rel if rel.startswith("/") else f"{w7_wsl}/{rel}"

    w7_train_abs = [_to_abs_wsl(r) for r in w7_train_rel]
    w7_val_abs = [_to_abs_wsl(r) for r in w7_val_rel]

    illum_xmls = _make_illuminated_pages(pages_dir, n_pages=20)
    dense_xmls = _make_dense_notebook_pages(pages_dir, n_pages=12)
    real16_xmls = _stage_real_16c_german_pages(pages_dir, n_pages=10)

    # Hold out 2 illuminated + 2 dense + 1 real16c for Wave 8 val (total val = 45, train = 337)
    new_val = illum_xmls[-2:] + dense_xmls[-2:] + real16_xmls[-1:]
    new_train = illum_xmls[:-2] + dense_xmls[:-2] + real16_xmls[:-1]

    all_train = w7_train_abs + [windows_to_wsl_path(p) for p in new_train]
    all_val = w7_val_abs + [windows_to_wsl_path(p) for p in new_val]
    random.Random(42).shuffle(all_train)

    (OUT_DIR / "train_wave8.txt").write_text("\n".join(all_train) + "\n", encoding="utf-8", newline="\n")
    (OUT_DIR / "val_wave8.txt").write_text("\n".join(all_val) + "\n", encoding="utf-8", newline="\n")

    manifest = {
        "commercial_safe": True,
        "effective_license": "CC-BY-4.0",
        "target_hf_repo": "frohrweck/rediscover-models",
        "base_wave7_train": len(w7_train_abs),
        "base_wave7_val": len(w7_val_abs),
        "new_illuminated_pages": len(illum_xmls),
        "new_dense_notebook_pages": len(dense_xmls),
        "new_real16c_german_pages": len(real16_xmls),
        "total_train": len(all_train),
        "total_val": len(all_val),
        "blla_class_schema": {"baselines": ["default"], "regions": ["text"]},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Write pure LF-only WSL ROCm training runner (mirrors Wave 7 exactly!)
    out_wsl = windows_to_wsl_path(OUT_DIR)
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
export HSA_ENABLE_DXG_DETECTION=1
export HSA_TOOLS_DISABLE_REGISTER=1
export MIOPEN_FIND_MODE=FAST
export TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS=6

rm -rf "/tmp/blla_wave8_comm_run"
mkdir -p "/tmp/blla_wave8_comm_run"
trap 'rm -rf "/tmp/blla_wave8_comm_run"' EXIT

BLLA_BASE="$(/home/frohrweck/kraken-rocm-venv/bin/python -c 'import kraken, pathlib; print(pathlib.Path(kraken.__file__).parent / "blla.mlmodel")')"
echo "[BLLA Wave 8 Commercial] Base: $BLLA_BASE"

cd "{out_wsl}"
/home/frohrweck/kraken-rocm-venv/bin/ketos -d cuda:0 --precision bf16-mixed --threads 4 --workers 2 -s 42 \\
  segtrain -f page -i "$BLLA_BASE" --resize fail \\
  -r 5e-05 --schedule cosine --cos-max 4 \\
  -q fixed -N 4 -F 1.0 \\
  -o "/tmp/blla_wave8_comm_run/blla_w8_comm" \\
  -t "train_wave8.txt" -e "val_wave8.txt"

BEST_CKPT="$(find "/tmp/blla_wave8_comm_run" -type f \\( -name "best_*.safetensors" -o -name "best_*.mlmodel" -o -name "*_best*" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
if [ -z "$BEST_CKPT" ]; then
  BEST_CKPT="$(find "/tmp/blla_wave8_comm_run" -type f \\( -name "*.safetensors" -o -name "*.mlmodel" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
fi
echo "[BLLA Wave 8 Commercial] Exporting $BEST_CKPT -> /home/frohrweck/kraken-models/blla_wave8_commercial_cand.mlmodel"
rm -f "/home/frohrweck/kraken-models/blla_wave8_commercial_cand.mlmodel"
if [[ "$BEST_CKPT" == *.mlmodel ]]; then
  cp -f "$BEST_CKPT" "/home/frohrweck/kraken-models/blla_wave8_commercial_cand.mlmodel"
else
  /home/frohrweck/kraken-rocm-venv/bin/ketos convert -o "/home/frohrweck/kraken-models/blla_wave8_commercial_cand.mlmodel" --weights-format coreml "$BEST_CKPT"
fi
ls -lh "/home/frohrweck/kraken-models/blla_wave8_commercial_cand.mlmodel"
"""
    (OUT_DIR / "run_segtrain_wsl.sh").write_bytes(sh.encode("utf-8"))
    print("Wave 8 BLLA dataset staged:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
