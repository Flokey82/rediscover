"""Convert Heidelberg UB Printed Devanagari (heiDATA EGOKEI, CC-BY-4.0) ALTO XML -> PAGE-XML + Arrow.

Holds out 2 complete books (`diksita1895`, `sankaracarya1925`) as a strict book-disjoint
eval set so there is zero book/edition leakage into `heidelberg_deva_clean.arrow`.
Enforces proportional width cap (`<= 1600 px`) per `docs/FINETUNING_RECIPE.md`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path

SRC_ROOT = ROOT / "data/corpora_htr/htru_sanskrit_heidelberg_deva/extracted"
OUT_DIR = ROOT / "data/ft_sanskrit_heidelberg_ccby"
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
HOLDOUT_BOOKS = {"diksita1895", "sankaracarya1925"}
MAX_WIDTH = 1600


def _parse_alto_pts(raw: str) -> list[tuple[float, float]]:
    toks = re.split(r"[\s,]+", (raw or "").strip())
    nums = [float(t) for t in toks if t]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def main() -> int:
    train_page_dir = OUT_DIR / "train_page"
    eval_page_dir = OUT_DIR / "eval_page"
    train_page_dir.mkdir(parents=True, exist_ok=True)
    eval_page_dir.mkdir(parents=True, exist_ok=True)

    train_xmls: list[Path] = []
    eval_xmls: list[Path] = []
    train_lines = 0
    eval_lines = 0
    skipped = 0

    alto_files = sorted(
        p for p in SRC_ROOT.rglob("*.xml")
        if p.parent.name.lower() == "alto" and not p.name.startswith("._")
    )
    print(f"[Heidelberg Deva] Found {len(alto_files)} ALTO page XMLs")

    for xp in alto_files:
        book = xp.relative_to(SRC_ROOT).parts[0]
        # Image is usually in parent of alto/ with same stem (.jpg / .png / .tif)
        img_p = None
        for cand_dir in (xp.parent.parent, xp.parent):
            for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                c = cand_dir / f"{xp.stem}{ext}"
                if c.exists():
                    img_p = c
                    break
            if img_p is not None:
                break
        if img_p is None:
            skipped += 1
            continue

        try:
            root = ET.parse(xp).getroot()
            with Image.open(img_p) as im_raw:
                im = im_raw.convert("RGB")
                orig_w, orig_h = im.size
        except Exception:
            skipped += 1
            continue

        scale = min(1.0, MAX_WIDTH / float(max(1, orig_w)))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        lines_out = []
        for tl in (el for el in root.iter() if el.tag.endswith("TextLine")):
            strings = [
                (s.attrib.get("CONTENT") or "").strip()
                for s in tl
                if s.tag.endswith("String") and (s.attrib.get("CONTENT") or "").strip()
            ]
            txt = unicodedata.normalize("NFC", " ".join(strings).strip())
            if not txt:
                continue
            # Require at least one Devanagari character (0900-097F)
            if not any("\u0900" <= ch <= "\u097f" for ch in txt):
                continue

            bl_pts = _parse_alto_pts(tl.attrib.get("BASELINE") or "")
            poly_pts: list[tuple[float, float]] = []
            for ch in tl:
                if ch.tag.endswith("Shape"):
                    for sub in ch:
                        if sub.tag.endswith("Polygon") and sub.attrib.get("POINTS"):
                            poly_pts = _parse_alto_pts(sub.attrib["POINTS"])
                            break
            if len(poly_pts) < 3:
                try:
                    x0 = float(tl.attrib["HPOS"])
                    y0 = float(tl.attrib["VPOS"])
                    bw = float(tl.attrib["WIDTH"])
                    bh = float(tl.attrib["HEIGHT"])
                    poly_pts = [(x0, y0), (x0 + bw, y0), (x0 + bw, y0 + bh), (x0, y0 + bh)]
                except Exception:
                    continue
            if len(bl_pts) < 2:
                xs = [p[0] for p in poly_pts]
                ys = [p[1] for p in poly_pts]
                by = min(ys) + 0.72 * (max(ys) - min(ys))
                bl_pts = [(min(xs), by), (max(xs), by)]

            s_poly = [(int(round(x * scale)), int(round(y * scale))) for x, y in poly_pts]
            s_bl = [(int(round(x * scale)), int(round(y * scale))) for x, y in bl_pts]
            xs = [p[0] for p in s_poly]
            ys = [p[1] for p in s_poly]
            if (max(xs) - min(xs)) < 16 or (max(ys) - min(ys)) < 10:
                continue
            lines_out.append((s_poly, s_bl, txt))

        if not lines_out:
            skipped += 1
            continue

        is_eval = book in HOLDOUT_BOOKS
        dst_dir = eval_page_dir if is_eval else train_page_dir
        stem = f"heideva_{book}_{xp.stem}"
        out_img = dst_dir / f"{stem}.jpg"
        out_xml = dst_dir / f"{stem}.xml"

        if scale < 1.0:
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        im.save(out_img, format="JPEG", quality=92)

        ET.register_namespace("", PAGE_NS)
        pcgts = ET.Element(f"{{{PAGE_NS}}}PcGts")
        page_el = ET.SubElement(
            pcgts,
            f"{{{PAGE_NS}}}Page",
            {"imageFilename": out_img.name, "imageWidth": str(new_w), "imageHeight": str(new_h)},
        )
        reg_el = ET.SubElement(page_el, f"{{{PAGE_NS}}}TextRegion", {"id": "r0", "custom": "structure {type:text;}"})
        ET.SubElement(reg_el, f"{{{PAGE_NS}}}Coords", {"points": f"0,0 {new_w},0 {new_w},{new_h} 0,{new_h}"})
        for li, (s_poly, s_bl, txt) in enumerate(lines_out):
            tl_el = ET.SubElement(reg_el, f"{{{PAGE_NS}}}TextLine", {"id": f"l{li:03d}", "custom": "structure {type:default;}"})
            ET.SubElement(tl_el, f"{{{PAGE_NS}}}Coords", {"points": " ".join(f"{x},{y}" for x, y in s_poly)})
            ET.SubElement(tl_el, f"{{{PAGE_NS}}}Baseline", {"points": " ".join(f"{x},{y}" for x, y in s_bl)})
            te = ET.SubElement(tl_el, f"{{{PAGE_NS}}}TextEquiv")
            ET.SubElement(te, f"{{{PAGE_NS}}}Unicode").text = txt
        out_xml.write_text(ET.tostring(pcgts, encoding="unicode"), encoding="utf-8")

        if is_eval:
            eval_xmls.append(out_xml)
            eval_lines += len(lines_out)
        else:
            train_xmls.append(out_xml)
            train_lines += len(lines_out)

    train_list = OUT_DIR / "train_xmls_wsl.txt"
    eval_list = OUT_DIR / "eval_xmls_wsl.txt"
    train_list.write_text("\n".join(windows_to_wsl_path(p) for p in train_xmls) + "\n", encoding="utf-8", newline="\n")
    eval_list.write_text("\n".join(windows_to_wsl_path(p) for p in eval_xmls) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "corpus_id": "htru_sanskrit_heidelberg_deva",
        "license": "CC-BY-4.0",
        "holdout_books": sorted(HOLDOUT_BOOKS),
        "train_pages": len(train_xmls),
        "train_lines": train_lines,
        "eval_pages": len(eval_xmls),
        "eval_lines": eval_lines,
        "skipped_pages": skipped,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Compile train .arrow in WSL
    out_arrow_wsl = windows_to_wsl_path(OUT_DIR / "heidelberg_deva_clean.arrow")
    train_list_wsl = windows_to_wsl_path(train_list)
    sh_p = OUT_DIR / "compile_arrow.sh"
    sh_p.write_text(
        f'#!/usr/bin/env bash\nset -euo pipefail\n/home/frohrweck/kraken-venv/bin/ketos -v --workers 4 compile -f page -o "{out_arrow_wsl}" -F "{train_list_wsl}"\n',
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(["wsl", "-e", "bash", windows_to_wsl_path(sh_p)], check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
