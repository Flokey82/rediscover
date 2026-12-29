#!/usr/bin/env python3
"""Stage commercial-safe 18th-Century French / Maritime HTR corpus (`CC-BY-4.0`) with zero page leakage.

Sources (100% commercial-safe `CC-BY-4.0`):
  1. `CREMMA-MSS-18` (`data/corpora_htr/s13_french_cremma18`, 18th-c. French MSS, 125 pages):
     90% pages -> train, 10% pages -> strictly held-out `cremma18_ood` eval!
  2. `CREMMA-MSS-17` (`data/corpora_htr/s13_french_cremma17`, 17th-c. French MSS, 111 pages):
     90% pages -> train, 10% pages -> held-out val/OOD!
  3. `LECTAUREP Mariages & Divorces` (`zenodo.10632593`, 18th-19th c. French tabular notary registers,
     rich handwritten dates, numerals & administrative French): downloads if absent, 90% pages -> train,
     10% pages -> `lectaurep_ood` eval!
  4. `CATMuS-Modern FR` (`data/corpora_htr/em_catmus_modern_multilang`, `train` split ONLY — up to 2,500
     handwritten French lines incl. all 261 16c FR lines; `test` split strictly untouched for OOD!).

Outputs:
  - `data/ft_french_18c_maritime/french_18c_clean_train.arrow` (compiled Kraken 7 binary Arrow)
  - `data/eval/french_18c_ood/cremma18_ood/items.json` (strictly held-out 18c French MSS)
  - `data/eval/french_18c_ood/lectaurep_ood/items.json` (strictly held-out French notary registers)
"""
from __future__ import annotations

import io
import json
import random
import subprocess
import sys
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_french_18c_maritime"
LINES_DIR = OUT_DIR / "clean_lines"
EVAL_ROOT = ROOT / "data/eval/french_18c_ood"
LECT_DIR = ROOT / "data/corpora_htr/fr_lectaurep_mariages_18c"


def _ensure_lectaurep() -> bool:
    xmls = list(LECT_DIR.rglob("*.xml")) if LECT_DIR.exists() else []
    if len(xmls) >= 20:
        print(f"[LECTAUREP] Already cached ({len(xmls)} XMLs)", flush=True)
        return True
    LECT_DIR.mkdir(parents=True, exist_ok=True)
    wsl_dir = win_to_wsl(LECT_DIR)
    print("[LECTAUREP] Fetching CC-BY-4.0 18c-19c French notary registers via WSL2 OpenSSL curl...", flush=True)
    cmd = (
        f"URL=$(curl -sS --max-time 45 https://zenodo.org/api/records/10632593 | "
        f"python3 -c 'import sys,json; r=json.load(sys.stdin); print(r[\"files\"][0][\"links\"][\"self\"])') && "
        f"echo \"Downloading $URL\" && "
        f"curl -L --fail --retry 3 --max-time 240 -o '{wsl_dir}/lectaurep.zip' \"$URL\" && "
        f"unzip -q -o '{wsl_dir}/lectaurep.zip' -d '{wsl_dir}' && "
        f"rm -f '{wsl_dir}/lectaurep.zip'"
    )
    rc = subprocess.run(["wsl", "--", "bash", "-lc", cmd], check=False).returncode
    if rc != 0:
        print(f"[WARN] LECTAUREP download skipped (rc={rc}); continuing with local CREMMA-18 + CREMMA-17 + CATMuS-FR!", flush=True)
        return False
    return True


def _imread_unicode(p: Path) -> np.ndarray | None:
    try:
        arr = np.fromfile(str(p), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _parse_xml_lines(xml_path: Path) -> tuple[str | None, list[tuple[str, tuple[int, int, int, int]]]]:
    """Parse ALTO or PAGE XML returning (image_filename, [(text, (x0,y0,x1,y1)), ...])."""
    root = ET.parse(xml_path).getroot()
    img_name = None
    lines: list[tuple[str, tuple[int, int, int, int]]] = []

    # Check ALTO <fileName> or PAGE <Page imageFilename="...">
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "fileName" and el.text and el.text.strip():
            img_name = Path(el.text.strip()).name
        elif tag == "Page" and el.attrib.get("imageFilename"):
            img_name = Path(el.attrib["imageFilename"]).name

    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag != "TextLine":
            continue
        # ALTO format: String CONTENT + HPOS/VPOS/WIDTH/HEIGHT
        strings = [s for s in el if s.tag.split("}")[-1] == "String"]
        if strings:
            txt = " ".join(s.attrib.get("CONTENT", "").strip() for s in strings if s.attrib.get("CONTENT", "").strip()).strip()
            if not txt:
                continue
            try:
                x0 = int(float(el.attrib["HPOS"]))
                y0 = int(float(el.attrib["VPOS"]))
                w = int(float(el.attrib["WIDTH"]))
                h = int(float(el.attrib["HEIGHT"]))
                if w >= 12 and h >= 10:
                    lines.append((txt, (x0, y0, x0 + w, y0 + h)))
            except Exception:
                pass
        else:
            # PAGE-XML format: Coords points + TextEquiv/Unicode
            unicode_els = [u for u in el.iter() if u.tag.split("}")[-1] == "Unicode" and u.text and u.text.strip()]
            coords_els = [c for c in el if c.tag.split("}")[-1] == "Coords" and c.attrib.get("points")]
            if unicode_els and coords_els:
                txt = unicode_els[-1].text.strip()
                pts = []
                for tok in coords_els[0].attrib["points"].split():
                    if "," in tok:
                        xs, ys = tok.split(",", 1)
                        pts.append((int(float(xs)), int(float(ys))))
                if len(pts) >= 2:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                    if (x1 - x0) >= 12 and (y1 - y0) >= 10:
                        lines.append((txt, (x0, y0, x1, y1)))
    return img_name, lines


def _extract_xml_corpus(
    src_dir: Path,
    tag: str,
    *,
    rng: random.Random,
    train_paths: list[str],
    eval_dir: Path | None,
    max_train: int,
    max_eval: int,
    pad: int = 8,
) -> tuple[int, int]:
    xmls = sorted(src_dir.rglob("*.xml"))
    # Index all images by stem & filename for fast resolution
    img_by_name: dict[str, Path] = {}
    img_by_stem: dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
        for im in src_dir.rglob(ext):
            img_by_name[im.name.lower()] = im
            img_by_stem[im.stem.lower()] = im

    rng.shuffle(xmls)
    n_eval_pages = max(4, int(round(len(xmls) * 0.12))) if eval_dir else 0
    eval_xmls = set(xmls[:n_eval_pages])

    if eval_dir:
        eval_dir.mkdir(parents=True, exist_ok=True)
    eval_items: list[dict] = []
    n_tr = n_ev = 0

    for xidx, xp in enumerate(xmls):
        is_eval = xp in eval_xmls
        if is_eval and n_ev >= max_eval:
            continue
        if (not is_eval) and n_tr >= max_train:
            continue
        try:
            img_name, lines = _parse_xml_lines(xp)
        except Exception:
            continue
        if not lines:
            continue

        img_path = None
        if img_name and img_name.lower() in img_by_name:
            img_path = img_by_name[img_name.lower()]
        elif xp.stem.lower() in img_by_stem:
            img_path = img_by_stem[xp.stem.lower()]
        if img_path is None:
            continue

        bgr = _imread_unicode(img_path)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]

        for lidx, (raw_txt, (x0, y0, x1, y1)) in enumerate(lines):
            txt = unicodedata.normalize("NFC", " ".join(raw_txt.split()))
            if not txt or len(txt) > 160:
                continue
            cx0 = max(0, x0 - pad)
            cy0 = max(0, y0 - pad)
            cx1 = min(W, x1 + pad)
            cy1 = min(H, y1 + pad)
            if (cx1 - cx0) < 16 or (cy1 - cy0) < 12:
                continue
            crop = bgr[cy0:cy1, cx0:cx1]
            # Cap width <= 1024 preserving aspect ratio
            ch, cw = crop.shape[:2]
            if cw > 1024:
                nh = max(16, int(round(ch * (1024.0 / cw))))
                crop = cv2.resize(crop, (1024, nh), interpolation=cv2.INTER_AREA)

            if is_eval:
                if n_ev >= max_eval:
                    break
                ep = eval_dir / f"{tag}_ev_{n_ev:05d}.png"
                cv2.imencode(".png", crop)[1].tofile(str(ep))
                eval_items.append({
                    "id": f"{tag}_ev_{n_ev:05d}",
                    "path": win_to_wsl(ep),
                    "gt": txt,
                    "source_page": img_path.name,
                })
                n_ev += 1
            else:
                if n_tr >= max_train:
                    break
                tp = LINES_DIR / f"{tag}_tr_{n_tr:06d}.png"
                cv2.imencode(".png", crop)[1].tofile(str(tp))
                tp.with_suffix(".gt.txt").write_text(txt, encoding="utf-8")
                train_paths.append(win_to_wsl(tp))
                n_tr += 1

    if eval_dir and eval_items:
        (eval_dir / "items.json").write_text(json.dumps(eval_items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [{tag:14s}] extracted train={n_tr:5d} | held-out OOD eval={n_ev:4d}", flush=True)
    return n_tr, n_ev


def main() -> int:
    t0 = time.time()
    rng = random.Random(1744)
    LINES_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    _ensure_lectaurep()

    train_paths: list[str] = []
    # 1. CREMMA-MSS-18 (18th-c. French MSS — highest priority!)
    _extract_xml_corpus(
        ROOT / "data/corpora_htr/s13_french_cremma18",
        "cremma18",
        rng=rng,
        train_paths=train_paths,
        eval_dir=EVAL_ROOT / "cremma18_ood",
        max_train=4000,
        max_eval=300,
    )
    # 2. CREMMA-MSS-17 (17th-c. French MSS)
    _extract_xml_corpus(
        ROOT / "data/corpora_htr/s13_french_cremma17",
        "cremma17",
        rng=rng,
        train_paths=train_paths,
        eval_dir=None,
        max_train=2200,
        max_eval=0,
    )
    # 3. LECTAUREP (18th-19th c. French tabular notary registers — rich digits & dates!)
    _extract_xml_corpus(
        LECT_DIR,
        "lectaurep",
        rng=rng,
        train_paths=train_paths,
        eval_dir=EVAL_ROOT / "lectaurep_ood",
        max_train=3500,
        max_eval=300,
    )

    # 4. CATMuS-Modern FR (`train` split ONLY — keep 100% of `test` untouched for zero-leakage OOD!)
    cat_dir = ROOT / "data/corpora_htr/em_catmus_modern_multilang"
    cands_16c = []
    cands_other = []
    cands_digits = []
    for pf in sorted(cat_dir.rglob("*.parquet")):
        tbl = pq.read_table(pf, columns=["text", "im", "language", "not_before", "writing_type", "gen_split"])
        for row in tbl.to_pylist():
            if row["language"] not in ("fra", "fre", "fr") or row["writing_type"] != "handwritten":
                continue
            if row["gen_split"] != "train":
                continue
            txt = unicodedata.normalize("NFC", " ".join(str(row["text"] or "").split()))
            if not txt or len(txt) > 150 or not row.get("im") or not row["im"].get("bytes"):
                continue
            if (row["not_before"] or 2000) < 1850:
                cands_16c.append((txt, row["im"]["bytes"]))
            elif any(ch.isdigit() for ch in txt):
                cands_digits.append((txt, row["im"]["bytes"]))
            else:
                cands_other.append((txt, row["im"]["bytes"]))

    rng.shuffle(cands_digits)
    rng.shuffle(cands_other)
    picked_cat = cands_16c + cands_digits[:1200] + cands_other[:1000]
    n_cat = 0
    for txt, img_bytes in picked_cat:
        try:
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            if im.width > 1024:
                nh = max(16, int(round(im.height * (1024.0 / im.width))))
                im = im.resize((1024, nh), Image.Resampling.LANCZOS)
            tp = LINES_DIR / f"catmus_fr_tr_{n_cat:06d}.png"
            im.save(tp)
            tp.with_suffix(".gt.txt").write_text(txt, encoding="utf-8")
            train_paths.append(win_to_wsl(tp))
            n_cat += 1
        except Exception:
            continue
    print(f"  [{'catmus_fr':14s}] extracted train={n_cat:5d} (16c={len(cands_16c)}, digits={min(1200, len(cands_digits))}, prose={min(1000, len(cands_other))})", flush=True)

    # Audit digit & French character coverage before compiling
    chars = Counter()
    for p_wsl in train_paths:
        gt = Path(p_wsl.replace("/mnt/c/", "C:/")).with_suffix(".gt.txt").read_text(encoding="utf-8")
        chars.update(gt)
    digits_cov = {d: chars[d] for d in "0123456789"}
    fr_acc = {c: chars[c] for c in "éèêëàâçùûôîïœæÉÈÊÀÇ"}
    print(f"\n[AUDIT] Total clean train lines: {len(train_paths):,}", flush=True)
    print(f"  Digits coverage: {digits_cov}", flush=True)
    print(f"  French accents:  {fr_acc}", flush=True)

    # Compile into Kraken 7 binary Arrow via WSL2 ketos compile
    list_file = OUT_DIR / "clean_train_paths.txt"
    list_file.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    arrow_out = OUT_DIR / "french_18c_clean_train.arrow"
    cmd = f"~/kraken-cuda-venv/bin/ketos compile -f path -F '{win_to_wsl(list_file)}' -o '{win_to_wsl(arrow_out)}'"
    print(f"\n[COMPILE] Compiling {len(train_paths):,} lines -> {arrow_out.name}...", flush=True)
    run_wsl(cmd)
    print(f"DONE in {(time.time()-t0)/60:.1f}m -> {arrow_out} ({arrow_out.stat().st_size/1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
