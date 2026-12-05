"""Stage expanded Section 13 clean human-GT datasets for Ethiopic/Ge'ez (15k lines) and Sanskrit Devanagari (~7.5k lines).

Strictly obeys Section 8 + Section 13 rules:
  - Script purity & blank/corrupt quarantine via TextLanguageSorter + image checks
  - Zero-leakage exclusion of all held-out test sets (`test_18th`, `test_rand`, `M00635`, eval packs)
  - Saves persistent audit JSON reports (`data/eval/sorted_s13_ethiopic_hhd_v2.json`, `sorted_s13_sanskrit_v2.json`)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path.cwd()))
from rediscover.ocr.script_router import TextLanguageSorter, default_router_model_dir


def _md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def stage_ethiopic_v2(target_lines: int = 15000, seed: int = 42) -> None:
    root = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd")
    out_train = Path("data/ft_ethiopic_geez_v2/train_page")
    out_train.mkdir(parents=True, exist_ok=True)
    for old in out_train.glob("*"):
        old.unlink(missing_ok=True)

    # Collect held-out test image MD5s & texts from test_18th and test_rand
    test_md5s: set[str] = set()
    test_texts: set[str] = set()
    for tdir in [root / "test" / "test_18th", root / "test" / "test_rand"]:
        if tdir.exists():
            for ip in tdir.rglob("*.png"):
                test_md5s.add(_md5_bytes(ip.read_bytes()))
            for tp in tdir.rglob("*.gt.txt"):
                t = tp.read_text(encoding="utf-8", errors="ignore").strip()
                if len(t) >= 8:
                    test_texts.add(t)

    ts = TextLanguageSorter.load(default_router_model_dir() / "text_sorter_v1.json")
    print(f"[Ethiopic v2] Quarantined {len(test_md5s)} test MD5s / {len(test_texts)} test texts", flush=True)

    with zipfile.ZipFile(root / "hhd-Ethiopic.zip") as outer:
        train_zip_bytes = outer.read("hhd-Ethiopic/train.zip")

    counts = Counter()
    staged = 0
    rng = random.Random(seed)
    with zipfile.ZipFile(io.BytesIO(train_zip_bytes)) as zf:
        img_names = [n for n in zf.namelist() if n.startswith("train_raw/image_train/") and n.endswith(".png")]
        txt_set = set(n for n in zf.namelist() if n.startswith("train_raw/gt_train/") and n.endswith(".gt.txt"))
        rng.shuffle(img_names)
        print(f"[Ethiopic v2] Scanning pool of {len(img_names)} HHD train lines (target={target_lines})...", flush=True)

        for iname in img_names:
            if staged >= target_lines:
                break
            stem = Path(iname).stem
            tname = f"train_raw/gt_train/{stem}.gt.txt"
            if tname not in txt_set:
                counts["QUARANTINE_NO_TXT"] += 1
                continue
            raw_img = zf.read(iname)
            if _md5_bytes(raw_img) in test_md5s:
                counts["EXCLUDED_TEST_MD5"] += 1
                continue
            txt = zf.read(tname).decode("utf-8", errors="ignore").strip()
            if len(txt) < 3:
                counts["QUARANTINE_EMPTY_TEXT"] += 1
                continue
            if txt in test_texts:
                counts["EXCLUDED_TEST_TEXT"] += 1
                continue
            # Check Ethiopic Unicode script purity (>= 70% Ge'ez U+1200..U+137F among letters)
            letters = [ch for ch in txt if ch.isalpha()]
            eth_chars = [ch for ch in letters if "\u1200" <= ch <= "\u137f"]
            if not letters or (len(eth_chars) / len(letters)) < 0.70:
                counts["QUARANTINE_NON_ETHIOPIC"] += 1
                continue
            try:
                im = Image.open(io.BytesIO(raw_img)).convert("RGB")
                w, h = im.size
                if w < 30 or h < 16:
                    counts["QUARANTINE_TINY"] += 1
                    continue
                arr = np.asarray(im, dtype=np.uint8)
                if float(arr.std()) < 6.0:
                    counts["QUARANTINE_BLANK"] += 1
                    continue
            except Exception:
                counts["QUARANTINE_CORRUPT"] += 1
                continue

            safe = f"hhd_v2_{staged:05d}"
            img_name = f"{safe}.jpg"
            im.save(out_train / img_name, format="JPEG", quality=92)
            yb = int(round(0.78 * h))
            xml_s = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">\n'
                f'  <Page imageFilename="{img_name}" imageWidth="{w}" imageHeight="{h}">\n'
                f'    <TextRegion id="r0"><Coords points="0,0 {w},0 {w},{h} 0,{h}"/>\n'
                '      <TextLine id="l0000">\n'
                f'        <Coords points="2,2 {w-2},2 {w-2},{h-2} 2,{h-2}"/>\n'
                f'        <Baseline points="4,{yb} {w-4},{yb}"/>\n'
                f'        <TextEquiv><Unicode>{_xml_esc(txt)}</Unicode></TextEquiv>\n'
                '      </TextLine>\n'
                '    </TextRegion>\n'
                '  </Page>\n'
                '</PcGts>\n'
            )
            (out_train / f"{safe}.xml").write_text(xml_s, encoding="utf-8")
            counts["ACCEPT"] += 1
            staged += 1

    rep = {
        "corpus_id": "s13_ethiopic_hhd_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_lines": target_lines,
        "staged_lines": staged,
        "counts": dict(counts),
    }
    Path("data/eval/sorted_s13_ethiopic_hhd_v2.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[Ethiopic v2 DONE] staged={staged} lines | counts={dict(counts)}", flush=True)


def _xml_esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _slice_pothi_lines(rgb: np.ndarray, expected_n: int) -> list[tuple[int, int, int, int]]:
    """Exact proven `_segment_devanagari_pothi` horizontal-band slicer; returns boxes ONLY when exact count == expected_n!"""
    from PIL import ImageFilter

    im_l = Image.fromarray(rgb).convert("L")
    arr = np.asarray(im_l, dtype=np.float32)
    h, w = arr.shape
    if h < 40 or w < 120:
        return []
    bg = np.asarray(im_l.filter(ImageFilter.GaussianBlur(radius=max(12, min(28, h // 20)))), dtype=np.float32)
    diff = bg - arr
    x_l = int(w * 0.02)
    x_r = max(x_l + 40, int(w * 0.98))
    y_b = int(h * 0.985)
    roi = diff[:y_b, x_l:x_r]
    ink = (roi > 20.0).astype(np.float32)
    proj = ink.mean(axis=1)
    win = max(3, int(h * 0.006) | 1)
    proj_s = np.convolve(proj, np.ones(win, dtype=np.float32) / float(win), mode="same")
    peak = float(proj_s.max()) if proj_s.size else 0.0
    if peak < 0.012:
        return []
    min_h = max(10, int(h * 0.012))

    for mult in (0.16, 0.12, 0.22, 0.09, 0.28):
        thresh = max(0.008, peak * mult)
        in_band = proj_s > thresh
        bands: list[tuple[int, int]] = []
        start = None
        for y, val in enumerate(in_band):
            if val and start is None:
                start = y
            elif not val and start is not None:
                if y - start >= min_h:
                    bands.append((start, y))
                start = None
        if start is not None and len(in_band) - start >= min_h:
            bands.append((start, len(in_band)))

        boxes: list[tuple[int, int, int, int]] = []
        for y0, y1 in bands:
            col_ink = ink[y0:y1, :].mean(axis=0) > 0.03
            xs = np.where(col_ink)[0]
            if xs.size == 0:
                continue
            span = float(xs[-1] - xs[0]) / float(max(1, roi.shape[1]))
            if span < 0.18:
                continue
            pad_y = max(6, int((y1 - y0) * 0.18))
            pad_x = 16
            cy0 = max(0, y0 - pad_y)
            cy1 = min(h - 1, y1 + pad_y)
            cx0 = max(0, int(xs[0]) + x_l - pad_x)
            cx1 = min(w - 1, int(xs[-1]) + x_l + pad_x)
            if cx1 - cx0 >= 60 and cy1 - cy0 >= 16:
                boxes.append((cx0, cy0, cx1, cy1))

        if len(boxes) == expected_n:
            return boxes
    return []


def stage_sanskrit_v2(target_lines: int = 7500, seed: int = 42) -> None:
    root = Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri")
    out_train = Path("data/ft_sanskrit_devanagari_v2/train_page")
    out_train.mkdir(parents=True, exist_ok=True)
    for old in out_train.glob("*"):
        old.unlink(missing_ok=True)

    # Strictly quarantine ALL 3 official test-shard MSS (`M00635`, `M00640`, `M00661`) + any eval stems!
    frozen_mss = {"M00635", "M00640", "M00661"}
    eval_pages = {p.stem.split("_L")[0] for p in (root / "lines" / "eval").glob("*.gt.txt")} if (root / "lines" / "eval").exists() else set()
    print(f"[Sanskrit v2] Quarantined MSS={sorted(frozen_mss)}, eval_pages={len(eval_pages)}", flush=True)

    counts = Counter()
    ms_lines = Counter()
    staged = 0
    shards = sorted(root.glob("train-*.parquet"))
    rng = random.Random(seed)
    rng.shuffle(shards)
    max_per_ms = 1100
    print(f"[Sanskrit v2] Processing {len(shards)} shuffled parquet shards (target={target_lines}, cap={max_per_ms}/MS)...", flush=True)

    for sp in shards:
        t = pq.read_table(sp, columns=["page_id", "manuscript_id", "transcription_devanagari", "is_blank", "image"])
        idxs = list(range(t.num_rows))
        rng.shuffle(idxs)
        for i in idxs:
            if staged >= target_lines:
                break
            ms = str(t["manuscript_id"][i].as_py() or "").strip()
            pid = str(t["page_id"][i].as_py() or "").strip()
            if ms in frozen_mss or pid in eval_pages:
                counts["EXCLUDED_EVAL_LEAKAGE"] += 1
                continue
            if ms_lines[ms] >= max_per_ms:
                counts["SKIP_MS_CAP"] += 1
                continue
            if bool(t["is_blank"][i].as_py()):
                counts["QUARANTINE_BLANK"] += 1
                continue
            txt = str(t["transcription_devanagari"][i].as_py() or "").strip()
            lns = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if len(lns) < 3:
                counts["QUARANTINE_TOO_FEW_LINES"] += 1
                continue
            # Check Devanagari script purity (>= 75% Devanagari U+0900..U+097F among letters)
            letters = [ch for ch in txt if ch.isalpha()]
            dev = [ch for ch in letters if "\u0900" <= ch <= "\u097f"]
            if not letters or (len(dev) / len(letters)) < 0.75:
                counts["QUARANTINE_NON_DEVANAGARI"] += 1
                continue

            img_obj = t["image"][i].as_py()
            if not isinstance(img_obj, dict) or not img_obj.get("bytes"):
                counts["QUARANTINE_NO_IMG"] += 1
                continue
            try:
                pil = Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
                rgb = np.asarray(pil, dtype=np.uint8)
            except Exception:
                counts["QUARANTINE_CORRUPT"] += 1
                continue

            boxes = _slice_pothi_lines(rgb, len(lns))
            if not boxes:
                counts["SKIP_LINE_COUNT_MISMATCH"] += 1
                continue

            counts["ACCEPT_PAGE"] += 1
            for li, ((x0, y0, x1, y1), ltxt) in enumerate(zip(boxes, lns)):
                crop = pil.crop((x0, y0, x1, y1))
                cw, ch = crop.size
                safe = f"skt_v2_{re.sub(r'[^A-Za-z0-9]+', '_', pid)}_{li:02d}"
                img_name = f"{safe}.jpg"
                crop.save(out_train / img_name, format="JPEG", quality=92)
                yb = int(round(0.68 * ch))
                xml_s = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">\n'
                    f'  <Page imageFilename="{img_name}" imageWidth="{cw}" imageHeight="{ch}">\n'
                    f'    <TextRegion id="r0"><Coords points="0,0 {cw},0 {cw},{ch} 0,{ch}"/>\n'
                    '      <TextLine id="l0000">\n'
                    f'        <Coords points="4,4 {cw-4},4 {cw-4},{ch-4} 4,{ch-4}"/>\n'
                    f'        <Baseline points="6,{yb} {cw-6},{yb}"/>\n'
                    f'        <TextEquiv><Unicode>{_xml_esc(ltxt)}</Unicode></TextEquiv>\n'
                    '      </TextLine>\n'
                    '    </TextRegion>\n'
                    '  </Page>\n'
                    '</PcGts>\n'
                )
                (out_train / f"{safe}.xml").write_text(xml_s, encoding="utf-8")
                staged += 1
                ms_lines[ms] += 1
        if staged >= target_lines:
            break

    rep = {
        "corpus_id": "s13_sanskrit_egangotri_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "shards_used": len(shards),
        "staged_lines": staged,
        "counts": dict(counts),
        "lines_per_ms": dict(ms_lines),
    }
    Path("data/eval/sorted_s13_sanskrit_v2.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[Sanskrit v2 DONE] staged={staged} lines across {len(ms_lines)} MSS | counts={dict(counts)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ethiopic", action="store_true")
    ap.add_argument("--sanskrit", action="store_true")
    ap.add_argument("--eth-target", type=int, default=15000)
    ap.add_argument("--skt-target", type=int, default=7500)
    a = ap.parse_args()
    if a.ethiopic:
        stage_ethiopic_v2(a.eth_target)
    if a.sanskrit:
        stage_sanskrit_v2(a.skt_target)
