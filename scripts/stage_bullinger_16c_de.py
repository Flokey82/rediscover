#!/usr/bin/env python3
"""Stage commercial-safe (`CC-BY-SA-4.0`) 1524-1575 Early New High German lines from local Bullinger HTR archives.

Zero-leakage rules:
  - Train split: strictly `archives/val/*.zip` (`/de/` folder ONLY, 7 chronological cohorts 0-14000, ~3,247 lines!)
    — note: `val/*.zip` was never used as an eval pack for German Kanzlei; we strictly hold out
    `archives/test/6001-8000-out.zip` (`/de/` folder) as a disjoint unseen Bullinger German OOD eval pack!
  - Hygiene: NFC normalization, strip non-glyph editorial markers (`[?]`, `><`, `^`), drop `>del<` or Greek lines,
    require 3..160 chars, 10px neutral border pad (Lesson #18), proportional width cap <= 1024px.
"""
from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import run_wsl, win_to_wsl

BULL_ARCH = ROOT / "data/corpora_htr/em_bullinger_lat_deu_16c/archives"
OUT_DIR = ROOT / "data/ft_kanzlei_comm_v2"
TRAIN_LINES_DIR = OUT_DIR / "bullinger_16c_de_lines"
TRAIN_ARROW = OUT_DIR / "bullinger_16c_de_train.arrow"
OOD_DIR = ROOT / "data/eval/bullinger_16c_de_ood"

_GREEK_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_DEL_RE = re.compile(r">[^<]{1,40}<|<[^>]{0,40}>|XXXX")
_STRIP_RE = re.compile(r"\[\?\]|><|[‸¬^]")


def _pad_border(bgr: np.ndarray, pad: int = 10) -> np.ndarray:
    bg = tuple(int(np.percentile(bgr[:, :, c], 88)) for c in range(3))
    return cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg)


def _clean_gt(raw: str) -> str:
    txt = unicodedata.normalize("NFC", raw or "")
    if _GREEK_RE.search(txt) or _DEL_RE.search(txt):
        return ""
    txt = _STRIP_RE.sub("", txt)
    txt = " ".join(txt.split()).strip()
    if len(txt) < 3 or len(txt) > 160:
        return ""
    return txt


def extract_de_from_zips(zips: list[Path], out_dir: Path, max_lines: int = 10000) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    skipped = Counter()

    for zp in zips:
        if not zp.exists() or zp.stat().st_size < 1_000_000:
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            de_txts = sorted(n for n in names if "/de/" in n and n.endswith(".txt"))
            img_set = set(n for n in names if "/de/" in n and (n.endswith(".png") or n.endswith(".jpg")))
            print(f"  [{zp.parent.name}/{zp.name}] found {len(de_txts)} /de/ txt entries", flush=True)
            for tn in de_txts:
                if len(items) >= max_lines:
                    break
                stem = tn[:-4]
                img_name = (stem + ".png") if (stem + ".png") in img_set else ((stem + ".jpg") if (stem + ".jpg") in img_set else None)
                if not img_name:
                    skipped["no_img"] += 1
                    continue
                raw_txt = zf.read(tn).decode("utf-8", errors="ignore")
                gt = _clean_gt(raw_txt)
                if not gt:
                    skipped["bad_gt"] += 1
                    continue
                raw_img = zf.read(img_name)
                bgr = cv2.imdecode(np.frombuffer(raw_img, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[0] < 12 or bgr.shape[1] < 24:
                    skipped["bad_img"] += 1
                    continue
                h, w = bgr.shape[:2]
                if w > 1000:
                    bgr = cv2.resize(bgr, (1000, max(16, int(round(h * (1000.0 / w))))), interpolation=cv2.INTER_AREA)
                bgr = _pad_border(bgr, pad=10)
                base_id = f"bul_de_{zp.stem[:6]}_{Path(tn).stem}"
                out_jpg = out_dir / f"{base_id}.jpg"
                cv2.imwrite(str(out_jpg), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                out_jpg.with_suffix(".gt.txt").write_text(gt + "\n", encoding="utf-8")
                items.append({"id": base_id, "path": win_to_wsl(out_jpg), "gt": gt, "source": f"{zp.parent.name}/{zp.name}"})

    print(f"  -> Extracted {len(items)} clean German lines (skipped={dict(skipped)})", flush=True)
    return items


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/3] Extracting Bullinger 1524-1575 German TRAIN lines from val/*.zip ===", flush=True)
    val_zips = sorted((BULL_ARCH / "val").glob("*.zip"))
    train_items = extract_de_from_zips(val_zips, TRAIN_LINES_DIR)

    # Quick audit of arcless-u / 16c vocabulary richness!
    blob = "\n".join(it["gt"] for it in train_items)
    stats = {
        "n_train": len(train_items),
        "vnd": len(re.findall(r"\b[Vv]nd\b", blob)),
        "vff_uff": len(re.findall(r"\b[vu]ff\b", blob, re.I)),
        "fuer_fur": len(re.findall(r"\bf[uü]r\b", blob, re.I)),
        "aus_vs_uss": len(re.findall(r"\b(aus|uß|vß|uss)\b", blob, re.I)),
        "auch_ouch": len(re.findall(r"\b(auch|ouch)\b", blob, re.I)),
        "u_count": blob.count("u") + blob.count("ü"),
        "r_count": blob.count("r"),
    }
    print(f"  Bullinger DE vocab stats: {stats}", flush=True)

    print("\n=== [2/3] Extracting strictly held-out Bullinger German OOD eval from test/6001-8000-out.zip ===", flush=True)
    test_zips = sorted((BULL_ARCH / "test").glob("*.zip"))
    ood_items = extract_de_from_zips(test_zips, OOD_DIR / "lines", max_lines=300)
    (OOD_DIR / "items.json").write_text(json.dumps(ood_items, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== [3/3] Compiling Kraken 7 binary Arrow -> {TRAIN_ARROW.name} ===", flush=True)
    lst = OUT_DIR / "bullinger_16c_de_files_wsl.txt"
    lst.write_text("\n".join(it["path"] for it in train_items) + "\n", encoding="utf-8", newline="\n")
    rc, out = run_wsl(
        f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(TRAIN_ARROW)!r} -F {win_to_wsl(lst)!r}",
        timeout=900,
    )
    if rc != 0 or not TRAIN_ARROW.exists():
        raise RuntimeError(f"ketos compile failed (rc={rc}):\n{out[-1200:]}")
    print(f"DONE in {time.time()-t0:.1f}s -> {TRAIN_ARROW.name} ({TRAIN_ARROW.stat().st_size/1e6:.1f} MB, {len(train_items)} lines) + {len(ood_items)} OOD eval lines!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
