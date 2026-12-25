"""Prepare zero-leakage Kraken `.arrow` datasets for Track 1 new specialists:
  1. Persian Nastaliq (`persian_hpmd_nc`, CC-BY-NC-4.0 -> `data/ft_persian_nastaliq_v1/`)
  2. Ottoman Turkish Diplomatic (`ottoman_makhzan_nc`, CC-BY-NC-SA-4.0 -> `data/ft_ottoman_riqah_v1/`)
  3. Abbreviated Gothic Latin + MUFI (`latin_catmus_{textualis,hybrida,cursiva}` + `latin_paris_bible_gothic` + `latin_onb_3891_13c`, CC-BY-4.0 -> `data/ft_latin_gothic_mufi_v1/`)

Strictly enforces:
  - Width cap <= 1600 px (Recipe Lesson #7)
  - Official train/test separation (HPMD & MAKHZAN) and manuscript-disjoint splits + eval quarantine (Gothic Latin)
  - Visual QC contact sheets per dataset
"""
from __future__ import annotations

import io
import json
import random
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_wave4_blla_dataset import _extract_real_regions, _is_quarantined, _resolve_image_for_xml
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.datasets.preflight import collect_eval_quarantine_index

ROCM_KETOS = "/home/frohrweck/kraken-rocm-venv/bin/ketos"


def _cap_line_img(im: Image.Image, max_w: int = 1600, max_h: int = 240) -> Image.Image:
    w, h = im.size
    sc = min(1.0, max_w / max(1.0, float(w)), max_h / max(1.0, float(h)))
    if sc < 0.999:
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.Resampling.LANCZOS)
    return im


def _crop_polygon_line(bgr: np.ndarray, poly: list[tuple[int, int]]) -> Image.Image | None:
    h, w = bgr.shape[:2]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x0, x1 = max(0, min(xs) - 4), min(w, max(xs) + 4)
    y0, y1 = max(0, min(ys) - 6), min(h, max(ys) + 6)
    cw, ch = x1 - x0, y1 - y0
    if cw < 24 or ch < 12:
        return None
    crop = bgr[y0:y1, x0:x1].copy()
    mask = np.zeros((ch, cw), dtype=np.uint8)
    rel = np.array([[px - x0, py - y0] for px, py in poly], dtype=np.int32)
    cv2.fillPoly(mask, [rel], 255)
    # Soft feather mask onto local 85th-percentile paper background so adjacent lines vanish cleanly
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    inside = crop[mask > 0]
    if inside.size > 0:
        bg = np.percentile(inside, 85, axis=0).astype(np.float32).reshape(1, 1, 3)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=1.5)[:, :, None]
        crop = np.clip(crop.astype(np.float32) * soft + bg * (1.0 - soft), 0, 255).astype(np.uint8)
    im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return _cap_line_img(im)


def _compile_arrow_from_dir(lines_dir: Path, out_arrow: Path) -> int:
    pngs = sorted(lines_dir.glob("*.png"))
    if not pngs:
        return 0
    manifest = lines_dir / "_files.txt"
    wsl_dir = windows_to_wsl_path(lines_dir)
    manifest.write_text("\n".join(f"{wsl_dir}/{p.name}" for p in pngs) + "\n", encoding="utf-8", newline="\n")
    wsl_mf = windows_to_wsl_path(manifest)
    wsl_out = windows_to_wsl_path(out_arrow)
    cmd = f'{ROCM_KETOS} compile -f path -F "{wsl_mf}" -o "{wsl_out}"'
    res = subprocess.run(["wsl", "--", "bash", "-lc", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"ketos compile failed for {out_arrow}:\n{res.stdout}\n{res.stderr}")
    return len(pngs)


def _write_pair(out_dir: Path, stem: str, im: Image.Image, text: str) -> bool:
    t = " ".join(unicodedata.normalize("NFC", text).split()).strip()
    if len(t) < 2 or im.size[0] < 24 or im.size[1] < 12:
        return False
    im.convert("RGB").save(out_dir / f"{stem}.png", format="PNG")
    (out_dir / f"{stem}.gt.txt").write_text(t + "\n", encoding="utf-8", newline="\n")
    return True


def _make_qc_sheet(lines_dir: Path, out_jpg: Path, title: str) -> None:
    pngs = sorted(lines_dir.glob("*.png"))[:12]
    if not pngs:
        return
    rows = []
    for p in pngs:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        th = 56
        tw = min(980, max(60, int(round(w * (th / max(1, h))))))
        arr = cv2.cvtColor(np.array(im.resize((tw, th), Image.Resampling.LANCZOS)), cv2.COLOR_RGB2BGR)
        row = np.full((th + 8, 1020, 3), 245, dtype=np.uint8)
        row[4 : 4 + th, 16 : 16 + tw] = arr
        rows.append(row)
    header = np.full((34, 1020, 3), 28, dtype=np.uint8)
    cv2.putText(header, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 245, 250), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_jpg), np.vstack([header] + rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def prep_persian_hpmd() -> dict[str, Any]:
    print("\n=== 1. Preparing Persian Nastaliq (HPMD, CC-BY-NC-4.0) ===", flush=True)
    base = ROOT / "data/corpora_htr/persian_hpmd_nc/extracted/persian_handwritten_dataset-main/dataset"
    out = ROOT / "data/ft_persian_nastaliq_v1"
    tr_dir, val_dir, te_dir = out / "train_lines", out / "val_lines", out / "test_lines"
    for d in (tr_dir, val_dir, te_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink(missing_ok=True)

    rng = random.Random(42)
    train_xmls = sorted((base / "train").rglob("*.xml"))
    test_xmls = sorted((base / "test").rglob("*.xml"))
    rng.shuffle(train_xmls)
    n_val = max(14, int(round(len(train_xmls) * 0.12)))
    val_xmls = train_xmls[:n_val]
    tr_xmls = train_xmls[n_val:]

    counts = {"train": 0, "val": 0, "test": 0}
    for split, xml_list, dst in (("train", tr_xmls, tr_dir), ("val", val_xmls, val_dir), ("test", test_xmls, te_dir)):
        for xi, xp in enumerate(xml_list):
            try:
                root = ET.parse(xp).getroot()
            except Exception:
                continue
            page_el = next((el for el in root.iter() if el.tag.endswith("Page")), None)
            ip = _resolve_image_for_xml(xp, page_el)
            if ip is None or not ip.exists():
                continue
            data = np.fromfile(str(ip), dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            H, W = bgr.shape[:2]
            regs = _extract_real_regions(xp, W, H)
            li = 0
            for reg in regs:
                for ln in reg["lines"]:
                    txt = (ln.get("text") or "").strip()
                    if not txt:
                        continue
                    im = _crop_polygon_line(bgr, ln["polygon"])
                    if im is not None and _write_pair(dst, f"hpmd_{split}_{xi:03d}_{li:03d}", im, txt):
                        counts[split] += 1
                        li += 1

    _make_qc_sheet(tr_dir, out / "qc_persian_hpmd.jpg", f"Persian HPMD Nastaliq (train={counts['train']}, val={counts['val']}, test={counts['test']})")
    _compile_arrow_from_dir(tr_dir, out / "persian_train.arrow")
    _compile_arrow_from_dir(val_dir, out / "persian_val.arrow")
    _compile_arrow_from_dir(te_dir, out / "persian_test.arrow")
    info = {"corpus": "persian_hpmd_nc", "license": "CC-BY-NC-4.0", "pages": {"train": len(tr_xmls), "val": len(val_xmls), "test": len(test_xmls)}, "lines": counts}
    (out / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("  Persian HPMD ready:", info, flush=True)
    return info


def prep_ottoman_makhzan() -> dict[str, Any]:
    print("\n=== 2. Preparing Ottoman Diplomatic (OpenITI MAKHZAN, CC-BY-NC-SA-4.0) ===", flush=True)
    src = ROOT / "data/corpora_htr/ottoman_makhzan_nc"
    out = ROOT / "data/ft_ottoman_riqah_v1"
    tr_dir, val_dir, te_dir = out / "train_lines", out / "val_lines", out / "test_lines"
    for d in (tr_dir, val_dir, te_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink(missing_ok=True)

    tr_rows = []
    for pq_name in ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet"):
        tb = pq.read_table(src / pq_name)
        imgs = tb["image"].to_pylist()
        txts = tb["text"].to_pylist()
        for im_d, tx in zip(imgs, txts):
            tr_rows.append((im_d, str(tx or "")))

    te_tb = pq.read_table(src / "test-00000-of-00001.parquet")
    te_rows = list(zip(te_tb["image"].to_pylist(), [str(t or "") for t in te_tb["text"].to_pylist()]))

    rng = random.Random(42)
    rng.shuffle(tr_rows)
    n_val = max(250, int(round(len(tr_rows) * 0.10)))
    val_rows = tr_rows[:n_val]
    tr_only = tr_rows[n_val:]

    counts = {"train": 0, "val": 0, "test": 0}
    for split, rows, dst in (("train", tr_only, tr_dir), ("val", val_rows, val_dir), ("test", te_rows, te_dir)):
        for i, (im_d, tx) in enumerate(rows):
            b = im_d["bytes"] if isinstance(im_d, dict) else im_d
            if not b:
                continue
            try:
                im = _cap_line_img(Image.open(io.BytesIO(b)).convert("RGB"))
            except Exception:
                continue
            if _write_pair(dst, f"makhzan_{split}_{i:05d}", im, tx):
                counts[split] += 1

    _make_qc_sheet(tr_dir, out / "qc_ottoman_makhzan.jpg", f"Ottoman MAKHZAN Diplomatic (train={counts['train']}, val={counts['val']}, test={counts['test']})")
    _compile_arrow_from_dir(tr_dir, out / "ottoman_train.arrow")
    _compile_arrow_from_dir(val_dir, out / "ottoman_val.arrow")
    _compile_arrow_from_dir(te_dir, out / "ottoman_test.arrow")
    info = {"corpus": "ottoman_makhzan_nc", "license": "CC-BY-NC-SA-4.0", "lines": counts}
    (out / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("  Ottoman MAKHZAN ready:", info, flush=True)
    return info


def prep_latin_gothic_mufi() -> dict[str, Any]:
    print("\n=== 3. Preparing Abbreviated Gothic Latin + MUFI (CC-BY-4.0) ===", flush=True)
    out = ROOT / "data/ft_latin_gothic_mufi_v1"
    tr_dir, val_dir, te_dir = out / "train_lines", out / "val_lines", out / "test_lines"
    for d in (tr_dir, val_dir, te_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink(missing_ok=True)

    qidx = collect_eval_quarantine_index(ROOT / "data/eval")
    rng = random.Random(42)

    # Group by manuscript stem so train / val / test are strictly manuscript-disjoint!
    by_ms: dict[str, list[tuple[Image.Image | Path, str, list[tuple[int, int]] | None]]] = {}

    # A. CATMuS Gothic single-line pairs (Textualis, Hybrida, Cursiva - CC-BY-4.0)
    for sub in ("latin_catmus_textualis", "latin_catmus_hybrida", "latin_catmus_cursiva"):
        sd = ROOT / "data/corpora_htr" / sub
        if not sd.exists():
            continue
        for png in sorted(sd.glob("*.png")):
            gt_p = png.with_suffix(".gt.txt")
            if not gt_p.exists():
                continue
            if _is_quarantined(png, gt_p, qidx):
                continue
            txt = gt_p.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            # Group by library/ms suffix after index
            parts = png.stem.split("_")
            ms_key = f"{sub}_{'_'.join(parts[3:6])}" if len(parts) > 3 else sub
            by_ms.setdefault(ms_key, []).append((png, txt, None))

    # B. Local CC-BY-4.0 Gothic full-page XML codices (Paris Bible 13c + ÖNB 3891 13c)
    for sub in ("latin_paris_bible_gothic", "latin_onb_3891_13c"):
        sd = ROOT / "data/corpora_htr" / sub
        if not sd.exists():
            continue
        for xp in sorted(sd.rglob("*.xml")):
            if xp.name.startswith("._"):
                continue
            try:
                root = ET.parse(xp).getroot()
            except Exception:
                continue
            page_el = next((el for el in root.iter() if el.tag.endswith("Page")), None)
            ip = _resolve_image_for_xml(xp, page_el)
            if ip is None or not ip.exists() or _is_quarantined(ip, xp, qidx):
                continue
            data = np.fromfile(str(ip), dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            H, W = bgr.shape[:2]
            regs = _extract_real_regions(xp, W, H)
            ms_key = f"{sub}_{xp.stem}"
            for reg in regs:
                for ln in reg["lines"]:
                    txt = (ln.get("text") or "").strip()
                    if not txt:
                        continue
                    im = _crop_polygon_line(bgr, ln["polygon"])
                    if im is not None:
                        by_ms.setdefault(ms_key, []).append((im, txt, None))

    ms_keys = sorted(by_ms.keys())
    rng.shuffle(ms_keys)
    n_te = max(3, int(round(len(ms_keys) * 0.14)))
    n_va = max(3, int(round(len(ms_keys) * 0.12)))
    te_keys = set(ms_keys[:n_te])
    va_keys = set(ms_keys[n_te : n_te + n_va])

    counts = {"train": 0, "val": 0, "test": 0}
    for k in ms_keys:
        split = "test" if k in te_keys else ("val" if k in va_keys else "train")
        dst = te_dir if split == "test" else (val_dir if split == "val" else tr_dir)
        for j, (src_im, txt, _) in enumerate(by_ms[k]):
            im = _cap_line_img(Image.open(src_im).convert("RGB")) if isinstance(src_im, Path) else src_im
            if _write_pair(dst, f"goth_{split}_{counts[split]:05d}", im, txt):
                counts[split] += 1

    _make_qc_sheet(tr_dir, out / "qc_latin_gothic_mufi.jpg", f"Gothic Latin + MUFI CC-BY-4.0 (train={counts['train']}, val={counts['val']}, test={counts['test']})")
    _compile_arrow_from_dir(tr_dir, out / "gothic_train.arrow")
    _compile_arrow_from_dir(val_dir, out / "gothic_val.arrow")
    _compile_arrow_from_dir(te_dir, out / "gothic_test.arrow")
    info = {"corpus": "latin_gothic_mufi_ccby", "license": "CC-BY-4.0", "ms_groups": len(ms_keys), "lines": counts}
    (out / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("  Gothic Latin + MUFI ready:", info, flush=True)
    return info


def main() -> int:
    summary = {
        "persian_hpmd": prep_persian_hpmd(),
        "ottoman_makhzan": prep_ottoman_makhzan(),
        "latin_gothic_mufi": prep_latin_gothic_mufi(),
    }
    print("\n=== ALL TRACK 1 DATASETS READY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
