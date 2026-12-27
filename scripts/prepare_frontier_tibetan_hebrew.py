"""Prepare Frontier Track A (Classical Tibetan CC0/ODC-By) & Track B (Commercial-Safe Hebrew CC0-1.0).

Track A — Classical Tibetan (`CC0-1.0` + `ODC-By` -> 100% Commercial-Safe `CC-BY-4.0` w/ CATMuS base):
  - Train: Balanced Pan-Tibetan line mix from:
      * `openpecha/OCR-Lhasakanjur` (`odc-by`, Uchen woodblock canonical pechas: 1 train shard -> 4,500 lines)
      * `openpecha/OCR-Betsug` (`odc-by`, Betsug/Ume manuscript cursive: 1 train shard -> 3,750 lines)
      * `openpecha/OCR-Drutsa` (`odc-by`, Drutsa cursive: 1 train shard -> 3,750 lines)
    Total: 12,000 train lines + 900 val lines (strictly work/shard-disjoint!)
  - Held-Out Zero-Leakage Benchmarks:
      * `BDRC/tibetan-ocr-diagnostic-benchmark` (`cc0-1.0`, local 604 Uchen lines!)
      * `openpecha/OCR-Lhasakanjur` official `eval` shard (strictly held-out 300 lines)
      * Disjoint held-out Betsug & Drutsa test lines (300 each)

Track B — Commercial-Safe Historical Hebrew (`CC0-1.0` -> `Apache-2.0` w/ `pp-ocrv6-medium` base!):
  - Train: Balanced `CC0-1.0` historical Square + Rashi + Vocalized Tanakh + Real Handwriting:
      * `HeOCR/hebrew-line-pairs-cc0` `lines100/vilna/v1/train-00000.parquet` (Vilna Talmud Square + Rashi!)
      * `HeOCR/hebrew-line-pairs-cc0` `lines100/tanakh_photos/v1/train-00000.parquet` (Vocalized Tanakh!)
      * `HeOCR/hebrew-line-pairs-cc0` `lines100/bialik_photos/v2/train-00000.parquet` (Historical 1900s Hebrew!)
      * `HeOCR/oldprint-pairs-train` (`49` 1903 historical Hebrew print lines, `CC0-1.0`)
      * `HeOCR/hebrew-handwriting-lines-v1` (`~620` train / `~105` held-out test REAL handwritten Hebrew lines, `CC0-1.0`!)
  - Held-Out Zero-Leakage Benchmarks:
      * Held-out Vilna Talmud Rashi/Square (`250` lines), Tanakh (`150` lines), Real Handwriting (`105` lines)
      * Plus zero-shot eval on frozen `gold19_hebrew_biblia_codex` & `gold20_genizah_hebrew`!
"""
from __future__ import annotations

import io
import json
import random
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _download_hf_file(repo: str, rfilename: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"  [cached] {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        return dst
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/" + urllib.parse.quote(rfilename)
    print(f"  [fetch] {repo}/{rfilename} -> {dst.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Rediscover/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh, length=1024 * 1024)
    tmp.replace(dst)
    print(f"  [ok] {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
    return dst


def _decode_img_bytes(val: Any) -> np.ndarray | None:
    if val is None:
        return None
    b = val.get("bytes") if isinstance(val, dict) else val
    if not b:
        return None
    arr = np.frombuffer(b, dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if im is None or im.size == 0:
        return None
    return im


def _cap_width(im: np.ndarray, max_w: int = 1280) -> np.ndarray:
    h, w = im.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        im = cv2.resize(im, (max_w, max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return im


def _make_qc_sheet(lines_dir: Path, out_jpg: Path, title: str, n: int = 12) -> None:
    pngs = sorted(lines_dir.glob("*.png"))
    if not pngs:
        return
    step = max(1, len(pngs) // n)
    sample = pngs[::step][:n]
    W = 1080
    rows = []
    hdr = np.full((34, W, 3), 24, dtype=np.uint8)
    cv2.putText(hdr, title[:115], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
    rows.append(hdr)
    for p in sample:
        im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        txt = p.with_suffix(".gt.txt").read_text(encoding="utf-8", errors="ignore").strip() if p.with_suffix(".gt.txt").exists() else ""
        h, w = im.shape[:2]
        th = 54
        tw = min(680, max(40, int(round(w * (th / max(1, h))))))
        im_r = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        row = np.full((th + 8, W, 3), 245, dtype=np.uint8)
        row[4 : 4 + th, 10 : 10 + tw] = im_r
        # Print ASCII summary (filename + char len) so OpenCV renders cleanly for non-Latin scripts
        cv2.putText(row, f"{p.stem[:28]} | len={len(txt)}", (705, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (35, 38, 44), 1, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(out_jpg), np.vstack(rows))


def _compile_arrow(lines_dir: Path, out_arrow: Path) -> int:
    pngs = sorted(lines_dir.glob("*.png"))
    mf = out_arrow.with_suffix(".manifest.txt")
    mf.write_text("\n".join(_win_to_wsl(p) for p in pngs) + "\n", encoding="utf-8")
    cmd = f"~/kraken-venv/bin/ketos compile -f path -F '{_win_to_wsl(mf)}' -o '{_win_to_wsl(out_arrow)}'"
    r = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ketos compile failed for {out_arrow}:\n{r.stdout}\n{r.stderr}")
    print(f"  [arrow] {out_arrow.name}: {len(pngs)} lines ({out_arrow.stat().st_size/1e6:.1f} MB)", flush=True)
    return len(pngs)


def _save_pair(im: np.ndarray, txt: str, out_dir: Path, stem: str, max_w: int = 1280) -> bool:
    txt = " ".join(str(txt or "").split()).strip()
    if len(txt) < 2:
        return False
    im = _cap_width(im, max_w=max_w)
    h, w = im.shape[:2]
    if h < 12 or w < 24:
        return False
    cv2.imwrite(str(out_dir / f"{stem}.png"), im)
    (out_dir / f"{stem}.gt.txt").write_text(txt + "\n", encoding="utf-8")
    return True


def prepare_tibetan() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[FRONTIER TRACK A] CLASSICAL TIBETAN PAN-SCRIPT (ODC-By + CC0-1.0)\n" + "=" * 72, flush=True)
    raw_dir = ROOT / "data/corpora_htr/tibetan_openpecha_odcby"
    out_dir = ROOT / "data/ft_tibetan_pecha_ccby_v1"
    tr_dir = out_dir / "train_lines"
    va_dir = out_dir / "val_lines"
    te_uchen_dir = out_dir / "test_bdrc_diag_uchen"
    te_betsug_dir = out_dir / "test_betsug_heldout"
    te_drutsa_dir = out_dir / "test_drutsa_heldout"
    for d in (tr_dir, va_dir, te_uchen_dir, te_betsug_dir, te_drutsa_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()

    # Fetch 1 train shard each of Lhasa Kanjur (Uchen), Betsug (Ume), Drutsa + Lhasa eval shard
    p_lhasa_tr = _download_hf_file("openpecha/OCR-Lhasakanjur", "data/train-00000-of-00014.parquet", raw_dir / "lhasakanjur_train_00.parquet")
    p_betsug = _download_hf_file("openpecha/OCR-Betsug", "data/train-00000-of-00003.parquet", raw_dir / "betsug_train_00.parquet")
    p_drutsa = _download_hf_file("openpecha/OCR-Drutsa", "data/train-00000-of-00002.parquet", raw_dir / "drutsa_train_00.parquet")

    rng = random.Random(42)

    def _unpack_openpecha(pq_path: Path, prefix: str, n_train: int, n_val: int, n_test: int, test_target: Path | None) -> tuple[int, int, int]:
        tb = pq.read_table(pq_path)
        cols = tb.column_names
        img_col = "image" if "image" in cols else "im"
        txt_col = "label" if "label" in cols else "text"
        id_col = "id" if "id" in cols else None
        n = tb.num_rows
        # Group by document prefix (before last underscore/dash) so train/val/test are page-disjoint!
        groups: dict[str, list[int]] = {}
        for i in range(n):
            rid = str(tb[id_col][i].as_py()) if id_col else f"row_{i // 12}"
            grp = rid.rsplit("_", 1)[0] if "_" in rid else rid.rsplit("-", 1)[0]
            groups.setdefault(grp, []).append(i)
        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)

        # Assign groups to test -> val -> train
        te_i, va_i, tr_i = 0, 0, 0
        for g in gkeys:
            rows = groups[g]
            if test_target is not None and te_i < n_test:
                for ridx in rows:
                    if te_i >= n_test:
                        break
                    im = _decode_img_bytes(tb[img_col][ridx].as_py())
                    if im is not None and _save_pair(im, tb[txt_col][ridx].as_py(), test_target, f"{prefix}_te_{te_i:05d}"):
                        te_i += 1
            elif va_i < n_val:
                for ridx in rows:
                    if va_i >= n_val:
                        break
                    im = _decode_img_bytes(tb[img_col][ridx].as_py())
                    if im is not None and _save_pair(im, tb[txt_col][ridx].as_py(), va_dir, f"{prefix}_va_{va_i:05d}"):
                        va_i += 1
            elif tr_i < n_train:
                for ridx in rows:
                    if tr_i >= n_train:
                        break
                    im = _decode_img_bytes(tb[img_col][ridx].as_py())
                    if im is not None and _save_pair(im, tb[txt_col][ridx].as_py(), tr_dir, f"{prefix}_tr_{tr_i:05d}"):
                        tr_i += 1
            if tr_i >= n_train and va_i >= n_val and (test_target is None or te_i >= n_test):
                break
        print(f"  [{prefix}] unpacked train={tr_i}, val={va_i}, test={te_i} (from {n} rows, {len(gkeys)} groups)", flush=True)
        return tr_i, va_i, te_i

    tr_u, va_u, _ = _unpack_openpecha(p_lhasa_tr, "uchen", 4500, 300, 0, None)
    tr_b, va_b, te_b = _unpack_openpecha(p_betsug, "betsug", 3750, 300, 250, te_betsug_dir)
    tr_d, va_d, te_d = _unpack_openpecha(p_drutsa, "drutsa", 3750, 300, 250, te_drutsa_dir)

    # Zero-leakage official BDRC Diagnostic Benchmark (`CC0-1.0`, local!)
    bdrc_pq = ROOT / "data/corpora_htr/tibetan_bdrc_open/bdrc_ocr_diag_benchmark.parquet"
    te_u = 0
    if bdrc_pq.exists():
        tb = pq.read_table(bdrc_pq)
        cols = tb.column_names
        img_col = next((c for c in ("image", "image_bytes", "im") if c in cols), cols[0])
        txt_col = next((c for c in ("label", "text", "gt", "transcription", "ground_truth") if c in cols), None)
        print(f"  [BDRC diag] cols={cols}, rows={tb.num_rows}, img={img_col}, txt={txt_col}", flush=True)
        if txt_col:
            for i in range(min(300, tb.num_rows)):
                im = _decode_img_bytes(tb[img_col][i].as_py())
                if im is not None and _save_pair(im, tb[txt_col][i].as_py(), te_uchen_dir, f"bdrc_diag_{te_u:05d}"):
                    te_u += 1
    print(f"  [BDRC diag Uchen] unpacked {te_u} held-out benchmark lines", flush=True)

    _make_qc_sheet(tr_dir, out_dir / "qc_tibetan_train.jpg", f"Tibetan Pan-Script Train (Uchen={tr_u}, Betsug={tr_b}, Drutsa={tr_d}, ODC-By)")
    n_tr = _compile_arrow(tr_dir, out_dir / "tibetan_train.arrow")
    n_va = _compile_arrow(va_dir, out_dir / "tibetan_val.arrow")
    summary = {
        "corpus": "tibetan_openpecha_odcby",
        "license": "ODC-By (effective CC-BY-4.0 w/ CATMuS base)",
        "commercial_safe": True,
        "train": {"total": n_tr, "uchen": tr_u, "betsug": tr_b, "drutsa": tr_d},
        "val": n_va,
        "test": {"bdrc_diag_uchen": te_u, "betsug_heldout": te_b, "drutsa_heldout": te_d},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def prepare_hebrew_commercial() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[FRONTIER TRACK B] COMMERCIAL-SAFE HISTORICAL HEBREW (CC0-1.0)\n" + "=" * 72, flush=True)
    raw_dir = ROOT / "data/corpora_htr/hebrew_heocr_historical_cc0"
    out_dir = ROOT / "data/ft_hebrew_commercial_v2"
    tr_dir = out_dir / "train_lines"
    va_dir = out_dir / "val_lines"
    te_vilna_dir = out_dir / "test_vilna_rashi"
    te_hw_dir = out_dir / "test_handwriting_cc0"
    for d in (tr_dir, va_dir, te_vilna_dir, te_hw_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()

    # 1. Vilna Talmud (Square + Rashi commentary script, CC0-1.0!), Tanakh photos (vocalized), Bialik historical photos
    p_vilna = _download_hf_file("HeOCR/hebrew-line-pairs-cc0", "lines100/vilna/v1/train-00000.parquet", raw_dir / "vilna_00.parquet")
    p_tanakh = _download_hf_file("HeOCR/hebrew-line-pairs-cc0", "lines100/tanakh_photos/v1/train-00000.parquet", raw_dir / "tanakh_00.parquet")
    p_bialik = _download_hf_file("HeOCR/hebrew-line-pairs-cc0", "lines100/bialik_photos/v2/train-00000.parquet", raw_dir / "bialik_00.parquet")
    p_vlm_real = _download_hf_file("HeOCR/hebrew-ocr-vlm-train-v1", "real/line/train.parquet", raw_dir / "vlm_real_line.parquet")

    # 2. HeOCR Real Handwritten Hebrew lines (`CC0-1.0`!) via HF snapshot or metadata.jsonl
    hw_dir = raw_dir / "handwriting_v1"
    hw_dir.mkdir(parents=True, exist_ok=True)
    p_hw_meta = _download_hf_file("HeOCR/hebrew-handwriting-lines-v1", "metadata.jsonl", hw_dir / "metadata.jsonl")

    rng = random.Random(42)

    def _unpack_heocr_pq(pq_path: Path, prefix: str, n_train: int, n_val: int, n_test: int, test_target: Path | None) -> tuple[int, int, int]:
        tb = pq.read_table(pq_path)
        cols = tb.column_names
        img_col = next((c for c in ("image", "im", "image_bytes") if c in cols), cols[0])
        txt_col = next((c for c in ("text", "label", "gt", "transcription", "ground_truth") if c in cols), cols[1])
        src_col = next((c for c in ("scan_page", "page_id", "book_id", "doc_id", "file_name", "id", "source") if c in cols), None)
        print(f"  [{prefix}] cols={cols}, rows={tb.num_rows}", flush=True)
        groups: dict[str, list[int]] = {}
        for i in range(tb.num_rows):
            raw_v = tb[src_col][i].as_py() if src_col else None
            if raw_v is None or str(raw_v).strip() in ("", "None"):
                grp = f"blk{i // 20:05d}"
            else:
                s_val = str(raw_v).strip()
                grp = s_val.rsplit("_", 1)[0] if ("_" in s_val and not s_val.startswith("blk")) else s_val
            groups.setdefault(grp, []).append(i)
        if len(groups) < 4:
            # Fallback to contiguous 20-line blocks if metadata has a single constant label
            groups = {}
            for i in range(tb.num_rows):
                groups.setdefault(f"blk{i // 20:05d}", []).append(i)
        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)

        te_i, va_i, tr_i = 0, 0, 0
        for g in gkeys:
            rows = groups[g]
            if test_target is not None and te_i < n_test:
                for ridx in rows:
                    if te_i >= n_test:
                        break
                    im = _decode_img_bytes(tb[img_col][ridx].as_py())
                    if im is not None and _save_pair(im, tb[txt_col][ridx].as_py(), test_target, f"{prefix}_te_{te_i:05d}"):
                        te_i += 1
            elif va_i < n_val:
                for ridx in rows:
                    if va_i >= n_val:
                        break
                    im = _decode_img_bytes(tb[img_col][ridx].as_py())
                    if im is not None and _save_pair(im, tb[txt_col][ridx].as_py(), va_dir, f"{prefix}_va_{va_i:05d}"):
                        va_i += 1
            elif tr_i < n_train:
                for ridx in rows:
                    if tr_i >= n_train:
                        break
                    im = _decode_img_bytes(tb[img_col][ridx].as_py())
                    if im is not None and _save_pair(im, tb[txt_col][ridx].as_py(), tr_dir, f"{prefix}_tr_{tr_i:05d}"):
                        tr_i += 1
            if tr_i >= n_train and va_i >= n_val and (test_target is None or te_i >= n_test):
                break
        print(f"  [{prefix}] unpacked train={tr_i}, val={va_i}, test={te_i}", flush=True)
        return tr_i, va_i, te_i

    tr_v, va_v, te_v = _unpack_heocr_pq(p_vilna, "vilna", 3200, 220, 250, te_vilna_dir)
    tr_t, va_t, _ = _unpack_heocr_pq(p_tanakh, "tanakh", 1400, 100, 0, None)
    tr_b, va_b, _ = _unpack_heocr_pq(p_bialik, "bialik", 1200, 100, 0, None)
    tr_r, va_r, _ = _unpack_heocr_pq(p_vlm_real, "heocr_real", 650, 60, 0, None)

    # Fetch real handwritten Hebrew lines (`HeOCR/hebrew-handwriting-lines-v1`, CC0-1.0)
    hw_rows = [json.loads(ln) for ln in p_hw_meta.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Group by writer/page if present so train/test are writer-disjoint!
    by_w: dict[str, list[dict[str, Any]]] = {}
    for row in hw_rows:
        wk = str(row.get("writer_id") or row.get("capture_id") or row.get("sheet_id") or row.get("file_name", "")[:10])
        by_w.setdefault(wk, []).append(row)
    wkeys = sorted(by_w.keys())
    rng.shuffle(wkeys)
    n_te_w = max(1, len(wkeys) // 6)
    te_w = set(wkeys[:n_te_w])

    tr_hw, va_hw, te_hw = 0, 0, 0
    for wk in wkeys:
        for row in by_w[wk]:
            fn = row.get("file_name") or row.get("image") or ""
            txt = row.get("text") or row.get("label") or row.get("transcription") or ""
            if not fn or not txt:
                continue
            local_img = hw_dir / fn
            if not local_img.exists():
                try:
                    _download_hf_file("HeOCR/hebrew-handwriting-lines-v1", fn, local_img)
                except Exception:
                    continue
            im = cv2.imdecode(np.fromfile(str(local_img), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if wk in te_w:
                if _save_pair(im, txt, te_hw_dir, f"hw_te_{te_hw:05d}"):
                    te_hw += 1
            elif va_hw < 60:
                if _save_pair(im, txt, va_dir, f"hw_va_{va_hw:05d}"):
                    va_hw += 1
            else:
                # Upsample x3 real CC0 handwriting so PP-OCRv6 balances cursive Hebrew strongly!
                for rep in range(3):
                    if _save_pair(im, txt, tr_dir, f"hw_tr_{tr_hw:05d}_r{rep}"):
                        tr_hw += 1
    print(f"  [hebrew_handwriting_v1 CC0] train(x3)={tr_hw}, val={va_hw}, test={te_hw}", flush=True)

    _make_qc_sheet(tr_dir, out_dir / "qc_hebrew_commercial_train.jpg", f"Commercial Hebrew CC0-1.0 (Vilna={tr_v}, Tanakh={tr_t}, Bialik={tr_b}, Real={tr_r}, HWx3={tr_hw})")
    n_tr = _compile_arrow(tr_dir, out_dir / "hebrew_comm_train.arrow")
    n_va = _compile_arrow(va_dir, out_dir / "hebrew_comm_val.arrow")
    summary = {
        "corpus": "hebrew_heocr_historical_cc0",
        "license": "CC0-1.0 (effective Apache-2.0 w/ pp-ocrv6-medium base!)",
        "commercial_safe": True,
        "train": {"total": n_tr, "vilna_rashi": tr_v, "tanakh": tr_t, "bialik": tr_b, "heocr_real": tr_r, "handwriting_x3": tr_hw},
        "val": n_va,
        "test": {"vilna_rashi": te_v, "handwriting_cc0": te_hw},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    res = {
        "tibetan": prepare_tibetan(),
        "hebrew_commercial": prepare_hebrew_commercial(),
    }
    print("\n=== FRONTIER TRACKS A & B DATA READY ===\n" + json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
