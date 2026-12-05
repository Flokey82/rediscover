"""Stage ALL 7 Bullinger val/*.zip archives into zero-leakage 16th-c. Humanist Latin train PAGE-XMLs
AND extract 200 clean official test lines from test/6001-8000-out.zip for exact line-CER evaluation.

Strictly enforces letter-disjoint exclusion against BOTH:
  - Frozen `data/eval/packs/s13_eval_bullinger_16c_latin/manifest.json`
  - Official `archives/test/6001-8000-out.zip`
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path.cwd()))
from rediscover.ocr.script_router import TextLanguageSorter, default_router_model_dir
from scripts.prepare_s13_western_em_v3 import (
    PAGE_NS,
    _GREEK_RE,
    _collect_eval_gt_lines,
    _is_german_line,
    _letter_id_from_stem,
    _norm_line_key,
    _xml_esc,
)
from scripts.section13_sort_and_quarantine import collect_global_eval_exclusions

ALL_7_VAL_ZIPS = [
    "0-2000-out.zip",
    "2001-4000-out.zip",
    "4001-6000-out.zip",
    "6001-8000-out.zip",
    "8001-10000-out.zip",
    "10001-12000-out.zip",
    "12001-14000-out.zip",
]


def _collect_frozen_bullinger_eval_lids(data_root: Path) -> set[str]:
    lids: set[str] = set()
    mf = data_root / "eval/packs/s13_eval_bullinger_16c_latin/manifest.json"
    if mf.exists():
        doc = json.loads(mf.read_text(encoding="utf-8"))
        for it in doc.get("items") or []:
            sm = str(it.get("shelfmark") or "")
            m = re.search(r"letter_(\d+)", sm)
            if m:
                lids.add(m.group(1))
    return lids


def _index_zip_la(zip_paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    by_letter: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for zp in zip_paths:
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            png_set = {n for n in names if "/la/" in n.replace("\\", "/") and n.lower().endswith(".png")}
            for tn in names:
                tn_norm = tn.replace("\\", "/")
                if "/la/" not in tn_norm or not tn_norm.lower().endswith(".txt"):
                    continue
                pn = tn[:-4] + ".png"
                if pn not in png_set:
                    continue
                txt = zf.read(tn).decode("utf-8", errors="ignore").strip()
                stem = Path(tn).stem
                by_letter[_letter_id_from_stem(stem)].append(
                    {"stem": stem, "txt": txt, "zip_path": zp, "img_member": pn}
                )
    return by_letter


def _filter_latin_letters(
    by_letter: dict[str, list[dict[str, Any]]],
    ts: TextLanguageSorter,
    eval_gt_lines: set[str],
    exclude_lids: set[str],
    counts: Counter[str],
) -> dict[str, list[dict[str, Any]]]:
    accepted: dict[str, list[dict[str, Any]]] = {}
    for lid, items in sorted(by_letter.items()):
        if lid in exclude_lids:
            counts["EXCLUDED_HOLDOUT_LETTER"] += len(items)
            continue
        letter_text = "\n".join(it["txt"] for it in items)[:4000]
        dom = ts.classify_text(letter_text).get("dominant_language")
        if dom != "latin":
            counts[f"QUARANTINE_LETTER_LANG({dom})"] += len(items)
            continue
        clean_items: list[dict[str, Any]] = []
        for it in items:
            txt = it["txt"]
            if len(txt) < 6:
                counts["QUARANTINE_TOO_SHORT"] += 1
                continue
            if _is_german_line(txt):
                counts["QUARANTINE_LINE_GERMAN"] += 1
                continue
            if _GREEK_RE.search(txt):
                counts["QUARANTINE_LINE_GREEK"] += 1
                continue
            nk = _norm_line_key(txt)
            if eval_gt_lines and len(nk) >= 16 and nk in eval_gt_lines:
                counts["EXCLUDED_EVAL_GT_TEXT"] += 1
                continue
            clean_items.append(it)
        if clean_items:
            accepted[lid] = clean_items
    return accepted


def _validate_img(raw_bytes: bytes, txt: str, eval_md5s: set[str]) -> tuple[Image.Image | None, str | None]:
    if eval_md5s and hashlib.md5(raw_bytes).hexdigest() in eval_md5s:
        return None, "EXCLUDED_EVAL_MD5"
    try:
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        w, h = im.size
    except Exception:
        return None, "QUARANTINE_BAD_IMG"
    if w < 40 or h < 18:
        return None, "QUARANTINE_TINY_IMG"
    if float(np.asarray(im, dtype=np.uint8).std()) < 6.0:
        return None, "QUARANTINE_BLANK_IMG"
    ppc = w / max(1, len(txt))
    if ppc < 9.0 or ppc > 75.0:
        return None, "QUARANTINE_PX_CHAR_OUTLIER"
    return im, None


def main() -> None:
    t0 = time.perf_counter()
    data_root = Path("data")
    val_dir = data_root / "corpora_htr/em_bullinger_lat_deu_16c/archives/val"
    test_zip = data_root / "corpora_htr/em_bullinger_lat_deu_16c/archives/test/6001-8000-out.zip"
    test_out = data_root / "corpora_htr/em_bullinger_lat_deu_16c/test_lines_la"
    train_out = data_root / "ft_western_em_v3/train_bullinger_la_full"

    ts = TextLanguageSorter.load(default_router_model_dir() / "text_sorter_v1.json")
    exclusions = collect_global_eval_exclusions(data_root)
    eval_gt_lines = _collect_eval_gt_lines(data_root)
    frozen_lids = _collect_frozen_bullinger_eval_lids(data_root)

    # 1. Stage 200 clean official Bullinger Latin test lines from test/6001-8000-out.zip
    test_lids: set[str] = set()
    test_counts: Counter[str] = Counter()
    if test_zip.exists() and test_zip.stat().st_size > 10_000_000:
        test_by_letter = _index_zip_la([test_zip])
        test_lids = set(test_by_letter.keys())
        test_acc = _filter_latin_letters(test_by_letter, ts, set(), set(), test_counts)
        test_out.mkdir(parents=True, exist_ok=True)
        for old in test_out.glob("*"):
            old.unlink(missing_ok=True)
        rng_t = random.Random(101)
        t_lids = sorted(test_acc.keys())
        rng_t.shuffle(t_lids)
        staged_test = 0
        with zipfile.ZipFile(test_zip, "r") as zf:
            for lid in t_lids:
                if staged_test >= 200:
                    break
                items = list(test_acc[lid])
                rng_t.shuffle(items)
                used = 0
                for it in items:
                    if used >= 10 or staged_test >= 200:
                        break
                    im, err = _validate_img(zf.read(it["img_member"]), it["txt"], set())
                    if err or im is None:
                        test_counts[err or "SKIP"] += 1
                        continue
                    safe = f"bullinger_test_la_{staged_test:04d}_{it['stem']}"
                    im.save(test_out / f"{safe}.png", format="PNG")
                    (test_out / f"{safe}.gt.txt").write_text(it["txt"] + "\n", encoding="utf-8")
                    nk = _norm_line_key(it["txt"])
                    if len(nk) >= 16:
                        eval_gt_lines.add(nk)
                    staged_test += 1
                    used += 1
        print(
            f"[Bullinger Test] Staged {staged_test} official Latin test lines across {len(test_acc)} test letters -> {test_out}",
            flush=True,
        )
    else:
        print(f"[WARN] Official test zip not found at {test_zip}", flush=True)

    # 2. Stage ALL 7 val/*.zip archives into full zero-leakage train PAGE-XMLs
    val_zips = [val_dir / zn for zn in ALL_7_VAL_ZIPS if (val_dir / zn).exists() and (val_dir / zn).stat().st_size > 10_000_000]
    print(f"[Bullinger Full] Indexing {len(val_zips)} val zips: {[z.name for z in val_zips]}", flush=True)
    val_by_letter = _index_zip_la(val_zips)
    train_counts: Counter[str] = Counter()
    exclude_lids = frozen_lids | test_lids
    val_acc = _filter_latin_letters(val_by_letter, ts, eval_gt_lines, exclude_lids, train_counts)
    print(
        f"[Bullinger Full] Raw letters={len(val_by_letter)} -> accepted train letters={len(val_acc)} "
        f"(excluded {len(frozen_lids)} frozen eval + {len(test_lids)} test letters)",
        flush=True,
    )

    train_out.mkdir(parents=True, exist_ok=True)
    for old in train_out.glob("*"):
        old.unlink(missing_ok=True)

    rng = random.Random(42)
    train_lids = sorted(val_acc.keys())
    rng.shuffle(train_lids)
    open_zips: dict[Path, zipfile.ZipFile] = {}
    staged_lines = 0
    staged_letters = 0
    target_lines = 12000
    max_per_letter = 25

    try:
        for lid in train_lids:
            if staged_lines >= target_lines:
                break
            items = list(val_acc[lid])
            rng.shuffle(items)
            used = 0
            for it in items:
                if used >= max_per_letter or staged_lines >= target_lines:
                    break
                zp = it["zip_path"]
                if zp not in open_zips:
                    open_zips[zp] = zipfile.ZipFile(zp, "r")
                raw_b = open_zips[zp].read(it["img_member"])
                im, err = _validate_img(raw_b, it["txt"], exclusions["md5s"])
                if err or im is None:
                    train_counts[err or "SKIP"] += 1
                    continue
                w, h = im.size
                safe = f"bullinger_la_{staged_lines:05d}"
                img_name = f"{safe}.jpg"
                im.save(train_out / img_name, format="JPEG", quality=92)
                yb = int(round(0.78 * h))
                xml_s = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    f'<PcGts xmlns="{PAGE_NS}">\n'
                    f'  <Page imageFilename="{img_name}" imageWidth="{w}" imageHeight="{h}">\n'
                    f'    <TextRegion id="r0"><Coords points="0,0 {w},0 {w},{h} 0,{h}"/>\n'
                    '      <TextLine id="l0000">\n'
                    f'        <Coords points="2,2 {w-2},2 {w-2},{h-2} 2,{h-2}"/>\n'
                    f'        <Baseline points="4,{yb} {w-4},{yb}"/>\n'
                    f'        <TextEquiv><Unicode>{_xml_esc(it["txt"])}</Unicode></TextEquiv>\n'
                    '      </TextLine>\n'
                    '    </TextRegion>\n'
                    '  </Page>\n'
                    '</PcGts>\n'
                )
                (train_out / f"{safe}.xml").write_text(xml_s, encoding="utf-8")
                train_counts["ACCEPT"] += 1
                staged_lines += 1
                used += 1
            if used > 0:
                staged_letters += 1
    finally:
        for zf in open_zips.values():
            zf.close()

    rep = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "val_zips": [z.name for z in val_zips],
        "excluded_frozen_eval_letters": len(frozen_lids),
        "excluded_official_test_letters": len(test_lids),
        "staged_train_lines": staged_lines,
        "staged_train_letters": staged_letters,
        "train_counts": dict(train_counts),
        "test_counts": dict(test_counts),
    }
    Path("data/eval/sorted_s13_bullinger_full_7zips.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Bullinger Full DONE] {staged_lines} lines across {staged_letters} letters in {rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
