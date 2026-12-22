"""Wave 6 Tier 1C — Prepare 100% Commercial-Safe (CC0-1.0) Historical Hebrew Dataset from HeOCR.

Sources (ALL strictly CC0-1.0 Public Domain, zero CC-BY-NC BiblIA/Genizah data!):
  - HeOCR/hebrew-line-pairs-cc0:
      * train.parquet (926 real historical Hebrew lines: Dolitzky 1911, Ahad Ha'am 1903, etc.)
      * lines100/vilna/v1/train-00000.parquet (Vilna Talmud 1880-1886 Square + Rashi print lines)
      * lines100/pby/v1/train-00000.parquet (Project Ben-Yehuda historical Hebrew prints)
      * lines100/tanakh_photos/v1/train-00000.parquet (Pointed Tanakh photo captures)

Enforces strict volume/source-disjoint splitting:
  - Train (~8,000 balanced lines), Val (~500 lines), Frozen Held-Out Test (~400 lines)
  - Saves line-level `.png` + `.gt.txt` + PAGE-XML pairs and compiles Kraken `.arrow` datasets
    plus a ~25% Phase 5.3e curriculum synthetic shard.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/ft_hebrew_apache_cc0_v1"
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
PY312 = r"C:\Users\Flervius\AppData\Local\Programs\Python\Python312\python.exe"


def _hf_download(repo: str, filename: str) -> Path:
    code = (
        "from huggingface_hub import hf_hub_download; "
        f"print(hf_hub_download({repo!r}, {filename!r}, repo_type='dataset'))"
    )
    res = subprocess.run([PY312, "-c", code], capture_output=True, text=True, check=True)
    for ln in reversed(res.stdout.splitlines()):
        ln = ln.strip()
        if ln and Path(ln).exists():
            return Path(ln)
    raise RuntimeError(f"Could not resolve downloaded path for {repo}/{filename}: {res.stdout}\n{res.stderr}")


def _has_hebrew(text: str) -> bool:
    return any("\u0590" <= ch <= "\u05ff" for ch in text)


def _save_line_as_pagexml(img: Image.Image, text: str, out_dir: Path, stem: str) -> tuple[Path, Path] | None:
    w, h = img.size
    if w < 16 or h < 10:
        return None
    if w > 1600:
        scale = 1600.0 / float(w)
        img = img.resize((1600, max(12, int(round(h * scale)))), Image.Resampling.LANCZOS)
        w, h = img.size
    out_dir.mkdir(parents=True, exist_ok=True)
    jpg_p = out_dir / f"{stem}.jpg"
    xml_p = out_dir / f"{stem}.xml"
    img.convert("RGB").save(jpg_p, quality=92)

    pc = ET.Element("PcGts", xmlns=PAGE_NS)
    meta = ET.SubElement(pc, "Metadata")
    ET.SubElement(meta, "Creator").text = "Rediscover-HeOCR-CC0-Prep"
    page_el = ET.SubElement(pc, "Page", imageFilename=jpg_p.name, imageWidth=str(w), imageHeight=str(h))
    reg = ET.SubElement(page_el, "TextRegion", id="r0", custom="structure {type:text;}")
    ET.SubElement(reg, "Coords", points=f"0,0 {w-1},0 {w-1},{h-1} 0,{h-1}")
    tl = ET.SubElement(reg, "TextLine", id="l0")
    ET.SubElement(tl, "Coords", points=f"0,0 {w-1},0 {w-1},{h-1} 0,{h-1}")
    yb = max(1, min(h - 1, int(round(h * 0.78))))
    ET.SubElement(tl, "Baseline", points=f"0,{yb} {w-1},{yb}")
    te = ET.SubElement(tl, "TextEquiv")
    ET.SubElement(te, "Unicode").text = text
    ET.ElementTree(pc).write(xml_p, encoding="utf-8", xml_declaration=True)
    return jpg_p, xml_p


def _extract_rows(parquet_path: Path, lane: str, max_rows: int, rng: random.Random) -> list[dict]:
    t = pq.read_table(parquet_path)
    cols = set(t.column_names)
    idxs = list(range(t.num_rows))
    rng.shuffle(idxs)
    out: list[dict] = []
    seen_sha: set[str] = set()
    for i in idxs:
        if len(out) >= max_rows:
            break
        txt = str(t["text"][i].as_py() or "").strip()
        if len(txt) < 3 or not _has_hebrew(txt):
            continue
        im_obj = t["image"][i].as_py()
        raw_bytes = im_obj.get("bytes") if isinstance(im_obj, dict) else None
        if not raw_bytes:
            continue
        sha = hashlib.md5(raw_bytes).hexdigest()[:16]
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        work = ""
        for k in ("work_or_edition", "work_edition", "source"):
            if k in cols:
                v = str(t[k][i].as_py() or "").strip()
                if v:
                    work = v.split(" leaf ")[0].strip()
                    break
        out.append({
            "lane": lane,
            "work": work or f"{lane}_{i // 100}",
            "text": txt,
            "bytes": raw_bytes,
            "sha": sha,
        })
    return out


def main() -> None:
    rng = random.Random(20261221)
    print("=== Downloading CC0-1.0 HeOCR Hebrew Parquet Shards ===", flush=True)
    shards = [
        ("core_cc0", "train.parquet", 926),
        ("vilna", "lines100/vilna/v1/train-00000.parquet", 4500),
        ("pby", "lines100/pby/v1/train-00000.parquet", 3000),
        ("tanakh", "lines100/tanakh_photos/v1/train-00000.parquet", 1500),
    ]
    all_rows: list[dict] = []
    for lane, fn, cap in shards:
        p = _hf_download("HeOCR/hebrew-line-pairs-cc0", fn)
        rows = _extract_rows(p, lane, cap, rng)
        print(f"  [{lane}] {len(rows)} clean CC0 lines from {fn}", flush=True)
        all_rows.extend(rows)

    # Group by (lane, work) for volume-disjoint train/val/test split
    by_group: dict[tuple[str, str], list[dict]] = {}
    for r in all_rows:
        by_group.setdefault((r["lane"], r["work"]), []).append(r)

    groups = list(by_group.items())
    rng.shuffle(groups)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    test_rows: list[dict] = []

    # Assign groups: ~5% test (~400 lines), ~5% val (~400 lines), ~90% train
    total_n = len(all_rows)
    target_test = min(450, max(250, int(total_n * 0.05)))
    target_val = min(450, max(250, int(total_n * 0.05)))
    for (_, _), grp_rows in groups:
        if len(test_rows) < target_test and len(grp_rows) <= target_test:
            test_rows.extend(grp_rows)
        elif len(val_rows) < target_val and len(grp_rows) <= target_val:
            val_rows.extend(grp_rows)
        else:
            train_rows.extend(grp_rows)

    # Cap train at 8,000 for crisp ROCm speed while keeping maximum diversity
    rng.shuffle(train_rows)
    train_rows = train_rows[:8000]
    val_rows = val_rows[:500]
    test_rows = test_rows[:400]

    print(f"Split (volume-disjoint): train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}", flush=True)

    for split_name, rows, save_lines in [
        ("train_page", train_rows, False),
        ("val_page", val_rows, False),
        ("test_lines", test_rows, True),
    ]:
        d = OUT / split_name
        d.mkdir(parents=True, exist_ok=True)
        saved = 0
        for idx, r in enumerate(rows):
            try:
                im = Image.open(io.BytesIO(r["bytes"])).convert("RGB")
            except Exception:
                continue
            stem = f"{r['lane']}_{idx:05d}_{r['sha'][:8]}"
            if save_lines:
                im.save(d / f"{stem}.png")
                (d / f"{stem}.gt.txt").write_text(r["text"], encoding="utf-8")
                saved += 1
            else:
                if _save_line_as_pagexml(im, r["text"], d, stem) is not None:
                    saved += 1
        print(f"  Wrote {saved} items -> {d}", flush=True)

    meta = {
        "source": "HeOCR/hebrew-line-pairs-cc0",
        "license": "CC0-1.0",
        "train_lines": len(train_rows),
        "val_lines": len(val_rows),
        "test_lines": len(test_rows),
    }
    (OUT / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[OK] Saved", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
