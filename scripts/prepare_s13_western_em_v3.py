"""Prepare clean, zero-leakage training shards for Western Early Modern v3 (and optional 2-expert split).

Supports both:
  - Option A (Unified `western_early_modern_ft v3`): Gwalther (x2) + clean Bullinger 16c Latin + cleaned CREMMA-17/18 + EpiSearch
  - Option B (2-Expert Split matching `ROUTER_ROUTES`):
      1. `western_humanist_16c` (`western_early_modern_ft`): Pure 16th-c. Humanist Latin (Gwalther + Bullinger `la/`)
      2. `european_early_modern` (`european_vernacular_em_ft`): Pure 17th-18th c. Vernacular (CREMMA-17 + full CREMMA-18 + EpiSearch)

Strictly follows OCR_ROADMAP.md Sections 8 & 13:
  - Hand-agnostic Bullinger filtering (letter-level TextLanguageSorter + German guard + structural px/char ratio)
    so we NEVER introduce confirmation bias against difficult/spiky 16th-c. cursive hands!
  - Preserves diplomatic combining tildes (`U+0303`) in CREMMA-17/18 while quarantining `>del<` strikethrough
    lines & stray Greek lines and stripping only non-glyph editorial markup (`^`, `><`, `<>`, `[?]`, `¬`, `‸`).
  - Global zero-leakage exclusion against ALL `data/eval/packs/*` (stems, MD5s, and normalized GT lines).
  - Persistent audit JSON reports saved under `data/eval/`.

Usage:
  # 1. Clean existing v2 French/Italian staged pages (offline, ~3s)
  .venv\\Scripts\\python.exe scripts/prepare_s13_western_em_v3.py --clean-v2

  # 2. Dry-run Bullinger hand-agnostic filter on local sample-train (offline)
  .venv\\Scripts\\python.exe scripts/prepare_s13_western_em_v3.py --dry-run-sample

  # 3. Fetch Bullinger val/*.zip via GitHub LFS & stage 5,000 clean multi-hand 16c Latin lines
  .venv\\Scripts\\python.exe scripts/prepare_s13_western_em_v3.py --fetch-bullinger --stage-bullinger --bullinger-target-lines 5000
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import shutil
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path.cwd()))
from rediscover.ocr.script_router import TextLanguageSorter, default_router_model_dir
from scripts.section13_sort_and_quarantine import (
    collect_global_eval_exclusions,
    extract_lines_and_convert_to_pagexml,
    is_eval_leakage,
)

BULLINGER_LFS_BASE = "https://media.githubusercontent.com/media/pstroe/bullinger-htr/main/val"
DEFAULT_BULLINGER_VAL_ZIPS = [
    "6001-8000-out.zip",   # 421 MB
    "4001-6000-out.zip",   # 523 MB
    "8001-10000-out.zip",  # 663 MB
]

_GREEK_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_DEL_MARKUP_RE = re.compile(r">[^<]{1,40}<|<[^>]{0,40}>|XXXX")
_EDITORIAL_STRIP_RE = re.compile(r"\[\?\]|><|[‸¬^]")
_GERMAN_CHARS_RE = re.compile(r"[ßäöüÄÖÜ]")
_ENHG_STRONG_TOKENS = {
    "vnd", "und", "dz", "nit", "uff", "ich", "mich", "dich", "euch", "eüch",
    "wir", "wyr", "habend", "wöllend", "sollend", "söllend", "ouch", "auch",
    "darumb", "darum", "hie", "iezt", "ietz", "jetz", "geschriben", "brieff",
    "bruder", "herrn", "minem", "min", "din", "sin", "sy", "sye", "wirt",
}
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"


def _xml_esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _norm_line_key(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s or "")
    stripped = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "", stripped.lower())


def _collect_eval_gt_lines(data_root: Path = Path("data")) -> set[str]:
    """Collect normalized GT lines across all frozen eval packs to prevent any text-level leakage."""
    gt_lines: set[str] = set()
    pdir = data_root / "eval" / "packs"
    if not pdir.exists():
        return gt_lines
    for mf in sorted(pdir.glob("*/manifest.json")):
        try:
            doc = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        for it in doc.get("items") or []:
            for ln in str(it.get("gt_text") or "").splitlines():
                nk = _norm_line_key(ln)
                if len(nk) >= 16:
                    gt_lines.add(nk)
    return gt_lines


def clean_cremma_episearch_v2(
    *,
    src_dir: Path = Path("data/ft_western_em_v2/train_page"),
    out_dir: Path = Path("data/ft_western_em_v3/train_french_italian_clean"),
    out_report: Path = Path("data/eval/sorted_s13_western_em_v3_french_italian.json"),
    include_full_cremma18: bool = False,
    strip_tildes: bool = False,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Clean CREMMA-17/18 + EpiSearch staged PAGE-XMLs: drop >del< & stray Greek, strip non-glyph editorial markers."""
    t0 = time.perf_counter()
    exclusions = collect_global_eval_exclusions(data_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*"):
        old.unlink(missing_ok=True)

    counts: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    quarantined_examples: list[dict[str, Any]] = []
    edited_examples: list[dict[str, Any]] = []
    staged_pages = 0
    staged_lines = 0

    def _clean_pagexml_lines(xml_str: str, src_tag: str) -> tuple[str, int]:
        root = ET.fromstring(xml_str)
        kept_lines = 0
        for parent in root.iter():
            for tl in list(parent):
                if not tl.tag.endswith("TextLine"):
                    continue
                te = tl.find("{*}TextEquiv/{*}Unicode")
                if te is None:
                    te = tl.find(".//{*}Unicode")
                raw_txt = (te.text or "").strip() if te is not None else ""
                if not raw_txt:
                    parent.remove(tl)
                    counts["DROP_EMPTY_LINE"] += 1
                    continue
                if _DEL_MARKUP_RE.search(raw_txt):
                    parent.remove(tl)
                    counts["QUARANTINE_DEL_MARKUP"] += 1
                    if len(quarantined_examples) < 30:
                        quarantined_examples.append({"source": src_tag, "reason": "DEL_MARKUP", "text": raw_txt})
                    continue
                if _GREEK_RE.search(raw_txt):
                    parent.remove(tl)
                    counts["QUARANTINE_NON_LATIN_GREEK"] += 1
                    if len(quarantined_examples) < 30:
                        quarantined_examples.append({"source": src_tag, "reason": "NON_LATIN_GREEK", "text": raw_txt})
                    continue

                cleaned = _EDITORIAL_STRIP_RE.sub("", raw_txt)
                if strip_tildes:
                    cleaned = cleaned.replace("\u0303", "")
                cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
                if not cleaned:
                    parent.remove(tl)
                    counts["DROP_EMPTY_AFTER_CLEAN"] += 1
                    continue
                if cleaned != raw_txt:
                    counts["STRIPPED_EDITORIAL_MARKUP"] += 1
                    if len(edited_examples) < 25:
                        edited_examples.append({"source": src_tag, "before": raw_txt, "after": cleaned})
                    te.text = cleaned
                counts["KEPT_LINES"] += 1
                by_source[src_tag] += 1
                kept_lines += 1
        return ET.tostring(root, encoding="unicode"), kept_lines

    # 1. Process all existing staged v2 pages (CREMMA-17 + EpiSearch + optionally CREMMA-18)
    for xp in sorted(src_dir.glob("*.xml")):
        stem = xp.stem
        src_tag = "_".join(stem.split("_")[:-1])
        if include_full_cremma18 and src_tag == "s13_french_cremma18":
            continue  # will re-stage full non-eval CREMMA-18 below
        ip = xp.with_suffix(".jpg")
        if not ip.exists():
            counts["SKIP_MISSING_IMG"] += 1
            continue
        leak = is_eval_leakage(ip, xp, exclusions)
        if leak:
            counts["EXCLUDED_EVAL_LEAKAGE"] += 1
            continue
        cleaned_xml, n_kept = _clean_pagexml_lines(xp.read_text(encoding="utf-8"), src_tag)
        if n_kept < 1:
            counts["DROP_EMPTY_PAGE"] += 1
            continue
        shutil.copy2(ip, out_dir / ip.name)
        (out_dir / xp.name).write_text(cleaned_xml, encoding="utf-8")
        staged_pages += 1
        staged_lines += n_kept

    # 2. Optional: include ALL accepted non-eval CREMMA-18 pages from sorted_s13_french_cremma18.json
    if include_full_cremma18:
        rep_fp = data_root / "eval" / "sorted_s13_french_cremma18.json"
        rep = json.loads(rep_fp.read_text(encoding="utf-8"))
        c18_idx = 0
        for item in rep.get("items") or []:
            if item.get("decision") != "ACCEPT":
                continue
            ip = Path(item["image_path"])
            xp = Path(item["xml_path"])
            if not ip.exists() or not xp.exists():
                continue
            if is_eval_leakage(ip, xp, exclusions):
                counts["EXCLUDED_EVAL_LEAKAGE"] += 1
                continue
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                safe = f"s13_french_cremma18_{c18_idx:04d}"
                img_name = f"{safe}.jpg"
                raw_xml, _nl, _gt = extract_lines_and_convert_to_pagexml(xp, item["format"], img_name, w, h)
                cleaned_xml, n_kept = _clean_pagexml_lines(raw_xml, "s13_french_cremma18")
                if n_kept < 1:
                    counts["DROP_EMPTY_PAGE"] += 1
                    continue
                rgb.save(out_dir / img_name, format="JPEG", quality=92)
                (out_dir / f"{safe}.xml").write_text(cleaned_xml, encoding="utf-8")
                c18_idx += 1
                staged_pages += 1
                staged_lines += n_kept

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "include_full_cremma18": include_full_cremma18,
        "strip_tildes": strip_tildes,
        "staged_pages": staged_pages,
        "staged_lines": staged_lines,
        "lines_by_source": dict(by_source),
        "counts": dict(counts),
        "quarantined_examples": quarantined_examples,
        "edited_examples": edited_examples,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CleanV2] Staged {staged_pages} pages / {staged_lines} clean lines -> {out_dir} | "
        f"by_source={dict(by_source)} | counts={dict(counts)}",
        flush=True,
    )
    return report


def fetch_bullinger_val_zips(
    zip_names: list[str],
    dest_dir: Path = Path("data/corpora_htr/em_bullinger_lat_deu_16c/archives/val"),
) -> list[Path]:
    """Download non-split Bullinger val/*.zip archives via GitHub LFS media URL (resumable)."""
    import httpx

    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    with httpx.Client(timeout=600, follow_redirects=True, headers={"User-Agent": "Rediscover-Section13/1.0"}) as client:
        for zn in zip_names:
            dest = dest_dir / zn
            if dest.exists() and dest.stat().st_size > 10_000_000:
                print(f"[Bullinger LFS] Reusing {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
                downloaded.append(dest)
                continue
            url = f"{BULLINGER_LFS_BASE}/{zn}"
            tmp = dest.with_suffix(".zip.part")
            print(f"[Bullinger LFS] Downloading {url} ...", flush=True)
            t0 = time.perf_counter()
            nbytes = 0
            with client.stream("GET", url) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes(chunk_size=1 << 20):
                        f.write(chunk)
                        nbytes += len(chunk)
            if nbytes < 1_000_000:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded file too small ({nbytes} bytes) — LFS pointer returned instead of archive?")
            tmp.replace(dest)
            print(f"  [OK] {zn}: {nbytes / 1e6:.1f} MB in {time.perf_counter() - t0:.1f}s", flush=True)
            downloaded.append(dest)
    return downloaded


def _is_german_line(txt: str) -> bool:
    if _GERMAN_CHARS_RE.search(txt):
        return True
    toks = re.findall(r"[a-zA-ZäöüÄÖÜß]+", txt.lower())
    de_hits = sum(1 for t in toks if t in _ENHG_STRONG_TOKENS)
    return de_hits >= 2 or (len(toks) <= 4 and de_hits >= 1)


def _letter_id_from_stem(stem: str) -> str:
    return stem.split("_", 1)[0]


def stage_bullinger_latin(
    *,
    zip_paths: list[Path] | None = None,
    sample_dir: Path | None = None,
    out_dir: Path = Path("data/ft_western_em_v3/train_bullinger_la"),
    out_report: Path = Path("data/eval/sorted_s13_bullinger_16c_la.json"),
    target_lines: int = 5000,
    max_per_letter: int = 18,
    holdout_letters: int = 12,
    holdout_pack_id: str | None = "s13_eval_bullinger_16c_latin",
    dry_run: bool = False,
    seed: int = 42,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Hand-agnostic, zero-leakage Bullinger 16th-c. Latin line stager (letter-level language + structural ratio gate)."""
    t0 = time.perf_counter()
    exclusions = collect_global_eval_exclusions(data_root)
    eval_gt_lines = _collect_eval_gt_lines(data_root)
    ts = TextLanguageSorter.load(default_router_model_dir() / "text_sorter_v1.json")

    counts: Counter[str] = Counter()
    # Collect `(letter_id, stem, txt, img_loader)` grouped by letter_id for letter-level language verification!
    by_letter: dict[str, list[dict[str, Any]]] = defaultdict(list)

    if sample_dir is not None:
        la_dir = sample_dir / "la"
        for tp in sorted(la_dir.glob("*.txt")):
            ip = tp.with_suffix(".png")
            if not ip.exists():
                counts["QUARANTINE_NO_IMG"] += 1
                continue
            txt = tp.read_text(encoding="utf-8", errors="ignore").strip()
            by_letter[_letter_id_from_stem(tp.stem)].append(
                {"stem": tp.stem, "txt": txt, "img_path": ip, "zip_path": None, "img_member": None}
            )
    else:
        for zp in zip_paths or []:
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                png_set = {n for n in names if "/la/" in n.replace("\\", "/") and n.lower().endswith(".png")}
                for tn in names:
                    tn_norm = tn.replace("\\", "/")
                    if "/la/" not in tn_norm or not tn_norm.lower().endswith(".txt"):
                        continue
                    pn = tn[:-4] + ".png"
                    if pn not in png_set:
                        counts["QUARANTINE_NO_IMG"] += 1
                        continue
                    txt = zf.read(tn).decode("utf-8", errors="ignore").strip()
                    stem = Path(tn).stem
                    by_letter[_letter_id_from_stem(stem)].append(
                        {"stem": stem, "txt": txt, "img_path": None, "zip_path": zp, "img_member": pn}
                    )

    print(
        f"[Bullinger] Indexed {sum(len(v) for v in by_letter.values())} raw `la/` lines across {len(by_letter)} letters",
        flush=True,
    )

    # Step 1: Letter-level Latin verification (keeps valid Latin salutations/names inside Latin letters, drops German letters!)
    accepted_letters: dict[str, list[dict[str, Any]]] = {}
    for lid, items in sorted(by_letter.items()):
        letter_text = "\n".join(it["txt"] for it in items)[:4000]
        res = ts.classify_text(letter_text)
        dom = res.get("dominant_language")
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
            if len(nk) >= 16 and nk in eval_gt_lines:
                counts["EXCLUDED_EVAL_GT_TEXT"] += 1
                continue
            clean_items.append(it)
        if clean_items:
            accepted_letters[lid] = clean_items

    # Step 2: Letter-disjoint holdout partition (never mixes train & eval letters!)
    rng = random.Random(seed)
    letter_ids = sorted(accepted_letters.keys())
    rng.shuffle(letter_ids)
    eval_lids: set[str] = set()
    if holdout_pack_id and not dry_run and holdout_letters > 0 and len(letter_ids) > holdout_letters + 20:
        eval_lids = set(letter_ids[:holdout_letters])
        train_lids = letter_ids[holdout_letters:]
    else:
        train_lids = letter_ids

    # Helper to open image bytes cleanly from either disk or zip cache
    open_zips: dict[Path, zipfile.ZipFile] = {}

    def _read_img_bytes(it: dict[str, Any]) -> bytes:
        if it["img_path"] is not None:
            return Path(it["img_path"]).read_bytes()
        zp = it["zip_path"]
        if zp not in open_zips:
            open_zips[zp] = zipfile.ZipFile(zp, "r")
        return open_zips[zp].read(it["img_member"])

    def _validate_image_and_ratio(raw_bytes: bytes, txt: str) -> tuple[Image.Image | None, str | None]:
        md5 = hashlib.md5(raw_bytes).hexdigest()
        if md5 in exclusions["md5s"]:
            return None, "EXCLUDED_EVAL_MD5"
        try:
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            w, h = im.size
        except Exception:
            return None, "QUARANTINE_BAD_IMG"
        if w < 40 or h < 18:
            return None, "QUARANTINE_TINY_IMG"
        arr = np.asarray(im, dtype=np.uint8)
        if float(arr.std()) < 6.0:
            return None, "QUARANTINE_BLANK_IMG"
        # Hand-agnostic alignment ratio check (Bullinger empirical range: 21-48 px/char; allow generous 9-75 px/char!)
        px_per_char = w / max(1, len(txt))
        if px_per_char < 9.0 or px_per_char > 75.0:
            return None, "QUARANTINE_PX_CHAR_OUTLIER"
        return im, None

    staged_lines = 0
    staged_letters = 0
    eval_staged_lines = 0

    try:
        # Optional: write frozen letter-disjoint Bullinger held-out eval pack (1 stitched multi-line page per letter!)
        if eval_lids and holdout_pack_id and not dry_run:
            eval_dir = data_root / "eval" / "packs" / holdout_pack_id
            eval_mf = eval_dir / "manifest.json"
            if not eval_mf.exists():
                eval_imgs = eval_dir / "imgs"
                eval_imgs.mkdir(parents=True, exist_ok=True)
                eval_items = []
                # Prefer held-out letters that have >= 6 valid lines so each stitched page is rich for blla + eval_matrix
                eval_candidates = sorted(eval_lids, key=lambda lid: -len(accepted_letters[lid]))
                for lid in eval_candidates:
                    # Sort lines in reading order by (page, region, line)
                    def _line_sort_key(item: dict[str, Any]) -> tuple[int, int, int, str]:
                        m = re.match(r"^\d+_(\d+)_r(\d+)l(\d+)$", item["stem"])
                        if m:
                            return (int(m.group(1)), int(m.group(2)), int(m.group(3)), item["stem"])
                        return (0, 0, 0, item["stem"])

                    valid_lines: list[tuple[Image.Image, str]] = []
                    for it in sorted(accepted_letters[lid], key=_line_sort_key)[:20]:
                        raw_b = _read_img_bytes(it)
                        im, err = _validate_image_and_ratio(raw_b, it["txt"])
                        if err or im is None:
                            counts[err or "QUARANTINE_EVAL_SKIP"] += 1
                            continue
                        valid_lines.append((im, it["txt"]))
                    if len(valid_lines) < 4:
                        continue
                    # Stitch into a clean parchment page so blla.mlmodel + ocr_eval_matrix.py score all lines cleanly
                    pad_x, pad_y, gap = 90, 90, 26
                    max_w = max(im.width for im, _ in valid_lines)
                    tot_h = pad_y * 2 + sum(im.height for im, _ in valid_lines) + gap * (len(valid_lines) - 1)
                    # Estimate parchment background color from border pixels of first line
                    border_px = np.asarray(valid_lines[0][0], dtype=np.uint8)[:4, :, :].reshape(-1, 3)
                    bg_rgb = tuple(int(v) for v in np.median(border_px, axis=0))
                    canvas = Image.new("RGB", (max_w + pad_x * 2, tot_h), bg_rgb)
                    y_cur = pad_y
                    for im, _ in valid_lines:
                        canvas.paste(im, (pad_x, y_cur))
                        y_cur += im.height + gap
                    iid = f"{holdout_pack_id}_{len(eval_items):02d}_letter_{lid}"
                    out_ip = eval_imgs / f"{iid}.jpg"
                    canvas.save(out_ip, format="JPEG", quality=93)
                    gt_page = "\n".join(txt for _, txt in valid_lines)
                    eval_items.append(
                        {
                            "item_id": iid,
                            "source_corpus": "em_bullinger_lat_deu_16c",
                            "shelfmark": f"bullinger_la / letter_{lid}",
                            "image_path": str(out_ip).replace("\\", "/"),
                            "gt_text": gt_page,
                            "line_count": len(valid_lines),
                            "language": "16th-c. Humanist Latin (Bullinger)",
                            "script": "european",
                            "region": "Zurich / Western Europe (16th c.)",
                            "century": "16th c.",
                            "genre": "16th-c. Latin Correspondence",
                            "condition": "standard",
                        }
                    )
                    eval_staged_lines += len(valid_lines)
                eval_mf.write_text(
                    json.dumps(
                        {
                            "pack_id": holdout_pack_id,
                            "description": "Letter-disjoint held-out 16th-c. Bullinger Latin pack (multi-scribe, stitched pages)",
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "script": "european",
                            "item_count": len(eval_items),
                            "items": eval_items,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(
                    f"[Bullinger EvalPack] Created {holdout_pack_id} ({len(eval_items)} letter pages / {eval_staged_lines} lines)",
                    flush=True,
                )

        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            for old in out_dir.glob("*"):
                old.unlink(missing_ok=True)

        for lid in train_lids:
            if target_lines > 0 and staged_lines >= target_lines:
                break
            items = list(accepted_letters[lid])
            rng.shuffle(items)
            used_from_letter = 0
            for it in items:
                if used_from_letter >= max_per_letter:
                    break
                if target_lines > 0 and staged_lines >= target_lines:
                    break
                raw_b = _read_img_bytes(it)
                im, err = _validate_image_and_ratio(raw_b, it["txt"])
                if err or im is None:
                    counts[err or "QUARANTINE_OTHER"] += 1
                    continue
                if not dry_run:
                    w, h = im.size
                    safe = f"bullinger_la_{staged_lines:05d}"
                    img_name = f"{safe}.jpg"
                    im.save(out_dir / img_name, format="JPEG", quality=92)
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
                    (out_dir / f"{safe}.xml").write_text(xml_s, encoding="utf-8")
                counts["ACCEPT"] += 1
                staged_lines += 1
                used_from_letter += 1
            if used_from_letter > 0:
                staged_letters += 1
    finally:
        for zf in open_zips.values():
            zf.close()

    report = {
        "corpus_id": "s13_bullinger_16c_la",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "dry_run": dry_run,
        "target_lines": target_lines,
        "max_per_letter": max_per_letter,
        "staged_lines": staged_lines,
        "staged_letters": staged_letters,
        "holdout_letters": len(eval_lids),
        "holdout_lines": eval_staged_lines,
        "counts": dict(counts),
    }
    if not dry_run:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Bullinger {'DRY-RUN' if dry_run else 'STAGED'}] lines={staged_lines} across {staged_letters} letters | "
        f"counts={dict(counts)}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare clean Western Early Modern v3 shards (zero-leakage, hand-agnostic)")
    ap.add_argument("--clean-v2", action="store_true", help="Clean CREMMA-17/18 + EpiSearch staged v2 pages")
    ap.add_argument("--full-cremma18", action="store_true", help="Include all accepted non-eval CREMMA-18 pages (4k lines)")
    ap.add_argument("--strip-tildes", action="store_true", help="Also strip combining tilde U+0303 (default: keep!)")
    ap.add_argument("--dry-run-sample", action="store_true", help="Test Bullinger hand-agnostic filter on local sample-train")
    ap.add_argument("--fetch-bullinger", action="store_true", help="Download Bullinger val/*.zip archives via GitHub LFS")
    ap.add_argument("--stage-bullinger", action="store_true", help="Stage clean Bullinger 16c Latin lines into PAGE-XML")
    ap.add_argument("--bullinger-zips", nargs="+", default=DEFAULT_BULLINGER_VAL_ZIPS)
    ap.add_argument("--bullinger-target-lines", type=int, default=5000)
    ap.add_argument("--max-per-letter", type=int, default=18)
    ap.add_argument("--holdout-letters", type=int, default=12)
    args = ap.parse_args()

    if args.clean_v2:
        clean_cremma_episearch_v2(
            include_full_cremma18=args.full_cremma18,
            strip_tildes=args.strip_tildes,
        )

    if args.dry_run_sample:
        stage_bullinger_latin(
            sample_dir=Path("data/corpora_htr/em_bullinger_lat_deu_16c/extracted/bullinger-htr-main/sample-train"),
            target_lines=500,
            max_per_letter=100,
            holdout_letters=0,
            dry_run=True,
        )

    zip_paths: list[Path] = []
    val_dir = Path("data/corpora_htr/em_bullinger_lat_deu_16c/archives/val")
    if args.fetch_bullinger:
        zip_paths = fetch_bullinger_val_zips(args.bullinger_zips, dest_dir=val_dir)
    elif args.stage_bullinger:
        zip_paths = [val_dir / zn for zn in args.bullinger_zips if (val_dir / zn).exists()]
        if not zip_paths:
            raise FileNotFoundError(f"No downloaded Bullinger val zips found in {val_dir}; run with --fetch-bullinger first.")

    if args.stage_bullinger:
        stage_bullinger_latin(
            zip_paths=zip_paths,
            target_lines=args.bullinger_target_lines,
            max_per_letter=args.max_per_letter,
            holdout_letters=args.holdout_letters,
            dry_run=False,
        )


if __name__ == "__main__":
    main()
