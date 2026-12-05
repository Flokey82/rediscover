"""Pre-Flight HTR Training Data Sanity, Zero-Leakage & Epoch-Time Audit.

Catches expensive training pitfalls BEFORE burning hours in WSL2 Kraken/ketos:
  1. Oversized line/image widths (e.g. >1600px lines that cause 30+ min/epoch slowdowns)
  2. Corrupt/unreadable images, unpaired XMLs, empty transcriptions, missing baselines
  3. Zero-leakage eval quarantine violations against `data/eval/packs/*/manifest.json`
  4. Duplicate image MD5 hashes
  5. Script-purity / foreign-script leakage (e.g. Georgian chars inside Armenian GT)
     and mixed NFC/NFD Unicode normalization
  6. Rough CPU/WSL2 `ketos` epoch runtime estimate
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}

# Expected primary Unicode script block ranges per target script
_SCRIPT_CHAR_PREDICATES: dict[str, tuple[tuple[int, int], ...]] = {
    "latin": ((0x0041, 0x024F), (0x1E00, 0x1EFF)),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),
    "hebrew": ((0x0590, 0x05FF),),
    "greek": ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
    "syriac": ((0x0700, 0x074F),),
    "coptic": ((0x2C80, 0x2CFF), (0x03E2, 0x03EF), (0x0370, 0x03FF)),
    "armenian": ((0x0530, 0x058F),),
    "ethiopic": ((0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF)),
    "devanagari": ((0x0900, 0x097F), (0xA8E0, 0xA8FF)),
    "cyrillic": ((0x0400, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)),
}


def _norm_stem(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _char_script_family(ch: str) -> str:
    cp = ord(ch)
    for fam, ranges in _SCRIPT_CHAR_PREDICATES.items():
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return fam
    if 0x10A0 <= cp <= 0x10FF:
        return "georgian"
    cat = unicodedata.category(ch)
    if cat.startswith("L"):
        return "other_letter"
    return "non_letter"


def collect_eval_quarantine_index(eval_root: Path = Path("data/eval")) -> dict[str, set[str]]:
    """Build a zero-leakage index of held-out eval stems, normalized stems, and image MD5s."""
    stems: set[str] = set()
    norm_stems: set[str] = set()
    md5s: set[str] = set()

    packs_dir = eval_root / "packs"
    if not packs_dir.exists():
        return {"stems": stems, "norm_stems": norm_stems, "md5s": md5s}

    for mf in sorted(packs_dir.glob("*/manifest.json")):
        try:
            doc = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        for it in doc.get("items") or []:
            for key in ("item_id", "shelfmark", "source_id", "filename"):
                val = str(it.get(key) or "").strip()
                if not val:
                    continue
                stems.add(val.lower())
                tail = val.split("/")[-1].strip()
                if tail:
                    stems.add(tail.lower())
                    nt = _norm_stem(tail)
                    if len(nt) >= 6:
                        norm_stems.add(nt)
                nv = _norm_stem(val)
                if len(nv) >= 6:
                    norm_stems.add(nv)
            ip_s = str(it.get("image_path") or "").strip()
            if ip_s:
                ip = Path(ip_s)
                stems.add(ip.stem.lower())
                nt = _norm_stem(ip.stem)
                if len(nt) >= 6:
                    norm_stems.add(nt)
                if ip.exists():
                    try:
                        md5s.add(_md5_file(ip))
                    except OSError:
                        pass

    return {"stems": stems, "norm_stems": norm_stems, "md5s": md5s}


def _extract_xml_lines(xml_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Extract (imageFilename, lines) from either PAGE-XML or ALTO-XML."""
    root = ET.parse(xml_path).getroot()
    tag_l = root.tag.lower()
    lines: list[dict[str, Any]] = []
    declared_img = ""

    if "alto" in tag_l:
        for el in root.iter():
            if el.tag.endswith("fileName") and el.text:
                declared_img = el.text.strip()
                break
        for tl in (el for el in root.iter() if el.tag.endswith("TextLine")):
            txt = " ".join(str(s.attrib.get("CONTENT") or "") for s in tl if s.tag.endswith("String")).strip()
            has_bl = bool(tl.attrib.get("BASELINE"))
            bw = float(tl.attrib.get("WIDTH") or 0)
            bh = float(tl.attrib.get("HEIGHT") or 0)
            lines.append({"text": txt, "has_baseline": has_bl, "width": bw, "height": bh})
        return declared_img, lines

    for el in root.iter():
        if el.tag.endswith("Page") and el.attrib.get("imageFilename"):
            declared_img = el.attrib["imageFilename"]
            break
    for tl in (el for el in root.iter() if el.tag.endswith("TextLine")):
        txt = ""
        has_bl = False
        bw = 0.0
        bh = 0.0
        for ch in tl:
            if ch.tag.endswith("Baseline") and ch.attrib.get("points"):
                has_bl = True
            elif ch.tag.endswith("Coords") and ch.attrib.get("points"):
                pts = [p.split(",") for p in ch.attrib["points"].split() if "," in p]
                if pts:
                    try:
                        xs = [float(p[0]) for p in pts]
                        ys = [float(p[1]) for p in pts]
                        bw = max(xs) - min(xs)
                        bh = max(ys) - min(ys)
                    except ValueError:
                        pass
            elif ch.tag.endswith("TextEquiv"):
                for u in ch:
                    if u.tag.endswith("Unicode") and u.text:
                        txt = u.text.strip()
                        break
        lines.append({"text": txt, "has_baseline": has_bl, "width": bw, "height": bh})
    return declared_img, lines


def run_preflight_audit(
    dataset_dir: Path,
    *,
    expected_script: str | None = None,
    eval_root: Path | None = Path("data/eval"),
    max_recommended_line_width: int = 1600,
    compute_md5: bool = True,
) -> dict[str, Any]:
    """Audit a PAGE-XML, ALTO-XML, or line-pair training directory before training."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    quarantine = collect_eval_quarantine_index(eval_root) if (eval_root and eval_root.exists()) else {"stems": set(), "norm_stems": set(), "md5s": set()}

    xml_files = sorted(p for p in dataset_dir.rglob("*.xml") if not p.name.startswith("._"))
    macos_junk = sum(1 for p in dataset_dir.rglob("*") if p.name.startswith("._") or p.name == "__MACOSX")

    img_widths: list[int] = []
    img_heights: list[int] = []
    line_widths: list[float] = []
    line_heights: list[float] = []
    line_char_lens: list[int] = []

    script_counts: Counter[str] = Counter()
    seen_md5s: dict[str, str] = {}
    duplicate_md5_count = 0
    eval_leak_hits: list[dict[str, str]] = []
    corrupt_images = 0
    missing_images = 0
    corrupt_xmls = 0
    empty_text_lines = 0
    missing_baselines = 0
    non_nfc_lines = 0
    total_lines = 0
    total_pages = 0

    def _check_leak(stem: str, md5_hex: str) -> str | None:
        sl = stem.lower()
        ns = _norm_stem(stem)
        if sl in quarantine["stems"]:
            return "exact_stem"
        if len(ns) >= 6 and ns in quarantine["norm_stems"]:
            return "normalized_stem"
        if md5_hex and md5_hex in quarantine["md5s"]:
            return "image_md5"
        return None

    def _audit_text(txt: str) -> None:
        nonlocal empty_text_lines, non_nfc_lines
        if not txt:
            empty_text_lines += 1
            return
        line_char_lens.append(len(txt))
        if unicodedata.normalize("NFC", txt) != txt:
            non_nfc_lines += 1
        for ch in txt:
            fam = _char_script_family(ch)
            if fam != "non_letter":
                script_counts[fam] += 1

    if xml_files:
        mode = "xml"
        for xp in xml_files:
            try:
                declared_img, lines = _extract_xml_lines(xp)
            except Exception:
                corrupt_xmls += 1
                continue
            # Find paired image
            ip: Path | None = None
            if declared_img:
                cand = xp.parent / Path(declared_img).name
                if cand.exists():
                    ip = cand
            if ip is None:
                for ext in IMG_EXTS:
                    cand = xp.parent / f"{xp.stem}{ext}"
                    if cand.exists():
                        ip = cand
                        break
            if ip is None:
                missing_images += 1
                continue
            try:
                with Image.open(ip) as im:
                    w, h = im.size
                img_widths.append(w)
                img_heights.append(h)
            except Exception:
                corrupt_images += 1
                continue

            md5_hex = _md5_file(ip) if compute_md5 else ""
            if md5_hex:
                if md5_hex in seen_md5s:
                    duplicate_md5_count += 1
                else:
                    seen_md5s[md5_hex] = ip.name

            leak_kind = _check_leak(ip.stem, md5_hex) or _check_leak(xp.stem, "")
            if leak_kind:
                eval_leak_hits.append({"file": xp.name, "reason": leak_kind})

            total_pages += 1
            for ln in lines:
                total_lines += 1
                if not ln["has_baseline"]:
                    missing_baselines += 1
                if ln["width"] > 0:
                    line_widths.append(ln["width"])
                if ln["height"] > 0:
                    line_heights.append(ln["height"])
                _audit_text(ln["text"])
    else:
        mode = "line_pairs"
        imgs = sorted(
            p for p in dataset_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith("._")
        )
        for ip in imgs:
            gt_p = ip.with_suffix(".gt.txt") if ip.with_suffix(".gt.txt").exists() else ip.with_suffix(".txt")
            if not gt_p.exists():
                continue
            try:
                with Image.open(ip) as im:
                    w, h = im.size
                img_widths.append(w)
                img_heights.append(h)
                line_widths.append(float(w))
                line_heights.append(float(h))
            except Exception:
                corrupt_images += 1
                continue

            md5_hex = _md5_file(ip) if compute_md5 else ""
            if md5_hex:
                if md5_hex in seen_md5s:
                    duplicate_md5_count += 1
                else:
                    seen_md5s[md5_hex] = ip.name
            leak_kind = _check_leak(ip.stem, md5_hex)
            if leak_kind:
                eval_leak_hits.append({"file": ip.name, "reason": leak_kind})

            total_pages += 1
            total_lines += 1
            _audit_text(gt_p.read_text(encoding="utf-8", errors="replace").strip())

    def _pcts(vals: list[float] | list[int]) -> dict[str, float]:
        if not vals:
            return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=float)
        return {
            "p50": round(float(np.percentile(arr, 50)), 1),
            "p90": round(float(np.percentile(arr, 90)), 1),
            "p95": round(float(np.percentile(arr, 95)), 1),
            "p99": round(float(np.percentile(arr, 99)), 1),
            "max": round(float(arr.max()), 1),
        }

    lw_stats = _pcts(line_widths or img_widths)
    lh_stats = _pcts(line_heights or img_heights)
    oversized_lines = sum(1 for w in (line_widths or img_widths) if w > max_recommended_line_width)
    oversized_pct = round(100.0 * oversized_lines / max(1, len(line_widths or img_widths)), 1)

    # Rough empirical CPU/WSL2 ketos throughput model (calibrated against 11k Sanskrit 2000px ~5.3 it/s vs ~18 it/s at 900px)
    median_w = lw_stats["p50"] or 900.0
    width_factor = max(0.6, (median_w / 900.0) ** 1.35)
    est_it_per_sec = max(1.5, 16.0 / width_factor)
    est_min_per_epoch = round((max(1, total_lines - empty_text_lines) / est_it_per_sec) / 60.0, 2)

    # Script purity check
    total_letters = sum(script_counts.values())
    foreign_script_share = 0.0
    dominant_script = script_counts.most_common(1)[0][0] if script_counts else "none"
    if expected_script and total_letters > 0:
        exp_key = expected_script.strip().lower()
        exp_cnt = script_counts.get(exp_key, 0)
        foreign_script_share = round(100.0 * (total_letters - exp_cnt) / total_letters, 2)

    issues: list[dict[str, str]] = []
    if eval_leak_hits:
        issues.append(
            {
                "severity": "FAIL",
                "code": "eval_leakage",
                "message": f"Found {len(eval_leak_hits)} files overlapping held-out eval packs! Quarantine before training.",
            }
        )
    if total_lines == 0:
        issues.append({"severity": "FAIL", "code": "empty_dataset", "message": "Zero paired training lines found."})
    if corrupt_images or corrupt_xmls:
        issues.append(
            {
                "severity": "FAIL" if (corrupt_images + corrupt_xmls) > max(3, int(0.05 * max(1, total_pages))) else "WARN",
                "code": "corrupt_files",
                "message": f"Corrupt images={corrupt_images}, corrupt XMLs={corrupt_xmls}.",
            }
        )
    if missing_images:
        issues.append({"severity": "WARN", "code": "missing_images", "message": f"{missing_images} XML files have no paired image."})
    if oversized_pct >= 15.0 or lw_stats["p95"] > max_recommended_line_width:
        issues.append(
            {
                "severity": "WARN",
                "code": "oversized_lines",
                "message": (
                    f"{oversized_lines} lines ({oversized_pct}%) exceed {max_recommended_line_width}px wide "
                    f"(p50={lw_stats['p50']}px, p95={lw_stats['p95']}px; est ~{est_min_per_epoch} min/epoch). "
                    f"Downscale to max_width={max_recommended_line_width} during conversion to speed up training!"
                ),
            }
        )
    if expected_script and foreign_script_share > 8.0:
        issues.append(
            {
                "severity": "WARN",
                "code": "script_leakage",
                "message": f"Expected script '{expected_script}', but {foreign_script_share}% of letters are other scripts (dominant='{dominant_script}', breakdown={dict(script_counts.most_common(4))}).",
            }
        )
    if missing_baselines > 0:
        issues.append({"severity": "WARN", "code": "missing_baselines", "message": f"{missing_baselines} lines lack <Baseline> elements."})
    if non_nfc_lines > 0:
        issues.append({"severity": "WARN", "code": "mixed_unicode_norm", "message": f"{non_nfc_lines} lines are not NFC-normalized."})
    if macos_junk > 0:
        issues.append({"severity": "WARN", "code": "macos_junk", "message": f"Found {macos_junk} macOS `._*` / `__MACOSX` junk entries."})
    if duplicate_md5_count > 0:
        issues.append({"severity": "WARN", "code": "duplicate_images", "message": f"Found {duplicate_md5_count} duplicate image MD5s."})

    verdict = "PASS"
    if any(i["severity"] == "FAIL" for i in issues):
        verdict = "FAIL"
    elif any(i["severity"] == "WARN" for i in issues):
        verdict = "WARN"

    return {
        "dataset_dir": str(dataset_dir),
        "mode": mode,
        "verdict": verdict,
        "pages": total_pages,
        "lines": total_lines,
        "non_empty_lines": total_lines - empty_text_lines,
        "empty_text_lines": empty_text_lines,
        "missing_baselines": missing_baselines,
        "missing_images": missing_images,
        "corrupt_images": corrupt_images,
        "corrupt_xmls": corrupt_xmls,
        "duplicate_md5_count": duplicate_md5_count,
        "macos_junk": macos_junk,
        "non_nfc_lines": non_nfc_lines,
        "eval_leak_count": len(eval_leak_hits),
        "eval_leak_samples": eval_leak_hits[:10],
        "line_width_px": lw_stats,
        "line_height_px": lh_stats,
        "oversized_lines": oversized_lines,
        "oversized_pct": oversized_pct,
        "median_chars_per_line": round(float(np.median(line_char_lens)), 1) if line_char_lens else 0.0,
        "est_ketos_min_per_epoch": est_min_per_epoch,
        "expected_script": expected_script or "",
        "dominant_script": dominant_script,
        "foreign_script_share_pct": foreign_script_share,
        "script_histogram": dict(script_counts.most_common(8)),
        "issues": issues,
    }


def render_preflight_markdown(report: dict[str, Any]) -> str:
    """Format a pre-flight audit report as concise Markdown."""
    lines = [
        f"# HTR Pre-Flight Audit — `{report['verdict']}`",
        "",
        f"- **Directory:** `{report['dataset_dir']}` (`{report['mode']}`)",
        f"- **Volume:** `{report['pages']}` pages | `{report['non_empty_lines']}` usable lines (`{report['empty_text_lines']}` empty)",
        f"- **Line Width (px):** p50=`{report['line_width_px']['p50']}` | p95=`{report['line_width_px']['p95']}` | max=`{report['line_width_px']['max']}` (`{report['oversized_lines']}` oversized / `{report['oversized_pct']}%`)",
        f"- **Estimated `ketos` CPU Epoch Time:** ~`{report['est_ketos_min_per_epoch']}` min/epoch",
        f"- **Zero-Leakage Eval Overlap:** `{report['eval_leak_count']}` files",
        f"- **Script Profile:** dominant=`{report['dominant_script']}` | histogram=`{report['script_histogram']}`",
        "",
    ]
    if report["issues"]:
        lines.append("## Findings")
        for iss in report["issues"]:
            lines.append(f"- **[{iss['severity']}]** `{iss['code']}`: {iss['message']}")
    else:
        lines.append("All pre-flight checks passed cleanly.")
    return "\n".join(lines) + "\n"
