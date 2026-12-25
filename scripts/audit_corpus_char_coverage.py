"""Audit full-alphabet, case-separated, digit, symbol, language-distribution, illuminated-initial,
and within-style sub-style variation coverage across all local HTR training corpora.

Strictly READ-ONLY against `data/corpora_htr/` (never touches active `data/ft_*` training workspaces).
Uses the canonical definitions in `rediscover.ocr.datasets.char_balancer`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.datasets.char_balancer import (
    CORPUS_TO_SUBSTYLE,
    SCRIPT_ALPHABETS,
    STYLE_TO_PRIOR,
    audit_substyle_balance,
    compute_distribution_fit,
)

CORPORA_ROOT = ROOT / "data" / "corpora_htr"

STYLE_CORPORA: dict[str, list[str]] = {
    "german_kurrent": [
        "s13_german_dresden_kurrent",
        "german_dresden_hofdiarium_1665",
        "german_dresden_hofdiarium_1653",
        "s13_german_kurrent_19c_swiss",
        "german_semper_manuscripts_19c",
        "german_semper_proofs_19c",
    ],
    "german_kanzlei": [
        "german_stabs_ratsbuch_16c",
        "s13_german_bbaw_kanzlei",
        "s13_german_bbaw_waterdamaged",
        "s13_german_icfhr2016_kanzlei",
        "em_bullinger_lat_deu_16c",
    ],
    "latin_medieval": [
        "latin_catmus_caroline",
        "latin_catmus_cursiva",
        "latin_catmus_humanistica",
        "latin_catmus_hybrida",
        "latin_catmus_textualis",
        "latin_onb_2160_9c_carol",
        "latin_onb_473_1239_carol",
        "latin_onb_3891_13c",
        "latin_paris_bible_gothic",
        "latin_transcriboquest_2025",
        "italian_htromance_med",
    ],
    "western_humanist_16c": [
        "em_gwalther_16c_humanist",
        "latin_onb_3445_piccolomini_15c",
        "em_bullinger_lat_deu_16c",
    ],
    "european_early_modern": [
        "em_english_sloane_17c",
        "em_italian_episearch_18c",
        "em_catmus_modern_multilang",
        "s13_french_cremma17",
        "s13_french_cremma18",
    ],
    "modern_cursive_19_20c": [
        "german_scads_handwriting_ccby",
        "em_catmus_modern_multilang",
    ],
    "greek_byzantine": [
        "greek_eparchos_16c",
        "greek_hpgtr_barocci",
        "greek_palatine_anthology_10c",
        "greek_stavronikita_14c",
        "greek_stavronikita_15c",
        "greek_stavronikita_79_16c",
        "greek_vat2228_phil130",
        "greek_dresden_a151",
        "greek_patrologia_graeca_ccby",
        "s13_greek_bnf1360",
    ],
    "greek_papyrus": [
        "greek_zenon_papyri_ccby",
        "s13_greek_helldate",
        "w5_greek_icdar2023_papyri",
    ],
    "hebrew_manuscript": [
        "hebrew_biblia_med",
        "hebrew_heocr_historical_cc0",
    ],
    "arabic_manuscript": [
        "arabic_rasam2_extra",
        "s13_arabic_agapet",
        "s13_arabic_haam",
    ],
    "ottoman_riqah": [
        "ottoman_akis_apache",
        "ottoman_makhzan_nc",
    ],
    "persian_nastaliq": [
        "persian_hpmd_nc",
        "nastaliq_nust_uhwr",
    ],
    "syriac_codex": [
        "syriac_onb_syr1",
        "syriac_stmarks_36_12c",
        "s13_syriac_alqosh65",
    ],
    "coptic_codex": [
        "exotic_htr_gt/coptic_scam",
        "s13_coptic_scam_b",
        "coptic_bl_or6801_pdm",
    ],
    "armenian_bolorgir": [
        "exotic_htr_gt/armenian_nomikos",
        "armenian_dulaurier_calfa",
    ],
    "ethiopic_geez": [
        "ethiopic_hhd_full_train_ccby",
    ],
    "sanskrit_devanagari": [
        "htru_sanskrit_heidelberg_deva",
        "sanskrit_himalaya_apache",
        "exotic_htr_gt/sanskrit_egangotri",
    ],
    "tibetan_uchen": [
        "tibetan_bdrc_open",
        "tibetan_openpecha_odcby",
    ],
}

# Illuminated / rubricated / drop-capital region/line tag detector in PAGE/ALTO XML
_ILLUM_RE = re.compile(r"(?:drop[_-]?cap|initial|illuminat|rubric|ornament|decorat|kadell)", re.I)


def _iter_xml_lines(xml_path: Path) -> Iterable[tuple[str, bool]]:
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception:
        return
    tag = root.tag.lower()
    if "alto" in tag:
        for tl in root.iter():
            if tl.tag.endswith("TextLine"):
                is_illum = bool(_ILLUM_RE.search(str(tl.attrib.get("TAGREFS", "")) + " " + str(tl.attrib.get("ID", ""))))
                parts = []
                for el in tl:
                    if el.tag.endswith("String"):
                        c = el.attrib.get("CONTENT", "")
                        if c:
                            parts.append(c)
                    elif el.tag.endswith("SP"):
                        parts.append(" ")
                line = "".join(parts).strip()
                if line:
                    yield line, is_illum
    else:
        for tl in root.iter():
            if tl.tag.endswith("TextLine"):
                custom = str(tl.attrib.get("custom", "")) + " " + str(tl.attrib.get("id", ""))
                is_illum = bool(_ILLUM_RE.search(custom))
                for child in tl:
                    if child.tag.endswith("TextEquiv"):
                        for u in child:
                            if u.tag.endswith("Unicode") and u.text:
                                s = u.text.strip()
                                if s:
                                    yield s, is_illum
                                break
                        break


def _iter_parquet_lines(pq_path: Path) -> Iterable[tuple[str, str]]:
    try:
        import pyarrow.parquet as pq
    except Exception:
        return
    try:
        pf = pq.ParquetFile(pq_path)
        schema_names = pf.schema_arrow.names
        text_col = next(
            (c for c in ("text", "transcription", "label", "gt", "ground_truth", "line_text", "sentence") if c in schema_names),
            None,
        )
        if not text_col:
            return
        doc_col = next((c for c in ("doc_id", "manuscript", "book", "page", "file_name", "image_id", "id") if c in schema_names), None)
        cols = [text_col] + ([doc_col] if doc_col else [])
        table = pf.read(columns=cols)
        texts = table[text_col].to_pylist()
        docs = table[doc_col].to_pylist() if doc_col else [pq_path.stem] * len(texts)
        for t, d in zip(texts, docs):
            if isinstance(t, str) and t.strip():
                doc_key = str(d).split("_line")[0].split("-line")[0][:60] if d is not None else pq_path.stem
                yield t.strip(), doc_key
    except Exception:
        return


def _iter_corpus_lines(corpus_dir: Path, *, style: str = "") -> Iterable[tuple[str, str, bool]]:
    """Yield `(line_text, doc_id, has_illuminated_tag)` using a single fast `os.walk`."""
    if not corpus_dir.exists():
        return

    # Fast single-file reader for HHD-Ethiopic full train (`train_gt.txt`, 57,374 lines, avoids 57k file opens!)
    hhd_gt = corpus_dir / "extracted" / "train_raw" / "train_gt.txt"
    if hhd_gt.exists():
        for idx, row_s in enumerate(hhd_gt.read_text(encoding="utf-8", errors="replace").splitlines()):
            s = row_s.strip()
            if s:
                yield s, f"hhd_train/{idx // 25}", False
        return

    # Fast in-zip reader for Bullinger 16c Latin/German correspondence (`*-out.zip` split into `/la/` & `/de/`)
    if corpus_dir.name == "em_bullinger_lat_deu_16c":
        want_seg = "/la/" if style == "western_humanist_16c" else ("/de/" if style == "german_kanzlei" else "/")
        seen_z: set[str] = set()
        n_zip_lines = 0
        for zp in sorted(corpus_dir.rglob("*-out.zip")):
            if zp.name in seen_z:
                continue
            seen_z.add(zp.name)
            try:
                with zipfile.ZipFile(zp) as zf:
                    for name in zf.namelist():
                        if not name.endswith(".txt") or want_seg not in name:
                            continue
                        raw = zf.read(name).decode("utf-8", errors="replace").strip()
                        if raw:
                            n_zip_lines += 1
                            doc_id = Path(name).stem.split("_")[0]
                            yield raw, f"bullinger/{doc_id}", False
            except Exception:
                continue
        if n_zip_lines > 0:
            return

    xml_files: list[Path] = []
    pq_files: list[Path] = []
    jsonl_files: list[Path] = []
    paired_txts: list[Path] = []
    tsv_splits: list[Path] = []
    skip_txts = {"readme.txt", "license.txt", "licence.txt", "credits.txt", "requirements.txt", "manifest.txt", "chars.txt", "freq.txt", "old_chars.txt"}
    skip_xmls = {"mets.xml", "metadata.xml", "manifest.xml"}
    img_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    for dirpath, dirnames, filenames in os.walk(corpus_dir):
        low_dirs = {d.lower() for d in dirnames}
        # Avoid double-counting when both `page/` and `alto/` exist side by side (e.g. Semper, Dresden Hofdiarium)
        # or duplicate `Under Review - ...` folders (e.g. HTR Winter School 2025)
        has_page_sibling = "page" in low_dirs
        dirnames[:] = [
            d for d in dirnames
            if d.lower() != "archives"
            and not d.lower().startswith("under review")
            and not (has_page_sibling and d.lower() == "alto")
        ]
        dp = Path(dirpath)
        img_stems = {os.path.splitext(fn)[0] for fn in filenames if os.path.splitext(fn)[1].lower() in img_exts}
        for fn in filenames:
            low = fn.lower()
            if low.endswith(".xml") and low not in skip_xmls:
                xml_files.append(dp / fn)
            elif low.endswith(".parquet"):
                pq_files.append(dp / fn)
            elif low.endswith(".jsonl"):
                jsonl_files.append(dp / fn)
            elif low in ("train.txt", "val.txt", "test.txt"):
                tsv_splits.append(dp / fn)
            elif low.endswith(".txt") and low not in skip_txts:
                if low.endswith(".gt.txt") or os.path.splitext(fn)[0] in img_stems:
                    paired_txts.append(dp / fn)

    n_xml_lines = 0
    for xp in xml_files:
        doc_id = f"{xp.parent.name}/{xp.stem}"
        for line, is_illum in _iter_xml_lines(xp):
            n_xml_lines += 1
            yield line, doc_id, is_illum

    for pp in pq_files:
        for line, doc_id in _iter_parquet_lines(pp):
            yield line, f"{pp.stem}/{doc_id}", False

    if not pq_files:
        for jp in jsonl_files:
            try:
                for row_s in jp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not row_s.strip():
                        continue
                    row = json.loads(row_s)
                    txt = row.get("text") or row.get("transcription") or row.get("label") or ""
                    if isinstance(txt, str) and txt.strip():
                        doc_id = str(row.get("doc_id") or row.get("page") or jp.stem)[:60]
                        yield txt.strip(), doc_id, bool(row.get("has_illuminated_initial"))
            except Exception:
                pass

    if tsv_splits and n_xml_lines == 0 and not pq_files:
        for tp in tsv_splits:
            try:
                for row_s in tp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if "\t" not in row_s:
                        continue
                    img_ref, txt = row_s.split("\t", 1)
                    s = txt.strip()
                    if s:
                        doc_id = Path(img_ref.strip()).stem[:48]
                        yield s, f"{tp.stem}/{doc_id}", False
            except Exception:
                pass

    if paired_txts and n_xml_lines == 0 and not pq_files and not tsv_splits:
        for tp in paired_txts:
            try:
                raw = tp.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            stem = tp.stem.replace(".gt", "")
            doc_stem = re.sub(r"[_-](?:line|l|ln|seg|crop)?\d+$", "", stem, flags=re.I)
            doc_id = f"{tp.parent.name}/{doc_stem[:48]}"
            for ln in raw.splitlines():
                s = ln.strip()
                if s:
                    yield s, doc_id, False

    if n_xml_lines == 0 and not pq_files and not paired_txts:
        for jp in corpus_dir.rglob("*.json"):
            if "archives" in jp.parts or jp.name.lower() in ("catalog.json", "manifest.json", "metadata.json"):
                continue
            try:
                obj = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if isinstance(obj, dict) and "annotations" in obj and "categories" in obj:
                cat_map = {c["id"]: str(c.get("name", "")) for c in obj.get("categories", []) if isinstance(c, dict)}
                by_img: dict[Any, list[str]] = defaultdict(list)
                for ann in obj.get("annotations", []):
                    ch = cat_map.get(ann.get("category_id"), "")
                    if ch:
                        by_img[ann.get("image_id", "0")].append(ch)
                for iid, chars in by_img.items():
                    yield "".join(chars), f"{jp.stem}/{iid}", False


def audit_all_styles() -> dict[str, Any]:
    report: dict[str, Any] = {"styles": {}}

    for style, corpus_rel_paths in STYLE_CORPORA.items():
        total_lines = 0
        total_chars = 0
        raw_non_nfc_lines = 0
        illum_tagged_lines = 0
        char_counts: Counter[str] = Counter()
        char_corpora: dict[str, Counter[str]] = defaultdict(Counter)
        char_docs: dict[str, set[str]] = defaultdict(set)
        corpus_line_counts: dict[str, int] = {}
        corpus_doc_counts: dict[str, int] = {}
        substyle_line_counts: Counter[str] = Counter()

        for rel in corpus_rel_paths:
            cdir = CORPORA_ROOT / rel
            if not cdir.exists():
                continue
            c_lines = 0
            c_docs: set[str] = set()
            ss_tag = CORPUS_TO_SUBSTYLE.get(rel, rel)
            for raw_line, doc_id, is_illum in _iter_corpus_lines(cdir, style=style):
                c_lines += 1
                total_lines += 1
                if is_illum:
                    illum_tagged_lines += 1
                c_docs.add(doc_id)
                nfc_line = unicodedata.normalize("NFC", raw_line)
                if nfc_line != raw_line:
                    raw_non_nfc_lines += 1
                total_chars += len(nfc_line)
                seen_in_line = set(nfc_line)
                for ch in nfc_line:
                    char_counts[ch] += 1
                    char_corpora[ch][rel] += 1
                for ch in seen_in_line:
                    char_docs[ch].add(f"{rel}::{doc_id}")
            if c_lines > 0:
                corpus_line_counts[rel] = c_lines
                corpus_doc_counts[rel] = len(c_docs)
                substyle_line_counts[ss_tag] += c_lines

        n_active_corpora = len(corpus_line_counts)
        total_docs = sum(corpus_doc_counts.values())

        exp_groups = SCRIPT_ALPHABETS.get(style, {})
        group_summary: dict[str, Any] = {}
        alpha_missing = 0
        alpha_rare = 0
        sym_missing = 0
        narrow_var_total = 0

        for gname, charset in exp_groups.items():
            if not charset:
                continue
            missing = []
            crit_rare = []
            low = []
            low_var = []
            per_char = {}
            for ch in charset:
                cnt = int(char_counts.get(ch, 0))
                ncorp = len(char_corpora.get(ch, {}))
                ndoc = len(char_docs.get(ch, set()))
                top_share = (
                    round(max(char_corpora[ch].values()) / float(cnt), 3)
                    if cnt > 0 and char_corpora[ch]
                    else 0.0
                )
                per_char[ch] = {"count": cnt, "n_corpora": ncorp, "n_docs": ndoc, "top_corpus_share": top_share}
                if cnt == 0:
                    missing.append(ch)
                    if gname == "symbols":
                        sym_missing += 1
                    else:
                        alpha_missing += 1
                elif cnt < 20:
                    crit_rare.append({"char": ch, "group": gname, "count": cnt, "n_corpora": ncorp, "n_docs": ndoc})
                    if gname != "symbols":
                        alpha_rare += 1
                elif cnt < 100:
                    low.append({"char": ch, "group": gname, "count": cnt, "n_corpora": ncorp, "n_docs": ndoc})
                if cnt >= 20 and ((n_active_corpora >= 2 and ncorp == 1) or (total_docs >= 10 and ndoc < 5)):
                    low_var.append({"char": ch, "group": gname, "count": cnt, "n_corpora": ncorp, "n_docs": ndoc, "top_corpus_share": top_share})
                    if gname != "symbols":
                        narrow_var_total += 1

            group_summary[gname] = {
                "expected_n": len(charset),
                "missing": missing,
                "critical_rare_lt20": crit_rare,
                "low_20_99": low,
                "low_variation": low_var,
                "per_char": per_char,
            }

        prior_name = STYLE_TO_PRIOR.get(style)
        dist_fit = compute_distribution_fit(char_counts, prior_name) if prior_name else {"available": False}
        substyle_bal = audit_substyle_balance(dict(substyle_line_counts), style=style)

        combining_top = [
            {"char": ch, "code": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "?"), "count": cnt}
            for ch, cnt in char_counts.most_common()
            if unicodedata.category(ch).startswith("M")
        ][:8]

        report["styles"][style] = {
            "total_lines": total_lines,
            "total_chars": total_chars,
            "unique_chars": len(char_counts),
            "non_nfc_lines": raw_non_nfc_lines,
            "non_nfc_pct": round(100.0 * raw_non_nfc_lines / max(1, total_lines), 2),
            "illuminated_tagged_lines": illum_tagged_lines,
            "n_active_corpora": n_active_corpora,
            "total_docs": total_docs,
            "corpus_lines": corpus_line_counts,
            "corpus_docs": corpus_doc_counts,
            "groups": group_summary,
            "alpha_digit_missing": alpha_missing,
            "alpha_digit_rare_lt20": alpha_rare,
            "symbol_missing": sym_missing,
            "narrow_variation_count": narrow_var_total,
            "distribution_fit": dist_fit,
            "substyle_balance": substyle_bal,
            "combining_marks_top": combining_top,
        }
        fit_s = f"{dist_fit['fit_score']:.3f}" if dist_fit.get("available") else "n/a  "
        print(
            f"  [audit] {style:22s}: {total_lines:7d}L | miss(L/D)={alpha_missing:2d} rare={alpha_rare:2d} symMiss={sym_missing:2d} "
            f"| langFit={fit_s} | ssEnt={substyle_bal['balance_entropy']:.2f} missSS={len(substyle_bal['missing_substyles'])} | illum={illum_tagged_lines}",
            flush=True,
        )

    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# HTR Training Corpus Full-Alphabet, Case, Digit, Symbol, Distribution & Sub-Style Coverage Audit (`2026-12-25`)",
        "",
        "> **Scope:** Read-only audit across all local ground-truth corpora in `data/corpora_htr/` (PageXML, ALTO XML, Parquet, JSONL, `.gt.txt`, COCO JSON) normalized to NFC.",
        "> **Policy (`docs/FINETUNING_RECIPE.md` §1.7):** Lowercase and uppercase letters are counted **strictly separately**, alongside positional finals, diacritics, **numbers/digits**, **archival symbols**, **natural-language letter distribution fit (`1 - JSD`)**, **within-script sub-style balance entropy**, and **illuminated/decorated initial** annotations.",
        "",
        "---",
        "",
        "## 1. Master Scorecard Across All 17 Script Styles",
        "",
        "| Script Style | Corpora | Lines | Missing (Letters/Digits) | Rare `<20` (L/D) | Missing Symbols | Lang Dist Fit (`1-JSD`) | Sub-Style Entropy | Missing Sub-Styles | Illum Initials | Non-NFC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for style, st in report["styles"].items():
        df = st["distribution_fit"]
        fit_str = f"**{df['fit_score']:.3f}**" if df.get("available") else "—"
        ss = st["substyle_balance"]
        ent_str = f"{ss['balance_entropy']:.2f}" if ss["expected_substyles"] else "—"
        miss_ss = str(len(ss["missing_substyles"])) if ss["expected_substyles"] else "—"
        lines.append(
            f"| **`{style}`** | {st['n_active_corpora']} | {st['total_lines']:,} "
            f"| **{st['alpha_digit_missing']}** | {st['alpha_digit_rare_lt20']} | {st['symbol_missing']} "
            f"| {fit_str} | {ent_str} | {miss_ss} | {st['illuminated_tagged_lines']} | {st['non_nfc_pct']:.1f}% |"
        )

    lines.extend(["", "---", "", "## 2. Per-Style Detailed Breakdown (Lowercase, Uppercase, Digits, Symbols, Distribution & Sub-Styles)", ""])

    for style, st in report["styles"].items():
        if st["total_lines"] == 0:
            lines.append(f"### `{style}` — *(No local GT lines found in `data/corpora_htr/`)*\n")
            continue
        corp_str = ", ".join(f"`{k}` ({v:,}L / {st['corpus_docs'][k]}d)" for k, v in st["corpus_lines"].items())
        lines.append(f"### `{style}` ({st['total_lines']:,} lines, {st['total_docs']:,} docs, {st['n_active_corpora']} corpora)")
        lines.append(f"- **Corpora:** {corp_str}")

        # Sub-style spread
        ss = st["substyle_balance"]
        if ss["expected_substyles"]:
            pres = ", ".join(f"`{k}`:{v:,}L" for k, v in sorted(ss["present_counts"].items(), key=lambda kv: -kv[1]))
            miss_s = ", ".join(f"`{m}`" for m in ss["missing_substyles"]) if ss["missing_substyles"] else "None"
            lines.append(
                f"- **Sub-Style Balance:** entropy=`{ss['balance_entropy']:.2f}`, max_share=`{ss['max_share']*100:.1f}%` ({pres}) | **Missing sub-styles:** {miss_s}"
            )

        # Language distribution fit
        df = st["distribution_fit"]
        if df.get("available"):
            under = df.get("underrepresented", [])
            under_s = ", ".join(f"`{u['char']}`({u['actual_pct']:.2f}% vs {u['expected_pct']:.2f}%)" for u in under[:8]) if under else "None"
            lines.append(f"- **Language Distribution Fit (`{df['prior']}` prior):** `1-JSD = {df['fit_score']:.3f}` | **Under-represented (`<0.35×`):** {under_s}")

        # Illuminated initials & NFC drift
        illum_note = f"`{st['illuminated_tagged_lines']}` tagged lines" if st["illuminated_tagged_lines"] > 0 else "**`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)"
        lines.append(f"- **Illuminated / Decorated Initials:** {illum_note}")
        if st["non_nfc_pct"] >= 1.0:
            lines.append(f"- **NFC/NFD Drift Alert:** `{st['non_nfc_lines']:,}` lines (`{st['non_nfc_pct']:.1f}%`) non-NFC — normalize before codec pruning!")

        for gname, g in st["groups"].items():
            miss = g["missing"]
            crit = g["critical_rare_lt20"]
            low = g["low_20_99"]
            lvar = g["low_variation"]
            if not (miss or crit or low or lvar):
                lines.append(f"- **`{gname}` ({g['expected_n']}/{g['expected_n']}):** Full coverage & good cross-doc variety!")
                continue
            parts = []
            if miss:
                parts.append(f"**MISSING (`0`):** `{' '.join(miss)}`")
            if crit:
                s = ", ".join(f"`{x['char']}`({x['count']}×/{x['n_docs']}d)" for x in crit[:14])
                if len(crit) > 14:
                    s += f" … (+{len(crit)-14})"
                parts.append(f"**Crit Rare (`<20`):** {s}")
            if low:
                s = ", ".join(f"`{x['char']}`({x['count']}×/{x['n_docs']}d)" for x in low[:10])
                if len(low) > 10:
                    s += f" … (+{len(low)-10})"
                parts.append(f"**Low (`20–99`):** {s}")
            if lvar:
                s = ", ".join(f"`{x['char']}`({x['count']}×, {x['n_corpora']}c/{x['n_docs']}d)" for x in lvar[:8])
                if len(lvar) > 8:
                    s += f" … (+{len(lvar)-8})"
                parts.append(f"**Narrow Variety:** {s}")
            lines.append(f"- **`{gname}`:** " + " | ".join(parts))

        if st["combining_marks_top"]:
            top_cm = ", ".join(f"`{x['code']}` ({x['name'].lower()}: {x['count']:,}×)" for x in st["combining_marks_top"][:4])
            lines.append(f"- **Top Combining Marks (post-NFC):** {top_cm}")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit full-alphabet, case, digit, symbol, distribution & sub-style coverage.")
    ap.add_argument("--out-md", default="data/eval/corpus_char_coverage_audit_20261225.md")
    ap.add_argument("--out-json", default="data/eval/corpus_char_coverage_audit_20261225.json")
    args = ap.parse_args()

    report = audit_all_styles()
    out_json = ROOT / args.out_json
    out_md = ROOT / args.out_md
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"\nWrote upgraded audit report -> {out_md} and {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
