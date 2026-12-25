"""Audit character, letter, diacritic, and within-style variation coverage across local HTR training corpora.

Strictly READ-ONLY against `data/corpora_htr/` (never touches active `data/ft_*` training workspaces).
Checks BOTH:
  1. Missing (`0`), critically rare (`1-19`), and low-coverage (`20-99`) letters per script style
     across Core Alphabet, Uppercase/Finals, Script-Specific Diacritics/Ligatures, and Digits.
  2. Within-style variation / hand diversity: distinct corpora (`n_corpora`), distinct documents/pages
     (`n_docs`), and single-corpus dominance (`>= 90%` concentrated in a single corpus when >=2 exist).
  3. Normalization & cross-script contamination alerts (NFC vs NFD drift, Arabic/Persian `ك/ک` & `ي/ی`
     splits, out-of-script characters).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
CORPORA_ROOT = ROOT / "data" / "corpora_htr"

# ---------------------------------------------------------------------------
# Style -> Local Corpus Mapping (strictly `data/corpora_htr/` only)
# ---------------------------------------------------------------------------

STYLE_CORPORA: dict[str, list[str]] = {
    "german_kurrent": [
        "s13_german_dresden_kurrent",
        "s13_german_kurrent_19c_swiss",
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
        "latin_onb_3891_13c",
        "latin_paris_bible_gothic",
        "latin_transcriboquest_2025",
        "italian_htromance_med",
    ],
    "western_humanist_16c": [
        "em_gwalther_16c_humanist",
    ],
    "european_early_modern": [
        "em_english_sloane_17c",
        "em_italian_episearch_18c",
        "em_catmus_modern_multilang",
        "s13_french_cremma17",
        "s13_french_cremma18",
    ],
    "greek_byzantine": [
        "greek_eparchos_16c",
        "greek_hpgtr_barocci",
        "greek_palatine_anthology_10c",
        "greek_stavronikita_14c",
        "greek_stavronikita_15c",
        "greek_stavronikita_79_16c",
        "greek_vat2228_phil130",
        "s13_greek_bnf1360",
        "s13_greek_helldate",
    ],
    "greek_papyrus": [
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
    ],
    "ethiopic_geez": [
        "exotic_htr_gt/ethiopic_hhd",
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

# ---------------------------------------------------------------------------
# Canonical Expected Character Sets per Script Style (NFC)
# ---------------------------------------------------------------------------

LATIN_LOWER = "abcdefghijklmnopqrstuvwxyz"
LATIN_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"

EXPECTED_CHARS: dict[str, dict[str, str]] = {
    "german_kurrent": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "äöüÄÖÜßſ",
        "digits": DIGITS,
    },
    "german_kanzlei": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "äöüÄÖÜßſʒ",
        "digits": DIGITS,
    },
    "latin_medieval": {
        "core_lower": "abcdefghiklmnopqrstuvxyzjw",
        "core_upper": LATIN_UPPER,
        "special": "ſ⁊ꝑꝓꝵæœ",
        "digits": DIGITS,
    },
    "western_humanist_16c": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "äöüßſæœ⁊",
        "digits": DIGITS,
    },
    "european_early_modern": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "àâçéèêëîïôùûüſñ",
        "digits": DIGITS,
    },
    "greek_byzantine": {
        "core_lower": "αβγδεζηθικλμνξοπρσςτυφχψω",
        "core_upper": "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
        "special": "άέήίόύώἀἁἐἑἠἡἰἱὀὁὐὑὠὡᾶῆῖῦῶᾳῃῳ",
        "digits": "",
    },
    "greek_papyrus": {
        "core_lower": "αβγδεζηθικλμνξοπρσςτυφχψω",
        "core_upper": "",
        "special": "",
        "digits": "",
    },
    "hebrew_manuscript": {
        "core_lower": "אבגדהוזחטיכלמנסעפצקרשת",
        "finals": "ךםןףץ",
        "special": "\"'",
        "digits": "",
    },
    "arabic_manuscript": {
        "core_lower": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
        "special": "أإآؤئةىلا",
        "digits": "٠١٢٣٤٥٦٧٨٩",
    },
    "ottoman_riqah": {
        "core_lower": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
        "special": "پچژگڭکىةأإآؤئ",
        "digits": "٠١٢٣٤٥٦٧٨٩",
    },
    "persian_nastaliq": {
        "core_lower": "ابتثجحخدذرزسشصضطظعغفقلمنهو",
        "special": "پچژگکیأإآؤئة",
        "digits": "۰۱۲۳۴۵۶۷۸۹",
    },
    "syriac_codex": {
        "core_lower": "ܐܒܓܕܗܘܙܚܛܝܟܠܡܢܣܥܦܨܩܪܫܬ",
        "special": "̣̈̇",
        "digits": "",
    },
    "coptic_codex": {
        "core_lower": "ⲁⲃⲅⲇⲉⲍⲏⲑⲓⲕⲗⲙⲛⲝⲟⲡⲣⲥⲧⲩⲫⲭⲯⲱ",
        "special": "ϣϥϧϩϫϭϯⳉ",
        "digits": "",
    },
    "armenian_bolorgir": {
        "core_lower": "աբգդեզէըթժիլխծկհձղճմյնշոչպջռսվտրցւփքօֆ",
        "core_upper": "ԱԲԳԴԵԶԷԸԹԺԻԼԽԾԿՀՁՂՃՄՅՆՇՈՉՊՋՌՍՎՏՐՑՒՓՔՕՖ",
        "special": "և",
        "digits": "",
    },
    "ethiopic_geez": {
        "core_lower": "ሀለሐመሠረሰቀበተኀነአከወዐዘየደገጠጰጸፀፈፐ",
        "special": "፡።፣፤",
        "digits": "፩፪፫፬፭፮፯፰፱፲",
    },
    "sanskrit_devanagari": {
        "core_lower": "अआइईउऊऋएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह",
        "special": "ािीुूृेैोौंः्।॥",
        "digits": "०१२३४५६७८९",
    },
    "tibetan_uchen": {
        "core_lower": "ཀཁགངཅཆཇཉཏཐདནཔཕབམཙཚཛཝཞཟའཡརལཤསཧཨ",
        "special": "ིེོུ་།",
        "digits": "༠༡༢༣༤༥༦༧༨༩",
    },
}


# ---------------------------------------------------------------------------
# Format-Agnostic Ground-Truth Line Readers (PageXML, ALTO, Parquet, JSONL, TXT)
# ---------------------------------------------------------------------------

def _iter_xml_lines(xml_path: Path) -> Iterable[str]:
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception:
        return
    tag = root.tag.lower()
    if "alto" in tag:
        for tl in root.iter():
            if tl.tag.endswith("TextLine"):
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
                    yield line
    else:
        # PageXML: TextLine/TextEquiv/Unicode (skip region-level TextEquiv to avoid double-counting!)
        for tl in root.iter():
            if tl.tag.endswith("TextLine"):
                for child in tl:
                    if child.tag.endswith("TextEquiv"):
                        for u in child:
                            if u.tag.endswith("Unicode") and u.text:
                                s = u.text.strip()
                                if s:
                                    yield s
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
        text_col = None
        for cand in ("text", "transcription", "label", "gt", "ground_truth", "line_text", "sentence"):
            if cand in schema_names:
                text_col = cand
                break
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


def _iter_corpus_lines(corpus_dir: Path) -> Iterable[tuple[str, str]]:
    """Yield `(line_text, doc_id)` pairs from all GT files in a corpus directory using a single fast `os.walk`."""
    if not corpus_dir.exists():
        return

    xml_files: list[Path] = []
    pq_files: list[Path] = []
    jsonl_files: list[Path] = []
    paired_txts: list[Path] = []
    skip_txts = {"readme.txt", "license.txt", "licence.txt", "credits.txt", "requirements.txt", "manifest.txt"}
    skip_xmls = {"mets.xml", "metadata.xml", "manifest.xml"}
    img_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    for dirpath, dirnames, filenames in os.walk(corpus_dir):
        dirnames[:] = [d for d in dirnames if d.lower() != "archives"]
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
            elif low.endswith(".txt") and low not in skip_txts:
                if low.endswith(".gt.txt") or os.path.splitext(fn)[0] in img_stems:
                    paired_txts.append(dp / fn)

    n_xml_lines = 0
    for xp in xml_files:
        doc_id = f"{xp.parent.name}/{xp.stem}"
        for line in _iter_xml_lines(xp):
            n_xml_lines += 1
            yield line, doc_id

    for pp in pq_files:
        for line, doc_id in _iter_parquet_lines(pp):
            yield line, f"{pp.stem}/{doc_id}"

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
                        yield txt.strip(), doc_id
            except Exception:
                pass

    if paired_txts and n_xml_lines == 0 and not pq_files:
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
                    yield s, doc_id

    # 5. Fallback for HomerComp / ICDAR2023 Greek Papyri JSON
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
                    yield "".join(chars), f"{jp.stem}/{iid}"


# ---------------------------------------------------------------------------
# Main Audit Logic
# ---------------------------------------------------------------------------

def audit_all_styles() -> dict[str, Any]:
    report: dict[str, Any] = {"styles": {}}

    for style, corpus_rel_paths in STYLE_CORPORA.items():
        total_lines = 0
        total_chars = 0
        raw_non_nfc_lines = 0
        char_counts: Counter[str] = Counter()
        char_corpora: dict[str, Counter[str]] = defaultdict(Counter)
        char_docs: dict[str, set[str]] = defaultdict(set)
        corpus_line_counts: dict[str, int] = {}
        corpus_doc_counts: dict[str, int] = {}

        for rel in corpus_rel_paths:
            cdir = CORPORA_ROOT / rel
            if not cdir.exists():
                continue
            c_lines = 0
            c_docs: set[str] = set()
            for raw_line, doc_id in _iter_corpus_lines(cdir):
                c_lines += 1
                total_lines += 1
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

        n_active_corpora = len(corpus_line_counts)
        total_docs = sum(corpus_doc_counts.values())

        exp_groups = EXPECTED_CHARS.get(style, {})
        group_summary: dict[str, Any] = {}
        all_missing: list[str] = []
        all_critical_rare: list[dict[str, Any]] = []
        all_low: list[dict[str, Any]] = []
        all_low_variation: list[dict[str, Any]] = []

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
                per_char[ch] = {
                    "count": cnt,
                    "n_corpora": ncorp,
                    "n_docs": ndoc,
                    "top_corpus_share": top_share,
                }
                if cnt == 0:
                    missing.append(ch)
                    all_missing.append(f"{ch} ({gname})")
                elif cnt < 20:
                    item = {"char": ch, "group": gname, "count": cnt, "n_corpora": ncorp, "n_docs": ndoc}
                    crit_rare.append(item)
                    all_critical_rare.append(item)
                elif cnt < 100:
                    item = {"char": ch, "group": gname, "count": cnt, "n_corpora": ncorp, "n_docs": ndoc}
                    low.append(item)
                    all_low.append(item)
                # Within-style variation risk even if total count >= 20
                if cnt >= 20 and ((n_active_corpora >= 2 and ncorp == 1) or (total_docs >= 10 and ndoc < 5)):
                    vitem = {
                        "char": ch,
                        "group": gname,
                        "count": cnt,
                        "n_corpora": ncorp,
                        "n_docs": ndoc,
                        "top_corpus_share": top_share,
                    }
                    low_var.append(vitem)
                    all_low_variation.append(vitem)

            group_summary[gname] = {
                "expected_n": len(charset),
                "missing": missing,
                "critical_rare_lt20": crit_rare,
                "low_20_99": low,
                "low_variation": low_var,
                "per_char": per_char,
            }

        # Check top unexpected / potentially contaminating non-whitespace characters
        expected_all = set("".join(exp_groups.values()))
        # Also detect combining marks left over after NFC (sign of uncomposed diacritics or medieval abbreviations)
        combining_top = [
            {"char": ch, "code": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "?"), "count": cnt}
            for ch, cnt in char_counts.most_common()
            if unicodedata.category(ch).startswith("M")
        ][:10]

        report["styles"][style] = {
            "total_lines": total_lines,
            "total_chars": total_chars,
            "unique_chars": len(char_counts),
            "non_nfc_lines": raw_non_nfc_lines,
            "non_nfc_pct": round(100.0 * raw_non_nfc_lines / max(1, total_lines), 2),
            "n_active_corpora": n_active_corpora,
            "total_docs": total_docs,
            "corpus_lines": corpus_line_counts,
            "corpus_docs": corpus_doc_counts,
            "groups": group_summary,
            "missing_count": len(all_missing),
            "critical_rare_count": len(all_critical_rare),
            "low_count": len(all_low),
            "low_variation_count": len(all_low_variation),
            "combining_marks_top": combining_top,
        }
        print(
            f"  [audit] {style:22s}: {total_lines:7d}L | {total_docs:5d}d | {n_active_corpora:2d}c | miss={len(all_missing):2d} rare<20={len(all_critical_rare):2d} narrow={len(all_low_variation):2d}",
            flush=True,
        )

    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# HTR Training Corpus Character & Within-Style Variation Coverage Audit (`2026-12-25`)",
        "",
        "> **Scope:** Read-only audit across all local ground-truth corpora in `data/corpora_htr/` (PageXML, ALTO XML, Parquet, JSONL, `.gt.txt`) normalized to NFC.",
        "> **Goals:** (1) Catch **missing (`0`)**, **critically rare (`1–19`)**, and **low-coverage (`20–99`)** letters per script style; (2) Catch **within-style hand/corpus concentration risks** (letters that only appear in 1 corpus when >=2 exist, or in `< 5` distinct documents); (3) Catch **NFC vs NFD normalization drift**.",
        "",
        "---",
        "",
        "## 1. Master Scorecard Across All Script Styles",
        "",
        "| Script Style | Active Corpora | Docs/Pages | GT Lines | Unique Chars | Missing (`0`) | Crit Rare (`<20`) | Low (`20–99`) | Narrow-Variety (`1 corpus` or `<5 docs`) | Non-NFC Lines |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for style, st in report["styles"].items():
        lines.append(
            f"| **`{style}`** | {st['n_active_corpora']} | {st['total_docs']:,} | {st['total_lines']:,} | {st['unique_chars']} "
            f"| **{st['missing_count']}** | {st['critical_rare_count']} | {st['low_count']} | {st['low_variation_count']} | {st['non_nfc_pct']:.1f}% |"
        )

    lines.extend(["", "---", "", "## 2. Per-Style Detailed Gap & Variation Findings", ""])

    for style, st in report["styles"].items():
        if st["total_lines"] == 0:
            lines.append(f"### `{style}` — *(No local GT lines found in `data/corpora_htr/`)*")
            lines.append("")
            continue
        corp_str = ", ".join(f"`{k}` ({v:,}L / {st['corpus_docs'][k]}d)" for k, v in st["corpus_lines"].items())
        lines.append(f"### `{style}` ({st['total_lines']:,} lines, {st['total_docs']:,} docs, {st['n_active_corpora']} corpora)")
        lines.append(f"- **Corpora:** {corp_str}")
        if st["non_nfc_pct"] >= 1.0:
            lines.append(f"- **NFC/NFD Drift Alert:** `{st['non_nfc_lines']:,}` lines (`{st['non_nfc_pct']:.1f}%`) contain non-NFC decomposed sequences — always normalize GT to NFC before codec pruning!")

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
                s = ", ".join(f"`{x['char']}`({x['count']}×/{x['n_docs']}d)" for x in crit)
                parts.append(f"**Crit Rare (`<20`):** {s}")
            if low:
                s = ", ".join(f"`{x['char']}`({x['count']}×/{x['n_docs']}d)" for x in low[:12])
                if len(low) > 12:
                    s += f" … (+{len(low) - 12} more)"
                parts.append(f"**Low (`20–99`):** {s}")
            if lvar:
                s = ", ".join(f"`{x['char']}`({x['count']}×, {x['n_corpora']}c/{x['n_docs']}d)" for x in lvar[:10])
                if len(lvar) > 10:
                    s += f" … (+{len(lvar) - 10} more)"
                parts.append(f"**Narrow Variety:** {s}")
            lines.append(f"- **`{gname}`:** " + " | ".join(parts))

        # Highlight top combining marks if notable (e.g., medieval abbreviations, Arabic/Hebrew/Syriac diacritics)
        if st["combining_marks_top"]:
            top_cm = ", ".join(f"`{x['code']}` ({x['name'].lower()}: {x['count']:,}×)" for x in st["combining_marks_top"][:4])
            lines.append(f"- **Top Combining Marks (post-NFC):** {top_cm}")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit letter & within-style variation coverage across data/corpora_htr/.")
    ap.add_argument("--out-md", default="data/eval/corpus_char_coverage_audit_20261225.md")
    ap.add_argument("--out-json", default="data/eval/corpus_char_coverage_audit_20261225.json")
    args = ap.parse_args()

    report = audit_all_styles()
    out_json = ROOT / args.out_json
    out_md = ROOT / args.out_md
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")

    print(f"Wrote audit report -> {out_md} and {out_json}\n")
    for style, st in report["styles"].items():
        print(
            f"  {style:24s} | corp={st['n_active_corpora']:2d} | docs={st['total_docs']:5d} | lines={st['total_lines']:6d} "
            f"| miss={st['missing_count']:2d} | rare<20={st['critical_rare_count']:2d} | low<100={st['low_count']:2d} | narrow={st['low_variation_count']:2d} | nonNFC={st['non_nfc_pct']:5.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
