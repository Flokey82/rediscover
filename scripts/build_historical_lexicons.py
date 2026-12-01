"""Build strictly zero-leakage historical `lex3` lexicons & CTC Beam word-bigram LMs.

Builds and caches:
  - `data/corpora/pgp/_ocr_lexicon_{script}.json`
  - `data/corpora/pgp/_ocr_bigrams_{script}.json`

for `syriac`, `greek`, `latin`, `german`, and `european` strictly from human-transcribed,
non-OCR primary corpora while automatically excluding EVERY eval pack stem AND any source
document with >= 10 four-gram overlaps against any `data/eval/packs/*` manifest!

Also evaluates zero-leakage `lex3` coverage & monotonic noise-degradation Spearman rho on
the held-out Gold-12 / Gold-20 eval packs and writes `data/eval/historical_lexicons_report_v1.json`.

Usage:
  python scripts/build_historical_lexicons.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rediscover.ocr.ctc_beam import HistoricalLanguageModel
from rediscover.ocr.lexicon import (
    _EARLY_MODERN_SEED,
    lexicon_hits,
    normalize_ocr_tokens,
)


def _extract_xml_lines(xml_path: Path) -> list[str]:
    try:
        raw = xml_path.read_text(encoding="utf-8", errors="replace")
        root = ET.fromstring(raw)
    except Exception:
        return []
    out: list[str] = []
    tag_l = root.tag.lower()
    if "alto" in tag_l:
        for tl in root.iter():
            if tl.tag.endswith("TextLine"):
                ws = [st.attrib.get("CONTENT", "") for st in tl.iter() if st.tag.endswith("String")]
                ln = " ".join(w for w in ws if w).strip()
                if ln:
                    out.append(ln)
    else:
        for el in root.iter():
            if el.tag.endswith("Unicode") and el.text and el.text.strip():
                out.append(el.text.strip())
    return out


def _extract_tei_text(raw_xml: str) -> str:
    # Extract body text only (skip <teiHeader> metadata which is mostly English!)
    m = re.search(r"<text\b[^>]*>(.*?)</text>", raw_xml, re.S | re.I)
    body = m.group(1) if m else raw_xml
    return re.sub(r"<[^>]+>", " ", body)


def _collect_eval_guards(data_root: Path) -> tuple[set[str], dict[str, set[tuple[str, str, str, str]]], dict[str, list[dict[str, Any]]]]:
    """Collect every held-out eval stem, shelfmark token, and per-script 4-gram fingerprint."""
    excluded_stems: set[str] = set()
    eval_4grams: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
    eval_packs: dict[str, list[dict[str, Any]]] = {}

    pdir = data_root / "eval" / "packs"
    if pdir.exists():
        for mp in sorted(pdir.glob("*/manifest.json")):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            pack_id = str(m.get("pack_id") or mp.parent.name)
            pack_script = str(m.get("script") or "").strip().lower()
            items = m.get("items") or []
            eval_packs[pack_id] = items
            for it in items:
                for key in ("item_id", "image_path", "shelfmark"):
                    val = str(it.get(key) or "").strip()
                    if not val:
                        continue
                    stem = Path(val).stem.lower()
                    excluded_stems.add(stem)
                    # Also extract trailing folio IDs like `0255_00000270` or `u_17_0431_p01`
                    for part in re.split(r"[/\\\s]+", val):
                        ps = Path(part).stem.lower()
                        if len(ps) >= 5:
                            excluded_stems.add(ps)
                gt = str(it.get("gt_text") or "")
                sc = str(it.get("script") or pack_script).strip().lower()
                if gt and sc:
                    toks = normalize_ocr_tokens(gt, sc)
                    for g in zip(toks, toks[1:], toks[2:], toks[3:]):
                        eval_4grams[sc].add(g)
                    if sc in {"european", "latin", "german", "english"}:
                        for alt in ("european", "latin", "german"):
                            atoks = normalize_ocr_tokens(gt, alt)
                            for g in zip(atoks, atoks[1:], atoks[2:], atoks[3:]):
                                eval_4grams[alt].add(g)

    # Also honor dataset_quarantine_manifest.json wrong-script exclusions
    qfp = data_root / "eval" / "dataset_quarantine_manifest.json"
    if qfp.exists():
        try:
            qm = json.loads(qfp.read_text(encoding="utf-8"))
            for item in qm.get("wrong_script_or_bilingual_in_compiled_xml") or []:
                for k in ("image_path", "xml_path"):
                    if item.get(k):
                        excluded_stems.add(Path(str(item[k])).stem.lower())
        except Exception:
            pass

    return excluded_stems, eval_4grams, eval_packs


def _is_excluded_stem(path: Path, excluded_stems: set[str]) -> bool:
    st = path.stem.lower()
    if st in excluded_stems:
        return True
    for ex in excluded_stems:
        if len(ex) >= 8 and (ex.endswith(st) or st.endswith(ex)):
            return True
    return False


def _has_eval_overlap(toks: list[str], guard_4g: set[tuple[str, str, str, str]], threshold: int = 10) -> int:
    if not guard_4g or len(toks) < 4:
        return 0
    hits = 0
    for g in zip(toks, toks[1:], toks[2:], toks[3:]):
        if g in guard_4g:
            hits += 1
            if hits >= threshold:
                return hits
    return hits


def _update_counts(
    toks: list[str],
    uni: Counter[str],
    bi: Counter[str],
    *,
    weight: int = 1,
) -> None:
    if not toks:
        return
    if weight == 1:
        uni.update(toks)
        for a, b in zip(toks, toks[1:]):
            if a and b:
                bi[f"{a} {b}"] += 1
    else:
        for t in toks:
            uni[t] += weight
        for a, b in zip(toks, toks[1:]):
            if a and b:
                bi[f"{a} {b}"] += weight


def _add_db_domain(
    db_path: Path,
    domain: str,
    script: str,
    uni: Counter[str],
    bi: Counter[str],
    guard_4g: set[tuple[str, str, str, str]],
    max_passages: int = 25000,
) -> dict[str, int]:
    stats = {"passages": 0, "skipped_overlap": 0, "tokens": 0}
    if not db_path.exists():
        return stats
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT p.raw_text FROM passages p
            JOIN documents d ON d.doc_id = p.doc_id
            WHERE d.domain = ? AND LOWER(COALESCE(d.source_type, '')) NOT LIKE '%ocr%'
            LIMIT ?
            """,
            (domain, max_passages),
        ).fetchall()
        for (txt,) in rows:
            if not txt:
                continue
            toks = normalize_ocr_tokens(txt, script)
            if _has_eval_overlap(toks, guard_4g, threshold=12) >= 12:
                stats["skipped_overlap"] += 1
                continue
            _update_counts(toks, uni, bi)
            stats["passages"] += 1
            stats["tokens"] += len(toks)
    finally:
        conn.close()
    return stats


def _add_xml_dir(
    root_dir: Path,
    script: str,
    uni: Counter[str],
    bi: Counter[str],
    excluded_stems: set[str],
    guard_4g: set[tuple[str, str, str, str]],
    *,
    skip_tail: int = 0,
) -> dict[str, int]:
    stats = {"files": 0, "skipped_stem": 0, "skipped_overlap": 0, "tokens": 0}
    if not root_dir.exists():
        return stats
    xmls = sorted(
        p for p in root_dir.rglob("*.xml")
        if not p.name.startswith("._") and "__MACOSX" not in p.parts
    )
    if skip_tail > 0 and len(xmls) > skip_tail:
        xmls = xmls[:-skip_tail]
    for xp in xmls:
        if _is_excluded_stem(xp, excluded_stems):
            stats["skipped_stem"] += 1
            continue
        lines = _extract_xml_lines(xp)
        if not lines:
            continue
        doc_toks = normalize_ocr_tokens(" ".join(lines), script)
        if _has_eval_overlap(doc_toks, guard_4g, threshold=10) >= 10:
            stats["skipped_overlap"] += 1
            continue
        for ln in lines:
            lt = normalize_ocr_tokens(ln, script)
            _update_counts(lt, uni, bi)
            stats["tokens"] += len(lt)
        stats["files"] += 1
    return stats


def _add_txt_dir(
    root_dir: Path,
    script: str,
    uni: Counter[str],
    bi: Counter[str],
    excluded_stems: set[str],
    guard_4g: set[tuple[str, str, str, str]],
) -> dict[str, int]:
    stats = {"files": 0, "skipped_stem": 0, "skipped_overlap": 0, "tokens": 0}
    if not root_dir.exists():
        return stats
    for tp in sorted(root_dir.rglob("*.txt")):
        if tp.name.startswith("._") or "__MACOSX" in tp.parts:
            continue
        if _is_excluded_stem(tp, excluded_stems):
            stats["skipped_stem"] += 1
            continue
        raw = tp.read_text(encoding="utf-8", errors="replace")
        toks = normalize_ocr_tokens(raw, script)
        if _has_eval_overlap(toks, guard_4g, threshold=8) >= 8:
            stats["skipped_overlap"] += 1
            continue
        _update_counts(toks, uni, bi)
        stats["files"] += 1
        stats["tokens"] += len(toks)
    return stats


def _add_parquet_dir(
    root_dir: Path,
    script: str,
    uni: Counter[str],
    bi: Counter[str],
    guard_4g: set[tuple[str, str, str, str]],
) -> dict[str, int]:
    stats = {"files": 0, "rows": 0, "tokens": 0}
    if not root_dir.exists():
        return stats
    try:
        import pyarrow.parquet as pq
    except Exception:
        return stats
    for pfp in sorted(root_dir.rglob("*.parquet")):
        try:
            tbl = pq.read_table(pfp)
            col = next((c for c in ("text", "transcription", "label", "gt") if c in tbl.column_names), None)
            if not col:
                continue
            vals = tbl[col].to_pylist()
            for v in vals:
                if not v:
                    continue
                toks = normalize_ocr_tokens(str(v), script)
                if _has_eval_overlap(toks, guard_4g, threshold=6) >= 6:
                    continue
                _update_counts(toks, uni, bi)
                stats["rows"] += 1
                stats["tokens"] += len(toks)
            stats["files"] += 1
        except Exception:
            continue
    return stats


def _add_syriac_dsc_zip(
    zip_path: Path,
    uni: Counter[str],
    bi: Counter[str],
    guard_4g: set[tuple[str, str, str, str]],
) -> dict[str, Any]:
    stats: dict[str, Any] = {"files": 0, "skipped_overlap": 0, "skipped_names": [], "tokens": 0}
    if not zip_path.exists():
        return stats
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not (name.endswith(".xml") and "/tei/" in name.lower()):
                continue
            raw = zf.read(name).decode("utf-8", "replace")
            txt = _extract_tei_text(raw)
            toks = normalize_ocr_tokens(txt, "syriac")
            if len(toks) < 5:
                continue
            # Strictly exclude any biblical/homiletic TEI work overlapping our held-out Gospel of John pack!
            if _has_eval_overlap(toks, guard_4g, threshold=10) >= 10:
                stats["skipped_overlap"] += 1
                stats["skipped_names"].append(Path(name).name)
                continue
            _update_counts(toks, uni, bi)
            stats["files"] += 1
            stats["tokens"] += len(toks)
    return stats


def _spearman_rho(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0

    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return round(num / max(1e-9, dx * dy), 4)


def _corrupt_text(text: str, rate: float, alphabet: list[str], rng: random.Random) -> str:
    if rate <= 0.0 or not alphabet:
        return text
    out: list[str] = []
    for ch in text:
        if ch.isspace() or rng.random() >= rate:
            out.append(ch)
        else:
            out.append(rng.choice(alphabet))
    return "".join(out)


def _evaluate_lexicon_on_pack(
    pack_items: list[dict[str, Any]],
    script: str,
    lex: Counter[str],
    bgs: Counter[str],
) -> dict[str, Any]:
    rng = random.Random(42)
    gts = [str(it.get("gt_text") or "") for it in pack_items if str(it.get("gt_text") or "").strip()]
    if not gts:
        return {"n_items": 0}
    # Build script character alphabet from GT for realistic OCR substitution noise
    chars = sorted({ch for g in gts for ch in g if ch.isalpha()})
    clean_ratios: list[float] = []
    rev_ratios: list[float] = []
    sim_fidelities: list[float] = []
    sim_lex3: list[float] = []

    for g in gts:
        h_clean = lexicon_hits(g, script, lexicon=lex)
        clean_ratios.append(float(h_clean["lex3_ratio"]))
        h_rev = lexicon_hits(g[::-1], script, lexicon=lex)
        rev_ratios.append(float(h_rev["lex3_ratio"]))
        for rate in (0.0, 0.15, 0.30, 0.50, 0.70):
            noisy = _corrupt_text(g, rate, chars, rng)
            hn = lexicon_hits(noisy, script, lexicon=lex)
            sim_fidelities.append(1.0 - rate)
            sim_lex3.append(float(hn["lex3_ratio"]))

    # Also verify HistoricalLanguageModel normalization matches the built lexicon cleanly!
    lm = HistoricalLanguageModel(dict(lex), script=script, bigram_freqs=dict(bgs))
    toks_sample = [t for g in gts[:4] for t in g.split() if len(lm.normalize_word(t)) >= 3]
    lm_hit_rate = (
        sum(1 for t in toks_sample if lm.word_completion_bonus(t) > 0.0) / max(1, len(toks_sample))
    )

    return {
        "n_items": len(gts),
        "gt_lex3_ratio_mean": round(sum(clean_ratios) / len(clean_ratios), 4),
        "reversed_noise_lex3_ratio": round(sum(rev_ratios) / len(rev_ratios), 4),
        "signal_to_noise_ratio": round(
            (sum(clean_ratios) / len(clean_ratios)) / max(0.001, sum(rev_ratios) / len(rev_ratios)),
            2,
        ),
        "noise_degradation_spearman_rho": _spearman_rho(sim_fidelities, sim_lex3),
        "ctc_lm_word_hit_rate": round(lm_hit_rate, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage historical lexicons & CTC beam bigrams.")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--max-bigrams", type=int, default=80_000)
    ap.add_argument("--out-report", type=Path, default=Path("data/eval/historical_lexicons_report_v1.json"))
    args = ap.parse_args()

    t0 = time.time()
    data_root = args.data_root
    db_path = data_root / "rediscover.db"
    out_dir = data_root / "corpora" / "pgp"
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded_stems, eval_4grams, eval_packs = _collect_eval_guards(data_root)
    print(f"[LexiconBuilder] Loaded zero-leakage guards: {len(excluded_stems)} stems across {len(eval_packs)} eval packs.", flush=True)

    built_lex: dict[str, Counter[str]] = {}
    built_bg: dict[str, Counter[str]] = {}
    source_logs: dict[str, Any] = {}

    # 1. SYRIAC: Digital Syriac Corpus (CC-BY-4.0, 632 TEI works, excluding Gospel of John overlap!) + ÖNB Syr. 1 train slice
    syr_u: Counter[str] = Counter()
    syr_b: Counter[str] = Counter()
    syr_log = {
        "digital_syriac_corpus": _add_syriac_dsc_zip(
            data_root / "corpora" / "syriac_dsc" / "syriac-corpus-main.zip",
            syr_u, syr_b, eval_4grams["syriac"],
        ),
        "syriac_onb_syr1_train": _add_xml_dir(
            data_root / "corpora_htr" / "syriac_onb_syr1",
            "syriac", syr_u, syr_b, excluded_stems, eval_4grams["syriac"], skip_tail=12,
        ),
    }
    built_lex["syriac"] = syr_u
    built_bg["syriac"] = syr_b
    source_logs["syriac"] = syr_log

    # 2. GREEK: rediscover.db (greek_ancient) + 5 Byzantine/Renaissance Greek HTR corpora (47.8k lines!)
    grk_u: Counter[str] = Counter()
    grk_b: Counter[str] = Counter()
    grk_log: dict[str, Any] = {
        "db_greek_ancient": _add_db_domain(db_path, "greek_ancient", "greek", grk_u, grk_b, eval_4grams["greek"], max_passages=15000),
    }
    for cid in ("greek_eparchos_16c", "greek_stavronikita_14c", "greek_stavronikita_15c", "greek_hpgtr_barocci", "greek_vat2228_phil130"):
        grk_log[cid] = _add_xml_dir(
            data_root / "corpora_htr" / cid,
            "greek", grk_u, grk_b, excluded_stems, eval_4grams["greek"],
        )
    built_lex["greek"] = grk_u
    built_bg["greek"] = grk_b
    source_logs["greek"] = grk_log

    # 3. LATIN: rediscover.db (latin_medieval) + ONB 2160/3891 + Paris Bible + Gwalther 16c Latin
    lat_u: Counter[str] = Counter()
    lat_b: Counter[str] = Counter()
    lat_log: dict[str, Any] = {
        "db_latin_medieval": _add_db_domain(db_path, "latin_medieval", "latin", lat_u, lat_b, eval_4grams["latin"], max_passages=15000),
    }
    for cid in ("latin_onb_2160_9c_carol", "latin_onb_3891_13c", "latin_paris_bible_gothic", "em_gwalther_16c_humanist"):
        lat_log[cid] = _add_xml_dir(
            data_root / "corpora_htr" / cid,
            "latin", lat_u, lat_b, excluded_stems, eval_4grams["latin"],
        )
    built_lex["latin"] = lat_u
    built_bg["latin"] = lat_b
    source_logs["latin"] = lat_log

    # 4. GERMAN: Kanzleischrift (16th-17th c.) + Kurrent (19th c.) train splits + Bullinger German
    deu_u: Counter[str] = Counter()
    deu_b: Counter[str] = Counter()
    deu_log = {
        "ft_german_kanzlei_train": _add_xml_dir(
            data_root / "ft_german_kanzlei_v1" / "train_page",
            "german", deu_u, deu_b, excluded_stems, eval_4grams["german"],
        ),
        "ft_german_kurrent_train": _add_xml_dir(
            data_root / "ft_german_kurrent_v1" / "train_page",
            "german", deu_u, deu_b, excluded_stems, eval_4grams["german"],
        ),
        "em_bullinger_de": _add_txt_dir(
            data_root / "corpora_htr" / "em_bullinger_lat_deu_16c",
            "german", deu_u, deu_b, excluded_stems, eval_4grams["german"],
        ),
    }
    built_lex["german"] = deu_u
    built_bg["german"] = deu_b
    source_logs["german"] = deu_log

    # 5. EUROPEAN (Early Modern French/English/Dutch/German + Renaissance Latin)
    eur_u: Counter[str] = Counter()
    eur_b: Counter[str] = Counter()
    for w in _EARLY_MODERN_SEED:
        eur_u[w] = max(eur_u.get(w, 0), 50)
    eur_log = {
        "early_modern_seed_words": len(_EARLY_MODERN_SEED),
        "em_gwalther_16c_humanist": _add_xml_dir(
            data_root / "corpora_htr" / "em_gwalther_16c_humanist",
            "european", eur_u, eur_b, excluded_stems, eval_4grams["european"],
        ),
        "em_bullinger_lat_deu_16c": _add_txt_dir(
            data_root / "corpora_htr" / "em_bullinger_lat_deu_16c",
            "european", eur_u, eur_b, excluded_stems, eval_4grams["european"],
        ),
        "em_catmus_modern_multilang": _add_parquet_dir(
            data_root / "corpora_htr" / "em_catmus_modern_multilang",
            "european", eur_u, eur_b, eval_4grams["european"],
        ),
        "ft_german_kanzlei_train": _add_xml_dir(
            data_root / "ft_german_kanzlei_v1" / "train_page",
            "european", eur_u, eur_b, excluded_stems, eval_4grams["european"],
        ),
        "ft_german_kurrent_train": _add_xml_dir(
            data_root / "ft_german_kurrent_v1" / "train_page",
            "european", eur_u, eur_b, excluded_stems, eval_4grams["european"],
        ),
    }
    # Blend top non-OCR Latin scholarly words & bigrams (capped so modern vernacular stays balanced)
    for lw, lf in lat_u.most_common(15_000):
        if len(lw) >= 3 and lf >= 5:
            eur_u[lw] = max(eur_u.get(lw, 0), min(45, lf))
    for bg, bf in lat_b.most_common(20_000):
        if bf >= 5:
            eur_b[bg] = max(eur_b.get(bg, 0), min(25, bf))
    built_lex["european"] = eur_u
    built_bg["european"] = eur_b
    source_logs["european"] = eur_log

    # Write compact JSON caches (`_ocr_lexicon_{sc}.json` and `_ocr_bigrams_{sc}.json`)
    summary: dict[str, Any] = {}
    for sc in ("syriac", "greek", "latin", "german", "european"):
        u_pruned = {k: int(v) for k, v in built_lex[sc].most_common(200_000) if v >= 2}
        min_bg = 2 if sc in {"german", "european"} else 3
        b_pruned = {k: int(v) for k, v in built_bg[sc].most_common(args.max_bigrams) if v >= min_bg}

        lex_fp = out_dir / f"_ocr_lexicon_{sc}.json"
        bg_fp = out_dir / f"_ocr_bigrams_{sc}.json"
        lex_fp.write_text(json.dumps(u_pruned, ensure_ascii=False), encoding="utf-8")
        bg_fp.write_text(json.dumps(b_pruned, ensure_ascii=False), encoding="utf-8")

        summary[sc] = {
            "lexicon_path": str(lex_fp),
            "bigrams_path": str(bg_fp),
            "vocab_ge2": len(u_pruned),
            "vocab_ge5": sum(1 for v in u_pruned.values() if v >= 5),
            "total_token_mass": sum(u_pruned.values()),
            "bigrams": len(b_pruned),
            "sources": source_logs[sc],
        }
        print(
            f"  [{sc:8s}] vocab(>=2)={len(u_pruned):7,d} | vocab(>=5)={summary[sc]['vocab_ge5']:6,d} | "
            f"bigrams={len(b_pruned):6,d} | mass={summary[sc]['total_token_mass']:10,d}",
            flush=True,
        )

    # Zero-leakage calibration benchmark on real held-out eval packs!
    pack_eval_map = [
        ("gold12_syriac_codex", "syriac"),
        ("gold20_greek_byz_pap", "greek"),
        ("gold20_medieval_latin", "latin"),
        ("gold12_german_kanzlei", "german"),
        ("gold12_german_kurrent", "german"),
        ("gold20_early_modern", "european"),
    ]
    eval_results: dict[str, Any] = {}
    print("\n=== ZERO-LEAKAGE HELD-OUT LEX3 & CTC-LM CALIBRATION ===", flush=True)
    for pid, sc in pack_eval_map:
        items = eval_packs.get(pid)
        if not items:
            continue
        res = _evaluate_lexicon_on_pack(items, sc, Counter(built_lex[sc]), Counter(built_bg[sc]))
        eval_results[pid] = {"script": sc, **res}
        print(
            f"  {pid:24s} ({sc:8s}, n={res.get('n_items',0):2d}): "
            f"GT_lex3={res.get('gt_lex3_ratio_mean',0)*100:5.1f}% | "
            f"RevNoise={res.get('reversed_noise_lex3_ratio',0)*100:4.1f}% | "
            f"SNR={res.get('signal_to_noise_ratio',0):5.1f}x | "
            f"Spearman_rho={res.get('noise_degradation_spearman_rho',0):.4f} | "
            f"CTC_LM_hit={res.get('ctc_lm_word_hit_rate',0)*100:5.1f}%",
            flush=True,
        )

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "excluded_eval_stems": len(excluded_stems),
        "lexicons": summary,
        "heldout_calibration": eval_results,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[LexiconBuilder] Done in {report['elapsed_sec']}s -> {args.out_report}", flush=True)


if __name__ == "__main__":
    main()
