"""Automated PGP Ground-Truth Fragment OCR Preprocessing Benchmark.

Leverages thousands of already-transcribed Cairo Genizah fragments in `data/corpora/pgp/` that have
BOTH a human paleographic transcription (`*_transcription.txt`) AND a live CUDL/Bodleian IIIF scan URL.
Measures real Character Error Rate (CER), Word Error Rate (WER), and Rasm-CER (dotless skeleton error rate)
across physically principled preprocessing recipes so preprocessing choices are evidence-driven, not guesswork.
"""

from __future__ import annotations

import csv
import json
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from rediscover.domains.arabic_premodern.judeo_arabic import (
    is_hebrew_script,
    is_likely_translation_text,
    judeo_arabic_to_rasm,
    normalize_judeo_arabic,
)
from rediscover.domains.arabic_premodern.rasm import normalize_arabic, to_rasm
from rediscover.ocr.adapters.kraken_wsl import resolve_kraken_model, transcribe_page_kraken_wsl
from rediscover.ocr.iiif import fetch_iiif_folios
from rediscover.ocr.preprocess import PREPROCESS_RECIPES, apply_preprocess_recipe


def _clean_gt_text(raw: str, script: str = "hebrew") -> str:
    """Strip PGP editorial brackets/line-numbers/headers so CER measures true paleographic accuracy."""
    # Remove editorial headings like 'recto', 'verso', line numbers, brackets
    txt = re.sub(r"(?im)^\s*(?:recto|verso|margin|right|left|address|column\s*\w*)[:\s]*$", " ", raw)
    txt = re.sub(r"[\[\]{}()<>|/\\•·.,;:!?\"'0-9\-_=+~*]+", " ", txt)
    if script == "hebrew":
        toks = [normalize_judeo_arabic(t) for t in re.findall(r"[\u0590-\u05FF]+", txt)]
    else:
        toks = [normalize_arabic(t) for t in re.findall(r"[\u0621-\u064A\u0671\u064B-\u065F]+", txt)]
    return " ".join(t for t in toks if t)


def _to_rasm_stream(text: str) -> str:
    """Convert Arabic or Hebrew-script Judaeo-Arabic text into a dotless rasm skeleton sequence."""
    out: list[str] = []
    for tok in text.split():
        rk = judeo_arabic_to_rasm(tok, min_len=2) if is_hebrew_script(tok) else to_rasm(tok, min_len=2)
        if rk:
            out.append(rk)
    return " ".join(out)


def compute_ocr_metrics(hypothesis: str, reference: str, script: str = "hebrew") -> dict[str, Any]:
    """Compute CER, WER, Rasm-CER (dotless skeleton error rate), and word-recall ratio."""
    ref_clean = _clean_gt_text(reference, script=script)
    hyp_clean = _clean_gt_text(hypothesis, script=script)

    ref_chars = max(1, len(ref_clean))
    cer = round(Levenshtein.distance(hyp_clean, ref_clean) / ref_chars, 4)

    ref_words = ref_clean.split()
    hyp_words = hyp_clean.split()
    wer = round(Levenshtein.distance(hyp_words, ref_words) / max(1, len(ref_words)), 4)

    ref_rasm = _to_rasm_stream(ref_clean)
    hyp_rasm = _to_rasm_stream(hyp_clean)
    rasm_cer = round(Levenshtein.distance(hyp_rasm, ref_rasm) / max(1, len(ref_rasm)), 4) if ref_rasm else 1.0

    # Bag-of-rasm overlap (crucial for Rediscover's cross-manuscript term matching!)
    ref_rset = {w for w in ref_rasm.split() if len(w) >= 4}
    hyp_rset = {w for w in hyp_rasm.split() if len(w) >= 4}
    rasm_recall = round(len(ref_rset & hyp_rset) / max(1, len(ref_rset)), 4) if ref_rset else 0.0

    return {
        "cer": cer,
        "wer": wer,
        "rasm_cer": rasm_cer,
        "rasm_token_recall": rasm_recall,
        "hyp_words": len(hyp_words),
        "ref_words": len(ref_words),
        "yield_ratio": round(len(hyp_words) / max(1, len(ref_words)), 3),
    }


def sample_pgp_ground_truth_fragments(
    data_root: Path,
    limit: int = 10,
    script: str = "any",  # any | arabic | hebrew
    min_chars: int = 120,
    max_chars: int = 1800,
) -> list[dict[str, Any]]:
    """Sample PGP Cairo Genizah fragments that have BOTH a human transcription AND a live IIIF URL."""
    pgp_dir = data_root / "corpora" / "pgp"
    csv_path = pgp_dir / "documents.csv"
    zip_path = pgp_dir / "pgp-text-main.zip"
    if not csv_path.exists() or not zip_path.exists():
        raise FileNotFoundError(f"PGP data not found in {pgp_dir}. Run `rediscover expand genizah` first.")

    # Index genuine primary transcriptions from zip
    transc_by_pid: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            low = name.lower()
            if not low.endswith(".txt") or "transcription" not in low or "translation" in low:
                continue
            parts = name.split("/")
            if len(parts) < 4:
                continue
            pid = parts[-2]
            txt = zf.read(name).decode("utf-8", errors="replace").strip()
            if len(txt) < min_chars or len(txt) > max_chars or is_likely_translation_text(txt):
                continue
            if pid not in transc_by_pid or len(txt) > len(transc_by_pid[pid]):
                transc_by_pid[pid] = txt

    candidates: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            pid = (r.get("pgpid") or "").strip()
            if pid not in transc_by_pid:
                continue
            iiif_raw = (r.get("iiif_urls") or "").strip()
            iiif_url = next(
                (u.strip() for u in iiif_raw.replace(";", ",").split(",") if u.strip().startswith("http")),
                "",
            )
            if not iiif_url:
                continue
            txt = transc_by_pid[pid]
            heb_cnt = len(re.findall(r"[\u05D0-\u05EA]", txt))
            ar_cnt = len(re.findall(r"[\u0621-\u064A]", txt))
            detected_script = "arabic" if ar_cnt > heb_cnt else "hebrew"
            if script != "any" and detected_script != script:
                continue
            candidates.append(
                {
                    "pgpid": pid,
                    "shelfmark": (r.get("shelfmark") or f"PGPID_{pid}").strip(),
                    "languages": (r.get("languages_primary") or "").strip(),
                    "doc_type": (r.get("type") or "").strip(),
                    "script": detected_script,
                    "iiif_url": iiif_url,
                    "ground_truth": txt,
                    "gt_len": len(txt),
                }
            )

    # Sort deterministically by medium-length fragments (best single-page recto matches!)
    candidates.sort(key=lambda c: (abs(c["gt_len"] - 550), c["pgpid"]))
    return candidates[:limit]


def run_ocr_preprocessing_benchmark(
    data_root: Path,
    eval_dir: Path,
    limit: int = 8,
    script: str = "any",
    recipes: tuple[str, ...] = PREPROCESS_RECIPES,
    iiif_width: int = 2600,
    kraken_preset: str | None = None,
) -> dict[str, Any]:
    """Download IIIF scans for transcribed PGP fragments, run Kraken across preprocessing recipes, and score CER/WER/Rasm-CER."""
    samples = sample_pgp_ground_truth_fragments(data_root, limit=limit, script=script)
    cache_dir = data_root / "scans" / "_ocr_benchmark"
    cache_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    per_fragment: list[dict[str, Any]] = []
    agg: dict[str, list[dict[str, Any]]] = {r: [] for r in recipes}

    for item in samples:
        pid = item["pgpid"]
        frag_dir = cache_dir / f"pgp_{pid}"
        try:
            existing = sorted(p for p in frag_dir.glob("*.jpg") if p.is_file()) if frag_dir.exists() else []
            if not existing:
                info = fetch_iiif_folios(
                    manifest_url=item["iiif_url"],
                    out_dir=frag_dir,
                    start_page=1,
                    max_pages=1,
                    width=iiif_width,
                )
                existing = [Path(p) for p in info.get("downloaded_files") or []]
            if not existing:
                continue
            img_path = existing[0]
        except Exception as exc:
            per_fragment.append({"pgpid": pid, "shelfmark": item["shelfmark"], "error": f"IIIF fetch failed: {exc}"})
            continue

        kinfo = resolve_kraken_model(
            preset=kraken_preset,
            languages=item["languages"],
            script_guess=item["script"],
            title=item["shelfmark"],
        )
        frag_rec: dict[str, Any] = {
            "pgpid": pid,
            "shelfmark": item["shelfmark"],
            "script": item["script"],
            "kraken_model": kinfo["id"],
            "image_path": str(img_path),
            "recipes": {},
        }
        with tempfile.TemporaryDirectory() as td:
            for rec in recipes:
                out_png = Path(td) / f"{rec}.png"
                try:
                    prep = apply_preprocess_recipe(img_path, out_png, recipe=rec)
                    page = transcribe_page_kraken_wsl(
                        image_path=prep.image_path,
                        page_num=1,
                        model_path=kinfo["path"],
                        rtl=True,
                    )
                    m = compute_ocr_metrics(page.text, item["ground_truth"], script=item["script"])
                    m["confidence"] = page.confidence
                    m["lines"] = len(page.lines)
                    frag_rec["recipes"][rec] = m
                    agg[rec].append(m)
                except Exception as exc:
                    frag_rec["recipes"][rec] = {"error": str(exc)}
        per_fragment.append(frag_rec)

    summary_by_recipe: dict[str, dict[str, Any]] = {}
    for rec, rows in agg.items():
        if not rows:
            summary_by_recipe[rec] = {"n": 0}
            continue
        n = len(rows)
        summary_by_recipe[rec] = {
            "n": n,
            "mean_cer": round(sum(r["cer"] for r in rows) / n, 4),
            "mean_wer": round(sum(r["wer"] for r in rows) / n, 4),
            "mean_rasm_cer": round(sum(r["rasm_cer"] for r in rows) / n, 4),
            "mean_rasm_recall": round(sum(r["rasm_token_recall"] for r in rows) / n, 4),
            "mean_yield_ratio": round(sum(r["yield_ratio"] for r in rows) / n, 3),
            "mean_confidence": round(sum(r["confidence"] for r in rows) / n, 4),
        }

    ranked = sorted(
        [(r, s) for r, s in summary_by_recipe.items() if s.get("n", 0) > 0],
        key=lambda kv: (kv[1]["mean_rasm_cer"], kv[1]["mean_cer"]),
    )
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "fragments_tested": len([f for f in per_fragment if "recipes" in f]),
        "script_filter": script,
        "iiif_width": iiif_width,
        "best_recipe": ranked[0][0] if ranked else None,
        "summary_by_recipe": summary_by_recipe,
        "fragments": per_fragment,
    }

    (eval_dir / "ocr_bench_latest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Rediscover — PGP Ground-Truth Fragment OCR Preprocessing Benchmark",
        f"- **Evaluated (UTC):** {report['evaluated_at']}",
        f"- **Fragments tested:** {report['fragments_tested']} (`script={script}`, IIIF width={iiif_width}px)",
        f"- **Winner (lowest Rasm-CER / CER):** `{report['best_recipe']}`",
        "",
        "| Recipe | N | Mean CER ↓ | Mean Rasm-CER ↓ | Mean WER ↓ | Rasm Token Recall ↑ | Yield Ratio | Mean CTC Conf |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec, s in ranked:
        md_lines.append(
            f"| `{rec}` | {s['n']} | {s['mean_cer']:.3f} | {s['mean_rasm_cer']:.3f} | "
            f"{s['mean_wer']:.3f} | {s['mean_rasm_recall']:.3f} | {s['mean_yield_ratio']:.2f} | {s['mean_confidence']:.3f} |"
        )
    (eval_dir / "ocr_bench_latest.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report
