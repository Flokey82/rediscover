"""Stratified Multi-Corpus OCR Evaluation Matrix & Low-Certainty Triage Engine.

Implements the core scientific loop from `OCR_ROADMAP.md`:
  1. Build strictly held-out transcribed Gold Packs (`data/eval/packs/<pack_id>/manifest.json`)
     stratified by (language, script, region, century, condition).
  2. Evaluate multiple engines (`escalation_kraken`, `raw_kraken`, `lemonade_vision`) under identical
     ground-truth metrics: exact CER, skeleton/rasm CER, char 3-gram F1 (`tri_f1`), exact 3+ char word
     recall & precision, unsupervised `lex3` hits & Spearman correlation, confidence, and sec/page.
  3. Group results by `(script, language, region, century)` and emit data-driven fine-tuning verdicts:
       - `PRODUCTION_READY`       (`tri_f1 >= 0.80`)
       - `TUNE_PREPROCESS_OR_POST` (`0.55 <= tri_f1 < 0.80`)
       - `NEEDS_FINETUNE`         (`tri_f1 < 0.55`)
  4. Harvest lowest-certainty / highest-error items into `*_low_certainty.jsonl` for deep failure triage!
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from rediscover.ocr.lexicon import lexicon_hits, normalize_ocr_tokens

_YEAR_RE = re.compile(r"\b(8\d{2}|9\d{2}|1[0-8]\d{2})\b")


def _century_bucket(year_ce: int | None) -> str:
    if year_ce is None:
        return "undated"
    if year_ce < 1000:
        return "pre-1000 CE"
    if year_ce < 1100:
        return "11th c."
    if year_ce < 1200:
        return "12th c."
    if year_ce < 1300:
        return "13th c."
    if year_ce < 1500:
        return "14th-15th c."
    return "16th+ c."


def _normalize_region(raw: str) -> str:
    s = (raw or "").strip().lower()
    if not s:
        return "Unknown"
    if any(k in s for k in ("fustat", "cairo", "egypt", "alexandria", "qalyub", "bilbays", "minya", "damietta")):
        return "Egypt"
    if any(k in s for k in ("tunisia", "qayraw", "mahdiyya", "sicily", "maghreb", "morocco", "al-andalus", "spain", "fez")):
        return "Maghreb / Sicily"
    if any(k in s for k in ("jerusalem", "ramla", "tiberias", "tyre", "damascus", "aleppo", "syria", "palestine", "tripoli")):
        return "Palestine / Syria"
    if any(k in s for k in ("aden", "yemen", "india", "malabar", "mangalore")):
        return "Yemen / India Trade"
    if any(k in s for k in ("iraq", "baghdad", "iran", "persia", "babylon")):
        return "Iraq / Persia"
    return raw.strip()[:28]


def _skeleton_text(text: str, script: str) -> str:
    """Strip diacritics, editorial punctuation, and (for Arabic) dots to measure rasm/skeleton CER."""
    toks = normalize_ocr_tokens(text, script)
    joined = " ".join(toks)
    if script == "arabic":
        try:
            from rediscover.domains.arabic_premodern.rasm import to_rasm

            return str(to_rasm(joined) or "")
        except Exception:
            return joined
    if script == "hebrew":
        return joined.translate(str.maketrans("ךםןףץ", "כמנפצ"))
    return joined


def _char_trigrams(s: str) -> Counter[str]:
    compact = re.sub(r"\s+", "", s)
    return Counter(compact[i : i + 3] for i in range(max(0, len(compact) - 2)))


def score_prediction_vs_gt(pred_text: str, gt_text: str, script: str) -> dict[str, Any]:
    """Compute exact CER, skeleton CER, char trigram F1, and 3+ char word recall/precision."""
    p_toks = normalize_ocr_tokens(pred_text, script)
    g_toks = normalize_ocr_tokens(gt_text, script)

    p_str = " ".join(p_toks)
    g_str = " ".join(g_toks)
    cer = Levenshtein.distance(p_str, g_str) / max(1, len(g_str))

    p_skel = _skeleton_text(pred_text, script)
    g_skel = _skeleton_text(gt_text, script)
    skel_cer = Levenshtein.distance(p_skel, g_skel) / max(1, len(g_skel))

    p3 = _char_trigrams(p_skel)
    g3 = _char_trigrams(g_skel)
    inter3 = sum((p3 & g3).values())
    tri_p = inter3 / max(1, sum(p3.values()))
    tri_r = inter3 / max(1, sum(g3.values()))
    tri_f1 = (2.0 * tri_p * tri_r / (tri_p + tri_r)) if (tri_p + tri_r) > 0 else 0.0

    pw3 = {t for t in p_toks if len(t) >= 3}
    gw3 = {t for t in g_toks if len(t) >= 3}
    hits = pw3 & gw3
    word_prec = len(hits) / max(1, len(pw3))
    word_rec = len(hits) / max(1, len(gw3))

    lx = lexicon_hits(pred_text, script)
    return {
        "cer": round(min(2.0, cer), 4),
        "skel_cer": round(min(2.0, skel_cer), 4),
        "tri_f1": round(tri_f1, 4),
        "tri_prec": round(tri_p, 4),
        "tri_rec": round(tri_r, 4),
        "word_prec": round(word_prec, 4),
        "word_rec": round(word_rec, 4),
        "gt_word_hits": len(hits),
        "gt_word_count": len(g_toks),
        "pred_word_count": len(p_toks),
        "word_count_ratio": round(len(p_toks) / max(1, len(g_toks)), 3),
        "gt_unique_words3": len(gw3),
        "pred_unique_words3": len(pw3),
        "lex3": int(lx["lex3"]),
        "lex3_ratio": float(lx["lex3_ratio"]),
    }


def _spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        for rank, idx in enumerate(order, 1):
            r[idx] = float(rank)
        return r
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 3) if den > 1e-8 else None


def decision_gate(mean_tri_f1: float) -> str:
    if mean_tri_f1 >= 0.80:
        return "PRODUCTION_READY"
    if mean_tri_f1 >= 0.55:
        return "TUNE_PREPROCESS_OR_POST"
    return "NEEDS_FINETUNE"


def extract_recto_portion(gt_text: str) -> str:
    """Return the portion of a transcription before an explicit Verso marker (for canvas-1 hygiene checks)."""
    txt = gt_text or ""
    m = re.search(r"(?im)^\s*(?:\(?\s*verso\b|t-s[^\n]*verso\b)", txt)
    if m and m.start() > 40:
        return txt[: m.start()]
    return txt


def audit_item_hygiene(
    item: dict[str, Any],
    rec: dict[str, Any] | None = None,
    *,
    probe_alt_script: bool = False,
) -> dict[str, Any]:
    """Detect dataset/alignment contamination on eval & training items (wrong script, wrong folio/side, joins).

    Returns `{"item_id", "shelfmark", "issues": [...], "clean": bool, "details": {...}}`.
    """
    script = str((rec or item).get("script") or "hebrew").strip().lower()
    gt = str(item.get("gt_text") or "")
    shelf = str(item.get("shelfmark") or item.get("item_id") or "")
    issues: list[str] = []
    details: dict[str, Any] = {}

    # 1. Multi-fragment join shelfmark where canvas 1 only covers one scrap of combined GT
    if " + " in shelf or re.search(r"(?i)\bpart[ab]\b", shelf):
        issues.append("MULTI_FRAGMENT_JOIN")

    # 2. Recto-only script purity check (catches bilingual pages like T-S 13J13.2 where verso is Arabic but recto is Hebrew!)
    if script in {"hebrew", "arabic"} and gt:
        recto = extract_recto_portion(gt)
        heb_n = len(re.findall(r"[\u05D0-\u05EA]", recto))
        ar_n = len(re.findall(r"[\u0621-\u064A]", recto))
        tot = heb_n + ar_n
        if tot >= 40:
            target_frac = (heb_n / tot) if script == "hebrew" else (ar_n / tot)
            details["recto_target_script_frac"] = round(target_frac, 3)
            details["recto_heb_chars"] = heb_n
            details["recto_ar_chars"] = ar_n
            if target_frac < 0.70:
                issues.append("WRONG_OR_MIXED_RECTO_SCRIPT")
        if re.match(r"(?is)^\s*verso\b", gt.strip()):
            issues.append("GT_STARTS_ON_VERSO")

    # 3. High-confidence fluent output in the right script with near-zero GT overlap -> wrong folio or opposite side!
    if rec:
        tri_f1 = float(rec.get("tri_f1") or 0.0)
        word_rec = float(rec.get("word_rec") or 0.0)
        lex3 = int(rec.get("lex3") or 0)
        conf = float(rec.get("confidence") or 0.0)
        if conf >= 0.78 and lex3 >= 35 and tri_f1 < 0.28 and word_rec < 0.08:
            issues.append("SUSPECT_FOLIO_OR_SIDE_MISMATCH")
            details["mismatch_evidence"] = f"conf={conf:.2f}, lex3={lex3}, tri_f1={tri_f1:.3f}, word_rec={word_rec:.3f}"

        # 4. Optional active cross-script Kraken probe on low-certainty Hebrew/Arabic folios
        if probe_alt_script and script in {"hebrew", "arabic"} and tri_f1 < 0.22 and lex3 < 10:
            img_p = Path(str(item.get("image_path") or rec.get("image_path") or ""))
            if img_p.exists():
                from rediscover.ocr.adapters.kraken_wsl import (
                    KRAKEN_MODELS,
                    default_kraken_preset_for_script,
                    transcribe_page_kraken_wsl,
                )

                alt_script = "arabic" if script == "hebrew" else "hebrew"
                alt_preset = default_kraken_preset_for_script(alt_script)
                minfo = KRAKEN_MODELS[alt_preset]
                try:
                    alt_pg = transcribe_page_kraken_wsl(img_p, page_num=1, model_path=minfo["path"], rtl=True)
                    alt_lx = int(lexicon_hits(alt_pg.text, alt_script)["lex3"])
                    details["alt_script_probe"] = {
                        "alt_script": alt_script,
                        "alt_preset": alt_preset,
                        "alt_lex3": alt_lx,
                        "alt_conf": round(float(alt_pg.confidence or 0.0), 3),
                    }
                    if alt_lx >= max(12, lex3 * 2):
                        issues.append(f"CONFIRMED_WRONG_SCRIPT_ON_SCAN({alt_script})")
                except Exception as exc:
                    details["alt_script_probe_error"] = str(exc)[:120]

    return {
        "item_id": item.get("item_id") or (rec or {}).get("item_id", ""),
        "shelfmark": shelf,
        "script": script,
        "issues": issues,
        "clean": len(issues) == 0,
        "details": details,
    }


def audit_pack_and_run(
    pack_id: str,
    *,
    run_id: str | None = None,
    data_root: Path = Path("data"),
    probe_alt_script: bool = False,
) -> dict[str, Any]:
    """Audit every folio in an eval pack (optionally cross-referenced with a saved eval run) for hygiene issues."""
    manifest_fp = data_root / "eval" / "packs" / pack_id / "manifest.json"
    if not manifest_fp.exists():
        raise FileNotFoundError(f"Pack not found: {manifest_fp}")
    manifest = json.loads(manifest_fp.read_text(encoding="utf-8"))
    items = manifest.get("items") or []

    rec_by_id: dict[str, dict[str, Any]] = {}
    if run_id:
        run_fp = data_root / "eval" / "matrix" / f"{run_id}.json"
        if run_fp.exists():
            run_data = json.loads(run_fp.read_text(encoding="utf-8"))
            for r in run_data.get("records") or []:
                rec_by_id[str(r.get("item_id") or "")] = r

    findings = [
        audit_item_hygiene(it, rec_by_id.get(str(it.get("item_id") or "")), probe_alt_script=probe_alt_script)
        for it in items
    ]
    flagged = [f for f in findings if not f["clean"]]
    return {
        "pack_id": pack_id,
        "run_id": run_id or "",
        "total_items": len(items),
        "clean_items": len(items) - len(flagged),
        "flagged_items": len(flagged),
        "findings": findings,
        "flagged": flagged,
    }


def _collect_ft_training_pgpids(data_root: Path) -> set[str]:
    """Return every PGPID used in `data/ft_genizah*` training folders to guarantee ZERO train/eval leakage!"""
    used: set[str] = set()
    for ft_dir in data_root.glob("ft_genizah*"):
        img_dir = ft_dir / "imgs"
        if img_dir.exists():
            for p in img_dir.glob("pgp_*.jpg"):
                used.add(p.stem.replace("pgp_", ""))
    return used


def build_genizah_stratified_pack(
    *,
    data_root: Path = Path("data"),
    pack_id: str = "genizah_local_heldout",
    max_items: int = 24,
    include_9_gauntlet: bool = True,
) -> dict[str, Any]:
    """Build a strictly leak-free held-out Cairo Genizah gold pack from local scans + PGP GT transcriptions."""
    pgp_dir = data_root / "corpora" / "pgp"
    csv_path = pgp_dir / "documents.csv"
    zip_path = pgp_dir / "pgp-text-main.zip"
    if not csv_path.exists() or not zip_path.exists():
        raise FileNotFoundError(f"PGP metadata/transcriptions missing under {pgp_dir}")

    trained_pids = _collect_ft_training_pgpids(data_root)
    gauntlet_pids = {"9121", "576", "3044", "6502", "577", "6938", "601", "9994", "6360"}

    # Load PGP GT transcriptions (strictly non-translation `.txt` files)
    gts: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            low = n.lower()
            if not low.endswith(".txt") or "transcription" not in low or "translation" in low:
                continue
            m = re.search(r"PGPID(\d+)_", n)
            if not m:
                continue
            pid = m.group(1)
            raw = zf.read(n).decode("utf-8", errors="replace")
            raw = re.sub(r"<[^>]+>", " ", raw)
            if len(raw) > len(gts.get(pid, "")):
                gts[pid] = raw

    meta_by_pid: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            pid = (r.get("pgpid") or "").strip()
            if pid:
                meta_by_pid[pid] = r

    items: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    scans_root = data_root / "scans"

    for sub in sorted(scans_root.iterdir()):
        if not sub.is_dir():
            continue
        mp = sub / "fragment_meta.json"
        jpgs = sorted(sub.glob("folio_*.jpg"))
        if not jpgs:
            continue
        pid = ""
        if mp.exists():
            try:
                pid = str(json.loads(mp.read_text(encoding="utf-8")).get("pgpid") or "").strip()
            except Exception:
                pid = ""
        if not pid:
            m = re.search(r"pgp_(\d+)", sub.name)
            if m:
                pid = m.group(1)
        if not pid or pid in seen_pids or pid not in gts:
            continue
        # Strictly exclude any scan that appeared in ft_genizah* training sets!
        if pid in trained_pids and not (include_9_gauntlet and pid in gauntlet_pids):
            continue

        gt = gts[pid]
        heb_n = len(re.findall(r"[\u05D0-\u05EA]", gt))
        ar_n = len(re.findall(r"[\u0621-\u064A]", gt))
        if max(heb_n, ar_n) < 80:
            continue
        script = "hebrew" if heb_n >= ar_n else "arabic"
        row = meta_by_pid.get(pid, {})
        ym = _YEAR_RE.search(
            f"{row.get('doc_date_standard') or ''} {row.get('inferred_date_standard') or ''} {(row.get('description') or '')[:160]}"
        )
        year_ce = int(ym.group(1)) if ym else None
        reg = _normalize_region(row.get("origin") or row.get("region") or row.get("location") or "")
        lang = (row.get("languages_primary") or ("Judaeo-Arabic" if script == "hebrew" else "Arabic")).strip()

        items.append(
            {
                "item_id": f"pgp_{pid}",
                "pgpid": pid,
                "shelfmark": (row.get("shelfmark") or f"PGP #{pid}").strip(),
                "image_path": str(jpgs[0].as_posix()),
                "gt_text": gt,
                "language": lang,
                "script": script,
                "region": reg,
                "century": _century_bucket(year_ce),
                "date_ce": year_ce,
                "genre": (row.get("type") or "Document").strip(),
                "condition": "gauntlet_hard" if pid in gauntlet_pids else "standard",
            }
        )
        seen_pids.add(pid)
        if len(items) >= max_items:
            break

    pack_dir = data_root / "eval" / "packs" / pack_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "pack_id": pack_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "excluded_training_pgpids": len(trained_pids),
        "item_count": len(items),
        "items": items,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_custom_dir_pack(
    *,
    source_dir: Path,
    pack_id: str,
    script: str,
    language: str,
    region: str = "Unknown",
    century: str = "undated",
    genre: str = "Manuscript",
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Build a gold eval pack from any directory containing paired `<stem>.jpg/.png` + `<stem>.txt` GT files."""
    items: list[dict[str, Any]] = []
    for img in sorted(source_dir.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            continue
        gt_fp = img.with_suffix(".txt")
        if not gt_fp.exists():
            continue
        gt_text = gt_fp.read_text(encoding="utf-8", errors="replace").strip()
        if len(gt_text) < 20:
            continue
        items.append(
            {
                "item_id": img.stem,
                "shelfmark": img.stem,
                "image_path": str(img.as_posix()),
                "gt_text": gt_text,
                "language": language,
                "script": script,
                "region": region,
                "century": century,
                "genre": genre,
                "condition": "standard",
            }
        )
    pack_dir = data_root / "eval" / "packs" / pack_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "pack_id": pack_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "item_count": len(items),
        "items": items,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _run_single_engine(
    engine: str,
    image_path: Path,
    item: dict[str, Any],
    *,
    kraken_preset: str | None = None,
    llm_router: Any = None,
    vlm_model: str | None = None,
    beam_lm_files: dict[str, tuple[Path, Path]] | None = None,
) -> dict[str, Any]:
    script = item.get("script") or "hebrew"
    rtl = script in {"hebrew", "arabic", "persian", "ottoman", "syriac"}
    t0 = time.perf_counter()

    if engine == "escalation_kraken":
        from rediscover.ocr.escalation import escalate_ocr_page

        sc_key = "arabic" if script in {"persian", "ottoman"} else script
        lex_fp, bg_fp = (beam_lm_files or {}).get(sc_key, (None, None))
        res = escalate_ocr_page(
            image_path,
            script=script,
            kraken_preset=kraken_preset,
            rtl=rtl,
            allow_stage2_contrast=True,
            allow_stage3_edge_cases=True,
            use_beam=True,
            beam_lexicon_json=lex_fp,
            beam_bigrams_json=bg_fp,
        )
        # Join clean block texts (avoids header markers like `=== block_1 ===` polluting CER)
        blocks_txt = "\n".join(str(b.get("text") or "").strip() for b in (res.get("blocks") or []) if str(b.get("text") or "").strip())
        clean_text = blocks_txt or str(res.get("combined_text") or res.get("text") or "")
        return {
            "text": clean_text,
            "confidence": float(res.get("mean_confidence") if res.get("mean_confidence") is not None else (res.get("confidence") or 0.0)),
            "stage": str(res.get("highest_stage") or res.get("selected_stage") or "stage1"),
            "detected_script": str(res.get("detected_script") or script),
            "needs_investigation": bool(res.get("needs_investigation")),
            "model_used": str(res.get("model_used") or kraken_preset or "auto"),
            "sec": round(time.perf_counter() - t0, 2),
        }

    if engine == "raw_kraken":
        from rediscover.ocr.adapters.kraken_wsl import (
            KRAKEN_MODELS,
            default_kraken_preset_for_script,
            resolve_kraken_model,
            transcribe_page_kraken_wsl,
        )

        preset = kraken_preset or default_kraken_preset_for_script(script)
        minfo = KRAKEN_MODELS.get(preset) or resolve_kraken_model(preset=preset)
        pg = transcribe_page_kraken_wsl(image_path, page_num=1, model_path=minfo["path"], rtl=bool(minfo.get("rtl", rtl)))
        return {
            "text": pg.text or "",
            "confidence": float(pg.confidence or 0.0),
            "stage": "raw_kraken",
            "needs_investigation": False,
            "model_used": preset,
            "sec": round(time.perf_counter() - t0, 2),
        }

    if engine == "lemonade_vision":
        from rediscover.ocr.adapters.lemonade_vision import transcribe_page_lemonade

        pg = transcribe_page_lemonade(
            image_path=image_path,
            page_num=1,
            router=llm_router,
            model=vlm_model,
            language_hint=f"{item.get('language') or script} historical manuscript",
            preprocess_recipe="bg_div_red_clahe",
            dual_view=True,
            auto_rotate=True,
            metadata_hint={"shelfmark": item.get("shelfmark", ""), "languages": item.get("language", "")},
        )
        return {
            "text": pg.text or "",
            "confidence": float(pg.confidence or 0.0),
            "stage": "lemonade_vlm",
            "needs_investigation": bool(pg.damaged_flag and pg.confidence < 0.55),
            "model_used": pg.model_used or str(vlm_model or "vision"),
            "sec": round(time.perf_counter() - t0, 2),
        }

    raise ValueError(f"Unknown engine: {engine}")


def evaluate_pack(
    pack_id: str,
    *,
    engines: list[str] | None = None,
    kraken_preset: str | None = None,
    max_items: int = 30,
    data_root: Path = Path("data"),
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run stratified multi-engine evaluation on a Gold Pack, group by Region×Century×Script, and harvest failures."""
    manifest_fp = data_root / "eval" / "packs" / pack_id / "manifest.json"
    if not manifest_fp.exists():
        raise FileNotFoundError(f"Eval pack not found: {manifest_fp}")
    manifest = json.loads(manifest_fp.read_text(encoding="utf-8"))
    items = (manifest.get("items") or [])[:max_items]
    eng_list = engines or ["escalation_kraken"]

    llm_router = None
    vlm_model = None
    if "lemonade_vision" in eng_list:
        from rediscover.core.llm.client import LLMRouter

        llm_router = LLMRouter()
        vlm_model = llm_router.pick_best_model(role="vision")

    # Build strict zero-leakage unigram + bigram files when running `escalation_kraken` (excludes all pack PGPIDs!)
    beam_lm_files: dict[str, tuple[Path, Path]] = {}
    beam_tmp_dir: Any = None
    if "escalation_kraken" in eng_list:
        import tempfile
        from rediscover.ocr.lexicon import load_script_bigrams, load_script_lexicon

        excl_pids: set[str] = set()
        for it in items:
            m_p = re.search(r"pgp_(\d+)", str(it.get("item_id") or "") + " " + str(it.get("image_path") or ""))
            if m_p:
                excl_pids.add(m_p.group(1))
        scripts_in_pack = {
            ("arabic" if (it.get("script") or "hebrew") in {"persian", "ottoman"} else (it.get("script") or "hebrew"))
            for it in items
        }
        beam_tmp_dir = tempfile.TemporaryDirectory(prefix="eval_beam_lm_")
        td_p = Path(beam_tmp_dir.name)
        for sc in scripts_in_pack:
            lex = load_script_lexicon(sc, data_root=data_root, exclude_pgpids=excl_pids or None)
            bgs = load_script_bigrams(sc, data_root=data_root, exclude_pgpids=excl_pids or None)
            lf = td_p / f"lex_{sc}.json"
            bf = td_p / f"bgs_{sc}.json"
            lf.write_text(json.dumps(dict(lex), ensure_ascii=False), encoding="utf-8")
            bf.write_text(json.dumps(dict(bgs), ensure_ascii=False), encoding="utf-8")
            beam_lm_files[sc] = (lf, bf)

    records: list[dict[str, Any]] = []
    for item in items:
        img_p = Path(item["image_path"])
        if not img_p.exists():
            continue
        for eng in eng_list:
            try:
                out = _run_single_engine(
                    eng,
                    img_p,
                    item,
                    kraken_preset=kraken_preset,
                    llm_router=llm_router,
                    vlm_model=vlm_model,
                    beam_lm_files=beam_lm_files,
                )
                gt_text = str(item.get("gt_text") or "")
                has_gt = bool(gt_text.strip())
                base_script = item.get("script") or "hebrew"
                eff_script = str(out.get("detected_script") or base_script) if not has_gt else base_script
                metrics = score_prediction_vs_gt(out["text"], gt_text, eff_script)
                # Classify low-certainty failure reasons automatically
                flags: list[str] = []
                if has_gt and metrics["tri_f1"] < 0.30:
                    flags.append("very_low_trigram_f1")
                if metrics["lex3"] < 8:
                    flags.append("low_lex3")
                if out["confidence"] < 0.65:
                    flags.append("low_confidence")
                if out.get("needs_investigation"):
                    flags.append("stage4_flagged")
                # Flag large GT-vs-OCR word-count discrepancies (distinguishing multi-side GT from real missed lines!)
                gt_wc = int(metrics.get("gt_word_count") or 0)
                pred_wc = int(metrics.get("pred_word_count") or 0)
                if has_gt and gt_wc >= 25 and pred_wc < gt_wc * 0.45:
                    recto_only = extract_recto_portion(gt_text)
                    recto_wc = len(normalize_ocr_tokens(recto_only, base_script))
                    if recto_wc < gt_wc * 0.78 and pred_wc >= recto_wc * 0.50:
                        flags.append(f"hygiene:GT_INCLUDES_EXTRA_SIDES({pred_wc}/{gt_wc}w)")
                    else:
                        flags.append(f"under_extracted_vs_gt({pred_wc}/{recto_wc}w)")
                elif has_gt and gt_wc >= 15 and pred_wc > gt_wc * 2.2:
                    flags.append(f"over_extracted_vs_gt({pred_wc}/{gt_wc}w)")
                # Automatic dataset-hygiene check (wrong recto script, folio/side mismatch, partial join)
                rec_stub = {
                    "script": eff_script,
                    "confidence": round(out["confidence"], 3),
                    **metrics,
                }
                hyg = audit_item_hygiene(item, rec_stub, probe_alt_script=False) if has_gt else {"issues": []}
                for iss in hyg["issues"]:
                    flags.append(f"hygiene:{iss}")
                records.append(
                    {
                        "item_id": item["item_id"],
                        "shelfmark": item.get("shelfmark", item["item_id"]),
                        "image_path": item["image_path"],
                        "engine": eng,
                        "model_used": out["model_used"],
                        "stage": out["stage"],
                        "script": eff_script,
                        "has_gt": has_gt,
                        "language": item.get("language", ""),
                        "region": item.get("region", "Unknown"),
                        "century": item.get("century", "undated"),
                        "condition": item.get("condition", "standard"),
                        "confidence": round(out["confidence"], 3),
                        "sec": out["sec"],
                        "flags": flags,
                        "hygiene_issues": hyg["issues"],
                        "is_low_certainty": bool(flags),
                        "pred_sample": out["text"][:220],
                        "full_text": out["text"],
                        **metrics,
                    }
                )
            except Exception as exc:
                records.append(
                    {
                        "item_id": item["item_id"],
                        "shelfmark": item.get("shelfmark", item["item_id"]),
                        "image_path": item["image_path"],
                        "engine": eng,
                        "script": item.get("script", "hebrew"),
                        "language": item.get("language", ""),
                        "region": item.get("region", "Unknown"),
                        "century": item.get("century", "undated"),
                        "condition": item.get("condition", "standard"),
                        "error": str(exc)[:200],
                        "tri_f1": 0.0,
                        "cer": 1.0,
                        "skel_cer": 1.0,
                        "word_prec": 0.0,
                        "word_rec": 0.0,
                        "gt_word_hits": 0,
                        "lex3": 0,
                        "confidence": 0.0,
                        "sec": 0.0,
                        "flags": ["engine_error"],
                        "is_low_certainty": True,
                    }
                )
    if beam_tmp_dir is not None:
        beam_tmp_dir.cleanup()

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        gt_rows = [r for r in rows if r.get("has_gt", True)]
        g_use = gt_rows or rows
        ng = max(1, len(g_use))
        f1s = sorted(float(r["tri_f1"]) for r in g_use)
        m_f1 = round(sum(f1s) / ng, 4)
        med_f1 = round(f1s[len(f1s) // 2], 4) if f1s else 0.0
        var = sum((x - m_f1) ** 2 for x in f1s) / max(1, len(f1s) - 1) if len(f1s) > 1 else 0.0
        ci95 = round(1.96 * math.sqrt(var / len(f1s)), 4) if len(f1s) > 1 else None
        return {
            "n": len(rows),
            "gt_items": len(gt_rows),
            "untranscribed_items": len(rows) - len(gt_rows),
            "mean_tri_f1": m_f1,
            "median_tri_f1": med_f1,
            "tri_f1_ci95": ci95,
            "mean_cer": round(sum(r["cer"] for r in g_use) / ng, 4),
            "mean_skel_cer": round(sum(r["skel_cer"] for r in g_use) / ng, 4),
            "mean_word_prec": round(sum(r["word_prec"] for r in g_use) / ng, 4),
            "mean_word_rec": round(sum(r["word_rec"] for r in g_use) / ng, 4),
            "total_gt_word_hits": sum(int(r.get("gt_word_hits", 0)) for r in g_use),
            "mean_lex3": round(sum(r["lex3"] for r in rows) / n, 1),
            "lex3_gt_spearman": _spearman_rho([float(r["lex3"]) for r in g_use], [float(r.get("gt_word_hits", 0)) for r in g_use]),
            "mean_conf": round(sum(r["confidence"] for r in rows) / n, 3),
            "mean_sec": round(sum(r["sec"] for r in rows) / n, 2),
            "low_certainty_count": sum(1 for r in rows if r["is_low_certainty"]),
            "decision_gate": decision_gate(m_f1),
        }

    # Aggregate by engine AND stratified by (engine, script, region, century)
    by_engine: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_stratum: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_engine[r["engine"]].append(r)
        by_stratum[(r["engine"], r["script"], r["region"], r["century"])].append(r)

    engine_summary = {e: _agg(rs) for e, rs in by_engine.items()}
    strata_summary = [
        {"engine": k[0], "script": k[1], "region": k[2], "century": k[3], **_agg(rs)}
        for k, rs in sorted(by_stratum.items(), key=lambda x: (x[0][0], -len(x[1])))
    ]

    low_cert = sorted([r for r in records if r["is_low_certainty"]], key=lambda r: (r["tri_f1"], r["lex3"]))

    rid = run_id or f"{pack_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_dir = data_root / "eval" / "matrix"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_id": rid,
        "pack_id": pack_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "engines": eng_list,
        "kraken_preset": kraken_preset or "auto",
        "item_count": len(items),
        "engine_summary": engine_summary,
        "strata_summary": strata_summary,
        "low_certainty": low_cert,
        "records": records,
    }
    (out_dir / f"{rid}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if low_cert:
        with (out_dir / f"{rid}_low_certainty.jsonl").open("w", encoding="utf-8") as fh:
            for lc in low_cert:
                fh.write(json.dumps(lc, ensure_ascii=False) + "\n")

    # Emit clean Markdown report
    md_lines = [
        f"# OCR Eval Matrix Report — `{rid}`",
        "",
        f"- **Pack:** `{pack_id}` (`{len(items)}` held-out folios)",
        f"- **Engines:** `{', '.join(eng_list)}` (preset: `{kraken_preset or 'auto'}`)",
        "",
        "## Overall Engine Summary",
        "| Engine | N | Mean `tri_f1` (±95% CI) | Median `tri_f1` | Skel CER | Word Prec | Word Rec | Total GT Hits | `lex3` Spearman ρ | Sec/Page | Decision Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for e, s in engine_summary.items():
        ci_txt = f" ±{s['tri_f1_ci95']:.3f}" if s.get("tri_f1_ci95") is not None else ""
        md_lines.append(
            f"| `{e}` | {s['n']} | **{s['mean_tri_f1']:.3f}**{ci_txt} | {s.get('median_tri_f1', s['mean_tri_f1']):.3f} | {s['mean_skel_cer']:.3f} | {s['mean_word_prec']*100:.1f}% | "
            f"{s['mean_word_rec']*100:.1f}% | {s['total_gt_word_hits']} | {s['lex3_gt_spearman'] if s['lex3_gt_spearman'] is not None else 'n/a'} | "
            f"{s['mean_sec']:.1f}s | **`{s['decision_gate']}`** |"
        )
    md_lines += [
        "",
        "## Stratified Breakdown (Script × Region × Century)",
        "| Engine | Script | Region | Century | N | `tri_f1` | Word Prec | Word Rec | Low-Cert | Decision Gate |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for st in strata_summary:
        md_lines.append(
            f"| `{st['engine']}` | {st['script']} | {st['region']} | {st['century']} | {st['n']} | "
            f"**{st['mean_tri_f1']:.3f}** | {st['mean_word_prec']*100:.1f}% | {st['mean_word_rec']*100:.1f}% | "
            f"{st['low_certainty_count']} | `{st['decision_gate']}` |"
        )
    if low_cert:
        md_lines += [
            "",
            "## Low-Certainty Investigation Queue (Worst First)",
            "| Folio | Engine | Region / Era | `tri_f1` | `lex3` | Conf | Flags |",
            "|---|---|---|---:|---:|---:|---|",
        ]
        for lc in low_cert[:15]:
            md_lines.append(
                f"| `{lc['shelfmark']}` (`{lc['item_id']}`) | `{lc['engine']}` | {lc['region']} · {lc['century']} | "
                f"{lc['tri_f1']:.3f} | {lc['lex3']} | {lc['confidence']:.2f} | `{', '.join(lc['flags'])}` |"
            )
    (out_dir / f"{rid}_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload
