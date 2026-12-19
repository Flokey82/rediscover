"""CPU-only OCR runner for all remaining strictly untranscribed scans in `data/scans/`.

Processes every scan folder in `data/scans/` that:
  1. Has NOT been OCR'd in any prior campaign (`data/eval/campaigns/*.json`) or `data/ocr/*.ocr.json`, AND
  2. Does NOT already have a human ground-truth transcription in `data/corpora/pgp/pgp-text-main.zip`.

Runs strictly on CPU (`seg_device="cpu"`, default `--threads 6`, 0% GPU) using the warm WSL2 Kraken
daemon (`~/kraken-venv`), Stage-0 damage auto-selection (Clean Human-GT vs. Wave 3 Synthetic +
Stock BLLA vs. Wave 4 Archival BLLA), and Stage 0->4 escalation ladder.

Records full cryptographic + semantic `model_provenance` (`preset_id`, `model_version`,
`model_sha256_12`, `model_mtime_utc`, `seg_model_id`, `seg_model_version`, `seg_model_sha256_12`,
`synthetic_augmented`, `kraken_version`, `seg_device_used`, `rec_device_used`, `ocr_timestamp_utc`)
on every page so future re-OCR passes can immediately identify documents ready for upgrade.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rediscover.ocr.adapters.kraken_wsl import (
    KRAKEN_MODELS,
    resolve_kraken_seg_model,
    resolve_preset_for_variant,
)
from rediscover.ocr.escalation import escalate_ocr_page, probe_stage0_damage_for_image
from rediscover.ocr.lexicon import lexicon_hits
from rediscover.ocr.schema import OcrDocument, OcrLine, OcrPage

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}

# Clinical / pharmacological keywords across Hebrew/Judaeo-Arabic, Arabic, Greek, Latin, Syriac
CLINICAL_GLOSSES: dict[str, str] = {
    "צפה": "recipe/prescription",
    "דוא": "medicine/drug",
    "דראהם": "dirhams",
    "מתקאל": "mithqal",
    "עסל": "honey",
    "סכר": "sugar",
    "שראב": "syrup",
    "מעגון": "electuary",
    "ספוף": "powder (safuf)",
    "מרחם": "ointment",
    "כחל": "collyrium/kohl",
    "שיף": "collyrium (shiyaf)",
    "חב": "pill",
    "ורד": "rose",
    "צנדל": "sandalwood",
    "זעפראן": "saffron",
    "כאפור": "camphor",
    "סנא": "senna",
    "פלפל": "pepper",
    "מר": "myrrh",
    "כל": "vinegar",
    "לבן": "milk",
    "יוכד": "take (Rx)",
    "יסחק": "pulverize",
    "ידק": "pound/grind",
    "صفة": "recipe",
    "صفه": "recipe",
    "دواء": "medicine",
    "درهم": "dirham",
    "عسل": "honey",
    "سكر": "sugar",
    "شراب": "syrup",
    "معجون": "electuary",
    "سفوف": "powder",
    "مرهم": "ointment",
    "كحل": "kohl/collyrium",
    "وجع": "pain",
    "حمى": "fever",
    "حمي": "fever",
    "معدة": "stomach",
    "معده": "stomach",
    "كبد": "liver",
    "عين": "eye",
    "ورد": "rose",
    "صندل": "sandalwood",
    "زعفران": "saffron",
    "فلفل": "pepper",
    "يطبخ": "boil",
    "يدق": "pound",
    "يسحق": "grind",
    "يشرب": "drink",
}


def load_transcribed_pgpids(data_root: Path) -> set[str]:
    done: set[str] = set()
    zp = data_root / "corpora" / "pgp" / "pgp-text-main.zip"
    if not zp.exists():
        return done
    with zipfile.ZipFile(zp) as zf:
        for n in zf.namelist():
            low = n.lower()
            if low.endswith(".txt") and "transcription" in low and "translation" not in low:
                m = re.search(r"PGPID(\d+)_", n)
                if m:
                    done.add(m.group(1))
    return done


def discover_remaining_unocrd_scans(data_root: Path) -> list[dict[str, Any]]:
    """Find every strictly untranscribed, un-OCR'd scan image in `data/scans/`."""
    transcribed = load_transcribed_pgpids(data_root)
    camp_dir = data_root / "eval" / "campaigns"
    prior_camp_txt = ""
    if camp_dir.exists():
        for p in sorted(camp_dir.glob("*.json")):
            if p.name.startswith("remaining_unocrd_scans_"):
                continue
            prior_camp_txt += p.read_text(encoding="utf-8", errors="ignore")

    skip_exact = {
        "wellcome_ms_arabic_426",
        "wellcome_ms_arabic_9",
        "wellcome_sample",
        "pgp_4505",
        "pgp_6358",
    }

    items: list[dict[str, Any]] = []
    scans_root = data_root / "scans"
    for d in sorted(scans_root.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name in skip_exact:
            continue
        if d.name.startswith("join_pgp_"):
            continue
        if d.name in prior_camp_txt:
            continue

        meta: dict[str, Any] = {}
        for mname in ("fragment_meta.json", "meta.json"):
            mp = d / mname
            if mp.exists():
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    meta = {}
                break

        pid = str(meta.get("pgpid") or "").strip()
        if pid and pid in transcribed:
            continue

        imgs = sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        for idx, img in enumerate(imgs, start=1):
            item_id = d.name if len(imgs) == 1 else f"{d.name}__{img.stem}"
            lang_str = str(meta.get("languages") or "").strip()
            desc_str = str(meta.get("description") or "").strip()
            shelfmark = str(meta.get("shelfmark") or "").strip() or img.stem
            script, preset, rtl, auto_route = _infer_routing(d.name, img.name, lang_str, desc_str)
            items.append(
                {
                    "item_id": item_id,
                    "scan_dir": d.name,
                    "pgpid": pid,
                    "shelfmark": shelfmark,
                    "languages": lang_str or script.title(),
                    "description": desc_str[:240],
                    "image_path": str(img.resolve()),
                    "script": script,
                    "base_clean_preset": preset,
                    "rtl": rtl,
                    "auto_route": auto_route,
                }
            )
    return items


def _infer_routing(scan_dir: str, img_name: str, lang_str: str, desc_str: str) -> tuple[str, str, bool, bool]:
    low = f"{scan_dir} {img_name} {lang_str} {desc_str}".lower()
    if "syriac" in low or "vatsir" in low:
        return "syriac", "syriac_codex_ft", True, False
    if "bilingual" in low or ("greek" in low and "latin" in low):
        return "greek", "greek_byz_ren_ft", False, True
    if "greek" in low and "judaeo" not in low and "arabic" not in low:
        return "greek", "greek_byz_ren_ft", False, False
    if "latin" in low and "judaeo" not in low and "arabic" not in low:
        return "latin", "latin_catmus", False, False

    lang_low = lang_str.lower()
    recto_desc = desc_str.lower().split("verso:")[0]
    is_ar_only = (
        ("arabic" in lang_low)
        and ("judaeo" not in lang_low)
        and ("judeo" not in lang_low)
        and ("hebrew" not in lang_low)
        and ("aramaic" not in lang_low)
    ) or (
        ("arabic script" in recto_desc or "in arabic" in recto_desc or "basmala" in recto_desc)
        and ("judaeo" not in recto_desc)
        and ("judeo" not in recto_desc)
        and ("hebrew" not in recto_desc)
    )
    if is_ar_only:
        return "arabic", "arabic_documentary_ft", True, False
    return "hebrew", "hebrew_genizah_ft", True, False


def _quality_tier(conf: float, lex3: int, words: int, needs_inv: bool) -> str:
    if not needs_inv and conf >= 0.78 and (lex3 >= 20 or words >= 60):
        return "GOLD_HIGH"
    if not needs_inv and conf >= 0.55 and (lex3 >= 6 or words >= 18):
        return "USABLE_MED"
    return "NEEDS_INVESTIGATION"


def _process_one_scan(task: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    """Worker entrypoint (safe for Windows ProcessPoolExecutor spawn, strictly CPU-only)."""
    idx, item, threads = task
    iid = item["item_id"]
    t0 = time.perf_counter()
    img_p = Path(item["image_path"])

    # Sub-second Stage-0 damage probe: chooses Clean vs Wave 3 Synth and Stock vs Wave 4 Archival BLLA
    stage0_rec = probe_stage0_damage_for_image(img_p) or {}
    use_synth = stage0_rec.get("damage_level") == "severe"
    chosen = resolve_preset_for_variant(item["base_clean_preset"], variant="synth" if use_synth else "clean")
    chosen_preset = chosen["preset"]

    seg_id = "blla_wave4_archival" if stage0_rec.get("recommend_wave4_blla") else "stock_blla"
    seg_info = resolve_kraken_seg_model(seg_id)
    seg_path = seg_info["path"] or None

    esc = escalate_ocr_page(
        image_path=img_p,
        script=item["script"],
        kraken_preset=chosen_preset,
        rtl=bool(item["rtl"]),
        auto_route=bool(item["auto_route"]),
        seg_model_path=seg_path,
        seg_model_id=seg_id,
        seg_device="cpu",  # STRICTLY CPU while GPU is busy!
        threads=threads,
        use_beam=True,
        enable_line_rescue=False,  # Never call Lemonade GPU server while GPU is busy!
    )
    dt = round(time.perf_counter() - t0, 2)

    plain_lines = [ln.strip() for b in esc.get("blocks", []) for ln in (b.get("text") or "").splitlines() if ln.strip()]
    full_text = "\n".join(plain_lines)
    conf = round(float(esc.get("mean_confidence") or 0.0), 4)
    total_words = int(esc.get("total_words") or len(full_text.split()))
    total_lex3 = int(esc.get("total_lex3") or 0)
    det_script = str(esc.get("detected_script") or item["script"])
    lx = lexicon_hits(full_text, det_script) if det_script in {"hebrew", "arabic", "syriac", "greek", "latin"} else {"lex3": total_lex3, "lex3_ratio": 0.0}
    lex3_ratio = round(float(lx.get("lex3_ratio") or 0.0), 4)
    needs_inv = bool(esc.get("needs_investigation"))
    tier = _quality_tier(conf, total_lex3, total_words, needs_inv)

    toks = full_text.split()
    clin_hits = []
    for tok in toks:
        clean_tok = re.sub(r"[^\w\u0590-\u05ff\u0600-\u06ff\u0700-\u074f\u0370-\u03ff]", "", tok)
        if clean_tok in CLINICAL_GLOSSES:
            clin_hits.append(f"{clean_tok} ({CLINICAL_GLOSSES[clean_tok]})")

    prov = dict(esc.get("model_provenance") or {})
    prov["stage0_damage_level"] = stage0_rec.get("damage_level", "unknown")
    prov["stage0_damage_score"] = stage0_rec.get("damage_score", 0)
    prov["highest_stage"] = esc.get("highest_stage", "")

    pg = OcrPage(
        page_num=idx,
        image_path=item["image_path"],
        text=full_text,
        engine=str(esc.get("engine") or "kraken_warm_daemon"),
        model_used=f"{prov.get('preset_id', chosen_preset)} ({prov.get('model_version', 'unknown')})",
        confidence=conf,
        damaged_flag=needs_inv,
        damage_notes=str(esc.get("yelp") or f"stage={esc.get('highest_stage')}, damage={stage0_rec.get('damage_level')}"),
        lines=[OcrLine(text=ln, confidence=conf) for ln in plain_lines],
        metadata={
            "item_id": iid,
            "scan_dir": item["scan_dir"],
            "pgpid": item["pgpid"],
            "shelfmark": item["shelfmark"],
            "languages": item["languages"],
            "detected_script": det_script,
            "quality_tier": tier,
            "lex3": total_lex3,
            "lex3_ratio": lex3_ratio,
            "model_provenance": prov,
        },
    )

    row = {
        "item_id": iid,
        "scan_dir": item["scan_dir"],
        "pgpid": item["pgpid"],
        "shelfmark": item["shelfmark"],
        "languages": item["languages"],
        "description": item["description"],
        "image_path": item["image_path"],
        "requested_script": item["script"],
        "detected_script": det_script,
        "kraken_preset": prov.get("preset_id", chosen_preset),
        "model_version": prov.get("model_version", ""),
        "model_sha256_12": prov.get("model_sha256_12", ""),
        "synthetic_augmented": bool(prov.get("synthetic_augmented", False)),
        "seg_model_id": prov.get("seg_model_id", seg_id),
        "seg_model_version": prov.get("seg_model_version", ""),
        "seg_model_sha256_12": prov.get("seg_model_sha256_12", ""),
        "seg_device_used": prov.get("seg_device_used", "cpu"),
        "rec_device_used": prov.get("rec_device_used", "cpu"),
        "ocr_timestamp_utc": prov.get("ocr_timestamp_utc", datetime.now(timezone.utc).isoformat()),
        "model_provenance": prov,
        "quality_tier": tier,
        "highest_stage": esc.get("highest_stage", ""),
        "confidence": conf,
        "word_count": total_words,
        "line_count": len(plain_lines),
        "lex3": total_lex3,
        "lex3_ratio": lex3_ratio,
        "needs_investigation": needs_inv,
        "clinical_hits": clin_hits[:10],
        "clinical_hit_count": len(clin_hits),
        "sec": dt,
        "pred_sample": " ".join(plain_lines[:4])[:220],
    }
    return {"idx": idx, "item_id": iid, "row": row, "ocr_page": asdict(pg), "all_clin_hits": clin_hits}


def main() -> int:
    ap = argparse.ArgumentParser(description="OCR remaining untranscribed scans in data/scans/ on CPU (0% GPU).")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--run-id", type=str, default="remaining_unocrd_scans_20261217")
    ap.add_argument("--threads", type=int, default=5, help="CPU threads per worker daemon (default 5).")
    ap.add_argument("--workers", type=int, default=2, help="Parallel CPU worker daemons (default 2 -> 10/24 threads).")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of scans to run (0 = all).")
    args = ap.parse_args()

    items = discover_remaining_unocrd_scans(args.data_root)
    if args.limit > 0:
        items = items[: args.limit]
    print(
        f"[remaining-ocr] Discovered {len(items)} strictly untranscribed scans "
        f"(CPU-only, workers={args.workers}, threads={args.threads}/worker, seg_device=cpu, 0% GPU).",
        flush=True,
    )

    camp_dir = args.data_root / "eval" / "campaigns"
    camp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = camp_dir / f"{args.run_id}_pages.jsonl"

    done_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("item_id"):
                    done_by_id[rec["item_id"]] = rec
            except Exception:
                pass
        print(f"[remaining-ocr] Resuming with {len(done_by_id)} already-completed items from {ckpt_path.name}.", flush=True)

    t_start = time.perf_counter()
    pending_tasks: list[tuple[int, dict[str, Any], int]] = []
    for idx, item in enumerate(items, start=1):
        if item["item_id"] not in done_by_id:
            pending_tasks.append((idx, item, args.threads))

    completed_count = len(done_by_id)
    if pending_tasks:
        if args.workers <= 1:
            for t in pending_tasks:
                res = _process_one_scan(t)
                done_by_id[res["item_id"]] = {"item_id": res["item_id"], "row": res["row"], "ocr_page": res["ocr_page"]}
                with ckpt_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(done_by_id[res["item_id"]], ensure_ascii=False) + "\n")
                completed_count += 1
                row = res["row"]
                print(
                    f"  [{completed_count:2d}/{len(items)}] {row['item_id']:36s} {row['quality_tier']:19s} "
                    f"model={row['kraken_preset']}@{row['model_version']}[{row['model_sha256_12'][:8]}] "
                    f"seg={row['seg_model_id']}({row['seg_device_used']}) "
                    f"conf={row['confidence']:.2f} words={row['word_count']:3d} lex3={row['lex3']:3d} ({row['sec']:.1f}s)",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(_process_one_scan, t): t for t in pending_tasks}
                for fut in as_completed(futs):
                    res = fut.result()
                    done_by_id[res["item_id"]] = {"item_id": res["item_id"], "row": res["row"], "ocr_page": res["ocr_page"]}
                    with ckpt_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(done_by_id[res["item_id"]], ensure_ascii=False) + "\n")
                    completed_count += 1
                    row = res["row"]
                    print(
                        f"  [{completed_count:2d}/{len(items)}] {row['item_id']:36s} {row['quality_tier']:19s} "
                        f"model={row['kraken_preset']}@{row['model_version']}[{row['model_sha256_12'][:8]}] "
                        f"seg={row['seg_model_id']}({row['seg_device_used']}) "
                        f"conf={row['confidence']:.2f} words={row['word_count']:3d} lex3={row['lex3']:3d} ({row['sec']:.1f}s)",
                        flush=True,
                    )

    # Assemble deterministic ordered outputs across all items
    results: list[dict[str, Any]] = []
    ocr_pages: list[OcrPage] = []
    clinical_counter: Counter[str] = Counter()
    for idx, item in enumerate(items, start=1):
        rec = done_by_id[item["item_id"]]
        row = rec["row"]
        results.append(row)
        for ch in row.get("clinical_hits") or []:
            clinical_counter[ch] += 1
        pg_dict = rec["ocr_page"]
        ocr_pages.append(
            OcrPage(
                page_num=idx,
                image_path=pg_dict["image_path"],
                text=pg_dict["text"],
                engine=pg_dict["engine"],
                model_used=pg_dict["model_used"],
                confidence=float(pg_dict["confidence"]),
                damaged_flag=bool(pg_dict.get("damaged_flag", False)),
                damage_notes=str(pg_dict.get("damage_notes", "")),
                lines=[OcrLine(text=ln["text"], confidence=float(ln.get("confidence", 0.0))) for ln in pg_dict.get("lines", [])],
                metadata=dict(pg_dict.get("metadata") or {}),
            )
        )

    elapsed = round(time.perf_counter() - t_start, 2)
    tier_counts = Counter(r["quality_tier"] for r in results)
    model_counts = Counter(f"{r['kraken_preset']}@{r['model_version']}" for r in results)
    seg_counts = Counter(f"{r['seg_model_id']}@{r['seg_model_version']}" for r in results)
    total_words = sum(r["word_count"] for r in results)
    total_lex3 = sum(r["lex3"] for r in results)
    mean_conf = round(sum(r["confidence"] for r in results) / max(1, len(results)), 4)

    # 1. Save standard OcrDocument bundle with per-page model_provenance
    ocr_bundle_path = args.data_root / "ocr" / f"{args.run_id}.ocr.json"
    doc = OcrDocument(
        doc_id=args.run_id,
        title="Remaining Untranscribed Manuscript Scans (CPU Batch with Model-Version Provenance)",
        author="Mixed Archives (Cairo Genizah CUDL/Figgy, Basel UB, Vatican Syriac)",
        genre="Untranscribed Manuscript Discovery Batch",
        domain="arabic_premodern",
        pages=ocr_pages,
        metadata={
            "run_id": args.run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "compute_mode": "cpu_only_0pct_gpu",
            "threads": args.threads,
            "model_version_counts": dict(model_counts),
            "seg_model_version_counts": dict(seg_counts),
            "tier_counts": dict(tier_counts),
        },
    )
    doc.save(ocr_bundle_path)

    # 2. Save campaign JSON + Markdown report
    camp_payload = {
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "compute_mode": "cpu_only (seg_device=cpu, rec_device=cpu, 0% GPU)",
        "threads": args.threads,
        "items_processed": len(results),
        "elapsed_s": elapsed,
        "tier_counts": dict(tier_counts),
        "model_version_counts": dict(model_counts),
        "seg_model_version_counts": dict(seg_counts),
        "total_words": total_words,
        "total_attested_lex3": total_lex3,
        "mean_confidence": mean_conf,
        "top_clinical_terms": clinical_counter.most_common(25),
        "results": results,
    }
    (camp_dir / f"{args.run_id}.json").write_text(json.dumps(camp_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Remaining Untranscribed Manuscript Scans — CPU OCR Batch (`{args.run_id}`)",
        "",
        f"- **Scans Processed:** `{len(results)}` in `{elapsed:.1f}s` (`{elapsed / max(1, len(results)):.1f}s/scan`) — strictly **CPU-only** (`seg_device=cpu`, `rec_device=cpu`, `--threads {args.threads}`, 0% GPU)",
        f"- **Quality Tiers:** `GOLD_HIGH`: **`{tier_counts.get('GOLD_HIGH', 0)}`** | `USABLE_MED`: **`{tier_counts.get('USABLE_MED', 0)}`** | `NEEDS_INVESTIGATION`: **`{tier_counts.get('NEEDS_INVESTIGATION', 0)}`**",
        f"- **Totals:** **`{total_words:,}`** tokens · **`{total_lex3:,}`** attested `lex3` hits · **`{mean_conf:.3f}`** mean confidence",
        f"- **Models Used (with versions):** " + ", ".join(f"`{k}` ({v}×)" for k, v in model_counts.most_common()),
        f"- **Segmenters Used:** " + ", ".join(f"`{k}` ({v}×)" for k, v in seg_counts.most_common()),
        "",
        "## Per-Document Results & Model Version Provenance",
        "| Scan ID | Shelfmark | Script | Model (`version` · `sha256`) | Segmenter | Tier | Conf | Words | `lex3` |",
        "|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for r in results:
        sha = r["model_sha256_12"][:8] or "—"
        syn_tag = " [synth]" if r["synthetic_augmented"] else ""
        md_lines.append(
            f"| `{r['item_id']}` | `{r['shelfmark'][:28]}` | {r['detected_script']} | "
            f"`{r['kraken_preset']}@{r['model_version']}`{syn_tag} (`{sha}`) | "
            f"`{r['seg_model_id']}` | `{r['quality_tier']}` | {r['confidence']:.2f} | {r['word_count']} | {r['lex3']} |"
        )
    (camp_dir / f"{args.run_id}_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 3. Save OCR Studio Eval Matrix JSON
    matrix_dir = args.data_root / "eval" / "matrix"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    (matrix_dir / f"{args.run_id}.json").write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "pack_id": args.run_id,
                "created_at": camp_payload["created_at"],
                "engine": "kraken_warm_daemon_stage0_auto_cpu",
                "summary": {
                    "n_items": len(results),
                    "mean_confidence": mean_conf,
                    "total_words": total_words,
                    "total_lex3": total_lex3,
                    "tier_counts": dict(tier_counts),
                    "model_version_counts": dict(model_counts),
                },
                "items": [
                    {
                        "item_id": r["item_id"],
                        "shelfmark": r["shelfmark"],
                        "image_path": r["image_path"],
                        "language": r["languages"],
                        "engine": "kraken_warm_daemon",
                        "model_used": f"{r['kraken_preset']}@{r['model_version']}",
                        "model_provenance": r["model_provenance"],
                        "confidence": r["confidence"],
                        "word_count": r["word_count"],
                        "lex3": r["lex3"],
                        "lex3_ratio": r["lex3_ratio"],
                        "tier": r["quality_tier"],
                        "needs_investigation": r["needs_investigation"],
                        "sec": r["sec"],
                        "pred_sample": r["pred_sample"],
                    }
                    for r in results
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\n[remaining-ocr] DONE in {elapsed:.1f}s! items={len(results)}, words={total_words:,}, "
        f"lex3={total_lex3:,}, conf={mean_conf:.3f}, tiers={dict(tier_counts)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
