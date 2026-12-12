"""Campaign 4 (Edition #2) — Full Unedited Manuscript Edition of Wellcome MS Arabic 426.

*Imtiḥān al-alibbāʾ li-kāffat al-aṭibbāʾ* ("The Examination of the Intelligent for All Physicians"),
Wellcome Collection MS Arabic 426 (`https://iiif.wellcomecollection.org/presentation/v2/b20296964`,
39 IIIF canvases; pilot scored 4/4 GOLD_HIGH at 0.944 mean confidence).

Runs strictly on **CPU-only WSL2 Kraken (`~/kraken-venv`, `--threads 4`, 0% GPU)** so GPU workloads
(e.g. ComfyUI / Lemonade) remain 100% untouched:
  1. Downloads all 39 IIIF canvases cleanly into `data/scans/wellcome_ms_arabic_426/`.
  2. Auto-detects bifolium spreads vs. single leaves and splits bifolia in strict RTL reading order.
  3. Transcribes every non-blank leaf with Clean (`arabic_documentary_ft` v6) + Wave 3 Synthetic
     (`arabic_documentary_ft_synth_v3`, w=0.40) CTC Log-Prob Ensemble + CTC Prefix Beam (`248k` Arabic
     lexicon + `80k` bigrams) + selective Stage-2 contrast rescue.
  4. Writes resumable JSONL checkpoint, `.ocr.json` (archival + Explorer `openiti/target/` drop-in
     with word-crop pixel bboxes), `diplomatic_edition.txt`, `DATA_CARD.md`, and OCR Studio Eval Matrix JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS
from rediscover.ocr.iiif import fetch_iiif_folios
from rediscover.ocr.layout import (
    detect_bifolium_gutter,
    enhance_patch_variants,
    isolate_parchment_clean,
    split_bifolium_leaves,
)
from rediscover.ocr.lexicon import lexical_page_score, lexicon_hits, normalize_ocr_tokens
from rediscover.ocr.schema import OcrChar, OcrDocument, OcrLine, OcrPage, OcrWord

MANIFEST_URL = "https://iiif.wellcomecollection.org/presentation/v2/b20296964"

ARABIC_PHARMA_TERMS: dict[str, str] = {
    "طبيب": "physician",
    "الاطباء": "physicians",
    "اطباء": "physicians",
    "امتحان": "examination",
    "مرض": "disease",
    "امراض": "diseases",
    "علاج": "treatment",
    "دواء": "medicine/drug",
    "ادويه": "medicines/drugs",
    "نبض": "pulse",
    "بول": "urine",
    "حمي": "fever",
    "حميات": "fevers",
    "اخلاط": "humors",
    "خلط": "humor",
    "دم": "blood",
    "بلغم": "phlegm",
    "صفراء": "yellow bile",
    "سوداء": "black bile",
    "معده": "stomach",
    "كبد": "liver",
    "قلب": "heart",
    "دماغ": "brain",
    "عين": "eye",
    "سعال": "cough",
    "صداع": "headache",
    "عسل": "honey",
    "زيت": "olive oil",
    "شراب": "syrup/drink",
    "معجون": "electuary",
    "مرهم": "ointment",
    "درهم": "dirham",
    "مثقال": "mithqal",
    "جالينوس": "Galen",
    "بقراط": "Hippocrates",
    "فصد": "bloodletting/phlebotomy",
    "اسهال": "purgation",
    "مزاج": "temperament",
}


def _is_blank_leaf(img_bgr: np.ndarray) -> bool:
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 120:
        return True
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    inner = gray[int(h * 0.10) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)]
    if inner.size == 0:
        return True
    if float(np.std(inner)) < 11.0:
        return True
    dark_frac = float(np.mean(inner < float(np.median(inner)) - 32.0))
    return dark_frac < 0.008


def _is_cover_or_color_target(img_bgr: np.ndarray) -> bool:
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 120:
        return True
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    inner = gray[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    if inner.size == 0:
        return True
    # Binding / board / dark flyleaf has very low median luminance
    return float(np.median(inner)) < 75.0


def boost_red_rubrics(bgr: np.ndarray) -> np.ndarray:
    """Darken vermilion red rubric ink to match black ink without altering parchment."""
    out = bgr.copy().astype(np.float32)
    b, g, r = out[:, :, 0], out[:, :, 1], out[:, :, 2]
    redness = np.clip((r - g - 22.0) / 35.0, 0.0, 1.0)
    dark = np.minimum(g, b) * 0.72
    out[:, :, 2] = r * (1.0 - redness) + dark * redness
    out[:, :, 1] = g * (1.0 - redness * 0.35) + dark * (redness * 0.35)
    out[:, :, 0] = b * (1.0 - redness * 0.25) + dark * (redness * 0.25)
    return np.clip(out, 0, 255).astype(np.uint8)


def _prepare_leaves(folio_path: Path, canvas_idx: int, leaves_dir: Path) -> list[dict[str, Any]]:
    img = cv2.imread(str(folio_path), cv2.IMREAD_COLOR)
    if img is None:
        return []
    if _is_cover_or_color_target(img):
        return []
    h, w = img.shape[:2]
    is_bifolium = (w / max(1, h)) > 1.18
    out: list[dict[str, Any]] = []
    if is_bifolium:
        isolated, mask, _ = isolate_parchment_clean(img)
        gutter = detect_bifolium_gutter(isolated, mask)
        iw = isolated.shape[1]
        split_x = int(gutter.get("split_x") or (iw // 2))
        if split_x < int(iw * 0.40) or split_x > int(iw * 0.60):
            split_x = iw // 2
        # RTL Arabic order: split_bifolium_leaves(..., rtl=True) returns right leaf first, then left leaf
        leaves = split_bifolium_leaves(isolated, mask, split_x, rtl=True, overlap_px=6)
        for entry in leaves:
            side = "R" if entry.get("side") == "right" else "L"
            leaf_img = entry["image_bgr"]
            if _is_blank_leaf(leaf_img) or _is_cover_or_color_target(leaf_img):
                continue
            leaf_path = leaves_dir / f"ms426_c{canvas_idx:03d}_{side}.jpg"
            if not leaf_path.exists():
                cv2.imwrite(str(leaf_path), leaf_img, [cv2.IMWRITE_JPEG_QUALITY, 94])
            out.append({"canvas_idx": canvas_idx, "side": side, "label": f"c.{canvas_idx:02d}{side}", "path": leaf_path})
    else:
        if _is_blank_leaf(img):
            return []
        leaf_path = leaves_dir / f"ms426_c{canvas_idx:03d}_S.jpg"
        if not leaf_path.exists():
            cv2.imwrite(str(leaf_path), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
        out.append({"canvas_idx": canvas_idx, "side": "S", "label": f"c.{canvas_idx:02d}", "path": leaf_path})
    return out


def _transcribe_leaf(
    leaf_img_path: Path,
    page_num: int,
    *,
    primary_preset: str,
    ensemble_preset: str,
    ensemble_weight: float,
    threads: int,
) -> tuple[OcrPage, dict[str, Any]]:
    prim_path = KRAKEN_MODELS[primary_preset]["path"]
    ens_path = KRAKEN_MODELS[ensemble_preset]["path"] if ensemble_preset else None

    def _run_on(img_p: Path) -> tuple[OcrPage, float, dict[str, Any]]:
        pg = transcribe_page_kraken_warm(
            img_p,
            page_num=page_num,
            model_path=prim_path,
            ensemble_model_path=ens_path,
            ensemble_weight=ensemble_weight,
            script="arabic",
            rtl=True,
            decode_mode="beam",
            threads=threads,
            data_root=Path("data"),
        )
        lx = lexicon_hits(pg.text, "arabic")
        sc = lexical_page_score(pg.text, pg.confidence, "arabic")
        return pg, float(sc), lx

    best_pg, best_sc, best_lx = _run_on(leaf_img_path)
    best_variant = "raw_rgb"
    rescued = False

    n_words = len(best_pg.text.split())
    if best_pg.confidence < 0.72 or float(best_lx.get("lex3_ratio") or 0.0) < 0.42 or n_words < 25:
        raw_bgr = cv2.imread(str(leaf_img_path), cv2.IMREAD_COLOR)
        if raw_bgr is not None:
            enh = enhance_patch_variants(raw_bgr)["variants"]
            candidates = [
                ("sauvola_soft", enh["sauvola_soft"]["image_bgr"]),
                ("rubric_darkened", boost_red_rubrics(raw_bgr)),
            ]
            for vname, vimg in candidates:
                fd, tname = tempfile.mkstemp(prefix=f"ms426_{vname}_", suffix=".jpg")
                os.close(fd)
                tp = Path(tname)
                try:
                    cv2.imwrite(str(tp), vimg, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    cand_pg, cand_sc, cand_lx = _run_on(tp)
                    if cand_sc > best_sc + 0.5 and int(cand_lx["lex3"]) >= int(best_lx["lex3"]):
                        best_pg, best_sc, best_lx = cand_pg, cand_sc, cand_lx
                        best_variant = vname
                        rescued = True
                finally:
                    tp.unlink(missing_ok=True)

    best_pg.image_path = str(leaf_img_path.resolve())
    best_pg.page_num = page_num
    best_pg.damaged_flag = bool(best_pg.confidence < 0.65 or int(best_lx["lex3"]) < 15)
    best_pg.metadata = {
        **(best_pg.metadata or {}),
        "variant_used": best_variant,
        "rescued": rescued,
        "lex3": int(best_lx["lex3"]),
        "lex3_ratio": float(best_lx["lex3_ratio"]),
        "unique_lex3": int(best_lx["unique_lex3"]),
        "lexical_score": round(best_sc, 3),
        "primary_preset": primary_preset,
        "ensemble_preset": ensemble_preset,
        "synthetic_augmented": True,
    }
    diag = {
        "variant_used": best_variant,
        "rescued": rescued,
        "lex3": int(best_lx["lex3"]),
        "lex3_ratio": round(float(best_lx["lex3_ratio"]), 4),
        "unique_lex3": int(best_lx["unique_lex3"]),
        "lexical_score": round(best_sc, 3),
        "word_count": len(best_pg.text.split()),
        "line_count": len(best_pg.lines),
        "word_bbox_count": sum(1 for ln in best_pg.lines for w in ln.words if w.bbox),
    }
    return best_pg, diag


def _page_from_record(rec: dict[str, Any]) -> OcrPage:
    lines = [
        OcrLine(
            text=ln["text"],
            confidence=float(ln.get("confidence", 1.0)),
            bbox=ln.get("bbox"),
            words=[OcrWord(text=w["text"], confidence=float(w.get("confidence", 1.0)), bbox=w.get("bbox")) for w in ln.get("words", [])],
            chars=[OcrChar(char=c["char"], confidence=float(c.get("confidence", 1.0)), bbox=c.get("bbox")) for c in ln.get("chars", [])],
        )
        for ln in rec.get("lines", [])
    ]
    return OcrPage(
        page_num=int(rec["page_num"]),
        image_path=str(rec["image_path"]),
        text=str(rec["text"]),
        engine=str(rec.get("engine", "kraken_warm_daemon")),
        model_used=str(rec.get("model_used", "")),
        confidence=float(rec.get("confidence", 0.0)),
        damaged_flag=bool(rec.get("damaged_flag", False)),
        lines=lines,
        metadata=rec.get("metadata") or {},
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign 4 Edition #2: Wellcome MS Arabic 426 (CPU Kraken, 0% GPU)")
    ap.add_argument("--primary-preset", default="arabic_documentary_ft")
    ap.add_argument("--ensemble-preset", default="arabic_documentary_ft_synth_v3")
    ap.add_argument("--ensemble-weight", type=float, default=0.40)
    ap.add_argument("--threads", type=int, default=4, help="Modest CPU thread cap (keeps CRD & GPU workloads smooth)")
    ap.add_argument("--max-canvases", type=int, default=45)
    ap.add_argument("--run-id", default="campaign4_ms426_imtihan")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    args = ap.parse_args()

    t_start = time.perf_counter()
    scans_dir = args.data_root / "scans" / "wellcome_ms_arabic_426"
    leaves_dir = scans_dir / "leaves"
    leaves_dir.mkdir(parents=True, exist_ok=True)

    existing_folios = sorted(scans_dir.glob("folio_*.jpg"))
    if len(existing_folios) < 30:
        print(f"[MS 426] Fetching IIIF folios from {MANIFEST_URL} -> {scans_dir}...", flush=True)
        fetched = fetch_iiif_folios(
            MANIFEST_URL,
            out_dir=scans_dir,
            max_pages=args.max_canvases,
            width=1800,
        )
        print(f"[MS 426] Downloaded {len(fetched.get('downloaded_files', []))} folios.", flush=True)
        existing_folios = sorted(scans_dir.glob("folio_*.jpg"))
    else:
        print(f"[MS 426] Reusing {len(existing_folios)} cached folios in {scans_dir}.", flush=True)

    all_leaves: list[dict[str, Any]] = []
    for idx, fp in enumerate(existing_folios, 1):
        all_leaves.extend(_prepare_leaves(fp, idx, leaves_dir))
    print(f"[MS 426] Prepared {len(all_leaves)} non-blank archival leaves from {len(existing_folios)} canvases.", flush=True)

    camp_dir = args.data_root / "eval" / "campaigns"
    camp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = camp_dir / f"{args.run_id}_pages.jsonl"

    done_by_label: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_by_label[rec["folio_label"]] = rec
        print(f"[MS 426] Resuming: {len(done_by_label)}/{len(all_leaves)} leaves already checkpointed.", flush=True)

    ocr_pages: list[OcrPage] = []
    campaign_rows: list[dict[str, Any]] = []
    pharma_counter: Counter[str] = Counter()

    for pnum, lf in enumerate(all_leaves, 1):
        lbl = lf["label"]
        if lbl in done_by_label:
            rec = done_by_label[lbl]
            pg = _page_from_record(rec["ocr_page"])
            row = rec["row"]
        else:
            pt0 = time.perf_counter()
            pg, diag = _transcribe_leaf(
                lf["path"],
                pnum,
                primary_preset=args.primary_preset,
                ensemble_preset=args.ensemble_preset,
                ensemble_weight=args.ensemble_weight,
                threads=args.threads,
            )
            dt = round(time.perf_counter() - pt0, 2)
            tier = (
                "GOLD_HIGH"
                if (pg.confidence >= 0.74 and diag["lex3_ratio"] >= 0.65 and diag["lex3"] >= 30)
                else ("USABLE_MED" if (pg.confidence >= 0.55 and diag["lex3"] >= 12) else "NEEDS_INVESTIGATION")
            )
            toks = normalize_ocr_tokens(pg.text, "arabic")
            clin_hits = [ARABIC_PHARMA_TERMS[t] for t in toks if t in ARABIC_PHARMA_TERMS]
            row = {
                "item_id": f"ms426_{lbl}",
                "folio_label": lbl,
                "shelfmark": f"Wellcome MS Arabic 426 {lbl}",
                "century": "13th-15th c.",
                "region": "Syria / Egypt",
                "image_path": str(lf["path"].resolve()),
                "model_used": pg.model_used,
                "quality_tier": tier,
                "confidence": round(pg.confidence, 4),
                "word_count": diag["word_count"],
                "line_count": diag["line_count"],
                "lex3": diag["lex3"],
                "lex3_ratio": diag["lex3_ratio"],
                "word_bbox_count": diag["word_bbox_count"],
                "variant_used": diag["variant_used"],
                "clinical_hit_count": len(clin_hits),
                "sec": dt,
                "pred_sample": " ".join(pg.text.split()[:22]),
            }
            ckpt_rec = {"folio_label": lbl, "row": row, "ocr_page": asdict(pg)}
            with ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ckpt_rec, ensure_ascii=False) + "\n")
            print(
                f"  [{pnum:3d}/{len(all_leaves)}] {lbl:7s} {tier:10s} conf={pg.confidence:.3f} "
                f"words={diag['word_count']:3d} lex3={diag['lex3']:3d} ({diag['lex3_ratio']:.0%}) "
                f"bboxes={diag['word_bbox_count']:3d} ({dt:.1f}s)",
                flush=True,
            )

        ocr_pages.append(pg)
        campaign_rows.append(row)
        for tok in normalize_ocr_tokens(pg.text, "arabic"):
            if tok in ARABIC_PHARMA_TERMS:
                pharma_counter[f"{tok} ({ARABIC_PHARMA_TERMS[tok]})"] += 1

    elapsed_total = round(time.perf_counter() - t_start, 2)
    doc = OcrDocument(
        doc_id="0650WellcomeMSArabic426.ImtihanAlibba",
        title="Wellcome MS Arabic 426 — Imtiḥān al-alibbāʾ li-kāffat al-aṭibbāʾ (Examination of Physicians)",
        author="Muwaffaq al-Din / Classical Arabic Medical Examination Treatise (Wellcome MS Arabic 426)",
        date_ah=650,
        region="Syria / Egypt",
        genre="Medical Examination Treatise (Clinical Q&A)",
        domain="arabic_premodern",
        pages=ocr_pages,
        metadata={
            "campaign": args.run_id,
            "shelfmark": "Wellcome MS Arabic 426",
            "iiif_manifest": MANIFEST_URL,
            "primary_preset": args.primary_preset,
            "ensemble_preset": args.ensemble_preset,
            "ensemble_weight": args.ensemble_weight,
            "decode_mode": "beam",
            "source_type": "ocr",
            "synthetic_augmented": True,
        },
    )
    archival_ocr_path = args.data_root / "ocr" / "Wellcome_MS_Arabic_426_Imtihan.ocr.json"
    archival_ocr_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(archival_ocr_path)
    target_ocr_path = args.data_root / "corpora" / "openiti" / "target" / "0650WellcomeMSArabic426.ImtihanAlibba.ocr.json"
    target_ocr_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(archival_ocr_path, target_ocr_path)

    # Diplomatic plain-text edition + DATA_CARD
    export_dir = args.data_root / "exports" / args.run_id
    export_dir.mkdir(parents=True, exist_ok=True)
    ed_lines = [
        "# Wellcome MS Arabic 426 — Imtiḥān al-alibbāʾ li-kāffat al-aṭibbāʾ (Diplomatic HTR Edition)",
        f"# IIIF Manifest: {MANIFEST_URL}",
        f"# HTR Pipeline: {args.primary_preset} + {args.ensemble_preset} (w={args.ensemble_weight}) + CTC Beam (CPU-only, 0% GPU)",
        f"# Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
    ]
    for pg, r in zip(ocr_pages, campaign_rows):
        ed_lines.append(f"=== {r['shelfmark']} | tier={r['quality_tier']} | conf={r['confidence']:.3f} | lex3={r['lex3']} ({r['lex3_ratio']:.0%}) ===")
        ed_lines.append(pg.text.strip())
        ed_lines.append("")
    (export_dir / "diplomatic_edition.txt").write_text("\n".join(ed_lines), encoding="utf-8")

    tier_counts = Counter(r["quality_tier"] for r in campaign_rows)
    total_words = sum(r["word_count"] for r in campaign_rows)
    total_lex3 = sum(r["lex3"] for r in campaign_rows)
    total_bboxes = sum(r["word_bbox_count"] for r in campaign_rows)
    mean_conf = round(sum(r["confidence"] for r in campaign_rows) / max(1, len(campaign_rows)), 4)
    mean_lex_ratio = round(sum(r["lex3_ratio"] for r in campaign_rows) / max(1, len(campaign_rows)), 4)
    gold_n = tier_counts.get("GOLD_HIGH", 0)
    med_n = tier_counts.get("USABLE_MED", 0)
    inv_n = tier_counts.get("NEEDS_INVESTIGATION", 0)
    legible_pct = 100.0 * (gold_n + med_n) / max(1, len(campaign_rows))

    data_card = f"""# Campaign 4 (Edition #2) — Wellcome MS Arabic 426 (*Imtiḥān al-alibbāʾ li-kāffat al-aṭibbāʾ*)

- **Manuscript:** Wellcome Collection **MS Arabic 426** (*The Examination of the Intelligent for All Physicians*)
- **IIIF Manifest:** `{MANIFEST_URL}`
- **HTR Pipeline:** `{args.primary_preset}` (Clean v6) + `{args.ensemble_preset}` (Wave 3 Synthetic, `w={args.ensemble_weight}`) + CTC Prefix Beam (`248k` Arabic lexicon + `80k` bigrams) · CPU-only (`--threads {args.threads}`, 0% GPU) · **`synthetic_augmented: True`**
- **Pages Decoded:** **`{len(campaign_rows)}`** archival leaves in `{elapsed_total:.1f}s` (`{elapsed_total / max(1, len(campaign_rows)):.2f}s/page`)
- **Quality Tiers:** 🥇 `GOLD_HIGH`: **`{gold_n}`** | ✅ `USABLE_MED`: **`{med_n}`** | ⚠️ `NEEDS_INVESTIGATION`: **`{inv_n}`** (**`{gold_n + med_n}/{len(campaign_rows)}` = `{legible_pct:.1f}%` legible**)
- **Totals:** **`{total_words:,}`** tokens · **`{total_lex3:,}`** `lex3` attested hits (**`{mean_lex_ratio:.1%}`** mean `lex3` ratio) · **`{mean_conf:.3f}`** mean confidence · **`{total_bboxes:,}`** clickable word-crop bounding boxes
- **Top Clinical Terms Decoded:** {", ".join(f"**{k}** (`{v}×`)" for k, v in pharma_counter.most_common(20))}
"""
    (export_dir / "DATA_CARD.md").write_text(data_card, encoding="utf-8")

    # Campaign JSON + OCR Studio Eval Matrix JSON
    camp_payload = {
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest_url": MANIFEST_URL,
        "pages": len(campaign_rows),
        "elapsed_s": elapsed_total,
        "tier_counts": dict(tier_counts),
        "total_words": total_words,
        "total_attested_lex3": total_lex3,
        "mean_lex3_ratio": mean_lex_ratio,
        "mean_confidence": mean_conf,
        "total_word_bboxes": total_bboxes,
        "top_clinical_terms": pharma_counter.most_common(30),
        "results": campaign_rows,
    }
    (camp_dir / f"{args.run_id}.json").write_text(json.dumps(camp_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (camp_dir / f"{args.run_id}_report.md").write_text(data_card, encoding="utf-8")

    matrix_dir = args.data_root / "eval" / "matrix"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    (matrix_dir / f"{args.run_id}.json").write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "pack_id": args.run_id,
                "created_at": camp_payload["created_at"],
                "engine": f"{args.primary_preset}+{args.ensemble_preset} [CTC-Beam]",
                "synthetic_augmented": True,
                "summary": {
                    "n_items": len(campaign_rows),
                    "mean_confidence": mean_conf,
                    "mean_lex3": round(total_lex3 / max(1, len(campaign_rows)), 2),
                    "mean_lex3_ratio": mean_lex_ratio,
                    "total_words": total_words,
                    "total_lex3": total_lex3,
                    "tier_counts": dict(tier_counts),
                },
                "items": [
                    {
                        "item_id": r["item_id"],
                        "shelfmark": r["shelfmark"],
                        "image_path": r["image_path"],
                        "language": "Arabic",
                        "century": r["century"],
                        "region": r["region"],
                        "engine": "kraken_warm_daemon_ensemble",
                        "model_used": r["model_used"],
                        "confidence": r["confidence"],
                        "word_count": r["word_count"],
                        "lex3": r["lex3"],
                        "lex3_ratio": r["lex3_ratio"],
                        "tier": r["quality_tier"],
                        "needs_investigation": r["quality_tier"] == "NEEDS_INVESTIGATION",
                        "sec": r["sec"],
                        "pred_sample": r["pred_sample"],
                    }
                    for r in campaign_rows
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\n[MS 426] COMPLETE in {elapsed_total:.1f}s! pages={len(campaign_rows)}, words={total_words:,}, "
        f"lex3={total_lex3:,} ({mean_lex_ratio:.1%}), conf={mean_conf:.3f}, bboxes={total_bboxes:,}, tiers={dict(tier_counts)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
