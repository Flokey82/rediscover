"""Campaign 4 — First Full Unedited Manuscript Digital Edition (Wellcome MS Arabic 9, Treatise 5).

Produces a complete, word-crop-aligned diplomatic edition of the previously "unidentified" 5th
treatise inside Wellcome MS Arabic 9 (identified via colophon on f.234r as *al-Maqāla al-Amīniyya
fī al-Adwiya al-Māristāniyya* — "The Aminid Treatise on Hospital/Bīmāristān Drugs", attributed to
Amīn al-Dawla Ibn al-Tilmīdh, copied 16 Ramadan 597 AH / June 1201 CE by Ibrāhīm ibn Naṣr al-Kindī,
spanning openings 153–237 = ff. 149v–234r = 170 pages, plus dated 1168 CE / Damascus marginal recipes).

Pipeline (empirically selected via 6-page pilot A/B in `campaign4_ms9_pilot_ab.json`):
  1. Bifolium parchment isolation + center gutter split into single-page archival leaves (RTL order).
  2. Warm WSL2 Kraken HTR using Clean (`arabic_documentary_ft` v6) + Wave 3 Fresh-From-Original-Base
     Synthetic (`arabic_documentary_ft_synth_v3`, w=0.40) CTC Log-Probability Ensemble + CTC Prefix
     Beam Search (`248k` Arabic lexicon + `80k` Arabic word bigrams).
  3. Selective Stage-2 contrast/rubric fallback (`sauvola_soft` / `rubric_darkened`) ONLY on low-conf
     or low-lex3 leaves, keeping whichever variant maximizes `lexical_page_score` while ALWAYS binding
     word pixel bboxes to the unmodified color archival leaf JPEG.
  4. Resumable JSONL checkpointing + `.ocr.json` export (with exact `OcrLine`/`OcrWord`/`OcrChar`
     bboxes for Explorer clickable word crops), OCR Studio Eval Matrix entry, and plain-text/DATA_CARD
     deliverables.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS
from rediscover.ocr.layout import (
    detect_bifolium_gutter,
    enhance_patch_variants,
    isolate_parchment_clean,
    split_bifolium_leaves,
)
from rediscover.ocr.lexicon import lexical_page_score, lexicon_hits, normalize_ocr_tokens
from rediscover.ocr.schema import OcrChar, OcrDocument, OcrLine, OcrPage, OcrWord

# Clinical & pharmacological vocabulary tracker for live summary stats
ARABIC_PHARMA_TERMS: dict[str, str] = {
    "مارستاني": "hospital/bimaristan",
    "المارستانيه": "hospital/bimaristan",
    "المارستانية": "hospital/bimaristan",
    "دواء": "medicine/drug",
    "ادويه": "medicines/drugs",
    "درهم": "dirham",
    "دراهم": "dirhams",
    "مثقال": "mithqal",
    "اوقيه": "ounce",
    "رطل": "rotl (pound)",
    "عسل": "honey",
    "سكر": "sugar",
    "زيت": "olive oil",
    "شراب": "syrup/drink",
    "معجون": "electuary",
    "سفوف": "powder (safuf)",
    "مرهم": "ointment/salve",
    "دهن": "oil/unguent",
    "ضماد": "poultice/plaster",
    "كحل": "kohl/eye-salve",
    "شياف": "collyrium",
    "قرص": "pastille/lozenge",
    "اقراص": "pastilles/lozenges",
    "طبيخ": "decoction",
    "ترياق": "theriac",
    "وجع": "pain",
    "حمي": "fever",
    "معده": "stomach",
    "كبد": "liver",
    "طحال": "spleen",
    "سعال": "cough",
    "صداع": "headache",
    "عين": "eye",
    "دم": "blood",
    "بلغم": "phlegm",
    "صفراء": "yellow bile",
    "سوداء": "black bile",
    "سقمونيا": "scammony",
    "افيون": "opium",
    "زعفران": "saffron",
    "كافور": "camphor",
    "صبر": "aloes",
    "مصطكي": "mastic",
    "اهليلج": "myrobalan",
    "افسنتين": "absinthe/wormwood",
    "بابونج": "chamomile",
    "زرنيخ": "arsenic/orpiment",
    "زاج": "vitriol",
    "زفت": "pitch/resin",
    "كبريت": "sulfur",
    "فلفل": "pepper",
    "زنجبيل": "ginger",
    "كمون": "cumin",
    "ورد": "rose",
    "خل": "vinegar",
    "ماء": "water",
    "حار": "hot (humoral)",
    "بارد": "cold (humoral)",
    "يابس": "dry (humoral)",
    "رطب": "moist (humoral)",
    "ينفع": "benefits/cures",
    "نافع": "beneficial",
    "بالفارسيه": "in Persian (synonym cue)",
    "بالفارسية": "in Persian (synonym cue)",
    "باليونانيه": "in Greek (synonym cue)",
    "باليونانية": "in Greek (synonym cue)",
    "بالسريانيه": "in Syriac (synonym cue)",
    "بالسريانية": "in Syriac (synonym cue)",
    "والترك": "and the Turks (synonym cue)",
}


def find_pharma_hits(text: str) -> list[str]:
    toks = normalize_ocr_tokens(text, "arabic")
    found: list[str] = []
    seen: set[str] = set()
    for t in toks:
        cands = [t]
        if len(t) >= 5 and t.startswith("ال"):
            cands.append(t[2:])
        if len(t) >= 4 and t[0] in ("و", "ب", "ل", "ف", "ك"):
            cands.append(t[1:])
        for c in cands:
            if c in ARABIC_PHARMA_TERMS and c not in seen:
                seen.add(c)
                found.append(f"{c} ({ARABIC_PHARMA_TERMS[c]})")
    return found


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


def split_opening_to_leaves(opening_path: Path, opening_num: int, leaves_dir: Path) -> list[dict[str, Any]]:
    """Crop scanner mat, split two-page opening at center gutter, and save single-page RTL leaves."""
    bgr = cv2.imread(str(opening_path))
    if bgr is None:
        return []
    parch, mask, _ = isolate_parchment_clean(bgr)
    gut = detect_bifolium_gutter(parch, mask)
    w = parch.shape[1]
    split_x = int(gut.get("split_x") or (w // 2))
    if split_x < int(w * 0.40) or split_x > int(w * 0.60):
        split_x = w // 2
    leaves = split_bifolium_leaves(parch, mask, split_x, rtl=True, overlap_px=6)

    # Opening 153 displays f.149v (right) and f.150r (left), so folio_base = opening_num - 3
    folio_base = opening_num - 3
    out_items: list[dict[str, Any]] = []
    for lf in leaves:
        side = lf["side"]
        img = lf["image_bgr"]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h_l, w_l = gray.shape
        inner = gray[int(h_l * 0.10) : int(h_l * 0.90), int(w_l * 0.10) : int(w_l * 0.90)]
        med = float(np.median(inner))
        dark_frac = float((inner < (med - 35.0)).mean())
        folio_label = f"f.{folio_base - 1}v" if side == "right" else f"f.{folio_base}r"
        suffix = "R" if side == "right" else "L"
        out_p = leaves_dir / f"opening_{opening_num:04d}_{suffix}_{folio_label.replace('.', '')}.jpg"
        if not out_p.exists():
            cv2.imwrite(str(out_p), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        out_items.append(
            {
                "opening_num": opening_num,
                "side": side,
                "folio_label": folio_label,
                "image_path": str(out_p.resolve()),
                "rel_path": out_p.as_posix(),
                "dark_frac": round(dark_frac, 4),
                "is_blank": dark_frac < 0.008,
                "shape": [int(h_l), int(w_l)],
            }
        )
    return out_items


def _ocr_leaf_with_fallback(
    leaf_img_path: Path,
    page_num: int,
    primary_preset: str,
    ensemble_preset: str | None,
    ensemble_weight: float,
    threads: int,
) -> tuple[OcrPage, dict[str, Any]]:
    """Run primary Clean+Wave3Synth CTC-Beam pass; selectively try contrast/rubric rescue if weak."""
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
        )
        lx = lexicon_hits(pg.text, "arabic")
        sc = lexical_page_score(pg.text, pg.confidence, "arabic")
        return pg, float(sc), lx

    best_pg, best_sc, best_lx = _run_on(leaf_img_path)
    best_variant = "raw_rgb"
    rescued = False

    # Selective Stage-2 fallback ONLY on weak/faint/rubric-heavy leaves (keeps crisp pages fast!)
    n_words = len(best_pg.text.split())
    if best_pg.confidence < 0.72 or float(best_lx.get("lex3_ratio") or 0.0) < 0.42 or n_words < 25:
        bgr = cv2.imread(str(leaf_img_path))
        if bgr is not None:
            enh = enhance_patch_variants(bgr)["variants"]
            candidates = [
                ("sauvola_soft", enh["sauvola_soft"]["image_bgr"]),
                ("rubric_darkened", boost_red_rubrics(bgr)),
            ]
            for vname, vimg in candidates:
                fd, tname = tempfile.mkstemp(suffix=".jpg", prefix=f"c4_{vname}_")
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

    # Always bind `image_path` to the unmodified original color archival leaf (identical W x H!)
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
        "ensemble_preset": ensemble_preset or "",
        "synthetic_augmented": bool(
            KRAKEN_MODELS.get(primary_preset, {}).get("synthetic_augmented")
            or (ensemble_preset and KRAKEN_MODELS.get(ensemble_preset, {}).get("synthetic_augmented"))
        ),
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
            words=[
                OcrWord(text=w["text"], confidence=float(w.get("confidence", 1.0)), bbox=w.get("bbox"))
                for w in ln.get("words", [])
            ],
            chars=[
                OcrChar(char=c["char"], confidence=float(c.get("confidence", 1.0)), bbox=c.get("bbox"))
                for c in ln.get("chars", [])
            ],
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Campaign 4: Full Unedited Edition of Wellcome MS Arabic 9 (Treatise 5)")
    ap.add_argument("--start-opening", type=int, default=153, help="First IIIF opening (153 = f.149v start of Treatise 5)")
    ap.add_argument("--end-opening", type=int, default=237, help="Last IIIF opening (237 = f.234r colophon of Treatise 5)")
    ap.add_argument("--include-bonus-notes", action="store_true", default=True, help="Include f.148v (1168 CE recipe) & f.234v (Damascus recipe)")
    ap.add_argument("--primary-preset", default="arabic_documentary_ft")
    ap.add_argument("--ensemble-preset", default="arabic_documentary_ft_synth_v3")
    ap.add_argument("--ensemble-weight", type=float, default=0.40)
    ap.add_argument("--threads", type=int, default=6, help="WSL2 CPU threads for Warm Kraken Daemon (keeps CRD responsive)")
    ap.add_argument("--run-id", default="campaign4_ms9_aminiyya")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    args = ap.parse_args()

    t_start = time.perf_counter()
    scans_dir = args.data_root / "scans" / "wellcome_ms_arabic_9"
    leaves_dir = scans_dir / "leaves"
    leaves_dir.mkdir(parents=True, exist_ok=True)
    camp_dir = args.data_root / "eval" / "campaigns"
    camp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = camp_dir / f"{args.run_id}_pages.jsonl"

    # 1. Split all openings into single-page leaves (strict RTL reading order)
    openings = list(range(args.start_opening, args.end_opening + 1))
    all_leaves: list[dict[str, Any]] = []
    if args.include_bonus_notes and (scans_dir / "folio_0152.jpg").exists():
        # Opening 152 right side = f.148v (dated 16 Ramadan 563 AH / 1168 CE physician recipe + Tripoli ownership note)
        lf152 = split_opening_to_leaves(scans_dir / "folio_0152.jpg", 152, leaves_dir)
        if lf152 and not lf152[0]["is_blank"]:
            lf152[0]["section"] = "preface_note_1168ce"
            all_leaves.append(lf152[0])

    for op in openings:
        p = scans_dir / f"folio_{op:04d}.jpg"
        if not p.exists():
            print(f"[warn] missing opening {p}", flush=True)
            continue
        for lf in split_opening_to_leaves(p, op, leaves_dir):
            if lf["is_blank"]:
                continue
            lf["section"] = "al_maqala_al_aminiyya"
            all_leaves.append(lf)

    if args.include_bonus_notes and (scans_dir / "folio_0238.jpg").exists():
        # Opening 238 right side = f.234v (Damascus physician recipe with Venetian soap)
        lf238 = split_opening_to_leaves(scans_dir / "folio_0238.jpg", 238, leaves_dir)
        if lf238 and not lf238[0]["is_blank"]:
            lf238[0]["section"] = "postscript_damascus_recipe"
            all_leaves.append(lf238[0])

    print(
        f"[campaign4] Prepared {len(all_leaves)} non-blank single pages "
        f"(openings {args.start_opening}..{args.end_opening}, bonus={args.include_bonus_notes}).",
        flush=True,
    )

    # 2. Load any resumable checkpoint records
    done_by_folio: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for raw_ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                rec = json.loads(raw_ln)
                done_by_folio[str(rec["folio_label"])] = rec
            except Exception:
                continue
        if done_by_folio:
            print(f"[campaign4] Resuming from checkpoint: {len(done_by_folio)}/{len(all_leaves)} pages already done.", flush=True)

    # 3. Transcribe all pages sequentially on the persistent Warm Kraken Daemon (6 threads)
    pages_out: list[OcrPage] = []
    campaign_rows: list[dict[str, Any]] = []
    pharma_counter: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()

    with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
        for idx, lf in enumerate(all_leaves, 1):
            flabel = lf["folio_label"]
            if flabel in done_by_folio:
                rec = done_by_folio[flabel]
                pg = _page_from_record(rec["ocr_page"])
                diag = rec["diag"]
                sec = float(rec.get("sec", 0.0))
            else:
                t0 = time.perf_counter()
                pg, diag = _ocr_leaf_with_fallback(
                    Path(lf["image_path"]),
                    page_num=idx,
                    primary_preset=args.primary_preset,
                    ensemble_preset=args.ensemble_preset or None,
                    ensemble_weight=args.ensemble_weight,
                    threads=args.threads,
                )
                sec = round(time.perf_counter() - t0, 2)
                # Strip verbose lines_detail from metadata before saving (we already keep full OcrLine/OcrWord/OcrChar!)
                pg.metadata.pop("lines_detail", None)
                ckpt_rec = {
                    "folio_label": flabel,
                    "opening_num": lf["opening_num"],
                    "side": lf["side"],
                    "section": lf["section"],
                    "sec": sec,
                    "diag": diag,
                    "ocr_page": asdict(pg),
                }
                ckpt_fh.write(json.dumps(ckpt_rec, ensure_ascii=False) + "\n")
                ckpt_fh.flush()

            pages_out.append(pg)
            clin = find_pharma_hits(pg.text)
            for c in clin:
                pharma_counter[c] += 1

            lex3 = int(diag["lex3"])
            ratio = float(diag["lex3_ratio"])
            conf = float(pg.confidence)
            if lex3 >= 55 and ratio >= 0.55 and conf >= 0.76:
                tier = "GOLD_HIGH"
            elif lex3 >= 20 and ratio >= 0.35 and conf >= 0.62:
                tier = "USABLE_MED"
            else:
                tier = "NEEDS_INVESTIGATION"
            tier_counts[tier] += 1
            variant_counts[str(diag["variant_used"])] += 1

            campaign_rows.append(
                {
                    "item_id": f"ms9_{flabel.replace('.', '')}",
                    "page_num": idx,
                    "opening_num": lf["opening_num"],
                    "side": lf["side"],
                    "folio_label": flabel,
                    "section": lf["section"],
                    "shelfmark": f"Wellcome MS Arabic 9 {flabel}",
                    "image_path": lf["rel_path"],
                    "languages": "Arabic",
                    "century": "1201 CE (597 AH)",
                    "region": "Levant / Syria",
                    "variant_used": diag["variant_used"],
                    "rescued": bool(diag["rescued"]),
                    "model_used": pg.model_used,
                    "confidence": round(conf, 4),
                    "word_count": int(diag["word_count"]),
                    "line_count": int(diag["line_count"]),
                    "word_bbox_count": int(diag["word_bbox_count"]),
                    "lex3": lex3,
                    "lex3_ratio": ratio,
                    "unique_lex3": int(diag["unique_lex3"]),
                    "lexical_score": float(diag["lexical_score"]),
                    "clinical_hits": clin,
                    "clinical_hit_count": len(clin),
                    "quality_tier": tier,
                    "sec": sec,
                    "pred_sample": pg.text[:260].replace("\n", " / "),
                }
            )

            if idx % 10 == 0 or idx == len(all_leaves):
                el = time.perf_counter() - t_start
                print(
                    f"[campaign4] {idx:3d}/{len(all_leaves)} ({flabel}) | conf={conf:.3f} lex3={lex3:3d} ({ratio:.2f}) "
                    f"words={diag['word_count']:3d} bboxes={diag['word_bbox_count']:3d} tier={tier} | elapsed={el:.1f}s",
                    flush=True,
                )

    elapsed_total = round(time.perf_counter() - t_start, 1)
    total_words = sum(r["word_count"] for r in campaign_rows)
    total_lex3 = sum(r["lex3"] for r in campaign_rows)
    total_bboxes = sum(r["word_bbox_count"] for r in campaign_rows)
    mean_conf = round(sum(r["confidence"] for r in campaign_rows) / max(1, len(campaign_rows)), 4)
    mean_lex_ratio = round(sum(r["lex3_ratio"] for r in campaign_rows) / max(1, len(campaign_rows)), 4)

    # 4. Build & save unified OcrDocument (.ocr.json) for archival storage AND Explorer ingestion!
    doc_id = "0597WellcomeMSArabic9.MaqalaAminiyya"
    ocr_doc = OcrDocument(
        doc_id=doc_id,
        title="al-Maqala al-Aminiyya fi al-Adwiya al-Maristaniyya (Wellcome MS Arabic 9, ff. 149v-234r)",
        author="Ibn al-Tilmidh (attr.); scribe Ibrahim ibn Nasr al-Kindi",
        date_ah=597,
        region="Levant / Syria",
        genre="Hospital Pharmacopoeia (Bimaristan Materia Medica)",
        domain="arabic_premodern",
        pages=pages_out,
        metadata={
            "campaign": "Campaign 4",
            "shelfmark": "Wellcome MS Arabic 9 (ff. 148v, 149v-234r, 234v)",
            "iiif_manifest": "https://iiif.wellcomecollection.org/presentation/f6bhehmh",
            "colophon_date_ah": 597,
            "colophon_date_ce": 1201,
            "primary_preset": args.primary_preset,
            "ensemble_preset": args.ensemble_preset,
            "ensemble_weight": args.ensemble_weight,
            "decode_mode": "beam",
            "synthetic_augmented": True,
            "total_pages": len(pages_out),
            "total_words": total_words,
            "total_lex3": total_lex3,
            "mean_lex3_ratio": mean_lex_ratio,
            "mean_confidence": mean_conf,
            "total_word_bboxes": total_bboxes,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    archival_ocr_path = args.data_root / "ocr" / "Wellcome_MS_Arabic_9_Aminiyya.ocr.json"
    ocr_doc.save(archival_ocr_path)
    target_ocr_path = args.data_root / "corpora" / "openiti" / "target" / "Wellcome_MS_Arabic_9_Aminiyya.ocr.json"
    shutil.copy2(archival_ocr_path, target_ocr_path)

    # 5. Export clean diplomatic plain-text edition + DATA_CARD.md
    export_dir = args.data_root / "exports" / args.run_id
    export_dir.mkdir(parents=True, exist_ok=True)
    diplomatic_lines = [
        "# Diplomatic HTR Edition — Wellcome MS Arabic 9 (Treatise 5)",
        "# Title: al-Maqala al-Aminiyya fi al-Adwiya al-Maristaniyya (Hospital Drugs)",
        "# Colophon: 16 Ramadan 597 AH (June 1201 CE), scribe Ibrahim ibn Nasr al-Kindi",
        "# IIIF Manifest: https://iiif.wellcomecollection.org/presentation/f6bhehmh",
        f"# HTR Pipeline: {args.primary_preset} + {args.ensemble_preset} (w={args.ensemble_weight}, CTC-Beam, synthetic_augmented=True)",
        "",
    ]
    for row, pg in zip(campaign_rows, pages_out):
        diplomatic_lines.append(
            f"=== [{row['folio_label']} | opening {row['opening_num']} {row['side']} | conf={row['confidence']:.3f} | lex3={row['lex3']} ({row['lex3_ratio']:.0%})] ==="
        )
        diplomatic_lines.append(pg.text.strip())
        diplomatic_lines.append("")
    (export_dir / "diplomatic_edition.txt").write_text("\n".join(diplomatic_lines), encoding="utf-8")

    # 6. Export Campaign JSON + Markdown Report + OCR Studio Eval Matrix JSON
    camp_payload = {
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "doc_id": doc_id,
        "title": ocr_doc.title,
        "iiif_manifest": "https://iiif.wellcomecollection.org/presentation/f6bhehmh",
        "primary_preset": args.primary_preset,
        "ensemble_preset": args.ensemble_preset,
        "ensemble_weight": args.ensemble_weight,
        "synthetic_augmented": True,
        "total_fragments": len(campaign_rows),
        "elapsed_sec": elapsed_total,
        "tier_counts": dict(tier_counts),
        "variant_counts": dict(variant_counts),
        "total_words_decoded": total_words,
        "total_attested_lex3": total_lex3,
        "mean_lex3_ratio": mean_lex_ratio,
        "mean_confidence": mean_conf,
        "total_word_bboxes": total_bboxes,
        "fragments_with_clinical_terms": sum(1 for r in campaign_rows if r["clinical_hit_count"] > 0),
        "top_clinical_terms": pharma_counter.most_common(30),
        "results": campaign_rows,
    }
    (camp_dir / f"{args.run_id}.json").write_text(json.dumps(camp_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also write OCR Studio Eval Matrix compatible JSON so `:8090/?tab=eval&run=campaign4_ms9_aminiyya` renders live!
    matrix_dir = args.data_root / "eval" / "matrix"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    matrix_items = [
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
    ]
    (matrix_dir / f"{args.run_id}.json").write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "pack_id": args.run_id,
                "created_at": camp_payload["created_at"],
                "engine": f"{args.primary_preset}+{args.ensemble_preset} [CTC-Beam]",
                "synthetic_augmented": True,
                "summary": {
                    "n_items": len(matrix_items),
                    "mean_confidence": mean_conf,
                    "mean_lex3": round(total_lex3 / max(1, len(matrix_items)), 2),
                    "mean_lex3_ratio": mean_lex_ratio,
                    "total_words": total_words,
                    "total_lex3": total_lex3,
                    "tier_counts": dict(tier_counts),
                },
                "items": matrix_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Markdown report
    gold_n = tier_counts.get("GOLD_HIGH", 0)
    med_n = tier_counts.get("USABLE_MED", 0)
    inv_n = tier_counts.get("NEEDS_INVESTIGATION", 0)
    legible_pct = 100.0 * (gold_n + med_n) / max(1, len(campaign_rows))
    md_lines = [
        f"# Campaign 4 — First Full Unedited Manuscript Edition (`{args.run_id}`)",
        "",
        f"- **Manuscript:** Wellcome Collection **MS Arabic 9**, Treatise 5 (`ff. 149v–234r` + `f.148v` / `f.234v` recipes)",
        "- **Identified Work (Colophon `f.234r`):** ***al-Maqāla al-Amīniyya fī al-Adwiya al-Māristāniyya*** (*The Aminid Treatise on Hospital/Bīmāristān Drugs*, attr. Amīn al-Dawla Ibn al-Tilmīdh, d. 1165 CE)",
        "- **Dated Copy:** Tuesday, 16 Ramadan 597 AH (**June 1201 CE**), scribe Ibrāhīm ibn Naṣr al-Kindī (Syria); restored 1228 AH (1813 CE) in Damascus",
        "- **IIIF Manifest:** `https://iiif.wellcomecollection.org/presentation/f6bhehmh`",
        f"- **HTR Pipeline:** `{args.primary_preset}` (Clean v6) + `{args.ensemble_preset}` (Wave 3 Fresh-From-Original-Base Synthetic, `w={args.ensemble_weight}`) CTC Log-Prob Ensemble + CTC Prefix Beam (`248k` Arabic lexicon + `80k` bigrams) · **`synthetic_augmented: True`**",
        f"- **Pages Decoded:** **`{len(campaign_rows)}`** individual manuscript pages in **`{elapsed_total:.1f}s`** (`{elapsed_total / max(1, len(campaign_rows)):.2f}s/page`)",
        f"- **Quality Tiers:** 🥇 `GOLD_HIGH`: **`{gold_n}`** | ✅ `USABLE_MED`: **`{med_n}`** | ⚠️ `NEEDS_INVESTIGATION`: **`{inv_n}`** (**`{gold_n + med_n}/{len(campaign_rows)}` = `{legible_pct:.1f}%` legible!**)",
        f"- **Totals:** **`{total_words:,}`** decoded tokens · **`{total_lex3:,}`** attested Arabic `lex3` hits (**`{mean_lex_ratio:.1%}`** mean `lex3` ratio) · **`{mean_conf:.3f}`** mean confidence · **`{total_bboxes:,}`** word-crop pixel bounding boxes!",
        f"- **Deliverables:** `{archival_ocr_path.as_posix()}`, `{target_ocr_path.as_posix()}`, `{(export_dir / 'diplomatic_edition.txt').as_posix()}`",
        "",
        "## Most Frequent Pharmacological & Hospital Terms Decoded",
        ", ".join(f"**{k}** (`{v}×`)" for k, v in pharma_counter.most_common(25)),
        "",
        "## Sample High-Yield Folios (Top 25 by `lex3`)",
        "| Folio | Tier | Variant | Conf | Words | `lex3` (Ratio) | BBoxes | Preview |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    top_rows = sorted(campaign_rows, key=lambda r: (-r["lex3"], -r["confidence"]))[:25]
    for r in top_rows:
        md_lines.append(
            f"| `{r['folio_label']}` | `{r['quality_tier']}` | `{r['variant_used']}` | {r['confidence']:.3f} | "
            f"{r['word_count']} | **{r['lex3']}** ({r['lex3_ratio']:.0%}) | {r['word_bbox_count']} | {r['pred_sample'][:95]} |"
        )
    (camp_dir / f"{args.run_id}_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        f"\n[campaign4] COMPLETE in {elapsed_total:.1f}s! "
        f"pages={len(campaign_rows)}, words={total_words:,}, lex3={total_lex3:,} ({mean_lex_ratio:.1%}), "
        f"mean_conf={mean_conf:.3f}, bboxes={total_bboxes:,}, tiers={dict(tier_counts)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
