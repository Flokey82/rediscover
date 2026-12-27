"""Unified Stage 0 -> Stage 4 OCR Escalation Ladder.

Automatically selects the cheapest recovery method that yields a lexically plausible transcription,
escalating only when the fast visual probes or unsupervised corpus-lexicon score (`lex3`) indicate a problem:

  Stage 0 (Fast probe, ~0.2-2s):
    - `isolate_parchment_clean()` (with dark-ink hole filling) + `probe_contrast_uniformity()` (grid contrast
      & neighbor-falloff detector for patchy/washed-out ink) + `segment_orientation_layers()` (glyph-level
      multi-direction separation).
  Stage 1 (Cheap default pass):
    - Primary HTR model (`hebrew_genizah_ft` / `hebrew_biblia` for Hebrew/JA; `arabic_tarima` for Arabic)
      on clean cropped parchment (if single-direction) or each leveled orientation layer (+ 0°/180° check
      on non-horizontal layers).
  Stage 2 (Targeted contrast rescue — only if Stage 0 flagged patchy/faint contrast OR a layer has weak `lex3`):
    - Escalates the weak layer/page to `local_sauvola` (and `retinex_log` when stained/patchy), keeping
      whichever variant maximizes `lexical_page_score`.
  Stage 3 (Edge-case rescue — only if page `lex3 < 5` or a non-horizontal layer yielded near-zero text):
    - 3a. Mirror-image offset rescue (`mirror=True` + `local_sauvola` / `retinex_log`, catches Bodl. d 66/49).
    - 3b. Cross-script probe (tries Arabic `arabic_tarima` + `strikethrough_clean` if Hebrew yielded `lex3 < 5`,
          catching verso/catalog script mismatches like Bodl. e 74/57).
    - 3c. Curved flow-line ribbon fallback (`reconstruct_flow`) on low-yield non-horizontal margins.
  Stage 4 (Yelp & investigation queue):
    - If still below legibility threshold after Stages 0-3, marks `needs_investigation=True` with structured
      diagnostics and optionally appends a record to `data/eval/ocr_needs_investigation.jsonl`.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from rediscover.ocr.adapters.kraken_wsl import (
    KRAKEN_MODELS,
    default_hebrew_kraken_preset,
    default_kraken_preset_for_script,
    resolve_blla_device,
    resolve_kraken_model,
    resolve_rec_device,
    resolve_model_version_meta,
    resolve_seg_model_version_meta,
    transcribe_page_kraken_wsl,
)
from rediscover.ocr.flowlines import reconstruct_flow
from rediscover.ocr.layout import (
    _load_bgr,
    detect_and_level_tilted_scrap,
    detect_and_split_postcard_orientations,
    detect_archival_color_calibration_target,
    detect_bifolium_gutter,
    detect_detached_fragments,
    enhance_patch_variants,
    erase_non_parchment_mat,
    estimate_line_pitch_and_scale,
    flatten_sheet_uvdoc,
    isolate_mounted_papyrus_and_mask_tags,
    isolate_parchment_clean,
    normalize_oversized_display_hand,
    probe_contrast_uniformity,
    probe_ink_chromaticity,
    segment_orientation_layers,
    split_bifolium_leaves,
)
from rediscover.ocr.lexicon import evaluate_ctc_coherence_gate, lexical_page_score, lexicon_hits
from rediscover.ocr.preprocess import score_ocr_page_unsupervised
from rediscover.ocr.schema import OcrPage

# Signature of injectable OCR runner: (bgr_image, preset_name, rtl) -> OcrPage
OcrRunnerFn = Callable[[np.ndarray, str, bool], OcrPage]


def _default_kraken_runner(
    bgr: np.ndarray,
    preset: str,
    rtl: bool,
    *,
    seg_model_path: str | None = None,
    seg_device: str | None = None,
    rec_device: str | None = None,
    threads: int = 8,
) -> OcrPage:
    model_info = KRAKEN_MODELS.get(preset) or resolve_kraken_model(preset=preset)
    script = str(model_info.get("script") or "hebrew")
    fd, tmp_name = tempfile.mkstemp(suffix=".png", prefix="esc_krk_")
    os.close(fd)
    tp = Path(tmp_name)
    try:
        cv2.imwrite(str(tp), bgr)
        try:
            from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm

            return transcribe_page_kraken_warm(
                tp,
                page_num=1,
                model_path=model_info["path"],
                seg_model_path=seg_model_path,
                seg_device=seg_device,
                rec_device=rec_device,
                script=script,
                rtl=rtl,
                decode_mode="greedy",
                threads=threads,
            )
        except Exception:
            return transcribe_page_kraken_wsl(
                tp, page_num=1, model_path=model_info["path"], rtl=rtl, seg_model_path=seg_model_path
            )
    finally:
        tp.unlink(missing_ok=True)


def _default_kraken_runner_legacy(bgr: np.ndarray, preset: str, rtl: bool, *, threads: int = 8) -> OcrPage:
    """Classical Kraken `binarize + segment` fallback when neural `blla` drops lines on macro scraps."""
    model_info = KRAKEN_MODELS.get(preset) or resolve_kraken_model(preset=preset)
    script = str(model_info.get("script") or "hebrew")
    fd, tmp_name = tempfile.mkstemp(suffix=".png", prefix="esc_leg_")
    os.close(fd)
    tp = Path(tmp_name)
    try:
        cv2.imwrite(str(tp), bgr)
        try:
            from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm

            return transcribe_page_kraken_warm(
                tp,
                page_num=1,
                model_path=model_info["path"],
                seg_device="cpu",
                script=script,
                rtl=rtl,
                legacy_segment=True,
                decode_mode="greedy",
                threads=threads,
            )
        except Exception:
            return transcribe_page_kraken_wsl(tp, page_num=1, model_path=model_info["path"], rtl=rtl, legacy_segment=True)
    finally:
        tp.unlink(missing_ok=True)


def _run_warm_beam_pass(
    bgr: np.ndarray,
    preset: str,
    script: str,
    rtl: bool,
    *,
    legacy_segment: bool = False,
    seg_model_path: str | None = None,
    seg_device: str | None = None,
    rec_device: str | None = None,
    lexicon_json: Path | None = None,
    bigrams_json: Path | None = None,
    ensemble_model_path: str | None = None,
    ensemble_weight: float = 0.35,
    threads: int = 8,
) -> OcrPage | None:
    """Run ONE warm CTC Prefix Beam Search + Historical Bigram LM pass on a winning block image."""
    model_info = KRAKEN_MODELS.get(preset) or resolve_kraken_model(preset=preset)
    fd, tmp_name = tempfile.mkstemp(suffix=".png", prefix="esc_beam_")
    os.close(fd)
    tp = Path(tmp_name)
    try:
        cv2.imwrite(str(tp), bgr)
        from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm

        return transcribe_page_kraken_warm(
            tp,
            page_num=1,
            model_path=model_info["path"],
            seg_model_path=seg_model_path,
            seg_device=seg_device,
            rec_device=rec_device,
            script=script,
            rtl=rtl,
            legacy_segment=legacy_segment,
            decode_mode="beam",
            lexicon_json=lexicon_json,
            bigrams_json=bigrams_json,
            ensemble_model_path=ensemble_model_path,
            ensemble_weight=ensemble_weight,
            threads=threads,
        )
    except Exception:
        return None
    finally:
        tp.unlink(missing_ok=True)


def recommend_synth_mode_from_probe(
    contrast_probe: dict[str, Any] | None,
    *,
    mat_removed_frac: float = 0.0,
    multi_directional: bool = False,
) -> dict[str, Any]:
    """Recommend Clean Human-GT vs Wave 3 Synthetic-Hardened (+ Wave 4 BLLA) from Stage-0 probes.

    Pure, deterministic heuristic grounded in Synth Lab empirical failure clusters
    (`data/eval/wave4_synth_weights_genizah.json`). Always transparent: when synthetic-augmented
    models are recommended, `recommended_synthetic_augmented` is explicitly True with concrete reasons.
    """
    cp = contrast_probe or {}
    glob_c = float(cp.get("global_contrast", 0.55) or 0.0)
    low_f = float(cp.get("low_contrast_frac", 0.0) or 0.0)
    cv_c = float(cp.get("contrast_cv", 0.0) or 0.0)
    nb_drop = float(cp.get("max_neighbor_drop", 0.0) or 0.0)
    bg_std = float(cp.get("bg_std", 15.0) or 0.0)
    is_faint = bool(cp.get("is_globally_faint", False))
    is_likely_blank = bool(cp.get("is_likely_blank", False))
    needs_rescue = bool(cp.get("needs_contrast_rescue", False))

    if is_likely_blank:
        return {
            "damage_score": 0,
            "damage_level": "blank",
            "is_likely_blank": True,
            "recommended_variant": "clean",
            "recommended_synthetic_augmented": False,
            "recommend_wave4_blla": False,
            "recommended_seg_model": "stock_blla",
            "reasons": ["blank or near-empty leaf (no substantive ink tiles detected)"],
            "summary": "Stage-0 detected a blank/flyleaf or verso-only scan (0/100 damage) — skip or verify manually before OCR.",
        }

    score = 0.0
    reasons: list[str] = []

    if is_faint or glob_c < 0.22:
        score += 45.0
        reasons.append(f"globally faint ink (contrast={glob_c:.2f})")
    elif glob_c < 0.36:
        score += 22.0
        reasons.append(f"low ink contrast ({glob_c:.2f})")

    if nb_drop >= 0.45 or cv_c >= 0.25:
        score += 28.0
        reasons.append(f"patchy staining/washout (neighbor_drop={nb_drop:.2f}, cv={cv_c:.2f})")
    elif nb_drop >= 0.34 or cv_c >= 0.18:
        score += 15.0
        reasons.append(f"uneven local contrast (cv={cv_c:.2f})")

    if low_f >= 0.35:
        score += 24.0
        reasons.append(f"large faded zones ({int(round(low_f * 100))}% tiles weak)")
    elif low_f >= 0.15:
        score += 12.0
        reasons.append(f"partial faded zone ({int(round(low_f * 100))}% tiles weak)")

    if bg_std >= 38.0:
        score += 14.0
        reasons.append(f"heavy substrate staining/clutter (bg_std={bg_std:.1f})")
    elif bg_std >= 28.0:
        score += 7.0
        reasons.append(f"textured/aged substrate (bg_std={bg_std:.1f})")

    if mat_removed_frac >= 0.22:
        score += 12.0
        reasons.append(f"archival mount/mat framing ({int(round(mat_removed_frac * 100))}% border)")

    if needs_rescue and score < 30.0:
        score = 30.0
        if not reasons:
            reasons.append("Stage-0 contrast rescue flag triggered")

    damage_score = int(round(min(100.0, max(0.0, score))))
    if damage_score >= 52:
        damage_level = "severe"
        rec_variant = "synth"
    elif damage_score >= 28:
        damage_level = "moderate"
        rec_variant = "synth"
    else:
        damage_level = "low"
        rec_variant = "clean"

    rec_wave4_blla = bool(
        damage_score >= 48
        or mat_removed_frac >= 0.20
        or multi_directional
        or bg_std >= 36.0
    )

    if rec_variant == "synth":
        summary = (
            f"Stage-0 detected {damage_level} damage ({damage_score}/100: {', '.join(reasons[:2])}) — "
            "Wave 3 Synthetic-Hardened model recommended (synthetic_augmented: True)."
        )
    else:
        summary = (
            f"Stage-0 detected crisp/low-damage scan ({damage_score}/100, contrast={glob_c:.2f}) — "
            "Clean Human-GT model recommended (zero synthetic augmentation)."
        )

    return {
        "damage_score": damage_score,
        "damage_level": damage_level,
        "is_likely_blank": False,
        "recommended_variant": rec_variant,
        "recommended_synthetic_augmented": rec_variant == "synth",
        "recommend_wave4_blla": rec_wave4_blla,
        "recommended_seg_model": "blla_wave4_archival" if rec_wave4_blla else "stock_blla",
        "recommended_commercial_seg_model": "blla_wave7_commercial" if rec_wave4_blla else "stock_blla",
        "reasons": reasons,
        "summary": summary,
    }


def probe_stage0_damage_for_image(image_path: Path | str) -> dict[str, Any]:
    """Run a fast (~0.25s) Stage-0 damage & mat probe without invoking OCR."""
    t0 = time.perf_counter()
    p = Path(image_path)
    raw = _load_bgr(p)
    h0, w0 = raw.shape[:2]
    # Downscale giant IIIF scans for sub-second interactive Stage-0 probing
    max_side = 1400
    if max(h0, w0) > max_side:
        sc = max_side / float(max(h0, w0))
        work = cv2.resize(raw, (max(16, int(w0 * sc)), max(16, int(h0 * sc))), interpolation=cv2.INTER_AREA)
    else:
        work = raw
    cal_target = detect_archival_color_calibration_target(work)
    pap_work, pap_meta = isolate_mounted_papyrus_and_mask_tags(work)
    probe_img = pap_work if pap_meta.get("applied") else work
    _, disp_meta = normalize_oversized_display_hand(probe_img)
    pc_raw = detect_and_split_postcard_orientations(probe_img)
    pc_meta = {
        "is_split_orientation_postcard": bool(pc_raw.get("is_split_orientation_postcard", False)),
        "split_x": pc_raw.get("split_x"),
        "left_vh_ratio": pc_raw.get("left_vh_ratio"),
        "right_vh_ratio": pc_raw.get("right_vh_ratio"),
        "n_panels": len(pc_raw.get("panels") or []),
    }
    parch_raw, mask, _ = isolate_parchment_clean(probe_img)
    mat_removed_frac = round(1.0 - float((mask > 0).mean()), 4) if mask is not None and mask.size else 0.0
    parch = erase_non_parchment_mat(parch_raw, mask)
    cp = probe_contrast_uniformity(parch, mask)
    rec = recommend_synth_mode_from_probe(cp, mat_removed_frac=mat_removed_frac)
    rec["contrast_probe"] = cp
    rec["mat_removed_frac"] = mat_removed_frac
    rec["is_calibration_target"] = bool(cal_target.get("is_calibration_target", False))
    rec["calibration_target_meta"] = cal_target
    rec["papyrus_mount_meta"] = pap_meta
    rec["oversized_display_meta"] = disp_meta
    rec["is_split_orientation_postcard"] = pc_meta["is_split_orientation_postcard"]
    rec["postcard_split_meta"] = pc_meta
    rec["sec"] = round(time.perf_counter() - t0, 3)
    return rec


def _pad_parchment(bgr: np.ndarray, pad_frac: float = 0.05) -> np.ndarray:
    """Add parchment-median border margin so Kraken's neural `blla` never drops lines touching torn edges."""
    h, w = bgr.shape[:2]
    pad = max(28, min(64, int(min(h, w) * pad_frac)))
    med = tuple(int(np.median(bgr[:, :, c])) for c in range(3))
    return cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=med)


def _score_page(page: OcrPage, script: str) -> tuple[float, int]:
    """Return `(combined_score, lex3_hits)` using multi-script corpus lexicon + tiny generic tie-breaker."""
    sc_low = (script or "hebrew").strip().lower()
    if sc_low in {
        "hebrew", "arabic", "persian", "ottoman", "syriac", "greek", "latin",
        "sanskrit", "devanagari", "german", "european", "english",
        "coptic", "armenian", "ethiopic", "geez", "cyrillic", "slavonic",
    }:
        hits = lexicon_hits(page.text, sc_low)
        sc = lexical_page_score(page.text, page.confidence, sc_low)
        tie = 0.01 * score_ocr_page_unsupervised(page, script=sc_low)
        return round(sc + tie, 4), int(hits["lex3"])
    return round(score_ocr_page_unsupervised(page, script=sc_low), 4), len(page.text.split())


def _append_investigation_record(log_path: Path, record: dict[str, Any]) -> None:
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


# Empirically verified Stage 3e specialist line-crop rescue routing (from Line-Crop Arena + European Script Atlas):
# - Early Modern European (`european`): LightOnOCR-3-4B jumped hard lines 0.427 -> 0.710 (18.0% CER, 2.4s/ln, 7W/0L/1T)
# - Medieval Latin (`latin`): Medusa0.1Line-9B is the ONLY VLM reading MUFI sigla blind (halves CER on Charters/Uncialis)
# - Preset-aware overrides pair German Kanzleischrift -> Medusa0.1Line-9B (6.8% CER) and
#   19th-c. German Kurrent -> LightOnOCR-3-1B-German-Kurrent (0.5% CER / 0.984 tri_f1!)
# - Hebrew & Arabic are STRICTLY EXCLUDED here (blind VLMs hallucinate on rapid Genizah/Fatimid cursive!).
SPECIALIST_LINE_RESCUE_POLICY: dict[str, dict[str, Any]] = {
    "european": {
        "models": ("LightOnOCR-3-4B", "Medusa0.1Line-9B", "LightOnOCR-3-1B-German-Kurrent"),
        "mode": "ocr_direct",
        "conf_threshold": 0.80,
        "min_uncertain": 2,
        "max_lines_per_block": 30,
    },
    "german": {
        "models": ("LightOnOCR-3-1B-German-Kurrent", "Medusa0.1Line-9B", "LightOnOCR-3-4B"),
        "mode": "ocr_direct",
        "conf_threshold": 0.80,
        "min_uncertain": 2,
        "max_lines_per_block": 30,
    },
    "latin": {
        "models": ("Medusa0.1Line-9B",),
        "mode": "ocr_direct",
        "conf_threshold": 0.72,
        "min_uncertain": 3,
        "max_lines_per_block": 16,
    },
}

PRESET_LINE_RESCUE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "german_kanzlei_ft": ("Medusa0.1Line-9B", "LightOnOCR-3-4B"),
    "german_kurrent_ft": ("LightOnOCR-3-1B-German-Kurrent", "LightOnOCR-3-4B"),
    "western_early_modern_ft": ("LightOnOCR-3-4B", "Medusa0.1Line-9B"),
}

_CACHED_VISUAL_ROUTER: Any = None
_CACHED_VISUAL_ROUTER_LOADED: bool = False


def _get_cached_visual_router() -> Any:
    """Lazy-load the 4.03 MB MobileNetV3-Small ONNX multi-script router once per process."""
    global _CACHED_VISUAL_ROUTER, _CACHED_VISUAL_ROUTER_LOADED
    if not _CACHED_VISUAL_ROUTER_LOADED:
        _CACHED_VISUAL_ROUTER_LOADED = True
        try:
            from rediscover.ocr.script_router import load_best_router

            _CACHED_VISUAL_ROUTER = load_best_router(prefer_cnn=True)
        except Exception:
            _CACHED_VISUAL_ROUTER = None
    return _CACHED_VISUAL_ROUTER


def _cap_working_resolution(
    parch: np.ndarray,
    mask: np.ndarray,
    *,
    max_side: int = 2800,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Safely downscale giant archival scans (e.g. 6500px panoramic charters) to keep Kraken + CTC beam fast."""
    h, w = parch.shape[:2]
    longest = max(h, w)
    if longest <= max_side or max_side < 800:
        return parch, mask, 1.0
    scale = float(max_side) / float(longest)
    new_w = max(64, int(round(w * scale)))
    new_h = max(64, int(round(h * scale)))
    parch_s = cv2.resize(parch, (new_w, new_h), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return parch_s, mask_s, round(scale, 4)


def _map_route_id_to_escalation_spec(route_id: str, fallback_scripts: list[str] | None = None) -> dict[str, Any]:
    """Map an ONNX router `route_id` to `(route, script, kraken_preset, rtl, ocr_supported)`."""
    from rediscover.ocr.adapters.kraken_wsl import is_wsl_kraken_model_installed
    from rediscover.ocr.script_router import ROUTER_ROUTES

    rid = str(route_id or "").strip()
    rcfg = ROUTER_ROUTES.get(rid, {})
    if rid in {"german_kanzlei", "german_kurrent"}:
        esc_script = "german"
    elif rid in {"european_early_modern", "modern_cursive_19_20c"}:
        esc_script = "european"
    elif rid == "western_humanist_16c":
        esc_script = "latin"
    elif rid == "persian_nastaliq":
        esc_script = "arabic"
    else:
        esc_script = str(rcfg.get("script") or ((fallback_scripts or [""])[0])).strip().lower()

    cand_preset = str(rcfg.get("kraken_preset") or "")
    fb_preset = str(rcfg.get("kraken_fallback") or "")
    chosen_preset = cand_preset
    if chosen_preset and not is_wsl_kraken_model_installed(chosen_preset):
        if fb_preset and is_wsl_kraken_model_installed(fb_preset):
            chosen_preset = fb_preset
    if not chosen_preset and esc_script and rcfg.get("ocr_supported", True):
        chosen_preset = default_kraken_preset_for_script(esc_script)
    rtl = bool(rcfg.get("rtl", KRAKEN_MODELS.get(chosen_preset, {}).get("rtl", esc_script in {"hebrew", "arabic", "syriac"})))
    return {
        "route": rid,
        "script": esc_script,
        "kraken_preset": chosen_preset,
        "rtl": rtl,
        "ocr_supported": bool(rcfg.get("ocr_supported", True)),
    }


def extract_spatial_script_blocks(
    parch: np.ndarray,
    mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Extract clean spatial candidate splits (2-column vertical valley OR stacked horizontal bands)
    for block-level ONNX multi-script routing (e.g. Greek+Latin Psalters, Hebrew+Arabic Genizah).

    Returns a list of candidate split layouts, each with `axis`, `split_coord`, and `blocks`
    containing `(block_id, bbox, image_bgr)`.
    """
    h, w = parch.shape[:2]
    if min(h, w) < 280 or max(h, w) < 420:
        return []

    gray = cv2.cvtColor(parch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m_bool = (mask > 0) if (mask is not None and mask.shape[:2] == (h, w)) else np.ones((h, w), dtype=bool)
    k = max(13, int(min(h, w) * 0.025) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    hp_ink = np.clip((bg - gray) / 255.0, 0.0, 1.0)
    vals = hp_ink[m_bool]
    thr = max(0.07, min(0.24, float(np.percentile(vals, 92)) * 0.60)) if vals.size else 0.10
    ink_b = ((hp_ink > thr) & m_bool).astype(np.float32)

    layouts: list[dict[str, Any]] = []

    # 1. Vertical column valley split (left/right bilingual columns, e.g. Greek+Latin Psalter)
    if w >= 420 and (w / float(max(1, h))) >= 0.65:
        x_lo, x_hi = int(w * 0.30), int(w * 0.70)
        cw = max(24, int(w * 0.045))
        col_prof = np.convolve(ink_b.mean(axis=0), np.ones(cw, dtype=np.float32) / cw, mode="same")
        if x_hi > x_lo:
            seg = col_prof[x_lo:x_hi]
            min_v = float(seg.min())
            near = np.where(seg <= min_v + 0.002)[0]
            best_x = x_lo + int(near[len(near) // 2]) if near.size else (x_lo + int(np.argmin(seg)))
        else:
            best_x = w // 2
        if int(ink_b[:, :best_x].sum()) > 100 or int(ink_b[:, best_x:].sum()) > 100:
            layouts.append(
                {
                    "axis": "vertical_split",
                    "split_coord": int(best_x),
                    "blocks": [
                        {"zone_id": "left_col", "bbox": [0, 0, int(best_x), h], "image_bgr": parch[:, :best_x]},
                        {"zone_id": "right_col", "bbox": [int(best_x), 0, w, h], "image_bgr": parch[:, best_x:]},
                    ],
                }
            )
        else:
            mid_x = w // 2
            layouts.append(
                {
                    "axis": "vertical_split",
                    "split_coord": int(mid_x),
                    "blocks": [
                        {"zone_id": "left_half", "bbox": [0, 0, int(mid_x), h], "image_bgr": parch[:, :mid_x]},
                        {"zone_id": "right_half", "bbox": [int(mid_x), 0, w, h], "image_bgr": parch[:, mid_x:]},
                    ],
                }
            )

    # 2. Horizontal band valley split (top/bottom bilingual zones of unequal height, e.g. Hebrew+Arabic)
    if h >= 420 and (h / float(max(1, w))) >= 0.70:
        y_lo, y_hi = int(h * 0.25), int(h * 0.75)
        rh = max(44, int(h * 0.065))
        row_prof = np.convolve(ink_b.mean(axis=1), np.ones(rh, dtype=np.float32) / rh, mode="same")
        if y_hi > y_lo:
            seg = row_prof[y_lo:y_hi]
            min_v = float(seg.min())
            near = np.where(seg <= min_v + 0.002)[0]
            best_y = y_lo + int(near[len(near) // 2]) if near.size else (y_lo + int(np.argmin(seg)))
        else:
            best_y = h // 2
        if int(ink_b[:best_y, :].sum()) > 100 or int(ink_b[best_y:, :].sum()) > 100:
            layouts.append(
                {
                    "axis": "horizontal_split",
                    "split_coord": int(best_y),
                    "blocks": [
                        {"zone_id": "top_block", "bbox": [0, 0, w, int(best_y)], "image_bgr": parch[:best_y, :]},
                        {"zone_id": "bottom_block", "bbox": [0, int(best_y), w, h], "image_bgr": parch[best_y:, :]},
                    ],
                }
            )
        else:
            mid_y = h // 2
            layouts.append(
                {
                    "axis": "horizontal_split",
                    "split_coord": int(mid_y),
                    "blocks": [
                        {"zone_id": "top_half", "bbox": [0, 0, w, int(mid_y)], "image_bgr": parch[:mid_y, :]},
                        {"zone_id": "bottom_half", "bbox": [0, int(mid_y), w, h], "image_bgr": parch[mid_y:, :]},
                    ],
                }
            )

    return layouts


def route_blocks_and_layers_onnx(
    blocks: list[dict[str, Any]],
    *,
    router: Any = None,
    min_block_conf: float = 0.56,
    min_dim_px: int = 96,
) -> dict[str, Any]:
    """Run the fast 4 MB ONNX visual script router independently on each text block or orientation layer.

    Enables bilingual / multi-script pages (Greek+Latin, Hebrew+Arabic, Latin+Vernacular) to route
    each block or orientation layer to its own specialist Kraken preset instead of forcing a single
    page-level model across the whole folio.
    """
    rtr = router if router is not None else _get_cached_visual_router()
    if rtr is None or not blocks:
        return {"is_bilingual": False, "scripts_detected": [], "routed_blocks": []}

    routed: list[dict[str, Any]] = []
    distinct_confident_scripts: list[str] = []

    for idx, blk in enumerate(blocks):
        img = blk.get("image_bgr")
        if img is None or min(img.shape[:2]) < min_dim_px:
            continue
        try:
            res = rtr.route_image(img)
        except Exception:
            continue
        rid = str(res.get("recommended_route") or "")
        conf = float(res.get("confidence") or 0.0)
        spec = _map_route_id_to_escalation_spec(rid, res.get("scripts_detected"))
        entry = {
            "index": idx,
            "zone_id": str(blk.get("zone_id") or blk.get("block_id") or f"block_{idx + 1}"),
            "family": str(blk.get("family") or "h"),
            "bbox": blk.get("bbox"),
            "route": spec["route"],
            "script": spec["script"],
            "kraken_preset": spec["kraken_preset"],
            "rtl": spec["rtl"],
            "ocr_supported": spec["ocr_supported"],
            "conf": round(conf, 4),
            "confident": bool(conf >= min_block_conf and spec["script"] and spec["ocr_supported"]),
        }
        routed.append(entry)
        if entry["confident"] and spec["script"] not in distinct_confident_scripts:
            distinct_confident_scripts.append(spec["script"])

    return {
        "is_bilingual": len(distinct_confident_scripts) >= 2,
        "scripts_detected": distinct_confident_scripts,
        "routed_blocks": routed,
    }


def detect_half_and_half_script_split(
    parch: np.ndarray,
    auto_route_info: dict[str, Any] | None,
    *,
    mask: np.ndarray | None = None,
    min_half_conf: float = 0.52,
) -> dict[str, Any] | None:
    """Detect whether a single-piece folio splits cleanly into 2 different scripts (columns or stacked blocks).

    Uses ink-valley spatial block boundaries (`extract_spatial_script_blocks`) with fallback to
    exact midpoints so unequal-height Hebrew+Arabic or 2-column Greek+Latin folios split cleanly
    without slicing through a text block. Uses fast in-memory ONNX routing (~90 ms/block).
    """
    if not auto_route_info:
        return None
    whole_conf = float(auto_route_info.get("confidence") or 0.0)
    should_probe = bool(
        auto_route_info.get("is_mixed_script")
        or auto_route_info.get("two_column_script_split")
        or whole_conf < 0.78
    )
    if not should_probe:
        return None

    h, w = parch.shape[:2]
    if min(h, w) < 420 or max(h, w) < 600:
        return None

    router = _get_cached_visual_router()
    if router is None:
        return None

    layouts = extract_spatial_script_blocks(parch, mask)
    if not layouts:
        return None

    candidates: list[tuple[float, dict[str, Any]]] = []
    for lay in layouts:
        blks = lay["blocks"]
        if len(blks) != 2:
            continue
        rb = route_blocks_and_layers_onnx(blks, router=router, min_block_conf=min_half_conf, min_dim_px=96)
        rlist = rb["routed_blocks"]
        if len(rlist) != 2:
            continue
        r1, r2 = rlist[0], rlist[1]
        sc1, sc2 = r1["script"], r2["script"]
        c1, c2 = float(r1["conf"]), float(r2["conf"])
        if sc1 and sc2 and sc1 != sc2 and min(c1, c2) >= min_half_conf:
            avg_c = 0.5 * (c1 + c2)
            # Require either an improvement over whole-page conf OR explicit mixed-script/2-col flag
            flag_boost = bool(auto_route_info.get("is_mixed_script") or auto_route_info.get("two_column_script_split"))
            if avg_c >= max(min_half_conf + 0.04, whole_conf + 0.04) or (flag_boost and avg_c >= min_half_conf + 0.06):
                z_ids = (
                    ("top_half", "bottom_half")
                    if lay["axis"] == "horizontal_split"
                    else ("left_half", "right_half")
                )
                candidates.append(
                    (
                        avg_c,
                        {
                            "axis": lay["axis"],
                            "split_coord": lay["split_coord"],
                            "zones": [
                                {
                                    "zone_id": z_ids[0],
                                    "route": r1["route"],
                                    "script": sc1,
                                    "kraken_preset": r1["kraken_preset"],
                                    "rtl": r1["rtl"],
                                    "conf": round(c1, 3),
                                    "bbox": blks[0]["bbox"],
                                    "image_bgr": blks[0]["image_bgr"],
                                },
                                {
                                    "zone_id": z_ids[1],
                                    "route": r2["route"],
                                    "script": sc2,
                                    "kraken_preset": r2["kraken_preset"],
                                    "rtl": r2["rtl"],
                                    "conf": round(c2, 3),
                                    "bbox": blks[1]["bbox"],
                                    "image_bgr": blks[1]["image_bgr"],
                                },
                            ],
                            "avg_conf": round(avg_c, 3),
                        },
                    )
                )

    if not candidates:
        return None
    candidates.sort(key=lambda kv: kv[0], reverse=True)
    return candidates[0][1]


def auto_route_manuscript_image(
    image_path: Path | str,
    *,
    data_root: Path | None = None,
    enable_tiebreaker: bool = False,
) -> dict[str, Any]:
    """Run our 4.03 MB MobileNetV3-Small ONNX multi-script router (~225 ms CPU) to choose script, Kraken preset, and Stage 3e VLM."""
    from rediscover.ocr.adapters.kraken_wsl import is_wsl_kraken_model_installed
    from rediscover.ocr.script_router import ROUTER_ROUTES

    router = _get_cached_visual_router()
    if router is None:
        from rediscover.ocr.script_atlas import predict_european_script_route

        return predict_european_script_route(image_path, data_root=data_root or Path("data"))

    try:
        res = router.route_image(image_path, enable_tiebreaker=enable_tiebreaker)
    except TypeError:
        res = router.route_image(image_path)
    route_id = str(res.get("recommended_route") or "")
    rcfg = ROUTER_ROUTES.get(route_id, {})
    cand_preset = str(rcfg.get("kraken_preset") or res.get("kraken_preset") or "")
    fb_preset = str(rcfg.get("kraken_fallback") or "")
    # Automatically select installed specialist or fall back gracefully if a preset isn't trained yet
    chosen_preset = cand_preset
    if chosen_preset and not is_wsl_kraken_model_installed(chosen_preset):
        if fb_preset and is_wsl_kraken_model_installed(fb_preset):
            chosen_preset = fb_preset

    # Map route -> escalation script namespace (`german` for historic German Kanzlei/Kurrent,
    # `european` for early-modern non-German, `latin` for 16th-c. Humanist Latin, else canonical script)
    if route_id in {"german_kanzlei", "german_kurrent"}:
        esc_script = "german"
    elif route_id in {"european_early_modern", "modern_cursive_19_20c"}:
        esc_script = "european"
    elif route_id == "western_humanist_16c":
        esc_script = "latin"
    elif route_id == "persian_nastaliq":
        esc_script = "arabic"
    else:
        esc_script = str(rcfg.get("script") or (res.get("scripts_detected") or ["hebrew"])[0])

    return {
        "route": route_id,
        "label": str(res.get("route_label") or rcfg.get("label") or route_id),
        "backend": str(res.get("backend") or "mobilenetv3_onnx"),
        "confidence": float(res.get("confidence") or 0.0),
        "script": esc_script,
        "scripts_detected": res.get("scripts_detected") or [esc_script],
        "is_mixed_script": bool(res.get("is_mixed_script", False)),
        "two_column_script_split": bool(res.get("two_column_script_split", False)),
        "predicted_region": str(res.get("predicted_region") or ""),
        "predicted_century": res.get("predicted_century"),
        "rtl": bool(rcfg.get("rtl", res.get("rtl", False))),
        "ocr_supported": bool(rcfg.get("ocr_supported", res.get("ocr_supported", True))),
        "kraken_preset": chosen_preset or (default_kraken_preset_for_script(esc_script) if rcfg.get("ocr_supported", True) else ""),
        "preferred_preset": cand_preset,
        "stage3e_model": str(rcfg.get("vlm_rescue") or "none"),
        "tiebreaker": res.get("tiebreaker"),
        "top_routes": res.get("top_routes") or [],
        "nearest_hands": res.get("nearest_hands") or [],
        "nearest_manuscripts": [
            {
                "shelfmark": h.get("label") or h.get("item_id") or "",
                "script_class": h.get("route") or "",
                "century": h.get("century") or "",
                "similarity": h.get("similarity") or 0.0,
            }
            for h in (res.get("nearest_hands") or [])
        ],
    }

_SPECIALIST_CACHE: dict[str, tuple[float, str, str]] = {}  # cache_key -> (ts, model_id, lem_url)


def _pick_installed_specialist_model(script: str, preset: str = "") -> tuple[str, str]:
    """Return `(model_id, lemonade_url)` if a verified specialist HTR GGUF is installed in Lemonade, else `('', '')`."""
    sc = (script or "").strip().lower()
    pr = (preset or "").strip()
    policy = SPECIALIST_LINE_RESCUE_POLICY.get(sc)
    if not policy:
        return "", ""
    candidates = PRESET_LINE_RESCUE_OVERRIDES.get(pr, policy["models"])
    cache_key = f"{sc}:{pr}" if pr in PRESET_LINE_RESCUE_OVERRIDES else sc
    now = time.time()
    cached = _SPECIALIST_CACHE.get(cache_key)
    if cached and (now - cached[0]) < 60.0:
        return cached[1], cached[2]
    try:
        import httpx
        from rediscover.ocr.line_arena import _resolve_reachable_lemonade

        lem_url = _resolve_reachable_lemonade()
        r = httpx.get(f"{lem_url}/models", timeout=3.0)
        if r.status_code != 200:
            _SPECIALIST_CACHE[cache_key] = (now, "", "")
            return "", ""
        dl_ids = {str(m.get("id") or "") for m in r.json().get("data", []) if m.get("downloaded")}
        for cand in candidates:
            if cand in dl_ids:
                _SPECIALIST_CACHE[cache_key] = (now, cand, lem_url)
                return cand, lem_url
    except Exception:
        pass
    _SPECIALIST_CACHE[cache_key] = (now, "", "")
    return "", ""


def _ensure_lemonade_model_hot(model_id: str, lemonade_url: str) -> bool:
    """Load `model_id` onto GPU via Lemonade only if it is not already loaded hot."""
    try:
        import httpx
        from rediscover.ocr.line_arena import lemonade_load_model

        h = httpx.get(f"{lemonade_url}/health", timeout=4.0).json()
        for lm in h.get("all_models_loaded") or []:
            mn = str(lm.get("model_name") or "")
            ck = str(lm.get("checkpoint") or "")
            if mn == model_id or model_id.lower() in mn.lower() or model_id.lower() in ck.lower():
                return True
        lemonade_load_model(model_id, lemonade_url=lemonade_url, timeout=180.0)
        return True
    except Exception:
        return False


def _accept_specialist_line_rescue(orig_text: str, cand_text: str, script: str) -> bool:
    """Strict anti-hallucination gate before accepting a specialist VLM line replacement."""
    cand = (cand_text or "").strip()
    orig = (orig_text or "").strip()
    if len(cand) < 2:
        return False
    # Reject non-Latin script leakage on Latin/European lines (e.g. stray CJK/Arabic/Hebrew hallucinations)
    if script in {"latin", "european", "german"}:
        if re.search(r"[\u0590-\u06FF\u4E00-\u9FFF\u3040-\u30FF]", cand):
            return False
        latin_letters = len(re.findall(r"[A-Za-z\u00C0-\u024F]", cand))
        if latin_letters < max(2, int(len(cand) * 0.35)):
            return False
    # Length ratio guard against runaway hallucination or catastrophic truncation
    if len(orig) >= 8:
        ratio = len(cand) / float(len(orig))
        if ratio < 0.35 or ratio > 2.40:
            return False
    elif len(cand) > 40:
        return False
    return True


def _is_contrast_noise_explosion(
    base_page: OcrPage | None,
    cand_page: OcrPage,
    *,
    is_non_horizontal: bool = False,
) -> bool:
    """Reject fallback/contrast variants that turn blank paper grain or scanner stitching into dozens of 1-word specks."""
    cand_words = (cand_page.text or "").split()
    cand_conf = float(cand_page.confidence or 0.0)
    cand_lines = max(1, len(cand_page.lines or (cand_page.text or "").splitlines()))
    cand_wpl = len(cand_words) / float(cand_lines)

    # Universal paper-grain / stitching / blank-layer flood detectors:
    # - 18+ fragmented lines at low confidence (e.g. retinex/legacy seg on empty margins)
    # - 45+ fragmented 1-word micro-lines even at moderate confidence (e.g. CUDL white zigzag stitching: 164 lines, 1.4 wpl)
    # - 15+ lines at severe low confidence (< 0.42), which CTC beam turns into repeated 2-3 letter stop-words
    if cand_lines >= 18 and cand_wpl < 1.85 and cand_conf < 0.62:
        return True
    if cand_lines >= 45 and cand_wpl < 1.90 and cand_conf < 0.72:
        return True
    if cand_lines >= 15 and cand_conf < 0.42:
        return True
    if is_non_horizontal and cand_lines >= 10 and (cand_conf < 0.58 or cand_wpl < 1.65):
        return True

    if base_page is None:
        return False
    base_words = (base_page.text or "").split()
    if len(base_words) < 6 or float(base_page.confidence or 0.0) < 0.70:
        return False
    base_conf = float(base_page.confidence or 0.0)
    base_lines = max(1, len(base_page.lines or (base_page.text or "").splitlines()))
    # Classic blank-margin paper-grain explosion: confidence plummets while lines/words explode with 1-2 word fragments!
    if cand_conf < base_conf - 0.14:
        if cand_lines > max(20, int(base_lines * 1.8)):
            return True
        if len(cand_words) > int(len(base_words) * 2.0) and cand_wpl < 3.0:
            return True
    # Even if confidence drop is slightly smaller, extreme >3x line explosion of 1-2 word specks is always paper grain!
    if cand_lines > max(40, int(base_lines * 3.0)) and cand_wpl < 2.2:
        return True
    return False


def rescue_low_conf_lines_specialist(
    win_img: np.ndarray,
    lines_detail: list[dict[str, Any]],
    *,
    script: str,
    model_id: str = "",
    lemonade_url: str = "",
    line_infer_fn: Callable[[np.ndarray, dict[str, Any], str, str], str] | None = None,
) -> dict[str, Any]:
    """Run Stage 3e specialist HTR line-crop rescue on qualifying low-confidence lines in a winning block."""
    sc = (script or "").strip().lower()
    policy = SPECIALIST_LINE_RESCUE_POLICY.get(sc)
    if not policy or not lines_detail or win_img is None:
        return {"applied": False, "rescued_count": 0, "candidate_count": 0, "model": "", "text": ""}

    if line_infer_fn is None:
        if not model_id or not lemonade_url:
            model_id, lemonade_url = _pick_installed_specialist_model(sc)
        if not model_id or not lemonade_url:
            return {"applied": False, "rescued_count": 0, "candidate_count": 0, "model": "", "text": ""}

    conf_thr = float(policy["conf_threshold"])
    min_unc = int(policy["min_uncertain"])
    max_lines = int(policy["max_lines_per_block"])
    mode = str(policy["mode"])

    # Identify qualifying low-confidence lines (preserving exact original line order!)
    qual_indices: list[int] = []
    for idx, ln in enumerate(lines_detail):
        txt = str(ln.get("text") or "").strip()
        bbox = ln.get("bbox")
        conf = float(ln.get("conf", 1.0))
        uncs = ln.get("uncertain_chars") or []
        if not bbox or len(bbox) != 4 or len(txt) < 6:
            continue
        bbox_w = int(bbox[2]) - int(bbox[0])
        bbox_h = max(1, int(bbox[3]) - int(bbox[1]))
        if bbox_w < 60 or (len(txt.split()) < 2 and len(txt) < 10):
            continue
        # Never overwrite already-Tier-1 lines (`conf >= 0.88`), and scale uncertain-char trigger with line length
        # so 150-char panoramic charters at 95% confidence aren't unnecessarily sent to VLM downsampling!
        if conf >= 0.88:
            continue
        if (bbox_w / float(bbox_h)) > 45.0 and conf >= 0.78:
            continue
        unc_ratio_ok = len(uncs) >= max(min_unc, int(len(txt) * 0.06))
        if conf < conf_thr or unc_ratio_ok:
            qual_indices.append(idx)

    if not qual_indices:
        return {"applied": False, "rescued_count": 0, "candidate_count": 0, "model": model_id, "text": ""}

    # If more qualifying lines than budget, prioritize the lowest-confidence ones first
    if len(qual_indices) > max_lines:
        qual_indices = sorted(qual_indices, key=lambda i: float(lines_detail[i].get("conf", 1.0)))[:max_lines]
    qual_set = set(qual_indices)

    if line_infer_fn is None:
        if not _ensure_lemonade_model_hot(model_id, lemonade_url):
            return {"applied": False, "rescued_count": 0, "candidate_count": len(qual_set), "model": model_id, "text": ""}

    from rediscover.ocr.line_arena import _crop_line_strip, _run_lemonade_single_line

    new_lines: list[str] = []
    rescued = 0
    for idx, ln in enumerate(lines_detail):
        orig_txt = str(ln.get("text") or "").strip()
        if idx not in qual_set:
            if orig_txt:
                new_lines.append(orig_txt)
            continue
        crop = _crop_line_strip(win_img, ln["bbox"], pad_x=18, pad_y=14, min_height=72)
        if crop is None:
            if orig_txt:
                new_lines.append(orig_txt)
            continue

        cand_txt = ""
        if line_infer_fn is not None:
            cand_txt = line_infer_fn(crop, ln, model_id or policy["models"][0], mode)
        else:
            fd, tname = tempfile.mkstemp(suffix=".png", prefix="s3e_line_")
            os.close(fd)
            tp = Path(tname)
            try:
                cv2.imwrite(str(tp), crop)
                fake_item = {"script": sc, "kraken_beam": orig_txt, "kraken_hint": orig_txt}
                cand_txt, _sec, err = _run_lemonade_single_line(
                    fake_item,
                    tp,
                    model_id=model_id,
                    mode=mode,
                    lemonade_url=lemonade_url,
                )
                if err:
                    cand_txt = ""
            finally:
                tp.unlink(missing_ok=True)

        if _accept_specialist_line_rescue(orig_txt, cand_txt, sc):
            new_lines.append(cand_txt.strip())
            rescued += 1
        elif orig_txt:
            new_lines.append(orig_txt)

    return {
        "applied": rescued > 0,
        "rescued_count": rescued,
        "candidate_count": len(qual_set),
        "model": model_id or policy["models"][0],
        "text": "\n".join(new_lines),
    }


def escalate_ocr_page(
    image_path: Path | str,
    *,
    script: str = "hebrew",  # hebrew | arabic | latin | european | greek | syriac | auto
    kraken_preset: str | None = None,
    rtl: bool = True,
    allow_stage2_contrast: bool = True,
    allow_stage3_edge_cases: bool = True,
    min_acceptable_lex3: int = 6,
    investigation_log_path: Path | None = None,
    runner: OcrRunnerFn | None = None,
    allow_bifolium_split: bool = True,
    allow_detached_split: bool = True,
    allow_zone_split: bool = True,
    allow_block_routing: bool = True,
    enable_uvdoc_flatten: bool | None = None,
    max_working_side: int = 2800,
    use_beam: bool = True,
    beam_lexicon_json: Path | None = None,
    beam_bigrams_json: Path | None = None,
    enable_line_rescue: bool = True,
    auto_route: bool = False,
    seg_model_path: str | None = None,
    seg_model_id: str = "stock_blla",
    seg_device: str | None = None,
    rec_device: str | None = None,
    threads: int = 8,
) -> dict[str, Any]:
    """Run the unified Stage 0 -> Stage 4 OCR escalation ladder on a manuscript scan."""
    eff_seg_path = (seg_model_path or "").strip() or None
    eff_seg_device = resolve_blla_device(seg_device)
    eff_rec_device = resolve_rec_device(rec_device)
    captured_provenance_by_preset: dict[str, dict[str, Any]] = {}

    def _capture_runner(base_fn: OcrRunnerFn) -> OcrRunnerFn:
        def _wrapped(bgr: np.ndarray, preset: str, r: bool) -> OcrPage:
            pg = base_fn(bgr, preset, r)
            prov = (pg.metadata or {}).get("model_provenance")
            if isinstance(prov, dict) and prov:
                key = str(prov.get("preset_id") or preset or "")
                if key:
                    captured_provenance_by_preset[key] = dict(prov)
            return pg

        return _wrapped

    if runner is not None:
        run_ocr = _capture_runner(runner)
    else:
        run_ocr = _capture_runner(
            lambda bgr, preset, r: _default_kraken_runner(
                bgr,
                preset,
                r,
                seg_model_path=eff_seg_path,
                seg_device=eff_seg_device,
                rec_device=eff_rec_device,
                threads=threads,
            )
        )
    img_path = Path(image_path)
    trace: list[dict[str, Any]] = []
    auto_route_info: dict[str, Any] | None = None
    primary_script = (script or "hebrew").strip().lower()
    req_preset = (kraken_preset or "").strip()
    parent_auto_routed = bool(auto_route or primary_script == "auto" or req_preset == "auto")

    # Stage 0a (optional): 225 ms MobileNetV3-Small ONNX multi-script auto-router (+ Wave C Top-2 tie-breaker when conf < 0.78)
    if parent_auto_routed:
        try:
            auto_route_info = auto_route_manuscript_image(img_path, enable_tiebreaker=(runner is None))
            primary_script = str(auto_route_info.get("script") or "hebrew").strip().lower()
            req_preset = str(auto_route_info.get("kraken_preset") or "")
            rtl = bool(auto_route_info.get("rtl", rtl))
            trace.append(
                {
                    "stage": "stage0a_onnx_visual_router",
                    "route": auto_route_info.get("route"),
                    "script": primary_script,
                    "preset": req_preset,
                    "ocr_supported": auto_route_info.get("ocr_supported", True),
                    "confidence": auto_route_info.get("confidence"),
                    "backend": auto_route_info.get("backend"),
                    "is_mixed_script": auto_route_info.get("is_mixed_script"),
                    "tiebreaker": auto_route_info.get("tiebreaker"),
                }
            )
            if auto_route_info.get("ocr_supported") is False and not (kraken_preset and kraken_preset.strip().lower() != "auto"):
                route_id = str(auto_route_info.get("route") or primary_script)
                route_conf = round(float(auto_route_info.get("confidence") or 0.0), 4)
                reason = f"unsupported_ocr_script({primary_script}:{route_id},conf={route_conf:.2f})"
                yelp_msg = (
                    f"TRIAGE ONLY: detected '{primary_script}' ({route_id}, conf={route_conf:.2f}) — "
                    "no HTR model is installed for this script yet."
                )
                if investigation_log_path is not None:
                    _append_investigation_record(
                        investigation_log_path,
                        {
                            "logged_at": datetime.now(timezone.utc).isoformat(),
                            "image_path": str(img_path),
                            "requested_script": primary_script,
                            "detected_script": primary_script,
                            "preset": "",
                            "ocr_supported": False,
                            "route": route_id,
                            "confidence": route_conf,
                            "reasons": [reason],
                        },
                    )
                return {
                    "mode": "triage_only_unsupported_script",
                    "engine": "onnx_script_router:triage_only",
                    "model_used": "ONNX Script Router (triage-only)",
                    "requested_script": primary_script,
                    "detected_script": primary_script,
                    "ocr_supported": False,
                    "auto_route": auto_route_info,
                    "highest_stage": "stage0a_triage_only_unsupported_script",
                    "contrast_probe": {},
                    "multi_directional": False,
                    "block_count": 0,
                    "blocks": [],
                    "degraded_rescues": [],
                    "edge_rescues": [],
                    "total_words": 0,
                    "total_lex3": 0,
                    "mean_confidence": route_conf,
                    "needs_investigation": True,
                    "investigation_reasons": [reason],
                    "yelp": yelp_msg,
                    "combined_text": "",
                    "trace": trace,
                    "escalation_trace": trace,
                }
        except Exception as exc:
            trace.append({"stage": "stage0a_onnx_visual_router", "error": str(exc)})
            if primary_script == "auto":
                primary_script = "hebrew"
            if req_preset == "auto":
                req_preset = ""

    if primary_script in {"persian", "ottoman"}:
        primary_script = "arabic"
    primary_preset = req_preset or default_kraken_preset_for_script(primary_script)
    if primary_preset in KRAKEN_MODELS:
        rtl = bool(KRAKEN_MODELS[primary_preset].get("rtl", rtl))

    bgr_full = _load_bgr(img_path)

    # ------------------------------------------------------------------ Stage 0: Optional UVDoc Pre-Crop Flattening + Fast Probes
    use_uvdoc = (
        bool(enable_uvdoc_flatten)
        if enable_uvdoc_flatten is not None
        else (os.environ.get("REDISCOVER_ENABLE_UVDOC", "").strip().lower() in {"1", "true", "yes"})
    )
    if use_uvdoc:
        bgr_full, uv_meta = flatten_sheet_uvdoc(bgr_full, threads=min(5, max(1, int(threads))))
        trace.append({"stage": "stage0_uvdoc_flatten", **uv_meta})

    parch_raw, mask, crop_box = isolate_parchment_clean(bgr_full)
    # Paint out jagged bright-blue / dark scanner mat corners & interior blue holes with smooth parchment median
    # so red-channel / Sauvola filters NEVER turn mat corners into pitch-black border blobs!
    parch = erase_non_parchment_mat(parch_raw, mask)
    # Auto-level rectangular scraps slipped diagonally (12°-78°) into museum sleeves (e.g. ENA NS 8.12 at -44°!)
    parch, mask, deskew_deg = detect_and_level_tilted_scrap(parch, mask)
    # Safe working-resolution cap so 6500px panoramic charters don't stall Kraken + CTC beam
    orig_hw = (int(parch.shape[0]), int(parch.shape[1]))
    parch, mask, res_scale = _cap_working_resolution(parch, mask, max_side=max_working_side)
    if res_scale < 1.0:
        bgr_full = cv2.resize(
            bgr_full,
            (max(64, int(round(bgr_full.shape[1] * res_scale))), max(64, int(round(bgr_full.shape[0] * res_scale)))),
            interpolation=cv2.INTER_AREA,
        )
        trace.append(
            {
                "stage": "stage0_resolution_cap",
                "orig_hw": list(orig_hw),
                "capped_hw": [int(parch.shape[0]), int(parch.shape[1])],
                "scale": res_scale,
            }
        )

    # Stage 0b: Open 2-page bifolium / facing-page spread detection (e.g. T-S Ar.47.145, Or.1080 3.39,
    # Wellcome MS Arabic 47/127). Splits along the physical gutter so each leaf gets independent
    # orientation, contrast, provenance, and exact reading order!
    if allow_bifolium_split:
        bif = detect_bifolium_gutter(parch, mask)
        if bif["is_bifolium"]:
            leaves = split_bifolium_leaves(parch, mask, bif["split_x"], rtl=rtl)
            leaf_blocks: list[dict[str, Any]] = []
            leaf_sections: list[str] = []
            leaf_plain_texts: list[str] = []
            leaf_traces: list[dict[str, Any]] = list(trace) + [{"stage": "stage0b_bifolium_split", **bif}]
            leaf_rescues: list[str] = [f"bifolium_split(x={bif['split_x']},frac={bif['split_frac']})"]
            total_lex3_b = 0
            total_words_b = 0
            confs_b: list[float] = []
            stages_b: list[str] = []
            scripts_b: list[str] = []
            models_b: list[str] = []
            child_provs_b: list[dict[str, Any]] = []
            child_reasons_b: list[str] = []

            for lf in leaves:
                fd_l, tname_l = tempfile.mkstemp(suffix=".png", prefix=f"bif_{lf['side']}_")
                os.close(fd_l)
                tp_l = Path(tname_l)
                try:
                    cv2.imwrite(str(tp_l), lf["image_bgr"])
                    use_child_auto = bool(parent_auto_routed and runner is None)
                    lr = escalate_ocr_page(
                        tp_l,
                        script="auto" if use_child_auto else primary_script,
                        kraken_preset=None if use_child_auto else primary_preset,
                        rtl=rtl,
                        allow_stage2_contrast=allow_stage2_contrast,
                        allow_stage3_edge_cases=allow_stage3_edge_cases,
                        min_acceptable_lex3=max(3, min_acceptable_lex3 // 2),
                        investigation_log_path=None,
                        runner=runner,
                        allow_bifolium_split=False,
                        allow_detached_split=False,
                        allow_zone_split=False,
                        allow_block_routing=allow_block_routing,
                        max_working_side=max_working_side,
                        use_beam=use_beam,
                        beam_lexicon_json=beam_lexicon_json,
                        beam_bigrams_json=beam_bigrams_json,
                        enable_line_rescue=enable_line_rescue,
                        auto_route=use_child_auto,
                        seg_model_path=eff_seg_path,
                        seg_model_id=seg_model_id,
                        seg_device=eff_seg_device,
                        threads=threads,
                    )
                finally:
                    tp_l.unlink(missing_ok=True)

                for blk in lr.get("blocks") or []:
                    bcopy = dict(blk)
                    bcopy["block_id"] = f"{lf['leaf_id']}__{blk.get('block_id', 'blk')}"
                    bcopy["kind"] = f"{lf['side']}_leaf:{blk.get('kind', 'main_horizontal')}"
                    bcopy["script"] = blk.get("script") or lr.get("detected_script", primary_script)
                    leaf_blocks.append(bcopy)
                    if blk.get("text"):
                        leaf_plain_texts.append(str(blk["text"]))
                ltxt = (lr.get("combined_text") or "").strip()
                if ltxt:
                    hdr = f"=== [{lf['leaf_id'].upper()}] ({lr.get('detected_script', primary_script)}, {lr.get('model_used', primary_preset)}, lex3={lr.get('total_lex3', 0)}) ==="
                    leaf_sections.append(f"{hdr}\n{ltxt}")
                total_lex3_b += int(lr.get("total_lex3") or 0)
                total_words_b += int(lr.get("total_words") or 0)
                if lr.get("total_words"):
                    confs_b.append(float(lr.get("mean_confidence") or 0.0))
                stages_b.append(str(lr.get("highest_stage") or "stage1_default"))
                scripts_b.append(str(lr.get("detected_script") or primary_script))
                models_b.append(str(lr.get("model_used") or f"Kraken ({primary_preset})"))
                if isinstance(lr.get("model_provenance"), dict):
                    child_provs_b.append(lr["model_provenance"])
                child_reasons_b.extend(f"{lf['side']}:{rs}" for rs in (lr.get("investigation_reasons") or []))
                leaf_traces.extend(lr.get("trace") or lr.get("escalation_trace") or [])
                leaf_rescues.extend(f"{lf['side']}:{er}" for er in (lr.get("edge_rescues") or []))

            mean_conf_b = round(sum(confs_b) / len(confs_b), 4) if confs_b else 0.0
            det_script_b = scripts_b[0] if len(set(scripts_b)) == 1 else "+".join(dict.fromkeys(scripts_b))
            coh_b = evaluate_ctc_coherence_gate(
                "\n".join(leaf_plain_texts),
                scripts_b[0] if scripts_b else primary_script,
                confidence=mean_conf_b,
                beam_decoded=any(b.get("beam_decoded") for b in leaf_blocks),
            )
            reasons_b: list[str] = []
            if total_lex3_b < min_acceptable_lex3:
                reasons_b.append(f"low_lex3({total_lex3_b}<{min_acceptable_lex3})")
            if total_words_b < 8 and mean_conf_b < 0.65:
                reasons_b.append(f"low_word_yield({total_words_b},conf={mean_conf_b:.2f})")
            if not coh_b["passed"]:
                reasons_b.extend(f"ctc_coherence_gate:{rs}" for rs in coh_b["reasons"])
            needs_inv_b = len(reasons_b) > 0
            highest_b = "stage4_needs_investigation" if needs_inv_b else (stages_b[0] if len(set(stages_b)) == 1 else "stage0b_bifolium_split")
            uniq_models_b = list(dict.fromkeys(models_b))
            model_used_b = f"{' + '.join(uniq_models_b)} [bifolium_split]" if uniq_models_b else f"Kraken ({primary_preset}) [bifolium_split]"
            base_prov_b = dict(child_provs_b[0]) if child_provs_b else {
                "preset_id": primary_preset,
                "model_version": resolve_model_version_meta(primary_preset)["model_version"],
                "seg_model_id": resolve_seg_model_version_meta(eff_seg_path or seg_model_id)["seg_model_id"],
                "seg_model_version": resolve_seg_model_version_meta(eff_seg_path or seg_model_id)["seg_model_version"],
                "seg_device_used": eff_seg_device,
                "rec_device_used": "cpu",
                "ocr_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            active_meta_b = KRAKEN_MODELS.get(primary_preset) or {}
            cprobe_b = probe_contrast_uniformity(parch, mask)
            return {
                "mode": "escalation_ladder_bifolium",
                "engine": f"kraken_wsl:{primary_preset}:bifolium",
                "model_used": model_used_b,
                "kraken_preset": primary_preset,
                "model_version": base_prov_b.get("model_version", resolve_model_version_meta(primary_preset)["model_version"]),
                "model_provenance": base_prov_b,
                "synthetic_augmented": bool(active_meta_b.get("synthetic_augmented", False)),
                "base_clean_model": str(active_meta_b.get("base_clean_model") or primary_preset),
                "seg_model_id": seg_model_id,
                "seg_synthetic_augmented": bool(seg_model_id == "blla_wave4_archival"),
                "stage0_damage_recommendation": recommend_synth_mode_from_probe(cprobe_b, multi_directional=any(b.get("family") != "h" for b in leaf_blocks)),
                "primary_script": primary_script,
                "detected_script": det_script_b,
                "is_bilingual": len(set(scripts_b)) >= 2,
                "auto_route": auto_route_info,
                "highest_stage": highest_b,
                "is_bifolium": True,
                "bifolium_gutter": bif,
                "multi_directional": any(b.get("family") != "h" for b in leaf_blocks),
                "block_count": len(leaf_blocks),
                "blocks": leaf_blocks,
                "degraded_rescues": [],
                "edge_rescues": leaf_rescues,
                "contrast_probe": cprobe_b,
                "coherence_gate": coh_b,
                "total_words": total_words_b,
                "total_lex3": total_lex3_b,
                "mean_confidence": mean_conf_b,
                "needs_investigation": needs_inv_b,
                "investigation_reasons": reasons_b,
                "yelp": f"YELP: bifolium ({', '.join(reasons_b)})" if needs_inv_b else "",
                "combined_text": "\n\n".join(leaf_sections),
                "trace": leaf_traces,
                "escalation_trace": leaf_traces,
            }

    # Stage 0c: Detached multi-piece glass-frame splitting (e.g. ENA 2805.17 where top & bottom pieces
    # sit physically separated in one sleeve and can have independent 0°/180° orientations!).
    if allow_detached_split:
        detached = detect_detached_fragments(parch, mask)
        if len(detached) >= 2:
            p_blocks: list[dict[str, Any]] = []
            p_sections: list[str] = []
            p_traces: list[dict[str, Any]] = list(trace) + [{"stage": "stage0c_detached_split", "piece_count": len(detached)}]
            p_rescues: list[str] = [f"detached_split(n={len(detached)})"]
            total_lex3_d = 0
            total_words_d = 0
            confs_d: list[float] = []
            stages_d: list[str] = []
            scripts_d: list[str] = []
            models_d: list[str] = []

            for pc in detached:
                fd_p, tname_p = tempfile.mkstemp(suffix=".png", prefix=f"det_{pc['piece_id']}_")
                os.close(fd_p)
                tp_p = Path(tname_p)
                try:
                    cv2.imwrite(str(tp_p), pc["image_bgr"])
                    use_child_auto = bool(parent_auto_routed and runner is None)
                    pr = escalate_ocr_page(
                        tp_p,
                        script="auto" if use_child_auto else primary_script,
                        kraken_preset=None if use_child_auto else primary_preset,
                        rtl=rtl,
                        allow_stage2_contrast=allow_stage2_contrast,
                        allow_stage3_edge_cases=allow_stage3_edge_cases,
                        min_acceptable_lex3=max(3, min_acceptable_lex3 // 2),
                        investigation_log_path=None,
                        runner=runner,
                        allow_bifolium_split=False,
                        allow_detached_split=False,
                        allow_zone_split=False,
                        allow_block_routing=allow_block_routing,
                        max_working_side=max_working_side,
                        use_beam=use_beam,
                        beam_lexicon_json=beam_lexicon_json,
                        beam_bigrams_json=beam_bigrams_json,
                        enable_line_rescue=enable_line_rescue,
                        auto_route=use_child_auto,
                        seg_model_path=eff_seg_path,
                        seg_model_id=seg_model_id,
                        seg_device=eff_seg_device,
                        threads=threads,
                    )
                finally:
                    tp_p.unlink(missing_ok=True)

                for blk in pr.get("blocks") or []:
                    bcopy = dict(blk)
                    bcopy["block_id"] = f"{pc['piece_id']}__{blk.get('block_id', 'blk')}"
                    bcopy["script"] = blk.get("script") or pr.get("detected_script", primary_script)
                    p_blocks.append(bcopy)
                ptxt = (pr.get("combined_text") or "").strip()
                if ptxt:
                    p_sections.append(
                        f"=== [{pc['piece_id'].upper()}] ({pr.get('detected_script', primary_script)}, {pr.get('model_used', primary_preset)}, lex3={pr.get('total_lex3', 0)}) ===\n{ptxt}"
                    )
                total_lex3_d += int(pr.get("total_lex3") or 0)
                total_words_d += int(pr.get("total_words") or 0)
                if pr.get("total_words"):
                    confs_d.append(float(pr.get("mean_confidence") or 0.0))
                stages_d.append(str(pr.get("highest_stage") or "stage1_default"))
                scripts_d.append(str(pr.get("detected_script") or primary_script))
                models_d.append(str(pr.get("model_used") or f"Kraken ({primary_preset})"))
                p_traces.extend(pr.get("trace") or pr.get("escalation_trace") or [])
                p_rescues.extend(f"{pc['piece_id']}:{er}" for er in (pr.get("edge_rescues") or []))

            mean_conf_d = round(sum(confs_d) / len(confs_d), 4) if confs_d else 0.0
            needs_inv_d = bool(total_lex3_d < min_acceptable_lex3 or (total_words_d < 8 and mean_conf_d < 0.65))
            highest_d = "stage4_needs_investigation" if needs_inv_d else "stage0c_detached_split"
            uniq_models_d = list(dict.fromkeys(models_d))
            model_used_d = f"{' + '.join(uniq_models_d)} [detached_split]" if uniq_models_d else f"Kraken ({primary_preset}) [detached_split]"
            return {
                "mode": "escalation_ladder_detached",
                "engine": f"kraken_wsl:{primary_preset}:detached",
                "model_used": model_used_d,
                "primary_script": primary_script,
                "detected_script": scripts_d[0] if len(set(scripts_d)) == 1 else "+".join(dict.fromkeys(scripts_d)),
                "is_bilingual": len(set(scripts_d)) >= 2,
                "auto_route": auto_route_info,
                "highest_stage": highest_d,
                "is_bifolium": False,
                "multi_directional": any(b.get("family") != "h" for b in p_blocks),
                "block_count": len(p_blocks),
                "blocks": p_blocks,
                "degraded_rescues": [],
                "edge_rescues": p_rescues,
                "contrast_probe": probe_contrast_uniformity(parch, mask),
                "total_words": total_words_d,
                "total_lex3": total_lex3_d,
                "mean_confidence": mean_conf_d,
                "needs_investigation": needs_inv_d,
                "yelp": f"YELP: detached_pieces low_lex3={total_lex3_d}" if needs_inv_d else "",
                "combined_text": "\n\n".join(p_sections),
                "trace": p_traces,
                "escalation_trace": p_traces,
            }

    # Stage 0d: Block-level ONNX multi-script routing for single-piece bilingual folios
    # (e.g. Greek+Latin parallel Psalters, top-Hebrew / bottom-Arabic Genizah sheets).
    if allow_zone_split and allow_block_routing and parent_auto_routed:
        zsplit = detect_half_and_half_script_split(parch, auto_route_info, mask=mask)
        if zsplit and len(zsplit.get("zones") or []) == 2:
            z_blocks: list[dict[str, Any]] = []
            z_sections: list[str] = []
            z_traces: list[dict[str, Any]] = list(trace) + [
                {
                    "stage": "stage0d_block_onnx_routing",
                    "axis": zsplit["axis"],
                    "split_coord": zsplit["split_coord"],
                    "zones": [{k: v for k, v in z.items() if k != "image_bgr"} for z in zsplit["zones"]],
                }
            ]
            z_rescues: list[str] = [f"block_onnx_route({zsplit['axis']}:{'+'.join(z['script'] for z in zsplit['zones'])})"]
            total_lex3_z = 0
            total_words_z = 0
            confs_z: list[float] = []
            scripts_z: list[str] = []
            models_z: list[str] = []

            for z in zsplit["zones"]:
                fd_z, tname_z = tempfile.mkstemp(suffix=".png", prefix=f"zone_{z['zone_id']}_")
                os.close(fd_z)
                tp_z = Path(tname_z)
                try:
                    cv2.imwrite(str(tp_z), z["image_bgr"])
                    z_script = str(z.get("script") or primary_script)
                    z_preset = str(z.get("kraken_preset") or "") or default_kraken_preset_for_script(z_script)
                    z_rtl = bool(z.get("rtl", KRAKEN_MODELS.get(z_preset, {}).get("rtl", z_script in {"hebrew", "arabic", "syriac"})))
                    zr = escalate_ocr_page(
                        tp_z,
                        script=z_script,
                        kraken_preset=z_preset,
                        rtl=z_rtl,
                        allow_stage2_contrast=allow_stage2_contrast,
                        allow_stage3_edge_cases=allow_stage3_edge_cases,
                        min_acceptable_lex3=max(3, min_acceptable_lex3 // 2),
                        investigation_log_path=None,
                        runner=runner,
                        allow_bifolium_split=False,
                        allow_detached_split=False,
                        allow_zone_split=False,
                        allow_block_routing=False,
                        max_working_side=max_working_side,
                        use_beam=use_beam,
                        beam_lexicon_json=beam_lexicon_json,
                        beam_bigrams_json=beam_bigrams_json,
                        enable_line_rescue=enable_line_rescue,
                        auto_route=False,
                        seg_model_path=eff_seg_path,
                        seg_model_id=seg_model_id,
                        seg_device=eff_seg_device,
                        threads=threads,
                    )
                finally:
                    tp_z.unlink(missing_ok=True)

                for blk in zr.get("blocks") or []:
                    bcopy = dict(blk)
                    bcopy["block_id"] = f"{z['zone_id']}__{blk.get('block_id', 'blk')}"
                    bcopy["script"] = zr.get("detected_script", z_script)
                    bcopy["preset"] = z_preset
                    bcopy["onnx_route"] = {"route": z.get("route", ""), "conf": z.get("conf", 0.0), "bbox": z.get("bbox")}
                    z_blocks.append(bcopy)
                ztxt = (zr.get("combined_text") or "").strip()
                if ztxt:
                    z_sections.append(
                        f"=== [{z['zone_id'].upper()}] ({zr.get('detected_script', z_script)}, {zr.get('model_used', z_preset)}, lex3={zr.get('total_lex3', 0)}) ===\n{ztxt}"
                    )
                total_lex3_z += int(zr.get("total_lex3") or 0)
                total_words_z += int(zr.get("total_words") or 0)
                if zr.get("total_words"):
                    confs_z.append(float(zr.get("mean_confidence") or 0.0))
                scripts_z.append(str(zr.get("detected_script") or z_script))
                models_z.append(str(zr.get("model_used") or ""))
                z_traces.extend(zr.get("trace") or zr.get("escalation_trace") or [])
                z_rescues.extend(f"{z['zone_id']}:{er}" for er in (zr.get("edge_rescues") or []))

            mean_conf_z = round(sum(confs_z) / len(confs_z), 4) if confs_z else 0.0
            needs_inv_z = bool(total_lex3_z < min_acceptable_lex3 or (total_words_z < 8 and mean_conf_z < 0.65))
            uniq_models_z = [m for m in dict.fromkeys(models_z) if m]
            return {
                "mode": "escalation_ladder_zone_split",
                "engine": f"kraken_wsl:zone_split:{zsplit['axis']}",
                "model_used": f"{' + '.join(uniq_models_z)} [zone_split]" if uniq_models_z else f"Kraken ({primary_preset}) [zone_split]",
                "primary_script": primary_script,
                "detected_script": scripts_z[0] if len(set(scripts_z)) == 1 else "+".join(dict.fromkeys(scripts_z)),
                "is_bilingual": len(set(scripts_z)) >= 2,
                "block_routing": {
                    "axis": zsplit["axis"],
                    "split_coord": zsplit["split_coord"],
                    "zones": [{k: v for k, v in z.items() if k != "image_bgr"} for z in zsplit["zones"]],
                },
                "auto_route": auto_route_info,
                "highest_stage": "stage4_needs_investigation" if needs_inv_z else "stage0d_block_onnx_routing",
                "is_bifolium": False,
                "multi_directional": any(b.get("family") != "h" for b in z_blocks),
                "block_count": len(z_blocks),
                "blocks": z_blocks,
                "degraded_rescues": [],
                "edge_rescues": z_rescues,
                "contrast_probe": probe_contrast_uniformity(parch, mask),
                "total_words": total_words_z,
                "total_lex3": total_lex3_z,
                "mean_confidence": mean_conf_z,
                "needs_investigation": needs_inv_z,
                "yelp": f"YELP: zone_split low_lex3={total_lex3_z}" if needs_inv_z else "",
                "combined_text": "\n\n".join(z_sections),
                "trace": z_traces,
                "escalation_trace": z_traces,
            }

    contrast_probe = probe_contrast_uniformity(parch, mask)
    chroma_probe = probe_ink_chromaticity(parch, mask)
    seg = segment_orientation_layers(parch if abs(deskew_deg) >= 12.0 else bgr_full)
    raw_layers = seg["layers"] or [
        {"family": "h", "ink_frac": 1.0, "angle_deg": 0.0, "bbox": [0, 0, parch.shape[1], parch.shape[0]], "image_bgr": parch}
    ]
    is_multi_dir = len(raw_layers) > 1 or any(l["family"] != "h" for l in raw_layers)
    # If single horizontal layer, keep the full unmasked cropped parchment (with clean border padding so
    # Kraken's neural `blla` segmenter never drops edge lines touching the tear boundary!)
    parch_padded = _pad_parchment(parch)

    # Fast pre-check when decorative/ruled borders trigger multi-directional layers with minor (<22%)
    # non-horizontal ink: test ONE unmasked `parch_padded` pass first! If it's already crisp & lexically
    # strong, skip shredding the page into 3+ slow multi-layer Stage 2 retries (10x speedup on registers/codices!).
    prechecked_full: tuple[OcrPage, float, int] | None = None
    if is_multi_dir and runner is None:
        non_h_ink = sum(float(l.get("ink_frac") or 0.0) for l in raw_layers if l.get("family") != "h")
        if non_h_ink < 0.22:
            p_pre = run_ocr(parch_padded, primary_preset, rtl)
            sc_pre, lex_pre = _score_page(p_pre, primary_script)
            lh_pre = (
                lexicon_hits(p_pre.text, primary_script)
                if primary_script in {"hebrew", "arabic", "syriac", "greek", "latin", "sanskrit", "european", "german"}
                else {"lex3_ratio": 1.0}
            )
            r_pre = float(lh_pre.get("lex3_ratio", 0.0))
            if float(p_pre.confidence or 0.0) >= 0.76 and lex_pre >= 20 and r_pre >= 0.35:
                is_multi_dir = False
                prechecked_full = (p_pre, sc_pre, lex_pre)
                trace.append(
                    {
                        "stage": "stage0e_multidir_fast_skip",
                        "non_h_ink": round(non_h_ink, 3),
                        "lex3": lex_pre,
                        "lex3_ratio": round(r_pre, 3),
                        "conf": p_pre.confidence,
                    }
                )

    layers_to_run = (
        raw_layers
        if is_multi_dir
        else [{"family": "h", "ink_frac": 1.0, "angle_deg": 0.0, "bbox": [0, 0, parch.shape[1], parch.shape[0]], "image_bgr": parch_padded}]
    )
    trace.append(
        {
            "stage": "stage0_probe",
            "contrast_status": contrast_probe["status"],
            "global_contrast": contrast_probe["global_contrast"],
            "contrast_cv": contrast_probe["contrast_cv"],
            "max_neighbor_drop": contrast_probe["max_neighbor_drop"],
            "is_reddish_ink": chroma_probe["is_reddish_ink"],
            "blue_over_red": chroma_probe["blue_over_red"],
            "multi_directional": is_multi_dir,
            "layer_families": [l["family"] for l in layers_to_run],
        }
    )

    # ------------------------------------------------------------------ Stage 1 + Stage 2 per layer
    layer_results: list[dict[str, Any]] = []
    highest_stage = "stage1_default"
    layer_onnx_map: dict[int, dict[str, Any]] = {}
    layer_routing_summary: dict[str, Any] | None = None
    if is_multi_dir and len(layers_to_run) >= 2 and allow_block_routing and parent_auto_routed:
        layer_routing_summary = route_blocks_and_layers_onnx(layers_to_run, min_block_conf=0.62)
        if layer_routing_summary.get("is_bilingual"):
            for rb in layer_routing_summary.get("routed_blocks") or []:
                if rb.get("confident") and rb.get("kraken_preset"):
                    layer_onnx_map[int(rb["index"])] = rb
            trace.append(
                {
                    "stage": "stage1a_layer_onnx_routing",
                    "scripts_detected": layer_routing_summary["scripts_detected"],
                    "routed_layers": [
                        {k: v for k, v in rb.items() if k != "bbox"}
                        for rb in (layer_routing_summary.get("routed_blocks") or [])
                    ],
                }
            )

    for idx, lay in enumerate(layers_to_run, 1):
        img_base = lay["image_bgr"]
        fam = lay["family"]
        l_route = layer_onnx_map.get(idx - 1)
        layer_script = str(l_route["script"]) if l_route else primary_script
        layer_preset = str(l_route["kraken_preset"]) if l_route else primary_preset
        layer_rtl = bool(l_route["rtl"]) if l_route else rtl
        if idx == 1 and prechecked_full is not None and not l_route:
            p0, sc0, lex0 = prechecked_full
        else:
            p0 = run_ocr(img_base, layer_preset, layer_rtl)
            sc0, lex0 = _score_page(p0, layer_script)
        best_page, best_sc, best_lex = p0, sc0, lex0
        best_variant = "raw_crop"
        flipped_180 = False
        stage_used = "stage1a_layer_onnx_routing" if l_route else "stage1_default"
        oriented_img = img_base

        # Non-horizontal layers ALWAYS have 0/180 ambiguity -> check 180 deg and pick higher lexical/CTC score.
        # Horizontal layers check 180 deg right here when contrast is already clean (`not needs_contrast_rescue`)
        # yet lexical precision is weak (catches crisp upside-down scraps like ENA 2805.13!). For patchy/faint
        # pages, Stage 2 contrast rescue runs first and 180 deg is checked afterward if still weak.
        layer_probe = probe_contrast_uniformity(oriented_img) if is_multi_dir else contrast_probe
        if fam != "h":
            img_180 = cv2.rotate(img_base, cv2.ROTATE_180)
            p1 = run_ocr(img_180, layer_preset, layer_rtl)
            sc1, lex1 = _score_page(p1, layer_script)
            if (sc1 > best_sc + 0.05) or (lex1 == best_lex and p1.confidence > best_page.confidence + 0.02):
                best_page, best_sc, best_lex = p1, sc1, lex1
                flipped_180 = True
                oriented_img = img_180
        elif not layer_probe["needs_contrast_rescue"]:
            lh0 = lexicon_hits(p0.text, layer_script) if layer_script in {"hebrew", "arabic", "syriac", "greek", "latin", "sanskrit", "european", "german"} else {"lex3_ratio": 1.0}
            r0 = float(lh0.get("lex3_ratio", 0.0))
            suspicious_upside_down = (
                (best_lex < 6 and r0 < 0.65)
                or (best_lex < 16 and r0 < 0.55)
                or (p0.confidence < 0.76 and r0 < 0.48)
                or (len(p0.text.split()) >= 12 and r0 < 0.36)
            )
            if suspicious_upside_down:
                img_180 = cv2.rotate(img_base, cv2.ROTATE_180)
                p1 = run_ocr(img_180, layer_preset, layer_rtl)
                sc1, lex1 = _score_page(p1, layer_script)
                trace.append(
                    {
                        "stage": "stage1_horiz_180_probe",
                        "layer": f"layer_{idx}_{fam}",
                        "lex3": lex1,
                        "score": sc1,
                        "conf": p1.confidence,
                    }
                )
                if (sc1 > best_sc * 1.15 + 0.5 and lex1 >= best_lex + 2) or (best_lex < 5 and lex1 >= best_lex + 4):
                    best_page, best_sc, best_lex = p1, sc1, lex1
                    flipped_180 = True
                    oriented_img = img_180
                    stage_used = "stage1_horiz_180_rescue"

        trace.append(
            {
                "stage": "stage1_default",
                "layer": f"layer_{idx}_{fam}",
                "script": layer_script,
                "preset": layer_preset,
                "flipped_180": flipped_180,
                "lex3": best_lex,
                "score": best_sc,
                "conf": best_page.confidence,
            }
        )

        # Stage 1b: Low-confidence Top-2 route fallback!
        # When the blind visual router had conf < 0.72 and Stage 1 produced weak lexical coherence
        # (e.g. 17th-c. French misrouted to german_kurrent at 0.51, or ruled Hebrew ledger misrouted
        # to arabic_documentary at 0.60), probe top_routes[1] once on the clean parchment and switch
        # if it decisively beats Top-1!
        lh_cur = (
            lexicon_hits(best_page.text, primary_script)
            if primary_script in {"hebrew", "arabic", "syriac", "greek", "latin", "sanskrit", "european", "german"}
            else {"lex3_ratio": 1.0, "unique_lex3": best_lex}
        )
        r_cur = float(lh_cur.get("lex3_ratio", 0.0))
        uniq_cur = int(lh_cur.get("unique_lex3", best_lex))
        if (
            idx == 1
            and fam == "h"
            and parent_auto_routed
            and auto_route_info
            and float(auto_route_info.get("confidence") or 1.0) < 0.72
            and len(auto_route_info.get("top_routes") or []) >= 2
            and (r_cur < 0.25 or (float(best_page.confidence or 0.0) < 0.62 and uniq_cur < 18))
        ):
            from rediscover.ocr.adapters.kraken_wsl import is_wsl_kraken_model_installed
            from rediscover.ocr.script_router import ROUTER_ROUTES

            seen_alts: set[tuple[str, str]] = {(primary_preset, primary_script)}
            for cand_tr in (auto_route_info.get("top_routes") or [])[1:3]:
                alt_route = str(cand_tr.get("route") or "")
                alt_cfg = ROUTER_ROUTES.get(alt_route, {})
                alt_preset = str(alt_cfg.get("kraken_preset") or "")
                if alt_preset and not is_wsl_kraken_model_installed(alt_preset):
                    fb_alt = str(alt_cfg.get("kraken_fallback") or "")
                    if fb_alt and is_wsl_kraken_model_installed(fb_alt):
                        alt_preset = fb_alt
                if alt_route in {"german_kanzlei", "german_kurrent"}:
                    alt_script = "german"
                elif alt_route == "european_early_modern":
                    alt_script = "european"
                elif alt_route == "western_humanist_16c":
                    alt_script = "latin"
                else:
                    alt_script = str(alt_cfg.get("script") or "")
                alt_rtl = bool(alt_cfg.get("rtl", KRAKEN_MODELS.get(alt_preset, {}).get("rtl", False)))
                if not alt_preset or not alt_script or (alt_preset, alt_script) in seen_alts:
                    continue
                seen_alts.add((alt_preset, alt_script))
                p_alt = run_ocr(oriented_img, alt_preset, alt_rtl)
                sc_alt, lex_alt = _score_page(p_alt, alt_script)
                lh_alt = lexicon_hits(p_alt.text, alt_script)
                uniq_alt = int(lh_alt.get("unique_lex3", lex_alt))
                switched = bool(
                    (sc_alt > best_sc * 1.15 + 1.0 and uniq_alt >= uniq_cur + 2)
                    or (r_cur < 0.20 and float(lh_alt.get("lex3_ratio", 0.0)) >= r_cur + 0.12 and lex_alt >= best_lex + 4)
                )
                trace.append(
                    {
                        "stage": "stage1b_top2_route_fallback",
                        "alt_route": alt_route,
                        "alt_script": alt_script,
                        "alt_preset": alt_preset,
                        "orig_score": best_sc,
                        "alt_score": sc_alt,
                        "orig_uniq_lex3": uniq_cur,
                        "alt_uniq_lex3": uniq_alt,
                        "alt_conf": p_alt.confidence,
                        "switched": switched,
                    }
                )
                if switched:
                    primary_script = alt_script
                    primary_preset = alt_preset
                    rtl = alt_rtl
                    best_page, best_sc, best_lex = p_alt, sc_alt, lex_alt
                    lh_cur = lh_alt
                    r_cur = float(lh_alt.get("lex3_ratio", 0.0))
                    uniq_cur = uniq_alt
                    stage_used = "stage1b_top2_route_fallback"
                    highest_stage = "stage1b_top2_route_fallback"
                    if r_cur >= 0.35 and uniq_cur >= 15:
                        break

        # Stage 1c: Semitic Arabic <-> Hebrew low-confidence safety net!
        # Macro-zoomed thick-pen Genizah scraps (e.g. T-S 8J25.10, T-S Ar.30.34) can occasionally fool
        # the visual router at high confidence into Arabic while producing low OCR confidence (< 0.56).
        # Probe the sibling Semitic script once on the clean parchment and flip if it wins decisively!
        if (
            idx == 1
            and fam == "h"
            and parent_auto_routed
            and primary_script in {"arabic", "hebrew"}
            and float(best_page.confidence or 0.0) < 0.56
        ):
            sib_script = "hebrew" if primary_script == "arabic" else "arabic"
            sib_preset = default_kraken_preset_for_script(sib_script)
            p_sib = run_ocr(oriented_img, sib_preset, True)
            sc_sib, lex_sib = _score_page(p_sib, sib_script)
            lh_sib = lexicon_hits(p_sib.text, sib_script)
            uniq_sib = int(lh_sib.get("unique_lex3", lex_sib))
            sib_conf = float(p_sib.confidence or 0.0)
            cur_conf = float(best_page.confidence or 0.0)
            switched_sib = bool(
                (sc_sib > best_sc * 1.15 + 0.8 and uniq_sib >= max(2, uniq_cur))
                or (sib_conf >= cur_conf + 0.12 and uniq_sib >= max(3, uniq_cur))
                or (uniq_sib >= uniq_cur + 4 and sib_conf >= cur_conf - 0.03)
            )
            trace.append(
                {
                    "stage": "stage1c_semitic_lowconf_crosscheck",
                    "orig_script": primary_script,
                    "sib_script": sib_script,
                    "sib_preset": sib_preset,
                    "orig_conf": round(cur_conf, 4),
                    "sib_conf": round(sib_conf, 4),
                    "orig_score": best_sc,
                    "sib_score": sc_sib,
                    "orig_uniq_lex3": uniq_cur,
                    "sib_uniq_lex3": uniq_sib,
                    "switched": switched_sib,
                }
            )
            if switched_sib:
                primary_script = sib_script
                primary_preset = sib_preset
                rtl = True
                best_page, best_sc, best_lex = p_sib, sc_sib, lex_sib
                lh_cur = lh_sib
                r_cur = float(lh_sib.get("lex3_ratio", 0.0))
                uniq_cur = uniq_sib
                stage_used = "stage1c_semitic_crosscheck"
                highest_stage = "stage1c_semitic_crosscheck"

        # Stage 2: Targeted contrast rescue ONLY when Stage 0 detected patchy/faint/reddish ink OR this layer scored weakly
        best_win_img = oriented_img
        is_red_ink = bool(chroma_probe.get("is_reddish_ink"))
        base_is_crisp_short = (
            float(best_page.confidence or 0.0) >= 0.80
            and len((best_page.text or "").split()) >= 10
        )
        # Early-exit gate: skip expensive multi-variant Stage 2 contrast retries when Stage 1
        # already delivered a clean, confident, lexically strong read!
        base_is_already_strong = (
            float(best_page.confidence or 0.0) >= 0.76
            and best_lex >= 20
            and r_cur >= 0.35
            and float(layer_probe.get("global_contrast", 1.0)) >= 0.22
        )
        need_contrast = allow_stage2_contrast and not base_is_already_strong and (
            (layer_probe["needs_contrast_rescue"] and not (primary_script in {"european", "german", "latin"} and base_is_crisp_short))
            or (is_red_ink and (best_page.confidence < 0.80 or best_lex < 25))
            or (fam == "h" and best_lex < 10 and not base_is_crisp_short)
            or (fam != "h" and lay["ink_frac"] >= 0.08 and best_lex < 4)
        )
        if need_contrast:
            sw = enhance_patch_variants(oriented_img)["variants"]
            if is_red_ink:
                # Reddish/oxidized iron-gall & rubricated ink absorbs BLUE strongly and reflects RED:
                # run blue-channel filters FIRST and skip `rb_chroma_pierce` (which erases reddish ink!).
                cands = ["blue_sauvola", "blue_ghost_retinex", "sauvola_soft"]
            else:
                cands = ["sauvola_soft"]
                if fam == "h" and (layer_probe["status"] == "patchy" or layer_probe["bg_std"] >= 8.0 or best_lex < 12):
                    cands.append("rb_chroma_pierce")
                if layer_probe["status"] == "patchy" or layer_probe["bg_std"] >= 8.0 or best_lex < 4:
                    cands.append("retinex_log")
                if layer_probe["is_globally_faint"]:
                    cands.append("blue_sauvola")
            for vname in cands:
                pv = run_ocr(sw[vname]["image_bgr"], layer_preset, layer_rtl)
                scv, lexv = _score_page(pv, layer_script)
                noise_boom = _is_contrast_noise_explosion(best_page, pv, is_non_horizontal=(fam != "h"))
                trace.append(
                    {
                        "stage": "stage2_contrast_rescue",
                        "layer": f"layer_{idx}_{fam}",
                        "variant": vname,
                        "lex3": lexv,
                        "score": scv,
                        "conf": pv.confidence,
                        "rejected_noise_explosion": noise_boom,
                    }
                )
                if not noise_boom and scv > best_sc + 0.25:
                    best_page, best_sc, best_lex = pv, scv, lexv
                    best_variant = vname
                    best_win_img = sw[vname]["image_bgr"]
                    stage_used = "stage2_contrast_rescue"
                    highest_stage = "stage2_contrast_rescue"

        layer_results.append(
            {
                "block_id": f"layer_{idx}_{fam}",
                "family": fam,
                "kind": {"h": "main_horizontal", "v": "vertical_block"}.get(fam, "diagonal_margin"),
                "angle_deg": lay["angle_deg"],
                "area_frac": lay["ink_frac"],
                "flipped_180": flipped_180,
                "variant": best_variant,
                "stage_used": stage_used,
                "used_straightened": False,
                "script": layer_script,
                "preset": layer_preset,
                "onnx_route": {k: v for k, v in l_route.items() if k != "bbox"} if l_route else None,
                "lex3": best_lex,
                "score": best_sc,
                "confidence": best_page.confidence,
                "ctc_entropy": float((best_page.metadata or {}).get("ctc_entropy") or 0.0) or None,
                "ctc_norm_entropy": float((best_page.metadata or {}).get("ctc_norm_entropy") or 0.0) or None,
                "line_count": len(best_page.lines),
                "word_count": len(best_page.text.split()),
                "text": best_page.text,
                "translation": "",
                "_win_img": best_win_img,
                "_win_legacy": False,
            }
        )

    layer_scripts_used = [str(r.get("script") or primary_script) for r in layer_results if r.get("word_count", 0) > 0]
    is_bilingual_layers = len(set(layer_scripts_used)) >= 2
    detected_script = "+".join(dict.fromkeys(layer_scripts_used)) if is_bilingual_layers else primary_script
    active_preset = primary_preset
    total_lex3 = sum(r["lex3"] for r in layer_results)
    total_score = sum(r["score"] for r in layer_results)
    edge_rescues: list[str] = []
    if is_bilingual_layers:
        edge_rescues.append(f"layer_onnx_route({detected_script})")

    # Guard against decorative ruled frames or noisy secondary orientation clusters falsely triggering
    # multi-directional masking and shredding clean horizontal letters: compare against padded unmasked parchment!
    cur_confs_1b = [r["confidence"] for r in layer_results if r["word_count"] > 0]
    cur_mean_conf_1b = (sum(cur_confs_1b) / len(cur_confs_1b)) if cur_confs_1b else 0.0
    if is_multi_dir and (total_lex3 < 20 or cur_mean_conf_1b < 0.72):
        unm_cands: list[tuple[str, np.ndarray]] = [("raw_crop", parch_padded)]
        if allow_stage2_contrast and (contrast_probe["needs_contrast_rescue"] or total_lex3 < 15):
            sw_u = enhance_patch_variants(parch_padded)["variants"]
            unm_cands.append(("sauvola_soft", sw_u["sauvola_soft"]["image_bgr"]))
        best_u = None
        for uvname, uimg in unm_cands:
            p_full = run_ocr(uimg, primary_preset, rtl)
            sc_full, lex_full = _score_page(p_full, primary_script)
            u_noise = bool(uvname != "raw_crop" and best_u is not None and _is_contrast_noise_explosion(best_u[0], p_full))
            trace.append(
                {
                    "stage": "stage1b_unmasked_full_guard",
                    "preset": primary_preset,
                    "variant": uvname,
                    "lex3": lex_full,
                    "score": sc_full,
                    "conf": p_full.confidence,
                    "rejected_noise_explosion": u_noise,
                }
            )
            if not u_noise and (best_u is None or sc_full > best_u[1]):
                best_u = (p_full, sc_full, lex_full, uvname, uimg)
        if best_u and (
            (best_u[1] > total_score + 0.35 and best_u[2] >= total_lex3)
            or (best_u[2] > total_lex3 and best_u[0].confidence >= cur_mean_conf_1b + 0.08)
        ):
            p_full, sc_full, lex_full, uvname, uimg_win = best_u
            layer_results = [
                {
                    "block_id": "full_parchment_guard",
                    "family": "h",
                    "kind": "main_horizontal",
                    "angle_deg": 0.0,
                    "area_frac": 1.0,
                    "flipped_180": False,
                    "variant": uvname,
                    "stage_used": "stage1b_unmasked_full_guard",
                    "used_straightened": False,
                    "lex3": lex_full,
                    "score": sc_full,
                    "confidence": p_full.confidence,
                    "line_count": len(p_full.lines),
                    "word_count": len(p_full.text.split()),
                    "text": p_full.text,
                    "translation": "",
                    "_win_img": uimg_win,
                    "_win_legacy": False,
                }
            ]
            total_lex3, total_score = lex_full, sc_full
            is_multi_dir = False
            edge_rescues.append(f"unmasked_full_guard({uvname})")

    # ------------------------------------------------------------------ Stage 2b: Autocorrelation Line-Pitch Macro Scale + Legacy Segmenter Rescue
    # Rescues close-up macro scans of tiny scraps (giant 80-160px line pitch, e.g. Or. 1081 J.60 & T-S NS 320.45)
    # where Kraken's neural `blla` shatters single lines into 50-150 micro-fragments or drops lines completely!
    cur_confs_2b = [r["confidence"] for r in layer_results if r["word_count"] > 0]
    cur_mean_conf_2b = (sum(cur_confs_2b) / len(cur_confs_2b)) if cur_confs_2b else 0.0
    cur_words_2b = sum(r["word_count"] for r in layer_results)
    cur_lines_2b = sum(r["line_count"] for r in layer_results)
    pitch_probe = estimate_line_pitch_and_scale(parch, mask)
    expected_lines_pitch = (parch.shape[0] / max(24.0, pitch_probe["pitch_px"])) if pitch_probe["pitch_px"] > 0 else 0.0
    shattered_macro = bool(
        pitch_probe["needs_rescale"]
        and (cur_lines_2b > max(20, int(expected_lines_pitch * 1.75)) or cur_mean_conf_2b < 0.72 or total_lex3 < 20)
    )
    if allow_stage2_contrast and (
        shattered_macro
        or (total_lex3 < 10 and cur_mean_conf_2b < 0.82)
        or (total_lex3 < 15 and cur_mean_conf_2b < 0.75)
        or (cur_mean_conf_2b < 0.65)
    ):
        # 2b-1: Autocorrelation-guided macro scale normalization (target ~48px line pitch + parchment padding)
        if min(parch.shape[:2]) >= 320:
            sc_factor = float(pitch_probe["scale"]) if pitch_probe["needs_rescale"] else 0.55
            parch_scaled = _pad_parchment(cv2.resize(parch, None, fx=sc_factor, fy=sc_factor, interpolation=cv2.INTER_AREA))
            macro_cands: list[tuple[str, np.ndarray]] = [(f"scale_{sc_factor:.2f}x_padded", parch_scaled)]
            if chroma_probe.get("is_reddish_ink"):
                sw_m2b = enhance_patch_variants(parch_scaled)["variants"]
                macro_cands.append((f"scale_{sc_factor:.2f}x_blue_sauvola", sw_m2b["blue_sauvola"]["image_bgr"]))
            elif pitch_probe["needs_rescale"]:
                sw_m2b = enhance_patch_variants(parch_scaled)["variants"]
                macro_cands.append((f"scale_{sc_factor:.2f}x_sauvola_soft", sw_m2b["sauvola_soft"]["image_bgr"]))

            best_m2b = None
            for mvname, mimg in macro_cands:
                p_sc = run_ocr(mimg, primary_preset, rtl)
                sc_sc, lex_sc = _score_page(p_sc, primary_script)
                m2b_noise = _is_contrast_noise_explosion(None, p_sc)
                trace.append(
                    {
                        "stage": "stage2b_macro_scale_rescue",
                        "scale": round(sc_factor, 3),
                        "pitch_px": pitch_probe["pitch_px"],
                        "variant": mvname,
                        "preset": primary_preset,
                        "lex3": lex_sc,
                        "score": sc_sc,
                        "conf": p_sc.confidence,
                        "lines": len(p_sc.lines),
                        "rejected_noise_explosion": m2b_noise,
                    }
                )
                if not m2b_noise and (best_m2b is None or sc_sc > best_m2b[1]):
                    best_m2b = (p_sc, sc_sc, lex_sc, mvname, mimg)

            if best_m2b and (
                (best_m2b[1] > total_score + 0.35 and best_m2b[2] >= total_lex3)
                or (best_m2b[2] >= total_lex3 + 3 and best_m2b[0].confidence >= 0.52)
            ):
                p_sc, sc_sc, lex_sc, mvname, mimg_win = best_m2b
                layer_results = [
                    {
                        "block_id": "macro_scale_pitch",
                        "family": "h",
                        "kind": "main_horizontal",
                        "angle_deg": 0.0,
                        "area_frac": 1.0,
                        "flipped_180": False,
                        "variant": mvname,
                        "stage_used": "stage2b_macro_scale_rescue",
                        "used_straightened": False,
                        "lex3": lex_sc,
                        "score": sc_sc,
                        "confidence": p_sc.confidence,
                        "line_count": len(p_sc.lines),
                        "word_count": len(p_sc.text.split()),
                        "text": p_sc.text,
                        "translation": "",
                        "_win_img": mimg_win,
                        "_win_legacy": False,
                    }
                ]
                total_lex3, total_score = lex_sc, sc_sc
                cur_words_2b = len(p_sc.text.split())
                highest_stage = "stage2b_macro_scale_rescue"
                edge_rescues.append(f"macro_scale({mvname})")

        # 2b-2: Classical Kraken `binarize + segment` fallback when neural `blla` still dropped lines!
        # Downscale large macro scraps (>=850px) to 0.55x-0.65x so giant strokes fit classical line-height bounds;
        # also tries `rb_chroma_pierce` when `sauvola_soft` yields weak lex3 on heavily water-stained brown parchment!
        if runner is None and (total_lex3 < 12 or cur_words_2b < 15):
            try:
                leg_scale = 0.55 if max(parch.shape[:2]) >= 1050 else (0.65 if max(parch.shape[:2]) >= 750 else 1.0)
                leg_base = (
                    cv2.resize(parch, None, fx=leg_scale, fy=leg_scale, interpolation=cv2.INTER_AREA)
                    if leg_scale < 1.0
                    else parch
                )
                sw_leg_all = enhance_patch_variants(_pad_parchment(leg_base))["variants"]
                leg_cands: list[tuple[str, np.ndarray]] = [("sauvola_soft+legacy_seg", sw_leg_all["sauvola_soft"]["image_bgr"])]
                best_leg = None
                for lvname, limg in leg_cands:
                    p_leg = _default_kraken_runner_legacy(limg, primary_preset, rtl)
                    sc_leg, lex_leg = _score_page(p_leg, primary_script)
                    leg_noise = _is_contrast_noise_explosion(None, p_leg)
                    trace.append(
                        {
                            "stage": "stage2b_legacy_segment_rescue",
                            "preset": primary_preset,
                            "variant": lvname,
                            "lex3": lex_leg,
                            "score": sc_leg,
                            "conf": p_leg.confidence,
                            "words": len(p_leg.text.split()),
                            "rejected_noise_explosion": leg_noise,
                        }
                    )
                    if not leg_noise and (best_leg is None or sc_leg > best_leg[1]):
                        best_leg = (p_leg, sc_leg, lex_leg, lvname, limg)
                # If sauvola_soft+legacy_seg still yielded <8 lex3 (e.g. heavy amber water stains like ENA NS 8.12),
                # also try `rb_chroma_pierce` (R - 0.65*B chroma subtraction cancels brown stains!).
                if best_leg is None or best_leg[2] < 8:
                    rb_img = sw_leg_all["rb_chroma_pierce"]["image_bgr"]
                    p_rb = _default_kraken_runner_legacy(rb_img, primary_preset, rtl)
                    sc_rb, lex_rb = _score_page(p_rb, primary_script)
                    rb_noise = _is_contrast_noise_explosion(None, p_rb)
                    trace.append(
                        {
                            "stage": "stage2b_legacy_segment_rescue",
                            "preset": primary_preset,
                            "variant": "rb_chroma_pierce+legacy_seg",
                            "lex3": lex_rb,
                            "score": sc_rb,
                            "conf": p_rb.confidence,
                            "words": len(p_rb.text.split()),
                            "rejected_noise_explosion": rb_noise,
                        }
                    )
                    if not rb_noise and (best_leg is None or sc_rb > best_leg[1]):
                        best_leg = (p_rb, sc_rb, lex_rb, "rb_chroma_pierce+legacy_seg", rb_img)
                if best_leg is not None:
                    p_leg, sc_leg, lex_leg, lvname, limg_win = best_leg
                    if (
                        (sc_leg > total_score + 0.35 and lex_leg >= total_lex3)
                        or (lex_leg >= total_lex3 + 3 and p_leg.confidence >= 0.50)
                        or (cur_words_2b < 6 and len(p_leg.text.split()) >= 12 and lex_leg >= max(3, total_lex3 + 2))
                    ):
                        layer_results = [
                            {
                                "block_id": "legacy_segment_rescue",
                                "family": "h",
                                "kind": "main_horizontal",
                                "angle_deg": deskew_deg,
                                "area_frac": 1.0,
                                "flipped_180": False,
                                "variant": lvname,
                                "stage_used": "stage2b_legacy_segment_rescue",
                                "used_straightened": False,
                                "lex3": lex_leg,
                                "score": sc_leg,
                                "confidence": p_leg.confidence,
                                "line_count": len(p_leg.lines),
                                "word_count": len(p_leg.text.split()),
                                "text": p_leg.text,
                                "translation": "",
                                "_win_img": limg_win,
                                "_win_legacy": True,
                            }
                        ]
                        total_lex3, total_score = lex_leg, sc_leg
                        highest_stage = "stage2b_legacy_segment_rescue"
                        edge_rescues.append(f"legacy_segment({lvname.split('+')[0]})")
            except Exception:
                pass

    # ------------------------------------------------------------------ Stage 3: Edge-case rescues
    if allow_stage3_edge_cases:
        # 3a. Mirror-image offset rescue (catches ink offsets like Bodl. d 66/49)
        if total_lex3 < 5:
            flipped_parch = cv2.flip(parch, 1)
            sw_m = enhance_patch_variants(flipped_parch)["variants"]
            best_m = None
            for vname in ("sauvola_soft", "retinex_log"):
                pm = run_ocr(sw_m[vname]["image_bgr"], primary_preset, rtl)
                scm, lexm = _score_page(pm, primary_script)
                trace.append(
                    {
                        "stage": "stage3a_mirror_rescue",
                        "variant": vname,
                        "lex3": lexm,
                        "score": scm,
                        "conf": pm.confidence,
                    }
                )
                if best_m is None or scm > best_m[1]:
                    best_m = (pm, scm, lexm, vname)
            if best_m and best_m[1] > total_score + 0.5 and best_m[2] >= max(5, total_lex3 + 3):
                pm, scm, lexm, vname = best_m
                layer_results = [
                    {
                        "block_id": "mirror_rescue",
                        "family": "h",
                        "kind": "mirror_offset",
                        "angle_deg": 0.0,
                        "area_frac": 1.0,
                        "flipped_180": False,
                        "mirrored": True,
                        "variant": vname,
                        "stage_used": "stage3a_mirror_rescue",
                        "used_straightened": False,
                        "lex3": lexm,
                        "score": scm,
                        "confidence": pm.confidence,
                        "line_count": len(pm.lines),
                        "word_count": len(pm.text.split()),
                        "text": pm.text,
                        "translation": "",
                    }
                ]
                total_lex3, total_score = lexm, scm
                highest_stage = "stage3a_mirror_rescue"
                edge_rescues.append(f"mirror_offset({vname})")

        # 3b. Cross-script probe (catches verso/catalog script mismatches like Bodl. e 74/57 & T-S AS 184.187!)
        # Trigger when lex3 is very low OR low-confidence fragmented hits suggest wrong script (even if Stage 1b/2b ran!).
        cur_confs = [r["confidence"] for r in layer_results if r["word_count"] > 0]
        cur_mean_conf = (sum(cur_confs) / len(cur_confs)) if cur_confs else 0.0
        has_mirror = any(e.startswith("mirror_offset") for e in edge_rescues)
        if primary_script in {"hebrew", "arabic"} and (total_lex3 < 5 or (total_lex3 < 10 and cur_mean_conf < 0.55)) and not has_mirror:
            alt_script = "arabic" if primary_script == "hebrew" else "hebrew"
            alt_preset = "arabic_documentary_ft" if alt_script == "arabic" else default_hebrew_kraken_preset()
            sw_cs = enhance_patch_variants(parch_padded)["variants"]
            best_cs = None
            cs_runs: list[tuple[str, np.ndarray, bool]] = [
                ("raw_crop", parch_padded, False),
                ("sauvola_soft", sw_cs["sauvola_soft"]["image_bgr"], False),
                ("strikethrough_clean", sw_cs["strikethrough_clean"]["image_bgr"], False),
            ]
            if runner is None and max(parch.shape[:2]) >= 850:
                p_cs55 = _pad_parchment(cv2.resize(parch, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA))
                sw_cs55 = enhance_patch_variants(p_cs55)["variants"]["sauvola_soft"]["image_bgr"]
                cs_runs.append(("0.55x_legacy_sauv", sw_cs55, True))
            for vname, img_cs, use_leg in cs_runs:
                pcs = _default_kraken_runner_legacy(img_cs, alt_preset, True) if use_leg else run_ocr(img_cs, alt_preset, True)
                sccs, lexcs = _score_page(pcs, alt_script)
                cs_stats = lexicon_hits(pcs.text, alt_script)
                cs_ratio = cs_stats["lex3_ratio"]
                cs_noise = _is_contrast_noise_explosion(None, pcs)
                trace.append(
                    {
                        "stage": "stage3b_cross_script",
                        "alt_script": alt_script,
                        "preset": alt_preset,
                        "variant": vname,
                        "lex3": lexcs,
                        "lex3_ratio": cs_ratio,
                        "score": sccs,
                        "conf": pcs.confidence,
                        "rejected_noise_explosion": cs_noise,
                    }
                )
                if not cs_noise and (best_cs is None or sccs > best_cs[1]):
                    best_cs = (pcs, sccs, lexcs, cs_ratio, vname, cs_stats)
            # Require real lexical density, real content words (not just 2-3 char stop-words), and >= 0.50 conf
            if (
                best_cs
                and best_cs[0].confidence >= 0.50
                and best_cs[2] >= max(7, total_lex3 + 4)
                and best_cs[5].get("unique_content_lex3", best_cs[2]) >= 4
                and best_cs[3] >= 0.25
                and (best_cs[2] / max(1, len(best_cs[0].text.split()))) >= 0.18
            ):
                pcs, sccs, lexcs, _, vname, _ = best_cs
                detected_script = alt_script
                active_preset = alt_preset
                layer_results = [
                    {
                        "block_id": f"cross_script_{alt_script}",
                        "family": "h",
                        "kind": "cross_script_rescue",
                        "angle_deg": 0.0,
                        "area_frac": 1.0,
                        "flipped_180": False,
                        "variant": vname,
                        "stage_used": "stage3b_cross_script",
                        "used_straightened": False,
                        "lex3": lexcs,
                        "score": sccs,
                        "confidence": pcs.confidence,
                        "line_count": len(pcs.lines),
                        "word_count": len(pcs.text.split()),
                        "text": pcs.text,
                        "translation": "",
                    }
                ]
                total_lex3, total_score = lexcs, sccs
                highest_stage = "stage3b_cross_script"
                edge_rescues.append(f"cross_script->{alt_script}({alt_preset},{vname})")

            # 3b-Latin fallback: catches Medieval Latin / Romance leaves mixed into Genizah folders (e.g. Or.1080 4.12!)
            # Only triggers when BOTH Hebrew and Arabic failed (total_lex3 < 5) and latin_catmus is installed.
            if total_lex3 < 5 and runner is None and "latin_catmus" in KRAKEN_MODELS:
                best_lat = None
                for vname_l, img_l in [("raw_crop", parch_padded), ("sauvola_soft", sw_cs["sauvola_soft"]["image_bgr"])]:
                    p_lat = run_ocr(img_l, "latin_catmus", False)
                    sc_lat, lex_lat = _score_page(p_lat, "latin")
                    lat_ratio = lexicon_hits(p_lat.text, "latin")["lex3_ratio"]
                    trace.append(
                        {
                            "stage": "stage3b_cross_script_latin",
                            "alt_script": "latin",
                            "preset": "latin_catmus",
                            "variant": vname_l,
                            "lex3": lex_lat,
                            "lex3_ratio": lat_ratio,
                            "score": sc_lat,
                            "conf": p_lat.confidence,
                        }
                    )
                    if best_lat is None or sc_lat > best_lat[1]:
                        best_lat = (p_lat, sc_lat, lex_lat, lat_ratio, vname_l)
                if (
                    best_lat
                    and best_lat[2] >= max(8, total_lex3 + 5)
                    and best_lat[3] >= 0.25
                    and best_lat[0].confidence >= 0.62
                ):
                    p_lat, sc_lat, lex_lat, _, vname_l = best_lat
                    detected_script = "latin"
                    active_preset = "latin_catmus"
                    layer_results = [
                        {
                            "block_id": "cross_script_latin",
                            "family": "h",
                            "kind": "cross_script_rescue",
                            "angle_deg": 0.0,
                            "area_frac": 1.0,
                            "flipped_180": False,
                            "variant": vname_l,
                            "stage_used": "stage3b_cross_script",
                            "used_straightened": False,
                            "lex3": lex_lat,
                            "score": sc_lat,
                            "confidence": p_lat.confidence,
                            "line_count": len(p_lat.lines),
                            "word_count": len(p_lat.text.split()),
                            "text": p_lat.text,
                            "translation": "",
                        }
                    ]
                    total_lex3, total_score = lex_lat, sc_lat
                    highest_stage = "stage3b_cross_script"
                    edge_rescues.append(f"cross_script->latin(latin_catmus,{vname_l})")

        # 3c. Curved flow-line ribbon rescue on weak non-horizontal margins
        weak_nonh = [r for r in layer_results if r["family"] != "h" and r["area_frac"] >= 0.04 and r["lex3"] == 0]
        if weak_nonh and not edge_rescues:
            try:
                flow = reconstruct_flow(bgr_full, min_words_chain=2, crop=True, merge=True)
                for r in weak_nonh:
                    grp = flow["groups"].get(r["family"])
                    if grp is None or min(grp.shape[:2]) < 24:
                        continue
                    p0 = run_ocr(grp, active_preset, rtl)
                    p1 = run_ocr(cv2.rotate(grp, cv2.ROTATE_180), active_preset, rtl)
                    sc0, lx0 = _score_page(p0, detected_script)
                    sc1, lx1 = _score_page(p1, detected_script)
                    best_p, best_s, best_l, flp = (p0, sc0, lx0, False) if sc0 >= sc1 else (p1, sc1, lx1, True)
                    trace.append(
                        {
                            "stage": "stage3c_curved_ribbons",
                            "layer": r["block_id"],
                            "flipped_180": flp,
                            "lex3": best_l,
                            "score": best_s,
                            "conf": best_p.confidence,
                        }
                    )
                    if best_l > r["lex3"] or (best_s > r["score"] + 0.3 and len(best_p.text.split()) > r["word_count"]):
                        r["text"] = best_p.text
                        r["lex3"] = best_l
                        r["score"] = best_s
                        r["confidence"] = best_p.confidence
                        r["line_count"] = len(best_p.lines)
                        r["word_count"] = len(best_p.text.split())
                        r["flipped_180"] = flp
                        r["used_straightened"] = True
                        r["stage_used"] = "stage3c_curved_ribbons"
                        highest_stage = "stage3c_curved_ribbons"
                        edge_rescues.append(f"curved_ribbons({r['block_id']})")
                total_lex3 = sum(r["lex3"] for r in layer_results)
                total_score = sum(r["score"] for r in layer_results)
            except Exception:
                pass

    # ------------------------------------------------------------------ Stage 3d: Native Warm CTC Beam + Word-Bigrams Fusion
    # Runs ONE fast (~1-4s) warm CTC Prefix Beam Search + Historical Bigram LM pass on each winning block!
    if use_beam and runner is None:
        eff_rtl_beam = bool(KRAKEN_MODELS.get(active_preset, {}).get("rtl", rtl))
        # Empirically verified on Gold-20 Arabic (-4.07pp CER, +107 GT hits): fuse arabic_tarima (w=0.35)
        # in CTC log-probability space with arabic_documentary_ft!
        ens_path: str | None = None
        if active_preset == "arabic_documentary_ft" and "arabic_tarima" in KRAKEN_MODELS:
            from rediscover.ocr.adapters.kraken_wsl import is_wsl_kraken_model_installed

            if is_wsl_kraken_model_installed("arabic_tarima"):
                ens_path = KRAKEN_MODELS["arabic_tarima"]["path"]
        beam_applied = 0
        for r in layer_results:
            w_img = r.get("_win_img")
            r_conf = float(r.get("confidence") or 0.0)
            # Skip blank/pure-noise blocks (conf < 0.35, e.g. blank verso ENA 3965.12) so LM beam never hallucinates!
            if w_img is None or int(r.get("word_count") or 0) < 2 or r_conf < 0.35:
                continue
            blk_preset = str(r.get("preset") or active_preset)
            blk_script = str(r.get("script") or (detected_script.split("+")[0] if "+" in detected_script else detected_script))
            blk_rtl = bool(KRAKEN_MODELS.get(blk_preset, {}).get("rtl", eff_rtl_beam))
            # Only blend formal/Maghrebi `arabic_tarima` when greedy conf >= 0.72 (formal codices);
            # cursive Genizah documentary hands (conf < 0.72) perform much better with pure `arabic_documentary_ft`!
            use_ens = ens_path if (ens_path and blk_preset == "arabic_documentary_ft" and r_conf >= 0.72) else None
            p_bm = _run_warm_beam_pass(
                w_img,
                blk_preset,
                blk_script,
                blk_rtl,
                legacy_segment=bool(r.get("_win_legacy", False)),
                seg_model_path=eff_seg_path,
                seg_device=eff_seg_device,
                rec_device=eff_rec_device,
                lexicon_json=beam_lexicon_json,
                bigrams_json=beam_bigrams_json,
                ensemble_model_path=use_ens,
                ensemble_weight=0.30,
                threads=threads,
            )
            if p_bm is not None:
                bm_prov = (p_bm.metadata or {}).get("model_provenance")
                if isinstance(bm_prov, dict) and bm_prov:
                    key = str(bm_prov.get("preset_id") or blk_preset or "")
                    if key:
                        captured_provenance_by_preset[key] = dict(bm_prov)
            if p_bm is not None and p_bm.text.strip():
                sc_bm, lex_bm = _score_page(p_bm, blk_script)
                lh_bm = lexicon_hits(p_bm.text, blk_script) if blk_script in {"hebrew", "arabic", "syriac", "greek", "latin", "sanskrit", "european", "german"} else {"unique_lex3": lex_bm}
                lh_gr = lexicon_hits(r["text"], blk_script) if blk_script in {"hebrew", "arabic", "syriac", "greek", "latin", "sanskrit", "european", "german"} else {"unique_lex3": int(r["lex3"])}
                uniq_bm = int(lh_bm.get("unique_lex3", lex_bm))
                uniq_gr = int(lh_gr.get("unique_lex3", int(r["lex3"])))
                bm_ent = float((p_bm.metadata or {}).get("ctc_entropy") or 0.0) or None
                bm_nent = float((p_bm.metadata or {}).get("ctc_norm_entropy") or 0.0) or None
                bm_unc = int((p_bm.metadata or {}).get("total_uncertain_chars") or 0)
                bm_unc_rate = bm_unc / float(max(1, len(p_bm.text)))
                coh_bm = evaluate_ctc_coherence_gate(
                    p_bm.text,
                    blk_script,
                    confidence=float(p_bm.confidence or r_conf),
                    ctc_entropy=bm_ent,
                    ctc_norm_entropy=bm_nent,
                    uncertain_char_rate=bm_unc_rate,
                    beam_decoded=True,
                )
                coh_gr = evaluate_ctc_coherence_gate(
                    r["text"],
                    blk_script,
                    confidence=r_conf,
                    ctc_entropy=bm_ent,
                    ctc_norm_entropy=bm_nent,
                    beam_decoded=False,
                )
                beam_coherence_rejected = bool((not coh_bm["passed"]) and coh_gr["passed"])
                trace.append(
                    {
                        "stage": "stage3d_ctc_beam_fusion",
                        "block_id": r["block_id"],
                        "greedy_lex3": r["lex3"],
                        "beam_lex3": lex_bm,
                        "greedy_uniq_lex3": uniq_gr,
                        "beam_uniq_lex3": uniq_bm,
                        "greedy_score": r["score"],
                        "beam_score": sc_bm,
                        "ctc_entropy": bm_ent,
                        "ctc_norm_entropy": bm_nent,
                        "coherence_passed": coh_bm["passed"],
                        "coherence_rejected": beam_coherence_rejected,
                        "changed_lines": p_bm.metadata.get("changed_lines", 0),
                    }
                )
                if bm_ent is not None:
                    r["ctc_entropy"] = bm_ent
                    r["ctc_norm_entropy"] = bm_nent
                r["uncertain_chars_count"] = bm_unc
                # Anti-hallucination gate on low-conf greedy blocks (<0.45) + CTC coherence gate:
                # never accept beam if it introduces a function-word hallucination flood!
                low_conf_ok = (r_conf >= 0.45) or (uniq_bm > uniq_gr and sc_bm > float(r["score"]))
                if (not beam_coherence_rejected) and low_conf_ok and (lex_bm >= int(r["lex3"]) or sc_bm >= float(r["score"]) - 0.15):
                    r["greedy_text"] = r["text"]
                    r["text"] = p_bm.text
                    r["lex3"] = lex_bm
                    r["score"] = sc_bm
                    r["line_count"] = len(p_bm.lines)
                    r["word_count"] = len(p_bm.text.split())
                    r["confidence"] = p_bm.confidence
                    r["beam_decoded"] = True
                    beam_applied += 1
                # Always stash exact line bboxes/confidences from warm Kraken pass for Stage 3e line rescue!
                if p_bm.metadata.get("lines_detail"):
                    r["_lines_detail"] = p_bm.metadata.get("lines_detail")
        if beam_applied > 0:
            total_lex3 = sum(r["lex3"] for r in layer_results)
            total_score = sum(r["score"] for r in layer_results)
            edge_rescues.append(f"ctc_beam_lm({beam_applied}blk)")

    # ------------------------------------------------------------------ Stage 3e: Specialist Line-Crop HTR Rescue
    # Routes qualifying low-confidence lines on Early Modern European (-> LightOnOCR-3-4B),
    # German Kanzleischrift (-> Medusa0.1Line-9B), German Kurrent (-> LightOnOCR-3-1B-German-Kurrent),
    # and Medieval Latin/Charters (-> Medusa0.1Line-9B). Strictly skips Hebrew & Arabic!
    if enable_line_rescue and runner is None and detected_script in SPECIALIST_LINE_RESCUE_POLICY:
        spec_model, spec_url = _pick_installed_specialist_model(detected_script, preset=active_preset)
        if spec_model and spec_url:
            total_rescued_lines = 0
            for r in layer_results:
                w_img = r.get("_win_img")
                ldet = r.get("_lines_detail") or []
                if w_img is None or not ldet or float(r.get("confidence") or 0.0) < 0.35:
                    continue
                res3e = rescue_low_conf_lines_specialist(
                    w_img,
                    ldet,
                    script=detected_script,
                    model_id=spec_model,
                    lemonade_url=spec_url,
                )
                if res3e["applied"] and res3e["text"].strip():
                    sc_3e = lexical_page_score(res3e["text"], max(float(r.get("confidence") or 0.0), 0.72), detected_script)
                    lx_3e = lexicon_hits(res3e["text"], detected_script)["lex3"]
                    trace.append(
                        {
                            "stage": "stage3e_specialist_line_rescue",
                            "block_id": r["block_id"],
                            "model": spec_model,
                            "rescued_lines": res3e["rescued_count"],
                            "candidate_lines": res3e["candidate_count"],
                            "before_lex3": r["lex3"],
                            "after_lex3": lx_3e,
                        }
                    )
                    r["pre_rescue_text"] = r["text"]
                    r["text"] = res3e["text"]
                    r["lex3"] = lx_3e
                    r["score"] = max(float(r["score"]), sc_3e)
                    r["word_count"] = len(res3e["text"].split())
                    r["specialist_line_rescue"] = {
                        "model": spec_model,
                        "rescued_lines": res3e["rescued_count"],
                        "candidate_lines": res3e["candidate_count"],
                    }
                    total_rescued_lines += int(res3e["rescued_count"])
            if total_rescued_lines > 0:
                total_lex3 = sum(r["lex3"] for r in layer_results)
                total_score = sum(r["score"] for r in layer_results)
                highest_stage = "stage3e_specialist_line_rescue"
                edge_rescues.append(f"line_rescue:{spec_model}({total_rescued_lines}ln)")

    # Strip internal image buffers before JSON serialization
    for r in layer_results:
        r.pop("_win_img", None)
        r.pop("_win_legacy", None)
        r.pop("_lines_detail", None)

    # ------------------------------------------------------------------ Stage 4: Yelp & investigation queue
    confs = [r["confidence"] for r in layer_results if r["word_count"] > 0]
    mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
    ents = [float(r["ctc_entropy"]) for r in layer_results if r.get("ctc_entropy") is not None]
    nents = [float(r["ctc_norm_entropy"]) for r in layer_results if r.get("ctc_norm_entropy") is not None]
    mean_ctc_ent = round(sum(ents) / len(ents), 4) if ents else None
    mean_ctc_nent = round(sum(nents) / len(nents), 4) if nents else None
    total_words = sum(r["word_count"] for r in layer_results)
    total_lines = sum(int(r.get("line_count") or 0) for r in layer_results)
    total_unc_chars = sum(int(r.get("uncertain_chars_count") or 0) for r in layer_results)
    combined_plain = "\n".join(str(r.get("text") or "") for r in layer_results if r.get("text"))
    unc_char_rate = (total_unc_chars / float(max(1, len(combined_plain)))) if total_unc_chars > 0 else None
    eval_script_final = detected_script.split("+")[0] if "+" in detected_script else detected_script
    final_lx = (
        lexicon_hits(combined_plain, eval_script_final)
        if eval_script_final in {"hebrew", "arabic", "persian", "ottoman", "syriac", "greek", "latin", "sanskrit", "european", "english", "german"}
        else None
    )
    coherence_gate = evaluate_ctc_coherence_gate(
        combined_plain,
        eval_script_final,
        confidence=mean_conf,
        ctc_entropy=mean_ctc_ent,
        ctc_norm_entropy=mean_ctc_nent,
        uncertain_char_rate=unc_char_rate,
        beam_decoded=any(r.get("beam_decoded") for r in layer_results),
    )

    reasons: list[str] = []
    if total_lex3 < min_acceptable_lex3:
        reasons.append(f"low_lex3({total_lex3}<{min_acceptable_lex3})")
    if total_words < 5 or (total_words < 10 and total_lex3 < min_acceptable_lex3):
        reasons.append(f"low_word_yield({total_words})")
    if mean_conf < 0.48:
        reasons.append(f"severe_low_confidence({mean_conf:.2f}<0.48)")
    elif total_lex3 < min_acceptable_lex3 * 2 and mean_conf < 0.62:
        reasons.append(f"low_confidence({mean_conf:.2f}<0.62)")
    if total_lines >= 40 and (total_words / float(max(1, total_lines))) < 1.85 and mean_conf < 0.72:
        reasons.append(f"oversegmented_noise({total_lines}L,{total_words}W,conf={mean_conf:.2f})")
    if (
        final_lx is not None
        and total_lex3 >= 12
        and mean_conf < 0.68
        and (float(final_lx.get("unique_content_lex3", final_lx["unique_lex3"])) / float(max(1, total_lex3))) < 0.22
    ):
        reasons.append(
            f"repetitive_stopword_loop(uniq_content={final_lx.get('unique_content_lex3', 0)}/{total_lex3})"
        )
    if not coherence_gate["passed"]:
        for cr in coherence_gate["reasons"]:
            reasons.append(f"ctc_coherence_gate:{cr}")
    if contrast_probe["is_globally_faint"] and total_lex3 < min_acceptable_lex3 * 2:
        reasons.append(f"globally_faint({contrast_probe['global_contrast']:.3f})")

    needs_investigation = len(reasons) > 0
    yelp = (
        f"YELP: low OCR recovery after Stages 0-3 ({', '.join(reasons)}) — marked to investigate."
        if needs_investigation
        else ""
    )
    if needs_investigation:
        highest_stage = "stage4_needs_investigation"
        if investigation_log_path is not None:
            _append_investigation_record(
                investigation_log_path,
                {
                    "logged_at": datetime.now(timezone.utc).isoformat(),
                    "image_path": str(img_path),
                    "requested_script": primary_script,
                    "detected_script": detected_script,
                    "preset": active_preset,
                    "total_lex3": total_lex3,
                    "total_words": total_words,
                    "mean_confidence": mean_conf,
                    "contrast_probe": contrast_probe,
                    "edge_rescues": edge_rescues,
                    "reasons": reasons,
                },
            )

    combined_sections = [
        f"=== {r['block_id']} ({r['kind']}, {r['angle_deg']:+.0f}deg, {r['variant']}"
        + (", flipped" if r.get("flipped_180") else "")
        + (", mirrored" if r.get("mirrored") else "")
        + f") ===\n{r['text'].strip()}"
        for r in layer_results
        if r["text"].strip()
    ]

    active_meta = KRAKEN_MODELS.get(active_preset) or {}
    rec_ver = resolve_model_version_meta(active_preset)
    seg_ver = resolve_seg_model_version_meta(eff_seg_path or seg_model_id)
    captured_provenance = captured_provenance_by_preset.get(active_preset) or (
        next(iter(captured_provenance_by_preset.values())) if len(captured_provenance_by_preset) == 1 else {}
    )
    model_provenance: dict[str, Any] = {
        "preset_id": active_preset,
        "model_version": rec_ver["model_version"],
        "model_filename": captured_provenance.get("model_filename") or Path(str(active_meta.get("path") or "")).name,
        "model_sha256_12": captured_provenance.get("model_sha256_12", ""),
        "model_mtime_utc": captured_provenance.get("model_mtime_utc", ""),
        "synthetic_augmented": bool(active_meta.get("synthetic_augmented", False)),
        "base_clean_model": str(active_meta.get("base_clean_model") or active_preset),
        "ensemble_preset": captured_provenance.get("ensemble_preset", ""),
        "ensemble_model_version": captured_provenance.get("ensemble_model_version", ""),
        "ensemble_sha256_12": captured_provenance.get("ensemble_sha256_12", ""),
        "seg_model_id": seg_ver["seg_model_id"],
        "seg_model_version": seg_ver["seg_model_version"],
        "seg_model_sha256_12": captured_provenance.get("seg_model_sha256_12", ""),
        "seg_synthetic_augmented": bool(seg_ver["seg_synthetic_augmented"]),
        "decode_mode": captured_provenance.get("decode_mode", "beam" if use_beam else "greedy"),
        "kraken_version": captured_provenance.get("kraken_version", ""),
        "torch_version": captured_provenance.get("torch_version", ""),
        "seg_device_requested": captured_provenance.get("seg_device_requested", eff_seg_device),
        "seg_device_used": captured_provenance.get("seg_device_used", "cpu"),
        "rec_device_used": captured_provenance.get("rec_device_used", "cpu"),
        "ocr_timestamp_utc": captured_provenance.get("ocr_timestamp_utc") or datetime.now(timezone.utc).isoformat(),
    }
    stage0_rec = recommend_synth_mode_from_probe(
        contrast_probe,
        multi_directional=is_multi_dir,
    )

    return {
        "mode": "escalation_ladder",
        "engine": f"kraken_wsl:{active_preset}:escalate",
        "model_used": f"Kraken ({active_preset})",
        "kraken_preset": active_preset,
        "model_version": model_provenance["model_version"],
        "model_provenance": model_provenance,
        "synthetic_augmented": bool(active_meta.get("synthetic_augmented", False)),
        "base_clean_model": str(active_meta.get("base_clean_model") or active_preset),
        "seg_model_id": seg_model_id,
        "seg_synthetic_augmented": bool(seg_model_id == "blla_wave4_archival"),
        "stage0_damage_recommendation": stage0_rec,
        "requested_script": primary_script,
        "detected_script": detected_script,
        "is_bilingual": is_bilingual_layers,
        "block_routing": layer_routing_summary,
        "auto_route": auto_route_info,
        "highest_stage": highest_stage,
        "contrast_probe": contrast_probe,
        "coherence_gate": coherence_gate,
        "multi_directional": is_multi_dir,
        "block_count": len(layer_results),
        "blocks": layer_results,
        "degraded_rescues": [],
        "edge_rescues": edge_rescues,
        "total_words": total_words,
        "total_lex3": total_lex3,
        "mean_confidence": mean_conf,
        "needs_investigation": needs_investigation,
        "investigation_reasons": reasons,
        "yelp": yelp,
        "combined_text": "\n\n".join(combined_sections),
        "trace": trace,
        "escalation_trace": trace,
    }
