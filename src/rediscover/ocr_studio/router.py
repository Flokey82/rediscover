"""Standalone Rediscover OCR & Paleography Studio API (:8090) with 1-click Cross-Import to Explorer & Social."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter, extract_json_object


class StudioBatchFetchReq(BaseModel):
    preset: str = "medical_recipes"
    box_prefix: str = "T-S Ar.39"
    count: int = 15
    max_pages_per_frag: int = 1


class StudioLayoutReq(BaseModel):
    local_path: str
    rtl: bool = True


class StudioContrastSweepReq(BaseModel):
    local_path: str
    bbox: list[int] | None = None  # optional [x0, y0, x1, y1] in cropped parchment coords
    angle_deg: float = 0.0


class StudioOcrBlocksReq(BaseModel):
    local_path: str
    engine: str = "auto"  # auto | kraken_<preset> | lemonade_vision
    model: str | None = None
    model_variant: str = "clean"  # clean | synth | auto_stage0
    seg_model: str = "stock_blla"  # stock_blla | blla_wave4_archival | auto_stage0
    language_hint: str = ""
    rtl: bool = True
    use_straightened_for_curved: bool = False
    rescue_degraded_zones: bool = True
    max_blocks: int = 4
    # Optional single-zone / contrast-variant override
    roi_bbox: list[int] | None = None
    roi_angle_deg: float = 0.0
    contrast_variant: str = ""  # "" | red_clahe | dstretch_ghost_ink | blue_ghost_retinex | strikethrough_clean | ...
    # Kraken multi-direction mode:
    #   "escalate" = unified Stage 0->4 ladder (contrast probe + orientation layers + targeted sauvola/retinex + mirror/cross-script/ribbon rescue + Stage 4 investigation yelp)
    #   "layers"   = glyph-level orientation layers only (Stage 0+1)
    #   "blocks"   = legacy patch-grid directional blocks
    layout_method: str = "escalate"


class StudioDamageProbeReq(BaseModel):
    local_path: str
    engine: str = "auto"
    language_hint: str = ""


class StudioCompareCleanSynthReq(BaseModel):
    local_path: str
    engine: str = "auto"
    language_hint: str = ""
    seg_model: str = "stock_blla"  # stock_blla | blla_wave4_archival
    decode_mode: str = "greedy"  # greedy | beam
    clean_mat: bool = True


class StudioLacunaReq(BaseModel):
    text: str
    region: str = ""
    genre: str = ""
    top_k: int = 4


class StudioClusterReq(BaseModel):
    pool_filter: str = "all"
    similarity_threshold: float = 0.72
    top_joins: int = 25


class StudioBaseTextReq(BaseModel):
    text: str = ""
    fragments: dict[str, str] = {}
    domain: str = "arabic_premodern"
    top_k: int = 5
    max_seq_gap: int = 1


class StudioStylometryReq(BaseModel):
    doc_id: str | None = None
    text: str = ""
    date_ce: int | None = None
    top_k: int = 10
    strict_only: bool = False


class CrossImportExplorerReq(BaseModel):
    doc_id: str = ""
    title: str
    text: str
    domain: str = "arabic_premodern"
    region: str = "Egypt"
    date_ce: int | None = None
    genre: str = "OCR Studio Edition"
    local_path: str = ""


class CrossImportSocialReq(BaseModel):
    letter_id: str = ""
    title: str
    text: str
    translation: str = ""
    date_text: str = ""
    place: str = "Fustat / Egypt"
    languages: str = "Judaeo-Arabic"
    local_path: str = ""


class PostCorrScanReq(BaseModel):
    input_path: str
    pilot_id: str = ""
    script: str = "arabic"
    language: str = ""
    auto_route_multilingual: bool = False
    max_pages: int | None = None


class PostCorrReviewReq(BaseModel):
    pilot_id: str
    original: str
    proposed: str
    verdict: str  # accept | reject | edit
    profile: str
    human_text: str = ""
    action: str = "sub"
    count: int = 1
    notes: str = ""


class ClinicalTranslateReq(BaseModel):
    text: str
    shelfmark: str = ""


class StudioMultilingualReq(BaseModel):
    local_path: str
    script_pair: str = "hebrew+arabic"  # hebrew+arabic | greek+latin | latin+european
    scripts: list[str] | None = None
    allow_contrast: bool = True


class StudioHangmanReq(BaseModel):
    pattern: str
    script: str = "auto"
    target_width_px: float | None = None
    char_width_px: float | None = None
    space_width_px: float | None = None
    gap_flex: int = 1
    top_k: int = 8


class StudioWordBoundaryReq(BaseModel):
    text: str
    script: str = "auto"
    enable_joins: bool = True
    enable_splits: bool = True


class StudioBeamOcrReq(BaseModel):
    local_path: str
    engine: str = "auto"
    model_variant: str = "clean"  # clean | synth | auto_stage0
    seg_model: str = "stock_blla"  # stock_blla | blla_wave4_archival | auto_stage0
    language_hint: str = ""
    beam_width: int = 16
    alpha_word: float = 0.50
    gamma_char: float = 0.13
    beta_space: float = 1.10
    alpha_bigram: float = 0.45
    clean_mat: bool = True


class StudioPartialGlyphReq(BaseModel):
    local_path: str
    torn_bbox: list[int]  # [x0, y0, x1, y1]
    surviving_side: str = "top"  # full | top | bottom | left | right
    keep_frac: float = 0.55
    script: str = "hebrew"
    top_k: int = 5


class GauntletToggleReq(BaseModel):
    local_path: str
    item_id: str = ""
    shelfmark: str = ""
    category: str = "user_flagged_tricky"
    notes: str = ""
    script: str = "hebrew"
    script: str = "hebrew"
    language: str = "Judaeo-Arabic"
    model: str | None = None


class BulkImportCampaignReq(BaseModel):
    run_id: str
    min_tier: str = "USABLE_MED"  # GOLD_HIGH | USABLE_MED
    domain: str = "arabic_premodern"


class ArenaHarvestFolioReq(BaseModel):
    local_path: str
    engine: str = "auto"
    script: str = ""
    max_conf: float = 0.72
    min_uncertain: int = 3
    max_lines_per_folio: int = 6


class ArenaHarvestPackReq(BaseModel):
    pack_id: str
    max_folios: int = 5
    max_lines_per_folio: int = 3
    max_conf: float = 0.72
    min_uncertain: int = 3


class ArenaRunBatchReq(BaseModel):
    model_specs: list[dict[str, Any]]
    line_ids: list[str] | None = None
    script_filter: str = ""
    force: bool = False
    unload_between_models: bool = True
    keep_last_loaded: bool = True
    async_mode: bool = True


class ArenaPullHfReq(BaseModel):
    catalog_id: str


class ArenaClearReq(BaseModel):
    line_ids: list[str] | None = None


class ScriptAtlasReclusterReq(BaseModel):
    n_clusters: int = 6


class ScriptAtlasRouteReq(BaseModel):
    local_path: str




def create_ocr_studio_app(
    *,
    data_root: Path = Path("data"),
    db_path: Path = Path("data/rediscover.db"),
    social_db_path: Path = Path("data/social.db"),
    lemonade_url: str = DEFAULT_LEMONADE_URL,
) -> FastAPI:
    app = FastAPI(title="Rediscover OCR & Paleography Studio", version="0.1.0")
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    router = LLMRouter(lemonade_url=lemonade_url)
    scans_root = (data_root / "scans").resolve()
    eval_packs_root = (data_root / "eval" / "packs").resolve()
    base_matchers: dict[str, Any] = {}

    def _resolve_scan(rel: str) -> Path:
        raw = (rel or "").strip().replace("\\", "/")
        if raw.startswith("eval_packs/"):
            sub = raw[len("eval_packs/") :]
            p = (eval_packs_root / sub).resolve()
            try:
                p.relative_to(eval_packs_root)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid eval pack path")
            if not p.exists() or not p.is_file():
                raise HTTPException(status_code=404, detail=f"Eval pack image not found: {rel}")
            return p
        p = (scans_root / raw).resolve()
        try:
            p.relative_to(scans_root)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid scan path")
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=404, detail=f"Scan not found: {rel}")
        return p

    def _load_meta(folder: Path) -> dict[str, Any]:
        mp = folder / "fragment_meta.json"
        if mp.exists():
            try:
                return json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    @app.get("/", response_class=HTMLResponse)
    def studio_home() -> HTMLResponse:
        return HTMLResponse((static_dir / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/studio/models")
    def api_models() -> dict[str, Any]:
        from rediscover.ocr.adapters.kraken_wsl import (
            KRAKEN_MODELS,
            list_kraken_seg_models,
            resolve_clean_synth_pair,
        )

        kraken_catalog: list[dict[str, Any]] = []
        for mid, info in KRAKEN_MODELS.items():
            pair = resolve_clean_synth_pair(mid)
            kraken_catalog.append(
                {
                    "id": mid,
                    "label": info.get("label") or mid,
                    "script": info.get("script") or "hebrew",
                    "rtl": bool(info.get("rtl", False)),
                    "synthetic_augmented": bool(info.get("synthetic_augmented", False)),
                    "base_clean_model": str(info.get("base_clean_model") or mid),
                    "has_synth_pair": bool(pair["has_synth_pair"]),
                    "paired_clean_preset": pair["clean_preset"],
                    "paired_synth_preset": pair["synth_preset"],
                    "description": info.get("description") or "",
                }
            )
        seg_catalog = list_kraken_seg_models()

        try:
            dl = router.list_downloaded_models()
            vis = [m["id"] for m in dl if "vision" in (m.get("labels") or [])]
            best = router.pick_best_model(role="vision")
            return {
                "vision_models": vis,
                "default_vision": best,
                "kraken_models": kraken_catalog,
                "seg_models": seg_catalog,
            }
        except Exception as exc:
            return {
                "vision_models": [],
                "default_vision": "",
                "kraken_models": kraken_catalog,
                "seg_models": seg_catalog,
                "error": str(exc),
            }

    @app.get("/api/studio/scans")
    def api_scans(pool: str = Query("all")) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        pf = (pool or "all").strip().lower()
        if scans_root.exists():
            for sub in sorted(scans_root.iterdir()):
                if not sub.is_dir():
                    continue
                meta = _load_meta(sub)
                sp = str(meta.get("preset") or "").lower()
                if pf != "all":
                    if pf == "known_joins" and not (sub.name.startswith("join_") or sp == "known_joins"):
                        continue
                    elif pf == "medical_recipes" and not (sub.name.startswith("med_") or sp == "medical_recipes"):
                        continue
                    elif pf == "same_box" and not (sub.name.startswith("box_") or sp == "same_box"):
                        continue
                    elif pf == "unclassified" and not (sub.name.startswith("unclass_") or sp == "unclassified"):
                        continue
                for img in sorted(sub.glob("*")):
                    if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}:
                        continue
                    rel = f"{sub.name}/{img.name}"
                    items.append(
                        {
                            "local_path": rel,
                            "folder": sub.name,
                            "image_url": f"/api/studio/image?path={rel}",
                            "shelfmark": meta.get("shelfmark") or rel,
                            "pgpid": meta.get("pgpid") or "",
                            "languages": meta.get("languages") or "",
                            "orig_type": meta.get("orig_type") or "",
                            "description": meta.get("description") or "",
                            "preset": meta.get("preset") or "",
                            "join_group_id": meta.get("join_group_id") or "",
                        }
                    )
        return {"count": len(items), "items": items}

    @app.get("/api/studio/image")
    def api_image(path: str = Query(...)) -> FileResponse:
        p = _resolve_scan(path)
        return FileResponse(str(p))

    @app.post("/api/studio/fetch-batch")
    def api_fetch_batch(req: StudioBatchFetchReq) -> dict[str, Any]:
        from rediscover.core.joins import fetch_pgp_fragment_batch

        return fetch_pgp_fragment_batch(
            data_root=data_root,
            preset=req.preset,
            box_prefix=req.box_prefix,
            count=req.count,
            max_pages_per_frag=req.max_pages_per_frag,
        )

    @app.post("/api/studio/layout-analyze")
    def api_layout_analyze(req: StudioLayoutReq) -> dict[str, Any]:
        from rediscover.ocr.layout import analyze_manuscript_layout

        p = _resolve_scan(req.local_path)
        meta = _load_meta(p.parent)
        res = analyze_manuscript_layout(p, rtl=req.rtl, include_b64=True)
        res["local_path"] = req.local_path
        res["meta"] = meta
        return res

    @app.post("/api/studio/contrast-sweep")
    def api_contrast_sweep(req: StudioContrastSweepReq) -> dict[str, Any]:
        from rediscover.ocr.layout import (
            _encode_jpg_b64,
            _load_bgr,
            _rotate_image_bound,
            detect_and_level_tilted_scrap,
            enhance_patch_variants,
            erase_non_parchment_mat,
            isolate_parchment_clean,
        )

        p = _resolve_scan(req.local_path)
        parch_raw, mask, _ = isolate_parchment_clean(_load_bgr(p))
        parch = erase_non_parchment_mat(parch_raw, mask)
        parch, _, _ = detect_and_level_tilted_scrap(parch, mask)
        h, w = parch.shape[:2]
        if req.bbox and len(req.bbox) == 4:
            x0, y0, x1, y1 = [int(v) for v in req.bbox]
            x0, x1 = max(0, min(w - 1, x0)), max(1, min(w, x1))
            y0, y1 = max(0, min(h - 1, y0)), max(1, min(h, y1))
            crop = parch[y0:y1, x0:x1]
        else:
            crop = parch
        if abs(float(req.angle_deg)) >= 2.0:
            crop = _rotate_image_bound(crop, float(req.angle_deg))
        sw = enhance_patch_variants(crop)
        variants_out = [
            {
                "name": v["name"],
                "legibility_score": v["legibility_score"],
                "otsu_separability": v["otsu_separability"],
                "image_b64": _encode_jpg_b64(v["image_bgr"], max_side=780),
            }
            for v in sw["variants"].values()
        ]
        return {
            "best_variant": sw["best_variant"],
            "best_score": sw["best_score"],
            "raw_score": sw["raw_score"],
            "variants": variants_out,
        }

    def _infer_kraken_preset_from_meta(
        eng: str, meta: dict[str, Any], language_hint: str, local_path: str
    ) -> tuple[str, bool]:
        """Resolve `(kraken_preset, use_kraken)` from engine string & scan metadata."""
        from rediscover.ocr.adapters.kraken_wsl import (
            KRAKEN_MODELS,
            default_hebrew_kraken_preset,
            is_wsl_kraken_model_installed,
        )

        e = (eng or "auto").strip().lower()
        if e == "auto":
            lang_blob = f"{meta.get('languages', '')} {meta.get('shelfmark', '')} {language_hint} {local_path}".lower()
            has_heb = any(k in lang_blob for k in ("judaeo", "judeo", "hebrew", "aramaic", "heb.", "genizah_hebrew"))
            has_ar_path = any(k in lang_blob for k in ("arabic", "rasam", "bulac", "ms_ara", "maghreb", "dent_ar_"))
            if any(k in lang_blob for k in ("latin", "cremma-medieval-lat", "medieval_latin", "dent_lat_")):
                e = "kraken_latin_catmus"
            elif any(k in lang_blob for k in ("early modern", "early_modern", "european", "french", "cremma-mss-17", "prize")):
                e = "kraken_european_vernacular_em_ft" if is_wsl_kraken_model_installed("european_vernacular_em_ft") else "kraken_european_mccatmus"
            elif any(k in lang_blob for k in ("greek", "p.cair.zen", "zenon", "byz", "dent_grk_")):
                e = "kraken_greek_papyrus_ft" if is_wsl_kraken_model_installed("greek_papyrus_ft") else "kraken_greek_minuscule"
            elif any(k in lang_blob for k in ("syriac", "serto", "estrang")):
                e = "kraken_syriac_codex_ft"
            elif any(k in lang_blob for k in ("sanskrit", "devanagari", "pothi")):
                e = "kraken_sanskrit_devanagari_ft"
            elif any(k in lang_blob for k in ("ethiopic", "geez", "ge'ez")):
                e = "kraken_ethiopic_geez_ft"
            elif any(k in lang_blob for k in ("bulac", "rasam", "maghreb", "ms_ara")) and not has_heb:
                e = "kraken_arabic_documentary_ft" if is_wsl_kraken_model_installed("arabic_documentary_ft") else "kraken_arabic_tarima"
            elif "dent_ar_" in lang_blob and not has_heb:
                e = "kraken_arabic_documentary_ft" if is_wsl_kraken_model_installed("arabic_documentary_ft") else "kraken_arabic_muharaf"
            elif has_ar_path and not has_heb:
                e = "kraken_arabic_documentary_ft" if is_wsl_kraken_model_installed("arabic_documentary_ft") else "lemonade_vision"
            elif has_heb or any(k in lang_blob for k in ("t-s", "or.1080", "ena ", "bodl", "dent_med_pgp_", "pgp_")):
                e = f"kraken_{default_hebrew_kraken_preset()}"
            else:
                e = "lemonade_vision"

        use_krk = e.startswith("kraken_")
        preset = e[len("kraken_") :] if use_krk else "hebrew_biblia"
        if use_krk and preset not in KRAKEN_MODELS:
            preset = default_hebrew_kraken_preset()
        return preset, use_krk

    @app.post("/api/studio/damage-probe")
    def api_damage_probe(req: StudioDamageProbeReq) -> dict[str, Any]:
        from rediscover.ocr.adapters.kraken_wsl import resolve_clean_synth_pair
        from rediscover.ocr.escalation import probe_stage0_damage_for_image

        p = _resolve_scan(req.local_path)
        meta = _load_meta(p.parent)
        base_preset, use_krk = _infer_kraken_preset_from_meta(req.engine, meta, req.language_hint, req.local_path)
        pair = resolve_clean_synth_pair(base_preset) if use_krk else {
            "clean_preset": base_preset,
            "synth_preset": "",
            "has_synth_pair": False,
        }
        probe = probe_stage0_damage_for_image(p)
        probe["local_path"] = req.local_path
        probe["base_clean_preset"] = pair.get("clean_preset", "")
        probe["paired_synth_preset"] = pair.get("synth_preset", "")
        probe["has_synth_pair"] = bool(pair.get("has_synth_pair", False))
        if not probe["has_synth_pair"] and probe["recommended_variant"] == "synth":
            probe["recommended_variant"] = "clean"
            probe["recommended_synthetic_augmented"] = False
            probe["summary"] += " (No Wave 3 synthetic partner registered for this preset; staying on Clean model.)"
        return probe

    @app.post("/api/studio/compare-clean-synth")
    def api_compare_clean_synth(req: StudioCompareCleanSynthReq) -> dict[str, Any]:
        from difflib import SequenceMatcher
        from rediscover.ocr.adapters.kraken_wsl import (
            KRAKEN_MODELS,
            resolve_clean_synth_pair,
            resolve_kraken_seg_model,
            transcribe_page_kraken_wsl,
        )
        from rediscover.ocr.escalation import probe_stage0_damage_for_image
        from rediscover.ocr.layout import (
            _load_bgr,
            detect_and_level_tilted_scrap,
            erase_non_parchment_mat,
            isolate_parchment_clean,
        )
        from rediscover.ocr.lexicon import lexicon_hits

        p = _resolve_scan(req.local_path)
        meta = _load_meta(p.parent)
        base_preset, use_krk = _infer_kraken_preset_from_meta(req.engine, meta, req.language_hint, req.local_path)
        if not use_krk:
            raise HTTPException(status_code=400, detail="Clean vs. Wave 3 Synthetic comparison requires a Kraken HTR specialist.")

        pair = resolve_clean_synth_pair(base_preset)
        if not pair["has_synth_pair"]:
            raise HTTPException(
                status_code=400,
                detail=f"Preset '{pair['clean_preset']}' has no paired Wave 3 synthetic variant yet.",
            )

        clean_id = pair["clean_preset"]
        synth_id = pair["synth_preset"]
        clean_meta = KRAKEN_MODELS[clean_id]
        synth_meta = KRAKEN_MODELS[synth_id]
        script = str(clean_meta.get("script") or "hebrew")
        rtl = bool(clean_meta.get("rtl", script in {"hebrew", "arabic", "syriac"}))

        stage0_probe = probe_stage0_damage_for_image(p)
        seg_id = req.seg_model
        if seg_id == "auto_stage0":
            seg_id = stage0_probe.get("recommended_seg_model", "stock_blla")
        seg_info = resolve_kraken_seg_model(seg_id)
        seg_path = seg_info["path"] or None

        tmp_img: Path | None = None
        try:
            run_img = p
            if req.clean_mat:
                bgr = _load_bgr(p)
                p0, m0, _ = isolate_parchment_clean(bgr)
                p1 = erase_non_parchment_mat(p0, m0)
                p2, _, _ = detect_and_level_tilted_scrap(p1, m0)
                fd_i, iname = tempfile.mkstemp(suffix=".jpg", prefix="studio_cmp_")
                os.close(fd_i)
                tmp_img = Path(iname)
                cv2.imwrite(str(tmp_img), p2, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
                run_img = tmp_img

            def _run_one(model_id: str, m_meta: dict[str, Any]) -> dict[str, Any]:
                t0 = time.perf_counter()
                try:
                    from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm

                    pg = transcribe_page_kraken_warm(
                        run_img,
                        page_num=1,
                        model_path=m_meta["path"],
                        seg_model_path=seg_path,
                        script=script,
                        rtl=rtl,
                        decode_mode="beam" if req.decode_mode == "beam" else "greedy",
                        data_root=data_root,
                    )
                except Exception:
                    pg = transcribe_page_kraken_wsl(
                        run_img,
                        page_num=1,
                        model_path=m_meta["path"],
                        rtl=rtl,
                        seg_model_path=seg_path,
                    )
                sec = round(time.perf_counter() - t0, 2)
                lx = lexicon_hits(pg.text, script)
                words = [w for w in (pg.text or "").split() if w.strip()]
                lines = [ln.text for ln in pg.lines] if pg.lines else [x for x in (pg.text or "").splitlines() if x.strip()]
                return {
                    "preset": model_id,
                    "label": m_meta.get("label") or model_id,
                    "synthetic_augmented": bool(m_meta.get("synthetic_augmented", False)),
                    "base_clean_model": str(m_meta.get("base_clean_model") or model_id),
                    "text": pg.text or "",
                    "lines": lines,
                    "line_count": len(lines),
                    "word_count": len(words),
                    "confidence": round(float(pg.confidence or 0.0), 4),
                    "lex3": int(lx.get("lex3", 0)),
                    "unique_lex3": int(lx.get("unique_lex3", 0)),
                    "lex3_ratio": float(lx.get("lex3_ratio", 0.0)),
                    "sec": sec,
                }

            clean_res = _run_one(clean_id, clean_meta)
            synth_res = _run_one(synth_id, synth_meta)
        finally:
            if tmp_img is not None:
                tmp_img.unlink(missing_ok=True)

        # Build aligned line-by-line diff rows for side-by-side inspection
        c_lines = clean_res["lines"]
        s_lines = synth_res["lines"]
        n_rows = max(len(c_lines), len(s_lines))
        diff_rows: list[dict[str, Any]] = []
        changed_lines = 0
        for idx in range(min(n_rows, 80)):
            cl = c_lines[idx] if idx < len(c_lines) else ""
            sl = s_lines[idx] if idx < len(s_lines) else ""
            same = cl.strip() == sl.strip()
            if not same:
                changed_lines += 1
            sim = round(SequenceMatcher(None, cl, sl).ratio(), 3) if (cl or sl) else 1.0
            diff_rows.append(
                {
                    "line_num": idx + 1,
                    "clean": cl,
                    "synth": sl,
                    "changed": not same,
                    "similarity": sim,
                }
            )

        delta_lex3 = synth_res["lex3"] - clean_res["lex3"]
        delta_conf = round(synth_res["confidence"] - clean_res["confidence"], 4)
        delta_words = synth_res["word_count"] - clean_res["word_count"]
        if delta_lex3 >= 2 or (delta_lex3 >= 0 and delta_conf >= 0.03):
            winner_hint = "synth"
        elif delta_lex3 <= -2 or (delta_lex3 <= 0 and delta_conf <= -0.03):
            winner_hint = "clean"
        else:
            winner_hint = "tie"

        return {
            "mode": "clean_vs_synth_comparison",
            "local_path": req.local_path,
            "detected_script": script,
            "rtl": rtl,
            "seg_model_id": seg_info["id"],
            "seg_model_label": seg_info["label"],
            "seg_synthetic_augmented": bool(seg_info["synthetic_augmented"]),
            "stage0_damage_recommendation": stage0_probe,
            "clean": clean_res,
            "synth": synth_res,
            "delta_lex3": delta_lex3,
            "delta_conf": delta_conf,
            "delta_words": delta_words,
            "changed_lines": changed_lines,
            "total_compared_lines": n_rows,
            "winner_hint": winner_hint,
            "diff_rows": diff_rows,
        }

    @app.post("/api/studio/ocr-blocks")
    def api_ocr_blocks(req: StudioOcrBlocksReq) -> dict[str, Any]:
        from rediscover.ocr.adapters.kraken_wsl import (
            KRAKEN_MODELS,
            resolve_kraken_seg_model,
            resolve_preset_for_variant,
            transcribe_page_kraken_wsl,
        )
        from rediscover.ocr.adapters.lemonade_vision import transcribe_page_lemonade
        from rediscover.ocr.escalation import probe_stage0_damage_for_image
        from rediscover.ocr.layout import (
            _load_bgr,
            _rotate_image_bound,
            detect_and_level_tilted_scrap,
            enhance_patch_variants,
            erase_non_parchment_mat,
            isolate_parchment_clean,
            ocr_layout_blocks_kraken,
            ocr_layout_blocks_lemonade,
        )
        from rediscover.ocr.preprocess import score_ocr_page_unsupervised

        p = _resolve_scan(req.local_path)
        meta = _load_meta(p.parent)
        base_preset, use_kraken = _infer_kraken_preset_from_meta(req.engine, meta, req.language_hint, req.local_path)

        stage0_rec: dict[str, Any] | None = None
        eff_variant = (req.model_variant or "clean").strip().lower()
        eff_seg_id = (req.seg_model or "stock_blla").strip().lower()
        if use_kraken and (eff_variant == "auto_stage0" or eff_seg_id == "auto_stage0"):
            stage0_rec = probe_stage0_damage_for_image(p)
            if eff_variant == "auto_stage0":
                eff_variant = stage0_rec.get("recommended_variant", "clean")
            if eff_seg_id == "auto_stage0":
                eff_seg_id = stage0_rec.get("recommended_seg_model", "stock_blla")

        seg_info = resolve_kraken_seg_model(eff_seg_id)
        seg_path = seg_info["path"] or None

        if use_kraken:
            # If user explicitly picked a `_synth_v*` preset in engine dropdown and left variant=clean, honor explicit preset unless switched
            if bool((KRAKEN_MODELS.get(base_preset) or {}).get("synthetic_augmented")) and (req.model_variant or "clean").strip().lower() == "clean":
                var_info = resolve_preset_for_variant(base_preset, variant="synth")
            else:
                var_info = resolve_preset_for_variant(base_preset, variant=eff_variant)
            kraken_preset = var_info["preset"]
            eng = f"kraken_{kraken_preset}"
        else:
            var_info = {
                "preset": base_preset,
                "synthetic_augmented": False,
                "base_clean_model": base_preset,
                "has_synth_pair": False,
            }
            kraken_preset = base_preset
            eng = (req.engine or "lemonade_vision").strip().lower()

        chosen = (req.model or "").strip() or (router.pick_best_model(role="vision") if not use_kraken else kraken_preset)
        if not use_kraken and not chosen:
            raise HTTPException(status_code=400, detail="No Lemonade vision model available.")

        # Targeted single-ROI / single-contrast-variant OCR mode (e.g. degraded patch or uncertain word strip!)
        if req.roi_bbox and len(req.roi_bbox) == 4:
            parch_raw, mask_roi, _ = isolate_parchment_clean(_load_bgr(p))
            parch = erase_non_parchment_mat(parch_raw, mask_roi)
            parch, _, _ = detect_and_level_tilted_scrap(parch, mask_roi)
            h, w = parch.shape[:2]
            x0, y0, x1, y1 = [int(v) for v in req.roi_bbox]
            crop = parch[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
            if abs(float(req.roi_angle_deg)) >= 2.0:
                crop = _rotate_image_bound(crop, float(req.roi_angle_deg))
            if req.contrast_variant:
                sw = enhance_patch_variants(crop)
                if req.contrast_variant in sw["variants"]:
                    crop = sw["variants"][req.contrast_variant]["image_bgr"]
            fd, tname = tempfile.mkstemp(suffix=".jpg", prefix="studio_roi_")
            os.close(fd)
            tp = Path(tname)
            try:
                cv2.imwrite(str(tp), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
                if use_kraken:
                    page = transcribe_page_kraken_wsl(
                        tp,
                        page_num=1,
                        model_path=KRAKEN_MODELS[kraken_preset]["path"],
                        rtl=req.rtl,
                        seg_model_path=seg_path,
                    )
                else:
                    page = transcribe_page_lemonade(
                        image_path=tp,
                        page_num=1,
                        router=router,
                        model=chosen,
                        language_hint=req.language_hint,
                        preprocess_recipe="bg_div_red_clahe",
                        dual_view=not bool(req.contrast_variant),
                        auto_rotate=False,
                        force_rotation_deg=0,
                        metadata_hint=meta,
                    )
            finally:
                tp.unlink(missing_ok=True)
            return {
                "mode": "targeted_roi",
                "engine": eng,
                "model_used": page.model_used or chosen,
                "kraken_preset": kraken_preset if use_kraken else "",
                "synthetic_augmented": bool(var_info.get("synthetic_augmented", False)),
                "base_clean_model": str(var_info.get("base_clean_model") or ""),
                "seg_model_id": seg_info["id"] if use_kraken else "",
                "seg_synthetic_augmented": bool(seg_info["synthetic_augmented"]) if use_kraken else False,
                "stage0_damage_recommendation": stage0_rec,
                "contrast_variant": req.contrast_variant or "dual_view",
                "confidence": page.confidence,
                "score": round(score_ocr_page_unsupervised(page, script="auto"), 3),
                "combined_text": page.text,
                "translation": page.translation,
                "blocks": [
                    {
                        "block_id": "roi_zone",
                        "kind": "targeted_roi",
                        "angle_deg": req.roi_angle_deg,
                        "word_count": len(page.text.split()),
                        "confidence": page.confidence,
                        "text": page.text,
                        "translation": page.translation,
                    }
                ],
                "degraded_rescues": [],
            }

        if use_kraken:
            lm = (req.layout_method or "escalate").lower()
            model_meta = KRAKEN_MODELS.get(kraken_preset, {})
            inferred_script = str(model_meta.get("script") or ("arabic" if "arabic" in kraken_preset else "hebrew"))
            effective_rtl = bool(model_meta.get("rtl", req.rtl))
            if lm == "escalate" and not req.contrast_variant:
                from rediscover.ocr.escalation import escalate_ocr_page

                out = escalate_ocr_page(
                    p,
                    script=inferred_script,
                    kraken_preset=kraken_preset,
                    rtl=effective_rtl,
                    investigation_log_path=data_root / "eval" / "ocr_needs_investigation.jsonl",
                    seg_model_path=seg_path,
                    seg_model_id=seg_info["id"],
                )
                if stage0_rec is not None:
                    out["stage0_damage_recommendation"] = stage0_rec
                return out
            if lm in {"layers", "escalate"}:
                from rediscover.ocr.layout import ocr_orientation_layers_kraken

                lr = ocr_orientation_layers_kraken(p, kraken_preset=kraken_preset, rtl=req.rtl, contrast_variant=req.contrast_variant)
                blocks = [
                    {
                        "block_id": f"layer_{i + 1}_{L['family']}",
                        "kind": {"h": "main_horizontal", "v": "vertical_block"}.get(L["family"], "diagonal_margin"),
                        "angle_deg": L["angle_deg"],
                        "flipped_180": L["flipped_180"],
                        "used_straightened": False,
                        "area_frac": L["ink_frac"],
                        "confidence": L["confidence"],
                        "word_count": L["word_count"],
                        "line_count": L["line_count"],
                        "text": L["text"],
                        "translation": "",
                    }
                    for i, L in enumerate(lr["layers"])
                ]
                return {
                    "mode": "orientation_layers",
                    "engine": lr["engine"],
                    "model_used": f"Kraken ({kraken_preset})",
                    "kraken_preset": kraken_preset,
                    "synthetic_augmented": bool(var_info.get("synthetic_augmented", False)),
                    "base_clean_model": str(var_info.get("base_clean_model") or kraken_preset),
                    "seg_model_id": seg_info["id"],
                    "seg_synthetic_augmented": bool(seg_info["synthetic_augmented"]),
                    "stage0_damage_recommendation": stage0_rec,
                    "multi_directional": len(blocks) > 1,
                    "block_count": len(blocks),
                    "blocks": blocks,
                    "degraded_rescues": [],
                    "combined_text": lr["combined_text"],
                    "total_words": lr["total_words"],
                }
            res = ocr_layout_blocks_kraken(
                p,
                kraken_preset=kraken_preset,
                rtl=req.rtl,
                contrast_variant=req.contrast_variant,
                rescue_degraded_zones=req.rescue_degraded_zones,
                max_blocks=req.max_blocks,
            )
            res["mode"] = "multi_block"
            res["model_used"] = f"Kraken ({kraken_preset})"
            res["kraken_preset"] = kraken_preset
            res["synthetic_augmented"] = bool(var_info.get("synthetic_augmented", False))
            res["base_clean_model"] = str(var_info.get("base_clean_model") or kraken_preset)
            res["seg_model_id"] = seg_info["id"]
            res["seg_synthetic_augmented"] = bool(seg_info["synthetic_augmented"])
            res["stage0_damage_recommendation"] = stage0_rec
            return res

        res = ocr_layout_blocks_lemonade(
            p,
            router=router,
            model=chosen,
            language_hint=req.language_hint,
            metadata_hint=meta,
            rtl=req.rtl,
            use_straightened_for_curved=req.use_straightened_for_curved,
            rescue_degraded_zones=req.rescue_degraded_zones,
            max_blocks=req.max_blocks,
        )
        res["mode"] = "multi_block"
        res["model_used"] = chosen
        res["synthetic_augmented"] = False
        return res

    @app.post("/api/studio/restore-lacuna")
    def api_restore_lacuna(req: StudioLacunaReq) -> dict[str, Any]:
        from rediscover.core.lacuna import get_ground_truth_lacuna_index

        idx = get_ground_truth_lacuna_index(data_root)
        return idx.restore_text_lacunae(req.text, region=req.region, genre=req.genre, top_k=req.top_k)

    @app.post("/api/studio/multilingual-ocr")
    def api_multilingual_ocr(req: StudioMultilingualReq) -> dict[str, Any]:
        from rediscover.ocr.multilingual import DEFAULT_SCRIPT_PAIRS, transcribe_multilingual_page

        p = _resolve_scan(req.local_path)
        if req.scripts:
            sc_tuple = tuple(s.strip().lower() for s in req.scripts if (s or "").strip())
        else:
            sc_tuple = DEFAULT_SCRIPT_PAIRS.get(req.script_pair, ("hebrew", "arabic"))
        res = transcribe_multilingual_page(p, scripts=sc_tuple, allow_contrast=req.allow_contrast)
        # Format zones into `blocks` so the Studio breakdown card displays bilingual passages cleanly
        res["detected_script"] = "+".join(res.get("scripts_detected") or list(sc_tuple))
        res["highest_stage"] = "phase5_multilingual"
        res["block_count"] = len(res.get("zones") or [])
        res["blocks"] = [
            {
                "block_id": f"zone_{z['zone_idx']}_{z['script']}",
                "kind": f"{z['script']} (lines {z['line_start']}-{z['line_end']})",
                "angle_deg": round(float(res.get("deskew_deg") or 0.0), 1),
                "flipped_180": False,
                "word_count": z["word_count"],
                "confidence": z["mean_confidence"],
                "text": z["text"],
                "translation": "",
            }
            for z in (res.get("zones") or [])
        ]
        return res

    @app.post("/api/studio/hangman-solve")
    def api_hangman_solve(req: StudioHangmanReq) -> dict[str, Any]:
        from rediscover.core.hangman import ScribeHorizontalMetrics, solve_hangman_pattern

        metrics = None
        if req.target_width_px is not None and req.target_width_px > 0:
            cw = float(req.char_width_px) if (req.char_width_px and req.char_width_px > 0) else 18.0
            sw = float(req.space_width_px) if (req.space_width_px and req.space_width_px > 0) else (cw * 0.85)
            metrics = ScribeHorizontalMetrics(
                script=req.script,
                rtl=(req.script in {"hebrew", "arabic", "persian", "ottoman"}),
                char_width_px=cw,
                char_width_std=max(2.0, cw * 0.22),
                space_width_px=sw,
                space_width_std=max(2.0, sw * 0.30),
            )
        return solve_hangman_pattern(
            req.pattern,
            script=req.script,
            metrics=metrics,
            target_width_px=req.target_width_px,
            gap_flex=max(0, min(6, int(req.gap_flex))),
            top_k=max(1, min(20, int(req.top_k))),
            data_root=data_root,
        )

    @app.post("/api/studio/partial-glyph")
    def api_partial_glyph(req: StudioPartialGlyphReq) -> dict[str, Any]:
        from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, default_kraken_preset_for_script
        from rediscover.ocr.escalation import _default_kraken_runner
        from rediscover.ocr.layout import _load_bgr
        from rediscover.ocr.partial_glyph import extract_same_scroll_glyph_bank, identify_partial_glyph

        p = _resolve_scan(req.local_path)
        bgr = _load_bgr(p)
        H, W = bgr.shape[:2]
        if not req.torn_bbox or len(req.torn_bbox) != 4:
            raise HTTPException(status_code=400, detail="torn_bbox must be [x0, y0, x1, y1].")
        x0, y0, x1, y1 = [int(v) for v in req.torn_bbox]
        x0, y0 = max(0, min(W - 2, x0)), max(0, min(H - 2, y0))
        x1, y1 = max(x0 + 2, min(W, x1)), max(y0 + 2, min(H, y1))

        sc = (req.script or "hebrew").strip().lower()
        preset = default_kraken_preset_for_script(sc)
        rtl = bool((KRAKEN_MODELS.get(preset) or {}).get("rtl", sc in {"hebrew", "arabic"}))
        page = _default_kraken_runner(bgr, preset, rtl)
        bank = extract_same_scroll_glyph_bank(bgr, page, rtl=rtl)
        crop = bgr[y0:y1, x0:x1]
        res = identify_partial_glyph(
            crop,
            bank,
            surviving_side=req.surviving_side,
            keep_frac=req.keep_frac,
            top_k=req.top_k,
        )
        res["preset"] = preset
        res["total_glyphs_harvested"] = bank.total_glyphs
        res["glyph_bank_mode"] = bank.extraction_mode
        res["exact_ctc_glyphs"] = bank.exact_ctc_glyphs
        return res

    @app.post("/api/studio/cluster-joins")
    def api_cluster_joins(req: StudioClusterReq) -> dict[str, Any]:
        from rediscover.core.joins import cluster_fragments, extract_fragment_fingerprint_cached

        scan_data = api_scans(pool=req.pool_filter)
        fps = []
        meta_map: dict[str, dict[str, Any]] = {}
        for it in scan_data["items"][:500]:
            p = _resolve_scan(it["local_path"])
            try:
                fp = extract_fragment_fingerprint_cached(p, frag_id=it["local_path"], label=it["folder"])
                fps.append(fp)
                meta_map[it["local_path"]] = it
            except Exception:
                continue
        res = cluster_fragments(fps, similarity_threshold=req.similarity_threshold, top_joins=req.top_joins)
        for cl in res.get("clusters", []):
            for m in cl.get("members", []):
                mm = meta_map.get(m["frag_id"], {})
                m["image_url"] = mm.get("image_url", "")
                m["shelfmark"] = mm.get("shelfmark") or m["frag_id"]
                m["join_group_id"] = mm.get("join_group_id") or ""
        for jc in res.get("join_candidates", []):
            ma = meta_map.get(jc["frag_a"], {})
            mb = meta_map.get(jc["frag_b"], {})
            jc["image_url_a"] = ma.get("image_url", "")
            jc["image_url_b"] = mb.get("image_url", "")
            jc["shelfmark_a"] = ma.get("shelfmark") or jc["frag_a"]
            jc["shelfmark_b"] = mb.get("shelfmark") or jc["frag_b"]
            ga, gb = ma.get("join_group_id") or "", mb.get("join_group_id") or ""
            jc["known_join_verified"] = bool(ga and gb and ga == gb)
        return res

    @app.post("/api/studio/match-base-text")
    def api_match_base_text(req: StudioBaseTextReq) -> dict[str, Any]:
        from rediscover.core.joins import BaseTextMatcher

        dom = req.domain or "arabic_premodern"
        m = base_matchers.get(dom)
        if m is None:
            m = BaseTextMatcher(shingle_k=5)
            m.load_from_rediscover_db(db_path, domain=dom, max_passages=6000)
            base_matchers[dom] = m
        out: dict[str, Any] = {"domain": dom, "indexed_passages": len(m.passages), "matches": [], "fragment_links": []}
        if req.text.strip():
            out["matches"] = m.match_fragment(req.text, top_k=req.top_k)
        if req.fragments:
            out["per_fragment"] = {k: m.match_fragment(v, top_k=3) for k, v in req.fragments.items() if (v or "").strip()}
            out["fragment_links"] = m.find_base_text_joins(req.fragments, max_seq_gap=req.max_seq_gap)
        return out

    @app.post("/api/studio/stylometry/match")
    def api_stylo_match(req: StudioStylometryReq) -> dict[str, Any]:
        from rediscover.core.stylometry import get_stylometry_index

        idx = get_stylometry_index(data_root)
        return idx.find_same_author_candidates(
            doc_id=req.doc_id or None,
            text=req.text,
            date_ce=req.date_ce,
            top_k=req.top_k,
            strict_only=req.strict_only,
        )

    @app.get("/api/studio/stylometry/clusters")
    def api_stylo_clusters(mode: str = Query("both"), max_clusters: int = Query(24)) -> dict[str, Any]:
        from rediscover.core.stylometry import get_stylometry_index

        idx = get_stylometry_index(data_root)
        return idx.cluster_by_events_and_people(mode=mode, max_clusters=max_clusters)

    # --- Curated Tricky Gauntlet Pack Flagging (1-click toggle from Layout Lab, Lightbox & Eval!) ---
    def _gauntlet_manifest_path() -> Path:
        return data_root / "eval" / "packs" / "tricky_gauntlet" / "manifest.json"

    def _canonical_rel_from_image_path(img_path: str) -> str:
        s = str(img_path or "").replace("\\", "/").lstrip("/")
        if s.startswith("data/scans/"):
            return s[len("data/scans/") :]
        if s.startswith("data/eval/packs/"):
            return "eval_packs/" + s[len("data/eval/packs/") :]
        return s

    def _load_gauntlet_manifest() -> dict[str, Any]:
        mp = _gauntlet_manifest_path()
        if mp.exists():
            try:
                return json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "pack_id": "tricky_gauntlet",
            "created_at": "",
            "description": "Curated tricky manuscript stress-test pack.",
            "item_count": 0,
            "items": [],
        }

    @app.get("/api/studio/gauntlet/list")
    def api_gauntlet_list() -> dict[str, Any]:
        m = _load_gauntlet_manifest()
        items = m.get("items") or []
        rels = sorted({_canonical_rel_from_image_path(it.get("image_path") or "") for it in items if it.get("image_path")})
        return {
            "pack_id": "tricky_gauntlet",
            "item_count": len(items),
            "flagged_rel_paths": rels,
            "items": items,
        }

    @app.post("/api/studio/gauntlet/toggle")
    def api_gauntlet_toggle(req: GauntletToggleReq) -> dict[str, Any]:
        from datetime import datetime, timezone
        from rediscover.ocr.layout import (
            _load_bgr,
            detect_and_level_tilted_scrap,
            erase_non_parchment_mat,
            isolate_parchment_clean,
            measure_writing_chaos,
        )

        p = _resolve_scan(req.local_path)
        rel = _canonical_rel_from_image_path(req.local_path)
        try:
            canon_img = str(p.relative_to(data_root.parent)).replace("\\", "/")
        except ValueError:
            canon_img = (
                f"data/eval/packs/{rel[len('eval_packs/'):]}"
                if rel.startswith("eval_packs/")
                else f"data/scans/{rel}"
            )

        m = _load_gauntlet_manifest()
        items: list[dict[str, Any]] = list(m.get("items") or [])
        existing_idx = next(
            (i for i, it in enumerate(items) if _canonical_rel_from_image_path(it.get("image_path") or "") == rel),
            None,
        )
        if existing_idx is not None:
            items.pop(existing_idx)
            flagged = False
        else:
            meta = _load_meta(p.parent)
            default_id = p.stem if p.parent.name.lower() in {"imgs", "images", "scans"} else p.parent.name
            shelf = (req.shelfmark or meta.get("shelfmark") or default_id).strip()
            iid = (req.item_id or default_id.replace("dent_med_", "").replace("med_", "")).strip()
            chaos_info: dict[str, Any] = {}
            try:
                bgr = _load_bgr(p)
                p0, m0, _ = isolate_parchment_clean(bgr)
                p1 = erase_non_parchment_mat(p0, m0)
                p2, m2, _ = detect_and_level_tilted_scrap(p1, m0)
                chaos_info = measure_writing_chaos(p2, m2)
            except Exception:
                pass
            items.append(
                {
                    "item_id": iid,
                    "pgpid": iid.replace("pgp_", "") if iid.startswith("pgp_") else "",
                    "shelfmark": shelf,
                    "image_path": canon_img,
                    "gt_text": "",
                    "language": meta.get("languages") or "Judaeo-Arabic / Mixed",
                    "script": (req.script or "hebrew").strip().lower(),
                    "region": "Cairo Genizah",
                    "century": "Medieval",
                    "genre": req.category or "user_flagged_tricky",
                    "condition": req.category or "user_flagged_tricky",
                    "notes": req.notes or "Flagged via OCR Studio UI as possibly tricky.",
                    "chaos_score": chaos_info.get("chaos_score"),
                    "chaos_tier": chaos_info.get("chaos_tier"),
                    "est_word_blobs": chaos_info.get("est_word_blobs"),
                    "flagged_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            flagged = True

        m["items"] = items
        m["item_count"] = len(items)
        mp = _gauntlet_manifest_path()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        rels = sorted({_canonical_rel_from_image_path(it.get("image_path") or "") for it in items if it.get("image_path")})
        return {
            "flagged": flagged,
            "local_path": rel,
            "item_count": len(items),
            "flagged_rel_paths": rels,
        }

    # --- Stratified OCR Eval Matrix & Low-Certainty Triage Dashboard ---
    @app.get("/api/studio/eval/runs")
    def api_eval_runs() -> dict[str, Any]:
        mdir = data_root / "eval" / "matrix"
        pdir = data_root / "eval" / "packs"
        runs: list[dict[str, Any]] = []
        if mdir.exists():
            for fp in sorted(mdir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:25]:
                try:
                    d = json.loads(fp.read_text(encoding="utf-8"))
                    runs.append(
                        {
                            "run_id": d.get("run_id") or fp.stem,
                            "pack_id": d.get("pack_id") or "",
                            "created_at": d.get("created_at") or "",
                            "item_count": d.get("item_count") or 0,
                            "engines": d.get("engines") or [],
                            "engine_summary": d.get("engine_summary") or {},
                            "low_certainty_count": len(d.get("low_certainty") or []),
                        }
                    )
                except Exception:
                    continue
        packs: list[dict[str, Any]] = []
        if pdir.exists():
            for mp in sorted(pdir.glob("*/manifest.json")):
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    packs.append({"pack_id": m.get("pack_id") or mp.parent.name, "item_count": m.get("item_count") or 0})
                except Exception:
                    continue
        # Also read live Stage 4 investigation queue if present
        inv_items: list[dict[str, Any]] = []
        inv_fp = data_root / "eval" / "ocr_needs_investigation.jsonl"
        if inv_fp.exists():
            for ln in inv_fp.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]:
                try:
                    inv_items.append(json.loads(ln))
                except Exception:
                    continue
        return {"runs": runs, "packs": packs, "stage4_queue": list(reversed(inv_items))}

    @app.get("/api/studio/eval/run/{run_id}")
    def api_eval_run_detail(run_id: str) -> dict[str, Any]:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "", run_id)
        fp = data_root / "eval" / "matrix" / f"{safe}.json"
        if not fp.exists():
            raise HTTPException(status_code=404, detail=f"Eval run not found: {safe}")
        data = json.loads(fp.read_text(encoding="utf-8"))

        # Enrich every record with Ground Truth (for transcribed Gold Packs) & full OCR text (for untranscribed campaigns)
        pack_id = str(data.get("pack_id") or "")
        gt_by_id: dict[str, str] = {}
        mp = data_root / "eval" / "packs" / pack_id / "manifest.json"
        if pack_id and mp.exists():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                for it in m.get("items") or []:
                    gt_by_id[str(it.get("item_id") or "")] = str(it.get("gt_text") or "")
            except Exception:
                pass

        full_text_by_id: dict[str, str] = {}
        camp_fp = data_root / "eval" / "campaigns" / f"{safe}.json"
        if camp_fp.exists():
            try:
                camp = json.loads(camp_fp.read_text(encoding="utf-8"))
                data["campaign_summary"] = {
                    "tier_counts": camp.get("tier_counts") or {},
                    "stage_counts": camp.get("stage_counts") or {},
                    "fragments_with_clinical_terms": camp.get("fragments_with_clinical_terms") or 0,
                    "top_clinical_terms": (camp.get("top_clinical_terms") or [])[:15],
                    "visual_join_candidates": (camp.get("visual_join_candidates") or [])[:10],
                }
                for cr in camp.get("results") or []:
                    full_text_by_id[str(cr.get("item_id") or "")] = str(cr.get("text") or "")
            except Exception:
                pass

        for rec in data.get("records") or []:
            iid = str(rec.get("item_id") or "")
            if iid in gt_by_id:
                rec["gt_text"] = gt_by_id[iid]
            if iid in full_text_by_id:
                rec["full_text"] = full_text_by_id[iid]
        return data

    @app.post("/api/studio/eval/translate-clinical")
    def api_eval_translate_clinical(req: ClinicalTranslateReq) -> dict[str, Any]:
        txt = (req.text or "").strip()
        if len(txt) < 10:
            raise HTTPException(status_code=400, detail="OCR text is too short to translate.")
        # Deterministic Judaeo-Arabic (Hebrew-script) -> Arabic-script phonetic bridge so local LLMs
        # can read medieval Judaeo-Arabic medical/alchemical recipes fluently without losing Hebrew passages.
        _JA_TO_AR = str.maketrans(
            "אבגדהוזחטיכךלמםנןסעפףצץקרשת",
            "ابجدهوزحطيككلممننسعففصصقرشت",
        )
        has_hebrew = bool(re.search(r"[\u05d0-\u05ea]", txt))
        ar_bridge = txt[:2800].translate(_JA_TO_AR) if has_hebrew else ""

        sys_p = (
            "You are a specialist historian of medieval medicine, alchemy, and Cairo Genizah paleography "
            "(Judaeo-Arabic, Hebrew, Aramaic, Classical Arabic, Greek, Latin, Early Modern European). "
            "You receive noisy diplomatic OCR output from a historical manuscript.\n"
            "Note: Medieval Cairo Genizah medical/alchemical texts are usually Judaeo-Arabic (Arabic written "
            "in Hebrew letters; minor OCR confusions like ד/ר, ב/כ, ו/י, ה/ח are common).\n"
            "RULES:\n"
            "1. Translate ONLY legible clauses into clear, concise English prose (4-10 sentences max). "
            "Skip unreadable OCR noise cleanly; NEVER repeat '[?]' or '...' loops.\n"
            "2. NEVER invent remedies or ingredients that are not attested in the OCR text.\n"
            "3. Extract all legible materia medica / alchemical ingredients (with dosages/weights if visible) "
            "and ailments/conditions or technical goals.\n"
            "4. Return ONLY a valid JSON object:\n"
            '{"legibility_verdict": "HIGH|MEDIUM|LOW", "document_type": "...", "english_translation": "...", '
            '"ailments": ["..."], "ingredients": ["..."], "rare_or_notable": "..."}'
        )
        usr_p = (
            f"Shelfmark: {req.shelfmark or 'Unknown'}\n"
            f"Script/Language: {req.language} ({req.script})\n\n"
            f"DIPLOMATIC OCR TEXT:\n{txt[:2800]}"
        )
        if ar_bridge:
            usr_p += (
                "\n\nAUTOMATIC JUDAEO-ARABIC -> ARABIC-SCRIPT PHONETIC HINT "
                "(ignore if text is Hebrew/Aramaic):\n"
                f"{ar_bridge}"
            )
        raw, model_used = router.chat_text(
            system_prompt=sys_p,
            user_prompt=usr_p,
            model=req.model,
            role="dossier",
            temperature=0.25,
            max_tokens=1000,
            json_mode=True,
            disable_thinking=True,
            stream=True,
        )
        try:
            parsed = extract_json_object(raw)
        except Exception:
            parsed = {
                "legibility_verdict": "MEDIUM",
                "document_type": "Historical Fragment",
                "english_translation": raw.strip(),
                "ailments": [],
                "ingredients": [],
                "rare_or_notable": "",
            }
        if isinstance(parsed.get("english_translation"), str):
            parsed["english_translation"] = re.sub(
                r"(?:\s*(?:and\s+)?\[\?\]\s*(?:\.\.\.\s*)?){3,}",
                " [...] ",
                parsed["english_translation"],
            ).strip()
        return {"ok": True, "model_used": model_used, **parsed}

    @app.post("/api/studio/eval/bulk-import-explorer")
    def api_eval_bulk_import_explorer(req: BulkImportCampaignReq) -> dict[str, Any]:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "", req.run_id)
        camp_fp = data_root / "eval" / "campaigns" / f"{safe}.json"
        if not camp_fp.exists():
            raise HTTPException(status_code=404, detail=f"Campaign file not found: {camp_fp.name}")
        if not db_path.exists():
            raise HTTPException(status_code=404, detail=f"Explorer DB not found: {db_path}")

        camp = json.loads(camp_fp.read_text(encoding="utf-8"))
        allowed = {"GOLD_HIGH"} if req.min_tier.upper() == "GOLD_HIGH" else {"GOLD_HIGH", "USABLE_MED"}
        imported = 0
        skipped = 0
        conn = sqlite3.connect(str(db_path))
        try:
            for r in camp.get("results") or []:
                txt = str(r.get("text") or "").strip()
                if r.get("quality_tier") not in allowed or len(txt) < 25:
                    skipped += 1
                    continue
                doc_id = f"camp_{safe}_{r['item_id']}"
                title = f"{r.get('shelfmark', r['item_id'])} (Untranscribed Medical OCR)"
                meta_json = json.dumps(
                    {
                        "imported_from": "ocr_studio_campaign",
                        "campaign_run_id": safe,
                        "pgpid": r.get("pgpid", ""),
                        "quality_tier": r.get("quality_tier", ""),
                        "highest_stage": r.get("highest_stage", ""),
                        "lex3": r.get("lex3", 0),
                        "clinical_hits": r.get("clinical_hits") or [],
                        "image_path": r.get("image_path", ""),
                    },
                    ensure_ascii=False,
                )
                tok_count = len(txt.split())
                conn.execute(
                    """
                    INSERT INTO documents (doc_id, uri, title, author, date_ah, region, genre, domain, source_type, token_count, metadata_json, date_ce)
                    VALUES (?, ?, ?, 'OCR Studio Campaign', NULL, 'Cairo Genizah', 'Medical / Recipe (Untranscribed)', ?, 'ocr_studio_campaign', ?, ?, NULL)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        title=excluded.title,
                        token_count=excluded.token_count,
                        metadata_json=excluded.metadata_json
                    """,
                    (doc_id, f"ocr-campaign://{safe}/{r['item_id']}", title, req.domain, tok_count, meta_json),
                )
                conn.execute("DELETE FROM passages WHERE doc_id = ?", (doc_id,))
                conn.execute(
                    "INSERT INTO passages (doc_id, seq_idx, heading, page_ref, raw_text) VALUES (?, 0, ?, ?, ?)",
                    (doc_id, r.get("shelfmark", r["item_id"]), r.get("image_path", ""), txt),
                )
                imported += 1
            conn.commit()
        finally:
            conn.close()
        return {"ok": True, "run_id": safe, "imported_docs": imported, "skipped_docs": skipped, "min_tier": req.min_tier}

    @app.post("/api/studio/eval/run-pack")
    def api_eval_run_pack(pack_id: str = Query("genizah_heldout"), engines: str = Query("raw_kraken,escalation_kraken"), max_items: int = Query(10)) -> dict[str, Any]:
        from rediscover.ocr.eval_matrix import evaluate_pack

        engs = [e.strip() for e in engines.split(",") if e.strip()]
        return evaluate_pack(pack_id, engines=engs, max_items=max_items, data_root=data_root)

    # --- 1-Click Cross-Import to Rediscover Explorer (data/rediscover.db) ---
    @app.post("/api/studio/cross-import/explorer")
    def api_cross_import_explorer(req: CrossImportExplorerReq) -> dict[str, Any]:
        if not req.text.strip():
            raise HTTPException(status_code=400, detail="Transcription text is empty.")
        if not db_path.exists():
            raise HTTPException(status_code=404, detail=f"Explorer DB not found: {db_path}")

        safe_id = (req.doc_id or "").strip() or f"ocr_studio_{int(time.time())}"
        chunks = [c.strip() for c in req.text.split("\n\n") if c.strip()] or [req.text.strip()]
        tok_count = len(req.text.split())
        meta_json = json.dumps({"imported_from": "ocr_studio", "local_path": req.local_path}, ensure_ascii=False)

        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute(
                """
                INSERT INTO documents (doc_id, uri, title, author, date_ah, region, genre, domain, source_type, token_count, metadata_json, date_ce)
                VALUES (?, ?, ?, ?, NULL, ?, ?, ?, 'ocr_studio', ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title=excluded.title,
                    region=excluded.region,
                    genre=excluded.genre,
                    token_count=excluded.token_count,
                    metadata_json=excluded.metadata_json,
                    date_ce=excluded.date_ce
                """,
                (safe_id, f"ocr-studio://{safe_id}", req.title, "OCR Studio", req.region, req.genre, req.domain, tok_count, meta_json, req.date_ce),
            )
            conn.execute("DELETE FROM passages WHERE doc_id = ?", (safe_id,))
            for seq_i, chunk in enumerate(chunks):
                conn.execute(
                    "INSERT INTO passages (doc_id, seq_idx, heading, page_ref, raw_text) VALUES (?, ?, ?, ?, ?)",
                    (safe_id, seq_i, f"Block {seq_i + 1}", req.local_path or "folio_0001", chunk),
                )
            conn.commit()
        finally:
            conn.close()
        return {"ok": True, "target": "rediscover_explorer", "doc_id": safe_id, "passages_imported": len(chunks), "tokens": tok_count}

    # --- 1-Click Cross-Import to Rediscover Social (data/social.db) ---
    @app.post("/api/studio/cross-import/social")
    def api_cross_import_social(req: CrossImportSocialReq) -> dict[str, Any]:
        if not req.text.strip():
            raise HTTPException(status_code=400, detail="Transcription text is empty.")
        from rediscover.social.store import SocialStore

        st = SocialStore(social_db_path)
        try:
            lid = (req.letter_id or "").strip() or f"ocr_studio:{int(time.time())}"
            body_en = req.translation.strip() or req.text.strip()
            st.upsert_letter(
                {
                    "letter_id": lid,
                    "archive": "ocr_studio",
                    "language": req.languages or "judaeo_arabic",
                    "title": req.title,
                    "origin_place": req.place,
                    "date_display": req.date_text,
                    "raw_text": req.text.strip(),
                    "english_text": body_en,
                    "source_url": f"ocr-studio://{req.local_path}" if req.local_path else "",
                    "metadata": {"imported_from": "ocr_studio", "local_path": req.local_path},
                }
            )
        finally:
            st.close()
        return {"ok": True, "target": "rediscover_social", "letter_id": lid, "title": req.title}

    # --- Non-Destructive Character-Preserving Word-Boundary Repair ---
    @app.post("/api/studio/word-boundary-repair")
    def api_word_boundary_repair(req: StudioWordBoundaryReq) -> dict[str, Any]:
        from rediscover.ocr.word_boundary import repair_word_boundaries

        sc = (req.script or "auto").strip().lower()
        if sc == "auto":
            t = req.text or ""
            counts = {
                "hebrew": len(re.findall(r"[\u05D0-\u05EA]", t)),
                "arabic": len(re.findall(r"[\u0621-\u064A]", t)),
                "greek": len(re.findall(r"[\u0370-\u03FF\u1F00-\u1FFF]", t)),
                "latin": len(re.findall(r"[A-Za-z]", t)),
            }
            sc = max(counts, key=lambda k: counts[k]) if any(counts.values()) else "arabic"
        res = repair_word_boundaries(
            req.text,
            script=sc,
            data_root=data_root,
            enable_joins=req.enable_joins,
            enable_splits=req.enable_splits,
        )
        res["script"] = sc
        return res

    # --- Kraken CTC Prefix Beam Search + Historical LM + Per-Character Uncertainty Clouds ---
    @app.post("/api/studio/beam-ocr")
    def api_beam_ocr(req: StudioBeamOcrReq) -> dict[str, Any]:
        import subprocess
        from rediscover.ocr.adapters.kraken_wsl import (
            KRAKEN_MODELS,
            default_hebrew_kraken_preset,
            is_wsl_kraken_model_installed,
            resolve_kraken_seg_model,
            resolve_preset_for_variant,
            windows_to_wsl_path,
        )
        from rediscover.ocr.escalation import probe_stage0_damage_for_image
        from rediscover.ocr.layout import (
            _load_bgr,
            detect_and_level_tilted_scrap,
            erase_non_parchment_mat,
            isolate_parchment_clean,
        )
        from rediscover.ocr.lexicon import load_script_bigrams, load_script_lexicon

        p = _resolve_scan(req.local_path)
        meta = _load_meta(p.parent)
        base_preset, use_krk = _infer_kraken_preset_from_meta(req.engine, meta, req.language_hint, req.local_path)
        if not use_krk:
            base_preset = default_hebrew_kraken_preset()

        stage0_rec: dict[str, Any] | None = None
        eff_variant = (req.model_variant or "clean").strip().lower()
        eff_seg_id = (req.seg_model or "stock_blla").strip().lower()
        if eff_variant == "auto_stage0" or eff_seg_id == "auto_stage0":
            stage0_rec = probe_stage0_damage_for_image(p)
            if eff_variant == "auto_stage0":
                eff_variant = stage0_rec.get("recommended_variant", "clean")
            if eff_seg_id == "auto_stage0":
                eff_seg_id = stage0_rec.get("recommended_seg_model", "stock_blla")

        if bool((KRAKEN_MODELS.get(base_preset) or {}).get("synthetic_augmented")) and (req.model_variant or "clean").strip().lower() == "clean":
            var_info = resolve_preset_for_variant(base_preset, variant="synth")
        else:
            var_info = resolve_preset_for_variant(base_preset, variant=eff_variant)
        preset = var_info["preset"]
        seg_info = resolve_kraken_seg_model(eff_seg_id)
        seg_path = seg_info["path"] or None

        m_info = KRAKEN_MODELS[preset]
        script = str(m_info.get("script") or "hebrew")
        rtl = bool(m_info.get("rtl", script in {"hebrew", "arabic", "persian", "ottoman"}))

        # Ensure non-OCR historical lexicon & word-bigram JSONs exist on disk for WSL2 worker
        lex_fp = data_root / "corpora" / "pgp" / f"_ocr_lexicon_{script}.json"
        if not lex_fp.exists():
            load_script_lexicon(script, data_root=data_root)
        bg_fp = data_root / "corpora" / "pgp" / f"_ocr_bigrams_{script}.json"
        if not bg_fp.exists():
            load_script_bigrams(script, data_root=data_root)

        # Stage 0 mat cleanup & leveling before segmentation
        tmp_img: Path | None = None
        tmp_out: Path | None = None
        try:
            run_img = p
            if req.clean_mat:
                bgr = _load_bgr(p)
                p0, m0, _ = isolate_parchment_clean(bgr)
                p1 = erase_non_parchment_mat(p0, m0)
                p2, _, _ = detect_and_level_tilted_scrap(p1, m0)
                fd_i, iname = tempfile.mkstemp(suffix=".jpg", prefix="studio_beam_in_")
                os.close(fd_i)
                tmp_img = Path(iname)
                cv2.imwrite(str(tmp_img), p2, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
                run_img = tmp_img

            from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm

            pg = transcribe_page_kraken_warm(
                run_img,
                page_num=1,
                model_path=m_info["path"],
                seg_model_path=seg_path,
                script=script,
                rtl=rtl,
                decode_mode="beam",
                lexicon_json=lex_fp if lex_fp.exists() else None,
                bigrams_json=bg_fp if bg_fp.exists() else None,
                beam_width=max(2, min(24, int(req.beam_width))),
                alpha_word=float(req.alpha_word),
                gamma_char=float(req.gamma_char),
                beta_space=float(req.beta_space),
                alpha_bigram=float(req.alpha_bigram),
                data_root=data_root,
            )
            lines_det = pg.metadata.get("lines_detail") or []
            return {
                "mode": "ctc_beam",
                "engine": f"kraken_{preset}",
                "model_used": f"Kraken CTC Beam ({preset})",
                "kraken_preset": preset,
                "synthetic_augmented": bool(var_info.get("synthetic_augmented", False)),
                "base_clean_model": str(var_info.get("base_clean_model") or preset),
                "seg_model_id": seg_info["id"],
                "seg_synthetic_augmented": bool(seg_info["synthetic_augmented"]),
                "stage0_damage_recommendation": stage0_rec,
                "detected_script": script,
                "highest_stage": f"CTC Beam + Bigrams (K={req.beam_width})",
                "combined_text": pg.text or "",
                "greedy_text": pg.metadata.get("greedy_text") or "",
                "line_count": len(lines_det),
                "changed_lines": int(pg.metadata.get("changed_lines", 0)),
                "total_uncertain_chars": int(pg.metadata.get("total_uncertain_chars", 0)),
                "mean_conf": pg.confidence,
                "sec": float(pg.metadata.get("sec", 0.0)),
                "lines": lines_det,
                "blocks": [
                    {
                        "block_id": "ctc_beam_full",
                        "kind": "ctc_beam_search",
                        "angle_deg": 0,
                        "flipped_180": False,
                        "word_count": len((pg.text or "").split()),
                        "confidence": pg.confidence,
                        "text": pg.text or "",
                    }
                ],
            }
        finally:
            if tmp_img is not None:
                tmp_img.unlink(missing_ok=True)
            if tmp_out is not None:
                tmp_out.unlink(missing_ok=True)

    # --- Low-Confidence Line-Crop Queue & Sequential Multi-Model Arena ---
    import threading

    arena_job_state: dict[str, Any] = {
        "running": False,
        "kind": "",
        "phase": "idle",
        "model": "",
        "slot": "",
        "line_index": 0,
        "line_total": 0,
        "group_index": 0,
        "group_total": 0,
        "started_at": 0.0,
        "error": "",
        "last_result": None,
    }
    arena_lock = threading.Lock()

    @app.get("/api/studio/arena/models")
    def api_arena_models() -> dict[str, Any]:
        from rediscover.ocr.line_arena import list_arena_models

        info = list_arena_models()
        packs_dir = data_root / "eval" / "packs"
        packs = []
        if packs_dir.exists():
            for d in sorted(packs_dir.iterdir()):
                mf = d / "manifest.json"
                if mf.exists():
                    try:
                        m = json.loads(mf.read_text(encoding="utf-8"))
                        packs.append(
                            {
                                "pack_id": d.name,
                                "script": m.get("script", ""),
                                "count": len(m.get("items") or []),
                                "description": m.get("description", ""),
                            }
                        )
                    except Exception:
                        pass
        info["eval_packs"] = packs
        return info

    @app.get("/api/studio/arena/queue")
    def api_arena_queue(script: str = Query("all")) -> dict[str, Any]:
        from rediscover.ocr.line_arena import compute_line_consensus, load_arena_queue, summarize_arena_queue

        q = load_arena_queue(data_root)
        sf = (script or "all").strip().lower()
        lines_out = []
        for ln in q.get("lines") or []:
            if sf and sf != "all" and str(ln.get("script") or "").lower() != sf:
                continue
            item = dict(ln)
            item["crop_url"] = f"/api/studio/arena/crop/{Path(ln['crop_rel']).name}"
            item["consensus"] = compute_line_consensus(ln)
            lines_out.append(item)
        return {
            "lines": lines_out,
            "summary": summarize_arena_queue(q, script_filter=sf),
            "job": dict(arena_job_state),
        }

    @app.get("/api/studio/arena/crop/{filename}")
    def api_arena_crop(filename: str) -> FileResponse:
        from rediscover.ocr.line_arena import arena_dir

        safe_name = Path(filename).name
        fp = arena_dir(data_root) / "crops" / safe_name
        if not fp.exists():
            raise HTTPException(status_code=404, detail="Line crop not found")
        return FileResponse(fp, media_type="image/png")

    @app.post("/api/studio/arena/harvest/folio")
    def api_arena_harvest_folio(req: ArenaHarvestFolioReq) -> dict[str, Any]:
        from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, default_hebrew_kraken_preset, is_wsl_kraken_model_installed
        from rediscover.ocr.line_arena import harvest_folio_low_conf_lines

        p = _resolve_scan(req.local_path)
        meta = _load_meta(p.parent)
        eng = (req.engine or "auto").strip().lower()
        preset = ""
        script = (req.script or "").strip().lower()
        if eng.startswith("kraken_") and eng.replace("kraken_", "") in KRAKEN_MODELS:
            preset = eng.replace("kraken_", "")
            script = script or str(KRAKEN_MODELS[preset].get("script") or "hebrew")
        else:
            lang_blob = f"{meta.get('languages', '')} {meta.get('shelfmark', '')} {req.local_path}".lower()
            if not script:
                if any(k in lang_blob for k in ("latin", "cremma-medieval-lat", "medieval_latin", "dent_lat_")):
                    script = "latin"
                elif any(k in lang_blob for k in ("early modern", "early_modern", "european", "french", "cremma-mss-17", "prize")):
                    script = "european"
                elif any(k in lang_blob for k in ("greek", "zenon", "byz", "dent_grk_")):
                    script = "greek"
                elif any(k in lang_blob for k in ("arabic", "rasam", "bulac", "ms_ara", "maghreb", "dent_ar_")) and "hebrew" not in lang_blob and "judaeo" not in lang_blob:
                    script = "arabic"
                else:
                    script = "hebrew"
            if script == "hebrew":
                preset = default_hebrew_kraken_preset()
            elif script == "arabic":
                preset = "arabic_documentary_ft" if is_wsl_kraken_model_installed("arabic_documentary_ft") else "arabic_muharaf"
            elif script == "latin":
                preset = "latin_catmus"
            elif script == "european":
                preset = "european_mccatmus"
            elif script == "greek":
                preset = "greek_papyrus_ft" if is_wsl_kraken_model_installed("greek_papyrus_ft") else "greek_minuscule"

        return harvest_folio_low_conf_lines(
            p,
            source_id=str(meta.get("pgpid") or p.stem),
            shelfmark=str(meta.get("shelfmark") or p.parent.name),
            script=script,
            kraken_preset=preset,
            max_conf=float(req.max_conf),
            min_uncertain=int(req.min_uncertain),
            max_lines_per_folio=max(1, min(20, int(req.max_lines_per_folio))),
            data_root=data_root,
        )

    @app.post("/api/studio/arena/harvest/pack")
    def api_arena_harvest_pack(req: ArenaHarvestPackReq) -> dict[str, Any]:
        from rediscover.ocr.line_arena import harvest_pack_low_conf_lines

        return harvest_pack_low_conf_lines(
            req.pack_id,
            max_folios=max(1, min(20, int(req.max_folios))),
            max_lines_per_folio=max(1, min(10, int(req.max_lines_per_folio))),
            max_conf=float(req.max_conf),
            min_uncertain=int(req.min_uncertain),
            data_root=data_root,
        )

    @app.get("/api/studio/arena/status")
    def api_arena_status() -> dict[str, Any]:
        with arena_lock:
            return dict(arena_job_state)

    @app.post("/api/studio/arena/run")
    def api_arena_run(req: ArenaRunBatchReq) -> dict[str, Any]:
        from rediscover.ocr.line_arena import run_arena_sequential_batch

        if not req.model_specs:
            raise HTTPException(status_code=400, detail="Select at least one model to run.")

        if not req.async_mode:
            return run_arena_sequential_batch(
                req.model_specs,
                line_ids=req.line_ids,
                script_filter=req.script_filter,
                force=req.force,
                unload_between_models=req.unload_between_models,
                keep_last_loaded=req.keep_last_loaded,
                data_root=data_root,
            )

        with arena_lock:
            if arena_job_state["running"]:
                raise HTTPException(status_code=409, detail="An Arena batch or model pull is already running.")
            arena_job_state.update(
                {
                    "running": True,
                    "kind": "batch",
                    "phase": "starting",
                    "model": "",
                    "slot": "",
                    "line_index": 0,
                    "line_total": 0,
                    "group_index": 0,
                    "group_total": len(req.model_specs),
                    "started_at": time.time(),
                    "error": "",
                    "last_result": None,
                }
            )

        def _cb(ev: dict[str, Any]) -> None:
            with arena_lock:
                arena_job_state.update(ev)

        def _worker() -> None:
            try:
                res = run_arena_sequential_batch(
                    req.model_specs,
                    line_ids=req.line_ids,
                    script_filter=req.script_filter,
                    force=req.force,
                    unload_between_models=req.unload_between_models,
                    keep_last_loaded=req.keep_last_loaded,
                    data_root=data_root,
                    progress_cb=_cb,
                )
                with arena_lock:
                    arena_job_state["last_result"] = res
                    arena_job_state["phase"] = "done"
            except Exception as exc:
                with arena_lock:
                    arena_job_state["error"] = f"{type(exc).__name__}: {exc}"
                    arena_job_state["phase"] = "error"
            finally:
                with arena_lock:
                    arena_job_state["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True, "status": dict(arena_job_state)}

    @app.post("/api/studio/arena/pull-hf")
    def api_arena_pull_hf(req: ArenaPullHfReq) -> dict[str, Any]:
        from rediscover.ocr.line_arena import HF_HTR_CATALOG, lemonade_pull_hf_model

        if req.catalog_id not in HF_HTR_CATALOG:
            raise HTTPException(status_code=404, detail=f"Unknown HF HTR catalog model: {req.catalog_id}")
        with arena_lock:
            if arena_job_state["running"]:
                raise HTTPException(status_code=409, detail="An Arena job is already running.")
            arena_job_state.update(
                {
                    "running": True,
                    "kind": "pull_hf",
                    "phase": "pulling_hf",
                    "model": req.catalog_id,
                    "slot": "",
                    "line_index": 0,
                    "line_total": 0,
                    "started_at": time.time(),
                    "error": "",
                    "last_result": None,
                }
            )

        def _pull_worker() -> None:
            try:
                res = lemonade_pull_hf_model(req.catalog_id)
                with arena_lock:
                    arena_job_state["last_result"] = res
                    arena_job_state["phase"] = "done"
            except Exception as exc:
                with arena_lock:
                    arena_job_state["error"] = f"{type(exc).__name__}: {exc}"
                    arena_job_state["phase"] = "error"
            finally:
                with arena_lock:
                    arena_job_state["running"] = False

        threading.Thread(target=_pull_worker, daemon=True).start()
        return {"ok": True, "started": True, "catalog_id": req.catalog_id}

    @app.post("/api/studio/arena/clear")
    def api_arena_clear(req: ArenaClearReq) -> dict[str, Any]:
        from rediscover.ocr.line_arena import clear_arena_queue

        return clear_arena_queue(line_ids=req.line_ids, data_root=data_root)

    # --- Medieval & Early Modern European Script Taxonomy & Clustering Explorer ---
    @app.get("/api/studio/script-atlas")
    def api_script_atlas() -> dict[str, Any]:
        from rediscover.ocr.script_atlas import load_script_atlas

        atlas = load_script_atlas(data_root)
        # Enrich sample image URLs for Studio browser rendering
        for m in atlas.get("manuscripts") or []:
            m["sample_urls"] = [f"/api/studio/script-atlas/img/{rel.replace('samples/', '', 1)}" for rel in (m.get("sample_images") or [])]
        return atlas

    @app.get("/api/studio/script-atlas/img/{ms_id}/{filename}")
    def api_script_atlas_img(ms_id: str, filename: str) -> FileResponse:
        from rediscover.ocr.script_atlas import atlas_dir

        fp = atlas_dir(data_root) / "samples" / Path(ms_id).name / Path(filename).name
        if not fp.exists():
            raise HTTPException(status_code=404, detail="Atlas sample image not found")
        return FileResponse(fp, media_type="image/png")

    @app.post("/api/studio/script-atlas/recluster")
    def api_script_atlas_recluster(req: ScriptAtlasReclusterReq) -> dict[str, Any]:
        from rediscover.ocr.script_atlas import cluster_and_analyze_atlas, load_script_atlas, save_script_atlas

        atlas = load_script_atlas(data_root)
        mss = atlas.get("manuscripts") or []
        if not mss:
            raise HTTPException(status_code=400, detail="Script atlas has not been built yet.")
        k = max(2, min(10, int(req.n_clusters)))
        analyzed = cluster_and_analyze_atlas(mss, n_clusters=k)
        atlas.update(analyzed)
        save_script_atlas(atlas, data_root)
        for m in atlas.get("manuscripts") or []:
            m["sample_urls"] = [f"/api/studio/script-atlas/img/{rel.replace('samples/', '', 1)}" for rel in (m.get("sample_images") or [])]
        return atlas

    @app.post("/api/studio/script-atlas/route")
    @app.post("/api/studio/auto-route")
    def api_script_atlas_route(req: ScriptAtlasRouteReq) -> dict[str, Any]:
        from rediscover.ocr.escalation import auto_route_manuscript_image

        p = _resolve_scan(req.local_path)
        return auto_route_manuscript_image(p, data_root=data_root)

    # --- Experimental Layer 2 Post-OCR Review, Failure Radar & Human Feedback Vault ---
    @app.get("/api/studio/postcorr/pilots")
    def api_postcorr_pilots() -> dict[str, Any]:
        from rediscover.ocr.postcorr_bridge import load_human_reviews

        pilots_dir = data_root / "eval" / "postcorr_pilots"
        pilots: list[dict[str, Any]] = []
        if pilots_dir.exists():
            for d in sorted(pilots_dir.iterdir()):
                if not d.is_dir():
                    continue
                rad_fp = d / "confusion_radar.json"
                if rad_fp.exists():
                    try:
                        meta = json.loads(rad_fp.read_text(encoding="utf-8"))
                        pilots.append(
                            {
                                "pilot_id": d.name,
                                "input": meta.get("input", ""),
                                "profile": meta.get("profile", ""),
                                "language": meta.get("language", ""),
                                "stats": meta.get("stats", {}),
                                "human_verified": False,
                            }
                        )
                    except Exception:
                        pass

        ocr_dir = data_root / "ocr"
        ocr_files = (
            [str(p.relative_to(data_root.parent)).replace("\\", "/") for p in sorted(ocr_dir.glob("*.ocr.json"))]
            if ocr_dir.exists()
            else []
        )
        reviews = load_human_reviews(data_root=data_root)
        return {
            "pilots": pilots,
            "available_ocr_files": ocr_files,
            "human_review_count": len(reviews),
        }

    @app.get("/api/studio/postcorr/pilot/{pilot_id}")
    def api_postcorr_pilot_detail(pilot_id: str) -> dict[str, Any]:
        from rediscover.ocr.postcorr_bridge import group_recurring_spans, load_human_reviews

        safe_id = Path(pilot_id).name
        pdir = data_root / "eval" / "postcorr_pilots" / safe_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"Pilot not found: {safe_id}")
        meta = json.loads((pdir / "confusion_radar.json").read_text(encoding="utf-8"))
        spans_fp = pdir / "postcorr_spans.jsonl"
        raw_spans: list[dict[str, Any]] = []
        if spans_fp.exists():
            for ln in spans_fp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        raw_spans.append(json.loads(ln))
                    except Exception:
                        pass
        groups = group_recurring_spans(raw_spans, limit=120)
        reviews = load_human_reviews(data_root=data_root, pilot_id=safe_id)
        reviewed_map = {
            f"{r.get('action', 'sub')}|{r.get('original', '')}|{r.get('proposed', '')}": r for r in reviews
        }
        for g in groups:
            rev = reviewed_map.get(g["group_id"])
            g["human_review"] = rev
        hints_fp = pdir / "translator_hints.txt"
        hints_txt = hints_fp.read_text(encoding="utf-8") if hints_fp.exists() else ""
        return {
            "pilot_id": safe_id,
            "meta": meta,
            "groups": groups,
            "reviews": reviews,
            "translator_hints": hints_txt,
        }

    @app.post("/api/studio/postcorr/scan")
    def api_postcorr_scan(req: PostCorrScanReq) -> dict[str, Any]:
        from rediscover.ocr.postcorr import (
            ConfusionModel,
            HistoricalLexicon,
            MultiLanguagePostCorrector,
            PostCorrConfig,
            PostCorrector,
        )
        from rediscover.ocr.postcorr_bridge import (
            build_search_alias_map,
            build_translator_glossary_hint,
        )

        # Resolve safely inside workspace data root
        cand_p = Path(req.input_path)
        if not cand_p.is_absolute():
            cand_p = (data_root.parent / cand_p).resolve()
        else:
            cand_p = cand_p.resolve()
        data_res = data_root.resolve()
        if data_res not in cand_p.parents and cand_p != data_res:
            raise HTTPException(status_code=400, detail="Input path must reside under data/")
        if not cand_p.exists():
            raise HTTPException(status_code=404, detail=f"Input file not found: {req.input_path}")

        safe_pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", req.pilot_id or cand_p.stem).strip("_") or "pilot"
        out_dir = data_root / "eval" / "postcorr_pilots" / safe_pid
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        if req.auto_route_multilingual and cand_p.name.lower().endswith(".jsonl"):
            ml = MultiLanguagePostCorrector(default_profile=req.script, data_root=data_root)
            res = ml.scan_pages_jsonl(cand_p, max_pages=req.max_pages)
            vocab_sz = 0
        else:
            lex = HistoricalLexicon.for_profile(req.script, req.language, data_root=data_root)
            cm_hv = data_root / "eval" / "postcorr_confusions" / f"human_verified_{lex.profile}.json"
            cm = ConfusionModel.load(cm_hv) if cm_hv.exists() else ConfusionModel.with_priors(req.script, req.language)
            pc = PostCorrector(lex, cm, PostCorrConfig())
            if cand_p.name.lower().endswith(".json"):
                res = pc.scan_ocr_json(cand_p, max_pages=req.max_pages)
            elif cand_p.name.lower().endswith(".jsonl"):
                res = pc.scan_pages_jsonl(cand_p, max_pages=req.max_pages)
            else:
                res = pc.scan_text(cand_p.read_text(encoding="utf-8", errors="replace"))
            vocab_sz = len(lex.word_freq) + len(lex.dict_forms)

        (out_dir / "postcorr_spans.jsonl").write_text(res.to_jsonl() + "\n", encoding="utf-8")
        (out_dir / "layer2_reading.txt").write_text(res.layer2_reading_text, encoding="utf-8")
        (out_dir / "layer2_choice.tei.xml").write_text(
            "<text><body><p>\n" + res.to_tei_choice_lines(include_proposed=True) + "\n</p></body></text>\n",
            encoding="utf-8",
        )
        (out_dir / "translator_hints.txt").write_text(build_translator_glossary_hint(res), encoding="utf-8")
        (out_dir / "search_aliases.json").write_text(
            json.dumps(build_search_alias_map(res, include_proposed=False), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary = {
            "input": str(cand_p),
            "profile": res.profile,
            "language": res.language,
            "model_id": res.model_id,
            "human_verified": False,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "lexicon_vocab": vocab_sz,
            "stats": res.stats,
            "confusion_radar": res.confusion_radar(limit=25),
        }
        (out_dir / "confusion_radar.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "pilot_id": safe_pid, "summary": summary}

    @app.post("/api/studio/postcorr/review")
    def api_postcorr_review(req: PostCorrReviewReq) -> dict[str, Any]:
        from rediscover.ocr.postcorr_bridge import record_human_review

        return record_human_review(
            pilot_id=req.pilot_id,
            original=req.original,
            proposed=req.proposed,
            verdict=req.verdict,
            profile=req.profile,
            human_text=req.human_text,
            action=req.action,
            count=req.count,
            notes=req.notes,
            data_root=data_root,
        )

    @app.get("/api/studio/postcorr/crop")
    def api_postcorr_crop(
        image_path: str = Query(...),
        x0: int = Query(...),
        y0: int = Query(...),
        x1: int = Query(...),
        y1: int = Query(...),
    ) -> HTMLResponse:
        from fastapi.responses import Response
        from rediscover.ocr.postcorr_tiebreaker import crop_span_image_b64

        cand_p = Path(image_path)
        if not cand_p.is_absolute():
            cand_p = (data_root.parent / cand_p).resolve()
        else:
            cand_p = cand_p.resolve()
        if data_root.resolve() not in cand_p.parents or not cand_p.exists():
            raise HTTPException(status_code=404, detail="Scan image not found under data/")
        b64_url = crop_span_image_b64(cand_p, [x0, y0, x1, y1], pad_x=70, pad_y=22)
        if not b64_url:
            raise HTTPException(status_code=404, detail="Could not crop bbox")
        import base64

        raw = base64.b64decode(b64_url.split(",", 1)[1])
        return Response(content=raw, media_type="image/jpeg")  # type: ignore[return-value]

    @app.get("/api/studio/postcorr/export/{pilot_id}/{kind}")
    def api_postcorr_export(pilot_id: str, kind: str) -> FileResponse:
        safe_id = Path(pilot_id).name
        file_map = {
            "jsonl": ("postcorr_spans.jsonl", "application/x-ndjson"),
            "tei": ("layer2_choice.tei.xml", "application/xml"),
            "reading": ("layer2_reading.txt", "text/plain"),
            "hints": ("translator_hints.txt", "text/plain"),
            "aliases": ("search_aliases.json", "application/json"),
            "radar": ("confusion_radar.json", "application/json"),
        }
        if kind not in file_map:
            raise HTTPException(status_code=400, detail=f"Unknown export kind: {kind}")
        fname, mtype = file_map[kind]
        fp = data_root / "eval" / "postcorr_pilots" / safe_id / fname
        if not fp.exists():
            raise HTTPException(status_code=404, detail=f"Export file not found: {fname}")
        return FileResponse(fp, media_type=mtype, filename=f"{safe_id}_{fname}")

    return app
