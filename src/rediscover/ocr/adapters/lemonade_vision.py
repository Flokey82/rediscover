"""Local Vision-Language Model OCR adapter via Lemonade Server (diplomatic transcription)."""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path
from typing import Any

import httpx

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter, extract_json_object
from rediscover.ocr.schema import OcrLine, OcrPage, OcrWord

DIPLOMATIC_OCR_SYSTEM_PROMPT = """You are a paleographic diplomatic transcriber of historical manuscripts and early printed books.

CRITICAL RULES (to preserve rare, foreign, and unknown technical terms):
1. Transcribe EVERY visible letter shape in its original script (Arabic, Hebrew/Judaeo-Arabic, Greek, Latin, Syriac) line by line from top to bottom.
2. NEVER silently autocorrect or modernize unfamiliar drug names, plant names, dialect words, or archaic spellings into common words.
3. Preserve unusual spellings and dot placements faithfully.
4. Use `[?]` ONLY for physical holes, torn-away parchment, or completely destroyed ink — NEVER replace entire readable or partially readable cursive lines with `[?]`. Mark uncertain/conjectural letter readings with `[?word]`.
5. If TWO views of the same page are attached (Image 1 = cropped color parchment, Image 2 = high-contrast stain-removed view), cross-check BOTH views: use Image 1 for red rubric ink/tears and Image 2 to read faded ink through stains.
6. If catalog metadata is supplied as a hint, use it ONLY to identify script (e.g. Judaeo-Arabic written in Hebrew cursive vs Arabic Naskh) and genre vocabulary — NEVER copy words from the metadata into `lines` unless you actually see matching ink strokes on the image!
7. Estimate overall page legibility honestly from 0.0 (completely unreadable) to 1.0 (crisp, clean text).
8. Also provide a brief best-effort English translation of whatever words or phrases you were able to read.

Return ONLY a valid JSON object:
{
  "confidence": 0.65,
  "damaged": false,
  "damage_notes": "brief note on stains, bleed-through, faded ink, rotated marginalia, or 'none'",
  "lines": [
    "line 1 literal transcription in original script",
    "line 2 literal transcription in original script"
  ],
  "english_translation": "Best-effort English translation of the legible text (or empty string if nothing could be read)."
}"""

ORIENTATION_PROBE_PROMPT = """You are a paleographer inspecting the orientation of a historical manuscript fragment scan.
Look carefully at the direction of the main block of handwriting/text (ascenders, descenders, baseline alignment, margins, headers).
Determine how many degrees CLOCKWISE the image must be rotated so the main text is RIGHT-SIDE UP and readable:
- 0   = already upright / right-side up
- 90  = currently rotated 90° counter-clockwise (needs 90° clockwise rotation to be upright)
- 180 = currently upside-down (needs 180° rotation to be upright)
- 270 = currently rotated 90° clockwise (needs 270° clockwise / 90° CCW rotation to be upright)

Also identify the primary script and whether there is rotated marginalia (writing along the margin at 90°/180°).

Return ONLY a valid JSON object:
{
  "rotate_cw_deg": 0,
  "confidence": 0.85,
  "script": "Arabic | Hebrew / Judaeo-Arabic | Greek | Latin | Syriac | Mixed | Unclear",
  "has_rotated_marginalia": false,
  "marginalia_note": ""
}"""


def _has_repetition_loop(text: str) -> bool:
    """Detect runaway VLM repetition loops (ignoring pure spatial whitespace padding between headers/columns)."""
    if len(text) < 120:
        return False
    tail = re.sub(r"[ \t]{2,}", " ", text[-400:])
    if len(tail) < 60:
        return False
    m = re.search(r"(\S.{6,64}?)\1{3,}", tail)
    return bool(m and len(m.group(1).strip()) >= 6)


def _collapse_line_repetition(line: str) -> str:
    """Trim runaway repeated phrases inside a single VLM-generated line without mangling whitespace."""
    norm = re.sub(r"[ \t]{3,}", "  ", line)
    return re.sub(r"(\S.{6,64}?)\1{2,}", r"\1 …", norm).strip()


def _salvage_truncated_ocr_json(content: str) -> dict[str, Any]:
    """Best-effort recovery when a VLM hits max_tokens or a repetition loop before closing JSON."""
    conf_m = re.search(r'"confidence"\s*:\s*([0-9.]+)', content)
    dmg_m = re.search(r'"damaged"\s*:\s*(true|false)', content, re.I)
    notes_m = re.search(r'"damage_notes"\s*:\s*"((?:[^"\\]|\\.)*)"', content)
    tr_m = re.search(r'"english_translation"\s*:\s*"((?:[^"\\]|\\.)*)"', content)

    lines: list[str] = []
    lm = re.search(r'"lines"\s*:\s*\[(.*)', content, re.S)
    if lm:
        chunk = lm.group(1)
        # Stop before english_translation if present
        end_idx = chunk.find('"english_translation"')
        if end_idx != -1:
            chunk = chunk[:end_idx]
        for s in re.findall(r'"((?:[^"\\]|\\.)*)"', chunk):
            cleaned = _collapse_line_repetition(s.replace('\\"', '"').replace("\\n", " "))
            if cleaned and (not lines or cleaned != lines[-1]):
                lines.append(cleaned)
        # If there's a partial unclosed final string, salvage its non-repeated prefix
        if not lines:
            partial = re.search(r'"([^"\n]{6,220})', chunk)
            if partial:
                lines.append(_collapse_line_repetition(partial.group(1)))

    notes = (notes_m.group(1) if notes_m else "").strip()
    notes = (notes + " " if notes else "") + "[VLM output truncated / repetition-loop guarded]"
    return {
        "confidence": float(conf_m.group(1)) if conf_m else 0.45,
        "damaged": True if (not dmg_m or dmg_m.group(1).lower() == "true") else False,
        "damage_notes": notes,
        "lines": lines[:40],
        "english_translation": (tr_m.group(1) if tr_m else "").strip(),
    }


def _encode_image_data_uri(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _jpeg_bytes_to_data_uri(jpeg_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")


def _infer_script_key(language_hint: str = "", metadata_hint: dict[str, Any] | None = None, detected_script: str = "") -> str:
    """Infer expected script ('arabic'|'hebrew'|'greek'|'latin'|'auto') from detected script & metadata first."""
    for src in (detected_script, str((metadata_hint or {}).get("languages") or ""), language_hint):
        low = (src or "").strip().lower()
        if not low or low == "unclear":
            continue
        has_heb = any(k in low for k in ("judaeo", "judeo", "hebrew", "aramaic"))
        has_ar_only = "arabic" in low and not has_heb
        if has_heb and "arabic or " not in low:
            return "hebrew"
        if has_ar_only:
            return "arabic"
        if "greek" in low or "byzantine" in low:
            return "greek"
        if "latin" in low:
            return "latin"
    return "auto"


def _format_metadata_hint_block(metadata_hint: dict[str, Any] | None) -> str:
    if not metadata_hint:
        return ""
    bits: list[str] = []
    for key, label in (
        ("shelfmark", "Shelfmark"),
        ("title", "Title"),
        ("languages", "Catalog language/script"),
        ("orig_type", "Document type"),
        ("region", "Region"),
        ("tags", "Catalog tags"),
        ("description", "Catalog description"),
    ):
        val = str(metadata_hint.get(key) or "").strip()
        if val:
            bits.append(f"- {label}: {val[:280]}")
    if not bits:
        return ""
    return (
        "\n\nARCHIVAL METADATA HINT (use ONLY to disambiguate script, genre vocabulary & faded letters — "
        "NEVER fabricate or copy text from this metadata if the ink strokes are not visibly present on the scan!):\n"
        + "\n".join(bits)
    )


def _stream_vlm_completion(rt: LLMRouter, payload: dict[str, Any]) -> tuple[str, bool]:
    """Stream a Lemonade VLM chat completion with early runaway-repetition cutoff."""
    import json as _json

    content_parts: list[str] = []
    loop_aborted = False
    with httpx.Client(timeout=rt.timeout) as client:
        with client.stream(
            "POST",
            f"{rt.lemonade_url}/chat/completions",
            headers=rt._lemonade_headers(),
            json=payload,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = _json.loads(data_str)
                except Exception:
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                        if len(content_parts) % 25 == 0 and _has_repetition_loop("".join(content_parts)):
                            loop_aborted = True
                            break
    return "".join(content_parts), loop_aborted


def _stitch_strip_lines(strip_line_lists: list[list[str]]) -> list[str]:
    """Concatenate lines from overlapping horizontal strips while deduplicating boundary overlap lines."""
    from difflib import SequenceMatcher

    out: list[str] = []
    for lines in strip_line_lists:
        clean = [ln.strip() for ln in lines if ln and ln.strip()]
        if not clean:
            continue
        if not out:
            out.extend(clean)
            continue
        # Check if first 1-3 lines of new strip overlap with last 1-3 lines of accumulated output
        skip = 0
        tail = out[-3:]
        for k in range(min(3, len(clean))):
            cand = clean[k]
            if any(SequenceMatcher(None, cand, prev).ratio() >= 0.72 for prev in tail):
                skip = k + 1
            else:
                break
        out.extend(clean[skip:])
    return out


def detect_orientation_vlm(
    image_path: Path,
    router: LLMRouter | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Fast orientation + script probe combining <15ms OpenCV axis check with lightweight VLM thumbnail check."""
    from rediscover.ocr.preprocess import prepare_vlm_views

    views = prepare_vlm_views(image_path, rotation_deg=0, recipe="crop_deskew", deskew=False, max_dim=900)
    axis_probe = views["meta"]["axis_probe"]
    rt = router or LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
    chosen_model = rt.pick_best_model(role="vision", requested=model)

    hint_txt = (
        f"OpenCV line-axis hint: lines appear {axis_probe['axis']} (H/V ratio={axis_probe['hv_ratio']}). "
        "Inspect the cropped fragment and return ONLY the JSON with rotate_cw_deg (0, 90, 180, or 270)."
    )
    payload = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": ORIENTATION_PROBE_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": hint_txt},
                    {"type": "image_url", "image_url": {"url": _jpeg_bytes_to_data_uri(views["thumb_jpeg"])}},
                ],
            },
        ],
        "temperature": 0.05,
        "max_tokens": 180,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        raw, _ = _stream_vlm_completion(rt, payload)
        parsed = extract_json_object(raw)
        raw_deg = int(parsed.get("rotate_cw_deg", 0))
        deg = raw_deg if raw_deg in (0, 90, 180, 270) else (round(raw_deg / 90.0) * 90) % 360
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.7))))
        script = str(parsed.get("script") or "Unclear").strip()
        has_marg = bool(parsed.get("has_rotated_marginalia", False))
        marg_note = str(parsed.get("marginalia_note") or "").strip()
    except Exception:
        deg = 90 if axis_probe.get("suggest_90_270") else 0
        conf = 0.4
        script = "Unclear"
        has_marg = False
        marg_note = ""

    uncertain = conf < 0.65 or (axis_probe.get("suggest_90_270") and deg in (0, 180))
    return {
        "rotate_cw_deg": deg,
        "confidence": round(conf, 2),
        "script": script,
        "has_rotated_marginalia": has_marg,
        "marginalia_note": marg_note,
        "axis_probe": axis_probe,
        "uncertain": uncertain,
        "model_used": chosen_model,
    }


def transcribe_page_lemonade(
    image_path: Path,
    page_num: int,
    router: LLMRouter | None = None,
    model: str | None = None,
    language_hint: str = "premodern Arabic manuscript",
    preprocess_recipe: str = "bg_div_red_clahe",
    dual_view: bool = True,
    auto_rotate: bool = False,
    force_rotation_deg: int | None = None,
    metadata_hint: dict[str, Any] | None = None,
    tiled_strips: int = 0,
) -> OcrPage:
    """Run local diplomatic VLM transcription on a manuscript folio via Lemonade Server.

    Supports automatic parchment cropping, deskewing, cardinal rotation (`0/90/180/270`),
    dual-view (cropped color + stain-removed high-contrast), overlapping strip tiling for tiny cursive,
    and guarded archival metadata hints.
    """
    rt = router or LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
    chosen_model = rt.pick_best_model(role="vision", requested=model)

    rot_deg = 0
    ori_info: dict[str, Any] | None = None
    if force_rotation_deg is not None:
        rot_deg = int(force_rotation_deg) % 360
    elif auto_rotate:
        ori_info = detect_orientation_vlm(image_path, router=rt, model=chosen_model)
        rot_deg = int(ori_info.get("rotate_cw_deg", 0))

    effective_lang = language_hint
    if ori_info and ori_info.get("script") and ori_info["script"] != "Unclear":
        if "arabic" in effective_lang.lower() and "hebrew" in ori_info["script"].lower():
            effective_lang = f"{ori_info['script']} manuscript"
    if metadata_hint and metadata_hint.get("languages"):
        effective_lang = f"{metadata_hint['languages']} manuscript ({effective_lang})"

    meta_block = _format_metadata_hint_block(metadata_hint)
    prep_tags: list[str] = []
    if rot_deg:
        prep_tags.append(f"rot={rot_deg}°")

    # Build preprocessed views (fallback cleanly to raw image if OpenCV decode fails)
    views: dict[str, Any] | None = None
    if preprocess_recipe != "raw" or rot_deg != 0 or tiled_strips >= 2:
        try:
            from rediscover.ocr.preprocess import prepare_vlm_views

            views = prepare_vlm_views(
                image_path,
                rotation_deg=rot_deg,
                recipe=preprocess_recipe if preprocess_recipe != "raw" else "crop_deskew",
                deskew=True,
                max_dim=2000 if tiled_strips >= 2 else 1800,
            )
            prep_tags.append(f"recipe={views['meta']['recipe']}")
            if abs(views["meta"].get("deskew_deg", 0.0)) >= 0.75:
                prep_tags.append(f"deskew={views['meta']['deskew_deg']}°")
        except Exception:
            views = None

    # Optional overlapping horizontal strip tiling for dense / tiny cursive pages
    if views is not None and tiled_strips >= 2:
        from rediscover.ocr.preprocess import slice_overlapping_strips

        color_strips = slice_overlapping_strips(views["color_arr"], n_strips=tiled_strips, overlap_ratio=0.14)
        enh_strips = slice_overlapping_strips(views["enhanced_arr"], n_strips=tiled_strips, overlap_ratio=0.14)
        strip_lines: list[list[str]] = []
        strip_translations: list[str] = []
        confs: list[float] = []
        any_damaged = False
        notes_acc: list[str] = []

        for s_idx, c_jpg in enumerate(color_strips):
            user_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"Zoomed horizontal strip {s_idx + 1} of {len(color_strips)} (top to bottom) of this {effective_lang}. "
                        "Read ONLY the lines visible in this zoomed band faithfully in original script; do NOT invent missing lines. "
                        f"Return ONLY the JSON object.{meta_block}"
                    ),
                },
                {"type": "image_url", "image_url": {"url": _jpeg_bytes_to_data_uri(c_jpg)}},
            ]
            if dual_view and s_idx < len(enh_strips) and preprocess_recipe != "raw":
                user_content.append({"type": "image_url", "image_url": {"url": _jpeg_bytes_to_data_uri(enh_strips[s_idx])}})
            payload = {
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": DIPLOMATIC_OCR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.12,
                "frequency_penalty": 0.35,
                "presence_penalty": 0.1,
                "max_tokens": 1400,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            content, loop_aborted = _stream_vlm_completion(rt, payload)
            try:
                parsed = extract_json_object(content)
            except ValueError:
                parsed = _salvage_truncated_ocr_json(content)
            s_lns = [_collapse_line_repetition(str(ln)) for ln in (parsed.get("lines") or []) if str(ln).strip()]
            strip_lines.append(s_lns)
            confs.append(float(parsed.get("confidence", 0.6)))
            if bool(parsed.get("damaged", False)) or loop_aborted:
                any_damaged = True
            tr = str(parsed.get("english_translation") or parsed.get("translation") or "").strip()
            if tr:
                strip_translations.append(tr)
            dn = str(parsed.get("damage_notes") or "").strip()
            if dn and dn.lower() != "none":
                notes_acc.append(dn)

        merged_lines = _stitch_strip_lines(strip_lines)
        avg_conf = round(sum(confs) / max(1, len(confs)), 3)
        prep_tags.append(f"tiled={len(color_strips)}")
        if dual_view:
            prep_tags.append("dual_view")
        if meta_block:
            prep_tags.append("metadata_hint")
        notes = "; ".join(dict.fromkeys(notes_acc))
        notes = f"{notes} [{', '.join(prep_tags)}]".strip()
        return OcrPage(
            page_num=page_num,
            image_path=str(image_path.resolve()),
            text="\n".join(merged_lines),
            engine="lemonade_vlm",
            model_used=chosen_model,
            confidence=max(0.0, min(1.0, avg_conf)),
            damaged_flag=any_damaged,
            damage_notes=notes,
            translation="\n".join(strip_translations).strip(),
            lines=[OcrLine(text=ln, confidence=avg_conf) for ln in merged_lines],
        )

    # Single-page pass (dual-view cropped color + stain-removed enhanced, or raw)
    user_content_single: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Perform a literal diplomatic transcription of this {effective_lang} page. "
                "Do NOT normalize unfamiliar words. "
                + (
                    "Image 1 is the cropped upright parchment; Image 2 is a stain-removed high-contrast view of the same page — use both together. "
                    if (views is not None and dual_view and preprocess_recipe != "raw")
                    else ""
                )
                + f"Return ONLY the JSON object.{meta_block}"
            ),
        }
    ]
    if views is not None:
        user_content_single.append({"type": "image_url", "image_url": {"url": _jpeg_bytes_to_data_uri(views["color_jpeg"])}})
        if dual_view and preprocess_recipe != "raw":
            user_content_single.append({"type": "image_url", "image_url": {"url": _jpeg_bytes_to_data_uri(views["enhanced_jpeg"])}})
            prep_tags.append("dual_view")
    else:
        user_content_single.append({"type": "image_url", "image_url": {"url": _encode_image_data_uri(image_path)}})
        prep_tags.append("raw")

    if meta_block:
        prep_tags.append("metadata_hint")

    payload = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": DIPLOMATIC_OCR_SYSTEM_PROMPT},
            {"role": "user", "content": user_content_single},
        ],
        "temperature": 0.15,
        "frequency_penalty": 0.35,
        "presence_penalty": 0.1,
        "max_tokens": 1800,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    content, loop_aborted = _stream_vlm_completion(rt, payload)
    try:
        parsed = extract_json_object(content)
    except ValueError:
        parsed = _salvage_truncated_ocr_json(content)
    raw_lines = [_collapse_line_repetition(str(ln)) for ln in (parsed.get("lines") or []) if str(ln).strip()]
    conf = float(parsed.get("confidence", 0.75))
    damaged = bool(parsed.get("damaged", False)) or loop_aborted
    notes = str(parsed.get("damage_notes", "")).strip()
    if loop_aborted and "repetition" not in notes.lower():
        notes = (notes + " " if notes else "") + "[Stopped VLM repetition loop early]"
    if prep_tags:
        notes = f"{notes} [{', '.join(prep_tags)}]".strip()
    translation = str(parsed.get("english_translation") or parsed.get("translation") or "").strip()

    full_text = "\n".join(raw_lines)
    return OcrPage(
        page_num=page_num,
        image_path=str(image_path.resolve()),
        text=full_text,
        engine="lemonade_vlm",
        model_used=chosen_model,
        confidence=max(0.0, min(1.0, conf)),
        damaged_flag=damaged,
        damage_notes=notes,
        translation=translation,
        lines=[OcrLine(text=ln, confidence=conf) for ln in raw_lines],
    )


def rescue_transcribe_page_lemonade(
    image_path: Path,
    page_num: int = 1,
    router: LLMRouter | None = None,
    model: str | None = None,
    language_hint: str = "premodern Arabic or Judaeo-Arabic manuscript",
    metadata_hint: dict[str, Any] | None = None,
    auto_rotate: bool = True,
    force_rotation_deg: int | None = None,
    dual_view: bool = True,
    allow_tiled_escalation: bool = True,
) -> tuple[OcrPage, dict[str, Any]]:
    """Multi-stage 'Hail Mary' Rescue VLM OCR pipeline for difficult, stained, faded, or rotated fragments.

    Stage 1: Fast OpenCV + VLM orientation probe (`0/90/180/270`) + script detection.
    Stage 2: Upright dual-view (`cropped color + bg_div_red_clahe`) diplomatic transcription with metadata hint.
    Stage 3 (auto-triggered when Stage 2 yields low confidence / few words / damaged / tall dense scan):
             Zoomed overlapping strip tiling with `sauvola_soft` high-contrast view — plus alternate rotation probe
             if orientation was uncertain or Stage 2 returned < 8 words.
    """
    from rediscover.ocr.preprocess import score_ocr_page_unsupervised

    rt = router or LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
    chosen_model = rt.pick_best_model(role="vision", requested=model)

    # Stage 1: Orientation + script probe
    ori_info: dict[str, Any] | None = None
    if force_rotation_deg is not None:
        rot_deg = int(force_rotation_deg) % 360
    elif auto_rotate:
        ori_info = detect_orientation_vlm(image_path, router=rt, model=chosen_model)
        rot_deg = int(ori_info.get("rotate_cw_deg", 0))
    else:
        rot_deg = 0

    inferred_script = _infer_script_key(
        language_hint=language_hint,
        metadata_hint=metadata_hint,
        detected_script=str((ori_info or {}).get("script") or ""),
    )

    trials: list[dict[str, Any]] = []

    # Stage 2: Upright dual-view stain-removed full-page pass
    p1 = transcribe_page_lemonade(
        image_path=image_path,
        page_num=page_num,
        router=rt,
        model=chosen_model,
        language_hint=language_hint,
        preprocess_recipe="bg_div_red_clahe",
        dual_view=dual_view,
        auto_rotate=False,
        force_rotation_deg=rot_deg,
        metadata_hint=metadata_hint,
        tiled_strips=0,
    )
    sc1 = score_ocr_page_unsupervised(p1, script=inferred_script)
    w1 = len((p1.text or "").split())
    trials.append(
        {
            "stage": "dual_view_red_clahe",
            "rotation_deg": rot_deg,
            "tiled_strips": 0,
            "score": sc1,
            "words": w1,
            "lines": len(p1.lines),
            "confidence": p1.confidence,
        }
    )

    best_page = p1
    best_score = sc1
    best_stage = "dual_view_red_clahe"
    best_rot = rot_deg
    best_tiles = 0
    best_recipe = "bg_div_red_clahe"

    # Stage 3a: Orientation rescue retry if orientation was uncertain or yield is very weak (< 8 words)
    if auto_rotate and force_rotation_deg is None and (w1 < 8 or (ori_info and ori_info.get("uncertain") and sc1 < 1.8)):
        alt_angles: list[int] = []
        axis_p = (ori_info or {}).get("axis_probe") or {}
        if axis_p.get("suggest_90_270"):
            for d in (90, 270):
                if d != rot_deg:
                    alt_angles.append(d)
        else:
            alt_angles.append((rot_deg + 180) % 360)
            if w1 < 5:
                for d in (90, 270):
                    if d != rot_deg and d not in alt_angles:
                        alt_angles.append(d)

        for alt_deg in alt_angles[:2]:
            p_alt = transcribe_page_lemonade(
                image_path=image_path,
                page_num=page_num,
                router=rt,
                model=chosen_model,
                language_hint=language_hint,
                preprocess_recipe="bg_div_red_clahe",
                dual_view=dual_view,
                auto_rotate=False,
                force_rotation_deg=alt_deg,
                metadata_hint=metadata_hint,
                tiled_strips=0,
            )
            sc_alt = score_ocr_page_unsupervised(p_alt, script=inferred_script)
            w_alt = len((p_alt.text or "").split())
            trials.append(
                {
                    "stage": f"orientation_retry_{alt_deg}",
                    "rotation_deg": alt_deg,
                    "tiled_strips": 0,
                    "score": sc_alt,
                    "words": w_alt,
                    "lines": len(p_alt.lines),
                    "confidence": p_alt.confidence,
                }
            )
            if sc_alt > best_score:
                best_page = p_alt
                best_score = sc_alt
                best_stage = f"orientation_retry_{alt_deg}"
                best_rot = alt_deg

    # Stage 3b: Zoomed overlapping strip tiling with sauvola_soft if page is low-confidence, sparse, or heavily damaged
    best_words = len((best_page.text or "").split())
    already_strong = best_score >= 4.0 and best_page.confidence >= 0.85 and best_words >= 40
    needs_tiled = allow_tiled_escalation and (not already_strong) and (
        best_page.damaged_flag or best_page.confidence < 0.62 or best_words < 12 or best_score < 2.0
    )
    if needs_tiled:
        n_strips = 2 if best_words < 8 else 3
        p_tile = transcribe_page_lemonade(
            image_path=image_path,
            page_num=page_num,
            router=rt,
            model=chosen_model,
            language_hint=language_hint,
            preprocess_recipe="sauvola_soft",
            dual_view=dual_view,
            auto_rotate=False,
            force_rotation_deg=best_rot,
            metadata_hint=metadata_hint,
            tiled_strips=n_strips,
        )
        sc_tile = score_ocr_page_unsupervised(p_tile, script=inferred_script)
        w_tile = len((p_tile.text or "").split())
        trials.append(
            {
                "stage": f"tiled_sauvola_{n_strips}x",
                "rotation_deg": best_rot,
                "tiled_strips": n_strips,
                "score": sc_tile,
                "words": w_tile,
                "lines": len(p_tile.lines),
                "confidence": p_tile.confidence,
            }
        )
        if sc_tile > best_score:
            best_page = p_tile
            best_score = sc_tile
            best_stage = f"tiled_sauvola_{n_strips}x"
            best_tiles = n_strips
            best_recipe = "sauvola_soft"

    rescue_meta = {
        "selected_stage": best_stage,
        "rotation_deg": best_rot,
        "recipe": best_recipe,
        "dual_view": dual_view,
        "tiled_strips": best_tiles,
        "used_metadata_hint": bool(_format_metadata_hint_block(metadata_hint)),
        "script_detected": (ori_info or {}).get("script") or inferred_script,
        "has_rotated_marginalia": bool((ori_info or {}).get("has_rotated_marginalia", False)),
        "marginalia_note": str((ori_info or {}).get("marginalia_note") or ""),
        "orientation_probe": ori_info,
        "score": best_score,
        "trials": trials,
    }
    return best_page, rescue_meta


def get_line_strip_refine_prompt(language_hint: str = "premodern Arabic manuscript") -> str:
    """Build script-aware paleographic refinement prompt for Kraken line crops."""
    low = (language_hint or "").lower()
    if any(k in low for k in ("judaeo", "judeo", "hebrew", "aramaic")):
        script_desc = "medieval Hebrew / Judaeo-Arabic manuscripts (Oriental square/semi-cursive, Sephardi, Genizah hands)"
        dir_desc = "right to left in clean Hebrew script"
        examples = "(e.g. אלסקמוניא, אלאהלילג, קמפור, זעפראן, משק, ענבר)"
    elif "greek" in low or "byzantine" in low:
        script_desc = "Ancient or Byzantine Greek manuscripts and papyri"
        dir_desc = "left to right in standard Greek script"
        examples = "(e.g. ἀγαρικόν, ἀψίνθιον, κιννάβαρι, σκαμμωνία, μύρρα)"
    elif "latin" in low:
        script_desc = "Classical or medieval Latin manuscripts"
        dir_desc = "left to right in standard Latin script"
        examples = "(e.g. cadmia, minium, agaricum, taminia, scammonia)"
    else:
        script_desc = "historical medieval Arabic manuscripts (Naskh, Maghrebi, etc.)"
        dir_desc = "right to left in clean standard Arabic script"
        examples = "(e.g., السقمونيا، الإهليلج، الأفتيمون، القيروطي، البرنجاسف، جندبيدستر، الفربيون، الحلتيت، السكنجبين، البابونج)"
    return f"""You are a paleographic diplomatic transcriber of {script_desc}.

CRITICAL RULES:
1. Read ONLY the visible handwritten ink in the cropped manuscript image carefully, line by line from top to bottom.
2. NEVER modernize, simplify, or erase rare pharmacological, botanical, Greek, Syriac, or Persian drug names {examples}.
3. Transcribe every line faithfully from {dir_desc} (without English commentary).
4. Return ONLY valid JSON with the transcribed lines in top-to-bottom order:
{{
  "lines": [
    "line 1",
    "line 2"
  ]
}}"""


LINE_STRIP_REFINE_PROMPT = get_line_strip_refine_prompt("premodern Arabic manuscript")


def _align_refined_words_to_kraken(refined_text: str, kraken_line: OcrLine) -> list[OcrWord]:
    """Attach Kraken's exact word/line pixel bboxes onto refined Arabic words."""
    new_toks = [t for t in refined_text.split() if t.strip()]
    if not new_toks:
        return []
    old_words = [w for w in kraken_line.words if w.bbox]
    if not old_words:
        return [OcrWord(text=t, confidence=max(0.85, kraken_line.confidence), bbox=kraken_line.bbox) for t in new_toks]

    n_new = len(new_toks)
    n_old = len(old_words)
    aligned: list[OcrWord] = []
    for i, tok in enumerate(new_toks):
        # Proportional positional alignment (both lines are logical RTL word lists!)
        old_idx = min(n_old - 1, round(i * (n_old - 1) / max(1, n_new - 1))) if n_new > 1 else 0
        ow = old_words[old_idx]
        aligned.append(OcrWord(text=tok, confidence=max(0.88, ow.confidence), bbox=ow.bbox))
    return aligned


def refine_kraken_page_with_lemonade(
    kraken_page: OcrPage,
    router: LLMRouter | None = None,
    model: str | None = None,
    lines_per_strip: int = 24,
    language_hint: str = "premodern Arabic medical manuscript",
    include_kraken_draft: bool = False,
) -> OcrPage:
    """Line-cropped hybrid OCR: keep Kraken pixel bboxes while refining crisp cropped strips with Lemonade VLM."""
    try:
        from PIL import Image
    except ImportError:
        return kraken_page

    img_path = Path(kraken_page.image_path)
    if not img_path.exists() or not kraken_page.lines:
        return kraken_page

    rt = router or LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
    chosen_model = rt.pick_best_model(role="vision", requested=model)

    with Image.open(img_path) as im:
        img_w, img_h = im.size

        # Split two-page spreads cleanly into right-page column (x_center >= W/2) then left-page column
        # so strips never span across the gutter!
        right_lines: list[OcrLine] = []
        left_lines: list[OcrLine] = []
        for ln in kraken_page.lines:
            if not ln.bbox:
                right_lines.append(ln)
                continue
            cx = (ln.bbox[0] + ln.bbox[2]) / 2.0
            if cx >= img_w * 0.48:
                right_lines.append(ln)
            else:
                left_lines.append(ln)

        right_lines.sort(key=lambda ln: ln.bbox[1] if ln.bbox else 0)
        left_lines.sort(key=lambda ln: ln.bbox[1] if ln.bbox else 0)
        ordered_groups = [g for g in (right_lines, left_lines) if g]

        refined_lines: list[OcrLine] = []
        import io as _io
        import json as _json

        for col_lines in ordered_groups:
            for start in range(0, len(col_lines), lines_per_strip):
                batch = col_lines[start : start + lines_per_strip]
                boxes = [ln.bbox for ln in batch if ln.bbox]
                if not boxes:
                    refined_lines.extend(batch)
                    continue
                x0 = max(0, min(b[0] for b in boxes) - 24)
                y0 = max(0, min(b[1] for b in boxes) - 20)
                x1 = min(img_w, max(b[2] for b in boxes) + 24)
                y1 = min(img_h, max(b[3] for b in boxes) + 20)
                crop = im.crop((x0, y0, x1, y1))
                buf = _io.BytesIO()
                crop.save(buf, format="JPEG", quality=92)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                data_uri = f"data:image/jpeg;base64,{b64}"

                draft_block = "\n".join(f"{i+1}. {ln.text}" for i, ln in enumerate(batch))
                user_prompt = (
                    f"Transcribe all {len(batch)} handwritten lines visible in this cropped {language_hint} image, "
                    f"from top to bottom. Preserve every medical, botanical, and technical term literally. Return ONLY JSON."
                )
                if include_kraken_draft:
                    user_prompt += f"\n\nRough Kraken draft (for line alignment only):\n{draft_block}"
                payload = {
                    "model": chosen_model,
                    "messages": [
                        {"role": "system", "content": get_line_strip_refine_prompt(language_hint)},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_prompt},
                                {"type": "image_url", "image_url": {"url": data_uri}},
                            ],
                        },
                    ],
                    "temperature": 0.05,
                    "max_tokens": 2200,
                    "stream": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                }

                parts: list[str] = []
                try:
                    with httpx.Client(timeout=rt.timeout) as client:
                        with client.stream(
                            "POST",
                            f"{rt.lemonade_url}/chat/completions",
                            headers=rt._lemonade_headers(),
                            json=payload,
                        ) as resp:
                            resp.raise_for_status()
                            for raw_line in resp.iter_lines():
                                if not raw_line:
                                    continue
                                sline = raw_line.strip()
                                if not sline.startswith("data:"):
                                    continue
                                dstr = sline[5:].strip()
                                if dstr == "[DONE]":
                                    break
                                try:
                                    chunk = _json.loads(dstr)
                                    delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                                    if delta.get("content"):
                                        parts.append(str(delta["content"]))
                                except Exception:
                                    continue
                    parsed = extract_json_object("".join(parts))
                    new_texts = [str(t).strip() for t in (parsed.get("lines") or []) if str(t).strip()]
                except Exception:
                    new_texts = []

                if len(new_texts) == len(batch):
                    for old_ln, nt in zip(batch, new_texts):
                        refined_lines.append(
                            OcrLine(
                                text=nt,
                                confidence=max(0.9, old_ln.confidence),
                                bbox=old_ln.bbox,
                                words=_align_refined_words_to_kraken(nt, old_ln),
                            )
                        )
                elif new_texts:
                    # Best-effort line-count alignment when VLM merged/split 1 line
                    for idx_ln, old_ln in enumerate(batch):
                        nt = new_texts[idx_ln] if idx_ln < len(new_texts) else old_ln.text
                        refined_lines.append(
                            OcrLine(
                                text=nt,
                                confidence=max(0.85, old_ln.confidence),
                                bbox=old_ln.bbox,
                                words=_align_refined_words_to_kraken(nt, old_ln),
                            )
                        )
                else:
                    refined_lines.extend(batch)

    return OcrPage(
        page_num=kraken_page.page_num,
        image_path=kraken_page.image_path,
        text="\n".join(ln.text for ln in refined_lines),
        engine="kraken_vlm_hybrid",
        model_used=f"{kraken_page.model_used} + {chosen_model}",
        confidence=round(
            sum(ln.confidence for ln in refined_lines) / max(1, len(refined_lines)), 4
        ),
        lines=refined_lines,
    )
