"""Gemini Vision escalation adapter for damaged or low-confidence manuscript folios."""

from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path

import httpx

from rediscover.core.llm.client import extract_json_object
from rediscover.ocr.adapters.lemonade_vision import DIPLOMATIC_OCR_SYSTEM_PROMPT
from rediscover.ocr.preprocess import build_enhanced_jpeg_bytes
from rediscover.ocr.schema import OcrLine, OcrPage


def transcribe_page_gemini(
    image_path: Path,
    page_num: int,
    api_key: str | None = None,
    model: str = "gemini-2.5-flash",
    language_hint: str = "premodern Arabic manuscript",
    local_draft: str = "",
    dual_view: bool = True,
) -> OcrPage:
    """Escalate a damaged or low-confidence folio to Gemini Vision for diplomatic recovery.

    When `dual_view=True` (default), sends BOTH the original RGB folio (preserving rubrication
    and ink-color/bleed-through cues) AND a stain-removed Red-channel background-divided + CLAHE
    enhanced view so Gemini Vision can read faded and stained regions far more accurately.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set; cannot escalate damaged page to Gemini Vision.")

    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

    enh_b64 = ""
    if dual_view:
        enh_bytes = build_enhanced_jpeg_bytes(image_path, recipe="bg_div_red_clahe")
        if enh_bytes:
            enh_b64 = base64.b64encode(enh_bytes).decode("ascii")

    draft_note = (
        f"\nA local model produced this low-confidence draft (re-read the image carefully; "
        f"do not trust errors in the draft):\n{local_draft[:1500]}"
        if local_draft
        else ""
    )
    dual_note = (
        " You are given TWO images of the exact same folio: (1) the original natural-color scan "
        "and (2) a stain-removed high-contrast enhancement. Cross-check both views to recover faded strokes "
        "without confusing stains or verso bleed-through for primary ink."
        if enh_b64
        else ""
    )

    user_parts: list[dict[str, object]] = [
        {
            "text": (
                f"This {language_hint} page was flagged as damaged or low-confidence.{dual_note} "
                "Carefully inspect the image and produce a literal diplomatic transcription "
                "preserving unfamiliar technical/drug/plant terms and marking truly unreadable "
                "spans with [?]. Return ONLY the JSON object." + draft_note
            )
        },
        {"inline_data": {"mime_type": mime, "data": b64}},
    ]
    if enh_b64:
        user_parts.append({"inline_data": {"mime_type": "image/jpeg", "data": enh_b64}})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": DIPLOMATIC_OCR_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": {
            "temperature": 0.05,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
        },
    }

    with httpx.Client(timeout=180.0) as client:
        resp = client.post(url, params={"key": key}, json=payload)
        resp.raise_for_status()
        body = resp.json()

    parts = body["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts)
    parsed = extract_json_object(text)

    raw_lines = [str(ln).strip() for ln in (parsed.get("lines") or []) if str(ln).strip()]
    conf = float(parsed.get("confidence", 0.85))
    damaged = bool(parsed.get("damaged", True))
    notes = str(parsed.get("damage_notes", "recovered via Gemini Vision"))

    return OcrPage(
        page_num=page_num,
        image_path=str(image_path.resolve()),
        text="\n".join(raw_lines),
        engine="gemini_vision",
        model_used=f"gemini:{model}",
        confidence=max(0.0, min(1.0, conf)),
        damaged_flag=damaged,
        escalated_to_gemini=True,
        needs_gemini_escalation=False,
        damage_notes=notes,
        lines=[OcrLine(text=ln, confidence=conf) for ln in raw_lines],
    )
