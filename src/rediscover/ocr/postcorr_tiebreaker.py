"""Closed-Set Local VLM / LLM Tier-B Tie-Breaker for Experimental Layer 2 Post-OCR.

Resolves ambiguous Tier-B (`0.62..0.90`) candidate spans by asking local Lemonade
(`Gemma-4-26B-A4B-it-MTP-GGUF` for vision crops or `Gemma-4-31B-it-MTP-GGUF` for
text-only context, `disable_thinking=True`) to choose STRICTLY from a closed set:

    {"choice": "keep" | "cand_1" | "cand_2" | "cand_3" | "abstain",
     "confidence": 0.0..1.0,
     "reason": "..."}

Guardrails:
  - ZERO free-form rewriting: the model can ONLY select one of the deterministic
    candidates, keep the diplomatic original, or abstain.
  - Every promoted span keeps `human_verified = False`, records exact
    `tiebreaker_model`, `tiebreaker_verdict`, `tiebreaker_reason`, and moves to
    `tier = "auto_high_ai_verified"` (distinct from deterministic `auto_high`).
  - Layer 1 diplomatic text is NEVER mutated.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter, extract_json_object
from rediscover.ocr.postcorr import PostCorrResult, PostCorrSpan


def crop_span_image_b64(
    image_path: str | Path,
    bbox: list[int] | None,
    pad_x: int = 80,
    pad_y: int = 24,
    max_width: int = 640,
) -> str | None:
    """Crop the manuscript region around `bbox` with context padding as base64 JPEG data URL."""
    if not image_path or not bbox or len(bbox) != 4:
        return None
    p = Path(image_path)
    if not p.exists():
        return None
    try:
        from PIL import Image

        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            x0, y0, x1, y1 = [int(v) for v in bbox]
            cx0 = max(0, x0 - pad_x)
            cy0 = max(0, y0 - pad_y)
            cx1 = min(w, x1 + pad_x)
            cy1 = min(h, y1 + pad_y)
            if cx1 <= cx0 + 4 or cy1 <= cy0 + 4:
                return None
            crop = im.crop((cx0, cy0, cx1, cy1))
            if crop.width > max_width:
                nh = max(24, int(crop.height * (max_width / crop.width)))
                crop = crop.resize((max_width, nh))
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=88)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def build_closed_set_prompt(
    span: PostCorrSpan,
    line_text: str,
    prev_line: str = "",
    next_line: str = "",
    language: str = "",
    has_image: bool = False,
) -> tuple[str, str]:
    """Build strict closed-set multiple-choice `(system_prompt, user_prompt)`."""
    sys_prompt = (
        "You are a conservative historical paleographer and philologist auditing a single "
        "uncertain HTR/OCR token. You MUST choose strictly from the numbered options below "
        "(keep the original diplomatic reading, select one candidate, or abstain). "
        "NEVER invent a new word or silently modernize authentic archaic spelling or proper names. "
        'Reply ONLY as compact JSON: {"choice": "keep|cand_1|cand_2|cand_3|abstain", '
        '"confidence": 0.0, "reason": "short justification <= 20 words"}.'
    )
    opts_lines = [f"- keep: `{span.original}` (diplomatic HTR original; mean_char_conf={span.mean_char_conf})"]
    for idx, c in enumerate(span.candidates[:3], 1):
        opts_lines.append(
            f"- cand_{idx}: `{c.text}` (action={c.action}, p={c.probability:.2f}, ops={','.join(c.ops)}, freq={c.corpus_freq})"
        )
    opts_lines.append("- abstain: insufficient evidence to decide safely")

    ctx_parts = []
    if prev_line.strip():
        ctx_parts.append(f"Prev line: {prev_line.strip()}")
    ctx_parts.append(f"Target line: {line_text.strip()}")
    if next_line.strip():
        ctx_parts.append(f"Next line: {next_line.strip()}")

    vision_note = (
        "Inspect the attached handwriting crop carefully (centered on the target word) alongside the context.\n"
        if has_image
        else "No image crop is attached; judge strictly from philological context and paleographic plausibility.\n"
    )
    usr_prompt = (
        f"Language/Script: {language or span.routed_profile}\n"
        f"Target token: `{span.original}`\n"
        f"{vision_note}"
        + "\n".join(ctx_parts)
        + "\n\nAllowed choices (pick exactly one):\n"
        + "\n".join(opts_lines)
    )
    return sys_prompt, usr_prompt


def resolve_tier_b_spans(
    result: PostCorrResult,
    router: LLMRouter | None = None,
    lemonade_url: str = DEFAULT_LEMONADE_URL,
    model: str | None = None,
    use_vision_crops: bool = True,
    max_spans: int = 20,
    min_ai_confidence: float = 0.85,
    include_abbrev: bool = False,
) -> dict[str, Any]:
    """Run closed-set local VLM/LLM tie-breaking on Tier-B spans of `result` in place."""
    llm = router or LLMRouter(lemonade_url=lemonade_url, timeout=90.0)
    lines = result.diplomatic_text.splitlines()

    targets = [
        sp
        for sp in result.spans
        if sp.tier == "proposed" and sp.candidates and (include_abbrev or sp.action != "abbrev")
    ][:max_spans]

    summary = {
        "evaluated": 0,
        "promoted_ai_verified": 0,
        "kept_original": 0,
        "abstained": 0,
        "errors": 0,
        "vision_crops_used": 0,
        "model_used": "",
    }

    for sp in targets:
        line_txt = lines[sp.line_idx] if 0 <= sp.line_idx < len(lines) else sp.original
        prev_txt = lines[sp.line_idx - 1] if sp.line_idx > 0 else ""
        next_txt = lines[sp.line_idx + 1] if sp.line_idx + 1 < len(lines) else ""

        img_b64 = (
            crop_span_image_b64(sp.page_image_path, sp.bbox)
            if (use_vision_crops and sp.page_image_path and sp.bbox)
            else None
        )
        sys_p, usr_p = build_closed_set_prompt(
            sp,
            line_text=line_txt,
            prev_line=prev_txt,
            next_line=next_txt,
            language=result.language or sp.routed_profile,
            has_image=bool(img_b64),
        )
        if img_b64:
            summary["vision_crops_used"] += 1
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": sys_p},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": usr_p},
                        {"type": "image_url", "image_url": {"url": img_b64}},
                    ],
                },
            ]
            role = "vision"
        else:
            messages = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
            ]
            role = "triage"

        try:
            raw_out, chosen_model = llm.chat_messages(
                messages=messages,
                model=model,
                role=role,
                temperature=0.05,
                max_tokens=220,
                json_mode=True,
                disable_thinking=True,
                stream=False,
            )
            summary["model_used"] = chosen_model
            parsed = extract_json_object(raw_out)
            choice = str(parsed.get("choice", "abstain")).strip().lower()
            ai_conf = float(parsed.get("confidence", 0.0) or 0.0)
            ai_reason = str(parsed.get("reason", "") or "").strip()[:200]

            sp.tiebreaker_model = chosen_model
            sp.tiebreaker_verdict = f"{choice} ({ai_conf:.2f})"
            sp.tiebreaker_reason = ai_reason
            summary["evaluated"] += 1

            if choice in {"cand_1", "cand_2", "cand_3"} and ai_conf >= min_ai_confidence:
                idx = int(choice.split("_")[1]) - 1
                if 0 <= idx < len(sp.candidates):
                    picked = sp.candidates[idx]
                    if idx != 0:
                        sp.candidates.pop(idx)
                        sp.candidates.insert(0, picked)
                    sp.best_text = picked.text
                    sp.action = picked.action
                    sp.tier = "auto_high_ai_verified"
                    sp.human_verified = False
                    summary["promoted_ai_verified"] += 1
                else:
                    summary["abstained"] += 1
            elif choice == "keep" and ai_conf >= 0.70:
                sp.tier = "abstain"
                summary["kept_original"] += 1
            else:
                summary["abstained"] += 1
        except Exception as exc:
            sp.tiebreaker_verdict = f"error: {type(exc).__name__}"
            summary["errors"] += 1

    result.rebuild_reading_text()
    result.stats["tiebreaker"] = summary
    return summary
