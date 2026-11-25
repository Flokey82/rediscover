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
4. Use `[?]` ONLY for physical holes, torn-away parchment, or completely destroyed ink — NEVER replace entire readable or partially readable cursive lines with `[?]`. Give your best-effort diplomatic reading of faded or cursive letters!
5. Estimate overall page legibility honestly from 0.0 (completely unreadable) to 1.0 (crisp, clean text).
6. Also provide a brief best-effort English translation of whatever words or phrases you were able to read.

Return ONLY a valid JSON object:
{
  "confidence": 0.65,
  "damaged": false,
  "damage_notes": "brief note on stains, bleed-through, faded ink, or 'none'",
  "lines": [
    "line 1 literal transcription in original script",
    "line 2 literal transcription in original script"
  ],
  "english_translation": "Best-effort English translation of the legible text (or empty string if nothing could be read)."
}"""


def _has_repetition_loop(text: str) -> bool:
    """Detect runaway VLM repetition loops (e.g. a 10-60 char chunk repeated 4+ times at the tail)."""
    if len(text) < 120:
        return False
    tail = text[-320:]
    return bool(re.search(r"(.{8,65}?)\1{3,}", tail))


def _collapse_line_repetition(line: str) -> str:
    """Trim runaway repeated phrases inside a single VLM-generated line."""
    return re.sub(r"(.{8,65}?)\1{2,}", r"\1 …", line).strip()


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


def transcribe_page_lemonade(
    image_path: Path,
    page_num: int,
    router: LLMRouter | None = None,
    model: str | None = None,
    language_hint: str = "premodern Arabic manuscript",
) -> OcrPage:
    """Run local diplomatic VLM transcription on a manuscript folio via Lemonade Server."""
    rt = router or LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
    chosen_model = rt.pick_best_model(role="vision", requested=model)
    data_uri = _encode_image_data_uri(image_path)

    payload = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": DIPLOMATIC_OCR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Perform a literal diplomatic transcription of this {language_hint} page. "
                            "Do NOT normalize unfamiliar words. Return ONLY the JSON object."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ],
        "temperature": 0.15,
        "frequency_penalty": 0.35,
        "presence_penalty": 0.1,
        "max_tokens": 1800,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }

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
                    import json as _json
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

    content = "".join(content_parts)
    try:
        parsed = extract_json_object(content)
    except ValueError:
        parsed = _salvage_truncated_ocr_json(content)
    raw_lines = [_collapse_line_repetition(str(ln)) for ln in (parsed.get("lines") or []) if str(ln).strip()]
    conf = float(parsed.get("confidence", 0.75))
    damaged = bool(parsed.get("damaged", False)) or loop_aborted
    notes = str(parsed.get("damage_notes", ""))
    if loop_aborted and "repetition" not in notes.lower():
        notes = (notes + " " if notes else "") + "[Stopped VLM repetition loop early]"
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


LINE_STRIP_REFINE_PROMPT = """You are a paleographic diplomatic transcriber of historical medieval Arabic manuscripts (Naskh, Maghrebi, etc.).

CRITICAL RULES:
1. Read ONLY the visible handwritten ink in the cropped manuscript image carefully, line by line from top to bottom.
2. NEVER modernize, simplify, or erase rare pharmacological, botanical, Greek, Syriac, or Persian drug names (e.g., السقمونيا، الإهليلج، الأفتيمون، القيروطي، البرنجاسف، جندبيدستر، الفربيون، الحلتيت، السكنجبين، البابونج).
3. Transcribe every line faithfully from right to left in clean standard Arabic script (without English commentary).
4. Return ONLY valid JSON with the transcribed lines in top-to-bottom order:
{
  "lines": [
    "line 1",
    "line 2"
  ]
}"""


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
                    f"Transcribe all {len(batch)} handwritten Arabic lines visible in this cropped {language_hint} image, "
                    f"from top to bottom. Preserve every medical and botanical term literally. Return ONLY JSON."
                )
                if include_kraken_draft:
                    user_prompt += f"\n\nRough Kraken draft (for line alignment only):\n{draft_block}"
                payload = {
                    "model": chosen_model,
                    "messages": [
                        {"role": "system", "content": LINE_STRIP_REFINE_PROMPT},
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
