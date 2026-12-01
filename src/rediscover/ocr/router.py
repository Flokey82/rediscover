"""Hybrid OCR Router: Local First (Lemonade Vision or WSL2 Kraken) -> Gemini Vision for damaged pages."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.ocr.adapters.gemini_vision import transcribe_page_gemini
from rediscover.ocr.adapters.kraken_wsl import transcribe_page_kraken_wsl
from rediscover.ocr.adapters.lemonade_vision import (
    refine_kraken_page_with_lemonade,
    rescue_transcribe_page_lemonade,
    transcribe_page_lemonade,
)
from rediscover.ocr.schema import OcrDocument, OcrPage

ILLEGIBLE_RE = re.compile(r"\[\?\]|□|\ufffd")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


def evaluate_page_damage(
    page: OcrPage,
    confidence_threshold: float = 0.72,
    max_illegible_ratio: float = 0.05,
    min_chars: int = 25,
) -> tuple[bool, float, str]:
    """Objectively decide whether a locally OCR'd page is damaged and needs Gemini escalation."""
    tokens = page.text.split()
    n_toks = max(1, len(tokens))
    illegible_hits = len(ILLEGIBLE_RE.findall(page.text))
    illegible_ratio = round(illegible_hits / n_toks, 4)
    page.illegible_ratio = illegible_ratio

    reasons: list[str] = []
    if page.damaged_flag:
        reasons.append("model_flagged_damaged")
    if page.confidence < confidence_threshold:
        reasons.append(f"low_confidence({page.confidence:.2f}<{confidence_threshold:.2f})")
    if illegible_ratio >= max_illegible_ratio:
        reasons.append(f"high_illegible_ratio({illegible_ratio:.2%})")
    if len(page.text.strip()) < min_chars:
        reasons.append(f"low_text_yield({len(page.text.strip())} chars)")

    needs_escalation = len(reasons) > 0
    return needs_escalation, illegible_ratio, ", ".join(reasons)


def crop_image_bbox(image_path: Path | str, bbox: list[int], pad: int = 12) -> bytes | None:
    """Crop [x0, y0, x1, y1] from a manuscript scan and return PNG bytes (requires Pillow)."""
    try:
        from PIL import Image  # optional dependency
    except ImportError:
        return None
    img_path = Path(image_path)
    if not img_path.exists() or not bbox or len(bbox) != 4:
        return None
    with Image.open(img_path) as im:
        w, h = im.size
        x0 = max(0, int(bbox[0]) - pad)
        y0 = max(0, int(bbox[1]) - pad)
        x1 = min(w, int(bbox[2]) + pad)
        y1 = min(h, int(bbox[3]) + pad)
        if x1 <= x0 or y1 <= y0:
            return None
        crop = im.crop((x0, y0, x1, y1))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        return buf.getvalue()


def render_folio_with_highlight(
    image_path: Path | str,
    bbox: list[int] | None = None,
    max_width: int = 1400,
) -> bytes | None:
    """Render full manuscript folio scan with a glowing highlight box around the occurrence bbox."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    img_path = Path(image_path)
    if not img_path.exists():
        return None
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = 1.0
        if w > max_width:
            scale = max_width / float(w)
            rgb = rgb.resize((max_width, int(h * scale)))
        if bbox and len(bbox) == 4:
            draw = ImageDraw.Draw(rgb)
            x0 = max(0, int(bbox[0] * scale) - 6)
            y0 = max(0, int(bbox[1] * scale) - 6)
            x1 = min(rgb.width - 1, int(bbox[2] * scale) + 6)
            y1 = min(rgb.height - 1, int(bbox[3] * scale) + 6)
            for offset in range(4):
                draw.rectangle(
                    [x0 - offset, y0 - offset, x1 + offset, y1 + offset],
                    outline=(240, 136, 62),
                )
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return buf.getvalue()


class HybridOcrRouter:
    """Routes manuscript folios through local HTR/VLM first and escalates ONLY damaged pages to Gemini."""

    def __init__(
        self,
        local_engine: str = "lemonade_vlm",  # lemonade_vlm | kraken_wsl
        lemonade_url: str = DEFAULT_LEMONADE_URL,
        lemonade_model: str | None = None,
        kraken_model: str | None = None,
        wsl_distro: str | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str = "gemini-2.5-flash",
        confidence_threshold: float = 0.72,
        max_illegible_ratio: float = 0.05,
        allow_gemini_escalation: bool = True,
        preprocess_mode: str = "auto",  # raw | auto | crop_deskew | bg_div_L_clahe | bg_div_red_clahe | bilateral_unsharp | sauvola_soft
        script_hint: str = "arabic",
    ) -> None:
        self.local_engine = local_engine
        self.router = LLMRouter(lemonade_url=lemonade_url, gemini_api_key=gemini_api_key)
        self.lemonade_model = lemonade_model
        self.kraken_model = kraken_model
        self.wsl_distro = wsl_distro
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
        self.gemini_model = gemini_model
        self.confidence_threshold = confidence_threshold
        self.max_illegible_ratio = max_illegible_ratio
        self.allow_gemini_escalation = allow_gemini_escalation
        self.preprocess_mode = preprocess_mode
        self.script_hint = script_hint

    def process_page(
        self,
        image_path: Path,
        page_num: int,
        language_hint: str = "premodern Arabic manuscript",
        metadata_hint: dict[str, Any] | None = None,
        auto_rotate: bool = True,
    ) -> OcrPage:
        # 1. Local first pass (with optional manuscript preprocessing / multi-variant best-pass selection)
        if self.local_engine in {"kraken_wsl", "kraken_vlm_hybrid"}:
            if not self.kraken_model:
                raise ValueError("kraken_model path is required when using Kraken")
            inferred_script = (
                "hebrew"
                if any(k in f"{language_hint} {self.kraken_model}".lower() for k in ("hebrew", "judaeo", "judeo", "biblia", "sephardi"))
                else self.script_hint
            )
            if self.preprocess_mode == "escalate":
                from rediscover.ocr.escalation import escalate_ocr_page
                from rediscover.ocr.schema import OcrLine

                preset_id = None
                from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS

                for k_id, info in KRAKEN_MODELS.items():
                    if info["path"] == self.kraken_model:
                        preset_id = k_id
                        break
                esc = escalate_ocr_page(
                    image_path=image_path,
                    script=inferred_script,
                    kraken_preset=preset_id,
                    rtl=True,
                )
                plain_lines = [ln for b in esc["blocks"] for ln in (b.get("text") or "").splitlines() if ln.strip()]
                local_page = OcrPage(
                    page_num=page_num,
                    image_path=str(image_path.resolve()),
                    text="\n".join(plain_lines),
                    engine=esc["engine"],
                    model_used=esc["model_used"],
                    confidence=esc["mean_confidence"],
                    damaged_flag=bool(esc["needs_investigation"]),
                    damage_notes=esc["yelp"] or f"[escalate:{esc['highest_stage']}, lex3={esc['total_lex3']}]",
                    lines=[OcrLine(text=ln, confidence=esc["mean_confidence"]) for ln in plain_lines],
                )
            elif self.preprocess_mode == "auto":
                from rediscover.ocr.preprocess import run_best_preprocessed_ocr

                local_page, _meta = run_best_preprocessed_ocr(
                    image_path=image_path,
                    transcribe_fn=lambda p: transcribe_page_kraken_wsl(
                        image_path=p,
                        page_num=page_num,
                        model_path=self.kraken_model,  # type: ignore[arg-type]
                        distro=self.wsl_distro,
                    ),
                    script=inferred_script,
                )
            elif self.preprocess_mode and self.preprocess_mode != "raw":
                import tempfile
                from rediscover.ocr.preprocess import apply_preprocess_recipe, project_page_bboxes_to_original

                with tempfile.TemporaryDirectory() as td:
                    prep = apply_preprocess_recipe(image_path, Path(td) / "prep.png", recipe=self.preprocess_mode)
                    local_page = transcribe_page_kraken_wsl(
                        image_path=prep.image_path,
                        page_num=page_num,
                        model_path=self.kraken_model,
                        distro=self.wsl_distro,
                    )
                    project_page_bboxes_to_original(local_page, prep, original_image_path=image_path)
            else:
                local_page = transcribe_page_kraken_wsl(
                    image_path=image_path,
                    page_num=page_num,
                    model_path=self.kraken_model,
                    distro=self.wsl_distro,
                )
            if self.local_engine == "kraken_vlm_hybrid":
                local_page = refine_kraken_page_with_lemonade(
                    kraken_page=local_page,
                    router=self.router,
                    model=self.lemonade_model,
                    language_hint=language_hint,
                )
        else:
            if self.preprocess_mode == "auto":
                local_page, _rmeta = rescue_transcribe_page_lemonade(
                    image_path=image_path,
                    page_num=page_num,
                    router=self.router,
                    model=self.lemonade_model,
                    language_hint=language_hint,
                    metadata_hint=metadata_hint,
                    auto_rotate=auto_rotate,
                    dual_view=True,
                    allow_tiled_escalation=True,
                )
            else:
                local_page = transcribe_page_lemonade(
                    image_path=image_path,
                    page_num=page_num,
                    router=self.router,
                    model=self.lemonade_model,
                    language_hint=language_hint,
                    preprocess_recipe=self.preprocess_mode or "raw",
                    dual_view=(self.preprocess_mode != "raw"),
                    auto_rotate=auto_rotate and (self.preprocess_mode != "raw"),
                    metadata_hint=metadata_hint,
                )

        # 2. Objective damage & confidence gate
        needs_esc, _, reason = evaluate_page_damage(
            local_page,
            confidence_threshold=self.confidence_threshold,
            max_illegible_ratio=self.max_illegible_ratio,
        )
        if not needs_esc:
            return local_page

        local_page.damaged_flag = True
        local_page.damage_notes = f"{local_page.damage_notes} [{reason}]".strip()

        # 3. Escalate ONLY damaged/low-confidence pages to Gemini Vision
        if self.allow_gemini_escalation and self.gemini_api_key:
            escalated = transcribe_page_gemini(
                image_path=image_path,
                page_num=page_num,
                api_key=self.gemini_api_key,
                model=self.gemini_model,
                language_hint=language_hint,
                local_draft=local_page.text,
            )
            # Preserve Kraken bounding boxes if local engine was Kraken
            if local_page.lines and any(ln.bbox for ln in local_page.lines) and not any(
                ln.bbox for ln in escalated.lines
            ):
                for idx, ln in enumerate(escalated.lines):
                    if idx < len(local_page.lines):
                        ln.bbox = local_page.lines[idx].bbox
            return escalated

        local_page.needs_gemini_escalation = True
        return local_page

    def process_folder(
        self,
        images_dir: Path,
        doc_id: str,
        title: str,
        author: str = "",
        date_ah: int | None = None,
        region: str = "",
        domain: str = "arabic_premodern",
        language_hint: str = "premodern Arabic manuscript",
        output_json: Path | None = None,
    ) -> OcrDocument:
        images = sorted(
            p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        pages: list[OcrPage] = []
        for idx, img in enumerate(images, 1):
            pages.append(self.process_page(img, page_num=idx, language_hint=language_hint))

        doc = OcrDocument(
            doc_id=doc_id,
            title=title,
            author=author,
            date_ah=date_ah,
            region=region,
            domain=domain,
            pages=pages,
        )
        if output_json:
            doc.save(output_json)
        return doc
