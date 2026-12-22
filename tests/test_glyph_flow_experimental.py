"""Tests for [EXPERIMENTAL] GlyphFlow 64x64 Conditional Flow-Matching Glyph Generator."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from rediscover.ocr.synth_lab.allograph_font import AllographGlyph
from rediscover.ocr.synth_lab.glyph_flow_experimental import (
    CANON_BASELINE_Y,
    CANON_SIZE,
    GlyphFlowConfig,
    GlyphFlowOnnxSession,
    extract_glyph_from_canon_64,
    place_allograph_in_canon_64,
    render_glyphflow_smoke_qc_sheet,
)


def test_canon_64_roundtrip_preserves_baseline_and_ink() -> None:
    # Synthetic letter 'b' with ascender & baseline at y=34
    alpha = np.zeros((40, 26), dtype=np.uint8)
    cv2.rectangle(alpha, (4, 4), (9, 34), 235, -1)
    cv2.circle(alpha, (15, 26), 8, 230, 3)
    g = AllographGlyph(
        char="b",
        alpha=alpha,
        baseline_y=34.0,
        advance_px=26.0,
        origin_id="test_scribe",
        script="latin",
        source_stem="s0",
        line_id="l0",
        confidence=0.9,
        is_rtl=False,
        quality_score=0.9,
    )

    c64 = place_allograph_in_canon_64(g, bank_core_xheight=20.0)
    assert c64.shape == (CANON_SIZE, CANON_SIZE)
    assert c64.dtype == np.uint8
    ys = np.nonzero(c64 >= 30)[0]
    assert ys.size >= 40
    # Bottom of ink should sit very close to CANON_BASELINE_Y (48)
    assert abs(float(ys.max()) - CANON_BASELINE_Y) <= 4.0

    crop, bl_out = extract_glyph_from_canon_64(c64, "b", bank_core_xheight=20.0)
    assert crop.shape[0] >= 20 and crop.shape[1] >= 12
    assert 0.5 * crop.shape[0] <= bl_out <= crop.shape[0]


def test_glyphflow_smoke_qc_sheet_renders_clean_bgr() -> None:
    dummy = np.zeros((CANON_SIZE, CANON_SIZE), dtype=np.uint8)
    cv2.putText(dummy, "B", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 240, 3)
    rows = [
        {
            "label": "Test 'B'",
            "sublabel": "experimental | 120ms",
            "styles": [dummy, dummy, dummy, dummy],
            "content": dummy,
            "gen1": dummy,
            "gen2": dummy,
            "gt": None,
        }
    ]
    sheet = render_glyphflow_smoke_qc_sheet(rows)
    assert sheet.ndim == 3 and sheet.shape[2] == 3
    assert sheet.shape[0] >= 120 and sheet.shape[1] >= 600


def test_glyphflow_onnx_session_if_smoke_model_present() -> None:
    onnx_p = Path("data/eval/synth_glyphflow_smoke/glyphflow_smoke.onnx")
    if not onnx_p.exists():
        return
    sess = GlyphFlowOnnxSession(
        onnx_p,
        config=GlyphFlowConfig(steps=6, guidance_scale=1.0),
        intra_op_threads=2,
    )
    cnt = np.zeros((CANON_SIZE, CANON_SIZE), dtype=np.uint8)
    cv2.putText(cnt, "B", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 240, 3)
    out, ms = sess.sample_64(cnt, [cnt] * 6, seed=7)
    assert out.shape == (CANON_SIZE, CANON_SIZE)
    assert out.dtype == np.uint8
    assert ms > 0.0
    assert int(np.sum(out >= 40)) >= 20
