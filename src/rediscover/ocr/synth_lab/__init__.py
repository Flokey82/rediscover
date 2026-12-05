"""Next-Wave Synthetic Data Lab (Standalone Diagnostic & Multi-Zone Layout Suite).

100% decoupled from `rediscover.ocr.synthetic` so it can be developed, run, and tested
safely alongside active Wave 3 Kraken training:
  1. `calibrator`: Real-vs-Synthetic Realism Calibrator (luminance, contrast, Lab chromaticity,
     stroke width, Laplacian sharpness, background texture, Wasserstein-1 drift + tuning hints).
  2. `weight_optimizer`: Error-Driven Defect Weight Optimizer (ingests real OCR failure telemetry
     from `ocr_needs_investigation.jsonl` and `chaos_and_missed_ink_audit.json` to derive
     safe, bounded Wave 4 preset overrides).
  3. `layout_synth`: Multi-Zone Layout & Segmentation Synthetic Generator (marginalia, rotated
     glosses, 2-column bilingual spreads, interlinear glosses, ruled ledger tables, CUDL blue mats
     with stitching, and JTS graph-paper grids with exact PAGE-XML 2019 regions & baselines).
"""

from rediscover.ocr.synth_lab.calibrator import (
    calibrate_real_vs_synthetic,
    extract_image_realism_metrics,
    render_calibration_markdown,
)
from rediscover.ocr.synth_lab.layout_synth import (
    LAYOUT_TEMPLATES,
    generate_layout_synthetic_set,
    synthesize_layout_page,
)
from rediscover.ocr.synth_lab.weight_optimizer import (
    optimize_preset_weights,
    render_optimizer_markdown,
)

__all__ = [
    "LAYOUT_TEMPLATES",
    "calibrate_real_vs_synthetic",
    "extract_image_realism_metrics",
    "generate_layout_synthetic_set",
    "optimize_preset_weights",
    "render_calibration_markdown",
    "render_optimizer_markdown",
    "synthesize_layout_page",
]
