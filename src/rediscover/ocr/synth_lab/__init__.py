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
  4. `multi_orient_composer`: Wave 7 Multi-Orientation, Multi-Origin & Curved-Line Synthetic Page
     Composer (analytic arc/wave/perspective `cv2.remap` warping, seamless ink-only parchment
     transfer, multi-origin & multi-script mixing, Kraken `blla_wave4_archival --resize fail`
     PAGE-XML 2019, rich `.meta.json` sidecars, and color-coded QC overlays).
"""

from rediscover.ocr.synth_lab.allograph_font import (
    BLEND_MODES,
    RTL_SCRIPTS,
    AllographBank,
    AllographGlyph,
    ScriptConsensusPrior,
    audit_bank_glyph_integrity,
    blend_allograph_banks,
    build_bank_similarity_matrix,
    build_script_consensus_prior,
    char_width_prior,
    combine_licenses,
    compare_allograph_banks,
    harvest_allograph_bank,
    harvest_from_char_boxes,
    is_license_commercial_safe,
    is_rtl_script,
    readable_char_label,
    render_allograph_contact_sheet,
    render_living_font_line,
    render_living_font_lines,
    render_similarity_and_blend_sheet,
    resolve_corpus_license,
    strip_combining_marks,
    trim_glyphs_via_consensus_mask,
)
from rediscover.ocr.synth_lab.archival_defects import (
    ARCHIVAL_DEFECT_FAMILIES,
    ARCHIVAL_DEFECT_PROFILES,
    apply_3d_normal_lighting_and_curl,
    apply_conservation_artifacts,
    apply_iron_gall_pinholes,
    apply_microfilm_artifacts,
    apply_nontext_manuscript_elements,
    apply_palimpsest_undertext,
    apply_quill_dynamics_and_feathering,
)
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
from rediscover.ocr.synth_lab.multi_orient_composer import (
    INK_STYLES,
    MULTI_ORIENT_RECIPES,
    SUBSTRATE_KINDS,
    WARP_KINDS,
    IsolatedLine,
    PlacedLine,
    WarpedLine,
    compose_multi_orient_page,
    composite_warped_line,
    draw_multi_orient_qc_overlay,
    extract_ink_layer,
    generate_multi_orient_dataset,
    load_eval_exclude_stems,
    load_isolated_line_bank,
    make_synthetic_isolated_line,
    warp_line_with_baseline,
    write_kraken_blla_pagexml,
)
from rediscover.ocr.synth_lab.substrate_survey import (
    FRAMING_MODES,
    MATERIAL_TO_COMPOSER_SUBSTRATE,
    SUBSTRATE_MATERIALS,
    analyze_document_substrate,
    build_substrate_atlas_contact_sheet,
    classify_substrate_material,
    discover_survey_corpora,
    harvest_substrate_library,
    load_script_substrate_profile,
    render_substrate_survey_markdown,
    run_substrate_survey,
)
from rediscover.ocr.synth_lab.weight_optimizer import (
    optimize_preset_weights,
    render_optimizer_markdown,
)

__all__ = [
    "ARCHIVAL_DEFECT_FAMILIES",
    "ARCHIVAL_DEFECT_PROFILES",
    "BLEND_MODES",
    "FRAMING_MODES",
    "INK_STYLES",
    "LAYOUT_TEMPLATES",
    "MATERIAL_TO_COMPOSER_SUBSTRATE",
    "MULTI_ORIENT_RECIPES",
    "RTL_SCRIPTS",
    "SUBSTRATE_KINDS",
    "SUBSTRATE_MATERIALS",
    "WARP_KINDS",
    "AllographBank",
    "AllographGlyph",
    "IsolatedLine",
    "PlacedLine",
    "ScriptConsensusPrior",
    "WarpedLine",
    "analyze_document_substrate",
    "apply_3d_normal_lighting_and_curl",
    "apply_conservation_artifacts",
    "apply_iron_gall_pinholes",
    "apply_microfilm_artifacts",
    "apply_nontext_manuscript_elements",
    "apply_palimpsest_undertext",
    "apply_quill_dynamics_and_feathering",
    "audit_bank_glyph_integrity",
    "blend_allograph_banks",
    "build_bank_similarity_matrix",
    "build_script_consensus_prior",
    "build_substrate_atlas_contact_sheet",
    "calibrate_real_vs_synthetic",
    "char_width_prior",
    "classify_substrate_material",
    "combine_licenses",
    "compare_allograph_banks",
    "compose_multi_orient_page",
    "composite_warped_line",
    "discover_survey_corpora",
    "draw_multi_orient_qc_overlay",
    "extract_image_realism_metrics",
    "extract_ink_layer",
    "generate_layout_synthetic_set",
    "generate_multi_orient_dataset",
    "harvest_allograph_bank",
    "harvest_from_char_boxes",
    "harvest_substrate_library",
    "is_license_commercial_safe",
    "is_rtl_script",
    "load_eval_exclude_stems",
    "load_isolated_line_bank",
    "load_script_substrate_profile",
    "make_synthetic_isolated_line",
    "optimize_preset_weights",
    "readable_char_label",
    "render_allograph_contact_sheet",
    "render_calibration_markdown",
    "render_living_font_line",
    "render_living_font_lines",
    "render_optimizer_markdown",
    "render_similarity_and_blend_sheet",
    "render_substrate_survey_markdown",
    "resolve_corpus_license",
    "run_substrate_survey",
    "strip_combining_marks",
    "synthesize_layout_page",
    "trim_glyphs_via_consensus_mask",
    "warp_line_with_baseline",
    "write_kraken_blla_pagexml",
]
