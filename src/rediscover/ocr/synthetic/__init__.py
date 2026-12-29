"""Phase 5.3d Synthetic Physical-Damage & Ink-Degradation Engine for existing historical manuscripts."""

from rediscover.ocr.synthetic.asset_bank import AssetBank, build_asset_bank, collect_eval_quarantine_stems
from rediscover.ocr.synthetic.bleedthrough_dense import (
    DenseBleedthroughPage,
    PackedLineGT,
    extract_clean_ink_density,
    generate_dense_bleedthrough_dataset,
    snap_y_to_paper_lines,
    synthesize_high_density_page,
)
from rediscover.ocr.synthetic.operators_substrate import NOTEBOOK_PAPER_STYLES
from rediscover.ocr.synthetic.decompose import DocumentLayers, compose_document, decompose_document
from rediscover.ocr.synthetic.glyph_masks import GLYPH_MASK_FAMILIES, sample_glyph_tear_mask
from rediscover.ocr.synthetic.gt_trimmer import (
    CharSlot,
    LineZones,
    SurvivingSegment,
    TrimmedLineAudit,
    detect_rtl,
    estimate_line_zones,
    trim_line_for_survival_mask,
    write_trimmed_xml,
)
from rediscover.ocr.synthetic.operators_strike import LIGHT_STRIKE_STYLES, STRIKE_STYLES, apply_strikethroughs
from rediscover.ocr.synthetic.operators_tears import TearEvent, TearLine, apply_structural_tears, build_tear_lines
from rediscover.ocr.synthetic.pipeline import (
    DegradedPageResult,
    degrade_glyph_crop,
    degrade_line,
    degrade_page,
    render_qc_comparison,
)
from rediscover.ocr.synthetic.presets import (
    ALL_TEAR_FAMILIES,
    DOMAIN_PRESETS,
    TEXT_AWARE_TEAR_FAMILIES,
    DomainPreset,
    TearProfile,
    get_preset,
)
from rediscover.ocr.synthetic.rubric_apothecary import (
    APOTHECARY_SYMBOLS,
    build_kanzlei_rubric_apothecary_dataset,
    synthesize_apothecary_formula_line,
    synthesize_rubric_heading_line,
    synthesize_rubric_initial_line,
)
from rediscover.ocr.synthetic.xml_warp import ParsedAnnotation, load_xml_annotation, warp_and_save_xml

__all__ = [
    "ALL_TEAR_FAMILIES",
    "AssetBank",
    "DOMAIN_PRESETS",
    "DegradedPageResult",
    "DocumentLayers",
    "DomainPreset",
    "GLYPH_MASK_FAMILIES",
    "LIGHT_STRIKE_STYLES",
    "LineZones",
    "ParsedAnnotation",
    "STRIKE_STYLES",
    "TEXT_AWARE_TEAR_FAMILIES",
    "TearEvent",
    "TearLine",
    "TearProfile",
    "apply_strikethroughs",
    "apply_structural_tears",
    "build_asset_bank",
    "build_tear_lines",
    "collect_eval_quarantine_stems",
    "compose_document",
    "decompose_document",
    "degrade_glyph_crop",
    "degrade_line",
    "degrade_page",
    "estimate_line_zones",
    "get_preset",
    "load_xml_annotation",
    "render_qc_comparison",
    "sample_glyph_tear_mask",
    "warp_and_save_xml",
]
