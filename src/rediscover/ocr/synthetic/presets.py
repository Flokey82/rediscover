"""Domain-specific synthetic degradation presets calibrated to Rediscover's 34-folio empirical audit."""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Phase 5.3e Tear morphology families (see `operators_tears.py`)
# ---------------------------------------------------------------------------
TEXT_AWARE_TEAR_FAMILIES: tuple[str, ...] = ("shave_top", "shave_bottom", "split_gap", "line_start_end")
LEAF_TEAR_FAMILIES: tuple[str, ...] = (
    "edge_partial",
    "corner",
    "diagonal",
    "vertical_split",
    "knife_trim",
    "crumbled_edge",
    "fold_split",
    "charred_edge",
    "ply_peel",
)
INTERIOR_TEAR_FAMILIES: tuple[str, ...] = ("wormholes", "worm_gallery", "sewn_repair")
ALL_TEAR_FAMILIES: tuple[str, ...] = TEXT_AWARE_TEAR_FAMILIES + LEAF_TEAR_FAMILIES + INTERIOR_TEAR_FAMILIES


@dataclass(frozen=True)
class TearProfile:
    """Per-domain weighting of physical tear families + event count / depth / repair settings."""

    weights: tuple[tuple[str, float], ...] = (
        ("edge_partial", 1.0),
        ("corner", 0.8),
        ("diagonal", 0.5),
        ("vertical_split", 0.4),
        ("wormholes", 1.0),
        ("worm_gallery", 0.3),
        ("crumbled_edge", 0.3),
        ("shave_top", 0.5),
        ("shave_bottom", 0.5),
        ("line_start_end", 0.6),
        ("ply_peel", 0.5),
    )
    events_range: tuple[int, int] = (1, 2)
    depth_scale: float = 1.0
    tissue_repair_prob: float = 0.0

    def weight_map(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.weights if float(v) > 0.0}


GLYPH_TEAR_PROFILE = TearProfile(
    weights=(
        ("edge_partial", 1.0),
        ("corner", 0.7),
        ("diagonal", 0.7),
        ("vertical_split", 0.4),
        ("wormholes", 0.5),
        ("crumbled_edge", 0.3),
        ("ply_peel", 0.4),
    ),
    events_range=(1, 2),
)


@dataclass(frozen=True)
class DomainPreset:
    """Weighted probability and intensity profile for a manuscript domain."""

    name: str
    description: str
    # Tier-1 Ink operators
    washout_prob: float = 0.70
    washout_global_ret: tuple[float, float] = (0.55, 0.98)
    washout_local_min: float = 0.25
    washout_swipe_prob: float = 0.30
    erosion_prob: float = 0.35
    erosion_strength: float = 0.40
    iron_gall_halo_prob: float = 0.30
    rubrication_prob: float = 0.25
    rubrication_lines: tuple[int, int] = (1, 3)
    bleedthrough_prob: float = 0.60
    bleedthrough_opacity: tuple[float, float] = (0.09, 0.24)
    bleedthrough_tint: str | None = None

    # Tier-1 Substrate operators
    water_stain_prob: float = 0.60
    water_stain_count: tuple[int, int] = (1, 3)
    water_stain_strength: tuple[float, float] = (0.16, 0.48)
    oil_stain_prob: float = 0.15
    foxing_prob: float = 0.40
    browning_prob: float = 0.55
    browning_range: tuple[float, float] = (0.06, 0.30)
    edge_soiling: float = 0.22
    color_cast: str = "parchment_warm"
    fiber_prob: float = 0.25
    fiber_style: str = "laid"
    fiber_strength: float = 0.18

    # Coupled 2.5D Geometry
    cockling_prob: float = 0.70
    cockle_amp_px: tuple[float, float] = (2.5, 9.0)
    gutter_prob: float = 0.45
    gutter_depth: tuple[float, float] = (0.16, 0.36)
    water_warp_prob: float = 0.65
    fold_prob: float = 0.25
    fold_mode: str = "single"

    # Tier-1 Archival Capture, Mats, Stamps, Watermarks
    mat_prob: float = 0.35
    mat_styles: tuple[str, ...] = ("black_studio",)
    mat_rotation_deg: tuple[float, float] = (-3.0, 3.0)
    mat_add_ruler: bool = False
    mat_add_facing_edge: bool = False
    watermark_prob: float = 0.05
    stamp_prob: float = 0.12
    grayscale_prob: float = 0.05
    microfilm_prob: float = 0.02
    blur_prob: float = 0.30
    vignette_prob: float = 0.45
    jpeg_prob: float = 0.55

    # Tier-2 Structural Damage (only active when tier >= 2; strictly margin-safe in mode='htr'!)
    tears_holes_prob: float = 0.35
    outer_edge_tears: bool = True
    wormholes_range: tuple[int, int] = (1, 3)
    string_holes_prob: float = 0.0
    papyrus_delam_prob: float = 0.0
    table_ruling_prob: float = 0.08
    strikethrough_prob: float = 0.08
    tear_profile: TearProfile = TearProfile()
    extra_notes: tuple[str, ...] = field(default_factory=tuple)


DOMAIN_PRESETS: dict[str, DomainPreset] = {
    "genizah_fragment": DomainPreset(
        name="genizah_fragment",
        description="Cairo Genizah Hebrew/Judaeo-Arabic rag-paper fragments (CUDL/JTS mounts, browning, oil/water stains, tears, heavy washout)",
        washout_prob=0.82,
        washout_global_ret=(0.45, 0.95),
        washout_local_min=0.20,
        washout_swipe_prob=0.45,
        erosion_prob=0.45,
        erosion_strength=0.45,
        iron_gall_halo_prob=0.40,
        rubrication_prob=0.10,
        bleedthrough_prob=0.58,
        bleedthrough_opacity=(0.10, 0.26),
        bleedthrough_tint="warm_brown",
        water_stain_prob=0.78,
        water_stain_count=(1, 3),
        water_stain_strength=(0.22, 0.58),
        oil_stain_prob=0.30,
        foxing_prob=0.45,
        browning_prob=0.75,
        browning_range=(0.12, 0.46),
        edge_soiling=0.30,
        color_cast="amber",
        fiber_prob=0.25,
        fiber_style="laid",
        fiber_strength=0.14,
        cockling_prob=0.65,
        cockle_amp_px=(3.0, 10.0),
        gutter_prob=0.15,
        water_warp_prob=0.75,
        fold_prob=0.55,
        fold_mode="single",
        mat_prob=0.55,
        mat_styles=("cudl_blue", "jts_grid", "black_studio"),
        mat_rotation_deg=(-14.0, 14.0),
        mat_add_ruler=True,
        watermark_prob=0.04,
        stamp_prob=0.22,
        grayscale_prob=0.08,
        microfilm_prob=0.02,
        tears_holes_prob=0.75,
        outer_edge_tears=True,
        wormholes_range=(1, 5),
        strikethrough_prob=0.12,
        tear_profile=TearProfile(
            weights=(
                ("ply_peel", 0.9),
                ("crumbled_edge", 1.2),
                ("edge_partial", 1.0),
                ("line_start_end", 1.0),
                ("corner", 0.9),
                ("shave_top", 0.8),
                ("shave_bottom", 0.8),
                ("diagonal", 0.6),
                ("vertical_split", 0.6),
                ("wormholes", 0.8),
                ("split_gap", 0.4),
                ("worm_gallery", 0.3),
                ("charred_edge", 0.05),
            ),
            events_range=(1, 3),
            tissue_repair_prob=0.12,
        ),
    ),
    "arabic_codex_doc": DomainPreset(
        name="arabic_codex_doc",
        description="Arabic medical codices & documentary leaves (Wellcome red rubrics/rulings, gutter shadow, patchy damp stains)",
        washout_prob=0.55,
        washout_global_ret=(0.65, 1.0),
        washout_local_min=0.30,
        erosion_prob=0.25,
        iron_gall_halo_prob=0.30,
        rubrication_prob=0.55,
        rubrication_lines=(1, 4),
        bleedthrough_prob=0.55,
        bleedthrough_opacity=(0.08, 0.20),
        bleedthrough_tint="warm_brown",
        water_stain_prob=0.55,
        water_stain_strength=(0.14, 0.42),
        foxing_prob=0.45,
        browning_prob=0.45,
        browning_range=(0.05, 0.25),
        color_cast="parchment_warm",
        fiber_prob=0.35,
        fiber_style="laid",
        cockling_prob=0.65,
        gutter_prob=0.75,
        gutter_depth=(0.20, 0.40),
        fold_prob=0.15,
        mat_prob=0.35,
        mat_styles=("black_studio",),
        mat_rotation_deg=(-2.5, 2.5),
        mat_add_facing_edge=True,
        stamp_prob=0.10,
        tears_holes_prob=0.20,
        outer_edge_tears=False,
        wormholes_range=(1, 2),
        table_ruling_prob=0.38,
        strikethrough_prob=0.12,
        tear_profile=TearProfile(
            weights=(
                ("ply_peel", 0.4),
                ("wormholes", 1.0),
                ("worm_gallery", 1.0),
                ("corner", 0.8),
                ("fold_split", 0.4),
                ("edge_partial", 0.3),
                ("shave_bottom", 0.3),
                ("line_start_end", 0.3),
            ),
            events_range=(1, 2),
            tissue_repair_prob=0.10,
        ),
    ),
    "greek_byzantine": DomainPreset(
        name="greek_byzantine",
        description="Greek Byzantine codices (heavy bleed-through, foxing, faded red rubrics, facing fore-edges)",
        washout_prob=0.60,
        washout_global_ret=(0.60, 0.98),
        washout_local_min=0.30,
        erosion_prob=0.35,
        rubrication_prob=0.48,
        rubrication_lines=(1, 3),
        bleedthrough_prob=0.78,
        bleedthrough_opacity=(0.12, 0.28),
        bleedthrough_tint="warm_brown",
        water_stain_prob=0.45,
        water_stain_strength=(0.12, 0.36),
        foxing_prob=0.68,
        browning_prob=0.45,
        browning_range=(0.05, 0.24),
        color_cast="parchment_warm",
        fiber_prob=0.30,
        fiber_style="laid",
        cockling_prob=0.65,
        gutter_prob=0.70,
        gutter_depth=(0.18, 0.38),
        mat_prob=0.40,
        mat_styles=("black_studio",),
        mat_rotation_deg=(-2.0, 2.0),
        mat_add_facing_edge=True,
        watermark_prob=0.12,
        tears_holes_prob=0.18,
        outer_edge_tears=False,
        wormholes_range=(1, 2),
        strikethrough_prob=0.15,
        tear_profile=TearProfile(
            weights=(
                ("ply_peel", 0.4),
                ("corner", 0.8),
                ("wormholes", 0.8),
                ("worm_gallery", 0.5),
                ("knife_trim", 0.4),
                ("sewn_repair", 0.4),
                ("edge_partial", 0.3),
                ("shave_top", 0.3),
                ("shave_bottom", 0.3),
            ),
            events_range=(1, 2),
        ),
    ),
    "greek_papyrus": DomainPreset(
        name="greek_papyrus",
        description="Ptolemaic/Byzantine Greek papyri (coarse cross-fiber weave, delamination, frayed borders, white mat + ruler)",
        washout_prob=0.75,
        washout_global_ret=(0.50, 0.92),
        washout_local_min=0.22,
        washout_swipe_prob=0.50,
        erosion_prob=0.55,
        erosion_strength=0.50,
        iron_gall_halo_prob=0.25,
        rubrication_prob=0.0,
        bleedthrough_prob=0.25,
        bleedthrough_opacity=(0.06, 0.16),
        water_stain_prob=0.50,
        water_stain_strength=(0.18, 0.45),
        foxing_prob=0.35,
        browning_prob=0.80,
        browning_range=(0.15, 0.42),
        color_cast="amber",
        fiber_prob=0.95,
        fiber_style="papyrus",
        fiber_strength=0.34,
        cockling_prob=0.55,
        gutter_prob=0.0,
        fold_prob=0.35,
        mat_prob=0.65,
        mat_styles=("white_mat_ruler", "black_studio"),
        mat_rotation_deg=(-4.0, 4.0),
        mat_add_ruler=True,
        tears_holes_prob=0.80,
        outer_edge_tears=True,
        wormholes_range=(1, 4),
        papyrus_delam_prob=0.80,
        tear_profile=TearProfile(
            weights=(
                ("ply_peel", 0.8),
                ("crumbled_edge", 1.2),
                ("vertical_split", 1.0),
                ("split_gap", 0.9),
                ("edge_partial", 0.8),
                ("line_start_end", 0.8),
                ("shave_top", 0.7),
                ("shave_bottom", 0.7),
                ("diagonal", 0.5),
                ("corner", 0.4),
                ("wormholes", 0.5),
            ),
            events_range=(1, 3),
        ),
    ),
    "latin_medieval": DomainPreset(
        name="latin_medieval",
        description="Medieval Latin parchment codices (global washout, vanished red/blue rubrics, cockling baselines, bleed-through)",
        washout_prob=0.72,
        washout_global_ret=(0.42, 0.96),
        washout_local_min=0.24,
        washout_swipe_prob=0.35,
        erosion_prob=0.30,
        rubrication_prob=0.55,
        rubrication_lines=(1, 3),
        bleedthrough_prob=0.62,
        bleedthrough_opacity=(0.09, 0.24),
        water_stain_prob=0.45,
        water_stain_strength=(0.12, 0.36),
        foxing_prob=0.30,
        browning_prob=0.45,
        browning_range=(0.06, 0.24),
        color_cast="parchment_warm",
        cockling_prob=0.80,
        cockle_amp_px=(3.5, 11.0),
        gutter_prob=0.72,
        gutter_depth=(0.18, 0.38),
        mat_prob=0.35,
        mat_styles=("black_studio",),
        mat_rotation_deg=(-2.0, 2.0),
        tears_holes_prob=0.20,
        outer_edge_tears=True,
        wormholes_range=(0, 2),
        tear_profile=TearProfile(
            weights=(
                ("ply_peel", 0.5),
                ("knife_trim", 1.0),
                ("corner", 0.8),
                ("sewn_repair", 0.6),
                ("shave_bottom", 0.6),
                ("line_start_end", 0.6),
                ("wormholes", 0.6),
                ("shave_top", 0.5),
                ("edge_partial", 0.5),
                ("diagonal", 0.4),
                ("vertical_split", 0.3),
            ),
            events_range=(1, 2),
            tissue_repair_prob=0.06,
        ),
    ),
    "syriac_parchment": DomainPreset(
        name="syriac_parchment",
        description="Syriac parchment codices (blue-grey verso bleed-through, severe upper abrasion, red dots, DigiVatLib watermarks)",
        washout_prob=0.75,
        washout_global_ret=(0.48, 0.95),
        washout_local_min=0.20,
        washout_swipe_prob=0.55,
        erosion_prob=0.35,
        rubrication_prob=0.42,
        bleedthrough_prob=0.80,
        bleedthrough_opacity=(0.12, 0.28),
        bleedthrough_tint="blue_grey",
        water_stain_prob=0.40,
        foxing_prob=0.35,
        browning_prob=0.40,
        color_cast="parchment_warm",
        cockling_prob=0.65,
        gutter_prob=0.65,
        mat_prob=0.30,
        mat_styles=("black_studio",),
        watermark_prob=0.45,
        tears_holes_prob=0.20,
        outer_edge_tears=False,
        wormholes_range=(1, 2),
        tear_profile=TearProfile(
            weights=(
                ("ply_peel", 0.4),
                ("corner", 0.8),
                ("wormholes", 0.8),
                ("sewn_repair", 0.5),
                ("edge_partial", 0.4),
                ("shave_top", 0.4),
                ("diagonal", 0.3),
            ),
            events_range=(1, 2),
        ),
    ),
    "early_modern_german": DomainPreset(
        name="early_modern_german",
        description="Early Modern European, German Kanzlei charters & Kurrent (fold-crease grids, ghosted ink, damp grayscale, stamps)",
        washout_prob=0.75,
        washout_global_ret=(0.38, 0.95),
        washout_local_min=0.22,
        erosion_prob=0.30,
        iron_gall_halo_prob=0.42,
        rubrication_prob=0.08,
        bleedthrough_prob=0.72,
        bleedthrough_opacity=(0.10, 0.28),
        bleedthrough_tint="warm_brown",
        water_stain_prob=0.60,
        water_stain_strength=(0.16, 0.46),
        foxing_prob=0.48,
        browning_prob=0.50,
        browning_range=(0.06, 0.28),
        color_cast="grey_soiled",
        fiber_prob=0.35,
        fiber_style="laid",
        cockling_prob=0.60,
        gutter_prob=0.40,
        fold_prob=0.60,
        fold_mode="grid",
        mat_prob=0.35,
        mat_styles=("white_mat_ruler", "black_studio"),
        mat_rotation_deg=(-2.5, 2.5),
        stamp_prob=0.35,
        grayscale_prob=0.25,
        tears_holes_prob=0.18,
        outer_edge_tears=False,
        wormholes_range=(1, 2),
        strikethrough_prob=0.20,
        tear_profile=TearProfile(
            weights=(
                ("ply_peel", 0.4),
                ("fold_split", 1.0),
                ("edge_partial", 0.6),
                ("corner", 0.6),
                ("wormholes", 0.5),
                ("line_start_end", 0.4),
                ("knife_trim", 0.3),
                ("charred_edge", 0.15),
            ),
            events_range=(1, 2),
        ),
    ),
    "frontier_codex_pothi": DomainPreset(
        name="frontier_codex_pothi",
        description="Frontier scripts (Coptic, Ethiopic, Armenian, Sanskrit pothi/palm-leaf, Slavonic, Persian — watermarks, microfilm, palm striations)",
        washout_prob=0.70,
        washout_global_ret=(0.45, 0.95),
        washout_local_min=0.22,
        erosion_prob=0.40,
        rubrication_prob=0.45,
        bleedthrough_prob=0.55,
        bleedthrough_opacity=(0.09, 0.24),
        water_stain_prob=0.50,
        foxing_prob=0.45,
        browning_prob=0.65,
        browning_range=(0.10, 0.42),
        color_cast="amber",
        fiber_prob=0.55,
        fiber_style="palm_leaf",
        fiber_strength=0.26,
        cockling_prob=0.55,
        gutter_prob=0.45,
        fold_prob=0.30,
        mat_prob=0.45,
        mat_styles=("black_studio",),
        mat_add_ruler=True,
        watermark_prob=0.35,
        microfilm_prob=0.18,
        tears_holes_prob=0.45,
        outer_edge_tears=True,
        wormholes_range=(1, 3),
        string_holes_prob=0.35,
        table_ruling_prob=0.22,
        tear_profile=TearProfile(
            weights=(
                ("ply_peel", 0.6),
                ("edge_partial", 1.0),
                ("corner", 0.8),
                ("wormholes", 0.8),
                ("crumbled_edge", 0.5),
                ("worm_gallery", 0.5),
                ("shave_top", 0.4),
                ("shave_bottom", 0.4),
                ("line_start_end", 0.4),
                ("charred_edge", 0.10),
            ),
            events_range=(1, 2),
        ),
    ),
    "modern_lined_notebook": DomainPreset(
        name="modern_lined_notebook",
        description="Modern handwriting on thin lined notebook paper with blue-grey verso show-through, subtle folds, and smartphone/scanner lighting (Apache-2.0 procedural)",
        washout_prob=0.35,
        washout_global_ret=(0.72, 1.00),
        washout_local_min=0.50,
        washout_swipe_prob=0.10,
        erosion_prob=0.18,
        erosion_strength=0.22,
        iron_gall_halo_prob=0.0,
        rubrication_prob=0.04,
        bleedthrough_prob=0.92,
        bleedthrough_opacity=(0.14, 0.34),
        bleedthrough_tint="blue_grey",
        water_stain_prob=0.10,
        water_stain_count=(1, 1),
        water_stain_strength=(0.08, 0.20),
        oil_stain_prob=0.04,
        foxing_prob=0.0,
        browning_prob=0.12,
        browning_range=(0.02, 0.09),
        edge_soiling=0.08,
        color_cast="neutral",
        fiber_prob=0.95,
        fiber_style="lined_notebook",
        fiber_strength=0.22,
        cockling_prob=0.42,
        cockle_amp_px=(1.5, 5.5),
        gutter_prob=0.55,
        gutter_depth=(0.12, 0.30),
        water_warp_prob=0.10,
        fold_prob=0.35,
        fold_mode="single",
        mat_prob=0.20,
        mat_styles=("black_studio",),
        mat_rotation_deg=(-2.5, 2.5),
        watermark_prob=0.0,
        stamp_prob=0.04,
        grayscale_prob=0.12,
        microfilm_prob=0.0,
        blur_prob=0.35,
        vignette_prob=0.55,
        jpeg_prob=0.65,
        tears_holes_prob=0.10,
        outer_edge_tears=False,
        wormholes_range=(0, 1),
        strikethrough_prob=0.32,
        tear_profile=TearProfile(
            weights=(
                ("fold_split", 0.9),
                ("corner", 0.8),
                ("edge_partial", 0.5),
                ("knife_trim", 0.4),
            ),
            events_range=(1, 1),
            depth_scale=0.65,
        ),
    ),
    "modern_grid_notebook": DomainPreset(
        name="modern_grid_notebook",
        description="Modern handwriting on thin quad-ruled / grid notebook paper with verso show-through and realistic scan/photo capture (Apache-2.0 procedural)",
        washout_prob=0.35,
        washout_global_ret=(0.72, 1.00),
        washout_local_min=0.50,
        washout_swipe_prob=0.10,
        erosion_prob=0.18,
        erosion_strength=0.22,
        iron_gall_halo_prob=0.0,
        rubrication_prob=0.04,
        bleedthrough_prob=0.90,
        bleedthrough_opacity=(0.14, 0.34),
        bleedthrough_tint="blue_grey",
        water_stain_prob=0.08,
        water_stain_count=(1, 1),
        water_stain_strength=(0.08, 0.18),
        oil_stain_prob=0.04,
        foxing_prob=0.0,
        browning_prob=0.10,
        browning_range=(0.02, 0.08),
        edge_soiling=0.06,
        color_cast="neutral",
        fiber_prob=0.95,
        fiber_style="grid_notebook",
        fiber_strength=0.20,
        cockling_prob=0.40,
        cockle_amp_px=(1.5, 5.0),
        gutter_prob=0.55,
        gutter_depth=(0.12, 0.30),
        water_warp_prob=0.08,
        fold_prob=0.35,
        fold_mode="single",
        mat_prob=0.20,
        mat_styles=("black_studio",),
        mat_rotation_deg=(-2.5, 2.5),
        watermark_prob=0.0,
        stamp_prob=0.04,
        grayscale_prob=0.12,
        microfilm_prob=0.0,
        blur_prob=0.35,
        vignette_prob=0.55,
        jpeg_prob=0.65,
        tears_holes_prob=0.08,
        outer_edge_tears=False,
        wormholes_range=(0, 1),
        strikethrough_prob=0.30,
        tear_profile=TearProfile(
            weights=(
                ("fold_split", 0.9),
                ("corner", 0.8),
                ("edge_partial", 0.5),
            ),
            events_range=(1, 1),
            depth_scale=0.65,
        ),
    ),
}


SEVERITY_SCALES: dict[str, float] = {
    "mild": 0.62,
    "medium": 1.00,
    "severe": 1.38,
}


def get_preset(name: str) -> DomainPreset:
    if name not in DOMAIN_PRESETS:
        raise KeyError(f"Unknown synthetic damage preset `{name}`. Available: {sorted(DOMAIN_PRESETS.keys())}")
    return DOMAIN_PRESETS[name]
