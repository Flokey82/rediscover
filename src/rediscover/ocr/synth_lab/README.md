# Next-Wave Synthetic Data Lab (`rediscover.ocr.synth_lab`)

Standalone diagnostic, weight-optimization, and multi-zone segmentation synthesis suite — kept decoupled from `rediscover.ocr.synthetic` so it can be developed and run safely alongside active Kraken training.

---

## Tools

### 1. Real-vs-Synthetic Realism Calibrator (`calibrator.py`)
Quantitatively compares a directory of **real historical scans** against a directory of **synthetically degraded images** across 9 physical statistics:
- Luminance median (`lum_p50`) & dynamic range (`lum_range`)
- Ink-to-background contrast (`ink_bg_contrast`) & 4×4 local contrast CV (`local_contrast_cv`)
- CIE Lab parchment chromaticity (`bg_lab_a`, `bg_lab_b`)
- Optical sharpness (`log_laplacian_var`), stroke-width radius (`stroke_radius_px`), and substrate texture (`bg_texture_std`)

Outputs per-metric 1D Wasserstein distance, perceptual-floor-normalized `z_shift`, an overall **Realism Alignment Score (`0–100`)**, and concrete `DomainPreset` tuning hints.

```powershell
rediscover synth-calibrate data\eval\packs\gold20_genizah_hebrew\imgs path\to\synth_dir --out-md calibration.md
```

### 2. Error-Driven Wave 4 Defect Weight Optimizer (`weight_optimizer.py`)
Reads real OCR failure telemetry (`data/eval/ocr_needs_investigation.jsonl` and `data/eval/chaos_and_missed_ink_audit.json`) plus optional calibration drift, clusters errors into 8 physical/layout failure modes, and computes bounded, anti-hallucination-safe Wave 4 `DomainPreset` overrides and layout-synthesis mix weights.

```powershell
rediscover synth-weights --base-preset genizah_fragment --out-json wave4_plan.json --out-md wave4_plan.md
```

### 3. Multi-Zone Layout & Segmentation Synthetic Generator (`layout_synth.py`)
Composes ground-truthed **PAGE-XML 2019 + JPEG + QC contact sheets** from clean line crops or existing PAGE-XML pages (100% verbatim GT, zero hallucination) targeting real archival segmentation traps:
- `marginal_glosses` — Main block + upright or 90°-rotated side marginalia (`MainZone` + `MarginaliaZone`)
- `bilingual_two_column` — Side-by-side 2-column codex/psalter spread with binding gutter shadow
- `interlinear_gloss` — Tightly tucked smaller/fainter interlinear gloss lines (`InterlinearZone`)
- `ledger_table` — Ruled multi-column ledger / account / festival-budget / astronomical tables (`TableCell`)
- `cudl_blue_mat_scrap` — Irregular torn parchment scrap on a CUDL bright-blue mat with white stitching threads & color bar
- `jts_graph_grid_card` — Parchment fragment over JTS/ENA millimeter graph paper + black shelfmark header bar

```powershell
rediscover synth-layout path\to\clean_lines path\to\layout_synth_out --count 24 --templates all
```

### 4. Wave 7 Multi-Orientation, Multi-Origin & Curved-Line Composer (`multi_orient_composer.py`)
Composes multi-origin, multi-orientation, and curved-line archival manuscript pages with exact closed-form `cv2.remap` warping (`straight`, `arc`, `wave`, `perspective`), seamless ink-only parchment transfer (zero pasted crop-box seams), Kraken `blla_wave4_archival --resize fail`-compatible PAGE-XML 2019 (`structure {type:text;}` / `structure {type:default;}`), rich `.meta.json` provenance sidecars, and color-coded visual QC overlays (`*_qc.jpg`):
- `straight_perp_margins` — `0°` Origin A body + `±90°` Origin B/C perpendicular margins
- `diag_postscript` — `0°` Origin A body + `±20°–60°` diagonal Origin B/C postscripts & endorsements
- `genizah_reuse_180` — `0°` Origin A letter + `180°` upside-down Origin B draft reply + perpendicular side margin
- `wrapping_arc_margins` — Central Origin A body + arced/curved L- or U-shaped wrapping margins from Origin B/C
- `wavy_multi_origin` — Sinusoidal buckled & binding-foreshortened Origin A body + angled/arced Origin B/C glosses (mixed script supported)

```powershell
rediscover synth-compose data\corpora_htr\hebrew_biblia_med data\corpora_htr\s13_arabic_agapet -o data\eval\synth_multi_orient_preview --count 10 --recipes all
```

### 5. Archival Substrate & Physical-Defect Survey + Zero-Leakage Material Library (`substrate_survey.py`)
Measures pure, ink-masked physical substrate properties across Rediscover's multi-script holdings (`data/corpora_htr/`, `data/scans/`, and `data/eval/packs/`):
- **Ink-masked CIE L\*a\*b\* & illumination**: median tone/warmth (`lab_l_p50`, `lab_a_p50`, `lab_b_p50`), IQRs, studio illumination gradient, and border vignette drop.
- **Framing & physical leaf contours**: detects `dark_cradle`, `cudl_blue_mat`, `jts_grid`, `white_studio`, `full_bleed`, and `bifolium_spread` plus torn-deckle `edge_roughness` and `leaf_fill_ratio`.
- **Texture & physical defects**: 1D FFT `laid_line_score`, Sobel `fiber_anisotropy`, ink-free `hf_grain_log_lap`, 3-scale mottling breakdown (`coarse_std`, `mid_std`, `fine_std`), fold `crease_score` / `crease_count`, curved `water_stain_score`, clustered warm-brown `foxing_density` / `foxing_clustering`, and `bleedthrough_score`.
- **Empirical material taxonomy**: classifies scans into `laid_rag_paper`, `smooth_vellum`, `papyrus_fibrous`, `folded_genizah_rag`, `water_stained_rag`, `foxed_parchment`, `dark_aged_parchment`, `pothi_ochre_paper`, and `bw_microfilm_scan`.
- **Zero-leakage real swatch & edge-contour harvester**: strictly enforces `load_eval_exclude_stems(Path("data/eval"))` so blank ink-free swatches (`<0.5%` ink) and irregular leaf contours in `data/synth_substrate_library/` come **exclusively from `train_pool` images**, never from eval packs! Also writes a visual contact sheet (`substrate_atlas_qc.jpg`) and exposes `load_script_substrate_profile(script)` for direct sampling in synthetic composers.

```powershell
rediscover synth-survey --max-per-corpus 28 --workers 4
```

### 6. Wave 7+ Professional Archival Defects, 3D Fold/Curl Physics & Non-Text Zones (`archival_defects.py`)
Pure NumPy/OpenCV archival physical-degradation & museum-digitization suite integrated directly into `synth-compose` (`--archival-defects none|light|auto|heavy`, `--3d-curl/--no-3d-curl`):
- **Anisotropic Capillary Ink Feathering & Quill Pressure Dynamics (`apply_quill_dynamics_and_feathering`):** Horizontal fiber wicking + cyclic dip-and-fade quill depletion in crop-local space.
- **True Palimpsest Undertext & Iron-Gall Corrosion Pinholes (`apply_palimpsest_undertext`, `apply_iron_gall_pinholes`):** Scraped `90°`-rotated/offset Origin B undertext at `8–20%` opacity (never emitted to PAGE-XML baselines) + distance-transform acid burn-through pinholes at thick ink junctions.
- **Non-Text Manuscript Elements (`apply_nontext_manuscript_elements`):** Collision-checked hand-ruled apothecary/abjad ledger grids, concentric circular astrological/medical diagrams (*Sphere of Apuleius*), and double-ruled vermilion/iron-gall borders so BLLA stops hallucinating text baselines on diagrams/tables.
- **Conservation & Museum Digitization Artifacts (`apply_conservation_artifacts`):** Translucent Japanese tissue / cellophane repair tape strips, charred/scorched outer borders, glass-platen specular glare, book-cradle mylar/clip straps, Macbeth color-checker bars, and faint archival graphite shelfmarks.
- **3D Normal-Map Fold Lighting & Exact Analytic 3D Page Curl (`apply_3d_normal_lighting_and_curl`):** Surface-normal `(nx, ny, nz)` raking studio lighting across gutters, folds, and parchment cockling + invertible 3D perspective/gutter curl (`< 0.05 px` inverse error) transforming every `PlacedLine` baseline & polygon cleanly.
- **Microfilm & B&W Digitization Artifacts (`apply_microfilm_artifacts`):** Vertical microfilm emulsion scratches & dust hairs, photocopy stroke dropout (hollowed thick strokes, broken hairlines, edge pepper speckles), and low-DPI JPEG DCT / halftone ringing on `bw_microfilm_scan` pages.
