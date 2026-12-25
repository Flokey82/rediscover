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
- `frame_catena_inset` — Byzantine frame catena / Talmud / *Mikraot Gedolot* / *Glossa Ordinaria* wrapping layouts (C-wrap LTR & RTL, L/Γ-wrap, and Π-wrap small commentary framing a larger inset lemma across an explicit whitespace moat, with hanging vermilion *ekthetic* initials, tiny non-baseline supralinear callout marks, and tight non-convex region polygons via `compute_tight_region_polygon`)
- `three_column_codex_and_list` — Tight 3-column codex (`Vat. sir. 111`), unruled 3-column apothecary/price inventory with divider dashes (`Or. 1080 J272`, `T-S Ar.39.450`), and prose-above-3-column glossary hybrid (`CSG 751`)
- `synoptic_mixed_orient_table` — Ruled medical/astronomical synoptic (*Taqwīm*) table mixing multi-line horizontal prose cells, 90° vertical narrow columns, red headers, and empty cells
- `tapered_colophon_and_goblet` — Inverted-pyramid tapering triangular colophons (`MS Arabic 426`) and funnel/goblet letters narrowing to 1-word tips + non-text Bodleian cm scale ruler
- `diagram_and_cartouche_wrap` — Circular *Sphere of Apuleius* prognostic diagram wrap + tall side lookup key (`CSG 752`), or inline boxed magic squares / talismanic cartouches (`T-S K1.91`)
- `asymmetric_bifolium_and_strip_ruler` — 2–3× scale-mismatch facing bifolia on CUDL blue mats (`T-S Ar.21.109`) and ultra-wide horizontal parchment strips over printed museum cm rulers (`T-S NS J404`)
- `diagonal_hashiya_margins` — Horizontal ruled body block surrounded on 2–3 outer edges by fanning diagonal (`±28°–48°`) *ḥāshiya* / Genizah postscript gloss clusters with exact rotated `0.78` baselines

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

### 7. Wave 7/8 Per-Scribe Allograph "Living Font" Harvester & Renderer (`allograph_font.py`)
Pure-CPU (`0%` GPU, `0%` WSL2) zero-leakage per-scribe handwriting harvester and on-the-fly novel-text renderer (`§14.6` of `OCR_ROADMAP.md`; full theory, Empirical Bayes math, and similarity/blending methodology in [`docs/LIVING_FONT_THEORY.md`](../../../../docs/LIVING_FONT_THEORY.md)):
- **Dual Alignment Backend:**
  - *Monotonic Word-Gate + Character-Level DP Aligner (`harvest_allograph_bank`)*: strips combining marks/niqqud when aligning base letter slots (preserving final Hebrew forms `ך ם ן ף ץ` and Greek `ς`), rectifies line tilt, normalizes hanging-topline vs bottom-baseline geometry, filters detached Hebrew niqqud dots below the body band, gates high-confidence word matches, segments letters via vertical ink-projection valleys + script-aware width priors, prunes top ~18% misaligned outliers via aspect-preserving `24×24` cosine+L1 medoid distance, and strips rare left/right neighbor-letter bleed via hierarchical **Document-First + Generalized Script-Prior (`ScriptConsensusPrior` / `build_script_consensus_prior`) Empirical Bayes** consensus support masking (`trim_glyphs_via_consensus_mask`) — using 100% document-specific masks when `n >= 10` and shrinking rare letters (`n = 1..9`) smoothly toward the pooled script prior while preserving 100% of each variant's individual hand.
  - *CTC Forced-Alignment Importer (`harvest_from_char_boxes`)*: clean public API accepting pre-aligned character/PAW bounding boxes so joining cursive scripts (Arabic, Syriac, German Kurrent) plug straight into the same `AllographBank` & renderer.
- **Strict Zero-Leakage & License Provenance Guarantees:** Enforces `load_eval_exclude_stems(Path("data/eval"))` (`eval_overlap_count == 0`), auto-resolves upstream licenses & source attributions from `data/corpora_htr/CATALOG.json` (`license`, `commercial_safe`, `source_attributions`), computes the strictest combined derivative license when pooling priors or blending scribes, and refuses NC/unverified donors when `--commercial-safe-only` / `commercial_safe_only=True` is set.
- **Visual Alphabet Contact Sheet (`render_allograph_contact_sheet`):** Renders every harvested character with Unicode reference glyph + readable ASCII romanization/name + variant count + up to 10 harvested scribal variants composited on warm parchment aligned to a faint horizontal baseline guide (`alphabet_qc.jpg`).
- **On-the-Fly Living Font Renderer (`render_living_font_line` / `render_living_font_lines`):** Synthesizes arbitrary novel RTL or LTR phrases with anti-repeat variant sampling, smooth random-walk baseline micro-drift (`±1.5 px`), gentle per-glyph tilt (`±2.2°`), mild scale/kerning/pressure jitter, optional mild elastic warp, exact per-character ground-truth boxes, and standard `IsolatedLine` outputs that plug directly into `compose_multi_orient_page()`.
- **Paleographic Scribe Similarity & Cross-Author Blending (`compare_allograph_banks`, `build_bank_similarity_matrix`, `blend_allograph_banks`, `render_similarity_and_blend_sheet`):** Compares letterform templates (shape cosine + soft IoU + aspect ratio + stroke width) across multiple scribes to rank the most similar & most divergent letters, then synthesizes brand-new less-homogeneous Living Font banks in 3 modes: `similar` (plausible school hybrid), `diverse` (heterogeneous multi-century anti-overfitting hand), or `chimera_per_char` (consistent fictional scribe borrowing distinct letters from different authors).

```powershell
rediscover synth-font-prior data\corpora_htr\latin_onb_2160_9c_carol data\corpora_htr\latin_onb_3891_13c --script latin -o data\synth_living_font_priors\latin_prior
rediscover synth-font-harvest data\corpora_htr\hebrew_biblia_med -o data\eval\synth_living_font_preview\hebrew_bank
rediscover synth-font-render data\eval\synth_living_font_preview\hebrew_bank --text "לכאב ראש יקח שמן זית ודבש" --compose-page -o data\eval\synth_living_font_preview\rendered
rediscover synth-font-blend bank_a bank_b bank_c --mode chimera_per_char -o data\eval\synth_living_font_preview\chimera_bank
```
