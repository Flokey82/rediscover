# Rediscover Synthetic Manuscript & Physical-Damage Engine

> **Code License:** `Apache-2.0` · **Showcase Substrates:** Clean-room procedural & `CC-BY-4.0` Hann-quilted archival swatches (`data/synth_substrate_library`) · **Companion Docs:** [TRAINING_GUIDE.md](TRAINING_GUIDE.md) · [`docs/FINETUNING_RECIPE.md`](../../../../docs/FINETUNING_RECIPE.md)

A physics-grounded, zero-hallucination synthetic data engine for hardening historical **HTR/OCR recognizers** (Kraken 1D-BiLSTM & `PP-OCRv6`), **layout/baseline segmenters** (4-channel BLLA), and **partial-glyph encoders** (`MaskedGlyphNet`) against real-world archival degradation — while preserving exact PAGE-XML/ALTO coordinates and ground-truth integrity.

---

## Visual Showcase

### 1. Archival Folio Quirks, Torn Deckled Edges, Wet-Ink Smears & Monastery Cat Paws (`archival_artifacts.py`)

![Archival Artifacts Showcase](showcase/qc_archival_artifacts_showcase.jpg)

1. **Irregular Torn/Deckled Edges & Water Tide-Lines (`apply_irregular_folio_edges`, `apply_subtle_water_and_dirt_stains`):** Multi-octave ragged/deckled leaf silhouette with chipped corners, dark museum scanner cradle (`dark_velvet`, `warm_wood`, `museum_slate`, `neutral_charcoal`), soft cast shadow, bright fibrous paper-ply rim, fore-edge thumbing dirt, and feathered mineral-dried water tide-line rings — carved **strictly outside** all GT text polygons so text is never clipped.
2. **End-of-Line Wet-Ink Scribe Smear & Quill Droplets (`apply_wet_ink_smear`, `apply_ink_droplets`):** Extracts real pigment optical density from the last 14–26% of freshly written lines (right end for LTR, left end for RTL), lifts ~18% off the wet stroke, and advects a cloth-striated, exponentially decaying smudge outward; paired with quill-flick micro-droplets and dried capillary coffee-ring ink blots.
3. **Dubrovnik / Deventer Monastery Cat Paw Trail (`apply_cat_paw_print`):** Anatomically authentic 4-toe + trilobed metacarpal feline paw print (`"inked"`, `"muddy"`, `"faint_dust"`) with 1–4 step walking trajectories and physical `~55%` per-step ink depletion.
4. **Full Combined Realism Pass (`apply_archival_realism_pass`):** Composes edges, stains, CA corner bleed, droplets, end-of-line wet smears, and rare cat paws in one GT-coordinate-preserving call.

---

### 2. Cellular-Automaton Corner & Stroke-Junction Ink Bleed (`apply_corner_ink_bleed`)

![Cellular Automaton Corner Ink Bleed](showcase/qc_corner_ink_bleed_ca.jpg)

A multi-step continuous **Cellular Automaton** (`3×3` 8-neighbor + `5×5` acute-pocket convolution over an anisotropic laid-paper fiber permeability field): straight pen edges (`~2.6–3.1` inked neighbors) remain crisp, while **concave corners, acute vertices (`V`, `W`, `M`), stroke intersections (`+`, `x`, `t`, `k`), and tight interior loops (`e`, `a`, `o`, `ß`, `ϧ`)** exceed the neighbor threshold and wick iron-gall ink naturally into paper fibers.

---

### 3. Illuminated, *Kadelle* & *Ekthetic* Initials + Rare-Glyph Synthesizer (`illuminated_initials.py`)

![Illuminated Initials Gallery](showcase/qc_illuminated_initials_gallery.jpg)

Rendered on **282 commercial-safe (`CC-BY-4.0`) real Hann-quilted parchment/rag/papyrus swatches** (with procedural parchment fallback when `use_real_swatches=False`), emitting SegmOnto-compliant `DropCapitalZone` / `DropCapitalLine` + `MainZone` PAGE-XML with Line 0 anchored across both the initial and body text (`has_illuminated_initial=True`):

| Style (`INITIAL_STYLES`) | Historical Archetype | Visual Features | Target Failure Mode |
|---|---|---|---|
| `kadelle_kanzlei` | 16c–17c Austrian/German *Kanzleischrift* | Fraktur display cap + double-nib ribbon loops arching above-left | Wellcome MS.88 / ÖNB *Fuggerzeitungen* |
| `rubric_lombardic` | 13c–15c Medieval Latin/German codices | Vermilion/ultramarine Lombardic drop-cap + contrasting Gothic filigree box & curls | Wellcome MS 550 / Heidelberg `cpg260` |
| `insular_zoomorphic` | 8c–10c Anglo-Saxon Insular / Carolingian | Deep iron-gall contour, warm ochre fill, vermilion red-dot perimeter beading | Basel UB `F III 15a` Isidore |
| `coptic_polychrome_ekthetic` | Bohairic & Sahidic Coptic codices | Margin-hanging (*ekthetic*) polychrome initial + Coptic cross/scroll accent | Vatican `Vat.copt.61` + Bohairic `ϧ` / `ⳉ` |

#### Targeted Rare-Glyph Line Synthesis (`synthesize_rare_glyph_line`)

![Rare Glyphs German Coptic Greek](showcase/qc_rare_glyphs_coptic_german.jpg)

Automatically verifies font glyph coverage (zero tofu boxes) and right-margin auto-fitting to fill `gap_manifest` blind spots (`Ö Ä Ü Q X Y ¶ ¼ ½ ¾ § † ß ſ`, Bohairic Coptic 24 capitals `Ⲁ..Ⲱ` + `ϧ` + `ⳉ`, Polytonic Greek capitals `Α..Ω`).

#### Rubricated Gothic Headings, Polychrome Initials & Apothecary Symbols (`rubric_apothecary.py`)

![Rubricated Gothic Headings and Apothecary Symbols Gallery](showcase/qc_rubric_apothecary_gallery.jpg)

Commercial-safe (`Apache-2.0` + `CC-BY-4.0` real paper swatches + OFL fonts) generator closing 15c–17c German/Latin medical, herbal, and alchemical HTR blind spots:
1. **Giant & medium vermilion/madder-red Gothic *Textura* / *Fraktur* display headings** (`synthesize_rubric_heading_line`).
2. **Cobalt-blue & vermilion-red rubricated/illuminated initial lines** sharing a baseline with iron-gall body text and faint table rulings (`synthesize_rubric_initial_line`, closing `Q/X/Y/Ä/Ö/Ü` uppercase gaps).
3. **Early Modern apothecary & alchemical formulas (`synthesize_apothecary_formula_line`)** rendering **`℞`, `ʒ`, `℥`, `℈`, `℔`** via BOTH OFL bookhand glyphs (`Cardo`, `NotoSerif`, `EBGaramond`) AND **Chaikin-smoothed procedural quill-drawn cursive strokes** (`_draw_handwritten_apothecary_glyph`). Mixing 2,600 lines (`23%` synth) fresh from `pp-ocrv6-medium` produced **`german_kanzlei_commercial_ppocrv6_ft_synth_v1`** (`READ 2016 Bozen` OOD `6.66% → 6.50%`, `Ludwig V. Medical OOD` `9.58% → 7.50%` [`-2.08 pp`], zero-shot Unicode `ʒ` recovery on 1530s *Aurum potabile*!).

---

### 4. Technical & Notebook Paper Rulings (`operators_substrate.py`) + Dense Bleed-Through (`bleedthrough_dense.py`)

![10 Technical and Notebook Paper Rulings](showcase/qc_technical_paper_gallery.jpg)

All **10 procedural `Apache-2.0` paper rulings (`NOTEBOOK_PAPER_STYLES`)** with rule-aware **`snap_y_to_paper_lines()`** supporting `"snapped"`, `"freeform"`, `"mixed"`, and `"auto"` (65% snapped / 35% freeform) baseline alignment:

| Paper Ruling (`NOTEBOOK_PAPER_STYLES`) | Geometry & Archival Use Case |
|---|---|
| `lined_notebook` | Standard horizontal blue/grey college/archive ruling |
| `grid_notebook` | Square 5 mm math & laboratory notebooks |
| `lined_dual_margin` | Lined school/chancery sheet with red left & right vertical margins |
| `square_dual_margin` | Squared Austrian/German exercise & *Kanzlei* calculation sheets with dual margins |
| `millimeter_paper` | Nested 1 mm / 5 mm / 10 mm orange, green, or cyan technical *Millimeterpapier* |
| `gz_paper` | *Geometrisches Zeichnen* (30°/60° isometric + construction lines + title block *Schriftfeld*) |
| `engineering_graph` | Heavy major / light minor scientific & biomedical plotting grid |
| `seyes_paper` | French *grands carreaux* (8 mm main lines + 2 mm sub-rulings + red margin) |
| `ledger_columnar` | Accounting / parish register / apothecary debit-credit vertical column ledger |
| `dot_grid` | Modern dotted lab / field notebook |

#### High-Density Multi-Column Packing & Dual-Component Beer-Lambert Bleed-Through

![Dense 2-Column Ruled Bleedthrough](showcase/qc_dense_2col_ruled_bleed.jpg)

`synthesize_high_density_page()` packs real line crops into 1–3 tight columns using additive Beer-Lambert optical density (so overlapping ascenders/descenders darken naturally without clipping), combined with **dual-component verso bleed-through** (sharp quill-pool core + anisotropic fiber halo, `verso_density_multiplier` up to `2.3×`, optional 90° *Kreuzbrief* cross-writing).

---

### 5. Vector Stroke, Virtual Quill Nib & Real-Glyph Vectorization Engine (`stroke_engine.py`, `alchemical_strokes.py`)

A pure NumPy/OpenCV/Pillow (zero exotic dependencies) stroke-level handwriting synthesizer that breaks static-font template memorization across **four unified vector paths**:

1. **Multi-Topology 16c Alchemical, Planetary, Zodiac & Apothecary Strokes (`alchemical_strokes.py`):** All **48 target symbols** (`40` Kassel alchemical/planetary/element/reagent/apparatus/zodiac + `5` apothecary `℞ ʒ ℥ ℈ ℔` + `3` archival `§ ¶ †`) with **2–4 distinct historical scribal ductus topologies each** (single continuous figure-8 `☿`, Kassel downward-spear `♂`, double-barred `🜍`, diagonal-X `🜖`, flowing scythe `♄`, clover-loop `🝆`, continuous triangles, slashed-leg `℞`).
   ![48 Alchemical & Apothecary Multi-Topology Virtual Quill Symbols](showcase/qc_stroke_alchemical_topologies.jpg)
2. **17 Clean-Room Open Single-Line SVG Plotter Fonts × 7 Virtual Scribes (`fetch_open_stroke_fonts`, `load_open_stroke_banks`):** Public-Domain **Hershey** (`HersheyGothGerman`, `HersheyGothEnglish`, `HersheyScript1`, `HersheySerifMed`, ...) + SIL OFL-1.1 **Evil Mad Scientist (`EMS`)** cursive plotter fonts (`EMSAllure`, `EMSCasualHand`, `EMSDecorousScript`, `EMSElfin`, `EMSReadabilityItalic`, ...) swept through 2×-supersampled oriented broad-edge chisel-nib (`broad_quill`, `worn_reed`) and pressure-sensitive `pointed_quill` / `monoline_stylus` physics with cyclic ink depletion & corner ink pooling.
   ![Open Plotter SVG Fonts x 7 Historical Virtual Scribes](showcase/qc_stroke_plotter_scribes.jpg)
3. **Universal TTF/OTF → Centerline Skeletonizer + Native Pure-Python TrueType Outline Nudger (`extract_ttf_skeleton_glyph`, `render_nudged_ttf_line`):** Converts *any* `.ttf`/`.otf` font and *any* Unicode script into minimal-8-thinned, spur-pruned, junction-bridge-contracted, tangent-stitched 1D pen strokes (cacheable to JSON), OR perturbs native TrueType quadratic Bézier outlines via a spatially correlated hand-drift field (preventing double-wall pinching).
   ![Static PIL vs Outline Nudging vs Centerline Skeleton + Virtual Quill](showcase/qc_stroke_ttf_skeleton_vs_nudge.jpg)
4. **Real Manuscript Glyph Vectorizer (`vectorize_real_glyph_crop`, `vectorize_allograph_bank`, `vectorize_glyph_directory`), Fake Scribal Hands (`ScribeIdentity`, `sample_scribe_identity`, `derive_cousin_identity`), Pen-Lift Dropouts (`pen_lift_prob`) & Trigram Contextual Cursive Joining (`synthesize_trigram_cursive_connectors`, `segment_cursive_trigram_boundary`):** Vectorizes clear real document glyph crops (with auto-polarity detection, border-bleed pruning, and calibrated `clarity_score`) into 1D `StrokeFontBank`s; mints internally consistent fake scribal hands from any single font (global ascender/x-height/descender proportions, top/bottom taper, loop inflation, systematic crossbar slope/reach, deterministic per-character habitual nudges, and preferred symbol ductus); simulates physical late touch-downs, early lift-offs, and mid-stroke dry-nib fiber skips; and joins adjacent lowercase letters via 3-glyph `(prev, cur, next)` contextual hairline ligatures.
   ![Real 1604 Kassel Glyph Vectorization to Virtual Quill Variants](showcase/qc_stroke_real_glyph_vectorization.jpg)
   ![Trigram Contextual Cursive Joining: Disconnected vs Connected](showcase/qc_stroke_cursive_trigram_joins.jpg)
   ![8 Distinct Fake Scribal Hands from One Base Font + Pen-Lift Ablation](showcase/qc_stroke_fake_scribal_hands.jpg)
5. **16-Script & Historical-Style Multi-Script Engine (`SCRIPT_VIRTUAL_SCRIBES`, `shape_arabic_presentation_forms`, `extract_shaped_word_strokes`, `render_multiscript_stroke_line`):** Combines script-authentic reed/*qalam*/*kulmus*/bamboo/quill nib angles (`-56°` Arabic/Persian *qalam*, `68°` Hebrew Genizah *kulmus*, `60°` Tibetan bamboo, `24°` slanted pointed-quill German Kurrent) with native OpenType `GSUB`/`GPOS` shaped-word skeletonization (and pure-Python Arabic Presentation Forms-B fallback) across German Kurrent/Fraktur, Latin Chancery, Arabic Naskh/Ruq'ah, Persian Nastaliq, Hebrew Square/Solitreo, Syriac, Polytonic Greek, Coptic (`ϧ`/`ⳉ`), Sanskrit Devanagari, Tibetan Uchen, Ethiopic/Ge'ez, Armenian, Georgian, and Cyrillic.
   ![Rediscover 16-Script & Historical-Style Vector Stroke Atlas](showcase/qc_stroke_multiscript_atlas.jpg)
6. **Directional Curvature Sculpting, Sharp Turning-Point Shortening / `(x, y)` Drift & Multi-Style Real-Line Vectorization (`apply_curvature_sculpting`, `vectorize_real_line_crop`):** Sculpt every curve point on 1D strokes using multi-scale tangent bend intensity (`curve_convex_gain`, `curve_concave_gain`), independent cardinal facing weights (`curve_up_gain`, `curve_down_gain`, `curve_left_gain`, `curve_right_gain` — e.g. puffing the left cheek of loops more than the right, or vaulting top arches while flattening bottom bases), and sharp >65° turning-point kinematics (`sharp_corner_shorten` bisector pull-back, `sharp_corner_shift_x/y` systematic corner lean, and `sharp_corner_jitter` per-corner messy `(x, y)` wander on `M`/`W`/`V`/`A`/`N`/Kurrent peaks). `vectorize_real_line_crop()` vectorizes real multi-word archival line scans across all 18 tested historical styles (iron-gall, carbon black, red/blue rubricated ink via Beer-Lambert multi-channel absorption, and inverted microfilm scans, with automatic edge-margin/ruling suppression).
   ![Directional Curvature Sculpting and Sharp Turning-Point Shortening](showcase/qc_stroke_curvature_sculpting.jpg)
7. **Seamless Real-Line Splicing & Kraken Polygon-Mask Continuity (`line_splice.py` — `seamless_splice_line`, `seamless_feather_concat`, `inpaint_polygon_mask_to_paper`, `apply_continuous_polygon_mask`):** Eliminates the black Kraken/`blla` polygon-mask discontinuity when splicing synthetic symbol/word patches into real `.arrow` / PAGE-XML line crops — supporting **Paper-Inpaint Mode** (`polygon_mode="inpaint"`, zero-ink-erosion exterior detection + local parchment/grain inpainting + paper-tone harmonization) and **Unified Continuous Polygon-Mask Mode** (`polygon_mode="continuous_mask"`, re-applying one wavy ascender/descender-aware Kraken polygon mask across the entire stitched line for exact live-inference parity, plus `"auto"` / `"mixed"` curricula).
   ![Seamless Real-Line Splicing: BEFORE vs Paper-Inpaint vs Unified Continuous Polygon Mask](showcase/qc_stroke_seamless_line_splice.jpg)
8. **Per-Writer Word-Gap Compression/Variance & Short/Faint Thin Letters (`word_space_scale`, `word_space_jitter`, `thin_glyph_scale`, `thin_glyph_faintness` on `ScribeIdentity`):** Directly targets the top real-world handwritten deletion & word-merging errors across Hebrew (`י` yod, `ו` vav, `ז`), Arabic (`ا` alif, `ر`, `و`, diacritics), Latin/German (`i`, `l`, `r`, `t`), Greek (`ι`), and Coptic (`ⲓ`) — varying inter-word gaps per writer from cramped near-collisions (`0.24×`) to wide airy spacing (`1.65×`), and selectively shortening & lightening narrow quick-flick strokes without touching full-body letters.
   ![Per-Writer Word-Gap Compression and Short/Faint Thin Letters](showcase/qc_stroke_word_gaps_thin_letters.jpg)

Re-generate all 10 showcase sheets anytime with `.venv\Scripts\python.exe scripts/render_stroke_engine_showcase.py`.

---

## Full Physical-Damage Catalog & Domain Presets

### 15 Domain Presets (`DOMAIN_PRESETS` in `presets.py`)
- **Historical Manuscripts:** `genizah_fragment`, `arabic_codex_doc`, `greek_byzantine`, `greek_papyrus`, `latin_medieval`, `syriac_parchment`, `early_modern_german`, `frontier_codex_pothi`
- **Notebooks, Ledgers & Heavy Bleed-Through:** `modern_lined_notebook`, `modern_grid_notebook`, `heavy_bleedthrough_letter`, `dense_manuscript_bleedthrough`, `millimeter_engineering_pad`, `gz_drafting_sheet`, `ledger_columnar_book`

### Tier-1 (100% GT-Preserving) vs. Tier-2 (`htr_trim` Zero-Hallucination Trimming)
- **Tier-1 Operators:** Water stains & tide-lines, foxing & browning, ink erosion/washout, rubrication, dual-component verso bleed-through, CA corner ink bleed, end-of-line wet-ink smears, quill ink droplets, rare cat paw prints, deckled folio margins, cockling/gutter/fold warp (`operators_geometry.py`), mats/stamps/watermarks, optical/microfilm capture (`operators_capture.py`).
- **Tier-2 Structural Tears (`ALL_TEAR_FAMILIES`, 16 families in `operators_tears.py`):** `shave_top`, `shave_bottom`, `split_gap`, `line_start_end`, `edge_partial`, `corner`, `diagonal`, `vertical_split`, `knife_trim`, `crumbled_edge`, `fold_split`, `charred_edge`, `ply_peel`, `wormholes`, `worm_gallery`, `sewn_repair`.
- **Tier-2 Pen Strikethroughs (`STRIKE_STYLES`, 9 styles in `operators_strike.py`):** `single`, `double`, `diagonal`, `hatch`, `cross`, `block_cross`, `squiggle`, `zigzag`, `scribble`.
- **Anti-Hallucination Guard (`gt_trimmer.py`):** When Tier-2 damage erases `>40%` of a character's **x-height core**, `trim_line_for_survival_mask()` drops the erased glyph and splits/clips the line polygon so Kraken CTC is never trained to hallucinate missing text.

---

## Module Map

| Module | Role |
|---|---|
| [`pipeline.py`](pipeline.py) | End-to-end Tier-1 / Tier-2 page, line, and glyph degradation pipeline (`degrade_page`, `degrade_line`) |
| [`presets.py`](presets.py) | 15 calibrated domain & notebook presets (`DOMAIN_PRESETS`) + tear profiles |
| [`archival_artifacts.py`](archival_artifacts.py) | Torn/deckled folio edges, water tide-lines, quill droplets, wet-ink smears, cat paw prints, CA corner ink bleed |
| [`illuminated_initials.py`](illuminated_initials.py) | 4 illuminated/*Kadelle*/*ekthetic* initial styles + rare-glyph line synth + real `CC-BY-4.0` swatch substrate quilting |
| [`rubric_apothecary.py`](rubric_apothecary.py) | Red Gothic *Textura/Fraktur* display headings, cobalt/vermilion illuminated initials, and OFL + quill-drawn apothecary symbols (`℞ ʒ ℥ ℈ ℔`) |
| [`stroke_engine.py`](stroke_engine.py) | General Vector Stroke & Virtual Quill Engine (7 historical `VIRTUAL_SCRIBES`, Hershey/EMS SVG plotter loader, universal TTF-to-skeleton extractor, native TTF outline nudger, real-glyph crop/`AllographBank` vectorizer, trigram contextual cursive joining) |
| [`alchemical_strokes.py`](alchemical_strokes.py) | Multi-topology 16c-17c vector stroke definitions (2-4 historical ductus variants each across all 48 alchemical, planetary, element, reagent, zodiac, apothecary & archival symbols) |
| [`alchemical_symbols.py`](alchemical_symbols.py) | End-to-end commercial-safe Kassel *Alchemica* synthetic line dataset generator (`render_mode="hybrid_stroke"` + optional `real_glyph_bank_dir` vectorization) |
| [`line_splice.py`](line_splice.py) | Seamless real-line splicing & Kraken polygon-mask continuity (`seamless_splice_line`, `seamless_feather_concat`, `inpaint_polygon_mask_to_paper`, `apply_continuous_polygon_mask`) |
| [`bleedthrough_dense.py`](bleedthrough_dense.py) | High-density multi-column line packing + dual-component Beer-Lambert bleed-through + rule-snapped baselines |
| [`operators_substrate.py`](operators_substrate.py) | Paper/parchment/papyrus fiber textures, stains, foxing, and all 10 procedural `NOTEBOOK_PAPER_STYLES` |
| [`operators_ink.py`](operators_ink.py) | Ink washout, iron-gall corrosion, rubrication, and verso bleed-through physics |
| [`operators_tears.py`](operators_tears.py) | 16 text-aware & leaf-level tear/hole/peel/sewn-repair morphologies |
| [`operators_strike.py`](operators_strike.py) | 9 historical pen cancellation & strikethrough styles |
| [`operators_geometry.py`](operators_geometry.py) | Cockling, gutter curve, fold creases, and coupled image+XML geometric warping |
| [`operators_capture.py`](operators_capture.py) | Scanner lighting, lens blur, JPEG/microfilm capture artifacts |
| [`gt_trimmer.py`](gt_trimmer.py) | Zone-aware Tier-2 character & polygon trimming (Zero-Hallucination invariant) |
| [`asset_bank.py`](asset_bank.py) | Zero-leakage real hole & substrate tile harvester (`collect_eval_quarantine_stems`) |
| [`noise.py`](noise.py) | Fast pure NumPy/OpenCV `fbm2d`, `smooth_noise_1d`, `tear_path`, and Poisson-cluster samplers |

---

## Quick Usage Examples

### Archival Realism Pass + CA Corner Bleed
```python
from rediscover.ocr.synthetic.archival_artifacts import apply_archival_realism_pass
from rediscover.ocr.synthetic.illuminated_initials import synthesize_illuminated_block

blk = synthesize_illuminated_block(
    ["Österreichische Artzeney-Ordnung ¶ 4 (§ 9, † 1665)", "Man nehme ½ Pfund Quecksilber..."],
    style="kadelle_kanzlei",
    use_real_swatches=True,
    seed=42,
)
realistic_bgr, meta = apply_archival_realism_pass(
    blk["image"],
    lines=blk["lines"],
    irregular_edges=True,
    corner_bleed=True,
    water_stains=True,
    wet_ink_smear=True,
    ink_droplets=True,
    cat_paw_prob=0.05,
    seed=42,
)
```

### Dense Millimeterpapier / Notebook Bleed-Through Page
```python
from rediscover.ocr.synthetic.bleedthrough_dense import synthesize_high_density_page

page = synthesize_high_density_page(
    recto_lines,               # list of (crop_bgr, gt_text)
    verso_lines=verso_lines,
    paper_ruling="millimeter_paper",
    line_alignment="snapped",  # "snapped" | "freeform" | "mixed" | "auto"
    bleedthrough_opacity=(0.30, 0.55),
    seed=42,
)
# page.image_bgr, page.lines (exact PackedLineGT), page.pagexml
```

For full curriculum training recipes, quarantine rules, and CLI commands (`rediscover synth-calibrate`, `scripts/generate_synthetic_damage.py build-set`), see **[TRAINING_GUIDE.md](TRAINING_GUIDE.md)** and **[`docs/FINETUNING_RECIPE.md`](../../../../docs/FINETUNING_RECIPE.md)**.
