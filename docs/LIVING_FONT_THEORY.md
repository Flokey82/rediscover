# Per-Scribe Allograph "Living Font" — Theory, Paleographic Masking & Cross-Author Style Blending

> **Module:** `src/rediscover/ocr/synth_lab/allograph_font.py`
> **CLI Commands:** `rediscover synth-font-prior`, `synth-font-harvest`, `synth-font-blend`, `rediscover synth-font-render`
> **Compute Profile:** 100% Pure CPU (`NumPy` + `OpenCV` + `PIL`), zero GPU required, strict zero-leakage & automated license provenance.

---

## 1. Motivation: Why Historical HTR Needs a "Living Font"

Training robust Handwritten Text Recognition (HTR) and layout segmentation models for premodern manuscripts faces three structural bottlenecks that standard data augmentation cannot solve:

1. **Computer fonts fail paleographically:** Rendering historical text with modern digital fonts (even "medieval" TrueType fonts) produces identical rubber-stamped glyphs with uniform stroke thickness, uniform kerning, and modern letterforms. Recognizers trained on computer-font data rapidly overfit to font regularity and collapse on real scribes.
2. **Real human-transcribed corpora are scarce and lexically skewed:** Many historical hands (e.g., 3rd-c. BCE Greek papyri, Cairo Genizah physicians' cursive, or rare medieval apothecary codices) have only a few dozen human-transcribed lines. Rare characters (Hebrew final *pe* `ף`, *tet* `ט`, Greek `ξ`/`ψ`, Latin `q`/`x`/`z`) and out-of-vocabulary pharmacological or technical terms are severely underrepresented.
3. **Pure neural handwriting generators carry provenance & hallucination risks:** Few-shot diffusion handwriting models (such as One-DM or DiffusionPen) require heavy GPU training, can hallucinate paleographically impossible strokes, and blur training-data licensing boundaries.

The **Living Font** resolves all three by treating **real human-penned letter instances (allographs)** harvested strictly from human-transcribed ground truth as a **non-parametric, compositional generative model**. Given *any* arbitrary historical string — an unattested medieval medical recipe, rare drug compound, or balanced rare-character drill — it renders genuinely handwritten lines where every occurrence of a letter draws a *different* real scribal variant, with 100% exact character boxes, baseline polylines, and upstream license provenance.

```mermaid
flowchart LR
    A["Human-GT Manuscripts<br/>(eval-quarantined)"] --> B["Word-Gap + Monotonic Char DP<br/>(or CTC Forced Alignment)"]
    B --> C["24x24 Medoid<br/>Outlier Pruning"]
    C --> D["Ensemble Consensus<br/>Support Masking"]
    P["Generalized Per-Script Prior<br/>(Empirical Bayes Fallback)"] -.->|"n < 10 rare chars"| D
    D --> E["Per-Scribe AllographBank<br/>(with License Provenance)"]
    E --> F["Cross-Author Similarity<br/>& Style Blending"]
    E --> G["Living Font Renderer<br/>(Anti-Repeat + Scribal Jitter)"]
    F --> G
    G --> H["Wave 7+ Archival Composer<br/>(Real Swatches, Curves, 3D Curl, Defects)"]
```

---

## 2. Zero-Feedback Character Harvesting (Dual Alignment Backend)

To preserve Rediscover's **Zero OCR Feedback Loop** invariant, allographs are harvested **strictly from human ground-truth transcriptions** — never from unverified OCR predictions — and every source page is checked against `load_eval_exclude_stems(Path("data/eval"))` so `eval_overlap_count == 0`.

### Backend A: Pure-CPU Monotonic Word + Character DP (`harvest_allograph_bank`)
Designed for discrete and semi-joining historical scripts (Hebrew square/semi-cursive, Byzantine & Ancient Greek, Medieval Latin, Coptic, Armenian, Ethiopic, Slavonic):

1. **Script-Aware Normalization:** Combining diacritics (e.g., Hebrew *niqqud*/cantillation `U+0591–U+05C7`, Greek combining accents) are stripped strictly for base-letter slot alignment while preserving distinct final letterforms (Hebrew `ך ם ן ף ץ`, Greek `ς`).
2. **Line Rectification & Ink-Only Extraction:** Slight line slant is deskewed and source paper is removed via local background division (`extract_ink_layer`), leaving pure ink optical density $\alpha \in [0, 1]$ with zero background rectangle.
3. **Word-Level Gating First:** Detecting inter-word whitespace gaps and aligning whole words before touching individual characters eliminates over 95% of cumulative left-to-right drift. Words whose average character pitch deviates implausibly (e.g., medieval Latin suspension abbreviations or justification-stretched Hebrew letters) are skipped cleanly without discarding the rest of the line.
4. **2-Pass EM Template-Guided Character DP:** Inside each validated word (reversed visually for RTL scripts such as Hebrew so visual left-to-right $x$-order matches character slots), Pass 2A performs a fast bootstrap harvest using **ink-valley depth**, **script-aware relative width priors** (with tightened floors on wide 3-minim letters like `m`/`w`), and **pitch consistency**. Pass 2B then projects the scribe's own Pass-2A consensus letter templates (+ `ScriptConsensusPrior` for rare letters) into `16 px`-tall 2D body strips alongside scribe-learned empirical letter widths and re-aligns every word via vectorized `cv2.matchTemplate` (`TM_CCOEFF_NORMED`) inside the DP — splitting tightly kissing letters (such as Gothic `e`+`x` or `m`+`n`) cleanly at their true paleographic boundary even when no white valley exists.
5. **Adjacent-Line Bleed Stripping & Aspect-Preserving Medoid Pruning:** Connected-component filtering (`_strip_detached_adjacent_line_ink`) removes disconnected ascender/descender intrusions from adjacent lines above or below across all scripts (preserving real connected descenders like `g p q y f x`). Surviving crops are embedded into `24×24` space and ranked by combined cosine + L1 + aspect-ratio + height distance to the medoid template, pruning ~18% outliers while keeping sharp, diverse scribal variants.

### Backend B: CTC Forced-Alignment Importer (`harvest_from_char_boxes`)
For joining cursive scripts (Arabic, Syriac, Devanagari, German *Kurrent*) where adjacent letters connect physically via baseline ligatures, `harvest_from_char_boxes` ingests pre-aligned character or PAW (Piece-of-Arabic-Word) bounding boxes from forced CTC alignment against human ground truth into the exact same `AllographBank` format.

---

## 3. Ensemble Consensus Support Masking ("Astro-Stacking" for Paleography)

Even with clean dynamic programming, medieval scribes write closely: an occurrence of Hebrew `'א'` or Latin `'a'` occasionally touches its left or right neighbor, leaving a tiny stray stroke tip along the crop edge. Simple morphological cropping cannot tell whether an edge stroke belongs to the letter itself or to an adjacent letter.

### Core Statistical Insight
Across $N$ harvested occurrences of the same character $c$ from a scribe (say $N = 20\text{–}50$):
- The **true letter strokes** of $c$ appear consistently in the same relative position across roughly **40%–95%** of occurrences.
- **Neighbor-letter overlap** occurs randomly from different adjacent characters and appears at any given outer-edge pixel in only **5%–15%** of occurrences.

This is mathematically analogous to **Lucky Imaging / ensemble stacking** in astrophotography: signal adds coherently while random neighbor interference averages toward zero.

### Algorithm (`_apply_consensus_envelope_mask`)
1. **Anchored Micro-Registration:** All occurrences of character $c$ are placed onto a shared canvas anchored at `(horizontal_ink_centroid, baseline_y)`, then refined by a small `±4 px` 2D cross-correlation shift against the pixelwise median template.
2. **Consensus Ink-Presence Heatmap:** At every pixel $(y, x)$ we combine binary ink presence and mean alpha:
   $$M_{\text{doc}}(y, x) = 0.68 \cdot \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}\bigl[\alpha_i(y,x) > \tau\bigr] \;+\; 0.32 \cdot \frac{1}{N}\sum_{i=1}^{N} \alpha_i(y,x)$$
3. **Dilated Soft Support Envelope (Zero Blurring!):** Rather than replacing glyphs with the blurry average $M_{\text{doc}}$, we threshold $M_{\text{doc}} \ge \tau_{\text{low}}$ and **dilate generously** (`r = 3 px`) to build a support envelope $E_c$ with a soft `1.8 px` exterior falloff.
   - **Inside $E_c$:** support weight is identically **`1.0`**, so 100% of each individual allograph's unique handwritten quirks, serifs, and stroke textures survive completely untouched.
   - **Outside $E_c$:** disconnected neighbor fragments (>65% outside $E_c$) and stray edge bleed are cleanly attenuated to zero, and the crop bounding box + `advance_px` tighten around the clean letter.

---

## 4. Hierarchical Empirical Bayes Shrinkage (Document-First + Script-Prior Fallback)

Pure document-level stacking works brilliantly for frequent letters ($n_c \ge 10$), but breaks down on **rare letters** in short manuscripts (e.g., a 30-line Cairo Genizah fragment containing only 2 occurrences of Hebrew final *pe* `ף` or 3 occurrences of Latin `q`). With $n_c = 2$, a touching neighbor appears in 50% of samples and cannot be distinguished from the true letter.

Conversely, always using a generic cross-corpus mask would wash out a specific scribe's unique pen slant, ascender proportions, or regional ductus on common letters.

### Document-First Empirical Bayes Rule
We resolve this trade-off with classic **Empirical Bayes hierarchical shrinkage**, pairing each document's local map $M_{\text{doc}}(c)$ with a generalized per-script prior $M_{\text{script}}(c)$ (`ScriptConsensusPrior`) pooled across multiple manuscripts in a canonical `(64×64)` baseline-anchored coordinate frame (`anchor_x=32, anchor_y=44, body_h=30`):

$$M_{\text{eff}}(c) = \begin{cases} M_{\text{doc}}(c), & n_c \ge n_{\text{thresh}} \;\; (\text{default } n_{\text{thresh}} = 10,\; 100\%\text{ scribe-specific}) \\[6pt] w_{\text{doc}}(n_c)\, M_{\text{doc}}(c) + \bigl(1 - w_{\text{doc}}(n_c)\bigr)\, M_{\text{script}}(c), & n_c < n_{\text{thresh}} \text{ and prior available} \end{cases}$$

where the shrinkage weight smoothly interpolates by sample count:

$$w_{\text{doc}}(n_c) = \frac{n_c}{n_c + k} \qquad (k = 6.0)$$

- When $n_c \ge 10$: **100% document-specific** (`doc_only`) — zero dilution of the scribe's unique hand.
- When $n_c = 3$: $w_{\text{doc}} = 33\%$ document + $67\%$ script prior (`prior_blended`) — rare letters immediately inherit a clean structural envelope that strips neighbor bleed.
- When $n_c < 5$ and no script prior is provided: trimming is safely skipped rather than risking over-clipping.

### Paleographic Foot-Baseline Snapping
Source PAGE-XML baselines can jitter vertically by several pixels across mixed manuscripts. After consensus trimming, standard baseline-sitting alphabetic letters anchor their `baseline_y` smoothly to their physical 94th-percentile ink foot (`0.85 * y_foot + 0.15 * baseline_y`), while explicitly exempting true **descenders** (`g j p q y f`, Greek `β γ ζ η μ ξ ρ ς φ χ ψ`, Hebrew `ך ן ף ץ ק`, Coptic `ϥ ϧ ϩ ϫ ϭ ϯ`) — which clamp their baseline inside the bowl-to-stem band (`44%–80%` of primary ink height) so noisy descenders never sink — and **high-hanging letters** (Hebrew *yod* `י`). This eliminates vertical character bounce without flattening authentic descenders.

### Template-Overlay Broken-Glyph, Rival-Confusion & Bigram-Fusion Gates (`audit_bank_glyph_integrity`)
Even after medoid pruning, rare characters (`n = 1–4`) or tightly kissing letter pairs can occasionally harbor a mis-sliced ornament, a 2-minim cropped `'m'` masquerading as `'n'`, or a fused 2-letter crop (such as Gothic `'ex'` harvested as `'x'`). Three complementary canonical `(64×64)` template checks guard against all three failure modes:
1. **Single-Template Integrity (`_prune_broken_glyphs_against_template`):** overlays every glyph against its effective consensus template `M_eff(c)` (`±5 px` shift-tolerant cosine + soft IoU), pruning severe shape diversions (`cosine < 0.57` or `soft_iou < 0.25`).
2. **Cross-Character Rival-Confusion Gate (`_prune_rival_confused_glyphs`):** checks every glyph against all other well-attested same-case templates in the bank (exempting authentic paleographic twins such as `u/n`, `u/v`, `i/l`, `ד/ר`, `ה/ח`), pruning variants that match a different letter decisively better (`Δcos >= +0.08` and `Δiou >= +0.05`).
3. **Neighbor-Context Bigram-Fusion Gate (`_prune_fused_bigram_glyphs`):** uses each glyph's recorded visual neighbors (`left_char`, `right_char`) to synthesize tight 2-letter composite templates `M[left_char + c]` and `M[c + right_char]` on the fly, pruning any crop that matches its fused neighbor bigram decisively better than its single-letter template (`Δcos >= +0.055` and `Δiou >= +0.065`). `audit_bank_glyph_integrity()` surfaces a ranked integrity report for visual inspection.

---

## 5. Cross-Author Paleographic Similarity & Style Blending

Once each scribe/manuscript bank holds canonical `(64×64)` consensus templates $M_c$, we unlock two complementary capabilities: **quantitative paleographic comparison** and **multi-scribe style synthesis**.

### 5.1 Quantitative Letterform Similarity (`compare_allograph_banks`)
For every character $c$ shared between Scribe $A$ and Scribe $B$, we compute four complementary paleographic metrics:

| Component | Weight | What It Measures |
|---|---:|---|
| **Shift-tolerant Shape Cosine** | `0.50` | Peak normalized inner product of $M_A(c)$ and $M_B(c)$ over `±3 px` micro-shifts |
| **Soft IoU** | `0.25` | $\sum \min(M_A, M_B) / \sum \max(M_A, M_B)$ — penalizes missing or extra stroke loops |
| **Aspect Ratio Similarity** | `0.15` | $1 - |\ln(\text{AR}_A / \text{AR}_B)| / 1.2$ — distinguishes condensed Gothic vs. round Carolingian |
| **Stroke-Width Similarity** | `0.10` | Normalized distance-transform pen nib radius comparison |

Per-character scores are aggregated with $\sqrt{\min(n_A, n_B)}$ weighting so well-attested letters dominate over noisy singletons, yielding an overall similarity score in $[0, 1]$ plus ranked lists of the **most similar** and **most divergent** letterforms.

#### Empirical Validation Across Real Centuries (Zero Date Metadata!)
Running `build_bank_similarity_matrix` across Rediscover's multi-century corpora automatically recovered known historical script clusters directly from raw glyph pixels:
- **Latin (9th–15th c.):** The two 13th-century Gothic codices (`13c_gothic_onb3891` ↔ `13c_paris_bible`) achieved the highest similarity (**`0.81`**), cleanly highlighting `m (0.62)`, `a (0.66)`, and `c (0.67)` as the classic Carolingian-to-Gothic letterform shifts.
- **Byzantine Greek (10th–16th c.):** Same-monastery Mount Athos hands (`14c_stavronikita` ↔ `15c_stavronikita` = **`0.79`**) and late Byzantine/Renaissance hands (`15c_stavronikita` ↔ `16c_eparchos` = **`0.79`**) formed a smooth chronological gradient separated from early 10th-century Palatine minuscule (`0.58–0.62`).

### 5.2 Multi-Scribe Style Blending (`blend_allograph_banks`) & License-Aware Scouting (`scout_and_build_hybrid_fonts`)
Single-scribe synthetic lines can still be *too consistent* — and individual manuscripts often lack enough samples of rare letters (`x`, `k`, `z`, `ψ`, `ף`). **`scout_and_build_hybrid_fonts()`** automates the end-to-end discovery workflow:
1. **License-Aware Partitioning (Clean License Inheritance):** By default (`license_policy="same_license"`), candidate manuscripts are partitioned strictly by identical normalized parent license (`CC-BY-4.0` with `CC-BY-4.0`, `CC0-1.0` with `CC0-1.0`, `CC-BY-NC-SA-4.0` with `CC-BY-NC-SA-4.0`) so every generated hybrid font cleanly inherits its parent license without viral downgrading. Alternative policies support `"commercial_safe"` (prioritizing identical licenses first while allowing `CC0`+`CC-BY` merges) or an explicit opt-out escape hatch (`--ignore-license` / `ignore_licenses=True` / `license_policy="any"`) that clusters purely by paleographic similarity while still accurately recording the combined derivative license & full upstream attributions.
2. **Automatic Hand-Style Profiling (`describe_hand_style`) & Complete-Linkage Clustering:** Every bank is automatically profiled from raw glyph pixels (zero date/catalog metadata!) across **forward slant angle**, **ascender-to-x-height ratio**, **pen-nib stroke weight**, and **vertical shaft dominance**, yielding an interpretable paleographic archetype (`heavy_upright_compact_bookhand`, `heavy_upright_tall_bookhand`, `slanted_fine_cursive`, `upright_fine_minuscule`, `tall_fine_minuscule`). `scout_and_build_hybrid_fonts()` uses **complete-linkage** clustering (`all_pairs >= min_similarity`, default `0.74`) plus a **hand-style compatibility gate** (`min_style_similarity = 0.72`, opt-out via `--allow-mixed-styles`) so upright Gothic bookhands never mix with slanted Humanist cursive, then rescales donor glyphs to a shared true core x-height, harmonizes tonal curves & CIE L\*a\*b\* ink chromaticity, and selects the **highest-ranking variants** across three blending regimes:

| Mode | Selection & Sampling Mechanism | Training & Research Use Case |
|---|---|---|
| **`similar`** | Retains donors with similarity $\ge \tau_{\text{sim}}$ to the anchor scribe, weighted by $\text{sim}^2$. | Generates a **historically plausible unseen scribe** from the same paleographic school/century with rich coverage of rare letters. |
| **`chimera_per_char`** | Deterministically assigns each character $c$ to a single donor scribe (e.g., Gothic vertical shafts + Carolingian round bowls). | Invents a **coherent fictional scribe** whose exact combination of letterforms never existed — testing compositional generalization. |
| **`diverse`** | Retains all donors with divergent-favoring weights $(1.15 - 0.65 \cdot \text{sim})$ and interleaves donors round-robin per letter. | Produces an **intentionally less homogeneous, eclectic hand** where repeated letters shift across styles mid-line — maximum anti-overfitting pressure. |

### 5.3 Composite Glyph Quality Ranking & Probabilistic Sampling (`quality_score`, `quality_power`)
Every harvested and blended `AllographGlyph` is scored with a composite paleographic **`quality_score ∈ [0, 1]`** combining template fidelity (`0.42`), normalized edge sharpness (`0.20`), DP alignment confidence (`0.20`), and rival-letter safety margin (`0.18`), and variants are stored sorted **best-first**. During rendering (`render_living_font_line`), variants are sampled probabilistically with **quality weighting + gentle usage decay + strict anti-repeat**:

$$w_i = \frac{\max(0.15,\; q_i)^{\beta}}{1 + 0.65 \cdot u_i} \qquad (\text{default } \beta = \texttt{quality\_power} = 2.5)$$

where $u_i$ is how many times variant $i$ has already been used on the line (and $i \ne i_{\text{prev}}$ whenever $\ge 2$ variants exist). Museum-grade top variants appear most often while quirkier authentic allographs still appear organically without rubber-stamping.

### 5.4 Tier-1 & Tier-2 Gap Backfilling (`backfill_missing_glyphs`)
When a manuscript or hybrid bank lacks rare characters (e.g., medieval capitals `B, F, K`, Latin macrons/ligatures `ā, ē, æ, œ`, polytonic Greek accents `ἄ, ῇ`, or cross-language `w`), `backfill_missing_glyphs()` fills gaps cleanly at **0% GPU** without generative hallucination via a 5-stage paleographic cascade:
1. **Tier 1 — Style-Adapted Cross-Donor Borrowing:** Selects the most style-compatible **license-compliant** donor bank (`license_policy="same_license"` by default, or `"commercial_safe"`, or `--ignore-license` escape hatch), and physically adapts each borrowed real glyph into the target scribe's `describe_hand_style()` profile — **exact core x-height rescale**, **baseline-anchored slant shear** (`target_slant - donor_slant`), **sub-pixel pen-nib stroke weight thicken/thin**, and **tonal-curve harmonization** (`origin_id="backfill_adapted::..."`).
2. **Tier 2a — Diacritic & Polytonic Accent Synthesis:** Decomposes precomposed characters via Unicode NFD (`ā, ē, ō, ū, é, ç`, Greek `ά, ἄ, ῆ, ῇ`). First harvests **real scribe-drawn diacritic strokes** directly from any existing accented glyphs in the bank (`_harvest_diacritic_bank`, isolating above-crown / sub-baseline mark components); falls back to quill-nib-matched organic strokes (matching `core_xheight_px`, `stroke_weight`, `slant_deg`, and tonal density) when a mark is unattested (`origin_id="diacritic_synth_harvested::..."` / `"diacritic_synth_nib::..."`), including multi-mark Polytonic Greek breathing + accent/perispomeni + iota subscript layout.
3. **Tier 2b — Paleographic Compounds & Ligatures:** Synthesizes `w`/`W` (*double-u* `v+v`/`u+u` or `V+V`/`U+U`), `æ`/`Æ` (`a+e`), `œ`/`Œ` (`o+e`), and `ĳ`/`Ĳ` (`i+j`) directly from distinct variants of the target scribe's own pen (`origin_id="compound_synth::..."`).
4. **Tier 2c — Stroke-Preserving Homomorphic Small-Caps:** For structurally homomorphic capitals **only** (Latin `C,K,O,P,S,U,V,W,X,Y,Z`; Greek `Κ,Ο,Τ,Χ` — deliberately never faking non-homomorphic pairs like `a→A`, `b→B`, `g→G`, `r→R`), scales the scribe's own lowercase letter to capital height while counteracting stroke-width bloat via safe sub-pixel erosion (`origin_id="smallcaps_synth::..."`).
5. **Tier 2d — Historically Exact Medieval Allograph Equivalents:** When still missing, maps medieval Latin interchangeable pairs (`U↔V`, `I↔J`, `origin_id="medieval_equiv_synth::..."`). Can run with zero external donors (`donor_banks=()`) for pure zero-contamination self-completion.

---

## 6. Measured Inter-Letter Spacing, Vertical Cadence & Natural Rendering Physics

### 6.1 Measuring Real Scribal Cadence (`spacing_stats`)
During harvesting, every cleanly segmented consecutive character pair $(c_i, c_{i+1})$ inside a word yields two paleographically informative physical measurements directly from the manuscript:
- **Horizontal Inter-Letter Distance ($\Delta x_{\text{gap}} = x_{0,i+1} - x_{1,i}$):** median gap, dispersion ($\sigma_{\Delta x}$), 10th/90th percentiles, touching/kissing rate ($\text{frac}(\Delta x \le 1\,\text{px})$), and empirical **per-bigram kerning offsets** (`bigram_dx_median_px`) for frequent pairs.
- **Vertical Letter-to-Letter Variation ($\Delta y_{\text{step}} = y_{\text{foot}, i+1} - y_{\text{foot}, i}$):** measured strictly across baseline-sitting non-descender letters (`dy_step_std_px`, `dy_step_iqr_px`, `dy_offset_std_px`). Formal ruled bookhands exhibit tight vertical discipline ($\sigma_{\Delta y} \approx 1\text{–}2\,\text{px}$), whereas rapid cursive or unruled marginal hands show wider vertical bounce ($\sigma_{\Delta y} \approx 2.5\text{–}5\,\text{px}$).

These statistics are stored in `AllographBank.spacing_stats`, compared in `compare_allograph_banks` (`spacing_similarity`), blended in `blend_allograph_banks` (slightly widening dispersion in `diverse` mode for organic irregularity), and used to drive realistic rendering automatically!

### 6.2 Rendering Physics & Wave 7+ Full-Page Pipeline
When `render_living_font_line` synthesizes a novel phrase:
- **Anti-repeat variant sampling** ensures consecutive occurrences of any letter never reuse the identical bitmap when $\ge 2$ variants exist (preferring least-used variants for rich diversity).
- **Per-glyph tonal curve, CIE L\*a\*b\* & script-aware neighborhood x-height harmonization:** During harvesting, each glyph is checked against the rolling local x-height of script-specific core anchor letters on the same line (Latin `acemnorsuvwxz`, Greek `αεικμνοπσςτυω`, Hebrew's 20 core square letters excluding `י`, `ל`, and descenders) to catch per-line or curved-folio perspective scale drift while keeping authentic ascender (`b d h l ל`) and tiny-letter (`י`) proportions intact. Across multi-manuscript hybrids, donors align by **measured true core x-height** (preventing tall-ascender scripts like Carolingian from shrinking lowercase letters relative to Gothic) followed by gentle per-character height-outlier pulling, midtone optical-density gamma nudging (`p50/p92`), and CIE L\*a\*b\* / HSV saturation ink harmonization (`±2.5` L\*a\*b\* inkwell variation).
- **Data-driven horizontal & vertical jitter:** combines slow undulating random-walk baseline drift (`baseline_drift_px`), independent per-letter vertical bounce (`vertical_jitter_px`, auto-calibrated from the scribe's measured `dy_step_std_px` or overridden via `--vertical-jitter`), and empirical horizontal spacing + bigram kerning + jitter (`horizontal_jitter_px` / `--horizontal-jitter`, allowing realistic tight letter kisses when `touch_rate` is high), alongside subtle per-glyph tilt (`±2.2°`), scale jitter, mild elastic warp, and screen-mode compositing where serifs kiss.
- **Direct Wave 7+ Composition:** Every rendered line is a standard `IsolatedLine` (with exact baseline, polygon, logical Unicode `text`, and optional `char_boxes`), plugging straight into `compose_multi_orient_page()` alongside real zero-leakage tiled parchment swatches (`408` swatches, `250` real leaf contours), curved/arced/wavy margins, anisotropic quill feathering, palimpsest undertext, non-text diagrams, conservation tape/glare/straps, 3D normal-map fold lighting + exact analytic 3D page curl (`< 0.25 px` inverse error), and B&W microfilm artifacts.

---

## 7. Scientific & Legal Safeguards

1. **Zero-Leakage Quarantine:** Every harvested bank and script prior runs `load_eval_exclude_stems(Path("data/eval"))` and records `zero_leakage_verified` + `eval_overlap_count` in `bank_index.json` / `prior_index.json`.
2. **Separate `synthetic_augmented: True` Weights:** Living Font data is strictly quarantined into separate synthetic-hardened checkpoints — never mixed into clean human-GT reference models — and every downstream model must win zero-leakage A/B evaluation on held-out real manuscripts before promotion.
3. **Automated Upstream License Provenance & Contamination Guard:** Because cropped allograph bitmaps are pixel-level derivatives of their source scans, `harvest_allograph_bank` automatically resolves each source corpus's upstream license and citation URL from `data/corpora_htr/CATALOG.json` (`license`, `commercial_safe`, `source_attributions`). When pooling priors or blending multiple authors, `combine_licenses()` computes the **strictest combined derivative license** (e.g., `CC-BY-4.0` + `CC-BY-NC-SA-4.0` → `CC-BY-NC-SA-4.0`, `commercial_safe=False`), and passing `--commercial-safe-only` / `commercial_safe_only=True` raises an explicit error rather than silently contaminating a commercial-safe alphabet with NC/SA data.

---

## 8. Quickstart CLI Reference

```powershell
# 1. Build a generalized commercial-safe per-script consensus prior across multiple corpora
rediscover synth-font-prior data\corpora_htr\latin_onb_2160_9c_carol data\corpora_htr\latin_onb_3891_13c data\corpora_htr\latin_paris_bible_gothic --script latin --commercial-safe-only -o data\synth_living_font_priors\latin_prior_ccby

# 2. Harvest a per-scribe Living Font bank (with visual alphabet contact sheet & license badge)
rediscover synth-font-harvest data\corpora_htr\latin_onb_2160_9c_carol --script latin -o data\eval\synth_living_font_preview\latin_carol_bank

# 3. Scout paleographically similar hands (same parent license by default; --ignore-license to opt out) & build quality-ranked hybrids
rediscover synth-font-scout bank_9c bank_13c_a bank_13c_b bank_15c --license-policy same_license -o data\eval\synth_living_font_preview\scouted_hybrids

# 4. Backfill missing letters (Tier-1 style-adapted donors + Tier-2 diacritics, ligatures, small-caps & medieval equivs)
rediscover synth-font-backfill bank_gothic bank_cursive --license-policy same_license -o data\eval\synth_living_font_preview\gothic_filled

# 5. Compare paleographic similarity across scribes & blend into a new chimera / diverse hand
rediscover synth-font-blend bank_9c bank_13c bank_15c --mode chimera_per_char --commercial-safe-only -o data\eval\synth_living_font_preview\chimera_latin

# 6. Render brand-new historical phrases & compose a full Wave 7+ multi-orientation manuscript page
rediscover synth-font-render data\eval\synth_living_font_preview\latin_carol_bank --text "recipe oleum et mel pro dolore capitis" --compose-page -o data\eval\synth_living_font_preview\rendered
```

---

## 9. Roadmap: Cursive Scripts & Next-Wave Improvements

While discrete and semi-joining scripts (Medieval Latin, Polytonic Greek, Medieval Hebrew, Coptic, Armenian, Ethiopic) now work end-to-end at 0% GPU, the following upgrades remain queued on `OCR_ROADMAP.md` (`§14.6`):

### 9.1 Joining & Cursive Scripts (Arabic, Syriac, Devanagari, German *Kurrent*)
1. **CTC Forced-Alignment Harvester Bridge (Post-Wave 6):** Extract exact character & PAW boxes from Wave 6 `PP-OCRv6` / Kraken `(T, C)` log-probs forced-aligned strictly against **human ground-truth transcripts** (zero OCR feedback loop!) and feed directly into `harvest_from_char_boxes()`.
2. **Arabic & Syriac Contextual Shaping + PAW Grafting:**
   - Bucket glyphs by contextual joining form (`iso / init / med / fin`) via Unicode joining rules.
   - Harvest atomic **PAW (Piece-of-Arabic-Word) & calligraphic ligature chunks** (`لا`, `لم`, `في`, Syriac *Taw-Alaph*) for natural *Naskh* / *Nastaʿlīq* / *Riqʿa* / *Serto* flow.
   - Measure entry/exit stroke anchor heights `(y_in, y_out)` per positional glyph and bridge joining seams with ink-density-matched sub-pixel *kashida* connectors.
   - Optionally separate *rasm* skeletons from floating *iʿjām* dot clusters (`1/2/3` dots) and *ḥarakāt* / Syriac *seyame*.
3. **Devanagari *Shirorekhā* & Conjunct *Akṣara* Harvesting:** Segment complete grapheme clusters (*akṣaras*: consonant + virama conjuncts + *mātrā* signs), anchor to the hanging *shirorekhā* topline, and bridge continuous word-wide headline bars.
4. **German *Kurrent* / *Sütterlin* & Cursive Bigram Grafting:** Harvest top-K ligature bigrams (`ch`, `ck`, `st`, `sch`, `qu`, `en`, `er`, Greek `στ`/`ου`, Hebrew `אל`) alongside entry/exit upstroke tangent matching.

### 9.2 Quality, Coverage & Downstream Training Integration
5. **Opt-In `preserve_diacritics=True` in `harvest_allograph_bank`:** Keep precomposed accents intact during DP harvesting so `_harvest_diacritic_bank()` extracts 100% real scribe-drawn accents and Greek breathings directly from the folio before falling back to quill-nib synthesis.
6. **Versioned Commercial-Safe Scribe Library:** Scout and backfill clean `CC0` / `CC-BY-4.0` / `PDM` banks across Latin, Greek, Hebrew (`Sofer Mahir` / `Tikkoun Sofrim`), Arabic, and Syriac.
7. **Tier-3 `[EXPERIMENTAL]` Ultra-Tiny `GlyphFlow` ONNX (`glyph_flow_experimental.py`):** Minimal pure-CPU `onnxruntime` Content-Bridge Rectified-Flow `64×64` UNet (`~2.2M` params → `~8.4 MB` `.onnx`, ~`120–275 ms/glyph` on CPU, zero PyTorch/ComfyUI at runtime) trained on open SIL OFL-1.1 / Apache-2.0 fonts + `CC-BY-4.0`/`CC0` manuscript banks strictly as an experimental fallback for unattested non-homomorphic capitals (`B, D, G, H, R`) (`origin_id="glyphflow_experimental::..."`, strictly quarantined to experimental / `synthetic_augmented: True` weights).
8. **Wave 7+ Full-Page Training & Zero-Leakage A/B Gating:** Compose Living Font OOV historical-vocabulary pages through the Multi-Orientation Composer + Archival Defects/3D Curl pipeline, verify `Realism Alignment Score ≥ 80/100` via `rediscover synth-calibrate`, and run strict zero-leakage A/B benchmarks for `blla_wave5` and `*_synth` recognizers before promotion.
