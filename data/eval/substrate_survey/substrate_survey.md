# Rediscover Archival Substrate & Physical-Defect Atlas

- **Total Manuscript Pages Surveyed:** `1471` (`train_pool`: `951`, `eval_pack`: `520`)
- **Scripts / Paleographic Traditions Covered:** `17` across `79` corpora/collections
- **Zero-Leakage Real Substrate Library:** `408` clean ink-free swatches (`<0.5%` ink) + `250` torn/irregular leaf contours (`eval_overlap_count = 0`)

## Script → Empirical Substrate Material, Framing & Defect Matrix

| Script / Tradition | n | Dominant Material (share) | Top Framing | CIE L* / a* / b* (p50) | Crease | Water | Foxing | Laid | Bleed | HF Grain | Aniso |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `greek_byzantine` | 265 | `foxed_parchment` (43%) | `dark_cradle` (62%) | 86.3 / +0.0 / +15.0 | 69% | 34% | 96% | 8% | 46% | 5.88 | -0.03 |
| `european_early_modern` | 198 | `foxed_parchment` (32%) | `dark_cradle` (46%) | 89.8 / +0.0 / +10.0 | 66% | 34% | 72% | 21% | 28% | 5.71 | +0.02 |
| `latin_medieval` | 179 | `water_stained_rag` (34%) | `dark_cradle` (51%) | 83.5 / +0.0 / +11.0 | 90% | 47% | 93% | 22% | 69% | 5.81 | +0.04 |
| `german_kanzlei` | 148 | `water_stained_rag` (49%) | `full_bleed` (43%) | 79.2 / +0.0 / +7.0 | 89% | 81% | 80% | 60% | 71% | 5.48 | -0.02 |
| `syriac` | 108 | `folded_genizah_rag` (51%) | `dark_cradle` (85%) | 82.3 / +3.0 / +18.0 | 74% | 66% | 100% | 31% | 84% | 5.87 | -0.01 |
| `arabic_naskh` | 105 | `bw_microfilm_scan` (23%) | `dark_cradle` (43%) | 77.2 / +3.0 / +20.0 | 71% | 36% | 62% | 11% | 60% | 5.96 | -0.03 |
| `greek_papyrus` | 72 | `papyrus_fibrous` (62%) | `full_bleed` (42%) | 75.1 / +2.5 / +17.0 | 68% | 72% | 75% | 24% | 90% | 7.16 | +0.15 |
| `hebrew_genizah` | 64 | `water_stained_rag` (41%) | `cudl_blue_mat` (53%) | 67.1 / +3.0 / +19.5 | 48% | 59% | 53% | 28% | 89% | 6.20 | +0.02 |
| `coptic` | 57 | `foxed_parchment` (49%) | `jts_grid` (68%) | 78.4 / +2.0 / +15.0 | 63% | 47% | 100% | 14% | 89% | 5.93 | -0.01 |
| `hebrew_codex` | 46 | `bw_microfilm_scan` (30%) | `full_bleed` (48%) | 79.2 / +0.0 / +13.5 | 100% | 59% | 67% | 15% | 52% | 5.56 | -0.02 |
| `sanskrit_devanagari` | 44 | `pothi_ochre_paper` (95%) | `dark_cradle` (68%) | 56.7 / +13.0 / +26.0 | 64% | 30% | 32% | 57% | 30% | 6.70 | +0.91 |
| `armenian` | 42 | `water_stained_rag` (45%) | `full_bleed` (43%) | 79.6 / +2.0 / +15.0 | 95% | 57% | 67% | 38% | 67% | 6.03 | -0.03 |
| `ethiopic` | 40 | `bw_microfilm_scan` (55%) | `bifolium_spread` (48%) | 95.7 / +0.0 / +0.0 | 92% | 32% | 45% | 18% | 52% | 4.91 | +0.36 |
| `german_kurrent` | 36 | `papyrus_fibrous` (58%) | `dark_cradle` (75%) | 79.6 / +0.0 / +15.0 | 58% | 25% | 50% | 19% | 58% | 6.04 | -0.36 |
| `persian_nastaliq` | 36 | `folded_genizah_rag` (36%) | `full_bleed` (47%) | 80.8 / +2.0 / +18.0 | 89% | 47% | 50% | 31% | 33% | 5.60 | -0.19 |
| `slavonic_cyrillic` | 29 | `water_stained_rag` (59%) | `full_bleed` (76%) | 83.1 / +0.0 / +12.0 | 100% | 72% | 100% | 0% | 62% | 5.51 | -0.09 |
| `other_archival` | 2 | `folded_genizah_rag` (50%) | `full_bleed` (100%) | 84.3 / +1.5 / +8.5 | 100% | 50% | 100% | 0% | 100% | 5.72 | -0.11 |

## Material Archetype Distribution (All Surveyed Scans)

| Material Archetype | Survey Share | Composer Substrate Target | Harvested Swatches |
|---|---:|---|---:|
| `water_stained_rag` | 23.6% | `water_tidemark_rag` | 88 |
| `folded_genizah_rag` | 21.8% | `folded_creased_genizah` | 97 |
| `foxed_parchment` | 21.7% | `foxed_vellum_follicle` | 75 |
| `papyrus_fibrous` | 12.2% | `fibrous_papyrus_tan` | 71 |
| `bw_microfilm_scan` | 10.7% | `clean_laid_rag` | 46 |
| `pothi_ochre_paper` | 3.7% | `fibrous_papyrus_tan` | 1 |
| `dark_aged_parchment` | 3.6% | `stained_damaged_parchment` | 18 |
| `smooth_vellum` | 2.1% | `foxed_vellum_follicle` | 12 |
| `laid_rag_paper` | 0.7% | `clean_laid_rag` | 0 |

## Actionable Generator Tuning Notes by Script

- **`arabic_naskh`** (`n=105`): Materials: `bw_microfilm_scan` 23%, `folded_genizah_rag` 22%, `papyrus_fibrous` 18%; L*=62–100, b*=+0..+27; high water-stain rate (36%) -> boost tidemarks; frequent fold creases (71%) -> boost fold ridges; torn/deckled edges (54%) -> sample irregular leaf contours.
- **`armenian`** (`n=42`): Materials: `water_stained_rag` 45%, `folded_genizah_rag` 33%, `bw_microfilm_scan` 7%; L*=71–91, b*=+0..+19; high water-stain rate (57%) -> boost tidemarks; frequent fold creases (95%) -> boost fold ridges; strong laid paper (38%) -> enable wire/chain lines.
- **`coptic`** (`n=57`): Materials: `foxed_parchment` 49%, `water_stained_rag` 26%, `folded_genizah_rag` 25%; L*=76–86, b*=+11..+20; high water-stain rate (47%) -> boost tidemarks; frequent fold creases (63%) -> boost fold ridges.
- **`ethiopic`** (`n=40`): Materials: `bw_microfilm_scan` 55%, `foxed_parchment` 18%, `folded_genizah_rag` 12%; L*=72–100, b*=+0..+19; high water-stain rate (32%) -> boost tidemarks; frequent fold creases (92%) -> boost fold ridges; strong fiber anisotropy (+0.36) -> directional fiber streaks.
- **`european_early_modern`** (`n=198`): Materials: `foxed_parchment` 32%, `bw_microfilm_scan` 18%, `folded_genizah_rag` 17%; L*=79–93, b*=+0..+14; high water-stain rate (34%) -> boost tidemarks; frequent fold creases (66%) -> boost fold ridges; strong laid paper (21%) -> enable wire/chain lines.
- **`german_kanzlei`** (`n=148`): Materials: `water_stained_rag` 49%, `folded_genizah_rag` 21%, `bw_microfilm_scan` 20%; L*=72–100, b*=+0..+32; high water-stain rate (81%) -> boost tidemarks; frequent fold creases (89%) -> boost fold ridges; strong laid paper (60%) -> enable wire/chain lines.
- **`german_kurrent`** (`n=36`): Materials: `papyrus_fibrous` 58%, `water_stained_rag` 17%, `folded_genizah_rag` 14%; L*=78–86, b*=+12..+20; high water-stain rate (25%) -> boost tidemarks; frequent fold creases (58%) -> boost fold ridges; strong fiber anisotropy (-0.36) -> directional fiber streaks.
- **`greek_byzantine`** (`n=265`): Materials: `foxed_parchment` 43%, `folded_genizah_rag` 22%, `water_stained_rag` 17%; L*=64–91, b*=+5..+20; high water-stain rate (34%) -> boost tidemarks; frequent fold creases (69%) -> boost fold ridges; torn/deckled edges (26%) -> sample irregular leaf contours.
- **`greek_papyrus`** (`n=72`): Materials: `papyrus_fibrous` 62%, `water_stained_rag` 11%, `pothi_ochre_paper` 10%; L*=53–96, b*=+0..+35; high water-stain rate (72%) -> boost tidemarks; frequent fold creases (68%) -> boost fold ridges; strong laid paper (24%) -> enable wire/chain lines; torn/deckled edges (44%) -> sample irregular leaf contours.
- **`hebrew_codex`** (`n=46`): Materials: `bw_microfilm_scan` 30%, `folded_genizah_rag` 24%, `papyrus_fibrous` 22%; L*=71–96, b*=+0..+24; high water-stain rate (59%) -> boost tidemarks; frequent fold creases (100%) -> boost fold ridges.
- **`hebrew_genizah`** (`n=64`): Materials: `water_stained_rag` 41%, `papyrus_fibrous` 19%, `dark_aged_parchment` 19%; L*=57–81, b*=-6..+29; high water-stain rate (59%) -> boost tidemarks; frequent fold creases (48%) -> boost fold ridges; strong laid paper (28%) -> enable wire/chain lines; torn/deckled edges (73%) -> sample irregular leaf contours.
- **`latin_medieval`** (`n=179`): Materials: `water_stained_rag` 34%, `folded_genizah_rag` 25%, `foxed_parchment` 24%; L*=76–91, b*=+6..+18; high water-stain rate (47%) -> boost tidemarks; frequent fold creases (90%) -> boost fold ridges; strong laid paper (22%) -> enable wire/chain lines; torn/deckled edges (21%) -> sample irregular leaf contours.
- **`other_archival`** (`n=2`): Materials: `folded_genizah_rag` 50%, `water_stained_rag` 50%; L*=83–85, b*=+7..+10; high water-stain rate (50%) -> boost tidemarks; frequent fold creases (100%) -> boost fold ridges.
- **`persian_nastaliq`** (`n=36`): Materials: `folded_genizah_rag` 36%, `water_stained_rag` 36%, `papyrus_fibrous` 8%; L*=65–85, b*=+12..+19; high water-stain rate (47%) -> boost tidemarks; frequent fold creases (89%) -> boost fold ridges; strong laid paper (31%) -> enable wire/chain lines; torn/deckled edges (31%) -> sample irregular leaf contours.
- **`sanskrit_devanagari`** (`n=44`): Materials: `pothi_ochre_paper` 95%, `bw_microfilm_scan` 5%; L*=48–79, b*=+19..+30; high water-stain rate (30%) -> boost tidemarks; frequent fold creases (64%) -> boost fold ridges; strong laid paper (57%) -> enable wire/chain lines; strong fiber anisotropy (+0.91) -> directional fiber streaks; wide landscape/pothi aspect (4.44); torn/deckled edges (20%) -> sample irregular leaf contours.
- **`slavonic_cyrillic`** (`n=29`): Materials: `water_stained_rag` 59%, `folded_genizah_rag` 31%, `papyrus_fibrous` 10%; L*=80–90, b*=+7..+17; high water-stain rate (72%) -> boost tidemarks; frequent fold creases (100%) -> boost fold ridges.
- **`syriac`** (`n=108`): Materials: `folded_genizah_rag` 51%, `foxed_parchment` 23%, `papyrus_fibrous` 14%; L*=79–87, b*=+13..+23; high water-stain rate (66%) -> boost tidemarks; frequent fold creases (74%) -> boost fold ridges; strong laid paper (31%) -> enable wire/chain lines; torn/deckled edges (85%) -> sample irregular leaf contours.

## Corpus-Level Breakdown

| Corpus | Script | Split | n | Dominant Material | Dominant Framing | L* p50 | b* p50 |
|---|---|---|---:|---|---|---:|---:|
| `em_gwalther_16c_humanist` | `european_early_modern` | `eval_pack,train_pool` | 28 | `foxed_parchment` | `dark_cradle` | 92.5 | +14.0 |
| `em_italian_episearch_18c` | `european_early_modern` | `eval_pack,train_pool` | 28 | `foxed_parchment` | `dark_cradle` | 91.0 | +10.0 |
| `eval_gold12_german_kanzlei` | `german_kanzlei` | `eval_pack` | 12 | `water_stained_rag` | `full_bleed` | 51.8 | +0.0 |
| `eval_gold12_german_kurrent` | `german_kurrent` | `eval_pack` | 12 | `water_stained_rag` | `full_bleed` | 83.9 | +20.0 |
| `eval_gold12_greek_byz_ren` | `greek_byzantine` | `eval_pack` | 12 | `foxed_parchment` | `dark_cradle` | 89.0 | +17.0 |
| `eval_gold12_syriac_codex` | `syriac` | `eval_pack` | 12 | `folded_genizah_rag` | `dark_cradle` | 83.1 | +14.0 |
| `eval_gold12_western_em_gwalther` | `european_early_modern` | `eval_pack` | 12 | `foxed_parchment` | `dark_cradle` | 92.5 | +12.0 |
| `eval_gold19_hebrew_biblia_codex` | `hebrew_codex` | `eval_pack` | 18 | `papyrus_fibrous` | `full_bleed` | 78.0 | +13.5 |
| `eval_gold20_arabic_regional` | `arabic_naskh` | `eval_pack` | 28 | `folded_genizah_rag` | `cudl_blue_mat` | 67.7 | +20.0 |
| `eval_gold20_early_modern` | `european_early_modern` | `eval_pack` | 28 | `bw_microfilm_scan` | `full_bleed` | 84.1 | +3.5 |
| `eval_gold20_genizah_hebrew` | `hebrew_genizah` | `eval_pack` | 28 | `water_stained_rag` | `jts_grid` | 66.7 | +13.5 |
| `eval_gold20_medieval_latin` | `latin_medieval` | `eval_pack` | 28 | `water_stained_rag` | `full_bleed` | 81.2 | +10.5 |
| `eval_gold24_syriac_serto_estrangelo` | `syriac` | `eval_pack` | 24 | `folded_genizah_rag` | `dark_cradle` | 81.8 | +16.5 |
| `eval_p2_arabic_regional` | `arabic_naskh` | `eval_pack` | 9 | `folded_genizah_rag` | `cudl_blue_mat` | 70.6 | +20.0 |
| `eval_p2_early_modern_letters` | `european_early_modern` | `eval_pack` | 6 | `bw_microfilm_scan` | `full_bleed` | 86.3 | +0.0 |
| `eval_p2_genizah_regional` | `hebrew_genizah` | `eval_pack` | 8 | `foxed_parchment` | `cudl_blue_mat` | 69.4 | +21.0 |
| `eval_p2_greek_papyri_byz` | `greek_papyrus` | `eval_pack` | 6 | `papyrus_fibrous` | `full_bleed` | 80.0 | +19.0 |
| `eval_p2_medieval_latin` | `latin_medieval` | `eval_pack` | 6 | `water_stained_rag` | `full_bleed` | 83.5 | +12.0 |
| `eval_s13_eval_arabic_agapet` | `arabic_naskh` | `eval_pack` | 12 | `bw_microfilm_scan` | `dark_cradle` | 100.0 | +0.0 |
| `eval_s13_eval_bullinger_16c_latin` | `european_early_modern` | `eval_pack` | 9 | `papyrus_fibrous` | `full_bleed` | 94.1 | +7.0 |
| `eval_s13_eval_french_cremma18` | `european_early_modern` | `eval_pack` | 8 | `folded_genizah_rag` | `full_bleed` | 90.4 | +10.0 |
| `eval_s13_eval_german_bbaw_kanzlei` | `german_kanzlei` | `eval_pack` | 6 | `water_stained_rag` | `full_bleed` | 78.6 | +8.0 |
| `eval_s13_eval_german_bbaw_waterdamaged` | `german_kanzlei` | `eval_pack` | 6 | `water_stained_rag` | `dark_cradle` | 75.9 | +19.0 |
| `eval_s13_eval_german_dresden_kurrent` | `german_kurrent` | `eval_pack` | 4 | `papyrus_fibrous` | `dark_cradle` | 79.0 | +15.0 |
| `eval_s13_eval_german_icfhr2016` | `german_kanzlei` | `eval_pack` | 12 | `folded_genizah_rag` | `dark_cradle` | 93.1 | +31.5 |
| `eval_s13_eval_greek_palatine_10c` | `greek_byzantine` | `eval_pack` | 8 | `dark_aged_parchment` | `dark_cradle` | 63.3 | +13.0 |
| `eval_s13_eval_greek_papyrus_helldate` | `greek_papyrus` | `eval_pack` | 8 | `pothi_ochre_paper` | `full_bleed` | 73.5 | +19.5 |
| `eval_s13_eval_italian_episearch_18c` | `european_early_modern` | `eval_pack` | 4 | `foxed_parchment` | `dark_cradle` | 91.0 | +9.5 |
| `eval_s13_eval_syriac_east_alqosh65` | `syriac` | `eval_pack` | 2 | `foxed_parchment` | `white_studio` | 80.2 | +23.0 |
| `eval_w5_eval_greek_icdar2023` | `greek_papyrus` | `eval_pack` | 3 | `papyrus_fibrous` | `full_bleed` | 46.7 | +15.0 |
| `exotic_gt_coptic_scam_pages` | `coptic` | `train_pool` | 24 | `foxed_parchment` | `jts_grid` | 77.7 | +15.0 |
| `exotic_gt_sanskrit_egangotri_eval_pages` | `sanskrit_devanagari` | `eval_pack` | 12 | `pothi_ochre_paper` | `full_bleed` | 78.4 | +20.0 |
| `exotic_iiif_eval_armenian_bolorgir` | `armenian` | `eval_pack` | 14 | `folded_genizah_rag` | `jts_grid` | 78.6 | +15.0 |
| `exotic_iiif_eval_coptic_codex` | `coptic` | `eval_pack` | 6 | `water_stained_rag` | `full_bleed` | 79.0 | +16.0 |
| `exotic_iiif_eval_ethiopic_geez` | `ethiopic` | `eval_pack` | 12 | `bw_microfilm_scan` | `bifolium_spread` | 98.6 | +0.0 |
| `exotic_iiif_eval_modern_cursive_19_20c` | `european_early_modern` | `eval_pack` | 4 | `laid_rag_paper` | `dark_cradle` | 84.3 | +10.5 |
| `exotic_iiif_eval_persian_nastaliq` | `persian_nastaliq` | `eval_pack` | 8 | `folded_genizah_rag` | `dark_cradle` | 80.8 | +16.5 |
| `exotic_iiif_eval_sanskrit_devanagari` | `sanskrit_devanagari` | `eval_pack` | 8 | `pothi_ochre_paper` | `dark_cradle` | 64.5 | +26.5 |
| `exotic_iiif_eval_slavonic_cyrillic` | `slavonic_cyrillic` | `eval_pack` | 6 | `folded_genizah_rag` | `full_bleed` | 89.8 | +7.0 |
| `exotic_iiif_train_armenian_bolorgir` | `armenian` | `train_pool` | 28 | `water_stained_rag` | `full_bleed` | 80.4 | +13.5 |
| `exotic_iiif_train_coptic_codex` | `coptic` | `train_pool` | 27 | `foxed_parchment` | `jts_grid` | 80.0 | +17.0 |
| `exotic_iiif_train_ethiopic_geez` | `ethiopic` | `train_pool` | 28 | `bw_microfilm_scan` | `bifolium_spread` | 88.0 | +10.0 |
| `exotic_iiif_train_greek_uncial` | `greek_byzantine` | `train_pool` | 24 | `water_stained_rag` | `full_bleed` | 81.0 | +10.5 |
| `exotic_iiif_train_modern_cursive_19_20c` | `european_early_modern` | `train_pool` | 16 | `smooth_vellum` | `dark_cradle` | 84.1 | +10.0 |
| `exotic_iiif_train_persian_nastaliq` | `persian_nastaliq` | `train_pool` | 28 | `water_stained_rag` | `full_bleed` | 81.4 | +18.0 |
| `exotic_iiif_train_sanskrit_devanagari` | `sanskrit_devanagari` | `train_pool` | 24 | `pothi_ochre_paper` | `dark_cradle` | 53.1 | +26.0 |
| `exotic_iiif_train_slavonic_cyrillic` | `slavonic_cyrillic` | `train_pool` | 23 | `water_stained_rag` | `full_bleed` | 81.6 | +15.0 |
| `german_stabs_ratsbuch_16c` | `german_kanzlei` | `train_pool` | 28 | `bw_microfilm_scan` | `full_bleed` | 100.0 | +0.0 |
| `greek_eparchos_16c` | `greek_byzantine` | `train_pool` | 28 | `foxed_parchment` | `full_bleed` | 86.3 | +5.0 |
| `greek_hpgtr_barocci` | `greek_byzantine` | `train_pool` | 28 | `foxed_parchment` | `dark_cradle` | 85.3 | +15.0 |
| `greek_palatine_anthology_10c` | `greek_byzantine` | `eval_pack,train_pool` | 28 | `dark_aged_parchment` | `dark_cradle` | 63.1 | +12.5 |
| `greek_stavronikita_14c` | `greek_byzantine` | `eval_pack,train_pool` | 28 | `foxed_parchment` | `dark_cradle` | 89.4 | +14.0 |
| `greek_stavronikita_15c` | `greek_byzantine` | `eval_pack,train_pool` | 28 | `foxed_parchment` | `dark_cradle` | 90.2 | +20.0 |
| `greek_stavronikita_79_16c` | `greek_byzantine` | `eval_pack,train_pool` | 28 | `water_stained_rag` | `dark_cradle` | 89.4 | +20.0 |
| `greek_uncial_vaticanus_iiif` | `greek_byzantine` | `train_pool` | 23 | `folded_genizah_rag` | `full_bleed` | 82.8 | +15.0 |
| `hebrew_biblia_med` | `hebrew_codex` | `train_pool` | 28 | `bw_microfilm_scan` | `full_bleed` | 79.4 | +13.5 |
| `italian_htromance_med` | `latin_medieval` | `train_pool` | 28 | `folded_genizah_rag` | `full_bleed` | 88.4 | +9.5 |
| `latin_onb_2160_9c_carol` | `latin_medieval` | `train_pool` | 28 | `foxed_parchment` | `dark_cradle` | 83.5 | +16.0 |
| `latin_onb_3891_13c` | `latin_medieval` | `train_pool` | 14 | `water_stained_rag` | `dark_cradle` | 92.2 | +7.0 |
| `latin_paris_bible_gothic` | `latin_medieval` | `train_pool` | 19 | `water_stained_rag` | `full_bleed` | 86.7 | +9.0 |
| `latin_transcriboquest_2025` | `latin_medieval` | `eval_pack,train_pool` | 28 | `water_stained_rag` | `dark_cradle` | 78.2 | +11.0 |
| `s13_arabic_agapet` | `arabic_naskh` | `train_pool` | 28 | `bw_microfilm_scan` | `dark_cradle` | 79.0 | +22.0 |
| `s13_french_cremma17` | `european_early_modern` | `eval_pack,train_pool` | 28 | `bw_microfilm_scan` | `full_bleed` | 83.3 | +4.5 |
| `s13_french_cremma18` | `european_early_modern` | `eval_pack,train_pool` | 27 | `folded_genizah_rag` | `full_bleed` | 84.7 | +10.0 |
| `s13_german_bbaw_kanzlei` | `german_kanzlei` | `eval_pack,train_pool` | 28 | `water_stained_rag` | `jts_grid` | 78.8 | +5.0 |
| `s13_german_bbaw_waterdamaged` | `german_kanzlei` | `eval_pack,train_pool` | 28 | `water_stained_rag` | `full_bleed` | 75.3 | +8.5 |
| `s13_german_dresden_kurrent` | `german_kurrent` | `eval_pack,train_pool` | 20 | `papyrus_fibrous` | `dark_cradle` | 79.6 | +13.0 |
| `s13_german_icfhr2016_kanzlei` | `german_kanzlei` | `train_pool` | 28 | `water_stained_rag` | `dark_cradle` | 92.4 | +32.0 |
| `s13_greek_bnf1360` | `greek_byzantine` | `train_pool` | 10 | `bw_microfilm_scan` | `bifolium_spread` | 93.7 | +0.0 |
| `s13_greek_helldate` | `greek_papyrus` | `eval_pack,train_pool` | 28 | `papyrus_fibrous` | `jts_grid` | 72.7 | +21.0 |
| `s13_syriac_alqosh65` | `syriac` | `eval_pack,train_pool` | 14 | `papyrus_fibrous` | `white_studio` | 80.0 | +23.0 |
| `scans_dent_greek` | `greek_byzantine` | `eval_pack` | 20 | `foxed_parchment` | `dark_cradle` | 79.6 | +13.0 |
| `scans_dent_latin` | `latin_medieval` | `eval_pack` | 28 | `foxed_parchment` | `dark_cradle` | 82.5 | +11.0 |
| `scans_pgp_genizah` | `hebrew_genizah` | `eval_pack,train_pool` | 28 | `water_stained_rag` | `cudl_blue_mat` | 64.9 | +22.5 |
| `scans_wellcome_arabic` | `arabic_naskh` | `eval_pack,train_pool` | 28 | `papyrus_fibrous` | `dark_cradle` | 78.0 | +20.0 |
| `scans_wild_sanity_check` | `other_archival` | `train_pool` | 2 | `folded_genizah_rag` | `full_bleed` | 84.3 | +8.5 |
| `syriac_onb_syr1` | `syriac` | `eval_pack,train_pool` | 28 | `foxed_parchment` | `dark_cradle` | 86.5 | +14.0 |
| `syriac_stmarks_36_12c` | `syriac` | `eval_pack,train_pool` | 28 | `folded_genizah_rag` | `dark_cradle` | 82.0 | +19.0 |
| `w5_greek_icdar2023_papyri` | `greek_papyrus` | `train_pool` | 27 | `papyrus_fibrous` | `full_bleed` | 78.0 | +13.0 |
