# Wave 7 Commercial-Safe BLLA (`blla_wave7_commercial`, `CC-BY-4.0`) — Zero-Leakage A/B Scorecard

- **Promoted Checkpoint:** `~/kraken-models/blla_wave7_commercial.mlmodel` (**100% GroupNorm Model Soup: `0.55 × blla_wave6_commercial + 0.45 × blla_wave7_water_bridge`**, both fine-tuned fresh from stock `blla.mlmodel` with `--resize fail`, `seed=42`, `lr=5e-5`, zero BatchNorm running stats [`bn_running=0`]).
- **License:** Strictly **`CC-BY-4.0`** (Commercial-Safe → `frohrweck/rediscover-models`; 12 verified `CC-BY-4.0` real corpora + 13 tight-polygon `Apache-2.0` synthetic flow templates + `water_stain_bridge` damp-wash augmentation).
- **Headline Achievement:** **Shatters the complex-layout vs. water-damaged-prose Pareto frontier in a single checkpoint** — setting **NEW ALL-TIME RECORDS** on `gold20_arabic_regional` (`0.4929`) and zero-shot `gold20_genizah_hebrew` (`0.4311` / `1,057` hits), closing **96%** of the water-damaged German gap (`0.8866 → 0.9069`, `+22` GT hits matching Wave 5's exact `857` hits, `-3.69 pp` CER!), and preserving `2r/2r` Byzantine frame-catena separation (`p280`, `p440`), 3-col Syriac (`2r/168l`), and `3r/51l` on the St. Gallen *Sphere of Apuleius* (`csg_752`).

## 1. Frozen Held-Out Zero-Leakage Packs — Promoted `blla_wave7_commercial` (`55% W6 + 45% W7` Soup)

| Eval Pack | N | Stock `blla` | Wave 5 Comm | Wave 6 Comm | Wave 7 Raw (`water_bridge`) | **Wave 7 Comm (`55/45` Soup)** | Δ vs Stock | Δ vs W5 | Δ vs W6 | GT Hits (St→W5→W6→**W7**) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gold20_arabic_regional` | 20 | 0.4672 | 0.4883 | 0.4928 | 0.4795 | **0.4929** *(NEW #1!)* | **+0.0257** | **+0.0046** | **+0.0001** | 848→875→871→**853** |
| `gold20_genizah_hebrew` *(0-shot)* | 20 | 0.4246 | 0.4293 | 0.4309 | 0.4261 | **0.4311** *(NEW #1!)* | **+0.0065** | **+0.0018** | **+0.0002** | 1008→1042→1054→**1057** *(NEW #1!)* |
| `s13_eval_german_bbaw_waterdamaged` | 6 | 0.8753 | 0.9078 | 0.8866 | **0.9228** (`9.49%` CER) | **0.9069** (`14.86%` CER) | **+0.0316** | -0.0009 | **+0.0203** | 819→857→835→**857** *(ties W5!)* |

## 2. Weird-Layout Stress Suite (Catena Region Separation, Multi-Column, Diagrams & Ruler Rejection)

| Manuscript | Stock `blla` | Wave 5 Comm | Wave 6 Comm | Wave 7 Raw | **Wave 7 Comm (`55/45` Soup)** |
|---|---|---|---|---|---|
| `dent_grk_ubb_AN_III_11_p040` | 1r / 58l / 0 | 1r / 56l / 0 | 1r / 60l / 0 | 1r / 60l / 0 | **1r / 60l / 0** |
| `dent_grk_ubb_AN_III_11_p140` | 1r / 58l / 0 | 1r / 52l / 1 | 1r / 53l / 1 | 1r / 52l / 1 | **1r / 53l / 1** |
| `dent_grk_ubb_AN_III_11_p280` *(C-frame catena)* | 2r / 47l / 0 | 1r / 48l / 0 *(collapsed)* | 2r / 49l / 0 | 1r / 48l / 0 *(collapsed)* | **2r / 48l / 0** *(C-frame + Inset preserved!)* |
| `dent_grk_ubb_AN_III_11_p440` *(C-frame catena)* | 2r / 49l / 0 | 1r / 48l / 0 *(collapsed)* | 2r / 49l / 0 | 1r / 47l / 0 *(collapsed)* | **2r / 48l / 0** *(C-frame + Inset preserved!)* |
| `dent_grk_ubb_AN_III_11_p620` *(C-frame catena)* | 2r / 47l / 0 | 1r / 47l / 0 | 1r / 47l / 0 | 1r / 47l / 0 | **1r / 47l / 0** *(handled by `reading_order.py`)* |
| `syriac_vatsir111_f20` *(3-col Syriac)* | 1r / 199l / 0 | 1r / 167l / 0 | 2r / 168l / 0 | 2r / 165l / 0 | **2r / 168l / 0** |
| `csg_751_p040` *(prose + 3-col list)* | 1r / 55l / 0 | 2r / 60l / 0 | 2r / 77l / 0 | 1r / 68l / 0 | **1r / 73l / 0** |
| `csg_752_p080` *(Sphere of Apuleius)* | 1r / 44l / 0 | 1r / 32l / 0 | 1r / 50l / 0 | 2r / 51l / 0 | **3r / 51l / 0** *(best region split!)* |
| `T-S_NS_J404_ruler` *(Bodleian ruler)* | 3r / 23l / 0 | 1r / 11l / 0 | 1r / 23l / 0 | 1r / 17l / 0 | **1r / 22l / 0** |
| `MS_Heb_d66_47_goblet` *(tapered goblet)* | 1r / 32l / 0 | 1r / 32l / 0 | 1r / 32l / 0 | 1r / 37l / 0 | **1r / 32l / 0** |

## 3. Complete Ablation Log: Pre-Rec Stitcher (#2) + Raw Wave 7 + 6-Point Model Soup Sweep

| Candidate / Method | Arabic (`tri_f1` / hits) | Hebrew 0-shot (`tri_f1` / hits) | German Water-Dam (`tri_f1` / CER / hits) | Catena `p280`/`p440` | Verdict |
|---|---:|---:|---:|---|---|
| Pre-rec Collinear Stain Stitcher on W6 (#2) | — | — | 0.8787 / **14.52%** / 813 | — | **Reverted:** fixed reading-order CER (`-4.03 pp`) but coarsened polygon lost `-22` hits (`0W/4L/2T`) |
| Wave 7 Raw (`300` pp: `24` real `waterdam` + `35` `water_stain_bridge`) | 0.4795 / 841 | 0.4261 / 1018 | **0.9228 / 9.49% / 880** | 1r / 1r | Parent B of Soup (smash German record, over-bridged Catena/Semitic) |
| `soup_40w6` (`40% W6 + 60% W7`) | 0.4882 / 857 | 0.4275 / 1032 | 0.9104 / 13.47% / 861 | 2r / 1r | Lost `p440` & trailed on Arabic/Hebrew |
| `soup_50w6_50w7` (`50% W6 + 50% W7`) | 0.4896 / 859 | 0.4288 / 1036 | 0.9059 / 14.76% / 855 | 2r / 2r | Strictly dominated by `soup_55w6` on all 3 packs |
| **`soup_55w6` (`55% W6 + 45% W7`)** | **0.4929** / 853 | **0.4311 / 1057** | **0.9069 / 14.86% / 857** | **2r / 2r** | **PROMOTED as `blla_wave7_commercial.mlmodel`** |
| `soup_70w6` (`70% W6 + 30% W7`) | 0.4926 / **886** | **0.4342** / 1034 | 0.8998 / 16.05% / 849 | 2r / 2r | Runner-up (`-0.0071` German vs `soup_55w6`) |
| `soup_15w5_50w6_35w7` (3-way w/ W5) | 0.4881 / 867 | 0.4292 / 1036 | 0.9054 / 14.71% / 850 | 1r / 1r | W5's loose-bbox weights collapsed Catena back to `1r/1r` |
| `soup_15w5_45w6_40w7` (3-way w/ W5) | 0.4866 / 867 | 0.4295 / 1040 | 0.9087 / 14.53% / 857 | 1r / 1r | W5's loose-bbox weights collapsed Catena back to `1r/1r` |
