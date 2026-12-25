# Wave 6 Commercial-Safe BLLA (`blla_wave6_commercial`, `CC-BY-4.0`) — Zero-Leakage A/B Scorecard

- **Promoted Checkpoint:** `~/kraken-models/blla_wave6_commercial.mlmodel` (**Cand 1**, fresh from stock `blla.mlmodel` with `--resize fail`, `220` train / `34` val pages = `70%` real across `11` verified `CC-BY-4.0` corpora incl. `27` diverse `cBAD 2017 Complex` train pages + `30%` tight-polygon 13-template synth, `4` epochs ROCm GPU `bf16-mixed`, `38.6 min`, `val_bl_f1 = 0.934`, `val_mean_iu = 0.4920`).
- **License:** Strictly **`CC-BY-4.0`** (Commercial-Safe → `frohrweck/rediscover-models`; `DIVA-HisDB` verified `CC-BY-NC-4.0` via e-codices IIIF manifests and excluded).
- **Deployment Policy:** Promoted alongside `blla_wave5_commercial.mlmodel` (kept intact for peak water-damaged German Kanzlei `0.9078`).

## 1. Frozen Held-Out Zero-Leakage Packs — Promoted `blla_wave6_commercial` (Cand 1)

| Eval Pack | N | Stock `blla` tri_f1 | Wave 5 Comm `blla` tri_f1 | **Wave 6 Comm `blla` tri_f1** | Δ vs Stock | Δ vs W5 | GT Hits (Stock → W5 → W6) | W/L/T vs Stock | W/L/T vs W5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gold20_arabic_regional` | 20 | 0.4672 | 0.4883 | **0.4928** *(NEW #1)* | **+0.0256** | **+0.0044** | 848 → 875 → **871** | **8W/3L/9T** | **9W/4L/7T** |
| `gold20_genizah_hebrew` *(0-shot)* | 20 | 0.4246 | 0.4293 | **0.4309** *(NEW #1)* | **+0.0063** | **+0.0016** | 1008 → 1042 → **1054** *(NEW #1)* | **8W/6L/6T** | **6W/6L/8T** |
| `s13_eval_german_bbaw_waterdamaged` | 6 | 0.8753 | 0.9078 | **0.8866** | **+0.0113** | -0.0213 | 819 → 857 → **835** | **5W/1L/0T** | 0W/6L/0T |

## 2. Weird-Layout Stress Suite (Catena Region Separation, Multi-Column, Diagrams & Ruler Rejection)

| Manuscript | Stock `blla` (regs / lines / bot15) | Wave 5 Comm (regs / lines / bot15) | **Wave 6 Comm (regs / lines / bot15)** |
|---|---|---|---|
| `dent_grk_ubb_AN_III_11_p040` | 1 / 58 / 0 | 1 / 56 / 0 | **1 / 60 / 0** |
| `dent_grk_ubb_AN_III_11_p140` | 1 / 58 / 0 | 1 / 52 / 1 | **1 / 53 / 1** |
| `dent_grk_ubb_AN_III_11_p280` *(C-frame catena)* | 2 / 47 / 0 | 1 / 48 / 0 *(collapsed)* | **2 / 49 / 0** *(C-frame + Inset restored, 4/4 red initials intact!)* |
| `dent_grk_ubb_AN_III_11_p440` *(C-frame catena)* | 2 / 49 / 0 | 1 / 48 / 0 *(collapsed)* | **2 / 49 / 0** *(C-frame + Inset restored!)* |
| `dent_grk_ubb_AN_III_11_p620` *(C-frame catena)* | 2 / 47 / 0 | 1 / 47 / 0 | **1 / 47 / 0** *(handled cleanly by `reading_order.py`)* |
| `syriac_vatsir111_f20` *(3-col Syriac)* | 1 / 199 / 0 | 1 / 167 / 0 | **2 / 168 / 0** |
| `csg_751_p040` *(prose + 3-col list)* | 1 / 55 / 0 | 2 / 60 / 0 | **2 / 77 / 0** |
| `csg_752_p080` *(Sphere of Apuleius)* | 1 / 44 / 0 | 1 / 32 / 0 | **1 / 50 / 0** |
| `T-S_NS_J404_ruler` *(Bodleian ruler)* | 3 / 23 / 0 | 1 / 11 / 0 | **1 / 23 / 0** |
| `MS_Heb_d66_47_goblet` *(tapered goblet)* | 1 / 32 / 0 | 1 / 32 / 0 | **1 / 32 / 0** |

## 3. Ablation (Rejected): Cand 2 — Trimmed/Filtered `cBAD` (`27 → 13` pp, `0.16*W` Filter) + Boosted `german_kanzlei` (`14 → 25` pp)

Testing whether cutting `cBAD 2017 Complex` and raising `german_kanzlei` would recover the German `-0.0213` delta while keeping Cand 1's gains achieved higher *validation* metrics (`val_bl_f1 = 0.965`, `val_mean_iu = 0.5327`) but **regressed vs. Cand 1 on ALL 3 held-out packs** — proving `cBAD 2017 Complex`'s 9-archive layout diversity acts as a genuine cross-script regularizer:

| Eval Pack | N | **Promoted Cand 1 (`27` cBAD pp)** | Rejected Cand 2 (`13` filtered cBAD pp) | Δ (Cand 2 − Cand 1) | Cand 2 GT Hits |
|---|---:|---:|---:|---:|---:|
| `gold20_arabic_regional` | 20 | **0.4928** (`871` hits) | 0.4832 | -0.0096 | 832 (`-39`) |
| `gold20_genizah_hebrew` | 20 | **0.4309** (`1054` hits) | 0.4279 | -0.0030 | 1027 (`-27`) |
| `s13_eval_german_bbaw_waterdamaged` | 6 | **0.8866** (`835` hits) | 0.8724 | -0.0142 | 814 (`-21`) |
