"""License-gated Hugging Face release & reorganization tool for Rediscover HTR weights.

Enforces `compute_effective_model_license()` and `validate_hf_release_target()` on EVERY
model before uploading or reorganizing files across:
  - `frohrweck/rediscover-models`            (strictly commercial-safe: Apache-2.0 / CC-BY-4.0 / CC-BY-SA-4.0)
  - `frohrweck/rediscover-models-nc`         (non-commercial specialists: CC-BY-NC-4.0 / CC-BY-NC-SA-4.0)
  - `frohrweck/rediscover-hebrew-genizah-nc` (Cairo Genizah & BiblIA Hebrew: CC-BY-NC-4.0 / CC-BY-NC-SA-4.0)

Defaults to `--dry-run` (zero network or Hub mutations). Pass `--apply` only after
reviewing the audit table and verifying local weight paths.

Usage:
  .venv\\Scripts\\python.exe scripts/sync_hf_models.py --dry-run
  .venv\\Scripts\\python.exe scripts/sync_hf_models.py --apply --models-dir \\\\wsl.localhost\\Debian\\home\\frohrweck\\kraken-models
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from rediscover.ocr.datasets.registry import (
        COMMERCIAL_SAFE_HF_REPO,
        HEBREW_NC_HF_REPO,
        NC_HF_REPO,
        compute_effective_model_license,
        validate_hf_release_target,
    )
except ImportError:
    import importlib.util

    _reg_path = ROOT / "src" / "rediscover" / "ocr" / "datasets" / "registry.py"
    _spec = importlib.util.spec_from_file_location("_rediscover_registry", _reg_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["_rediscover_registry"] = _mod
    _spec.loader.exec_module(_mod)
    COMMERCIAL_SAFE_HF_REPO = _mod.COMMERCIAL_SAFE_HF_REPO
    HEBREW_NC_HF_REPO = _mod.HEBREW_NC_HF_REPO
    NC_HF_REPO = _mod.NC_HF_REPO
    compute_effective_model_license = _mod.compute_effective_model_license
    validate_hf_release_target = _mod.validate_hf_release_target


@dataclass(frozen=True)
class HfModelReleaseItem:
    filename: str
    target_repo: str
    base_license: str
    registry_datasets: tuple[str, ...] = ()
    extra_licenses: tuple[str, ...] = ()
    wave: str = "s13"
    synthetic_augmented: bool = False
    optional_pending: bool = False
    notes: str = ""


# Files previously uploaded to `frohrweck/rediscover-models` that must be removed from the
# commercial-safe repo AFTER confirming they are safely uploaded to `frohrweck/rediscover-models-nc`.
RETIRED_FROM_COMMERCIAL_REPO: tuple[str, ...] = (
    "kraken/arabic_documentary_ft.mlmodel",
    "kraken/arabic_documentary_ft_synth_v3.mlmodel",
    "kraken/blla_archival_ft.mlmodel",
    "kraken/blla_wave4_archival.mlmodel",
    "kraken/coptic_codex_ft.mlmodel",
    "kraken/european_vernacular_em_ft.mlmodel",
    "kraken/european_vernacular_em_ft_synth_v2.mlmodel",
    "kraken/greek_byz_ren_ft.mlmodel",
    "kraken/greek_byz_ren_ft_synth_v2.mlmodel",
    "kraken/syriac_codex_ft.mlmodel",
    "kraken/syriac_codex_ft_synth_v2.mlmodel",
)

HF_CARD_FILES: dict[str, Path] = {
    COMMERCIAL_SAFE_HF_REPO: ROOT / "docs/hf_cards/rediscover-models.md",
    NC_HF_REPO: ROOT / "docs/hf_cards/rediscover-models-nc.md",
    HEBREW_NC_HF_REPO: ROOT / "docs/hf_cards/rediscover-hebrew-genizah-nc.md",
}

HF_RELEASE_MANIFEST: tuple[HfModelReleaseItem, ...] = (
    # =========================================================================
    # 1. STRICTLY COMMERCIAL-SAFE REPO (`frohrweck/rediscover-models`)
    # =========================================================================
    HfModelReleaseItem(
        filename="blla_wave7_commercial.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=(
            "s13_arabic_agapet",
            "greek_eparchos_16c",
            "syriac_onb_syr1",
            "s13_french_cremma17",
            "s13_german_bbaw_waterdamaged",
            "s13_german_bbaw_kanzlei",
            "s13_german_dresden_kurrent",
            "latin_paris_bible_gothic",
            "latin_onb_2160_9c_carol",
            "latin_onb_3891_13c",
            "italian_htromance_med",
            "layout_cbad2017_complex",
        ),
        extra_licenses=("CC-BY-4.0", "MIT", "Apache-2.0"),
        wave="wave7",
        synthetic_augmented=True,
        notes=(
            "100% commercial-safe 4-channel (--resize fail) GroupNorm Model Soup (0.55*Wave6 + 0.45*Wave7 water_stain_bridge). "
            "Shatters the complex-layout vs water-damaged Pareto frontier: NEW ALL-TIME RECORDS on gold20_arabic_regional "
            "(0.4929) & zero-shot gold20_genizah_hebrew (0.4311 / 1,057 hits), matches Wave 5 on water-damaged German "
            "(0.9069 / 857 hits, +0.0203 over W6, +0.0316 over stock), and preserves 2r/2r C-frame catena separation."
        ),
    ),
    HfModelReleaseItem(
        filename="blla_wave6_commercial.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=(
            "s13_arabic_agapet",
            "greek_eparchos_16c",
            "syriac_onb_syr1",
            "s13_french_cremma17",
            "s13_german_bbaw_waterdamaged",
            "s13_german_dresden_kurrent",
            "latin_paris_bible_gothic",
            "latin_onb_2160_9c_carol",
            "latin_onb_3891_13c",
            "italian_htromance_med",
            "layout_cbad2017_complex",
        ),
        extra_licenses=("CC-BY-4.0", "MIT", "Apache-2.0"),
        wave="wave6",
        synthetic_augmented=True,
        notes=(
            "100% commercial-safe 4-channel (--resize fail) complex-layout BLLA trained on 11 CC-BY-4.0 corpora "
            "(incl. cBAD 2017 Complex + 4 multi-column codices) & 13 tight-polygon flow templates. "
            "New all-time records on gold20_arabic_regional (0.4928) & zero-shot gold20_genizah_hebrew "
            "(0.4309 / 1,054 hits), 3/3 sweep over stock blla, restores C-frame catena region separation & hanging red initials."
        ),
    ),
    HfModelReleaseItem(
        filename="blla_wave5_commercial.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=(
            "s13_arabic_agapet",
            "greek_eparchos_16c",
            "syriac_onb_syr1",
            "s13_french_cremma17",
            "s13_german_bbaw_waterdamaged",
            "s13_german_dresden_kurrent",
        ),
        extra_licenses=("CC-BY-4.0", "MIT", "Apache-2.0"),
        wave="wave5",
        synthetic_augmented=True,
        notes="100% commercial-safe 4-channel archival BLLA (3/3 A/B sweep over stock blla & beats Wave 4 NC in GT hits on all 3 packs).",
    ),
    HfModelReleaseItem(
        filename="german_kanzlei_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_german_bbaw_kanzlei", "s13_german_bbaw_waterdamaged", "s13_german_icfhr2016_kanzlei"),
        extra_licenses=("CC-BY-4.0",),  # dh-unibe Koenigsfelden
        wave="s13",
    ),
    HfModelReleaseItem(
        filename="german_kanzlei_ft_synth_v2.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_german_bbaw_kanzlei", "s13_german_bbaw_waterdamaged", "s13_german_icfhr2016_kanzlei"),
        extra_licenses=("CC-BY-4.0",),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="german_kurrent_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_german_dresden_kurrent", "s13_german_kurrent_19c_swiss"),
        extra_licenses=("MIT",),  # dh-unibe Basel Grundbuch
        wave="s13",
    ),
    HfModelReleaseItem(
        filename="german_kurrent_ft_synth_v2.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_german_dresden_kurrent", "s13_german_kurrent_19c_swiss"),
        extra_licenses=("MIT",),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="german_kurrent_ppocrv6_ft.safetensors",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("s13_german_dresden_kurrent", "s13_german_kurrent_19c_swiss"),
        extra_licenses=("MIT",),
        wave="wave6",
    ),
    HfModelReleaseItem(
        filename="latin_gothic_mufi_ppocrv6_ft.safetensors",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("latin_paris_bible_gothic", "latin_onb_3891_13c"),
        extra_licenses=("CC-BY-4.0",),  # CATMuS/medieval Textualis/Gothic subset (CC-BY-4.0)
        wave="wave7",
        notes=(
            "100% commercial-safe CC-BY-4.0 Kraken 7 PP-OCRv6 specialist for abbreviated medieval Gothic Latin + MUFI "
            "(3,267 train / 394 val / 560 test across 37 manuscript groups). Held-out test: 11.31% CER (N=350) / 10.87% CER "
            "(full N=560, 9.1% exact) vs 17.33% 0-shot PP-OCRv6 (-6.02 pp) and 28.60% CATMuS 1.6 (-17.29 pp)."
        ),
    ),
    HfModelReleaseItem(
        filename="latin_gothic_mufi_ppocrv6_ft_synth_v1.safetensors",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("latin_paris_bible_gothic", "latin_onb_3891_13c"),
        extra_licenses=("CC-BY-4.0",),  # CATMuS/medieval + Living Font latin_gothic_ccby bank (CC-BY-4.0)
        wave="wave7",
        synthetic_augmented=True,
        notes=(
            "Separate 100% commercial-safe CC-BY-4.0 Living-Font synthetic-hardened variant trained fresh from pp-ocrv6-medium "
            "on 75% clean Gothic+MUFI + 25% Living-Font OOV medieval Latin lines (latin_gothic_ccby bank, 76.6/100 realism). "
            "Boosts out-of-distribution gold20_medieval_latin by +0.0090 tri_f1 (0.7296 vs 0.7206), -0.81 pp CER, and +137 GT word hits (3,199 vs 3,062)."
        ),
    ),
    HfModelReleaseItem(
        filename="western_early_modern_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("em_gwalther_16c_humanist",),
        extra_licenses=("CC-BY-SA-4.0",),  # Bullinger HTR
        wave="s13",
    ),
    HfModelReleaseItem(
        filename="western_early_modern_ft_synth_v2.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("em_gwalther_16c_humanist",),
        extra_licenses=("CC-BY-SA-4.0",),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="ethiopic_geez_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        extra_licenses=("CC-BY-4.0",),  # HHD-Ethiopic
        wave="s13",
    ),
    HfModelReleaseItem(
        filename="ethiopic_geez_ft_synth_v2.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        extra_licenses=("CC-BY-4.0",),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="sanskrit_devanagari_apache_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",  # CATMuS 1.6 base -> effective CC-BY-4.0 (not Apache-2.0)
        registry_datasets=("s13_sanskrit_himalaya",),
        wave="wave5",
        notes="Effective license is CC-BY-4.0 due to CATMuS 1.6 base weights.",
    ),
    HfModelReleaseItem(
        filename="sanskrit_devanagari_apache_ft_synth_v1.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_sanskrit_himalaya",),
        wave="wave5",
        synthetic_augmented=True,
        notes="Effective license is CC-BY-4.0 due to CATMuS 1.6 base weights.",
    ),
    HfModelReleaseItem(
        filename="european_vernacular_em_commercial_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_french_cremma17", "s13_french_cremma18"),
        wave="commercial_w6",
        notes="Commercial-safe retrain from McCATMuS V1 on CREMMA-17/18 (0 EpiSearch). Beats NC on s13_eval_french_cremma18 (+0.0079 tri_f1, +40 GT hits).",
    ),
    HfModelReleaseItem(
        filename="syriac_codex_commercial_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        extra_licenses=("CC-BY-4.0",),  # ÖNB Syr. 1 + St. Mark's 36 (0 Alqosh 65)
        wave="commercial_w6",
        notes="Commercial-safe retrain from Sophro Mhiro on ÖNB Syr. 1 + St. Mark's 36 (0 Alqosh 65). +0.0753 tri_f1 over base on gold24_syriac_serto_estrangelo.",
    ),
    HfModelReleaseItem(
        filename="greek_byz_ren_commercial_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-SA-4.0",
        extra_licenses=("CC-BY-4.0", "CC-BY-SA-4.0", "Public-Domain"),  # Palatine 10c (CC-BY-4.0 / PD Heidelberg UB diglit.3449) + EPARCHOS + Stavronikita 53/114/79 (0 BnF 1360)
        wave="commercial_w6",
        notes="Commercial-safe v2 retrain from PTA Greek on 298 pages / 7,385 lines (Palatine 10c + EPARCHOS + Stavronikita 53/114/79, 0 BnF 1360). Beats NC on BOTH gold12 (0.9071 vs 0.9044) and palatine_10c (0.8990 vs 0.8973).",
    ),
    HfModelReleaseItem(
        filename="arabic_commercial_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_arabic_agapet",),
        extra_licenses=("Apache-2.0",),  # RASAM Maghrebi x2 (0 Muharaf PageXML / PGP)
        wave="commercial_w6",
        notes="Commercial-safe retrain from Muharaf base on RASAM x2 + Agapet (0 Muharaf PageXML/PGP). Beats NC on gold20_arabic_regional (+0.1211 vs base, +0.0033 & +124 GT hits vs NC).",
    ),
    HfModelReleaseItem(
        filename="sanskrit_devanagari_ccby_ft.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_sanskrit_himalaya",),
        extra_licenses=("CC-BY-4.0",),  # Heidelberg UB Devanagari doi:10.11588/data/EGOKEI (4,553 train lines)
        wave="commercial_w6",
        notes="Commercial-safe retrain from CATMuS 1.6 on himalaya-ai + Heidelberg UB Devanagari. Cuts unseen printed Devanagari CER 36.17% -> 12.95% (-23.22 pp) and himalaya_val 7.39% -> 7.01%.",
    ),
    HfModelReleaseItem(
        filename="slavonic_cyrillic.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-2.0",
        wave="stock",
    ),
    HfModelReleaseItem(
        filename="glago01_best.mlmodel",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="CC-BY-2.0",
        wave="stock",
        notes="Glagolitic HTR model (Glago01_best, Zenodo 7755504, CC-BY-2.0) covering Old Church Slavonic & Croatian angular Glagolitic.",
    ),
    HfModelReleaseItem(
        filename="pp-ocrv6-medium.safetensors",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="Apache-2.0",
        wave="stock",
    ),
    HfModelReleaseItem(
        filename="pp-ocrv6-ethiopic.safetensors",
        target_repo=COMMERCIAL_SAFE_HF_REPO,
        base_license="Apache-2.0",
        wave="stock",
    ),
    # =========================================================================
    # 2. NON-COMMERCIAL SPECIALISTS REPO (`frohrweck/rediscover-models-nc`)
    # =========================================================================
    HfModelReleaseItem(
        filename="arabic_documentary_ft.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_arabic_agapet", "s13_arabic_muharaf_pagexml"),
        extra_licenses=("Apache-2.0", "CC-BY-NC-4.0"),  # RASAM + PGP/CUDL
        wave="s13",
        notes="Moved from rediscover-models (Muharaf PageXML 21453896 is CC-BY-NC-SA-4.0 + PGP CUDL NC).",
    ),
    HfModelReleaseItem(
        filename="arabic_documentary_ft_synth_v3.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_arabic_agapet", "s13_arabic_muharaf_pagexml"),
        extra_licenses=("Apache-2.0", "CC-BY-NC-4.0"),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="arabic_documentary_ppocrv6_ft.safetensors",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("s13_arabic_agapet", "s13_arabic_muharaf_pagexml"),
        extra_licenses=("Apache-2.0", "CC-BY-NC-4.0"),
        wave="wave6",
    ),
    HfModelReleaseItem(
        filename="blla_archival_ft.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("s13_arabic_muharaf_pagexml",),
        extra_licenses=("Apache-2.0",),
        wave="s13",
        notes="Moved from rediscover-models (includes Muharaf PageXML CC-BY-NC-SA-4.0).",
    ),
    HfModelReleaseItem(
        filename="blla_wave4_archival.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("s13_arabic_muharaf_pagexml", "s13_arabic_agapet"),
        extra_licenses=("CC-BY-4.0",),
        wave="wave4",
        synthetic_augmented=True,
        notes="Moved from rediscover-models until retrained without Muharaf PageXML.",
    ),
    HfModelReleaseItem(
        filename="coptic_codex_ft.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-SA-4.0",
        extra_licenses=("CC-BY-4.0", "DigiVatLib-Institutional-NC"),
        wave="s13",
        notes="Moved from rediscover-models (SCAM-A Vatican DigiVatLib images).",
    ),
    HfModelReleaseItem(
        filename="european_vernacular_em_ft.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_french_cremma17", "s13_french_cremma18", "em_italian_episearch_18c"),
        wave="s13",
        notes="Moved from rediscover-models (EpiSearch underlying Internet Culturale images CC-BY-NC-SA-3.0).",
    ),
    HfModelReleaseItem(
        filename="european_vernacular_em_ft_synth_v2.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_french_cremma17", "s13_french_cremma18", "em_italian_episearch_18c"),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="greek_byz_ren_ft.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-SA-4.0",
        registry_datasets=("s13_greek_bnf1360",),
        extra_licenses=("CC-BY-4.0",),
        wave="s13",
        notes="Moved from rediscover-models (includes Nomikos BnF Grec 1360 Gallica NC images).",
    ),
    HfModelReleaseItem(
        filename="greek_byz_ren_ft_synth_v2.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-SA-4.0",
        registry_datasets=("s13_greek_bnf1360",),
        extra_licenses=("CC-BY-4.0",),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="syriac_codex_ft.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_syriac_alqosh65",),
        extra_licenses=("CC-BY-4.0",),
        wave="s13",
        notes="Moved from rediscover-models (includes Nomikos Alqosh 65 holding-collection image terms).",
    ),
    HfModelReleaseItem(
        filename="syriac_codex_ft_synth_v2.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        registry_datasets=("s13_syriac_alqosh65",),
        extra_licenses=("CC-BY-4.0",),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="armenian_codex_ft.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        extra_licenses=("CC-BY-4.0", "Gallica-BnF-Institutional-NC"),
        wave="s13",
    ),
    HfModelReleaseItem(
        filename="armenian_codex_ppocrv6_ft.safetensors",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        extra_licenses=("CC-BY-4.0", "Gallica-BnF-Institutional-NC"),
        wave="wave6",
    ),
    HfModelReleaseItem(
        filename="persian_nastaliq_ppocrv6_ft.safetensors",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("persian_hpmd_nc",),
        wave="wave7",
        notes="Classical Persian Nasta'liq 2D-Attention PP-OCRv6 specialist trained fresh from pp-ocrv6-medium on HPMD (2,576 train / 350 val / 734 test, CC-BY-NC-4.0). Official HPMD test (N=350): 23.45% CER vs 34.76% 0-shot (-11.31 pp) and 55.93% Muharaf (-32.48 pp).",
    ),
    HfModelReleaseItem(
        filename="ottoman_riqah_ppocrv6_ft.safetensors",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("ottoman_makhzan_nc",),
        wave="wave7",
        notes="Ottoman Turkish diplomatic Arabic-script 2D-Attention PP-OCRv6 specialist trained fresh from pp-ocrv6-medium on OpenITI MAKHZAN (3,145 train / 348 val / 142 test, Zenodo 19861912 CC-BY-NC-SA-4.0). Official MAKHZAN test (N=142): 8.68% CER (18.3% exact) vs 16.35% 0-shot (-7.67 pp) and 32.42% Muharaf (-23.74 pp).",
    ),
    HfModelReleaseItem(
        filename="greek_papyrus_ft_v3_nc.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-SA-4.0",
        registry_datasets=("s13_greek_helldate",),
        extra_licenses=("CC-BY-4.0", "Holding-Collection-Institutional-NC"),
        wave="wave5",
        notes="Inherits ShareAlike from PTA base -> CC-BY-NC-SA-4.0.",
    ),
    HfModelReleaseItem(
        filename="greek_papyrus_ft_synth_v4.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-SA-4.0",
        registry_datasets=("s13_greek_helldate",),
        extra_licenses=("CC-BY-4.0", "Holding-Collection-Institutional-NC"),
        wave="wave5",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="greek_papyrus_ppocrv6_ft.safetensors",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("s13_greek_helldate",),
        extra_licenses=("CC-BY-4.0", "Holding-Collection-Institutional-NC"),
        wave="wave6",
        notes="Apache-2.0 PP-OCRv6 base drops PTA ShareAlike -> CC-BY-NC-4.0.",
    ),
    HfModelReleaseItem(
        filename="greek_papyrus_ppocrv6_ft_synth_v1.safetensors",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        registry_datasets=("s13_greek_helldate",),
        extra_licenses=("CC-BY-4.0", "Holding-Collection-Institutional-NC"),
        wave="wave6",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="sanskrit_devanagari_ft.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        extra_licenses=("CC-BY-NC-4.0",),
        wave="s13",
    ),
    HfModelReleaseItem(
        filename="sanskrit_devanagari_ft_synth_v2.mlmodel",
        target_repo=NC_HF_REPO,
        base_license="CC-BY-4.0",
        extra_licenses=("CC-BY-NC-4.0",),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="sanskrit_devanagari_pothi_ppocrv6_ft.safetensors",
        target_repo=NC_HF_REPO,
        base_license="Apache-2.0",
        extra_licenses=("CC-BY-NC-4.0",),
        wave="wave6",
        optional_pending=True,
        notes="Pending Wave 6 promotion check once training finishes (~16:40).",
    ),
    # =========================================================================
    # 3. HEBREW GENIZAH & BIBLIA NC REPO (`frohrweck/rediscover-hebrew-genizah-nc`)
    # =========================================================================
    HfModelReleaseItem(
        filename="hebrew_genizah_ft.mlmodel",
        target_repo=HEBREW_NC_HF_REPO,
        base_license="CC-BY-NC-SA-4.0",
        extra_licenses=("CC-BY-4.0", "CC-BY-NC-4.0"),
        wave="s13",
    ),
    HfModelReleaseItem(
        filename="hebrew_genizah_ft_synth_v2.mlmodel",
        target_repo=HEBREW_NC_HF_REPO,
        base_license="CC-BY-NC-SA-4.0",
        extra_licenses=("CC-BY-4.0", "CC-BY-NC-4.0"),
        wave="wave3",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="hebrew_codex_biblia_ft.mlmodel",
        target_repo=HEBREW_NC_HF_REPO,
        base_license="CC-BY-NC-SA-4.0",
        extra_licenses=("CC-BY-NC-SA-4.0",),
        wave="wave5",
    ),
    HfModelReleaseItem(
        filename="hebrew_codex_biblia_ft_synth_v1.mlmodel",
        target_repo=HEBREW_NC_HF_REPO,
        base_license="CC-BY-NC-SA-4.0",
        extra_licenses=("CC-BY-NC-SA-4.0",),
        wave="wave5",
        synthetic_augmented=True,
    ),
    HfModelReleaseItem(
        filename="hebrew_genizah_ppocrv6_ft.safetensors",
        target_repo=HEBREW_NC_HF_REPO,
        base_license="Apache-2.0",
        extra_licenses=("CC-BY-4.0", "CC-BY-NC-4.0"),
        wave="wave6",
        notes="Apache-2.0 PP-OCRv6 base (no BiblIA) drops ShareAlike -> CC-BY-NC-4.0.",
    ),
    HfModelReleaseItem(
        filename="hebrew_genizah_ppocrv6_ft_synth_v1.safetensors",
        target_repo=HEBREW_NC_HF_REPO,
        base_license="Apache-2.0",
        extra_licenses=("CC-BY-4.0", "CC-BY-NC-4.0"),
        wave="wave6",
        synthetic_augmented=True,
    ),
)


def audit_manifest(*, include_optional_pending: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in HF_RELEASE_MANIFEST:
        if item.optional_pending and not include_optional_pending:
            continue
        audit = compute_effective_model_license(
            item.base_license,
            item.registry_datasets,
            extra_licenses=item.extra_licenses,
        )
        ok, msg = validate_hf_release_target(item.target_repo, audit)
        rows.append(
            {
                "item": item,
                "audit": audit,
                "valid": ok,
                "message": msg,
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="License-gated Hugging Face release & reorganization tool.")
    ap.add_argument("--dry-run", action="store_true", default=True, help="Audit and print plan without touching HF (default)")
    ap.add_argument("--apply", action="store_true", help="Actually execute HF uploads, card updates, and commercial-repo cleanups")
    ap.add_argument("--models-dir", type=Path, default=None, help="Directory holding local .mlmodel/.safetensors files (e.g. \\\\wsl.localhost\\Debian\\home\\frohrweck\\kraken-models)")
    ap.add_argument("--wave-only", type=str, default="", help="Optional filter: upload only a specific wave (e.g. wave6)")
    ap.add_argument("--include-pending", action="store_true", help="Include pending Wave 6 models (sanskrit_devanagari_pothi_ppocrv6_ft)")
    ap.add_argument("--cards-only", action="store_true", help="Upload audited README.md model cards only")
    ap.add_argument("--force-reupload", action="store_true", help="Re-upload weights even if kraken/<filename> already exists on the target HF repo")
    ap.add_argument("--delete-retired", action="store_true", help="Delete RETIRED_FROM_COMMERCIAL_REPO files from rediscover-models after confirming they exist in -nc")
    args = ap.parse_args()

    rows = audit_manifest(include_optional_pending=args.include_pending)
    failures = [r for r in rows if not r["valid"]]

    print(f"=== Rediscover HF License Release Audit ({len(rows)} models) ===")
    for r in rows:
        it: HfModelReleaseItem = r["item"]
        au = r["audit"]
        status = "OK  " if r["valid"] else "FAIL"
        print(
            f"  [{status}] {it.filename:46s} | {it.target_repo:38s} | "
            f"eff={au['effective_license']:16s} | comm={str(au['commercial_safe']):5s} | wave={it.wave}"
        )
        if not r["valid"]:
            print(f"         REASON: {r['message']}")

    print(f"\nRetired from `{COMMERCIAL_SAFE_HF_REPO}` (moved to `{NC_HF_REPO}`): {len(RETIRED_FROM_COMMERCIAL_REPO)} file(s)")
    for rel in RETIRED_FROM_COMMERCIAL_REPO:
        print(f"  - {rel}")

    print("\nAudited HF Model Cards:")
    for repo, card_p in HF_CARD_FILES.items():
        print(f"  - {repo:38s} <- {card_p.relative_to(ROOT)} (exists={card_p.exists()})")

    if failures:
        print(f"\n[BLOCKED] {len(failures)} model(s) failed license validation. Fix manifest before applying.")
        return 2

    if not args.apply:
        print("\n[DRY-RUN OK] All license gates passed. Re-run with `--apply --models-dir <dir>` to execute on Hugging Face.")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    existing_by_repo: dict[str, set[str]] = {
        repo: set(api.list_repo_files(repo_id=repo, repo_type="model"))
        for repo in HF_CARD_FILES
    }

    # 1. Upload audited model cards (+ Wave 6 master scorecard if present)
    w6_scorecard = ROOT / "data/eval/wave6_master_scorecard.md"
    for repo, card_p in HF_CARD_FILES.items():
        if not card_p.exists():
            raise FileNotFoundError(f"Missing model card: {card_p}")
        print(f"[HF] Uploading README.md -> {repo}")
        api.upload_file(
            path_or_fileobj=str(card_p),
            path_in_repo="README.md",
            repo_id=repo,
            repo_type="model",
            commit_message="Update audited per-model license table and Wave 6 scorecards",
        )
        if w6_scorecard.exists():
            print(f"[HF] Uploading eval/wave6_master_scorecard.md -> {repo}")
            api.upload_file(
                path_or_fileobj=str(w6_scorecard),
                path_in_repo="eval/wave6_master_scorecard.md",
                repo_id=repo,
                repo_type="model",
                commit_message="Upload Wave 6 PP-OCRv6 master A/B scorecard",
            )

    # 2. Upload weights if requested (skip already-present files unless --force-reupload)
    if not args.cards_only:
        if args.models_dir is None or not args.models_dir.exists():
            raise SystemExit("Pass --models-dir pointing to local .mlmodel/.safetensors directory when using --apply.")
        for r in rows:
            it = r["item"]
            if args.wave_only and it.wave != args.wave_only:
                continue
            remote_path = f"kraken/{it.filename}"
            if not args.force_reupload and remote_path in existing_by_repo.get(it.target_repo, set()):
                print(f"  [SKIP already on HF] {it.target_repo}/{remote_path}")
                continue
            src = args.models_dir / it.filename
            if not src.exists():
                print(f"  [SKIP missing local file] {src}")
                continue
            print(f"[HF] Uploading {it.filename} -> {it.target_repo}/{remote_path}")
            api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=remote_path,
                repo_id=it.target_repo,
                repo_type="model",
                commit_message=f"Upload {it.filename} ({r['audit']['effective_license']})",
            )
            existing_by_repo.setdefault(it.target_repo, set()).add(remote_path)

    # 3. Safely retire NC files from commercial-safe repo ONLY after verifying presence in -nc
    if args.delete_retired:
        nc_files = set(api.list_repo_files(repo_id=NC_HF_REPO, repo_type="model"))
        comm_files = set(api.list_repo_files(repo_id=COMMERCIAL_SAFE_HF_REPO, repo_type="model"))
        for rel in RETIRED_FROM_COMMERCIAL_REPO:
            if rel not in comm_files:
                continue
            if rel not in nc_files:
                print(f"  [HOLD] Refusing to delete {rel} from {COMMERCIAL_SAFE_HF_REPO}: not yet present in {NC_HF_REPO}!")
                continue
            print(f"[HF] Deleting retired NC file {rel} from {COMMERCIAL_SAFE_HF_REPO} (verified in {NC_HF_REPO})")
            api.delete_file(
                path_in_repo=rel,
                repo_id=COMMERCIAL_SAFE_HF_REPO,
                repo_type="model",
                commit_message=f"Move {rel} to {NC_HF_REPO} per dual-layer license audit",
            )

    print("\n[OK] Hugging Face sync completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
