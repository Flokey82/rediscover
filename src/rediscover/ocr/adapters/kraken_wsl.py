"""Optional WSL2 Kraken HTR adapter (polygon segmentation + per-word bboxes + confidence)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from rediscover.ocr.schema import OcrChar, OcrLine, OcrPage, OcrWord

# Configurable WSL2 / Linux Kraken paths (override via env vars; zero hardcoded local usernames!)
KRAKEN_MODELS_DIR: str = os.environ.get("REDISCOVER_KRAKEN_MODELS_DIR", "~/kraken-models").rstrip("/")
KRAKEN_WSL_PYTHON: str = os.environ.get("REDISCOVER_KRAKEN_PYTHON", "~/kraken-venv/bin/python")
KRAKEN_ROCM_WSL_PYTHON: str = os.environ.get("REDISCOVER_KRAKEN_ROCM_PYTHON", "~/kraken-rocm-venv/bin/python")
KRAKEN_CUDA_WSL_PYTHON: str = os.environ.get("REDISCOVER_KRAKEN_CUDA_PYTHON", "~/kraken-cuda-venv/bin/python")
DEFAULT_KRAKEN_BLLA_DEVICE: str = os.environ.get("REDISCOVER_KRAKEN_BLLA_DEVICE", "cpu")
DEFAULT_KRAKEN_REC_DEVICE: str = os.environ.get("REDISCOVER_KRAKEN_REC_DEVICE", "cpu")
ROCM_BLLA_ENV: dict[str, str] = {
    "HSA_ENABLE_DXG_DETECTION": "1",
    "HSA_TOOLS_DISABLE_REGISTER": "1",
    "MIOPEN_FIND_MODE": "FAST",
    "TORCH_COMPILE_DISABLE": "1",
}


def resolve_blla_device(seg_device: str | None = None) -> str:
    """Resolve optional BLLA layout segmentation device (`cpu` default; opt-in `cuda:0` / `rocm` / `gpu`).

    Reads `REDISCOVER_KRAKEN_BLLA_DEVICE` dynamically when `seg_device` is omitted so callers can
    keep GPU 100% idle by default (`cpu`) and opt in to Radeon 890M ROCm BLLA (`1.62x` faster
    2D-Conv segmentation) whenever the GPU is free. 1D BiLSTM line HTR always stays on CPU.
    """
    raw = seg_device if seg_device is not None else os.environ.get("REDISCOVER_KRAKEN_BLLA_DEVICE", "cpu")
    norm = (raw or "cpu").strip().lower()
    if norm in {"rocm", "gpu", "cuda"}:
        return "cuda:0"
    if norm.startswith("cuda:"):
        return norm
    return "cpu"


def is_gpu_blla_device(seg_device: str | None = None) -> bool:
    """Return True iff the resolved BLLA segmentation device requests ROCm/CUDA GPU."""
    return resolve_blla_device(seg_device).startswith("cuda")


def resolve_rec_device(rec_device: str | None = None) -> str:
    """Resolve optional Kraken 7 `PP-OCRv6` (`.safetensors`) recognition device (`cpu` default; opt-in `cuda:0` / `rocm` / `gpu`).

    Strictly defaults to `"cpu"` so busy GPU workloads stay untouched. When opted in for `.safetensors`
    2D-attention `PP-OCRv6` checkpoints, Radeon 890M ROCm runs `2.73x` faster (`4.19s/p` vs `11.46s/p` CPU).
    Legacy 1D-BiLSTM `.mlmodel` networks always stay on CPU.
    """
    raw = rec_device if rec_device is not None else os.environ.get("REDISCOVER_KRAKEN_REC_DEVICE", "cpu")
    norm = (raw or "cpu").strip().lower()
    if norm in {"rocm", "gpu", "cuda"}:
        return "cuda:0"
    if norm.startswith("cuda:"):
        return norm
    return "cpu"


def is_gpu_rec_device(rec_device: str | None = None) -> bool:
    """Return True iff the resolved recognition device requests ROCm/CUDA GPU."""
    return resolve_rec_device(rec_device).startswith("cuda")


def _mpath(filename: str) -> str:
    return f"{KRAKEN_MODELS_DIR}/{filename}"


# Explicit semantic versions for every promoted specialist & segmenter (used in OCR provenance logs
# so future re-OCR passes can filter documents processed by older checkpoints).
KRAKEN_MODEL_VERSIONS: dict[str, str] = {
    "arabic_muharaf": "muharaf_base",
    "arabic_tarima": "tarima_base",
    "arabic_documentary_ft": "v6_clean",
    "arabic_documentary_ft_synth_v2": "phase5_3e_synth_v2",
    "arabic_documentary_ft_synth_v3": "wave3_synth_v3",
    "hebrew_biblia": "biblia_01_base",
    "hebrew_sephardi": "sephardi_01_base",
    "hebrew_codex_biblia_ft": "w5_v1_clean",
    "hebrew_codex_biblia_ft_synth_v1": "w5_synth_v1",
    "hebrew_genizah_ft": "v4_clean",
    "hebrew_genizah_ft_synth_v2": "phase5_3e_synth_v2",
    "latin_catmus": "catmus_1.6.0_base",
    "european_mccatmus": "mccatmus_v1_base",
    "german_kanzlei_ft": "s13_v2_clean",
    "german_kanzlei_ft_synth_v2": "wave3_synth_v2",
    "german_kurrent_ft": "s13_v2_clean",
    "german_kurrent_ft_synth_v2": "wave3_synth_v2",
    "western_early_modern_ft": "s13_v3_clean",
    "western_early_modern_ft_synth_v2": "wave3_synth_v2",
    "european_vernacular_em_ft": "s13_v1_clean",
    "european_vernacular_em_ft_synth_v2": "wave3_synth_v2",
    "greek_minuscule": "pta_s9_12_nfc_base",
    "greek_byz_ren_ft": "s13_v2_clean",
    "greek_byz_ren_ft_synth_v2": "wave3_synth_v2",
    "greek_papyrus_ft": "w5_v3_clean",
    "greek_papyrus_ft_synth_v2": "phase5_3e_synth_v2",
    "greek_papyrus_ft_synth_v3": "wave3_synth_v3",
    "greek_papyrus_ft_synth_v4": "w5_synth_v4",
    "syriac_sophro_mhiro": "sophro_mhiro_base",
    "syriac_codex_ft": "s13_v3_clean",
    "syriac_codex_ft_synth_v2": "wave3_synth_v2",
    "slavonic_cyrillic": "cyr02full_base",
    "slavonic_glagolitic": "glago01_base",
    "coptic_codex_ft": "scam_a_v1_clean",
    "coptic_codex_ft_synth_v2": "w5_synth_v2",
    "armenian_codex_ft": "v1_clean",
    "ethiopic_ppocrv6": "ppocrv6_ethiopic_base",
    "ethiopic_geez_ft": "s13_v2_clean",
    "ethiopic_geez_ft_synth_v2": "wave3_synth_v2",
    "sanskrit_devanagari_ft": "s13_v2_clean",
    "sanskrit_devanagari_ft_synth_v2": "wave3_synth_v2",
    "sanskrit_devanagari_apache_ft": "w5_v1_clean",
    "sanskrit_devanagari_apache_ft_synth_v1": "w5_synth_v1",
    "ppocrv6_multilingual": "ppocrv6_medium_base",
    "greek_papyrus_ppocrv6_ft": "w6_v1_clean",
    "greek_papyrus_ppocrv6_ft_synth_v1": "w6_synth_v1",
    "hebrew_genizah_ppocrv6_ft": "w6_v1_clean",
    "hebrew_genizah_ppocrv6_ft_synth_v1": "w6_synth_v1",
    "arabic_documentary_ppocrv6_ft": "w6_v1_clean",
    "german_kurrent_ppocrv6_ft": "w9_v3_clean",
    "german_kurrent_ppocrv6_ft_synth_v1": "w9_synth_v1",
    "german_kurrent_ppocrv6_ft_synth_v2": "w10_synth_v2",
    "german_kanzlei_commercial_ppocrv6_ft": "w11_v1_comm_clean",
    "german_kanzlei_commercial_ppocrv6_ft_synth_v1": "w12_v1_comm_synth",
    "french_18c_maritime_ppocrv6_ft_synth_v1": "w12_v1_comm_synth",
    "italian_baroque_avvisi_lam_nc_v1": "w12_v1_nc_synth",
    "modern_cursive_ppocrv6_ft": "w11_v3_clean",
    "modern_cursive_ppocrv6_ft_synth_v1": "w9_synth_v1",
    "modern_cursive_ppocrv6_ft_synth_v2": "w10_synth_v2",
    "modern_cursive_ppocrv6_ft_synth_v3": "w11_synth_v3",
    "arabic_naskh_ppocrv6_ft": "w11_v2_rasam_clean",
    "arabic_naskh_ppocrv6_ft_synth_v1": "w9_synth_v1",
    "arabic_naskh_ppocrv6_ft_synth_v2": "w11_synth_v2",
    "western_humanist_16c_ppocrv6_ft": "w9_v1_clean",
    "western_humanist_16c_ppocrv6_ft_synth_v1": "w9_synth_v1",
    "zurich_reformation_16c_ppocrv6_ft_synth_v1": "w13_v1_comm_synth",
    "latin_medieval_onb_ppocrv6_ft_synth_v1": "w9_onb_synth_v1",
    "greek_byz_ren_ppocrv6_ft": "w9_v1_clean",
    "greek_byz_ren_ppocrv6_ft_synth_v1": "w9_synth_v1",
    "ethiopic_geez_ppocrv6_ft": "w9_v2_clean",
    "ethiopic_geez_ppocrv6_ft_synth_v1": "w9_v2_synth_v1",
    "hebrew_commercial_ppocrv6_ft_synth_v1": "w9_synth_v1",
    "german_kanzlei_ppocrv6_ft": "w9_v1_nc_clean",
    "european_vernacular_em_ppocrv6_ft": "w9_v1_nc_clean",
    "european_vernacular_em_ppocrv6_ft_synth_v1": "w9_nc_synth_v1",
    "syriac_codex_ppocrv6_ft": "w9_v2_nc_clean",
    "syriac_codex_ppocrv6_ft_synth_v1": "w9_nc_synth_v1",
    "armenian_codex_ppocrv6_ft": "w6_v1_clean",
    "persian_nastaliq_ppocrv6_ft": "w9_v2_nc_clean",
    "persian_nastaliq_ppocrv6_ft_synth_v1": "w9_v2_nc_synth_v1",
    "urdu_nastaliq_commercial_ppocrv6_ft": "w12_v1_comm_clean",
    "ottoman_riqah_ppocrv6_ft": "w9_v2_nc_clean",
    "ottoman_riqah_ppocrv6_ft_synth_v1": "w9_v2_nc_synth_v1",
    "latin_gothic_mufi_ppocrv6_ft": "track1_v1_clean",
    "latin_gothic_mufi_ppocrv6_ft_synth_v1": "track3_livingfont_v1",
    "european_vernacular_em_commercial_ft": "comm_v1_clean",
    "syriac_codex_commercial_ft": "comm_v1_clean",
    "greek_byz_ren_commercial_ft": "comm_v2_palatine_clean",
    "arabic_commercial_ft": "comm_v1_clean",
    "sanskrit_devanagari_ccby_ft": "comm_v2_clean",
    "tibetan_pecha_ccby_ft": "frontier_v1_clean",
    "hebrew_commercial_ppocrv6_ft": "frontier_v1_clean",
    "coptic_commercial_ft": "frontier_v1_clean",
    "greek_papyrus_commercial_ppocrv6_ft": "frontier_v1_clean",
}

KRAKEN_SEG_MODEL_VERSIONS: dict[str, str] = {
    "stock_blla": "stock_blla_default",
    "blla_wave4_archival": "wave4_archival_v1",
    "blla_wave5_commercial": "wave5_commercial_v2",
    "blla_wave6_commercial": "wave6_commercial_v1",
    "blla_wave7_commercial": "wave7_commercial_soup_v1",
    "blla_wave9_commercial": "wave9_commercial_soup_v1",
    "blla_wave10_commercial": "wave10_commercial_soup_v1",
}


def resolve_model_version_meta(preset_or_path: str | None) -> dict[str, Any]:
    """Resolve preset ID, semantic version tag, and lineage flags from a preset ID or model path."""
    raw = (preset_or_path or "").strip()
    if not raw:
        return {
            "preset_id": "",
            "model_version": "unknown",
            "synthetic_augmented": False,
            "base_clean_model": "",
        }
    if raw in KRAKEN_MODELS:
        m = KRAKEN_MODELS[raw]
        return {
            "preset_id": raw,
            "model_version": KRAKEN_MODEL_VERSIONS.get(raw, "unversioned"),
            "synthetic_augmented": bool(m.get("synthetic_augmented", False)),
            "base_clean_model": str(m.get("base_clean_model") or raw),
        }
    fname = Path(raw).name
    for pid, m in KRAKEN_MODELS.items():
        if m.get("path") == raw or Path(str(m.get("path") or "")).name == fname:
            return {
                "preset_id": pid,
                "model_version": KRAKEN_MODEL_VERSIONS.get(pid, "unversioned"),
                "synthetic_augmented": bool(m.get("synthetic_augmented", False)),
                "base_clean_model": str(m.get("base_clean_model") or pid),
            }
    return {
        "preset_id": Path(raw).stem,
        "model_version": "custom",
        "synthetic_augmented": "_synth" in fname.lower(),
        "base_clean_model": "",
    }


def resolve_seg_model_version_meta(seg_id_or_path: str | None) -> dict[str, Any]:
    """Resolve segmentation model ID, semantic version tag, and synthetic flag."""
    raw = (seg_id_or_path or "").strip()
    if not raw or raw == "stock_blla":
        return {
            "seg_model_id": "stock_blla",
            "seg_model_version": KRAKEN_SEG_MODEL_VERSIONS["stock_blla"],
            "seg_synthetic_augmented": False,
        }
    if raw in KRAKEN_SEG_MODELS:
        m = KRAKEN_SEG_MODELS[raw]
        return {
            "seg_model_id": raw,
            "seg_model_version": KRAKEN_SEG_MODEL_VERSIONS.get(raw, "unversioned"),
            "seg_synthetic_augmented": bool(m.get("synthetic_augmented", False)),
        }
    fname = Path(raw).name
    for sid, m in KRAKEN_SEG_MODELS.items():
        if m.get("path") and (m["path"] == raw or Path(str(m["path"])).name == fname):
            return {
                "seg_model_id": sid,
                "seg_model_version": KRAKEN_SEG_MODEL_VERSIONS.get(sid, "unversioned"),
                "seg_synthetic_augmented": bool(m.get("synthetic_augmented", False)),
            }
    return {
        "seg_model_id": Path(raw).stem,
        "seg_model_version": "custom",
        "seg_synthetic_augmented": "wave4" in fname.lower() or "synth" in fname.lower(),
    }


# Pre-installed WSL2 Kraken HTR model presets
KRAKEN_MODELS: dict[str, dict[str, Any]] = {
    "arabic_muharaf": {
        "id": "arabic_muharaf",
        "label": "Arabic Naskh (Muharaf HTR)",
        "path": _mpath("muharaf_rec_best.mlmodel"),
        "script": "arabic",
        "rtl": True,
        "description": "Best general model for premodern Arabic manuscripts (Naskh/Ruq'ah).",
    },
    "arabic_documentary_ft": {
        "id": "arabic_documentary_ft",
        "label": "Arabic Documentary & Genizah Petitions (Muharaf Fine-Tuned)",
        "path": _mpath("arabic_documentary_ft.mlmodel"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": False,
        "description": "Muharaf fine-tuned on rasm-aligned PGP Egyptian documentary Arabic petitions & letters.",
    },
    "arabic_documentary_ft_synth_v2": {
        "id": "arabic_documentary_ft_synth_v2",
        "label": "Arabic Documentary & Medical (Phase 5.3e Synthetic-Hardened V2)",
        "path": _mpath("arabic_documentary_ft_synth_v2.mlmodel"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "arabic_documentary_ft",
        "description": "Clean arabic_documentary_ft v5 adapted with ~25% Phase 5.3e curriculum synthetic shards (separate from clean checkpoint).",
    },
    "arabic_documentary_ft_synth_v3": {
        "id": "arabic_documentary_ft_synth_v3",
        "label": "Arabic Documentary & Christian Arabic (Wave 3 Fresh Joint Synthetic V3)",
        "path": _mpath("arabic_documentary_ft_synth_v3.mlmodel"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "arabic_documentary_ft",
        "description": "Fresh from Muharaf base on v6 clean GT (PGP+RASAM+Muharaf+Agapet) + ~25% Phase 5.3e curriculum synthetic shards.",
    },
    "hebrew_biblia": {
        "id": "hebrew_biblia",
        "label": "Medieval Hebrew / Judaeo-Arabic (BiblIA General)",
        "path": _mpath("hebrew_biblia.mlmodel"),
        "script": "hebrew",
        "rtl": True,
        "description": "All-hand medieval Hebrew & Judaeo-Arabic HTR (82% conf on MS Hebrew A16).",
    },
    "hebrew_codex_biblia_ft": {
        "id": "hebrew_codex_biblia_ft",
        "label": "Medieval Hebrew Codices — Ashkenazi/Italian/Sephardi (BiblIA Fine-Tuned, CC-BY-NC-SA-4.0)",
        "path": _mpath("hebrew_codex_biblia_ft.mlmodel"),
        "script": "hebrew",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-SA-4.0",
        "description": "BiblIA_01 fine-tuned fresh on 9,868 pixel-exact Ashkenazi/Italian/Sephardi codex lines (CC-BY-NC-SA-4.0, Zenodo 5167263; zero Genizah cursive lines).",
    },
    "hebrew_codex_biblia_ft_synth_v1": {
        "id": "hebrew_codex_biblia_ft_synth_v1",
        "label": "Medieval Hebrew Codices — BiblIA (Wave 5 Joint Synthetic V1, CC-BY-NC-SA-4.0)",
        "path": _mpath("hebrew_codex_biblia_ft_synth_v1.mlmodel"),
        "script": "hebrew",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "hebrew_codex_biblia_ft",
        "license": "CC-BY-NC-SA-4.0",
        "description": "Fresh from BiblIA_01 on 9,868 clean CC-BY-NC-SA-4.0 codex lines + 3,402 (~25%) Phase 5.3e curriculum synthetic lines.",
    },
    "hebrew_genizah_ft": {
        "id": "hebrew_genizah_ft",
        "label": "Cairo Genizah Hebrew / Judaeo-Arabic (BiblIA PGP Fine-Tuned)",
        "path": _mpath("hebrew_genizah_ft.mlmodel"),
        "script": "hebrew",
        "rtl": True,
        "synthetic_augmented": False,
        "description": "BiblIA fine-tuned on aligned PGP Genizah lines (~2x exact GT word matches on held-out Genizah letters/contracts).",
    },
    "hebrew_genizah_ft_synth_v2": {
        "id": "hebrew_genizah_ft_synth_v2",
        "label": "Cairo Genizah Hebrew / Judaeo-Arabic (Phase 5.3e Synthetic-Hardened V2)",
        "path": _mpath("hebrew_genizah_ft_synth_v2.mlmodel"),
        "script": "hebrew",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "hebrew_genizah_ft",
        "description": "Clean hebrew_genizah_ft v4 adapted with 25% Phase 5.3e curriculum synthetic shards (separate from clean checkpoint).",
    },
    "hebrew_sephardi": {
        "id": "hebrew_sephardi",
        "label": "Medieval Hebrew / Genizah (Sephardi Bookhand)",
        "path": _mpath("hebrew_sephardi.mlmodel"),
        "script": "hebrew",
        "rtl": True,
        "description": "Sephardi & Maghrebi bookhand model (tailored for Cairo Genizah hands).",
    },
    "arabic_tarima": {
        "id": "arabic_tarima",
        "label": "Arabic Classical (TariMa HTR)",
        "path": _mpath("tarima_manuscript_best.mlmodel"),
        "script": "arabic",
        "rtl": True,
        "description": "Alternative premodern Arabic manuscript model (TariMa).",
    },
    "latin_catmus": {
        "id": "latin_catmus",
        "label": "Medieval Latin & Romance (CATMuS-Medieval 1.6)",
        "path": _mpath("catmus-medieval-1.6.0.mlmodel"),
        "script": "latin",
        "rtl": False,
        "description": "Graphematic medieval Latin/French/Italian/Spanish HTR covering Gothic, Carolingian, Humanist & MUFI abbreviations.",
    },
    "european_mccatmus": {
        "id": "european_mccatmus",
        "label": "Early Modern European 16th-21st c. (McCATMuS V1)",
        "path": _mpath("McCATMuS_nfd_nofix_V1.mlmodel"),
        "script": "european",
        "rtl": False,
        "description": "Diachronic 16th-21st c. handwritten & printed European correspondence model (118k lines, French/Latin/English).",
    },
    "german_kanzlei_ft": {
        "id": "german_kanzlei_ft",
        "label": "Historic German Kanzleischrift 15th-17th c. (CATMuS Fine-Tuned)",
        "path": _mpath("german_kanzlei_ft.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "CATMuS fine-tuned on Early New High German Kanzleischrift charters (Königsfelden + BBAW 15c + Water-Damaged ENHG + ICFHR 2016).",
    },
    "german_kanzlei_ft_synth_v2": {
        "id": "german_kanzlei_ft_synth_v2",
        "label": "Historic German Kanzleischrift 15th-17th c. (Wave 3 Fresh Joint Synthetic V2)",
        "path": _mpath("german_kanzlei_ft_synth_v2.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "german_kanzlei_ft",
        "description": "Fresh from CATMuS 1.6 base on German Kanzlei v2 clean GT + ~25% Phase 5.3e curriculum synthetic shards.",
    },
    "german_kurrent_ft": {
        "id": "german_kurrent_ft",
        "label": "Historic German Kurrent 17th-20th c. (McCATMuS Fine-Tuned)",
        "path": _mpath("german_kurrent_ft.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "McCATMuS fine-tuned on German Kurrent script (Basel Grundbuch + Dresden 1673 + Swiss 1848-1903).",
    },
    "german_kurrent_ft_synth_v2": {
        "id": "german_kurrent_ft_synth_v2",
        "label": "Historic German Kurrent 17th-20th c. (Wave 3 Fresh Joint Synthetic V2)",
        "path": _mpath("german_kurrent_ft_synth_v2.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "german_kurrent_ft",
        "description": "Fresh from McCATMuS V1 base on German Kurrent v2 clean GT + ~25% Phase 5.3e curriculum synthetic shards.",
    },
    "western_early_modern_ft": {
        "id": "western_early_modern_ft",
        "label": "16th-c. Western Humanist Latin (McCATMuS Fine-Tuned)",
        "path": _mpath("western_early_modern_ft.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "McCATMuS fine-tuned on 16th-c. Western Humanist Latin hands (Gwalther + Bullinger).",
    },
    "western_early_modern_ft_synth_v2": {
        "id": "western_early_modern_ft_synth_v2",
        "label": "16th-c. Western Humanist Latin (Wave 3 Fresh Joint Synthetic V2)",
        "path": _mpath("western_early_modern_ft_synth_v2.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "western_early_modern_ft",
        "description": "Fresh from McCATMuS V1 base on 16th-c. Humanist Latin clean GT (Gwalther + Bullinger) + ~25% Phase 5.3e curriculum synthetic shards.",
    },
    "european_vernacular_em_ft": {
        "id": "european_vernacular_em_ft",
        "label": "Early Modern European Vernacular 17th-18th c. (McCATMuS Fine-Tuned)",
        "path": _mpath("european_vernacular_em_ft.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "McCATMuS fine-tuned on 17th-18th c. Western European vernacular correspondence (CREMMA-17/18 French + EpiSearch Italian).",
    },
    "european_vernacular_em_ft_synth_v2": {
        "id": "european_vernacular_em_ft_synth_v2",
        "label": "Early Modern European Vernacular 17th-18th c. (Wave 3 Fresh Joint Synthetic V2)",
        "path": _mpath("european_vernacular_em_ft_synth_v2.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "european_vernacular_em_ft",
        "description": "Fresh from McCATMuS V1 base on CREMMA-17/18 French + EpiSearch Italian clean GT + ~25% Phase 5.3e curriculum synthetic shards.",
    },
    "greek_minuscule": {
        "id": "greek_minuscule",
        "label": "Byzantine & Ancient Greek Minuscule (PTA 9th-12th c.)",
        "path": _mpath("greek_minuscule_s9-12_NFC.mlmodel"),
        "script": "greek",
        "rtl": False,
        "description": "Patristic Text Archive NFC-normalized Greek minuscule HTR model (base for Greek codices & papyrus fine-tuning).",
    },
    "greek_byz_ren_ft": {
        "id": "greek_byz_ren_ft",
        "label": "Byzantine & Renaissance Greek 10th-16th c. (PTA Fine-Tuned)",
        "path": _mpath("greek_byz_ren_ft.mlmodel"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "PTA Greek minuscule fine-tuned on 10th-16th c. Byzantine & Renaissance codices (Palatine 10c + EPARCHOS + Stavronikita + BnF 1360).",
    },
    "greek_byz_ren_ft_synth_v2": {
        "id": "greek_byz_ren_ft_synth_v2",
        "label": "Byzantine & Renaissance Greek 10th-16th c. (Wave 3 Fresh Joint Synthetic V2)",
        "path": _mpath("greek_byz_ren_ft_synth_v2.mlmodel"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "greek_byz_ren_ft",
        "description": "Fresh from PTA Greek minuscule base on Byzantine/Renaissance v2 clean GT + ~25% Phase 5.3e curriculum synthetic shards.",
    },
    "greek_papyrus_ft": {
        "id": "greek_papyrus_ft",
        "label": "Ancient Greek Papyri (Zenon + Hell-Date + ICDAR2023 Fine-Tuned v3)",
        "path": _mpath("greek_papyrus_ft.mlmodel"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "Greek minuscule model fine-tuned fresh on 4,953 pixel-exact human-annotated ancient Greek papyrus lines (Zenon + Hell-Date + ICDAR 2023).",
    },
    "greek_papyrus_ft_synth_v2": {
        "id": "greek_papyrus_ft_synth_v2",
        "label": "Ancient Greek Papyri (Phase 5.3e Synthetic-Hardened V2)",
        "path": _mpath("greek_papyrus_ft_synth_v2.mlmodel"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "greek_papyrus_ft",
        "description": "Clean greek_papyrus_ft v1 adapted with 30% Phase 5.3e curriculum papyrus synthetic shards (separate from clean checkpoint).",
    },
    "greek_papyrus_ft_synth_v3": {
        "id": "greek_papyrus_ft_synth_v3",
        "label": "Ancient Greek Papyri (Wave 3 Fresh Joint Synthetic V3)",
        "path": _mpath("greek_papyrus_ft_synth_v3.mlmodel"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "greek_papyrus_ft",
        "description": "Fresh from PTA Greek minuscule base on Zenon + Hell-Date clean GT + ~25% Phase 5.3e curriculum papyrus synthetic shards.",
    },
    "greek_papyrus_ft_synth_v4": {
        "id": "greek_papyrus_ft_synth_v4",
        "label": "Ancient Greek Papyri (Wave 5 Fresh Joint Synthetic V4)",
        "path": _mpath("greek_papyrus_ft_synth_v4.mlmodel"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "greek_papyrus_ft",
        "description": "Fresh from PTA Greek minuscule base on 4,953 Zenon + Hell-Date + ICDAR 2023 clean lines + ~25% Phase 5.3e curriculum papyrus synthetic shards.",
    },
    "syriac_codex_ft": {
        "id": "syriac_codex_ft",
        "label": "Classical Syriac Manuscripts (Serto / Estrangelo / East Syriac Fine-Tuned)",
        "path": _mpath("syriac_codex_ft.mlmodel"),
        "script": "syriac",
        "rtl": True,
        "synthetic_augmented": False,
        "description": "Sophro Mhiro fine-tuned on gold PAGE-XML codices (Serto + Estrangelo + East Syriac Alqosh 65).",
    },
    "syriac_codex_ft_synth_v2": {
        "id": "syriac_codex_ft_synth_v2",
        "label": "Classical Syriac Manuscripts (Wave 3 Fresh Joint Synthetic V2)",
        "path": _mpath("syriac_codex_ft_synth_v2.mlmodel"),
        "script": "syriac",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "syriac_codex_ft",
        "description": "Fresh from Sophro Mhiro base on Syriac v3 clean GT (Serto + Estrangelo + East Syriac) + ~25% Phase 5.3e curriculum synthetic shards.",
    },
    "syriac_sophro_mhiro": {
        "id": "syriac_sophro_mhiro",
        "label": "Classical Syriac Multi-Script (Beth Mardutho Sophro Mhiro, CC-BY-4.0)",
        "path": _mpath("syriac_sophro_mhiro.mlmodel"),
        "script": "syriac",
        "rtl": True,
        "description": "Beth Mardutho / Princeton 41-MS Syriac ATR model covering Serto, Estrangela & Eastern Syriac (Zenodo 17406773).",
    },
    "slavonic_cyrillic": {
        "id": "slavonic_cyrillic",
        "label": "Old Church Slavonic / Historic Cyrillic (11th-16th c., CC-BY-2.0)",
        "path": _mpath("slavonic_cyrillic.mlmodel"),
        "script": "cyrillic",
        "rtl": False,
        "description": "Generic Old Cyrillic uncial & semi-uncial HTR model (Cyr02full_best, Zenodo 7755483, CC-BY-2.0).",
    },
    "slavonic_glagolitic": {
        "id": "slavonic_glagolitic",
        "label": "Old Church Slavonic / Croatian Glagolitic (Glago01, CC-BY-2.0)",
        "path": _mpath("glago01_best.mlmodel"),
        "script": "glagolitic",
        "rtl": False,
        "license": "CC-BY-2.0",
        "description": "Glagolitic HTR model (Glago01_best, Zenodo 7755504, CC-BY-2.0) covering Old Church Slavonic & Croatian angular Glagolitic manuscripts.",
    },
    "coptic_codex_ft": {
        "id": "coptic_codex_ft",
        "label": "Coptic Manuscripts (Sahidic SCAM-A Fine-Tuned, CC-BY-SA-4.0)",
        "path": _mpath("coptic_codex_ft.mlmodel"),
        "script": "coptic",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "Kraken VGSL fine-tuned on Vatican Sahidic Coptic SCAM-A codices (7.42% skel CER, 90.1% val acc).",
    },
    "coptic_codex_ft_synth_v2": {
        "id": "coptic_codex_ft_synth_v2",
        "label": "Coptic Manuscripts (Wave 5 Joint Synthetic V2)",
        "path": _mpath("coptic_codex_ft_synth_v2.mlmodel"),
        "script": "coptic",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "coptic_codex_ft",
        "description": "Fresh from PTA Greek minuscule base on SCAM-A Sahidic Coptic + 27.3% Phase 5.3e curriculum synthetic parchment damage.",
    },
    "armenian_codex_ft": {
        "id": "armenian_codex_ft",
        "label": "Classical Armenian Manuscripts (Bolorgir & Notrgir Fine-Tuned)",
        "path": _mpath("armenian_codex_ft.mlmodel"),
        "script": "armenian",
        "rtl": False,
        "description": "CATMuS fine-tuned on Classical Armenian canon-law codices (BnF Arm. 172 + UCLA MS 72; 8.09% test CER).",
    },
    "ethiopic_ppocrv6": {
        "id": "ethiopic_ppocrv6",
        "label": "Medieval & Pre-Modern Ethiopic / Ge'ez (PP-OCRv6 Medium, Apache-2.0)",
        "path": _mpath("pp-ocrv6-ethiopic.safetensors"),
        "script": "ethiopic",
        "rtl": False,
        "description": "Kraken 7.2 PP-OCRv6 medium fine-tuned on 49 medieval/pre-modern Ge'ez & Amharic codices (Zenodo 22757232, Apache-2.0).",
    },
    "ethiopic_geez_ft": {
        "id": "ethiopic_geez_ft",
        "label": "Historical Ethiopic / Ge'ez B&W & Parchment (HHD Fine-Tuned, CC-BY-4.0)",
        "path": _mpath("ethiopic_geez_ft.mlmodel"),
        "script": "ethiopic",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "CATMuS fine-tuned on 15,000 balanced B&W + parchment-augmented HHD-Ethiopic lines (22.79% test_18th CER, 18.03% test_rand CER).",
    },
    "ethiopic_geez_ft_synth_v2": {
        "id": "ethiopic_geez_ft_synth_v2",
        "label": "Historical Ethiopic / Ge'ez (Wave 3 Fresh Joint Synthetic V2)",
        "path": _mpath("ethiopic_geez_ft_synth_v2.mlmodel"),
        "script": "ethiopic",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "ethiopic_geez_ft",
        "description": "Fresh from CATMuS 1.6 base on 15,000 HHD-Ethiopic clean lines + ~25% Phase 5.3e frontier_codex_pothi synthetic lines.",
    },
    "sanskrit_devanagari_ft": {
        "id": "sanskrit_devanagari_ft",
        "label": "Historical Sanskrit Devanagari Manuscripts (eGangotri Pothi Fine-Tuned)",
        "path": _mpath("sanskrit_devanagari_ft.mlmodel"),
        "script": "sanskrit",
        "rtl": False,
        "synthetic_augmented": False,
        "description": "CATMuS fine-tuned on line-aligned historical Sanskrit Devanagari pothi manuscripts (MIDF/eGangotri).",
    },
    "sanskrit_devanagari_ft_synth_v2": {
        "id": "sanskrit_devanagari_ft_synth_v2",
        "label": "Historical Sanskrit Devanagari Pothi (Wave 3 Fresh Joint Synthetic V2)",
        "path": _mpath("sanskrit_devanagari_ft_synth_v2.mlmodel"),
        "script": "sanskrit",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "sanskrit_devanagari_ft",
        "description": "Fresh from CATMuS 1.6 base on 11,001 eGangotri Sanskrit clean lines + ~25% Phase 5.3e frontier_codex_pothi synthetic lines.",
    },
    "sanskrit_devanagari_apache_ft": {
        "id": "sanskrit_devanagari_apache_ft",
        "label": "Commercial-Safe Devanagari / Sanskrit Print & Document (CC-BY-4.0)",
        "path": _mpath("sanskrit_devanagari_apache_ft.mlmodel"),
        "script": "sanskrit",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "Commercial-safe CC-BY-4.0 specialist trained fresh from CATMuS 1.6 (CC-BY-4.0, --resize new) on 4,437 visually QC-filtered himalaya-ai Devanagari lines (Apache-2.0; 5.43% test CER; zero NC data).",
    },
    "sanskrit_devanagari_apache_ft_synth_v1": {
        "id": "sanskrit_devanagari_apache_ft_synth_v1",
        "label": "Commercial-Safe Devanagari / Sanskrit (Wave 5 Joint Synthetic V1, CC-BY-4.0)",
        "path": _mpath("sanskrit_devanagari_apache_ft_synth_v1.mlmodel"),
        "script": "sanskrit",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "sanskrit_devanagari_apache_ft",
        "license": "CC-BY-4.0",
        "description": "Fresh from CATMuS 1.6 (CC-BY-4.0, --resize new) on 4,437 himalaya-ai Devanagari lines + 1,480 (25.0%) pothi-damage curriculum synth lines (4.77% held-out CER).",
    },
    "ppocrv6_multilingual": {
        "id": "ppocrv6_multilingual",
        "label": "Multilingual 44-Language Historical HTR (PP-OCRv6 Medium, Apache-2.0)",
        "path": _mpath("pp-ocrv6-medium.safetensors"),
        "script": "cyrillic",
        "rtl": False,
        "license": "Apache-2.0",
        "description": "Inria Kraken 7.2 PP-OCRv6 medium covering 44 languages / 10 scripts incl. Church Slavonic, Georgian, Persian & Ottoman (Zenodo 21788410).",
    },
    "greek_papyrus_ppocrv6_ft": {
        "id": "greek_papyrus_ppocrv6_ft",
        "label": "Ancient Greek Papyri — 2D-Attention (PP-OCRv6 Wave 6 Clean, CC-BY-NC-4.0)",
        "path": _mpath("greek_papyrus_ppocrv6_ft.safetensors"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-4.0",
        "description": "Kraken 7 PP-OCRv6 (pruned Greek codec) trained fresh from pp-ocrv6-medium (Apache-2.0) on 4,943 Zenon+Hell-Date+ICDAR23 papyrus lines (p2 0.5595 greedy / 0.5912 Beam, 38.27% CER; helldate 0.2633).",
    },
    "greek_papyrus_ppocrv6_ft_synth_v1": {
        "id": "greek_papyrus_ppocrv6_ft_synth_v1",
        "label": "Ancient Greek Papyri — 2D-Attention (PP-OCRv6 Wave 6 Synth V1, CC-BY-NC-4.0)",
        "path": _mpath("greek_papyrus_ppocrv6_ft_synth_v1.safetensors"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "greek_papyrus_ppocrv6_ft",
        "license": "CC-BY-NC-4.0",
        "description": "Fresh from pp-ocrv6-medium on 4,943 Greek papyrus clean lines + 1,438 (~22.5%) Phase 5.3e curriculum synth lines (p2 0.5390 greedy / 0.5634 Beam; helldate 0.2628).",
    },
    "hebrew_genizah_ppocrv6_ft": {
        "id": "hebrew_genizah_ppocrv6_ft",
        "label": "Cairo Genizah Hebrew / Judaeo-Arabic — 2D-Attention (PP-OCRv6 Wave 6 Clean, CC-BY-NC-4.0)",
        "path": _mpath("hebrew_genizah_ppocrv6_ft.safetensors"),
        "script": "hebrew",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-4.0",
        "description": "Kraken 7 PP-OCRv6 (pruned Hebrew codec) trained fresh from pp-ocrv6-medium (Apache-2.0) on 20,899 PGP Genizah lines (gold20 0.5136 Beam / 1,617 GT hits; heldout 0.3289; no BiblIA SA).",
    },
    "hebrew_genizah_ppocrv6_ft_synth_v1": {
        "id": "hebrew_genizah_ppocrv6_ft_synth_v1",
        "label": "Cairo Genizah Hebrew / Judaeo-Arabic — 2D-Attention (PP-OCRv6 Wave 6 Synth V1, CC-BY-NC-4.0)",
        "path": _mpath("hebrew_genizah_ppocrv6_ft_synth_v1.safetensors"),
        "script": "hebrew",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "hebrew_genizah_ppocrv6_ft",
        "license": "CC-BY-NC-4.0",
        "description": "Fresh from pp-ocrv6-medium on 20,899 PGP Genizah lines + 7,097 (25.3%) Phase 5.3e synth lines (all-time record gold20 0.5140 Beam; tricky 0.3242).",
    },
    "arabic_documentary_ppocrv6_ft": {
        "id": "arabic_documentary_ppocrv6_ft",
        "label": "Arabic Documentary & Genizah Petitions — 2D-Attention (PP-OCRv6 Wave 6 Clean, CC-BY-NC-SA-4.0)",
        "path": _mpath("arabic_documentary_ppocrv6_ft.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-SA-4.0",
        "description": "Kraken 7 PP-OCRv6 (pruned Arabic codec) trained fresh from pp-ocrv6-medium on 19,714 PGP+RASAM+Muharaf+Agapet lines (zero-overlap PGP-OOD10 0.2759 greedy / 0.3005 Beam; full gold20 0.5625 Beam).",
    },
    "german_kurrent_ppocrv6_ft": {
        "id": "german_kurrent_ppocrv6_ft",
        "label": "Historic German Kurrent 17th-20th c. — 2D-Attention (PP-OCRv6 Wave 9 v3 Clean, CC-BY-SA-4.0)",
        "path": _mpath("german_kurrent_ppocrv6_ft.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 Kraken 7 PP-OCRv6 v3 specialist on Basel (MIT) + Swiss 19c + Dresden x2 + 12px-padded ScaDS 10k + Bullinger 16c (gold12_kurrent 0.7435 / 18.78% CER vs v1 20.58%; Dresden 1673 0.9146 / 4.26% CER vs v1 5.53%; cures Egon Schiele letterhead).",
    },
    "german_kurrent_ppocrv6_ft_synth_v2": {
        "id": "german_kurrent_ppocrv6_ft_synth_v2",
        "label": "Historic German Kurrent 17th-20th c. — Synthetic Realism V2 (PP-OCRv6 Synth V2, CC-BY-SA-4.0)",
        "path": _mpath("german_kurrent_ppocrv6_ft_synth_v2.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "german_kurrent_ppocrv6_ft",
        "license": "CC-BY-SA-4.0",
        "description": "Wave 10 commercial-safe CC-BY-SA-4.0 Synthetic Realism v2 Kurrent specialist (violet aniline, soft-graphite pencil, uphill slant, CA corner bleed, wet-ink smears): gold12_kurrent 0.7470 / 18.78% CER (beats v3_synth & v3_clean!), Dresden 0.8978 / 4.69% CER, ScaDS-pad 28.60% (-2.73 pp vs v3_synth).",
    },
    "german_kurrent_ppocrv6_ft_synth_v1": {
        "id": "german_kurrent_ppocrv6_ft_synth_v1",
        "label": "Historic German Kurrent 17th-20th c. — Archival Hardened (PP-OCRv6 Synth V1, CC-BY-SA-4.0)",
        "path": _mpath("german_kurrent_ppocrv6_ft_synth_v1.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "german_kurrent_ppocrv6_ft",
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 synthetic-hardened Kurrent specialist trained fresh from pp-ocrv6-medium with bleed-through, CA corner ink bleed, wet-ink smears, droplets, Kadelle initials, and lined/graph paper (gold12 0.7401 / 19.08% CER; Dresden 4.53% CER / 193 hits; #1 on Stuttgart 1888 graph paper 0.9621 conf).",
    },
    "german_kanzlei_commercial_ppocrv6_ft": {
        "id": "german_kanzlei_commercial_ppocrv6_ft",
        "label": "Early New High German Kanzleischrift 15th-17th c. — Commercial Clean (PP-OCRv6, CC-BY-4.0)",
        "path": _mpath("german_kanzlei_commercial_ppocrv6_ft.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "Wave 11 100% commercial-safe CC-BY-4.0 German Kanzlei PP-OCRv6 specialist (BBAW 15c + BBAW Water-Damaged + ICFHR 2016 + Königsfelden + Dresden 1665, ZERO StABS Ratsbuch NC): beats NC champion zero-shot on unseen Habsburg Tyrol READ 2016 Bozen (6.66% CER / 30.8% exact vs NC 6.98% & 0-shot 20.47%!) and ICFHR 2016 (0.8087 vs NC 0.8017)!",
    },
    "german_kanzlei_commercial_ppocrv6_ft_synth_v1": {
        "id": "german_kanzlei_commercial_ppocrv6_ft_synth_v1",
        "label": "Early New High German Kanzleischrift & Medical Rubrics 15th-17th c. — Commercial Synth V1 (PP-OCRv6, CC-BY-4.0)",
        "path": _mpath("german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "german_kanzlei_commercial_ppocrv6_ft",
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 German Kanzlei + rubricated Gothic headings & apothecary symbols (℞ ʒ ℥ ℈ ℔ § ¶): 7.50% OOD CER on unseen 16c UB Heidelberg Buch der Medizin (Cod. Pal. germ. 261-272).",
    },
    "french_18c_maritime_ppocrv6_ft_synth_v1": {
        "id": "french_18c_maritime_ppocrv6_ft_synth_v1",
        "label": "18th-c. French Maritime Correspondence & Cargo Ledgers — Commercial Synth V1 (PP-OCRv6, CC-BY-4.0)",
        "path": _mpath("french_18c_maritime_ppocrv6_ft_synth_v1.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 18th-century French maritime & Old Regime livres/sous/deniers ledger specialist (CREMMA-17/18 + CATMuS-Modern FR + LECTAUREP + 2.2k ledger synth): 7.34% held-out CREMMA-18 CER, 2D table-ready for TNA Prize Papers HCA 32.",
    },
    "modern_cursive_ppocrv6_ft": {
        "id": "modern_cursive_ppocrv6_ft",
        "label": "Modern European Cursive 18th-20th c. — Multilingual Clean (PP-OCRv6 v3, CC-BY-4.0)",
        "path": _mpath("modern_cursive_ppocrv6_ft.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "Wave 11 100% commercial-safe pure-human-GT multilingual (German + English + French) 18th-20th c. cursive specialist (12px-padded ScaDS 10k + CATMuS-Modern EN+FR + Bentham 19c EN + Swiss 19c): Bentham 3.14% CER (54.8% exact!), unseen 20c English IAM 9.53% CER (first sub-10%!), unseen 20c French RIMES 11.22%, CATMuS EN+FR 13.37%, ScaDS-pad 9.40%.",
    },
    "modern_cursive_ppocrv6_ft_synth_v3": {
        "id": "modern_cursive_ppocrv6_ft_synth_v3",
        "label": "Modern European Cursive & Technical Paper 18th-20th c. — Synthetic Realism V3 (PP-OCRv6 Synth V3, CC-BY-4.0)",
        "path": _mpath("modern_cursive_ppocrv6_ft_synth_v3.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "modern_cursive_ppocrv6_ft",
        "license": "CC-BY-4.0",
        "description": "Wave 11 100% commercial-safe Synthetic Realism v2 + Bentham EN multilingual cursive specialist (violet aniline, blue ballpoint, soft-graphite pencil, uphill slant + 10-style tech paper): ALL-TIME BEST ScaDS-pad 9.01%, Bentham 3.10% (54.8% exact!), unseen RIMES 11.16% (39.60% WER!), unseen IAM 9.81%, CATMuS EN+FR 13.77%.",
    },
    "modern_cursive_ppocrv6_ft_synth_v2": {
        "id": "modern_cursive_ppocrv6_ft_synth_v2",
        "label": "Modern European Cursive & Technical Paper 19th-20th c. — Synthetic Realism V2 (PP-OCRv6 Synth V2, CC-BY-4.0)",
        "path": _mpath("modern_cursive_ppocrv6_ft_synth_v2.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "modern_cursive_ppocrv6_ft",
        "license": "CC-BY-4.0",
        "description": "Wave 10 100% commercial-safe Synthetic Realism v2 multilingual 19c-20c cursive specialist (pale violet aniline, blue ballpoint, soft-graphite pencil, uphill slant + 10-style technical/millimeter/GZ paper): ScaDS-pad 9.03% CER, CATMuS EN+FR 14.18% CER (-8.18 pp), uphill pencil conf 0.870.",
    },
    "modern_cursive_ppocrv6_ft_synth_v1": {
        "id": "modern_cursive_ppocrv6_ft_synth_v1",
        "label": "Modern European Cursive & Technical Paper 19th-20th c. — 2D-Attention (PP-OCRv6 Synth V1, CC-BY-4.0)",
        "path": _mpath("modern_cursive_ppocrv6_ft_synth_v1.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "ppocrv6_multilingual",
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 modern cursive & notebook specialist trained fresh from pp-ocrv6-medium on 12px-padded ScaDS 10k + Swiss 19c + 10-style technical/millimeter/graph paper synthetic lines (ScaDS-pad CER 22.47% -> 9.36% [-13.11 pp]; 100% exact Egon Schiele letterhead).",
    },
    "arabic_naskh_ppocrv6_ft": {
        "id": "arabic_naskh_ppocrv6_ft",
        "label": "Classical Arabic Naskh & Maghrebi Bookhand — 2D-Attention (Commercial-Safe Clean v2, CC-BY-4.0)",
        "path": _mpath("arabic_naskh_ppocrv6_ft.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "Wave 11 100% commercial-safe CC-BY-4.0 Kraken 7 PP-OCRv6 Arabic Naskh v2 specialist (calfa-ai/RASAM Apache-2.0 x2 + Agapet + HAAM CC-BY-4.0, gentle LR 1.2e-4, zero Muharaf PageXML/PGP NC): SHATTERS commercial Arabic record on gold20_arabic_regional 0.5475 (+0.0499 vs v1!), agapet 0.8459, and beats 0-shot on unseen British Library RASM 2019 Arabic Science (26.36% nodia CER vs 27.68% 0-shot)!",
    },
    "arabic_naskh_ppocrv6_ft_synth_v2": {
        "id": "arabic_naskh_ppocrv6_ft_synth_v2",
        "label": "Classical Arabic Naskh & Maghrebi — Archival Hardened (PP-OCRv6 Synth V2, CC-BY-4.0)",
        "path": _mpath("arabic_naskh_ppocrv6_ft_synth_v2.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "arabic_naskh_ppocrv6_ft",
        "license": "CC-BY-4.0",
        "description": "Wave 11 commercial-safe CC-BY-4.0 Arabic Naskh + Maghrebi synth v2 (RASAM Apache-2.0 x2 + Agapet + HAAM + rasam_synth + agapet_synth): ALL-TIME agapet 0.8482, gold20_arabic_regional 0.5460 (+0.0332 vs synth_v1!), unseen British Library RASM 2019 Arabic Science 26.54% nodia CER (3.1% exact, beats 0-shot 27.68%), unseen KHATT 48.54%.",
    },
    "arabic_naskh_ppocrv6_ft_synth_v1": {
        "id": "arabic_naskh_ppocrv6_ft_synth_v1",
        "label": "Classical Arabic Naskh Bookhand — Archival Hardened (Commercial-Safe Synth V1, CC-BY-4.0)",
        "path": _mpath("arabic_naskh_ppocrv6_ft_synth_v1.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "arabic_naskh_ppocrv6_ft",
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 synthetic-hardened Arabic Naskh specialist — FIRST COMMERCIAL ARABIC TO BREAK 0.51: gold20_arabic_regional 0.5128 (772 hits, +70 vs clean); Agapet 0.8359 (1,724 hits).",
    },
    "western_humanist_16c_ppocrv6_ft": {
        "id": "western_humanist_16c_ppocrv6_ft",
        "label": "16th-c. Western Humanist Latin & ENHG — 2D-Attention (Commercial-Safe Clean, CC-BY-SA-4.0)",
        "path": _mpath("western_humanist_16c_ppocrv6_ft.safetensors"),
        "script": "latin",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 Kraken 7 PP-OCRv6 specialist on Gwalther (CC-BY-4.0) + Bullinger 16c Latin/ENHG (CC-BY-SA-4.0). gold12_western_em_gwalther 0.9121 / 5.55% CER (1,473 hits).",
    },
    "western_humanist_16c_ppocrv6_ft_synth_v1": {
        "id": "western_humanist_16c_ppocrv6_ft_synth_v1",
        "label": "16th-c. Western Humanist Latin & ENHG — Archival Hardened (Commercial-Safe Synth V1, CC-BY-SA-4.0)",
        "path": _mpath("western_humanist_16c_ppocrv6_ft_synth_v1.safetensors"),
        "script": "latin",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "western_humanist_16c_ppocrv6_ft",
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 archival-hardened variant (CA corner ink bleed + wet-ink smear + water stains + droplets). Beats clean on BOTH packs: gold12_gwalther 0.9174 / 5.37% CER; bullinger_16c 0.3670.",
    },
    "zurich_reformation_16c_ppocrv6_ft_synth_v1": {
        "id": "zurich_reformation_16c_ppocrv6_ft_synth_v1",
        "label": "16th-c. Bilingual Zurich Reformation Latin & Swiss-German Kanzlei — Commercial Synth V1 (PP-OCRv6, CC-BY-SA-4.0)",
        "path": _mpath("zurich_reformation_16c_ppocrv6_ft_synth_v1.safetensors"),
        "script": "latin",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "ppocrv6_multilingual",
        "license": "CC-BY-SA-4.0",
        "description": "Wave 13 100% commercial-safe CC-BY-SA-4.0 bilingual 16c Zurich Reformation specialist (78% clean Bullinger LA+DE + Gwalther + Koenigsfelden + 22% calibrated synth, ZERO NC): sweeps all 3 zero-leakage 16c packs — gold12_gwalther 4.30% CER (-2.70 pp vs humanist_16c_synth!), bullinger_16c_la 56.15% (#1 of 7), gold12_german_kanzlei 14.41% (-4.63 pp vs kanzlei_comm_synth!).",
    },
    "latin_medieval_onb_ppocrv6_ft_synth_v1": {
        "id": "latin_medieval_onb_ppocrv6_ft_synth_v1",
        "label": "Medieval Latin (Gothic + Austrian ÖNB Vienna Codices) — 2D-Attention (PP-OCRv6 Synth V1, CC-BY-4.0)",
        "path": _mpath("latin_medieval_onb_ppocrv6_ft_synth_v1.safetensors"),
        "script": "latin",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "latin_gothic_mufi_ppocrv6_ft",
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 Medieval Latin specialist adding 211 real Austrian National Library Vienna pages (ÖNB Cod. 3445 Piccolomini + Cod. 473/1239 Carolingian) + Gothic MUFI + Living-Font synth. p2_medieval_latin 0.7876; gold20_medieval_latin 0.7309; gothic_test 11.04% CER.",
    },
    "greek_byz_ren_ppocrv6_ft": {
        "id": "greek_byz_ren_ppocrv6_ft",
        "label": "Byzantine & Renaissance Greek 10th-16th c. — 2D-Attention (Commercial-Safe Clean, CC-BY-SA-4.0)",
        "path": _mpath("greek_byz_ren_ppocrv6_ft.safetensors"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 Kraken 7 PP-OCRv6 Greek specialist (zero BnF 1360 NC) on Palatine 10c + EPARCHOS + Stavronikita + Patrologia Graeca rare capitals. All-time gold12_greek_byz_ren tri_f1 0.9204 (8.29% CER, 0% Latin leak).",
    },
    "greek_byz_ren_ppocrv6_ft_synth_v1": {
        "id": "greek_byz_ren_ppocrv6_ft_synth_v1",
        "label": "Byzantine & Renaissance Greek 10th-16th c. — Archival Hardened (Commercial-Safe Synth V1, CC-BY-SA-4.0)",
        "path": _mpath("greek_byz_ren_ppocrv6_ft_synth_v1.safetensors"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "greek_byz_ren_ppocrv6_ft",
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 archival-hardened Greek specialist (CA corner ink bleed + wet-ink smear + water stains). gold12_greek_byz_ren 8.27% CER (577 hits, +12 vs clean); palatine_10c 0.9117 (35.66% CER).",
    },
    "ethiopic_geez_ppocrv6_ft": {
        "id": "ethiopic_geez_ppocrv6_ft",
        "label": "Ethiopic / Ge'ez Manuscripts — 2D-Attention (PP-OCRv6 Wave 9 v2 Clean, CC-BY-4.0)",
        "path": _mpath("ethiopic_geez_ppocrv6_ft.safetensors"),
        "script": "ethiopic",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 Kraken 7 PP-OCRv6 Ge'ez specialist trained fresh from pp-ocrv6-ethiopic on 25,000 HHD-Ethiopic lines. Slashes HHD held-out CER from 21.42% (v1) to 17.00% (-4.42 pp).",
    },
    "ethiopic_geez_ppocrv6_ft_synth_v1": {
        "id": "ethiopic_geez_ppocrv6_ft_synth_v1",
        "label": "Ethiopic / Ge'ez Manuscripts — Archival Hardened (PP-OCRv6 Wave 9 Synth V1, CC-BY-4.0)",
        "path": _mpath("ethiopic_geez_ppocrv6_ft_synth_v1.safetensors"),
        "script": "ethiopic",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "ethiopic_geez_ppocrv6_ft",
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 archival-hardened Ge'ez specialist (25k HHD + CA corner ink bleed + wet-ink smear + stains). Slashes HHD held-out CER to 16.57% (-4.85 pp vs v1, beats clean v2!).",
    },
    "hebrew_commercial_ppocrv6_ft_synth_v1": {
        "id": "hebrew_commercial_ppocrv6_ft_synth_v1",
        "label": "Historical Hebrew Rashi, Square & Real Handwriting — Archival Hardened (Commercial-Safe Synth V1, Apache-2.0)",
        "path": _mpath("hebrew_commercial_ppocrv6_ft_synth_v1.safetensors"),
        "script": "hebrew",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "hebrew_commercial_ppocrv6_ft",
        "license": "Apache-2.0",
        "description": "100% commercial-safe Apache-2.0 archival-hardened Hebrew specialist (CC0 HeOCR + RTL CA corner ink bleed + wet-ink smear + water stains). Boosts zero-shot gold19_hebrew_biblia_codex from 0.7072 -> 0.7249 (+0.0177).",
    },
    "urdu_nastaliq_commercial_ppocrv6_ft": {
        "id": "urdu_nastaliq_commercial_ppocrv6_ft",
        "label": "Urdu Nastaliq Handwriting & Modern Correspondence — Commercial (PP-OCRv6, CC-BY-4.0)",
        "path": _mpath("urdu_nastaliq_commercial_ppocrv6_ft.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "Wave 12 100% commercial-safe CC-BY-4.0 Urdu Nastaliq specialist (NUST-UHWR 7.5k CC-BY-4.0 + calfa-ai/RASAM Apache-2.0, zero NC HPMD): HALVES Urdu Nastaliq CER on held-out NUST-UHWR val (32.87% 0-shot -> 16.56% CER!).",
    },
    "persian_nastaliq_commercial_ppocrv6_ft_synth_v1": {
        "id": "persian_nastaliq_commercial_ppocrv6_ft_synth_v1",
        "label": "Classical Persian Nasta'liq — Commercial 4-Way WiSE-FT Soup (PP-OCRv6 Synth V1, CC-BY-4.0)",
        "path": _mpath("persian_nastaliq_commercial_ppocrv6_ft_synth_v1.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "ppocrv6_multilingual",
        "license": "CC-BY-4.0",
        "description": "Wave 12C 100% commercial-safe CC-BY-4.0 Persian Nasta'liq 4-way UUID-aligned WiSE-FT soup (0.45 Persian-pruned pp-ocrv6-medium + 0.25 Ganjoor/RASAM/Agapet + 0.15 IranNastaliq OFL kashida/vermilion/jadwal synth + 0.15 real NUST-UHWR Nastaliq, bn=base, ZERO NC HPMD): slashes zero-shot HPMD Persian CER 32.88% -> 27.90% (N=500, -4.98 pp!) and 32.03% -> 27.65% across all 734 official HPMD test lines (-4.38 pp)!",
    },
    "coptic_commercial_ppocrv6_ft_synth_v1": {
        "id": "coptic_commercial_ppocrv6_ft_synth_v1",
        "label": "Sahidic Coptic Uncial Codices & Cross-Codex — Commercial 2D-Attention (PP-OCRv6 Synth V1, CC-BY-SA-4.0)",
        "path": _mpath("coptic_commercial_ppocrv6_ft_synth_v1.safetensors"),
        "script": "coptic",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "coptic_commercial_ft",
        "license": "CC-BY-SA-4.0",
        "description": "Wave 12 100% commercial-safe CC-BY-SA-4.0 Coptic PP-OCRv6 specialist on BL Or. 6801 (PDM 1.0) x5 + 3,600 multi-hand lowercase scriptio-continua CopticScriptorium (CC-BY-4.0/CC-BY-SA-4.0) lines on parchment & woven papyrus (zero DigiVatLib/Napoli NC). Slashes BL Or. 6801 val CER 16.92% -> 5.28% (53.8% exact, 3.2x reduction!) and HALVES zero-shot cross-codex Vatican SCAM-A CER (67.41% -> 35.80%!).",
    },
    "greek_papyrus_commercial_ppocrv6_ft_synth_v1": {
        "id": "greek_papyrus_commercial_ppocrv6_ft_synth_v1",
        "label": "Ancient Greek Papyri & Archaic Codices — Papyrus-Weave Hardened (Commercial-Safe PP-OCRv6 Synth V1, CC-BY-SA-4.0)",
        "path": _mpath("greek_papyrus_commercial_ppocrv6_ft_synth_v1.safetensors"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "greek_papyrus_commercial_ppocrv6_ft",
        "license": "CC-BY-SA-4.0",
        "description": "Wave 12 100% commercial-safe CC-BY-SA-4.0 papyrus-weave hardened Greek PP-OCRv6 specialist (Zenon x10 + Palatine/EPARCHOS/Stavronikita + PG rare caps + 1,872 woven-brown-papyrus synth lines, zero Hell-Date/ICDAR23 NC). First commercial model >0.50 on p2_greek_papyri_byz (0.4925 -> 0.5040) and boosts zero-shot helldate 0.1746 -> 0.2030 (+16.3% rel).",
    },
    "arabic_documentary_ppocrv6_ft_synth_v1": {
        "id": "arabic_documentary_ppocrv6_ft_synth_v1",
        "label": "Premodern Documentary Arabic (Genizah / Maghrebi / Science) — Archival Weave Hardened (PP-OCRv6 NC Synth V1, CC-BY-NC-SA-4.0)",
        "path": _mpath("arabic_documentary_ppocrv6_ft_synth_v1.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "arabic_documentary_ppocrv6_ft",
        "license": "CC-BY-NC-SA-4.0",
        "description": "Wave 12 all-time Arabic record PP-OCRv6 specialist (Muharaf + RASAM x2 + PGP x2 + Agapet/HAAM + RTL woven-papyrus & archival realism v2 synth). ALL-TIME records across ALL 3 benchmarks: gold20_arabic_regional 0.5818 (46.68% CER, vs 0.5612 v1), s13_eval_arabic_agapet 0.8671 (15.53% CER / 11.81% skel CER), and FIRST SUB-25% on unseen British Library RASM 2019 Arabic Science (24.98% nodia CER, 4.7% exact!).",
    },
    "greek_papyrus_ppocrv6_ft_synth_v2": {
        "id": "greek_papyrus_ppocrv6_ft_synth_v2",
        "label": "Ancient Greek Papyri (Ptolemaic / Roman Cursive) — Papyrus-Weave Hardened (PP-OCRv6 NC Synth V2, CC-BY-NC-4.0)",
        "path": _mpath("greek_papyrus_ppocrv6_ft_synth_v2.safetensors"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "greek_papyrus_ppocrv6_ft",
        "license": "CC-BY-NC-4.0",
        "description": "Wave 12 all-time Greek Papyrus PP-OCRv6 specialist (Zenon x6 + Hell-Date + ICDAR23 clean+synth + 1,872 woven-brown-papyrus synth lines). NEW ALL-TIME RECORD on p2_greek_papyri_byz 0.5952 (+0.0357 vs 0.5595 v1; P.Cair.Zen.III.59376 26.65% CER, II.59263r 28.34% CER) and s13_eval_greek_papyrus_helldate 0.2923.",
    },
    "german_kanzlei_ppocrv6_ft": {
        "id": "german_kanzlei_ppocrv6_ft",
        "label": "Early New High German Kanzleischrift 15th-17th c. — 2D-Attention (PP-OCRv6 NC, CC-BY-NC-SA-4.0)",
        "path": _mpath("german_kanzlei_ppocrv6_ft.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-SA-4.0",
        "description": "Kraken 7 PP-OCRv6 Kanzlei specialist on BBAW + ICFHR 2016 + StABS Ratsbuch 16c (CC-BY-NC-SA-4.0) + Dresden 1665 + Bullinger 16c. Crushes 16c-17c ICFHR 2016 (0.8017 vs 0.5975 0-shot, +161 hits), BBAW 0.9214, and #1 on 5/5 Wave 7 Heidelberg/Wellcome 16c folios.",
    },
    "european_vernacular_em_ppocrv6_ft": {
        "id": "european_vernacular_em_ppocrv6_ft",
        "label": "Early Modern French & Italian Vernacular 17th-18th c. — 2D-Attention (PP-OCRv6 NC Clean, CC-BY-NC-SA-4.0)",
        "path": _mpath("european_vernacular_em_ppocrv6_ft.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-SA-4.0",
        "description": "Kraken 7 PP-OCRv6 specialist on CREMMA-17/18 + EpiSearch 18c Italian (Internet Culturale CC-BY-NC-SA-3.0 images). gold20_early_modern 0.7205 (+0.0625 vs BiLSTM); cremma18 0.8948 (6.56% CER); episearch18 0.7122.",
    },
    "european_vernacular_em_ppocrv6_ft_synth_v1": {
        "id": "european_vernacular_em_ppocrv6_ft_synth_v1",
        "label": "Early Modern French & Italian Vernacular 17th-18th c. — Archival Hardened (PP-OCRv6 NC Synth V1, CC-BY-NC-SA-4.0)",
        "path": _mpath("european_vernacular_em_ppocrv6_ft_synth_v1.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "european_vernacular_em_ppocrv6_ft",
        "license": "CC-BY-NC-SA-4.0",
        "description": "Archival-hardened variant (CA corner ink bleed + wet-ink smear + water stains) of european_vernacular_em_ppocrv6_ft. cremma18 6.51% CER; gold20_early_modern 0.7194.",
    },
    "italian_baroque_avvisi_lam_nc_v1": {
        "id": "italian_baroque_avvisi_lam_nc_v1",
        "label": "16th-17th c. Italian Baroque Correspondence & Avvisi — Archival Hardened (PP-OCRv6 NC Synth V1, CC-BY-NC-SA-4.0)",
        "path": _mpath("italian_baroque_avvisi_lam_nc_v1.safetensors"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": True,
        "license": "CC-BY-NC-SA-4.0",
        "description": "16c-17c Italian Baroque correspondence & newsletter PP-OCRv6 specialist (LAM Muratori 18.7k + Rinuccini 22 + CATMuS IT + EpiSearch + Bullinger + CREMMA-17 + 3.2k iron-gall bleed-through/microfilm synth): 97.42% val acc (2.58% CER), +9.2 pp vs 0-shot on 1590s-1615s Vatican Avvisi.",
    },
    "syriac_codex_ppocrv6_ft": {
        "id": "syriac_codex_ppocrv6_ft",
        "label": "Classical Syriac (Estrangelo / Serto / East Syriac) — 2D-Attention (PP-OCRv6 Wave 9 v2 NC Clean, CC-BY-NC-4.0)",
        "path": _mpath("syriac_codex_ppocrv6_ft.safetensors"),
        "script": "syriac",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-4.0",
        "description": "Kraken 7 PP-OCRv6 v2 Syriac specialist on ÖNB Syr. 1 + St. Mark's 36 + Nomikos Alqosh 65 x6 (holding-collection NC images). gold12_syriac 0.9115 (9.85% CER); gold24 0.8716; east_alqosh65 0.7640.",
    },
    "syriac_codex_ppocrv6_ft_synth_v1": {
        "id": "syriac_codex_ppocrv6_ft_synth_v1",
        "label": "Classical Syriac (Estrangelo / Serto / East Syriac) — Archival Hardened (PP-OCRv6 NC Synth V1, CC-BY-NC-4.0)",
        "path": _mpath("syriac_codex_ppocrv6_ft_synth_v1.safetensors"),
        "script": "syriac",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "syriac_codex_ppocrv6_ft",
        "license": "CC-BY-NC-4.0",
        "description": "Archival-hardened Syriac PP-OCRv6 specialist (RTL CA corner ink bleed + wet-ink smear + water stains). gold12_syriac 9.25% CER; gold24 13.38% CER; east_alqosh65 0.7989 (+0.0349 over clean!).",
    },
    "armenian_codex_ppocrv6_ft": {
        "id": "armenian_codex_ppocrv6_ft",
        "label": "Classical Armenian Manuscripts — 2D-Attention (PP-OCRv6 Wave 6 Clean, CC-BY-NC-4.0)",
        "path": _mpath("armenian_codex_ppocrv6_ft.safetensors"),
        "script": "armenian",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-4.0",
        "description": "Kraken 7 PP-OCRv6 (Georgian-pruned Armenian-only codec) on Nomikos BnF Arm. 172 + UCLA MS 72 (7.77% raw CER, 122/313 exact, 0 leaked Georgian chars vs 1,298 0-shot).",
    },
    "persian_nastaliq_ppocrv6_ft": {
        "id": "persian_nastaliq_ppocrv6_ft",
        "label": "Classical Persian Nasta'liq — 2D-Attention (PP-OCRv6 Wave 9 v2 Clean, CC-BY-NC-4.0)",
        "path": _mpath("persian_nastaliq_ppocrv6_ft.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-4.0",
        "description": "Kraken 7 PP-OCRv6 v2 fine-tuned on HPMD Persian Nasta'liq (x2, CC-BY-NC-4.0) + NUST-UHWR (CC-BY-4.0, closing گ: 0->5,236x). Official HPMD test 20.97% CER (ties v1 20.96%) + 17.0% UHWR CER.",
    },
    "persian_nastaliq_ppocrv6_ft_synth_v1": {
        "id": "persian_nastaliq_ppocrv6_ft_synth_v1",
        "label": "Classical Persian Nasta'liq — Archival Hardened (PP-OCRv6 Wave 9 Synth V1, CC-BY-NC-4.0)",
        "path": _mpath("persian_nastaliq_ppocrv6_ft_synth_v1.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "persian_nastaliq_ppocrv6_ft",
        "license": "CC-BY-NC-4.0",
        "description": "Archival-hardened Persian Nasta'liq PP-OCRv6 v2 specialist (RTL CA corner ink bleed + wet-ink smear + water stains). NEW ALL-TIME HPMD RECORD 20.77% CER + 15.16% NUST-UHWR CER!",
    },
    "ottoman_riqah_ppocrv6_ft": {
        "id": "ottoman_riqah_ppocrv6_ft",
        "label": "Ottoman Turkish Diplomatic & Naskh — 2D-Attention (PP-OCRv6 Wave 9 v2 Clean, CC-BY-NC-SA-4.0)",
        "path": _mpath("ottoman_riqah_ppocrv6_ft.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-NC-SA-4.0",
        "description": "Kraken 7 PP-OCRv6 v2 on OpenITI MAKHZAN Ottoman Riq'ah (x2, Zenodo 19861912 CC-BY-NC-SA-4.0) + 6k classical Arabic Naskh bookhand lines. Official MAKHZAN test 8.66% CER (ties v1) with broad Naskh coverage.",
    },
    "ottoman_riqah_ppocrv6_ft_synth_v1": {
        "id": "ottoman_riqah_ppocrv6_ft_synth_v1",
        "label": "Ottoman Turkish Diplomatic & Naskh — Archival Hardened (PP-OCRv6 Wave 9 Synth V1, CC-BY-NC-SA-4.0)",
        "path": _mpath("ottoman_riqah_ppocrv6_ft_synth_v1.safetensors"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": True,
        "base_clean_model": "ottoman_riqah_ppocrv6_ft",
        "license": "CC-BY-NC-SA-4.0",
        "description": "Archival-hardened Ottoman Riq'ah + Naskh PP-OCRv6 v2 specialist (RTL CA corner ink bleed + wet-ink smear + stains). Official MAKHZAN test 8.84% CER (92.2% val acc).",
    },
    "latin_gothic_mufi_ppocrv6_ft": {
        "id": "latin_gothic_mufi_ppocrv6_ft",
        "label": "Abbreviated Gothic Latin & MUFI — 2D-Attention (PP-OCRv6 Track 1 Clean, CC-BY-4.0)",
        "path": _mpath("latin_gothic_mufi_ppocrv6_ft.safetensors"),
        "script": "latin",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 Kraken 7 PP-OCRv6 specialist on 3,267 abbreviated Gothic Latin + MUFI lines across 37 manuscript groups (Paris Bible + ÖNB 3891 + CATMuS Gothic). Held-out test: 10.87% full / 11.31% CER vs 17.33% 0-shot (-6.02 pp) and 28.60% CATMuS 1.6 (-17.29 pp).",
    },
    "latin_gothic_mufi_ppocrv6_ft_synth_v1": {
        "id": "latin_gothic_mufi_ppocrv6_ft_synth_v1",
        "label": "Abbreviated Gothic Latin & MUFI — Living-Font OOV Hardened (PP-OCRv6 Synth V1, CC-BY-4.0)",
        "path": _mpath("latin_gothic_mufi_ppocrv6_ft_synth_v1.safetensors"),
        "script": "latin",
        "rtl": False,
        "synthetic_augmented": True,
        "base_clean_model": "latin_gothic_mufi_ppocrv6_ft",
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 variant trained fresh from pp-ocrv6-medium on 75% clean Gothic+MUFI + 25% Living-Font OOV medieval Latin lines (latin_gothic_ccby bank, 76.6/100 realism). Boosts OOD gold20_medieval_latin by +0.0090 tri_f1 (0.7296 vs 0.7206) and +137 GT word hits (3,199 vs 3,062).",
    },
    "arabic_commercial_ft": {
        "id": "arabic_commercial_ft",
        "label": "Arabic Bookhand / Maghrebi & Christian Arabic (Commercial-Safe CC-BY-4.0)",
        "path": _mpath("arabic_commercial_ft.mlmodel"),
        "script": "arabic",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 Arabic specialist trained fresh from Muharaf base on RASAM (Apache-2.0, x2) + Agapet (CC-BY-4.0). Zero Muharaf PageXML/PGP NC data; gold20 0.4705 (972 GT hits, beats NC 0.4672/848), Agapet 0.7714.",
    },
    "syriac_codex_commercial_ft": {
        "id": "syriac_codex_commercial_ft",
        "label": "Classical Syriac Serto & Estrangelo (Commercial-Safe CC-BY-4.0)",
        "path": _mpath("syriac_codex_commercial_ft.mlmodel"),
        "script": "syriac",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 Syriac specialist trained fresh from Sophro Mhiro on ÖNB Cod. Syr. 1 + St. Mark's MS 36 (0 Alqosh 65 NC). gold24 0.7701 (3,006 GT hits vs base 0.6948).",
    },
    "greek_byz_ren_commercial_ft": {
        "id": "greek_byz_ren_commercial_ft",
        "label": "Byzantine & Renaissance Greek 10th-16th c. (Commercial-Safe CC-BY-SA-4.0)",
        "path": _mpath("greek_byz_ren_commercial_ft.mlmodel"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 Greek specialist v2 trained fresh from PTA base on 298 pages (7,385 lines): Palatine Anthology 10c + EPARCHOS 16c + Stavronikita 53/114/79 (0 BnF 1360 NC). Beats NC on BOTH gold12 (0.9071/643 vs 0.9044/641) AND palatine10c (0.8990/1057 vs 0.8973/1054).",
    },
    "european_vernacular_em_commercial_ft": {
        "id": "european_vernacular_em_commercial_ft",
        "label": "Early Modern French Vernacular 17th-18th c. (Commercial-Safe CC-BY-4.0)",
        "path": _mpath("european_vernacular_em_commercial_ft.mlmodel"),
        "script": "european",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 French vernacular specialist trained fresh from McCATMuS V1 on CREMMA-17 + CREMMA-18 (0 EpiSearch NC). cremma18 0.9137 (985 GT hits, beats NC 0.9058/945).",
    },
    "sanskrit_devanagari_ccby_ft": {
        "id": "sanskrit_devanagari_ccby_ft",
        "label": "Sanskrit / Hindi Printed Devanagari — Himalaya + Heidelberg UB (Commercial-Safe CC-BY-4.0)",
        "path": _mpath("sanskrit_devanagari_ccby_ft.mlmodel"),
        "script": "sanskrit",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 Devanagari specialist trained fresh from CATMuS 1.6 on himalaya-ai (Apache-2.0) + Heidelberg UB EGOKEI (CC-BY-4.0, 4,553 lines). himalaya_val 7.01% CER; unseen Heidelberg 1895/1925 books 12.95% CER (vs 36.17% old).",
    },
    "tibetan_pecha_ccby_ft": {
        "id": "tibetan_pecha_ccby_ft",
        "label": "Classical Tibetan Pan-Script — Uchen / Betsug / Drutsa (Commercial-Safe CC-BY-4.0)",
        "path": _mpath("tibetan_pecha_ccby_ft.mlmodel"),
        "script": "tibetan",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-4.0",
        "description": "100% commercial-safe CC-BY-4.0 Pan-Tibetan 1D-BiLSTM trained fresh from CATMuS 1.6 (--resize new) on 12,000 balanced OpenPecha lines (4,500 Uchen + 3,750 Betsug/Ume + 3,750 Drutsa, ODC-By/CC0-1.0). Held-out Uchen 10.44% CER, Betsug 8.96% CER, Drutsa 37.80% CER (vs 100% unsupported in PP-OCRv6).",
    },
    "hebrew_commercial_ppocrv6_ft": {
        "id": "hebrew_commercial_ppocrv6_ft",
        "label": "Historical Hebrew Rashi, Square & Real Handwriting — 2D-Attention (Commercial-Safe Apache-2.0)",
        "path": _mpath("hebrew_commercial_ppocrv6_ft.safetensors"),
        "script": "hebrew",
        "rtl": True,
        "synthetic_augmented": False,
        "license": "Apache-2.0",
        "description": "100% commercial-safe Apache-2.0 Kraken 7 PP-OCRv6 specialist trained fresh from pp-ocrv6-medium on 8,298 CC0-1.0 HeOCR lines (Vilna Talmud Rashi/Square, vocalized Tanakh photos, Bialik print, 3x real CC0 handwriting). Vilna Rashi/Sq 0.25% CER (92.0% exact vs 3.27% 0-shot); writer-disjoint real HW 15.21% CER (vs 47.13% 0-shot).",
    },
    "coptic_commercial_ft": {
        "id": "coptic_commercial_ft",
        "label": "Sahidic Coptic Codex — BL Or. 6801 (Commercial-Safe CC-BY-SA-4.0)",
        "path": _mpath("coptic_commercial_ft.mlmodel"),
        "script": "coptic",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 Sahidic Coptic specialist trained fresh from PTA Greek on British Library Or. 6801 (PDM 1.0, ff. 1-17) x CopticScriptorium martyrdom.mercurius.tt (CC-BY-SA-4.0; zero DigiVatLib/Napoli NC scans). Held-out BL Or. 6801 ff. 19-21 16.92% CER (beats NC 22.45% by -5.53 pp).",
    },
    "greek_papyrus_commercial_ppocrv6_ft": {
        "id": "greek_papyrus_commercial_ppocrv6_ft",
        "label": "Ancient Greek Papyri & Archaic Codices — 2D-Attention (Commercial-Safe CC-BY-SA-4.0)",
        "path": _mpath("greek_papyrus_commercial_ppocrv6_ft.safetensors"),
        "script": "greek",
        "rtl": False,
        "synthetic_augmented": False,
        "license": "CC-BY-SA-4.0",
        "description": "100% commercial-safe CC-BY-SA-4.0 Kraken 7 PP-OCRv6 trained fresh from pp-ocrv6-medium on Zenon Papyri (CC-BY-4.0, x8) + commercial Greek codices (Palatine 10c + EPARCHOS + Stavronikita; zero Hell-Date/ICDAR23/BnF1360 NC scans). Beats v1 BiLSTM & 0-shot on p2_greek_papyri_byz (0.4925 tri_f1 / 36.5% CER vs 0.4849 / 42.2% v1).",
    },
}


# Pre-installed WSL2 Kraken BLLA layout segmentation models (stock + Wave 4/5/6/7 archival winners)
KRAKEN_SEG_MODELS: dict[str, dict[str, Any]] = {
    "stock_blla": {
        "id": "stock_blla",
        "label": "Stock Kraken BLLA (Default Baseline Segmenter)",
        "path": "",
        "synthetic_augmented": False,
        "description": "Untouched stock Kraken blla.mlmodel baseline & region segmenter.",
    },
    "blla_wave10_commercial": {
        "id": "blla_wave10_commercial",
        "label": "Wave 10 Commercial Archival BLLA (CC-BY-4.0, 55/45 Soup + Papyrus/Postal/Aniline/Tech Paper)",
        "path": _mpath("blla_wave10_commercial.mlmodel"),
        "license": "CC-BY-4.0",
        "synthetic_augmented": True,
        "base_clean_model": "stock_blla",
        "description": (
            "100% commercial-safe (CC-BY-4.0, ZERO NC) 4-channel (--resize fail) GroupNorm Model Soup "
            "(0.55 * Wave 7 + 0.45 * Wave 10 trained on mounted papyrus decoy-tag, postal cancellation/stamp, "
            "violet aniline / pencil wide-gap, and dense technical paper pages). New commercial-safe "
            "water-damaged German record (0.6988 Tri-F1 vs W7 0.6907) & cleanest postal-cancel segmentation "
            "while retaining 99%+ of Wave 7 Arabic/Hebrew."
        ),
    },
    "blla_wave9_commercial": {
        "id": "blla_wave9_commercial",
        "label": "Wave 9 Commercial Archival BLLA (CC-BY-4.0, 55/45 GroupNorm Soup + Real Artifacts)",
        "path": _mpath("blla_wave9_commercial.mlmodel"),
        "license": "CC-BY-4.0",
        "synthetic_augmented": True,
        "base_clean_model": "stock_blla",
        "description": (
            "100% commercial-safe (CC-BY-4.0) 4-channel (--resize fail) GroupNorm Model Soup "
            "(0.55 * Wave 7 + 0.45 * Wave 9 trained with irregular folio edges, CA corner ink bleed, "
            "wet-ink smears, lined/graph paper & bleed-through). Sets a NEW Arabic GT-hits record "
            "(865 hits, +12 vs W7) and beats W7 on water-damaged German (0.9093 / 866 hits vs 0.9069 / 857)."
        ),
    },
    "blla_wave7_commercial": {
        "id": "blla_wave7_commercial",
        "label": "Wave 7 Commercial Flagship BLLA (CC-BY-4.0, 55/45 GroupNorm Model Soup)",
        "path": _mpath("blla_wave7_commercial.mlmodel"),
        "license": "CC-BY-4.0",
        "synthetic_augmented": True,
        "base_clean_model": "stock_blla",
        "description": (
            "100% commercial-safe (CC-BY-4.0) 4-channel (--resize fail) GroupNorm Model Soup "
            "(0.55 * Wave 6 complex-layout + 0.45 * Wave 7 water_stain_bridge, zero BatchNorm stats). "
            "Shatters the complex-layout vs. water-damaged-prose Pareto frontier in one checkpoint: "
            "NEW ALL-TIME RECORDS on gold20_arabic_regional (0.4929, +0.0257 vs stock) & zero-shot "
            "gold20_genizah_hebrew (0.4311 / 1,057 hits), matches Wave 5 on water-damaged German "
            "(0.9069 / 857 hits, +0.0203 over W6, +0.0316 over stock), and preserves 2r/2r Byzantine "
            "C-frame catena separation (p280/p440), 2r 3-col Syriac, and 3r Sphere of Apuleius."
        ),
    },
    "blla_wave6_commercial": {
        "id": "blla_wave6_commercial",
        "label": "Wave 6 Commercial Complex-Layout BLLA (CC-BY-4.0, cBAD + 13 Tight Flows)",
        "path": _mpath("blla_wave6_commercial.mlmodel"),
        "license": "CC-BY-4.0",
        "synthetic_augmented": True,
        "base_clean_model": "stock_blla",
        "description": (
            "100% commercial-safe (CC-BY-4.0) 4-channel (--resize fail) complex-layout BLLA trained on "
            "11 CC-BY-4.0 corpora (incl. ICDAR 2017 cBAD Complex + 4 medieval multi-column codices) & "
            "13 tight non-convex synthetic flow templates (0.78 baselines). New all-time records on "
            "gold20_arabic_regional (0.4928, +0.0256 vs stock / +0.0044 vs W5) & zero-shot "
            "gold20_genizah_hebrew (0.4309 / 1,054 hits), 3/3 sweep over stock blla, restores C-frame "
            "catena region separation & hanging red initials. Keep blla_wave5_commercial for peak "
            "water-damaged German Kanzlei (0.9078)."
        ),
    },
    "blla_wave5_commercial": {
        "id": "blla_wave5_commercial",
        "label": "Wave 5 Commercial Archival BLLA (CC-BY-4.0, Real-Swatch Synth)",
        "path": _mpath("blla_wave5_commercial.mlmodel"),
        "license": "CC-BY-4.0",
        "synthetic_augmented": True,
        "base_clean_model": "stock_blla",
        "description": (
            "100% commercial-safe (CC-BY-4.0) 4-channel (--resize fail) archival BLLA trained on "
            "6 commercial-safe scripts + crisp real CC-BY swatch multi-zone layouts (0.78 bottom baselines). "
            "3/3 zero-leakage A/B sweep over stock blla (+0.0212 Arabic/+27 hits, +0.0047 zero-shot Hebrew/+34 hits, "
            "+0.0325 water-damaged German 6W/0L/0T/+38 hits) — outperforms Wave 4 NC in GT word hits on all 3 packs."
        ),
    },
    "blla_wave4_archival": {
        "id": "blla_wave4_archival",
        "label": "Wave 4 Archival BLLA (Multi-Zone + Synthetic-Calibrated)",
        "path": _mpath("blla_wave4_archival.mlmodel"),
        "synthetic_augmented": True,
        "base_clean_model": "stock_blla",
        "description": (
            "Fresh 4-channel (--resize fail) BLLA trained on 6 human-annotated scripts + 30.8% calibrated "
            "Wave 4 multi-zone synthetic layouts (marginalia, CUDL blue mats, JTS grids, tables). "
            "3/3 zero-leakage A/B winner (+0.0190 Arabic, +0.0064 zero-shot Hebrew, +0.0162 water-damaged German)."
        ),
    },
}


def resolve_kraken_seg_model(seg_model_id: str | None = None) -> dict[str, Any]:
    """Resolve a Kraken segmentation model preset (`stock_blla` or `blla_wave4_archival`)."""
    sid = (seg_model_id or "stock_blla").strip().lower()
    if sid in KRAKEN_SEG_MODELS:
        return dict(KRAKEN_SEG_MODELS[sid])
    return dict(KRAKEN_SEG_MODELS["stock_blla"])


def list_kraken_seg_models() -> list[dict[str, Any]]:
    """Return ordered list of configured Kraken layout segmentation models."""
    return [dict(v) for v in KRAKEN_SEG_MODELS.values()]


def _synth_version_rank(preset_id: str) -> int:
    """Rank `_synth_v3` > `_synth_v2` > `_synth` so clean->synth pairing picks the newest Wave 3 model."""
    import re

    m = re.search(r"_synth_v(\d+)$", preset_id)
    if m:
        return int(m.group(1))
    return 1 if "_synth" in preset_id else 0


def resolve_clean_synth_pair(preset: str) -> dict[str, Any]:
    """Resolve the paired Clean Human-GT specialist and latest Wave 3 Synthetic-Hardened variant.

    Accepts either a clean preset ID (e.g. `arabic_documentary_ft`) or a synthetic preset ID
    (e.g. `arabic_documentary_ft_synth_v3`), returning both paired models and transparent metadata.
    """
    pid = (preset or "").strip()
    if pid.startswith("kraken_"):
        pid = pid[len("kraken_") :]
    meta = KRAKEN_MODELS.get(pid)
    if not meta:
        return {
            "selected_preset": pid,
            "clean_preset": pid,
            "synth_preset": "",
            "has_synth_pair": False,
            "synthetic_augmented": False,
            "clean_meta": None,
            "synth_meta": None,
        }

    is_synth = bool(meta.get("synthetic_augmented"))
    clean_id = str(meta.get("base_clean_model") or pid) if is_synth else pid
    if clean_id not in KRAKEN_MODELS:
        clean_id = pid

    # Find all synthetic variants pointing at `clean_id` and prefer the highest Wave version (v3 > v2)
    synth_cands = [
        k
        for k, v in KRAKEN_MODELS.items()
        if bool(v.get("synthetic_augmented")) and str(v.get("base_clean_model") or "") == clean_id
    ]
    synth_cands.sort(key=_synth_version_rank, reverse=True)
    synth_id = pid if (is_synth and pid in KRAKEN_MODELS) else (synth_cands[0] if synth_cands else "")

    return {
        "selected_preset": pid,
        "clean_preset": clean_id,
        "synth_preset": synth_id,
        "has_synth_pair": bool(synth_id and clean_id and synth_id != clean_id),
        "synthetic_augmented": is_synth,
        "clean_meta": dict(KRAKEN_MODELS[clean_id]) if clean_id in KRAKEN_MODELS else None,
        "synth_meta": dict(KRAKEN_MODELS[synth_id]) if synth_id in KRAKEN_MODELS else None,
    }


def resolve_preset_for_variant(preset: str, variant: str = "clean") -> dict[str, Any]:
    """Switch a Kraken preset between `clean` (Human-GT only) and `synth` (Wave 3 Synthetic-Hardened)."""
    pair = resolve_clean_synth_pair(preset)
    v = (variant or "clean").strip().lower()
    if v in {"synth", "synthetic", "wave3", "wave3_synth"} and pair["synth_preset"]:
        chosen = pair["synth_preset"]
        meta = KRAKEN_MODELS[chosen]
        return {
            "preset": chosen,
            "synthetic_augmented": True,
            "base_clean_model": pair["clean_preset"],
            "has_synth_pair": pair["has_synth_pair"],
            "paired_clean_preset": pair["clean_preset"],
            "paired_synth_preset": pair["synth_preset"],
            "meta": dict(meta),
        }
    chosen = pair["clean_preset"] or pair["selected_preset"]
    meta = KRAKEN_MODELS.get(chosen) or {}
    return {
        "preset": chosen,
        "synthetic_augmented": bool(meta.get("synthetic_augmented", False)),
        "base_clean_model": str(meta.get("base_clean_model") or chosen),
        "has_synth_pair": pair["has_synth_pair"],
        "paired_clean_preset": pair["clean_preset"],
        "paired_synth_preset": pair["synth_preset"],
        "meta": dict(meta),
    }


_WSL_MODEL_EXISTS_CACHE: dict[str, bool] = {}


def is_wsl_kraken_model_installed(preset: str, distro: str | None = None) -> bool:
    """Cached check whether a KRAKEN_MODELS preset file exists inside WSL2."""
    info = KRAKEN_MODELS.get(preset)
    if not info and preset.endswith("_s13_cand"):
        base_key = preset[: -len("_s13_cand")]
        if base_key in KRAKEN_MODELS:
            info = {"path": _mpath(f"{preset}.mlmodel")}
    if not info:
        return False
    key = f"{distro or ''}:{preset}"
    if key in _WSL_MODEL_EXISTS_CACHE:
        return _WSL_MODEL_EXISTS_CACHE[key]
    try:
        res = subprocess.run(
            ["wsl.exe"]
            + (["-d", distro] if distro else [])
            + [
                "-e",
                "bash",
                "-lc",
                'case "$1" in "~"/*) p="$HOME/${1:2}" ;; *) p="$1" ;; esac; test -f "$p"',
                "_",
                info["path"],
            ],
            capture_output=True,
            timeout=10,
        )
        ok = res.returncode == 0
    except Exception:
        ok = False
    _WSL_MODEL_EXISTS_CACHE[key] = ok
    return ok


def default_hebrew_kraken_preset(distro: str | None = None) -> str:
    """Return `hebrew_genizah_ft` if installed in WSL2, otherwise fall back to `hebrew_biblia`."""
    return "hebrew_genizah_ft" if is_wsl_kraken_model_installed("hebrew_genizah_ft", distro=distro) else "hebrew_biblia"


def default_kraken_preset_for_script(script: str, distro: str | None = None) -> str:
    """Return the best installed Kraken preset for any supported script."""
    sc = (script or "hebrew").strip().lower()
    if sc == "hebrew":
        return default_hebrew_kraken_preset(distro=distro)
    if sc in {"arabic", "persian", "ottoman"}:
        if is_wsl_kraken_model_installed("arabic_documentary_ft", distro=distro):
            return "arabic_documentary_ft"
        return "arabic_muharaf" if is_wsl_kraken_model_installed("arabic_muharaf", distro=distro) else "arabic_tarima"
    if sc == "latin":
        return "latin_gothic_mufi_ppocrv6_ft"
    if sc in {"european", "english", "french", "dutch", "german"}:
        # Keep broad multi-author McCATMuS as general default (17th-c. French/English correspondence);
        # route 16th-c. Humanist Latin (western_early_modern_ft) and German Kanzlei/Kurrent explicitly!
        return "european_mccatmus"
    if sc == "greek":
        if is_wsl_kraken_model_installed("greek_byz_ren_ppocrv6_ft", distro=distro):
            return "greek_byz_ren_ppocrv6_ft"
        if is_wsl_kraken_model_installed("greek_byz_ren_ft", distro=distro):
            return "greek_byz_ren_ft"
        return "greek_minuscule"
    if sc == "syriac":
        return "syriac_codex_ppocrv6_ft"
    if sc in {"cyrillic", "slavonic"}:
        return "slavonic_cyrillic"
    if sc == "coptic":
        return "coptic_commercial_ppocrv6_ft_synth_v1"
    if sc == "armenian":
        return "armenian_codex_ppocrv6_ft"
    if sc in {"ethiopic", "geez"}:
        return "ethiopic_geez_ppocrv6_ft"
    if sc in {"devanagari", "sanskrit"}:
        return "sanskrit_devanagari_ft"
    if sc == "tibetan":
        return "tibetan_pecha_ccby_ft"
    if sc == "glagolitic":
        return "slavonic_glagolitic"
    return default_hebrew_kraken_preset(distro=distro)


def list_kraken_models() -> list[dict[str, Any]]:
    """Return ordered list of configured WSL2 Kraken HTR model presets."""
    return [dict(v) for v in KRAKEN_MODELS.values()]


def resolve_kraken_model(
    preset: str | None = None,
    languages: str = "",
    script_guess: str = "",
    title: str = "",
    explicit_path: str | None = None,
) -> dict[str, Any]:
    """Resolve the best WSL2 Kraken .mlmodel preset from explicit choice or manuscript metadata.

    Pure Arabic-script Genizah scans (languages='Arabic', no Hebrew/Judaeo) stay on `arabic_muharaf`.
    Hebrew-script / Judaeo-Arabic / Aramaic scans route to `hebrew_biblia` (or `hebrew_sephardi`
    when Sephardi/Maghrebi is specified).
    """
    ep = (explicit_path or "").strip()
    if ep:
        for v in KRAKEN_MODELS.values():
            if v["path"] == ep:
                return dict(v)
        low_ep = ep.lower()
        scr = "hebrew" if any(k in low_ep for k in ("hebrew", "biblia", "sephardi")) else "arabic"
        return {
            "id": "custom",
            "label": Path(ep).name,
            "path": ep,
            "script": scr,
            "rtl": True,
            "description": "Custom Kraken model path",
        }

    p = (preset or "").strip().lower()
    if p in KRAKEN_MODELS:
        return dict(KRAKEN_MODELS[p])
    if p.endswith("_s13_cand"):
        base_key = p[: -len("_s13_cand")]
        if base_key in KRAKEN_MODELS:
            cand = dict(KRAKEN_MODELS[base_key])
            cand["id"] = p
            cand["label"] = f"{cand['label']} [Section 13 Candidate]"
            cand["path"] = _mpath(f"{p}.mlmodel")
            return cand

    lang_hint = f"{languages} {script_guess}".lower()
    title_hint = (title or "").lower()
    combined = f"{lang_hint} {title_hint}"

    if "sephardi" in combined or "maghrebi" in combined:
        if any(k in combined for k in ("hebrew", "judaeo", "judeo", "geniza", "t-s")):
            return dict(KRAKEN_MODELS["hebrew_sephardi"])

    if any(k in lang_hint for k in ("judaeo", "judeo", "hebrew", "aramaic")):
        return dict(KRAKEN_MODELS["hebrew_biblia"])

    if any(k in title_hint for k in ("hebrew", "judaeo", "judeo", "heb.", "ms heb")):
        return dict(KRAKEN_MODELS["hebrew_biblia"])

    return dict(KRAKEN_MODELS["arabic_muharaf"])


def windows_to_wsl_path(path: Path) -> str:
    resolved = str(path.resolve())
    if len(resolved) >= 2 and resolved[1] == ":":
        drive = resolved[0].lower()
        rest = resolved[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return resolved.replace("\\", "/")


def check_wsl_kraken_status(distro: str | None = None) -> dict[str, Any]:
    """Check whether WSL2 and Kraken HTR are available on this Windows host."""
    status: dict[str, Any] = {
        "wsl_available": False,
        "kraken_available": False,
        "kraken_version": "",
        "install_hint": (
            "In WSL2 (Debian/Ubuntu): python3 -m venv ~/kraken-venv && "
            "~/kraken-venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && "
            "~/kraken-venv/bin/pip install kraken && "
            "~/kraken-venv/bin/kraken get 10.5281/zenodo.7050270  # Muharaf Arabic manuscript model"
        ),
    }
    try:
        probe = "command -v kraken || (test -x \"$HOME/kraken-venv/bin/kraken\" && echo \"$HOME/kraken-venv/bin/kraken\")"
        cmd = ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", "bash", "-lc", probe]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        status["wsl_available"] = True
        kpath = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        if res.returncode == 0 and kpath:
            status["kraken_available"] = True
            status["kraken_path"] = kpath
            v = subprocess.run(
                ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", kpath, "--version"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            status["kraken_version"] = (v.stdout or v.stderr).strip()
    except Exception as exc:
        status["error"] = str(exc)
    return status


def parse_alto_xml(alto_xml: str, image_path: Path, page_num: int, model_name: str) -> OcrPage:
    """Parse Kraken ALTO-XML output into OcrPage with exact line/word pixel bboxes & confidences."""
    root = ET.fromstring(alto_xml)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    lines: list[OcrLine] = []
    all_confs: list[float] = []

    for tl in root.iter(f"{ns}TextLine"):
        lh = int(float(tl.attrib.get("HPOS", 0)))
        lv = int(float(tl.attrib.get("VPOS", 0)))
        lw = int(float(tl.attrib.get("WIDTH", 0)))
        lht = int(float(tl.attrib.get("HEIGHT", 0)))
        line_bbox = [lh, lv, lh + lw, lv + lht] if lw > 0 and lht > 0 else None

        words: list[OcrWord] = []
        chars: list[OcrChar] = []
        word_confs: list[float] = []
        for st in tl.findall(f"{ns}String"):
            content = (st.attrib.get("CONTENT") or "").strip()
            if not content:
                continue
            wc = float(st.attrib.get("WC", 0.85))
            wh = int(float(st.attrib.get("HPOS", 0)))
            wv = int(float(st.attrib.get("VPOS", 0)))
            ww = int(float(st.attrib.get("WIDTH", 0)))
            wht = int(float(st.attrib.get("HEIGHT", 0)))
            wbbox = [wh, wv, wh + ww, wv + wht] if ww > 0 and wht > 0 else line_bbox
            words.append(OcrWord(text=content, confidence=wc, bbox=wbbox))
            word_confs.append(wc)
            all_confs.append(wc)
            # Parse ALTO v4 <Glyph> character spans when present!
            for gl in st.findall(f"{ns}Glyph"):
                gc_txt = (gl.attrib.get("CONTENT") or "").strip()
                if not gc_txt:
                    continue
                gh = int(float(gl.attrib.get("HPOS", 0)))
                gv = int(float(gl.attrib.get("VPOS", wv)))
                gw = int(float(gl.attrib.get("WIDTH", 0)))
                ght = int(float(gl.attrib.get("HEIGHT", wht)))
                gconf = float(gl.attrib.get("GC", wc))
                if gw > 0 and ght > 0:
                    chars.append(OcrChar(char=gc_txt, confidence=gconf, bbox=[gh, gv, gh + gw, gv + ght]))

        if words:
            line_text = " ".join(w.text for w in words)
            line_conf = round(sum(word_confs) / len(word_confs), 4)
            lines.append(OcrLine(text=line_text, confidence=line_conf, bbox=line_bbox, words=words, chars=chars))

    mean_conf = round(sum(all_confs) / len(all_confs), 4) if all_confs else 0.0
    return OcrPage(
        page_num=page_num,
        image_path=str(image_path.resolve()),
        text="\n".join(ln.text for ln in lines),
        engine="kraken_wsl",
        model_used=model_name,
        confidence=mean_conf,
        lines=lines,
    )


def resolve_wsl_kraken_bin(distro: str | None = None, kraken_bin: str = "kraken") -> str:
    """Resolve kraken binary path inside WSL2 (checking $PATH and ~/kraken-venv/bin/kraken)."""
    if "/" in kraken_bin:
        return kraken_bin
    probe = f'command -v {kraken_bin} || (test -x "$HOME/kraken-venv/bin/{kraken_bin}" && echo "$HOME/kraken-venv/bin/{kraken_bin}")'
    cmd = ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", "bash", "-lc", probe]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip().splitlines()[-1]
    return kraken_bin


def transcribe_page_kraken_wsl(
    image_path: Path,
    page_num: int,
    model_path: str,
    distro: str | None = None,
    kraken_bin: str = "kraken",
    rtl: bool = True,
    legacy_segment: bool = False,
    seg_model_path: str | None = None,
) -> OcrPage:
    """Invoke Kraken inside WSL2 on a manuscript image and return bbox-aligned OcrPage.

    When `legacy_segment=True`, uses Kraken's classical `binarize + segment` projection segmenter
    instead of neural `blla` (`segment -bl`), rescuing close-up macro scraps where `blla` drops lines.
    """
    wsl_img = windows_to_wsl_path(image_path)
    resolved_bin = resolve_wsl_kraken_bin(distro=distro, kraken_bin=kraken_bin)
    resolved_model = model_path
    resolved_seg = (seg_model_path or "").strip()
    if model_path.startswith("~/") or resolved_seg.startswith("~/"):
        hres = subprocess.run(
            ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", "bash", "-lc", "getent passwd $(whoami) | cut -d: -f6"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        home = hres.stdout.strip().splitlines()[-1] if hres.stdout.strip() else ""
        if home:
            if model_path.startswith("~/"):
                resolved_model = f"{home}/{model_path[2:]}"
            if resolved_seg.startswith("~/"):
                resolved_seg = f"{home}/{resolved_seg[2:]}"
    if legacy_segment:
        seg_args = ["binarize", "segment", "-d", "horizontal-rl" if rtl else "horizontal-lr"]
    else:
        seg_args = ["segment", "-bl", "-d", "horizontal-rl" if rtl else "horizontal-lr"]
        if resolved_seg:
            seg_args.extend(["-i", resolved_seg])
    with tempfile.TemporaryDirectory() as td:
        out_xml = Path(td) / "page.alto.xml"
        wsl_out = windows_to_wsl_path(out_xml)
        cmd = (
            ["wsl.exe"]
            + (["-d", distro] if distro else [])
            + [
                "--",
                resolved_bin,
                "-a",
                "-d",
                "cpu",
                "-i",
                wsl_img,
                wsl_out,
                *seg_args,
                "ocr",
                "-m",
                resolved_model,
                "--base-dir",
                "R" if rtl else "L",
            ]
        )
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode != 0 or not out_xml.exists():
            raise RuntimeError(f"WSL Kraken failed ({res.returncode}): {res.stderr.strip()}")
        xml_text = out_xml.read_text(encoding="utf-8", errors="replace")
    page = parse_alto_xml(xml_text, image_path=image_path, page_num=page_num, model_name=model_path)
    rec_meta = resolve_model_version_meta(model_path)
    seg_meta = resolve_seg_model_version_meta(seg_model_path)
    from datetime import datetime, timezone

    page.metadata = {
        **(page.metadata or {}),
        "model_provenance": {
            "preset_id": rec_meta["preset_id"],
            "model_version": rec_meta["model_version"],
            "model_path": model_path,
            "synthetic_augmented": rec_meta["synthetic_augmented"],
            "base_clean_model": rec_meta["base_clean_model"],
            "seg_model_id": seg_meta["seg_model_id"],
            "seg_model_version": seg_meta["seg_model_version"],
            "seg_synthetic_augmented": seg_meta["seg_synthetic_augmented"],
            "seg_device_used": "cpu",
            "rec_device_used": "cpu",
            "legacy_segment": bool(legacy_segment),
            "ocr_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    return page
