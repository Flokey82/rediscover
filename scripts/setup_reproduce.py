"""Reproducible environment checker and bootstrap helper for Rediscover.

Helps new contributors verify their Python environment, ONNX runtime, optional WSL2 Kraken
toolchain, open HTR ground-truth corpora, historical lexicons, and local ONNX models — and
can download pretrained release assets or invoke each setup step reproducibly without any
hardcoded machine paths.

Usage:
  python scripts/setup_reproduce.py --check
  python scripts/setup_reproduce.py --download-assets
  python scripts/setup_reproduce.py --download-kraken-models --kraken-dest ./kraken-models
  python scripts/setup_reproduce.py --download-kraken-models --include-nc --kraken-dest ./kraken-models
  python scripts/setup_reproduce.py --print-wsl-setup
  python scripts/setup_reproduce.py --fetch-corpora
  python scripts/setup_reproduce.py --build-lexicons
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"

GITHUB_REPO = "Flokey82/rediscover"
ASSETS_TAG = "v0.1.0-assets"
ASSETS_ARCHIVE = "rediscover-onnx-and-lexicons-v1.tar.gz"
HF_MODELS_REPO = "frohrweck/rediscover-models"
HF_HEBREW_NC_REPO = "frohrweck/rediscover-hebrew-genizah-nc"
HF_MODELS_NC_REPO = "frohrweck/rediscover-models-nc"

ASSETS_URLS: tuple[str, ...] = (
    f"https://github.com/{GITHUB_REPO}/releases/download/{ASSETS_TAG}/{ASSETS_ARCHIVE}",
    f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/bundles/{ASSETS_ARCHIVE}",
)

KRAKEN_COMMERCIAL_SAFE_MODELS: tuple[tuple[str, str], ...] = (
    ("german_kanzlei_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/german_kanzlei_ft.mlmodel"),
    ("german_kurrent_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/german_kurrent_ft.mlmodel"),
    ("german_kurrent_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/german_kurrent_ppocrv6_ft.safetensors"),
    ("arabic_naskh_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/arabic_naskh_ppocrv6_ft.safetensors"),
    ("western_humanist_16c_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/western_humanist_16c_ppocrv6_ft.safetensors"),
    ("greek_byz_ren_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/greek_byz_ren_ppocrv6_ft.safetensors"),
    ("ethiopic_geez_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/ethiopic_geez_ppocrv6_ft.safetensors"),
    ("latin_gothic_mufi_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/latin_gothic_mufi_ppocrv6_ft.safetensors"),
    ("greek_papyrus_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/greek_papyrus_ft.mlmodel"),
    ("western_early_modern_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/western_early_modern_ft.mlmodel"),
    ("slavonic_cyrillic.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/slavonic_cyrillic.mlmodel"),
    ("glago01_best.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/glago01_best.mlmodel"),
    ("ethiopic_geez_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/ethiopic_geez_ft.mlmodel"),
    ("sanskrit_devanagari_apache_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/sanskrit_devanagari_apache_ft.mlmodel"),
    ("sanskrit_devanagari_ccby_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/sanskrit_devanagari_ccby_ft.mlmodel"),
    ("arabic_commercial_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/arabic_commercial_ft.mlmodel"),
    ("syriac_codex_commercial_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/syriac_codex_commercial_ft.mlmodel"),
    ("greek_byz_ren_commercial_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/greek_byz_ren_commercial_ft.mlmodel"),
    ("european_vernacular_em_commercial_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/european_vernacular_em_commercial_ft.mlmodel"),
    ("tibetan_pecha_ccby_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/tibetan_pecha_ccby_ft.mlmodel"),
    ("hebrew_commercial_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/hebrew_commercial_ppocrv6_ft.safetensors"),
    ("coptic_commercial_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/coptic_commercial_ft.mlmodel"),
    ("greek_papyrus_commercial_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/greek_papyrus_commercial_ppocrv6_ft.safetensors"),
    ("urdu_nastaliq_commercial_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/urdu_nastaliq_commercial_ppocrv6_ft.safetensors"),
    ("german_kanzlei_commercial_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/german_kanzlei_commercial_ppocrv6_ft.safetensors"),
    ("modern_cursive_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/modern_cursive_ppocrv6_ft.safetensors"),
    ("pp-ocrv6-ethiopic.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/pp-ocrv6-ethiopic.safetensors"),
    ("pp-ocrv6-medium.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/pp-ocrv6-medium.safetensors"),
)

KRAKEN_COMMERCIAL_SAFE_SYNTH_MODELS: tuple[tuple[str, str], ...] = (
    ("blla_wave10_commercial.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/blla_wave10_commercial.mlmodel"),
    ("blla_wave9_commercial.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/blla_wave9_commercial.mlmodel"),
    ("blla_wave7_commercial.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/blla_wave7_commercial.mlmodel"),
    ("blla_wave6_commercial.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/blla_wave6_commercial.mlmodel"),
    ("blla_wave5_commercial.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/blla_wave5_commercial.mlmodel"),
    ("german_kanzlei_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/german_kanzlei_ft_synth_v2.mlmodel"),
    ("german_kurrent_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/german_kurrent_ft_synth_v2.mlmodel"),
    ("german_kurrent_ppocrv6_ft_synth_v2.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/german_kurrent_ppocrv6_ft_synth_v2.safetensors"),
    ("german_kurrent_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/german_kurrent_ppocrv6_ft_synth_v1.safetensors"),
    ("modern_cursive_ppocrv6_ft_synth_v3.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/modern_cursive_ppocrv6_ft_synth_v3.safetensors"),
    ("modern_cursive_ppocrv6_ft_synth_v2.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/modern_cursive_ppocrv6_ft_synth_v2.safetensors"),
    ("modern_cursive_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/modern_cursive_ppocrv6_ft_synth_v1.safetensors"),
    ("arabic_naskh_ppocrv6_ft_synth_v2.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/arabic_naskh_ppocrv6_ft_synth_v2.safetensors"),
    ("arabic_naskh_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/arabic_naskh_ppocrv6_ft_synth_v1.safetensors"),
    ("western_humanist_16c_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/western_humanist_16c_ppocrv6_ft_synth_v1.safetensors"),
    ("zurich_reformation_16c_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/zurich_reformation_16c_ppocrv6_ft_synth_v1.safetensors"),
    ("latin_medieval_onb_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/latin_medieval_onb_ppocrv6_ft_synth_v1.safetensors"),
    ("greek_byz_ren_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/greek_byz_ren_ppocrv6_ft_synth_v1.safetensors"),
    ("ethiopic_geez_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/ethiopic_geez_ppocrv6_ft_synth_v1.safetensors"),
    ("hebrew_commercial_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/hebrew_commercial_ppocrv6_ft_synth_v1.safetensors"),
    ("coptic_commercial_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/coptic_commercial_ppocrv6_ft_synth_v1.safetensors"),
    ("persian_nastaliq_commercial_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/persian_nastaliq_commercial_ppocrv6_ft_synth_v1.safetensors"),
    ("greek_papyrus_commercial_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/greek_papyrus_commercial_ppocrv6_ft_synth_v1.safetensors"),
    ("latin_gothic_mufi_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/latin_gothic_mufi_ppocrv6_ft_synth_v1.safetensors"),
    ("western_early_modern_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/western_early_modern_ft_synth_v2.mlmodel"),
    ("ethiopic_geez_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/ethiopic_geez_ft_synth_v2.mlmodel"),
    ("sanskrit_devanagari_apache_ft_synth_v1.mlmodel", f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/kraken/sanskrit_devanagari_apache_ft_synth_v1.mlmodel"),
)

KRAKEN_NC_MODELS: tuple[tuple[str, str], ...] = (
    ("blla_archival_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/blla_archival_ft.mlmodel"),
    ("arabic_documentary_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/arabic_documentary_ft.mlmodel"),
    ("arabic_documentary_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/arabic_documentary_ppocrv6_ft.safetensors"),
    ("german_kanzlei_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/german_kanzlei_ppocrv6_ft.safetensors"),
    ("greek_byz_ren_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/greek_byz_ren_ft.mlmodel"),
    ("syriac_codex_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/syriac_codex_ft.mlmodel"),
    ("syriac_codex_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/syriac_codex_ppocrv6_ft.safetensors"),
    ("european_vernacular_em_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/european_vernacular_em_ft.mlmodel"),
    ("european_vernacular_em_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/european_vernacular_em_ppocrv6_ft.safetensors"),
    ("coptic_codex_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/coptic_codex_ft.mlmodel"),
    ("armenian_codex_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/armenian_codex_ft.mlmodel"),
    ("armenian_codex_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/armenian_codex_ppocrv6_ft.safetensors"),
    ("persian_nastaliq_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/persian_nastaliq_ppocrv6_ft.safetensors"),
    ("ottoman_riqah_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/ottoman_riqah_ppocrv6_ft.safetensors"),
    ("sanskrit_devanagari_ft.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/sanskrit_devanagari_ft.mlmodel"),
    ("greek_papyrus_ft_v3_nc.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/greek_papyrus_ft_v3_nc.mlmodel"),
    ("greek_papyrus_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/greek_papyrus_ppocrv6_ft.safetensors"),
    ("hebrew_genizah_ft.mlmodel", f"https://huggingface.co/{HF_HEBREW_NC_REPO}/resolve/main/kraken/hebrew_genizah_ft.mlmodel"),
    ("hebrew_genizah_ppocrv6_ft.safetensors", f"https://huggingface.co/{HF_HEBREW_NC_REPO}/resolve/main/kraken/hebrew_genizah_ppocrv6_ft.safetensors"),
    ("hebrew_codex_biblia_ft.mlmodel", f"https://huggingface.co/{HF_HEBREW_NC_REPO}/resolve/main/kraken/hebrew_codex_biblia_ft.mlmodel"),
)

KRAKEN_NC_SYNTH_MODELS: tuple[tuple[str, str], ...] = (
    ("blla_wave4_archival.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/blla_wave4_archival.mlmodel"),
    ("arabic_documentary_ft_synth_v3.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/arabic_documentary_ft_synth_v3.mlmodel"),
    ("arabic_documentary_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/arabic_documentary_ppocrv6_ft_synth_v1.safetensors"),
    ("greek_byz_ren_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/greek_byz_ren_ft_synth_v2.mlmodel"),
    ("syriac_codex_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/syriac_codex_ft_synth_v2.mlmodel"),
    ("syriac_codex_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/syriac_codex_ppocrv6_ft_synth_v1.safetensors"),
    ("european_vernacular_em_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/european_vernacular_em_ft_synth_v2.mlmodel"),
    ("european_vernacular_em_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/european_vernacular_em_ppocrv6_ft_synth_v1.safetensors"),
    ("persian_nastaliq_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/persian_nastaliq_ppocrv6_ft_synth_v1.safetensors"),
    ("ottoman_riqah_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/ottoman_riqah_ppocrv6_ft_synth_v1.safetensors"),
    ("sanskrit_devanagari_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/sanskrit_devanagari_ft_synth_v2.mlmodel"),
    ("greek_papyrus_ft_synth_v4.mlmodel", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/greek_papyrus_ft_synth_v4.mlmodel"),
    ("greek_papyrus_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/greek_papyrus_ppocrv6_ft_synth_v1.safetensors"),
    ("greek_papyrus_ppocrv6_ft_synth_v2.safetensors", f"https://huggingface.co/{HF_MODELS_NC_REPO}/resolve/main/kraken/greek_papyrus_ppocrv6_ft_synth_v2.safetensors"),
    ("hebrew_genizah_ft_synth_v2.mlmodel", f"https://huggingface.co/{HF_HEBREW_NC_REPO}/resolve/main/kraken/hebrew_genizah_ft_synth_v2.mlmodel"),
    ("hebrew_genizah_ppocrv6_ft_synth_v1.safetensors", f"https://huggingface.co/{HF_HEBREW_NC_REPO}/resolve/main/kraken/hebrew_genizah_ppocrv6_ft_synth_v1.safetensors"),
    ("hebrew_codex_biblia_ft_synth_v1.mlmodel", f"https://huggingface.co/{HF_HEBREW_NC_REPO}/resolve/main/kraken/hebrew_codex_biblia_ft_synth_v1.mlmodel"),
)

WSL_SETUP_SCRIPT = r"""# Run inside WSL2 (Ubuntu/Debian) or native Linux:
set -e
python3 -m venv ~/kraken-venv
~/kraken-venv/bin/pip install --upgrade pip
~/kraken-venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
~/kraken-venv/bin/pip install kraken onnx onnxscript

mkdir -p ~/kraken-models
cd ~/kraken-models

# 1) Fetch open-license base Kraken models (verify latest DOIs in docs/CORPUS_AND_LICENSE_ATLAS.md):
# - Arabic Muharaf (CC-BY-4.0):   ~/kraken-venv/bin/kraken get 10.5281/zenodo.14295489
# - Hebrew BiblIA (CC-BY-NC-SA):  ~/kraken-venv/bin/kraken get 10.5281/zenodo.5468286
# - Greek PTA (CC-BY-SA-4.0):     ~/kraken-venv/bin/kraken get 10.5281/zenodo.15838142
# - Medieval Latin CATMuS 1.6 & Early Modern McCATMuS V1: download from Zenodo/HF into ~/kraken-models/

# 2) Fetch Rediscover fine-tuned Kraken specialists from Hugging Face:
#   https://huggingface.co/frohrweck/rediscover-models              (Apache-2.0 / CC-BY-4.0 / CC-BY-SA-4.0)
#   https://huggingface.co/frohrweck/rediscover-models-nc           (CC-BY-NC-4.0 / CC-BY-NC-SA-4.0, optional)
#   https://huggingface.co/frohrweck/rediscover-hebrew-genizah-nc   (CC-BY-NC-4.0 / CC-BY-NC-SA-4.0, optional)
# Or run:
#   python scripts/setup_reproduce.py --download-kraken-models --kraken-dest ~/kraken-models
"""


def _check_import(mod: str) -> tuple[bool, str]:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "installed")
        return True, str(ver)
    except Exception as exc:
        return False, str(exc)


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Rediscover-Setup/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with open(dest, "wb") as fh:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
        size_mb = written / 1e6
        expected = f" / {total/1e6:.2f} MB" if total else ""
        print(f"  [OK] Downloaded {dest.name} ({size_mb:.2f} MB{expected})")


def _safe_extract_tar(archive_path: Path, target_root: Path) -> list[str]:
    extracted: list[str] = []
    root_resolved = target_root.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            out_path = (target_root / member.name).resolve()
            if not str(out_path).startswith(str(root_resolved) + os.sep):
                raise RuntimeError(f"Refusing unsafe tar member outside repo root: {member.name}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with open(out_path, "wb") as dst:
                dst.write(src.read())
            extracted.append(member.name)
    return extracted


def download_assets(custom_url: str | None = None) -> int:
    """Download and extract the pretrained ONNX + historical lexicons release archive."""
    urls = (custom_url,) if custom_url else ASSETS_URLS
    print("=== Downloading Rediscover ONNX Models & Zero-Leakage Historical Lexicons ===")
    with tempfile.TemporaryDirectory(prefix="rediscover_assets_") as tmpdir:
        tar_path = Path(tmpdir) / ASSETS_ARCHIVE
        last_err: Exception | None = None
        for url in urls:
            print(f"  Trying: {url}")
            try:
                _download_file(url, tar_path)
                last_err = None
                break
            except Exception as exc:
                print(f"  [skip] {exc}")
                last_err = exc
        if last_err is not None or not tar_path.exists():
            print("[ERROR] Failed to download release bundle from all configured URLs.")
            return 1
        files = _safe_extract_tar(tar_path, ROOT)
        print(f"  [OK] Extracted {len(files)} files into {ROOT}:")
        for f in files[:8]:
            print(f"       - {f}")
        if len(files) > 8:
            print(f"       ... and {len(files) - 8} more files")
    return 0


def download_kraken_models(dest_dir: Path, include_nc: bool = False, include_synth: bool = False) -> int:
    """Download Rediscover fine-tuned Kraken `.mlmodel` weights from Hugging Face Hub."""
    models = list(KRAKEN_COMMERCIAL_SAFE_MODELS)
    if include_synth:
        models.extend(KRAKEN_COMMERCIAL_SAFE_SYNTH_MODELS)
    if include_nc:
        models.extend(KRAKEN_NC_MODELS)
        if include_synth:
            models.extend(KRAKEN_NC_SYNTH_MODELS)
    print(f"=== Downloading {len(models)} Rediscover Fine-Tuned Kraken Model(s) -> {dest_dir} ===")
    if not include_nc:
        print("  (Skipping CC-BY-NC models; pass --include-nc to include Hebrew Genizah, Armenian, Sanskrit, and Hell-Date Papyrus.)")
    if not include_synth:
        print("  (Skipping separate Wave 3 *_synth checkpoints; pass --include-synth to include them.)")
    dest_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for fname, url in models:
        out = dest_dir / fname
        if out.exists() and out.stat().st_size > 100_000:
            print(f"  [skip] {fname} already exists ({out.stat().st_size/1e6:.2f} MB)")
            continue
        print(f"  Fetching {fname} ...")
        try:
            _download_file(url, out)
        except Exception as exc:
            print(f"  [WARN] Failed to fetch {fname}: {exc}")
            failed += 1
    if failed:
        print(f"[!] Completed with {failed} download failure(s).")
        return 1
    print("[OK] All requested Kraken fine-tuned models downloaded!")
    return 0


def run_check() -> int:
    print("=== Rediscover Environment & Reproducibility Check ===")
    print(f"  Repo root : {ROOT}")
    print(f"  Python    : {sys.version.split()[0]} ({sys.executable})")

    req_mods = ["cv2", "numpy", "PIL", "httpx", "fastapi", "typer", "yaml"]
    opt_mods = ["onnxruntime", "pyarrow", "pytest", "torch"]

    missing_req = 0
    print("\n[1] Core Python packages:")
    for mod in req_mods:
        ok, info = _check_import(mod)
        print(f"  {'OK  ' if ok else 'MISS'} {mod:14s} ({info})")
        if not ok:
            missing_req += 1

    print("\n[2] Optional OCR / Dev packages (`pip install -e \".[ocr,dev]\"`):")
    for mod in opt_mods:
        ok, info = _check_import(mod)
        print(f"  {'OK  ' if ok else 'opt '} {mod:14s} ({info})")

    print("\n[3] Local lightweight ONNX models & Stage 2 text sorter:")
    artifacts = [
        ("Multi-Script CNN Router", DATA_ROOT / "models/script_router/script_router_cnn_v1.onnx"),
        ("Stage 2 Text Sorter", DATA_ROOT / "models/script_router/text_sorter_v1.json"),
        ("Masked-Glyph CNN Encoder", DATA_ROOT / "models/partial_glyph/masked_glyph_cnn_v1.onnx"),
    ]
    missing_assets = 0
    for label, fp in artifacts:
        if fp.exists():
            print(f"  OK   {label:26s} -> {fp.relative_to(ROOT)} ({fp.stat().st_size/1e6:.2f} MB)")
        else:
            print(f"  MISS {label:26s} -> {fp.relative_to(ROOT)}")
            missing_assets += 1

    print("\n[4] Cached zero-leakage historical lexicons (`data/corpora/pgp/_ocr_lexicon_*.json`):")
    lex_dir = DATA_ROOT / "corpora" / "pgp"
    for sc in ("hebrew", "arabic", "syriac", "greek", "latin", "german", "european"):
        lf = lex_dir / f"_ocr_lexicon_{sc}.json"
        bf = lex_dir / f"_ocr_bigrams_{sc}.json"
        if not lf.exists():
            missing_assets += 1
        print(
            f"  {'OK  ' if lf.exists() else 'MISS'} {sc:10s} | "
            f"lex={'yes' if lf.exists() else 'no ':3s} | bigrams={'yes' if bf.exists() else 'no ':3s}"
        )

    print("\n[5] Open HTR Ground-Truth Vault (`data/corpora_htr/CATALOG.json`):")
    cat = DATA_ROOT / "corpora_htr" / "CATALOG.json"
    print(f"  {'OK  ' if cat.exists() else 'MISS'} {cat.relative_to(ROOT)}")

    print("\n[6] Kraken HTR env vars:")
    print(f"  REDISCOVER_KRAKEN_MODELS_DIR = {os.environ.get('REDISCOVER_KRAKEN_MODELS_DIR', '~/kraken-models (default)')}")
    print(f"  REDISCOVER_KRAKEN_PYTHON     = {os.environ.get('REDISCOVER_KRAKEN_PYTHON', '~/kraken-venv/bin/python (default)')}")

    if missing_assets:
        print("\n[TIP] Download pretrained ONNX models + historical lexicons in one command:")
        print("      python scripts/setup_reproduce.py --download-assets")

    if missing_req:
        print(f"\n[!] Missing {missing_req} core package(s). Run: pip install -e \".[ocr,dev]\"")
        return 1
    print("\n[OK] Core Python environment looks healthy!")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Check or bootstrap a reproducible Rediscover environment.")
    ap.add_argument("--check", action="store_true", help="Inspect Python deps, ONNX models, lexicons, and config")
    ap.add_argument("--download-assets", action="store_true", help="Download pretrained ONNX models & historical lexicons bundle")
    ap.add_argument("--assets-url", type=str, default=None, help="Optional override URL for the ONNX + lexicons tar.gz bundle")
    ap.add_argument("--download-kraken-models", action="store_true", help="Download Rediscover fine-tuned Kraken .mlmodel weights from Hugging Face")
    ap.add_argument("--kraken-dest", type=str, default=str(DATA_ROOT / "models" / "kraken"), help="Destination directory for downloaded Kraken .mlmodel files")
    ap.add_argument("--include-nc", action="store_true", help="Also download CC-BY-NC models (Hebrew Genizah, Armenian, Sanskrit, Hell-Date Papyrus)")
    ap.add_argument("--include-synth", action="store_true", help="Also download separate Wave 3 synthetic-hardened *_synth_vN.mlmodel checkpoints")
    ap.add_argument("--print-wsl-setup", action="store_true", help="Print reproducible WSL2/Linux Kraken setup commands")
    ap.add_argument("--fetch-corpora", action="store_true", help="Fetch open HTR corpora via scripts/fetch_diverse_htr_corpora.py")
    ap.add_argument("--build-lexicons", action="store_true", help="Build zero-leakage lexicons via scripts/build_historical_lexicons.py")
    args = ap.parse_args()

    if not any((
        args.check,
        args.download_assets,
        args.download_kraken_models,
        args.print_wsl_setup,
        args.fetch_corpora,
        args.build_lexicons,
    )):
        args.check = True

    if args.download_assets:
        rc = download_assets(custom_url=args.assets_url)
        if rc != 0:
            sys.exit(rc)
    if args.download_kraken_models:
        rc = download_kraken_models(
            Path(args.kraken_dest).expanduser(),
            include_nc=args.include_nc,
            include_synth=args.include_synth,
        )
        if rc != 0:
            sys.exit(rc)
    if args.check:
        run_check()
    if args.print_wsl_setup:
        print("\n=== WSL2 / Linux Kraken Setup Commands ===")
        print(WSL_SETUP_SCRIPT)
    if args.fetch_corpora:
        subprocess.run([sys.executable, str(ROOT / "scripts/fetch_diverse_htr_corpora.py")], check=True)
    if args.build_lexicons:
        subprocess.run([sys.executable, str(ROOT / "scripts/build_historical_lexicons.py")], check=True)


if __name__ == "__main__":
    main()
