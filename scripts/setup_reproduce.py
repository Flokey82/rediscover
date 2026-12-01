"""Reproducible environment checker and bootstrap helper for Rediscover.

Helps new contributors verify their Python environment, ONNX runtime, optional WSL2 Kraken
toolchain, open HTR ground-truth corpora, historical lexicons, and local ONNX models — and
can invoke each setup step reproducibly without any hardcoded machine paths.

Usage:
  python scripts/setup_reproduce.py --check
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"

WSL_SETUP_SCRIPT = r"""# Run inside WSL2 (Ubuntu/Debian) or native Linux:
set -e
python3 -m venv ~/kraken-venv
~/kraken-venv/bin/pip install --upgrade pip
~/kraken-venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
~/kraken-venv/bin/pip install kraken onnx onnxscript

mkdir -p ~/kraken-models
cd ~/kraken-models

# Fetch open-license base Kraken models (verify latest DOIs in OCR_ROADMAP.md Section 7.1):
# - Arabic Muharaf (CC-BY-4.0):   ~/kraken-venv/bin/kraken get 10.5281/zenodo.14295489
# - Hebrew BiblIA (CC-BY-NC-SA):  ~/kraken-venv/bin/kraken get 10.5281/zenodo.5167263
# - Greek PTA (CC-BY-SA-4.0):     ~/kraken-venv/bin/kraken get 10.5281/zenodo.15838142
# - Medieval Latin CATMuS 1.6 & Early Modern McCATMuS V1: download from Zenodo/HF into ~/kraken-models/
"""


def _check_import(mod: str) -> tuple[bool, str]:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "installed")
        return True, str(ver)
    except Exception as exc:
        return False, str(exc)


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
    for label, fp in artifacts:
        if fp.exists():
            print(f"  OK   {label:26s} -> {fp.relative_to(ROOT)} ({fp.stat().st_size/1e6:.2f} MB)")
        else:
            print(f"  MISS {label:26s} -> {fp.relative_to(ROOT)}")

    print("\n[4] Cached zero-leakage historical lexicons (`data/corpora/pgp/_ocr_lexicon_*.json`):")
    lex_dir = DATA_ROOT / "corpora" / "pgp"
    for sc in ("hebrew", "arabic", "syriac", "greek", "latin", "german", "european"):
        lf = lex_dir / f"_ocr_lexicon_{sc}.json"
        bf = lex_dir / f"_ocr_bigrams_{sc}.json"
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

    if missing_req:
        print(f"\n[!] Missing {missing_req} core package(s). Run: pip install -e \".[ocr,dev]\"")
        return 1
    print("\n[OK] Core Python environment looks healthy!")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Check or bootstrap a reproducible Rediscover environment.")
    ap.add_argument("--check", action="store_true", help="Inspect Python deps, ONNX models, lexicons, and config")
    ap.add_argument("--print-wsl-setup", action="store_true", help="Print reproducible WSL2/Linux Kraken setup commands")
    ap.add_argument("--fetch-corpora", action="store_true", help="Fetch open HTR corpora via scripts/fetch_diverse_htr_corpora.py")
    ap.add_argument("--build-lexicons", action="store_true", help="Build zero-leakage lexicons via scripts/build_historical_lexicons.py")
    args = ap.parse_args()

    if not any((args.check, args.print_wsl_setup, args.fetch_corpora, args.build_lexicons)):
        args.check = True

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
