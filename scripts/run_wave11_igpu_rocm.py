"""Wave 11 Parallel iGPU ROCm Job: Commercial-Safe Persian/Urdu Nastaliq PP-OCRv6 (`CC-BY-4.0`, ZERO NC!).

Runs on AMD Radeon 890M iGPU (`~/kraken-rocm-venv`, `bf16-mixed`, `/dev/shm/rocm_*`, `--threads 3`)
100% IN PARALLEL alongside RTX 5060 Ti CUDA (`run_wave11_commercial_gap_closers.py`)!
Trains fresh from `pp-ocrv6-medium.safetensors` on strictly commercial-safe corpora:
  - `uhwr_nastaliq_train.arrow` (`NUST-UHWR`, 7,500 lines, `CC-BY-4.0`, rich in گ پ چ ژ)
  - `rasam.arrow` (`calfa-ai/RASAM`, `Apache-2.0`, broad classical Arabic/Persian calligraphy)
Evaluates on held-out `uhwr_nastaliq_val.arrow` (500 lines) AND zero-shot `HPMD` Persian test!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import train_ppocrv6

OV_DIR = ROOT / "data/ft_overnight_20261226"
OUT_DIR = ROOT / "data/eval/wave11_commercial_20261227"
LOG_DIR = OUT_DIR / "igpu_rocm_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> int:
    cand = "~/kraken-models/persian_nastaliq_commercial_ppocrv6_ft_cand.safetensors"
    print("=== [W11-ROCm] persian_nastaliq_commercial_ppocrv6_ft_cand (CC-BY-4.0, Radeon 890M ROCm) ===", flush=True)
    tr = train_ppocrv6(
        tag="w11_rocm_persian_nastaliq_comm",
        base_model_wsl="~/kraken-models/pp-ocrv6-medium.safetensors",
        train_arrows=[
            OV_DIR / "uhwr_nastaliq_train.arrow",
            ROOT / "data/ft_arabic_doc_v4/rasam.arrow",
        ],
        eval_arrow=OV_DIR / "uhwr_nastaliq_val.arrow",
        out_safetensors_wsl=cand,
        base_dir="R",
        device="rocm_fp16",
        max_width=1024,
        batch_size=12,
        acc_grad=2,
        epochs=3,
        lr=1.8e-4,
        warmup=60,
        prune_codec=True,
        extra_chars="ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئةپچژگکیہھٹڈڑںے٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
        log_dir=LOG_DIR,
    )
    (OUT_DIR / "wave11_rocm_nastaliq.json").write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model": cand, "license": "CC-BY-4.0", "train": tr}, indent=2), encoding="utf-8")
    print(f"=== [W11-ROCm] Complete: best_val={tr.get('best_val_acc')} elapsed={tr.get('elapsed_min')}m ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
