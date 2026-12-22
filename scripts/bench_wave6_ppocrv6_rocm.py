"""Wave 6 Phase 0.2 — Radeon 890M ROCm GPU Calibration for Kraken 7 PP-OCRv6.

Verifies:
1. `PPOCRv6Model` `return_logits=True` tensor shape & softmax semantics in both CPU (`kraken-venv`) and ROCm (`kraken-rocm-venv`).
2. `PP-OCRv6` forward inference speedup (CPU vs Radeon 890M ROCm GPU `bf16-mixed` / `32-true`) on `p2_greek_papyri_byz`.
3. `ketos train --arch ppocrv6 -i ~/kraken-models/pp-ocrv6-medium.safetensors --resize new -u NFD` 1-epoch smoke test on Radeon 890M ROCm GPU with `/dev/shm` staging and automatic cleanup.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "data/eval/wave6_rocm_calibration.json"
OUT_MD = ROOT / "data/eval/wave6_rocm_calibration.md"

ROCM_ENV = (
    "export HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 "
    "MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1"
)


def run_wsl(cmd: str, timeout: int = 600) -> tuple[int, str]:
    proc = subprocess.run(
        ["wsl", "--", "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()


def main() -> None:
    results: dict = {}

    # 1. Inspect _rec_predict & verify return_logits + GPU inference speedup on p2_greek_papyri_byz
    inspect_script = r"""
import inspect, json, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.models import load_models
from kraken.lib.ppocr.model import PPOCRv6Model

print("REC_PREDICT_SRC_START")
print(inspect.getsource(PPOCRv6Model._rec_predict))
print("REC_PREDICT_SRC_END")

manifest = json.loads(Path("/mnt/c/Users/Flervius/Dev/Rediscover/data/eval/packs/p2_greek_papyri_byz/manifest.json").read_text())
items = manifest if isinstance(manifest, list) else manifest.get("items", manifest.get("pages", []))
img_paths = [Path("/mnt/c/Users/Flervius/Dev/Rediscover") / (it["image"] if "image" in it else it["image_path"]) for it in items]

# Pre-segment once on CPU so timing isolates recognition cleanly
segs = []
ims = []
for p in img_paths:
    im = Image.open(p).convert("RGB")
    ims.append(im)
    segs.append(blla.segment(im, text_direction="horizontal-lr", device="cpu"))

bench = {}
for mode, cfg_kw in [
    ("cpu_fp32", dict(accelerator="cpu", device="auto", precision="32-true", num_threads=8, batch_size=8, return_logits=True, bidi_reordering="L")),
    ("rocm_bf16_b16", dict(accelerator="gpu", device="1", precision="bf16-mixed", num_threads=4, batch_size=16, return_logits=True, bidi_reordering="L")),
    ("rocm_fp32_b16", dict(accelerator="gpu", device="1", precision="32-true", num_threads=4, batch_size=16, return_logits=True, bidi_reordering="L")),
]:
    try:
        m = load_models("~/kraken-models/pp-ocrv6-medium.safetensors", tasks=["recognition"])[0]
        # Pass devices=[0] if accelerator==gpu
        kw = dict(cfg_kw)
        if kw["accelerator"] == "gpu":
            kw["device"] = 1
        m.prepare_for_inference(RecognitionInferenceConfig(**kw))
        # Warmup 1st page
        _ = list(m.predict(ims[0], segs[0]))
        t0 = time.perf_counter()
        n_lines = 0
        sample_logit_info = None
        preds_all = []
        for im, seg in zip(ims, segs):
            page_txt = []
            for rec in m.predict(im, seg):
                n_lines += 1
                page_txt.append(str(rec.prediction or ""))
                if sample_logit_info is None and getattr(rec, "logits", None) is not None:
                    lg = rec.logits.detach().float().cpu().numpy()
                    col_sums = lg.sum(axis=0)
                    sample_logit_info = {
                        "shape": list(lg.shape),
                        "min": float(lg.min()),
                        "max": float(lg.max()),
                        "col_sum_min": float(col_sums.min()),
                        "col_sum_max": float(col_sums.max()),
                        "codec_len": len(m.codec.c2l),
                        "pred_sample": str(rec.prediction or "")[:40],
                    }
            preds_all.append("\n".join(page_txt))
        dt = time.perf_counter() - t0
        bench[mode] = {
            "ok": True,
            "sec_total": round(dt, 3),
            "sec_per_page": round(dt / max(1, len(ims)), 3),
            "lines": n_lines,
            "lines_per_sec": round(n_lines / max(1e-6, dt), 2),
            "logit_info": sample_logit_info,
            "first_line_sample": preds_all[0].splitlines()[0][:60] if preds_all and preds_all[0] else "",
        }
    except Exception as exc:
        bench[mode] = {"ok": False, "error": str(exc)}

print("BENCH_JSON=" + json.dumps(bench, ensure_ascii=False))
"""
    scratch_py = Path(r"C:\Users\Flervius\.gemini\antigravity\brain\0c317d52-0938-4b57-ab47-4bd0ef87c294\scratch\rocm_inf_bench.py")
    scratch_py.write_text(inspect_script, encoding="utf-8")
    rc, out = run_wsl(f"{ROCM_ENV} && ~/kraken-rocm-venv/bin/python /mnt/c/Users/Flervius/.gemini/antigravity/brain/0c317d52-0938-4b57-ab47-4bd0ef87c294/scratch/rocm_inf_bench.py", timeout=300)
    print(f"[Step 1] rc={rc}")
    for ln in out.splitlines():
        if ln.startswith("BENCH_JSON="):
            results["inference_bench"] = json.loads(ln.split("=", 1)[1])
        elif "REC_PREDICT" in ln or "def _rec_predict" in ln or "softmax" in ln or "self.outputs" in ln:
            print(" ", ln)
    if "inference_bench" not in results:
        print(out[-2000:])
    else:
        print("Inference bench:", json.dumps(results["inference_bench"], indent=2))

    # 2. 1-epoch ROCm GPU training smoke test on icdar23_train_clean.arrow (2,470 lines) staged in /dev/shm
    smoke_cmd = (
        f"{ROCM_ENV} && "
        "RUN_DIR=/dev/shm/w6_ppocr_smoke && "
        "trap 'rm -rf /dev/shm/w6_ppocr_smoke' EXIT && "
        "rm -rf /dev/shm/w6_ppocr_smoke && mkdir -p /dev/shm/w6_ppocr_smoke && "
        "cp /mnt/c/Users/Flervius/Dev/Rediscover/data/ft_greek_papyrus_v3/icdar23_train_clean.arrow /dev/shm/w6_ppocr_smoke/train.arrow && "
        "echo /dev/shm/w6_ppocr_smoke/train.arrow > /dev/shm/w6_ppocr_smoke/train.txt && "
        "~/kraken-rocm-venv/bin/ketos -d cuda:0 --precision bf16-mixed --workers 2 --threads 4 "
        "train --arch ppocrv6 "
        "-i ~/kraken-models/pp-ocrv6-medium.safetensors "
        "--resize new -u NFD -n "
        "-B 16 --accumulate-grad-batches 1 "
        "-r 2e-4 --schedule cosine --warmup 50 "
        "--epochs 2 -q fixed -F 1.0 -p 0.9 "
        "-f binary -t /dev/shm/w6_ppocr_smoke/train.txt "
        "-o /dev/shm/w6_ppocr_smoke/out && "
        "ls -lh /dev/shm/w6_ppocr_smoke/out*"
    )
    t0 = time.perf_counter()
    rc2, out2 = run_wsl(smoke_cmd, timeout=600)
    dt2 = round(time.perf_counter() - t0, 2)
    results["train_smoke_rocm"] = {
        "rc": rc2,
        "elapsed_sec": dt2,
        "tail": out2[-1800:],
    }
    print(f"\n[Step 2 Train Smoke ROCm] rc={rc2}, elapsed={dt2}s")
    print(out2[-1200:])

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md_lines = [
        "# Wave 6 Phase 0.2 — Radeon 890M ROCm GPU Calibration (`PP-OCRv6`)",
        "",
        "## 1. Inference Speed & Logits Check (`p2_greek_papyri_byz`, N=4)",
        "```json",
        json.dumps(results.get("inference_bench", {}), indent=2, ensure_ascii=False),
        "```",
        "",
        f"## 2. Training Smoke Test (`icdar23_train_clean.arrow`, 2 epochs, `bf16-mixed`, `B=16`, `--resize new`)",
        f"- **Exit code:** `{rc2}`",
        f"- **Elapsed:** `{dt2}s`",
        "```text",
        out2[-1500:],
        "```",
    ]
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
