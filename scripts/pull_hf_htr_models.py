"""Sequentially pull the curated Hugging Face purpose-built HTR GGUF+mmproj models via Lemonade CLI."""

from __future__ import annotations

import time
from rediscover.ocr.line_arena import HF_HTR_CATALOG, lemonade_pull_hf_model, list_arena_models

ORDER = [
    "user.Qari-OCR-0.4.0-VL-4B",
    "user.Medusa0.1Line-9B",
    "user.LightOnOCR-3-4B",
    "user.Chandra-OCR-2",
    "user.LightOnOCR-3-1B-German-Kurrent",
]

if __name__ == "__main__":
    info = list_arena_models()
    installed = {m["model_name"] for m in info["hf_catalog"] if m.get("installed")}
    print(f"Already installed HF HTR models: {sorted(installed)}", flush=True)

    for cid in ORDER:
        if cid in installed:
            print(f"[SKIP] {cid} already installed.", flush=True)
            continue
        spec = HF_HTR_CATALOG[cid]
        print(f"\n=== Pulling {cid} ({spec['size_gb']} GB) ===", flush=True)
        t0 = time.perf_counter()
        try:
            res = lemonade_pull_hf_model(cid, timeout=1800.0)
            print(f"[OK] {cid} pulled in {time.perf_counter()-t0:.1f}s ({res.get('method')})", flush=True)
        except Exception as exc:
            print(f"[ERR] {cid} failed after {time.perf_counter()-t0:.1f}s: {exc}", flush=True)
    print("\nAll HF HTR pulls complete!", flush=True)
