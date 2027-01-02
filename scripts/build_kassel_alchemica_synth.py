#!/usr/bin/env python3
"""Generate & compile the 3,200-line commercial-safe Kassel Alchemical/Apothecary Symbol Synth Lab Arrow shard.

100% CPU-only (`--workers 4`, zero GPU usage) so it runs safely while concurrent dual-GPU campaigns finish!
Outputs:
  - data/ft_kassel_alchemica_synth_3200/lines/*.jpg + *.gt.txt
  - data/ft_kassel_alchemica_synth_3200/qc_alchemical_symbols_sheet.jpg  (for mandatory visual QC!)
  - data/ft_kassel_alchemica_synth_3200/kassel_alchemica_synth.arrow
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.alchemical_symbols import build_kassel_alchemica_synth_dataset
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_kassel_alchemica_synth_3200"
ARROW_PATH = OUT_DIR / "kassel_alchemica_synth.arrow"


def main() -> int:
    t0 = time.time()
    skip_compile = "--no-compile" in sys.argv
    compile_only = "--compile-only" in sys.argv

    if not compile_only:
        print(f"[1/2] Generating 4,500 commercial-safe alchemical/apothecary synth lines (45 Kassel-verified symbols) -> {OUT_DIR}", flush=True)
        summary = build_kassel_alchemica_synth_dataset(OUT_DIR, n_lines=4500, seed=1604, use_real_swatches=True)
        print(f"  Generated in {time.time() - t0:.1f}s | templates={json.dumps(summary['template_counts'])}", flush=True)
        print(f"  Missing target symbols: {summary['missing_target_symbols']}", flush=True)
        print(f"  Symbol counts: {json.dumps(summary['symbol_counts'], ensure_ascii=False)}", flush=True)
        print(f"  QC Sheet: {summary['qc_sheet']}", flush=True)

    if skip_compile:
        return 0

    print(f"[2/2] Compiling Kraken 7 binary Arrow -> {ARROW_PATH.name} (CPU 4 workers, 0% GPU)...", flush=True)
    imgs = sorted((OUT_DIR / "lines").glob("*.jpg"))
    lst = OUT_DIR / "files_wsl.txt"
    lst.write_text("\n".join(win_to_wsl(p) for p in imgs) + "\n", encoding="utf-8", newline="\n")
    t1 = time.time()
    rc, out = run_wsl(
        f"CUDA_VISIBLE_DEVICES='' ~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(ARROW_PATH)!r} -F {win_to_wsl(lst)!r}",
        timeout=900,
    )
    if rc != 0 or not ARROW_PATH.exists():
        print(f"[ERROR] ketos compile failed (rc={rc}):\n{out[-1500:]}", flush=True)
        return 1
    print(f"[DONE] {ARROW_PATH.name} ({ARROW_PATH.stat().st_size / 1e6:.1f} MB, {len(imgs)} lines) in {time.time() - t1:.1f}s (total {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
