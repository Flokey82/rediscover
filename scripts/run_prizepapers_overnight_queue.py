"""Run an overnight Layer 1 Diplomatic HTR + 2D Table queue across Prize Papers ship bundles.

Designed for dual-GPU parallel execution (launch one instance with `--backend cuda` for the
RTX 5060 Ti on the larger ship bundles, and a second instance with `--backend rocm` for the
Radeon 890M on smaller/medium ship bundles — zero file overlap, 100% resume-safe!).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

DEFAULT_CUDA_QUEUE = [
    "HCA 32/98/11",   # 1744 Léogâne / Nairac 154,594-livre French cargo ledger ship (100+ docs)
    "HCA 32/109/9",   # 1745 French privateer Triomphant (100+ docs)
    "HCA 32/120/18",  # 1748 Juffrouw Anna Elizabeth repair accounts & crew (87 docs)
    "HCA 32/282/10",  # 1777 Le Bienheureux American Revolution French account book (81 docs)
    "HCA 32/129/13",  # 1748 Marquis de Tourny Bristol examinations & French papers (62 docs)
]

DEFAULT_ROCM_QUEUE = [
    "HCA 32/142/29",  # 1745 Prosperous smuggling vessel attestations (13 docs)
    "HCA 32/97/7",    # 1746-47 L'Aimable Martha navigation journal (13 docs)
    "HCA 32/150/8",   # 1718 Spanish Ordenanza & Spanish ship papers (17 docs)
    "HCA 32/135/2",   # 1747 De Neptunus Sander Heeren voyage papers (31 docs)
    "HCA 32/125/16",  # 1747 De Juffrouw Johanna Hamburg/Dutch lading (60 docs)
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("cuda", "rocm"), required=True)
    ap.add_argument("--bundles", nargs="*", default=None)
    args = ap.parse_args()

    queue = args.bundles if args.bundles else (DEFAULT_CUDA_QUEUE if args.backend == "cuda" else DEFAULT_ROCM_QUEUE)
    t_all = time.time()
    print(f"[OVERNIGHT PRIZE PAPERS QUEUE | {args.backend.upper()}] {len(queue)} ship bundles: {queue}", flush=True)

    summary = []
    for idx, bundle in enumerate(queue, 1):
        t0 = time.time()
        print(f"\n{'=' * 72}\n[{args.backend.upper()} {idx}/{len(queue)}] STARTING {bundle}\n{'=' * 72}", flush=True)
        cmd = [
            PY,
            str(ROOT / "scripts/run_prizepapers_ship_dossier.py"),
            "--bundle",
            bundle,
            "--htr",
            "--backend",
            args.backend,
        ]
        proc = subprocess.run(cmd, check=False)
        elapsed_m = (time.time() - t0) / 60.0
        status = "OK" if proc.returncode == 0 else f"ERR({proc.returncode})"
        summary.append((bundle, status, round(elapsed_m, 1)))
        print(f"[{args.backend.upper()} {idx}/{len(queue)}] FINISHED {bundle} -> {status} in {elapsed_m:.1f}m", flush=True)

    tot_m = (time.time() - t_all) / 60.0
    print(f"\n{'=' * 72}\n[{args.backend.upper()} QUEUE COMPLETE in {tot_m:.1f}m]", flush=True)
    for b, st, em in summary:
        print(f"  {b:16s} | {st:8s} | {em:6.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
