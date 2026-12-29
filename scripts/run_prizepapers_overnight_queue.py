"""Pipelined overnight Layer 1 Diplomatic HTR + 2D Table queue across Prize Papers ship bundles.

Runs a background polite downloader thread (`--download-only`, 3 concurrent workers) feeding
the GPU HTR worker (`--htr`) via a ready-queue so the GPU starts transcribing the first ship
within ~2 minutes and NEVER sits idle waiting for subsequent ship downloads!
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# Ordered smallest-to-largest on CUDA so RTX 5060 Ti starts transcribing within ~2 minutes
# while the huge 921-doc French cargo ledger ship (HCA 32/98/11) downloads in the background!
DEFAULT_CUDA_QUEUE = [
    "HCA 32/129/13",  # 1748 Marquis de Tourny Bristol examinations & French papers (62 docs -> ~2m DL!)
    "HCA 32/282/10",  # 1777 Le Bienheureux American Revolution French account book (81 docs)
    "HCA 32/120/18",  # 1748 Juffrouw Anna Elizabeth repair accounts & crew (87 docs)
    "HCA 32/109/9",   # 1745 French privateer Triomphant (100+ docs)
    "HCA 32/98/11",   # 1744 Léogâne / Nairac 154,594-livre French cargo ledger ship (921 docs, resumes!)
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

    bundles = args.bundles if args.bundles else (DEFAULT_CUDA_QUEUE if args.backend == "cuda" else DEFAULT_ROCM_QUEUE)
    t_all = time.time()
    print(f"[PIPELINED OVERNIGHT QUEUE | {args.backend.upper()}] {len(bundles)} ships: {bundles}", flush=True)

    ready_q: queue.Queue[str | None] = queue.Queue()

    def _downloader() -> None:
        for i, b in enumerate(bundles, 1):
            t0 = time.time()
            print(f"\n[PREFETCH {i}/{len(bundles)}] Downloading {b} in background...", flush=True)
            cmd = [
                PY,
                str(ROOT / "scripts/run_prizepapers_ship_dossier.py"),
                "--bundle",
                b,
                "--download-only",
            ]
            proc = subprocess.run(cmd, check=False)
            print(
                f"[PREFETCH {i}/{len(bundles)}] {b} ready (rc={proc.returncode}, {(time.time() - t0) / 60.0:.1f}m) -> queued for {args.backend.upper()}!",
                flush=True,
            )
            if proc.returncode == 0:
                ready_q.put(b)
        ready_q.put(None)

    dl_thread = threading.Thread(target=_downloader, daemon=True)
    dl_thread.start()

    summary = []
    idx = 0
    while True:
        bundle = ready_q.get()
        if bundle is None:
            break
        idx += 1
        t0 = time.time()
        print(f"\n{'=' * 72}\n[{args.backend.upper()} HTR {idx}/{len(bundles)}] STARTING {bundle}\n{'=' * 72}", flush=True)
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
        print(f"[{args.backend.upper()} HTR {idx}/{len(bundles)}] FINISHED {bundle} -> {status} in {elapsed_m:.1f}m", flush=True)

    dl_thread.join(timeout=5.0)
    tot_m = (time.time() - t_all) / 60.0
    print(f"\n{'=' * 72}\n[{args.backend.upper()} PIPELINED QUEUE COMPLETE in {tot_m:.1f}m]", flush=True)
    for b, st, em in summary:
        print(f"  {b:16s} | {st:8s} | {em:6.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
