#!/usr/bin/env python3
"""Fast Dual-GPU Commercial-Safe PP-OCRv6 Specialist Fine-Tuning for the Rediscover
Rudolf Gwalther & ZB Zürich Reformation Archive (`CC-BY-SA-4.0`, fresh from `pp-ocrv6-medium.safetensors`).

Trains TWO targeted specialists in parallel (GPU 0 + GPU 1, ~12-16 min total wall-clock!) following
`docs/FINETUNING_RECIPE.md` strictly:
  - Fresh from original foundation base (`~/kraken-models/pp-ocrv6-medium.safetensors`, Apache-2.0) — ZERO chaining!
  - Pre-pruned single-script Latin+German NFD codec (Invariant #7: explicit full lowercase/uppercase + umlauts + digits + punctuation)
  - 100% commercial-safe human GT (Bullinger 16c Zurich Latin + Swiss-German, Rudolf Gwalther, Königsfelden Swiss charters,
    Historisches Grundbuch Basel, 19c Swiss Federal Council) + ~20-22% calibrated curriculum synth (Recipe D).
  - Saves strictly as `*_cand.safetensors` for zero-leakage A/B verification before any promotion.

GPU 0 (`zurich_reformation_16c_ppocrv6_ft_cand.safetensors`):
  Unified 16c Zurich Reformation Bilingual Specialist (Latin + Swiss-German Kanzlei):
    - `ft_western_em_v3/bullinger_full_la.arrow` (12,000L, Bullinger 16c Zurich Latin, CC-BY-SA-4.0)
    - `ft_western_em_v1/dataset.arrow` (3,694L, Rudolf Gwalther 16c Latin, CC-BY-4.0)
    - `ft_kanzlei_comm_v2/bullinger_16c_de_train.arrow` x2 (6,484L, Bullinger 16c Zurich German, CC-BY-SA-4.0)
    - `ft_german_kanzlei_v1/dataset.arrow` (4,512L, Königsfelden 16c Swiss charters, CC-BY-4.0)
    - ~22% synth: `gwalther_synth` + `bullinger_synth` + `kanzlei_arcless_u_short_r_synth` + `kanzlei_v1_synth`

GPU 1 (`swiss_19c_kurrent_simler_ppocrv6_ft_cand.safetensors`):
  Dedicated Swiss 19c Kurrent + Latin Index Specialist (Salomon Hess Simler Index `Ms E 128-131` & `Ms St 287`):
    - `ft_german_kurrent_v1/dataset.arrow` x2 (9,004L, Historisches Grundbuch Basel 19c Swiss Kurrent, MIT)
    - `ft_german_kurrent_v2/swiss19c.arrow` x2 (4,562L, Swiss Federal Council 19c Kurrent, CC-BY-4.0)
    - `ft_german_kurrent_v2/dresden.arrow` (311L, early Kurrent bridge, CC-BY-4.0)
    - `ft_western_em_v3/bullinger_16c_la.arrow` (2,294L, Zurich Latin index headers/proper names, CC-BY-SA-4.0)
    - ~20% synth: `kurrent_synth` + `kurrent_v4_synth_v2`

Usage:
  .venv\\Scripts\\python.exe scripts/train_zurich_reformation_specialists.py --job zurich_16c --gpu 0
  .venv\\Scripts\\python.exe scripts/train_zurich_reformation_specialists.py --job swiss_19c --gpu 1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import CUDA_ENV, CUDA_KETOS, CUDA_PY, prune_ppocrv6_to_arrows, run_wsl, win_to_wsl

BASE_MODEL = "~/kraken-models/pp-ocrv6-medium.safetensors"
LOG_DIR = ROOT / "data/eval/gwalther_simler_zurich_qc/ft_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Invariant #7: Guarantee full Latin + German lowercase/uppercase, umlauts, long-s, digits & archival punctuation
EXTRA_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "äöüÄÖÜßſéèêëáàâíìîóòôúùûÿçæœÆŒūāēīō"
    "0123456789.,;:!?()[]/-–—'\"&§¶†¬="
)

JOBS: dict[str, dict[str, Any]] = {
    "zurich_16c": {
        "out_wsl": "~/kraken-models/zurich_reformation_16c_ppocrv6_ft_cand.safetensors",
        "epochs": 4,
        "batch_size": 24,
        "acc_grad": 1,
        "lr": 2.0e-4,
        "warmup": 100,
        "max_width": 1024,
        "arrows": [
            (ROOT / "data/ft_western_em_v3/bullinger_full_la.arrow", 1),
            (ROOT / "data/ft_western_em_v1/dataset.arrow", 1),
            (ROOT / "data/ft_kanzlei_comm_v2/bullinger_16c_de_train.arrow", 2),
            (ROOT / "data/ft_german_kanzlei_v1/dataset.arrow", 1),
            (ROOT / "data/ft_western_em_v3_synth/gwalther_synth.arrow", 1),
            (ROOT / "data/ft_western_em_v3_synth/bullinger_synth.arrow", 1),
            (ROOT / "data/ft_kanzlei_comm_v2/kanzlei_arcless_u_short_r_synth.arrow", 1),
            (ROOT / "data/ft_german_kanzlei_v2_synth/kanzlei_v1_synth.arrow", 1),
        ],
    },
    "swiss_19c": {
        "out_wsl": "~/kraken-models/swiss_19c_kurrent_simler_ppocrv6_ft_cand.safetensors",
        "epochs": 5,
        "batch_size": 24,
        "acc_grad": 1,
        "lr": 2.0e-4,
        "warmup": 100,
        "max_width": 1024,
        "arrows": [
            (ROOT / "data/ft_german_kurrent_v1/dataset.arrow", 2),
            (ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow", 2),
            (ROOT / "data/ft_german_kurrent_v2/dresden.arrow", 1),
            (ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", 1),
            (ROOT / "data/ft_german_kurrent_v2_synth/kurrent_synth.arrow", 1),
            (ROOT / "data/ft_wave10_dual_gpu/kurrent_v4_synth_v2.arrow", 1),
        ],
    },
}


def run_job(job_name: str, gpu: int, stage_root: str = "/tmp") -> dict[str, Any]:
    cfg = JOBS[job_name]
    t0 = time.perf_counter()
    expanded_arrows: list[Path] = []
    unique_arrows: list[Path] = []
    seen = set()
    for p, rep in cfg["arrows"]:
        if not p.exists():
            raise FileNotFoundError(f"Missing arrow shard: {p}")
        for _ in range(rep):
            expanded_arrows.append(p)
        if str(p) not in seen:
            seen.add(str(p))
            unique_arrows.append(p)

    work_dir = f"{stage_root}/ft_{job_name}_gpu{gpu}"
    pruned_wsl = f"{work_dir}/base_pruned.safetensors"

    # Stage unique arrows locally inside fast Linux FS (avoids Windows 9p I/O bottleneck during epochs)
    copy_cmds = [f"rm -rf {work_dir}", f"mkdir -p {work_dir}"]
    staged_map: dict[str, str] = {}
    for idx, a in enumerate(unique_arrows):
        dst = f"{work_dir}/tr_{idx:02d}_{a.name}"
        staged_map[str(a)] = dst
        copy_cmds.append(f"cp {win_to_wsl(a)!r} {dst!r}")

    print(f"[{job_name} | GPU {gpu}] Staging {len(unique_arrows)} unique arrow shards into {work_dir}...", flush=True)
    rc_s, out_s = run_wsl(" && ".join(copy_cmds), timeout=300)
    if rc_s != 0:
        raise RuntimeError(f"Staging failed ({job_name}): {out_s[-800:]}")

    print(f"[{job_name} | GPU {gpu}] Pre-pruning pp-ocrv6-medium codec cleanly in NFD...", flush=True)
    prune_info = prune_ppocrv6_to_arrows(
        base_model_wsl=BASE_MODEL,
        train_arrows=unique_arrows,
        out_pruned_wsl=pruned_wsl,
        extra_chars=EXTRA_CHARS,
    )
    print(f"[{job_name} | GPU {gpu}] Pruned codec: {prune_info}", flush=True)

    manifest_lines = [staged_map[str(a)] for a in expanded_arrows]
    out_wsl = cfg["out_wsl"]

    sh_body = "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"trap 'rm -rf {work_dir}' EXIT",
        f"{CUDA_ENV} CUDA_VISIBLE_DEVICES={gpu}",
        f"cat <<'EOF' > {work_dir}/train.txt",
        "\n".join(manifest_lines),
        "EOF",
        (
            f"{CUDA_KETOS} -d cuda:0 --precision bf16-mixed --workers 2 --threads 3 "
            f"train --arch ppocrv6 "
            f"-i {pruned_wsl} --resize union -u NFD -n "
            f"--base-dir L --max-width {cfg['max_width']} "
            f"-B {cfg['batch_size']} --accumulate-grad-batches {cfg['acc_grad']} "
            f"-r {cfg['lr']} --schedule cosine --warmup {cfg['warmup']} --cos-max {cfg['epochs']} "
            f"--epochs {cfg['epochs']} -q fixed -F 1.0 --no-augment "
            f"-f binary -t {work_dir}/train.txt -p 0.96 "
            f"-o {work_dir}/model"
        ),
        f"{CUDA_PY} - <<'PY'",
        "from pathlib import Path",
        "import os, re, shutil",
        "from kraken.models.convert import convert_models",
        f"d = Path({work_dir!r})",
        "md = d / 'model'",
        "search_dirs = [md, d] if md.exists() else [d]",
        "st_files = []",
        "for sd in search_dirs:",
        "    st_files.extend(sorted(sd.glob('best_*.safetensors')))",
        "if not st_files:",
        "    for sd in search_dirs:",
        "        st_files.extend(sorted(sd.glob('*.safetensors')))",
        "st_files = [p for p in st_files if p.name != 'base_pruned.safetensors']",
        "sel = None",
        "if st_files:",
        "    def _sc(p):",
        "        m = re.search(r'best_([0-9]+\\.[0-9]+)', p.name)",
        "        return float(m.group(1)) if m else -1.0",
        "    sel = max(st_files, key=_sc)",
        "else:",
        "    ckpts = []",
        "    for sd in search_dirs:",
        "        ckpts.extend(sorted(sd.glob('checkpoint_*.ckpt')))",
        "    if ckpts:",
        "        def _csc(p):",
        "            m = re.search(r'-([0-9]+\\.[0-9]+)\\.ckpt$', p.name)",
        "            return float(m.group(1)) if m else -1.0",
        "        best_ckpt = max(ckpts, key=_csc)",
        "        sel = d / 'converted_best.safetensors'",
        "        convert_models([str(best_ckpt)], str(sel), weights_format='safetensors')",
        "print('SELECTED_CKPT=' + (str(sel) if sel else ''))",
        "if sel is None or not Path(sel).exists(): raise SystemExit('No checkpoint produced!')",
        f"dst = Path(os.path.expanduser({out_wsl!r}))",
        "dst.parent.mkdir(parents=True, exist_ok=True)",
        "shutil.copy2(sel, dst)",
        "print('COPIED_BYTES=', dst.stat().st_size)",
        "PY",
        f"ls -lh {out_wsl}",
    ]) + "\n"

    sh_fp = LOG_DIR / f"_train_{job_name}_gpu{gpu}.sh"
    sh_fp.write_text(sh_body, encoding="utf-8", newline="\n")
    print(f"[{job_name} | GPU {gpu}] Starting ketos PP-OCRv6 training ({cfg['epochs']} epochs, B={cfg['batch_size']}, bf16-mixed)...", flush=True)

    log_fp = LOG_DIR / f"train_{job_name}_gpu{gpu}.log"
    with log_fp.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            ["wsl", "--", "bash", win_to_wsl(sh_fp)],
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=False,
        )
    el_m = (time.perf_counter() - t0) / 60.0
    tail = log_fp.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
    print(f"\n=== [{job_name} | GPU {gpu}] rc={proc.returncode} in {el_m:.2f}m ===", flush=True)
    for ln in tail:
        print("  " + ln, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Training {job_name} failed rc={proc.returncode}")
    summary = {
        "job": job_name,
        "gpu": gpu,
        "out_wsl": out_wsl,
        "elapsed_min": round(el_m, 2),
        "prune_info": prune_info,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (LOG_DIR / f"summary_{job_name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Zurich 16c & Swiss 19c PP-OCRv6 specialists")
    ap.add_argument("--job", choices=list(JOBS.keys()), required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--stage-root", default="/tmp", help="Fast Linux staging dir (/dev/shm or /tmp)")
    args = ap.parse_args()
    run_job(args.job, args.gpu, stage_root=args.stage_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
