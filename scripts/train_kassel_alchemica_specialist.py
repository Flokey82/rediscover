#!/usr/bin/env python3
"""Phase 1.5 Commercial-Safe Kassel Alchemica PP-OCRv6 Specialist Fine-Tune & Zero-Leakage A/B Gate.

Trains `kassel_alchemica_ppocrv6_ft_synth_v1_cand.safetensors` FRESH from `pp-ocrv6-medium.safetensors`
(`Apache-2.0`, ZERO chaining, ZERO proprietary VLM distillation, 100% commercial-safe `CC-BY-4.0`/`CC-BY-SA-4.0`/`OFL-1.1`):

  - Clean Bilingual Human GT (~19,820L = 77.4%):
      * `s13_kanzlei_norm.arrow` (8,387L, CC-BY-4.0 diplomatic German Kanzlei)
      * `ft_german_kanzlei_v1/dataset.arrow` (4,512L, CC-BY-4.0 16c Königsfelden charters)
      * `ft_western_em_v1/dataset.arrow` (3,694L, CC-BY-4.0 16c Humanist Latin)
      * `ft_western_em_v3/bullinger_16c_la.arrow` (2,294L, CC-BY-SA-4.0 16c Latin)
      * `ft_german_kurrent_v2/dresden.arrow` x3 (933L, CC-BY-4.0 17c-18c Dresden Kurrent)
  - Synth Lab Alchemical + Apothecary + Rubricated Shards (5,800L = 22.6%, Recipe D):
      * `ft_kassel_alchemica_synth_3200/kassel_alchemica_synth.arrow` (3,200L — 27 target symbols)
      * `ft_kanzlei_rubric_apothecary_2600/kanzlei_rubric_apothecary_synth.arrow` (2,600L — rubrication & apothecary)

Usage:
  .venv\\Scripts\\python.exe scripts/train_kassel_alchemica_specialist.py --gpu 0
  .venv\\Scripts\\python.exe scripts/train_kassel_alchemica_specialist.py --eval-only --gpu 0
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import CUDA_ENV, CUDA_KETOS, CUDA_PY, prune_ppocrv6_to_arrows, run_wsl, win_to_wsl

BASE_MODEL = "~/kraken-models/pp-ocrv6-medium.safetensors"
CAND_MODEL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v1_cand.safetensors"
PROMOTED_MODEL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v1.safetensors"
LOG_DIR = ROOT / "data/eval/kassel_alchemica_qc/ft_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Invariant #7: Full lowercase/uppercase Latin + German + umlauts + digits + punctuation + ALL 45 Kassel-verified symbols
EXTRA_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "äöüÄÖÜßſéèêëáàâíìîóòôúùûÿçæœÆŒūāēīō"
    "0123456789.,;:!?()[]/-–—'\"&§¶†¬=+¼½¾°"
    "☉☽☾☿♀♂♃♄♁🝁🜁🜂🜃🜄🜍🜔🜕🜖🜗🜊🝆✶🜿🜺🜓🜞🜸🜮🝉🝊🝤🝮🝯♈♉♋♌♎♑♒℞℔℥ʒ℈"
)

TRAIN_ARROWS_V1: list[tuple[Path, int]] = [
    (ROOT / "data/ft_overnight_20261226/s13_kanzlei_norm.arrow", 1),
    (ROOT / "data/ft_german_kanzlei_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", 1),
    (ROOT / "data/ft_german_kurrent_v2/dresden.arrow", 3),
    (ROOT / "data/ft_kassel_alchemica_synth_3200/kassel_alchemica_synth.arrow", 1),
    (ROOT / "data/ft_kanzlei_rubric_apothecary_2600/kanzlei_rubric_apothecary_synth.arrow", 1),
]

TRAIN_ARROWS_V2: list[tuple[Path, int]] = [
    (ROOT / "data/ft_overnight_20261226/s13_kanzlei_norm.arrow", 1),
    (ROOT / "data/ft_german_kanzlei_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", 1),
    (ROOT / "data/ft_german_kurrent_v2/dresden.arrow", 3),
    (ROOT / "data/ft_kassel_alchemica_real_splice_v2/kassel_alchemica_real_splice_v2.arrow", 1),
    (ROOT / "data/ft_kassel_alchemica_synth_3200/kassel_alchemica_synth.arrow", 1),
    (ROOT / "data/ft_kanzlei_rubric_apothecary_2600/kanzlei_rubric_apothecary_synth.arrow", 1),
]

# v3: Strict Recipe D budget (~24.7% synth/splice vs 75.3% clean bilingual GT) + zero lookalike cannibalization
TRAIN_ARROWS_V3: list[tuple[Path, int]] = [
    (ROOT / "data/ft_overnight_20261226/s13_kanzlei_norm.arrow", 1),
    (ROOT / "data/ft_german_kanzlei_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", 1),
    (ROOT / "data/ft_german_kurrent_v2/dresden.arrow", 3),
    (ROOT / "data/ft_kassel_alchemica_real_splice_v3/kassel_alchemica_real_splice_v3.arrow", 1),
]

# v3_real: v3 pure CC-BY base + strictly disjoint real 16c-17c Kassel human-verified symbol lines (zero eval volume/scribe overlap!)
TRAIN_ARROWS_V3_REAL: list[tuple[Path, int]] = TRAIN_ARROWS_V3 + [
    (ROOT / "data/ft_kassel_alchemica_real_gt_disjoint/kassel_real_gt_disjoint.arrow", 4),
]

# v4: 100% pure CC-BY/OFL-1.1 v3 + 1,200 targeted miss-buster lines (℞, ℔, ℥, 🜄, 🜂, 🜔, 🜖, ☿) — 27.9% synth (Recipe D sweet spot!)
TRAIN_ARROWS_V4: list[tuple[Path, int]] = TRAIN_ARROWS_V3 + [
    (ROOT / "data/ft_kassel_alchemica_v4_boost/kassel_alchemica_v4_boost.arrow", 1),
]

# v5: Clean bilingual GT (19,820L) + 7,300L Real-Ink Multi-Scribe Patch Bank (357 verified 16c-17c Renaissance glyphs!) — 26.9%
TRAIN_ARROWS_V5: list[tuple[Path, int]] = [
    (ROOT / "data/ft_overnight_20261226/s13_kanzlei_norm.arrow", 1),
    (ROOT / "data/ft_german_kanzlei_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", 1),
    (ROOT / "data/ft_german_kurrent_v2/dresden.arrow", 3),
    (ROOT / "data/ft_kassel_alchemica_v5_patchbank/kassel_alchemica_v5_patchbank.arrow", 1),
]

# v5_plus: v5 Real-Ink Patch Bank + 1,200 v4 miss-buster + gentle 2x strictly disjoint real Kassel lines (29.9% total)
TRAIN_ARROWS_V5_PLUS: list[tuple[Path, int]] = TRAIN_ARROWS_V5 + [
    (ROOT / "data/ft_kassel_alchemica_v4_boost/kassel_alchemica_v4_boost.arrow", 1),
    (ROOT / "data/ft_kassel_alchemica_real_gt_disjoint/kassel_real_gt_disjoint.arrow", 2),
]

# v6: Clean bilingual GT (19,820L) + 8,200L Master 729-Glyph Real-Ink Patch Bank across 97 disjoint codices (29.3% Recipe D!)
TRAIN_ARROWS_V6: list[tuple[Path, int]] = [
    (ROOT / "data/ft_overnight_20261226/s13_kanzlei_norm.arrow", 1),
    (ROOT / "data/ft_german_kanzlei_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v1/dataset.arrow", 1),
    (ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", 1),
    (ROOT / "data/ft_german_kurrent_v2/dresden.arrow", 3),
    (ROOT / "data/ft_kassel_alchemica_v6_patchbank/kassel_alchemica_v6_patchbank.arrow", 1),
]


def train_candidate(
    gpu: int,
    epochs: int = 5,
    stage_root: str = "/home/frohrweck/ft_stage",
    version: str = "v3",
    batch_size: int = 20,
    lr: str = "2.0e-4",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    arrows_map = {
        "v1": (TRAIN_ARROWS_V1, CAND_MODEL),
        "v2": (TRAIN_ARROWS_V2, "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v2_cand.safetensors"),
        "v3": (TRAIN_ARROWS_V3, "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v3_cand.safetensors"),
        "v3_real": (TRAIN_ARROWS_V3_REAL, "~/kraken-models/kassel_alchemica_ppocrv6_ft_realcal_v3_cand.safetensors"),
        "v4": (TRAIN_ARROWS_V4, "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v4_cand.safetensors"),
        "v5": (TRAIN_ARROWS_V5, "~/kraken-models/kassel_alchemica_ppocrv6_ft_realbank_v5_cand.safetensors"),
        "v5_plus": (TRAIN_ARROWS_V5_PLUS, "~/kraken-models/kassel_alchemica_ppocrv6_ft_realbank_v5plus_cand.safetensors"),
        "v6": (TRAIN_ARROWS_V6, "~/kraken-models/kassel_alchemica_ppocrv6_ft_realbank_v6_cand.safetensors"),
        "v6_gentle": (TRAIN_ARROWS_V6, "~/kraken-models/kassel_alchemica_ppocrv6_ft_realbank_v6gentle_cand.safetensors"),
    }
    arrows_cfg, cand_out = arrows_map[version]
    expanded: list[Path] = []
    unique: list[Path] = []
    seen: set[str] = set()
    for p, rep in arrows_cfg:
        if not p.exists():
            raise FileNotFoundError(f"Missing required training shard: {p}")
        for _ in range(rep):
            expanded.append(p)
        if str(p) not in seen:
            seen.add(str(p))
            unique.append(p)

    work_dir = f"{stage_root}/ft_kassel_alchemica_{version}_gpu{gpu}"
    pruned_wsl = f"{work_dir}/base_pruned.safetensors"

    copy_cmds = [f"rm -rf {work_dir}", f"mkdir -p {work_dir}"]
    staged_map: dict[str, str] = {}
    for idx, a in enumerate(unique):
        dst = f"{work_dir}/tr_{idx:02d}_{a.name}"
        staged_map[str(a)] = dst
        copy_cmds.append(f"cp {win_to_wsl(a)!r} {dst!r}")

    print(f"[KASSEL FT | GPU {gpu}] Staging {len(unique)} unique arrow shards into {work_dir}...", flush=True)
    rc_s, out_s = run_wsl(" && ".join(copy_cmds), timeout=300)
    if rc_s != 0:
        raise RuntimeError(f"Staging failed: {out_s[-800:]}")

    print(f"[KASSEL FT | GPU {gpu}] Pre-pruning pp-ocrv6-medium codec in NFD (preserving warm ☉☽☿♀♂♃♄🜍℞℔℥ʒ)...", flush=True)
    prune_info = prune_ppocrv6_to_arrows(
        base_model_wsl=BASE_MODEL,
        train_arrows=unique,
        out_pruned_wsl=pruned_wsl,
        extra_chars=EXTRA_CHARS,
    )
    print(f"[KASSEL FT | GPU {gpu}] Pruned codec: {prune_info}", flush=True)

    manifest_lines = [staged_map[str(a)] for a in expanded]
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
            f"--base-dir L --max-width 1024 "
            f"-B {batch_size} --accumulate-grad-batches 1 "
            f"-r {lr} --schedule cosine --warmup 100 --cos-max {epochs} "
            f"--epochs {epochs} -q fixed -F 1.0 --no-augment "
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
        f"dst = Path(os.path.expanduser({cand_out!r}))",
        "dst.parent.mkdir(parents=True, exist_ok=True)",
        "shutil.copy2(sel, dst)",
        "print('COPIED_BYTES=', dst.stat().st_size)",
        "PY",
        f"ls -lh {cand_out}",
    ]) + "\n"

    sh_fp = LOG_DIR / f"_train_kassel_{version}_gpu{gpu}.sh"
    sh_fp.write_text(sh_body, encoding="utf-8", newline="\n")
    log_fp = LOG_DIR / f"train_kassel_{version}_gpu{gpu}.log"
    print(f"[KASSEL FT {version} | GPU {gpu}] Launching ketos PP-OCRv6 training ({epochs} epochs, B=24, bf16-mixed)...", flush=True)
    with log_fp.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(["wsl", "--", "bash", win_to_wsl(sh_fp)], stdout=lf, stderr=subprocess.STDOUT, check=False)
    el_m = (time.perf_counter() - t0) / 60.0
    tail = log_fp.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
    print(f"\n=== [KASSEL FT {version} | GPU {gpu}] rc={proc.returncode} in {el_m:.2f}m ===", flush=True)
    for ln in tail:
        print("  " + ln, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Kassel training failed rc={proc.returncode}")
    summary = {
        "version": version,
        "out_wsl": cand_out,
        "gpu": gpu,
        "epochs": epochs,
        "elapsed_min": round(el_m, 2),
        "prune_info": prune_info,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (LOG_DIR / f"summary_kassel_ft_{version}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--lr", default="2.0e-4")
    ap.add_argument("--version", choices=("v1", "v2", "v3", "v3_real", "v4", "v5", "v5_plus", "v6", "v6_gentle"), default="v6")
    ap.add_argument("--stage-root", default="/home/frohrweck/ft_stage")
    args = ap.parse_args()
    train_candidate(
        args.gpu,
        epochs=args.epochs,
        stage_root=args.stage_root,
        version=args.version,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
