"""Overnight Commercial-Safe 1D-BiLSTM Retrain Orchestrator (`frohrweck/rediscover-models`).

Trains strictly commercial-safe (`CC-BY-4.0` / `CC-BY-SA-4.0`) specialist checkpoints fresh
from original foundation bases using ONLY verified commercial-safe `.arrow` datasets —
dropping the single small NC-image sub-corpus that pushed each legacy specialist to `-nc`:

  1. `european_vernacular_em_commercial_ft` (`CC-BY-4.0`):
       McCATMuS V1 (`CC-BY-4.0`) + CREMMA-17 + CREMMA-18 (`CC-BY-4.0`) [drops EpiSearch]
  2. `syriac_codex_commercial_ft` (`CC-BY-4.0`):
       Sophro Mhiro (`CC-BY-4.0`) + ÖNB Syr. 1 + St. Mark's 36 (`CC-BY-4.0`) [drops Alqosh 65]
  3. `greek_byz_ren_commercial_ft` (`CC-BY-SA-4.0`):
       PTA Greek (`CC-BY-SA-4.0`) + Palatine + EPARCHOS + Stavronikita (`CC-BY-4.0`) [drops BnF 1360]
  4. `arabic_commercial_ft` (`CC-BY-4.0`):
       Muharaf base (`CC-BY-4.0`) + RASAM (`Apache-2.0`, x2) + Agapet (`CC-BY-4.0`) [drops Muharaf PageXML & PGP]
  5. `sanskrit_devanagari_ccby_ft` (`CC-BY-4.0`, optional when Heidelberg arrow is compiled):
       CATMuS 1.6 (`CC-BY-4.0`) + himalaya-ai (`Apache-2.0`) + Heidelberg UB Devanagari (`CC-BY-4.0`)

Follows `docs/FINETUNING_RECIPE.md` Recipe A:
  - Runs 2 independent CPU jobs in parallel (`shm_parallel2_t5_b1`: 5 threads × 2 jobs = 10 threads,
    leaving 14 logical threads free for Chrome Remote Desktop!)
  - Stages `.arrow` files in `/dev/shm` with guaranteed `trap 'rm -rf ...' EXIT` cleanup
  - Saves `*_cand.mlmodel` without overwriting any existing NC or production checkpoints
  - Enforces `validate_hf_release_target(COMMERCIAL_SAFE_HF_REPO, ...)` BEFORE training
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.datasets.registry import (
    COMMERCIAL_SAFE_HF_REPO,
    compute_effective_model_license,
    validate_hf_release_target,
)


@dataclass(frozen=True)
class CommercialRetrainJob:
    job_id: str
    out_filename: str
    base_model_wsl: str
    base_license: str
    registry_datasets: tuple[str, ...]
    extra_licenses: tuple[str, ...]
    arrows: tuple[tuple[Path, int], ...]  # (windows_arrow_path, repeat_factor)
    resize_mode: str = "union"  # "union" same-script | "new" cross-script
    base_dir: str = "L"  # "L" or "R"
    epochs: int = 6
    lr: float = 1.5e-4
    acc_grad: int = 8
    eval_packs: tuple[str, ...] = ()
    eval_script: str = "latin"


HEIDELBERG_ARROW = ROOT / "data/ft_sanskrit_heidelberg_ccby/heidelberg_deva_clean.arrow"

JOBS: tuple[CommercialRetrainJob, ...] = (
    CommercialRetrainJob(
        job_id="european_vernacular_comm",
        out_filename="european_vernacular_em_commercial_ft_cand.mlmodel",
        base_model_wsl="/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        base_license="CC-BY-4.0",
        registry_datasets=("s13_french_cremma17", "s13_french_cremma18"),
        extra_licenses=(),
        arrows=(
            (ROOT / "data/ft_european_vernacular_em_v1/cremma17_clean.arrow", 1),
            (ROOT / "data/ft_european_vernacular_em_v1/cremma18_clean.arrow", 1),
        ),
        resize_mode="union",
        base_dir="L",
        epochs=6,
        lr=1.5e-4,
        acc_grad=8,
        eval_packs=("s13_eval_french_cremma18",),
        eval_script="latin",
    ),
    CommercialRetrainJob(
        job_id="syriac_codex_comm",
        out_filename="syriac_codex_commercial_ft_cand.mlmodel",
        base_model_wsl="/home/frohrweck/kraken-models/syriac_sophro_mhiro.mlmodel",
        base_license="CC-BY-4.0",
        registry_datasets=("syriac_onb_syr1", "syriac_stmarks_36_12c"),
        extra_licenses=(),
        arrows=((ROOT / "data/ft_syriac_codex_v2/dataset.arrow", 1),),
        resize_mode="union",
        base_dir="R",
        epochs=6,
        lr=1.5e-4,
        acc_grad=8,
        eval_packs=("gold24_syriac_serto_estrangelo",),
        eval_script="syriac",
    ),
    CommercialRetrainJob(
        job_id="greek_byz_ren_comm",
        out_filename="greek_byz_ren_commercial_ft_cand.mlmodel",
        base_model_wsl="/home/frohrweck/kraken-models/greek_minuscule_s9-12_NFC.mlmodel",
        base_license="CC-BY-SA-4.0",
        registry_datasets=(
            "greek_palatine_anthology_10c",
            "greek_eparchos_16c",
            "greek_stavronikita_14c",
            "greek_stavronikita_15c",
            "greek_stavronikita_79_16c",
        ),
        extra_licenses=(),
        arrows=((ROOT / "data/ft_greek_byz_ren_commercial_v2/dataset.arrow", 1),),
        resize_mode="union",
        base_dir="L",
        epochs=6,
        lr=1.5e-4,
        acc_grad=8,
        eval_packs=("gold12_greek_byz_ren", "s13_eval_greek_palatine_10c"),
        eval_script="greek",
    ),
    CommercialRetrainJob(
        job_id="arabic_comm",
        out_filename="arabic_commercial_ft_cand.mlmodel",
        base_model_wsl="/home/frohrweck/kraken-models/muharaf_rec_best.mlmodel",
        base_license="CC-BY-4.0",
        registry_datasets=("arabic_rasam2_extra", "s13_arabic_agapet"),
        extra_licenses=(),
        arrows=(
            (ROOT / "data/ft_arabic_doc_v4/rasam.arrow", 2),
            (ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow", 1),
        ),
        resize_mode="union",
        base_dir="R",
        epochs=6,
        lr=1.5e-4,
        acc_grad=8,
        eval_packs=("s13_eval_arabic_agapet", "gold20_arabic_regional"),
        eval_script="arabic",
    ),
    CommercialRetrainJob(
        job_id="sanskrit_ccby",
        out_filename="sanskrit_devanagari_ccby_ft_cand.mlmodel",
        base_model_wsl="/home/frohrweck/kraken-models/catmus-medieval-1.6.0.mlmodel",
        base_license="CC-BY-4.0",
        registry_datasets=("s13_sanskrit_himalaya", "htru_sanskrit_heidelberg_deva"),
        extra_licenses=(),
        arrows=(
            (ROOT / "data/ft_sanskrit_devanagari_apache_v1/himalaya_train_clean.arrow", 1),
            (HEIDELBERG_ARROW, 1),
        ),
        resize_mode="new",
        base_dir="L",
        epochs=10,
        lr=2.5e-4,
        acc_grad=8,
        eval_packs=(),
        eval_script="devanagari",
    ),
)


def audit_jobs(selected_jobs: list[CommercialRetrainJob]) -> list[dict[str, Any]]:
    rows = []
    for job in selected_jobs:
        audit = compute_effective_model_license(
            job.base_license,
            job.registry_datasets,
            extra_licenses=job.extra_licenses,
        )
        ok, msg = validate_hf_release_target(COMMERCIAL_SAFE_HF_REPO, audit)
        missing_arrows = [str(p) for p, _ in job.arrows if not p.exists()]
        rows.append(
            {
                "job": job,
                "audit": audit,
                "license_ok": ok,
                "license_msg": msg,
                "missing_arrows": missing_arrows,
            }
        )
    return rows


def _run_one_job(job: CommercialRetrainJob, log_dir: Path) -> dict[str, Any]:
    shm_dir = f"/dev/shm/rediscover_comm_{job.job_id}"
    out_wsl = f"/home/frohrweck/kraken-models/{job.out_filename}"
    sh_path = log_dir / f"run_{job.job_id}.sh"
    log_path = log_dir / f"{job.job_id}.log"

    cp_lines = []
    train_args = []
    for idx, (ap, rep) in enumerate(job.arrows):
        wsl_src = windows_to_wsl_path(ap)
        dst_name = f"shard_{idx}_{ap.name}"
        cp_lines.append(f'cp -f "{wsl_src}" "{shm_dir}/{dst_name}"')
        for _ in range(max(1, rep)):
            train_args.append(f'"{shm_dir}/{dst_name}"')

    sh_code = f"""#!/usr/bin/env bash
set -euo pipefail
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_NUM_THREADS=5
export MKL_NUM_THREADS=5

rm -rf "{shm_dir}"
mkdir -p "{shm_dir}"
trap 'rm -rf "{shm_dir}"' EXIT

{chr(10).join(cp_lines)}

/home/frohrweck/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads 5 --workers 2 -s 42 \\
  train -f binary \\
  -i "{job.base_model_wsl}" \\
  --resize {job.resize_mode} \\
  --base-dir {job.base_dir} \\
  -B 1 --accumulate-grad-batches {job.acc_grad} \\
  -r {job.lr} --schedule cosine --cos-max {job.epochs} \\
  -F 1.0 -q fixed -N {job.epochs} \\
  -o "{shm_dir}/{job.job_id}" \\
  {" ".join(train_args)}

BEST_CKPT="$(find "{shm_dir}" -type f \\( -name "best_*.safetensors" -o -name "best_*.mlmodel" -o -name "*_best*" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
if [ -z "$BEST_CKPT" ]; then
  BEST_CKPT="$(find "{shm_dir}" -type f \\( -name "*.safetensors" -o -name "*.mlmodel" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
fi
if [ -z "$BEST_CKPT" ]; then
  echo "[ERROR] No exported checkpoint found under {shm_dir}:"
  find "{shm_dir}" -maxdepth 3 -ls || true
  exit 2
fi
echo "[DONE] Exporting $BEST_CKPT -> {out_wsl}"
rm -f "{out_wsl}"
if [[ "$BEST_CKPT" == *.mlmodel ]]; then
  cp -f "$BEST_CKPT" "{out_wsl}"
else
  /home/frohrweck/kraken-venv/bin/ketos convert -o "{out_wsl}" --weights-format coreml "$BEST_CKPT"
fi
ls -lh "{out_wsl}"
"""
    sh_path.write_text(sh_code.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    wsl_sh = windows_to_wsl_path(sh_path)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(["wsl", "-e", "bash", wsl_sh], stdout=lf, stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter() - t0
    return {
        "job_id": job.job_id,
        "out_model_wsl": out_wsl,
        "returncode": proc.returncode,
        "elapsed_min": round(elapsed / 60.0, 2),
        "log_path": str(log_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Overnight commercial-safe 1D-BiLSTM retrain orchestrator.")
    ap.add_argument("--dry-run", action="store_true", help="Audit licenses and arrow paths without training")
    ap.add_argument("--jobs", type=str, default="", help="Comma-separated subset of job_ids (default: all ready)")
    ap.add_argument("--parallel", type=int, default=2, help="Max parallel CPU jobs (default 2 = 10 threads, CRD-safe)")
    args = ap.parse_args()

    wanted = {s.strip() for s in args.jobs.split(",") if s.strip()} if args.jobs else None
    selected = [j for j in JOBS if wanted is None or j.job_id in wanted]
    rows = audit_jobs(selected)

    print(f"=== Overnight Commercial-Safe Retrain Audit ({len(rows)} jobs) ===")
    runnable: list[CommercialRetrainJob] = []
    for r in rows:
        j: CommercialRetrainJob = r["job"]
        au = r["audit"]
        miss = r["missing_arrows"]
        status = "READY" if (r["license_ok"] and not miss) else ("BLOCKED_LIC" if not r["license_ok"] else "MISSING_ARROW")
        print(
            f"  [{status:13s}] {j.job_id:28s} -> {j.out_filename:46s} | "
            f"eff={au['effective_license']:12s} | epochs={j.epochs} | arrows={len(j.arrows)}"
        )
        if not r["license_ok"]:
            print(f"                 LICENSE BLOCK: {r['license_msg']}")
            return 2
        if miss:
            print(f"                 MISSING: {miss}")
        else:
            runnable.append(j)

    if args.dry_run:
        print(f"\n[DRY-RUN OK] {len(runnable)}/{len(rows)} commercial-safe jobs ready to run.")
        return 0

    log_dir = ROOT / "data/eval/overnight_commercial_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results = []
    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(2, args.parallel))) as ex:
        futs = {ex.submit(_run_one_job, j, log_dir): j for j in runnable}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"[FINISHED] {res['job_id']:28s} | rc={res['returncode']} | "
                f"{res['elapsed_min']:.1f} min | log={res['log_path']}"
            )

    out_json = ROOT / "data/eval/overnight_commercial_retrains_summary.json"
    merged_results = list(results)
    if args.jobs and out_json.exists():
        try:
            prev = json.loads(out_json.read_text(encoding="utf-8")).get("results", [])
            new_by_id = {r["job_id"]: r for r in results}
            merged_results = [new_by_id.get(r["job_id"], r) for r in prev]
            prev_ids = {r["job_id"] for r in prev}
            for r in results:
                if r["job_id"] not in prev_ids:
                    merged_results.append(r)
        except Exception:
            pass
    summary = {
        "total_elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "results": merged_results,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if all(r["returncode"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
