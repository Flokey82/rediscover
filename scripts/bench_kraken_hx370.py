"""HX 370 (Ryzen AI 9 HX 370 / Radeon 890M gfx1150) Kraken Training Speed Benchmark.

Safely benchmarks CPU, WSL2 /dev/shm staging, batching (-B 1/4/8), hybrid-core
threading, 2-way parallel queue throughput, and optional ROCm GPU (cuda:0 via
ROCDXG) in an isolated scratch directory — NEVER overwriting production models.

Safe to run `--check-driver` or `--print-rocm-setup` at any time (Windows-only,
zero WSL2 calls). Actual benchmark runs automatically abort if another `ketos`
training job is already running in WSL2 (unless `--force` is passed).

Examples
--------
    # 1. Windows-only check of AMD Adrenalin driver + ROCm setup guide (safe during active training):
    .venv\\Scripts\\python.exe scripts\\bench_kraken_hx370.py --check-driver --print-rocm-setup

    # 2. Dry-run showing the exact benchmark commands that would execute:
    .venv\\Scripts\\python.exe scripts\\bench_kraken_hx370.py --dry-run

    # 3. Run CPU optimization suite after active overnight training finishes (~5-8 min):
    .venv\\Scripts\\python.exe scripts\\bench_kraken_hx370.py --profiles baseline_mntc_t16_b1 shm_t12_b1_f1 shm_t8_b4_f1 shm_t12_b8_f1 shm_parallel2_t5_b1

    # 4. Benchmark isolated ROCm GPU venv once installed:
    .venv\\Scripts\\python.exe scripts\\bench_kraken_hx370.py --profiles baseline_mntc_t16_b1 rocm_gpu_b8 rocm_gpu_b16
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path

DEFAULT_KRAKEN_VENV = "/home/frohrweck/kraken-venv"
DEFAULT_ROCM_VENV = "/home/frohrweck/kraken-rocm-venv"
DEFAULT_BASE_MODEL = "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel"
REPORT_JSON = Path("data/eval/hx370_bench_latest.json")
REPORT_MD = Path("data/eval/hx370_bench_latest.md")
MIN_ROCDXG_ADRENALIN = (26, 2, 2)


@dataclass
class BenchProfile:
    name: str
    description: str
    device: str = "cpu"
    precision: str = "bf16-mixed"
    threads: int = 12
    workers: int = 4
    batch_size: int = 1
    accum_grad: int = 8
    freq: float = 1.0
    use_shm: bool = True
    omp_bind: bool = True
    parallel_jobs: int = 1
    use_rocm_venv: bool = False


PROFILES: dict[str, BenchProfile] = {
    "baseline_mntc_t16_b1": BenchProfile(
        name="baseline_mntc_t16_b1",
        description="Current Section-13 baseline: /mnt/c, -d cpu, --threads 16, -B 1 (accum 8), -F 0.5",
        threads=16,
        batch_size=1,
        accum_grad=8,
        freq=0.5,
        use_shm=False,
        omp_bind=False,
    ),
    "shm_t12_b1_f1": BenchProfile(
        name="shm_t12_b1_f1",
        description="Linux RAM-disk (/dev/shm), 12 physical cores, OMP_PROC_BIND=close, -B 1, -F 1.0",
        threads=12,
        batch_size=1,
        accum_grad=8,
        freq=1.0,
        use_shm=True,
        omp_bind=True,
    ),
    "shm_t8_b4_f1": BenchProfile(
        name="shm_t8_b4_f1",
        description="/dev/shm, 8 threads, -B 4 (accum 2, eff batch 8), -F 1.0",
        threads=8,
        batch_size=4,
        accum_grad=2,
        freq=1.0,
        use_shm=True,
        omp_bind=True,
    ),
    "shm_t12_b4_f1": BenchProfile(
        name="shm_t12_b4_f1",
        description="/dev/shm, 12 threads, -B 4 (accum 2, eff batch 8), -F 1.0",
        threads=12,
        batch_size=4,
        accum_grad=2,
        freq=1.0,
        use_shm=True,
        omp_bind=True,
    ),
    "shm_t12_b8_f1": BenchProfile(
        name="shm_t12_b8_f1",
        description="/dev/shm, 12 threads, -B 8 (accum 1, eff batch 8), -F 1.0",
        threads=12,
        batch_size=8,
        accum_grad=1,
        freq=1.0,
        use_shm=True,
        omp_bind=True,
    ),
    "shm_parallel2_t5_b1": BenchProfile(
        name="shm_parallel2_t5_b1",
        description="2 concurrent jobs on /dev/shm (5 threads each, -B 1, -F 1.0; keeps CRD snappy)",
        threads=5,
        workers=2,
        batch_size=1,
        accum_grad=8,
        freq=1.0,
        use_shm=True,
        omp_bind=True,
        parallel_jobs=2,
    ),
    "rocm_gpu_b8": BenchProfile(
        name="rocm_gpu_b8",
        description="Radeon 890M ROCm GPU (cuda:0 via ROCDXG), /dev/shm, -B 8 (accum 1), bf16-mixed",
        device="cuda:0",
        precision="bf16-mixed",
        threads=6,
        workers=4,
        batch_size=8,
        accum_grad=1,
        freq=1.0,
        use_shm=True,
        omp_bind=True,
        use_rocm_venv=True,
    ),
    "rocm_gpu_b16": BenchProfile(
        name="rocm_gpu_b16",
        description="Radeon 890M ROCm GPU (cuda:0 via ROCDXG), /dev/shm, -B 16 (accum 1), bf16-mixed",
        device="cuda:0",
        precision="bf16-mixed",
        threads=6,
        workers=4,
        batch_size=16,
        accum_grad=1,
        freq=1.0,
        use_shm=True,
        omp_bind=True,
        use_rocm_venv=True,
    ),
}


def check_windows_amd_driver() -> dict[str, Any]:
    """Read AMD Radeon driver info from Windows registry (100% read-only, no WSL2)."""
    info: dict[str, Any] = {
        "driver_desc": None,
        "driver_version": None,
        "driver_date": None,
        "adrenalin_version": None,
        "rocdxg_ready": False,
    }
    if os.name != "nt":
        return info
    try:
        import winreg

        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            idx = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as k:
                        desc, _ = winreg.QueryValueEx(k, "DriverDesc")
                        if "AMD" not in str(desc) and "Radeon" not in str(desc):
                            continue
                        info["driver_desc"] = str(desc)
                        for reg_name, out_key in (
                            ("DriverVersion", "driver_version"),
                            ("DriverDate", "driver_date"),
                            ("RadeonSoftwareVersion", "adrenalin_version"),
                        ):
                            try:
                                val, _ = winreg.QueryValueEx(k, reg_name)
                                info[out_key] = str(val)
                            except OSError:
                                pass
                        break
                except OSError:
                    continue
    except Exception as exc:
        info["error"] = str(exc)

    ver_str = info.get("adrenalin_version") or ""
    nums = tuple(int(x) for x in re.findall(r"\d+", ver_str)[:3])
    if len(nums) >= 2:
        padded = nums + (0,) * (3 - len(nums))
        info["rocdxg_ready"] = padded >= MIN_ROCDXG_ADRENALIN
    return info


def print_rocm_setup_guide(rocm_venv: str = DEFAULT_ROCM_VENV) -> None:
    """Print reproducible isolated ROCm setup commands for Radeon 890M (gfx1150)."""
    print(
        f"""
===========================================================================
AMD Ryzen AI 9 HX 370 (Radeon 890M / gfx1150) — Isolated ROCm Setup Guide
===========================================================================
Keep your working CPU venv (~/kraken-venv) untouched and test ROCm inside a
separate venv ({rocm_venv}) once active training finishes.

Path A — WSL2 with AMD ROCDXG (VERIFIED on Debian 13 / WSL2 + Adrenalin 26.11.2)
---------------------------------------------------------------------------
Requires Windows Adrenalin >= 26.2.2 (yours is verified via --check-driver).
Tested & verified on Radeon 890M (gfx1150): 2.84x faster on 2D-Conv BLLA
segmentation (180.6 ms/page vs 513.3 ms/page CPU), while Zen 5 AVX-512 CPU
remains faster for sequential 1D BiLSTM HTR (58.5 vs 26.9-49.1 lines/s).

  1) Verify Windows GPU bridge is exposed inside WSL2:
       ls -la /dev/dxg

  2) Install AMD ROCm librocdxg v1.2.2 inside WSL2 (root):
       curl -fsSL -o /root/rocdxg-roct_1.2.2_amd64.deb \\
         https://github.com/ROCm/librocdxg/releases/download/v1.2.2/rocdxg-roct_1.2.2_amd64.deb
       dpkg -i /root/rocdxg-roct_1.2.2_amd64.deb && ldconfig

  3) Create isolated venv & install self-contained gfx1150 ROCm 7.13.0rc2 wheels
     (avoid 7.14.0a nightlies which hit GpuAgent::InitDma segfault on librocdxg v1.2.2)
     + Kraken/CoreMLTools with version constraints preserving ROCm PyTorch:
       python3 -m venv {rocm_venv}
       {rocm_venv}/bin/pip install --upgrade pip
       {rocm_venv}/bin/pip install --pre --index-url https://rocm.prereleases.amd.com/whl/gfx1150/ \\
         "rocm[libraries,devel]==7.13.0rc2" "torch==2.9.1+rocm7.13.0rc2" "torchvision==0.24.0+rocm7.13.0rc2"
       printf "torch==2.9.1+rocm7.13.0rc2\\ntorchvision==0.24.0+rocm7.13.0rc2\\ntriton==3.5.1+rocm7.13.0rc2\\n" > /tmp/rocm_c.txt
       {rocm_venv}/bin/pip install -c /tmp/rocm_c.txt kraken coremltools

  4) Always pass these 3 env vars when running on gfx1150 (MIOPEN_FIND_MODE=FAST
     is mandatory so MIOpen does not re-tune Conv2d kernels per variable image width):
       HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST \\
         {rocm_venv}/bin/python -c \\
         "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

Path B — Native Windows Python 3.12 (official AMD Windows ROCm wheels)
---------------------------------------------------------------------------
  python -m venv .venv-rocm
  .venv-rocm\\Scripts\\Activate.ps1
  pip install --no-cache-dir https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl
  pip install torch torchvision torchaudio --index-url https://repo.radeon.com/rocm/windows/
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
===========================================================================
"""
    )


def discover_default_arrow() -> Path | None:
    """Pick a modest existing .arrow dataset (~2k-6k lines) for fast 1-epoch timing."""
    preferred = [
        Path("data/ft_western_em_v1/dataset.arrow"),
        Path("data/ft_greek_papyrus_v1/dataset.arrow"),
        Path("data/ft_latin_med_v2/dataset.arrow"),
        Path("data/ft_syriac_codex_v3/serto_estrangelo.arrow"),
    ]
    for p in preferred:
        if p.exists():
            return p
    cands = sorted(Path("data").glob("ft_*/*.arrow"), key=lambda p: p.stat().st_size)
    return cands[0] if cands else None


def _wsl_ketos_running() -> bool:
    res = subprocess.run(
        ["wsl.exe", "--", "bash", "-lc", "pgrep -af 'ketos.*train' || true"],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip() and "pgrep" not in ln]
    return bool(lines)


def _wsl_path_exists(wsl_path: str) -> bool:
    res = subprocess.run(
        ["wsl.exe", "--", "bash", "-lc", f"test -e '{wsl_path}' && echo OK || true"],
        capture_output=True,
        text=True,
        check=False,
    )
    return "OK" in (res.stdout or "")


def _build_single_cmd(
    prof: BenchProfile,
    *,
    arrow_wsl: str,
    base_model_wsl: str,
    base_dir: str,
    epochs: int,
    venv_path: str,
    slot_idx: int,
    mntc_scratch_wsl: str,
) -> str:
    env_parts: list[str] = []
    if prof.omp_bind:
        env_parts.extend(
            [
                f"OMP_NUM_THREADS={prof.threads}",
                f"MKL_NUM_THREADS={prof.threads}",
                "OMP_PROC_BIND=close",
                "OMP_PLACES=cores",
            ]
        )
    if prof.device.startswith("cuda"):
        # MIOPEN_FIND_MODE=FAST prevents MIOpen from re-tuning Conv2d kernels on
        # every variable-width Kraken VGSL line batch (critical for gfx1150!).
        env_parts.extend(
            [
                "HSA_ENABLE_DXG_DETECTION=1",
                "HSA_TOOLS_DISABLE_REGISTER=1",
                "MIOPEN_FIND_MODE=FAST",
            ]
        )
    env_prefix = (" ".join(env_parts) + " ") if env_parts else ""

    run_root = f"/dev/shm/kraken_bench_{prof.name}_{slot_idx}" if prof.use_shm else f"{mntc_scratch_wsl}/{prof.name}_{slot_idx}"
    if prof.use_shm:
        prep = f"rm -rf '{run_root}' && mkdir -p '{run_root}' && cp '{arrow_wsl}' '{run_root}/bench.arrow'"
        arrow_arg = f"'{run_root}/bench.arrow'"
        cleanup = f"rm -rf '{run_root}'"
    else:
        prep = f"rm -rf '{run_root}' && mkdir -p '{run_root}'"
        arrow_arg = f"'{arrow_wsl}'"
        cleanup = f"rm -rf '{run_root}'"

    ketos_bin = f"{venv_path}/bin/ketos"
    train = (
        f"{env_prefix}{ketos_bin} -d {prof.device} --precision {prof.precision} "
        f"--threads {prof.threads} --workers {prof.workers} -s 42 "
        f"train -f binary -i '{base_model_wsl}' --resize union --base-dir {base_dir} "
        f"-B {prof.batch_size} --accumulate-grad-batches {prof.accum_grad} "
        f"-r 1.5e-4 --schedule cosine --cos-max {epochs} "
        f"-F {prof.freq} -q fixed -N {epochs} -o '{run_root}/model' {arrow_arg}"
    )
    return f"set -e; {prep}; trap \"{cleanup}\" EXIT; cd '{run_root}'; {train}"


def _parse_val_acc(output: str) -> float | None:
    matches = re.findall(r"val_accuracy['\"]?\s*[:=]\s*([0-9.]+)", output)
    if not matches:
        matches = re.findall(r"best_([0-9.]+)\.safetensors", output)
    return float(matches[-1]) if matches else None


def run_profile(
    prof: BenchProfile,
    *,
    arrow_wsl: str,
    base_model_wsl: str,
    base_dir: str,
    epochs: int,
    kraken_venv: str,
    rocm_venv: str,
    mntc_scratch_wsl: str,
    dry_run: bool,
) -> dict[str, Any]:
    venv_path = rocm_venv if prof.use_rocm_venv else kraken_venv
    cmds = [
        _build_single_cmd(
            prof,
            arrow_wsl=arrow_wsl,
            base_model_wsl=base_model_wsl,
            base_dir=base_dir,
            epochs=epochs,
            venv_path=venv_path,
            slot_idx=i,
            mntc_scratch_wsl=mntc_scratch_wsl,
        )
        for i in range(prof.parallel_jobs)
    ]

    if dry_run:
        print(f"\n[DRY-RUN] {prof.name} — {prof.description}")
        for idx, c in enumerate(cmds):
            print(f"  slot {idx}: {c}")
        return {"profile": prof.name, "status": "dry_run", "commands": cmds}

    if prof.use_rocm_venv and not _wsl_path_exists(f"{rocm_venv}/bin/ketos"):
        print(f"[SKIP] {prof.name}: {rocm_venv}/bin/ketos not found (run --print-rocm-setup).")
        return {"profile": prof.name, "status": "skipped_no_rocm_venv"}

    print(f"\n[RUN] {prof.name} ({prof.parallel_jobs} job(s)) — {prof.description}", flush=True)
    t0 = time.perf_counter()

    def _exec(cmd: str) -> tuple[int, str]:
        p = subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], capture_output=True, text=True)
        return p.returncode, (p.stdout or "") + "\n" + (p.stderr or "")

    outputs: list[str] = []
    codes: list[int] = []
    if prof.parallel_jobs == 1:
        rc, out = _exec(cmds[0])
        codes.append(rc)
        outputs.append(out)
    else:
        with ThreadPoolExecutor(max_workers=prof.parallel_jobs) as ex:
            for rc, out in ex.map(_exec, cmds):
                codes.append(rc)
                outputs.append(out)

    wall_s = time.perf_counter() - t0
    eff_per_model_s = wall_s / prof.parallel_jobs
    ok = all(c == 0 for c in codes)
    val_accs = [_parse_val_acc(o) for o in outputs]
    result = {
        "profile": prof.name,
        "description": prof.description,
        "config": asdict(prof),
        "status": "ok" if ok else "failed",
        "return_codes": codes,
        "wall_seconds": round(wall_s, 2),
        "effective_seconds_per_model": round(eff_per_model_s, 2),
        "val_accuracies": val_accs,
        "error_tail": "" if ok else outputs[0][-1200:],
    }
    print(
        f"[{'OK' if ok else 'FAIL'}] {prof.name}: wall={wall_s:.1f}s "
        f"(eff={eff_per_model_s:.1f}s/model) val_acc={val_accs}",
        flush=True,
    )
    return result


def write_reports(payload: dict[str, Any]) -> None:
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    results = payload.get("results", [])
    base_eff = next(
        (r["effective_seconds_per_model"] for r in results if r.get("profile") == "baseline_mntc_t16_b1" and r.get("status") == "ok"),
        None,
    )
    lines = [
        "# HX 370 Kraken Training Speed Benchmark",
        "",
        f"- **Timestamp (UTC):** {payload['timestamp_utc']}",
        f"- **Dataset:** `{payload['arrow']}`",
        f"- **Base Model:** `{payload['base_model']}`",
        f"- **Epochs:** `{payload['epochs']}`",
        f"- **AMD Driver:** `{payload['driver'].get('driver_desc')}` · Adrenalin `{payload['driver'].get('adrenalin_version')}` (ROCDXG ready: `{payload['driver'].get('rocdxg_ready')}`)",
        "",
        "| Profile | Status | Wall (s) | Eff. s / Model | Speedup vs Baseline | Val Acc | Notes |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for r in results:
        if r.get("status") == "ok":
            eff = r["effective_seconds_per_model"]
            spd = f"{base_eff / eff:.2f}x" if (base_eff and eff > 0) else "—"
            acc = ", ".join(f"{a:.4f}" for a in r.get("val_accuracies", []) if a is not None) or "—"
            lines.append(
                f"| `{r['profile']}` | OK | {r['wall_seconds']:.1f} | {eff:.1f} | {spd} | {acc} | {r.get('description', '')} |"
            )
        else:
            lines.append(f"| `{r['profile']}` | `{r.get('status')}` | — | — | — | — | {r.get('description', '')} |")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="HX 370 Kraken training speed benchmark (CPU /dev/shm, batching, parallel, ROCm).")
    parser.add_argument("--check-driver", action="store_true", help="Check Windows AMD driver version & ROCDXG readiness (safe during active training).")
    parser.add_argument("--print-rocm-setup", action="store_true", help="Print isolated Radeon 890M (gfx1150) ROCm setup guide (safe during active training).")
    parser.add_argument("--dry-run", action="store_true", help="Print benchmark commands without executing WSL2.")
    parser.add_argument("--force", action="store_true", help="Allow running even if another ketos training process is active in WSL2.")
    parser.add_argument("--arrow", type=Path, default=None, help="Path to an existing .arrow dataset (auto-detected if omitted).")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL, help="WSL path to base .mlmodel checkpoint.")
    parser.add_argument("--base-dir", choices=["L", "R"], default="L", help="Script direction (L or R).")
    parser.add_argument("--epochs", type=int, default=1, help="Epochs per benchmark run (default: 1).")
    parser.add_argument("--kraken-venv", type=str, default=DEFAULT_KRAKEN_VENV)
    parser.add_argument("--rocm-venv", type=str, default=DEFAULT_ROCM_VENV)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=list(PROFILES.keys()),
        default=["baseline_mntc_t16_b1", "shm_t12_b1_f1", "shm_t8_b4_f1", "shm_t12_b8_f1", "shm_parallel2_t5_b1", "rocm_gpu_b8"],
        help="Benchmark profiles to execute.",
    )
    args = parser.parse_args()

    driver = check_windows_amd_driver()
    if args.check_driver or (not args.print_rocm_setup and not args.dry_run):
        print(
            f"[Driver] {driver.get('driver_desc')} | Adrenalin {driver.get('adrenalin_version')} "
            f"(build {driver.get('driver_version')}, {driver.get('driver_date')}) | "
            f"WSL2 ROCDXG ready (>= 26.2.2): {driver.get('rocdxg_ready')}"
        )
    if args.print_rocm_setup:
        print_rocm_setup_guide(args.rocm_venv)
    if (args.check_driver or args.print_rocm_setup) and not args.dry_run and len(sys.argv) <= 3:
        return 0

    arrow = args.arrow or discover_default_arrow()
    if not arrow or not arrow.exists():
        print("ERROR: Could not find an existing .arrow dataset. Pass --arrow <path>.", file=sys.stderr)
        return 1

    if not args.dry_run and not args.force:
        if _wsl_ketos_running():
            print(
                "ABORTED: An active `ketos train` process is currently running in WSL2.\n"
                "Wait until active training finishes (or pass --force to override).",
                file=sys.stderr,
            )
            return 2

    arrow_wsl = windows_to_wsl_path(arrow.resolve())
    mntc_scratch = Path("data/eval/_hx370_bench_tmp")
    mntc_scratch_wsl = windows_to_wsl_path(mntc_scratch.resolve())

    results = []
    for pname in args.profiles:
        results.append(
            run_profile(
                PROFILES[pname],
                arrow_wsl=arrow_wsl,
                base_model_wsl=args.base_model,
                base_dir=args.base_dir,
                epochs=args.epochs,
                kraken_venv=args.kraken_venv,
                rocm_venv=args.rocm_venv,
                mntc_scratch_wsl=mntc_scratch_wsl,
                dry_run=args.dry_run,
            )
        )

    if not args.dry_run:
        merged_results = list(results)
        if REPORT_JSON.exists():
            try:
                prev = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
                if prev.get("arrow") == str(arrow) and prev.get("epochs") == args.epochs:
                    new_names = {r["profile"] for r in results}
                    kept = [r for r in prev.get("results", []) if r.get("profile") not in new_names]
                    merged_results = kept + list(results)
            except Exception:
                pass
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "arrow": str(arrow),
            "base_model": args.base_model,
            "epochs": args.epochs,
            "driver": driver,
            "results": merged_results,
        }
        write_reports(payload)
        print(f"\nSaved benchmark report -> {REPORT_MD} and {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
