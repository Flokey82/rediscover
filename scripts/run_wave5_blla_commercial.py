"""Train & Zero-Leakage A/B Evaluate Commercial-Safe `blla_wave5_commercial.mlmodel` (~24 min GPU).

Follows `docs/FINETUNING_RECIPE.md` Recipe C strictly:
  - Fresh from stock Kraken `blla.mlmodel` (`Apache-2.0`)
  - Exact 4-channel output head (`--resize fail`, NEVER `--resize union`)
  - Radeon 890M ROCm GPU (`~/kraken-rocm-venv`, `-d cuda:0 --precision bf16-mixed`, `TORCH_COMPILE_DISABLE=1`)
  - Exports `~/kraken-models/blla_wave5_commercial_cand.mlmodel` (never overwrites existing models)
  - Runs 3-pack zero-leakage A/B evaluation vs stock `blla.mlmodel` AND `blla_wave4_archival.mlmodel`
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_wave4_blla_ab import PACKS, _run_batch
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.eval_matrix import score_prediction_vs_gt

DATA_DIR = ROOT / "data/ft_blla_wave5_commercial"
OUT_JSON = ROOT / "data/eval/wave5_blla_commercial_ab.json"
OUT_MD = ROOT / "data/eval/wave5_blla_commercial_ab.md"
CAND_WSL = "/home/frohrweck/kraken-models/blla_wave5_commercial_cand.mlmodel"
WAVE4_WSL = "/home/frohrweck/kraken-models/blla_wave4_archival.mlmodel"


def _run_wsl_train(epochs: int, lr: float, use_full: bool) -> float:
    train_list = "train_list.txt" if use_full else "train_wave5_180.txt"
    val_list = "val_list.txt" if use_full else "val_wave5_30.txt"
    wsl_data = windows_to_wsl_path(DATA_DIR)
    work_dir = "/tmp/blla_wave5_comm_run"

    sh_path = DATA_DIR / "run_segtrain_wsl.sh"
    sh_code = f"""#!/usr/bin/env bash
set -euo pipefail
export HSA_ENABLE_DXG_DETECTION=1
export HSA_TOOLS_DISABLE_REGISTER=1
export MIOPEN_FIND_MODE=FAST
export TORCH_COMPILE_DISABLE=1

rm -rf "{work_dir}"
mkdir -p "{work_dir}"
trap 'rm -rf "{work_dir}"' EXIT

BLLA_BASE="$(/home/frohrweck/kraken-rocm-venv/bin/python -c 'import kraken, pathlib; print(pathlib.Path(kraken.__file__).parent / "blla.mlmodel")')"
echo "[BLLA Wave 5 Commercial] Base: $BLLA_BASE"
echo "[BLLA Wave 5 Commercial] Data: {wsl_data} ({train_list} / {val_list})"

cd "{wsl_data}"
/home/frohrweck/kraken-rocm-venv/bin/ketos -d cuda:0 --precision bf16-mixed --threads 4 --workers 2 -s 42 \\
  segtrain -f page -i "$BLLA_BASE" --resize fail \\
  -r {lr} --schedule cosine --cos-max {epochs} \\
  -q fixed -N {epochs} -F 1.0 \\
  -o "{work_dir}/blla_w5_comm" \\
  -t "{train_list}" -e "{val_list}"

BEST_CKPT="$(find "{work_dir}" -type f \( -name "best_*.safetensors" -o -name "best_*.mlmodel" -o -name "*_best*" \) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
if [ -z "$BEST_CKPT" ]; then
  BEST_CKPT="$(find "{work_dir}" -type f \( -name "*.safetensors" -o -name "*.mlmodel" \) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
fi
if [ -z "$BEST_CKPT" ]; then
  echo "[ERROR] No exported checkpoint found under {work_dir}:"
  find "{work_dir}" -maxdepth 3 -ls || true
  exit 2
fi
echo "[BLLA Wave 5 Commercial] Exporting $BEST_CKPT -> {CAND_WSL}"
if [[ "$BEST_CKPT" == *.mlmodel ]]; then
  cp -f "$BEST_CKPT" "{CAND_WSL}"
else
  /home/frohrweck/kraken-rocm-venv/bin/ketos convert -o "{CAND_WSL}" --weights-format coreml "$BEST_CKPT"
fi
ls -lh "{CAND_WSL}"
"""
    sh_path.write_text(sh_code.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    wsl_sh = windows_to_wsl_path(sh_path)
    t0 = time.perf_counter()
    proc = subprocess.run(["wsl", "-e", "bash", wsl_sh], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"BLLA Wave 5 training failed (rc={proc.returncode})")
    return time.perf_counter() - t0


def _evaluate_ab() -> dict:
    report: dict = {"candidate": CAND_WSL, "packs": {}}
    md_lines = [
        "# Wave 5 Commercial-Safe BLLA (`blla_wave5_commercial`, `CC-BY-4.0`) — Zero-Leakage A/B Scorecard",
        "",
        "| Eval Pack | N | Stock `blla` tri_f1 | Wave 4 NC `blla` tri_f1 | **Wave 5 Comm `blla` tri_f1** | Δ vs Stock | GT Hits (Stock → W5 Comm) | W / L / T vs Stock |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pack in PACKS:
        pid = pack["pack_id"]
        mf = json.loads((ROOT / pack["manifest"]).read_text(encoding="utf-8"))
        raw_items = mf.get("items", mf) if isinstance(mf, dict) else mf
        items = []
        gt_map = {}
        for it in raw_items:
            iid = str(it.get("item_id") or it.get("id") or Path(it["image_path"]).stem)
            img_p = ROOT / it["image_path"] if not Path(it["image_path"]).is_absolute() else Path(it["image_path"])
            items.append({"item_id": iid, "wsl_img": windows_to_wsl_path(img_p)})
            gt_map[iid] = str(it.get("gt_text") or it.get("ground_truth") or "")

        print(f"\n[A/B Eval] {pid} (N={len(items)})...")
        res_stock = _run_batch("STOCK", pack["rec_model"], pack["text_direction"], items)
        res_w4 = _run_batch(WAVE4_WSL, pack["rec_model"], pack["text_direction"], items)
        res_w5 = _run_batch(CAND_WSL, pack["rec_model"], pack["text_direction"], items)

        def _agg(res_map: dict) -> tuple[float, float, int, dict[str, float]]:
            tf1s, cers, hits = [], [], 0
            per_item: dict[str, float] = {}
            for iid, gt in gt_map.items():
                pred = (res_map.get(iid) or {}).get("text", "")
                sc = score_prediction_vs_gt(pred, gt, script=pack["script"])
                tf1 = float(sc.get("trigram_f1", 0.0))
                tf1s.append(tf1)
                cers.append(float(sc.get("skeleton_cer", 1.0)))
                hits += int(sc.get("exact_gt_word_hits", 0))
                per_item[iid] = tf1
            n = max(1, len(tf1s))
            return sum(tf1s) / n, sum(cers) / n, hits, per_item

        st_f1, st_cer, st_hits, st_pi = _agg(res_stock)
        w4_f1, w4_cer, w4_hits, _ = _agg(res_w4)
        w5_f1, w5_cer, w5_hits, w5_pi = _agg(res_w5)

        wins = sum(1 for k in st_pi if w5_pi[k] > st_pi[k] + 0.005)
        losses = sum(1 for k in st_pi if w5_pi[k] < st_pi[k] - 0.005)
        ties = len(st_pi) - wins - losses

        report["packs"][pid] = {
            "n": len(items),
            "stock": {"tri_f1": round(st_f1, 4), "skel_cer": round(st_cer, 4), "gt_hits": st_hits},
            "wave4_nc": {"tri_f1": round(w4_f1, 4), "skel_cer": round(w4_cer, 4), "gt_hits": w4_hits},
            "wave5_comm": {"tri_f1": round(w5_f1, 4), "skel_cer": round(w5_cer, 4), "gt_hits": w5_hits},
            "delta_vs_stock": round(w5_f1 - st_f1, 4),
            "wlt_vs_stock": f"{wins}W/{losses}L/{ties}T",
        }
        md_lines.append(
            f"| `{pid}` | {len(items)} | {st_f1:.4f} | {w4_f1:.4f} | **{w5_f1:.4f}** | "
            f"{w5_f1 - st_f1:+.4f} | {st_hits} → {w5_hits} | `{wins}W/{losses}L/{ties}T` |"
        )
        print(f"  Stock={st_f1:.4f} | Wave4-NC={w4_f1:.4f} | Wave5-Comm={w5_f1:.4f} ({w5_f1-st_f1:+.4f}, {wins}W/{losses}L/{ties}T)")

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved scorecard: {OUT_MD}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--full", action="store_true", help="Train on all ~350 pages instead of the fast 180-page split")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    if not args.eval_only:
        if not args.skip_build or not (DATA_DIR / "train_wave5_180.txt").exists():
            proc = subprocess.run([sys.executable, str(ROOT / "scripts/build_wave5_blla_commercial.py")], check=False)
            if proc.returncode != 0:
                return proc.returncode
        elapsed = _run_wsl_train(epochs=args.epochs, lr=args.lr, use_full=args.full)
        print(f"[BLLA Wave 5 Commercial] Training finished in {elapsed / 60:.1f} min")

    _evaluate_ab()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
