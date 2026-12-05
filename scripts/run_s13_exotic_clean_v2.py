"""Section 13 Overnight Clean Expansion for Exotic Specialists (Ethiopic v2, Sanskrit v2, Coptic Base-Model A/B).

Strictly obeys:
  - Fresh-from-original-base training on full combined clean dataset (zero chaining!)
  - Evaluates apples-to-apples on the exact frozen Section 12 zero-leakage line test sets (`test_18th`+`test_rand`,
    `M00635`, `SCAM-A`) using Kraken line recognition inside WSL2
  - Non-destructive candidate export + `.pre_s13.bak` backup + safe promotion gate (only promotes if CER improves!)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path

EXOTIC_SCORECARD = Path("data/eval/section13_exotic_scorecard.json")


def run_wsl(cmd: str) -> str:
    print(f"[WSL] {cmd[:240]}{'...' if len(cmd) > 240 else ''}", flush=True)
    res = subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout[-1200:], flush=True)
    return res.stdout


def compile_dir_to_arrow(page_dir: Path, out_arrow: Path) -> None:
    if out_arrow.exists() and out_arrow.stat().st_size > 100_000:
        print(f"[Arrow] Reusing {out_arrow} ({out_arrow.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    xmls = sorted(page_dir.glob("*.xml"))
    list_fp = out_arrow.with_suffix(".xmls.txt")
    list_fp.write_text("\n".join(windows_to_wsl_path(p.resolve()) for p in xmls) + "\n", encoding="utf-8")
    run_wsl(
        f"set -e; rm -f '{windows_to_wsl_path(out_arrow.resolve())}' && "
        f"/home/frohrweck/kraken-venv/bin/ketos -v --workers 4 compile -f page "
        f"-o '{windows_to_wsl_path(out_arrow.resolve())}' -F '{windows_to_wsl_path(list_fp.resolve())}'"
    )


def eval_line_cer_wsl(model_wsl: str, test_imgs_dir: Path, test_gts_dir: Path, *, max_lines: int = 200) -> dict[str, Any]:
    """Run exact character-error-rate evaluation on a directory of paired line images + `.gt.txt` files inside WSL2."""
    py_code = r"""
import json, pathlib, sys
from PIL import Image
from kraken import rpred
from kraken.containers import BBoxLine, BaselineLine, Segmentation
from kraken.lib import models

model_path, img_dir, gt_dir, max_n = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
net = models.load_any(model_path)
seg_type = getattr(net, "seg_type", "baselines") or "baselines"

def edit_dist(a: str, b: str) -> int:
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]

gts = sorted(gt_dir.glob("*.gt.txt"))[:max_n]
imgs = {p.stem: p for p in img_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif"}}
tot_ed, tot_len, exact, n = 0, 0, 0, 0
for gp in gts:
    stem = gp.name[:-7] if gp.name.endswith(".gt.txt") else gp.stem
    ip = imgs.get(stem)
    if not ip: continue
    gt = gp.read_text(encoding="utf-8", errors="ignore").strip()
    if not gt: continue
    im = Image.open(ip).convert("RGB")
    w, h = im.size
    if seg_type == "bbox":
        seg = Segmentation(
            type="bbox",
            imagename=str(ip),
            text_direction="horizontal-lr",
            script_detection=False,
            lines=[BBoxLine(id="l0", bbox=(0, 0, w, h))],
        )
    else:
        yb = int(round(0.75 * h))
        seg = Segmentation(
            type="baselines",
            imagename=str(ip),
            text_direction="horizontal-lr",
            script_detection=False,
            lines=[BaselineLine(id="l0", baseline=[[4, yb], [max(5, w - 4), yb]], boundary=[[2, 2], [max(3, w - 2), 2], [max(3, w - 2), max(3, h - 2)], [2, max(3, h - 2)]])],
        )
    rec = next(rpred.rpred(net, im, seg))
    pred = (rec.prediction or "").strip()
    ed = edit_dist(pred, gt)
    tot_ed += ed
    tot_len += len(gt)
    if pred == gt: exact += 1
    n += 1
cer = (tot_ed / max(1, tot_len))
print("JSON_RESULT:" + json.dumps({"n": n, "cer": round(cer, 4), "exact": exact, "exact_rate": round(exact / max(1, n), 4)}))
"""
    helper = Path("data/eval/_wsl_line_cer_eval.py")
    helper.write_text(py_code, encoding="utf-8")
    out = run_wsl(
        f"/home/frohrweck/kraken-venv/bin/python '{windows_to_wsl_path(helper.resolve())}' "
        f"'{model_wsl}' '{windows_to_wsl_path(test_imgs_dir.resolve())}' '{windows_to_wsl_path(test_gts_dir.resolve())}' {max_lines}"
    )
    for ln in out.splitlines():
        if ln.startswith("JSON_RESULT:"):
            return json.loads(ln[len("JSON_RESULT:"):])
    raise RuntimeError(f"Missing JSON_RESULT in output: {out[-400:]}")


def run_ethiopic_v2(sc: dict[str, Any], *, force_retrain: bool = False) -> None:
    print("\n=== EXOTIC JOB 1: ethiopic_geez_ft v2 (15k HHD lines, fresh from CATMuS 1.6) ===", flush=True)
    wdir = Path("data/ft_ethiopic_geez_v2")
    arrow = wdir / "dataset_15k.arrow"
    compile_dir_to_arrow(wdir / "train_page", arrow)
    tag = "ft_ethiopic_v2"
    existing = sorted((wdir / tag).glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime) if (wdir / tag).exists() else []
    tmin = 0.0
    if existing and not force_retrain:
        best = existing[-1]
        print(f"[Train] Reusing existing checkpoint {best.name}", flush=True)
    else:
        t0 = time.perf_counter()
        run_wsl(
            f"set -e; cd '{windows_to_wsl_path(wdir.resolve())}' && rm -rf '{tag}' && "
            f"/home/frohrweck/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads 16 --workers 4 -s 42 "
            f"train -f binary -i /home/frohrweck/kraken-models/catmus-medieval-1.6.0.mlmodel --resize new --base-dir L "
            f"-B 1 --accumulate-grad-batches 8 -r 2e-4 --schedule cosine --cos-max 6 -F 0.5 -q fixed -N 6 "
            f"-o '{tag}' '{windows_to_wsl_path(arrow.resolve())}'"
        )
        tmin = (time.perf_counter() - t0) / 60.0
        best = sorted((wdir / tag).glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)[-1]
    cand = "/home/frohrweck/kraken-models/ethiopic_geez_ft_s13_cand.mlmodel"
    prod = "/home/frohrweck/kraken-models/ethiopic_geez_ft.mlmodel"
    run_wsl(f"set -e; rm -f '{cand}' && /home/frohrweck/kraken-venv/bin/ketos convert -o '{cand}' --weights-format coreml '{windows_to_wsl_path(best.resolve())}'")

    root = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test")
    b18 = eval_line_cer_wsl(prod, root / "test_18th/image_18th", root / "test_18th/gt_18th", max_lines=150)
    c18 = eval_line_cer_wsl(cand, root / "test_18th/image_18th", root / "test_18th/gt_18th", max_lines=150)
    br = eval_line_cer_wsl(prod, root / "test_rand/image_rand", root / "test_rand/gt_rand", max_lines=150)
    cr = eval_line_cer_wsl(cand, root / "test_rand/image_rand", root / "test_rand/gt_rand", max_lines=150)
    promote = (c18["cer"] < b18["cer"]) and (cr["cer"] <= br["cer"] + 0.01)
    if promote:
        run_wsl(f"set -e; cp -n '{prod}' '{prod}.pre_s13.bak'; cp -f '{cand}' '{prod}'")
    sc["ethiopic_v2"] = {
        "train_min": round(tmin, 1),
        "checkpoint": best.name,
        "test_18th": {"base": b18, "cand": c18},
        "test_rand": {"base": br, "cand": cr},
        "verdict": "PROMOTED" if promote else "HELD_AS_CANDIDATE",
    }
    EXOTIC_SCORECARD.write_text(json.dumps(sc, indent=2), encoding="utf-8")


def run_sanskrit_v2(sc: dict[str, Any], *, force_retrain: bool = False) -> None:
    print("\n=== EXOTIC JOB 2: sanskrit_devanagari_ft v2 (8.5k multi-MS pothi lines, fresh from CATMuS 1.6) ===", flush=True)
    wdir = Path("data/ft_sanskrit_devanagari_v2")
    arrow = wdir / "dataset_8k5.arrow"
    compile_dir_to_arrow(wdir / "train_page", arrow)
    tag = "ft_sanskrit_v2"
    existing = sorted((wdir / tag).glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime) if (wdir / tag).exists() else []
    tmin = 0.0
    if existing and not force_retrain:
        best = existing[-1]
        print(f"[Train] Reusing existing checkpoint {best.name}", flush=True)
    else:
        t0 = time.perf_counter()
        run_wsl(
            f"set -e; cd '{windows_to_wsl_path(wdir.resolve())}' && rm -rf '{tag}' && "
            f"/home/frohrweck/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads 16 --workers 4 -s 42 "
            f"train -f binary -i /home/frohrweck/kraken-models/catmus-medieval-1.6.0.mlmodel --resize new --base-dir L "
            f"-B 1 --accumulate-grad-batches 8 -r 2e-4 --schedule cosine --cos-max 6 -F 0.5 -q fixed -N 6 "
            f"-o '{tag}' '{windows_to_wsl_path(arrow.resolve())}'"
        )
        tmin = (time.perf_counter() - t0) / 60.0
        best = sorted((wdir / tag).glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)[-1]
    cand = "/home/frohrweck/kraken-models/sanskrit_devanagari_ft_s13_cand.mlmodel"
    prod = "/home/frohrweck/kraken-models/sanskrit_devanagari_ft.mlmodel"
    run_wsl(f"set -e; rm -f '{cand}' && /home/frohrweck/kraken-venv/bin/ketos convert -o '{cand}' --weights-format coreml '{windows_to_wsl_path(best.resolve())}'")

    tdir = Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test")
    b = eval_line_cer_wsl(prod, tdir, tdir, max_lines=200)
    c = eval_line_cer_wsl(cand, tdir, tdir, max_lines=200)
    promote = c["cer"] < b["cer"]
    if promote:
        run_wsl(f"set -e; cp -n '{prod}' '{prod}.pre_s13.bak'; cp -f '{cand}' '{prod}'")
    sc["sanskrit_v2"] = {
        "train_min": round(tmin, 1),
        "checkpoint": best.name,
        "test_M00635": {"base": b, "cand": c},
        "verdict": "PROMOTED" if promote else "HELD_AS_CANDIDATE",
    }
    EXOTIC_SCORECARD.write_text(json.dumps(sc, indent=2), encoding="utf-8")


def run_coptic_base_ab(sc: dict[str, Any], *, force_retrain: bool = False) -> None:
    print("\n=== EXOTIC JOB 3: coptic_codex_ft Base-Model A/B (Cyr02full_best Uncial vs greek_minuscule_s9-12_NFC) ===", flush=True)
    wdir = Path("data/corpora_htr/exotic_htr_gt/coptic_scam/train_v2")
    tr_manifest = wdir / "train_arrow.txt"
    ev_manifest = wdir / "eval_arrow.txt"
    if not tr_manifest.exists() or not ev_manifest.exists():
        raise FileNotFoundError(f"Missing Coptic arrow manifest(s) in {wdir}")

    # `ketos train -t/-e` require text manifest files listing one arrow path per line (NOT raw .arrow files!)
    tr_arg = f"-t '{windows_to_wsl_path(tr_manifest.resolve())}'"
    ev_arg = f"-e '{windows_to_wsl_path(ev_manifest.resolve())}'"

    tag = "coptic_cyr02_base_ab"
    out_w = Path("data/ft_coptic_cyr02_ab")
    out_w.mkdir(parents=True, exist_ok=True)
    existing = sorted((out_w / tag).glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime) if (out_w / tag).exists() else []
    tmin = 0.0
    if existing and not force_retrain:
        best = existing[-1]
        print(f"[Train] Reusing existing checkpoint {best.name}", flush=True)
    else:
        t0 = time.perf_counter()
        run_wsl(
            f"set -e; cd '{windows_to_wsl_path(out_w.resolve())}' && rm -rf '{tag}' && "
            f"/home/frohrweck/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads 16 --workers 4 -s 42 "
            f"train -f binary -i /home/frohrweck/kraken-models/slavonic_cyrillic.mlmodel --resize new --base-dir L "
            f"-B 1 --accumulate-grad-batches 8 -r 2e-4 --schedule cosine --cos-max 10 -F 0.5 -q fixed -N 10 "
            f"{tr_arg} {ev_arg} -o '{tag}'"
        )
        tmin = (time.perf_counter() - t0) / 60.0
        best = sorted((out_w / tag).glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)[-1]
    cand = "/home/frohrweck/kraken-models/coptic_codex_ft_cyr02_cand.mlmodel"
    prod = "/home/frohrweck/kraken-models/coptic_codex_ft.mlmodel"
    run_wsl(f"set -e; rm -f '{cand}' && /home/frohrweck/kraken-venv/bin/ketos convert -o '{cand}' --weights-format coreml '{windows_to_wsl_path(best.resolve())}'")

    tdir = Path("data/corpora_htr/exotic_htr_gt/coptic_scam/lines/test")
    b = eval_line_cer_wsl(prod, tdir, tdir, max_lines=300)
    c = eval_line_cer_wsl(cand, tdir, tdir, max_lines=300)
    promote = c["cer"] < b["cer"] - 0.005
    if promote:
        run_wsl(f"set -e; cp -n '{prod}' '{prod}.pre_s13.bak'; cp -f '{cand}' '{prod}'")
    sc["coptic_cyr02_base_ab"] = {
        "train_min": round(tmin, 1),
        "checkpoint": best.name,
        "test_SCAM_A": {"greek_base_prod": b, "cyr02_uncial_cand": c},
        "verdict": "PROMOTED" if promote else "KEPT_GREEK_BASE",
    }
    EXOTIC_SCORECARD.write_text(json.dumps(sc, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", choices=["ethiopic_v2", "sanskrit_v2", "coptic_base_ab"], required=True)
    ap.add_argument("--force-retrain", action="store_true")
    a = ap.parse_args()
    sc = json.loads(EXOTIC_SCORECARD.read_text(encoding="utf-8")) if EXOTIC_SCORECARD.exists() else {}
    for j in a.jobs:
        try:
            if j == "ethiopic_v2":
                run_ethiopic_v2(sc, force_retrain=a.force_retrain)
            elif j == "sanskrit_v2":
                run_sanskrit_v2(sc, force_retrain=a.force_retrain)
            elif j == "coptic_base_ab":
                run_coptic_base_ab(sc, force_retrain=a.force_retrain)
        except Exception as exc:
            print(f"[ERR {j}] {exc}", flush=True)
            sc[j] = {"verdict": f"ERROR: {exc}"}
            EXOTIC_SCORECARD.write_text(json.dumps(sc, indent=2), encoding="utf-8")
