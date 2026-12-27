"""Master Orchestrator for Frontier Commercial-Safe Specialists (Tracks A-D).

Follows `docs/FINETUNING_RECIPE.md` strictly:
  - GPU Stage (uncontested Radeon 890M ROCm `16-mixed`, warm-head pruned codecs):
      * Track B: `hebrew_commercial_ppocrv6_ft_cand.safetensors` (`Apache-2.0`, CC0-1.0 Vilna Rashi/Square + Tanakh + Bialik + Real Handwriting)
      * Track D: `greek_papyrus_commercial_ppocrv6_ft_cand.safetensors` (`CC-BY-4.0`, Zenon x4 + Palatine 10c + EPARCHOS — zero NC papyri!)
  - CPU Stage (uncontested Zen 5 AVX-512 `bf16-mixed`, `/dev/shm` staged, 1D-BiLSTM per Lesson #15 for scripts absent from `pp-ocrv6-medium`):
      * Track A: `tibetan_pecha_ccby_ft_cand.mlmodel` (`CC-BY-4.0`, 12,000 Uchen+Betsug+Drutsa lines, `--resize new` from CATMuS 1.6)
      * Track C: `coptic_commercial_ft_cand.mlmodel` (`CC-BY-SA-4.0`, BL Or. 6801 PDM x CopticScriptorium CC-BY-SA-4.0, `--resize union` from PTA Greek)

Outputs full zero-leakage scorecards to `data/eval/frontier_specialists_ab.json` & `.md`.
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

from wave6_ppocrv6_engine import (
    eval_lines_ppocrv6_rocm,
    eval_pack_ppocrv6_rocm,
    train_ppocrv6,
)

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
LOG_DIR = ROOT / "data/eval/frontier_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "data/eval/frontier_specialists_ab.json"
OUT_MD = ROOT / "data/eval/frontier_specialists_ab.md"


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _train_bilstm_cpu_shm(
    *,
    tag: str,
    base_model_wsl: str,
    train_arrows: list[Path],
    val_arrow: Path,
    out_mlmodel_wsl: str,
    resize_mode: str = "new",
    base_dir: str = "L",
    epochs: int = 8,
    lr: float = 2.5e-4,
    acc_grad: int = 8,
    threads: int = 5,
) -> dict[str, Any]:
    """Train 1D-BiLSTM on Zen 5 CPU in `/dev/shm` with guaranteed cleanup & CoreML export."""
    t0 = time.perf_counter()
    shm = f"/dev/shm/ft_{tag}"
    copy_lines = [f"rm -rf {shm}", f"mkdir -p {shm}"]
    tr_paths = []
    for i, ap in enumerate(train_arrows):
        dst = f"{shm}/tr_{i:02d}_{ap.name}"
        copy_lines.append(f"cp '{_win_to_wsl(ap)}' '{dst}'")
        tr_paths.append(dst)
    val_dst = f"{shm}/val_{val_arrow.name}"
    copy_lines.append(f"cp '{_win_to_wsl(val_arrow)}' '{val_dst}'")

    sh_path = LOG_DIR / f"_run_{tag}.sh"
    sh_body = f"""#!/usr/bin/env bash
set -euo pipefail
trap 'rm -rf {shm}' EXIT
{chr(10).join(copy_lines)}
printf '%s\\n' {' '.join(repr(p) for p in tr_paths)} > {shm}/train.txt
printf '%s\\n' {repr(val_dst)} > {shm}/val.txt

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_NUM_THREADS={threads}
export MKL_NUM_THREADS={threads}
export TORCH_COMPILE_DISABLE=1

~/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads {threads} --workers 2 -s 42 \\
  train -f binary \\
  -i {base_model_wsl} --resize {resize_mode} --base-dir {base_dir} \\
  -B 1 --accumulate-grad-batches {acc_grad} \\
  -r {lr} --schedule cosine --cos-max {epochs} \\
  -F 1.0 -q fixed -N {epochs} \\
  -t {shm}/train.txt -e {shm}/val.txt \\
  -o {shm}/model

~/kraken-venv/bin/python3 - <<'PY'
import os, re, shutil
from pathlib import Path
from kraken.models.convert import convert_models

d = Path({shm!r})
st = sorted(d.rglob('*best*.safetensors'))
if st:
    sel = st[-1]
else:
    ckpts = sorted(d.rglob('*.ckpt'))
    def _sc(p):
        m = re.search(r'-([0-9]+\\.[0-9]+)\\.ckpt$', p.name)
        return float(m.group(1)) if m else -1.0
    sel = max(ckpts, key=_sc)
print('SELECTED_CKPT=' + str(sel))
dst = Path(os.path.expanduser({out_mlmodel_wsl!r}))
dst.parent.mkdir(parents=True, exist_ok=True)
convert_models([str(sel)], str(dst), weights_format='coreml')
print('EXPORTED_BYTES=', dst.stat().st_size)
PY
"""
    sh_path.write_text(sh_body.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    r = subprocess.run(["wsl", "-e", "bash", _win_to_wsl(sh_path)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_txt = r.stdout + "\n" + r.stderr
    (LOG_DIR / f"{tag}.log").write_text(log_txt, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"BiLSTM train {tag} failed (rc={r.returncode}):\n{log_txt[-1800:]}")
    elapsed = round((time.perf_counter() - t0) / 60.0, 2)
    sel_line = next((ln.split("=", 1)[1].strip() for ln in log_txt.splitlines() if ln.startswith("SELECTED_CKPT=")), "")
    return {"tag": tag, "device": f"cpu_bf16_t{threads}", "elapsed_min": elapsed, "epochs": epochs, "selected_ckpt": sel_line, "out_model": out_mlmodel_wsl}


def _eval_arrow_bilstm(model_wsl: str, arrow_path: Path, max_lines: int = 300) -> dict[str, Any]:
    """Evaluate a Kraken `.mlmodel` cleanly on a Kraken binary `.arrow` eval shard (e.g. SCAM-A)."""
    py = f"""
import io, json, os, time, unicodedata
import pyarrow as pa, pyarrow.ipc as ipc
from PIL import Image
from kraken import rpred
from kraken.containers import Segmentation, BaselineLine
from kraken.lib import models

def lev(a, b):
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0]*len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j]+1, curr[j-1]+1, prev[j-1] + (ca != cb))
        prev = curr
    return prev[-1]

def skel(s):
    s = unicodedata.normalize('NFD', s).lower()
    return ''.join(c for c in s if (0x2C80 <= ord(c) <= 0x2CE3) or (0x03E2 <= ord(c) <= 0x03EF))

m = models.load_any(os.path.expanduser({model_wsl!r}))
with pa.memory_map({_win_to_wsl(arrow_path)!r}, 'r') as src:
    tbl = ipc.open_file(src).read_all()
n = min({max_lines}, len(tbl))
tot_c, err_c, tot_s, err_s, exact = 0, 0, 0, 0, 0
t0 = time.perf_counter()
for i in range(n):
    row = tbl['lines'][i].as_py()
    gt = (row.get('text') or '').strip()
    im = Image.open(io.BytesIO(row['im'])).convert('RGB')
    w, h = im.size
    seg = Segmentation(type='baselines', imagename='x', text_direction='horizontal-lr', script_detection=False,
                       lines=[BaselineLine(id='l0', baseline=[(0, int(h*0.78)), (w-1, int(h*0.78))], boundary=[(0,0),(w-1,0),(w-1,h-1),(0,h-1)])])
    recs = list(rpred.rpred(m, im, seg))
    pred = recs[0].prediction.strip() if recs else ''
    err_c += lev(pred, gt); tot_c += max(1, len(gt))
    ps, gs = skel(pred), skel(gt)
    err_s += lev(ps, gs); tot_s += max(1, len(gs))
    if ps == gs: exact += 1
dt = time.perf_counter() - t0
print('ARROW_EVAL=' + json.dumps({{'model': {model_wsl!r}, 'n_lines': n, 'cer_pct': round(100*err_c/max(1,tot_c), 2), 'skel_cer_pct': round(100*err_s/max(1,tot_s), 2), 'exact_pct': round(100*exact/max(1,n), 1), 'sec_total': round(dt, 2)}}))
"""
    r = subprocess.run(["wsl", "-e", "bash", "-lc", f"~/kraken-venv/bin/python3 - <<'PY'\n{py}\nPY"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Arrow eval failed:\n{r.stdout}\n{r.stderr}")
    for ln in reversed(r.stdout.splitlines()):
        if ln.startswith("ARROW_EVAL="):
            return json.loads(ln.split("=", 1)[1])
    raise RuntimeError("Missing ARROW_EVAL output")


def run_hebrew_commercial() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[FRONTIER TRACK B] COMMERCIAL-SAFE HISTORICAL HEBREW (Apache-2.0, ROCm GPU)\n" + "=" * 72, flush=True)
    d = ROOT / "data/ft_hebrew_commercial_v2"
    cand = "~/kraken-models/hebrew_commercial_ppocrv6_ft_cand.safetensors"
    tr = train_ppocrv6(
        tag="frontier_hebrew_commercial",
        base_model_wsl=BASE_PPOCRV6,
        train_arrows=[d / "hebrew_comm_train.arrow"],
        eval_arrow=d / "hebrew_comm_val.arrow",
        out_safetensors_wsl=cand,
        base_dir="R",
        device="rocm_fp16",
        max_width=1024,
        batch_size=16,
        acc_grad=1,
        epochs=4,
        lr=2.0e-4,
        warmup=80,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    print(f"  Trained Hebrew Commercial in {tr['elapsed_min']} min | best_val_acc={tr['best_val_acc']}", flush=True)
    ev_v_0 = eval_lines_ppocrv6_rocm(model_wsl=BASE_PPOCRV6, lines_dir=d / "test_vilna_rashi", rtl=True, max_lines=250)
    ev_v_c = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_vilna_rashi", rtl=True, max_lines=250)
    ev_h_0 = eval_lines_ppocrv6_rocm(model_wsl=BASE_PPOCRV6, lines_dir=d / "test_handwriting_cc0", rtl=True, max_lines=200)
    ev_h_c = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_handwriting_cc0", rtl=True, max_lines=200)
    ev_b_0 = eval_pack_ppocrv6_rocm(model_wsl=BASE_PPOCRV6, pack_name="gold19_hebrew_biblia_codex", script="hebrew", rtl=True)
    ev_b_c = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name="gold19_hebrew_biblia_codex", script="hebrew", rtl=True)
    print(
        f"  Vilna Rashi/Sq (N={ev_v_c['n_lines']}): 0-shot={ev_v_0['cer_pct']}% -> CAND={ev_v_c['cer_pct']}% ({ev_v_c['exact_pct']}% exact)\n"
        f"  Real HW CC0 (N={ev_h_c['n_lines']}):    0-shot={ev_h_0['cer_pct']}% -> CAND={ev_h_c['cer_pct']}% ({ev_h_c['exact_pct']}% exact)\n"
        f"  Zero-Shot BiblIA Codex:   0-shot tri_f1={ev_b_0['tri_f1']} -> CAND tri_f1={ev_b_c['tri_f1']}",
        flush=True,
    )
    return {
        "license": "Apache-2.0",
        "train": tr,
        "vilna_0shot": ev_v_0,
        "vilna_cand": ev_v_c,
        "hw_0shot": ev_h_0,
        "hw_cand": ev_h_c,
        "biblia_0shot": {k: v for k, v in ev_b_0.items() if k != "per_item"},
        "biblia_cand": {k: v for k, v in ev_b_c.items() if k != "per_item"},
    }


def run_greek_papyrus_commercial() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[FRONTIER TRACK D] COMMERCIAL-SAFE GREEK PAPYRUS PP-OCRv6 (CC-BY-4.0, ROCm GPU)\n" + "=" * 72, flush=True)
    zenon_arrow = ROOT / "data/ft_greek_papyrus_v1/dataset.arrow"
    comm_greek_arrow = ROOT / "data/ft_greek_byz_ren_commercial_v2/dataset.arrow"
    cand = "~/kraken-models/greek_papyrus_commercial_ppocrv6_ft_cand.safetensors"
    # Upsample CC-BY-4.0 Zenon Papyri x8 alongside 1x CC-BY-4.0 Palatine/EPARCHOS/Stavronikita for papyrus + archaic Greek breadth!
    tr = train_ppocrv6(
        tag="frontier_greek_papyrus_comm",
        base_model_wsl=BASE_PPOCRV6,
        train_arrows=[zenon_arrow] * 8 + [comm_greek_arrow],
        eval_arrow=None,
        out_safetensors_wsl=cand,
        base_dir="L",
        device="rocm_fp16",
        max_width=1024,
        batch_size=16,
        acc_grad=1,
        epochs=4,
        lr=2.0e-4,
        warmup=80,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    print(f"  Trained Greek Papyrus Commercial in {tr['elapsed_min']} min | best_val_acc={tr['best_val_acc']}", flush=True)
    ev_p2_v1 = eval_pack_ppocrv6_rocm(model_wsl="~/kraken-models/greek_papyrus_ft.mlmodel", pack_name="p2_greek_papyri_byz", script="greek", rtl=False, use_gpu_rec=False)
    ev_p2_0 = eval_pack_ppocrv6_rocm(model_wsl=BASE_PPOCRV6, pack_name="p2_greek_papyri_byz", script="greek", rtl=False)
    ev_p2_c = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name="p2_greek_papyri_byz", script="greek", rtl=False)
    ev_hd_v1 = eval_pack_ppocrv6_rocm(model_wsl="~/kraken-models/greek_papyrus_ft.mlmodel", pack_name="s13_eval_greek_papyrus_helldate", script="greek", rtl=False, use_gpu_rec=False)
    ev_hd_c = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name="s13_eval_greek_papyrus_helldate", script="greek", rtl=False)
    print(
        f"  p2_greek_papyri_byz:  v1 BiLSTM={ev_p2_v1['tri_f1']} (CER {ev_p2_v1['cer']*100:.1f}%) | 0-shot={ev_p2_0['tri_f1']} | CAND={ev_p2_c['tri_f1']} (CER {ev_p2_c['cer']*100:.1f}%)\n"
        f"  helldate (zero-shot): v1 BiLSTM={ev_hd_v1['tri_f1']} | CAND={ev_hd_c['tri_f1']}",
        flush=True,
    )
    return {
        "license": "CC-BY-SA-4.0",  # inherits SA from Stavronikita/Palatine mix (100% commercial-safe!)
        "train": tr,
        "p2_v1": {k: v for k, v in ev_p2_v1.items() if k != "per_item"},
        "p2_0shot": {k: v for k, v in ev_p2_0.items() if k != "per_item"},
        "p2_cand": {k: v for k, v in ev_p2_c.items() if k != "per_item"},
        "helldate_v1": {k: v for k, v in ev_hd_v1.items() if k != "per_item"},
        "helldate_cand": {k: v for k, v in ev_hd_c.items() if k != "per_item"},
    }


def run_tibetan() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[FRONTIER TRACK A] CLASSICAL TIBETAN PAN-SCRIPT (CC-BY-4.0, Zen 5 CPU BiLSTM)\n" + "=" * 72, flush=True)
    d = ROOT / "data/ft_tibetan_pecha_ccby_v1"
    cand = "~/kraken-models/tibetan_pecha_ccby_ft_cand.mlmodel"
    tr = _train_bilstm_cpu_shm(
        tag="frontier_tibetan_pecha",
        base_model_wsl="~/kraken-models/catmus-medieval-1.6.0.mlmodel",
        train_arrows=[d / "tibetan_train.arrow"],
        val_arrow=d / "tibetan_val.arrow",
        out_mlmodel_wsl=cand,
        resize_mode="new",
        base_dir="L",
        epochs=8,
        lr=2.5e-4,
        acc_grad=8,
        threads=5,
    )
    print(f"  Trained Tibetan Pan-Script in {tr['elapsed_min']} min | ckpt={tr['selected_ckpt']}", flush=True)
    ev_u = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_bdrc_diag_uchen", rtl=False, max_lines=300, use_gpu_rec=False)
    ev_b = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_betsug_heldout", rtl=False, max_lines=250, use_gpu_rec=False)
    ev_d = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_drutsa_heldout", rtl=False, max_lines=250, use_gpu_rec=False)
    print(
        f"  BDRC Diag Uchen (N={ev_u['n_lines']}): CER={ev_u['cer_pct']}% ({ev_u['exact_pct']}% exact)\n"
        f"  Held-Out Betsug (N={ev_b['n_lines']}): CER={ev_b['cer_pct']}% ({ev_b['exact_pct']}% exact)\n"
        f"  Held-Out Drutsa (N={ev_d['n_lines']}): CER={ev_d['cer_pct']}% ({ev_d['exact_pct']}% exact)",
        flush=True,
    )
    return {"license": "CC-BY-4.0", "train": tr, "eval_bdrc_uchen": ev_u, "eval_betsug": ev_b, "eval_drutsa": ev_d}


def run_coptic_commercial() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[FRONTIER TRACK C] COMMERCIAL-SAFE SAHIDIC COPTIC (CC-BY-SA-4.0, Zen 5 CPU BiLSTM)\n" + "=" * 72, flush=True)
    d = ROOT / "data/ft_coptic_commercial_v1"
    cand = "~/kraken-models/coptic_commercial_ft_cand.mlmodel"
    tr = _train_bilstm_cpu_shm(
        tag="frontier_coptic_commercial",
        base_model_wsl="~/kraken-models/greek_minuscule_s9-12_NFC.mlmodel",
        train_arrows=[d / "coptic_comm_train.arrow"],
        val_arrow=d / "coptic_comm_val.arrow",
        out_mlmodel_wsl=cand,
        resize_mode="union",
        base_dir="L",
        epochs=12,
        lr=2.0e-4,
        acc_grad=2,
        threads=5,
    )
    print(f"  Trained Coptic Commercial in {tr['elapsed_min']} min | ckpt={tr['selected_ckpt']}", flush=True)
    ev_bl_base = eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/greek_minuscule_s9-12_NFC.mlmodel", lines_dir=d / "test_bl_or6801", rtl=False, max_lines=300, use_gpu_rec=False)
    ev_bl_nc = eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/coptic_codex_ft.mlmodel", lines_dir=d / "test_bl_or6801", rtl=False, max_lines=300, use_gpu_rec=False)
    ev_bl_c = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_bl_or6801", rtl=False, max_lines=300, use_gpu_rec=False)
    scam_eval = ROOT / "data/ft_coptic_codex_v2/scam_a_eval.arrow"
    ev_scam_base = _eval_arrow_bilstm("~/kraken-models/greek_minuscule_s9-12_NFC.mlmodel", scam_eval, max_lines=242)
    ev_scam_nc = _eval_arrow_bilstm("~/kraken-models/coptic_codex_ft.mlmodel", scam_eval, max_lines=242)
    ev_scam_c = _eval_arrow_bilstm(cand, scam_eval, max_lines=242)
    print(
        f"  BL Or. 6801 Held-Out (N={ev_bl_c['n_lines']}): PTA={ev_bl_base['cer_pct']}% | NC={ev_bl_nc['cer_pct']}% | CAND={ev_bl_c['cer_pct']}% ({ev_bl_c['exact_pct']}% exact)\n"
        f"  SCAM-A Zero-Shot (N={ev_scam_c['n_lines']}):     PTA={ev_scam_base['skel_cer_pct']}% | NC={ev_scam_nc['skel_cer_pct']}% | CAND={ev_scam_c['skel_cer_pct']}% skel CER",
        flush=True,
    )
    return {
        "license": "CC-BY-SA-4.0",
        "train": tr,
        "bl_base": ev_bl_base,
        "bl_nc": ev_bl_nc,
        "bl_cand": ev_bl_c,
        "scam_base": ev_scam_base,
        "scam_nc": ev_scam_nc,
        "scam_cand": ev_scam_c,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="all", help="hebrew,papyrus,tibetan,coptic or all")
    args = ap.parse_args()
    sel = {"hebrew", "papyrus", "tibetan", "coptic"} if args.only == "all" else {s.strip().lower() for s in args.only.split(",")}

    results: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    if "hebrew" in sel:
        results["hebrew_commercial"] = run_hebrew_commercial()
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if "papyrus" in sel:
        results["greek_papyrus_commercial"] = run_greek_papyrus_commercial()
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if "tibetan" in sel:
        results["tibetan_pecha"] = run_tibetan()
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if "coptic" in sel:
        results["coptic_commercial"] = run_coptic_commercial()
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# Frontier Commercial-Safe Specialists — Zero-Leakage A/B Scorecard", ""]
    if "hebrew_commercial" in results:
        r = results["hebrew_commercial"]
        md.append(f"- **`hebrew_commercial_ppocrv6_ft`** (`Apache-2.0`): Vilna Rashi/Sq `{r['vilna_0shot']['cer_pct']}% -> {r['vilna_cand']['cer_pct']}%` CER | Real HW CC0 `{r['hw_0shot']['cer_pct']}% -> {r['hw_cand']['cer_pct']}%` CER | Zero-Shot BiblIA `tri_f1 {r['biblia_0shot']['tri_f1']} -> {r['biblia_cand']['tri_f1']}`")
    if "greek_papyrus_commercial" in results:
        r = results["greek_papyrus_commercial"]
        md.append(f"- **`greek_papyrus_commercial_ppocrv6_ft`** (`CC-BY-SA-4.0`): `p2_greek_papyri_byz` `tri_f1 {r['p2_v1']['tri_f1']} (v1) / {r['p2_0shot']['tri_f1']} (0-shot) -> {r['p2_cand']['tri_f1']}` | `helldate` `{r['helldate_v1']['tri_f1']} -> {r['helldate_cand']['tri_f1']}`")
    if "tibetan_pecha" in results:
        r = results["tibetan_pecha"]
        md.append(f"- **`tibetan_pecha_ccby_ft`** (`CC-BY-4.0`): BDRC Diag Uchen `{r['eval_bdrc_uchen']['cer_pct']}%` CER | Betsug `{r['eval_betsug']['cer_pct']}%` CER | Drutsa `{r['eval_drutsa']['cer_pct']}%` CER")
    if "coptic_commercial" in results:
        r = results["coptic_commercial"]
        md.append(f"- **`coptic_commercial_ft`** (`CC-BY-SA-4.0`): BL Or. 6801 `{r['bl_base']['cer_pct']}% (PTA) / {r['bl_nc']['cer_pct']}% (NC) -> {r['bl_cand']['cer_pct']}%` CER | Zero-Shot SCAM-A `{r['scam_base']['skel_cer_pct']}% (PTA) / {r['scam_nc']['skel_cer_pct']}% (NC) -> {r['scam_cand']['skel_cer_pct']}%` skel CER")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
