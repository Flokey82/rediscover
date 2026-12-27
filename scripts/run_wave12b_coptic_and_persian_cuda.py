"""Wave 12B RTX 5060 Ti CUDA Fast Sweep (~10 min total):
  1. W12B-1: Commercial Cross-Codex Coptic PP-OCRv6 (`CC-BY-SA-4.0`, ZERO NC):
       BL Or. 6801 (PDM) x5 + 3,600 multi-hand lowercase scriptio-continua CopticScriptorium synth!
       Evaluated strictly zero-leakage on BL Or. 6801 val (v1 BiLSTM=16.92%) AND zero-shot Vatican SCAM-A (v1 BiLSTM=67.41%)!
  2. W12B-2: Commercial Cross-Codex Coptic BiLSTM v2 (`CC-BY-SA-4.0`, ZERO NC):
       PTA Greek minuscule -> 15 ep on CUDA (`-d cuda:0`) saving Kraken 7.2 `.safetensors`!
  3. W12B-3: Commercial Classical Persian Nastaliq Soft-LR (`CC-BY-4.0`, ZERO NC):
       Ultra-gentle LR `4.5e-5` (2 ep) on HarfBuzz Ganjoor Nastaliq + RASAM + Agapet/HAAM vs `32.88%` 0-shot HPMD!
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_overnight_rtx5060ti_cuda import _eval_arrow_cuda
from wave6_ppocrv6_engine import run_wsl, train_ppocrv6, win_to_wsl

W12_DIR = ROOT / "data/ft_wave12_hard_gaps"
OUT_DIR = ROOT / "data/eval/wave12_hard_gaps_20261227"
LOG_DIR = OUT_DIR / "rtx5060ti_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "wave12b_cuda_scorecard.json"
SCORE_MD = OUT_DIR / "wave12b_cuda_scorecard.md"
BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"


def _eval_coptic_bilstm_wsl(model_wsl: str, arrow_win: Path) -> dict[str, Any]:
    aw = win_to_wsl(arrow_win)
    py = f"""
import io, json, os, unicodedata, pyarrow as pa, pyarrow.ipc as ipc
from PIL import Image
from kraken import rpred
from kraken.containers import BaselineLine, Segmentation
from kraken.lib import models as kmodels

def lev(a, b):
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]+[0]*len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+(0 if ca==cb else 1))
        prev = cur
    return prev[-1]

net = kmodels.load_any(os.path.expanduser({model_wsl!r}))
with pa.memory_map({aw!r}, "r") as src:
    tbl = ipc.open_file(src).read_all()
col = tbl["lines"]
ed = ch = ed_nosp = ch_nosp = ex = n = 0
for i in range(len(tbl)):
    row = col[i].as_py()
    if not isinstance(row, dict) or not row.get("im"): continue
    gt = unicodedata.normalize("NFC", " ".join(str(row.get("text") or "").split()))
    if not gt: continue
    im = Image.open(io.BytesIO(row["im"])).convert("RGB")
    w, h = im.size; yb = max(1, min(h-1, int(round(h*0.78))))
    seg = Segmentation(type="baselines", imagename=f"l_{{i}}.jpg", text_direction="horizontal-lr", script_detection=False,
                       lines=[BaselineLine(id="l0", baseline=[[0,yb],[w-1,yb]], boundary=[[0,0],[w-1,0],[w-1,h-1],[0,h-1]])])
    recs = list(rpred.rpred(net, im, seg))
    pred = unicodedata.normalize("NFC", " ".join((recs[0].prediction if recs else "").split()))
    ed += lev(pred, gt); ch += len(gt)
    pn, gn = pred.replace(" ", ""), gt.replace(" ", "")
    ed_nosp += lev(pn, gn); ch_nosp += max(1, len(gn))
    ex += int(pred == gt); n += 1
print("EVAL_JSON=" + json.dumps({{"n": n, "cer_pct": round(100*ed/max(1,ch), 2), "nosp_cer_pct": round(100*ed_nosp/max(1,ch_nosp), 2), "exact_pct": round(100*ex/max(1,n), 1)}}))
"""
    rc, out = run_wsl(f"~/kraken-cuda-venv/bin/python - <<'PY'\n{py}\nPY", timeout=900)
    if rc != 0:
        raise RuntimeError(f"Coptic BiLSTM eval failed (rc={rc}): {out[-1000:]}")
    for ln in out.splitlines():
        if ln.startswith("EVAL_JSON="):
            return json.loads(ln[len("EVAL_JSON="):])
    raise RuntimeError(f"No EVAL_JSON in output: {out[-800:]}")


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Wave 12B Fast CUDA Scorecard: Commercial Cross-Codex Coptic + Soft-LR Persian (`2026-12-27`)",
        "",
        "| Job | Model | License | Elapsed | Best Val | Zero-Leakage A/B Results |",
        "|---|---|---|---:|---:|---|",
    ]
    for jid, info in state.get("jobs", {}).items():
        tr = info.get("train") or {}
        el = f"{tr.get('elapsed_min', 0):.1f}m" if tr else "-"
        va = f"{tr.get('best_val_acc', 0):.4f}" if tr.get("best_val_acc") else "-"
        lines.append(f"| `{jid}` | `{info.get('model_name', '')}` | `{info.get('license', '')}` | {el} | {va} | {info.get('summary_line') or info.get('status')} |")
    SCORE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    state: dict[str, Any] = {"gpu": "NVIDIA GeForce RTX 5060 Ti 16GB (Wave 12B)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}
    bl_train = ROOT / "data/ft_coptic_commercial_v1/coptic_comm_train.arrow"
    bl_val = ROOT / "data/ft_coptic_commercial_v1/coptic_comm_val.arrow"
    scam_eval = ROOT / "data/ft_coptic_codex_v2/scam_a_eval.arrow"
    copt_syn = W12_DIR / "coptic_multihand_synth_3600.arrow"

    def _run(jid: str, name: str, lic: str, fn) -> None:
        print(f"\n==================== [{jid}] {name} ({lic}) ====================", flush=True)
        state["jobs"][jid] = {"model_name": name, "license": lic, "status": "running"}
        _save_report(state)
        try:
            res = fn()
            state["jobs"][jid].update(res)
            state["jobs"][jid]["status"] = "done"
        except Exception as exc:
            state["jobs"][jid]["status"] = "failed"
            state["jobs"][jid]["error"] = str(exc)
            state["jobs"][jid]["traceback"] = traceback.format_exc()[-1800:]
            print(f"[ERROR] {jid}: {exc}", flush=True)
        _save_report(state)

    # W12B-1: Commercial Cross-Codex Coptic PP-OCRv6 (`CC-BY-SA-4.0`, ZERO NC!)
    def job_w12b_1() -> dict[str, Any]:
        cand = "~/kraken-models/coptic_commercial_ppocrv6_ft_cand.safetensors"
        tr = train_ppocrv6(
            tag="w12b_1_coptic_comm_ppocrv6",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[bl_train] * 5 + [copt_syn],
            eval_arrow=bl_val,
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=6,
            lr=1.8e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ⲁⲃⲅⲇⲉⲋⲍⲏⲑⲓⲕⲗⲙⲛⲝⲟⲡⲣⲥⲧⲩⲫⲭⲯⲱϣϥϧϩϫϭϯ·̀̄̇",
            log_dir=LOG_DIR,
        )
        ev_bl = _eval_arrow_cuda(cand, bl_val, rtl=False, max_lines=500)
        ev_sc = _eval_arrow_cuda(cand, scam_eval, rtl=False, max_lines=500)
        s = f"BL Or.6801 val CER={ev_bl['cer_pct']}% (v1=16.92%, exact={ev_bl['exact_pct']}%) · Zero-shot SCAM-A CER={ev_sc['cer_pct']}% (v1=67.41%)"
        return {"train": tr, "eval": {"bl_or6801_val": ev_bl, "scam_a_zeroshot": ev_sc}, "summary_line": s}

    # W12B-2: Commercial Cross-Codex Coptic BiLSTM v2 on CUDA (`CC-BY-SA-4.0`, ZERO NC!)
    def job_w12b_2() -> dict[str, Any]:
        t0 = time.time()
        cand = "/home/frohrweck/kraken-models/coptic_commercial_bilstm_v2_cand.safetensors"
        tr_bl_w = win_to_wsl(bl_train)
        tr_sy_w = win_to_wsl(copt_syn)
        val_bl_w = win_to_wsl(bl_val)
        sh = f"""#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="/dev/shm/cuda_w12b_coptic_bilstm"
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR"
trap 'rm -rf "$RUN_DIR"' EXIT
BASE_PTA="$(ls -1 ~/kraken-models/*greek_minuscule* 2>/dev/null | head -n 1)"
cat > "$RUN_DIR/train.txt" <<EOF
{tr_bl_w}
{tr_bl_w}
{tr_bl_w}
{tr_bl_w}
{tr_sy_w}
EOF
echo "{val_bl_w}" > "$RUN_DIR/val.txt"
~/kraken-cuda-venv/bin/ketos -d cuda:0 --threads 4 --workers 2 -s 42 \\
  train -f binary -i "$BASE_PTA" --resize union \\
  -B 16 --accumulate-grad-batches 2 -r 2e-4 --schedule cosine --cos-max 15 \\
  -q fixed -N 15 -F 1.0 \\
  -o "$RUN_DIR/copt_bilstm" \\
  -t "$RUN_DIR/train.txt" -e "$RUN_DIR/val.txt"
BEST="$(find "$RUN_DIR" -maxdepth 3 -type f -name "best_*.safetensors" | head -n 1 || true)"
if [ -z "$BEST" ]; then
  BEST="$(find "$RUN_DIR" -maxdepth 3 -type f \\( -name "*.safetensors" -o -name "*.mlmodel" \\) | xargs -r ls -1t | head -n 1)"
fi
echo "SELECTED_BEST=$BEST"
cp -f "$BEST" "{cand}"
"""
        fp = LOG_DIR / "_run_w12b_2_coptic_bilstm.sh"
        fp.write_text(sh, encoding="utf-8", newline="\n")
        rc, out = run_wsl(f"bash {win_to_wsl(fp)!r}", timeout=1800)
        (LOG_DIR / "w12b_2_coptic_bilstm.log").write_text(out, encoding="utf-8")
        if rc != 0:
            raise RuntimeError(f"Coptic BiLSTM CUDA failed (rc={rc}): {out[-1000:]}")
        ev_bl = _eval_coptic_bilstm_wsl(cand, bl_val)
        ev_sc = _eval_coptic_bilstm_wsl(cand, scam_eval)
        s = f"BL Or.6801 val CER={ev_bl['cer_pct']}% (v1=16.92%) · Zero-shot SCAM-A CER={ev_sc['cer_pct']}% (nosp={ev_sc['nosp_cer_pct']}%, v1=67.41%)"
        return {"train": {"elapsed_min": round((time.time() - t0) / 60.0, 2)}, "eval": {"bl_or6801_val": ev_bl, "scam_a_zeroshot": ev_sc}, "summary_line": s}

    # W12B-3: Commercial Classical Persian Nastaliq Soft-LR (`CC-BY-4.0`, ZERO NC!)
    def job_w12b_3() -> dict[str, Any]:
        cand = "~/kraken-models/persian_nastaliq_commercial_ppocrv6_ft_v3_cand.safetensors"
        tr = train_ppocrv6(
            tag="w12b_3_persian_nastaliq_comm_softlr",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                W12_DIR / "persian_nastaliq_synth_3200.arrow",
                ROOT / "data/ft_arabic_doc_v4/rasam.arrow",
                ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow",
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=2,
            lr=4.5e-5,
            warmup=40,
            prune_codec=True,
            extra_chars="ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئةپچژگکی۰۱۲۳۴۵۶۷۸۹،؛؟",
            log_dir=LOG_DIR,
        )
        ev_fa = _eval_arrow_cuda(cand, ROOT / "data/ft_persian_nastaliq_v1/persian_test.arrow", rtl=True, max_lines=500)
        s = f"HPMD Persian CER={ev_fa['cer_pct']}% (0s=32.88%, v2=35.65%, exact={ev_fa['exact_pct']}%)"
        return {"train": tr, "eval": {"hpmd_persian_test": ev_fa}, "summary_line": s}

    _run("W12B-1", "coptic_commercial_ppocrv6_ft_cand", "CC-BY-SA-4.0 (PP-OCRv6 synth)", job_w12b_1)
    _run("W12B-2", "coptic_commercial_bilstm_v2_cand", "CC-BY-SA-4.0 (BiLSTM synth)", job_w12b_2)
    _run("W12B-3", "persian_nastaliq_commercial_ppocrv6_ft_v3_cand", "CC-BY-4.0 (soft-LR Nastaliq)", job_w12b_3)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== WAVE 12B CUDA FAST SWEEP COMPLETE! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
