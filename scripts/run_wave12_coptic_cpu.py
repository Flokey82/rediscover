"""Wave 12 Zen 5 CPU BiLSTM Track: Commercial-Safe Cross-Codex Coptic v2 (`CC-BY-SA-4.0`, ZERO NC!).

Runs 100% IN PARALLEL on Zen 5 CPU (`~/kraken-venv`, 6 threads) while RTX 5060 Ti trains Wave 12 CUDA models!
Trains fresh from PTA `greek_minuscule_s9-12_NFC.mlmodel` (`CC-BY-SA-4.0`) on:
  - `BL Or. 6801` (`coptic_comm_train.arrow`, 696 real `PDM 1.0` lines ×3 = 2,088 real lines!)
  - `coptic_multihand_synth_3600.arrow` (`3,600` multi-hand CopticScriptorium Sahidic lines on parchment + woven papyrus!)
Evaluates strictly zero-leakage on:
  1. Held-out `BL Or. 6801 ff. 19-21` (`coptic_comm_val.arrow`, current `16.92%` CER)
  2. Zero-shot Cross-Codex Vatican `SCAM-A` (`scam_a_eval.arrow`, current `67.41%` CER!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import run_wsl, win_to_wsl

W12_DIR = ROOT / "data/ft_wave12_hard_gaps"
OUT_DIR = ROOT / "data/eval/wave12_hard_gaps_20261227"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> int:
    tr_bl = win_to_wsl(ROOT / "data/ft_coptic_commercial_v1/coptic_comm_train.arrow")
    tr_syn = win_to_wsl(W12_DIR / "coptic_multihand_synth_3600.arrow")
    val_bl = win_to_wsl(ROOT / "data/ft_coptic_commercial_v1/coptic_comm_val.arrow")
    ev_scam = win_to_wsl(ROOT / "data/ft_coptic_codex_v2/scam_a_eval.arrow")
    cand = "/home/frohrweck/kraken-models/coptic_commercial_v2_ft_cand.safetensors"

    sh = f"""#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
RUN_DIR="/dev/shm/cpu_w12_coptic_v2"
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR"
trap 'rm -rf "$RUN_DIR"' EXIT

BASE_PTA="$(ls -1 ~/kraken-models/*greek_minuscule* 2>/dev/null | head -n 1)"
echo "[W12 Coptic CPU] Base PTA: $BASE_PTA"
cat > "$RUN_DIR/train.txt" <<EOF
{tr_bl}
{tr_bl}
{tr_bl}
{tr_syn}
EOF
echo "{val_bl}" > "$RUN_DIR/val.txt"

~/kraken-venv/bin/ketos -d cpu --threads 6 --workers 2 -s 42 \\
  train -f binary -i "$BASE_PTA" --resize union \\
  -B 16 --accumulate-grad-batches 2 -r 2e-4 --schedule cosine --cos-max 10 \\
  -q fixed -N 10 -F 1.0 \\
  -o "$RUN_DIR/copt_w12" \\
  -t "$RUN_DIR/train.txt" -e "$RUN_DIR/val.txt"

BEST="$(find "$RUN_DIR" -maxdepth 3 -type f \\( -name "best_*.safetensors" -o -name "*_best.mlmodel" \\) 2>/dev/null | head -n 1 || true)"
if [ -z "$BEST" ]; then
  BEST="$(find "$RUN_DIR" -maxdepth 3 -type f \\( -name "*.safetensors" -o -name "*.mlmodel" \\) 2>/dev/null | xargs -r ls -1t | head -n 1)"
fi
echo "[W12 Coptic CPU] Selected: $BEST -> {cand}"
cp -f "$BEST" "{cand}"

~/kraken-venv/bin/python - <<'PY'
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

def eval_arrow(mpath, apath):
    net = kmodels.load_any(mpath)
    with pa.memory_map(apath, "r") as src:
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
    return {{"n": n, "cer_pct": round(100*ed/max(1,ch), 2), "nosp_cer_pct": round(100*ed_nosp/max(1,ch_nosp), 2), "exact_pct": round(100*ex/max(1,n), 1)}}

out = {{}}
for label, mp in [
    ("coptic_comm_v1_prod", os.path.expanduser("~/kraken-models/coptic_commercial_ft.mlmodel")),
    ("coptic_comm_v2_cand", "{cand}"),
]:
    if not os.path.exists(mp): continue
    out[label] = {{
        "bl_or6801_val": eval_arrow(mp, "{val_bl}"),
        "scam_a_zeroshot": eval_arrow(mp, "{ev_scam}"),
    }}
print("COPTIC_EVAL_JSON=" + json.dumps(out))
PY
"""
    sh_p = W12_DIR / "run_coptic_cpu_wsl.sh"
    sh_p.write_bytes(sh.encode("utf-8"))
    t0 = time.perf_counter()
    rc, out = run_wsl(f"bash {win_to_wsl(sh_p)!r}", timeout=3600)
    print(out[-3000:], flush=True)
    if rc != 0:
        raise RuntimeError(f"Coptic CPU train failed (rc={rc})")
    for ln in reversed(out.splitlines()):
        if ln.startswith("COPTIC_EVAL_JSON="):
            res = json.loads(ln.split("=", 1)[1])
            (OUT_DIR / "wave12_coptic_cpu.json").write_text(json.dumps({"elapsed_min": round((time.perf_counter()-t0)/60, 1), "eval": res}, indent=2), encoding="utf-8")
            print("\n=== WAVE 12 COPTIC COMMERCIAL V2 SCORECARD ===", json.dumps(res, indent=2), flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
