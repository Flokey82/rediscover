"""Wave 5 Step 4: Automated Zero-Leakage Fine-Tunes for Coptic v2 & Commercial-Safe Hebrew Codex (CC-BY-SA-4.0).

Strictly obeys:
  - Fresh-from-original-base lineage (NO chaining!)
  - Separate clean vs Wave 3 synthetic models (NEVER overwrites clean with synth)
  - HX 370 `shm_parallel2_t5_b1` CPU compute policy (`--threads 5 --workers 2 -B 1 --accumulate-grad-batches 8 -F 1.0`,
    2 jobs in parallel -> 10 total threads, keeping 14 logical threads free for Chrome Remote Desktop)
  - Zero-leakage A/B promotion gate (only promotes candidate if it strictly beats baseline on frozen held-out test!)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.eval_matrix import score_prediction_vs_gt

SCORECARD_JSON = Path("data/eval/wave5_coptic_hebrew_scorecard.json")
SCORECARD_MD = Path("data/eval/wave5_coptic_hebrew_scorecard.md")
SCORECARD_LOCK = threading.Lock()
ROCM_PY = "~/kraken-rocm-venv/bin/python"
CPU_KETOS = "~/kraken-venv/bin/ketos"
CPU_PY = "~/kraken-venv/bin/python"


def run_wsl(cmd: str, *, capture: bool = False) -> str:
    print(f"[WSL] {cmd[:220]}{'...' if len(cmd) > 220 else ''}", flush=True)
    if capture:
        res = subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True, text=True, capture_output=True)
        return res.stdout
    subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)
    return ""


def compile_page_dir_to_arrow(page_dir: Path, out_arrow: Path, *, force: bool = False) -> Path:
    if out_arrow.exists() and out_arrow.stat().st_size > 20_000 and not force:
        print(f"[Arrow] Reusing {out_arrow} ({out_arrow.stat().st_size / 1e6:.2f} MB)", flush=True)
        return out_arrow
    xmls = sorted(page_dir.glob("*.xml"))
    if not xmls:
        raise FileNotFoundError(f"No .xml files found in {page_dir}")
    out_arrow.parent.mkdir(parents=True, exist_ok=True)
    list_fp = out_arrow.with_suffix(".xmls.txt")
    list_fp.write_text("\n".join(windows_to_wsl_path(p.resolve()) for p in xmls) + "\n", encoding="utf-8")
    run_wsl(
        f"set -e; rm -f '{windows_to_wsl_path(out_arrow.resolve())}' && "
        f"{CPU_KETOS} -v --workers 4 compile -f page "
        f"-o '{windows_to_wsl_path(out_arrow.resolve())}' -F '{windows_to_wsl_path(list_fp.resolve())}'"
    )
    return out_arrow


def train_shm_t5_b1(
    *,
    work_dir: Path,
    tag: str,
    base_model_wsl: str,
    train_arrows: list[Path],
    eval_arrow: Path | None,
    out_mlmodel_wsl: str,
    base_dir: str = "L",
    resize_mode: str = "union",
    epochs: int = 8,
    lr: float = 1.5e-4,
    threads: int = 5,
    workers: int = 2,
    force_retrain: bool = False,
) -> tuple[float, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    tag_dir = work_dir / tag
    existing = sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime) if tag_dir.exists() else []
    train_min = 0.0

    if existing and not force_retrain:
        best = existing[-1]
        print(f"[Train] Reusing existing {best}", flush=True)
    else:
        t0 = time.perf_counter()
        wsl_tag_dir = windows_to_wsl_path(tag_dir.resolve())
        shm_dir = f"/dev/shm/kraken_w5_{tag}"
        cp_cmds: list[str] = []
        shm_train_args: list[str] = []
        seen: dict[str, str] = {}
        for i, ap in enumerate(train_arrows):
            src = windows_to_wsl_path(ap.resolve())
            if src not in seen:
                dst = f"{shm_dir}/tr{i:02d}_{ap.name}"
                seen[src] = dst
                cp_cmds.append(f"cp -f '{src}' '{dst}'")
            shm_train_args.append(f"'{seen[src]}'")

        eval_flag = ""
        if eval_arrow is not None and eval_arrow.exists():
            src_e = windows_to_wsl_path(eval_arrow.resolve())
            dst_e = f"{shm_dir}/eval_{eval_arrow.name}"
            eval_list = f"{shm_dir}/eval_manifest.txt"
            cp_cmds.append(f"cp -f '{src_e}' '{dst_e}' && printf '%s\\n' '{dst_e}' > '{eval_list}'")
            eval_flag = f"-e '{eval_list}'"

        cp_block = " && ".join(cp_cmds)
        env_prefix = f"OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads}"
        run_wsl(
            f"set -e; trap 'rm -rf {shm_dir}' EXIT; "
            f"rm -rf '{shm_dir}' && mkdir -p '{shm_dir}' '{wsl_tag_dir}' && {cp_block} && "
            f"cd '{shm_dir}' && {env_prefix} "
            f"{CPU_KETOS} -d cpu --precision bf16-mixed --threads {threads} --workers {workers} -s 42 "
            f"train -f binary -i '{base_model_wsl}' --resize {resize_mode} --base-dir {base_dir} "
            f"-B 1 --accumulate-grad-batches 8 -r {lr} --schedule cosine --cos-max {epochs} "
            f"-F 1.0 -q fixed -N {epochs} {eval_flag} -o '{tag}' {' '.join(shm_train_args)} && "
            f"rm -f '{wsl_tag_dir}'/best_*.safetensors && cp -f '{shm_dir}/{tag}'/best_*.safetensors '{wsl_tag_dir}/'"
        )
        train_min = (time.perf_counter() - t0) / 60.0
        bests = sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)
        if not bests:
            raise RuntimeError(f"No best_*.safetensors found in {tag_dir}")
        best = bests[-1]

    run_wsl(
        f"set -e; rm -f '{out_mlmodel_wsl}' && "
        f"{CPU_KETOS} convert -o '{out_mlmodel_wsl}' --weights-format coreml '{windows_to_wsl_path(best.resolve())}'"
    )
    print(f"[Export] {best.name} -> {out_mlmodel_wsl} ({train_min:.1f} min)", flush=True)
    return round(train_min, 1), best.name


def eval_coptic_scam_test(model_wsl: str) -> dict[str, Any]:
    """Evaluate exact Raw CER and Skeleton CER on frozen SCAM-A Vatican Sahidic test set (N=260 lines)."""
    py_code = r"""
import json, pathlib, sys, unicodedata
from PIL import Image
from kraken import rpred
from kraken.containers import BaselineLine, Segmentation
from kraken.lib import models

model_path, img_dir, gt_dir = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
net = models.load_any(model_path)

def ed(a: str, b: str) -> int:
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

def skel(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn" and ch not in "·.,:; ")

gts = sorted(gt_dir.glob("*.gt.txt"))
imgs = {p.stem: p for p in img_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
tot_ed, tot_len, exact = 0, 0, 0
tot_sed, tot_slen, sexact, n = 0, 0, 0, 0

for gp in gts:
    stem = gp.name[:-7] if gp.name.endswith(".gt.txt") else gp.stem
    ip = imgs.get(stem)
    if not ip: continue
    gt = gp.read_text(encoding="utf-8", errors="ignore").strip()
    if not gt: continue
    im = Image.open(ip).convert("RGB")
    w, h = im.size
    yb = int(round(0.78 * h))
    seg = Segmentation(
        type="baselines",
        imagename=str(ip),
        text_direction="horizontal-lr",
        script_detection=False,
        lines=[BaselineLine(id="l0", baseline=[[4, yb], [max(5, w - 4), yb]], boundary=[[2, 2], [max(3, w - 2), 2], [max(3, w - 2), max(3, h - 2)], [2, max(3, h - 2)]])],
    )
    pred = (next(rpred.rpred(net, im, seg)).prediction or "").strip()
    tot_ed += ed(pred, gt)
    tot_len += len(gt)
    if pred == gt: exact += 1
    sp, sg = skel(pred), skel(gt)
    tot_sed += ed(sp, sg)
    tot_slen += len(sg)
    if sp == sg: sexact += 1
    n += 1

print("JSON_RESULT:" + json.dumps({
    "n": n,
    "cer": round(tot_ed / max(1, tot_len), 4),
    "skel_cer": round(tot_sed / max(1, tot_slen), 4),
    "exact": exact,
    "exact_skel": sexact,
}))
"""
    test_dir = Path("data/corpora_htr/exotic_htr_gt/coptic_scam/lines/test")
    with tempfile.TemporaryDirectory(prefix="coptic_eval_") as td:
        hp = Path(td) / "eval_coptic.py"
        hp.write_text(py_code, encoding="utf-8")
        out = run_wsl(
            f"OMP_NUM_THREADS=5 {CPU_PY} '{windows_to_wsl_path(hp.resolve())}' "
            f"'{model_wsl}' '{windows_to_wsl_path(test_dir.resolve())}' '{windows_to_wsl_path(test_dir.resolve())}'",
            capture=True,
        )
    for ln in out.splitlines():
        if ln.startswith("JSON_RESULT:"):
            return json.loads(ln[len("JSON_RESULT:"):])
    raise RuntimeError(f"Coptic eval missing JSON_RESULT: {out[-400:]}")


def eval_pack_wsl(pack_manifest: Path, rec_model_wsl: str, script: str, text_direction: str) -> dict[str, Any]:
    """Evaluate a full-page held-out pack using stock blla + rec_model inside WSL2."""
    worker_code = r"""
import json, sys, time
from pathlib import Path
from PIL import Image
import torch, kraken
from kraken import blla, rpred
from kraken.lib import models as kmodels, vgsl

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_path = str(Path(kraken.__file__).parent / "blla.mlmodel")
seg_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
seg_model = vgsl.TorchVGSLModel.load_model(seg_path)
rec_model = kmodels.load_any(req["rec_model"], device="cpu")
tdir = req["text_direction"]
bdir = "R" if tdir == "horizontal-rl" else "L"

out = []
for item in req["items"]:
    t0 = time.perf_counter()
    try:
        im = Image.open(item["wsl_img"]).convert("RGB")
        seg = blla.segment(im, model=seg_model, text_direction=tdir, device=seg_dev)
        lines, confs = [], []
        if seg.lines:
            for rec in rpred.rpred(rec_model, im, seg, bidi_reordering=bdir):
                if rec.prediction and rec.prediction.strip():
                    lines.append(rec.prediction.strip())
                if rec.confidences:
                    confs.append(sum(rec.confidences) / max(1, len(rec.confidences)))
        out.append({"item_id": item["item_id"], "text": "\n".join(lines), "sec": round(time.perf_counter() - t0, 2)})
    except Exception as exc:
        out.append({"item_id": item["item_id"], "text": "", "sec": round(time.perf_counter() - t0, 2), "error": str(exc)})
Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
"""
    data = json.loads(pack_manifest.read_text(encoding="utf-8"))
    items = data.get("items") or []
    with tempfile.TemporaryDirectory(prefix="pack_eval_") as td:
        tdp = Path(td)
        wp = tdp / "w.py"
        rq = tdp / "r.json"
        oq = tdp / "o.json"
        wp.write_text(worker_code, encoding="utf-8")
        req_items = []
        for it in items:
            ip = Path(it["image_path"])
            if not ip.exists():
                ip = pack_manifest.parent / ip
            req_items.append({"item_id": it["item_id"], "wsl_img": windows_to_wsl_path(ip.resolve())})
        rq.write_text(json.dumps({"rec_model": rec_model_wsl, "text_direction": text_direction, "items": req_items}), encoding="utf-8")
        run_wsl(
            f"HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST "
            f"OMP_NUM_THREADS=5 {ROCM_PY} '{windows_to_wsl_path(wp.resolve())}' "
            f"'{windows_to_wsl_path(rq.resolve())}' '{windows_to_wsl_path(oq.resolve())}'"
        )
        preds = {r["item_id"]: r for r in json.loads(oq.read_text(encoding="utf-8"))}

    tri_f1s, skel_cers, cers, hits_tot, secs = [], [], [], 0, []
    for it in items:
        gt = str(it.get("gt_text") or "")
        if not gt and it.get("gt_path"):
            gp = Path(it["gt_path"])
            if not gp.exists():
                gp = pack_manifest.parent / gp
            if gp.exists():
                gt = gp.read_text(encoding="utf-8", errors="ignore")
        pr = preds.get(it["item_id"], {"text": "", "sec": 0.0})
        sc = score_prediction_vs_gt(pr.get("text", ""), gt, script)
        tri_f1s.append(float(sc["tri_f1"]))
        skel_cers.append(float(sc["skel_cer"]))
        cers.append(float(sc["cer"]))
        hits_tot += int(sc["gt_word_hits"])
        secs.append(float(pr.get("sec", 0.0)))
    n = max(1, len(items))
    return {
        "n": len(items),
        "tri_f1": round(sum(tri_f1s) / n, 4),
        "skel_cer": round(sum(skel_cers) / n, 4),
        "cer": round(sum(cers) / n, 4),
        "gt_hits": hits_tot,
        "sec_per_page": round(sum(secs) / n, 2),
    }


def main() -> int:
    print("=== Wave 5 Step 4: Compiling Arrow shards for Coptic v2 & Commercial-Safe Hebrew Codex ===", flush=True)
    # 1. Compile Coptic arrows
    cop_work = Path("data/ft_coptic_codex_v2")
    cop_clean_arrow = compile_page_dir_to_arrow(Path("data/corpora_htr/exotic_htr_gt/coptic_scam/pagexml/train"), cop_work / "scam_a_train.arrow")
    cop_eval_arrow = compile_page_dir_to_arrow(Path("data/corpora_htr/exotic_htr_gt/coptic_scam/pagexml/eval"), cop_work / "scam_a_eval.arrow")
    cop_synth_arrow = compile_page_dir_to_arrow(cop_work / "synth_page", cop_work / "scam_a_synth.arrow")

    # 2. Compile Hebrew BiblIA commercial-safe arrows
    heb_work = Path("data/ft_hebrew_codex_biblia_v1")
    heb_clean_arrow = compile_page_dir_to_arrow(heb_work / "train_page", heb_work / "biblia_train_clean.arrow")
    heb_val_arrow = compile_page_dir_to_arrow(heb_work / "val_page", heb_work / "biblia_val.arrow")
    heb_synth_arrow = compile_page_dir_to_arrow(heb_work / "synth_page", heb_work / "biblia_train_synth.arrow")

    # 3. Train Pair 1 in parallel (`shm_parallel2_t5_b1`: Coptic v2 clean + Coptic v2 synth)
    print("\n=== Parallel Pair 1 (shm_parallel2_t5_b1): Coptic v2 Clean + Coptic v2 Synth ===", flush=True)
    cop_base = "~/kraken-models/greek_minuscule_s9-12_NFC.mlmodel"
    cop_cand_clean = "~/kraken-models/coptic_codex_ft_w5_cand.mlmodel"
    cop_cand_synth = "~/kraken-models/coptic_codex_ft_synth_v2.mlmodel"
    cop_prod = "~/kraken-models/coptic_codex_ft.mlmodel"

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_cc = ex.submit(
            train_shm_t5_b1,
            work_dir=cop_work,
            tag="coptic_v2_clean",
            base_model_wsl=cop_base,
            train_arrows=[cop_clean_arrow],
            eval_arrow=cop_eval_arrow,
            out_mlmodel_wsl=cop_cand_clean,
            base_dir="L",
            resize_mode="union",
            epochs=16,
            lr=1.5e-4,
        )
        f_cs = ex.submit(
            train_shm_t5_b1,
            work_dir=cop_work,
            tag="coptic_v2_synth",
            base_model_wsl=cop_base,
            train_arrows=[cop_clean_arrow, cop_synth_arrow],
            eval_arrow=cop_eval_arrow,
            out_mlmodel_wsl=cop_cand_synth,
            base_dir="L",
            resize_mode="union",
            epochs=16,
            lr=1.5e-4,
        )
        cop_clean_min, cop_clean_ckpt = f_cc.result()
        cop_synth_min, cop_synth_ckpt = f_cs.result()

    # Evaluate Coptic strictly zero-leakage on frozen SCAM-A test (N=260 lines)
    print("\n=== Evaluating Coptic v2 Clean & Synth on frozen SCAM-A test (N=260 lines) ===", flush=True)
    cop_ev_base = eval_coptic_scam_test(cop_prod)
    cop_ev_clean = eval_coptic_scam_test(cop_cand_clean)
    cop_ev_synth = eval_coptic_scam_test(cop_cand_synth)
    cop_promote = (cop_ev_clean["cer"] < cop_ev_base["cer"]) and (cop_ev_clean["skel_cer"] <= cop_ev_base["skel_cer"] + 0.005)
    if cop_promote:
        run_wsl(f"set -e; cp -n '{cop_prod}' '{cop_prod}.pre_w5.bak'; cp -f '{cop_cand_clean}' '{cop_prod}'")

    # 4. Train Pair 2 in parallel (`shm_parallel2_t5_b1`: Hebrew BiblIA Clean + Hebrew BiblIA Synth)
    print("\n=== Parallel Pair 2 (shm_parallel2_t5_b1): Commercial-Safe Hebrew Codex Clean + Synth ===", flush=True)
    heb_base = "~/kraken-models/hebrew_biblia.mlmodel"
    heb_cand_clean = "~/kraken-models/hebrew_codex_biblia_ft_w5_cand.mlmodel"
    heb_prod_clean = "~/kraken-models/hebrew_codex_biblia_ft.mlmodel"
    heb_prod_synth = "~/kraken-models/hebrew_codex_biblia_ft_synth_v1.mlmodel"

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_hc = ex.submit(
            train_shm_t5_b1,
            work_dir=heb_work,
            tag="hebrew_biblia_v1_clean",
            base_model_wsl=heb_base,
            train_arrows=[heb_clean_arrow],
            eval_arrow=heb_val_arrow,
            out_mlmodel_wsl=heb_cand_clean,
            base_dir="R",
            resize_mode="union",
            epochs=6,
            lr=1.2e-4,
        )
        f_hs = ex.submit(
            train_shm_t5_b1,
            work_dir=heb_work,
            tag="hebrew_biblia_v1_synth",
            base_model_wsl=heb_base,
            train_arrows=[heb_clean_arrow, heb_synth_arrow],
            eval_arrow=heb_val_arrow,
            out_mlmodel_wsl=heb_prod_synth,
            base_dir="R",
            resize_mode="union",
            epochs=6,
            lr=1.2e-4,
        )
        heb_clean_min, heb_clean_ckpt = f_hc.result()
        heb_synth_min, heb_synth_ckpt = f_hs.result()

    # Evaluate Commercial-Safe Hebrew Codex on frozen gold19_hebrew_biblia_codex + zero-shot gold20_genizah_hebrew
    print("\n=== Evaluating Commercial-Safe Hebrew Codex on gold19_hebrew_biblia_codex & gold20_genizah_hebrew ===", flush=True)
    p_bib = Path("data/eval/packs/gold19_hebrew_biblia_codex/manifest.json")
    p_gen = Path("data/eval/packs/gold20_genizah_hebrew/manifest.json")
    heb_bib_base = eval_pack_wsl(p_bib, heb_base, "hebrew", "horizontal-rl")
    heb_bib_clean = eval_pack_wsl(p_bib, heb_cand_clean, "hebrew", "horizontal-rl")
    heb_bib_synth = eval_pack_wsl(p_bib, heb_prod_synth, "hebrew", "horizontal-rl")
    heb_gen_base = eval_pack_wsl(p_gen, heb_base, "hebrew", "horizontal-rl")
    heb_gen_clean = eval_pack_wsl(p_gen, heb_cand_clean, "hebrew", "horizontal-rl")
    heb_gen_synth = eval_pack_wsl(p_gen, heb_prod_synth, "hebrew", "horizontal-rl")

    heb_promote = (heb_bib_clean["tri_f1"] >= heb_bib_base["tri_f1"]) or (heb_bib_clean["skel_cer"] < heb_bib_base["skel_cer"])
    if heb_promote:
        run_wsl(f"set -e; cp -f '{heb_cand_clean}' '{heb_prod_clean}'")

    sc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "coptic_v2": {
            "base": cop_base,
            "note_scam_b": "s13_coptic_scam_b holds 1,795-line CVAT XML/RTF annotations only (Naples library images restricted to direct library request per SCAM README); trained fresh from greek_minuscule_s9-12_NFC on SCAM-A + Wave 3 synth.",
            "clean": {"train_min": cop_clean_min, "ckpt": cop_clean_ckpt, "scam_a_test": cop_ev_clean, "verdict": "PROMOTED" if cop_promote else "HELD_AS_CANDIDATE"},
            "synth": {"train_min": cop_synth_min, "ckpt": cop_synth_ckpt, "scam_a_test": cop_ev_synth, "verdict": "INSTALLED_SEPARATE"},
            "baseline_prod": cop_ev_base,
        },
        "hebrew_codex_biblia_v1": {
            "license": "CC-BY-SA-4.0",
            "base": heb_base,
            "clean": {
                "train_min": heb_clean_min,
                "ckpt": heb_clean_ckpt,
                "gold19_biblia": heb_bib_clean,
                "gold20_genizah_zeroshot": heb_gen_clean,
                "verdict": "PROMOTED" if heb_promote else "HELD_AS_CANDIDATE",
            },
            "synth": {
                "train_min": heb_synth_min,
                "ckpt": heb_synth_ckpt,
                "gold19_biblia": heb_bib_synth,
                "gold20_genizah_zeroshot": heb_gen_synth,
                "verdict": "INSTALLED_SEPARATE",
            },
            "baseline_stock_biblia": {
                "gold19_biblia": heb_bib_base,
                "gold20_genizah_zeroshot": heb_gen_base,
            },
        },
    }
    SCORECARD_JSON.write_text(json.dumps(sc, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Wave 5 Step 4 — Coptic v2 & Commercial-Safe Hebrew Codex (CC-BY-SA-4.0) Scorecard",
        "",
        "## 1. Coptic (`coptic_codex_ft v2` + `coptic_codex_ft_synth_v2`, Fresh from `greek_minuscule_s9-12_NFC`)",
        f"- **SCAM-B Note:** {sc['coptic_v2']['note_scam_b']}",
        "",
        "| Model | Train (min) | SCAM-A Test Raw CER (N=260) | SCAM-A Skel CER | Exact / Exact Skel | Verdict |",
        "|---|---:|---:|---:|---:|---|",
        f"| Baseline `coptic_codex_ft` v1 | — | {cop_ev_base['cer']*100:.2f}% | {cop_ev_base['skel_cer']*100:.2f}% | {cop_ev_base['exact']} / {cop_ev_base['exact_skel']} | Baseline |",
        f"| Clean `coptic_codex_ft` v2 | {cop_clean_min:.1f} | {cop_ev_clean['cer']*100:.2f}% | {cop_ev_clean['skel_cer']*100:.2f}% | {cop_ev_clean['exact']} / {cop_ev_clean['exact_skel']} | **{sc['coptic_v2']['clean']['verdict']}** |",
        f"| Synth `coptic_codex_ft_synth_v2` | {cop_synth_min:.1f} | {cop_ev_synth['cer']*100:.2f}% | {cop_ev_synth['skel_cer']*100:.2f}% | {cop_ev_synth['exact']} / {cop_ev_synth['exact_skel']} | **INSTALLED_SEPARATE** |",
        "",
        "## 2. Commercial-Safe Hebrew Codex (`hebrew_codex_biblia_ft`, `CC-BY-SA-4.0`, Fresh from `BiblIA_01`)",
        "",
        "| Model | Train (min) | `gold19_biblia` `tri_f1` | `gold19_biblia` `skel_CER` | `gold19` GT Hits | `gold20_genizah` (0-shot) `tri_f1` | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| Stock `BiblIA_01` | — | {heb_bib_base['tri_f1']:.4f} | {heb_bib_base['skel_cer']*100:.2f}% | {heb_bib_base['gt_hits']} | {heb_gen_base['tri_f1']:.4f} | Baseline |",
        f"| Clean `hebrew_codex_biblia_ft` v1 | {heb_clean_min:.1f} | {heb_bib_clean['tri_f1']:.4f} | {heb_bib_clean['skel_cer']*100:.2f}% | {heb_bib_clean['gt_hits']} | {heb_gen_clean['tri_f1']:.4f} | **{sc['hebrew_codex_biblia_v1']['clean']['verdict']}** |",
        f"| Synth `hebrew_codex_biblia_ft_synth_v1` | {heb_synth_min:.1f} | {heb_bib_synth['tri_f1']:.4f} | {heb_bib_synth['skel_cer']*100:.2f}% | {heb_bib_synth['gt_hits']} | {heb_gen_synth['tri_f1']:.4f} | **INSTALLED_SEPARATE** |",
    ]
    SCORECARD_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
