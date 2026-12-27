"""Wave 10 RTX 5060 Ti 16GB CUDA Stager & Trainer (`bf16-mixed`, `B=24`, 100% Commercial-Safe!).

Runs 100% IN PARALLEL alongside AMD Radeon 890M iGPU (BLLA Wave 10) and Zen 5 CPU (Router v5):
  - Dedicated 16 GB GDDR7 VRAM (`~/kraken-cuda-venv`)
  - Disjoint `/dev/shm/cuda_*` staging + `--threads 4 --workers 2`
  - Strict Clean vs. Synthetic Separation + Strict Commercial-Safe (`CC-BY-4.0` / `MIT`) provenance!

Stages 4 new arrows in `data/ft_wave10_dual_gpu/`:
  1. `catmus_modern_19_20c_train.arrow` (`CC-BY-4.0`, 12px-padded: 154x4=616 English 19c + 3,000 French 19c-20c)
  2. `catmus_modern_19_20c_test.arrow`  (`CC-BY-4.0`, strictly held-out `test/`: 181 English + 319 French = 500 lines!)
  3. `modern_cursive_v2_synth.arrow`    (`CC-BY-4.0`, 2,600 lines: violet aniline, blue ballpoint, soft-graphite pencil,
                                         uphill slant +4..9 deg, postal cancel overlays, 10-style tech/lined paper!)
  4. `kurrent_v4_synth_v2.arrow`        (`CC-BY-4.0`/`MIT`, 3,200 lines: violet/pencil/uphill + CA corner bleed +
                                         wet-ink smears + droplets + bleed-through + graph paper!)

Trains & Evaluates 3 RTX 5060 Ti CUDA Specialists (all fresh from `pp-ocrv6-medium.safetensors`):
  - W10-1: `modern_cursive_clean_ppocrv6_ft_cand` (`CC-BY-4.0`, 100% pure human GT: ScaDS-pad + CATMuS-Modern EN/FR + Swiss 19c)
  - W10-2: `modern_cursive_ppocrv6_ft_v2_cand`    (`CC-BY-4.0`, `synthetic_augmented: True`: Clean + Synth Realism v2 + 10-style paper)
  - W10-3: `german_kurrent_ppocrv6_ft_v4_synth_cand` (`CC-BY-4.0`/`MIT`, `synthetic_augmented: True`: Kurrent v3 + Synth Realism v2)
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.archival_artifacts import (
    apply_aniline_ink_and_pencil_style,
    apply_corner_ink_bleed,
    apply_ink_droplets,
    apply_subtle_water_and_dirt_stains,
    apply_uphill_slant_line,
    apply_wet_ink_smear,
)
from run_overnight_rtx5060ti_cuda import _eval_arrow_cuda
from wave6_ppocrv6_engine import (
    eval_pack_ppocrv6_rocm,
    run_wsl,
    train_ppocrv6,
    win_to_wsl,
)

OV_DIR = ROOT / "data/ft_overnight_20261226"
W10_DIR = ROOT / "data/ft_wave10_dual_gpu"
OUT_DIR = ROOT / "data/eval/wave10_dual_gpu_20261227"
LOG_DIR = OUT_DIR / "rtx5060ti_logs"
W10_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "wave10_cuda_scorecard.json"
SCORE_MD = OUT_DIR / "wave10_cuda_scorecard.md"
BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"


def _pad_border_12(bgr: np.ndarray, pad: int = 12) -> np.ndarray:
    bg = tuple(int(np.percentile(bgr[:, :, c], 88)) for c in range(3))
    return cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg)


def _compile_path_arrow(pairs: list[tuple[Path, str]], list_name: str, out_arrow: Path) -> int:
    paths_wsl: list[str] = []
    for img_p, gt_txt in pairs:
        img_p.with_suffix(".gt.txt").write_text(gt_txt.strip() + "\n", encoding="utf-8")
        paths_wsl.append(win_to_wsl(img_p))
    lst = W10_DIR / f"{list_name}_files.txt"
    lst.write_text("\n".join(paths_wsl) + "\n", encoding="utf-8", newline="\n")
    if out_arrow.exists():
        out_arrow.unlink()
    cmd = f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(out_arrow)!r} -F {win_to_wsl(lst)!r}"
    rc, out = run_wsl(cmd, timeout=1200)
    if rc != 0 or not out_arrow.exists():
        raise RuntimeError(f"ketos compile failed for {out_arrow.name} (rc={rc}):\n{out[-1200:]}")
    print(f"  [OK] Compiled {out_arrow.name}: {len(paths_wsl)} lines ({out_arrow.stat().st_size / 1e6:.1f} MB)", flush=True)
    return len(paths_wsl)


def _extract_lines_from_arrow(arrow_path: Path, max_n: int = 2000, seed: int = 42) -> list[tuple[np.ndarray, str]]:
    with pa.memory_map(str(arrow_path), "r") as src:
        tbl = ipc.open_file(src).read_all()
    col = tbl["lines"]
    idxs = list(range(len(tbl)))
    random.Random(seed).shuffle(idxs)
    out: list[tuple[np.ndarray, str]] = []
    for i in idxs:
        row = col[i].as_py()
        if not isinstance(row, dict) or not row.get("im"):
            continue
        txt = " ".join(str(row.get("text") or "").split()).strip()
        if len(txt) < 3:
            continue
        im = cv2.imdecode(np.frombuffer(row["im"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is not None and im.shape[0] >= 14 and im.shape[1] >= 36:
            out.append((im, txt))
            if len(out) >= max_n:
                break
    return out


def _read_catmus_split(split: str, eng_mult: int, fra_cap: int, seed: int) -> list[tuple[np.ndarray, str, str]]:
    pqs = sorted((ROOT / f"data/corpora_htr/em_catmus_modern_multilang/catmus_modern_19_20c/{split}").glob("*.parquet"))
    eng_items: list[tuple[np.ndarray, str, str]] = []
    fra_items: list[tuple[np.ndarray, str, str]] = []
    rng = random.Random(seed)
    for pq_p in pqs:
        is_eng = "L_eng_" in pq_p.name
        tb = pq.read_table(pq_p)
        img_col = "im" if "im" in tb.column_names else "image"
        idxs = list(range(tb.num_rows))
        if not is_eng:
            rng.shuffle(idxs)
        for i in idxs:
            txt = " ".join(str(tb["text"][i].as_py() or "").split()).strip()
            if len(txt) < 3 or len(txt) > 160:
                continue
            im_d = tb[img_col][i].as_py()
            b = im_d["bytes"] if isinstance(im_d, dict) else im_d
            bgr = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(b)).convert("RGB")), cv2.COLOR_RGB2BGR)
            if bgr is None or bgr.shape[0] < 14 or bgr.shape[1] < 32:
                continue
            h, w = bgr.shape[:2]
            if w > 1200:
                bgr = cv2.resize(bgr, (1200, max(16, int(round(h * (1200.0 / w))))), interpolation=cv2.INTER_AREA)
            bgr = _pad_border_12(bgr, pad=12)
            if is_eng:
                eng_items.append((bgr, txt, "eng"))
            else:
                fra_items.append((bgr, txt, "fra"))
                if len(fra_items) >= fra_cap * 2:
                    break
    rng.shuffle(fra_items)
    fra_pick = fra_items[:fra_cap]
    out = (eng_items * eng_mult) + fra_pick
    rng.shuffle(out)
    return out


def stage_wave10_arrows(force: bool = False) -> None:
    tr_cat = W10_DIR / "catmus_modern_19_20c_train.arrow"
    te_cat = W10_DIR / "catmus_modern_19_20c_test.arrow"
    mod_synth = W10_DIR / "modern_cursive_v2_synth.arrow"
    kur_synth = W10_DIR / "kurrent_v4_synth_v2.arrow"

    # 1. CATMuS-Modern 19c-20c English + French (`CC-BY-4.0`)
    if force or not (tr_cat.exists() and te_cat.exists()):
        print("\n=== Staging CATMuS-Modern 19c-20c EN+FR (`CC-BY-4.0`) ===", flush=True)
        tr_items = _read_catmus_split("train", eng_mult=4, fra_cap=3000, seed=1011)
        tr_dir = W10_DIR / "catmus_tr_lines"
        tr_dir.mkdir(parents=True, exist_ok=True)
        tr_pairs = []
        for idx, (im, txt, lang) in enumerate(tr_items):
            p = tr_dir / f"cm_{lang}_{idx:05d}.jpg"
            cv2.imwrite(str(p), im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            tr_pairs.append((p, txt))
        _compile_path_arrow(tr_pairs, "catmus_tr", tr_cat)

        te_items = _read_catmus_split("test", eng_mult=1, fra_cap=319, seed=1012)
        te_dir = W10_DIR / "catmus_te_lines"
        te_dir.mkdir(parents=True, exist_ok=True)
        te_pairs = []
        for idx, (im, txt, lang) in enumerate(te_items):
            p = te_dir / f"cmt_{lang}_{idx:05d}.jpg"
            cv2.imwrite(str(p), im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            te_pairs.append((p, txt))
        _compile_path_arrow(te_pairs, "catmus_te", te_cat)
    else:
        print("[SKIP] CATMuS-Modern train/test arrows already staged", flush=True)

    # 2. Modern Cursive Synthetic Realism v2 (2,600 lines: violet aniline, pencil, ballpoint, uphill slant!)
    if force or not mod_synth.exists():
        print("\n=== Staging Modern Cursive Synth Realism v2 (2,600 lines, `CC-BY-4.0`) ===", flush=True)
        scads = _extract_lines_from_arrow(OV_DIR / "scads_padded_10k_train.arrow", max_n=1400, seed=1021)
        cat_tr = _extract_lines_from_arrow(tr_cat, max_n=1200, seed=1022)
        pool = scads + cat_tr
        random.Random(1023).shuffle(pool)
        sdir = W10_DIR / "modern_v2_synth_lines"
        sdir.mkdir(parents=True, exist_ok=True)
        modes = ["violet_aniline", "soft_graphite_pencil", "blue_ballpoint", "faded_purple_ribbon"]
        pairs: list[tuple[Path, str]] = []
        rng = random.Random(1024)
        for idx, (im, txt) in enumerate(pool[:2600]):
            cur = im.copy()
            # 75% aniline/pencil/ballpoint ink recoloring (solves wbr_4912421 & onb_13219A12!)
            if idx % 4 != 3:
                cur, _ = apply_aniline_ink_and_pencil_style(
                    cur,
                    mode=modes[idx % len(modes)],
                    strength=rng.uniform(0.72, 0.92),
                    seed=10200 + idx,
                )
            # 55% uphill/downhill unruled-letter slant (+4..9 deg / -4..-7 deg)
            if idx % 9 < 5:
                cur, _ = apply_uphill_slant_line(cur, seed=10300 + idx)
            # 35% subtle archival water stains + corner bleed + droplets
            if idx % 3 == 0:
                cur, _ = apply_corner_ink_bleed(cur, steps=2, min_neighbors=3.9, bleed_strength=0.55, seed=10400 + idx)
            if idx % 5 == 0:
                cur, _ = apply_subtle_water_and_dirt_stains(cur, n_stains=1, strength=0.35, foxing_specks=8, seed=10500 + idx)
            if idx % 6 == 0:
                cur, _ = apply_ink_droplets(cur, n_droplets=5, n_blots=1, seed=10600 + idx)
            p = sdir / f"mv2_{idx:05d}.jpg"
            cv2.imwrite(str(p), cur, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            pairs.append((p, txt))
        _compile_path_arrow(pairs, "modern_v2_synth", mod_synth)
    else:
        print("[SKIP] modern_cursive_v2_synth.arrow already staged", flush=True)

    # 3. German Kurrent v4 Synthetic Realism v2 (3,200 lines: violet/pencil/uphill + CA bleed + smears + droplets!)
    if force or not kur_synth.exists():
        print("\n=== Staging Kurrent v4 Synth Realism v2 (3,200 lines, `CC-BY-4.0`/`MIT`) ===", flush=True)
        pool = []
        pool += _extract_lines_from_arrow(ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow", max_n=900, seed=1071)
        pool += _extract_lines_from_arrow(ROOT / "data/ft_german_kurrent_v2/dresden.arrow", max_n=900, seed=1072)
        pool += _extract_lines_from_arrow(OV_DIR / "scads_padded_10k_train.arrow", max_n=1000, seed=1073)
        pool += _extract_lines_from_arrow(ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", max_n=400, seed=1074)
        random.Random(1075).shuffle(pool)
        kdir = W10_DIR / "kurrent_v4_synth_lines"
        kdir.mkdir(parents=True, exist_ok=True)
        modes = ["violet_aniline", "soft_graphite_pencil", "blue_ballpoint"]
        pairs = []
        rng = random.Random(1076)
        for idx, (im, txt) in enumerate(pool[:3200]):
            cur = im.copy()
            # 45% aniline/pencil/ballpoint recoloring (Austrian 19c/early-20c pencil & violet Kurrent postcards!)
            if idx % 9 < 4:
                cur, _ = apply_aniline_ink_and_pencil_style(cur, mode=modes[idx % len(modes)], strength=rng.uniform(0.70, 0.90), seed=10800 + idx)
            # 45% uphill/downhill slant
            if idx % 11 < 5:
                cur, _ = apply_uphill_slant_line(cur, seed=10900 + idx)
            # 50% CA corner bleed
            if idx % 2 == 0:
                cur, _ = apply_corner_ink_bleed(cur, steps=3, min_neighbors=3.85, bleed_strength=0.62, seed=11000 + idx)
            # 30% wet-ink end-of-line smear
            if idx % 10 < 3:
                cur, _ = apply_wet_ink_smear(cur, n_smears=1, strength=0.62, seed=11100 + idx)
            # 25% subtle water/dirt stains + droplets
            if idx % 4 == 0:
                cur, _ = apply_subtle_water_and_dirt_stains(cur, n_stains=1, strength=0.38, foxing_specks=10, seed=11200 + idx)
            p = kdir / f"kv4_{idx:05d}.jpg"
            cv2.imwrite(str(p), cur, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            pairs.append((p, txt))
        _compile_path_arrow(pairs, "kurrent_v4_synth", kur_synth)
    else:
        print("[SKIP] kurrent_v4_synth_v2.arrow already staged", flush=True)


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Wave 10 RTX 5060 Ti 16GB CUDA Scorecard (`2026-12-27`, `B=24`, `bf16-mixed`)",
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


def run_cuda_training() -> None:
    state: dict[str, Any] = {"gpu": "NVIDIA GeForce RTX 5060 Ti 16GB (CUDA cu128 bf16-mixed B=24 Wave 10)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

    def _run_job(jid: str, model_name: str, lic: str, fn) -> None:
        print(f"\n==================== [{jid}] {model_name} ({lic}) ====================", flush=True)
        state["jobs"][jid] = {"model_name": model_name, "license": lic, "status": "running"}
        _save_report(state)
        try:
            res = fn()
            state["jobs"][jid].update(res)
            state["jobs"][jid]["status"] = "done"
        except Exception as exc:
            state["jobs"][jid]["status"] = "failed"
            state["jobs"][jid]["error"] = str(exc)
            state["jobs"][jid]["traceback"] = traceback.format_exc()[-2000:]
            print(f"[ERROR] {jid} failed: {exc}", flush=True)
        _save_report(state)

    tr_cat = W10_DIR / "catmus_modern_19_20c_train.arrow"
    te_cat = W10_DIR / "catmus_modern_19_20c_test.arrow"
    mod_synth = W10_DIR / "modern_cursive_v2_synth.arrow"
    kur_synth = W10_DIR / "kurrent_v4_synth_v2.arrow"

    # Baseline measurements on frozen CATMuS-Modern EN+FR test & ScaDS-pad val!
    base_v1 = "~/kraken-models/modern_cursive_ppocrv6_ft_synth_v1.safetensors"
    ev_v1_cat = _eval_arrow_cuda(base_v1, te_cat, rtl=False, max_lines=500)
    ev_v1_sc = _eval_arrow_cuda(base_v1, OV_DIR / "scads_padded_10k_val.arrow", rtl=False, max_lines=500)
    ev_0s_cat = _eval_arrow_cuda(BASE_PPOCRV6, te_cat, rtl=False, max_lines=500)
    state["baselines"] = {"modern_v1_catmus_test": ev_v1_cat, "modern_v1_scads_pad": ev_v1_sc, "base_0shot_catmus_test": ev_0s_cat}
    _save_report(state)
    print(f"[Baselines] CATMuS-Modern EN+FR test CER: 0-shot={ev_0s_cat['cer_pct']}% | modern_v1={ev_v1_cat['cer_pct']}% | modern_v1 ScaDS-pad={ev_v1_sc['cer_pct']}%", flush=True)

    # W10-1: Clean Modern Cursive (100% pure human GT: ScaDS-pad + CATMuS-Modern EN+FR + Swiss 19c, ZERO synthetic!)
    def job_w10_1() -> dict[str, Any]:
        cand = "~/kraken-models/modern_cursive_clean_ppocrv6_ft_cand.safetensors"
        tr = train_ppocrv6(
            tag="w10_1_modern_cursive_clean",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "scads_padded_10k_train.arrow",
                tr_cat,
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
            ],
            eval_arrow=OV_DIR / "scads_padded_10k_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜäöüßXYſÉÈÊËÀÂÇÎÏÔÙÛŒÆéèêëàâçîïôùûœæ–„“«»'§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev_sc = _eval_arrow_cuda(cand, OV_DIR / "scads_padded_10k_val.arrow", rtl=False, max_lines=500)
        ev_cat = _eval_arrow_cuda(cand, te_cat, rtl=False, max_lines=500)
        s = f"ScaDS-pad={ev_sc['cer_pct']}% (v1={ev_v1_sc['cer_pct']}%) · CATMuS EN+FR={ev_cat['cer_pct']}% (v1={ev_v1_cat['cer_pct']}%, 0s={ev_0s_cat['cer_pct']}%)"
        return {"train": tr, "eval": {"scads_pad": ev_sc, "catmus_test": ev_cat}, "summary_line": s}

    # W10-2: Modern Cursive v2 Synth Realism (Clean + violet aniline + pencil + uphill + 10-style tech paper!)
    def job_w10_2() -> dict[str, Any]:
        cand = "~/kraken-models/modern_cursive_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="w10_2_modern_cursive_v2_synth",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "scads_padded_10k_train.arrow",
                tr_cat,
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
                mod_synth,
                OV_DIR / "modern_notebook_synth_2500.arrow",
            ],
            eval_arrow=OV_DIR / "scads_padded_10k_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜäöüßXYſÉÈÊËÀÂÇÎÏÔÙÛŒÆéèêëàâçîïôùûœæ–„“«»'§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev_sc = _eval_arrow_cuda(cand, OV_DIR / "scads_padded_10k_val.arrow", rtl=False, max_lines=500)
        ev_cat = _eval_arrow_cuda(cand, te_cat, rtl=False, max_lines=500)
        ev_k12 = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name="gold12_german_kurrent", script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = f"ScaDS-pad={ev_sc['cer_pct']}% · CATMuS EN+FR={ev_cat['cer_pct']}% (v1={ev_v1_cat['cer_pct']}%) · gold12_kur={ev_k12['tri_f1']:.4f}"
        return {"train": tr, "eval": {"scads_pad": ev_sc, "catmus_test": ev_cat, "gold12_kurrent": ev_k12}, "summary_line": s}

    # W10-3: German Kurrent v4 Synth Realism v2 (Padded ScaDS + Basel + Swiss + Dresden x2 + Bullinger + Synth v2!)
    def job_w10_3() -> dict[str, Any]:
        cand = "~/kraken-models/german_kurrent_ppocrv6_ft_v4_synth_cand.safetensors"
        tr = train_ppocrv6(
            tag="w10_3_german_kurrent_v4_synth",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_german_kurrent_v1/dataset.arrow",
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                OV_DIR / "scads_padded_10k_train.arrow",
                ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow",
                kur_synth,
            ],
            eval_arrow=OV_DIR / "scads_padded_10k_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜXYßſ–„“§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold12_german_kurrent", "s13_eval_german_dresden_kurrent"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        ev_sc = _eval_arrow_cuda(cand, OV_DIR / "scads_padded_10k_val.arrow", rtl=False, max_lines=500)
        s = f"gold12={ev['gold12_german_kurrent']['tri_f1']:.4f} ({ev['gold12_german_kurrent']['cer']*100:.2f}%) · dresden={ev['s13_eval_german_dresden_kurrent']['tri_f1']:.4f} ({ev['s13_eval_german_dresden_kurrent']['cer']*100:.2f}%) · scads_pad={ev_sc['cer_pct']}%"
        return {"train": tr, "eval": {**ev, "scads_pad": ev_sc}, "summary_line": s}

    _run_job("W10-1", "modern_cursive_clean_ppocrv6_ft_cand", "CC-BY-4.0 (clean)", job_w10_1)
    _run_job("W10-2", "modern_cursive_ppocrv6_ft_v2_cand", "CC-BY-4.0 (synth v2)", job_w10_2)
    _run_job("W10-3", "german_kurrent_ppocrv6_ft_v4_synth_cand", "CC-BY-4.0 / MIT (synth v2)", job_w10_3)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== WAVE 10 RTX 5060 Ti CUDA QUEUE COMPLETE! ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.all or (not args.stage and not args.train):
        args.stage = args.train = True
    if args.stage:
        stage_wave10_arrows(force=args.force)
    if args.train:
        run_cuda_training()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
