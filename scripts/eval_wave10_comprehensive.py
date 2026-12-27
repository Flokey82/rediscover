"""Wave 10 Comprehensive Zero-Leakage A/B & Real Round 1-8 Stress Evaluator.

Runs on RTX 5060 Ti CUDA (`~/kraken-cuda-venv`) after BLLA Wave 10 (ROCm) + HTR Wave 10 (CUDA)
finish, evaluating:
  1. BLLA Wave 7 vs. BLLA Wave 10 Commercial vs. BLLA Wave 10 Soup on:
     - Frozen `gold20_arabic_regional` (w/ `arabic_documentary_ft`)
     - Frozen `gold20_genizah_hebrew` (w/ `hebrew_genizah_ft`)
     - Frozen `s13_eval_german_bbaw_waterdamaged` (w/ `german_kurrent_ppocrv6_ft`)
     - Real Round 1-8 wild stress gallery (raw mounted papyri, postal cancel envelope, wide-gap letter!)
  2. Modern Cursive v1 vs. Modern Cursive Clean vs. Modern Cursive v2 Synth on:
     - `wbr_4912421_c0001.jpg` (1882 pale violet English cursive)
     - `onb_13219A12_c0001.jpg` (1922 uphill soft-graphite pencil German)
  3. German Kurrent v3 / v3_synth vs. German Kurrent v4_synth on:
     - `onb_13254892_c0001.jpg` (1798 Rosenbaum cramped Kurrent + Antiqua diary)
     - `wbr_4354603_c0001.jpg` (wide-word-spaced airy Kurrent letter)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import (
    CUDA_ENV,
    CUDA_PY,
    eval_pack_ppocrv6_rocm,
    run_wsl,
    win_to_wsl,
)

OUT_DIR = ROOT / "data/eval/wave10_dual_gpu_20261227"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _find_scan(stem: str) -> Path | None:
    hits = [
        p
        for p in (ROOT / "data/scans").glob(f"onb_*/**/*{stem}*.jpg")
        if not p.name.startswith("prep_")
    ]
    return sorted(hits)[0] if hits else None


def _bench_blla_on_wild(seg_models: dict[str, str], images: list[tuple[str, Path]]) -> dict[str, Any]:
    """Run all candidate BLLA models on the Round 1-8 wild images and report line counts + bottom-tag hit count."""
    spec = [{"id": cid, "path": win_to_wsl(p)} for cid, p in images]
    py = f"""
import json, os, time
from PIL import Image
from kraken import blla
from kraken.lib import vgsl

seg_models = {json.dumps(seg_models)}
items = {json.dumps(spec)}
out = {{}}
for sname, spath in seg_models.items():
    p_exp = os.path.expanduser(spath)
    if not os.path.exists(p_exp):
        out[sname] = {{"error": f"missing {{p_exp}}"}}
        continue
    model = vgsl.TorchVGSLModel.load_model(p_exp)
    rows = []
    for it in items:
        im = Image.open(it["path"]).convert("RGB")
        w, h = im.size
        t0 = time.perf_counter()
        seg = blla.segment(im, model=model, device="cpu")
        dt = time.perf_counter() - t0
        lines = seg.lines or []
        # Count lines falling in bottom 22% (museum shelfmark tag zone on mounted papyri!)
        bot_lines = 0
        for ln in lines:
            bl = getattr(ln, "baseline", None) or []
            if bl:
                ym = sum(pt[1] for pt in bl) / len(bl)
                if ym >= h * 0.76:
                    bot_lines += 1
        rows.append({{"id": it["id"], "n_lines": len(lines), "bottom_zone_lines": bot_lines, "sec": round(dt, 2)}})
    out[sname] = rows
print("WILD_BLLA_JSON=" + json.dumps(out))
"""
    rc, out = run_wsl(f"OMP_NUM_THREADS=4 ~/kraken-venv/bin/python - <<'PY'\n{py}\nPY", timeout=900)
    if rc != 0:
        raise RuntimeError(f"Wild BLLA bench failed (rc={rc}):\n{out[-1200:]}")
    for ln in reversed(out.splitlines()):
        if ln.startswith("WILD_BLLA_JSON="):
            return json.loads(ln.split("=", 1)[1])
    raise RuntimeError("WILD_BLLA_JSON missing")


def _bench_htr_on_wild(
    seg_wsl: str,
    models: dict[str, str],
    images: list[tuple[str, Path]],
) -> dict[str, Any]:
    """Run candidate PP-OCRv6 models on wild Round 1-8 letters via RTX 5060 Ti CUDA and capture conf + sample text."""
    spec = [{"id": cid, "path": win_to_wsl(p)} for cid, p in images]
    py = f"""
import json, os, time
from PIL import Image
import torch
from kraken import blla
from kraken.lib import vgsl
from kraken.configs import RecognitionInferenceConfig
from kraken.models import load_models

seg_model = vgsl.TorchVGSLModel.load_model(os.path.expanduser({seg_wsl!r}))
items = {json.dumps(spec)}
segs = {{}}
ims = {{}}
for it in items:
    im = Image.open(it["path"]).convert("RGB")
    ims[it["id"]] = im
    segs[it["id"]] = blla.segment(im, model=seg_model, device="cpu")

models = {json.dumps(models)}
out = {{}}
for mname, mpath in models.items():
    p_exp = os.path.expanduser(mpath)
    if not os.path.exists(p_exp):
        out[mname] = {{"error": f"missing {{p_exp}}"}}
        continue
    net = load_models(p_exp, tasks=["recognition"])[0]
    net.prepare_for_inference(RecognitionInferenceConfig(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        device=1 if torch.cuda.is_available() else "auto",
        precision="32-true",
        num_threads=4,
        num_line_workers=0,
        batch_size=16,
        bidi_reordering="L",
    ))
    rows = []
    for it in items:
        cid = it["id"]
        recs = list(net.predict(ims[cid], segs[cid]))
        confs = [sum(r.confidences) / max(1, len(r.confidences)) for r in recs if getattr(r, "confidences", None)]
        texts = [r.prediction.strip() for r in recs if r.prediction.strip()]
        mean_c = round(sum(confs) / max(1, len(confs)), 4) if confs else 0.0
        rows.append({{
            "id": cid,
            "n_lines": len(recs),
            "n_nonempty": len(texts),
            "mean_conf": mean_c,
            "sample_lines": texts[:5],
        }})
    out[mname] = rows
print("WILD_HTR_JSON=" + json.dumps(out, ensure_ascii=False))
"""
    rc, out = run_wsl(f"{CUDA_ENV} && {CUDA_PY} - <<'PY'\n{py}\nPY", timeout=900)
    if rc != 0:
        raise RuntimeError(f"Wild HTR bench failed (rc={rc}):\n{out[-1200:]}")
    for ln in reversed(out.splitlines()):
        if ln.startswith("WILD_HTR_JSON="):
            return json.loads(ln.split("=", 1)[1])
    raise RuntimeError("WILD_HTR_JSON missing")


def main() -> int:
    report: dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 1. BLLA Wave 7 vs Wave 10 vs Wave 10 Soup on frozen gold packs!
    blla_cands = {
        "blla_wave7_commercial": "~/kraken-models/blla_wave7_commercial.mlmodel",
        "blla_wave10_commercial_cand": "~/kraken-models/blla_wave10_commercial_cand.mlmodel",
        "blla_wave10_soup_cand": "~/kraken-models/blla_wave10_soup_cand.mlmodel",
    }
    blla_gold: dict[str, Any] = {}
    gold_tasks = [
        ("gold20_arabic_regional", "~/kraken-models/arabic_documentary_ppocrv6_ft.safetensors", "arabic", True),
        ("gold20_genizah_hebrew", "~/kraken-models/hebrew_genizah_ppocrv6_ft.safetensors", "hebrew", True),
        ("s13_eval_german_bbaw_waterdamaged", "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors", "latin", False),
    ]
    print("=== 1. BLLA Frozen Gold Pack A/B ===", flush=True)
    for bname, bpath in blla_cands.items():
        blla_gold[bname] = {}
        for pk, rec_m, sc, rtl in gold_tasks:
            res = eval_pack_ppocrv6_rocm(
                model_wsl=rec_m,
                pack_name=pk,
                script=sc,
                rtl=rtl,
                seg_model_wsl=bpath,
                use_gpu_rec=True,
                backend="cuda",
            )
            blla_gold[bname][pk] = res
            print(f"  {bname:28s} | {pk:34s} | tri_f1={res['tri_f1']:.4f} | cer={res['cer']*100:.2f}% | lines={res.get('pred_lines', '?')}", flush=True)
    report["blla_gold"] = blla_gold

    # 2. BLLA on Real Round 1-8 Wild Stress Scans (NO Stage-0 crop — testing raw BLLA tag-immunity!)
    wild_blla_stems = [
        ("pap_arabic_raw", "131AA948"),
        ("pap_coptic1_raw", "1322C052"),
        ("pap_coptic2_raw", "131BC783"),
        ("postal_cancel_env", "13225E56"),
        ("wide_gap_letter", "4354603"),
        ("violet_en_letter", "4912421"),
    ]
    wild_blla_imgs = [(cid, p) for cid, st in wild_blla_stems if (p := _find_scan(st)) is not None]
    print("\n=== 2. BLLA Real Round 1-8 Wild Stress ===", flush=True)
    report["blla_wild"] = _bench_blla_on_wild(blla_cands, wild_blla_imgs)
    for bname, rows in report["blla_wild"].items():
        print(f"  [{bname}]", flush=True)
        for r in rows if isinstance(rows, list) else []:
            print(f"    {r['id']:20s}: lines={r['n_lines']:3d} | bottom_tag_lines={r['bottom_zone_lines']:2d} | {r['sec']}s", flush=True)

    # 3. HTR Wave 10 vs Wave 9 on Real Round 1-8 Difficult Letters!
    wild_htr_stems = [
        ("wbr_4912421_violet_en", "4912421"),
        ("onb_13219A12_pencil_uphill", "13219A12"),
        ("onb_13254892_rosenbaum_kur", "13254892"),
        ("wbr_4354603_airy_letter", "4354603"),
    ]
    wild_htr_imgs = [(cid, p) for cid, st in wild_htr_stems if (p := _find_scan(st)) is not None]
    htr_models = {
        "modern_v1_prod": "~/kraken-models/modern_cursive_ppocrv6_ft_synth_v1.safetensors",
        "modern_clean_cand": "~/kraken-models/modern_cursive_clean_ppocrv6_ft_cand.safetensors",
        "modern_v2_synth_cand": "~/kraken-models/modern_cursive_ppocrv6_ft_v2_cand.safetensors",
        "kurrent_v3_prod": "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors",
        "kurrent_v3_synth_prod": "~/kraken-models/german_kurrent_ppocrv6_ft_synth_v1.safetensors",
        "kurrent_v4_synth_cand": "~/kraken-models/german_kurrent_ppocrv6_ft_v4_synth_cand.safetensors",
    }
    print("\n=== 3. HTR Wave 10 vs Wave 9 on Real Round 1-8 Letters ===", flush=True)
    report["htr_wild"] = _bench_htr_on_wild(blla_cands["blla_wave7_commercial"], htr_models, wild_htr_imgs)
    for mname, rows in report["htr_wild"].items():
        print(f"  [{mname}]", flush=True)
        for r in rows if isinstance(rows, list) else []:
            samp = " / ".join(r["sample_lines"][:2])[:110]
            print(f"    {r['id']:28s}: conf={r['mean_conf']:.3f} ({r['n_nonempty']}/{r['n_lines']}L) | {samp}", flush=True)

    out_fp = OUT_DIR / "wave10_comprehensive_eval.json"
    out_fp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved comprehensive Wave 10 evaluation -> {out_fp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
