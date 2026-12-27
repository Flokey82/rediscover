"""Zero-Leakage Evaluation for GPU-6 (`blla_wave8_commercial` + GroupNorm Soup) & Wild German Spot-Check."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_wave4_blla_ab import PACKS
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.eval_matrix import score_prediction_vs_gt
from run_wave7_blla_commercial import CATENA_PAGES, EVAL_WSL_WORKER, STRESS_WSL_CODE

ROCM_PY = "/home/frohrweck/kraken-rocm-venv/bin/python"
W6_WSL = "/home/frohrweck/kraken-models/blla_wave6_commercial.mlmodel"
W7_WSL = "/home/frohrweck/kraken-models/blla_wave7_commercial.mlmodel"
W8_WSL = "/home/frohrweck/kraken-models/blla_wave8_commercial_cand.mlmodel"
W8_SOUP_WSL = "/home/frohrweck/kraken-models/blla_wave8_soup_cand.mlmodel"

OUT_JSON = ROOT / "data/eval/wave8_blla_commercial_ab.json"
OUT_MD = ROOT / "data/eval/wave8_blla_commercial_ab.md"


def _run_rocm_py(code: str, *args: str, timeout: int = 1800) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as f:
        f.write(code)
        py_win = Path(f.name)
    try:
        py_wsl = windows_to_wsl_path(py_win)
        arg_str = " ".join(f"'{a}'" for a in args)
        cmd = (
            "export HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 "
            "MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1; "
            f"{ROCM_PY} '{py_wsl}' {arg_str}"
        )
        r = subprocess.run(["wsl", "--", "bash", "-lc", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"WSL python failed (rc={r.returncode}):\n{r.stdout[-800:]}\n{r.stderr[-1200:]}")
        return r.stdout
    finally:
        py_win.unlink(missing_ok=True)


def build_groupnorm_soup(alpha_w6: float = 0.55) -> None:
    """Create drift-free GroupNorm Model Soup: alpha_w6 * Wave6 + (1 - alpha_w6) * Wave8."""
    code = f"""
import torch
from kraken.lib import vgsl

m6 = vgsl.TorchVGSLModel.load_model({W6_WSL!r})
m8 = vgsl.TorchVGSLModel.load_model({W8_WSL!r})
sd6 = m6.nn.state_dict()
sd8 = m8.nn.state_dict()
a = {alpha_w6}
merged = {{}}
for k in sd6:
    if sd6[k].is_floating_point():
        merged[k] = a * sd6[k] + (1.0 - a) * sd8[k]
    else:
        merged[k] = sd6[k]
m8.nn.load_state_dict(merged)
# Kraken 7 save_model fix (Lesson #14): wrap model_type as list!
m8.model_type = ["segmentation"]
m8.save_model({W8_SOUP_WSL!r})
print("SAVED_SOUP=" + {W8_SOUP_WSL!r})
"""
    out = _run_rocm_py(code, timeout=180)
    print(out.strip())


def eval_blla_models() -> dict[str, Any]:
    models = {
        "blla_wave7_commercial": W7_WSL,
        "blla_wave8_commercial_cand": W8_WSL,
        "blla_wave8_soup_cand": W8_SOUP_WSL,
    }
    results: dict[str, dict[str, Any]] = {}

    for pack_cfg in PACKS:
        pack_name = pack_cfg["pack_id"]
        pack_dir = ROOT / "data/eval/packs" / pack_name
        manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        items = manifest if isinstance(manifest, list) else manifest.get("items", manifest.get("pages", []))
        req_items = []
        gt_by_id = {}
        for it in items:
            rel = it.get("image_path") or it.get("image") or ""
            ip = (pack_dir / rel) if (pack_dir / rel).exists() else (ROOT / rel)
            iid = str(it.get("item_id") or it.get("id") or ip.stem)
            gt = str(it.get("gt_text") or it.get("ground_truth") or "")
            if ip.exists() and gt.strip():
                req_items.append({"item_id": iid, "wsl_img": windows_to_wsl_path(ip)})
                gt_by_id[iid] = gt

        results[pack_name] = {}
        for mname, mpath in models.items():
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fi, \
                 tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fo:
                req_p, res_p = Path(fi.name), Path(fo.name)
            try:
                req_p.write_text(
                    json.dumps({
                        "seg_model": mpath,
                        "rec_model": pack_cfg["rec_model"],
                        "text_direction": pack_cfg["text_direction"],
                        "items": req_items,
                    }),
                    encoding="utf-8",
                )
                _run_rocm_py(EVAL_WSL_WORKER, windows_to_wsl_path(req_p), windows_to_wsl_path(res_p), timeout=900)
                preds = json.loads(res_p.read_text(encoding="utf-8"))
            finally:
                req_p.unlink(missing_ok=True)
                res_p.unlink(missing_ok=True)

            tri_f1s, cers, skels, hits = [], [], [], 0
            for pr in preds:
                gt = gt_by_id[pr["item_id"]]
                sc = score_prediction_vs_gt(pr["text"], gt, script=pack_cfg["script"])
                tri_f1s.append(sc["tri_f1"])
                cers.append(sc["cer"])
                skels.append(sc["skel_cer"])
                hits += int(sc.get("gt_word_hits", 0))
            n = max(1, len(tri_f1s))
            summary = {
                "n_pages": len(tri_f1s),
                "tri_f1": round(sum(tri_f1s) / n, 4),
                "cer": round(sum(cers) / n, 4),
                "skel_cer": round(sum(skels) / n, 4),
                "gt_word_hits": hits,
            }
            results[pack_name][mname] = summary
            print(f"BLLA | {pack_name:34s} | {mname:28s}: tri_f1={summary['tri_f1']:.4f} cer={summary['cer']*100:.2f}% hits={hits}")

    # Quick Catena 2-region separation check (p280, p440)
    catena_code = """
import json, sys
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.lib import vgsl

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
out = {}
for mname, mp in req["models"].items():
    net = vgsl.TorchVGSLModel.load_model(mp)
    out[mname] = {}
    for pid, ip in req["pages"].items():
        im = Image.open(ip).convert("RGB")
        seg = blla.segment(im, model=net, text_direction="horizontal-lr", device=dev)
        n_reg = sum(len(v) for v in (seg.regions or {}).values()) if isinstance(seg.regions, dict) else len(seg.regions or [])
        out[mname][pid] = {"regions": n_reg, "lines": len(seg.lines)}
Path(sys.argv[2]).write_text(json.dumps(out), encoding="utf-8")
"""
    c_pages = {p.parent.name.split("_")[-1]: windows_to_wsl_path(p) for p in CATENA_PAGES if p.exists() and p.parent.name.endswith(("p280", "p440"))}
    catena_res = {}
    if c_pages:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fi, \
             tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fo:
            req_p, res_p = Path(fi.name), Path(fo.name)
        try:
            req_p.write_text(json.dumps({"models": models, "pages": c_pages}), encoding="utf-8")
            _run_rocm_py(catena_code, windows_to_wsl_path(req_p), windows_to_wsl_path(res_p), timeout=300)
            catena_res = json.loads(res_p.read_text(encoding="utf-8"))
            print("CATENA CHECK:", json.dumps(catena_res))
        finally:
            req_p.unlink(missing_ok=True)
            res_p.unlink(missing_ok=True)

    return {"packs": results, "catena": catena_res}


def eval_wild_german_spotcheck() -> dict[str, Any]:
    """Quick ROCm GPU spot-check of Kurrent v2 & Kanzlei v1 on wild Wave 7 & Fuggerzeitungen folios."""
    wild_dir = ROOT / "data/scans/diverse_stress_wave7_kurrent"
    samples = []
    for p in sorted(wild_dir.glob("*.jpg")) if wild_dir.exists() else []:
        samples.append({"id": p.stem, "img_wsl": windows_to_wsl_path(p)})
    # Also add 1 Fuggerzeitung folio if present
    fug = ROOT / "data/scans/fuggerzeitungen_sample/c0036.jpg"
    if not fug.exists():
        fugs = sorted(ROOT.glob("data/scans/**/c0036*.jpg"))
        if fugs:
            fug = fugs[0]
    if fug.exists():
        samples.append({"id": "fugger_c0036", "img_wsl": windows_to_wsl_path(fug)})
    if not samples:
        print("No wild German spot-check images found.")
        return {}

    spot_code = """
import json, os, sys
from pathlib import Path
from PIL import Image
import torch
from kraken import blla, rpred
from kraken.lib import vgsl
from kraken.models import load_models

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(req["seg_model"]))

# Segment once per page
segs = {}
imgs = {}
for s in req["samples"]:
    im = Image.open(s["img_wsl"]).convert("RGB")
    imgs[s["id"]] = im
    segs[s["id"]] = blla.segment(im, model=seg_net, text_direction="horizontal-lr", device=dev)

out = {s["id"]: {} for s in req["samples"]}
for mname, mp in req["models"].items():
    rec_net = load_models(os.path.expanduser(mp), tasks=["recognition"])[0]
    for s in req["samples"]:
        sid = s["id"]
        lines, confs = [], []
        for r in rpred.rpred(rec_net, imgs[sid], segs[sid], device=dev):
            if r.prediction and r.prediction.strip():
                lines.append(r.prediction.strip())
            if r.confidences:
                confs.append(sum(r.confidences) / max(1, len(r.confidences)))
        out[sid][mname] = {
            "n_lines": len(lines),
            "mean_conf": round(sum(confs) / max(1, len(confs)), 4) if confs else 0.0,
            "preview": " | ".join(lines[:3])[:220],
        }
Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
"""
    # Keep top 5 diverse wild samples (Schiele, Dachs, DVA graph, Wellcome MS.88, Fugger c0036)
    pick_keys = ("schiele", "dachs", "4239875", "ms88", "ms_88", "cpg260", "fugger")
    picked = [s for s in samples if any(k in s["id"].lower() for k in pick_keys)] or samples[:5]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fi, \
         tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fo:
        req_p, res_p = Path(fi.name), Path(fo.name)
    try:
        req_p.write_text(
            json.dumps({
                "seg_model": W7_WSL,
                "samples": picked[:6],
                "models": {
                    "kurrent_v2_cand": "~/kraken-models/german_kurrent_ppocrv6_ft_v2_cand.safetensors",
                    "kurrent_v1": "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors",
                    "kanzlei_v1_cand": "~/kraken-models/german_kanzlei_ppocrv6_ft_cand.safetensors",
                    "ppocrv6_0shot": "~/kraken-models/pp-ocrv6-medium.safetensors",
                },
            }),
            encoding="utf-8",
        )
        _run_rocm_py(spot_code, windows_to_wsl_path(req_p), windows_to_wsl_path(res_p), timeout=600)
        res = json.loads(res_p.read_text(encoding="utf-8"))
        for sid, mres in res.items():
            print(f"\nWILD {sid}:")
            for mn, rv in mres.items():
                print(f"  {mn:18s}: conf={rv['mean_conf']:.4f} ({rv['n_lines']}L) -> {rv['preview'][:115]}")
        return res
    finally:
        req_p.unlink(missing_ok=True)
        res_p.unlink(missing_ok=True)


def main() -> None:
    build_groupnorm_soup(alpha_w6=0.55)
    blla_res = eval_blla_models()
    wild_res = eval_wild_german_spotcheck()

    payload = {"blla": blla_res, "wild_german": wild_res}
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# GPU-6: `blla_wave8_commercial` + GroupNorm Soup — Zero-Leakage A/B Scorecard (`CC-BY-4.0`)",
        "",
        "| Eval Pack | Model | tri_f1 | CER | skel_CER | GT Hits |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for pname, mdict in blla_res["packs"].items():
        for mname, r in mdict.items():
            md.append(f"| `{pname}` | `{mname}` | {r['tri_f1']:.4f} | {r['cer']*100:.2f}% | {r['skel_cer']*100:.2f}% | {r['gt_word_hits']} |")
    md.append("")
    md.append(f"**Catena `AN III 11` (`p280`/`p440`):** `{json.dumps(blla_res['catena'])}`")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
