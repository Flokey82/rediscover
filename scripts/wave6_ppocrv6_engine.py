"""Wave 6 Shared Engine — Script-Pruned Kraken 7 PP-OCRv6 Training & Zero-Leakage A/B Evaluation.

Validated Radeon 890M ROCm + Zen 5 AVX-512 BF16 recipes (`data/eval/wave6_rocm_calibration.md`):
  - Primary GPU slot (`device="rocm_fp16"`): `~/kraken-rocm-venv/bin/ketos -d cuda:0 --precision 16-mixed`
    with `TORCH_COMPILE_DISABLE=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 MIOPEN_FIND_MODE=FAST`
    (`3.8 lines/s` at `mw=1024`, ~0% CPU usage, zero CRD lag).
  - Companion CPU slot (`device="cpu_bf16"`): `~/kraken-rocm-venv/bin/ketos -d cpu --precision bf16-mixed --threads 8`
    (`2.6 lines/s` on Zen 5 AVX-512 BF16 — runs cleanly in parallel with the GPU slot!).
  - Script-Pruned Warm Start (`prune_ppocrv6_to_arrows`): slices `pp-ocrv6-medium.safetensors` (`1,623` classes)
    down to the exact NFD alphabet of the target script's `.arrow` datasets while retaining 100% of pretrained
    `HGNet + SVTR` backbone + target-script CTC projection weights, eliminating cross-script leakage and
    shrinking NRTR/CTC softmax by 10-25x.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ROCM_ENV = (
    "export HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 "
    "MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1"
)
# Inference uses variable line widths: omitting AOTRITON avoids per-width kernel JIT (4.19s/p vs 60s/p!)
ROCM_INF_ENV = (
    "export HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 "
    "MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1"
)
ROCM_PY = "~/kraken-rocm-venv/bin/python"
ROCM_KETOS = "~/kraken-rocm-venv/bin/ketos"
CUDA_ENV = "export TORCH_COMPILE_DISABLE=1"
CUDA_PY = "~/kraken-cuda-venv/bin/python"
CUDA_KETOS = "~/kraken-cuda-venv/bin/ketos"


def win_to_wsl(p: Path | str) -> str:
    s = str(Path(p).resolve())
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


def run_wsl(cmd: str, timeout: int = 7200) -> tuple[int, str]:
    proc = subprocess.run(
        ["wsl", "--", "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()


def prune_ppocrv6_to_arrows(
    *,
    base_model_wsl: str,
    train_arrows: list[Path],
    out_pruned_wsl: str,
    extra_chars: str = "",
) -> dict[str, Any]:
    """Build a script-pruned warm-start `.safetensors` retaining 100% of pretrained backbone + target-script weights."""
    wsl_arrows = [win_to_wsl(a) for a in train_arrows]
    py_code = f"""
import json, os, unicodedata
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
from kraken.models import load_models
from kraken.models.writers import write_safetensors
from kraken.lib.codec import PytorchCodec

base_path = os.path.expanduser({base_model_wsl!r})
out_path = os.path.expanduser({out_pruned_wsl!r})
arrows = {wsl_arrows!r}
extra_chars = {extra_chars!r}

chars = set(unicodedata.normalize("NFD", extra_chars))
n_rows = 0
for ap in arrows:
    with pa.memory_map(ap, "r") as src:
        try:
            reader = ipc.open_file(src)
            tbl = reader.read_all()
        except Exception:
            src.seek(0)
            reader = ipc.open_stream(src)
            tbl = reader.read_all()
    col = None
    if "text" in tbl.column_names:
        col = tbl["text"]
    elif "lines" in tbl.column_names:
        try:
            # Kraken 7 binary .arrow stores struct<text: string, im: binary, ...> under `lines`
            col = pc.struct_field(tbl["lines"], "text")
        except Exception:
            col = None
    if col is not None:
        n_rows += len(col)
        for v in col.to_pylist():
            if not v:
                continue
            s = unicodedata.normalize("NFD", str(v))
            s = " ".join(s.split())
            chars.update(s)
    elif tbl.schema.metadata and b"lines" in tbl.schema.metadata:
        try:
            meta = json.loads(tbl.schema.metadata[b"lines"].decode("utf-8"))
            for ch in (meta.get("alphabet") or {{}}).keys():
                chars.update(unicodedata.normalize("NFD", str(ch)))
            n_rows += len(tbl)
        except Exception:
            pass
chars.add(" ")

m = load_models(base_path, tasks=["recognition"])[0]
old_codec = m.codec
old_n = len(old_codec.c2l)
target_codec = PytorchCodec(sorted(chars))
merged_codec, del_labels = old_codec.merge(target_codec)
m.add_codec(merged_codec)
m.resize_output(merged_codec.max_label + 1, del_labels)
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
write_safetensors([m], out_path)
kept = len(set(old_codec.c2l.keys()) & set(chars))
added = len(set(chars) - set(old_codec.c2l.keys()))
print("PRUNE_JSON=" + json.dumps({{
    "rows_scanned": n_rows,
    "old_classes": old_n,
    "new_classes": len(merged_codec.c2l),
    "kept_pretrained": kept,
    "added_fresh": added,
    "deleted_other_scripts": len(del_labels),
    "out_path": out_path,
}}))
"""
    rc, out = run_wsl(f"{ROCM_PY} - <<'PY'\n{py_code}\nPY", timeout=180)
    if rc != 0:
        raise RuntimeError(f"Prune failed (rc={rc}):\n{out[-1500:]}")
    for ln in reversed(out.splitlines()):
        if ln.startswith("PRUNE_JSON="):
            return json.loads(ln.split("=", 1)[1])
    raise RuntimeError(f"PRUNE_JSON missing:\n{out[-1000:]}")


def train_ppocrv6(
    *,
    tag: str,
    base_model_wsl: str,
    train_arrows: list[Path],
    eval_arrow: Path | None,
    out_safetensors_wsl: str,
    base_dir: str = "L",
    device: str = "rocm_fp16",  # "cuda_bf16" | "cuda_fp16" | "rocm_fp16" | "rocm_bf16" | "cpu_bf16"
    max_width: int = 1280,
    batch_size: int = 16,
    acc_grad: int = 1,
    epochs: int = 6,
    lr: float = 2.0e-4,
    warmup: int = 100,
    prune_codec: bool = True,
    extra_chars: str = "",
    augment: bool = False,
    log_dir: Path | None = None,
) -> dict[str, Any]:
    """Train a Wave 6 PP-OCRv6 specialist in `/dev/shm` with guaranteed cleanup and copy-back."""
    t0 = time.perf_counter()
    shm_prefix = "cuda" if device.startswith("cuda") else ("rocm" if device.startswith("rocm") else "cpu")
    shm_dir = f"/dev/shm/{shm_prefix}_{tag}"
    pruned_wsl = f"{shm_dir}/base_pruned.safetensors"

    # Stage arrows cleanly in /dev/shm (deduplicating copies when an arrow is upsampled e.g. x2)
    unique_arrows: dict[str, str] = {}
    copy_cmds: list[str] = [f"rm -rf {shm_dir}", f"mkdir -p {shm_dir}"]
    manifest_lines: list[str] = []
    for idx, a in enumerate(train_arrows):
        ap = win_to_wsl(a)
        if ap not in unique_arrows:
            dst = f"{shm_dir}/tr_{len(unique_arrows):02d}_{a.name}"
            unique_arrows[ap] = dst
            copy_cmds.append(f"cp {ap!r} {dst!r}")
        manifest_lines.append(unique_arrows[ap])

    eval_flag = "-p 0.9"
    if eval_arrow is not None and eval_arrow.exists():
        ep = win_to_wsl(eval_arrow)
        edst = f"{shm_dir}/val_{eval_arrow.name}"
        copy_cmds.append(f"cp {ep!r} {edst!r}")
        copy_cmds.append(f"printf '%s\\n' {edst!r} > {shm_dir}/val.txt")
        eval_flag = f"-e {shm_dir}/val.txt"

    # First stage files & prune if requested
    rc_s, out_s = run_wsl(" && ".join(copy_cmds), timeout=300)
    if rc_s != 0:
        raise RuntimeError(f"Staging failed for {tag}: {out_s[-800:]}")

    prune_info: dict[str, Any] = {}
    if prune_codec:
        prune_info = prune_ppocrv6_to_arrows(
            base_model_wsl=base_model_wsl,
            train_arrows=list({str(a): a for a in train_arrows}.values()),
            out_pruned_wsl=pruned_wsl,
            extra_chars=extra_chars,
        )
        init_model = pruned_wsl
        resize_flag = "--resize union"
    else:
        init_model = base_model_wsl
        resize_flag = "--resize union"

    if device == "cuda_bf16":
        dev_flags = "-d cuda:0 --precision bf16-mixed --workers 2 --threads 4"
        env_prefix = CUDA_ENV
        ketos_bin = CUDA_KETOS
        py_bin = CUDA_PY
    elif device == "cuda_fp16":
        dev_flags = "-d cuda:0 --precision 16-mixed --workers 2 --threads 4"
        env_prefix = CUDA_ENV
        ketos_bin = CUDA_KETOS
        py_bin = CUDA_PY
    elif device == "rocm_fp16":
        dev_flags = "-d cuda:0 --precision 16-mixed --workers 2 --threads 3"
        env_prefix = ROCM_ENV
        ketos_bin = ROCM_KETOS
        py_bin = ROCM_PY
    elif device == "rocm_bf16":
        dev_flags = "-d cuda:0 --precision bf16-mixed --workers 2 --threads 3"
        env_prefix = ROCM_ENV
        ketos_bin = ROCM_KETOS
        py_bin = ROCM_PY
    elif device == "cpu_bf16":
        dev_flags = "-d cpu --precision bf16-mixed --workers 2 --threads 8"
        env_prefix = "export TORCH_COMPILE_DISABLE=1 OMP_PROC_BIND=close OMP_PLACES=cores"
        ketos_bin = ROCM_KETOS
        py_bin = ROCM_PY
    else:
        raise ValueError(f"Unknown device mode: {device}")

    aug_flag = "--augment" if augment else "--no-augment"
    manifest_text = "\n".join(manifest_lines) + "\n"
    out_expanded = out_safetensors_wsl
    # Write a pure LF-only bash runner inside shm_dir (zero nested wsl.exe quoting bugs!)
    sh_body = "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"trap 'rm -rf {shm_dir}' EXIT",
        env_prefix,
        f"cat <<'EOF' > {shm_dir}/train.txt",
        manifest_text.rstrip("\n"),
        "EOF",
        (
            f"{ketos_bin} {dev_flags} train --arch ppocrv6 "
            f"-i {init_model} {resize_flag} -u NFD -n "
            f"--base-dir {base_dir} --max-width {max_width} "
            f"-B {batch_size} --accumulate-grad-batches {acc_grad} "
            f"-r {lr} --schedule cosine --warmup {warmup} --cos-max {epochs} "
            f"--epochs {epochs} -q fixed -F 1.0 {aug_flag} "
            f"-f binary -t {shm_dir}/train.txt {eval_flag} "
            f"-o {shm_dir}/model"
        ),
        f"{py_bin} - <<'PY'",
        "from pathlib import Path",
        "import os, re, shutil",
        "from kraken.models.convert import convert_models",
        f"d = Path({shm_dir!r})",
        "md = d / 'model'",
        "search_dirs = [md, d] if md.exists() else [d]",
        "st_files = []",
        "for sd in search_dirs:",
        "    st_files.extend(sorted(sd.glob('best_*.safetensors')))",
        "if not st_files:",
        "    for sd in search_dirs:",
        "        st_files.extend(sorted(sd.glob('*.safetensors')))",
        "st_files = [p for p in st_files if p.name != 'base_pruned.safetensors']",
        "sel = None",
        "if st_files:",
        "    def _sc(p):",
        "        m = re.search(r'best_([0-9]+\\.[0-9]+)', p.name)",
        "        return float(m.group(1)) if m else -1.0",
        "    sel = max(st_files, key=_sc)",
        "else:",
        "    ckpts = []",
        "    for sd in search_dirs:",
        "        ckpts.extend(sorted(sd.glob('checkpoint_*.ckpt')))",
        "    if ckpts:",
        "        def _csc(p):",
        "            m = re.search(r'-([0-9]+\\.[0-9]+)\\.ckpt$', p.name)",
        "            return float(m.group(1)) if m else -1.0",
        "        best_ckpt = max(ckpts, key=_csc)",
        "        sel = d / 'converted_best.safetensors'",
        "        convert_models([str(best_ckpt)], str(sel), weights_format='safetensors')",
        "print('SELECTED_CKPT=' + (str(sel) if sel else ''))",
        "if sel is None or not Path(sel).exists(): raise SystemExit('No checkpoint produced!')",
        f"dst = Path(os.path.expanduser({out_expanded!r}))",
        "dst.parent.mkdir(parents=True, exist_ok=True)",
        "shutil.copy2(sel, dst)",
        "print('COPIED_BYTES=', dst.stat().st_size)",
        "PY",
        f"ls -lh {out_expanded}",
    ]) + "\n"
    local_sh = (log_dir or (ROOT / "data/eval/wave6_logs")) / f"_run_{tag}.sh"
    local_sh.parent.mkdir(parents=True, exist_ok=True)
    local_sh.write_bytes(sh_body.encode("utf-8"))
    rc, out = run_wsl(f"bash {win_to_wsl(local_sh)!r}", timeout=36000)
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{tag}.log").write_text(out, encoding="utf-8")

    # Parse val_accuracy values from ketos output
    val_accs = [float(x) for x in re.findall(r"val_accuracy[=:\s]+([0-9]+\.[0-9]+)", out)]
    if not val_accs:
        val_accs = [float(x) for x in re.findall(r"Accuracy report.*?([0-9]+\.[0-9]+)%", out)]
    selected = ""
    for ln in out.splitlines():
        if ln.startswith("SELECTED_CKPT="):
            selected = ln.split("=", 1)[1].strip()

    if rc != 0:
        raise RuntimeError(f"Training {tag} failed (rc={rc}, {elapsed_min} min):\n{out[-1800:]}")

    return {
        "tag": tag,
        "device": device,
        "elapsed_min": elapsed_min,
        "epochs": epochs,
        "batch_size": batch_size,
        "acc_grad": acc_grad,
        "max_width": max_width,
        "lr": lr,
        "prune_info": prune_info,
        "selected_ckpt": selected,
        "out_model": out_safetensors_wsl,
        "best_val_acc": max(val_accs) if val_accs else None,
        "val_accs": val_accs[-10:],
    }


def eval_pack_ppocrv6_rocm(
    *,
    model_wsl: str,
    pack_name: str,
    script: str,
    rtl: bool,
    seg_model_wsl: str = "",
    use_gpu_rec: bool = True,
    decode_mode: str = "greedy",
    lexicon_path: Path | None = None,
    bigrams_path: Path | None = None,
    subset_filter: str | None = None,  # e.g. "pgp_only" for gold20_arabic_regional
    backend: str = "rocm",  # "rocm" | "cuda"
) -> dict[str, Any]:
    """Zero-leakage page-level A/B evaluator on Radeon 890M ROCm GPU (or CPU for .mlmodel)."""
    pack_dir = ROOT / "data/eval/packs" / pack_name
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    items = manifest if isinstance(manifest, list) else manifest.get("items", manifest.get("pages", manifest.get("samples", [])))

    if subset_filter == "pgp_only":
        items = [it for it in items if "maghreb" not in str(it.get("region", "")).lower() and "rasam" not in str(it.get("source", "")).lower()]

    rows_in: list[dict[str, str]] = []
    for it in items:
        rel_img = it.get("image") or it.get("image_path") or ""
        img_p = (pack_dir / rel_img) if (pack_dir / rel_img).exists() else (ROOT / rel_img)
        gt = str(it.get("gt_text") or it.get("ground_truth") or it.get("text") or "")
        if not gt and it.get("gt_path"):
            gp = (pack_dir / it["gt_path"]) if (pack_dir / it["gt_path"]).exists() else (ROOT / it["gt_path"])
            if gp.exists():
                gt = gp.read_text(encoding="utf-8")
        if img_p.exists() and gt.strip():
            rows_in.append({
                "id": str(it.get("id") or it.get("shelfmark") or img_p.stem),
                "image_wsl": win_to_wsl(img_p),
                "gt": gt,
            })

    if not rows_in:
        raise RuntimeError(f"No valid items found in pack {pack_name} (filter={subset_filter})")

    tmp_in = ROOT / "data/eval" / f"_tmp_w6_eval_{pack_name}_{os.getpid()}.json"
    tmp_in.write_text(json.dumps(rows_in, ensure_ascii=False), encoding="utf-8")

    lex_wsl = win_to_wsl(lexicon_path) if lexicon_path and lexicon_path.exists() else ""
    bg_wsl = win_to_wsl(bigrams_path) if bigrams_path and bigrams_path.exists() else ""
    is_st = model_wsl.lower().endswith(".safetensors")
    rec_dev = "cuda:0" if (is_st and use_gpu_rec) else "cpu"

    eval_py = f"""
import importlib.util, json, os, sys, time, unicodedata
from pathlib import Path
import numpy as np
import torch
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
from PIL import Image
from kraken import blla, rpred
from kraken.lib import models, vgsl

def _load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod

items = json.loads(Path({win_to_wsl(tmp_in)!r}).read_text(encoding="utf-8"))
model_path = os.path.expanduser({model_wsl!r})
seg_path = os.path.expanduser({seg_model_wsl!r}) if {bool(seg_model_wsl)!r} else ""
rtl = {bool(rtl)!r}
script = {script!r}
decode_mode = {decode_mode!r}
is_st = {is_st!r}
rec_dev = {rec_dev!r}
seg_dir = "horizontal-rl" if rtl else "horizontal-lr"
bdir = "R" if rtl else "L"

seg_net = vgsl.TorchVGSLModel.load_model(seg_path) if (seg_path and Path(seg_path).exists()) else None

# Optional CTC Beam setup
lm = None
if decode_mode == "beam":
    _cb_mod = _load_mod("ctc_beam", "/mnt/c/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/ctc_beam.py")
    HistoricalLanguageModel = _cb_mod.HistoricalLanguageModel
    ctc_prefix_beam_decode = _cb_mod.ctc_prefix_beam_decode
    lex_p = {lex_wsl!r}
    bg_p = {bg_wsl!r}
    if lex_p and Path(lex_p).exists():
        raw_lex = json.loads(Path(lex_p).read_text(encoding="utf-8"))
        wf = raw_lex.get("word_freqs") if isinstance(raw_lex, dict) and "word_freqs" in raw_lex else raw_lex
        bgs = json.loads(Path(bg_p).read_text(encoding="utf-8")) if (bg_p and Path(bg_p).exists()) else None
        lm = HistoricalLanguageModel(wf, script=script, bigram_freqs=bgs)

if is_st:
    from kraken.configs import RecognitionInferenceConfig
    from kraken.models import load_models
    torch.set_num_threads(4)
    net = load_models(model_path, tasks=["recognition"])[0]
    use_gpu = rec_dev.startswith("cuda") and torch.cuda.is_available()
    seg_dev = "cuda:0" if use_gpu else "cpu"
    net.prepare_for_inference(RecognitionInferenceConfig(
        accelerator="gpu" if use_gpu else "cpu",
        device=1 if use_gpu else "auto",
        precision="32-true",
        num_threads=4 if use_gpu else 6,
        num_line_workers=0,
        batch_size=16 if use_gpu else 8,
        return_logits=(decode_mode == "beam"),
        bidi_reordering=bdir,
    ))
    i2c = {{int(k[0]) if isinstance(k, tuple) else int(k): str(v) for k, v in net.codec.l2c.items()}}
else:
    torch.set_num_threads(6)
    seg_dev = "cpu"
    net = models.load_any(model_path)
    i2c = {{int(k[0]) if isinstance(k, tuple) else int(k): str(v) for k, v in net.codec.l2c.items()}}

def _to_probs(raw, id_map):
    arr = raw.detach().float().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3: arr = arr[0]
    ec = len(id_map) + 1
    if arr.shape[0] != ec and arr.shape[1] == ec: arr = arr.T
    if float(arr.min()) < -1e-4 or float(arr.max()) > 1.05:
        s = arr - arr.max(axis=0, keepdims=True)
        p = np.exp(s)
        p /= np.clip(p.sum(axis=0, keepdims=True), 1e-8, None)
        return p.astype(np.float32)
    return arr.astype(np.float32)

t0 = time.perf_counter()
preds_out = []
rtl_rev = None
for it in items:
    im = Image.open(it["image_wsl"]).convert("RGB")
    seg = blla.segment(im, model=seg_net, text_direction=seg_dir, device=seg_dev) if seg_net else blla.segment(im, text_direction=seg_dir, device=seg_dev)
    lines = []
    if is_st:
        for rec in net.predict(im, seg):
            kp = str(rec.prediction or "").strip()
            if decode_mode == "beam" and lm is not None and getattr(rec, "logits", None) is not None:
                mat = _to_probs(rec.logits, i2c)
                if rtl_rev is None and len(kp) >= 4:
                    g_f = ctc_prefix_beam_decode(mat, i2c, lm=None, rtl_reverse=False, beam_width=2)["greedy_text"].strip()
                    g_r = ctc_prefix_beam_decode(mat, i2c, lm=None, rtl_reverse=True, beam_width=2)["greedy_text"].strip()
                    rtl_rev = (g_r == kp and g_f != kp) or (sum(a==b for a,b in zip(g_r, kp)) > sum(a==b for a,b in zip(g_f, kp)))
                dec = ctc_prefix_beam_decode(mat, i2c, lm=lm, rtl_reverse=bool(rtl_rev) if rtl_rev is not None else rtl, beam_width=16)
                txt = dec["text"].strip()
            else:
                txt = kp
            if txt:
                lines.append(unicodedata.normalize("NFC", txt))
    else:
        for rec in rpred.rpred(net, im, seg, bidi_reordering=bdir):
            txt = str(rec.prediction or "").strip()
            if txt:
                lines.append(unicodedata.normalize("NFC", txt))
    preds_out.append({{"id": it["id"], "pred": "\\n".join(lines)}})

dt = time.perf_counter() - t0
print("EVAL_PREDS_JSON=" + json.dumps({{"dt": dt, "preds": preds_out}}, ensure_ascii=False))
"""
    inf_env = CUDA_ENV if backend == "cuda" else ROCM_INF_ENV
    inf_py = CUDA_PY if backend == "cuda" else ROCM_PY
    try:
        rc, out = run_wsl(f"{inf_env} && {inf_py} - <<'PY'\n{eval_py}\nPY", timeout=1800)
    finally:
        tmp_in.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError(f"Eval pack {pack_name} failed (rc={rc}):\n{out[-1500:]}")
    raw_res = None
    for ln in reversed(out.splitlines()):
        if ln.startswith("EVAL_PREDS_JSON="):
            raw_res = json.loads(ln.split("=", 1)[1])
            break
    if raw_res is None:
        raise RuntimeError(f"EVAL_PREDS_JSON missing:\n{out[-1000:]}")

    import sys as _sys
    if str(ROOT / "src") not in _sys.path:
        _sys.path.insert(0, str(ROOT / "src"))
    import numpy as _np
    from rediscover.ocr.eval_matrix import score_prediction_vs_gt

    gt_by_id = {r["id"]: r["gt"] for r in rows_in}
    per_item = []
    for pr in raw_res["preds"]:
        sc = score_prediction_vs_gt(pr["pred"], gt_by_id[pr["id"]], script=script)
        per_item.append({
            "id": pr["id"],
            "tri_f1": round(float(sc["tri_f1"]), 4),
            "cer": round(float(sc["cer"]), 4),
            "skel_cer": round(float(sc["skel_cer"]), 4),
            "word_prec": round(float(sc["word_prec"]), 4),
            "word_rec": round(float(sc["word_rec"]), 4),
            "gt_word_hits": int(sc["gt_word_hits"]),
        })
    dt = float(raw_res["dt"])
    return {
        "pack": pack_name,
        "subset_filter": subset_filter,
        "model": model_wsl,
        "decode_mode": decode_mode,
        "n_pages": len(per_item),
        "sec_per_page": round(dt / max(1, len(per_item)), 2),
        "tri_f1": round(float(_np.mean([r["tri_f1"] for r in per_item])), 4),
        "cer": round(float(_np.mean([r["cer"] for r in per_item])), 4),
        "skel_cer": round(float(_np.mean([r["skel_cer"] for r in per_item])), 4),
        "word_prec": round(float(_np.mean([r["word_prec"] for r in per_item])), 4),
        "word_rec": round(float(_np.mean([r["word_rec"] for r in per_item])), 4),
        "gt_word_hits": int(sum(r["gt_word_hits"] for r in per_item)),
        "per_item": per_item,
    }


def eval_lines_ppocrv6_rocm(
    *,
    model_wsl: str,
    lines_dir: Path,
    gt_dir: Path | None = None,
    rtl: bool = False,
    max_lines: int = 300,
    use_gpu_rec: bool = True,
    check_georgian_leak: bool = False,
    backend: str = "rocm",  # "rocm" | "cuda"
) -> dict[str, Any]:
    """Zero-leakage line-level CER evaluator (supports `.safetensors` on ROCm GPU & `.mlmodel` on CPU)."""
    is_st = model_wsl.lower().endswith(".safetensors")
    rec_dev = "cuda:0" if (is_st and use_gpu_rec) else "cpu"
    bdir = "R" if rtl else "L"
    gt_dir_eff = gt_dir if gt_dir is not None else lines_dir
    eval_py = f"""
import json, os, time, unicodedata
from pathlib import Path
import numpy as np
import torch
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
from PIL import Image
from kraken.containers import BaselineLine, BBoxLine, Segmentation

def _edit_dist(a: str, b: str) -> int:
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]

lines_dir = Path({win_to_wsl(lines_dir)!r})
gt_dir = Path({win_to_wsl(gt_dir_eff)!r})
imgs = sorted([p for p in lines_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")])[:{int(max_lines)}]
pairs = []
for ip in imgs:
    gt_p = gt_dir / (ip.stem + ".gt.txt")
    if not gt_p.exists():
        gt_p = gt_dir / (ip.stem + ".txt")
    if not gt_p.exists():
        gt_p = ip.with_suffix(".gt.txt")
    if gt_p.exists():
        gt = unicodedata.normalize("NFC", " ".join(gt_p.read_text(encoding="utf-8").split()))
        if gt:
            pairs.append((ip, gt))

model_path = os.path.expanduser({model_wsl!r})
is_st = {is_st!r}
rec_dev = {rec_dev!r}
bdir = {bdir!r}
if is_st:
    from kraken.configs import RecognitionInferenceConfig
    from kraken.models import load_models
    net = load_models(model_path, tasks=["recognition"])[0]
    use_gpu = rec_dev.startswith("cuda") and torch.cuda.is_available()
    net.prepare_for_inference(RecognitionInferenceConfig(
        accelerator="gpu" if use_gpu else "cpu",
        device=1 if use_gpu else "auto",
        precision="32-true",
        num_threads=4 if use_gpu else 8,
        num_line_workers=0,
        batch_size=16 if use_gpu else 8,
        bidi_reordering=bdir,
    ))
else:
    from kraken import rpred
    from kraken.lib import models
    torch.set_num_threads(8)
    net = models.load_any(model_path)

use_bl = getattr(net, "seg_type", "bbox") == "baselines"
t0 = time.perf_counter()
tot_ed, tot_ch, exact, geor_chars = 0, 0, 0, 0
for ip, gt in pairs:
    im = Image.open(ip).convert("RGB")
    w, h = im.size
    if use_bl:
        yb = max(1, min(h - 1, int(round(h * 0.78))))
        seg = Segmentation(
            type="baselines",
            imagename=str(ip),
            text_direction="horizontal-rl" if {bool(rtl)!r} else "horizontal-lr",
            script_detection=False,
            lines=[BaselineLine(id="l0", baseline=[[0, yb], [w - 1, yb]], boundary=[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])],
        )
    else:
        seg = Segmentation(
            type="bbox",
            imagename=str(ip),
            text_direction="horizontal-rl" if {bool(rtl)!r} else "horizontal-lr",
            script_detection=False,
            lines=[BBoxLine(id="l0", bbox=(0, 0, w, h))],
        )
    if is_st:
        recs = list(net.predict(im, seg))
    else:
        recs = list(rpred.rpred(net, im, seg, bidi_reordering=bdir))
    pred = unicodedata.normalize("NFC", " ".join((recs[0].prediction if recs else "").split()))
    ed = _edit_dist(pred, gt)
    tot_ed += ed
    tot_ch += len(gt)
    if pred == gt:
        exact += 1
    if {bool(check_georgian_leak)!r}:
        geor_chars += sum(1 for c in pred if 0x10A0 <= ord(c) <= 0x10FF)

dt = time.perf_counter() - t0
print("EVAL_LINES_JSON=" + json.dumps({{
    "model": {model_wsl!r},
    "n_lines": len(pairs),
    "cer_pct": round(100.0 * tot_ed / max(1, tot_ch), 2),
    "exact": exact,
    "exact_pct": round(100.0 * exact / max(1, len(pairs)), 1),
    "georgian_leak_chars": geor_chars,
    "sec_total": round(dt, 2),
    "lines_per_sec": round(len(pairs) / max(1e-6, dt), 2),
}}))
"""
    inf_env = CUDA_ENV if backend == "cuda" else ROCM_INF_ENV
    inf_py = CUDA_PY if backend == "cuda" else ROCM_PY
    rc, out = run_wsl(f"{inf_env} && {inf_py} - <<'PY'\n{eval_py}\nPY", timeout=1200)
    if rc != 0:
        raise RuntimeError(f"Eval lines {lines_dir} failed (rc={rc}):\n{out[-1500:]}")
    for ln in reversed(out.splitlines()):
        if ln.startswith("EVAL_LINES_JSON="):
            return json.loads(ln.split("=", 1)[1])
    raise RuntimeError(f"EVAL_LINES_JSON missing:\n{out[-1000:]}")
