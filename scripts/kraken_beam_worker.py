#!/usr/bin/env python3
"""WSL2 Kraken CTC Lattice + Historical-LM Prefix Beam Search Worker.

Runs inside WSL2 `~/kraken-venv/bin/python` (imports `rediscover.ocr.ctc_beam`
directly from `<repo>/src`), extracts the full `(C, T)` CTC softmax
probability lattice per baseline from `TorchSeqRecognizer.outputs`, and compares exact greedy
decoding against Historical-LM CTC Prefix Beam Search + per-character uncertainty clouds.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
from PIL import Image
from kraken import blla, rpred
from kraken.lib import models, vgsl

# Load ctc_beam directly without triggering rediscover.ocr.__init__ (avoids httpx dependency in WSL2 venv)
_CTC_BEAM_PATH = Path(__file__).resolve().parents[1] / "src" / "rediscover" / "ocr" / "ctc_beam.py"
_spec = importlib.util.spec_from_file_location("ctc_beam", str(_CTC_BEAM_PATH))
assert _spec and _spec.loader
_ctc_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ctc_mod)
HistoricalLanguageModel = _ctc_mod.HistoricalLanguageModel
ctc_prefix_beam_decode = _ctc_mod.ctc_prefix_beam_decode


def _build_id_to_char(codec: Any) -> dict[int, str]:
    out: dict[int, str] = {}
    for k, v in getattr(codec, "l2c", {}).items():
        if isinstance(k, tuple) and len(k) == 1:
            out[int(k[0])] = str(v)
        elif isinstance(k, int):
            out[int(k)] = str(v)
    return out


def _detect_rtl_reverse(mat: np.ndarray, id_to_char: dict[int, str], kraken_pred: str) -> bool:
    """Empirically verify whether `mat` time axis needs reversal to match Kraken's logical reading order."""
    if not kraken_pred or mat.shape[1] == 0:
        return False
    g_fwd = ctc_prefix_beam_decode(mat, id_to_char, lm=None, rtl_reverse=False, beam_width=2)["greedy_text"]
    g_rev = ctc_prefix_beam_decode(mat, id_to_char, lm=None, rtl_reverse=True, beam_width=2)["greedy_text"]
    # Compare exact stripped overlap with Kraken's bidi-reordered prediction
    kp = kraken_pred.strip()
    if g_rev.strip() == kp and g_fwd.strip() != kp:
        return True
    if g_fwd.strip() == kp and g_rev.strip() != kp:
        return False
    # Fallback: longest common prefix/char match
    s_fwd = sum(a == b for a, b in zip(g_fwd.strip(), kp))
    s_rev = sum(a == b for a, b in zip(g_rev.strip(), kp))
    return s_rev > s_fwd


def decode_image(
    img_path: Path,
    seg_model: Any,
    rec_model: Any,
    id_to_char: dict[int, str],
    lm: HistoricalLanguageModel | None,
    *,
    rtl: bool = True,
    beam_width: int = 16,
    alpha_word: float = 0.50,
    gamma_char: float = 0.13,
    beta_space: float = 1.10,
    alpha_bigram: float = 0.45,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    im = Image.open(img_path).convert("RGB")
    seg_dir = "horizontal-rl" if rtl else "horizontal-lr"
    bdir = "R" if rtl else "L"
    seg = blla.segment(im, model=seg_model, text_direction=seg_dir, device="cpu")

    lines_out: list[dict[str, Any]] = []
    greedy_lines: list[str] = []
    beam_lines: list[str] = []
    confs: list[float] = []
    changed_lines = 0
    total_uncertain = 0
    rtl_rev: bool | None = None

    for rec in rpred.rpred(rec_model, im, seg, bidi_reordering=bdir):
        raw_out = getattr(rec_model, "outputs", None)
        k_pred = str(rec.prediction or "")
        k_conf = float(np.mean(rec.confidences)) if getattr(rec, "confidences", None) else 0.0
        if raw_out is None:
            greedy_lines.append(k_pred)
            beam_lines.append(k_pred)
            confs.append(k_conf)
            continue
        arr = np.asarray(raw_out, dtype=np.float32)
        mat = arr[0] if arr.ndim == 3 else arr
        # Ensure shape is (C, T) where C == len(id_to_char)+1
        if mat.shape[0] != len(id_to_char) + 1 and mat.shape[1] == len(id_to_char) + 1:
            mat = mat.T

        if rtl_rev is None and len(k_pred.strip()) >= 4:
            rtl_rev = _detect_rtl_reverse(mat, id_to_char, k_pred)
        use_rev = bool(rtl_rev) if rtl_rev is not None else rtl

        dec = ctc_prefix_beam_decode(
            mat,
            id_to_char,
            lm=lm,
            rtl_reverse=use_rev,
            beam_width=beam_width,
            alpha_word=alpha_word,
            gamma_char=gamma_char,
            beta_space=beta_space,
            alpha_bigram=alpha_bigram,
        )
        g_txt = dec["greedy_text"].strip()
        b_txt = dec["text"].strip()
        if b_txt != g_txt:
            changed_lines += 1
        total_uncertain += len(dec["uncertain_chars"])
        greedy_lines.append(g_txt)
        beam_lines.append(b_txt)
        confs.append(dec["greedy_conf"] or k_conf)
        lines_out.append({
            "greedy": g_txt,
            "beam": b_txt,
            "kraken_pred": k_pred.strip(),
            "changed": b_txt != g_txt,
            "conf": round(dec["greedy_conf"] or k_conf, 3),
            "uncertain_chars": dec["uncertain_chars"][:12],
        })

    return {
        "image": str(img_path),
        "rtl_reverse_detected": rtl_rev,
        "line_count": len(lines_out),
        "changed_lines": changed_lines,
        "total_uncertain_chars": total_uncertain,
        "mean_conf": round(float(np.mean(confs)) if confs else 0.0, 4),
        "sec": round(time.perf_counter() - t0, 2),
        "greedy_text": "\n".join(l for l in greedy_lines if l),
        "beam_text": "\n".join(l for l in beam_lines if l),
        "lines": lines_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="WSL path to Kraken .mlmodel")
    ap.add_argument("--images", nargs="+", required=True, help="WSL image paths")
    ap.add_argument("--lexicon-json", default="", help="WSL path to word-freq JSON dict")
    ap.add_argument("--bigrams-json", default="", help="Optional WSL path to word-bigram JSON dict")
    ap.add_argument("--script", default="arabic")
    ap.add_argument("--rtl", action="store_true", default=True)
    ap.add_argument("--ltr", action="store_true")
    ap.add_argument("--beam-width", type=int, default=16)
    ap.add_argument("--alpha-word", type=float, default=0.50)
    ap.add_argument("--gamma-char", type=float, default=0.13)
    ap.add_argument("--beta-space", type=float, default=1.10)
    ap.add_argument("--alpha-bigram", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    rtl = not args.ltr

    t_load = time.perf_counter()
    import kraken as _kraken_pkg

    _blla_path = Path(_kraken_pkg.__file__).resolve().parent / "blla.mlmodel"
    seg_model = vgsl.TorchVGSLModel.load_model(str(_blla_path)) if _blla_path.exists() else None
    rec_model = models.load_any(args.model)
    id_to_char = _build_id_to_char(rec_model.codec)

    lm: HistoricalLanguageModel | None = None
    if args.lexicon_json and Path(args.lexicon_json).exists():
        raw_lex = json.loads(Path(args.lexicon_json).read_text(encoding="utf-8"))
        wf = raw_lex.get("word_freqs") if isinstance(raw_lex, dict) and "word_freqs" in raw_lex else raw_lex
        bgs = raw_lex.get("bigram_freqs") if isinstance(raw_lex, dict) else None
        if args.bigrams_json and Path(args.bigrams_json).exists():
            bgs = json.loads(Path(args.bigrams_json).read_text(encoding="utf-8"))
        lm = HistoricalLanguageModel(wf, script=args.script, bigram_freqs=bgs)

    results = []
    for ip in args.images:
        res = decode_image(
            Path(ip), seg_model, rec_model, id_to_char, lm,
            rtl=rtl, beam_width=args.beam_width,
            alpha_word=args.alpha_word, gamma_char=args.gamma_char,
            beta_space=args.beta_space, alpha_bigram=args.alpha_bigram,
        )
        results.append(res)

    payload = {
        "model": args.model,
        "script": args.script,
        "beam_width": args.beam_width,
        "alpha_word": args.alpha_word,
        "gamma_char": args.gamma_char,
        "load_sec": round(time.perf_counter() - t_load, 2),
        "results": results,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {len(results)} results to {args.out_json}")
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
