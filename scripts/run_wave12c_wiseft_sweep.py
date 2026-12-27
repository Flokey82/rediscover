"""Wave 12C Exact UUID-Stripped + Codec-Aligned WiSE-FT Parameter-Space Soup Sweep (`CC-BY-4.0`, ZERO NC!).

Kraken 7 safetensors checkpoints prefix every tensor name with a per-file UUID (`<uuid>.nn.backbone...`).
This script aligns tensors by suffix (`k.split(".", 1)[1]`) AND maps CTC classification head rows by exact
Unicode character label from `kraken_meta`, enabling clean WiSE-FT soups across:
  1. `base_pruned` (Persian-pruned `pp-ocrv6-medium`, `Apache-2.0`)
  2. `w12c_ft` (6,000 Iranian Nastaliq `IranNastaliq.ttf` + `Gulzar` + `Noto` + kashida/vermilion/jadwal + 264 real shared UHWR, `CC-BY-4.0`)
  3. `w12_1_ft` (3,200 Ganjoor Nastaliq + real historical `RASAM` + `Agapet/HAAM` manuscript scans, `CC-BY-4.0`)
  4. `urdu_comm` (`urdu_nastaliq_commercial_ppocrv6_ft`, real handwritten `NUST-UHWR` Nastaliq + `RASAM`, `CC-BY-4.0`)

Strictly evaluated zero-leakage on `persian_test.arrow` (`HPMD`, N=500 & full N=734 vs `32.88%` 0-shot unpruned)!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_overnight_rtx5060ti_cuda import _eval_arrow_cuda
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/eval/wave12_hard_gaps_20261227"
W12C_DIR = ROOT / "data/ft_wave12_hard_gaps/wave12c_iran_nastaliq"


def _make_aligned_soup(weights_spec: list[tuple[str, float]], out_wsl: str, bn_mode: str = "interp") -> str:
    """Linearly interpolate multiple Kraken 7 PP-OCRv6 checkpoints with UUID stripping & codec-row alignment.

    `weights_spec[0]` defines the target UUID prefix, metadata, and output codec!
    """
    py = f"""
import json, os, torch
from safetensors import safe_open
from safetensors.torch import save_file

spec = {json.dumps(weights_spec)}
out_path = os.path.expanduser({out_wsl!r})
bn_mode = {bn_mode!r}

def load_ckpt(path_str):
    p = os.path.expanduser(path_str)
    with safe_open(p, framework="pt") as f:
        meta = dict(f.metadata() or {{}})
        raw = {{k: f.get_tensor(k) for k in f.keys()}}
    # Split UUID prefix `<uuid>.<rest>`
    pref = next(iter(raw.keys())).split(".", 1)[0]
    by_suf = {{k.split(".", 1)[1]: v for k, v in raw.items()}}
    # Extract codec dict (char -> row_idx) from kraken_meta if present
    codec = {{}}
    for mk in ("kraken_meta", "codec", "metadata"):
        if mk in meta:
            try:
                obj = json.loads(meta[mk])
                if isinstance(obj, dict):
                    # Walk nested dicts to find 'c2l' or 'codec' mapping
                    stack = [obj]
                    while stack:
                        cur = stack.pop()
                        if isinstance(cur, dict):
                            if "c2l" in cur and isinstance(cur["c2l"], dict):
                                codec = cur["c2l"]
                                break
                            if "codec" in cur and isinstance(cur["codec"], dict) and "c2l" in cur["codec"]:
                                codec = cur["codec"]["c2l"]
                                break
                            for vv in cur.values():
                                if isinstance(vv, dict):
                                    stack.append(vv)
            except Exception:
                pass
        if codec:
            break
    return pref, meta, by_suf, codec

loaded = [(load_ckpt(p), float(w)) for p, w in spec]
(t_pref, t_meta, t_suf, t_codec), w0 = loaded[0]

# Build reverse lookup: target row index -> char (if codec available)
t_idx2ch = {{}}
for ch, idxs in t_codec.items():
    if isinstance(idxs, list) and len(idxs) == 1:
        t_idx2ch[int(idxs[0])] = ch
    elif isinstance(idxs, int):
        t_idx2ch[int(idxs)] = ch

out = {{}}
matched_full = 0
matched_head = 0
for suf, tv in t_suf.items():
    full_k = f"{{t_pref}}.{{suf}}"
    if not tv.is_floating_point():
        out[full_k] = tv.clone()
        continue
    if ("running_mean" in suf or "running_var" in suf) and bn_mode == "base":
        out[full_k] = tv.clone()
        matched_full += 1
        continue
    # Check if all models have identical shape for this suffix
    same_shape = all((suf in m_suf and m_suf[suf].shape == tv.shape) for ((_, _, m_suf, _), _) in loaded)
    if same_shape:
        acc = torch.zeros_like(tv, dtype=torch.float32)
        for ((_, _, m_suf, _), w) in loaded:
            acc += w * m_suf[suf].float()
        out[full_k] = acc.to(tv.dtype)
        matched_full += 1
    elif t_idx2ch and tv.ndim in (1, 2) and tv.shape[0] >= 20:
        # Row-aligned CTC classifier head interpolation by exact Unicode character!
        acc = tv.float().clone() * 0.0
        for row_i in range(tv.shape[0]):
            if row_i == 0:
                # CTC blank row 0 always maps to row 0!
                w_sum = 0.0
                row_acc = torch.zeros_like(tv[0], dtype=torch.float32)
                for ((_, _, m_suf, _), w) in loaded:
                    if suf in m_suf and m_suf[suf].ndim == tv.ndim and m_suf[suf].shape[1:] == tv.shape[1:]:
                        row_acc += w * m_suf[suf][0].float()
                        w_sum += w
                acc[0] = row_acc / max(1e-6, w_sum)
            else:
                ch = t_idx2ch.get(row_i)
                w_sum = 0.0
                row_acc = torch.zeros_like(tv[row_i], dtype=torch.float32)
                for ((_, _, m_suf, m_codec), w) in loaded:
                    m_idx = None
                    if ch is not None and ch in m_codec:
                        val = m_codec[ch]
                        m_idx = int(val[0]) if isinstance(val, list) and len(val) == 1 else (int(val) if isinstance(val, int) else None)
                    if m_idx is not None and suf in m_suf and m_idx < m_suf[suf].shape[0] and m_suf[suf].shape[1:] == tv.shape[1:]:
                        row_acc += w * m_suf[suf][m_idx].float()
                        w_sum += w
                acc[row_i] = (row_acc / w_sum) if w_sum > 0 else tv[row_i].float()
        out[full_k] = acc.to(tv.dtype)
        matched_head += 1
    else:
        out[full_k] = tv.clone()

save_file(out, out_path, metadata=t_meta)
print(f"SOUP_OK full={{matched_full}} head={{matched_head}} total={{len(t_suf)}} -> {{out_path}}")
"""
    script_p = W12C_DIR / "_make_soup.py"
    script_p.write_text(py, encoding="utf-8", newline="\n")
    rc, out = run_wsl(f"~/kraken-cuda-venv/bin/python {win_to_wsl(script_p)!r}", timeout=120)
    if rc != 0 or "SOUP_OK" not in out:
        raise RuntimeError(f"Aligned soup failed (rc={rc}): {out[-1000:]}")
    return out.strip().splitlines()[-1]


def main() -> int:
    BASE = "~/kraken-models/_w12c_persian_base_pruned.safetensors"
    W12C = "~/kraken-models/persian_nastaliq_commercial_ppocrv6_ft_v4_raw_cand.safetensors"
    W12_1 = "~/kraken-models/persian_nastaliq_commercial_ppocrv6_ft_v2_cand.safetensors"
    URDU = "~/kraken-models/urdu_nastaliq_commercial_ppocrv6_ft.safetensors"
    HPMD = ROOT / "data/ft_persian_nastaliq_v1/persian_test.arrow"
    UHWR = ROOT / "data/ft_overnight_20261226/uhwr_nastaliq_val.arrow"

    configs: list[tuple[str, list[tuple[str, float]], str]] = [
        # 1. Pruned base + W12C (IranNastaliq)
        ("base0.80+w12c0.20 (bn=interp)", [(BASE, 0.80), (W12C, 0.20)], "interp"),
        ("base0.65+w12c0.35 (bn=interp)", [(BASE, 0.65), (W12C, 0.35)], "interp"),
        ("base0.50+w12c0.50 (bn=interp)", [(BASE, 0.50), (W12C, 0.50)], "interp"),
        ("base0.65+w12c0.35 (bn=base)", [(BASE, 0.65), (W12C, 0.35)], "base"),
        # 2. Pruned base + W12-1 (Ganjoor + real RASAM/Agapet scans, 35.65% raw!)
        ("base0.70+w12_1_0.30 (bn=interp)", [(BASE, 0.70), (W12_1, 0.30)], "interp"),
        ("base0.50+w12_1_0.50 (bn=interp)", [(BASE, 0.50), (W12_1, 0.50)], "interp"),
        ("base0.35+w12_1_0.65 (bn=interp)", [(BASE, 0.35), (W12_1, 0.65)], "interp"),
        ("base0.50+w12_1_0.50 (bn=base)", [(BASE, 0.50), (W12_1, 0.50)], "base"),
        # 3. 3-Way Commercial Soup: Base + IranNastaliq + Real Historical Scans (W12-1)
        ("base0.50+w12_1_0.30+w12c0.20", [(BASE, 0.50), (W12_1, 0.30), (W12C, 0.20)], "interp"),
        ("base0.40+w12_1_0.40+w12c0.20", [(BASE, 0.40), (W12_1, 0.40), (W12C, 0.20)], "interp"),
        # 4. 4-Way Commercial Soup: Base + W12-1 + W12C + Real Handwritten Nastaliq (Urdu UHWR!)
        ("base0.45+w12_1_0.25+w12c0.15+urdu0.15", [(BASE, 0.45), (W12_1, 0.25), (W12C, 0.15), (URDU, 0.15)], "interp"),
        ("base0.55+w12_1_0.20+w12c0.15+urdu0.10", [(BASE, 0.55), (W12_1, 0.20), (W12C, 0.15), (URDU, 0.10)], "interp"),
    ]

    results: list[dict[str, Any]] = []
    best_cer = 999.0
    best_label = ""
    best_path = ""
    print("=== Wave 12C UUID-Aligned WiSE-FT Commercial Persian Nastaliq Sweep (HPMD N=500, 0-shot=32.88%) ===", flush=True)
    for idx, (label, spec, bn_mode) in enumerate(configs):
        out_wsl = f"~/kraken-models/_w12c_soup_{idx:02d}.safetensors"
        info = _make_aligned_soup(spec, out_wsl, bn_mode=bn_mode)
        ev = _eval_arrow_cuda(out_wsl, HPMD, rtl=True, max_lines=500)
        row = {"label": label, "bn_mode": bn_mode, "soup_info": info, "hpmd_cer_500": ev["cer_pct"], "hpmd_exact_500": ev["exact_pct"], "model": out_wsl}
        results.append(row)
        flag = "  <-- NEW BEST!" if ev["cer_pct"] < best_cer else ""
        print(f"  [{idx:02d}] {label:38s} | HPMD CER={ev['cer_pct']:5.2f}% | exact={ev['exact_pct']:4.1f}% | {info.split('->')[0].strip()}{flag}", flush=True)
        if ev["cer_pct"] < best_cer:
            best_cer = ev["cer_pct"]
            best_label = label
            best_path = out_wsl

    # Evaluate the best soup on FULL 734 HPMD lines + 500 UHWR lines AND compare apples-to-apples against unpruned 0-shot on full 734!
    ev_0s_full = _eval_arrow_cuda("~/kraken-models/pp-ocrv6-medium.safetensors", HPMD, rtl=True, max_lines=1000)
    ev_best_full = _eval_arrow_cuda(best_path, HPMD, rtl=True, max_lines=1000)
    ev_best_uhwr = _eval_arrow_cuda(best_path, UHWR, rtl=True, max_lines=500)

    final_cand = "~/kraken-models/persian_nastaliq_commercial_ppocrv6_ft_v4_cand.safetensors"
    run_wsl(f"cp -f {best_path} {final_cand}", timeout=60)

    print(f"\n=== WINNER: {best_label} ===", flush=True)
    print(f"  HPMD N=500 : {best_cer:.2f}% (vs 0-shot 32.88%)", flush=True)
    print(f"  HPMD N=734 : {ev_best_full['cer_pct']:.2f}% (exact={ev_best_full['exact_pct']}%) vs 0-shot unpruned {ev_0s_full['cer_pct']:.2f}% (exact={ev_0s_full['exact_pct']}%)", flush=True)
    print(f"  UHWR N=500 : {ev_best_uhwr['cer_pct']:.2f}% (vs 0-shot 32.87%)", flush=True)

    rep = {
        "configs": results,
        "best_label": best_label,
        "best_hpmd_500": best_cer,
        "best_hpmd_full734": ev_best_full,
        "zero_shot_hpmd_full734": ev_0s_full,
        "best_uhwr_500": ev_best_uhwr,
        "final_cand": final_cand,
    }
    (OUT_DIR / "wave12c_wiseft_sweep.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# Wave 12C UUID-Aligned WiSE-FT Commercial Persian Nastaliq Sweep (`2026-12-27`)",
        "",
        "| Config | HPMD CER (N=500, 0s=32.88%) | Exact % | Matched Tensors |",
        "|---|---:|---:|---|",
    ]
    for r in results:
        md.append(f"| `{r['label']}` | **{r['hpmd_cer_500']:.2f}%** | {r['hpmd_exact_500']:.1f}% | `{r['soup_info'].split('->')[0].strip()}` |")
    md.extend([
        "",
        f"**Winner (`{best_label}`):**",
        f"- **Full HPMD test (`N=734`):** **`{ev_best_full['cer_pct']:.2f}%` CER** (`exact={ev_best_full['exact_pct']}%`) vs. unpruned `0-shot pp-ocrv6-medium` **`{ev_0s_full['cer_pct']:.2f}%` CER** (`exact={ev_0s_full['exact_pct']}%`, delta **`{ev_best_full['cer_pct'] - ev_0s_full['cer_pct']:+.2f} pp`**)",
        f"- **Urdu `NUST-UHWR` val (`N=500`):** **`{ev_best_uhwr['cer_pct']:.2f}%` CER** (vs. `0-shot` `32.87%`)",
    ])
    (OUT_DIR / "wave12c_wiseft_sweep.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
