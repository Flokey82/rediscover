"""Zero-Leakage A/B Evaluation Suite for all 5 Overnight Commercial-Safe Retrains.

Evaluates every commercial-safe candidate apples-to-apples against BOTH:
  1. Its original foundation base checkpoint (proving fine-tuning gain)
  2. Its existing NC specialist counterpart (quantifying any NC-drop tradeoff)

Uses identical segmentation (`stock_blla` on ROCm GPU) for page-level benchmarks and
Kraken `ketos test` / exact CER for line-level Devanagari benchmarks (`himalaya_val.arrow`
+ 2 held-out Heidelberg UB books `diksita1895` & `sankaracarya1925`).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_wave4_blla_ab import _run_batch
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.eval_matrix import score_prediction_vs_gt

PAGE_SUITES: list[dict[str, Any]] = [
    {
        "domain": "European Vernacular EM (French 17-18c)",
        "license": "CC-BY-4.0",
        "cand": "/home/frohrweck/kraken-models/european_vernacular_em_commercial_ft_cand.mlmodel",
        "base": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "nc_ref": "/home/frohrweck/kraken-models/european_vernacular_em_ft.mlmodel",
        "packs": [
            ("s13_eval_french_cremma18", "latin", "horizontal-lr"),
        ],
    },
    {
        "domain": "Classical Syriac (Serto + Estrangelo)",
        "license": "CC-BY-4.0",
        "cand": "/home/frohrweck/kraken-models/syriac_codex_commercial_ft_cand.mlmodel",
        "base": "/home/frohrweck/kraken-models/syriac_sophro_mhiro.mlmodel",
        "nc_ref": "/home/frohrweck/kraken-models/syriac_codex_ft.mlmodel",
        "packs": [
            ("gold24_syriac_serto_estrangelo", "syriac", "horizontal-rl"),
        ],
    },
    {
        "domain": "Byzantine & Renaissance Greek",
        "license": "CC-BY-SA-4.0",
        "cand": "/home/frohrweck/kraken-models/greek_byz_ren_commercial_ft_cand.mlmodel",
        "base": "/home/frohrweck/kraken-models/greek_minuscule_s9-12_NFC.mlmodel",
        "nc_ref": "/home/frohrweck/kraken-models/greek_byz_ren_ft.mlmodel",
        "packs": [
            ("gold12_greek_byz_ren", "greek", "horizontal-lr"),
            ("s13_eval_greek_palatine_10c", "greek", "horizontal-lr"),
        ],
    },
    {
        "domain": "Arabic Bookhand / Maghrebi + Christian Arabic",
        "license": "CC-BY-4.0",
        "cand": "/home/frohrweck/kraken-models/arabic_commercial_ft_cand.mlmodel",
        "base": "/home/frohrweck/kraken-models/muharaf_rec_best.mlmodel",
        "nc_ref": "/home/frohrweck/kraken-models/arabic_documentary_ft.mlmodel",
        "packs": [
            ("s13_eval_arabic_agapet", "arabic", "horizontal-rl"),
            ("gold20_arabic_regional", "arabic", "horizontal-rl"),
        ],
    },
]


def _score_pack(res_map: dict[str, dict[str, Any]], items: list[dict[str, Any]], script: str) -> dict[str, Any]:
    tf1s, cers, hits = [], [], 0
    for it in items:
        iid = it["item_id"]
        pred = (res_map.get(iid) or {}).get("text", "")
        sc = score_prediction_vs_gt(pred, it["gt_text"], script)
        tf1s.append(float(sc["tri_f1"]))
        cers.append(float(sc["skel_cer"]))
        hits += int(sc["gt_word_hits"])
    n = max(1, len(tf1s))
    return {
        "tri_f1": round(sum(tf1s) / n, 4),
        "skel_cer": round(sum(cers) / n, 4),
        "gt_hits": hits,
    }


def _ketos_test_cer(model_wsl: str, test_arg: str, fmt: str = "binary") -> float | None:
    """Run `ketos test` in WSL and parse character accuracy -> return CER (%)."""
    if fmt == "binary":
        cmd = f'/home/frohrweck/kraken-venv/bin/ketos -d cpu --threads 8 test -f binary -m "{model_wsl}" "{test_arg}"'
    else:
        cmd = f'/home/frohrweck/kraken-venv/bin/ketos -d cpu --threads 8 test -f page -m "{model_wsl}" -e "{test_arg}"'
    proc = subprocess.run(["wsl", "-e", "bash", "-c", cmd], capture_output=True, text=True, check=False)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for pat in (
        r"([0-9]+(?:\.[0-9]+)?)%\s*(?:Accuracy|accuracy)",
        r"(?:Average accuracy|Accuracy|Character accuracy)[:\s]+([0-9]+(?:\.[0-9]+)?)%",
    ):
        m = re.search(pat, out)
        if m:
            acc = float(m.group(1))
            return round(100.0 - acc, 2)
    print(f"[WARN] Could not parse ketos test output for {Path(model_wsl).name} on {test_arg}:\n{out[-600:]}")
    return None


def main() -> int:
    t0 = time.perf_counter()
    report: dict[str, Any] = {"page_benchmarks": [], "devanagari_benchmarks": {}}
    md: list[str] = [
        "# Overnight Commercial-Safe Retrains — Zero-Leakage A/B Scorecard",
        "",
        "Every candidate was trained **fresh from its original foundation base** on 100% verified commercial-safe (`CC-BY-4.0` / `CC-BY-SA-4.0` / `Apache-2.0`) datasets.",
        "",
        "## 1. Page-Level Multi-Script A/B Benchmarks (Fixed `stock_blla` Segmenter)",
        "",
        "| Domain & Candidate (`License`) | Eval Pack | N | Base `tri_f1` | Old NC `tri_f1` | **New Comm `tri_f1`** | Δ vs Base | Δ vs NC | GT Hits (Base → NC → **Comm**) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for suite in PAGE_SUITES:
        for pid, script, tdir in suite["packs"]:
            mf_p = ROOT / "data/eval/packs" / pid / "manifest.json"
            mf = json.loads(mf_p.read_text(encoding="utf-8"))
            items = [
                it for it in (mf.get("items") or [])
                if Path(it.get("image_path") or "").exists() and (it.get("gt_text") or "").strip()
            ]
            print(f"\n[Page Eval] {suite['domain']} | {pid} (N={len(items)})...", flush=True)
            base_res = _run_batch("STOCK", suite["base"], tdir, items)
            nc_res = _run_batch("STOCK", suite["nc_ref"], tdir, items)
            cand_res = _run_batch("STOCK", suite["cand"], tdir, items)

            sc_b = _score_pack(base_res, items, script)
            sc_nc = _score_pack(nc_res, items, script)
            sc_c = _score_pack(cand_res, items, script)

            row = {
                "domain": suite["domain"],
                "license": suite["license"],
                "candidate": Path(suite["cand"]).name,
                "pack_id": pid,
                "n": len(items),
                "base": sc_b,
                "nc_ref": sc_nc,
                "comm_cand": sc_c,
                "delta_vs_base": round(sc_c["tri_f1"] - sc_b["tri_f1"], 4),
                "delta_vs_nc": round(sc_c["tri_f1"] - sc_nc["tri_f1"], 4),
            }
            report["page_benchmarks"].append(row)
            md.append(
                f"| **{suite['domain']}** (`{suite['license']}`) | `{pid}` | {len(items)} | "
                f"{sc_b['tri_f1']:.4f} | {sc_nc['tri_f1']:.4f} | **{sc_c['tri_f1']:.4f}** | "
                f"{row['delta_vs_base']:+.4f} | {row['delta_vs_nc']:+.4f} | "
                f"{sc_b['gt_hits']} → {sc_nc['gt_hits']} → **{sc_c['gt_hits']}** |"
            )
            print(
                f"  Base={sc_b['tri_f1']:.4f} | NC={sc_nc['tri_f1']:.4f} | Comm={sc_c['tri_f1']:.4f} "
                f"(Δbase={row['delta_vs_base']:+.4f}, Δnc={row['delta_vs_nc']:+.4f})",
                flush=True,
            )

    # 2. Devanagari line-level held-out CER benchmarks
    print("\n[Devanagari Line Eval] Testing himalaya_val.arrow + Heidelberg 2 held-out books...", flush=True)
    him_val_wsl = windows_to_wsl_path(ROOT / "data/ft_sanskrit_devanagari_apache_v1/himalaya_val.arrow")
    hei_eval_wsl = windows_to_wsl_path(ROOT / "data/ft_sanskrit_heidelberg_ccby/eval_xmls_wsl.txt")

    deva_models = {
        "old_comm_himalaya_only": "/home/frohrweck/kraken-models/sanskrit_devanagari_apache_ft.mlmodel",
        "new_comm_himalaya_plus_heidelberg": "/home/frohrweck/kraken-models/sanskrit_devanagari_ccby_ft_cand.mlmodel",
        "nc_pothi_egangotri": "/home/frohrweck/kraken-models/sanskrit_devanagari_ft.mlmodel",
    }
    md.extend([
        "",
        "## 2. Devanagari Line-Level Zero-Leakage Benchmarks (Raw CER %, Lower = Better)",
        "",
        "| Model | License | `himalaya_val` CER (%) | Heidelberg Held-Out 2 Books (`287` lines) CER (%) |",
        "|---|---|---:|---:|",
    ])
    lic_labels = {
        "old_comm_himalaya_only": "`CC-BY-4.0`",
        "new_comm_himalaya_plus_heidelberg": "**`CC-BY-4.0`**",
        "nc_pothi_egangotri": "`CC-BY-NC-4.0`",
    }
    for key, m_wsl in deva_models.items():
        cer_him = _ketos_test_cer(m_wsl, him_val_wsl, fmt="binary")
        cer_hei = _ketos_test_cer(m_wsl, hei_eval_wsl, fmt="page")
        report["devanagari_benchmarks"][key] = {
            "model": Path(m_wsl).name,
            "himalaya_val_cer_pct": cer_him,
            "heidelberg_holdout_cer_pct": cer_hei,
        }
        him_s = f"{cer_him:.2f}%" if cer_him is not None else "n/a"
        hei_s = f"{cer_hei:.2f}%" if cer_hei is not None else "n/a"
        md.append(f"| `{Path(m_wsl).name}` | {lic_labels[key]} | {him_s} | {hei_s} |")
        print(f"  {key:36s}: himalaya_val={him_s}, heidelberg_holdout={hei_s}", flush=True)

    report["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    out_json = ROOT / "data/eval/overnight_commercial_retrains_scorecard.json"
    out_md = ROOT / "data/eval/overnight_commercial_retrains_scorecard.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved scorecard in {report['elapsed_min']} min -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
