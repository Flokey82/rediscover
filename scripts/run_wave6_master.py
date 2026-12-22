"""Wave 6 Master Autonomous Orchestrator — Uncontested Radeon 890M ROCm FP16 PP-OCRv6 Specialist Fleet.

Runs every Wave 6 Tier 1, Tier 2, and Tier 3 model sequentially on uncontested Radeon 890M ROCm GPU
(`--precision 16-mixed`, 100% LPDDR5X memory bandwidth, ~0% CPU load for Chrome Remote Desktop),
persisting incremental zero-leakage A/B scorecards after EVERY single model into
`data/eval/wave6_master_scorecard.json` and `data/eval/wave6_master_scorecard.md`.

Supports `--phase tier1 | tier2 | tier3 | all` and automatically resumes past completed steps.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "src"))

from scripts.wave6_ppocrv6_engine import (
    eval_lines_ppocrv6_rocm,
    eval_pack_ppocrv6_rocm,
    train_ppocrv6,
)

SCORECARD_JSON = Path("data/eval/wave6_master_scorecard.json")
SCORECARD_MD = Path("data/eval/wave6_master_scorecard.md")
LOG_DIR = Path("data/eval/wave6_logs")
BASE_MED = "~/kraken-models/pp-ocrv6-medium.safetensors"
BASE_ETH = "~/kraken-models/pp-ocrv6-ethiopic.safetensors"


def load_state() -> dict[str, Any]:
    if SCORECARD_JSON.exists():
        return json.loads(SCORECARD_JSON.read_text(encoding="utf-8"))
    return {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "models": {},
        "armenian": {
            "status": "PROMOTED",
            "model": "~/kraken-models/armenian_codex_ppocrv6_ft.safetensors",
            "license": "CC-BY-NC-4.0",
            "eval": {
                "ppocrv6_0shot": {"cer_pct": 57.69, "exact": 3, "n_lines": 313, "georgian_leak_chars": 1298},
                "bilstm_v1_prod": {"cer_pct": 8.33, "exact": 120, "n_lines": 313, "georgian_leak_chars": 0},
                "ppocrv6_armenian_ft": {"cer_pct": 7.77, "exact": 122, "n_lines": 313, "georgian_leak_chars": 0},
            },
        },
        "coptic": {
            "status": "PINNED",
            "note": "Pinned at prod 1D-BiLSTM v1 (14.33% raw / 7.42% skel CER) until image-bearing Coptic corpus scales to 3k-6k lines.",
        },
    }


def save_state(state: dict[str, Any]) -> None:
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    SCORECARD_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    _render_markdown(state)


def _fmt_pack(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    return f"F1 `{d['tri_f1']:.4f}` · CER `{d['cer']*100:.2f}%` · skel `{d['skel_cer']*100:.2f}%` · hits `{d['gt_word_hits']}` ({d['sec_per_page']}s/p)"


def _render_markdown(state: dict[str, Any]) -> None:
    lines = [
        "# Wave 6 Master Zero-Leakage A/B Scorecard — Kraken 7 `PP-OCRv6` Specialist Fleet",
        "",
        f"- **Updated (UTC):** `{state.get('updated_utc')}`",
        "- **Hardware & Policy:** Uncontested Radeon 890M ROCm GPU (`16-mixed`, `TORCH_COMPILE_DISABLE=1`, `AOTriton` training / non-AOTriton `4.19s/p` inference), single-script pre-pruned codecs, fresh from original `pp-ocrv6-medium.safetensors` (or `pp-ocrv6-ethiopic.safetensors`), clean vs. synthetic strictly separated.",
        "",
        "## Summary Matrix",
        "| Tier | Domain / Model | License | Train Min | Key Zero-Leakage A/B Result | Status |",
        "|---|---|---|---:|---|---|",
    ]
    arm = state.get("armenian", {})
    if arm:
        ae = arm.get("eval", {})
        lines.append(
            f"| **Tier 2A** | **`armenian_codex_ppocrv6_ft.safetensors`** | `CC-BY-NC-4.0` | `52` | "
            f"Nomikos N=313: 0-shot `57.69%` (`1,298` Georgian leak) / BiLSTM `8.33%` → **`7.77%` CER (`122/313` exact, `0` Georgian leak!)** | **{arm.get('status', 'PROMOTED')}** |"
        )
    for key, entry in state.get("models", {}).items():
        lines.append(
            f"| **{entry.get('tier', '')}** | **`{key}`** | `{entry.get('license', '')}` | "
            f"`{entry.get('train_min', '—')}` | {entry.get('summary_line', '—')} | **{entry.get('status', 'DONE')}** |"
        )
    lines.append(
        "| **Tier 3B** | **📌 `coptic_codex_ft`** *(Pinned)* | Institutional NC / Commercial Scriptorium path | — | "
        "Prod 1D-BiLSTM `v1` (`14.33%` raw / `7.42%` skel CER) kept live until Coptic corpus scales to `3k–6k` image-bearing lines | **PINNED** |"
    )
    SCORECARD_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_tier1(state: dict[str, Any]) -> None:
    models = state.setdefault("models", {})

    # 1A. Greek Papyrus Clean (resume/polish 3 epochs from greek_ep1_07123.safetensors -> 5 total epochs!) + Separate Synth v1
    grk_clean_arrows = [
        Path("data/ft_greek_papyrus_v1/dataset.arrow"),
        Path("data/ft_greek_papyrus_v1/dataset.arrow"),
        Path("data/ft_greek_papyrus_v2_clean/helldate.arrow"),
        Path("data/ft_greek_papyrus_v3/icdar23_train_clean.arrow"),
    ]
    grk_synth_arrows = list(grk_clean_arrows) + [
        Path("data/ft_greek_papyrus_v3/icdar23_train_synth.arrow"),
        Path("data/ft_greek_papyrus_v3_synth/helldate_synth.arrow"),
    ]
    grk_lex = Path("data/corpora/pgp/_ocr_lexicon_greek.json")
    grk_bg = Path("data/corpora/pgp/_ocr_bigrams_greek.json")

    if "greek_papyrus_ppocrv6_ft" not in models:
        print("\n=== [Tier 1A] Greek Papyrus PP-OCRv6 Clean (Epochs 2-4 from Ep1 0.7123 on uncontested ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/greek_papyrus_ppocrv6_ft.safetensors"
        tr = train_ppocrv6(
            tag="greek_papyrus_ppocrv6_clean_p2",
            base_model_wsl="~/kraken-models/greek_ep1_07123.safetensors",
            train_arrows=grk_clean_arrows,
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=3,
            lr=1.2e-4,
            warmup=30,
            prune_codec=False,  # already pruned to Greek!
            log_dir=LOG_DIR,
        )
        ev = {
            "p2_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="p2_greek_papyri_byz", script="greek", rtl=False, decode_mode="greedy"),
            "p2_beam": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="p2_greek_papyri_byz", script="greek", rtl=False, decode_mode="beam", lexicon_path=grk_lex, bigrams_path=grk_bg),
            "helldate_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="s13_eval_greek_papyrus_helldate", script="greek", rtl=False, decode_mode="greedy"),
            "helldate_beam": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="s13_eval_greek_papyrus_helldate", script="greek", rtl=False, decode_mode="beam", lexicon_path=grk_lex, bigrams_path=grk_bg),
        }
        p2g, p2b, hdg = ev["p2_greedy"], ev["p2_beam"], ev["helldate_greedy"]
        status = "PROMOTED" if p2g["tri_f1"] > 0.4849 else "HELD"
        models["greek_papyrus_ppocrv6_ft"] = {
            "tier": "Tier 1A",
            "license": "CC-BY-NC-4.0",
            "model": out_m,
            "train_min": round(74.0 + tr["elapsed_min"], 1),
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"`p2`: Greedy {p2g['tri_f1']:.4f} (`{p2g['cer']*100:.2f}%` CER, `{p2g['gt_word_hits']}` hits) / Beam {p2b['tri_f1']:.4f} · `helldate`: {hdg['tri_f1']:.4f} (vs BiLSTM v3 `0.4849` / `0.2414`)",
        }
        save_state(state)
        print("[Tier 1A Clean]", models["greek_papyrus_ppocrv6_ft"]["summary_line"], flush=True)

    if "greek_papyrus_ppocrv6_ft_synth_v1" not in models:
        print("\n=== [Tier 1A-Synth] Greek Papyrus PP-OCRv6 Synth v1 (Fresh from pp-ocrv6-medium, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/greek_papyrus_ppocrv6_ft_synth_v1.safetensors"
        tr = train_ppocrv6(
            tag="greek_papyrus_ppocrv6_synth_v1",
            base_model_wsl=BASE_MED,
            train_arrows=grk_synth_arrows,
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=60,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {
            "p2_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="p2_greek_papyri_byz", script="greek", rtl=False, decode_mode="greedy"),
            "p2_beam": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="p2_greek_papyri_byz", script="greek", rtl=False, decode_mode="beam", lexicon_path=grk_lex, bigrams_path=grk_bg),
            "helldate_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="s13_eval_greek_papyrus_helldate", script="greek", rtl=False, decode_mode="greedy"),
        }
        p2g, p2b, hdg = ev["p2_greedy"], ev["p2_beam"], ev["helldate_greedy"]
        status = "INSTALLED_SEPARATE" if p2g["tri_f1"] > 0.4923 else "HELD"
        models["greek_papyrus_ppocrv6_ft_synth_v1"] = {
            "tier": "Tier 1A-Synth",
            "license": "CC-BY-NC-4.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"`p2`: Greedy {p2g['tri_f1']:.4f} (`{p2g['cer']*100:.2f}%` CER, `{p2g['gt_word_hits']}` hits) / Beam {p2b['tri_f1']:.4f} · `helldate`: {hdg['tri_f1']:.4f}",
        }
        save_state(state)
        print("[Tier 1A Synth]", models["greek_papyrus_ppocrv6_ft_synth_v1"]["summary_line"], flush=True)

    # 1C. Commercial-Safe Apache-2.0 Historical Hebrew (HeOCR CC0-1.0, 8,000 real lines!)
    if "hebrew_print_apache_ppocrv6_ft" not in models:
        print("\n=== [Tier 1C] Commercial-Safe Apache-2.0 Hebrew Historical Print (HeOCR CC0-1.0, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/hebrew_print_apache_ppocrv6_ft.safetensors"
        tr = train_ppocrv6(
            tag="hebrew_print_apache_ppocrv6",
            base_model_wsl=BASE_MED,
            train_arrows=[Path("data/ft_hebrew_apache_cc0_v1/hebrew_cc0_train.arrow")],
            eval_arrow=Path("data/ft_hebrew_apache_cc0_v1/hebrew_cc0_val.arrow"),
            out_safetensors_wsl=out_m,
            base_dir="R",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=3,
            lr=2.0e-4,
            warmup=60,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        cc0_te = Path("data/ft_hebrew_apache_cc0_v1/test_lines")
        ev = {
            "zero_shot_cc0": eval_lines_ppocrv6_rocm(model_wsl=BASE_MED, lines_dir=cc0_te, rtl=True, max_lines=300),
            "bilstm_biblia_cc0": eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/hebrew_codex_biblia_ft.mlmodel", lines_dir=cc0_te, rtl=True, max_lines=300),
            "ppocrv6_apache_cc0": eval_lines_ppocrv6_rocm(model_wsl=out_m, lines_dir=cc0_te, rtl=True, max_lines=300),
            "zeroshot_biblia19": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold19_hebrew_biblia_codex", script="hebrew", rtl=True),
            "zeroshot_genizah20": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_genizah_hebrew", script="hebrew", rtl=True),
        }
        z0, bi, ft = ev["zero_shot_cc0"], ev["bilstm_biblia_cc0"], ev["ppocrv6_apache_cc0"]
        status = "PROMOTED_COMMERCIAL_SAFE" if ft["cer_pct"] < z0["cer_pct"] else "HELD"
        models["hebrew_print_apache_ppocrv6_ft"] = {
            "tier": "Tier 1C",
            "license": "Apache-2.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"CC0 Test N=300: 0-shot `{z0['cer_pct']:.2f}%` / BiblIA `{bi['cer_pct']:.2f}%` → **`{ft['cer_pct']:.2f}%` CER** (`{ft['exact']}/{ft['n_lines']}` exact) · 0-shot BiblIA19 `{ev['zeroshot_biblia19']['tri_f1']:.4f}`",
        }
        save_state(state)
        print("[Tier 1C Apache Hebrew]", models["hebrew_print_apache_ppocrv6_ft"]["summary_line"], flush=True)

    # 1B. Cairo Genizah Hebrew Clean (20,899 PGP lines, ROCm FP16)
    heb_lex = Path("data/corpora/pgp/_ocr_lexicon_hebrew.json")
    heb_bg = Path("data/corpora/pgp/_ocr_bigrams_hebrew.json")
    gen_clean_arrows = [Path("data/ft_genizah_v4/v3.arrow"), Path("data/ft_genizah_v4/v4_new.arrow")]
    gen_synth_arrows = list(gen_clean_arrows) + [Path("data/ft_genizah_v6_synth/synth_v2.arrow")]

    if "hebrew_genizah_ppocrv6_ft" not in models:
        print("\n=== [Tier 1B] Cairo Genizah Hebrew PP-OCRv6 Clean (20,899 PGP lines, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/hebrew_genizah_ppocrv6_ft.safetensors"
        tr = train_ppocrv6(
            tag="hebrew_genizah_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=gen_clean_arrows,
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="R",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=2,
            epochs=2,
            lr=1.5e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {
            "ppocrv6_0shot_gold20_beam": eval_pack_ppocrv6_rocm(model_wsl=BASE_MED, pack_name="gold20_genizah_hebrew", script="hebrew", rtl=True, decode_mode="beam", lexicon_path=heb_lex, bigrams_path=heb_bg),
            "gold20_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_genizah_hebrew", script="hebrew", rtl=True, decode_mode="greedy"),
            "gold20_beam": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_genizah_hebrew", script="hebrew", rtl=True, decode_mode="beam", lexicon_path=heb_lex, bigrams_path=heb_bg),
            "heldout_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="genizah_heldout", script="hebrew", rtl=True, decode_mode="greedy"),
            "tricky_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="tricky_gauntlet", script="hebrew", rtl=True, decode_mode="greedy"),
        }
        g20g, g20b, gh, tg = ev["gold20_greedy"], ev["gold20_beam"], ev["heldout_greedy"], ev["tricky_greedy"]
        status = "PROMOTED" if max(g20g["tri_f1"], g20b["tri_f1"]) > 0.4979 else "HELD"
        models["hebrew_genizah_ppocrv6_ft"] = {
            "tier": "Tier 1B",
            "license": "CC-BY-NC-SA-4.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"`gold20`: Greedy {g20g['tri_f1']:.4f} (`{g20g['skel_cer']*100:.2f}%` skel, `{g20g['gt_word_hits']}` hits) / Beam **{g20b['tri_f1']:.4f}** (`{g20b['gt_word_hits']}` hits) · `held`: {gh['tri_f1']:.4f} · `tricky`: {tg['tri_f1']:.4f}",
        }
        save_state(state)
        print("[Tier 1B Genizah Clean]", models["hebrew_genizah_ppocrv6_ft"]["summary_line"], flush=True)

    if "hebrew_genizah_ppocrv6_ft_synth_v1" not in models:
        print("\n=== [Tier 1B-Synth] Cairo Genizah Hebrew PP-OCRv6 Synth v1 (Fresh, 25% Synth, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/hebrew_genizah_ppocrv6_ft_synth_v1.safetensors"
        tr = train_ppocrv6(
            tag="hebrew_genizah_ppocrv6_synth_v1",
            base_model_wsl=BASE_MED,
            train_arrows=gen_synth_arrows,
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="R",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=2,
            epochs=2,
            lr=1.5e-4,
            warmup=100,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {
            "gold20_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_genizah_hebrew", script="hebrew", rtl=True, decode_mode="greedy"),
            "gold20_beam": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_genizah_hebrew", script="hebrew", rtl=True, decode_mode="beam", lexicon_path=heb_lex, bigrams_path=heb_bg),
            "heldout_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="genizah_heldout", script="hebrew", rtl=True, decode_mode="greedy"),
            "tricky_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="tricky_gauntlet", script="hebrew", rtl=True, decode_mode="greedy"),
        }
        g20g, g20b, tg = ev["gold20_greedy"], ev["gold20_beam"], ev["tricky_greedy"]
        models["hebrew_genizah_ppocrv6_ft_synth_v1"] = {
            "tier": "Tier 1B-Synth",
            "license": "CC-BY-NC-SA-4.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": "INSTALLED_SEPARATE",
            "summary_line": f"`gold20`: Greedy {g20g['tri_f1']:.4f} (`{g20g['gt_word_hits']}` hits) / Beam {g20b['tri_f1']:.4f} · `tricky`: {tg['tri_f1']:.4f}",
        }
        save_state(state)
        print("[Tier 1B Genizah Synth]", models["hebrew_genizah_ppocrv6_ft_synth_v1"]["summary_line"], flush=True)

    # 1D. Arabic Documentary Clean (19,714 lines — PGP×2 + RASAM + Muharaf + Agapet)
    ara_lex = Path("data/corpora/pgp/_ocr_lexicon_arabic.json")
    ara_bg = Path("data/corpora/pgp/_ocr_bigrams_arabic.json")
    ara_clean_arrows = [
        Path("data/ft_arabic_doc_v4/pgp.arrow"),
        Path("data/ft_arabic_doc_v4/pgp.arrow"),
        Path("data/ft_arabic_doc_v4/rasam.arrow"),
        Path("data/ft_arabic_doc_v5/muharaf.arrow"),
        Path("data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow"),
    ]
    if "arabic_documentary_ppocrv6_ft" not in models:
        print("\n=== [Tier 1D] Arabic Documentary PP-OCRv6 Clean (19,714 lines, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/arabic_documentary_ppocrv6_ft.safetensors"
        tr = train_ppocrv6(
            tag="arabic_doc_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=ara_clean_arrows,
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="R",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=2,
            epochs=2,
            lr=1.5e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {
            "bilstm_v6_pgp_ood10": eval_pack_ppocrv6_rocm(model_wsl="~/kraken-models/arabic_documentary_ft.mlmodel", pack_name="gold20_arabic_regional", script="arabic", rtl=True, subset_filter="pgp_only"),
            "ppocrv6_0shot_pgp_ood10": eval_pack_ppocrv6_rocm(model_wsl=BASE_MED, pack_name="gold20_arabic_regional", script="arabic", rtl=True, subset_filter="pgp_only"),
            "gold20_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_arabic_regional", script="arabic", rtl=True, decode_mode="greedy"),
            "gold20_beam": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_arabic_regional", script="arabic", rtl=True, decode_mode="beam", lexicon_path=ara_lex, bigrams_path=ara_bg),
            "pgp_ood10_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_arabic_regional", script="arabic", rtl=True, decode_mode="greedy", subset_filter="pgp_only"),
            "pgp_ood10_beam": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold20_arabic_regional", script="arabic", rtl=True, decode_mode="beam", lexicon_path=ara_lex, bigrams_path=ara_bg, subset_filter="pgp_only"),
            "agapet_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="s13_eval_arabic_agapet", script="arabic", rtl=True, decode_mode="greedy"),
        }
        f20g, f20b, p10g, p10b = ev["gold20_greedy"], ev["gold20_beam"], ev["pgp_ood10_greedy"], ev["pgp_ood10_beam"]
        b_p10 = ev["bilstm_v6_pgp_ood10"]
        status = "PROMOTED" if max(p10g["tri_f1"], p10b["tri_f1"]) > b_p10["tri_f1"] else "HELD"
        models["arabic_documentary_ppocrv6_ft"] = {
            "tier": "Tier 1D",
            "license": "CC-BY-4.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"PGP-OOD10: BiLSTM `{b_p10['tri_f1']:.4f}` / 0-shot `{ev['ppocrv6_0shot_pgp_ood10']['tri_f1']:.4f}` → Greedy **{p10g['tri_f1']:.4f}** / Beam **{p10b['tri_f1']:.4f}** · Full20 `{f20g['tri_f1']:.4f}` / `{f20b['tri_f1']:.4f}`",
        }
        save_state(state)
        print("[Tier 1D Arabic Clean]", models["arabic_documentary_ppocrv6_ft"]["summary_line"], flush=True)


def run_tier2(state: dict[str, Any]) -> None:
    models = state.setdefault("models", {})

    # 2B. Classical Syriac Clean (8,781 lines)
    if "syriac_codex_ppocrv6_ft" not in models:
        print("\n=== [Tier 2B] Classical Syriac PP-OCRv6 Clean (8,781 lines, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/syriac_codex_ppocrv6_ft.safetensors"
        syr_arrows = [Path("data/ft_syriac_codex_v3/serto_estrangelo.arrow")] + [Path("data/ft_syriac_codex_v3/alqosh_east.arrow")] * 5
        tr = train_ppocrv6(
            tag="syriac_codex_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=syr_arrows,
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="R",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=3,
            lr=2.0e-4,
            warmup=60,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {
            "bilstm_gold24": eval_pack_ppocrv6_rocm(model_wsl="~/kraken-models/syriac_codex_ft.mlmodel", pack_name="gold24_syriac_serto_estrangelo", script="syriac", rtl=True),
            "ppocrv6_0shot_gold24": eval_pack_ppocrv6_rocm(model_wsl=BASE_MED, pack_name="gold24_syriac_serto_estrangelo", script="syriac", rtl=True),
            "gold24_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold24_syriac_serto_estrangelo", script="syriac", rtl=True),
            "alqosh65_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="s13_eval_syriac_east_alqosh65", script="syriac", rtl=True),
        }
        g24, aq, bi = ev["gold24_greedy"], ev["alqosh65_greedy"], ev["bilstm_gold24"]
        status = "PROMOTED" if g24["tri_f1"] >= bi["tri_f1"] else "HELD"
        models["syriac_codex_ppocrv6_ft"] = {
            "tier": "Tier 2B",
            "license": "CC-BY-4.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"`gold24`: BiLSTM `{bi['tri_f1']:.4f}` / 0-shot `{ev['ppocrv6_0shot_gold24']['tri_f1']:.4f}` → **`{g24['tri_f1']:.4f}`** (`{g24['cer']*100:.2f}%` CER) · `alqosh65`: `{aq['tri_f1']:.4f}`",
        }
        save_state(state)
        print("[Tier 2B Syriac]", models["syriac_codex_ppocrv6_ft"]["summary_line"], flush=True)

    # 2C. German Kurrent Clean (7,405 lines)
    if "german_kurrent_ppocrv6_ft" not in models:
        print("\n=== [Tier 2C] German Kurrent PP-OCRv6 Clean (7,405 lines, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors"
        kur_arrows = [
            Path("data/ft_german_kurrent_v1/dataset.arrow"),
            Path("data/ft_german_kurrent_v2/dresden.arrow"),
            Path("data/ft_german_kurrent_v2/dresden.arrow"),
            Path("data/ft_german_kurrent_v2/swiss19c.arrow"),
        ]
        tr = train_ppocrv6(
            tag="german_kurrent_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=kur_arrows,
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=3,
            lr=2.0e-4,
            warmup=60,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {
            "bilstm_gold12": eval_pack_ppocrv6_rocm(model_wsl="~/kraken-models/german_kurrent_ft.mlmodel", pack_name="gold12_german_kurrent", script="german", rtl=False),
            "ppocrv6_0shot_gold12": eval_pack_ppocrv6_rocm(model_wsl=BASE_MED, pack_name="gold12_german_kurrent", script="german", rtl=False),
            "gold12_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="gold12_german_kurrent", script="german", rtl=False),
            "dresden_greedy": eval_pack_ppocrv6_rocm(model_wsl=out_m, pack_name="s13_eval_german_dresden_kurrent", script="german", rtl=False),
        }
        g12, dr, bi = ev["gold12_greedy"], ev["dresden_greedy"], ev["bilstm_gold12"]
        status = "PROMOTED" if g12["tri_f1"] > bi["tri_f1"] else "HELD"
        models["german_kurrent_ppocrv6_ft"] = {
            "tier": "Tier 2C",
            "license": "CC-BY-4.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"`gold12`: BiLSTM `{bi['tri_f1']:.4f}` / 0-shot `{ev['ppocrv6_0shot_gold12']['tri_f1']:.4f}` → **`{g12['tri_f1']:.4f}`** (`{g12['cer']*100:.2f}%` CER) · `dresden`: `{dr['tri_f1']:.4f}`",
        }
        save_state(state)
        print("[Tier 2C Kurrent]", models["german_kurrent_ppocrv6_ft"]["summary_line"], flush=True)

    # 2D. Ethiopic / Ge'ez (from pp-ocrv6-ethiopic.safetensors on 15,000 HHD lines)
    if "ethiopic_geez_ppocrv6_ft" not in models:
        print("\n=== [Tier 2D] Ethiopic / Ge'ez PP-OCRv6 (from pp-ocrv6-ethiopic + 15k HHD, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/ethiopic_geez_ppocrv6_ft.safetensors"
        tr = train_ppocrv6(
            tag="ethiopic_geez_ppocrv6_clean",
            base_model_wsl=BASE_ETH,
            train_arrows=[Path("data/ft_ethiopic_geez_v2/dataset_15k.arrow")],
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="L",
            device="rocm_fp16",
            max_width=896,
            batch_size=16,
            acc_grad=2,
            epochs=2,
            lr=1.5e-4,
            warmup=60,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        h18_i = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_18th/image_18th")
        h18_g = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_18th/gt_18th")
        hrd_i = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_rand/image_rand")
        hrd_g = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_rand/gt_rand")
        ev = {
            "base_eth_18th": eval_lines_ppocrv6_rocm(model_wsl=BASE_ETH, lines_dir=h18_i, gt_dir=h18_g, max_lines=150),
            "base_eth_rand": eval_lines_ppocrv6_rocm(model_wsl=BASE_ETH, lines_dir=hrd_i, gt_dir=hrd_g, max_lines=150),
            "bilstm_18th": eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/ethiopic_geez_ft.mlmodel", lines_dir=h18_i, gt_dir=h18_g, max_lines=150),
            "bilstm_rand": eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/ethiopic_geez_ft.mlmodel", lines_dir=hrd_i, gt_dir=hrd_g, max_lines=150),
            "ft_18th": eval_lines_ppocrv6_rocm(model_wsl=out_m, lines_dir=h18_i, gt_dir=h18_g, max_lines=150),
            "ft_rand": eval_lines_ppocrv6_rocm(model_wsl=out_m, lines_dir=hrd_i, gt_dir=hrd_g, max_lines=150),
        }
        status = "PROMOTED" if ev["ft_18th"]["cer_pct"] < ev["bilstm_18th"]["cer_pct"] else "HELD"
        models["ethiopic_geez_ppocrv6_ft"] = {
            "tier": "Tier 2D",
            "license": "CC-BY-4.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"`18th`: Base `{ev['base_eth_18th']['cer_pct']:.2f}%` / BiLSTM `{ev['bilstm_18th']['cer_pct']:.2f}%` → **`{ev['ft_18th']['cer_pct']:.2f}%`** · `rand`: BiLSTM `{ev['bilstm_rand']['cer_pct']:.2f}%` → **`{ev['ft_rand']['cer_pct']:.2f}%`**",
        }
        save_state(state)
        print("[Tier 2D Ethiopic]", models["ethiopic_geez_ppocrv6_ft"]["summary_line"], flush=True)


def run_tier3(state: dict[str, Any]) -> None:
    models = state.setdefault("models", {})
    him_te = Path("data/ft_sanskrit_devanagari_apache_v1/test_lines")
    m635_te = Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test")
    multi_te = Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test_multi_ms")

    # 3A-1. Commercial-Safe Apache-2.0 Devanagari Backbone Transfer (0 Devanagari letters in base -> fresh head!)
    if "sanskrit_devanagari_apache_ppocrv6_ft" not in models:
        print("\n=== [Tier 3A-1] Sanskrit Devanagari Apache-2.0 PP-OCRv6 Backbone Transfer (4,437 lines, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/sanskrit_devanagari_apache_ppocrv6_ft.safetensors"
        tr = train_ppocrv6(
            tag="sanskrit_apache_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=[Path("data/ft_sanskrit_devanagari_apache_v1/himalaya_train_clean.arrow")],
            eval_arrow=Path("data/ft_sanskrit_devanagari_apache_v1/himalaya_val.arrow"),
            out_safetensors_wsl=out_m,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=5,
            lr=3.0e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {
            "himalaya_test": eval_lines_ppocrv6_rocm(model_wsl=out_m, lines_dir=him_te, max_lines=250),
            "pothi_M00635_zeroshot": eval_lines_ppocrv6_rocm(model_wsl=out_m, lines_dir=m635_te, max_lines=200),
        }
        status = "PROMOTED_COMMERCIAL_SAFE" if ev["himalaya_test"]["cer_pct"] < 5.43 else "INSTALLED_EVAL"
        models["sanskrit_devanagari_apache_ppocrv6_ft"] = {
            "tier": "Tier 3A-Apache",
            "license": "Apache-2.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"Himalaya N=250: **`{ev['himalaya_test']['cer_pct']:.2f}%` CER** (`{ev['himalaya_test']['exact']}/{ev['himalaya_test']['n_lines']}` exact, vs BiLSTM `5.43%`) · 0-shot M00635 `{ev['pothi_M00635_zeroshot']['cer_pct']:.2f}%`",
        }
        save_state(state)
        print("[Tier 3A Apache Sanskrit]", models["sanskrit_devanagari_apache_ppocrv6_ft"]["summary_line"], flush=True)

    # 3A-2. NC Sanskrit Pothī Backbone Transfer (11,001 eGangotri lines)
    if "sanskrit_devanagari_pothi_ppocrv6_ft" not in models:
        print("\n=== [Tier 3A-2] Sanskrit Devanagari Pothī PP-OCRv6 Backbone Transfer (11,001 lines, ROCm FP16) ===", flush=True)
        out_m = "~/kraken-models/sanskrit_devanagari_pothi_ppocrv6_ft.safetensors"
        tr = train_ppocrv6(
            tag="sanskrit_pothi_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=[Path("data/ft_sanskrit_devanagari_v2/dataset_11k.arrow")],
            eval_arrow=None,
            out_safetensors_wsl=out_m,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=2,
            epochs=3,
            lr=3.0e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {
            "pothi_M00635": eval_lines_ppocrv6_rocm(model_wsl=out_m, lines_dir=m635_te, max_lines=200),
            "pothi_multi_ms": eval_lines_ppocrv6_rocm(model_wsl=out_m, lines_dir=multi_te, max_lines=200),
        }
        status = "PROMOTED" if ev["pothi_M00635"]["cer_pct"] < 9.37 else "INSTALLED_EVAL"
        models["sanskrit_devanagari_pothi_ppocrv6_ft"] = {
            "tier": "Tier 3A-Pothi",
            "license": "CC-BY-NC-4.0",
            "model": out_m,
            "train_min": tr["elapsed_min"],
            "train": tr,
            "eval": ev,
            "status": status,
            "summary_line": f"`M00635`: **`{ev['pothi_M00635']['cer_pct']:.2f}%`** (vs BiLSTM `9.37%`) · `multi_ms`: **`{ev['pothi_multi_ms']['cer_pct']:.2f}%`** (vs BiLSTM `11.09%`)",
        }
        save_state(state)
        print("[Tier 3A Pothi Sanskrit]", models["sanskrit_devanagari_pothi_ppocrv6_ft"]["summary_line"], flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tier1", "tier2", "tier3", "all"], default="all")
    args = ap.parse_args()
    state = load_state()
    save_state(state)
    try:
        if args.phase in ("tier1", "all"):
            run_tier1(state)
        if args.phase in ("tier2", "all"):
            run_tier2(state)
        if args.phase in ("tier3", "all"):
            run_tier3(state)
    except Exception:
        traceback.print_exc()
        save_state(state)
        return 1
    save_state(state)
    print("\n=== Wave 6 Master Orchestrator Completed Successfully! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
