"""Master Overnight Runner: Section 13 Phase 2 (Sanskrit 11k + Western EM Full Bullinger) & Wave 3 Fresh-From-Original-Base Synthetic Variants.

Strictly obeys OCR_ROADMAP.md Sections 8 & 13:
  1. Fresh-From-Original-Base Lineage Rule: EVERY clean specialist AND EVERY Wave 3 synthetic variant
     is trained fresh from its domain's original foundation checkpoint (zero chaining!).
  2. Clean vs. Synthetic Separation: Wave 3 synthetic models are exported to separate `<preset>_synth_vN.mlmodel`
     checkpoints and NEVER overwrite clean `.mlmodel` models.
  3. Zero-Leakage Paired A/B Evaluation: evaluates every clean update and every synthetic variant apples-to-apples
     against its clean counterpart on frozen Gold packs, expansion packs, and/or exact line-CER test sets.
  4. Sequential WSL2 CPU execution (16 threads, bf16-mixed) with live persistent JSON + Markdown scorecard.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from scripts.run_s13_exotic_clean_v2 import eval_line_cer_wsl
from scripts.run_section13_overnight_queue import compile_page_dir_to_arrow, run_eval_pack

SCORECARD_JSON = Path("data/eval/section13_wave3_synth_scorecard.json")
SCORECARD_MD = Path("data/eval/section13_wave3_synth_scorecard.md")
SCORECARD_LOCK = threading.Lock()
TRAIN_CFG: dict[str, Any] = {
    "threads": 12,
    "workers": 4,
    "freq": 1.0,
    "use_shm": True,
    "omp_bind": True,
}


def run_wsl(cmd: str) -> None:
    print(f"[WSL] {cmd[:240]}{'...' if len(cmd) > 240 else ''}", flush=True)
    subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)


def _train_and_export(
    *,
    work_dir: Path,
    tag: str,
    base_model_wsl: str,
    arrows: list[dict[str, Any]],
    out_mlmodel_wsl: str,
    base_dir: str = "L",
    resize_mode: str = "union",
    epochs: int = 6,
    lr: float = 1.5e-4,
    force_retrain: bool = False,
) -> tuple[float, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_arrows_wsl: list[str] = []
    for a in arrows:
        if "compile_dir" in a:
            compile_page_dir_to_arrow(
                Path(a["compile_dir"]),
                Path(a["arrow"]),
                pattern=a.get("pattern", "*.xml"),
                force=bool(a.get("force_compile", False)),
            )
            ap = Path(a["arrow"])
        else:
            ap = Path(a["existing"])
            if not ap.exists():
                raise FileNotFoundError(f"Missing existing arrow: {ap}")
        wsl_ap = windows_to_wsl_path(ap.resolve())
        for _ in range(int(a.get("repeat", 1))):
            raw_arrows_wsl.append(wsl_ap)

    tag_dir = work_dir / tag
    existing_best = (
        sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)
        if tag_dir.exists()
        else []
    )
    train_min = 0.0
    if existing_best and not force_retrain:
        best = existing_best[-1]
        print(f"[Train] Reusing existing checkpoint {best.name}", flush=True)
    else:
        t0 = time.perf_counter()
        wsl_work = windows_to_wsl_path(work_dir.resolve())
        wsl_tag_dir = f"{wsl_work}/{tag}"
        threads = int(TRAIN_CFG["threads"])
        workers = int(TRAIN_CFG["workers"])
        freq = float(TRAIN_CFG["freq"])
        env_prefix = (
            f"OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} "
            if TRAIN_CFG["omp_bind"]
            else ""
        )
        if TRAIN_CFG["use_shm"]:
            shm_dir = f"/dev/shm/kraken_w3_{tag}"
            uniq_map: dict[str, str] = {}
            cp_cmds: list[str] = []
            for idx, src_p in enumerate(raw_arrows_wsl):
                if src_p not in uniq_map:
                    dst_p = f"{shm_dir}/s{idx:02d}_{Path(src_p).name}"
                    uniq_map[src_p] = dst_p
                    cp_cmds.append(f"cp -f '{src_p}' '{dst_p}'")
            shm_arrows_arg = " ".join(f"'{uniq_map[p]}'" for p in raw_arrows_wsl)
            cp_block = " && ".join(cp_cmds)
            run_wsl(
                f"set -e; trap 'rm -rf {shm_dir}' EXIT; "
                f"rm -rf '{shm_dir}' && mkdir -p '{shm_dir}' '{wsl_tag_dir}' && {cp_block} && "
                f"cd '{shm_dir}' && {env_prefix}"
                f"/home/frohrweck/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads {threads} --workers {workers} -s 42 "
                f"train -f binary -i '{base_model_wsl}' --resize {resize_mode} --base-dir {base_dir} "
                f"-B 1 --accumulate-grad-batches 8 -r {lr} --schedule cosine --cos-max {epochs} "
                f"-F {freq} -q fixed -N {epochs} -o '{tag}' {shm_arrows_arg} && "
                f"rm -f '{wsl_tag_dir}'/best_*.safetensors && cp -f '{shm_dir}/{tag}'/best_*.safetensors '{wsl_tag_dir}/'"
            )
        else:
            arrows_arg = " ".join(f"'{p}'" for p in raw_arrows_wsl)
            run_wsl(
                f"set -e; cd '{wsl_work}' && rm -rf '{tag}' && {env_prefix}"
                f"/home/frohrweck/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads {threads} --workers {workers} -s 42 "
                f"train -f binary -i '{base_model_wsl}' --resize {resize_mode} --base-dir {base_dir} "
                f"-B 1 --accumulate-grad-batches 8 -r {lr} --schedule cosine --cos-max {epochs} "
                f"-F {freq} -q fixed -N {epochs} -o '{tag}' {arrows_arg}"
            )
        train_min = (time.perf_counter() - t0) / 60.0
        bests = sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)
        if not bests:
            raise RuntimeError(f"No best_*.safetensors produced in {tag_dir}")
        best = bests[-1]

    wsl_best = windows_to_wsl_path(best.resolve())
    run_wsl(
        f"set -e; rm -f '{out_mlmodel_wsl}' && "
        f"/home/frohrweck/kraken-venv/bin/ketos convert -o '{out_mlmodel_wsl}' --weights-format coreml '{wsl_best}'"
    )
    print(f"[Export] {best.name} -> {out_mlmodel_wsl} ({train_min:.1f} min)", flush=True)
    return round(train_min, 1), best.name


# ---------------------------------------------------------------------------
# Job Specifications
# ---------------------------------------------------------------------------
JOBS: dict[str, dict[str, Any]] = {
    # === PART A: Finish the 2 Held Clean Models with Extra Human-GT Data ===
    "clean_sanskrit_v2_12ep": {
        "kind": "clean_line_cer",
        "title": "Sanskrit Devanagari Clean v2 (11,001 lines / 18 MSS, 12 cosine epochs, fresh from CATMuS 1.6)",
        "preset": "sanskrit_devanagari_ft",
        "base_model": "/home/frohrweck/kraken-models/catmus-medieval-1.6.0.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/sanskrit_devanagari_ft.mlmodel",
        "cand_model": "/home/frohrweck/kraken-models/sanskrit_devanagari_ft_s13_cand.mlmodel",
        "work_dir": Path("data/ft_sanskrit_devanagari_v2"),
        "tag": "ft_sanskrit_v2_11k_12ep",
        "base_dir": "L",
        "resize": "new",
        "epochs": 12,
        "lr": 2.5e-4,
        "arrows": [
            {
                "compile_dir": Path("data/ft_sanskrit_devanagari_v2/train_page"),
                "arrow": Path("data/ft_sanskrit_devanagari_v2/dataset_11k.arrow"),
                "repeat": 1,
            },
        ],
        "line_cer_sets": [
            {
                "id": "test_M00635",
                "img_dir": Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test"),
                "gt_dir": Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test"),
                "max_lines": 200,
            },
            {
                "id": "test_multi_ms",
                "img_dir": Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test_multi_ms"),
                "gt_dir": Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test_multi_ms"),
                "max_lines": 250,
            },
        ],
    },
    "clean_western_humanist_v3": {
        "kind": "clean_hybrid",
        "title": "16th-c. Humanist Latin Clean v3 (Gwalther x2 + Full 7-Zip Bullinger Latin x1, 8 ep, fresh from McCATMuS V1)",
        "preset": "western_early_modern_ft",
        "base_model": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/western_early_modern_ft.mlmodel",
        "cand_model": "/home/frohrweck/kraken-models/western_early_modern_ft_s13_cand.mlmodel",
        "work_dir": Path("data/ft_western_em_v3"),
        "tag": "ft_western_humanist_v3_full",
        "base_dir": "L",
        "resize": "union",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_western_em_v1/dataset.arrow"), "repeat": 2},
            {
                "compile_dir": Path("data/ft_western_em_v3/train_bullinger_la_full"),
                "arrow": Path("data/ft_western_em_v3/bullinger_full_la.arrow"),
                "repeat": 1,
            },
        ],
        "primary_pack": "gold12_western_em_gwalther",
        "expansion_packs": ["s13_eval_bullinger_16c_latin"],
        "line_cer_sets": [
            {
                "id": "bullinger_test_la",
                "img_dir": Path("data/corpora_htr/em_bullinger_lat_deu_16c/test_lines_la"),
                "gt_dir": Path("data/corpora_htr/em_bullinger_lat_deu_16c/test_lines_la"),
                "max_lines": 200,
            },
        ],
    },
    # === PART B: Wave 3 Fresh-From-Original-Base Joint Synthetic Variants (Separate Models!) ===
    "synth_greek_papyrus_v3": {
        "kind": "synth_pack",
        "title": "Wave 3 Greek Papyri Synth v3 (Fresh from PTA greek_minuscule: Zenon x2 + Hell-Date + 25% Synth)",
        "clean_preset": "greek_papyrus_ft",
        "synth_preset": "greek_papyrus_ft_synth_v3",
        "base_model": "/home/frohrweck/kraken-models/greek_minuscule_s9-12_NFC.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/greek_papyrus_ft_synth_v3.mlmodel",
        "work_dir": Path("data/ft_greek_papyrus_v3_synth"),
        "tag": "ft_greek_papyrus_synth_v3",
        "base_dir": "L",
        "resize": "union",
        "epochs": 8,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_greek_papyrus_v1/dataset.arrow"), "repeat": 2},
            {"existing": Path("data/ft_greek_papyrus_v2_clean/helldate.arrow"), "repeat": 1},
            {"existing": Path("data/ft_greek_papyrus_v2_synth/synth_v2.arrow"), "repeat": 1},
            {
                "compile_dir": Path("data/ft_greek_papyrus_v3_synth/helldate_synth"),
                "arrow": Path("data/ft_greek_papyrus_v3_synth/helldate_synth.arrow"),
                "repeat": 1,
            },
        ],
        "packs": ["p2_greek_papyri_byz", "s13_eval_greek_papyrus_helldate"],
    },
    "synth_syriac_codex_v2": {
        "kind": "synth_pack",
        "title": "Wave 3 Classical Syriac Synth v2 (Fresh from Sophro Mhiro: Serto + Estrangelo + Alqosh x5 + 25% Synth)",
        "clean_preset": "syriac_codex_ft",
        "synth_preset": "syriac_codex_ft_synth_v2",
        "base_model": "/home/frohrweck/kraken-models/syriac_sophro_mhiro.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/syriac_codex_ft_synth_v2.mlmodel",
        "work_dir": Path("data/ft_syriac_codex_v3_synth"),
        "tag": "ft_syriac_codex_synth_v2",
        "base_dir": "R",
        "resize": "union",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_syriac_codex_v3/serto_estrangelo.arrow"), "repeat": 1},
            {"existing": Path("data/ft_syriac_codex_v3/alqosh_east.arrow"), "repeat": 5},
            {
                "compile_dir": Path("data/ft_syriac_codex_v3_synth/syriac_synth"),
                "arrow": Path("data/ft_syriac_codex_v3_synth/syriac_synth.arrow"),
                "repeat": 1,
            },
        ],
        "packs": ["gold24_syriac_serto_estrangelo", "s13_eval_syriac_east_alqosh65"],
    },
    "synth_greek_byz_ren_v2": {
        "kind": "synth_pack",
        "title": "Wave 3 Byzantine & Renaissance Greek Synth v2 (Fresh from PTA greek_minuscule: Byz v2 Clean + 25% Synth)",
        "clean_preset": "greek_byz_ren_ft",
        "synth_preset": "greek_byz_ren_ft_synth_v2",
        "base_model": "/home/frohrweck/kraken-models/greek_minuscule_s9-12_NFC.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/greek_byz_ren_ft_synth_v2.mlmodel",
        "work_dir": Path("data/ft_greek_byz_ren_v2_synth"),
        "tag": "ft_greek_byz_ren_synth_v2",
        "base_dir": "L",
        "resize": "union",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_greek_byz_ren_v2/dataset.arrow"), "repeat": 1},
            {
                "compile_dir": Path("data/ft_greek_byz_ren_v2_synth/byz_synth"),
                "arrow": Path("data/ft_greek_byz_ren_v2_synth/byz_synth.arrow"),
                "repeat": 1,
            },
        ],
        "packs": ["gold12_greek_byz_ren", "s13_eval_greek_palatine_10c"],
    },
    "synth_german_kurrent_v2": {
        "kind": "synth_pack",
        "title": "Wave 3 German Kurrent Synth v2 (Fresh from McCATMuS V1: Kurrent v2 Clean + 25% Synth)",
        "clean_preset": "german_kurrent_ft",
        "synth_preset": "german_kurrent_ft_synth_v2",
        "base_model": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/german_kurrent_ft_synth_v2.mlmodel",
        "work_dir": Path("data/ft_german_kurrent_v2_synth"),
        "tag": "ft_german_kurrent_synth_v2",
        "base_dir": "L",
        "resize": "union",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_german_kurrent_v1/dataset.arrow"), "repeat": 1},
            {"existing": Path("data/ft_german_kurrent_v2/dresden.arrow"), "repeat": 2},
            {"existing": Path("data/ft_german_kurrent_v2/swiss19c.arrow"), "repeat": 1},
            {
                "compile_dir": Path("data/ft_german_kurrent_v2_synth/kurrent_synth"),
                "arrow": Path("data/ft_german_kurrent_v2_synth/kurrent_synth.arrow"),
                "repeat": 1,
            },
        ],
        "packs": ["gold12_german_kurrent", "s13_eval_german_dresden_kurrent"],
    },
    "synth_european_vernacular_v2": {
        "kind": "synth_pack",
        "title": "Wave 3 European Vernacular EM Synth v2 (Fresh from McCATMuS V1: CREMMA-17/18 + EpiSearch + 25% Synth)",
        "clean_preset": "european_vernacular_em_ft",
        "synth_preset": "european_vernacular_em_ft_synth_v2",
        "base_model": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/european_vernacular_em_ft_synth_v2.mlmodel",
        "work_dir": Path("data/ft_european_vernacular_v1_synth"),
        "tag": "ft_european_vernacular_synth_v2",
        "base_dir": "L",
        "resize": "union",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_european_vernacular_em_v1/cremma17_clean.arrow"), "repeat": 2},
            {"existing": Path("data/ft_european_vernacular_em_v1/cremma18_clean.arrow"), "repeat": 1},
            {"existing": Path("data/ft_european_vernacular_em_v1/episearch_clean.arrow"), "repeat": 3},
            {
                "compile_dir": Path("data/ft_european_vernacular_v1_synth/vernac_synth"),
                "arrow": Path("data/ft_european_vernacular_v1_synth/vernac_synth.arrow"),
                "repeat": 1,
            },
        ],
        "packs": ["gold20_early_modern", "s13_eval_french_cremma18", "s13_eval_italian_episearch_18c"],
    },
    "synth_western_humanist_v2": {
        "kind": "synth_hybrid",
        "title": "Wave 3 16th-c. Humanist Latin Synth v2 (Fresh from McCATMuS V1: Gwalther x2 + Full Bullinger + 25% Synth)",
        "clean_preset": "western_early_modern_ft",
        "synth_preset": "western_early_modern_ft_synth_v2",
        "clean_model": "/home/frohrweck/kraken-models/western_early_modern_ft.mlmodel",
        "base_model": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/western_early_modern_ft_synth_v2.mlmodel",
        "work_dir": Path("data/ft_western_em_v3_synth"),
        "tag": "ft_western_humanist_synth_v2",
        "base_dir": "L",
        "resize": "union",
        "epochs": 5,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_western_em_v1/dataset.arrow"), "repeat": 2},
            {"existing": Path("data/ft_western_em_v3/bullinger_full_la.arrow"), "repeat": 1},
            {
                "compile_dir": Path("data/ft_western_em_v3_synth/gwalther_synth"),
                "arrow": Path("data/ft_western_em_v3_synth/gwalther_synth.arrow"),
                "repeat": 2,
            },
            {
                "compile_dir": Path("data/ft_western_em_v3_synth/bullinger_synth"),
                "arrow": Path("data/ft_western_em_v3_synth/bullinger_synth.arrow"),
                "repeat": 1,
            },
        ],
        "packs": ["gold12_western_em_gwalther", "s13_eval_bullinger_16c_latin"],
        "line_cer_sets": [
            {
                "id": "bullinger_test_la",
                "img_dir": Path("data/corpora_htr/em_bullinger_lat_deu_16c/test_lines_la"),
                "gt_dir": Path("data/corpora_htr/em_bullinger_lat_deu_16c/test_lines_la"),
                "max_lines": 200,
            },
        ],
    },
    "synth_german_kanzlei_v2": {
        "kind": "synth_pack",
        "title": "Wave 3 German Kanzlei Synth v2 (Fresh from CATMuS 1.6: Kanzlei v1+v2 Clean + 25% Synth)",
        "clean_preset": "german_kanzlei_ft",
        "synth_preset": "german_kanzlei_ft_synth_v2",
        "base_model": "/home/frohrweck/kraken-models/catmus-medieval-1.6.0.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/german_kanzlei_ft_synth_v2.mlmodel",
        "work_dir": Path("data/ft_german_kanzlei_v2_synth"),
        "tag": "ft_german_kanzlei_synth_v2",
        "base_dir": "L",
        "resize": "union",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_german_kanzlei_v1/dataset.arrow"), "repeat": 1},
            {"existing": Path("data/ft_german_kanzlei_v2/s13_kanzlei.arrow"), "repeat": 1},
            {
                "compile_dir": Path("data/ft_german_kanzlei_v2_synth/kanzlei_v1_synth"),
                "arrow": Path("data/ft_german_kanzlei_v2_synth/kanzlei_v1_synth.arrow"),
                "repeat": 1,
            },
            {
                "compile_dir": Path("data/ft_german_kanzlei_v2_synth/kanzlei_v2_synth"),
                "arrow": Path("data/ft_german_kanzlei_v2_synth/kanzlei_v2_synth.arrow"),
                "repeat": 1,
            },
        ],
        "packs": [
            "gold12_german_kanzlei",
            "s13_eval_german_bbaw_kanzlei",
            "s13_eval_german_bbaw_waterdamaged",
            "s13_eval_german_icfhr2016",
        ],
    },
    "synth_arabic_doc_v3": {
        "kind": "synth_pack",
        "title": "Wave 3 Arabic Documentary Synth v3 (Fresh from Muharaf: v6 Clean + PGP/RASAM/Agapet Synth)",
        "clean_preset": "arabic_documentary_ft",
        "synth_preset": "arabic_documentary_ft_synth_v3",
        "base_model": "/home/frohrweck/kraken-models/muharaf_rec_best.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/arabic_documentary_ft_synth_v3.mlmodel",
        "work_dir": Path("data/ft_arabic_doc_v6_synth_v3"),
        "tag": "ft_arabic_doc_synth_v3",
        "base_dir": "R",
        "resize": "union",
        "epochs": 5,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_arabic_doc_v4/pgp.arrow"), "repeat": 2},
            {"existing": Path("data/ft_arabic_doc_v4/rasam.arrow"), "repeat": 1},
            {"existing": Path("data/ft_arabic_doc_v5/muharaf.arrow"), "repeat": 1},
            {"existing": Path("data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow"), "repeat": 1},
            {"existing": Path("data/ft_arabic_doc_v6_synth/pgp_synth.arrow"), "repeat": 1},
            {"existing": Path("data/ft_arabic_doc_v6_synth/rasam_synth.arrow"), "repeat": 1},
            {
                "compile_dir": Path("data/ft_arabic_doc_v6_synth_v3/agapet_synth"),
                "arrow": Path("data/ft_arabic_doc_v6_synth_v3/agapet_synth.arrow"),
                "repeat": 1,
            },
        ],
        "packs": ["gold20_arabic_regional", "s13_eval_arabic_agapet"],
    },
    "synth_sanskrit_v2": {
        "kind": "synth_line_cer",
        "title": "Wave 3 Sanskrit Devanagari Synth v2 (Fresh from CATMuS 1.6: 11k Clean + 3.5k Pothi Synth, 12 ep)",
        "clean_preset": "sanskrit_devanagari_ft",
        "synth_preset": "sanskrit_devanagari_ft_synth_v2",
        "clean_model": "/home/frohrweck/kraken-models/sanskrit_devanagari_ft.mlmodel",
        "base_model": "/home/frohrweck/kraken-models/catmus-medieval-1.6.0.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/sanskrit_devanagari_ft_synth_v2.mlmodel",
        "work_dir": Path("data/ft_sanskrit_devanagari_v2_synth"),
        "tag": "ft_sanskrit_synth_v2",
        "base_dir": "L",
        "resize": "new",
        "epochs": 12,
        "lr": 2.5e-4,
        "arrows": [
            {"existing": Path("data/ft_sanskrit_devanagari_v2/dataset_11k.arrow"), "repeat": 1},
            {
                "compile_dir": Path("data/ft_sanskrit_devanagari_v2_synth/sanskrit_synth"),
                "arrow": Path("data/ft_sanskrit_devanagari_v2_synth/sanskrit_synth.arrow"),
                "repeat": 1,
            },
        ],
        "line_cer_sets": [
            {
                "id": "test_M00635",
                "img_dir": Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test"),
                "gt_dir": Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test"),
                "max_lines": 200,
            },
            {
                "id": "test_multi_ms",
                "img_dir": Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test_multi_ms"),
                "gt_dir": Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test_multi_ms"),
                "max_lines": 250,
            },
        ],
    },
    "synth_ethiopic_v2": {
        "kind": "synth_line_cer",
        "title": "Wave 3 Ethiopic Ge'ez Synth v2 (Fresh from CATMuS 1.6: 15k Clean + 4.5k Frontier Synth, 6 ep)",
        "clean_preset": "ethiopic_geez_ft",
        "synth_preset": "ethiopic_geez_ft_synth_v2",
        "clean_model": "/home/frohrweck/kraken-models/ethiopic_geez_ft.mlmodel",
        "base_model": "/home/frohrweck/kraken-models/catmus-medieval-1.6.0.mlmodel",
        "out_model": "/home/frohrweck/kraken-models/ethiopic_geez_ft_synth_v2.mlmodel",
        "work_dir": Path("data/ft_ethiopic_geez_v2_synth"),
        "tag": "ft_ethiopic_synth_v2",
        "base_dir": "L",
        "resize": "new",
        "epochs": 6,
        "lr": 2.0e-4,
        "arrows": [
            {"existing": Path("data/ft_ethiopic_geez_v2/dataset_15k.arrow"), "repeat": 1},
            {
                "compile_dir": Path("data/ft_ethiopic_geez_v2_synth/ethiopic_synth"),
                "arrow": Path("data/ft_ethiopic_geez_v2_synth/ethiopic_synth.arrow"),
                "repeat": 1,
            },
        ],
        "line_cer_sets": [
            {
                "id": "test_18th",
                "img_dir": Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_18th/image_18th"),
                "gt_dir": Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_18th/gt_18th"),
                "max_lines": 150,
            },
            {
                "id": "test_rand",
                "img_dir": Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_rand/image_rand"),
                "gt_dir": Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_rand/gt_rand"),
                "max_lines": 150,
            },
        ],
    },
}


def load_scorecard() -> dict[str, Any]:
    if SCORECARD_JSON.exists():
        return json.loads(SCORECARD_JSON.read_text(encoding="utf-8"))
    return {"updated_at": "", "jobs": {}}


def save_scorecard(sc: dict[str, Any]) -> None:
    with SCORECARD_LOCK:
        sc["updated_at"] = datetime.now(timezone.utc).isoformat()
        SCORECARD_JSON.parent.mkdir(parents=True, exist_ok=True)
        SCORECARD_JSON.write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")

        lines = [
            "# Section 13 Phase 2 + Wave 3 Fresh-From-Original-Base Synthetic Scorecard",
            f"- **Updated:** `{sc['updated_at']}`",
            "",
            "| Job | Model / Preset | Eval Summary (Clean/Base → Candidate/Synth) | Train Min | Status / Verdict |",
            "|---|---|---|---:|---|",
        ]
        for jid, j in sc.get("jobs", {}).items():
            if j.get("error"):
                lines.append(f"| `{jid}` | `{j.get('preset','')}` | ERROR: `{j['error'][:120]}` | 0.0m | **ERROR** |")
                continue
            parts: list[str] = []
            for p in j.get("pack_evals") or []:
                b, c = p["base"]["tri_f1"], p["cand"]["tri_f1"]
                bc, cc = p["base"]["skel_cer"] * 100.0, p["cand"]["skel_cer"] * 100.0
                parts.append(f"`{p['pack_id']}`: F1 {b:.3f}→**{c:.3f}** ({c-b:+.3f}), CER {bc:.1f}%→{cc:.1f}%")
            for l in j.get("line_cer_evals") or []:
                bc, cc = l["base"]["cer"] * 100.0, l["cand"]["cer"] * 100.0
                parts.append(f"`{l['id']}`: CER {bc:.2f}%→**{cc:.2f}%** ({cc-bc:+.2f}pp, exact {l['base']['exact']}→{l['cand']['exact']})")
            lines.append(
                f"| `{jid}` | `{j.get('preset','')}` | {' ; '.join(parts) or '—'} | {j.get('train_min', 0):.1f}m | **{j.get('verdict','DONE')}** |"
            )
        SCORECARD_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_job(jid: str, spec: dict[str, Any], sc: dict[str, Any], *, force_retrain: bool = False) -> None:
    print(f"\n{'='*82}\n[WAVE3 JOB] {jid}: {spec['title']}\n{'='*82}", flush=True)
    kind = spec["kind"]

    if kind == "clean_line_cer":
        tmin, ckpt = _train_and_export(
            work_dir=spec["work_dir"],
            tag=spec["tag"],
            base_model_wsl=spec["base_model"],
            arrows=spec["arrows"],
            out_mlmodel_wsl=spec["cand_model"],
            base_dir=spec["base_dir"],
            resize_mode=spec["resize"],
            epochs=spec["epochs"],
            lr=spec["lr"],
            force_retrain=force_retrain,
        )
        line_evals = []
        for ls in spec["line_cer_sets"]:
            b = eval_line_cer_wsl(spec["prod_model"], ls["img_dir"], ls["gt_dir"], max_lines=ls["max_lines"])
            c = eval_line_cer_wsl(spec["cand_model"], ls["img_dir"], ls["gt_dir"], max_lines=ls["max_lines"])
            line_evals.append({"id": ls["id"], "base": b, "cand": c})
            print(f"  [LineCER] {ls['id']}: base={b['cer']*100:.2f}% -> cand={c['cer']*100:.2f}%", flush=True)
        b_mean = sum(x["base"]["cer"] for x in line_evals) / len(line_evals)
        c_mean = sum(x["cand"]["cer"] for x in line_evals) / len(line_evals)
        m00635 = line_evals[0]
        promote = (c_mean < b_mean - 0.005) and (m00635["cand"]["cer"] <= m00635["base"]["cer"] + 0.015)
        if promote:
            prod, cand = spec["prod_model"], spec["cand_model"]
            run_wsl(f"set -e; cp -n '{prod}' '{prod}.pre_s13.bak'; cp -f '{cand}' '{prod}'")
        sc["jobs"][jid] = {
            "kind": kind,
            "preset": spec["preset"],
            "checkpoint": ckpt,
            "train_min": tmin,
            "line_cer_evals": line_evals,
            "verdict": "PROMOTED" if promote else "HELD_AS_CANDIDATE",
        }
        save_scorecard(sc)
        return

    if kind == "clean_hybrid":
        tmin, ckpt = _train_and_export(
            work_dir=spec["work_dir"],
            tag=spec["tag"],
            base_model_wsl=spec["base_model"],
            arrows=spec["arrows"],
            out_mlmodel_wsl=spec["cand_model"],
            base_dir=spec["base_dir"],
            resize_mode=spec["resize"],
            epochs=spec["epochs"],
            lr=spec["lr"],
            force_retrain=force_retrain,
        )
        preset = spec["preset"]
        cand_preset = f"{preset}_s13_cand"
        pack_evals = []
        for pid in [spec["primary_pack"]] + list(spec.get("expansion_packs") or []):
            b = run_eval_pack(pid, preset, f"w3_base_{jid}_{pid}")
            c = run_eval_pack(pid, cand_preset, f"w3_cand_{jid}_{pid}")
            pack_evals.append({"pack_id": pid, "base": b, "cand": c})
            print(f"  [PackEval] {pid}: base={b['tri_f1']:.3f} -> cand={c['tri_f1']:.3f}", flush=True)
        line_evals = []
        for ls in spec.get("line_cer_sets") or []:
            b = eval_line_cer_wsl(spec["prod_model"], ls["img_dir"], ls["gt_dir"], max_lines=ls["max_lines"])
            c = eval_line_cer_wsl(spec["cand_model"], ls["img_dir"], ls["gt_dir"], max_lines=ls["max_lines"])
            line_evals.append({"id": ls["id"], "base": b, "cand": c})
            print(f"  [LineCER] {ls['id']}: base={b['cer']*100:.2f}% -> cand={c['cer']*100:.2f}%", flush=True)
        prim = pack_evals[0]
        gwalther_ok = (prim["cand"]["tri_f1"] >= prim["base"]["tri_f1"] - 0.015) and (prim["cand"]["tri_f1"] >= 0.905)
        bull_gain = bool(line_evals) and (line_evals[0]["cand"]["cer"] < line_evals[0]["base"]["cer"] - 0.01)
        promote = gwalther_ok and bull_gain
        if promote:
            prod, cand = spec["prod_model"], spec["cand_model"]
            run_wsl(f"set -e; cp -n '{prod}' '{prod}.pre_s13.bak'; cp -f '{cand}' '{prod}'")
        sc["jobs"][jid] = {
            "kind": kind,
            "preset": preset,
            "checkpoint": ckpt,
            "train_min": tmin,
            "pack_evals": pack_evals,
            "line_cer_evals": line_evals,
            "verdict": "PROMOTED" if promote else "HELD_AS_CANDIDATE",
        }
        save_scorecard(sc)
        return

    if kind in {"synth_pack", "synth_hybrid"}:
        tmin, ckpt = _train_and_export(
            work_dir=spec["work_dir"],
            tag=spec["tag"],
            base_model_wsl=spec["base_model"],
            arrows=spec["arrows"],
            out_mlmodel_wsl=spec["out_model"],
            base_dir=spec["base_dir"],
            resize_mode=spec["resize"],
            epochs=spec["epochs"],
            lr=spec["lr"],
            force_retrain=force_retrain,
        )
        c_preset = spec["clean_preset"]
        s_preset = spec["synth_preset"]
        pack_evals = []
        for pid in spec["packs"]:
            b = run_eval_pack(pid, c_preset, f"w3_clean_{jid}_{pid}")
            c = run_eval_pack(pid, s_preset, f"w3_synth_{jid}_{pid}")
            pack_evals.append({"pack_id": pid, "base": b, "cand": c})
            print(f"  [SynthPack] {pid}: clean={b['tri_f1']:.3f} -> synth={c['tri_f1']:.3f}", flush=True)
        line_evals = []
        for ls in spec.get("line_cer_sets") or []:
            b = eval_line_cer_wsl(spec["clean_model"], ls["img_dir"], ls["gt_dir"], max_lines=ls["max_lines"])
            c = eval_line_cer_wsl(spec["out_model"], ls["img_dir"], ls["gt_dir"], max_lines=ls["max_lines"])
            line_evals.append({"id": ls["id"], "base": b, "cand": c})
            print(f"  [SynthLineCER] {ls['id']}: clean={b['cer']*100:.2f}% -> synth={c['cer']*100:.2f}%", flush=True)
        sc["jobs"][jid] = {
            "kind": kind,
            "preset": s_preset,
            "clean_preset": c_preset,
            "checkpoint": ckpt,
            "train_min": tmin,
            "pack_evals": pack_evals,
            "line_cer_evals": line_evals,
            "verdict": "INSTALLED_SEPARATE",
        }
        save_scorecard(sc)
        return

    if kind == "synth_line_cer":
        tmin, ckpt = _train_and_export(
            work_dir=spec["work_dir"],
            tag=spec["tag"],
            base_model_wsl=spec["base_model"],
            arrows=spec["arrows"],
            out_mlmodel_wsl=spec["out_model"],
            base_dir=spec["base_dir"],
            resize_mode=spec["resize"],
            epochs=spec["epochs"],
            lr=spec["lr"],
            force_retrain=force_retrain,
        )
        line_evals = []
        for ls in spec["line_cer_sets"]:
            b = eval_line_cer_wsl(spec["clean_model"], ls["img_dir"], ls["gt_dir"], max_lines=ls["max_lines"])
            c = eval_line_cer_wsl(spec["out_model"], ls["img_dir"], ls["gt_dir"], max_lines=ls["max_lines"])
            line_evals.append({"id": ls["id"], "base": b, "cand": c})
            print(f"  [SynthLineCER] {ls['id']}: clean={b['cer']*100:.2f}% -> synth={c['cer']*100:.2f}%", flush=True)
        sc["jobs"][jid] = {
            "kind": kind,
            "preset": spec["synth_preset"],
            "clean_preset": spec["clean_preset"],
            "checkpoint": ckpt,
            "train_min": tmin,
            "line_cer_evals": line_evals,
            "verdict": "INSTALLED_SEPARATE",
        }
        save_scorecard(sc)
        return

    raise ValueError(f"Unknown job kind: {kind}")


def _run_queue(q_jobs: list[str], sc: dict[str, Any], *, force: bool, skip_done: bool) -> None:
    for jid in q_jobs:
        if skip_done:
            with SCORECARD_LOCK:
                already = jid in sc.get("jobs", {}) and not sc["jobs"][jid].get("error")
            if already:
                print(f"[SKIP] {jid} already completed in scorecard.", flush=True)
                continue
        try:
            run_job(jid, JOBS[jid], sc, force_retrain=force)
        except Exception as exc:
            traceback.print_exc()
            with SCORECARD_LOCK:
                sc["jobs"][jid] = {
                    "preset": JOBS[jid].get("synth_preset") or JOBS[jid].get("preset", ""),
                    "error": f"{type(exc).__name__}: {exc}",
                    "verdict": "ERROR",
                }
            save_scorecard(sc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", default=list(JOBS.keys()))
    ap.add_argument(
        "--parallel-queues",
        nargs="+",
        default=None,
        help="Run N independent comma-separated job queues in parallel (e.g. 'jobA,jobB' 'jobC,jobD')",
    )
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--freq", type=float, default=1.0)
    ap.add_argument("--no-shm", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()

    is_par = bool(args.parallel_queues and len(args.parallel_queues) > 1)
    TRAIN_CFG["threads"] = int(args.threads if args.threads is not None else (5 if is_par else 12))
    TRAIN_CFG["workers"] = int(args.workers if args.workers is not None else (2 if is_par else 4))
    TRAIN_CFG["freq"] = float(args.freq)
    TRAIN_CFG["use_shm"] = not bool(args.no_shm)
    print(f"[Config] {TRAIN_CFG}", flush=True)

    sc = load_scorecard()
    if args.parallel_queues:
        queues = [[j.strip() for j in q.split(",") if j.strip()] for q in args.parallel_queues]
        for q in queues:
            for jid in q:
                if jid not in JOBS:
                    raise SystemExit(f"Unknown job `{jid}`. Valid: {list(JOBS.keys())}")
        with ThreadPoolExecutor(max_workers=len(queues)) as ex:
            futs = [ex.submit(_run_queue, q, sc, force=args.force, skip_done=args.skip_done) for q in queues]
            for f in futs:
                f.result()
    else:
        for jid in args.jobs:
            if jid not in JOBS:
                raise SystemExit(f"Unknown job `{jid}`. Valid: {list(JOBS.keys())}")
        _run_queue(args.jobs, sc, force=args.force, skip_done=args.skip_done)
    print(f"\n[DONE] Scorecard written to {SCORECARD_MD}", flush=True)


if __name__ == "__main__":
    main()
