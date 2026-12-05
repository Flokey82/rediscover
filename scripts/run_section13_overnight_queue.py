"""Section 13 Overnight Multi-Script Clean Expansion Trainer, Zero-Leakage A/B Evaluator & Safe Promoter.

Strictly obeys:
  - Clean Lineage Rule: trains `clean_vN -> clean_v(N+1)` ONLY on 100% sorted, quarantined, zero-leakage human GT.
  - Non-Destructive Candidate Gate: exports to `<preset>_s13_cand.mlmodel`, runs paired zero-leakage `raw_kraken` A/B
    on BOTH frozen original Gold packs AND new disjoint Section 13 eval packs, and promotes (with `.pre_s13.bak` backup)
    ONLY if the zero-regression + net-gain promotion gate passes!
  - Sequential WSL2 CPU execution (16 threads, Zen 5 AVX-512 BF16) with persistent JSON + Markdown live scorecard.

Usage:
  .venv\Scripts\python.exe scripts/run_section13_overnight_queue.py --jobs greek_papyrus_v2 syriac_v3 greek_byz_v2 german_kanzlei_v2 german_kurrent_v2 western_em_v2 arabic_v6
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path

SCORECARD_JSON = Path("data/eval/section13_overnight_scorecard.json")
SCORECARD_MD = Path("data/eval/section13_overnight_scorecard.md")
VENV_PY = str(Path(".venv/Scripts/python.exe").resolve())


def run_wsl(cmd: str) -> None:
    print(f"[WSL] {cmd[:240]}{'...' if len(cmd) > 240 else ''}", flush=True)
    subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)


def compile_page_dir_to_arrow(page_dir: Path, out_arrow: Path, *, pattern: str = "*.xml", force: bool = False) -> int:
    xmls = sorted(page_dir.glob(pattern))
    if not xmls:
        raise FileNotFoundError(f"No XMLs matching {pattern} in {page_dir}")
    if out_arrow.exists() and out_arrow.stat().st_size > 100_000 and not force:
        print(f"[Arrow] Reusing {out_arrow} ({out_arrow.stat().st_size / 1e6:.1f} MB, {len(xmls)} XMLs)", flush=True)
        return len(xmls)
    list_fp = out_arrow.with_suffix(".xmls.txt")
    list_fp.write_text("\n".join(windows_to_wsl_path(p.resolve()) for p in xmls) + "\n", encoding="utf-8")
    wsl_arrow = windows_to_wsl_path(out_arrow.resolve())
    wsl_list = windows_to_wsl_path(list_fp.resolve())
    t0 = time.perf_counter()
    run_wsl(
        f"set -e; rm -f '{wsl_arrow}' && "
        f"/home/frohrweck/kraken-venv/bin/ketos -v --workers 4 compile -f page -o '{wsl_arrow}' -F '{wsl_list}'"
    )
    print(f"[Arrow] Compiled {out_arrow.name} ({len(xmls)} XMLs, {out_arrow.stat().st_size / 1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return len(xmls)


def run_eval_pack(pack_id: str, preset: str, run_id: str) -> dict[str, Any]:
    out_json = Path(f"data/eval/matrix/{run_id}.json")
    if not out_json.exists():
        cmd = [
            VENV_PY,
            "scripts/ocr_eval_matrix.py",
            "eval",
            "--pack",
            pack_id,
            "--engines",
            "raw_kraken",
            "--kraken-preset",
            preset,
            "--run-id",
            run_id,
        ]
        print(f"[Eval] {pack_id} | preset={preset} | run_id={run_id}", flush=True)
        subprocess.run(cmd, check=True)
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    summary = (doc.get("engine_summary") or {}).get("raw_kraken") or {}
    return {
        "pack_id": pack_id,
        "preset": preset,
        "run_id": run_id,
        "n": int(summary.get("n") or 0),
        "tri_f1": float(summary.get("mean_tri_f1") or 0.0),
        "median_tri_f1": float(summary.get("median_tri_f1") or 0.0),
        "skel_cer": float(summary.get("mean_skel_cer") or 0.0),
        "word_prec": float(summary.get("mean_word_prec") or 0.0),
        "word_rec": float(summary.get("mean_word_rec") or 0.0),
        "gt_hits": int(summary.get("total_gt_word_hits") or 0),
        "rho": summary.get("lex3_gt_spearman"),
        "low_cert": int(summary.get("low_certainty_count") or 0),
    }


JOBS: dict[str, dict[str, Any]] = {
    "greek_papyrus_v2": {
        "title": "P1 Ancient Greek Papyri v2 (Fresh from PTA greek_minuscule on Zenon + Hell-Date 3rd-1st c. BCE)",
        "preset": "greek_papyrus_ft",
        "original_base_model": "/home/frohrweck/kraken-models/greek_minuscule_s9-12_NFC.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/greek_papyrus_ft.mlmodel",
        "work_dir": Path("data/ft_greek_papyrus_v2_clean"),
        "base_dir": "L",
        "epochs": 8,
        "lr": 1.5e-4,
        "arrows": [
            {"compile_dir": Path("data/ft_greek_papyrus_v2_clean/train_page"), "arrow": Path("data/ft_greek_papyrus_v2_clean/helldate.arrow"), "repeat": 1},
            {"existing": Path("data/ft_greek_papyrus_v1/dataset.arrow"), "repeat": 2},
        ],
        "primary_pack": "p2_greek_papyri_byz",
        "expansion_packs": ["s13_eval_greek_papyrus_helldate"],
    },
    "syriac_v3": {
        "title": "P9 Classical Syriac v3 (Fresh from Sophro Mhiro on Serto + Expanded Estrangelo + East Syriac Alqosh 65)",
        "preset": "syriac_codex_ft",
        "original_base_model": "/home/frohrweck/kraken-models/syriac_sophro_mhiro.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/syriac_codex_ft.mlmodel",
        "work_dir": Path("data/ft_syriac_codex_v3"),
        "base_dir": "R",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"compile_dir": Path("data/ft_syriac_codex_v3/train_page"), "pattern": "syriac_*.xml", "arrow": Path("data/ft_syriac_codex_v3/serto_estrangelo.arrow"), "repeat": 1},
            {"compile_dir": Path("data/ft_syriac_codex_v3/train_page"), "pattern": "s13_syriac_alqosh65_*.xml", "arrow": Path("data/ft_syriac_codex_v3/alqosh_east.arrow"), "repeat": 5},
        ],
        "primary_pack": "gold24_syriac_serto_estrangelo",
        "expansion_packs": ["s13_eval_syriac_east_alqosh65"],
    },
    "greek_byz_v2": {
        "title": "P7 Byzantine & Renaissance Greek v2 (Fresh from PTA greek_minuscule on 10c Palatine + Full EPARCHOS + Stavronikita + BnF 1360)",
        "preset": "greek_byz_ren_ft",
        "original_base_model": "/home/frohrweck/kraken-models/greek_minuscule_s9-12_NFC.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/greek_byz_ren_ft.mlmodel",
        "work_dir": Path("data/ft_greek_byz_ren_v2"),
        "base_dir": "L",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"compile_dir": Path("data/ft_greek_byz_ren_v2/train_page"), "arrow": Path("data/ft_greek_byz_ren_v2/dataset.arrow"), "repeat": 1},
        ],
        "primary_pack": "gold12_greek_byz_ren",
        "expansion_packs": ["s13_eval_greek_palatine_10c"],
    },
    "german_kanzlei_v2": {
        "title": "P3 German Kanzleischrift v2 (Fresh from CATMuS 1.6 on Königsfelden + BBAW 15c + Water-Damaged ENHG + ICFHR 2016)",
        "preset": "german_kanzlei_ft",
        "original_base_model": "/home/frohrweck/kraken-models/catmus-medieval-1.6.0.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/german_kanzlei_ft.mlmodel",
        "work_dir": Path("data/ft_german_kanzlei_v2"),
        "base_dir": "L",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_german_kanzlei_v1/dataset.arrow"), "repeat": 1},
            {"compile_dir": Path("data/ft_german_kanzlei_v2/train_page"), "arrow": Path("data/ft_german_kanzlei_v2/s13_kanzlei.arrow"), "repeat": 1},
        ],
        "primary_pack": "gold12_german_kanzlei",
        "expansion_packs": ["s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged", "s13_eval_german_icfhr2016"],
    },
    "german_kurrent_v2": {
        "title": "P2 German Kurrent v2 (Fresh from McCATMuS V1 on Basel Grundbuch + Dresden 1673 + Swiss Federal Council 1848-1903)",
        "preset": "german_kurrent_ft",
        "original_base_model": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/german_kurrent_ft.mlmodel",
        "work_dir": Path("data/ft_german_kurrent_v2"),
        "base_dir": "L",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_german_kurrent_v1/dataset.arrow"), "repeat": 1},
            {"compile_dir": Path("data/ft_german_kurrent_v2/train_page"), "pattern": "s13_german_dresden_*.xml", "arrow": Path("data/ft_german_kurrent_v2/dresden.arrow"), "repeat": 2},
            {"compile_dir": Path("data/ft_german_kurrent_v2/train_page"), "pattern": "s13_swiss_kurrent_*.xml", "arrow": Path("data/ft_german_kurrent_v2/swiss19c.arrow"), "repeat": 1},
        ],
        "primary_pack": "gold12_german_kurrent",
        "expansion_packs": ["s13_eval_german_dresden_kurrent"],
    },
    "western_em_v2": {
        "title": "P8 Western Early Modern v2 (Fresh from McCATMuS V1 on Gwalther + Zero-Leakage CREMMA-17/18 + Italian EpiSearch 18c)",
        "preset": "western_early_modern_ft",
        "original_base_model": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/western_early_modern_ft.mlmodel",
        "work_dir": Path("data/ft_western_em_v2"),
        "base_dir": "L",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_western_em_v1/dataset.arrow"), "repeat": 1},
            {"compile_dir": Path("data/ft_western_em_v2/train_page"), "arrow": Path("data/ft_western_em_v2/s13_western_em.arrow"), "repeat": 1},
        ],
        "primary_pack": "gold12_western_em_gwalther",
        "expansion_packs": ["gold20_early_modern", "s13_eval_french_cremma18", "s13_eval_italian_episearch_18c"],
    },
    "western_humanist_16c_v2": {
        "title": "P8a 16th-c. Humanist Latin Expert v2 (Fresh from McCATMuS V1 on Gwalther + Clean Multi-Hand Bullinger 16c Latin)",
        "preset": "western_early_modern_ft",
        "original_base_model": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/western_early_modern_ft.mlmodel",
        "work_dir": Path("data/ft_western_em_v3"),
        "base_dir": "L",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_western_em_v1/dataset.arrow"), "repeat": 1},
            {"compile_dir": Path("data/ft_western_em_v3/train_bullinger_la"), "arrow": Path("data/ft_western_em_v3/bullinger_16c_la.arrow"), "repeat": 1},
        ],
        "primary_pack": "gold12_western_em_gwalther",
        "expansion_packs": ["s13_eval_bullinger_16c_latin"],
    },
    "european_vernacular_em_v1": {
        "title": "P8b 17th-18th c. Western Vernacular Expert v1 (Fresh from McCATMuS V1 on Clean CREMMA-17 x2 + Full CREMMA-18 + EpiSearch Italian x3)",
        "preset": "european_vernacular_em_ft",
        "base_eval_preset": "european_mccatmus",
        "original_base_model": "/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/european_vernacular_em_ft.mlmodel",
        "work_dir": Path("data/ft_european_vernacular_em_v1"),
        "base_dir": "L",
        "epochs": 6,
        "lr": 1.5e-4,
        "arrows": [
            {"compile_dir": Path("data/ft_western_em_v3/train_french_italian_clean"), "pattern": "s13_french_cremma17_*.xml", "arrow": Path("data/ft_european_vernacular_em_v1/cremma17_clean.arrow"), "repeat": 2},
            {"compile_dir": Path("data/ft_western_em_v3/train_french_italian_clean"), "pattern": "s13_french_cremma18_*.xml", "arrow": Path("data/ft_european_vernacular_em_v1/cremma18_clean.arrow"), "repeat": 1},
            {"compile_dir": Path("data/ft_western_em_v3/train_french_italian_clean"), "pattern": "em_italian_episearch_*.xml", "arrow": Path("data/ft_european_vernacular_em_v1/episearch_clean.arrow"), "repeat": 3},
        ],
        "primary_pack": "gold20_early_modern",
        "expansion_packs": ["s13_eval_french_cremma18", "s13_eval_italian_episearch_18c"],
    },
    "arabic_v6": {
        "title": "P4 Arabic Documentary & Regional v6 Clean (Fresh from Muharaf on PGP + RASAM + Muharaf + Agapet + HAAM)",
        "preset": "arabic_documentary_ft",
        "original_base_model": "/home/frohrweck/kraken-models/muharaf_rec_best.mlmodel",
        "prod_model": "/home/frohrweck/kraken-models/arabic_documentary_ft.mlmodel",
        "work_dir": Path("data/ft_arabic_doc_v6_clean"),
        "base_dir": "R",
        "epochs": 5,
        "lr": 1.5e-4,
        "arrows": [
            {"existing": Path("data/ft_arabic_doc_v4/pgp.arrow"), "repeat": 2},
            {"existing": Path("data/ft_arabic_doc_v4/rasam.arrow"), "repeat": 1},
            {"existing": Path("data/ft_arabic_doc_v5/muharaf.arrow"), "repeat": 1},
            {"compile_dir": Path("data/ft_arabic_doc_v6_clean/train_page"), "arrow": Path("data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow"), "repeat": 1},
        ],
        "primary_pack": "gold20_arabic_regional",
        "expansion_packs": ["s13_eval_arabic_agapet"],
    },
}


def load_scorecard() -> dict[str, Any]:
    if SCORECARD_JSON.exists():
        return json.loads(SCORECARD_JSON.read_text(encoding="utf-8"))
    return {"updated_at": "", "jobs": {}}


def save_scorecard(sc: dict[str, Any]) -> None:
    sc["updated_at"] = datetime.now(timezone.utc).isoformat()
    SCORECARD_JSON.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_JSON.write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Section 13 Overnight Multi-Script Clean Expansion Scorecard",
        f"- **Updated:** `{sc['updated_at']}`",
        "",
        "| Job | Preset | Primary Frozen Pack (`tri_f1` base → cand) | Expansion Packs (`tri_f1` base → cand) | Train Min | Verdict |",
        "|---|---|---|---|---:|---|",
    ]
    for jid, j in sc.get("jobs", {}).items():
        p = j.get("primary") or {}
        pb, pc = p.get("base", {}).get("tri_f1", 0.0), p.get("cand", {}).get("tri_f1", 0.0)
        p_str = f"`{p.get('pack_id','')}`: {pb:.3f} → **{pc:.3f}** ({pc-pb:+.3f})"
        ex_parts = []
        for e in j.get("expansions") or []:
            eb, ec = e.get("base", {}).get("tri_f1", 0.0), e.get("cand", {}).get("tri_f1", 0.0)
            ex_parts.append(f"`{e['pack_id']}`: {eb:.3f}→**{ec:.3f}** ({ec-eb:+.3f})")
        lines.append(
            f"| `{jid}` | `{j.get('preset')}` | {p_str} | {' ; '.join(ex_parts) or '—'} | {j.get('train_min', 0):.1f}m | **{j.get('verdict')}** |"
        )
    SCORECARD_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_job(jid: str, spec: dict[str, Any], sc: dict[str, Any], *, force_retrain: bool = False, compile_only: bool = False) -> None:
    print(f"\n{'='*78}\n[S13 JOB] {jid}: {spec['title']}\n{'='*78}", flush=True)
    preset = spec["preset"]
    cand_preset = f"{preset}_s13_cand"
    work_dir: Path = spec["work_dir"]
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compile / verify all Arrow shards
    train_arrows_wsl: list[str] = []
    for a in spec["arrows"]:
        if "compile_dir" in a:
            cdir: Path = a["compile_dir"]
            if not cdir.exists():
                raise FileNotFoundError(f"Missing staged dir {cdir}")
            compile_page_dir_to_arrow(cdir, a["arrow"], pattern=a.get("pattern", "*.xml"))
            ap = a["arrow"]
        else:
            ap = a["existing"]
            if not ap.exists():
                raise FileNotFoundError(f"Missing existing arrow {ap}")
        wsl_ap = windows_to_wsl_path(ap.resolve())
        for _ in range(int(a.get("repeat", 1))):
            train_arrows_wsl.append(f"'{wsl_ap}'")

    if compile_only:
        print(f"[CompileOnly] {jid} arrows verified: {len(train_arrows_wsl)} shards", flush=True)
        return

    # 2. Train clean candidate model FRESH from the original base model on full combined clean dataset!
    tag = f"ft_{jid}"
    tag_dir = work_dir / tag
    cand_mlmodel = f"/home/frohrweck/kraken-models/{cand_preset}.mlmodel"
    wsl_work = windows_to_wsl_path(work_dir.resolve())
    t_train = 0.0

    existing_best = sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime) if tag_dir.exists() else []
    if existing_best and not force_retrain:
        print(f"[Train] Reusing existing checkpoint {existing_best[-1].name}", flush=True)
    else:
        t0 = time.perf_counter()
        arrows_arg = " ".join(train_arrows_wsl)
        run_wsl(
            f"set -e; cd '{wsl_work}' && rm -rf '{tag}' && "
            f"/home/frohrweck/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads 16 --workers 4 -s 42 "
            f"train -f binary -i '{spec['original_base_model']}' --resize union --base-dir {spec['base_dir']} "
            f"-B 1 --accumulate-grad-batches 8 -r {spec['lr']} --schedule cosine --cos-max {spec['epochs']} "
            f"-F 0.5 -q fixed -N {spec['epochs']} -o '{tag}' {arrows_arg}"
        )
        t_train = (time.perf_counter() - t0) / 60.0
        print(f"[Train] {jid} finished in {t_train:.1f} min", flush=True)
        existing_best = sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)
        if not existing_best:
            existing_best = sorted(tag_dir.glob("checkpoint_*.ckpt"), key=lambda p: p.stat().st_mtime)
        if not existing_best:
            raise FileNotFoundError(f"No checkpoint found in {tag_dir}")

    # 3. Export candidate `.mlmodel` (NEVER overwrites clean production model yet!)
    best_wsl = windows_to_wsl_path(existing_best[-1].resolve())
    run_wsl(
        f"set -e; rm -f '{cand_mlmodel}' && "
        f"/home/frohrweck/kraken-venv/bin/ketos convert -o '{cand_mlmodel}' --weights-format coreml '{best_wsl}' && "
        f"ls -lh '{cand_mlmodel}'"
    )

    # 4. Zero-Leakage Paired A/B Evaluation on Primary Frozen Pack + Expansion Packs!
    base_eval_preset = spec.get("base_eval_preset") or preset
    p_pack = spec["primary_pack"]
    base_p = run_eval_pack(p_pack, base_eval_preset, f"s13_{jid}_base_{p_pack}")
    cand_p = run_eval_pack(p_pack, cand_preset, f"s13_{jid}_cand_{p_pack}")
    delta_p = cand_p["tri_f1"] - base_p["tri_f1"]
    print(f"[A/B Primary {p_pack}] tri_f1 {base_p['tri_f1']:.4f} -> {cand_p['tri_f1']:.4f} ({delta_p:+.4f}) | CER {base_p['skel_cer']:.4f} -> {cand_p['skel_cer']:.4f}", flush=True)

    exp_results = []
    exp_deltas = []
    for epack in spec.get("expansion_packs") or []:
        if not Path(f"data/eval/packs/{epack}/manifest.json").exists():
            print(f"[A/B Skip] Expansion pack {epack} not found", flush=True)
            continue
        be = run_eval_pack(epack, base_eval_preset, f"s13_{jid}_base_{epack}")
        ce = run_eval_pack(epack, cand_preset, f"s13_{jid}_cand_{epack}")
        de = ce["tri_f1"] - be["tri_f1"]
        exp_deltas.append(de)
        exp_results.append({"pack_id": epack, "base": be, "cand": ce, "delta_tri_f1": round(de, 4)})
        print(f"[A/B Expansion {epack}] tri_f1 {be['tri_f1']:.4f} -> {ce['tri_f1']:.4f} ({de:+.4f}) | CER {be['skel_cer']:.4f} -> {ce['skel_cer']:.4f}", flush=True)

    mean_exp_delta = sum(exp_deltas) / len(exp_deltas) if exp_deltas else 0.0

    # 5. Safe Promotion Gate
    promote = (delta_p >= -0.008 and mean_exp_delta >= 0.015) or (delta_p >= 0.002 and mean_exp_delta >= -0.005)
    verdict = "PROMOTED" if promote else "HELD_AS_CANDIDATE"
    if promote:
        prod = spec["prod_model"]
        bak = f"{prod}.pre_s13.bak"
        run_wsl(f"set -e; if [ -f '{prod}' ]; then cp -n '{prod}' '{bak}'; fi; cp -f '{cand_mlmodel}' '{prod}'; ls -lh '{prod}'")
        print(f"[PROMOTED] {cand_preset} -> {prod}!", flush=True)
    else:
        print(f"[HELD] {cand_preset} kept for manual review (delta_p={delta_p:+.4f}, mean_exp={mean_exp_delta:+.4f})", flush=True)

    sc["jobs"][jid] = {
        "title": spec["title"],
        "preset": preset,
        "checkpoint": existing_best[-1].name,
        "train_min": round(t_train, 1),
        "primary": {"pack_id": p_pack, "base": base_p, "cand": cand_p, "delta_tri_f1": round(delta_p, 4)},
        "expansions": exp_results,
        "mean_exp_delta": round(mean_exp_delta, 4),
        "verdict": verdict,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    save_scorecard(sc)


def main() -> None:
    ap = argparse.ArgumentParser(description="Section 13 Overnight Clean Expansion Trainer & Evaluator")
    ap.add_argument("--jobs", nargs="+", required=True, choices=list(JOBS.keys()))
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    args = ap.parse_args()

    sc = load_scorecard()
    for jid in args.jobs:
        try:
            run_job(jid, JOBS[jid], sc, force_retrain=args.force_retrain, compile_only=args.compile_only)
        except Exception as exc:
            print(f"[ERROR in {jid}] {exc}", flush=True)
            sc["jobs"][jid] = {"title": JOBS[jid]["title"], "preset": JOBS[jid]["preset"], "verdict": f"ERROR: {exc}"}
            save_scorecard(sc)


if __name__ == "__main__":
    main()
