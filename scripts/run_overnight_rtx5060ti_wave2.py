"""GPU A Overnight WAVE 2 Orchestrator — NVIDIA RTX 5060 Ti 16GB (`~/kraken-cuda-venv`, CUDA cu128 `bf16-mixed`, `B=24`).

Uses `batch_size=24` (staying safely under 16 GB VRAM -> zero WDDM shared-memory spillover -> peak 140W+ Blackwell speed!)
while AMD Radeon 890M iGPU runs `run_overnight_igpu_rocm.py` 100% in parallel.

Wave 2 Queue (8 High-ROI Commercial-Safe Specialists, all fresh from `pp-ocrv6-medium.safetensors`, zero chaining):
  - W2-1: `western_humanist_16c_ppocrv6_ft_cand` (`CC-BY-4.0`, Bullinger 12k + Gwalther/Western EM 4.3k = 16.3k)
  - W2-2: `european_vernacular_em_ppocrv6_ft_cand` (`CC-BY-4.0`, CREMMA 17c/18c + EpiSearch x4 = 5.9k)
  - W2-3: `syriac_codex_ppocrv6_ft_v2_cand` (`CC-BY-4.0`, Serto/Estrangelo + East Syriac Alqosh x6 = 14.2k)
  - W2-4: `arabic_naskh_ppocrv6_ft_synth_v1_cand` (`CC-BY-4.0`, `synthetic_augmented: True`: 75% clean Naskh + 25% agapet_synth)
  - W2-5: `german_kurrent_ppocrv6_ft_v3_cand` (`CC-BY-4.0`/`MIT`, clean v3 with breakthrough 12px-padded ScaDS 10k!)
  - W2-6: `german_kurrent_ppocrv6_ft_v3_synth_cand` (`CC-BY-4.0`/`MIT`, `synthetic_augmented: True`: v3 padded + bleed/CA-bleed/smear/Kadelle!)
  - W2-7: `armenian_codex_ppocrv6_ft_v2_cand` (`CC-BY-4.0`, pruned Armenian-only 0% Georgian leak, 8 ep @ B=16)
  - W2-8: `latin_medieval_onb_ppocrv6_ft_cand` (`CC-BY-4.0`/`PDM`, Gothic + LivingFont + Austrian ÖNB 3445 Piccolomini & ÖNB 473/1239!)
"""
from __future__ import annotations

import json
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_overnight_rtx5060ti_cuda import _eval_arrow_cuda
from wave6_ppocrv6_engine import (
    eval_pack_ppocrv6_rocm,
    run_wsl,
    train_ppocrv6,
    win_to_wsl,
)

OV_DIR = ROOT / "data/ft_overnight_20261226"
OUT_DIR = ROOT / "data/eval/overnight_dual_gpu_20261226"
LOG_DIR = OUT_DIR / "rtx5060ti_wave2_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "rtx5060ti_wave2_scorecard.json"
SCORE_MD = OUT_DIR / "rtx5060ti_wave2_scorecard.md"

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"


def _stage_onb_latin_arrow() -> Path | None:
    """Compile newly ingested Austrian ÖNB Vienna Latin corpora (`latin_onb_3445_piccolomini_15c` + `latin_onb_473_1239_carol`)."""
    out_a = OV_DIR / "latin_onb_vienna_train.arrow"
    if out_a.exists():
        return out_a
    pdir = OV_DIR / "onb_latin_pages"
    pdir.mkdir(parents=True, exist_ok=True)
    xml_wsls: list[str] = []
    for cname in ("latin_onb_3445_piccolomini_15c", "latin_onb_473_1239_carol"):
        cdir = ROOT / "data/corpora_htr" / cname
        if not cdir.exists():
            continue
        imgs = {p.stem.lower(): p for p in cdir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif")}
        for xp in sorted(cdir.rglob("*.xml")):
            if "mets" in xp.name.lower() or "meta" in xp.name.lower():
                continue
            ip = imgs.get(xp.stem.lower())
            if ip is None:
                continue
            im = cv2.imread(str(ip))
            if im is None:
                continue
            h, w = im.shape[:2]
            scale = 1.0
            if w > 1600:
                scale = 1600.0 / w
                im = cv2.resize(im, (1600, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
            nh, nw = im.shape[:2]
            try:
                tree = ET.parse(str(xp))
                root = tree.getroot()
            except Exception:
                continue
            n_u = 0
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{cname}_{xp.stem}")
            out_img = pdir / f"{safe}.jpg"
            out_xml = pdir / f"{safe}.xml"
            for el in root.iter():
                tag = el.tag.split("}")[-1]
                if tag == "Page":
                    el.attrib["imageFilename"] = out_img.name
                    el.attrib["imageWidth"] = str(nw)
                    el.attrib["imageHeight"] = str(nh)
                elif tag in ("Coords", "Baseline") and "points" in el.attrib and scale != 1.0:
                    pts = []
                    for pair in el.attrib["points"].strip().split():
                        if "," in pair:
                            xs, ys = pair.split(",", 1)
                            pts.append(f"{int(round(float(xs)*scale))},{int(round(float(ys)*scale))}")
                    el.attrib["points"] = " ".join(pts)
                elif tag == "Unicode" and el.text and el.text.strip():
                    n_u += 1
            if n_u == 0:
                continue
            cv2.imwrite(str(out_img), im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            m_ns = re.match(r"\{([^}]+)\}", root.tag)
            if m_ns:
                ET.register_namespace("", m_ns.group(1))
            tree.write(str(out_xml), encoding="utf-8", xml_declaration=True)
            xml_wsls.append(win_to_wsl(out_xml))
    if not xml_wsls:
        return None
    lst = OV_DIR / "onb_latin_xmls.txt"
    lst.write_text("\n".join(xml_wsls) + "\n", encoding="utf-8", newline="\n")
    rc, out = run_wsl(f"~/kraken-venv/bin/ketos -v --workers 4 compile -f page -o {win_to_wsl(out_a)!r} -F {win_to_wsl(lst)!r}", timeout=900)
    if rc != 0 or not out_a.exists():
        print(f"[WARN] ÖNB Latin compile failed (rc={rc}): {out[-600:]}")
        return None
    return out_a


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# RTX 5060 Ti 16GB (CUDA cu128, Wave 2, B=24) — Overnight Scorecard (`2026-12-27`)",
        "",
        "| Job | Model | License | Elapsed | Best Val | Key Zero-Leakage A/B Results |",
        "|---|---|---|---:|---:|---|",
    ]
    for jid, info in state.get("jobs", {}).items():
        status = info.get("status", "pending")
        tr = info.get("train") or {}
        el = f"{tr.get('elapsed_min', 0):.1f}m" if tr else "-"
        va = f"{tr.get('best_val_acc', 0):.4f}" if tr.get("best_val_acc") else "-"
        ev_str = info.get("summary_line") or status
        lines.append(f"| `{jid}` | `{info.get('model_name', '')}` | `{info.get('license', '')}` | {el} | {va} | {ev_str} |")
    SCORE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    state: dict[str, Any] = {"gpu": "NVIDIA GeForce RTX 5060 Ti 16GB (CUDA cu128 bf16-mixed B=24 Wave 2)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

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

    # W2-1: Western Humanist 16c (`CC-BY-4.0`)
    def job_w2_1() -> dict[str, Any]:
        cand = "~/kraken-models/western_humanist_16c_ppocrv6_ft_cand.safetensors"
        tr = train_ppocrv6(
            tag="w2_1_western_humanist_16c",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_western_em_v3/bullinger_full_la.arrow",
                ROOT / "data/ft_western_em_v2/s13_western_em.arrow",
            ],
            eval_arrow=None,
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
            extra_chars="ÄÖÜäöüßſæœ&§¶†",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold12_western_em_gwalther", "s13_eval_bullinger_16c_latin"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = " · ".join(f"{k}: {v['tri_f1']:.4f} ({v['cer']*100:.2f}%, {v['gt_word_hits']} hits)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # W2-2: European Vernacular 17c-18c (`CC-BY-4.0`)
    def job_w2_2() -> dict[str, Any]:
        cand = "~/kraken-models/european_vernacular_em_ppocrv6_ft_cand.safetensors"
        epi = ROOT / "data/ft_european_vernacular_em_v1/episearch_clean.arrow"
        tr = train_ppocrv6(
            tag="w2_2_european_vernacular_em",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_european_vernacular_em_v1/cremma17_clean.arrow",
                ROOT / "data/ft_european_vernacular_em_v1/cremma18_clean.arrow",
                epi, epi, epi, epi,
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=5,
            lr=2.0e-4,
            warmup=60,
            prune_codec=True,
            extra_chars="àâçéèêëîïôùûüÿœæÀÂÇÉÈÊËÎÏÔÙÛÜŸŒÆſ&",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("s13_eval_french_cremma18", "s13_eval_italian_episearch_18c", "gold20_early_modern"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = " · ".join(f"{k.replace('s13_eval_','')}: {v['tri_f1']:.4f} ({v['cer']*100:.2f}%)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # W2-3: Classical Syriac v2 (`CC-BY-4.0`, Estrangelo + Serto + East Syriac Alqosh x6!)
    def job_w2_3() -> dict[str, Any]:
        cand = "~/kraken-models/syriac_codex_ppocrv6_ft_v2_cand.safetensors"
        alq = ROOT / "data/ft_syriac_codex_v3/alqosh_east.arrow"
        tr = train_ppocrv6(
            tag="w2_3_syriac_codex_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_syriac_codex_v3/serto_estrangelo.arrow",
                ROOT / "data/ft_syriac_codex_v2/dataset.arrow",
                alq, alq, alq, alq, alq, alq,
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=5,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold12_syriac_codex", "gold24_syriac_serto_estrangelo", "s13_eval_syriac_east_alqosh65"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="syriac", rtl=True, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = " · ".join(f"{k.replace('s13_eval_syriac_','').replace('gold','g')}: {v['tri_f1']:.4f} ({v['cer']*100:.2f}%)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # W2-4: Commercial-Safe Arabic Naskh Synth v1 (`CC-BY-4.0`, synthetic_augmented=True)
    def job_w2_4() -> dict[str, Any]:
        cand = "~/kraken-models/arabic_naskh_ppocrv6_ft_synth_v1_cand.safetensors"
        tr = train_ppocrv6(
            tag="w2_4_arabic_naskh_synth_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow",
                ROOT / "data/ft_arabic_doc_v6_synth_v3/agapet_synth.arrow",
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=5,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة٠١٢٣٤٥٦٧٨٩",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold20_arabic_regional", "s13_eval_arabic_agapet"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="arabic", rtl=True, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = " · ".join(f"{k}: {v['tri_f1']:.4f} ({v['cer']*100:.1f}%, {v['gt_word_hits']} hits)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # W2-5: Clean Kurrent v3 using breakthrough 12px-PADDED ScaDS! (`CC-BY-4.0` / `MIT`)
    def job_w2_5() -> dict[str, Any]:
        cand = "~/kraken-models/german_kurrent_ppocrv6_ft_v3_cand.safetensors"
        tr = train_ppocrv6(
            tag="w2_5_german_kurrent_v3_clean",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_german_kurrent_v1/dataset.arrow",
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                OV_DIR / "scads_padded_10k_train.arrow",
                ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow",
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

    # W2-6: Kurrent v3 Synth (Padded ScaDS + bleed-through + CA corner bleed + wet smears + droplets + Kadelle!)
    def job_w2_6() -> dict[str, Any]:
        cand = "~/kraken-models/german_kurrent_ppocrv6_ft_v3_synth_cand.safetensors"
        tr = train_ppocrv6(
            tag="w2_6_german_kurrent_v3_synth",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_german_kurrent_v1/dataset.arrow",
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                OV_DIR / "scads_padded_10k_train.arrow",
                ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow",
                OV_DIR / "kurrent_v2_synth_4k.arrow",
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

    # W2-7: Armenian Bolorgir v2 (`CC-BY-4.0`, 0% Georgian leak!)
    def job_w2_7() -> dict[str, Any]:
        cand = "~/kraken-models/armenian_codex_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="w2_7_armenian_bolorgir_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[ROOT / "data/ft_armenian_codex_v2/armenian_train.arrow"],
            eval_arrow=ROOT / "data/ft_armenian_codex_v2/armenian_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=8,
            lr=2.0e-4,
            warmup=40,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev_val = _eval_arrow_cuda(cand, ROOT / "data/ft_armenian_codex_v2/armenian_val.arrow", rtl=False, max_lines=198)
        s = f"Armenian val CER={ev_val['cer_pct']}% (exact={ev_val['exact_pct']}%)"
        return {"train": tr, "eval": {"armenian_val": ev_val}, "summary_line": s}

    # W2-8: Medieval Latin + Austrian ÖNB Vienna (`latin_onb_3445_piccolomini_15c` + `latin_onb_473_1239_carol`)
    def job_w2_8() -> dict[str, Any]:
        onb_arrow = _stage_onb_latin_arrow()
        arrows = [
            ROOT / "data/ft_latin_gothic_mufi_v1/gothic_train.arrow",
            ROOT / "data/ft_latin_gothic_mufi_v1/gothic_livingfont_synth.arrow",
        ]
        if onb_arrow is not None:
            arrows.append(onb_arrow)
        cand = "~/kraken-models/latin_medieval_onb_ppocrv6_ft_cand.safetensors"
        tr = train_ppocrv6(
            tag="w2_8_latin_medieval_onb",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=arrows,
            eval_arrow=ROOT / "data/ft_latin_gothic_mufi_v1/gothic_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=5,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold20_medieval_latin", "p2_medieval_latin"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        ev_gt = _eval_arrow_cuda(cand, ROOT / "data/ft_latin_gothic_mufi_v1/gothic_test.arrow", rtl=False, max_lines=560)
        s = f"gold20_latin={ev['gold20_medieval_latin']['tri_f1']:.4f} ({ev['gold20_medieval_latin']['cer']*100:.2f}%) · p2_latin={ev['p2_medieval_latin']['tri_f1']:.4f} · gothic_test={ev_gt['cer_pct']}%"
        return {"train": tr, "eval": {**ev, "gothic_test": ev_gt}, "summary_line": s}

    _run_job("W2-1", "western_humanist_16c_ppocrv6_ft_cand", "CC-BY-4.0", job_w2_1)
    _run_job("W2-2", "european_vernacular_em_ppocrv6_ft_cand", "CC-BY-4.0", job_w2_2)
    _run_job("W2-3", "syriac_codex_ppocrv6_ft_v2_cand", "CC-BY-4.0", job_w2_3)
    _run_job("W2-4", "arabic_naskh_ppocrv6_ft_synth_v1_cand", "CC-BY-4.0 (synth)", job_w2_4)
    _run_job("W2-5", "german_kurrent_ppocrv6_ft_v3_cand", "CC-BY-4.0 / MIT", job_w2_5)
    _run_job("W2-6", "german_kurrent_ppocrv6_ft_v3_synth_cand", "CC-BY-4.0 / MIT (synth)", job_w2_6)
    _run_job("W2-7", "armenian_codex_ppocrv6_ft_v2_cand", "CC-BY-4.0", job_w2_7)
    _run_job("W2-8", "latin_medieval_onb_ppocrv6_ft_cand", "CC-BY-4.0 / PDM (synth)", job_w2_8)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== RTX 5060 Ti WAVE 2 OVERNIGHT QUEUE COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
