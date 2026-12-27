"""GPU A Overnight WAVE 3 Orchestrator — NVIDIA RTX 5060 Ti 16GB (`~/kraken-cuda-venv`, CUDA cu128 `bf16-mixed`, `B=24`).

Runs 100% in parallel with AMD Radeon 890M (`run_overnight_igpu_rocm.py`), zero shared /dev/shm or /tmp paths:
  - W3-1: `latin_medieval_onb_v2_ppocrv6_ft_cand` (FIXES Windows non-ASCII `Österreichische` path via `np.fromfile`! Adds Austrian ÖNB Vienna `Cod. 3445` Piccolomini 15c + `ÖNB 473/1239` Caroline!)
  - W3-2: `hebrew_commercial_ppocrv6_ft_synth_v1_cand` (`Apache-2.0`, 75% clean commercial Hebrew + 25% RTL CA-bleed/wet-smear/stain/droplet synth!)
  - W3-3: `syriac_codex_ppocrv6_ft_synth_v1_cand` (`CC-BY-4.0`, 75% clean Estrangelo/Serto/Alqosh + 25% RTL CA-bleed/wet-smear/stain/droplet synth!)
  - W3-4: `western_humanist_16c_ppocrv6_ft_synth_v1_cand` (`CC-BY-4.0`, 75% clean Bullinger/Gwalther + 25% CA-bleed/wet-smear/stain/droplet synth!)
  - W3-5: `european_vernacular_em_ppocrv6_ft_synth_v1_cand` (`CC-BY-4.0`, 75% clean CREMMA/EpiSearch + 25% CA-bleed/wet-smear/stain/droplet synth!)
  - W3-6: `persian_nastaliq_ppocrv6_ft_v2_synth_cand` (`CC-BY-NC-4.0`, HPMD x2 + UHWR 7.5k + 2,200 RTL CA-bleed/wet-smear/stain/droplet synth!)
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.archival_artifacts import (
    apply_corner_ink_bleed,
    apply_ink_droplets,
    apply_subtle_water_and_dirt_stains,
    apply_wet_ink_smear,
)
from run_overnight_rtx5060ti_cuda import _eval_arrow_cuda
from stage_overnight_dual_gpu_datasets import _compile_path_arrow, _extract_lines_from_arrow
from wave6_ppocrv6_engine import (
    eval_pack_ppocrv6_rocm,
    run_wsl,
    train_ppocrv6,
    win_to_wsl,
)

OV_DIR = ROOT / "data/ft_overnight_20261226"
OUT_DIR = ROOT / "data/eval/overnight_dual_gpu_20261226"
LOG_DIR = OUT_DIR / "rtx5060ti_wave3_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "rtx5060ti_wave3_scorecard.json"
SCORE_MD = OUT_DIR / "rtx5060ti_wave3_scorecard.md"

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"


def _imread_unicode(p: Path) -> np.ndarray | None:
    """Windows-safe OpenCV imread supporting NFD umlauts (`Österreichische`)."""
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _stage_onb_latin_unicode_safe() -> Path | None:
    out_a = OV_DIR / "latin_onb_vienna_v2_train.arrow"
    if out_a.exists():
        return out_a
    pdir = OV_DIR / "onb_latin_v2_pages"
    pdir.mkdir(parents=True, exist_ok=True)
    xml_wsls: list[str] = []
    for cname in ("latin_onb_3445_piccolomini_15c", "latin_onb_473_1239_carol"):
        cdir = ROOT / "data/corpora_htr" / cname
        if not cdir.exists():
            continue
        imgs = {
            p.stem.lower(): p
            for p in cdir.rglob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif") and "under review" not in str(p).lower()
        }
        for xp in sorted(cdir.rglob("*.xml")):
            xl = str(xp).lower()
            if "mets" in xp.name.lower() or "meta" in xp.name.lower() or "under review" in xl or "/alto/" in xl.replace("\\", "/"):
                continue
            ip = imgs.get(xp.stem.lower())
            if ip is None:
                continue
            im = _imread_unicode(ip)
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
    print(f"[ONB Latin Unicode-Safe] Staged {len(xml_wsls)} Vienna ÖNB pages", flush=True)
    if not xml_wsls:
        return None
    lst = OV_DIR / "onb_latin_v2_xmls.txt"
    lst.write_text("\n".join(xml_wsls) + "\n", encoding="utf-8", newline="\n")
    rc, out = run_wsl(f"~/kraken-venv/bin/ketos -v --workers 4 compile -f page -o {win_to_wsl(out_a)!r} -F {win_to_wsl(lst)!r}", timeout=1200)
    if rc != 0 or not out_a.exists():
        print(f"[WARN] ÖNB Latin compile failed (rc={rc}): {out[-600:]}")
        return None
    return out_a


def _build_archival_synth_arrow(
    *,
    tag: str,
    src_arrows: list[Path],
    n_lines: int,
    rtl: bool,
    seed: int,
) -> Path:
    """Build a crisp CA-corner-bleed + wet-ink-smear + water-stain + droplet synthetic shard from clean arrows."""
    out_a = OV_DIR / f"synth_{tag}.arrow"
    if out_a.exists():
        return out_a
    per_src = max(200, int(n_lines / max(1, len(src_arrows))) + 150)
    bank: list[tuple[np.ndarray, str]] = []
    for i, ap in enumerate(src_arrows):
        bank.extend(_extract_lines_from_arrow(ap, max_n=per_src, seed=seed + i))
    random.Random(seed).shuffle(bank)
    picked = bank[:n_lines]

    ldir = OV_DIR / f"synth_lines_{tag}"
    ldir.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[Path, str]] = []
    for i, (im, txt) in enumerate(picked):
        cur = im.copy()
        h, w = cur.shape[:2]
        m = i % 4
        if m in (0, 2):
            cur, _ = apply_corner_ink_bleed(cur, steps=3, min_neighbors=3.9, bleed_strength=0.62, seed=seed + 1000 + i)
        if m in (1, 2):
            cur, _ = apply_wet_ink_smear(cur, lines=[(0, 0, w - 1, h - 1)], rtl=rtl, n_smears=1, smear_len_px=(20, 56), strength=0.60, seed=seed + 5000 + i)
        if m in (1, 3):
            cur, _ = apply_subtle_water_and_dirt_stains(cur, n_stains=1, strength=0.46, foxing_specks=4, seed=seed + 9000 + i)
        if m in (0, 3):
            cur, _ = apply_ink_droplets(cur, n_droplets=5, n_blots=1 if m == 3 else 0, seed=seed + 13000 + i)
        dst = ldir / f"s_{i:05d}.jpg"
        cv2.imwrite(str(dst), cur, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        pairs.append((dst, txt))
    _compile_path_arrow(pairs, f"synth_{tag}", out_a)
    return out_a


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# RTX 5060 Ti 16GB (CUDA cu128, Wave 3, B=24) — Overnight Scorecard (`2026-12-27`)",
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
    state: dict[str, Any] = {"gpu": "NVIDIA GeForce RTX 5060 Ti 16GB (CUDA cu128 bf16-mixed B=24 Wave 3)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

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

    # W3-1: Medieval Latin + Austrian ÖNB Vienna Cod. 3445 Piccolomini & 473/1239 Caroline (Unicode-safe!)
    def job_w3_1() -> dict[str, Any]:
        onb_a = _stage_onb_latin_unicode_safe()
        arrows = [
            ROOT / "data/ft_latin_gothic_mufi_v1/gothic_train.arrow",
            ROOT / "data/ft_latin_gothic_mufi_v1/gothic_livingfont_synth.arrow",
        ]
        if onb_a is not None:
            arrows.append(onb_a)
        cand = "~/kraken-models/latin_medieval_onb_v2_ppocrv6_ft_cand.safetensors"
        tr = train_ppocrv6(
            tag="w3_1_latin_medieval_onb_v2",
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

    # W3-2: Commercial Hebrew Synth v1 (`Apache-2.0`, 75% clean + 25% RTL CA-bleed/wet-smear/stain/droplet!)
    def job_w3_2() -> dict[str, Any]:
        clean_a = ROOT / "data/ft_hebrew_commercial_v2/hebrew_comm_train.arrow"
        synth_a = _build_archival_synth_arrow(tag="hebrew_comm_2500", src_arrows=[clean_a], n_lines=2500, rtl=True, seed=3100)
        cand = "~/kraken-models/hebrew_commercial_ppocrv6_ft_synth_v1_cand.safetensors"
        tr = train_ppocrv6(
            tag="w3_2_hebrew_comm_synth_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[clean_a, synth_a],
            eval_arrow=ROOT / "data/ft_hebrew_commercial_v2/hebrew_comm_val.arrow",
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
        for pk in ("gold19_hebrew_biblia_codex", "gold20_genizah_hebrew"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="hebrew", rtl=True, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        ev_v = _eval_arrow_cuda(cand, ROOT / "data/ft_hebrew_commercial_v2/hebrew_comm_val.arrow", rtl=True, max_lines=540)
        s = f"biblia={ev['gold19_hebrew_biblia_codex']['tri_f1']:.4f} · genizah={ev['gold20_genizah_hebrew']['tri_f1']:.4f} · comm_val={ev_v['cer_pct']}%"
        return {"train": tr, "eval": {**ev, "comm_val": ev_v}, "summary_line": s}

    # W3-3: Classical Syriac Synth v1 (`CC-BY-4.0`, 75% Estrangelo/Serto/Alqosh + 25% RTL CA-bleed/smear/stain!)
    def job_w3_3() -> dict[str, Any]:
        s_a = ROOT / "data/ft_syriac_codex_v3/serto_estrangelo.arrow"
        d_a = ROOT / "data/ft_syriac_codex_v2/dataset.arrow"
        alq = ROOT / "data/ft_syriac_codex_v3/alqosh_east.arrow"
        synth_a = _build_archival_synth_arrow(tag="syriac_3000", src_arrows=[s_a, d_a], n_lines=3000, rtl=True, seed=3200)
        cand = "~/kraken-models/syriac_codex_ppocrv6_ft_synth_v1_cand.safetensors"
        tr = train_ppocrv6(
            tag="w3_3_syriac_synth_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[s_a, d_a, alq, alq, alq, alq, alq, alq, synth_a],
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

    # W3-4: Western Humanist 16c Synth v1 (`CC-BY-4.0`)
    def job_w3_4() -> dict[str, Any]:
        b_a = ROOT / "data/ft_western_em_v3/bullinger_full_la.arrow"
        g_a = ROOT / "data/ft_western_em_v2/s13_western_em.arrow"
        synth_a = _build_archival_synth_arrow(tag="western_16c_3000", src_arrows=[b_a, g_a], n_lines=3000, rtl=False, seed=3300)
        cand = "~/kraken-models/western_humanist_16c_ppocrv6_ft_synth_v1_cand.safetensors"
        tr = train_ppocrv6(
            tag="w3_4_western_16c_synth_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[b_a, g_a, synth_a],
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
        s = " · ".join(f"{k}: {v['tri_f1']:.4f} ({v['cer']*100:.2f}%)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # W3-5: European Vernacular 17c-18c Synth v1 (`CC-BY-4.0`)
    def job_w3_5() -> dict[str, Any]:
        c17 = ROOT / "data/ft_european_vernacular_em_v1/cremma17_clean.arrow"
        c18 = ROOT / "data/ft_european_vernacular_em_v1/cremma18_clean.arrow"
        epi = ROOT / "data/ft_european_vernacular_em_v1/episearch_clean.arrow"
        synth_a = _build_archival_synth_arrow(tag="euro_vern_1800", src_arrows=[c17, c18, epi], n_lines=1800, rtl=False, seed=3400)
        cand = "~/kraken-models/european_vernacular_em_ppocrv6_ft_synth_v1_cand.safetensors"
        tr = train_ppocrv6(
            tag="w3_5_euro_vernacular_synth_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[c17, c18, epi, epi, epi, epi, synth_a],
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

    # W3-6: Persian Nastaliq v2 Synth (`CC-BY-NC-4.0`, HPMD x2 + UHWR 7.5k + 2,200 RTL CA-bleed/smear/stain!)
    def job_w3_6() -> dict[str, Any]:
        hpmd = ROOT / "data/ft_persian_nastaliq_v1/persian_train.arrow"
        uhwr = OV_DIR / "uhwr_nastaliq_train.arrow"
        synth_a = _build_archival_synth_arrow(tag="persian_2200", src_arrows=[hpmd, uhwr], n_lines=2200, rtl=True, seed=3500)
        cand = "~/kraken-models/persian_nastaliq_ppocrv6_ft_v2_synth_cand.safetensors"
        tr = train_ppocrv6(
            tag="w3_6_persian_v2_synth",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[hpmd, hpmd, uhwr, synth_a],
            eval_arrow=ROOT / "data/ft_persian_nastaliq_v1/persian_val.arrow",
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
            extra_chars="ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیءآأؤإئة۰۱۲۳۴۵۶۷۸۹",
            log_dir=LOG_DIR,
        )
        ev_h = _eval_arrow_cuda(cand, ROOT / "data/ft_persian_nastaliq_v1/persian_test.arrow", rtl=True, max_lines=734)
        ev_u = _eval_arrow_cuda(cand, OV_DIR / "uhwr_nastaliq_val.arrow", rtl=True, max_lines=500)
        s = f"HPMD test CER={ev_h['cer_pct']}% · UHWR val CER={ev_u['cer_pct']}%"
        return {"train": tr, "eval": {"hpmd": ev_h, "uhwr": ev_u}, "summary_line": s}

    _run_job("W3-1", "latin_medieval_onb_v2_ppocrv6_ft_cand", "CC-BY-4.0 / PDM (synth)", job_w3_1)
    _run_job("W3-2", "hebrew_commercial_ppocrv6_ft_synth_v1_cand", "Apache-2.0 (synth)", job_w3_2)
    _run_job("W3-3", "syriac_codex_ppocrv6_ft_synth_v1_cand", "CC-BY-4.0 (synth)", job_w3_3)
    _run_job("W3-4", "western_humanist_16c_ppocrv6_ft_synth_v1_cand", "CC-BY-4.0 (synth)", job_w3_4)
    _run_job("W3-5", "european_vernacular_em_ppocrv6_ft_synth_v1_cand", "CC-BY-4.0 (synth)", job_w3_5)
    _run_job("W3-6", "persian_nastaliq_ppocrv6_ft_v2_synth_cand", "CC-BY-NC-4.0 (synth)", job_w3_6)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== RTX 5060 Ti WAVE 3 OVERNIGHT QUEUE COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
