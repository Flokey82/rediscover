"""GPU-9 Headstart Orchestrator — Commercial-Safe `greek_byz_ren_ppocrv6_ft v1` (`CC-BY-4.0`).

Fixes Wave 6 Wellcome `MS.MSL.109` (15c-16c Rufus of Ephesus) failure mode where legacy BiLSTM
`greek_byz_ren_ft` mangled materia medica while 0-shot `ppocrv6_multilingual` code-switched into Latin
on heavily ligatured Greek lines:
  - Fresh from `pp-ocrv6-medium.safetensors` (`Apache-2.0`) with a **Greek-only pruned NFD codec**
    (0% Latin leakage!) + `extra_chars` preserving all 24 Greek capitals (`Α..Ω`) and lowercase (`α..ω`).
  - Clean human-GT commercial-safe mix (~9.5k lines, `synthetic_augmented: False`):
      1. `ft_greek_byz_ren_commercial_v2/dataset.arrow` (7,385 quarantined Byzantine/Renaissance Greek lines)
      2. Balanced ~2,100-line slice of `greek_patrologia_graeca_ccby` (`CC-BY-4.0`, prioritized for rare
         Greek capitals to close the 9->1 capital deficit without overwhelming handwritten codices)
  - Zero-leakage A/B eval on `gold12_greek_byz_ren` and `s13_eval_greek_palatine_10c` against both
    `greek_byz_ren_commercial_ft.mlmodel` (BiLSTM) and 0-shot `ppocrv6_multilingual`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.datasets.char_balancer import summarize_alphabet_counts
from wave6_ppocrv6_engine import (
    eval_pack_ppocrv6_rocm,
    run_wsl,
    train_ppocrv6,
    win_to_wsl,
)

STAGE_DIR = ROOT / "data/ft_greek_byz_ren_ppocrv6"
LOG_DIR = ROOT / "data/eval/gpu_headstart_logs"
OUT_JSON = ROOT / "data/eval/gpu9_greek_byz_ppocrv6_ab.json"
OUT_MD = ROOT / "data/eval/gpu9_greek_byz_ppocrv6_ab.md"

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
LEGACY_MODEL = "~/kraken-models/greek_byz_ren_commercial_ft.mlmodel"
CAND_MODEL = "~/kraken-models/greek_byz_ren_ppocrv6_ft_cand.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"

GREEK_ALL_CAPS_LOWER = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩαβγδεζηθικλμνξοπρσςτυφχψω"


def _scale_points(pts_str: str, scale: float) -> str:
    out = []
    for pair in pts_str.strip().split():
        if "," not in pair:
            continue
        xs, ys = pair.split(",", 1)
        out.append(f"{int(round(float(xs) * scale))},{int(round(float(ys) * scale))}")
    return " ".join(out)


def stage_patrologia_slice(n_train_pages: int = 60, n_val_pages: int = 8, force: bool = False) -> tuple[Path, Path]:
    """Select rare-capital-rich Patrologia Graeca (`CC-BY-4.0`) pages, resize <=1600px, and compile .arrow."""
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    tr_arrow = STAGE_DIR / "pg_rare_caps_train.arrow"
    val_arrow = STAGE_DIR / "pg_rare_caps_val.arrow"
    if not force and tr_arrow.exists() and val_arrow.exists():
        print(f"Reusing staged Patrologia arrows: {tr_arrow.name}, {val_arrow.name}")
        return tr_arrow, val_arrow

    pg_dir = ROOT / "data/corpora_htr/greek_patrologia_graeca_ccby/extracted"
    scored: list[tuple[int, Path, Path]] = []
    rare_caps = set("ΒΓΔΖΗΘΞΡΥΦΧΨΩ")
    for xp in sorted(pg_dir.glob("*.xml")):
        ip = pg_dir / f"{xp.stem}.jpg"
        if not ip.exists():
            continue
        try:
            root = ET.parse(str(xp)).getroot()
            txt = "".join(el.text or "" for el in root.iter() if el.tag.endswith("Unicode"))
            score = sum(txt.count(c) for c in rare_caps)
            if len(txt.strip()) > 80:
                scored.append((score, xp, ip))
        except Exception:
            continue

    scored.sort(key=lambda x: (-x[0], x[1].name))
    chosen = scored[: n_train_pages + n_val_pages]
    pages_dir = STAGE_DIR / "staged_pg"
    pages_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    for _, xp, ip in chosen:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = 1.0
        if w > 1600:
            scale = 1600.0 / w
            img = cv2.resize(img, (1600, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        nh, nw = img.shape[:2]
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", xp.stem)
        out_img = pages_dir / f"{safe}.jpg"
        out_xml = pages_dir / f"{safe}.xml"
        tree = ET.parse(str(xp))
        root = tree.getroot()
        for el in root.iter():
            tag = el.tag.split("}")[-1]
            if tag == "Page":
                el.attrib["imageFilename"] = out_img.name
                el.attrib["imageWidth"] = str(nw)
                el.attrib["imageHeight"] = str(nh)
            elif tag in ("Coords", "Baseline") and "points" in el.attrib and scale != 1.0:
                el.attrib["points"] = _scale_points(el.attrib["points"], scale)
        cv2.imwrite(str(out_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        m_ns = re.match(r"\{([^}]+)\}", root.tag)
        if m_ns:
            ET.register_namespace("", m_ns.group(1))
        tree.write(str(out_xml), encoding="utf-8", xml_declaration=True)
        staged.append(out_xml)

    tr_xmls = staged[:n_train_pages]
    val_xmls = staged[n_train_pages : n_train_pages + n_val_pages]
    for arrow_out, xlist, name in ((tr_arrow, tr_xmls, "pg_tr"), (val_arrow, val_xmls, "pg_val")):
        lst = STAGE_DIR / f"{name}_xmls.txt"
        lst.write_text("\n".join(win_to_wsl(p) for p in xlist) + "\n", encoding="utf-8", newline="\n")
        if arrow_out.exists():
            arrow_out.unlink()
        cmd = (
            f"~/kraken-venv/bin/ketos -v --workers 4 compile -f page "
            f"-o {win_to_wsl(arrow_out)!r} -F {win_to_wsl(lst)!r}"
        )
        rc, out = run_wsl(cmd, timeout=900)
        if rc != 0 or not arrow_out.exists():
            raise RuntimeError(f"ketos compile failed for {arrow_out.name} (rc={rc}):\n{out[-1500:]}")
    return tr_arrow, val_arrow


def audit_greek_arrows(arrows: list[Path]) -> dict[str, Any]:
    recs: list[dict[str, Any]] = []
    per_arrow: dict[str, int] = {}
    for ap in arrows:
        with pa.memory_map(str(ap), "r") as src:
            tbl = ipc.open_file(src).read_all()
        col = pc.struct_field(tbl["lines"], "text") if "lines" in tbl.column_names else tbl["text"]
        txts = [str(v) for v in col.to_pylist() if v]
        per_arrow[ap.name] = len(txts)
        for t in txts:
            recs.append({"text": t, "substyle": ap.stem})
    stats = summarize_alphabet_counts(recs, style="greek_byzantine")
    print(f"\n=== Invariant #7 Combined Greek Byzantine Audit ({len(recs)} lines) ===")
    print("Per arrow:", per_arrow)
    print("Distribution fit:", stats["distribution_fit"])
    for gname, gcounts in stats["group_counts"].items():
        zeros = [c for c, n in gcounts.items() if n == 0]
        lows = [(c, n) for c, n in gcounts.items() if 0 < n < 20]
        print(f"  {gname:12s}: zeros={zeros} <20={lows}")
    return {"per_arrow": per_arrow, "total_lines": len(recs), "stats": stats}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--force-stage", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pg_tr, pg_val = stage_patrologia_slice(force=args.force_stage)

    train_arrows = [
        ROOT / "data/ft_greek_byz_ren_commercial_v2/dataset.arrow",
        pg_tr,
    ]
    audit = audit_greek_arrows(train_arrows)
    if args.stage_only:
        print("Stage-only complete.")
        return

    report: dict[str, Any] = {"audit": audit}
    if not args.eval_only:
        print("\n=== Launching GPU-9 `greek_byz_ren_ppocrv6_ft_cand` on Radeon 890M ROCm (16-mixed) ===")
        train_res = train_ppocrv6(
            tag="gpu9_greek_byz_ren_ppocrv6_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=train_arrows,
            eval_arrow=pg_val,
            out_safetensors_wsl=CAND_MODEL,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=args.epochs,
            lr=args.lr,
            warmup=60,
            prune_codec=True,
            extra_chars=GREEK_ALL_CAPS_LOWER,
            augment=False,
            log_dir=LOG_DIR,
        )
        print("TRAIN RESULT:", json.dumps(train_res, indent=2))
        report["train"] = train_res

    packs = ["gold12_greek_byz_ren", "s13_eval_greek_palatine_10c"]
    models_to_eval = [
        ("greek_byz_ren_ppocrv6_ft_cand", CAND_MODEL, True),
        ("greek_byz_ren_commercial_ft_bilstm", LEGACY_MODEL, False),
        ("ppocrv6_multilingual_0shot", BASE_PPOCRV6, True),
    ]
    eval_results: dict[str, dict[str, Any]] = {}
    for pack in packs:
        eval_results[pack] = {}
        for mlabel, mpath, use_gpu in models_to_eval:
            print(f"Evaluating {mlabel} on {pack}...")
            res = eval_pack_ppocrv6_rocm(
                model_wsl=mpath,
                pack_name=pack,
                script="greek",
                rtl=False,
                seg_model_wsl=SEG_MODEL,
                use_gpu_rec=use_gpu,
                decode_mode="greedy",
            )
            eval_results[pack][mlabel] = res
            print(
                f"  -> {pack} | {mlabel}: tri_f1={res.get('tri_f1', 0):.4f} "
                f"cer={res.get('cer', 0)*100:.2f}% skel_cer={res.get('skel_cer', 0)*100:.2f}% "
                f"word_rec={res.get('word_rec', 0)*100:.2f}% gt_hits={res.get('gt_word_hits', 0)}"
            )

    report["eval"] = eval_results
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# GPU-9: `greek_byz_ren_ppocrv6_ft v1` — Zero-Leakage A/B Scorecard (`CC-BY-4.0`)",
        "",
        "| Eval Pack | Model | tri_f1 | CER | skel_CER | Word Rec | GT Hits |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for pack in packs:
        for mlabel, _, _ in models_to_eval:
            r = eval_results[pack][mlabel]
            md_lines.append(
                f"| `{pack}` | `{mlabel}` | {r.get('tri_f1', 0):.4f} | "
                f"{r.get('cer', 0)*100:.2f}% | {r.get('skel_cer', 0)*100:.2f}% | "
                f"{r.get('word_rec', 0)*100:.2f}% | {r.get('gt_word_hits', 0)} |"
            )
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote scorecard: {OUT_MD}")


if __name__ == "__main__":
    main()
