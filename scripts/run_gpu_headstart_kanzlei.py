"""GPU-2 Headstart Orchestrator — Commercial-Safe `german_kanzlei_ppocrv6_ft v1` (`CC-BY-4.0` / `MIT`).

Follows `docs/FINETUNING_RECIPE.md` strictly:
  1. Stages commercial-safe 16c-17c Kanzlei corpora (`german_stabs_ratsbuch_16c` MIT +
     `german_dresden_hofdiarium_1653` CC-BY/PDM + `german_dresden_hofdiarium_1665` CC-BY/PDM)
     with <=1600px proportional cap and global MD5/stem quarantine against `data/eval/packs/*`.
  2. Combines with existing quarantined `s13_kanzlei.arrow` (8,405 lines: BBAW Regesta Imperii 15c,
     BBAW Water-Damaged, ICFHR 2016) + `bullinger_16c_la.arrow` (2,294 lines 16c Humanist Antiqua
     so the model never forgets printed/Latin Antiqua headings or mixed-script Fuggerzeitungen lines).
  3. Runs Invariant #7 full-alphabet case-separated + distribution coverage audit before training.
  4. Trains fresh from `pp-ocrv6-medium.safetensors` with script-pruned German+Latin NFD codec on
     Radeon 890M ROCm GPU (`16-mixed`, `TORCH_COMPILE_DISABLE=1`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`).
  5. Evaluates zero-leakage A/B against both `pp-ocrv6-medium` (0-shot) and legacy `german_kanzlei_ft.mlmodel`
     on all 4 frozen Kanzlei packs (`gold12_german_kanzlei`, `s13_eval_german_bbaw_kanzlei`,
     `s13_eval_german_bbaw_waterdamaged`, `s13_eval_german_icfhr2016`).
"""
from __future__ import annotations

import argparse
import hashlib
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

STAGE_DIR = ROOT / "data/ft_german_kanzlei_ppocrv6"
LOG_DIR = ROOT / "data/eval/gpu_headstart_logs"
OUT_JSON = ROOT / "data/eval/gpu2_kanzlei_ppocrv6_ab.json"
OUT_MD = ROOT / "data/eval/gpu2_kanzlei_ppocrv6_ab.md"

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
CAND_MODEL = "~/kraken-models/german_kanzlei_ppocrv6_ft_cand.safetensors"
LEGACY_MODEL = "~/kraken-models/german_kanzlei_ft.mlmodel"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"


def _md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_eval_quarantine() -> tuple[set[str], set[str]]:
    stems: set[str] = set()
    md5s: set[str] = set()
    packs_dir = ROOT / "data/eval/packs"
    for mp in packs_dir.glob("*/manifest.json"):
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = m if isinstance(m, list) else m.get("items", m.get("pages", m.get("samples", [])))
        for it in items:
            for k in ("id", "item_id", "shelfmark", "image", "image_path"):
                v = it.get(k)
                if v:
                    stems.add(Path(str(v)).stem.lower())
            rel = it.get("image_path") or it.get("image")
            if rel:
                ip = (mp.parent / rel) if (mp.parent / rel).exists() else (ROOT / rel)
                if ip.exists() and ip.is_file():
                    md5s.add(_md5_file(ip))
    return stems, md5s


def _scale_points(pts_str: str, scale: float) -> str:
    out = []
    for pair in pts_str.strip().split():
        if "," not in pair:
            continue
        xs, ys = pair.split(",", 1)
        out.append(f"{int(round(float(xs) * scale))},{int(round(float(ys) * scale))}")
    return " ".join(out)


def _stage_pagexml_pair(
    xml_src: Path,
    img_src: Path,
    out_dir: Path,
    safe_stem: str,
    max_width: int = 1600,
) -> Path | None:
    """Copy/resize image <= max_width and rewrite PAGE-XML coordinates & imageFilename cleanly."""
    img = cv2.imread(str(img_src))
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = 1.0
    if w > max_width:
        scale = max_width / float(w)
        new_w = max_width
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        new_w, new_h = w, h

    out_img_name = f"{safe_stem}.jpg"
    out_img = out_dir / out_img_name
    out_xml = out_dir / f"{safe_stem}.xml"

    try:
        tree = ET.parse(str(xml_src))
        root = tree.getroot()
    except Exception:
        return None

    # Ensure at least 1 non-empty TextLine exists
    n_valid = 0
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "Page":
            el.attrib["imageFilename"] = out_img_name
            el.attrib["imageWidth"] = str(new_w)
            el.attrib["imageHeight"] = str(new_h)
        elif tag in ("Coords", "Baseline") and "points" in el.attrib and scale != 1.0:
            el.attrib["points"] = _scale_points(el.attrib["points"], scale)
        elif tag == "Unicode" and el.text and el.text.strip():
            n_valid += 1

    if n_valid == 0:
        return None

    cv2.imwrite(str(out_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    # Preserve default namespace cleanly
    m_ns = re.match(r"\{([^}]+)\}", root.tag)
    if m_ns:
        ET.register_namespace("", m_ns.group(1))
    tree.write(str(out_xml), encoding="utf-8", xml_declaration=True)
    return out_xml


def stage_new_kanzlei_arrows(force: bool = False) -> tuple[Path, Path]:
    """Stage Ratsbuch 16c (MIT) + Dresden Hofdiarium 1653 & 1665 (CC-BY/PDM) into train & val arrows."""
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    tr_arrow = STAGE_DIR / "stabs_dresden_train.arrow"
    val_arrow = STAGE_DIR / "stabs_dresden_val.arrow"
    if not force and tr_arrow.exists() and val_arrow.exists():
        print(f"Reusing staged arrows: {tr_arrow.name}, {val_arrow.name}")
        return tr_arrow, val_arrow

    q_stems, q_md5s = _collect_eval_quarantine()
    print(f"Loaded global eval quarantine: {len(q_stems)} stems, {len(q_md5s)} image MD5s")

    pages_dir = STAGE_DIR / "staged_pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[str, Path, Path]] = []

    # 1. Basel Staatsarchiv Ratsbuch 16c (MIT)
    rb_base = ROOT / "data/corpora_htr/german_stabs_ratsbuch_16c/extracted/StABS_Ratsbuch_O_10/StABS_Ratsbuch_O_10"
    for xp in sorted((rb_base / "page").glob("*.xml")):
        ip = rb_base / f"{xp.stem}.jpg"
        if ip.exists():
            pairs.append(("stabs_ratsbuch_16c", xp, ip))

    # 2. Dresden Hofdiarium 1653 (CC-BY-4.0 + PDM)
    d53_base = ROOT / "data/corpora_htr/german_dresden_hofdiarium_1653/extracted"
    for xp in sorted(d53_base.glob("*.xml")):
        ip = d53_base / f"{xp.stem}.jpg"
        if ip.exists():
            pairs.append(("dresden_1653", xp, ip))

    # 3. Dresden Hofdiarium 1665 (CC-BY-4.0 + PDM)
    d65_base = ROOT / "data/corpora_htr/german_dresden_hofdiarium_1665/extracted/Mscr.Dresd.K.80 GT Sample Set"
    for xp in sorted((d65_base / "page").glob("*.xml")):
        ip = d65_base / "jpg" / f"{xp.stem}.jpg"
        if ip.exists():
            pairs.append(("dresden_1665", xp, ip))

    staged_by_src: dict[str, list[Path]] = {}
    skipped_leak = 0
    for src_tag, xp, ip in pairs:
        if xp.stem.lower() in q_stems or _md5_file(ip) in q_md5s:
            skipped_leak += 1
            continue
        clean_name = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{src_tag}_{xp.stem}")
        out_x = _stage_pagexml_pair(xp, ip, pages_dir, clean_name, max_width=1600)
        if out_x is not None:
            staged_by_src.setdefault(src_tag, []).append(out_x)

    print(f"Staged PAGE-XML pages: { {k: len(v) for k, v in staged_by_src.items()} } | skipped_leak={skipped_leak}")

    # Deterministic page-disjoint train/val split (hold out last ~8% of Ratsbuch + 2 pages of Dresden for val)
    tr_xmls: list[Path] = []
    val_xmls: list[Path] = []
    for src_tag, xlist in staged_by_src.items():
        xlist = sorted(xlist)
        n_val = max(1, min(14, int(round(len(xlist) * 0.07)))) if len(xlist) >= 8 else 0
        if n_val > 0:
            val_xmls.extend(xlist[-n_val:])
            tr_xmls.extend(xlist[:-n_val])
        else:
            tr_xmls.extend(xlist)

    tr_list = STAGE_DIR / "train_xmls.txt"
    val_list = STAGE_DIR / "val_xmls.txt"
    tr_list.write_text("\n".join(win_to_wsl(p) for p in tr_xmls) + "\n", encoding="utf-8", newline="\n")
    val_list.write_text("\n".join(win_to_wsl(p) for p in val_xmls) + "\n", encoding="utf-8", newline="\n")
    print(f"Compiling arrows via ketos: train={len(tr_xmls)} pages, val={len(val_xmls)} pages")

    for arrow_out, lst_file in ((tr_arrow, tr_list), (val_arrow, val_list)):
        if arrow_out.exists():
            arrow_out.unlink()
        cmd = (
            f"~/kraken-venv/bin/ketos -v --workers 4 compile -f page "
            f"-o {win_to_wsl(arrow_out)!r} -F {win_to_wsl(lst_file)!r}"
        )
        rc, out = run_wsl(cmd, timeout=900)
        if rc != 0 or not arrow_out.exists():
            raise RuntimeError(f"ketos compile failed for {arrow_out.name} (rc={rc}):\n{out[-1500:]}")
    return tr_arrow, val_arrow


def audit_combined_arrows(arrows: list[Path]) -> dict[str, Any]:
    recs: list[dict[str, Any]] = []
    per_arrow: dict[str, int] = {}
    for ap in arrows:
        with pa.memory_map(str(ap), "r") as src:
            tbl = ipc.open_file(src).read_all()
        col = pc.struct_field(tbl["lines"], "text") if "lines" in tbl.column_names else tbl["text"]
        txts = [str(v) for v in col.to_pylist() if v]
        per_arrow[ap.name] = len(txts)
        ss = "humanist_16c" if "bullinger" in ap.name else ("ratsbuch_dresden_16_17c" if "stabs" in ap.name else "bbaw_icfhr_kanzlei")
        for t in txts:
            recs.append({"text": t, "substyle": ss})
    stats = summarize_alphabet_counts(recs, style="german_kanzlei")
    print(f"\n=== Invariant #7 Combined Kanzlei Audit ({len(recs)} lines) ===")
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
    tr_new, val_new = stage_new_kanzlei_arrows(force=args.force_stage)

    train_arrows = [
        ROOT / "data/ft_german_kanzlei_v2/s13_kanzlei.arrow",
        tr_new,
        ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow",
    ]
    audit = audit_combined_arrows(train_arrows)

    if args.stage_only:
        print("Stage-only complete.")
        return

    report: dict[str, Any] = {"audit": audit}

    if not args.eval_only:
        print("\n=== Launching GPU-2 `german_kanzlei_ppocrv6_ft_cand` on Radeon 890M ROCm (16-mixed) ===")
        train_res = train_ppocrv6(
            tag="gpu2_german_kanzlei_ppocrv6_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=train_arrows,
            eval_arrow=val_new,
            out_safetensors_wsl=CAND_MODEL,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=args.epochs,
            lr=args.lr,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜXY–„“§¶†%¼½¾",
            augment=False,
            log_dir=LOG_DIR,
        )
        print("TRAIN RESULT:", json.dumps(train_res, indent=2))
        report["train"] = train_res

    # Zero-Leakage A/B Evaluation across all 4 frozen Kanzlei packs
    packs = [
        "gold12_german_kanzlei",
        "s13_eval_german_bbaw_kanzlei",
        "s13_eval_german_bbaw_waterdamaged",
        "s13_eval_german_icfhr2016",
    ]
    models_to_eval = [
        ("german_kanzlei_ppocrv6_ft_cand", CAND_MODEL, True),
        ("ppocrv6_multilingual_0shot", BASE_PPOCRV6, True),
        ("german_kanzlei_ft_bilstm", LEGACY_MODEL, False),
    ]
    eval_results: dict[str, dict[str, Any]] = {}
    for pack in packs:
        eval_results[pack] = {}
        for mlabel, mpath, use_gpu in models_to_eval:
            print(f"Evaluating {mlabel} on {pack}...")
            res = eval_pack_ppocrv6_rocm(
                model_wsl=mpath,
                pack_name=pack,
                script="latin",
                rtl=False,
                seg_model_wsl=SEG_MODEL,
                use_gpu_rec=use_gpu,
                decode_mode="greedy",
            )
            eval_results[pack][mlabel] = res
            print(
                f"  -> {pack} | {mlabel}: tri_f1={res.get('mean_tri_f1', 0):.4f} "
                f"cer={res.get('mean_cer', 0):.4f} skel_cer={res.get('mean_skel_cer', 0):.4f} "
                f"word_rec={res.get('mean_word_rec', 0):.4f} gt_hits={res.get('total_gt_hits', 0)}"
            )

    report["eval"] = eval_results
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean Markdown scorecard
    md_lines = [
        "# GPU-2: `german_kanzlei_ppocrv6_ft v1` — Zero-Leakage A/B Scorecard (`CC-BY-4.0` / `MIT`)",
        "",
        "| Eval Pack | Model | tri_f1 | CER | skel_CER | Word Rec | GT Hits |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for pack in packs:
        for mlabel, _, _ in models_to_eval:
            r = eval_results[pack][mlabel]
            md_lines.append(
                f"| `{pack}` | `{mlabel}` | {r.get('mean_tri_f1', 0):.4f} | "
                f"{r.get('mean_cer', 0)*100:.2f}% | {r.get('mean_skel_cer', 0)*100:.2f}% | "
                f"{r.get('mean_word_rec', 0)*100:.2f}% | {r.get('total_gt_hits', 0)} |"
            )
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote scorecard: {OUT_MD}")


if __name__ == "__main__":
    main()
