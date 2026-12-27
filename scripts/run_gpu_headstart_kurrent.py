"""GPU-1 Headstart Orchestrator — Commercial-Safe `german_kurrent_ppocrv6_ft v2` (`CC-BY-4.0` / `MIT`).

Fixes all empirical failures of `german_kurrent_ppocrv6_ft v1` (Waves 1-7: 0-for-15 vs 0-shot `ppocrv6_multilingual`,
Antiqua letterhead collapse on Egon Schiele, spiky 19c personal Kurrent errors, and missing `Ö Ä Ü Q X Y § ¶ ¼ ½ ¾`):
  - Fresh from `pp-ocrv6-medium.safetensors` (`Apache-2.0`) with pruned German+Latin NFD codec + `extra_chars`.
  - Multi-substyle commercial-safe mix (~14.5k lines, 100% pure human GT, `synthetic_augmented: False`):
      1. `ft_german_kurrent_v1/dataset.arrow` (4,502 lines, Basel Staatsarchiv MIT)
      2. `ft_german_kurrent_v2/swiss19c.arrow` (2,281 lines, 19c Swiss Kurrent CC-BY-4.0)
      3. `ft_german_kurrent_v2/dresden.arrow` x2 (622 eff. lines, Dresden 1673 CC-BY-4.0)
      4. `german_scads_handwriting_ccby` (4,500 balanced modern/cursive German lines enriched for
         `Ö Ä Ü Q X Y ß § ¶ % ¼ ½ ¾` + writer diversity, CC-BY-4.0, plus 400-line writer-disjoint val)
      5. `ft_western_em_v3/bullinger_16c_la.arrow` (2,294 lines, 16c Antiqua/Latin headings CC-BY-4.0)
  - Zero-leakage A/B eval on `gold12_german_kurrent` and `s13_eval_german_dresden_kurrent` against
    both `german_kurrent_ppocrv6_ft` (v1) and 0-shot `ppocrv6_multilingual`.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.datasets.char_balancer import summarize_alphabet_counts
from wave6_ppocrv6_engine import (
    eval_pack_ppocrv6_rocm,
    run_wsl,
    train_ppocrv6,
    win_to_wsl,
)

STAGE_DIR = ROOT / "data/ft_german_kurrent_ppocrv6_v2"
LOG_DIR = ROOT / "data/eval/gpu_headstart_logs"
OUT_JSON = ROOT / "data/eval/gpu1_kurrent_ppocrv6_v2_ab.json"
OUT_MD = ROOT / "data/eval/gpu1_kurrent_ppocrv6_v2_ab.md"

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
V1_MODEL = "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors"
CAND_MODEL = "~/kraken-models/german_kurrent_ppocrv6_ft_v2_cand.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"

RARE_TARGET_CHARS = set("ÖÄÜQXYß§¶†%¼½¾!?„“–")


def stage_scads_arrows(train_target: int = 4500, val_target: int = 400, force: bool = False) -> tuple[Path, Path]:
    """Extract a rare-glyph-enriched, writer-disjoint ScaDS German (`CC-BY-4.0`) train & val .arrow pair."""
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    tr_arrow = STAGE_DIR / "scads_german_train.arrow"
    val_arrow = STAGE_DIR / "scads_german_val.arrow"
    if not force and tr_arrow.exists() and val_arrow.exists():
        print(f"Reusing staged ScaDS arrows: {tr_arrow.name}, {val_arrow.name}")
        return tr_arrow, val_arrow

    scads_dir = ROOT / "data/corpora_htr/german_scads_handwriting_ccby/extracted"
    parquets = sorted(scads_dir.glob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No ScaDS parquet files in {scads_dir}")

    rows: list[tuple[int, str, str, bytes]] = []  # (rare_score, page_id, text, png_bytes)
    for pf_path in parquets:
        tbl = pq.read_table(str(pf_path), columns=["image", "text", "page_id"])
        imgs = tbl["image"].to_pylist()
        txts = tbl["text"].to_pylist()
        pids = tbl["page_id"].to_pylist()
        for im_d, txt, pid in zip(imgs, txts, pids):
            t = " ".join(str(txt or "").split()).strip()
            if len(t) < 3 or not isinstance(im_d, dict) or not im_d.get("bytes"):
                continue
            rscore = sum(2 if ch in "ÖÄÜQXY§¶†¼½¾" else 1 for ch in t if ch in RARE_TARGET_CHARS)
            rows.append((rscore, str(pid or "p0"), t, im_d["bytes"]))

    print(f"Loaded {len(rows)} valid ScaDS German lines across {len({r[1] for r in rows})} pages")

    # Deterministic page-disjoint split: reserve last 10% of sorted page_ids for val
    all_pids = sorted({r[1] for r in rows})
    n_val_pids = max(10, int(len(all_pids) * 0.10))
    val_pids = set(all_pids[-n_val_pids:])

    tr_pool = [r for r in rows if r[1] not in val_pids]
    val_pool = [r for r in rows if r[1] in val_pids]

    # Prioritize rare-glyph lines first, then evenly stride across remaining pages for max writer diversity
    tr_rare = [r for r in tr_pool if r[0] > 0]
    tr_rest = [r for r in tr_pool if r[0] == 0]
    selected_tr = tr_rare[: min(len(tr_rare), int(train_target * 0.60))]
    rem = max(0, train_target - len(selected_tr))
    if rem > 0 and tr_rest:
        step = max(1, len(tr_rest) // rem)
        selected_tr.extend(tr_rest[::step][:rem])
    selected_tr = selected_tr[:train_target]

    v_step = max(1, len(val_pool) // val_target) if val_pool else 1
    selected_val = val_pool[::v_step][:val_target]

    # Materialize clean line-crop PNG + .gt.txt pairs for `ketos compile -f path`
    def _compile_lines(items: list[tuple[int, str, str, bytes]], subdir: str, out_arrow: Path) -> None:
        ldir = STAGE_DIR / subdir
        ldir.mkdir(parents=True, exist_ok=True)
        paths_txt: list[str] = []
        for idx, (_, pid, txt, raw_b) in enumerate(items):
            try:
                im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                if im.width > 1280:
                    nh = max(16, int(round(im.height * (1280.0 / im.width))))
                    im = im.resize((1280, nh), Image.Resampling.LANCZOS)
                if im.width < 16 or im.height < 12:
                    continue
                img_p = ldir / f"scads_{idx:05d}.png"
                gt_p = ldir / f"scads_{idx:05d}.gt.txt"
                im.save(img_p)
                gt_p.write_text(txt + "\n", encoding="utf-8")
                paths_txt.append(win_to_wsl(img_p))
            except Exception:
                continue
        lst = STAGE_DIR / f"{subdir}_files.txt"
        lst.write_text("\n".join(paths_txt) + "\n", encoding="utf-8", newline="\n")
        if out_arrow.exists():
            out_arrow.unlink()
        cmd = (
            f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path "
            f"-o {win_to_wsl(out_arrow)!r} -F {win_to_wsl(lst)!r}"
        )
        rc, out = run_wsl(cmd, timeout=900)
        if rc != 0 or not out_arrow.exists():
            raise RuntimeError(f"ketos compile failed for {out_arrow.name} (rc={rc}):\n{out[-1500:]}")
        print(f"Compiled {out_arrow.name}: {len(paths_txt)} lines")

    _compile_lines(selected_tr, "scads_tr_lines", tr_arrow)
    _compile_lines(selected_val, "scads_val_lines", val_arrow)
    return tr_arrow, val_arrow


def audit_kurrent_arrows(arrows: list[Path]) -> dict[str, Any]:
    recs: list[dict[str, Any]] = []
    per_arrow: dict[str, int] = {}
    for ap in arrows:
        with pa.memory_map(str(ap), "r") as src:
            tbl = ipc.open_file(src).read_all()
        col = pc.struct_field(tbl["lines"], "text") if "lines" in tbl.column_names else tbl["text"]
        txts = [str(v) for v in col.to_pylist() if v]
        per_arrow[ap.name] = per_arrow.get(ap.name, 0) + len(txts)
        for t in txts:
            recs.append({"text": t, "substyle": ap.stem})
    stats = summarize_alphabet_counts(recs, style="german_kurrent")
    print(f"\n=== Invariant #7 Combined Kurrent v2 Audit ({len(recs)} lines) ===")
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
    scads_tr, scads_val = stage_scads_arrows(force=args.force_stage)

    train_arrows = [
        ROOT / "data/ft_german_kurrent_v1/dataset.arrow",
        ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
        ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
        ROOT / "data/ft_german_kurrent_v2/dresden.arrow",  # x2 for early 17c Kurrent balance
        scads_tr,
        ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow",
    ]
    audit = audit_kurrent_arrows(train_arrows)
    if args.stage_only:
        print("Stage-only complete.")
        return

    report: dict[str, Any] = {"audit": audit}
    if not args.eval_only:
        print("\n=== Launching GPU-1 `german_kurrent_ppocrv6_ft_v2_cand` on Radeon 890M ROCm (16-mixed) ===")
        train_res = train_ppocrv6(
            tag="gpu1_german_kurrent_ppocrv6_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=train_arrows,
            eval_arrow=scads_val,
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
            extra_chars="ÄÖÜXYßſ–„“§¶†%¼½¾",
            augment=False,
            log_dir=LOG_DIR,
        )
        print("TRAIN RESULT:", json.dumps(train_res, indent=2))
        report["train"] = train_res

    packs = ["gold12_german_kurrent", "s13_eval_german_dresden_kurrent"]
    models_to_eval = [
        ("german_kurrent_ppocrv6_ft_v2_cand", CAND_MODEL, True),
        ("german_kurrent_ppocrv6_ft_v1", V1_MODEL, True),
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
                script="latin",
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
        "# GPU-1: `german_kurrent_ppocrv6_ft v2` — Zero-Leakage A/B Scorecard (`CC-BY-4.0` / `MIT`)",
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
