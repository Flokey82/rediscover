#!/usr/bin/env python3
"""Stage 1 of v5 Ultimate Alchemy Specialist: Multi-Scribe Real-Ink Glyph Patch & Line Miner.

Scans 120 strictly disjoint pages across 40 distinct 16c-18c UB Kassel codices (ZERO overlap with
the 9 Phase 0/eval codices or ANY Mollwitz codex!) using `kassel_alchemica_v4` + Kraken `rec.cuts`
exact character-polygon alignment to crop:
  1. Candidate real handwritten ink patches for ALL 22 core workhorse symbols (`☉ ☽ ☿ ♀ ♂ ♃ ♄
     🜁 🜂 🜃 🜄 🜍 🜔 🜕 🜖 🜊 ✶ ℞ ℔ ℥ ʒ ℈`).
  2. Targeted HARD-MISS candidate crops (e.g., `Rx`/`R.` at line start -> real `℞`; `8m`/`Sm` ->
     real cursive `☿`; `V.`/`v.` -> real Kurrent `🜄`; `♀is` -> real `🜖`; `Hb`/`lb` -> real `℔`;
     `Zij`/`Ziss` -> real `℥`; `4i`/`4.` -> real `🜍`) so we capture the exact hardest real-scribe
     allographs that fooled `v4`!
  3. High-density multi-symbol real line crops for human-verified whole-line calibration GT.

Outputs numbered visual contact sheets (showing BOTH zoomed glyph + surrounding line context) so
EVERY single glyph kept in the Real-Ink Patch Bank is 100% visually verified by eye (ZERO unverified
pseudo-labeling, ZERO cloud VLM distillation!).
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from wave6_ppocrv6_engine import CUDA_ENV, CUDA_PY, run_wsl, win_to_wsl

SCANS_ROOT = ROOT / "data/scans/kassel_alchemica"
CATALOG_FP = ROOT / "data/corpora_htr/kassel_alchemica/catalog_kassel_alchemica.json"
OUT_DIR = ROOT / "data/ft_kassel_v5_glyph_bank"
PATCHES_DIR = OUT_DIR / "candidate_patches"
LINES_DIR = OUT_DIR / "candidate_lines"
SHEETS_DIR = OUT_DIR / "review_sheets"
for d in (PATCHES_DIR, LINES_DIR, SHEETS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# STRICTLY EXCLUDED volumes: ALL 9 Phase 0 / eval codices + ALL 4 Mollwitz sibling volumes + Greek/FR/EN codices
EXCLUDED_RECORD_IDS = {
    # Held-out eval & Phase 0 sampled codices
    "1377092862760", "1555405058032", "1562675476559", "1543393818582", "1383292977476",
    "1381745635760", "1295522935687", "1538653007088", "1549892239526",
    # All Mollwitz sibling volumes (zero scribe leakage for A4!)
    "1555405544004", "1554118322651", "1553780035308",
    # Non-German/Latin Greek/French/English codices
    "1385651931289", "1385652064444", "1529919581986", "1580299282642", "1533213940746", "1546844082950",
}

CORE_22 = "☉☽☿♀♂♃♄🜁🜂🜃🜄🜍🜔🜕🜖🜊✶℞℔℥ʒ℈"

WSL_MINER_CODE = r'''#!/usr/bin/env python3
import json, os, re, sys, time, unicodedata
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))
rec_net = load_models(os.path.expanduser(spec["rec_model"]), tasks=["recognition"])[0]
rec_net.prepare_for_inference(RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=12))

core_set = set(spec["core_syms"])
patches_dir = Path(spec["patches_dir_wsl"])
lines_dir = Path(spec["lines_dir_wsl"])

# Hard-miss regexes targeting real glyphs that v4 confuses with ordinary letters!
HARD_MISS_PATTERNS = [
    ("hard_Rx", re.compile(r"(?:^|\s)(Rx|R\.|Re\.|Rier|Riur)\b")),
    ("hard_Merc", re.compile(r"\b(8m|Sm|8o|♉)\b")),
    ("hard_Water", re.compile(r"(?:Ex|destill\.?|wie|in)\s+([Vv]\.?)\b")),
    ("hard_Lb", re.compile(r"\b(Hb\.?|lb\.?)\s*[ij1]")),
    ("hard_Ounce", re.compile(r"\b(Z[ijvu]{1,3}\.?|Ziss)")),
    ("hard_Vitriol", re.compile(r"(♀is|♀li|🜖li)")),
]

records = []
dense_lines = []
t0 = time.time()

for pi, p in enumerate(spec["pages"]):
    rid = p["record_id"]
    pidx = p["page_idx"]
    im = Image.open(p["image_wsl"]).convert("RGB")
    W, H = im.size
    try:
        seg = blla.segment(im, model=seg_net, device="cuda:0")
    except Exception:
        continue
    if not seg.lines:
        continue
    try:
        recs = list(rec_net.predict(im, seg))
    except Exception:
        continue

    for li, (ln, rec) in enumerate(zip(seg.lines, recs)):
        raw_pred = rec.prediction or ""
        # Use raw NFD-aligned cuts directly (len(cuts) == len(raw_pred))
        cuts = list(rec.cuts) if getattr(rec, "cuts", None) is not None else []
        confs = list(rec.confidences) if getattr(rec, "confidences", None) is not None else []
        pred_nfc = unicodedata.normalize("NFC", raw_pred).strip()
        if not pred_nfc:
            continue

        poly = ln.boundary or ln.baseline
        if not poly:
            continue
        lxs = [pt[0] for pt in poly]
        lys = [pt[1] for pt in poly]
        lx0, ly0 = max(0, int(min(lxs)) - 6), max(0, int(min(lys)) - 8)
        lx1, ly1 = min(W, int(max(lxs)) + 6), min(H, int(max(lys)) + 8)
        if (lx1 - lx0) < 40 or (ly1 - ly0) < 18 or (ly1 - ly0) > 160:
            continue

        # 1. Extract predicted core-22 symbol patches via exact rec.cuts x-bounds!
        sym_hits_in_line = 0
        if len(cuts) == len(raw_pred):
            for ci, ch in enumerate(raw_pred):
                if ch not in core_set:
                    continue
                sym_hits_in_line += 1
                conf_c = float(confs[ci]) if ci < len(confs) else 0.0
                cut = cuts[ci]
                # Kraken cuts can be [(x,y),...] polygon or (x0,x1) tuple
                if isinstance(cut, (list, tuple)) and len(cut) >= 2 and isinstance(cut[0], (list, tuple)):
                    cxs = [pt[0] for pt in cut]
                    cys = [pt[1] for pt in cut]
                    gx0, gx1 = int(min(cxs)), int(max(cxs))
                    gy0, gy1 = int(min(cys)), int(max(cys))
                elif isinstance(cut, (list, tuple)) and len(cut) == 2 and isinstance(cut[0], (int, float)):
                    gx0, gx1 = int(min(cut[0], cut[1])), int(max(cut[0], cut[1]))
                    gy0, gy1 = ly0, ly1
                else:
                    continue
                # Pad horizontally slightly so full curved horns/bars are never clipped
                gw = max(12, gx1 - gx0)
                pad_x = max(6, int(gw * 0.28))
                px0, px1 = max(0, gx0 - pad_x), min(W, gx1 + pad_x)
                py0, py1 = max(0, min(gy0, ly0) - 2), min(H, max(gy1, ly1) + 2)
                if (px1 - px0) < 12 or (px1 - px0) > 180 or (py1 - py0) < 18 or (py1 - py0) > 160:
                    continue
                # Context crop (wide 240px window around glyph so human verifier can read neighbors!)
                cx0, cx1 = max(0, px0 - 90), min(W, px1 + 90)
                pid = f"p_{rid}_p{pidx:04d}_l{li:03d}_c{ci:02d}"
                im.crop((px0, py0, px1, py1)).save(patches_dir / f"{pid}.jpg", quality=93)
                im.crop((cx0, py0, cx1, py1)).save(patches_dir / f"{pid}_ctx.jpg", quality=88)
                records.append({
                    "id": pid,
                    "bucket": ch,
                    "kind": "pred_sym",
                    "record_id": rid,
                    "page_idx": pidx,
                    "conf": round(conf_c, 3),
                    "line_text": pred_nfc[:100],
                    "w": px1 - px0,
                    "h": py1 - py0,
                })

            # 2. Extract targeted HARD-MISS candidates (Rx, 8m/Sm, V., Hb/lb, Zij, ♀is)!
            for htag, hrx in HARD_MISS_PATTERNS:
                for m in hrx.finditer(raw_pred):
                    s_i, e_i = m.start(1), m.end(1)
                    if e_i > len(cuts) or s_i >= e_i:
                        continue
                    cxs, cys = [], []
                    for ci in range(s_i, e_i):
                        cut = cuts[ci]
                        if isinstance(cut, (list, tuple)) and len(cut) >= 2 and isinstance(cut[0], (list, tuple)):
                            cxs.extend(pt[0] for pt in cut)
                            cys.extend(pt[1] for pt in cut)
                        elif isinstance(cut, (list, tuple)) and len(cut) == 2 and isinstance(cut[0], (int, float)):
                            cxs.extend([cut[0], cut[1]])
                            cys.extend([ly0, ly1])
                    if not cxs:
                        continue
                    px0, px1 = max(0, int(min(cxs)) - 8), min(W, int(max(cxs)) + 8)
                    py0, py1 = max(0, ly0 - 2), min(H, ly1 + 2)
                    if (px1 - px0) < 14 or (px1 - px0) > 220 or (py1 - py0) < 18 or (py1 - py0) > 160:
                        continue
                    cx0, cx1 = max(0, px0 - 90), min(W, px1 + 90)
                    pid = f"h_{htag}_{rid}_p{pidx:04d}_l{li:03d}_c{s_i:02d}"
                    im.crop((px0, py0, px1, py1)).save(patches_dir / f"{pid}.jpg", quality=93)
                    im.crop((cx0, py0, cx1, py1)).save(patches_dir / f"{pid}_ctx.jpg", quality=88)
                    records.append({
                        "id": pid,
                        "bucket": htag,
                        "kind": "hard_miss",
                        "record_id": rid,
                        "page_idx": pidx,
                        "conf": 0.5,
                        "line_text": pred_nfc[:100],
                        "w": px1 - px0,
                        "h": py1 - py0,
                    })

        # 3. Save high-density symbol lines (2+ symbols) for human-verified whole-line calibration!
        if sym_hits_in_line >= 2 and (lx1 - lx0) <= 1350:
            lid = f"ln_{rid}_p{pidx:04d}_l{li:03d}"
            im.crop((lx0, ly0, lx1, ly1)).save(lines_dir / f"{lid}.jpg", quality=92)
            dense_lines.append({
                "id": lid,
                "record_id": rid,
                "page_idx": pidx,
                "n_syms": sym_hits_in_line,
                "v4_pred": pred_nfc,
            })

    if (pi + 1) % 20 == 0:
        torch.cuda.empty_cache()
        print(f"  [MINE] {pi+1}/{len(spec['pages'])} pages | patches={len(records)} | dense_lines={len(dense_lines)} ({time.time()-t0:.1f}s)", flush=True)

Path(spec["out_meta_wsl"]).write_text(
    json.dumps({"patches": records, "dense_lines": dense_lines}, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(f"[DONE MINE] {len(records)} candidate patches, {len(dense_lines)} dense lines in {time.time()-t0:.1f}s", flush=True)
'''


def _safe_name(bucket: str) -> str:
    if bucket.startswith("hard_"):
        return bucket
    return f"sym_U{ord(bucket):04X}"


def main() -> int:
    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    # Select 40 diverse strictly disjoint downloaded recipe/lab/alchemy codices!
    eligible = []
    for v in cat["volumes"]:
        rid = v["record_id"]
        if rid in EXCLUDED_RECORD_IDS:
            continue
        if not (SCANS_ROOT / rid / "DOWNLOAD_DONE.json").exists():
            continue
        if v["n_canvases"] < 40:
            continue
        t = v["title"].lower()
        prio = 2 if any(k in t for k in ("rezept", "proce", "chym", "paracels", "collectanea", "handbuch", "diar", "hollandus", "valentinus")) else 1
        eligible.append((prio, rid, v["n_canvases"], v["title"]))

    rng = random.Random(1609)
    rng.shuffle(eligible)
    eligible.sort(key=lambda x: -x[0])
    chosen_vols = eligible[:42]

    pages_spec = []
    for _prio, rid, _nc, _title in chosen_vols:
        imgs = sorted((SCANS_ROOT / rid / "images").glob("p*.jpg"))
        if len(imgs) < 20:
            continue
        # Sample 3 interior pages per volume (skip covers/blanks at ends) -> ~126 multi-scribe pages!
        for frac in (0.22, 0.48, 0.74):
            idx = int(len(imgs) * frac)
            fp = imgs[idx]
            pidx = int(fp.stem[1:])
            pages_spec.append({"record_id": rid, "page_idx": pidx, "image_wsl": win_to_wsl(fp)})

    print(f"[STAGE 1] Mining {len(pages_spec)} strictly disjoint pages across {len(chosen_vols)} distinct codices...", flush=True)
    meta_fp = OUT_DIR / "mined_candidates.json"
    spec_fp = OUT_DIR / "_miner_spec.json"
    py_fp = OUT_DIR / "_wsl_miner.py"
    py_fp.write_text(WSL_MINER_CODE, encoding="utf-8", newline="\n")
    spec_fp.write_text(
        json.dumps(
            {
                "seg_model": "~/kraken-models/blla_wave10_commercial.mlmodel",
                "rec_model": "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v4.safetensors",
                "core_syms": CORE_22,
                "pages": pages_spec,
                "patches_dir_wsl": win_to_wsl(PATCHES_DIR),
                "lines_dir_wsl": win_to_wsl(LINES_DIR),
                "out_meta_wsl": win_to_wsl(meta_fp),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rc, out = run_wsl(
        f"{CUDA_ENV} CUDA_VISIBLE_DEVICES=0; {CUDA_PY} {win_to_wsl(py_fp)} {win_to_wsl(spec_fp)}",
        timeout=600,
    )
    print(out, flush=True)
    if rc != 0 or not meta_fp.exists():
        return 1

    data = json.loads(meta_fp.read_text(encoding="utf-8"))
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in data["patches"]:
        by_bucket[r["bucket"]].append(r)

    # Build numbered visual verification contact sheets (up to 40 diverse multi-scribe patches per bucket!)
    sheet_index = {}
    for bucket, items in sorted(by_bucket.items(), key=lambda kv: -len(kv[1])):
        # Diversity selection: spread across distinct codices first, preferring higher conf!
        items.sort(key=lambda x: -float(x.get("conf", 0.0)))
        selected = []
        per_vol: dict[str, int] = defaultdict(int)
        for it in items:
            if per_vol[it["record_id"]] < 3:
                selected.append(it)
                per_vol[it["record_id"]] += 1
            if len(selected) >= 40:
                break
        if len(selected) < 40:
            used_ids = {s["id"] for s in selected}
            for it in items:
                if it["id"] not in used_ids:
                    selected.append(it)
                if len(selected) >= 40:
                    break

        cols, rows = 4, (len(selected) + 3) // 4
        cell_w, cell_h = 340, 118
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h + 30), (245, 245, 245))
        dr = ImageDraw.Draw(sheet)
        dr.text((12, 6), f"Bucket: {bucket} ({_safe_name(bucket)}) | {len(selected)} shown of {len(items)} mined across {len(per_vol)} codices", fill=(10, 10, 10))
        mapping = []
        for idx, it in enumerate(selected):
            r_i, c_i = idx // cols, idx % cols
            x0, y0 = c_i * cell_w + 6, 30 + r_i * cell_h + 4
            dr.rectangle([x0 - 2, y0 - 2, x0 + cell_w - 10, y0 + cell_h - 6], outline=(190, 190, 190))
            dr.text((x0 + 2, y0), f"#{idx:02d} c={it['conf']:.2f} {it['record_id'][-4:]}", fill=(20, 20, 140))
            # Left: tight glyph patch; Right: wider line context!
            pfp = PATCHES_DIR / f"{it['id']}.jpg"
            cfp = PATCHES_DIR / f"{it['id']}_ctx.jpg"
            if pfp.exists():
                pim = Image.open(pfp).convert("RGB")
                pim.thumbnail((84, 76))
                sheet.paste(pim, (x0 + 4, y0 + 22))
                dr.rectangle([x0 + 3, y0 + 21, x0 + 4 + pim.width, y0 + 22 + pim.height], outline=(200, 40, 40))
            if cfp.exists():
                cim = Image.open(cfp).convert("RGB")
                cim.thumbnail((224, 76))
                sheet.paste(cim, (x0 + 96, y0 + 22))
            mapping.append({"slot": idx, "id": it["id"], "record_id": it["record_id"], "conf": it["conf"], "line_text": it["line_text"]})

        sname = f"sheet_{_safe_name(bucket)}.jpg"
        sheet.save(SHEETS_DIR / sname, quality=88)
        sheet_index[_safe_name(bucket)] = {"bucket": bucket, "total_mined": len(items), "sheet": sname, "slots": mapping}
        print(f"  [SHEET] {sname:22s} | bucket={bucket:12s} | shown={len(selected):2d} / total={len(items):4d} ({len(per_vol)} codices)", flush=True)

    (OUT_DIR / "sheet_index.json").write_text(json.dumps(sheet_index, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
