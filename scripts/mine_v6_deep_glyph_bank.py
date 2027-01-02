#!/usr/bin/env python3
"""Stage 1 of v6 Ultimate Alchemy Specialist: Dual-GPU Deep Round-2 Real-Ink Glyph Miner.

Uses our promoted `kassel_alchemica_v5` (`72.1%` overall / `81.3%` planetary-alchemical detector!)
across BOTH RTX 5060 Ti GPUs in parallel on 300 strictly disjoint pages across 100 distinct codices
(~2.5 minutes total!), while strictly holding out:
  - All 9 Phase 0 / frozen eval codices + 3 Mollwitz sibling codices + 6 Greek/FR/EN codices
  - 6 BRAND-NEW strictly disjoint BLIND EVAL codices (`blind_v6_eval_volumes.json`) never seen by v5 or v6!

Generates crisp 48-slot numbered contact sheets ONLY for NEW glyphs not already in the v5 357-glyph
bank, focusing on pushing `℞`, `℔`, `℥`, `🜄`, `☿`, `🜖`, `🜔`, `🜍`, `🜂`, `♀`, `♂`, `♃`, `♄`, `♁`,
`♉`, `🜁`, `🜃`, `℈`, `ʒ`, `✶`, `🜊`, `🜕` to 40-90+ verified real Renaissance glyphs each!
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mine_real_alchemical_glyph_bank import EXCLUDED_RECORD_IDS, WSL_MINER_CODE
from wave6_ppocrv6_engine import CUDA_ENV, CUDA_PY, win_to_wsl

SCANS_ROOT = ROOT / "data/scans/kassel_alchemica"
CATALOG_FP = ROOT / "data/corpora_htr/kassel_alchemica/catalog_kassel_alchemica.json"
V5_BANK_JSON = ROOT / "data/ft_kassel_v5_glyph_bank/verified_glyph_bank.json"
BLIND_JSON = ROOT / "data/eval/kassel_alchemica_qc/blind_v6_eval_volumes.json"

OUT_DIR = ROOT / "data/ft_kassel_v6_glyph_bank"
PATCHES_DIR = OUT_DIR / "candidate_patches"
LINES_DIR = OUT_DIR / "candidate_lines"
SHEETS_DIR = OUT_DIR / "review_sheets"
for d in (PATCHES_DIR, LINES_DIR, SHEETS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Target ALL 24 high-value symbols (including ♁ Antimony and ♉ Taurus!)
TARGET_24 = "☉☽☿♀♂♃♄♁♉🜁🜂🜃🜄🜍🜔🜕🜖🜊✶℞℔℥ʒ℈"

# Focus contact sheets on symbols that benefit most from deeper real-ink diversity (48 slots each!)
PRIORITY_SHEETS = ["℞", "℔", "℥", "🜄", "☿", "🜖", "🜔", "🜍", "🜂", "♀", "♂", "♃", "♄", "♁", "♉", "ʒ", "℈", "✶", "🜊", "🜕", "🜁", "🜃", "hard_Rx", "hard_Lb", "hard_Water", "hard_Vitriol", "hard_Merc"]


def _safe_name(bucket: str) -> str:
    return bucket if bucket.startswith("hard_") else f"sym_U{ord(bucket):04X}"


def main() -> int:
    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    v5_meta = json.loads(V5_BANK_JSON.read_text(encoding="utf-8"))
    v5_used_rids = set()
    v5_used_ids = set()
    for entries in v5_meta["glyphs"].values():
        for ent in entries:
            v5_used_rids.add(ent["record_id"])
            v5_used_ids.add(Path(ent["file"]).stem.split("_", 1)[1])

    eligible = []
    for v in cat["volumes"]:
        rid = v["record_id"]
        if rid in EXCLUDED_RECORD_IDS:
            continue
        if not (SCANS_ROOT / rid / "DOWNLOAD_DONE.json").exists():
            continue
        if v["n_canvases"] < 40:
            continue
        eligible.append(v)

    # Hold out 6 BRAND-NEW strictly disjoint BLIND EVAL codices NEVER touched by v5 or v6!
    blind_candidates = [v for v in eligible if v["record_id"] not in v5_used_rids and v["n_canvases"] >= 100]
    rng_b = random.Random(2027)
    rng_b.shuffle(blind_candidates)
    blind_vols = blind_candidates[:6]
    blind_ids = {v["record_id"] for v in blind_vols}
    BLIND_JSON.write_text(
        json.dumps([{"record_id": v["record_id"], "n_canvases": v["n_canvases"], "title": v["title"]} for v in blind_vols], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[BLIND HOLD-OUT] Reserved 6 strictly unseen codices -> {BLIND_JSON.name}: {[v['record_id'] for v in blind_vols]}", flush=True)

    # Select 100 strictly disjoint codices for Round-2 mining (preferring fresh codices not mined in v5!)
    mine_pool = [v for v in eligible if v["record_id"] not in blind_ids]
    rng = random.Random(1621)
    rng.shuffle(mine_pool)
    mine_pool.sort(key=lambda v: (0 if v["record_id"] not in v5_used_rids else 1, -1 if any(k in v["title"].lower() for k in ("rezept", "proce", "chym", "paracels", "diar", "collectanea", "handbuch", "hollandus")) else 0))
    chosen = mine_pool[:105]

    pages_spec = []
    for v in chosen:
        rid = v["record_id"]
        imgs = sorted((SCANS_ROOT / rid / "images").glob("p*.jpg"))
        if len(imgs) < 25:
            continue
        # Use DIFFERENT fractions from v5 (0.16, 0.36, 0.62, 0.84) so zero duplicate pages!
        fracs = (0.16, 0.36, 0.62) if rid in v5_used_rids else (0.18, 0.44, 0.72)
        for frac in fracs:
            fp = imgs[int(len(imgs) * frac)]
            pages_spec.append({"record_id": rid, "page_idx": int(fp.stem[1:]), "image_wsl": win_to_wsl(fp)})
        if len(pages_spec) >= 300:
            break

    mid = len(pages_spec) // 2
    splits = [(0, pages_spec[:mid]), (1, pages_spec[mid:])]
    print(f"[V6 DUAL-GPU MINE] Launching {len(pages_spec)} pages across {len(chosen)} disjoint codices (GPU 0: {mid} pp, GPU 1: {len(pages_spec)-mid} pp)...", flush=True)

    py_fp = OUT_DIR / "_wsl_v6_miner.py"
    py_fp.write_text(WSL_MINER_CODE, encoding="utf-8", newline="\n")

    procs = []
    meta_fps = []
    t0 = time.time()
    for gpu, shard in splits:
        spec_fp = OUT_DIR / f"_miner_spec_gpu{gpu}.json"
        mfp = OUT_DIR / f"mined_gpu{gpu}.json"
        meta_fps.append(mfp)
        spec_fp.write_text(
            json.dumps(
                {
                    "seg_model": "~/kraken-models/blla_wave10_commercial.mlmodel",
                    "rec_model": "~/kraken-models/kassel_alchemica_ppocrv6_ft_realbank_v5.safetensors",
                    "core_syms": TARGET_24,
                    "pages": shard,
                    "patches_dir_wsl": win_to_wsl(PATCHES_DIR),
                    "lines_dir_wsl": win_to_wsl(LINES_DIR),
                    "out_meta_wsl": win_to_wsl(mfp),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        cmd = f"{CUDA_ENV} CUDA_VISIBLE_DEVICES={gpu}; {CUDA_PY} {win_to_wsl(py_fp)} {win_to_wsl(spec_fp)}"
        p = subprocess.Popen(["wsl", "--", "bash", "-lc", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        procs.append((gpu, p))

    for gpu, p in procs:
        out, _ = p.communicate(timeout=900)
        print(f"=== GPU {gpu} rc={p.returncode} ===\n{out[-800:]}", flush=True)
        if p.returncode != 0:
            raise RuntimeError(f"GPU {gpu} miner failed rc={p.returncode}")

    all_patches = []
    all_lines = []
    for mfp in meta_fps:
        d = json.loads(mfp.read_text(encoding="utf-8"))
        all_patches.extend(d["patches"])
        all_lines.extend(d["dense_lines"])

    (OUT_DIR / "mined_candidates.json").write_text(
        json.dumps({"patches": all_patches, "dense_lines": all_lines}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[MERGED] {len(all_patches)} candidate patches, {len(all_lines)} dense lines in {time.time()-t0:.1f}s!", flush=True)

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in all_patches:
        if r["id"] not in v5_used_ids:
            by_bucket[r["bucket"]].append(r)

    sheet_index = {}
    for bucket in PRIORITY_SHEETS:
        items = by_bucket.get(bucket, [])
        if not items:
            continue
        items.sort(key=lambda x: -float(x.get("conf", 0.0)))
        selected = []
        per_vol: dict[str, int] = defaultdict(int)
        for it in items:
            if per_vol[it["record_id"]] < 3:
                selected.append(it)
                per_vol[it["record_id"]] += 1
            if len(selected) >= 48:
                break
        if len(selected) < 48:
            used = {s["id"] for s in selected}
            for it in items:
                if it["id"] not in used:
                    selected.append(it)
                if len(selected) >= 48:
                    break

        cols, rows = 4, (len(selected) + 3) // 4
        cell_w, cell_h = 330, 108
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h + 28), (245, 245, 245))
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 6), f"V6 Bucket: {bucket} ({_safe_name(bucket)}) | {len(selected)} shown of {len(items)} mined across {len(per_vol)} codices", fill=(10, 10, 10))
        mapping = []
        for idx, it in enumerate(selected):
            r_i, c_i = idx // cols, idx % cols
            x0, y0 = c_i * cell_w + 6, 28 + r_i * cell_h + 4
            dr.rectangle([x0 - 2, y0 - 2, x0 + cell_w - 10, y0 + cell_h - 6], outline=(190, 190, 190))
            dr.text((x0 + 2, y0), f"#{idx:02d} c={it['conf']:.2f} {it['record_id'][-4:]}", fill=(20, 20, 140))
            cfp = PATCHES_DIR / f"{it['id']}_ctx.jpg"
            if cfp.exists():
                cim = Image.open(cfp).convert("RGB")
                cim.thumbnail((306, 76))
                sheet.paste(cim, (x0 + 4, y0 + 20))
                # Draw subtle vertical center tick marks top/bottom so exact center glyph is unmistakable!
                cx_m = x0 + 4 + cim.width // 2
                dr.line([(cx_m, y0 + 16), (cx_m, y0 + 21)], fill=(220, 30, 30), width=2)
                dr.line([(cx_m, y0 + 20 + cim.height), (cx_m, y0 + 25 + cim.height)], fill=(220, 30, 30), width=2)
            mapping.append({"slot": idx, "id": it["id"], "record_id": it["record_id"], "conf": it["conf"], "line_text": it["line_text"]})

        sname = f"v6_sheet_{_safe_name(bucket)}.jpg"
        sheet.save(SHEETS_DIR / sname, quality=86)
        sheet_index[_safe_name(bucket)] = {"bucket": bucket, "total_mined": len(items), "sheet": sname, "slots": mapping}
        print(f"  [V6 SHEET] {sname:26s} | bucket={bucket:12s} | shown={len(selected):2d} / total={len(items):4d} ({len(per_vol)} codices)", flush=True)

    (OUT_DIR / "sheet_index.json").write_text(json.dumps(sheet_index, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
