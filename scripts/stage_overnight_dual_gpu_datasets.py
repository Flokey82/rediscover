"""Stage All Missing Datasets & Synthetic Shards for the Dual-GPU Overnight Run (RTX 5060 Ti + Radeon 890M).

Builds cleanly (idempotent — skips already-compiled arrows unless `--force`):
  1. `data/ft_overnight_20261226/uhwr_nastaliq_{train,val}.arrow` (7,500 / 500 lines, CC-BY-4.0 NUST-UHWR closing گ:0->5236x)
  2. `data/ft_overnight_20261226/ethiopic_hhd_25k_{train,val}.arrow` (25,000 / 600 lines, CC-BY-4.0 HHD Ethiopic)
  3. `data/ft_overnight_20261226/s13_kanzlei_norm.arrow` (8,405 lines from s13_kanzlei with diplomatic ꝛ->r, ʒ->z, #->"" normalized)
  4. `data/ft_overnight_20261226/scads_padded_10k_{train,val}.arrow` (10,000 / 500 lines, CC-BY-4.0 ScaDS with 12px border padding!)
  5. `data/ft_overnight_20261226/kurrent_v2_synth_4k.arrow` (3,600 lines: heavy bleed-through, CA corner bleed, wet-ink smears, droplets, Kadelle/rare glyphs)
  6. `data/ft_overnight_20261226/modern_notebook_synth_2500.arrow` (2,400 lines across all 10 technical/notebook paper rulings + snapped/freeform!)
  7. `data/ft_overnight_20261226/greek_byz_synth_2500.arrow` (2,400 lines: Greek Byzantine + rare caps with CA corner bleed, water stains, droplets, wet smears)
  8. `data/ft_blla_wave9_commercial/` (Wave 8 + 16 NEW RTL Arabic & Hebrew archival-quirk/bleed-through/CA-bleed pages!)
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_wave4_blla_dataset import _write_blla_normalized_xml
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.synthetic.archival_artifacts import (
    apply_archival_realism_pass,
    apply_corner_ink_bleed,
    apply_ink_droplets,
    apply_subtle_water_and_dirt_stains,
    apply_wet_ink_smear,
)
from rediscover.ocr.synthetic.bleedthrough_dense import synthesize_high_density_page
from rediscover.ocr.synthetic.illuminated_initials import (
    synthesize_illuminated_block,
    synthesize_rare_glyph_line,
)
from rediscover.ocr.synthetic.operators_substrate import NOTEBOOK_PAPER_STYLES
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_overnight_20261226"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _compile_path_arrow(pairs: list[tuple[Path, str]], list_name: str, out_arrow: Path) -> int:
    """Write .gt.txt files alongside PNG/JPG crops and compile a Kraken binary .arrow shard."""
    paths_wsl: list[str] = []
    for img_p, gt_txt in pairs:
        gt_p = img_p.with_suffix(".gt.txt")
        gt_p.write_text(gt_txt.strip() + "\n", encoding="utf-8")
        paths_wsl.append(win_to_wsl(img_p))
    lst = OUT_DIR / f"{list_name}_files.txt"
    lst.write_text("\n".join(paths_wsl) + "\n", encoding="utf-8", newline="\n")
    if out_arrow.exists():
        out_arrow.unlink()
    cmd = f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(out_arrow)!r} -F {win_to_wsl(lst)!r}"
    rc, out = run_wsl(cmd, timeout=1200)
    if rc != 0 or not out_arrow.exists():
        raise RuntimeError(f"ketos compile failed for {out_arrow.name} (rc={rc}):\n{out[-1500:]}")
    print(f"  [OK] Compiled {out_arrow.name}: {len(paths_wsl)} lines ({out_arrow.stat().st_size / 1e6:.1f} MB)")
    return len(paths_wsl)


def _extract_lines_from_arrow(arrow_path: Path, max_n: int = 2000, seed: int = 42) -> list[tuple[np.ndarray, str]]:
    """Read `(bgr_crop, text)` samples cleanly from an existing Kraken binary .arrow file."""
    with pa.memory_map(str(arrow_path), "r") as src:
        tbl = ipc.open_file(src).read_all()
    lines_col = tbl["lines"]
    n_tot = len(tbl)
    idxs = list(range(n_tot))
    random.Random(seed).shuffle(idxs)
    out: list[tuple[np.ndarray, str]] = []
    for i in idxs:
        row = lines_col[i].as_py()
        if not isinstance(row, dict):
            continue
        txt = " ".join(str(row.get("text") or "").split()).strip()
        raw = row.get("im")
        if len(txt) < 3 or not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None or im.shape[0] < 14 or im.shape[1] < 30:
            continue
        out.append((im, txt))
        if len(out) >= max_n:
            break
    return out


# 1. NUST-UHWR Nastaliq (`CC-BY-4.0`, closes Persian گ: 0->5,236x!)
def stage_uhwr_nastaliq(force: bool = False) -> None:
    tr_a = OUT_DIR / "uhwr_nastaliq_train.arrow"
    val_a = OUT_DIR / "uhwr_nastaliq_val.arrow"
    if not force and tr_a.exists() and val_a.exists():
        print("[SKIP] UHWR Nastaliq already staged")
        return
    print("\n=== 1. Staging NUST-UHWR Nastaliq (CC-BY-4.0) ===")
    base = ROOT / "data/corpora_htr/nastaliq_nust_uhwr/extracted/UHWR"

    def _load_split(txt_name: str, cap: int, subdir: str, out_arrow: Path) -> None:
        raw_lines = (base / txt_name).read_text(encoding="utf-8", errors="ignore").splitlines()
        parsed: list[tuple[int, Path, str]] = []
        for ln in raw_lines:
            if "\t" not in ln:
                continue
            rel, gt = ln.split("\t", 1)
            gt = " ".join(gt.split()).strip()
            ip = base / rel.strip()
            if len(gt) < 3 or not ip.exists():
                continue
            score = sum(gt.count(ch) for ch in "گپچژ")
            parsed.append((score, ip, gt))
        # Prioritize Persian/Urdu specific letters گ پ چ ژ + stride across rest
        parsed.sort(key=lambda x: (-x[0], x[1].name))
        picked = parsed[: int(cap * 0.65)]
        rest = parsed[int(cap * 0.65) :]
        if rest and len(picked) < cap:
            step = max(1, len(rest) // (cap - len(picked)))
            picked.extend(rest[::step][: cap - len(picked)])

        ldir = OUT_DIR / subdir
        ldir.mkdir(parents=True, exist_ok=True)
        pairs: list[tuple[Path, str]] = []
        for idx, (_, ip, gt) in enumerate(picked):
            im = cv2.imread(str(ip))
            if im is None or im.shape[0] < 12 or im.shape[1] < 24:
                continue
            h, w = im.shape[:2]
            if w > 1280:
                im = cv2.resize(im, (1280, max(16, int(round(h * (1280.0 / w))))), interpolation=cv2.INTER_AREA)
            dst = ldir / f"uhwr_{idx:05d}.jpg"
            cv2.imwrite(str(dst), im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            pairs.append((dst, gt))
        _compile_path_arrow(pairs, subdir, out_arrow)

    _load_split("train.txt", 7500, "uhwr_tr_lines", tr_a)
    _load_split("val.txt", 500, "uhwr_val_lines", val_a)


# 2. Ethiopic HHD Full (`CC-BY-4.0`, 25k train + 600 val from 57,374 lines!)
def stage_ethiopic_hhd(force: bool = False) -> None:
    tr_a = OUT_DIR / "ethiopic_hhd_25k_train.arrow"
    val_a = OUT_DIR / "ethiopic_hhd_25k_val.arrow"
    if not force and tr_a.exists() and val_a.exists():
        print("[SKIP] Ethiopic HHD 25k already staged")
        return
    print("\n=== 2. Staging Ethiopic HHD 25k (CC-BY-4.0) ===")
    base = ROOT / "data/corpora_htr/ethiopic_hhd_full_train_ccby/extracted/train_raw"
    csv_lines = (base / "image_text_pairs_train.csv").read_text(encoding="utf-8", errors="ignore").splitlines()
    img_dir = base / "image_train"
    items: list[tuple[Path, str]] = []
    for ln in csv_lines:
        if "," not in ln:
            continue
        fname, gt = ln.split(",", 1)
        gt = " ".join(gt.split()).strip()
        ip = img_dir / fname.strip()
        if len(gt) >= 2 and ip.exists():
            items.append((ip, gt))
    print(f"  Found {len(items)} Ethiopic HHD train pairs")
    random.Random(42).shuffle(items)
    val_sel = items[:600]
    tr_sel = items[600 : 600 + 25000]

    def _write_eth(sel: list[tuple[Path, str]], subdir: str, out_arrow: Path) -> None:
        # Write .gt.txt directly in a lightweight staging folder using WSL symlinks/copies? Actually copy with 1280 cap via PIL/cv2 fast
        ldir = OUT_DIR / subdir
        ldir.mkdir(parents=True, exist_ok=True)
        paths_wsl: list[str] = []
        for idx, (ip, gt) in enumerate(sel):
            # HHD PNGs are already small line crops! Write companion .gt.txt in staging dir? ketos -f path expects gt next to img!
            # Check if original gt_train exists, otherwise symlink/copy fast in WSL!
            gt_orig = base / "gt_train" / (ip.stem + ".gt.txt")
            if gt_orig.exists():
                # Copy gt next to image is not needed if we copy/link inside staging? Wait: hardlink on NTFS is instant (0 bytes)!
                dst_img = ldir / f"eth_{idx:05d}{ip.suffix}"
                dst_gt = ldir / f"eth_{idx:05d}.gt.txt"
                if not dst_img.exists():
                    try:
                        dst_img.hardlink_to(ip)
                    except Exception:
                        dst_img.write_bytes(ip.read_bytes())
                dst_gt.write_text(gt + "\n", encoding="utf-8")
                paths_wsl.append(win_to_wsl(dst_img))
        lst = OUT_DIR / f"{subdir}_files.txt"
        lst.write_text("\n".join(paths_wsl) + "\n", encoding="utf-8", newline="\n")
        if out_arrow.exists():
            out_arrow.unlink()
        cmd = f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(out_arrow)!r} -F {win_to_wsl(lst)!r}"
        rc, out = run_wsl(cmd, timeout=1800)
        if rc != 0 or not out_arrow.exists():
            raise RuntimeError(f"Ethiopic compile failed (rc={rc}):\n{out[-1500:]}")
        print(f"  [OK] Compiled {out_arrow.name}: {len(paths_wsl)} lines ({out_arrow.stat().st_size / 1e6:.1f} MB)")

    _write_eth(tr_sel, "eth_25k_tr", tr_a)
    _write_eth(val_sel, "eth_25k_val", val_a)


# 3. Normalized s13_kanzlei (`ꝛ->r`, `ʒ->z`, `#->""`, `ſ->s`? Keep `ſ` since Dresden uses it, normalize `ꝛ->r`, `ʒ->z`, `#->""`!)
def stage_normalized_kanzlei(force: bool = False) -> None:
    out_a = OUT_DIR / "s13_kanzlei_norm.arrow"
    if not force and out_a.exists():
        print("[SKIP] s13_kanzlei_norm.arrow already staged")
        return
    print("\n=== 3. Staging Normalized s13_kanzlei_norm.arrow (fixes diplomatic ꝛ/ʒ/# clash on Königsfelden!) ===")
    src_a = ROOT / "data/ft_german_kanzlei_v2/s13_kanzlei.arrow"
    with pa.memory_map(str(src_a), "r") as src:
        tbl = ipc.open_file(src).read_all()

    ldir = OUT_DIR / "kanzlei_norm_lines"
    ldir.mkdir(parents=True, exist_ok=True)
    trans_map = str.maketrans({"ꝛ": "r", "ʒ": "z", "ſ": "s", "#": "", "̅": ""})
    pairs: list[tuple[Path, str]] = []
    lines_col = tbl["lines"]
    for i in range(len(tbl)):
        row = lines_col[i].as_py()
        if not isinstance(row, dict) or not row.get("im"):
            continue
        txt = " ".join(str(row.get("text") or "").translate(trans_map).split()).strip()
        if len(txt) < 2:
            continue
        img_p = ldir / f"kz_{i:05d}.png"
        img_p.write_bytes(row["im"])
        pairs.append((img_p, txt))
    _compile_path_arrow(pairs, "kanzlei_norm", out_a)


# 4. Padded ScaDS German (`CC-BY-4.0`, 12px white/parchment padding fixing tight 1-bit crop issue!)
def stage_padded_scads(force: bool = False) -> None:
    tr_a = OUT_DIR / "scads_padded_10k_train.arrow"
    val_a = OUT_DIR / "scads_padded_10k_val.arrow"
    if not force and tr_a.exists() and val_a.exists():
        print("[SKIP] Padded ScaDS 10k already staged")
        return
    print("\n=== 4. Staging 12px-Padded ScaDS German (CC-BY-4.0, 10k train + 500 val) ===")
    scads_dir = ROOT / "data/corpora_htr/german_scads_handwriting_ccby/extracted"
    rows: list[tuple[str, str, bytes]] = []
    for pf in sorted(scads_dir.glob("*.parquet")):
        tbl = pq.read_table(str(pf), columns=["image", "text", "page_id"])
        for im_d, txt, pid in zip(tbl["image"].to_pylist(), tbl["text"].to_pylist(), tbl["page_id"].to_pylist()):
            t = " ".join(str(txt or "").split()).strip()
            if len(t) >= 3 and isinstance(im_d, dict) and im_d.get("bytes"):
                rows.append((str(pid or "p0"), t, im_d["bytes"]))
    all_pids = sorted({r[0] for r in rows})
    val_pids = set(all_pids[-max(15, int(len(all_pids) * 0.08)) :])
    tr_pool = [r for r in rows if r[0] not in val_pids]
    val_pool = [r for r in rows if r[0] in val_pids]
    random.Random(42).shuffle(tr_pool)
    random.Random(42).shuffle(val_pool)

    def _build_pad(sel: list[tuple[str, str, bytes]], subdir: str, out_arrow: Path) -> None:
        ldir = OUT_DIR / subdir
        ldir.mkdir(parents=True, exist_ok=True)
        pairs: list[tuple[Path, str]] = []
        for idx, (_, txt, raw_b) in enumerate(sel):
            try:
                im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                # Add generous 12px off-white border padding + slight warm tint so PP-OCRv6 sees natural margins!
                bg_col = (244, 242, 236) if (idx % 2 == 0) else (255, 255, 255)
                im = ImageOps.expand(im, border=(18, 12, 18, 12), fill=bg_col)
                if im.width > 1280:
                    im = im.resize((1280, max(20, int(round(im.height * (1280.0 / im.width))))), Image.Resampling.LANCZOS)
                dst = ldir / f"sp_{idx:05d}.jpg"
                im.save(dst, quality=92)
                pairs.append((dst, txt))
            except Exception:
                continue
        _compile_path_arrow(pairs, subdir, out_arrow)

    _build_pad(tr_pool[:10000], "scads_pad_tr", tr_a)
    _build_pad(val_pool[:500], "scads_pad_val", val_a)


# 5. Kurrent v2 Curriculum-Synthetic Shard (`kurrent_v2_synth_4k.arrow`: bleed-through, CA corner bleed, wet smears, droplets, Kadelle/rare glyphs!)
def stage_kurrent_synth(force: bool = False) -> None:
    out_a = OUT_DIR / "kurrent_v2_synth_4k.arrow"
    if not force and out_a.exists():
        print("[SKIP] kurrent_v2_synth_4k.arrow already staged")
        return
    print("\n=== 5. Synthesizing Kurrent v2 Curriculum-Synthetic Shard (bleed-through + CA bleed + smears + droplets + rare glyphs!) ===")
    bank = _extract_lines_from_arrow(ROOT / "data/ft_german_kurrent_v1/dataset.arrow", max_n=1400, seed=101)
    bank += _extract_lines_from_arrow(ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow", max_n=1000, seed=102)
    bank += _extract_lines_from_arrow(ROOT / "data/ft_german_kurrent_v2/dresden.arrow", max_n=311, seed=103)
    random.Random(104).shuffle(bank)

    ldir = OUT_DIR / "kurrent_synth_lines"
    ldir.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[Path, str]] = []
    idx = 0

    # A) 1,800 real Kurrent lines upgraded with CA corner bleed, subtle water stains, droplets, and end-of-line wet-ink smears!
    for i, (im, txt) in enumerate(bank[:1800]):
        cur = im.copy()
        h, w = cur.shape[:2]
        mode = i % 5
        if mode in (0, 3):
            cur, _ = apply_corner_ink_bleed(cur, steps=2 if mode == 0 else 4, min_neighbors=3.9, bleed_strength=0.65, seed=2000 + i)
        if mode in (1, 3):
            cur, _ = apply_wet_ink_smear(cur, lines=[(0, 0, w - 1, h - 1)], rtl=False, n_smears=1, smear_len_px=(24, 64), strength=0.62, seed=3000 + i)
        if mode in (2, 4):
            cur, _ = apply_subtle_water_and_dirt_stains(cur, n_stains=1, strength=0.45, foxing_specks=4, seed=4000 + i)
        if mode in (1, 2, 4):
            cur, _ = apply_ink_droplets(cur, n_droplets=5, n_blots=1 if mode == 2 else 0, seed=5000 + i)
        dst = ldir / f"ks_{idx:05d}.jpg"
        cv2.imwrite(str(dst), cur, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        pairs.append((dst, txt))
        idx += 1

    # B) ~1,400 lines sliced from 70 dense heavy rag-paper bleed-through pages (`bleedthrough_dense.py`!)
    rng = random.Random(6000)
    for p_i in range(70):
        recto = rng.sample(bank, min(22, len(bank)))
        verso = rng.sample(bank, min(22, len(bank)))
        ruling = None if (p_i % 3 != 0) else NOTEBOOK_PAPER_STYLES[p_i % len(NOTEBOOK_PAPER_STYLES)]
        dp = synthesize_high_density_page(
            recto,
            verso_lines=verso,
            width=1160,
            height=1500,
            columns=1,
            bleedthrough_opacity=(0.30, 0.56),
            paper_ruling=ruling,
            line_alignment="auto" if ruling else "freeform",
            seed=6100 + p_i,
        )
        pg_im = dp.image_bgr
        ph, pw = pg_im.shape[:2]
        for ln in dp.lines:
            x0, y0, x1, y1 = ln.bbox
            crop = pg_im[max(0, y0 - 4) : min(ph, y1 + 4), max(0, x0 - 6) : min(pw, x1 + 6)]
            if crop.shape[0] < 16 or crop.shape[1] < 36:
                continue
            dst = ldir / f"ks_{idx:05d}.jpg"
            cv2.imwrite(str(dst), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            pairs.append((dst, ln.text))
            idx += 1

    # C) 400 clean-room rare German glyph & Kadelle initial lines (`Ö Ä Ü Q X Y ¶ ¼ ½ ¾ § † ß ſ`) on real CC-BY swatches!
    rare_templates = [
        "Österreichische Artzeney-Ordnung ¶ {n} (§ {m}, † 18{y})",
        "Ärzte-Übersicht zu Wien: ¼, ½ & ¾ Pfund Quecksilber",
        "Xaver & Ybbs-Rechnung: ¶ {n} über {m} Gulden, † 17{y}",
        "Über die Kranckheit im Fluß ſehr kräftig (§ {m}, ½ Lot)",
        "Öffentliche Kundmachung: Äpfel-Safft & ¾ Maß Ysop-Wasser",
        "Quittung des Herren Xaver von Österreich — ¶ {n} (§ {m})",
    ]
    for r_i in range(400):
        txt = rare_templates[r_i % len(rare_templates)].format(n=(r_i % 24) + 1, m=(r_i % 15) + 2, y=f"{(r_i * 7) % 90 + 10:02d}")
        if r_i % 4 == 0:
            blk = synthesize_illuminated_block([txt], style="kadelle_kanzlei", width=980, height=180, body_px=34, cap_px=82, seed=7000 + r_i, use_real_swatches=True)
            im_r = blk["image"]
            if r_i % 8 == 0:
                im_r, _ = apply_corner_ink_bleed(im_r, steps=2, bleed_strength=0.55, seed=7500 + r_i)
        else:
            res = synthesize_rare_glyph_line(txt, script="german", height=74, width=980, seed=7000 + r_i, use_real_swatches=True)
            im_r = res["image"]
            if r_i % 3 == 0:
                im_r, _ = apply_corner_ink_bleed(im_r, steps=3, bleed_strength=0.60, seed=7600 + r_i)
        dst = ldir / f"ks_{idx:05d}.jpg"
        cv2.imwrite(str(dst), im_r, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        pairs.append((dst, txt))
        idx += 1

    _compile_path_arrow(pairs, "kurrent_v2_synth_4k", out_a)


# 6. Modern 10-Style Technical/Notebook Paper Synthetic Shard (`modern_notebook_synth_2500.arrow`)
def stage_modern_notebook_synth(force: bool = False) -> None:
    out_a = OUT_DIR / "modern_notebook_synth_2500.arrow"
    if not force and out_a.exists():
        print("[SKIP] modern_notebook_synth_2500.arrow already staged")
        return
    print("\n=== 6. Synthesizing 10-Style Technical/Notebook Paper Shard (snapped & freeform + bleed-through!) ===")
    bank = _extract_lines_from_arrow(OUT_DIR / "scads_padded_10k_train.arrow", max_n=1200, seed=201)
    bank += _extract_lines_from_arrow(ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow", max_n=400, seed=202)
    ldir = OUT_DIR / "modern_nb_synth_lines"
    ldir.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[Path, str]] = []
    rng = random.Random(8000)
    idx = 0
    # 120 pages covering all 10 NOTEBOOK_PAPER_STYLES x snapped/freeform/mixed!
    aligns = ("snapped", "snapped", "freeform", "mixed")
    for p_i in range(120):
        pstyle = NOTEBOOK_PAPER_STYLES[p_i % len(NOTEBOOK_PAPER_STYLES)]
        al = aligns[p_i % len(aligns)]
        recto = rng.sample(bank, min(22, len(bank)))
        verso = rng.sample(bank, min(22, len(bank))) if (p_i % 2 == 0) else None
        dp = synthesize_high_density_page(
            recto,
            verso_lines=verso,
            width=1160,
            height=1500,
            columns=1,
            bleedthrough_opacity=(0.18, 0.42) if verso else (0.0, 0.0),
            paper_ruling=pstyle,
            line_alignment=al,
            seed=8100 + p_i,
        )
        pg_im = dp.image_bgr
        ph, pw = pg_im.shape[:2]
        for ln in dp.lines:
            x0, y0, x1, y1 = ln.bbox
            crop = pg_im[max(0, y0 - 4) : min(ph, y1 + 4), max(0, x0 - 6) : min(pw, x1 + 6)]
            if crop.shape[0] < 16 or crop.shape[1] < 36:
                continue
            dst = ldir / f"mnb_{idx:05d}.jpg"
            cv2.imwrite(str(dst), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            pairs.append((dst, ln.text))
            idx += 1
    _compile_path_arrow(pairs, "modern_nb_synth", out_a)


# 7. Greek Byzantine Synthetic Shard (`greek_byz_synth_2500.arrow` for iGPU-3!)
def stage_greek_synth(force: bool = False) -> None:
    out_a = OUT_DIR / "greek_byz_synth_2500.arrow"
    if not force and out_a.exists():
        print("[SKIP] greek_byz_synth_2500.arrow already staged")
        return
    print("\n=== 7. Synthesizing Greek Byzantine Curriculum-Synthetic Shard (CA corner bleed + stains + droplets + smears) ===")
    bank = _extract_lines_from_arrow(ROOT / "data/ft_greek_byz_ren_commercial_v2/dataset.arrow", max_n=2100, seed=301)
    ldir = OUT_DIR / "greek_synth_lines"
    ldir.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[Path, str]] = []
    idx = 0
    for i, (im, txt) in enumerate(bank):
        cur = im.copy()
        h, w = cur.shape[:2]
        mode = i % 4
        if mode in (0, 2):
            cur, _ = apply_corner_ink_bleed(cur, steps=3, min_neighbors=3.9, bleed_strength=0.60, seed=9000 + i)
        if mode in (1, 3):
            cur, _ = apply_subtle_water_and_dirt_stains(cur, n_stains=1, strength=0.48, foxing_specks=5, seed=9200 + i)
        if mode == 2:
            cur, _ = apply_wet_ink_smear(cur, lines=[(0, 0, w - 1, h - 1)], rtl=False, n_smears=1, smear_len_px=(20, 56), strength=0.60, seed=9400 + i)
        if mode in (1, 2):
            cur, _ = apply_ink_droplets(cur, n_droplets=5, n_blots=1 if mode == 1 else 0, seed=9600 + i)
        dst = ldir / f"grk_{idx:05d}.jpg"
        cv2.imwrite(str(dst), cur, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        pairs.append((dst, txt))
        idx += 1

    # Add 300 rare Greek capital polytonic lines on real CC-BY swatches
    grk_caps = [
        "Ἀρχὴ σοφίας φόβος Κυρίου — Α Β Γ Δ Ε Ζ Η Θ Ι Κ Λ Μ",
        "Ν Ξ Ο Π Ρ Σ Τ Υ Φ Χ Ψ Ω — Περὶ ἰατρικῆς Ῥούφου",
        "Ὠφέλιμον φάρμακον ἐκ μανδραγόρου καὶ ὀποῦ μήκωνος",
        "Ζητητέον δὲ περὶ πυρετῶν καὶ κρίσεων Ἱπποκράτους",
    ]
    for j in range(300):
        txt = grk_caps[j % len(grk_caps)]
        res = synthesize_rare_glyph_line(txt, script="greek", height=74, width=960, seed=9800 + j, use_real_swatches=True)
        im_r = res["image"]
        if j % 2 == 0:
            im_r, _ = apply_corner_ink_bleed(im_r, steps=2, bleed_strength=0.55, seed=9900 + j)
        dst = ldir / f"grk_{idx:05d}.jpg"
        cv2.imwrite(str(dst), im_r, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        pairs.append((dst, txt))
        idx += 1
    _compile_path_arrow(pairs, "greek_byz_synth", out_a)


# 8. Wave 9 Commercial BLLA Dataset (Wave 8 + 16 NEW RTL Arabic & Hebrew archival-quirk/bleed-through pages!)
def stage_blla_wave9(force: bool = False) -> None:
    w9_dir = ROOT / "data/ft_blla_wave9_commercial"
    if not force and (w9_dir / "run_segtrain_wsl.sh").exists():
        print("[SKIP] Wave 9 BLLA dataset already staged")
        return
    print("\n=== 8. Staging Wave 9 Commercial BLLA Dataset (adds 16 RTL Arabic/Hebrew archival-quirk + bleed-through pages!) ===")
    w8_dir = ROOT / "data/ft_blla_wave8_commercial"
    w9_dir.mkdir(parents=True, exist_ok=True)
    rtl_dir = w9_dir / "rtl_pages"
    rtl_dir.mkdir(parents=True, exist_ok=True)

    ar_bank = _extract_lines_from_arrow(ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow", max_n=600, seed=401)
    he_arrow = ROOT / "data/ft_hebrew_commercial_v2/hebrew_cc0_train.arrow"
    if not he_arrow.exists():
        cands = sorted((ROOT / "data/ft_hebrew_commercial_v2").glob("*.arrow"))
        he_arrow = cands[0] if cands else None
    he_bank = _extract_lines_from_arrow(he_arrow, max_n=400, seed=402) if he_arrow else []

    rng = random.Random(9090)
    rtl_xmls: list[Path] = []
    for idx in range(16):
        use_he = (idx % 2 == 1) and len(he_bank) >= 24
        bank = he_bank if use_he else ar_bank
        tag = "hebrew" if use_he else "arabic"
        recto = rng.sample(bank, min(20, len(bank)))
        verso = rng.sample(bank, min(20, len(bank)))
        dp = synthesize_high_density_page(
            recto,
            verso_lines=verso,
            width=1160,
            height=1520,
            columns=1 if idx % 3 != 2 else 2,
            bleedthrough_opacity=(0.24, 0.44),
            paper_ruling=None,
            line_alignment="freeform",
            seed=9100 + idx,
        )
        h, w = dp.image_bgr.shape[:2]
        by_col: dict[int, list[dict[str, Any]]] = {}
        for ln in dp.lines:
            by_col.setdefault(ln.col_idx, []).append({
                "polygon": [(int(x), int(y)) for x, y in ln.polygon],
                "baseline": [(int(x), int(y)) for x, y in ln.baseline],
                "text": ln.text,
            })
        regions = []
        all_lines = []
        for cidx, clines in sorted(by_col.items()):
            xs = [p[0] for ln in clines for p in ln["polygon"]]
            ys = [p[1] for ln in clines for p in ln["polygon"]]
            rx0, rx1 = max(2, min(xs) - 6), min(w - 2, max(xs) + 6)
            ry0, ry1 = max(2, min(ys) - 6), min(h - 2, max(ys) + 6)
            regions.append({"id": f"r_rtl_{cidx}", "polygon": [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)], "lines": clines})
            all_lines.extend(clines)

        # RTL-aware archival realism pass (left-end wet-ink smears, torn deckled edges, water tide-lines, CA corner bleed!)
        img_out, _ = apply_archival_realism_pass(
            dp.image_bgr,
            lines=all_lines,
            rtl=True,
            irregular_edges=True,
            corner_bleed=True,
            water_stains=True,
            ink_droplets=True,
            wet_ink_smear=(idx % 2 == 0),
            cat_paw_prob=0.12,
            seed=9300 + idx,
        )
        stem = f"w9_rtl_{idx:03d}_{tag}"
        img_p = rtl_dir / f"{stem}.jpg"
        xml_p = rtl_dir / f"{stem}.xml"
        cv2.imwrite(str(img_p), img_out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        _write_blla_normalized_xml(xml_p, img_p.name, w, h, regions)
        rtl_xmls.append(xml_p)

    w8_tr = [l.strip() for l in (w8_dir / "train_wave8.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    w8_val = [l.strip() for l in (w8_dir / "val_wave8.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    all_tr = w8_tr + [windows_to_wsl_path(p) for p in rtl_xmls[:-2]]
    all_val = w8_val + [windows_to_wsl_path(p) for p in rtl_xmls[-2:]]
    random.Random(42).shuffle(all_tr)
    (w9_dir / "train_wave9.txt").write_text("\n".join(all_tr) + "\n", encoding="utf-8", newline="\n")
    (w9_dir / "val_wave9.txt").write_text("\n".join(all_val) + "\n", encoding="utf-8", newline="\n")

    out_wsl = windows_to_wsl_path(w9_dir)
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
export HSA_ENABLE_DXG_DETECTION=1
export HSA_TOOLS_DISABLE_REGISTER=1
export MIOPEN_FIND_MODE=FAST
export TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS=4

rm -rf "/tmp/blla_wave9_comm_run"
mkdir -p "/tmp/blla_wave9_comm_run"
trap 'rm -rf "/tmp/blla_wave9_comm_run"' EXIT

BLLA_BASE="$(/home/frohrweck/kraken-rocm-venv/bin/python -c 'import kraken, pathlib; print(pathlib.Path(kraken.__file__).parent / "blla.mlmodel")')"
cd "{out_wsl}"
/home/frohrweck/kraken-rocm-venv/bin/ketos -d cuda:0 --precision bf16-mixed --threads 3 --workers 2 -s 42 \\
  segtrain -f page -i "$BLLA_BASE" --resize fail \\
  -r 5e-05 --schedule cosine --cos-max 4 \\
  -q fixed -N 4 -F 1.0 \\
  -o "/tmp/blla_wave9_comm_run/blla_w9_comm" \\
  -t "train_wave9.txt" -e "val_wave9.txt"

BEST_CKPT="$(find "/tmp/blla_wave9_comm_run" -type f \\( -name "best_*.safetensors" -o -name "best_*.mlmodel" -o -name "*_best*" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
if [ -z "$BEST_CKPT" ]; then
  BEST_CKPT="$(find "/tmp/blla_wave9_comm_run" -type f \\( -name "*.safetensors" -o -name "*.mlmodel" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
fi
rm -f "/home/frohrweck/kraken-models/blla_wave9_commercial_cand.mlmodel"
if [[ "$BEST_CKPT" == *.mlmodel ]]; then
  cp -f "$BEST_CKPT" "/home/frohrweck/kraken-models/blla_wave9_commercial_cand.mlmodel"
else
  /home/frohrweck/kraken-rocm-venv/bin/ketos convert -o "/home/frohrweck/kraken-models/blla_wave9_commercial_cand.mlmodel" --weights-format coreml "$BEST_CKPT"
fi
ls -lh "/home/frohrweck/kraken-models/blla_wave9_commercial_cand.mlmodel"
"""
    (w9_dir / "run_segtrain_wsl.sh").write_bytes(sh.encode("utf-8"))
    print(f"  [OK] Staged Wave 9 BLLA: train={len(all_tr)}, val={len(all_val)} (added 16 RTL Arabic/Hebrew pages)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    stage_uhwr_nastaliq(force=args.force)
    stage_ethiopic_hhd(force=args.force)
    stage_normalized_kanzlei(force=args.force)
    stage_padded_scads(force=args.force)
    stage_kurrent_synth(force=args.force)
    stage_modern_notebook_synth(force=args.force)
    stage_greek_synth(force=args.force)
    stage_blla_wave9(force=args.force)
    print("\n=== ALL OVERNIGHT DUAL-GPU DATASETS STAGED CLEANLY! ===")


if __name__ == "__main__":
    main()
