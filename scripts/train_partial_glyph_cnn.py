"""Phase 5.3b Orchestrator: Harvest Multi-Script Gold Glyph Crops & Train Masked-Glyph ONNX CNN.

Harvests ~25,000+ clean `32x32` character crops from human-transcribed ALTO-XML lines across
Hebrew, Latin, Greek, Arabic, Syriac, and German (strictly excluding ALL eval packs AND the
Phase 5.3 benchmark folios `dent_lat_csg_751_p040` and `dent_med_pgp_15970`!), trains our
~1.1 MB `MaskedGlyphNet` in WSL2 on 4 gentle CPU threads, and runs a strict held-out A/B
same-scroll torn-glyph benchmark comparing Baseline (NCC+Sobel) vs Phase 5.3b (ONNX Fusion).

Usage:
  python -m scripts.train_partial_glyph_cnn --prep
  python -m scripts.train_partial_glyph_cnn --train --wsl-threads 4
  python -m scripts.train_partial_glyph_cnn --eval
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.core.hangman import char_relative_width
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.layout import compute_ink_darkness
from rediscover.ocr.partial_glyph import _normalize_glyph_patch
from rediscover.ocr.script_router import read_image_unicode

_STRIP_RE = re.compile(r"[\u0591-\u05C7\u064B-\u065F\u0670\u0640\u0700-\u070F\u0730-\u074A\u0300-\u036F.,;:!?\"'()\[\]{}«»·•܀܁܂܃܄܅܆܇܈܉]")


def _slice_line_to_glyphs(
    ink: np.ndarray,
    bbox: tuple[int, int, int, int],
    text: str,
    *,
    rtl: bool,
) -> list[tuple[str, np.ndarray]]:
    """Slice a uniform-height line box into normalized 32x32 character ink crops via valley-snapped cuts."""
    H, W = ink.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if (x1 - x0) < 16 or (y1 - y0) < 10:
        return []

    raw = re.sub(r"\s+", " ", (text or "").strip())
    if len(raw) < 3:
        return []
    # Preserve single spaces in proportional width allocation so words line up cleanly, then skip space crops!
    chars = list(raw)
    weights = [0.65 if ch == " " else char_relative_width(ch) for ch in chars]
    w_sum = sum(weights) or 1.0
    total_w = float(x1 - x0)
    vis_order = list(reversed(list(zip(chars, weights)))) if rtl else list(zip(chars, weights))

    line_ink = ink[y0:y1, x0:x1]
    col_proj = cv2.GaussianBlur(line_ink.mean(axis=0).astype(np.float32).reshape(1, -1), (1, 5), 0).ravel()

    cuts: list[int] = [0]
    cur_x = 0.0
    for _, wt in vis_order[:-1]:
        cw = total_w * (wt / w_sum)
        cur_x += cw
        nom = int(round(cur_x))
        rad = max(1, int(round(cw * 0.25)))
        lo_c = max(cuts[-1] + 2, nom - rad)
        hi_c = min((x1 - x0) - 2, nom + rad)
        if hi_c > lo_c:
            seg = col_proj[lo_c : hi_c + 1]
            offs = np.arange(lo_c, hi_c + 1, dtype=np.float32) - nom
            pen = seg + 0.018 * ((offs / max(1.0, float(rad))) ** 2)
            snapped = lo_c + int(np.argmin(pen))
        else:
            snapped = max(cuts[-1] + 1, min((x1 - x0) - 1, nom))
        cuts.append(snapped)
    cuts.append(x1 - x0)

    out: list[tuple[str, np.ndarray]] = []
    for (ch, _), cl, cr in zip(vis_order, cuts[:-1], cuts[1:]):
        if ch == " " or not ch.isalpha():
            continue
        clean_c = _STRIP_RE.sub("", ch)
        if len(clean_c) != 1:
            continue
        cx0 = max(x0, x0 + cl - 1)
        cx1 = min(x1, x0 + cr + 1)
        if (cx1 - cx0) < 3:
            continue
        tmpl = _normalize_glyph_patch(ink[y0:y1, cx0:cx1], size=32, keep_vertical_pos=True)
        if tmpl is not None:
            out.append((clean_c, np.clip(np.round(tmpl * 255.0), 0, 255).astype(np.uint8)))
    return out


def _extract_alto_glyphs_from_page(task: dict[str, Any]) -> list[dict[str, Any]]:
    img_p = Path(task["image_path"])
    xml_p = Path(task["xml_path"])
    scroll_id = task["scroll_id"]
    script = task["script"]
    rtl = bool(task["rtl"])
    max_per_char = int(task.get("max_per_char", 18))

    bgr = read_image_unicode(img_p)
    if bgr is None or bgr.size == 0:
        return []
    try:
        rt = ET.fromstring(xml_p.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []

    ink = compute_ink_darkness(bgr)
    records: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    # Check if ALTO uses per-line Strings or per-word Strings inside TextLine
    for tl in rt.iter():
        if not tl.tag.endswith("TextLine"):
            continue
        try:
            ly0 = int(float(tl.attrib.get("VPOS", "0")))
            lh = int(float(tl.attrib.get("HEIGHT", "0")))
        except ValueError:
            ly0, lh = 0, 0
        ly1 = ly0 + lh
        strings = [el for el in tl.iter() if el.tag.endswith("String") and el.attrib.get("CONTENT")]
        if not strings:
            continue
        for st in strings:
            try:
                sx0 = int(float(st.attrib.get("HPOS", "0")))
                sy0 = int(float(st.attrib.get("VPOS", str(ly0))))
                sw = int(float(st.attrib.get("WIDTH", "0")))
                sh = int(float(st.attrib.get("HEIGHT", str(lh))))
            except ValueError:
                continue
            # Use uniform TextLine vertical span when available so ascenders/descenders stay aligned!
            use_y0 = ly0 if (lh >= sh and lh > 8) else sy0
            use_y1 = ly1 if (lh >= sh and lh > 8) else (sy0 + sh)
            if sw < 12 or (use_y1 - use_y0) < 8:
                continue
            txt = st.attrib.get("CONTENT", "")
            for ch, g_u8 in _slice_line_to_glyphs(ink, (sx0, use_y0, sx0 + sw, use_y1), txt, rtl=rtl):
                if counts[ch] >= max_per_char:
                    continue
                counts[ch] += 1
                records.append({"scroll_id": scroll_id, "script": script, "char": ch, "glyph_u8": g_u8})
    return records


def _collect_eval_stems(data_root: Path) -> set[str]:
    stems = {"dent_lat_csg_751_p040", "dent_med_pgp_15970", "15970", "csg_751_p040"}
    pdir = data_root / "eval" / "packs"
    if pdir.exists():
        for mp in pdir.glob("*/manifest.json"):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                for it in m.get("items") or []:
                    for k in ("item_id", "image_path", "shelfmark"):
                        v = str(it.get(k) or "").strip()
                        if v:
                            stems.add(Path(v).stem.lower())
            except Exception:
                continue
    return stems


def _pair_alto_corpus(
    img_root: Path,
    xml_root: Path,
    *,
    prefix: str,
    script: str,
    rtl: bool,
    excl_stems: set[str],
    max_pages: int = 24,
) -> list[dict[str, Any]]:
    if not img_root.exists() or not xml_root.exists():
        return []
    imgs_by_stem: dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
        for p in img_root.rglob(ext):
            if p.name.startswith("._") or "__MACOSX" in p.parts:
                continue
            imgs_by_stem[p.stem.lower()] = p
    pairs: list[tuple[Path, Path]] = []
    for xp in sorted(xml_root.rglob("*.xml")):
        if xp.name.startswith("._") or "__MACOSX" in xp.parts:
            continue
        st = xp.stem.lower()
        if st in excl_stems:
            continue
        ip = imgs_by_stem.get(st)
        if not ip:
            # Handle `.chocomufin.xml` or suffix mismatch
            base_st = st.split(".")[0]
            ip = imgs_by_stem.get(base_st)
        if not ip:
            continue
        # Confirm ALTO-XML quickly
        head = xp.read_text(encoding="utf-8", errors="ignore")[:400].lower()
        if "alto" not in head:
            continue
        pairs.append((ip, xp))
    if len(pairs) > max_pages:
        step = len(pairs) / float(max_pages)
        pairs = [pairs[min(len(pairs) - 1, int(i * step))] for i in range(max_pages)]
    return [
        {
            "image_path": str(ip),
            "xml_path": str(xp),
            "scroll_id": f"{prefix}_{ip.stem[:20]}",
            "script": script,
            "rtl": rtl,
            "max_per_char": 18,
        }
        for ip, xp in pairs
    ]


def prepare_glyph_dataset(data_root: Path, out_pkl: Path, workers: int = 4) -> Path:
    excl = _collect_eval_stems(data_root)
    tasks: list[dict[str, Any]] = []
    specs = [
        ("heb_biblia", data_root / "corpora_htr/hebrew_biblia_med/extracted", data_root / "corpora_htr/hebrew_biblia_med/extracted", "hebrew", True, 24),
        ("heb_genizah", data_root / "ft_genizah_v3/imgs", data_root / "ft_genizah_v3/train_alto", "hebrew", True, 24),
        ("ar_pgp", data_root / "ft_arabic_doc_v4/imgs", data_root / "ft_arabic_doc_v4/merged_pgp_alto", "arabic", True, 24),
        ("syr_stmarks", data_root / "corpora_htr/syriac_stmarks_36_12c/extracted", data_root / "corpora_htr/syriac_stmarks_36_12c/extracted", "syriac", True, 24),
        ("grk_palatine", data_root / "corpora_htr/greek_palatine_anthology_10c/extracted", data_root / "corpora_htr/greek_palatine_anthology_10c/extracted", "greek", False, 24),
        ("lat_paris", data_root / "corpora_htr/latin_paris_bible_gothic/extracted", data_root / "corpora_htr/latin_paris_bible_gothic/extracted", "latin", False, 19),
        ("lat_gwalther", data_root / "corpora_htr/em_gwalther_16c_humanist/extracted", data_root / "corpora_htr/em_gwalther_16c_humanist/extracted", "latin", False, 22),
        ("deu_ratsbuch", data_root / "corpora_htr/german_stabs_ratsbuch_16c/extracted", data_root / "corpora_htr/german_stabs_ratsbuch_16c/extracted", "german", False, 22),
        ("ita_htromance", data_root / "corpora_htr/italian_htromance_med/extracted", data_root / "corpora_htr/italian_htromance_med/extracted", "latin", False, 20),
    ]
    for pref, idir, xdir, sc, rtl, cap in specs:
        tasks.extend(_pair_alto_corpus(idir, xdir, prefix=pref, script=sc, rtl=rtl, excl_stems=excl, max_pages=cap))

    print(f"[GlyphPrep] Harvesting 32x32 gold character crops from {len(tasks)} ALTO pages ({workers} threads)...", flush=True)
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as ex:
        for res in ex.map(_extract_alto_glyphs_from_page, tasks):
            records.extend(res)

    by_sc = Counter(r["script"] for r in records)
    n_scrolls = len({r["scroll_id"] for r in records})
    print(f"[GlyphPrep] Harvested {len(records):,} glyphs across {n_scrolls} scrolls in {time.perf_counter()-t0:.1f}s | {dict(by_sc)}", flush=True)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with out_pkl.open("wb") as fh:
        pickle.dump({"records": records}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[GlyphPrep] Saved {out_pkl} ({out_pkl.stat().st_size/1e6:.1f} MB)", flush=True)
    return out_pkl


def run_ab_eval(data_root: Path, out_json: Path) -> dict[str, Any]:
    """Strict zero-leakage A/B benchmark: Baseline (NCC+Sobel) vs Phase 5.3b (Masked-Glyph ONNX Fusion)."""
    from rediscover.ocr.partial_glyph import ScrollGlyphBank, identify_partial_glyph, load_masked_glyph_encoder

    pkl_path = data_root / "models" / "partial_glyph" / "glyph_train_crops.pkl"
    assert pkl_path.exists(), f"Missing {pkl_path}"
    with pkl_path.open("rb") as fh:
        records = pickle.load(fh)["records"]

    # Reconstruct the exact scroll-disjoint validation split (seed=42, same 14% stratified by script!)
    from collections import defaultdict

    by_scroll: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    scroll_script: dict[str, str] = {}
    for rec in records:
        by_scroll[rec["scroll_id"]][rec["char"]].append(rec["glyph_u8"])
        scroll_script[rec["scroll_id"]] = rec["script"]

    rng = np.random.default_rng(42)
    by_sc_sids: dict[str, list[str]] = defaultdict(list)
    for sid, sc in sorted(scroll_script.items()):
        if sum(1 for gs in by_scroll[sid].values() if len(gs) >= 3) >= 8:
            by_sc_sids[sc].append(sid)

    val_sids: list[str] = []
    for sc, sids in sorted(by_sc_sids.items()):
        rng.shuffle(sids)
        n_val = max(1, min(4, int(round(len(sids) * 0.14))))
        val_sids.extend(sids[:n_val])

    enc = load_masked_glyph_encoder()
    assert enc is not None, "Masked-Glyph ONNX encoder not found; run --train first!"

    sides = [
        ("full", 1.0),
        ("top", 0.55),
        ("bottom", 0.55),
        ("left", 0.55),
        ("right", 0.55),
        # Phase 5.3e realistic tear shapes via the explicit `surviving_mask` path
        ("jagged_top", 0.55),
        ("jagged_bottom", 0.55),
        ("diagonal", 0.0),
    ]
    from rediscover.ocr.synthetic.glyph_masks import sample_glyph_tear_mask

    mask_rng = np.random.default_rng(777)
    agg: dict[str, dict[str, dict[str, int]]] = {
        mode: {s: {"n": 0, "t1": 0, "t3": 0, "t5": 0, "br": 0} for s, _ in sides}
        for mode in ("baseline_ncc", "phase5_3b_onnx_hybrid")
    }
    by_script_top55: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {"baseline_ncc": {"n": 0, "t1": 0, "t5": 0}, "phase5_3b_onnx_hybrid": {"n": 0, "t1": 0, "t5": 0}}
    )
    latencies_ms: dict[str, list[float]] = {"baseline_ncc": [], "phase5_3b_onnx_hybrid": []}

    for sid in sorted(val_sids):
        cmap = by_scroll[sid]
        sc = scroll_script[sid]
        chars = [c for c, gs in sorted(cmap.items()) if len(gs) >= 4]
        if len(chars) < 10:
            continue
        bank = ScrollGlyphBank(rtl=(sc in {"hebrew", "arabic", "syriac"}))
        queries: list[tuple[str, np.ndarray]] = []
        for c in chars:
            gs = cmap[c]
            mid = max(2, len(gs) // 2)
            for u8 in gs[:mid]:
                bank.templates.setdefault(c, []).append(u8.astype(np.float32) / 255.0)
                bank.total_glyphs += 1
            for u8 in gs[mid:][:3]:
                queries.append((c, u8.astype(np.float32) / 255.0))
        bank.build_prototypes()

        for side, frac in sides:
            for true_c, q_full in queries[:40]:
                surv_mask = None
                # Slice surviving portion from 32x32 inner box [2:30, 2:30]
                inner = q_full[2:30, 2:30]
                kh = max(6, int(round(28 * frac)))
                if side in ("jagged_top", "jagged_bottom", "diagonal"):
                    if side == "diagonal":
                        m_f, att, _ = sample_glyph_tear_mask(mask_rng, 32, family="diagonal")
                    else:
                        m_f, att, _ = sample_glyph_tear_mask(mask_rng, 32, family="jagged_side", side=side.split("_")[1], frac=frac)
                    q_crop = (q_full * m_f * att).astype(np.float32)
                    surv_mask = m_f
                elif side == "top":
                    q_crop = inner[:kh, :]
                elif side == "bottom":
                    q_crop = inner[28 - kh :, :]
                elif side == "left":
                    q_crop = inner[:, :kh]
                elif side == "right":
                    q_crop = inner[:, 28 - kh :]
                else:
                    q_crop = inner

                for mode, use_nn in (("baseline_ncc", False), ("phase5_3b_onnx_hybrid", True)):
                    t0 = time.perf_counter()
                    res = identify_partial_glyph(
                        q_crop,
                        bank,
                        surviving_side=side if surv_mask is None else "full",
                        keep_frac=frac if surv_mask is None else 1.0,
                        surviving_mask=surv_mask,
                        top_k=5,
                        is_ink_map=True,
                        use_neural=use_nn,
                        encoder=enc if use_nn else None,
                    )
                    latencies_ms[mode].append((time.perf_counter() - t0) * 1000.0)
                    cands = [c["char"] for c in res.get("candidates") or []]
                    st = agg[mode][side]
                    st["n"] += 1
                    if cands:
                        if cands[0] == true_c:
                            st["t1"] += 1
                        if true_c in cands[:3]:
                            st["t3"] += 1
                        if true_c in cands[:5]:
                            st["t5"] += 1
                        if true_c in (res.get("hangman_class") or ""):
                            st["br"] += 1
                    if side in {"top", "bottom", "jagged_top", "jagged_bottom"}:
                        bst = by_script_top55[sc][mode]
                        bst["n"] += 1
                        if cands and cands[0] == true_c:
                            bst["t1"] += 1
                        if cands and true_c in cands[:5]:
                            bst["t5"] += 1

    def _fmt(d: dict[str, int]) -> dict[str, Any]:
        n = max(1, d["n"])
        return {
            "n": d["n"],
            "top1": round(d["t1"] / n, 4),
            "top3": round(d["t3"] / n, 4),
            "top5": round(d["t5"] / n, 4),
            "hangman_bracket_hit": round(d["br"] / n, 4),
        }

    report = {
        "n_unseen_scrolls": len(val_sids),
        "scripts": sorted(set(scroll_script[s] for s in val_sids)),
        "mean_latency_ms": {k: round(float(np.mean(v)), 2) for k, v in latencies_ms.items()},
        "by_side": {mode: {s: _fmt(st) for s, st in smap.items()} for mode, smap in agg.items()},
        "torn55_by_script": {
            sc: {
                m: {"n": v["n"], "top1": round(v["t1"] / max(1, v["n"]), 4), "top5": round(v["t5"] / max(1, v["n"]), 4)}
                for m, v in mm.items()
            }
            for sc, mm in sorted(by_script_top55.items())
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== PHASE 5.3b STRICT UNSEEN-SCROLL A/B BENCHMARK ({len(val_sids)} unseen scrolls across {len(report['scripts'])} scripts) ===")
    for s, _ in sides:
        b = report["by_side"]["baseline_ncc"][s]
        h = report["by_side"]["phase5_3b_onnx_hybrid"][s]
        print(
            f"  [{s:6s}] Baseline Top1={b['top1']*100:5.1f}% Top5={b['top5']*100:5.1f}% Br={b['hangman_bracket_hit']*100:5.1f}%  -->  "
            f"ONNX Hybrid Top1={h['top1']*100:5.1f}% (+{(h['top1']-b['top1'])*100:4.1f}pp) "
            f"Top5={h['top5']*100:5.1f}% (+{(h['top5']-b['top5'])*100:4.1f}pp) "
            f"Br={h['hangman_bracket_hit']*100:5.1f}% (+{(h['hangman_bracket_hit']-b['hangman_bracket_hit'])*100:4.1f}pp)"
        )
    print(f"  Latency: baseline={report['mean_latency_ms']['baseline_ncc']} ms/q | ONNX hybrid={report['mean_latency_ms']['phase5_3b_onnx_hybrid']} ms/q")
    for sc, mm in report["torn55_by_script"].items():
        b, h = mm["baseline_ncc"], mm["phase5_3b_onnx_hybrid"]
        print(f"    {sc:8s} (torn 55%, n={h['n']:3d}): Baseline {b['top1']*100:4.1f}%/{b['top5']*100:4.1f}% -> ONNX Hybrid {h['top1']*100:4.1f}%/{h['top5']*100:4.1f}%")
    print(f"  Saved report -> {out_json}")
    return report


def _elastic_quill_deform(img_f32: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic medieval quill-hand elastic wobble, slant shear, and stroke-weight jitter."""
    h, w = img_f32.shape
    # 1. Mild affine slant shear + scale jitter around center
    shear = float(rng.uniform(-0.18, 0.18))
    angle = float(rng.uniform(-6.5, 6.5))
    sx = float(rng.uniform(0.88, 1.12))
    sy = float(rng.uniform(0.90, 1.10))
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    M[0, 0] *= sx
    M[1, 1] *= sy
    M[0, 1] += shear
    M[0, 2] -= shear * h * 0.5
    out = cv2.warpAffine(img_f32, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # 2. Smooth 2D elastic stroke displacement (simulates hand-drawn quill irregularities)
    dx = cv2.GaussianBlur(rng.normal(0, 1.0, (h, w)).astype(np.float32), (9, 9), 3.0) * float(rng.uniform(1.5, 4.0))
    dy = cv2.GaussianBlur(rng.normal(0, 1.0, (h, w)).astype(np.float32), (9, 9), 3.0) * float(rng.uniform(1.5, 4.0))
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(out, grid_x + dx, grid_y + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # 3. Pen nib weight variation (erode or dilate slightly)
    op = rng.random()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if op < 0.30:
        out = cv2.dilate(out, k, iterations=1) * 0.85 + out * 0.15
    elif op < 0.55:
        out = cv2.erode(out, k, iterations=1) * 0.65 + out * 0.35

    # 4. Gentle optical blur + subtle parchment noise
    if rng.random() < 0.6:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.4, 0.9)))
    out = np.clip(out + rng.normal(0, 0.025, out.shape).astype(np.float32), 0.0, 1.0)
    mx = float(out.max())
    if mx > 0.1:
        out = np.clip(out / mx, 0.0, 1.0)
    return out


def prepare_exact_glyph_dataset(out_pkl: Path, *, variants_per_char: int = 8) -> Path:
    """Render 100%-pixel-exact baseline-aligned multi-script glyphs across installed fonts + quill deformation."""
    from PIL import Image, ImageDraw, ImageFont

    font_dir = Path("C:/Windows/Fonts")
    all_ttfs = sorted(font_dir.glob("*.ttf"))
    rng = np.random.default_rng(42)

    alphabets: dict[str, str] = {
        "hebrew": "אבגדהוזחטיכלמנסעפצקרשתךםןףץ",
        "latin": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "greek": "αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
        "arabic": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
        "syriac": "ܐܒܓܕܗܘܙܚܛܝܟܠܡܢܣܥܦܨܩܪܫܬ",
    }
    caps = {"hebrew": 16, "latin": 20, "greek": 18, "arabic": 14, "syriac": 12}

    # Discover supporting fonts per script
    script_fonts: dict[str, list[Path]] = {sc: [] for sc in alphabets}
    probe_ch = {"hebrew": "א", "latin": "a", "greek": "α", "arabic": "ب", "syriac": "ܐ"}
    for fp in all_ttfs:
        try:
            f = ImageFont.truetype(str(fp), 28)
            bad = list(f.getmask("\uFFFF"))
        except Exception:
            continue
        for sc, pch in probe_ch.items():
            try:
                m = f.getmask(pch)
                if m.getbbox() and (sc == "latin" or list(m) != bad):
                    script_fonts[sc].append(fp)
            except Exception:
                continue

    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for sc, chars in alphabets.items():
        fps = script_fonts[sc]
        if not fps:
            continue
        # For Syriac (1 font), synthesize 10 distinct virtual scribes (different pen weights/sizes/slants)
        if len(fps) < caps[sc]:
            fps = [fps[i % len(fps)] for i in range(caps[sc])]
        else:
            step = len(fps) / float(caps[sc])
            fps = [fps[min(len(fps) - 1, int(i * step))] for i in range(caps[sc])]

        for fi, fp in enumerate(fps):
            scroll_id = f"exact_{sc}_{fi:02d}_{fp.stem[:12]}"
            font_sz = int(rng.integers(24, 34))
            try:
                font = ImageFont.truetype(str(fp), font_sz)
                ascent, descent = font.getmetrics()
            except Exception:
                continue
            line_h = max(24, ascent + descent + 4)
            # Scribe-specific global slant & pen bias so each virtual scroll has its own consistent hand!
            scribe_shear = float(rng.uniform(-0.14, 0.14))
            for ch in chars:
                im = Image.new("L", (line_h + 16, line_h), 0)
                draw = ImageDraw.Draw(im)
                draw.text((8, 2), ch, fill=255, font=font)
                arr = np.array(im, dtype=np.float32) / 255.0
                if float(arr.max()) < 0.15:
                    continue
                # Preserve exact line vertical position (ascent..descent), trim only horizontal whitespace!
                base_32 = _normalize_glyph_patch(arr, size=32, keep_vertical_pos=True)
                if base_32 is None:
                    continue
                # Apply scribe's consistent slant first
                if abs(scribe_shear) > 0.01:
                    Ms = np.array([[1.0, scribe_shear, -scribe_shear * 16.0], [0.0, 1.0, 0.0]], dtype=np.float32)
                    base_32 = cv2.warpAffine(base_32, Ms, (32, 32), flags=cv2.INTER_LINEAR, borderValue=0.0)
                for vi in range(variants_per_char):
                    g = base_32 if vi == 0 else _elastic_quill_deform(base_32, rng)
                    u8 = np.clip(np.round(g * 255.0), 0, 255).astype(np.uint8)
                    records.append({"scroll_id": scroll_id, "script": sc, "char": ch, "glyph_u8": u8})

    by_sc = Counter(r["script"] for r in records)
    n_scrolls = len({r["scroll_id"] for r in records})
    print(f"[ExactGlyphPrep] Rendered {len(records):,} exact baseline-aligned glyphs across {n_scrolls} hands in {time.perf_counter()-t0:.1f}s | {dict(by_sc)}", flush=True)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with out_pkl.open("wb") as fh:
        pickle.dump({"records": records}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out_pkl


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5.3b Masked-Glyph Metric CNN Orchestrator")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--prep-exact", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--wsl-threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = args.data_root / "models" / "partial_glyph"
    pkl_path = out_dir / "glyph_train_crops.pkl"
    exact_pkl = out_dir / "exact_glyph_dataset.pkl"

    if args.prep:
        prepare_glyph_dataset(args.data_root, pkl_path, workers=args.workers)

    if args.prep_exact:
        prepare_exact_glyph_dataset(exact_pkl, variants_per_char=8)

    if args.train:
        train_pkl = exact_pkl if exact_pkl.exists() else pkl_path
        assert train_pkl.exists(), f"Missing {train_pkl}; run with --prep-exact first!"
        wsl_script = windows_to_wsl_path(Path("scripts/wsl_train_partial_glyph_cnn.py").resolve())
        wsl_pkl = windows_to_wsl_path(train_pkl.resolve())
        wsl_out = windows_to_wsl_path(out_dir.resolve())
        real_arg = f"--real-pkl '{windows_to_wsl_path(pkl_path.resolve())}'" if (pkl_path.exists() and train_pkl != pkl_path) else ""
        cmd = (
            f"~/kraken-venv/bin/python '{wsl_script}' "
            f"--data-pkl '{wsl_pkl}' {real_arg} --out-dir '{wsl_out}' "
            f"--name masked_glyph_cnn_v1 --epochs {args.epochs} --threads {args.wsl_threads}"
        )
        print(f"[WSL-GlyphCNN] Training MaskedGlyphNet ({args.epochs} epochs, {args.wsl_threads} threads)...", flush=True)
        subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)

    if args.eval:
        run_ab_eval(args.data_root, args.data_root / "eval" / "partial_glyph_cnn_ab_v1.json")


if __name__ == "__main__":
    main()
