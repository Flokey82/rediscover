"""CLI for Phase 5.3d Synthetic Physical-Damage Data Generation over existing clean GT manuscripts.

Examples:
    # 1. Harvest zero-leakage real hole silhouettes & substrate grain tiles
    .venv\\Scripts\\python.exe scripts/generate_synthetic_damage.py build-assets

    # 2. Generate Tier-1 synthetic shard from existing ALTO/PageXML training directory + QC sheet
    .venv\\Scripts\\python.exe scripts/generate_synthetic_damage.py generate ^
        --input-dir data/ft_genizah_v4_new/train_alto ^
        --img-dir data/ft_genizah_v4_new/prep_imgs ^
        --preset genizah_fragment --tier 1 --severity mixed --copies 1 --seed 42 ^
        --output-dir data/synth_genizah_tier1 --qc-sheet 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from rediscover.ocr.synthetic import (
    AssetBank,
    DOMAIN_PRESETS,
    build_asset_bank,
    collect_eval_quarantine_stems,
    degrade_page,
    load_xml_annotation,
    render_qc_comparison,
)
from rediscover.ocr.synthetic.asset_bank import is_quarantined_path
from rediscover.ocr.synthetic.operators_strike import STRIKE_STYLES
from rediscover.ocr.synthetic.presets import ALL_TEAR_FAMILIES


def _resolve_image_for_xml(xml_path: Path, ann_filename: str, extra_img_dirs: list[Path]) -> Path | None:
    """Resolve the paired RGB image for a PageXML/ALTO file across local and WSL-rewritten paths."""
    candidates: list[Path] = []
    if ann_filename:
        raw = ann_filename.strip()
        # Handle WSL `/mnt/c/...` paths stored inside Kraken ALTOs
        if raw.startswith("/mnt/") and len(raw) > 6 and raw[6] == "/":
            drive = raw[5].upper()
            candidates.append(Path(f"{drive}:/{raw[7:]}"))
        candidates.append(Path(raw))
        candidates.append(xml_path.parent / Path(raw).name)
        for d in extra_img_dirs:
            candidates.append(d / Path(raw).name)

    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        candidates.append(xml_path.with_suffix(ext))
        for d in extra_img_dirs:
            candidates.append(d / f"{xml_path.stem}{ext}")

    # Also check sibling `imgs/` and `prep_imgs/` directories automatically
    parent_up = xml_path.parent.parent
    for sub in ("prep_imgs", "imgs", "images"):
        sd = parent_up / sub
        if sd.exists():
            if ann_filename:
                candidates.append(sd / Path(ann_filename).name)
            for ext in (".jpg", ".jpeg", ".png"):
                candidates.append(sd / f"{xml_path.stem}{ext}")

    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def cmd_build_assets(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    bank = build_asset_bank(
        out_dir=Path(args.out_dir),
        eval_root=Path(args.eval_root),
        max_holes=args.max_holes,
        max_tiles_per_style=args.max_tiles,
        seed=args.seed,
    )
    dt = time.perf_counter() - t0
    print(f"[build-assets] Done in {dt:.1f}s -> {args.out_dir}")
    print(json.dumps(bank.meta, indent=2))


def _discover_pairs(args: argparse.Namespace, rng: np.random.Generator, tag: str) -> list[tuple[Path, Path]]:
    """Find clean (XML, image) GT pairs, excluding every eval-quarantined page."""
    in_dir = Path(args.input_dir)
    extra_img_dirs = [Path(d) for d in (args.img_dir or [])]
    quarantine = collect_eval_quarantine_stems(Path(args.eval_root))
    xml_files = sorted(in_dir.glob("*.xml"))
    if args.limit and args.limit > 0 and len(xml_files) > args.limit:
        perm = rng.permutation(len(xml_files))
        xml_files = [xml_files[int(i)] for i in perm]

    pairs: list[tuple[Path, Path]] = []
    skipped_quarantine = 0
    skipped_missing = 0
    for xp in xml_files:
        if args.limit and args.limit > 0 and len(pairs) >= args.limit:
            break
        if is_quarantined_path(xp, quarantine):
            skipped_quarantine += 1
            continue
        try:
            ann = load_xml_annotation(xp)
        except Exception:
            skipped_missing += 1
            continue
        ip = _resolve_image_for_xml(xp, ann.image_filename, extra_img_dirs)
        if ip is None or is_quarantined_path(ip, quarantine):
            if ip is not None:
                skipped_quarantine += 1
            else:
                skipped_missing += 1
            continue
        pairs.append((xp, ip))
    print(
        f"[{tag}] Found {len(pairs)} clean paired folios "
        f"(skipped_quarantine={skipped_quarantine}, skipped_missing={skipped_missing})"
    )
    return pairs


def _to_wsl(p: str) -> str:
    norm = p.replace("\\", "/")
    if len(norm) > 2 and norm[1] == ":":
        norm = f"/mnt/{norm[0].lower()}/{norm[3:]}"
    return norm


def _write_qc_sheet(qc_strips: list[np.ndarray], path: Path) -> None:
    if not qc_strips:
        return
    max_w = max(s.shape[1] for s in qc_strips)
    padded = []
    for s in qc_strips:
        if s.shape[1] < max_w:
            s = np.hstack([s, np.full((s.shape[0], max_w - s.shape[1], 3), 24, dtype=np.uint8)])
        padded.append(s)
        padded.append(np.full((6, max_w, 3), 80, dtype=np.uint8))
    cv2.imwrite(str(path), np.vstack(padded[:-1]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Saved QC contact sheet -> {path}")


def cmd_generate(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = AssetBank.load(Path(args.asset_dir)) if Path(args.asset_dir).exists() else None
    rng = np.random.default_rng(args.seed)
    pairs = _discover_pairs(args, rng, "generate")
    if not pairs:
        return

    manifest_rows: list[dict] = []
    qc_strips: list[np.ndarray] = []
    xml_list_lines: list[str] = []
    fam_counts: dict[str, int] = {}
    tear_families = [f.strip() for f in (args.tear_families or "").split(",") if f.strip()] or None
    if tear_families:
        unknown = sorted(set(tear_families) - set(ALL_TEAR_FAMILIES))
        if unknown:
            raise SystemExit(f"Unknown --tear-families {unknown}. Available: {list(ALL_TEAR_FAMILIES)}")
    strike_styles = [s.strip() for s in (args.strike_styles or "").split(",") if s.strip()] or None
    if strike_styles:
        unknown_s = sorted(set(strike_styles) - set(STRIKE_STYLES))
        if unknown_s:
            raise SystemExit(f"Unknown --strike-styles {unknown_s}. Available: {list(STRIKE_STYLES)}")

    for idx, (xp, ip) in enumerate(pairs):
        clean_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if clean_bgr is None:
            continue
        ann = load_xml_annotation(xp)

        for copy_idx in range(args.copies):
            # Pick a different sibling page as physical verso bleed-through donor when possible
            donor_bgr = None
            if len(pairs) >= 2:
                d_idx = (idx + int(rng.integers(1, len(pairs)))) % len(pairs)
                donor_bgr = cv2.imread(str(pairs[d_idx][1]), cv2.IMREAD_COLOR)

            stem = f"{xp.stem}_s{args.tier}_{copy_idx:02d}"
            out_img_name = f"{stem}.jpg"
            out_img_path = out_dir / out_img_name
            out_xml_path = out_dir / f"{stem}.xml"
            sample_seed = int(args.seed * 10007 + idx * 97 + copy_idx * 13)

            res = degrade_page(
                clean_bgr,
                preset=args.preset,
                tier=args.tier,
                severity=args.severity,
                mode=args.mode,
                damage_budget=args.damage_budget,
                keep_partial_threshold=args.keep_partial_threshold,
                seed=sample_seed,
                annotation=ann,
                out_xml_path=out_xml_path,
                out_image_filename=out_img_name,
                donor_bgr=donor_bgr,
                asset_bank=bank,
                allow_archival_mat=not args.no_mat,
                compute_probes=args.probes,
                tear_families=tear_families,
                core_keep_threshold=args.core_keep_threshold,
                zone_policy=args.zone_policy,
                strike_styles=strike_styles,
            )

            cv2.imwrite(str(out_img_path), res.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            xml_list_lines.append(str(out_xml_path.resolve()))
            for ev in res.meta.get("tear_events", []):
                fam_counts[ev.get("family", "?")] = fam_counts.get(ev.get("family", "?"), 0) + 1
            manifest_rows.append(
                {
                    "src_xml": str(xp),
                    "src_img": str(ip),
                    "out_xml": str(out_xml_path),
                    "out_img": str(out_img_path),
                    "n_lines": len(res.warped_line_polygons),
                    **res.meta,
                }
            )
            if args.qc_sheet > 0 and len(qc_strips) < args.qc_sheet:
                qc_strips.append(render_qc_comparison(clean_bgr, res, title=xp.stem, panel_height=460))

    (out_dir / "synthetic_manifest.json").write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
    (out_dir / "train_xmls_win.txt").write_text("\n".join(xml_list_lines) + "\n", encoding="utf-8")
    (out_dir / "train_xmls_wsl.txt").write_text("\n".join(_to_wsl(p) for p in xml_list_lines) + "\n", encoding="utf-8")
    _write_qc_sheet(qc_strips, out_dir / f"qc_sheet_{args.preset}_t{args.tier}.jpg")

    dt = time.perf_counter() - t0
    if fam_counts:
        print(f"[generate] Tear events by family: {dict(sorted(fam_counts.items(), key=lambda kv: -kv[1]))}")
    print(f"[generate] Wrote {len(manifest_rows)} degraded pages in {dt:.1f}s ({dt / max(1, len(manifest_rows)):.2f}s/page)")


def _parse_mix_spec(spec: str) -> list[tuple[int, float]]:
    """Parse `--mix '1:0.38,2:0.32,3:0.14,4:0.09,5:0.05,6:0.02'` into normalized `(num_defects, frac)` pairs."""
    items: list[tuple[int, float]] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        k_str, w_str = part.split(":")
        k, w = int(k_str.strip()), float(w_str.strip())
        if k < 1 or w <= 0.0:
            raise SystemExit(f"Invalid --mix entry `{part}` (need k>=1 and weight>0)")
        items.append((k, w))
    if not items:
        raise SystemExit("Empty --mix specification")
    tot = sum(w for _, w in items)
    return [(k, w / tot) for k, w in items]


def cmd_build_set(args: argparse.Namespace) -> None:
    """Build a curriculum-stratified synthetic training set: majority 1-2 defects, thinning tail of 3..6+."""
    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = AssetBank.load(Path(args.asset_dir)) if Path(args.asset_dir).exists() else None
    rng = np.random.default_rng(args.seed)

    # Discover all eligible clean GT pages (eval-quarantined pages strictly excluded!)
    orig_limit = args.limit
    args.limit = 0
    all_pairs = _discover_pairs(args, rng, "build-set")
    args.limit = orig_limit
    if not all_pairs:
        return

    n_clean = len(all_pairs)
    if args.count and args.count > 0:
        n_synth = int(args.count)
    else:
        n_synth = max(1, int(round(n_clean * float(args.synthetic_ratio))))
    if args.limit and args.limit > 0:
        n_synth = min(n_synth, int(args.limit))

    mix = _parse_mix_spec(args.mix)
    # Allocate exact integer counts per defect-count tier via largest-remainder rounding
    raw_counts = [(k, n_synth * w) for k, w in mix]
    floors = {k: int(c) for k, c in raw_counts}
    rem = n_synth - sum(floors.values())
    for k, _ in sorted(raw_counts, key=lambda kw: -(kw[1] - int(kw[1])))[: max(0, rem)]:
        floors[k] += 1

    # Build shuffled schedule of `num_defects` values
    defect_schedule: list[int] = []
    for k, cnt in sorted(floors.items()):
        defect_schedule.extend([k] * cnt)
    rng.shuffle(defect_schedule)

    # Sample source pages with minimal repetition (shuffle full passes)
    src_order: list[int] = []
    while len(src_order) < n_synth:
        src_order.extend(int(i) for i in rng.permutation(n_clean))
    src_order = src_order[:n_synth]

    manifest_rows: list[dict] = []
    synth_xmls: list[str] = []
    qc_by_k: dict[int, list[np.ndarray]] = {}
    fam_counts: dict[str, int] = {}
    strike_counts: dict[str, int] = {}
    tier_counts = {1: 0, 2: 0}
    k_counts: dict[int, int] = {}

    for idx, (src_i, n_def) in enumerate(zip(src_order, defect_schedule)):
        xp, ip = all_pairs[src_i]
        clean_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if clean_bgr is None:
            continue
        ann = load_xml_annotation(xp)
        donor_bgr = None
        if n_clean >= 2:
            d_idx = (src_i + int(rng.integers(1, n_clean))) % n_clean
            donor_bgr = cv2.imread(str(all_pairs[d_idx][1]), cv2.IMREAD_COLOR)

        # Tier-2 probability scales mildly upward with defect count, anchored around `--tier2-frac`
        p_t2 = float(np.clip(args.tier2_frac * (0.75 + 0.14 * n_def), 0.0, 0.95)) if args.tier2_frac > 0 else 0.0
        tier = 2 if rng.random() < p_t2 else 1
        mode = args.tier2_mode if tier == 2 else "htr"
        # Couple severity naturally to defect stack size
        if n_def <= 1:
            sev = str(rng.choice(["mild", "medium"], p=[0.55, 0.45]))
        elif n_def == 2:
            sev = str(rng.choice(["mild", "medium", "severe"], p=[0.30, 0.55, 0.15]))
        elif n_def <= 4:
            sev = str(rng.choice(["medium", "severe"], p=[0.55, 0.45]))
        else:
            sev = str(rng.choice(["medium", "severe"], p=[0.25, 0.75]))

        stem = f"{xp.stem}_c{n_def}t{tier}_{idx:04d}"
        out_img_name = f"{stem}.jpg"
        out_img_path = out_dir / out_img_name
        out_xml_path = out_dir / f"{stem}.xml"
        sample_seed = int(args.seed * 10007 + idx * 131 + n_def * 17)

        res = degrade_page(
            clean_bgr,
            preset=args.preset,
            tier=tier,
            severity=sev,
            mode=mode,
            damage_budget="curriculum",
            num_defects=n_def,
            keep_partial_threshold=args.keep_partial_threshold,
            core_keep_threshold=args.core_keep_threshold,
            zone_policy=args.zone_policy,
            seed=sample_seed,
            annotation=ann,
            out_xml_path=out_xml_path,
            out_image_filename=out_img_name,
            donor_bgr=donor_bgr,
            asset_bank=bank,
            allow_archival_mat=not args.no_mat,
            compute_probes=args.probes,
        )
        # Skip empty pages where severe tears eliminated every line
        if len(res.warped_line_polygons) == 0:
            if out_xml_path.exists():
                out_xml_path.unlink()
            continue

        cv2.imwrite(str(out_img_path), res.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        synth_xmls.append(str(out_xml_path.resolve()))
        tier_counts[tier] += 1
        k_counts[n_def] = k_counts.get(n_def, 0) + 1
        for ev in res.meta.get("tear_events", []):
            fam_counts[ev.get("family", "?")] = fam_counts.get(ev.get("family", "?"), 0) + 1
        for op in res.meta.get("ops", []):
            if op.get("op") == "strikethroughs":
                for sev_e in op.get("events", []):
                    st = sev_e.get("style", "?")
                    strike_counts[st] = strike_counts.get(st, 0) + 1

        manifest_rows.append(
            {
                "src_xml": str(xp),
                "src_img": str(ip),
                "out_xml": str(out_xml_path),
                "out_img": str(out_img_path),
                "target_num_defects": n_def,
                "n_lines": len(res.warped_line_polygons),
                **res.meta,
            }
        )
        if args.qc_sheet > 0 and len(qc_by_k.get(n_def, [])) < max(1, int(np.ceil(args.qc_sheet / max(1, len(mix))))):
            qc_by_k.setdefault(n_def, []).append(
                render_qc_comparison(clean_bgr, res, title=f"k={n_def} T{tier} {xp.stem}", panel_height=420)
            )

    clean_xmls = [str(xp.resolve()) for xp, _ in all_pairs]
    combined_xmls = clean_xmls + synth_xmls
    (out_dir / "synthetic_manifest.json").write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
    (out_dir / "train_xmls_win.txt").write_text("\n".join(synth_xmls) + "\n", encoding="utf-8")
    (out_dir / "train_xmls_wsl.txt").write_text("\n".join(_to_wsl(p) for p in synth_xmls) + "\n", encoding="utf-8")
    (out_dir / "combined_train_xmls_win.txt").write_text("\n".join(combined_xmls) + "\n", encoding="utf-8")
    (out_dir / "combined_train_xmls_wsl.txt").write_text("\n".join(_to_wsl(p) for p in combined_xmls) + "\n", encoding="utf-8")

    summary = {
        "preset": args.preset,
        "seed": args.seed,
        "clean_pages": n_clean,
        "synthetic_pages": len(manifest_rows),
        "synthetic_share_of_combined": round(len(manifest_rows) / max(1, len(combined_xmls)), 4),
        "tier_counts": tier_counts,
        "defect_count_histogram": {str(k): v for k, v in sorted(k_counts.items())},
        "tear_family_counts": dict(sorted(fam_counts.items(), key=lambda kv: -kv[1])),
        "strike_style_counts": dict(sorted(strike_counts.items(), key=lambda kv: -kv[1])),
        "total_lines_kept": sum(int(r["n_lines"]) for r in manifest_rows),
        "mix_spec": args.mix,
    }
    (out_dir / "training_mix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.qc_sheet > 0 and qc_by_k:
        qc_ordered: list[np.ndarray] = []
        for k in sorted(qc_by_k):
            for strip in qc_by_k[k]:
                if len(qc_ordered) < args.qc_sheet:
                    qc_ordered.append(strip)
        _write_qc_sheet(qc_ordered, out_dir / f"qc_sheet_curriculum_{args.preset}.jpg")

    dt = time.perf_counter() - t0
    print(f"[build-set] Built {len(manifest_rows)} synthetic + {n_clean} clean = {len(combined_xmls)} combined pages "
          f"({summary['synthetic_share_of_combined']*100:.1f}% synth) in {dt:.1f}s")
    print(f"[build-set] Defect histogram: {summary['defect_count_histogram']} | Tiers: {tier_counts}")
    if fam_counts:
        print(f"[build-set] Tear families: {summary['tear_family_counts']}")
    if strike_counts:
        print(f"[build-set] Strike styles: {summary['strike_style_counts']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rediscover Phase 5.3d Synthetic Physical-Damage Generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ba = sub.add_parser("build-assets", help="Harvest zero-leakage hole masks & substrate tiles")
    p_ba.add_argument("--out-dir", default="data/synthetic_assets")
    p_ba.add_argument("--eval-root", default="data/eval")
    p_ba.add_argument("--max-holes", type=int, default=120)
    p_ba.add_argument("--max-tiles", type=int, default=12)
    p_ba.add_argument("--seed", type=int, default=42)
    p_ba.set_defaults(func=cmd_build_assets)

    p_gen = sub.add_parser("generate", help="Generate degraded PageXML/ALTO pages from clean GT corpora")
    p_gen.add_argument("--input-dir", required=True, help="Directory of clean PageXML/ALTO .xml files")
    p_gen.add_argument("--img-dir", action="append", default=[], help="Extra image lookup directory (repeatable)")
    p_gen.add_argument("--output-dir", required=True, help="Destination directory for degraded images + XMLs")
    p_gen.add_argument("--preset", choices=sorted(DOMAIN_PRESETS.keys()), default="genizah_fragment")
    p_gen.add_argument("--tier", type=int, choices=[1, 2], default=1)
    p_gen.add_argument("--severity", choices=["mild", "medium", "severe", "mixed"], default="mixed")
    p_gen.add_argument("--mode", choices=["htr", "htr_trim", "partial_glyph"], default="htr")
    p_gen.add_argument(
        "--damage-budget",
        choices=["natural", "curriculum", "sparse", "heavy", "all"],
        default="natural",
        help="Defect count distribution: natural (70%% 1-2, 20%% 3, 10%% 4), curriculum (70%% 1-2, tail 3..6), sparse (1-2), heavy (3-5), all",
    )
    p_gen.add_argument(
        "--keep-partial-threshold",
        type=float,
        default=0.45,
        help="Min surviving ink fraction [0..1] to keep a partially torn glyph in htr_trim mode",
    )
    p_gen.add_argument("--copies", type=int, default=1)
    p_gen.add_argument(
        "--tear-families",
        default="",
        help=f"Comma list overriding preset tear family weights (tier 2). Available: {','.join(ALL_TEAR_FAMILIES)}",
    )
    p_gen.add_argument(
        "--strike-styles",
        default="",
        help=f"Comma list forcing specific strikethrough styles (tier 2). Available: {','.join(STRIKE_STYLES)}",
    )
    p_gen.add_argument(
        "--core-keep-threshold",
        type=float,
        default=0.60,
        help="htr_trim: min surviving ink in a glyph's x-height core band to keep it (zone-aware policy)",
    )
    p_gen.add_argument(
        "--zone-policy",
        choices=["core", "ink"],
        default="core",
        help="htr_trim legibility rule: core (zone-aware, default) or ink (legacy total-ink only)",
    )
    p_gen.add_argument("--limit", type=int, default=0, help="Max source pages to sample (0 = all)")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--asset-dir", default="data/synthetic_assets")
    p_gen.add_argument("--eval-root", default="data/eval")
    p_gen.add_argument("--no-mat", action="store_true", help="Disable archival mat surround (post-Stage-0 look)")
    p_gen.add_argument("--probes", action="store_true", help="Record contrast_probe & chroma_probe metrics")
    p_gen.add_argument("--qc-sheet", type=int, default=6, help="Number of samples to include in QC contact sheet")
    p_gen.set_defaults(func=cmd_generate)

    p_bs = sub.add_parser(
        "build-set",
        help="Build a curriculum-stratified training shard (majority 1-2 defects, thinning tail of 3..6+)",
    )
    p_bs.add_argument("--input-dir", required=True, help="Directory of clean PageXML/ALTO .xml files")
    p_bs.add_argument("--img-dir", action="append", default=[], help="Extra image lookup directory (repeatable)")
    p_bs.add_argument("--output-dir", required=True, help="Destination directory for degraded images, XMLs, and combined lists")
    p_bs.add_argument("--preset", choices=sorted(DOMAIN_PRESETS.keys()), default="genizah_fragment")
    p_bs.add_argument(
        "--synthetic-ratio",
        type=float,
        default=0.33,
        help="Synthetic pages as a fraction of clean pages (0.33 -> ~25%% synthetic in combined set). Overridden by --count.",
    )
    p_bs.add_argument("--count", type=int, default=0, help="Exact number of synthetic pages to generate (overrides --synthetic-ratio)")
    p_bs.add_argument("--limit", type=int, default=0, help="Optional hard cap on synthetic pages (useful for dry-runs)")
    p_bs.add_argument(
        "--mix",
        default="1:0.38,2:0.32,3:0.14,4:0.09,5:0.05,6:0.02",
        help="Defect-count complexity curriculum 'k:weight,...' (default: 70%% 1-2 defects, 30%% thinning 3..6 tail)",
    )
    p_bs.add_argument(
        "--tier2-frac",
        type=float,
        default=0.50,
        help="Target share of synthetic pages using Tier-2 structural tears/peels/strikes (rest are Tier-1)",
    )
    p_bs.add_argument("--tier2-mode", choices=["htr_trim", "htr"], default="htr_trim")
    p_bs.add_argument("--keep-partial-threshold", type=float, default=0.45)
    p_bs.add_argument("--core-keep-threshold", type=float, default=0.60)
    p_bs.add_argument("--zone-policy", choices=["core", "ink"], default="core")
    p_bs.add_argument("--seed", type=int, default=42)
    p_bs.add_argument("--asset-dir", default="data/synthetic_assets")
    p_bs.add_argument("--eval-root", default="data/eval")
    p_bs.add_argument("--no-mat", action="store_true")
    p_bs.add_argument("--probes", action="store_true")
    p_bs.add_argument("--qc-sheet", type=int, default=8, help="Samples in curriculum QC sheet (spans k=1..6)")
    p_bs.set_defaults(func=cmd_build_set)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
