"""Fast parallel Phase 5.3e curriculum synthetic line generator for pre-quarantined exotic line corpora.

Generates ~24% curriculum-stratified Tier-1 `frontier_codex_pothi` synthetic line shards
(no page-level tears/mats that would clip single-line crops; preserves exact PAGE-XML warped
baselines & boundaries + visual QC contact sheet).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.ocr.synthetic import AssetBank, degrade_page, load_xml_annotation, render_qc_comparison

DEFAULT_MIX: list[tuple[int, float]] = [
    (1, 0.38),
    (2, 0.32),
    (3, 0.14),
    (4, 0.09),
    (5, 0.05),
    (6, 0.02),
]

_BANK: AssetBank | None = None


def _init_worker(asset_dir: str) -> None:
    global _BANK
    p = Path(asset_dir)
    _BANK = AssetBank.load(p) if p.exists() else None


def _process_one(job: tuple[int, str, str, str | None, str, str, int, int]) -> dict[str, Any] | None:
    idx, xml_s, img_s, donor_s, out_dir_s, preset, n_def, seed = job
    xp = Path(xml_s)
    ip = Path(img_s)
    out_dir = Path(out_dir_s)
    clean_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
    if clean_bgr is None:
        return None
    ann = load_xml_annotation(xp)
    donor_bgr = cv2.imread(donor_s, cv2.IMREAD_COLOR) if donor_s else None

    rng = np.random.default_rng(seed)
    if n_def <= 1:
        sev = str(rng.choice(["mild", "medium"], p=[0.55, 0.45]))
    elif n_def == 2:
        sev = str(rng.choice(["mild", "medium", "severe"], p=[0.30, 0.55, 0.15]))
    elif n_def <= 4:
        sev = str(rng.choice(["medium", "severe"], p=[0.55, 0.45]))
    else:
        sev = str(rng.choice(["medium", "severe"], p=[0.25, 0.75]))

    stem = f"{xp.stem}_c{n_def}t1_{idx:05d}"
    out_img_name = f"{stem}.jpg"
    out_img_path = out_dir / out_img_name
    out_xml_path = out_dir / f"{stem}.xml"

    res = degrade_page(
        clean_bgr,
        preset=preset,
        tier=1,
        severity=sev,
        mode="htr",
        damage_budget="curriculum",
        num_defects=n_def,
        seed=seed,
        annotation=ann,
        out_xml_path=out_xml_path,
        out_image_filename=out_img_name,
        donor_bgr=donor_bgr,
        asset_bank=_BANK,
        allow_archival_mat=False,
        compute_probes=False,
    )
    if not res.warped_line_polygons:
        out_xml_path.unlink(missing_ok=True)
        return None
    cv2.imwrite(str(out_img_path), res.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return {
        "out_xml": str(out_xml_path),
        "out_img": str(out_img_path),
        "src_xml": xml_s,
        "src_img": img_s,
        "n_def": n_def,
        "severity": sev,
        "n_lines": len(res.warped_line_polygons),
    }


def _find_img(xp: Path) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        cand = xp.with_suffix(ext)
        if cand.exists():
            return cand
    return None


def build_exotic_line_synth(
    input_dir: Path,
    output_dir: Path,
    *,
    count: int,
    preset: str = "frontier_codex_pothi",
    seed: int = 401,
    workers: int = 8,
    asset_dir: Path = Path("data/synthetic_assets"),
) -> None:
    t0 = time.perf_counter()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[Path, Path]] = []
    for xp in sorted(input_dir.glob("*.xml")):
        ip = _find_img(xp)
        if ip is not None:
            pairs.append((xp, ip))
    if not pairs:
        raise FileNotFoundError(f"No paired XML+images in {input_dir}")

    rng = np.random.default_rng(seed)
    n_clean = len(pairs)
    n_synth = int(count)

    # Exact curriculum defect-count schedule
    raw_counts = [(k, n_synth * w) for k, w in DEFAULT_MIX]
    floors = {k: int(c) for k, c in raw_counts}
    rem = n_synth - sum(floors.values())
    for k, _ in sorted(raw_counts, key=lambda kw: -(kw[1] - int(kw[1])))[: max(0, rem)]:
        floors[k] += 1
    sched: list[int] = []
    for k, cnt in sorted(floors.items()):
        sched.extend([k] * cnt)
    rng.shuffle(sched)

    src_order: list[int] = []
    while len(src_order) < n_synth:
        src_order.extend(int(i) for i in rng.permutation(n_clean))
    src_order = src_order[:n_synth]

    jobs: list[tuple[int, str, str, str | None, str, str, int, int]] = []
    for idx, (si, n_def) in enumerate(zip(src_order, sched)):
        xp, ip = pairs[si]
        donor_s = str(pairs[(si + int(rng.integers(1, n_clean))) % n_clean][1]) if n_clean >= 2 else None
        s = int(seed * 10007 + idx * 131 + n_def * 17)
        jobs.append((idx, str(xp), str(ip), donor_s, str(output_dir), preset, n_def, s))

    print(f"[ExoticSynth] Building {n_synth} synthetic lines from {n_clean} clean ({input_dir}) using {workers} workers...", flush=True)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(asset_dir),)) as ex:
        for r in ex.map(_process_one, jobs, chunksize=32):
            if r is not None:
                rows.append(r)

    # Render a crisp 10-row visual QC sheet from the first 10 distinct defect counts / samples
    qc_strips: list[np.ndarray] = []
    bank = AssetBank.load(asset_dir) if asset_dir.exists() else None
    for sample_idx in range(min(10, len(jobs))):
        idx, xml_s, img_s, donor_s, _, _, n_def, s = jobs[sample_idx * max(1, len(jobs) // 10)]
        clean_bgr = cv2.imread(img_s, cv2.IMREAD_COLOR)
        if clean_bgr is None:
            continue
        ann = load_xml_annotation(Path(xml_s))
        donor_bgr = cv2.imread(donor_s, cv2.IMREAD_COLOR) if donor_s else None
        res = degrade_page(
            clean_bgr,
            preset=preset,
            tier=1,
            severity="medium",
            mode="htr",
            damage_budget="curriculum",
            num_defects=n_def,
            seed=s,
            annotation=ann,
            donor_bgr=donor_bgr,
            asset_bank=bank,
            allow_archival_mat=False,
            compute_probes=False,
        )
        qc_strips.append(render_qc_comparison(clean_bgr, res, title=f"k={n_def} T1 {Path(xml_s).stem}", panel_height=120))
    if qc_strips:
        max_w = max(s.shape[1] for s in qc_strips)
        padded: list[np.ndarray] = []
        for s in qc_strips:
            if s.shape[1] < max_w:
                s = np.hstack([s, np.full((s.shape[0], max_w - s.shape[1], 3), 24, dtype=np.uint8)])
            padded.append(s)
            padded.append(np.full((4, max_w, 3), 80, dtype=np.uint8))
        qc_path = output_dir / f"qc_sheet_curriculum_{preset}.jpg"
        cv2.imwrite(str(qc_path), np.vstack(padded[:-1]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"Saved QC contact sheet -> {qc_path}", flush=True)

    k_hist: dict[str, int] = {}
    for r in rows:
        k = str(r["n_def"])
        k_hist[k] = k_hist.get(k, 0) + 1
    summary = {
        "preset": preset,
        "seed": seed,
        "clean_lines": n_clean,
        "synthetic_lines": len(rows),
        "synthetic_share": round(len(rows) / max(1, n_clean + len(rows)), 4),
        "defect_histogram": dict(sorted(k_hist.items())),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (output_dir / "training_mix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ExoticSynth] DONE: {summary}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--preset", default="frontier_codex_pothi")
    ap.add_argument("--seed", type=int, default=401)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    build_exotic_line_synth(
        Path(args.input_dir),
        Path(args.output_dir),
        count=args.count,
        preset=args.preset,
        seed=args.seed,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
