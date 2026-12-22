"""Zero-leakage harvester for real manuscript hole silhouettes and substrate grain tiles.

Strictly excludes every image stem referenced in `data/eval/packs/*/manifest.json` and
`data/eval/campaigns/*.json` so held-out validation folios can never leak into synthetic training data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from rediscover.ocr.layout import compute_ink_darkness, isolate_parchment_clean


DEFAULT_ASSET_DIR = Path("data/synthetic_assets")


def collect_eval_quarantine_stems(eval_root: str | Path = Path("data/eval")) -> set[str]:
    """Return lowercase filename stems and PGP/shelfmark IDs of all held-out eval folios."""
    root = Path(eval_root)
    stems: set[str] = set()
    if not root.exists():
        return stems

    # 1. Held-out eval pack manifests (`data/eval/packs/*/manifest.json`)
    for mf in root.glob("packs/*/manifest.json"):
        try:
            data = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        items = data.get("items", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            for key in ("image_path", "image", "filename", "item_id", "id", "pgp_id"):
                val = it.get(key)
                if not val:
                    continue
                s = str(val).strip()
                stems.add(Path(s).stem.lower())
                if s.isdigit():
                    stems.add(f"pgp_{s}")
                    stems.add(f"pgp_{s}_clean")

    # 2. Untranscribed campaign benchmarks (`data/eval/campaigns/*.json`)
    for cf in root.glob("campaigns/*.json"):
        try:
            data = json.loads(cf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        for r in data.get("results", []) if isinstance(data, dict) else []:
            if not isinstance(r, dict):
                continue
            for key in ("item_id", "image_path"):
                val = r.get(key)
                if val:
                    p = Path(str(val))
                    stems.add(p.stem.lower())
                    if p.parent.name:
                        stems.add(p.parent.name.lower())

    return stems


def is_quarantined_path(path: str | Path, quarantine: set[str]) -> bool:
    """Return True if `path` matches any held-out evaluation folio stem or parent ID."""
    p = Path(path)
    stem = p.stem.lower()
    if stem in quarantine:
        return True
    # Also strip common training suffixes (`_clean`, `_leveled`, `_left`, `_right`)
    for suf in ("_clean", "_leveled", "_left", "_right"):
        if stem.endswith(suf) and stem[: -len(suf)] in quarantine:
            return True
    if p.parent.name.lower() in quarantine:
        return True
    return False


@dataclass
class AssetBank:
    """Loaded real-damage hole templates and substrate micro-texture tiles."""

    holes: list[np.ndarray] = field(default_factory=list)  # list of (H, W) uint8 0/255 hole masks
    substrates: dict[str, list[np.ndarray]] = field(default_factory=dict)  # style -> list of (T, T, 3) float32 high-pass tiles
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, asset_dir: str | Path = DEFAULT_ASSET_DIR) -> "AssetBank":
        root = Path(asset_dir)
        bank = cls()
        holes_npz = root / "holes_bank.npz"
        if holes_npz.exists():
            with np.load(holes_npz) as z:
                bank.holes = [z[k].astype(np.uint8) for k in sorted(z.files)]

        subs_npz = root / "substrates_bank.npz"
        if subs_npz.exists():
            with np.load(subs_npz) as z:
                for k in sorted(z.files):
                    style = k.split("__", 1)[0]
                    bank.substrates.setdefault(style, []).append(z[k].astype(np.float32))

        meta_p = root / "asset_bank_meta.json"
        if meta_p.exists():
            try:
                bank.meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                bank.meta = {}
        return bank


def _extract_interior_holes_from_scan(bgr: np.ndarray, *, max_holes: int = 4) -> list[np.ndarray]:
    """Harvest real irregular interior wormholes/lacunae from a mounted manuscript scan."""
    h, w = bgr.shape[:2]
    if min(h, w) < 180:
        return []
    # Downscale for fast mask extraction
    sc = min(1.0, 900.0 / float(max(h, w)))
    sm = cv2.resize(bgr, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else bgr
    _, pmask, _bbox = isolate_parchment_clean(sm)
    if pmask is None or float((pmask == 0).mean()) < 0.02:
        return []

    # Interior holes = background components completely enclosed inside convex/closed parchment hull
    sh, sw = pmask.shape
    closed = cv2.morphologyEx(pmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    inv = ((closed > 0) & (pmask == 0)).astype(np.uint8) * 255
    num, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

    holes: list[np.ndarray] = []
    min_area = max(36, int(sh * sw * 0.00012))
    max_area = int(sh * sw * 0.035)
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if not (min_area <= area <= max_area):
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw < 6 or bh < 6:
            continue
        crop = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8) * 255
        # Normalize template to 64x64 preserving aspect in padded square or direct resize
        crop_norm = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
        holes.append((crop_norm > 127).astype(np.uint8) * 255)
        if len(holes) >= max_holes:
            break
    return holes


def _extract_substrate_tile(bgr: np.ndarray, *, tile_size: int = 192) -> np.ndarray | None:
    """Extract a clean ink-free high-pass substrate optical-density residual tile."""
    h, w = bgr.shape[:2]
    if h < tile_size + 32 or w < tile_size + 32:
        return None
    ink = compute_ink_darkness(bgr)
    # Find the tile window with the lowest ink density inside inner 85% of page
    y_min, y_max = int(h * 0.08), max(int(h * 0.08) + 1, h - tile_size - int(h * 0.08))
    x_min, x_max = int(w * 0.08), max(int(w * 0.08) + 1, w - tile_size - int(w * 0.08))
    best_score = 1e9
    best_xy: tuple[int, int] | None = None
    step = max(32, tile_size // 2)
    for y in range(y_min, y_max, step):
        for x in range(x_min, x_max, step):
            patch_ink = ink[y : y + tile_size, x : x + tile_size]
            # Avoid dark studio mats too
            patch_bgr = bgr[y : y + tile_size, x : x + tile_size]
            if float(patch_bgr.mean()) < 75.0:
                continue
            p90 = float(np.percentile(patch_ink, 90))
            if p90 < best_score:
                best_score = p90
                best_xy = (x, y)
    if best_xy is None or best_score > 0.14:
        return None
    x, y = best_xy
    patch = np.clip(bgr[y : y + tile_size, x : x + tile_size].astype(np.float32) / 255.0, 1.0 / 255.0, 1.0)
    smooth = cv2.GaussianBlur(patch, (0, 0), sigmaX=19.0)
    # High-pass optical density residual centered at 0
    resid = -np.log(patch / np.maximum(smooth, 1.0 / 255.0))
    resid -= resid.mean(axis=(0, 1), keepdims=True)
    return np.clip(resid, -0.35, 0.35).astype(np.float32)


def build_asset_bank(
    *,
    out_dir: str | Path = DEFAULT_ASSET_DIR,
    eval_root: str | Path = Path("data/eval"),
    hole_scan_dirs: Iterable[str | Path] | None = None,
    substrate_sources: dict[str, list[Path]] | None = None,
    commercial_safe_only: bool = False,
    max_holes: int = 120,
    max_tiles_per_style: int = 12,
    seed: int = 42,
) -> AssetBank:
    """Harvest real holes and substrate grain tiles while strictly obeying eval quarantine.

    When `commercial_safe_only=True`, restricts default scan directories strictly to verified
    commercial-safe (`CC-BY-4.0`) corpora and skips NC holding-library scans (CUDL/JTS Genizah, etc.).
    """
    rng = np.random.default_rng(seed)
    quarantine = collect_eval_quarantine_stems(eval_root)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    if hole_scan_dirs is None:
        if commercial_safe_only:
            hole_scan_dirs = (
                Path("data/corpora_htr/s13_german_bbaw_waterdamaged"),
                Path("data/ft_greek_papyrus_v1/train_xml"),
                Path("data/corpora_htr/s13_german_bbaw_kanzlei"),
            )
        else:
            hole_scan_dirs = (
                Path("data/ft_genizah_v3/imgs"),
                Path("data/ft_genizah_v4_new/imgs"),
            )

    # 1. Harvest real irregular hole masks from training scans
    hole_candidates: list[Path] = []
    for d in hole_scan_dirs:
        dp = Path(d)
        if dp.exists():
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                for p in sorted(dp.rglob(ext)):
                    if not is_quarantined_path(p, quarantine):
                        hole_candidates.append(p)
    rng.shuffle(hole_candidates)

    holes: list[np.ndarray] = []
    holes_scanned = 0
    for p in hole_candidates:
        if len(holes) >= max_holes or holes_scanned >= 160:
            break
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        holes_scanned += 1
        extracted = _extract_interior_holes_from_scan(bgr, max_holes=3)
        for hmask in extracted:
            holes.append(hmask)
            if len(holes) >= max_holes:
                break

    # 2. Harvest real clean substrate micro-texture tiles by substrate family
    if substrate_sources is None:
        if commercial_safe_only:
            substrate_sources = {
                "parchment": [
                    Path("data/corpora_htr/syriac_onb_syr1"),
                    Path("data/corpora_htr/greek_palatine_anthology_10c"),
                    Path("data/corpora_htr/latin_onb_2160_9c_carol"),
                ],
                "rag_paper": [
                    Path("data/corpora_htr/em_gwalther_16c_humanist"),
                    Path("data/corpora_htr/s13_french_cremma17"),
                    Path("data/corpora_htr/s13_german_bbaw_waterdamaged"),
                ],
                "papyrus": [
                    Path("data/ft_greek_papyrus_v1/train_xml"),  # Zenon Papyri (CC-BY-4.0)
                ],
            }
        else:
            substrate_sources = {
                "parchment": [Path("data/ft_syriac_codex_v2/train_page"), Path("data/ft_greek_byz_ren_v1/train_page")],
                "rag_paper": [Path("data/ft_genizah_v4_new/prep_imgs"), Path("data/ft_western_em_v1/train_page")],
                "papyrus": [Path("data/ft_greek_papyrus_v1/train_xml")],
            }

    substrates: dict[str, list[np.ndarray]] = {}
    for style, dirs in substrate_sources.items():
        imgs: list[Path] = []
        for d in dirs:
            if d.exists():
                for ext in ("*.jpg", "*.jpeg", "*.png"):
                    for p in sorted(d.rglob(ext)):
                        if not is_quarantined_path(p, quarantine):
                            imgs.append(p)
        rng.shuffle(imgs)
        tiles: list[np.ndarray] = []
        for p in imgs[: max_tiles_per_style * 5]:
            if len(tiles) >= max_tiles_per_style:
                break
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            tile = _extract_substrate_tile(bgr)
            if tile is not None:
                tiles.append(tile)
        if tiles:
            substrates[style] = tiles

    if holes:
        np.savez_compressed(root / "holes_bank.npz", **{f"hole_{i:04d}": m for i, m in enumerate(holes)})
    if substrates:
        flat_tiles = {f"{st}__{i:03d}": t for st, lst in substrates.items() for i, t in enumerate(lst)}
        np.savez_compressed(root / "substrates_bank.npz", **flat_tiles)

    meta = {
        "commercial_safe_only": bool(commercial_safe_only),
        "source_license_policy": "CC-BY-4.0 / Apache-2.0 / MIT only" if commercial_safe_only else "mixed (includes NC)",
        "quarantined_stems": len(quarantine),
        "holes_scanned": holes_scanned,
        "holes_harvested": len(holes),
        "substrate_tiles": {k: len(v) for k, v in substrates.items()},
    }
    (root / "asset_bank_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return AssetBank(holes=holes, substrates=substrates, meta=meta)
