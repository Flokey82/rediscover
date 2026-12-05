#!/usr/bin/env python3
"""WSL2 PyTorch Trainer & ONNX Exporter for Phase 5.3b Masked-Glyph Metric CNN.

Trains a tiny (~1.1 MB ONNX, ~260K params) script-agnostic Siamese metric CNN on
(scroll_id, char) episodes with shared random tear masks (`full`, `top`, `bottom`,
`left`, `right`) so same-scroll torn glyphs embed right next to their true character
prototype across Hebrew, Latin, Greek, Arabic, Syriac, and German!

Input tensor: `(B, 3, 32, 32)` float32:
  - ch0: `masked_ink` in `[0, 1]` (zeroed outside surviving mask)
  - ch1: `mask` in `{0.0, 1.0}` (1 where parchment survives, 0 where torn)
  - ch2: `y_coord * mask` (vertical position ramp in `[-1, 1]` masked to surviving zone)

Output tensor: `(B, 64)` float32 L2-normalized embedding.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class MaskedGlyphNet(nn.Module):
    """Lightweight 4-stage Residual Metric CNN preserving 2x2 spatial quadrant geometry."""

    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.b1 = _ResBlock(32, 64, stride=2)   # 16x16
        self.b2 = _ResBlock(64, 96, stride=2)   # 8x8
        self.b3 = _ResBlock(96, 128, stride=2)  # 4x4
        # 2x2 quadrant average pool (512) + 1x1 global max pool (128) = 640 -> 64-D L2 embedding
        self.head = nn.Sequential(
            nn.Linear(128 * 5, 160),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(160, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        q2 = F.adaptive_avg_pool2d(h, (2, 2)).flatten(1)
        gm = F.adaptive_max_pool2d(h, (1, 1)).flatten(1)
        emb = self.head(torch.cat([q2, gm], dim=1))
        return F.normalize(emb, p=2, dim=1)


_Y_RAMP = np.linspace(-1.0, 1.0, 32, dtype=np.float32)[:, None] * np.ones((1, 32), dtype=np.float32)


def _load_glyph_masks_module() -> Any | None:
    """Load the pure-NumPy Phase 5.3e glyph tear-mask sampler straight from the repo source tree.

    Uses `spec_from_file_location` so the WSL Kraken venv never imports the heavy `rediscover.ocr`
    package. Returns None (-> legacy rectangular masks) if the file is unavailable.
    """
    import importlib.util

    p = Path(__file__).resolve().parents[1] / "src" / "rediscover" / "ocr" / "synthetic" / "glyph_masks.py"
    if not p.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_rediscover_glyph_masks", p)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[GlyphCNN] WARNING: glyph_masks unavailable ({exc}); falling back to legacy rectangular masks", flush=True)
        return None


_GLYPH_MASKS = _load_glyph_masks_module()
_ONES = np.ones((32, 32), dtype=np.float32)


def _sample_train_mask(rng: np.random.Generator, *, legacy: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Training mask: realistic jagged / slanted / corner / diagonal / hole / split tears (Phase 5.3e)
    mixed with ~24% legacy rectangles + 20% full glyphs. Returns `(mask, ink_edge_attenuation)`."""
    if legacy or _GLYPH_MASKS is None:
        return _sample_tear_mask(rng), _ONES
    mask, att, _meta = _GLYPH_MASKS.sample_glyph_tear_mask(rng, 32)
    return mask.astype(np.float32), att.astype(np.float32)


def _sample_tear_mask(rng: np.random.Generator, side: str | None = None, frac: float | None = None) -> np.ndarray:
    m = np.zeros((32, 32), dtype=np.float32)
    if side is None:
        p = rng.random()
        if p < 0.24:
            side = "full"
        elif p < 0.50:
            side = "top"
        elif p < 0.76:
            side = "bottom"
        elif p < 0.88:
            side = "left"
        else:
            side = "right"
    if side == "full":
        m[:, :] = 1.0
        return m
    f = float(frac if frac is not None else rng.uniform(0.42, 0.72))
    inner = 28
    k = max(8, int(round(inner * f)))
    if side == "top":
        m[2 : 2 + k, 2:30] = 1.0
    elif side == "bottom":
        m[30 - k : 30, 2:30] = 1.0
    elif side == "left":
        m[2:30, 2 : 2 + k] = 1.0
    else:
        m[2:30, 30 - k : 30] = 1.0
    return m


def _augment_glyph_np(u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    g = u8.astype(np.float32) / 255.0
    # Slight random shift (±2px) to build invariance to slicing & tear-edge misalignment
    dy = int(rng.integers(-2, 3))
    dx = int(rng.integers(-2, 3))
    if dy != 0 or dx != 0:
        out = np.zeros_like(g)
        ys0, ys1 = max(0, -dy), min(32, 32 - dy)
        xs0, xs1 = max(0, -dx), min(32, 32 - dx)
        yd0, yd1 = max(0, dy), min(32, 32 + dy)
        xd0, xd1 = max(0, dx), min(32, 32 + dx)
        out[yd0:yd1, xd0:xd1] = g[ys0:ys1, xs0:xs1]
        g = out
    # Contrast / pen-weight gamma jitter + light parchment speckle
    gamma = float(rng.uniform(0.75, 1.35))
    g = np.clip(g, 0.0, 1.0) ** gamma
    if rng.random() < 0.35:
        noise = rng.normal(0.0, 0.035, g.shape).astype(np.float32)
        g = np.clip(g + noise, 0.0, 1.0)
    return g


def _build_tensor_batch(
    glyphs: list[np.ndarray],
    mask: np.ndarray,
    *,
    augment: bool,
    rng: np.random.Generator,
    att: np.ndarray | None = None,
) -> torch.Tensor:
    B = len(glyphs)
    arr = np.empty((B, 3, 32, 32), dtype=np.float32)
    ym = _Y_RAMP * mask
    ink_gate = mask * att if att is not None else mask
    for i, u8 in enumerate(glyphs):
        g = _augment_glyph_np(u8, rng) if augment else (u8.astype(np.float32) / 255.0)
        arr[i, 0] = g * ink_gate
        arr[i, 1] = mask
        arr[i, 2] = ym
    return torch.from_numpy(arr)


def _supcon_loss(embs: torch.Tensor, labels: torch.Tensor, temp: float = 0.09) -> torch.Tensor:
    """Supervised Contrastive Loss pushing same-scroll same-char glyphs together under shared tear masks."""
    B = embs.shape[0]
    sim = (embs @ embs.T) / temp
    eye = torch.eye(B, device=embs.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos_mask = (labels[:, None] == labels[None, :]) & (~eye)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(dim=1).clamp(min=1)
    loss_i = -(log_prob * pos_mask.float()).sum(dim=1) / pos_cnt.float()
    valid = pos_mask.sum(dim=1) > 0
    return loss_i[valid].mean() if valid.any() else loss_i.mean()


@torch.no_grad()
def _eval_unseen_scrolls(
    model: nn.Module,
    val_scrolls: dict[str, dict[str, list[np.ndarray]]],
    rng: np.random.Generator,
) -> dict[str, float]:
    """Evaluate strict same-scroll torn-glyph retrieval (`top 55%` & `bottom 55%`) on completely unseen scrolls!"""
    model.eval()
    stats: dict[str, list[float]] = {
        "full_t1": [], "full_t5": [], "top_t1": [], "top_t5": [], "bot_t1": [], "bot_t5": [],
        "jag_t1": [], "jag_t5": [], "diag_t1": [], "diag_t5": [],
    }
    for sid, cmap in val_scrolls.items():
        chars = [c for c, gs in cmap.items() if len(gs) >= 4]
        if len(chars) < 10:
            continue
        # First half of instances -> bank prototypes; second half -> held-out queries
        bank_u8: dict[str, list[np.ndarray]] = {}
        queries: list[tuple[str, np.ndarray]] = []
        for c in chars:
            gs = cmap[c]
            mid = max(2, len(gs) // 2)
            bank_u8[c] = gs[:mid][:5]
            for q in gs[mid:][:3]:
                queries.append((c, q))
        if not queries:
            continue

        eval_modes = [
            ("full", "full", 1.0, "full_t1", "full_t5"),
            ("top", "top", 0.55, "top_t1", "top_t5"),
            ("bot", "bottom", 0.55, "bot_t1", "bot_t5"),
        ]
        if _GLYPH_MASKS is not None:
            eval_modes += [("jag", "jagged", 0.55, "jag_t1", "jag_t5"), ("diag", "diagonal", 0.0, "diag_t1", "diag_t5")]
        for mode, side, frac, k1, k5 in eval_modes:
            att = None
            if side == "jagged":
                mask, att, _ = _GLYPH_MASKS.sample_glyph_tear_mask(
                    rng, 32, family="jagged_side", side=("top" if rng.random() < 0.5 else "bottom"), frac=frac
                )
            elif side == "diagonal":
                mask, att, _ = _GLYPH_MASKS.sample_glyph_tear_mask(rng, 32, family="diagonal")
            else:
                mask = _sample_tear_mask(rng, side=side, frac=frac)
            # Build mean bank embedding per character under this tear mask
            b_chars = sorted(bank_u8.keys())
            all_b_imgs: list[np.ndarray] = []
            slices: list[tuple[int, int]] = []
            for c in b_chars:
                s0 = len(all_b_imgs)
                all_b_imgs.extend(bank_u8[c])
                slices.append((s0, len(all_b_imgs)))
            b_embs = model(_build_tensor_batch(all_b_imgs, mask, augment=False, rng=rng, att=att))
            proto_list = []
            for s0, s1 in slices:
                pe = b_embs[s0:s1].mean(dim=0)
                proto_list.append(F.normalize(pe, p=2, dim=0))
            P = torch.stack(proto_list, dim=0)  # (C, D)

            q_embs = model(_build_tensor_batch([q for _, q in queries], mask, augment=False, rng=rng, att=att))
            sims = (q_embs @ P.T).cpu().numpy()
            t1 = 0
            t5 = 0
            for qi, (true_c, _) in enumerate(queries):
                order = np.argsort(-sims[qi])
                preds = [b_chars[j] for j in order[:5]]
                if preds[0] == true_c:
                    t1 += 1
                if true_c in preds:
                    t5 += 1
            stats[k1].append(t1 / len(queries))
            stats[k5].append(t5 / len(queries))
    return {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in stats.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-pkl", type=Path, required=True)
    ap.add_argument("--real-pkl", type=Path, default=None, help="Optional real medieval parchment crops for SimCLR view-consistency")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", type=str, default="masked_glyph_cnn_v1")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--steps-per-epoch", type=int, default=90)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--legacy-masks",
        action="store_true",
        help="Train with the original axis-aligned rectangular tear masks only (pre-Phase-5.3e behaviour)",
    )
    args = ap.parse_args()
    print(
        f"[GlyphCNN] Tear masks: {'legacy rectangles' if (args.legacy_masks or _GLYPH_MASKS is None) else 'Phase 5.3e realistic glyph_masks'}",
        flush=True,
    )

    torch.set_num_threads(max(1, args.threads))
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    t0 = time.perf_counter()
    with args.data_pkl.open("rb") as fh:
        payload = pickle.load(fh)
    records = payload["records"]
    print(f"[GlyphCNN] Loaded {len(records):,} exact-aligned glyph crops in {time.perf_counter()-t0:.2f}s", flush=True)

    real_crops: list[np.ndarray] = []
    if args.real_pkl and args.real_pkl.exists():
        with args.real_pkl.open("rb") as fh:
            rrecs = pickle.load(fh)["records"]
        real_crops = [r["glyph_u8"] for r in rrecs]
        print(f"[GlyphCNN] Loaded {len(real_crops):,} real parchment crops for masked SimCLR domain adaptation", flush=True)

    # Group strictly by scroll_id -> char -> list[32x32 uint8] for scroll-disjoint train/val split!
    by_scroll: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    scroll_script: dict[str, str] = {}
    for rec in records:
        by_scroll[rec["scroll_id"]][rec["char"]].append(rec["glyph_u8"])
        scroll_script[rec["scroll_id"]] = rec["script"]

    # Hold out ~14% of scrolls stratified by script for zero-leakage validation
    by_sc_sids: dict[str, list[str]] = defaultdict(list)
    for sid, sc in sorted(scroll_script.items()):
        if sum(1 for gs in by_scroll[sid].values() if len(gs) >= 3) >= 8:
            by_sc_sids[sc].append(sid)

    val_sids: set[str] = set()
    for sc, sids in sorted(by_sc_sids.items()):
        rng.shuffle(sids)
        n_val = max(1, min(4, int(round(len(sids) * 0.14))))
        val_sids.update(sids[:n_val])

    val_scrolls = {sid: by_scroll[sid] for sid in val_sids}
    # Build eligible `(scroll_id, char)` training classes with >= 2 glyph crops
    train_classes: list[tuple[str, str, list[np.ndarray]]] = []
    train_by_scroll: dict[str, list[int]] = defaultdict(list)
    for sid, cmap in sorted(by_scroll.items()):
        if sid in val_sids:
            continue
        for ch, gs in sorted(cmap.items()):
            if len(gs) >= 2:
                idx = len(train_classes)
                train_classes.append((sid, ch, gs))
                train_by_scroll[sid].append(idx)

    eligible_train_scrolls = [sid for sid, idxs in train_by_scroll.items() if len(idxs) >= 6]
    print(
        f"[GlyphCNN] Scroll-disjoint split: train={len(eligible_train_scrolls)} scrolls ({len(train_classes)} classes) | "
        f"val={len(val_scrolls)} scrolls",
        flush=True,
    )

    model = MaskedGlyphNet(embed_dim=64)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[GlyphCNN] MaskedGlyphNet params={n_params:,} (~{n_params*4/1e6:.2f} MB fp32)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-4)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for _step in range(args.steps_per_epoch):
            # Sample 4 scrolls x 8 distinct chars x 4 crops = 128 glyphs per batch
            # Hard negatives come from the SAME scroll under the EXACT SAME tear mask!
            chosen_sids = rng.choice(eligible_train_scrolls, size=min(4, len(eligible_train_scrolls)), replace=False)
            batch_imgs: list[np.ndarray] = []
            batch_labels: list[int] = []
            lbl_id = 0
            for sid in chosen_sids:
                c_idxs = train_by_scroll[str(sid)]
                pick = rng.choice(c_idxs, size=min(8, len(c_idxs)), replace=False)
                for ci in pick:
                    _, _, gs = train_classes[int(ci)]
                    k_take = 4
                    g_idxs = rng.choice(len(gs), size=k_take, replace=(len(gs) < k_take))
                    for gi in g_idxs:
                        batch_imgs.append(gs[int(gi)])
                        batch_labels.append(lbl_id)
                    lbl_id += 1

            mask, att = _sample_train_mask(rng, legacy=args.legacy_masks)
            xb = _build_tensor_batch(batch_imgs, mask, augment=True, rng=rng, att=att)
            yb = torch.tensor(batch_labels, dtype=torch.long)

            opt.zero_grad()
            embs = model(xb)
            loss = _supcon_loss(embs, yb, temp=0.09)
            # Optional real-parchment self-supervised masked view-consistency (bridges real parchment ink domain!)
            if real_crops and (_step % 2 == 0):
                r_idx = rng.choice(len(real_crops), size=32, replace=False)
                r_imgs = [real_crops[int(i)] for i in r_idx]
                r_mask, r_att = _sample_train_mask(rng, legacy=args.legacy_masks)
                v1 = model(_build_tensor_batch(r_imgs, r_mask, augment=True, rng=rng, att=r_att))
                v2 = model(_build_tensor_batch(r_imgs, r_mask, augment=True, rng=rng, att=r_att))
                r_embs = torch.cat([v1, v2], dim=0)
                r_lbls = torch.arange(32, dtype=torch.long).repeat(2)
                loss = loss + 0.35 * _supcon_loss(r_embs, r_lbls, temp=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())

        sched.step()
        if ep in (1, 5, 10, 15, 20, args.epochs) or ep % 4 == 0:
            vm = _eval_unseen_scrolls(model, val_scrolls, np.random.default_rng(123))
            comb = 0.35 * vm["top_t1"] + 0.35 * vm["bot_t1"] + 0.15 * vm["top_t5"] + 0.15 * vm["bot_t5"]
            print(
                f"  [Ep {ep:02d}/{args.epochs}] loss={ep_loss/args.steps_per_epoch:.4f} | "
                f"val full={vm['full_t1']*100:4.1f}%/{vm['full_t5']*100:4.1f}% | "
                f"top55={vm['top_t1']*100:4.1f}%/{vm['top_t5']*100:4.1f}% | "
                f"bot55={vm['bot_t1']*100:4.1f}%/{vm['bot_t5']*100:4.1f}% | "
                f"jag55={vm['jag_t1']*100:4.1f}%/{vm['jag_t5']*100:4.1f}% | "
                f"diag={vm['diag_t1']*100:4.1f}%/{vm['diag_t5']*100:4.1f}% | "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if comb > best_score:
                best_score = comb
                best_metrics = vm
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / f"{args.name}.onnx"
    meta_path = args.out_dir / f"{args.name}.json"

    dummy = torch.randn(2, 3, 32, 32, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["embed"],
        dynamic_axes={"input": {0: "batch"}, "embed": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    meta = {
        "name": args.name,
        "embed_dim": 64,
        "input_shape": [3, 32, 32],
        "channels": ["masked_ink", "mask", "y_coord_masked"],
        "tear_masks": "legacy_rect" if (args.legacy_masks or _GLYPH_MASKS is None) else "phase5_3e_glyph_masks",
        "n_params": n_params,
        "onnx_mb": round(onnx_path.stat().st_size / 1e6, 3),
        "train_scrolls": len(eligible_train_scrolls),
        "val_scrolls": len(val_scrolls),
        "best_val_metrics": best_metrics,
        "train_minutes": round((time.perf_counter() - t0) / 60.0, 2),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[GlyphCNN] Exported {onnx_path} ({meta['onnx_mb']} MB) | "
        f"best_val={best_metrics} | total={meta['train_minutes']} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
