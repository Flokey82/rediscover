"""WSL2 PyTorch Trainer & ONNX Exporter for Wave B: MobileNetV3-Small Multi-Task Paleographic Router.

Runs inside WSL2 `~/kraken-venv` (PyTorch CPU, 6-8 threads, zero GPU contention!).
Reads pre-packed illumination-invariant `64 x W` soft-ink strips from `cnn_train_strips.pkl`,
trains a pretrained `MobileNetV3-Small` backbone with 4 multi-task heads + 128-D L2 scribe embedding
+ 25% online stitched mixed-script augmentation, and exports a single self-contained ONNX file
(`script_router_cnn_v1.onnx` + `script_router_cnn_v1.json`) for fast native Windows `onnxruntime` CPU!
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def _build_3ch_tensor(soft_hw: np.ndarray, *, out_h: int = 64, out_w: int = 256) -> torch.Tensor:
    """Convert `(64, 256)` float32 soft_ink in `[0,1]` into `(3, 64, 256)` `[soft_ink, |Sobel_x|, |Sobel_y|]` in `[-1,1]`."""
    t = torch.from_numpy(soft_hw).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    tp = F.pad(t, (1, 1, 1, 1), mode="reflect")
    gx = torch.abs(F.conv2d(tp, kx)).clamp(0.0, 2.0) * 0.5
    gy = torch.abs(F.conv2d(tp, ky)).clamp(0.0, 2.0) * 0.5
    stacked = torch.cat([t, gx, gy], dim=1).squeeze(0)  # (3, H, W)
    return (stacked - 0.5) / 0.5


def _crop_or_pad(u8: np.ndarray, out_h: int, out_w: int, rng: random.Random | None = None) -> np.ndarray:
    h, w = u8.shape[:2]
    f = u8.astype(np.float32) / 255.0
    canvas = np.zeros((out_h, out_w), dtype=np.float32)
    if h != out_h:
        # Fast bilinear resize via torch
        t = torch.from_numpy(f).unsqueeze(0).unsqueeze(0)
        nw = max(16, int(round(w * (out_h / max(1.0, float(h))))))
        f = F.interpolate(t, size=(out_h, nw), mode="bilinear", align_corners=False).squeeze().numpy()
        h, w = f.shape

    if w >= out_w:
        x0 = rng.randint(0, w - out_w) if rng is not None else (w - out_w) // 2
        canvas[:, :] = f[:, x0 : x0 + out_w]
    else:
        max_pad = out_w - w
        pad_l = rng.randint(0, max_pad) if rng is not None else max_pad // 2
        canvas[:, pad_l : pad_l + w] = f

    if rng is not None:
        # Mild paleographic augmentation (NO horizontal flip — preserves RTL/LTR chirality!)
        # 1. Mild vertical shift (+/- 4px)
        dy = rng.randint(-4, 4)
        if dy > 0:
            canvas = np.pad(canvas[:-dy, :], ((dy, 0), (0, 0)), mode="constant")
        elif dy < 0:
            canvas = np.pad(canvas[-dy:, :], ((0, -dy), (0, 0)), mode="constant")
        # 2. Mild gamma / ink contrast jitter
        if rng.random() < 0.7:
            gamma = rng.uniform(0.75, 1.32)
            canvas = np.power(np.clip(canvas, 0.0, 1.0), gamma)
        # 3. Mild random ink scale jitter
        if rng.random() < 0.5:
            canvas = np.clip(canvas * rng.uniform(0.82, 1.15), 0.0, 1.0)
        # 4. Occasional small torn/stain patch cutout (simulates Genizah/papyrus holes!)
        if rng.random() < 0.25:
            cw = rng.randint(10, 32)
            cx = rng.randint(0, max(0, out_w - cw))
            canvas[:, cx : cx + cw] = 0.0
    return canvas


class PaleographicStripDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        out_h: int = 64,
        out_w: int = 256,
        n_scripts: int = 5,
        cent_mu: float = 13.0,
        cent_sd: float = 5.0,
        train: bool = True,
        mixed_prob: float = 0.22,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.out_h = out_h
        self.out_w = out_w
        self.n_scripts = n_scripts
        self.cent_mu = cent_mu
        self.cent_sd = cent_sd
        self.train = train
        self.mixed_prob = mixed_prob if train else 0.0
        self.rng = random.Random(seed)

        self.by_script: dict[int, list[int]] = defaultdict(list)
        for i, r in enumerate(records):
            self.by_script[int(r["script_idx"])].append(i)
        self.avail_scripts = [s for s, idxs in self.by_script.items() if len(idxs) >= 4]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        s_idx = int(r["script_idx"])

        # Online stitched mixed-script training sample (left 128px script A + right 128px script B!)
        if self.train and len(self.avail_scripts) >= 2 and self.rng.random() < self.mixed_prob:
            other_scripts = [s for s in self.avail_scripts if s != s_idx]
            s2 = self.rng.choice(other_scripts)
            r2 = self.records[self.rng.choice(self.by_script[s2])]
            half_w = self.out_w // 2
            c1 = _crop_or_pad(r["strip_u8"], self.out_h, half_w, self.rng)
            c2 = _crop_or_pad(r2["strip_u8"], self.out_h, half_w, self.rng)
            stitched = np.concatenate([c1, c2], axis=1)
            x = _build_3ch_tensor(stitched, out_h=self.out_h, out_w=self.out_w)
            y_sc = torch.zeros(self.n_scripts, dtype=torch.float32)
            y_sc[s_idx] = 1.0
            y_sc[s2] = 1.0
            return {
                "x": x,
                "y_route": torch.tensor(0, dtype=torch.long),
                "y_script": y_sc,
                "y_region": torch.tensor(0, dtype=torch.long),
                "y_cent": torch.tensor(0.0, dtype=torch.float32),
                "route_mask": torch.tensor(0.0, dtype=torch.float32),
                "hand_idx": torch.tensor(-1, dtype=torch.long),
            }

        canvas = _crop_or_pad(r["strip_u8"], self.out_h, self.out_w, self.rng if self.train else None)
        x = _build_3ch_tensor(canvas, out_h=self.out_h, out_w=self.out_w)
        y_sc = torch.zeros(self.n_scripts, dtype=torch.float32)
        y_sc[s_idx] = 1.0
        yc = (float(r["century"]) - self.cent_mu) / max(1.0, self.cent_sd)
        return {
            "x": x,
            "y_route": torch.tensor(int(r["route_idx"]), dtype=torch.long),
            "y_script": y_sc,
            "y_region": torch.tensor(int(r["region_idx"]), dtype=torch.long),
            "y_cent": torch.tensor(yc, dtype=torch.float32),
            "route_mask": torch.tensor(1.0, dtype=torch.float32),
            "hand_idx": torch.tensor(int(r["hand_idx"]), dtype=torch.long),
        }


class MobileNetV3PaleographicRouter(nn.Module):
    def __init__(
        self,
        *,
        n_routes: int,
        n_scripts: int,
        n_regions: int,
        embed_dim: int = 128,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base = mobilenet_v3_small(weights=weights)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(576, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.Hardswish(),
        )
        self.head_route = nn.Linear(embed_dim, n_routes)
        self.head_script = nn.Linear(embed_dim, n_scripts)
        self.head_region = nn.Linear(embed_dim, n_regions)
        self.head_cent = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.pool(self.features(x))
        emb = self.embed_head(f)
        emb_norm = F.normalize(emb, p=2, dim=1)
        return (
            self.head_route(emb),
            self.head_script(emb),
            self.head_region(emb),
            self.head_cent(emb),
            emb_norm,
        )


def _supcon_hand_loss(emb_norm: torch.Tensor, hand_idx: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    """Supervised contrastive pull/push across crops from the same manuscript/hand inside a batch."""
    valid = hand_idx >= 0
    if int(valid.sum()) < 4:
        return torch.tensor(0.0, dtype=emb_norm.dtype)
    e = emb_norm[valid]
    h = hand_idx[valid]
    sim = (e @ e.T) / temp
    n = len(h)
    eye = torch.eye(n, dtype=torch.bool)
    pos_mask = (h.unsqueeze(0) == h.unsqueeze(1)) & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not bool(has_pos.any()):
        return torch.tensor(0.0, dtype=emb_norm.dtype)
    # Mask self-similarity
    sim_masked = sim.masked_fill(eye, -1e4)
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    pos_cnt = pos_mask.float().sum(dim=1).clamp(min=1.0)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_cnt
    return -mean_log_pos[has_pos].mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-pkl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", default="script_router_cnn_v1")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    t0 = time.perf_counter()
    with args.data_pkl.open("rb") as fh:
        payload = pickle.load(fh)

    routes: list[str] = payload["routes"]
    scripts: list[str] = payload["scripts"]
    regions: list[str] = payload["regions"]
    records: list[dict[str, Any]] = payload["records"]
    print(f"[CNN] Loaded {len(records)} soft-ink line strips in {time.perf_counter()-t0:.2f}s", flush=True)

    # Assign integer hand_idx and create a manuscript-disjoint 10% validation split per route!
    hand_ids = sorted({str(r["hand_id"]) for r in records})
    hand_to_idx = {hid: i for i, hid in enumerate(hand_ids)}
    for r in records:
        r["hand_idx"] = hand_to_idx[str(r["hand_id"])]

    hands_by_route: dict[int, list[str]] = defaultdict(list)
    seen_h: set[tuple[int, str]] = set()
    for r in records:
        key = (int(r["route_idx"]), str(r["hand_id"]))
        if key not in seen_h:
            seen_h.add(key)
            hands_by_route[key[0]].append(key[1])

    rng = random.Random(args.seed)
    val_hands: set[str] = set()
    for r_i, hlist in hands_by_route.items():
        rng.shuffle(hlist)
        n_val = max(1, int(round(len(hlist) * 0.12))) if len(hlist) >= 4 else 0
        val_hands.update(hlist[:n_val])

    train_recs = [r for r in records if str(r["hand_id"]) not in val_hands]
    val_recs = [r for r in records if str(r["hand_id"]) in val_hands]
    print(f"[CNN] Manuscript-disjoint split: train={len(train_recs)} lines ({len(hand_ids)-len(val_hands)} hands) | val={len(val_recs)} lines ({len(val_hands)} hands)", flush=True)

    cents = np.array([float(r["century"]) for r in train_recs], dtype=np.float32)
    cent_mu = float(np.mean(cents))
    cent_sd = max(1.0, float(np.std(cents)))

    # Balanced inverse-sqrt route class weights
    r_counts = np.bincount([int(r["route_idx"]) for r in train_recs], minlength=len(routes)).astype(np.float32)
    class_w = np.where(r_counts > 0, (r_counts.max() / np.maximum(1.0, r_counts)) ** 0.5, 1.0)
    class_w = (class_w / np.mean(class_w[r_counts > 0])).astype(np.float32)
    class_w_t = torch.from_numpy(class_w)

    train_ds = PaleographicStripDataset(
        train_recs,
        n_scripts=len(scripts),
        cent_mu=cent_mu,
        cent_sd=cent_sd,
        train=True,
        mixed_prob=0.22,
        seed=args.seed,
    )
    val_ds = PaleographicStripDataset(
        val_recs,
        n_scripts=len(scripts),
        cent_mu=cent_mu,
        cent_sd=cent_sd,
        train=False,
        seed=args.seed + 1,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MobileNetV3PaleographicRouter(
        n_routes=len(routes),
        n_scripts=len(scripts),
        n_regions=len(regions),
        embed_dim=128,
        pretrained=True,
    )

    ce_route = nn.CrossEntropyLoss(weight=class_w_t, reduction="none", label_smoothing=0.05)
    ce_region = nn.CrossEntropyLoss(reduction="none")
    bce_script = nn.BCEWithLogitsLoss()
    huber_cent = nn.SmoothL1Loss(reduction="none")

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    def _make_opt(unfreeze: bool) -> torch.optim.Optimizer:
        for p in model.features.parameters():
            p.requires_grad = unfreeze
        if not unfreeze:
            head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
            return torch.optim.AdamW(head_params, lr=3.0e-3, weight_decay=1.0e-2)
        return torch.optim.AdamW(
            [
                {"params": model.features.parameters(), "lr": 6.5e-4, "weight_decay": 1.0e-2},
                {"params": [p for n, p in model.named_parameters() if not n.startswith("features.")], "lr": 2.0e-3, "weight_decay": 1.0e-2},
            ]
        )

    opt = _make_opt(unfreeze=False)
    sched = None
    t_tr = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        if ep == args.warmup_epochs + 1:
            opt = _make_opt(unfreeze=True)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - args.warmup_epochs), eta_min=5e-5)

        model.train()
        ep_loss = 0.0
        n_b = 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            r_log, s_log, g_log, c_pred, emb = model(batch["x"])
            rm = batch["route_mask"]
            rm_sum = rm.sum().clamp(min=1.0)

            loss_r = (ce_route(r_log, batch["y_route"]) * rm).sum() / rm_sum
            loss_s = bce_script(s_log, batch["y_script"])
            loss_g = (ce_region(g_log, batch["y_region"]) * rm).sum() / rm_sum
            loss_c = (huber_cent(c_pred.squeeze(1), batch["y_cent"]) * rm).sum() / rm_sum
            loss_con = _supcon_hand_loss(emb, batch["hand_idx"])

            loss = 1.0 * loss_r + 1.8 * loss_s + 0.45 * loss_g + 0.30 * loss_c + 0.25 * loss_con
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1

        if sched is not None:
            sched.step()

        # Manuscript-disjoint validation accuracy
        model.eval()
        val_ok, val_s_ok, val_tot = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                r_log, s_log, _g, _c, _e = model(batch["x"])
                pr = torch.argmax(r_log, dim=1)
                ps = torch.argmax(torch.sigmoid(s_log), dim=1)
                ts = torch.argmax(batch["y_script"], dim=1)
                val_ok += int((pr == batch["y_route"]).sum().item())
                val_s_ok += int((ps == ts).sum().item())
                val_tot += len(pr)

        v_acc = val_ok / max(1, val_tot)
        vs_acc = val_s_ok / max(1, val_tot)
        comb = 0.60 * v_acc + 0.40 * vs_acc
        history.append({"epoch": ep, "loss": round(ep_loss / max(1, n_b), 4), "val_route_acc": round(v_acc, 4), "val_script_acc": round(vs_acc, 4)})
        print(
            f"  [Ep {ep:02d}/{args.epochs}] loss={ep_loss/max(1,n_b):.4f} | "
            f"val_route={v_acc*100:5.1f}% | val_script={vs_acc*100:5.1f}% | elapsed={time.perf_counter()-t_tr:.1f}s",
            flush=True,
        )
        min_ckpt_ep = max(args.warmup_epochs + 2, int(args.epochs * 0.65))
        if (ep >= min_ckpt_ep and comb >= best_score) or (best_state is None and ep >= args.warmup_epochs):
            best_score = comb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Build 128-D L2-normalized hand prototype bank across ALL training manuscripts!
    full_ds = PaleographicStripDataset(
        records,
        n_scripts=len(scripts),
        cent_mu=cent_mu,
        cent_sd=cent_sd,
        train=False,
    )
    full_loader = DataLoader(full_ds, batch_size=64, shuffle=False, num_workers=0)
    all_embs: list[np.ndarray] = []
    with torch.no_grad():
        for batch in full_loader:
            _r, _s, _g, _c, emb = model(batch["x"])
            all_embs.append(emb.cpu().numpy())
    E = np.vstack(all_embs)

    grouped: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        grouped[str(r["hand_id"])].append(i)
    protos: list[dict[str, Any]] = []
    proto_vecs: list[list[float]] = []
    for hid, idxs in sorted(grouped.items()):
        cvec = E[idxs].mean(axis=0)
        cvec = cvec / max(1e-6, float(np.linalg.norm(cvec)))
        ref = records[idxs[0]]
        protos.append(
            {
                "hand_id": hid,
                "label": str(ref.get("label") or hid),
                "route": routes[int(ref["route_idx"])],
                "script": scripts[int(ref["script_idx"])],
                "region": regions[int(ref["region_idx"])],
                "century": float(ref["century"]),
                "n_lines": len(idxs),
            }
        )
        proto_vecs.append([round(float(x), 5) for x in cvec.tolist()])

    # Export clean self-contained ONNX model (single file, no external data sidecar!)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / f"{args.name}.onnx"
    dummy = torch.randn(2, 3, 64, 256, dtype=torch.float32)
    # Try dynamo=False first (single self-contained ONNX file), fallback to dynamo=True + inline merge
    try:
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["route_logits", "script_logits", "region_logits", "cent_pred", "embed"],
            dynamic_axes={"input": {0: "batch"}, "route_logits": {0: "batch"}, "script_logits": {0: "batch"}, "region_logits": {0: "batch"}, "cent_pred": {0: "batch"}, "embed": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    except Exception as exc:
        print(f"[CNN] Legacy ONNX export fallback ({exc}), using dynamo exporter + single-file inline save...", flush=True)
        import onnx

        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["route_logits", "script_logits", "region_logits", "cent_pred", "embed"],
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=256)}},
            opset_version=18,
            dynamo=True,
        )
        m_onnx = onnx.load(str(onnx_path), load_external_data=True)
        onnx.save_model(m_onnx, str(onnx_path), save_as_external_data=False)
        ext_data = onnx_path.with_suffix(".onnx.data")
        if ext_data.exists():
            ext_data.unlink()

    meta_path = args.out_dir / f"{args.name}.json"
    meta = {
        "version": 3,
        "backend": "mobilenetv3_small_onnx",
        "name": args.name,
        "routes": routes,
        "scripts": scripts,
        "regions": regions,
        "in_h": 64,
        "in_w": 256,
        "embed_dim": 128,
        "cent_mu": cent_mu,
        "cent_sd": cent_sd,
        "hand_prototypes": protos,
        "hand_matrix": proto_vecs,
        "metadata": {
            "n_train_lines": len(train_recs),
            "n_val_lines": len(val_recs),
            "best_val_comb": round(best_score, 4),
            "train_sec": round(time.perf_counter() - t_tr, 1),
            "history": history,
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CNN] Exported {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) + {meta_path.name} "
        f"| prototypes={len(protos)} | best_val={best_score:.4f} | total={(time.perf_counter()-t_tr)/60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
