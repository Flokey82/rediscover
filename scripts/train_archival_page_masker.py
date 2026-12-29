"""Train a Lightweight Archival Page-Masking Model (MobileNetV3-Large FPN-UNet -> ONNX).

Predicts 5 semantic archival classes at 384x384 in ~15ms on CPU (ONNX) / ~2ms on GPU:
  0: background        (dark velvet mat, tabletop, studio backdrop)
  1: primary_page      (intended page(s) to transcribe)
  2: facing_bleed      (partial adjacent facing-page sliver across spine — discard)
  3: archive_artifact  (scale rulers, library footer banners, color bars, clips)
  4: spine_gutter      (binding crease ribbon separating primary/bleed or L/R folios)

Trained strictly on 100% open PDM 1.0 / CC-BY-4.0 datasets (`data/ft_page_masker_v1`),
producing clean open-provenance weights (~6-13 MB ONNX + PyTorch state_dict) suitable
for Hugging Face release (`frohrweck/archival-page-masker-v1`).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

CLASS_NAMES = [
    "background",
    "primary_page",
    "facing_bleed",
    "archive_artifact",
    "spine_gutter",
]
NUM_CLASSES = len(CLASS_NAMES)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ArchivalPageMaskerNet(nn.Module):
    """Compact MobileNetV3-Large + FPN-UNet semantic segmenter (~3.5M params, ~13 MB FP32 ONNX)."""

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True, fpn_ch: int = 96):
        super().__init__()
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_large(weights=weights)
        feats = backbone.features
        # MobileNetV3-Large multi-scale stages:
        #   s1 (stride 2):  feats[0:2]   -> 16 ch
        #   s2 (stride 4):  feats[2:4]   -> 24 ch
        #   s3 (stride 8):  feats[4:7]   -> 40 ch
        #   s4 (stride 16): feats[7:13]  -> 112 ch
        #   s5 (stride 32): feats[13:]   -> 960 ch
        self.stage1 = nn.Sequential(*feats[0:2])
        self.stage2 = nn.Sequential(*feats[2:4])
        self.stage3 = nn.Sequential(*feats[4:7])
        self.stage4 = nn.Sequential(*feats[7:13])
        self.stage5 = nn.Sequential(*feats[13:])

        self.lat5 = ConvBNAct(960, fpn_ch, k=1)
        self.lat4 = ConvBNAct(112, fpn_ch, k=1)
        self.lat3 = ConvBNAct(40, fpn_ch, k=1)
        self.lat2 = ConvBNAct(24, fpn_ch, k=1)
        self.lat1 = ConvBNAct(16, fpn_ch // 2, k=1)

        self.smooth4 = ConvBNAct(fpn_ch, fpn_ch, k=3)
        self.smooth3 = ConvBNAct(fpn_ch, fpn_ch, k=3)
        self.smooth2 = ConvBNAct(fpn_ch, fpn_ch, k=3)
        self.smooth1 = ConvBNAct(fpn_ch + fpn_ch // 2, fpn_ch // 2, k=3)

        self.head = nn.Sequential(
            ConvBNAct(fpn_ch // 2, fpn_ch // 2, k=3),
            nn.Conv2d(fpn_ch // 2, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)

        p5 = self.lat5(c5)
        p4 = self.smooth4(self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        p1_in = torch.cat(
            [self.lat1(c1), F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)],
            dim=1,
        )
        p1 = self.smooth1(p1_in)
        logits = self.head(p1)
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


class PageMaskDataset(Dataset):
    def __init__(self, split_dir: Path, augment: bool = False):
        self.img_paths = sorted((split_dir / "images").glob("*.jpg"))
        self.msk_dir = split_dir / "masks"
        self.augment = augment

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ip = self.img_paths[idx]
        mp = self.msk_dir / f"{ip.stem}.png"
        pil_im = Image.open(ip).convert("RGB")
        if self.augment and random.random() < 0.25:
            pil_im = pil_im.filter(ImageFilter.GaussianBlur(radius=0.8))
        rgb = np.array(pil_im, dtype=np.uint8)
        msk = np.array(Image.open(mp), dtype=np.uint8)

        if self.augment:
            # Horizontal flip (keeps left/right spine bleed balanced!)
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                msk = np.ascontiguousarray(msk[:, ::-1])
            # Vertical flip (20% — handles upside-down / 180 deg pages!)
            if random.random() < 0.20:
                rgb = np.ascontiguousarray(rgb[::-1, :])
                msk = np.ascontiguousarray(msk[::-1, :])
            # Photometric jitter
            if random.random() < 0.6:
                gain = random.uniform(0.85, 1.15)
                bias = random.uniform(-14.0, 14.0)
                rgb = np.clip(rgb.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

        x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x_t = torch.from_numpy(x.transpose(2, 0, 1))
        y_t = torch.from_numpy(msk.astype(np.int64))
        return x_t, y_t


def multiclass_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(targets.clamp(0, NUM_CLASSES - 1), num_classes=NUM_CLASSES).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * one_hot).sum(dim=dims)
    denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
    # Only average over classes present in the batch
    present = one_hot.sum(dim=dims) > 0
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice[present].mean()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            preds = logits.argmax(dim=1).cpu().numpy().ravel()
            gt = y.numpy().ravel()
            valid = (gt >= 0) & (gt < NUM_CLASSES)
            idx = gt[valid] * NUM_CLASSES + preds[valid]
            conf += np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

    ious: dict[str, float] = {}
    for c, name in enumerate(CLASS_NAMES):
        tp = conf[c, c]
        fp = conf[:, c].sum() - tp
        fn = conf[c, :].sum() - tp
        denom = tp + fp + fn
        ious[name] = round(float(tp / denom), 4) if denom > 0 else 1.0
    miou = round(float(np.mean(list(ious.values()))), 4)
    pixel_acc = round(float(np.trace(conf) / max(1, conf.sum())), 4)
    return {"mIoU": miou, "pixel_acc": pixel_acc, "per_class_iou": ious}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-name", default="archival_page_masker_v1")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PageMaskDataset(data_dir / "train", augment=True)
    val_ds = PageMaskDataset(data_dir / "val", augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print(f"[DATA] train={len(train_ds)} val={len(val_ds)}", flush=True)

    model = ArchivalPageMaskerNet(num_classes=NUM_CLASSES, pretrained=True, fpn_ch=96).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] ArchivalPageMaskerNet params={n_params / 1e6:.2f}M", flush=True)

    # Upweight thin/critical classes (facing_bleed, archive_artifact, spine_gutter)
    cls_weights = torch.tensor([0.8, 1.0, 2.2, 2.5, 3.0], dtype=torch.float32, device=device)
    ce_loss = nn.CrossEntropyLoss(weight=cls_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_miou = -1.0
    best_metrics: dict[str, Any] = {}
    best_ckpt = out_dir / f"{args.model_name}.pt"
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(x)
                loss = 0.55 * ce_loss(logits, y) + 0.45 * multiclass_dice_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        val_m = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        tag = ""
        if val_m["mIoU"] > best_miou:
            best_miou = val_m["mIoU"]
            best_metrics = val_m
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "image_size": args.size,
                    "fpn_ch": 96,
                    "val_metrics": val_m,
                },
                best_ckpt,
            )
            tag = " *BEST*"
        print(
            f"  ep {ep:02d}/{args.epochs} ({elapsed:5.1f}s) loss={tot_loss / max(1, n_b):.4f} "
            f"val_mIoU={val_m['mIoU']:.4f} acc={val_m['pixel_acc']:.4f} "
            f"IoUs={val_m['per_class_iou']}{tag}",
            flush=True,
        )

    # Export best checkpoint to portable ONNX (runs via onnxruntime on Windows CPU with zero PyTorch dep!)
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    model_cpu = ArchivalPageMaskerNet(num_classes=NUM_CLASSES, pretrained=False, fpn_ch=96)
    model_cpu.load_state_dict(ckpt["model_state"])
    model_cpu.eval()

    onnx_path = out_dir / f"{args.model_name}.onnx"
    dummy = torch.randn(1, 3, args.size, args.size)
    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        print(f"[ONNX] Exported -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:
        print(f"[ONNX WARN] Legacy export failed ({exc}), trying default export...", flush=True)
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
        )
        print(f"[ONNX] Exported -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    summary = {
        "architecture": "MobileNetV3-Large + 96ch FPN-UNet",
        "params_M": round(n_params / 1e6, 3),
        "image_size": args.size,
        "class_names": CLASS_NAMES,
        "best_val_metrics": best_metrics,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "train_seconds": round(time.time() - t0, 1),
        "onnx_mb": round(onnx_path.stat().st_size / 1e6, 2) if onnx_path.exists() else None,
        "provenance": "100% PDM 1.0 (UB Heidelberg, Bavarikon) + CC-BY-4.0 (Wellcome). ZERO TNA Prize Papers in training.",
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTRAINING COMPLETE -> {out_dir / 'training_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
