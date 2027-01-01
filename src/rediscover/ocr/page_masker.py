"""Portable ONNX Inference for Rediscover Archival Page-Masking Model.

Classifies every pixel of a historical manuscript scan into 5 archival regions
in ~15-30ms on pure CPU (via `onnxruntime`, zero PyTorch dependency required):

  0: background        (dark velvet studio mat, tabletop, scan backdrop)
  1: primary_page      (intended page(s) to transcribe, incl. interior folds)
  2: facing_bleed      (partial adjacent page sliver across spine — discard!)
  3: archive_artifact  (scale rulers, library footer banners, color bars, clips)
  4: spine_gutter      (binding crease ribbon separating primary/bleed or L/R)

Safety invariant:
  - Provides both soft pixel-level class probabilities AND a zero-crossing-guarded
    line filter (`filter_lines_with_page_mask`) so a folded single sheet is NEVER
    accidentally truncated even if the model has mild uncertainty on a deep fold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CLASS_NAMES: tuple[str, ...] = (
    "background",
    "primary_page",
    "facing_bleed",
    "archive_artifact",
    "spine_gutter",
)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_ONNX_PATH = Path(__file__).resolve().parents[3] / "data/models/archival_page_masker_v3.onnx"


@dataclass
class PageMaskPrediction:
    class_map: np.ndarray  # (H_small, W_small) uint8 in 0..4
    probs: np.ndarray  # (5, H_small, W_small) float32
    orig_w: int
    orig_h: int
    primary_bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in original pixels
    layout_type: str  # single_page | recto_with_bleed | verso_with_bleed | double_spread | multi_fragment | irregular_fragment
    class_fractions: dict[str, float] = field(default_factory=dict)
    fragment_bboxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    has_artifact: bool = False
    has_bleed: bool = False
    safe_to_strip_bleed: bool = False
    spine_x_norm: float | None = None
    bleed_side: str | None = None  # "left" | "right" | None


class ArchivalPageMasker:
    """Fast CPU/GPU ONNX runtime wrapper for `archival_page_masker_v1.onnx`."""

    def __init__(self, onnx_path: Path | str | None = None, *, input_size: int = 384):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path) if onnx_path else DEFAULT_ONNX_PATH
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Archival page-masker ONNX not found: {self.onnx_path}")
        self.input_size = int(input_size)
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, bgr: np.ndarray) -> PageMaskPrediction:
        if bgr is None or bgr.ndim < 2:
            raise ValueError("Expected non-empty BGR image")
        orig_h, orig_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...])

        logits = self.session.run([self.output_name], {self.input_name: x})[0][0]  # (5, S, S)
        # Stable softmax
        logits = logits - logits.max(axis=0, keepdims=True)
        exps = np.exp(logits)
        probs = exps / np.maximum(1e-8, exps.sum(axis=0, keepdims=True))
        class_map = probs.argmax(axis=0).astype(np.uint8)

        total_px = float(class_map.size)
        fracs = {name: round(float((class_map == idx).sum()) / total_px, 4) for idx, name in enumerate(CLASS_NAMES)}

        # Connected-component analysis on primary_page (separates multi-fragment mounts & ragged scraps
        # from proper bound codex pages so we NEVER accidentally crop fragments or dual spreads!)
        prim_mask = (class_map == 1).astype(np.uint8)
        sx = orig_w / float(self.input_size)
        sy = orig_h / float(self.input_size)
        n_cc, _labels, stats, _ = cv2.connectedComponentsWithStats(prim_mask, connectivity=8)
        min_frag_area = max(35, int(0.004 * total_px))
        comp_infos: list[tuple[int, tuple[int, int, int, int]]] = []
        for lbl in range(1, n_cc):
            cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
            if area < min_frag_area:
                continue
            bx0 = max(0, int(round(cx * sx)))
            by0 = max(0, int(round(cy * sy)))
            bx1 = min(orig_w, int(round((cx + cw) * sx)))
            by1 = min(orig_h, int(round((cy + ch) * sy)))
            comp_infos.append((area, (bx0, by0, bx1, by1)))
        comp_infos.sort(key=lambda t: t[0], reverse=True)
        fragment_bboxes = [bb for _a, bb in comp_infos]

        # Compute primary_bbox including spine_gutter (`class 1 | class 4`) so initial letters
        # sitting right against a binding gutter or inner ruling line are NEVER clipped!
        prim_with_guard = (class_map == 1) | (class_map == 4)
        ys, xs = np.where(prim_with_guard)
        if len(xs) >= 100:
            px0 = max(0, int(round(float(xs.min()) * sx)))
            py0 = max(0, int(round(float(ys.min()) * sy)))
            px1 = min(orig_w, int(round(float(xs.max() + 1) * sx)))
            py1 = min(orig_h, int(round(float(ys.max() + 1) * sy)))
        else:
            px0, py0, px1, py1 = 0, 0, orig_w, orig_h

        # Classify high-level layout & spine location with strict "Do No Harm" gating!
        bleed_mask = (class_map == 2)
        has_bleed = fracs["facing_bleed"] >= 0.018
        has_artifact = fracs["archive_artifact"] >= 0.015

        spine_x_norm: float | None = None
        spine_h_frac = 0.0
        spine_ys, spine_xs = np.where(class_map == 4)
        if len(spine_xs) >= 30:
            spine_x_norm = round(float(np.median(spine_xs)) / float(self.input_size), 4)
            # Use true vertical row coverage (not max-min span) so two disconnected dots cannot spoof a spine!
            spine_h_frac = float(len(np.unique(spine_ys))) / float(self.input_size)

        bleed_side: str | None = None
        bleed_touches_outer_edge = False
        bleed_width_norm = 0.0
        if has_bleed:
            # Thick bound codices (e.g., DigiVatLib) can exhibit a thin fore-edge block on the
            # opposite border alongside real facing-page bleed outside the spine. Anchor side
            # measurement to the detected tall spine when present so opposite-edge pixels never
            # flip `bleed_side` or inflate `bleed_width_norm` to ~1.0!
            s_w = self.input_size
            side_mask = bleed_mask
            if spine_x_norm is not None and spine_h_frac >= 0.42:
                if 0.03 <= spine_x_norm <= 0.34:
                    left_sub = bleed_mask.copy()
                    left_sub[:, int(round(min(1.0, spine_x_norm + 0.06) * s_w)) :] = False
                    if int(left_sub.sum()) >= int(0.010 * total_px):
                        bleed_side = "left"
                        side_mask = left_sub
                elif 0.66 <= spine_x_norm <= 0.97:
                    right_sub = bleed_mask.copy()
                    right_sub[:, : int(round(max(0.0, spine_x_norm - 0.06) * s_w))] = False
                    if int(right_sub.sum()) >= int(0.010 * total_px):
                        bleed_side = "right"
                        side_mask = right_sub

            b_xs = np.where(side_mask)[1]
            if len(b_xs) > 0:
                if bleed_side is None:
                    bleed_cx = float(b_xs.mean()) / float(s_w)
                    bleed_side = "left" if bleed_cx < 0.5 else "right"
                bleed_width_norm = (float(b_xs.max() - b_xs.min() + 1)) / float(s_w)
                # Require continuous bleed contact along >= 35% of the clipped outer border height
                # (prevents an interior margin patch that grazes 1 corner pixel from triggering!)
                edge_w = max(4, int(0.03 * s_w))
                edge_strip = side_mask[:, :edge_w] if bleed_side == "left" else side_mask[:, -edge_w:]
                edge_row_frac = float(edge_strip.any(axis=1).mean())
                bleed_touches_outer_edge = edge_row_frac >= 0.35

        # Check whether this is a multi-fragment conservation sheet (>= 3 pieces, or >= 2 pieces with
        # no central double-spread spine!) vs. a ragged single scrap vs. a proper bound codex page.
        prim_total_area = max(1, int(prim_mask.sum()))
        largest_comp_frac = (comp_infos[0][0] / float(prim_total_area)) if comp_infos else 0.0
        is_double_spread = (
            spine_x_norm is not None
            and 0.36 <= spine_x_norm <= 0.64
            and fracs["primary_page"] >= 0.40
            and spine_h_frac >= 0.45
        )
        is_multi_fragment = (len(comp_infos) >= 3) or (
            len(comp_infos) == 2
            and not is_double_spread
            and comp_infos[1][0] >= 0.12 * comp_infos[0][0]
        )

        # Compute solidity / fill-ratio of the primary bounding box to detect irregular torn scraps
        bbox_area_small = max(1.0, ((px1 - px0) / sx) * ((py1 - py0) / sy))
        prim_fill_ratio = float(prim_total_area) / bbox_area_small
        is_irregular_fragment = (
            not is_multi_fragment
            and not is_double_spread
            and (fracs["primary_page"] < 0.38 or prim_fill_ratio < 0.68)
        )

        # 4-Gate "Do No Harm" check: ONLY allow automatic facing-page bleed stripping on a proper
        # bound page with a dominant single primary page + outer-edge narrow bleed + tall spine gutter!
        spine_on_bleed_side = (
            spine_x_norm is not None
            and spine_h_frac >= 0.42
            and (
                (bleed_side == "left" and 0.03 <= spine_x_norm <= 0.34)
                or (bleed_side == "right" and 0.66 <= spine_x_norm <= 0.97)
            )
        )
        safe_to_strip_bleed = bool(
            has_bleed
            and not is_multi_fragment
            and not is_double_spread
            and bleed_touches_outer_edge
            and bleed_width_norm <= 0.34
            and (
                # Proper bound book page (recto/verso)
                (fracs["primary_page"] >= 0.35 and largest_comp_frac >= 0.85 and spine_on_bleed_side)
                # OR album-mounted fragment with blank guard-book leaf strictly outside spine (e.g. CUDL 19895)
                or (spine_on_bleed_side and fracs["facing_bleed"] <= 0.25 and largest_comp_frac >= 0.85)
            )
        )

        if is_multi_fragment:
            layout_type = "multi_fragment"
        elif is_double_spread:
            layout_type = "double_spread"
        elif safe_to_strip_bleed and bleed_side == "left":
            layout_type = "recto_with_bleed"
        elif safe_to_strip_bleed and bleed_side == "right":
            layout_type = "verso_with_bleed"
        elif is_irregular_fragment:
            layout_type = "irregular_fragment"
        else:
            layout_type = "single_page"

        return PageMaskPrediction(
            class_map=class_map,
            probs=probs,
            orig_w=orig_w,
            orig_h=orig_h,
            primary_bbox=(px0, py0, px1, py1),
            layout_type=layout_type,
            class_fractions=fracs,
            fragment_bboxes=fragment_bboxes,
            has_artifact=has_artifact,
            has_bleed=has_bleed,
            safe_to_strip_bleed=safe_to_strip_bleed,
            spine_x_norm=spine_x_norm,
            bleed_side=bleed_side,
        )

    def filter_lines(
        self,
        pred: PageMaskPrediction,
        lines: list[Any],
        *,
        bleed_prob_thresh: float = 0.55,
        artifact_prob_thresh: float = 0.55,
        max_spine_crossing_frac: float = 0.12,
    ) -> tuple[list[Any], list[Any], dict[str, Any]]:
        """Safely separate primary-page lines from facing-page bleed & archive ruler/banner text.

        Applies a zero-crossing safety check when `has_bleed` is True so a folded single sheet
        whose text runs continuously across an interior crease is NEVER truncated.
        """
        if not lines:
            return [], [], {"dropped": 0, "reason": "empty"}

        s = self.input_size
        sx = float(s) / float(max(1, pred.orig_w))
        sy = float(s) / float(max(1, pred.orig_h))

        # Check 4-gate safety AND zero-crossing safety across predicted spine_gutter
        bleed_allowed = pred.safe_to_strip_bleed
        if bleed_allowed and pred.spine_x_norm is not None:
            spine_px = pred.spine_x_norm * float(pred.orig_w)
            tol = 0.015 * float(pred.orig_w)
            valid = 0
            crossing = 0
            for ln in lines:
                bb = ln.get("bbox") if isinstance(ln, dict) else getattr(ln, "bbox", None)
                if bb and len(bb) == 4 and float(bb[2]) > float(bb[0]):
                    valid += 1
                    if float(bb[0]) < (spine_px - tol) and float(bb[2]) > (spine_px + tol):
                        crossing += 1
            if valid >= 4 and (crossing / float(valid)) > max_spine_crossing_frac:
                bleed_allowed = False

        kept: list[Any] = []
        dropped: list[Any] = []
        drop_reasons: dict[str, int] = {"facing_bleed": 0, "archive_artifact": 0}

        for ln in lines:
            bb = ln.get("bbox") if isinstance(ln, dict) else getattr(ln, "bbox", None)
            if not bb or len(bb) != 4:
                kept.append(ln)
                continue
            x0 = max(0, min(s - 1, int(round(float(bb[0]) * sx))))
            y0 = max(0, min(s - 1, int(round(float(bb[1]) * sy))))
            x1 = max(x0 + 1, min(s, int(round(float(bb[2]) * sx))))
            y1 = max(y0 + 1, min(s, int(round(float(bb[3]) * sy))))

            p_art = float(pred.probs[3, y0:y1, x0:x1].mean())
            p_bleed = float(pred.probs[2, y0:y1, x0:x1].mean())
            p_prim = float(pred.probs[1, y0:y1, x0:x1].mean())

            if pred.has_artifact and p_art >= artifact_prob_thresh and p_art > p_prim:
                dropped.append(ln)
                drop_reasons["archive_artifact"] += 1
            elif bleed_allowed and p_bleed >= bleed_prob_thresh and p_bleed > p_prim:
                dropped.append(ln)
                drop_reasons["facing_bleed"] += 1
            else:
                kept.append(ln)

        # Safety floor: never drop everything if primary page had almost no lines
        if len(kept) < 2 and len(lines) >= 4:
            return list(lines), [], {"dropped": 0, "reason": "safety_floor_kept_all"}

        return kept, dropped, {
            "layout_type": pred.layout_type,
            "spine_x_norm": pred.spine_x_norm,
            "bleed_side": pred.bleed_side,
            "bleed_allowed": bleed_allowed,
            "dropped": len(dropped),
            "drop_reasons": drop_reasons,
        }

    @staticmethod
    def render_overlay(bgr: np.ndarray, pred: PageMaskPrediction, alpha: float = 0.42) -> np.ndarray:
        """Render a clean color-coded QC overlay image for visual inspection."""
        # BGR palette: bg=dark gray, primary=green, bleed=red, artifact=amber/cyan, spine=magenta
        palette = np.array(
            [
                [30, 30, 30],      # 0 background
                [70, 190, 80],     # 1 primary_page (green)
                [60, 60, 235],     # 2 facing_bleed (red)
                [235, 190, 40],    # 3 archive_artifact (cyan-blue)
                [230, 60, 220],    # 4 spine_gutter (magenta)
            ],
            dtype=np.uint8,
        )
        color_small = palette[pred.class_map]
        color_full = cv2.resize(color_small, (pred.orig_w, pred.orig_h), interpolation=cv2.INTER_NEAREST)
        blended = cv2.addWeighted(bgr, 1.0 - alpha, color_full, alpha, 0)
        if pred.layout_type == "multi_fragment" and pred.fragment_bboxes:
            for bx0, by0, bx1, by1 in pred.fragment_bboxes:
                cv2.rectangle(blended, (bx0, by0), (bx1, by1), (60, 255, 100), 2)
        else:
            px0, py0, px1, py1 = pred.primary_bbox
            cv2.rectangle(blended, (px0, py0), (px1, py1), (60, 255, 100), 3)
        n_frags = len(pred.fragment_bboxes)
        label = (
            f"{pred.layout_type} (frags={n_frags}, strip_bleed={pred.safe_to_strip_bleed}) | "
            f"prim={pred.class_fractions['primary_page']:.2f} bleed={pred.class_fractions['facing_bleed']:.2f} art={pred.class_fractions['archive_artifact']:.2f}"
        )
        cv2.rectangle(blended, (8, 8), (min(pred.orig_w - 8, 1180), 48), (15, 15, 15), -1)
        cv2.putText(blended, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
        return blended
