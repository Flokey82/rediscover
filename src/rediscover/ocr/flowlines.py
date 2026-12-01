"""Flow-line reconstruction: per-word oriented boxes -> chained text lines (any angle / curved) -> straight ribbons.

Pipeline
  1. ink map + binarize, estimate glyph height
  2. structure-tensor local line orientation field (handles any angle, smooth curvature)
  3. orientation-adaptive closing merges letters into WORD blobs; each word gets an oriented box
  4. words are chained into text lines by mutual-best forward/backward links along local direction
  5. each chain is unrolled into a straight horizontal ribbon via remap along a smoothed centre curve
  6. ribbons grouped by mean direction -> stacked line images ready for HTR (0/180 ambiguity left to caller)

Benchmark note (2026-11-28, Kraken hebrew_biblia, PGP ground truth): on straight body text, Kraken's own
baseline segmentation beats ribbon recognition (e.g. T-S 10J6.5 trigram-F1 0.39 vs 0.29), so ribbons should be
used ONLY for curved / non-horizontal chains (marginalia wrapping around a folio edge), unioned with the
full-page read. Recognition of the leveled margins remains the bottleneck, not the geometry.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from rediscover.ocr.layout import compute_ink_darkness, isolate_parchment_clean


def _glyph_height(bin_img: np.ndarray) -> float:
    n, _, st, _ = cv2.connectedComponentsWithStats(bin_img)
    hs = [int(st[i, cv2.CC_STAT_HEIGHT]) for i in range(1, n)
          if st[i, cv2.CC_STAT_AREA] >= 12 and 5 <= st[i, cv2.CC_STAT_HEIGHT] <= 120]
    return float(np.median(hs)) if len(hs) >= 10 else 18.0


def orientation_field(ink: np.ndarray, gh: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (line_angle_rad in image coords, coherence 0..1)."""
    sm = cv2.GaussianBlur(ink, (0, 0), sigmaX=max(1.0, 0.6 * gh))
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    s2 = max(3.0, 2.2 * gh)
    j11 = cv2.GaussianBlur(gx * gx, (0, 0), s2)
    j22 = cv2.GaussianBlur(gy * gy, (0, 0), s2)
    j12 = cv2.GaussianBlur(gx * gy, (0, 0), s2)
    phi = 0.5 * np.arctan2(2 * j12, j11 - j22)  # dominant gradient direction
    coh = np.sqrt((j11 - j22) ** 2 + 4 * j12 ** 2) / np.maximum(j11 + j22, 1e-6)
    return phi + np.pi / 2.0, coh


def _oriented_close(bin_img: np.ndarray, ang: np.ndarray, length: int, nbins: int = 12) -> np.ndarray:
    out = np.zeros_like(bin_img)
    a_deg = (np.degrees(ang) % 180.0)
    for b in range(nbins):
        c = b * 180.0 / nbins
        k = np.zeros((length, length), np.uint8)
        r = length // 2
        dx, dy = math.cos(math.radians(c)) * r, math.sin(math.radians(c)) * r
        cv2.line(k, (int(round(r - dx)), int(round(r - dy))), (int(round(r + dx)), int(round(r + dy))), 1, 1)
        closed = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, k)
        d = np.abs(((a_deg - c) + 90.0) % 180.0 - 90.0)
        sel = d <= (90.0 / nbins + 0.01)
        out[sel] = np.maximum(out[sel], closed[sel])
    return out


def extract_words(bgr: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    ink = compute_ink_darkness(bgr, mask)
    p = float(np.percentile(ink, 93))
    thr = max(0.10, min(0.35, p * 0.85))
    b = (ink > thr).astype(np.uint8) * 255
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    gh = _glyph_height(b)
    ang, coh = orientation_field(ink, gh)
    merged = _oriented_close(b, ang, max(5, int(gh * 0.9) | 1))
    n, lab, st, cen = cv2.connectedComponentsWithStats(merged)
    words = []
    H, W = b.shape
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if area < 0.25 * gh * gh or max(bw, bh) > 0.6 * max(H, W) or area > 60 * gh * gh:
            continue
        x0, y0 = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP]
        sub = lab[y0:y0 + bh, x0:x0 + bw] == i
        ys, xs = np.nonzero(sub)
        ys = ys + y0
        xs = xs + x0
        a = ang[ys, xs]
        wts = coh[ys, xs] + 1e-3
        mean2 = math.atan2(float((wts * np.sin(2 * a)).sum()), float((wts * np.cos(2 * a)).sum())) / 2.0
        u = np.array([math.cos(mean2), math.sin(mean2)])
        cx, cy = float(xs.mean()), float(ys.mean())
        proj = (xs - cx) * u[0] + (ys - cy) * u[1]
        perp = -(xs - cx) * u[1] + (ys - cy) * u[0]
        lo, hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99))
        thick = float(np.percentile(perp, 95) - np.percentile(perp, 5))
        if thick > 4.0 * gh:  # stains / blots
            continue
        words.append({"c": np.array([cx, cy]), "u": u, "lo": lo, "hi": hi, "thick": thick,
                      "coh": float(wts.mean()), "bbox": [int(x0), int(y0), int(x0 + bw), int(y0 + bh)], "area": int(area)})
    return {"words": words, "glyph_h": gh, "ink": ink, "bin": b, "angle": ang, "coh": coh}


def chain_words(words: list[dict], gh: float, max_gap: float = 2.6, max_perp: float = 0.75, max_dang: float = 32.0) -> list[list[int]]:
    n = len(words)
    best: list[dict[int, tuple[float, int]]] = [dict() for _ in range(n)]
    C = np.array([w["c"] for w in words]) if n else np.zeros((0, 2))
    for i, wi in enumerate(words):
        u = wi["u"]
        nrm = np.array([-u[1], u[0]])
        d = C - wi["c"]
        along = d @ u
        perp = np.abs(d @ nrm)
        for s in (1, -1):
            cand = np.nonzero((s * along > 0) & (perp < max_perp * gh * 2.5))[0]
            bc, bj = 1e9, -1
            for j in cand:
                if j == i:
                    continue
                wj = words[j]
                uj = wj["u"] if float(wj["u"] @ u) >= 0 else -wj["u"]
                dang = math.degrees(math.acos(min(1.0, abs(float(uj @ u)))))
                if dang > max_dang:
                    continue
                # extent of j along u (approx using its own extent)
                ext_j = (wj["hi"] - wj["lo"]) / 2.0
                ext_i = (wi["hi"] if s > 0 else -wi["lo"])
                gap = s * along[j] - ext_i - ext_j
                if gap > max_gap * gh or gap < -1.0 * gh:
                    continue
                # perpendicular offset measured with mean direction (curvature tolerant)
                um = (u + uj) / max(1e-6, np.linalg.norm(u + uj))
                pj = abs(float(d[j] @ np.array([-um[1], um[0]])))
                if pj > max_perp * gh:
                    continue
                cost = 2.5 * pj + max(0.0, gap) + 0.03 * dang * gh
                if cost < bc:
                    bc, bj = cost, j
            if bj >= 0:
                best[i][s] = (bc, bj)
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for s, (_, j) in best[i].items():
            if any(jj == i for _, jj in best[j].values()):
                adj[i].add(j)
                adj[j].add(i)
    for i in range(n):  # keep at most 2 links
        if len(adj[i]) > 2:
            keep = sorted(adj[i], key=lambda j: np.linalg.norm(words[j]["c"] - words[i]["c"]))[:2]
            for j in adj[i] - set(keep):
                adj[j].discard(i)
            adj[i] = set(keep)
    seen = [False] * n
    chains: list[list[int]] = []
    for start in sorted(range(n), key=lambda k: len(adj[k])):
        if seen[start] or len(adj[start]) > 1:
            continue
        path, prev, cur = [], -1, start
        while cur >= 0 and not seen[cur]:
            seen[cur] = True
            path.append(cur)
            nxt = [j for j in adj[cur] if j != prev and not seen[j]]
            prev, cur = cur, (nxt[0] if nxt else -1)
        chains.append(path)
    for i in range(n):  # leftover cycles
        if not seen[i]:
            seen[i] = True
            chains.append([i])
    return chains


def _chain_end(words: list[dict], ch: list[int], at_end: bool, gh: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (endpoint position, outward unit direction) of a chain."""
    if len(ch) >= 2:
        a, b = (words[ch[-2]]["c"], words[ch[-1]]["c"]) if at_end else (words[ch[1]]["c"], words[ch[0]]["c"])
        d = b - a
        d = d / max(1e-6, np.linalg.norm(d))
    else:
        d = words[ch[0]]["u"] if at_end else -words[ch[0]]["u"]
    w = words[ch[-1] if at_end else ch[0]]
    u = w["u"] if float(w["u"] @ d) >= 0 else -w["u"]
    d = (d + u) / max(1e-6, np.linalg.norm(d + u))
    ext = w["hi"] if float(w["u"] @ d) >= 0 else -w["lo"]
    return w["c"] + d * ext, d


def merge_chains(words: list[dict], chains: list[list[int]], gh: float, max_gap: float = 4.5, max_perp: float = 1.0,
                 max_dang: float = 25.0, rounds: int = 4) -> list[list[int]]:
    """Join chain fragments whose endpoints continue each other's direction (bridges wide word gaps / curves)."""
    chains = [list(c) for c in chains]
    for _ in range(rounds):
        ends = []  # (chain_idx, at_end, pos, dir)
        for ci, ch in enumerate(chains):
            for at_end in (True, False):
                p, d = _chain_end(words, ch, at_end, gh)
                ends.append((ci, at_end, p, d))
        best: dict[tuple[int, bool], tuple[float, tuple[int, bool]]] = {}
        for ci, ae, p, d in ends:
            nrm = np.array([-d[1], d[0]])
            bc, bk = 1e9, None
            for cj, be, q, e in ends:
                if cj == ci:
                    continue
                v = q - p
                along = float(v @ d)
                perp = abs(float(v @ nrm))
                if along < -0.8 * gh or along > max_gap * gh or perp > max_perp * gh:
                    continue
                dang = math.degrees(math.acos(max(-1.0, min(1.0, float(-e @ d)))))  # other end points back at us
                if dang > max_dang:
                    continue
                cost = max(0.0, along) + 2.5 * perp + 0.05 * dang * gh
                if cost < bc:
                    bc, bk = cost, (cj, be)
            if bk is not None:
                best[(ci, ae)] = (bc, bk)
        pairs = []
        for k, (c, other) in best.items():
            if other in best and best[other][1] == k and k < other:
                pairs.append((c, k, other))
        if not pairs:
            break
        pairs.sort()
        used: set[int] = set()
        new_chains: list[list[int]] = []
        for _, (ci, ae), (cj, be) in pairs:
            if ci in used or cj in used:
                continue
            a = chains[ci] if ae else chains[ci][::-1]  # a ends at the joint
            b = chains[cj] if not be else chains[cj][::-1]  # b starts at the joint
            new_chains.append(a + b)
            used.update((ci, cj))
        new_chains.extend(ch for i, ch in enumerate(chains) if i not in used)
        chains = new_chains
    return chains


def _resample(pts: np.ndarray, step: float = 1.0) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    L = np.concatenate([[0], np.cumsum(seg)])
    if L[-1] < 2:
        return pts[:1]
    s = np.arange(0, L[-1], step)
    return np.stack([np.interp(s, L, pts[:, 0]), np.interp(s, L, pts[:, 1])], axis=1)


def unroll_chain(gray_or_bgr: np.ndarray, words: list[dict], chain: list[int], gh: float, height_mult: float = 2.6,
                 bg: tuple = (200, 190, 175)) -> tuple[np.ndarray, float]:
    """Unroll a chain of words along its centre curve -> (straight ribbon, mean direction deg)."""
    ws = [words[k] for k in chain]
    # consistent direction along chain
    if len(ws) >= 2:
        t0 = ws[1]["c"] - ws[0]["c"]
    else:
        t0 = ws[0]["u"]
    dirs = []
    prev = t0 / max(1e-6, np.linalg.norm(t0))
    for k, w in enumerate(ws):
        u = w["u"] if float(w["u"] @ prev) >= 0 else -w["u"]
        dirs.append(u)
        prev = u
    # canonical: mean direction points to +x (or +y if vertical)
    md = np.mean(dirs, axis=0)
    flip = md[0] < -1e-3 or (abs(md[0]) <= 1e-3 and md[1] < 0)
    if flip:
        ws = ws[::-1]
        dirs = [-d for d in dirs[::-1]]
        md = -md
    pts = [ws[0]["c"] + dirs[0] * (ws[0]["lo"] - 0.4 * gh)]
    for w, d in zip(ws, dirs):
        pts.append(w["c"])
    pts.append(ws[-1]["c"] + dirs[-1] * (ws[-1]["hi"] + 0.4 * gh))
    if len(ws) == 1:
        pts = [ws[0]["c"] + dirs[0] * (ws[0]["lo"] - 0.4 * gh), ws[0]["c"] + dirs[0] * (ws[0]["hi"] + 0.4 * gh)]
    P = _resample(np.array(pts, dtype=np.float64))
    if len(P) < 4:
        return np.full((int(gh * height_mult), 8, 3), bg, np.uint8), 0.0
    # smooth curve (moving average ~1 glyph) then tangents
    k = max(3, int(gh) | 1)
    pad = np.pad(P, ((k // 2, k // 2), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    Ps = np.stack([np.convolve(pad[:, 0], ker, "valid"), np.convolve(pad[:, 1], ker, "valid")], axis=1)
    T = np.gradient(Ps, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
    Nn = np.stack([-T[:, 1], T[:, 0]], axis=1)
    Hh = int(gh * height_mult)
    off = np.arange(Hh, dtype=np.float64) - Hh / 2.0
    mapx = (Ps[None, :, 0] + off[:, None] * Nn[None, :, 0]).astype(np.float32)
    mapy = (Ps[None, :, 1] + off[:, None] * Nn[None, :, 1]).astype(np.float32)
    rib = cv2.remap(gray_or_bgr, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    ang = math.degrees(math.atan2(md[1], md[0]))
    return rib, ang


def stack_ribbons(ribs: list[np.ndarray], gap: int, bg: tuple, rtl: bool = True) -> np.ndarray:
    if not ribs:
        return np.full((32, 32, 3), bg, np.uint8)
    W = max(r.shape[1] for r in ribs) + 2 * gap
    Ht = sum(r.shape[0] for r in ribs) + gap * (len(ribs) + 1)
    out = np.full((Ht, W, 3), bg, np.uint8)
    y = gap
    for r in ribs:
        x = (W - gap - r.shape[1]) if rtl else gap
        out[y:y + r.shape[0], x:x + r.shape[1]] = r
        y += r.shape[0] + gap
    return out


def bucket_of(ang: float) -> str:
    a = ((ang + 90.0) % 180.0) - 90.0
    if abs(a) <= 25:
        return "h"
    if abs(a) >= 65:
        return "v"
    return "dpos" if a > 0 else "dneg"


def reconstruct_flow(bgr_full: np.ndarray, min_words_chain: int = 1, crop: bool = True, merge: bool = True) -> dict[str, Any]:
    if crop:
        parch, mask, box = isolate_parchment_clean(bgr_full)
    else:
        parch, mask, box = bgr_full, None, (0, 0, bgr_full.shape[1], bgr_full.shape[0])
    ex = extract_words(parch, mask)
    words, gh = ex["words"], ex["glyph_h"]
    chains = chain_words(words, gh)
    if merge:
        chains = merge_chains(words, chains, gh)
    bg = tuple(int(np.median(parch[:, :, c])) for c in range(3))
    items = []
    for ch in chains:
        if len(ch) < min_words_chain:
            continue
        span = sum(words[k]["hi"] - words[k]["lo"] for k in ch)
        if len(ch) == 1 and span < 1.2 * gh:
            continue
        rib, ang = unroll_chain(parch, words, ch, gh, bg=bg)
        cy = float(np.mean([words[k]["c"][1] for k in ch]))
        cx = float(np.mean([words[k]["c"][0] for k in ch]))
        items.append({"chain": ch, "rib": rib, "ang": ang, "bucket": bucket_of(ang), "cy": cy, "cx": cx, "n": len(ch)})
    groups: dict[str, list] = {}
    for it in items:
        groups.setdefault(it["bucket"], []).append(it)
    group_imgs = {}
    for g, its in groups.items():
        if g == "h":
            its.sort(key=lambda t: (t["cy"]))
        else:
            its.sort(key=lambda t: (t["cx"], t["cy"]))
        group_imgs[g] = stack_ribbons([t["rib"] for t in its], max(6, int(gh * 0.6)), bg)
    return {"glyph_h": gh, "words": words, "chains": chains, "items": items, "groups": group_imgs, "parch": parch,
            "box": box, "bg": bg}


def draw_debug(res: dict) -> np.ndarray:
    img = res["parch"].copy()
    rng = np.random.default_rng(3)
    for it in res["items"]:
        col = tuple(int(c) for c in rng.integers(40, 230, 3))
        pts = [res["words"][k]["c"] for k in it["chain"]]
        for k in it["chain"]:
            w = res["words"][k]
            c, u = w["c"], w["u"]
            nrm = np.array([-u[1], u[0]])
            hh = max(4.0, w["thick"] / 2)
            corners = [c + u * w["lo"] + nrm * hh, c + u * w["hi"] + nrm * hh, c + u * w["hi"] - nrm * hh, c + u * w["lo"] - nrm * hh]
            cv2.polylines(img, [np.int32(corners)], True, col, 1, cv2.LINE_AA)
        if len(pts) >= 2:
            cv2.polylines(img, [np.int32(pts)], False, col, 2, cv2.LINE_AA)
    return img
