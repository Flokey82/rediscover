"""Frontier Track C: Commercial-Safe Sahidic Coptic Bootstrap (`BL Or. 6801` PDM × `CopticScriptorium` CC-BY-SA-4.0).

Dual-Layer License Verification:
  - Images: British Library `Or. 6801` (`https://bl.digirati.io/iiif/ark:/81055/vdc_100171516337.0x000001`),
    explicit `rights: https://creativecommons.org/publicdomain/mark/1.0/` (`Public Domain Mark 1.0`).
  - Human Transcription: `CopticScriptorium/corpora` `mercurius/mercurius_TT/martyrdom.mercurius.tt`
    (`CC-BY-SA-4.0`, Budge 1915 edition of `BL Or. 6801 ff. 1-21`).
  - Effective Dataset License: `CC-BY-SA-4.0` (**100% Commercial-Safe**, zero DigiVatLib/Napoli NC scans!).

Zero OCR Feedback Loop:
  - `blla_wave7_commercial` + `coptic_codex_ft` are used ONLY to locate line polygons and anchor
    each detected line to its exact monotonic human-transcribed substring in `martyrdom.mercurius.tt`.
  - Every saved `.gt.txt` label is strictly a verbatim human-transcribed substring from
    `martyrdom.mercurius.tt` (sim >= 0.60, monotonic cursor progression across columns/folios).
  - Folio-disjoint splits: `ff. 1-17` train, `f. 18` val, `ff. 19-21` held-out BL test (+ frozen `SCAM-A` eval!).
"""
from __future__ import annotations

import difflib
import json
import re
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BL_MANIFEST_URL = "https://bl.digirati.io/iiif/ark:/81055/vdc_100171516337.0x000001"
CS_TT_URL = "https://raw.githubusercontent.com/CopticScriptorium/corpora/master/mercurius/mercurius_TT/martyrdom.mercurius.tt"


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _fetch_bytes(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Rediscover-Coptic/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _coptic_skeleton(s: str) -> str:
    """Lowercase pure Coptic letter skeleton (strips spaces, combining marks, punctuation) for robust alignment."""
    s = unicodedata.normalize("NFD", str(s or "")).lower()
    out = []
    for ch in s:
        cp = ord(ch)
        # Coptic block U+2C80..U+2CFF + Greek-Coptic block U+03E2..U+03EF
        if (0x2C80 <= cp <= 0x2CE3) or (0x03E2 <= cp <= 0x03EF):
            out.append(ch)
    return "".join(out)


def _parse_tt_pages(tt_text: str) -> tuple[str, list[str]]:
    """Extract continuous pure lowercase Coptic text & per-page chunks from CopticScriptorium .tt."""
    # Split by <pb_n pb_n="...">
    chunks = re.split(r"<pb_n\s+pb_n=\"[^\"]+\">", tt_text)
    pages: list[str] = []
    for ch in chunks[1:]:
        groups = re.findall(r'<orig_group\s+orig_group="([^"]+)">', ch)
        # Keep authentic lowercase Coptic Unicode (scriptio continua, matching SCAM-A convention!)
        joined = "".join(_coptic_skeleton(g) for g in groups)
        if len(joined) >= 20:
            pages.append(joined)
    full_stream = "".join(pages)
    return full_stream, pages


def _download_bl_or6801_folios(raw_dir: Path) -> list[tuple[str, Path]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    mf_path = raw_dir / "bl_or6801_manifest.json"
    if not mf_path.exists():
        mf_path.write_bytes(_fetch_bytes(BL_MANIFEST_URL))
    m = json.loads(mf_path.read_text(encoding="utf-8"))
    rights = str(m.get("rights") or "")
    assert "publicdomain/mark/1.0" in rights, f"Unexpected BL rights: {rights}"

    folios: list[tuple[str, Path]] = []
    img_dir = raw_dir / "folios"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Match f.1r .. f.21v (Martyrdom of Saint Mercurius = ff. 1-21!)
    pat = re.compile(r"^f\.(\d+)([rv])$", re.I)
    for c in m.get("items") or []:
        lbl_d = c.get("label") or {}
        lbl = (lbl_d.get("en") or [""])[0].strip() if isinstance(lbl_d, dict) else str(lbl_d).strip()
        mo = pat.match(lbl)
        if not mo:
            continue
        fnum = int(mo.group(1))
        side = mo.group(2).lower()
        if not (1 <= fnum <= 21):
            continue
        stem = f"bl_or6801_f{fnum:02d}{side}"
        dst = img_dir / f"{stem}.jpg"
        if not dst.exists() or dst.stat().st_size < 10_000:
            body = c["items"][0]["items"][0]["body"]
            svc = (body.get("service") or [{}])[0]
            svc_id = svc.get("id") or svc.get("@id")
            img_url = f"{svc_id}/full/max/0/default.jpg" if svc_id else body.get("id")
            dst.write_bytes(_fetch_bytes(img_url, timeout=60))
        folios.append((stem, dst))
    folios.sort(key=lambda x: x[0])
    print(f"[BL Or. 6801] Verified Public Domain Mark 1.0 | ready {len(folios)} folios (ff. 1r-21v)", flush=True)
    return folios


def _draft_ocr_folios_wsl(folios: list[tuple[str, Path]], cache_json: Path) -> dict[str, list[dict[str, Any]]]:
    """Run blla_wave7_commercial + coptic_codex_ft in WSL2 purely for bbox + draft alignment anchors."""
    if cache_json.exists():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    wsl_items = [{"stem": st, "path": _win_to_wsl(p)} for st, p in folios]
    in_list = cache_json.parent / "_draft_in.json"
    in_list.write_text(json.dumps(wsl_items), encoding="utf-8")

    py_script = f"""
import json, os
from pathlib import Path
from PIL import Image
from kraken import blla, rpred
from kraken.lib import models, vgsl

seg_model = vgsl.TorchVGSLModel.load_model(os.path.expanduser('~/kraken-models/blla_wave7_commercial.mlmodel'))
rec_model = models.load_any(os.path.expanduser('~/kraken-models/coptic_codex_ft.mlmodel'))
items = json.loads(Path({_win_to_wsl(in_list)!r}).read_text(encoding='utf-8'))
out = {{}}
for idx, it in enumerate(items):
    im = Image.open(it['path']).convert('RGB')
    seg = blla.segment(im, model=seg_model, device='cpu')
    recs = list(rpred.rpred(rec_model, im, seg))
    lines = []
    for r in recs:
        pts = r.boundary or []
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lines.append({{
            'text': r.prediction,
            'bbox': [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
            'boundary': [[int(p[0]), int(p[1])] for p in pts],
        }})
    out[it['stem']] = lines
    if (idx + 1) % 8 == 0 or idx + 1 == len(items):
        print(f'  [draft] {{idx+1}}/{{len(items)}} {{it[\"stem\"]}} -> {{len(lines)}} lines', flush=True)
Path({_win_to_wsl(cache_json)!r}).write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
"""
    r = subprocess.run(["wsl", "-e", "bash", "-lc", f"~/kraken-venv/bin/python3 - <<'PY'\n{py_script}\nPY"], capture_output=True, text=True)
    print(r.stdout, r.stderr, flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"Draft WSL OCR failed (rc={r.returncode})")
    return json.loads(cache_json.read_text(encoding="utf-8"))


def _best_gt_match(query: str, gt_stream: str, win_start: int, win_end: int) -> tuple[float, int, int, str]:
    """Find best matching verbatim human-GT substring in gt_stream[win_start:win_end]."""
    q = _coptic_skeleton(query)
    if len(q) < 7:
        return 0.0, -1, -1, ""
    window = gt_stream[win_start:win_end]
    if len(window) < len(q):
        return 0.0, -1, -1, ""

    # Fast anchor scan via 4-gram hits to narrow candidate positions
    k = 4
    cands: set[int] = set()
    for off in range(0, max(1, len(q) - k + 1), 2):
        gram = q[off : off + k]
        pos = window.find(gram)
        while pos != -1:
            cands.add(max(0, pos - off - 3))
            pos = window.find(gram, pos + 1)
            if len(cands) > 120:
                break
        if len(cands) > 120:
            break
    if not cands:
        return 0.0, -1, -1, ""

    best_sim, best_s, best_e = 0.0, -1, -1
    qlen = len(q)
    for c0 in sorted(cands):
        # Evaluate candidate spans of length [0.85*qlen .. 1.15*qlen]
        c_end = min(len(window), c0 + int(round(qlen * 1.18)) + 4)
        sub = window[c0:c_end]
        sm = difflib.SequenceMatcher(None, q, sub, autojunk=False)
        blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
        if not blocks:
            continue
        s_local = blocks[0].b
        e_local = blocks[-1].b + blocks[-1].size
        matched_span = sub[s_local:e_local]
        if len(matched_span) < max(7, int(qlen * 0.72)) or len(matched_span) > int(qlen * 1.32) + 4:
            continue
        sim = difflib.SequenceMatcher(None, q, matched_span, autojunk=False).ratio()
        if sim > best_sim:
            best_sim = sim
            best_s = win_start + c0 + s_local
            best_e = win_start + c0 + e_local
    if best_s < 0:
        return 0.0, -1, -1, ""
    return best_sim, best_s, best_e, gt_stream[best_s:best_e]


def _make_qc_sheet(lines_dir: Path, out_jpg: Path, title: str, n: int = 12) -> None:
    pngs = sorted(lines_dir.glob("*.png"))
    if not pngs:
        return
    step = max(1, len(pngs) // n)
    sample = pngs[::step][:n]
    W = 1040
    rows = []
    hdr = np.full((34, W, 3), 24, dtype=np.uint8)
    cv2.putText(hdr, title[:115], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 245), 1, cv2.LINE_AA)
    rows.append(hdr)
    for p in sample:
        im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        txt = p.with_suffix(".gt.txt").read_text(encoding="utf-8").strip()
        h, w = im.shape[:2]
        th = 52
        tw = min(640, max(40, int(round(w * (th / max(1, h))))))
        im_r = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        row = np.full((th + 8, W, 3), 245, dtype=np.uint8)
        row[4 : 4 + th, 10 : 10 + tw] = im_r
        cv2.putText(row, f"{p.stem[:32]} | chars={len(txt)}", (670, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (35, 38, 44), 1, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(out_jpg), np.vstack(rows))


def _compile_arrow(lines_dir: Path, out_arrow: Path) -> int:
    pngs = sorted(lines_dir.glob("*.png"))
    mf = out_arrow.with_suffix(".manifest.txt")
    mf.write_text("\n".join(_win_to_wsl(p) for p in pngs) + "\n", encoding="utf-8")
    cmd = f"~/kraken-venv/bin/ketos compile -f path -F '{_win_to_wsl(mf)}' -o '{_win_to_wsl(out_arrow)}'"
    r = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ketos compile failed:\n{r.stdout}\n{r.stderr}")
    return len(pngs)


def main() -> int:
    raw_dir = ROOT / "data/corpora_htr/coptic_bl_or6801_pdm"
    out_dir = ROOT / "data/ft_coptic_commercial_v1"
    tr_dir = out_dir / "train_lines"
    va_dir = out_dir / "val_lines"
    te_dir = out_dir / "test_bl_or6801"
    for d in (tr_dir, va_dir, te_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()

    # 1. Fetch BL Or. 6801 PDM folios + CopticScriptorium CC-BY-SA-4.0 .tt text
    folios = _download_bl_or6801_folios(raw_dir)
    tt_path = raw_dir / "martyrdom.mercurius.tt"
    if not tt_path.exists():
        tt_path.write_bytes(_fetch_bytes(CS_TT_URL))
    gt_stream, gt_pages = _parse_tt_pages(tt_path.read_text(encoding="utf-8", errors="ignore"))
    print(f"[CopticScriptorium] Parsed {len(gt_pages)} pages, {len(gt_stream)} Coptic chars", flush=True)

    # 2. Draft OCR for bbox + alignment anchoring
    draft = _draft_ocr_folios_wsl(folios, raw_dir / "draft_ocr_cache.json")

    # 3. Robust per-folio median-anchored human-GT alignment (immune to outlier cursor jumps!)
    n_tr, n_va, n_te = 0, 0, 0
    sims: list[float] = []
    for fidx, (stem, img_p) in enumerate(folios):
        im = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        H, W = im.shape[:2]
        lines = draft.get(stem) or []
        # BL Or. 6801 is a crisp single-column Sahidic codex -> sort strictly top-to-bottom!
        ordered = sorted(lines, key=lambda l: (l["bbox"][1] + l["bbox"][3]) * 0.5)

        # Pass 1: locate this folio's exact median position in gt_stream using strong long-line anchors
        anchors: list[int] = []
        for ln in ordered:
            if len(_coptic_skeleton(ln["text"])) < 10:
                continue
            sim, ms, me, _ = _best_gt_match(ln["text"], gt_stream, 0, len(gt_stream))
            if sim >= 0.72 and ms >= 0:
                anchors.append(ms)
        if not anchors:
            continue
        page_mid = int(np.median(anchors))
        win_s = max(0, page_mid - 750)
        win_e = min(len(gt_stream), page_mid + 850)

        # Folio-disjoint split: ff. 1-17 train, f. 18 val, ff. 19-21 held-out test
        fnum = int(re.search(r"f(\d+)", stem).group(1))
        target_dir = tr_dir if fnum <= 17 else (va_dir if fnum == 18 else te_dir)

        # Pass 2: lock every line on this folio strictly within [win_s, win_e] in monotonic order!
        page_hits = 0
        last_pos = win_s - 1
        for li, ln in enumerate(ordered):
            q_sk = _coptic_skeleton(ln["text"])
            if len(q_sk) < 7:
                continue
            local_s = max(win_s, last_pos - 20)
            sim, ms, me, gt_txt = _best_gt_match(ln["text"], gt_stream, local_s, win_e)
            if sim < 0.62 or len(gt_txt) < 7:
                continue
            if ms >= last_pos - 10:
                last_pos = max(last_pos, me)
            x0, y0, x1, y1 = ln["bbox"]
            pad_y = max(4, int(round((y1 - y0) * 0.14)))
            pad_x = max(6, int(round((x1 - x0) * 0.03)))
            crop = im[max(0, y0 - pad_y) : min(H, y1 + pad_y), max(0, x0 - pad_x) : min(W, x1 + pad_x)]
            if crop.shape[0] < 14 or crop.shape[1] < 32:
                continue
            out_stem = f"{stem}_l{li:03d}"
            cv2.imwrite(str(target_dir / f"{out_stem}.png"), crop)
            (target_dir / f"{out_stem}.gt.txt").write_text(gt_txt + "\n", encoding="utf-8")
            sims.append(sim)
            page_hits += 1
            if fnum <= 17:
                n_tr += 1
            elif fnum == 18:
                n_va += 1
            else:
                n_te += 1
        if (fidx + 1) % 6 == 0 or fidx + 1 == len(folios):
            print(f"  [align] {fidx+1:2d}/{len(folios)} {stem}: +{page_hits:2d} aligned (page_mid={page_mid:5d} | cum tr={n_tr}, va={n_va}, te={n_te})", flush=True)

    _make_qc_sheet(tr_dir, out_dir / "qc_coptic_bl_or6801.jpg", f"BL Or. 6801 PDM x CopticScriptorium CC-BY-SA (tr={n_tr}, va={n_va}, te={n_te})")
    c_tr = _compile_arrow(tr_dir, out_dir / "coptic_comm_train.arrow")
    c_va = _compile_arrow(va_dir, out_dir / "coptic_comm_val.arrow")
    summary = {
        "corpus": "coptic_bl_or6801_pdm",
        "image_source": BL_MANIFEST_URL,
        "image_license": "Public-Domain-Mark-1.0",
        "annotation_source": CS_TT_URL,
        "annotation_license": "CC-BY-SA-4.0",
        "effective_license": "CC-BY-SA-4.0",
        "commercial_safe": True,
        "mean_align_sim": round(float(np.mean(sims)), 4) if sims else 0.0,
        "lines": {"train": c_tr, "val": c_va, "test_bl_or6801": n_te},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== COPTIC BL OR. 6801 COMMERCIAL DATASET READY ===\n" + json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
