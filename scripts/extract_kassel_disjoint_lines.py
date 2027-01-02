#!/usr/bin/env python3
"""Extract BLLA line crops from strictly disjoint UB Kassel pages for human-verified real-ink calibration GT.

ZERO overlap with held-out eval volumes (`1377092862760`, `1555405058032`, `1562675476559`,
`1543393818582`, `1383292977476`, `1381745635760`, `1295522935687`, `1538653007088`,
`1549892239526`) or Mollwitz sibling codices (`1555405544004`, `1554118322651`, `1553780035308`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from wave6_ppocrv6_engine import CUDA_ENV, CUDA_PY, run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_kassel_alchemica_real_gt_disjoint"
CROPS_DIR = OUT_DIR / "crops"
SHEETS_DIR = OUT_DIR / "sheets"
CROPS_DIR.mkdir(parents=True, exist_ok=True)
SHEETS_DIR.mkdir(parents=True, exist_ok=True)

# 8 strictly disjoint symbol-rich pages across Latin, German Kurrent, and Kassel symbol tables!
DISJOINT_PAGES: list[tuple[str, Path]] = [
    ("tbl_1360324124979_p019", ROOT / "data/eval/kassel_alchemica_qc/symbol_tables/1360324124979_p019.jpg"),
    ("tbl_1383634063589_p068", ROOT / "data/eval/kassel_alchemica_qc/symbol_tables/1383634063589_p068.jpg"),
    ("tbl_1493107578880_p006", ROOT / "data/eval/kassel_alchemica_qc/symbol_tables/1493107578880_p006.jpg"),
    ("tbl_1493107578880_p007", ROOT / "data/eval/kassel_alchemica_qc/symbol_tables/1493107578880_p007.jpg"),
    ("lat_1360324124979_p095", ROOT / "data/scans/kassel_alchemica/1360324124979/images/p0095.jpg"),
    ("kur_1543917411279_p045", ROOT / "data/scans/kassel_alchemica/1543917411279/images/p0045.jpg"),
    ("kur_1551105384387_p030", ROOT / "data/scans/kassel_alchemica/1551105384387/images/p0030.jpg"),
    ("kur_1542707594836_p110", ROOT / "data/scans/kassel_alchemica/1542707594836/images/p0110.jpg"),
    ("rec_1544712438226_p050", ROOT / "data/scans/kassel_alchemica/1544712438226/images/p0050.jpg"),
]

WSL_SEG_SCRIPT = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
from PIL import Image
from kraken import blla
from kraken.lib import vgsl
from kraken.models import load_models
from kraken.configs import RecognitionInferenceConfig

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser("~/kraken-models/blla_wave10_commercial.mlmodel"))
rec_net = load_models(os.path.expanduser("~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v1.safetensors"), tasks=["recognition"])[0]
rec_net.prepare_for_inference(RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=16))

out = []
for item in spec["pages"]:
    tag, img_wsl, out_dir_wsl = item["tag"], item["img_wsl"], item["out_dir_wsl"]
    im = Image.open(img_wsl).convert("RGB")
    w, h = im.size
    seg = blla.segment(im, model=seg_net, device="cuda:0")
    preds = [r.prediction or "" for r in rec_net.predict(im, seg)] if seg.lines else []
    for idx, (ln, pred) in enumerate(zip(seg.lines, preds)):
        poly = ln.boundary or ln.baseline
        if not poly:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x0 = max(0, int(min(xs)) - 6)
        y0 = max(0, int(min(ys)) - 6)
        x1 = min(w, int(max(xs)) + 6)
        y1 = min(h, int(max(ys)) + 6)
        if (x1 - x0) < 40 or (y1 - y0) < 18 or (x1 - x0) > 1400:
            continue
        crop = im.crop((x0, y0, x1, y1))
        name = f"{tag}_l{idx:03d}.jpg"
        crop.save(Path(out_dir_wsl) / name, quality=92)
        out.append({"id": name[:-4], "file": name, "tag": tag, "v1_draft": pred.strip(), "w": x1 - x0, "h": y1 - y0})

Path(spec["meta_wsl"]).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"EXTRACTED {len(out)} lines")
'''


def main() -> int:
    pages_spec = []
    for tag, fp in DISJOINT_PAGES:
        if not fp.exists():
            print(f"[WARN] Missing {fp}")
            continue
        pages_spec.append({"tag": tag, "img_wsl": win_to_wsl(fp), "out_dir_wsl": win_to_wsl(CROPS_DIR)})

    meta_fp = OUT_DIR / "extracted_meta.json"
    spec_fp = OUT_DIR / "_seg_spec.json"
    py_fp = OUT_DIR / "_wsl_seg.py"
    py_fp.write_text(WSL_SEG_SCRIPT, encoding="utf-8", newline="\n")
    spec_fp.write_text(json.dumps({"pages": pages_spec, "meta_wsl": win_to_wsl(meta_fp)}, indent=2), encoding="utf-8")

    rc, out = run_wsl(
        f"{CUDA_ENV} CUDA_VISIBLE_DEVICES=1; {CUDA_PY} {win_to_wsl(py_fp)} {win_to_wsl(spec_fp)}",
        timeout=300,
    )
    print(out, flush=True)
    if rc != 0 or not meta_fp.exists():
        return 1

    rows = json.loads(meta_fp.read_text(encoding="utf-8"))
    # Build crisp per-page numbered review sheets so every line can be read & visually verified with 100% accuracy!
    by_tag: dict[str, list[dict]] = {}
    for r in rows:
        by_tag.setdefault(r["tag"], []).append(r)

    for tag, items in by_tag.items():
        # Split into sheets of up to 24 lines
        for chunk_i in range(0, len(items), 24):
            chunk = items[chunk_i : chunk_i + 24]
            row_h = 84
            sheet_w = 1280
            sheet = Image.new("RGB", (sheet_w, len(chunk) * row_h + 24), (246, 246, 246))
            dr = ImageDraw.Draw(sheet)
            for j, it in enumerate(chunk):
                y = 10 + j * row_h
                im = Image.open(CROPS_DIR / it["file"]).convert("RGB")
                iw, ih = im.size
                sc = min(1.0, 58.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
                im_rs = im.resize((max(20, int(iw * sc)), max(18, int(ih * sc))), Image.Resampling.LANCZOS)
                dr.text((14, y), f"{it['id']} | v1: {it['v1_draft'][:95]}", fill=(20, 20, 25))
                sheet.paste(im_rs, (14, y + 18))
            sp = SHEETS_DIR / f"{tag}_part{chunk_i // 24}.jpg"
            sheet.save(sp, quality=88)
            print(f"  [SHEET] {sp.name} ({len(chunk)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
