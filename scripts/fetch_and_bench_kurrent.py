"""Pull real Historic German Kurrent ground-truth shards, add to European Script Atlas, and run 5-model showdown."""

from __future__ import annotations

import io
import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from rediscover.ocr.eval_matrix import score_prediction_vs_gt
from rediscover.ocr.line_arena import (
    _resolve_reachable_lemonade,
    _run_lemonade_single_line,
    lemonade_load_model,
    lemonade_unload_model,
)
from rediscover.ocr.script_atlas import (
    FEATURE_NAMES,
    SCRIPT_CLASS_NAMES,
    SCRIPT_COLORS,
    atlas_dir,
    clean_polygon_black_mask,
    cluster_and_analyze_atlas,
    extract_text_graphematic_features,
    extract_visual_line_features,
    load_script_atlas,
    save_script_atlas,
)

KURRENT_SHARDS = [
    {
        "id": "kurrent_koenigsfelden_baden302_16c",
        "repo": "dh-unibe/image-text_koenigsfelden-charters-post-1500",
        "path": "data/train/Baden_0302/20260114_142438-0000.parquet",
        "shelfmark": "Königsfelden Charter (Baden 0302)",
        "century": 16,
        "language": "Early New High German",
        "region": "Aargau / Switzerland (Baden)",
        "source": "dh-unibe/koenigsfelden-post-1500",
    },
    {
        "id": "kurrent_koenigsfelden_brugg_17c",
        "repo": "dh-unibe/image-text_koenigsfelden-charters-post-1500",
        "path": "data/train/Brugg_0014/20260114_142438-0000.parquet",
        "shelfmark": "Königsfelden Charter (Brugg 0014)",
        "century": 17,
        "language": "Early New High German",
        "region": "Aargau / Switzerland (Brugg)",
        "source": "dh-unibe/koenigsfelden-post-1500",
    },
    {
        "id": "kurrent_basel_grundbuch3_19c",
        "repo": "dh-unibe/image-text_historisches-grundbuch-basel_xix-xx",
        "path": "data/train/HGB_1_001_003/20260212_092429-0000.parquet",
        "shelfmark": "Basel Historisches Grundbuch (HGB 1.001.3)",
        "century": 19,
        "language": "German (Kurrent)",
        "region": "Basel / Switzerland (19th c.)",
        "source": "dh-unibe/grundbuch-basel",
    },
    {
        "id": "kurrent_basel_grundbuch4_19c",
        "repo": "dh-unibe/image-text_historisches-grundbuch-basel_xix-xx",
        "path": "data/train/HGB_1_001_004/20260212_092448-0000.parquet",
        "shelfmark": "Basel Historisches Grundbuch (HGB 1.001.4)",
        "century": 19,
        "language": "German (Kurrent)",
        "region": "Basel / Switzerland (19th c.)",
        "source": "dh-unibe/grundbuch-basel",
    },
]


def download_shard(repo: str, rel_path: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    enc_path = "/".join(urllib.parse.quote(seg) for seg in rel_path.split("/"))
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{enc_path}"
    tmp = dest.with_suffix(".parquet.tmp")
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(connect=20.0, read=180.0, write=30.0, pool=20.0)) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
    tmp.replace(dest)
    return dest


def extract_pil_from_cell(val: Any) -> Image.Image | None:
    if val is None:
        return None
    if isinstance(val, dict) and val.get("bytes"):
        return Image.open(io.BytesIO(val["bytes"])).convert("RGB")
    if isinstance(val, (bytes, bytearray)):
        return Image.open(io.BytesIO(val)).convert("RGB")
    return None


def extract_lines_from_pagexml(xml_str: str) -> list[tuple[list[int], str]]:
    """Parse PAGE-XML `TextLine` elements returning `([x0, y0, x1, y1], text)` pairs."""
    if not xml_str or not xml_str.strip():
        return []
    try:
        root = ET.fromstring(xml_str)
    except Exception:
        return []
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"
    out: list[tuple[list[int], str]] = []
    for tl in root.findall(f".//{ns}TextLine"):
        u = tl.find(f".//{ns}TextEquiv/{ns}Unicode")
        txt = (u.text or "").strip() if u is not None else ""
        if len(txt) < 12:
            continue
        coords_el = tl.find(f"{ns}Coords")
        pts_str = coords_el.attrib.get("points", "") if coords_el is not None else ""
        if not pts_str:
            bl_el = tl.find(f"{ns}Baseline")
            pts_str = bl_el.attrib.get("points", "") if bl_el is not None else ""
        xs, ys = [], []
        for pair in pts_str.split():
            if "," in pair:
                a, b = pair.split(",", 1)
                try:
                    xs.append(int(round(float(a))))
                    ys.append(int(round(float(b))))
                except ValueError:
                    pass
        if xs and ys and (max(xs) - min(xs) >= 80) and (max(ys) - min(ys) >= 14):
            out.append(([min(xs), min(ys), max(xs), max(ys)], txt))
    return out


def main() -> None:
    data_root = Path("data")
    root = atlas_dir(data_root)
    samples_dir = root / "samples"
    cache_dir = root / "parquet_cache"

    kurrent_mss: list[dict[str, Any]] = []
    bench_lines: list[dict[str, Any]] = []  # 4 lines per MS = 12 German Kurrent test lines

    print("=== 1. Pulling 3 Historic German Kurrent Archives (16th-19th c.) ===", flush=True)
    for sh in KURRENT_SHARDS:
        sid = sh["id"]
        pq_fp = cache_dir / f"{sid}.parquet"
        print(f"  Reading {sid} ({sh['shelfmark']})...", flush=True)
        download_shard(sh["repo"], sh["path"], pq_fp)
        tbl = pq.read_table(pq_fp)
        cols = tbl.column_names
        img_col_name = next((c for c in ("image", "im", "img", "line_image") if c in cols), None)
        xml_col_name = next((c for c in ("xml_content", "xml", "pagexml") if c in cols), None)
        txt_col_name = next((c for c in ("text", "transcription", "label", "gt") if c in cols), None)
        print(f"    rows={tbl.num_rows} cols={cols} -> img={img_col_name} xml={xml_col_name} txt={txt_col_name}", flush=True)
        if not img_col_name or (not xml_col_name and not txt_col_name):
            continue

        ms_dir = samples_dir / sid
        ms_dir.mkdir(parents=True, exist_ok=True)
        vis_list: list[dict[str, float]] = []
        sample_imgs: list[str] = []
        sample_texts: list[str] = []

        if xml_col_name:
            from rediscover.ocr.line_arena import _crop_line_strip

            for r_idx in range(tbl.num_rows):
                if len(sample_imgs) >= 10:
                    break
                pil_im = extract_pil_from_cell(tbl[img_col_name][r_idx].as_py())
                xml_str = str(tbl[xml_col_name][r_idx].as_py() or "")
                if pil_im is None or not xml_str:
                    continue
                page_bgr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
                line_pairs = extract_lines_from_pagexml(xml_str)
                # Pick evenly spaced lines from the page
                step = max(1, len(line_pairs) // 10)
                for bbox, gt in line_pairs[::step]:
                    if len(sample_imgs) >= 10:
                        break
                    crop = _crop_line_strip(page_bgr, bbox, pad_x=18, pad_y=14, min_height=72)
                    if crop is None:
                        continue
                    out_fp = ms_dir / f"line_{len(sample_imgs):02d}.png"
                    cv2.imwrite(str(out_fp), crop)
                    vis_list.append(extract_visual_line_features(crop))
                    sample_imgs.append(f"samples/{sid}/{out_fp.name}")
                    sample_texts.append(gt)
                    if len([b for b in bench_lines if b["ms_id"] == sid]) < 4:
                        bench_lines.append(
                            {
                                "ms_id": sid,
                                "shelfmark": sh["shelfmark"],
                                "century": sh["century"],
                                "region": sh["region"],
                                "crop_path": str(out_fp),
                                "gt_line": gt,
                            }
                        )
        else:
            step = max(1, tbl.num_rows // 24)
            for r_idx in range(0, tbl.num_rows, step):
                if len(sample_imgs) >= 10:
                    break
                gt = str(tbl[txt_col_name][r_idx].as_py() or "").strip()
                if len(gt) < 14:
                    continue
                pil_im = extract_pil_from_cell(tbl[img_col_name][r_idx].as_py())
                if pil_im is None:
                    continue
                bgr = clean_polygon_black_mask(cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR))
                if bgr.shape[0] < 16 or bgr.shape[1] < 80:
                    continue
                out_fp = ms_dir / f"line_{len(sample_imgs):02d}.png"
                cv2.imwrite(str(out_fp), bgr)
                vis_list.append(extract_visual_line_features(bgr))
                sample_imgs.append(f"samples/{sid}/{out_fp.name}")
                sample_texts.append(gt)
                if len([b for b in bench_lines if b["ms_id"] == sid]) < 4:
                    bench_lines.append(
                        {
                            "ms_id": sid,
                            "shelfmark": sh["shelfmark"],
                            "century": sh["century"],
                            "region": sh["region"],
                            "crop_path": str(out_fp),
                            "gt_line": gt,
                        }
                    )

        if not vis_list:
            continue
        avg_vis = {k: round(float(np.mean([f[k] for f in vis_list])), 4) for k in FEATURE_NAMES[:9]}
        txt_feat = extract_text_graphematic_features(sample_texts)
        kurrent_mss.append(
            {
                "id": sid,
                "source": sh["source"],
                "shelfmark": sh["shelfmark"],
                "script_class": "EM_Kurrent",
                "script_name": SCRIPT_CLASS_NAMES["EM_Kurrent"],
                "century": sh["century"],
                "language": sh["language"],
                "region": sh["region"],
                "sample_count": len(sample_imgs),
                "sample_images": sample_imgs[:6],
                "sample_texts": sample_texts[:6],
                "features": {**avg_vis, **txt_feat},
                "benchmark": {"model": "LightOnOCR-3-1B-German-Kurrent", "tri_f1": None, "cer": None, "mean_conf": None},
            }
        )

    print(f"\n=== 2. Running 4-Model Sequential Vulkan GPU Showdown on {len(bench_lines)} German Kurrent Lines ===", flush=True)
    lem_url = _resolve_reachable_lemonade()
    models_to_test = [
        ("LightOnOCR-3-1B-German-Kurrent", "ocr_direct", "LightOnOCR-3 1B Historic German (1.4 GB)"),
        ("LightOnOCR-3-4B", "ocr_direct", "LightOnOCR-3 4B Multilingual (3.1 GB)"),
        ("Medusa0.1Line-9B", "ocr_direct", "Medusa 0.1 Line 9B Medieval (6.2 GB)"),
        ("Qwen3.6-27B-MTP-GGUF", "blind", "Qwen3.6 27B General VLM (17.5 GB)"),
    ]

    results_by_model: dict[str, list[dict[str, Any]]] = {}
    for mid, mode, label in models_to_test:
        print(f"  [GPU] Loading {mid}...", flush=True)
        t0_m = time.perf_counter()
        lemonade_load_model(mid, lemonade_url=lem_url)
        per_line = []
        for ln in bench_lines:
            fake_item = {"script": "european", "region": ln["region"], "century": f"{ln['century']}th c. German Kurrent"}
            pred, sec, err = _run_lemonade_single_line(
                fake_item,
                Path(ln["crop_path"]),
                model_id=mid,
                mode=mode,
                lemonade_url=lem_url,
            )
            sc = score_prediction_vs_gt(pred, ln["gt_line"], "european") if pred else {"tri_f1": 0.0, "cer": 1.0, "skel_cer": 1.0, "gt_word_hits": 0}
            per_line.append(
                {
                    "ms_id": ln["ms_id"],
                    "century": ln["century"],
                    "gt": ln["gt_line"],
                    "pred": pred,
                    "err": err,
                    "sec": sec,
                    "tri_f1": round(float(sc["tri_f1"]), 4),
                    "cer": round(float(sc["cer"]), 4),
                    "gt_hits": int(sc["gt_word_hits"]),
                }
            )
        lemonade_unload_model(mid, lemonade_url=lem_url)
        results_by_model[mid] = per_line
        mf1 = sum(x["tri_f1"] for x in per_line) / max(1, len(per_line))
        mcer = sum(x["cer"] for x in per_line) / max(1, len(per_line))
        mhits = sum(x["gt_hits"] for x in per_line)
        msec = sum(x["sec"] for x in per_line) / max(1, len(per_line))
        print(
            f"  [DONE] {label:42s} | f1={mf1:.4f} | CER={mcer*100:5.1f}% | GT_hits={mhits:3d} | {msec:.2f}s/ln ({time.perf_counter()-t0_m:.1f}s total)",
            flush=True,
        )
        for era_lbl, c_set in (("16th-17th c. Kanzleischrift", {16, 17}), ("19th c. Basel Kurrent", {19})):
            sub = [x for x in per_line if x["century"] in c_set]
            if sub:
                sf1 = sum(x["tri_f1"] for x in sub) / len(sub)
                scer = sum(x["cer"] for x in sub) / len(sub)
                shits = sum(x["gt_hits"] for x in sub)
                print(f"         -> {era_lbl:28s} (n={len(sub):2d}): f1={sf1:.4f} | CER={scer*100:5.1f}% | hits={shits:3d}", flush=True)

    # Update kurrent_mss benchmarks with LightOnOCR-1B-German & Medusa scores, merge into atlas.json & re-cluster!
    for m in kurrent_mss:
        sid = m["id"]
        g1b = [x for x in results_by_model["LightOnOCR-3-1B-German-Kurrent"] if x["ms_id"] == sid]
        med = [x for x in results_by_model["Medusa0.1Line-9B"] if x["ms_id"] == sid]
        if g1b:
            m["benchmark"]["tri_f1"] = round(sum(x["tri_f1"] for x in g1b) / len(g1b), 4)
            m["benchmark"]["cer"] = round(sum(x["cer"] for x in g1b) / len(g1b), 4)
        if med:
            m["benchmark"]["medusa_tri_f1"] = round(sum(x["tri_f1"] for x in med) / len(med), 4)
            m["benchmark"]["medusa_cer"] = round(sum(x["cer"] for x in med) / len(med), 4)

    atlas = load_script_atlas(data_root)
    existing = [m for m in (atlas.get("manuscripts") or []) if m["id"] not in {km["id"] for km in kurrent_mss}]
    all_mss = existing + kurrent_mss
    analyzed = cluster_and_analyze_atlas(all_mss, n_clusters=7)
    atlas["script_names"] = SCRIPT_CLASS_NAMES
    atlas["script_colors"] = SCRIPT_COLORS
    atlas.update(analyzed)
    save_script_atlas(atlas, data_root)
    print(f"\n=== 3. Updated European Script Atlas: {len(all_mss)} MSS across 9th-19th c. (7 clusters) ===", flush=True)
    for cl in atlas["clusters"]:
        print(f"  [C{cl['cluster_id']+1}] {cl['name']} | mix={cl['script_mix']} | f1={cl['mean_tri_f1']} cer={cl['mean_cer']}", flush=True)

    print("\n=== 4. SAMPLE GERMAN KURRENT PREDICTIONS (16th c. vs 19th c.) ===", flush=True)
    for idx in (0, 4, 8, 9):
        if idx >= len(bench_lines):
            continue
        ln = bench_lines[idx]
        print(f"\n[{ln['century']}th c. {ln['shelfmark']}]", flush=True)
        print(f"  GT:         {ln['gt_line']}", flush=True)
        for mid, _mode, _lbl in models_to_test:
            r = results_by_model[mid][idx]
            print(f"  {mid[:24]:24s} (f1={r['tri_f1']:.2f}, cer={r['cer']*100:4.0f}%): {r['pred']}", flush=True)

    out_fp = data_root / "eval" / "german_kurrent_showdown.json"
    out_fp.write_text(json.dumps({"lines": bench_lines, "results": results_by_model}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {out_fp}", flush=True)


if __name__ == "__main__":
    main()
