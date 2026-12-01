"""Audit ALL Rediscover HTR training datasets using Wave B (MobileNetV3-Small ONNX) + Stage 2 Text Sorter.

Scans every training scan across `data/ft_*` and `data/corpora_htr/*` to surface:
  - Wrong-script / mislabeled scans (`quarantine_mismatch`, e.g., Arabic inside Hebrew Genizah training!)
  - Blank / washed-out / mat-only scans (`quarantine_blank`)
  - Mixed-script & code-switched folios (`mixed_script` / `mixed_language`)
  - Whether each flagged scan actually had an aligned training XML (`in_compiled_train_xml`) vs. raw download only!

Usage:
  python scripts/audit_training_data.py
  python scripts/audit_training_data.py --workers 4 --max-strips 8
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rediscover.ocr.script_router import (
    ROUTER_ROUTES,
    PaleographicCnnRouter,
    TextLanguageSorter,
    default_router_model_dir,
    sort_training_item,
)


def _extract_xml_text_quick(xml_path: Path, max_lines: int = 25) -> str:
    if not xml_path or not xml_path.exists():
        return ""
    try:
        root = ET.fromstring(xml_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return ""
    out: list[str] = []
    tag_l = root.tag.lower()
    if "alto" in tag_l:
        for tl in root.iter():
            if tl.tag.endswith("TextLine"):
                ws = [st.attrib.get("CONTENT", "") for st in tl.iter() if st.tag.endswith("String")]
                ln = " ".join(w for w in ws if w).strip()
                if ln:
                    out.append(ln)
                    if len(out) >= max_lines:
                        break
    else:
        for el in root.iter():
            if el.tag.endswith("Unicode") and el.text and el.text.strip():
                out.append(el.text.strip())
                if len(out) >= max_lines:
                    break
    return "\n".join(out)


def _gather_all_training_items(data_root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    def _add_dir(
        dataset: str,
        img_dir: Path,
        declared_route: str,
        *,
        xml_dir: Path | None = None,
        recursive: bool = False,
    ) -> None:
        if not img_dir.exists():
            return
        xml_by_stem: dict[str, Path] = {}
        if xml_dir and xml_dir.exists():
            it_x = xml_dir.rglob("*.xml") if recursive else xml_dir.glob("*.xml")
            for xp in it_x:
                if xp.name.startswith("._") or "__MACOSX" in xp.parts:
                    continue
                xml_by_stem[xp.stem.lower()] = xp
        imgs: list[Path] = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
            for ip in (img_dir.rglob(ext) if recursive else img_dir.glob(ext)):
                if ip.name.startswith("._") or "__MACOSX" in ip.parts:
                    continue
                imgs.append(ip)
        imgs.sort()
        for ip in imgs:
            xp = xml_by_stem.get(ip.stem.lower())
            items.append(
                {
                    "dataset": dataset,
                    "image_path": str(ip),
                    "xml_path": str(xp) if xp else None,
                    "in_compiled_train_xml": bool(xp is not None),
                    "declared_route": declared_route,
                }
            )

    _add_dir("ft_genizah_v4_new", data_root / "ft_genizah_v4_new" / "imgs", "hebrew_genizah", xml_dir=data_root / "ft_genizah_v4_new" / "train_alto")
    _add_dir("ft_genizah_v3", data_root / "ft_genizah_v3" / "imgs", "hebrew_genizah", xml_dir=data_root / "ft_genizah_v3" / "train_alto")
    _add_dir("ft_arabic_doc_v4_pgp", data_root / "ft_arabic_doc_v4" / "imgs", "arabic_documentary", xml_dir=data_root / "ft_arabic_doc_v4" / "merged_pgp_alto")
    _add_dir("ft_arabic_doc_v4_rasam", data_root / "ft_arabic_doc_v4" / "rasam_page", "arabic_maghrebi", xml_dir=data_root / "ft_arabic_doc_v4" / "rasam_page")
    _add_dir("ft_german_kanzlei_v1", data_root / "ft_german_kanzlei_v1" / "train_page", "german_kanzlei", xml_dir=data_root / "ft_german_kanzlei_v1" / "train_page")
    _add_dir("ft_german_kurrent_v1", data_root / "ft_german_kurrent_v1" / "train_page", "german_kurrent", xml_dir=data_root / "ft_german_kurrent_v1" / "train_page")
    _add_dir("ft_greek_papyrus_v1", data_root / "ft_greek_papyrus_v1" / "train_xml", "greek_papyrus", xml_dir=data_root / "ft_greek_papyrus_v1" / "train_xml")

    # Muharaf Arabic
    muh_mf = data_root / "ft_arabic_muharaf" / "muharaf_manifest.json"
    if muh_mf.exists():
        for mp in json.loads(muh_mf.read_text(encoding="utf-8")).get("pages") or []:
            ip = Path(mp["image"])
            xp = Path(mp["xml"]) if mp.get("xml") else None
            if ip.exists():
                items.append(
                    {
                        "dataset": "ft_arabic_muharaf",
                        "image_path": str(ip),
                        "xml_path": str(xp) if xp and xp.exists() else None,
                        "in_compiled_train_xml": bool(xp and xp.exists()),
                        "declared_route": "arabic_naskh",
                    }
                )

    # All 14 dual-use corpora in data/corpora_htr/CATALOG.json
    cat_fp = data_root / "corpora_htr" / "CATALOG.json"
    if cat_fp.exists():
        for cinfo in json.loads(cat_fp.read_text(encoding="utf-8")).get("corpora") or []:
            cid = str(cinfo.get("id") or "")
            route = str(cinfo.get("route_bucket") or "")
            raw_dir = Path(str(cinfo.get("extracted_dir") or ""))
            if route in ROUTER_ROUTES and raw_dir.exists() and int(cinfo.get("n_images", 0)) > 0:
                _add_dir(f"htr:{cid}", raw_dir, route, xml_dir=raw_dir, recursive=True)

    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit all Rediscover training datasets for mislabeled/blank/mixed scans.")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-strips", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("data/eval/training_data_audit_v1.json"))
    args = ap.parse_args()

    model_dir = default_router_model_dir(args.data_root)
    tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")

    items = _gather_all_training_items(args.data_root)
    ds_counts = Counter(it["dataset"] for it in items)
    print(f"[Audit] Scanning {len(items)} training images across {len(ds_counts)} datasets ({args.workers} workers)...", flush=True)
    for ds, cnt in sorted(ds_counts.items()):
        print(f"    {ds:34s}: {cnt:4d} imgs", flush=True)

    # One lightweight 1-thread ONNX session per worker thread -> clean parallel throughput!
    import threading

    tls = threading.local()

    def _get_router() -> PaleographicCnnRouter:
        if not hasattr(tls, "router"):
            tls.router = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v1", intra_threads=1)
        return tls.router

    def _audit_one(it: dict[str, Any]) -> dict[str, Any]:
        router = _get_router()
        xp = Path(it["xml_path"]) if it.get("xml_path") else None
        txt = _extract_xml_text_quick(xp) if xp else ""
        try:
            vis = router.route_image(it["image_path"], max_strips=args.max_strips)
            txt_res = tsorter.classify_text(txt) if txt.strip() else None
            # Reuse sort_training_item logic cleanly without re-running CNN
            dec_route = it["declared_route"]
            dec_script = ROUTER_ROUTES[dec_route]["script"]
            warnings: list[str] = []

            if not vis.get("valid", False):
                bucket = "quarantine_blank"
                action = "QUARANTINE"
                warnings.append("BLANK_OR_LOW_INK")
            else:
                v_route = vis.get("recommended_route")
                v_conf = float(vis.get("confidence", 0.0))
                v_scripts = list(vis.get("scripts_detected") or [])
                v_top_script = max((vis.get("script_probs") or {"none": 0.0}).items(), key=lambda kv: kv[1])[0]
                v_top_sc_prob = float((vis.get("script_probs") or {}).get(v_top_script, 0.0))
                v_dec_sc_prob = float((vis.get("script_probs") or {}).get(dec_script, 0.0))
                t_dom_sc = (txt_res.get("script_profile") or {}).get("dominant_script") if txt_res and txt_res.get("valid") else None

                # Strong visual script mismatch (declared script prob < 0.25 AND another script prob >= 0.70!)
                if v_top_script != dec_script and v_top_sc_prob >= 0.70 and v_dec_sc_prob < 0.25:
                    warnings.append(f"STRONG_VISUAL_SCRIPT_MISMATCH(declared={dec_script}:{v_dec_sc_prob:.2f}, pred={v_top_script}:{v_top_sc_prob:.2f})")
                elif dec_script not in v_scripts and v_conf >= 0.65:
                    warnings.append(f"VISUAL_SCRIPT_MISMATCH(declared={dec_script}, visual={v_scripts})")

                if t_dom_sc and t_dom_sc not in {"none", dec_script}:
                    warnings.append(f"TEXT_SCRIPT_MISMATCH(declared={dec_script}, text={t_dom_sc})")

                if vis.get("is_mixed_script") or (txt_res and txt_res.get("is_mixed_script")):
                    warnings.append("MIXED_SCRIPT")
                if txt_res and txt_res.get("is_mixed_language"):
                    warnings.append("MIXED_LANGUAGE")

                if any("MISMATCH" in w for w in warnings):
                    bucket = "quarantine_mismatch"
                    action = "QUARANTINE_REVIEW"
                elif "MIXED_SCRIPT" in warnings:
                    bucket = "mixed_script"
                    action = "ROUTE_MULTILINGUAL"
                elif v_route != dec_route and v_conf >= 0.85:
                    bucket = "substyle_drift"
                    action = "SUBSTYLE_REVIEW"
                else:
                    bucket = "clean"
                    action = "ACCEPT"

            return {
                "dataset": it["dataset"],
                "image_path": it["image_path"],
                "xml_path": it.get("xml_path"),
                "in_compiled_train_xml": it["in_compiled_train_xml"],
                "declared_route": it["declared_route"],
                "bucket": bucket,
                "action": action,
                "warnings": warnings,
                "pred_route": vis.get("recommended_route") if vis.get("valid") else None,
                "pred_conf": vis.get("confidence", 0.0),
                "script_probs": vis.get("script_probs", {}),
                "scripts_detected": vis.get("scripts_detected", []),
                "predicted_century": vis.get("predicted_century"),
                "text_dom_script": (txt_res.get("script_profile") or {}).get("dominant_script") if txt_res and txt_res.get("valid") else None,
                "text_dom_lang": txt_res.get("dominant_language") if txt_res and txt_res.get("valid") else None,
                "text_snippet": txt[:120].replace("\n", " ") if txt else "",
            }
        except Exception as exc:
            return {
                "dataset": it["dataset"],
                "image_path": it["image_path"],
                "in_compiled_train_xml": it["in_compiled_train_xml"],
                "declared_route": it["declared_route"],
                "bucket": "error",
                "action": "ERROR",
                "warnings": [str(exc)],
                "pred_route": None,
                "pred_conf": 0.0,
                "script_probs": {},
            }

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, args.workers))) as ex:
        for idx, res in enumerate(ex.map(_audit_one, items), 1):
            results.append(res)
            if idx % 400 == 0 or idx == len(items):
                el = time.perf_counter() - t0
                print(f"  [Audit] {idx:4d}/{len(items)} ({el:.1f}s, {el/idx*1000:.0f} ms/img)...", flush=True)

    # Aggregate per-dataset stats
    by_ds: dict[str, Counter[str]] = defaultdict(Counter)
    by_ds_compiled_mismatch: Counter[str] = Counter()
    for r in results:
        by_ds[r["dataset"]][r["bucket"]] += 1
        if r["bucket"] in {"quarantine_mismatch", "quarantine_blank"} and r["in_compiled_train_xml"]:
            by_ds_compiled_mismatch[r["dataset"]] += 1

    # Rank highest-confidence mismatches (especially ones inside compiled training XMLs!)
    mismatches = [r for r in results if r["bucket"] == "quarantine_mismatch"]
    mismatches.sort(
        key=lambda r: (
            1 if r["in_compiled_train_xml"] else 0,
            1 if any("STRONG_VISUAL" in w or "TEXT_SCRIPT_MISMATCH" in w for w in r["warnings"]) else 0,
            float(r.get("pred_conf", 0.0)),
        ),
        reverse=True,
    )
    blanks = [r for r in results if r["bucket"] == "quarantine_blank"]
    blanks.sort(key=lambda r: (1 if r["in_compiled_train_xml"] else 0), reverse=True)
    mixed = [r for r in results if r["bucket"] == "mixed_script"]

    summary = {
        "total_scanned": len(results),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "overall_buckets": dict(Counter(r["bucket"] for r in results)),
        "per_dataset": {
            ds: {
                "total": sum(cnts.values()),
                "buckets": dict(cnts),
                "compiled_xml_flagged": int(by_ds_compiled_mismatch[ds]),
            }
            for ds, cnts in sorted(by_ds.items())
        },
        "top_mismatches": mismatches[:80],
        "top_blanks": blanks[:40],
        "sample_mixed_script": mixed[:40],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TRAINING DATA AUDIT SUMMARY ===", flush=True)
    print(f"Total scanned: {len(results)} in {summary['elapsed_sec']}s | buckets={summary['overall_buckets']}", flush=True)
    for ds, info in summary["per_dataset"].items():
        b = info["buckets"]
        print(
            f"  {ds:34s}: n={info['total']:4d} | clean={b.get('clean',0):4d} | "
            f"mismatch={b.get('quarantine_mismatch',0):3d} | blank={b.get('quarantine_blank',0):3d} | "
            f"mixed={b.get('mixed_script',0):3d} | substyle={b.get('substyle_drift',0):3d} | "
            f"in_xml_flagged={info['compiled_xml_flagged']:3d}",
            flush=True,
        )
    print("\n=== TOP 20 HIGHEST-CONFIDENCE MISMATCH CANDIDATES ===", flush=True)
    for m in mismatches[:20]:
        print(
            f"  [{m['dataset']}] in_xml={m['in_compiled_train_xml']} | {Path(m['image_path']).name} | "
            f"declared={m['declared_route']} -> pred={m['pred_route']} ({m['pred_conf']:.2f}) | "
            f"scripts={m['script_probs']} | text_sc={m['text_dom_script']} | {m['warnings']}",
            flush=True,
        )
    print(f"\nSaved full audit report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
