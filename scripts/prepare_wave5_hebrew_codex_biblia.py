"""Prepare Medieval Hebrew Codex Dataset from BiblIA_01 ALTO 4.2 (CC-BY-NC-SA-4.0, Zenodo 5167263).

Strictly obeys:
  - Pure Medieval Hebrew codex provenance ONLY (`BiblIA_dataset` CC-BY-NC-SA-4.0, zero Genizah cursive lines)
  - Official `catalogue.txt` `test` split strictly quarantined into `data/eval/packs/gold19_hebrew_biblia_codex/`
  - Exact coordinate rescaling when IIIF images were downloaded at working resolution (1800px)
  - Capping giant >2400px scans proportionally so no line crop stalls Kraken epochs (>1600px guard)
"""
from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from PIL import Image

BIB_ROOT = Path("data/corpora_htr/hebrew_biblia_med/extracted/BiblIA_dataset/BiblIA_dataset")
OUT_ROOT = Path("data/ft_hebrew_codex_biblia_v1")
EVAL_PACK_DIR = Path("data/eval/packs/gold19_hebrew_biblia_codex")
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
MAX_SIDE = 2200


def _scale_pts_str(pts_str: str, sx: float, sy: float, w: int, h: int) -> str:
    nums = [float(x) for x in pts_str.replace(",", " ").split() if x.strip()]
    out: list[str] = []
    for i in range(0, len(nums) - 1, 2):
        x = max(0, min(w - 1, int(round(nums[i] * sx))))
        y = max(0, min(h - 1, int(round(nums[i + 1] * sy))))
        out.append(f"{x},{y}")
    return " ".join(out)


def _convert_alto_to_pagexml(
    xml_path: Path,
    img_path: Path,
    out_dir: Path,
    stem: str,
) -> tuple[Path, Path, int, str] | None:
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return None
    ns = {"a": root.tag.split("}")[0].lstrip("{")} if "}" in root.tag else {}
    pg = root.find(".//a:Page", ns) if ns else root.find(".//Page")
    if pg is None:
        return None
    pw = float(pg.attrib.get("WIDTH", 0) or 0)
    ph = float(pg.attrib.get("HEIGHT", 0) or 0)

    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB")
        iw, ih = im_rgb.size
        if pw <= 0 or ph <= 0:
            pw, ph = float(iw), float(ih)
        # Cap working resolution to MAX_SIDE while keeping exact aspect ratio
        longest = max(iw, ih)
        if longest > MAX_SIDE:
            sc = MAX_SIDE / float(longest)
            nw = max(64, int(round(iw * sc)))
            nh = max(64, int(round(ih * sc)))
            im_rgb = im_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            tw, th = nw, nh
        else:
            tw, th = iw, ih

        sx = tw / float(pw)
        sy = th / float(ph)

        out_dir.mkdir(parents=True, exist_ok=True)
        out_jpg = out_dir / f"{stem}.jpg"
        out_xml = out_dir / f"{stem}.xml"

        # Build clean PAGE-XML
        pc = ET.Element("PcGts", xmlns=PAGE_NS)
        meta = ET.SubElement(pc, "Metadata")
        ET.SubElement(meta, "Creator").text = "Rediscover-BiblIA-ALTO-Converter"
        page_el = ET.SubElement(
            pc,
            "Page",
            imageFilename=out_jpg.name,
            imageWidth=str(tw),
            imageHeight=str(th),
        )
        reg = ET.SubElement(page_el, "TextRegion", id="r0", custom="structure {type:text;}")
        ET.SubElement(reg, "Coords", points=f"0,0 {tw-1},0 {tw-1},{th-1} 0,{th-1}")

        tls = root.findall(".//a:TextLine", ns) if ns else root.findall(".//TextLine")
        kept = 0
        gt_lines: list[str] = []
        for idx, tl in enumerate(tls):
            strings = tl.findall("a:String", ns) if ns else tl.findall("String")
            txt = " ".join((s.attrib.get("CONTENT") or "").strip() for s in strings).strip()
            if not txt:
                continue
            bl_raw = (tl.attrib.get("BASELINE") or "").strip()
            poly_el = tl.find(".//a:Polygon", ns) if ns else tl.find(".//Polygon")
            poly_raw = (poly_el.attrib.get("POINTS") or "").strip() if poly_el is not None else ""
            if not bl_raw:
                hpos = float(tl.attrib.get("HPOS", 0))
                vpos = float(tl.attrib.get("VPOS", 0))
                w_l = float(tl.attrib.get("WIDTH", 0))
                h_l = float(tl.attrib.get("HEIGHT", 0))
                if w_l <= 4 or h_l <= 4:
                    continue
                bl_raw = f"{hpos} {vpos + 0.75 * h_l} {hpos + w_l} {vpos + 0.75 * h_l}"
            if not poly_raw:
                hpos = float(tl.attrib.get("HPOS", 0))
                vpos = float(tl.attrib.get("VPOS", 0))
                w_l = float(tl.attrib.get("WIDTH", 0))
                h_l = float(tl.attrib.get("HEIGHT", 0))
                if w_l <= 4 or h_l <= 4:
                    continue
                poly_raw = f"{hpos} {vpos} {hpos+w_l} {vpos} {hpos+w_l} {vpos+h_l} {hpos} {vpos+h_l}"

            bl_pts = _scale_pts_str(bl_raw, sx, sy, tw, th)
            poly_pts = _scale_pts_str(poly_raw, sx, sy, tw, th)
            if len(bl_pts.split()) < 2 or len(poly_pts.split()) < 3:
                continue

            # Guard against oversized line crops (>1600px wide)
            xs_p = [int(p.split(",")[0]) for p in poly_pts.split()]
            if (max(xs_p) - min(xs_p)) > 1650:
                continue

            tl_el = ET.SubElement(reg, "TextLine", id=f"l{kept:04d}", custom="structure {type:default;}")
            ET.SubElement(tl_el, "Coords", points=poly_pts)
            ET.SubElement(tl_el, "Baseline", points=bl_pts)
            te = ET.SubElement(tl_el, "TextEquiv")
            ET.SubElement(te, "Unicode").text = txt
            gt_lines.append(txt)
            kept += 1

        if kept == 0:
            return None
        im_rgb.save(out_jpg, format="JPEG", quality=92)
        ET.ElementTree(pc).write(out_xml, encoding="utf-8", xml_declaration=True)
        return out_jpg, out_xml, kept, "\n".join(gt_lines)


def main() -> int:
    train_dir = OUT_ROOT / "train_page"
    val_dir = OUT_ROOT / "val_page"
    test_dir = OUT_ROOT / "test_page"
    for d in (train_dir, val_dir, test_dir, EVAL_PACK_DIR / "images", EVAL_PACK_DIR / "gt"):
        d.mkdir(parents=True, exist_ok=True)

    with (BIB_ROOT / "catalogue.txt").open(encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    # Group train shelfmarks for deterministic manuscript-disjoint val split (~10% of train)
    train_rows = [r for r in rows if (r.get("test/train") or "").strip().lower() != "test"]
    test_rows = [r for r in rows if (r.get("test/train") or "").strip().lower() == "test"]

    # Pick 1 shelfmark per script_type from train for val (strictly manuscript-disjoint!)
    val_shelfmarks: set[str] = set()
    by_stype: dict[str, list[str]] = {}
    for r in train_rows:
        st = (r.get("script_type") or "").strip()
        sm = (r.get("Shelfmark") or "").strip()
        if st and sm and sm not in by_stype.setdefault(st, []):
            by_stype[st].append(sm)
    for st, sms in sorted(by_stype.items()):
        if len(sms) >= 3:
            val_shelfmarks.add(sms[-1])
            if len(sms) >= 8:
                val_shelfmarks.add(sms[-2])

    counts = {"train_pages": 0, "train_lines": 0, "val_pages": 0, "val_lines": 0, "test_pages": 0, "test_lines": 0}
    eval_items: list[dict[str, Any]] = []

    for r in rows:
        fn = (r.get("filename") or "").strip()
        stype = (r.get("script_type") or "").strip()
        sm = (r.get("Shelfmark") or "").strip()
        split_raw = (r.get("test/train") or "").strip().lower()
        if not fn:
            continue
        sub = "Ashkenazy" if stype.startswith("Ashkenaz") else stype
        xp = BIB_ROOT / sub / fn
        jp = xp.with_suffix(".jpg")
        if not xp.exists() or not jp.exists():
            continue

        stem = f"biblia_{sub.lower()}_{xp.stem}"
        if split_raw == "test":
            res = _convert_alto_to_pagexml(xp, jp, test_dir, stem)
            if res:
                oj, ox, n_ln, gt_txt = res
                counts["test_pages"] += 1
                counts["test_lines"] += n_ln
                # Also write into frozen zero-leakage Eval Pack
                ep_img = EVAL_PACK_DIR / "images" / oj.name
                ep_gt = EVAL_PACK_DIR / "gt" / f"{stem}.txt"
                ep_img.write_bytes(oj.read_bytes())
                ep_gt.write_text(gt_txt, encoding="utf-8")
                eval_items.append(
                    {
                        "item_id": stem,
                        "shelfmark": sm,
                        "script": "hebrew",
                        "script_style": stype,
                        "date": (r.get("Date") or "").strip(),
                        "library": (r.get("library") or "").strip(),
                        "image_path": str(ep_img.as_posix()),
                        "gt_path": str(ep_gt.as_posix()),
                        "n_lines": n_ln,
                    }
                )
        elif sm in val_shelfmarks:
            res = _convert_alto_to_pagexml(xp, jp, val_dir, stem)
            if res:
                counts["val_pages"] += 1
                counts["val_lines"] += res[2]
        else:
            res = _convert_alto_to_pagexml(xp, jp, train_dir, stem)
            if res:
                counts["train_pages"] += 1
                counts["train_lines"] += res[2]

    manifest = {
        "pack_id": "gold19_hebrew_biblia_codex",
        "description": "Official BiblIA_01 held-out test set (CC-BY-NC-SA-4.0, Ashkenazi + Italian + Sephardi Hebrew codices)",
        "license": "CC-BY-NC-SA-4.0",
        "script": "hebrew",
        "items": eval_items,
    }
    (EVAL_PACK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_ROOT / "dataset_summary.json").write_text(
        json.dumps({"counts": counts, "val_shelfmarks": sorted(val_shelfmarks)}, indent=2),
        encoding="utf-8",
    )
    print(f"[BiblIA Prep] Done: {counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
