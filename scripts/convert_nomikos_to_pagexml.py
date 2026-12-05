"""Convert Nomikos HF page+line parquet datasets into standard PAGE-XML + JPEG for Section 13 Gatekeeper."""

from __future__ import annotations

import argparse
import io
import xml.etree.ElementTree as ET
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"


def convert_nomikos(extracted_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines_pq = extracted_dir / "data" / "lines" / "train-00000-of-00001.parquet"
    pages_pq = extracted_dir / "data" / "pages" / "train-00000-of-00001.parquet"
    pt = pq.read_table(pages_pq)
    lt = pq.read_table(lines_pq)

    lines_by_page: dict[tuple[str, int], list[dict]] = {}
    for i in range(lt.num_rows):
        ms = str(lt["manuscript"][i].as_py())
        pidx = int(lt["page_index"][i].as_py())
        lines_by_page.setdefault((ms, pidx), []).append(
            {
                "line_index": int(lt["line_index"][i].as_py()),
                "text": str(lt["text"][i].as_py() or "").strip(),
                "polygon": lt["polygon"][i].as_py(),
                "baseline": lt["baseline"][i].as_py(),
                "bbox": lt["bbox"][i].as_py(),
            }
        )

    ET.register_namespace("", PAGE_NS)
    n_pages = 0
    n_lines_total = 0
    for i in range(pt.num_rows):
        ms = str(pt["manuscript"][i].as_py())
        pidx = int(pt["page_index"][i].as_py())
        img_obj = pt["image"][i].as_py()
        stem = f"{ms}_{pidx:04d}".replace("/", "_")
        img_name = f"{stem}.jpg"
        if isinstance(img_obj, dict) and img_obj.get("bytes"):
            im = Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
        else:
            # Find in images/<ms>/
            cands = sorted((extracted_dir / "images" / ms).glob(f"{pidx:04d}.*"))
            if not cands:
                continue
            im = Image.open(cands[0]).convert("RGB")
        w, h = im.size
        im.save(out_dir / img_name, format="JPEG", quality=93)

        pcgts = ET.Element(f"{{{PAGE_NS}}}PcGts")
        meta = ET.SubElement(pcgts, f"{{{PAGE_NS}}}Metadata")
        ET.SubElement(meta, f"{{{PAGE_NS}}}Creator").text = "Rediscover-Nomikos-Converter"
        page_el = ET.SubElement(
            pcgts,
            f"{{{PAGE_NS}}}Page",
            {"imageFilename": img_name, "imageWidth": str(w), "imageHeight": str(h)},
        )
        reg = ET.SubElement(page_el, f"{{{PAGE_NS}}}TextRegion", {"id": "r_main"})
        ET.SubElement(reg, f"{{{PAGE_NS}}}Coords", {"points": f"0,0 {w-1},0 {w-1},{h-1} 0,{h-1}"})

        plines = sorted(lines_by_page.get((ms, pidx), []), key=lambda x: x["line_index"])
        for li, row in enumerate(plines):
            txt = row["text"]
            if not txt:
                continue
            poly = row["polygon"] or []
            bl = row["baseline"] or []
            if len(poly) >= 3:
                poly_s = " ".join(f"{max(0, min(w-1, int(p[0])))},{max(0, min(h-1, int(p[1])))}" for p in poly)
            elif row["bbox"] and len(row["bbox"]) == 4:
                x0, y0, x1, y1 = [int(v) for v in row["bbox"]]
                poly_s = f"{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"
            else:
                continue
            if len(bl) >= 2:
                bl_s = " ".join(f"{max(0, min(w-1, int(p[0])))},{max(0, min(h-1, int(p[1])))}" for p in bl)
            else:
                xs = [int(p.split(",")[0]) for p in poly_s.split()]
                ys = [int(p.split(",")[1]) for p in poly_s.split()]
                yb = int(min(ys) + 0.78 * max(1, max(ys) - min(ys)))
                bl_s = f"{min(xs)},{yb} {max(xs)},{yb}"

            tl = ET.SubElement(reg, f"{{{PAGE_NS}}}TextLine", {"id": f"l_{li:04d}"})
            ET.SubElement(tl, f"{{{PAGE_NS}}}Coords", {"points": poly_s})
            ET.SubElement(tl, f"{{{PAGE_NS}}}Baseline", {"points": bl_s})
            te = ET.SubElement(tl, f"{{{PAGE_NS}}}TextEquiv")
            ET.SubElement(te, f"{{{PAGE_NS}}}Unicode").text = txt
            n_lines_total += 1

        (out_dir / f"{stem}.xml").write_text(ET.tostring(pcgts, encoding="unicode"), encoding="utf-8")
        n_pages += 1

    print(f"[Nomikos->PAGE] {extracted_dir.parent.name}: converted {n_pages} pages / {n_lines_total} lines -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    convert_nomikos(a.extracted_dir, a.out_dir)
