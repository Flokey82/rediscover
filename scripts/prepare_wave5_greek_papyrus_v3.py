"""Prepare Wave 5 Greek Papyrus v3 Expansion: ICDAR 2023 Homer Papyri (152 train + 34 held-out test) + Quarantine.

Reconstructs pixel-exact PAGE-XML lines from the 35,597 human-annotated character boxes in
`HomerCompTraining.json` (and 9,773 in `AnswersToTesting.json`), normalizes Greek labels to
lowercase unaccented Greek with lunate sigma (`ϲ`, U+03F2) matching Zenon + Hell-Date, caps
working resolution at 2200px (preventing >1600px line-crop stalls), and enforces strict MD5/stem
quarantine against all frozen `data/eval/packs/` manifests.
"""
from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, str(Path.cwd()))
from scripts.build_helldate_greek_papyri import cluster_chars_into_lines

ICDAR_ROOT = Path(
    "data/corpora_htr/w5_greek_icdar2023_papyri/extracted/"
    "ICDAR2023_Competition_on_Detection_and_Recognition_of_Greek_Letters_on_Papyri_Dataset"
)
OUT_ROOT = Path("data/ft_greek_papyrus_v3")
EVAL_PACK_DIR = Path("data/eval/packs/w5_eval_greek_icdar2023")
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
MAX_SIDE = 2200


def _norm_greek_char(raw: str) -> str:
    s = unicodedata.normalize("NFD", (raw or "").strip())
    stripped = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    if not stripped:
        return ""
    ch = stripped[0].lower()
    # Map Latin lookalikes (e.g., K, A, B, E, H, I, M, N, O, P, T, X, Y, Z) or final/standard sigma -> lunate sigma
    lat_to_grk = {
        "a": "α", "b": "β", "e": "ε", "z": "ζ", "h": "η", "i": "ι", "k": "κ",
        "m": "μ", "n": "ν", "o": "ο", "p": "ρ", "t": "τ", "y": "υ", "x": "χ", "c": "ϲ",
    }
    if ch in lat_to_grk:
        ch = lat_to_grk[ch]
    if ch in {"σ", "ς"}:
        ch = "ϲ"
    if "\u0370" <= ch <= "\u03FF":
        return ch
    return ""


def _collect_frozen_eval_hashes() -> tuple[set[str], set[str]]:
    md5s: set[str] = set()
    stems: set[str] = set()
    for pack_id in ("p2_greek_papyri_byz", "s13_eval_greek_papyrus_helldate", "gold20_greek_byz_pap"):
        pdir = Path("data/eval/packs") / pack_id
        if not pdir.exists():
            continue
        for fp in pdir.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"}:
                stems.add(fp.stem.lower())
                md5s.add(hashlib.md5(fp.read_bytes()).hexdigest())
    return md5s, stems


def _build_split(
    coco_json: Path,
    img_root: Path,
    out_dir: Path,
    *,
    prefix: str,
    frozen_md5s: set[str],
    frozen_stems: set[str],
    eval_pack_out: Path | None = None,
) -> dict[str, Any]:
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    cats = {int(c["id"]): _norm_greek_char(str(c.get("name") or "")) for c in data.get("categories", [])}

    # Index all image files on disk by basename
    disk_imgs: dict[str, Path] = {}
    for fp in img_root.rglob("*"):
        if fp.is_file() and fp.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"} and not fp.name.startswith("._"):
            disk_imgs[fp.name] = fp

    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        iid = int(ann["image_id"])
        ch = cats.get(int(ann["category_id"]), "")
        bb = ann.get("bbox")
        if not ch or not bb or len(bb) < 4:
            continue
        x, y, w, h = [float(v) for v in bb[:4]]
        if w <= 1 or h <= 1:
            continue
        anns_by_img.setdefault(iid, []).append(
            {
                "ch": ch,
                "x0": x,
                "y0": y,
                "x1": x + w,
                "y1": y + h,
                "w": w,
                "h": h,
                "xc": x + 0.5 * w,
                "yc": y + 0.5 * h,
                "zone_id": 0,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if eval_pack_out is not None:
        (eval_pack_out / "images").mkdir(parents=True, exist_ok=True)
        (eval_pack_out / "gt").mkdir(parents=True, exist_ok=True)

    pages_ok = 0
    lines_ok = 0
    quarantined = 0
    eval_items: list[dict[str, Any]] = []

    for im_rec in data.get("images", []):
        iid = int(im_rec["id"])
        bn = Path(str(im_rec.get("file_name") or "")).name
        src_img = disk_imgs.get(bn)
        if src_img is None:
            continue
        md5 = hashlib.md5(src_img.read_bytes()).hexdigest()
        if md5 in frozen_md5s or src_img.stem.lower() in frozen_stems:
            quarantined += 1
            continue

        raw_chars = anns_by_img.get(iid) or []
        if len(raw_chars) < 8:
            continue

        with Image.open(src_img) as im:
            im_rgb = im.convert("RGB")
            iw, ih = im_rgb.size
            cw = float(im_rec.get("width") or iw)
            ch_im = float(im_rec.get("height") or ih)
            longest = max(iw, ih)
            if longest > MAX_SIDE:
                sc = MAX_SIDE / float(longest)
                tw = max(64, int(round(iw * sc)))
                th = max(64, int(round(ih * sc)))
                im_rgb = im_rgb.resize((tw, th), Image.Resampling.LANCZOS)
            else:
                tw, th = iw, ih

            sx = tw / float(max(1.0, cw))
            sy = th / float(max(1.0, ch_im))
            scaled_chars = []
            for c in raw_chars:
                x0, y0, x1, y1 = c["x0"] * sx, c["y0"] * sy, c["x1"] * sx, c["y1"] * sy
                scaled_chars.append(
                    {
                        "ch": c["ch"],
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "w": max(1.0, x1 - x0),
                        "h": max(1.0, y1 - y0),
                        "xc": 0.5 * (x0 + x1),
                        "yc": 0.5 * (y0 + y1),
                        "zone_id": 0,
                    }
                )

            lines = cluster_chars_into_lines(scaled_chars, tw, th)
            lines = [ln for ln in lines if len((ln.get("text") or "").strip()) >= 3]
            if not lines:
                continue

            stem = f"{prefix}_{iid:04d}_{src_img.stem}"
            out_jpg = out_dir / f"{stem}.jpg"
            out_xml = out_dir / f"{stem}.xml"

            pc = ET.Element("PcGts", xmlns=PAGE_NS)
            pg = ET.SubElement(pc, "Page", imageFilename=out_jpg.name, imageWidth=str(tw), imageHeight=str(th))
            reg = ET.SubElement(pg, "TextRegion", id="r0", custom="structure {type:text;}")
            ET.SubElement(reg, "Coords", points=f"0,0 {tw-1},0 {tw-1},{th-1} 0,{th-1}")

            gt_lines: list[str] = []
            kept = 0
            for ln in lines:
                poly = ln.get("poly") or []
                bl = ln.get("baseline") or []
                txt = (ln.get("text") or "").strip()
                if len(poly) < 3 or len(bl) < 2 or not txt:
                    continue
                xs_p = [int(p[0]) for p in poly]
                if (max(xs_p) - min(xs_p)) > 1650:
                    continue
                tl = ET.SubElement(reg, "TextLine", id=f"l{kept:04d}", custom="structure {type:default;}")
                ET.SubElement(tl, "Coords", points=" ".join(f"{int(p[0])},{int(p[1])}" for p in poly))
                ET.SubElement(tl, "Baseline", points=" ".join(f"{int(p[0])},{int(p[1])}" for p in bl))
                te = ET.SubElement(tl, "TextEquiv")
                ET.SubElement(te, "Unicode").text = txt
                gt_lines.append(txt)
                kept += 1

            if kept == 0:
                continue
            im_rgb.save(out_jpg, format="JPEG", quality=92)
            ET.ElementTree(pc).write(out_xml, encoding="utf-8", xml_declaration=True)
            pages_ok += 1
            lines_ok += kept

            if eval_pack_out is not None:
                ep_img = eval_pack_out / "images" / out_jpg.name
                ep_gt = eval_pack_out / "gt" / f"{stem}.txt"
                ep_img.write_bytes(out_jpg.read_bytes())
                ep_gt.write_text("\n".join(gt_lines), encoding="utf-8")
                eval_items.append(
                    {
                        "item_id": stem,
                        "shelfmark": src_img.stem,
                        "script": "greek",
                        "image_path": str(ep_img.as_posix()),
                        "gt_path": str(ep_gt.as_posix()),
                        "n_lines": kept,
                    }
                )

    if eval_pack_out is not None:
        manifest = {
            "pack_id": "w5_eval_greek_icdar2023",
            "description": "ICDAR 2023 Homer Papyri official held-out test split (34 unseen ancient Greek papyri)",
            "license": "CC-BY-NC-4.0",
            "script": "greek",
            "items": eval_items,
        }
        (eval_pack_out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"pages": pages_ok, "lines": lines_ok, "quarantined": quarantined}


def main() -> int:
    frozen_md5s, frozen_stems = _collect_frozen_eval_hashes()
    print(f"[Greek Papyrus v3] Frozen eval quarantine: {len(frozen_md5s)} hashes / {len(frozen_stems)} stems", flush=True)
    tr_st = _build_split(
        ICDAR_ROOT / "2a.Training/HomerCompTraining.json",
        ICDAR_ROOT / "2a.Training/images",
        OUT_ROOT / "icdar_train_page",
        prefix="icdar23_tr",
        frozen_md5s=frozen_md5s,
        frozen_stems=frozen_stems,
    )
    te_st = _build_split(
        ICDAR_ROOT / "2c.Answers/AnswersToTesting.json",
        ICDAR_ROOT / "2b.Testing/images",
        OUT_ROOT / "icdar_test_page",
        prefix="icdar23_te",
        frozen_md5s=frozen_md5s,
        frozen_stems=frozen_stems,
        eval_pack_out=EVAL_PACK_DIR,
    )
    summary = {"icdar_train": tr_st, "icdar_test": te_st}
    (OUT_ROOT / "icdar_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Greek Papyrus v3] ICDAR 2023 staged: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
