"""Section 13 Testdata Expansion Gatekeeper: Sort, Quarantine, Zero-Leakage & Hand-Cluster Split.

Implements the mandatory Section 8 + Section 13 corpus expansion rules BEFORE any new
corpus enters Kraken specialist training:
  1. Purges/skips corrupt macOS `._*` and `__MACOSX` artifacts.
  2. Builds a global zero-leakage exclusion index across ALL `data/eval/packs/*/manifest.json`
     and `data/corpora_htr/exotic_htr_gt/*/{pagexml,lines}/{test,eval}/*` (stems, shelfmarks,
     normalized tokens, and image MD5 hashes).
  3. Runs Wave B MobileNetV3-Small ONNX Visual Router (`PaleographicCnnRouter`) +
     Stage 2 `TextLanguageSorter` via `sort_training_item()` on every page (PAGE-XML or ALTO-XML).
  4. Quarantines `quarantine_blank`, `quarantine_mismatch`, corrupt/empty files, and splits
     `mixed_script` / `mixed_language` / `transliterated_latin` out of single-script shards.
  5. Writes a persistent audit manifest `data/eval/sorted_s13_<corpus_id>.json`.
  6. Optionally stages accepted clean pages into Kraken-ready PAGE-XML + JPG (auto-converting
     ALTO-XML to PAGE-XML with baselines and synthesizing missing baselines from Coords) AND
     carves a strictly disjoint held-out eval pack grouped by manuscript/hand cluster
     (`cluster_hands_for_leakage_free_split`).

Usage:
  python scripts/section13_sort_and_quarantine.py \
      --corpus-id greek_palatine_anthology_10c \
      --input-dir data/corpora_htr/greek_palatine_anthology_10c/extracted \
      --declared-route greek_byzantine \
      --out-report data/eval/sorted_s13_greek_palatine_anthology_10c.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rediscover.ocr.script_router import (
    ROUTER_ROUTES,
    PaleographicCnnRouter,
    TextLanguageSorter,
    cluster_hands_for_leakage_free_split,
    default_router_model_dir,
    sort_training_item,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_global_eval_exclusions(data_root: Path = Path("data")) -> dict[str, set[str]]:
    """Collect every held-out eval stem, normalized stem, shelfmark token, and image MD5."""
    stems: set[str] = set()
    norm_stems: set[str] = set()
    md5s: set[str] = set()

    packs_dir = data_root / "eval" / "packs"
    if packs_dir.exists():
        for mf in sorted(packs_dir.glob("*/manifest.json")):
            try:
                doc = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for it in doc.get("items") or []:
                for key in ("item_id", "shelfmark", "source_id", "filename"):
                    val = str(it.get(key) or "").strip()
                    if not val:
                        continue
                    stems.add(val.lower())
                    # Also add last path segment after '/' or ' / '
                    tail = val.split("/")[-1].strip()
                    if tail:
                        stems.add(tail.lower())
                        nt = _norm_token(tail)
                        if len(nt) >= 6:
                            norm_stems.add(nt)
                    nv = _norm_token(val)
                    if len(nv) >= 6:
                        norm_stems.add(nv)
                ip_s = str(it.get("image_path") or "").strip()
                if ip_s:
                    ip = Path(ip_s)
                    stems.add(ip.stem.lower())
                    nt = _norm_token(ip.stem)
                    if len(nt) >= 6:
                        norm_stems.add(nt)
                    if ip.exists():
                        try:
                            md5s.add(_md5_file(ip))
                        except OSError:
                            pass

    # Also quarantine exotic_htr_gt test/eval splits!
    exotic_root = data_root / "corpora_htr" / "exotic_htr_gt"
    if exotic_root.exists():
        for split_dir in exotic_root.glob("*/*/test"):
            for p in split_dir.glob("*"):
                if p.is_file():
                    stems.add(p.stem.lower())
                    nt = _norm_token(p.stem)
                    if len(nt) >= 6:
                        norm_stems.add(nt)
        for split_dir in exotic_root.glob("*/*/eval"):
            for p in split_dir.glob("*"):
                if p.is_file():
                    stems.add(p.stem.lower())
                    nt = _norm_token(p.stem)
                    if len(nt) >= 6:
                        norm_stems.add(nt)

    return {"stems": stems, "norm_stems": norm_stems, "md5s": md5s}


def is_eval_leakage(img_path: Path, xml_path: Path | None, exclusions: dict[str, set[str]]) -> str | None:
    """Return leakage reason string if `(img_path, xml_path)` matches any frozen eval item."""
    candidates = [img_path.stem.lower()]
    if xml_path is not None:
        candidates.append(xml_path.stem.lower())
    for c in candidates:
        if c in exclusions["stems"]:
            return f"EXACT_EVAL_STEM({c})"
        nc = _norm_token(c)
        if len(nc) >= 8 and nc in exclusions["norm_stems"]:
            return f"NORM_EVAL_STEM({c})"
        # Check if any eval item_id ends with this exact stem (e.g. gold12_greek_byz_ren_00_<corpus>_<stem>)
        if len(nc) >= 8:
            for ns in exclusions["norm_stems"]:
                if ns.endswith(nc) and len(nc) >= 10:
                    return f"SUFFIX_EVAL_STEM({c}->{ns})"
    try:
        h = _md5_file(img_path)
        if h in exclusions["md5s"]:
            return f"EXACT_IMAGE_MD5({h[:12]})"
    except OSError:
        pass
    return None


def _is_junk(p: Path) -> bool:
    return p.name.startswith("._") or "__MACOSX" in p.parts or p.name.startswith(".")


def discover_image_xml_pairs(input_dir: Path) -> list[dict[str, Any]]:
    """Pair PAGE-XML or ALTO-XML files with their matching images inside `input_dir`.

    Prefers PAGE-XML (`PcGts`) over ALTO-XML when both exist for the same image.
    """
    all_xmls = [p for p in sorted(input_dir.rglob("*.xml")) if not _is_junk(p)]
    page_xmls: list[Path] = []
    alto_xmls: list[Path] = []
    for xp in all_xmls:
        try:
            head = xp.read_bytes()[:600].decode("utf-8", "ignore").lower()
        except OSError:
            continue
        if "pcgts" in head:
            page_xmls.append(xp)
        elif "<alto" in head or "alto" in head[:250]:
            alto_xmls.append(xp)

    img_by_name: dict[str, Path] = {}
    img_by_stem: dict[str, Path] = {}
    img_by_norm: dict[str, Path] = {}
    for ip in sorted(input_dir.rglob("*")):
        if ip.is_file() and not _is_junk(ip) and ip.suffix.lower() in IMG_EXTS:
            img_by_name[ip.name] = ip
            img_by_name[ip.name.lower()] = ip
            img_by_stem[ip.stem] = ip
            img_by_stem[ip.stem.lower()] = ip
            img_by_norm[_norm_token(ip.stem)] = ip

    def _match_img(xp: Path, fmt: str) -> Path | None:
        try:
            root = ET.parse(xp).getroot()
            if fmt == "page":
                pg = root.find(".//{*}Page")
                if pg is not None:
                    fn = Path(str(pg.attrib.get("imageFilename") or "")).name
                    if fn:
                        hit = (
                            img_by_name.get(fn)
                            or img_by_name.get(fn.lower())
                            or img_by_stem.get(Path(fn).stem)
                            or img_by_stem.get(Path(fn).stem.lower())
                        )
                        if hit:
                            return hit
            else:
                fn_el = root.find(".//{*}fileName")
                if fn_el is not None and fn_el.text:
                    fn = Path(fn_el.text.strip()).name
                    hit = (
                        img_by_name.get(fn)
                        or img_by_name.get(fn.lower())
                        or img_by_stem.get(Path(fn).stem)
                        or img_by_stem.get(Path(fn).stem.lower())
                    )
                    if hit:
                        return hit
        except Exception:
            pass
        # Stem fallbacks (also handle e.g. foo.tif.original.xml -> foo.tif.original.jpg)
        st = xp.stem
        for cand in (st, st.lower(), Path(st).stem, Path(st).stem.lower()):
            if cand in img_by_stem:
                return img_by_stem[cand]
        return img_by_norm.get(_norm_token(st))

    seen_imgs: set[Path] = set()
    pairs: list[dict[str, Any]] = []
    for fmt, xlist in (("page", page_xmls), ("alto", alto_xmls)):
        for xp in xlist:
            ip = _match_img(xp, fmt)
            if ip is None or not ip.exists():
                continue
            rip = ip.resolve()
            if rip in seen_imgs:
                continue
            seen_imgs.add(rip)
            pairs.append({"img": ip, "xml": xp, "format": fmt, "stem": xp.stem})
    return pairs


def extract_lines_and_convert_to_pagexml(
    xml_path: Path,
    fmt: str,
    img_name: str,
    w: int,
    h: int,
) -> tuple[str, int, str]:
    """Convert PAGE-XML or ALTO-XML into clean Kraken-ready PAGE-XML with guaranteed `<Baseline>`s."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    if fmt == "page":
        ns = ""
        if root.tag.startswith("{") and "}" in root.tag:
            ns = root.tag[: root.tag.index("}") + 1]
        pg = root.find(".//{*}Page")
        if pg is not None:
            pg.set("imageFilename", img_name)
            pg.set("imageWidth", str(int(w)))
            pg.set("imageHeight", str(int(h)))
        lines: list[str] = []
        for tl in root.findall(".//{*}TextLine"):
            te = tl.find("{*}TextEquiv/{*}Unicode")
            if te is None:
                te = tl.find(".//{*}Unicode")
            txt = (te.text or "").strip() if te is not None else ""
            if txt:
                lines.append(txt)
            if tl.find("{*}Baseline") is None:
                coords = tl.find("{*}Coords")
                pts_str = (coords.attrib.get("points") or "").strip() if coords is not None else ""
                xs, ys = [], []
                for pair in pts_str.split():
                    if "," in pair:
                        px, py = pair.split(",", 1)
                        try:
                            xs.append(int(float(px)))
                            ys.append(int(float(py)))
                        except ValueError:
                            pass
                if xs and ys:
                    x0, x1 = max(0, min(xs)), min(int(w) - 1, max(xs))
                    y0, y1 = max(0, min(ys)), min(int(h) - 1, max(ys))
                    y_base = int(y0 + 0.78 * max(1, y1 - y0))
                    if x1 > x0 + 4:
                        bl_el = ET.Element(f"{ns}Baseline", {"points": f"{x0},{y_base} {x1},{y_base}"})
                        tl.insert(1, bl_el)
        return ET.tostring(root, encoding="unicode"), len(lines), "\n".join(lines)

    # ALTO -> clean PAGE-XML conversion
    ET.register_namespace("", PAGE_NS)
    pcgts = ET.Element(f"{{{PAGE_NS}}}PcGts")
    meta = ET.SubElement(pcgts, f"{{{PAGE_NS}}}Metadata")
    ET.SubElement(meta, f"{{{PAGE_NS}}}Creator").text = "Rediscover-Section13-Gatekeeper"
    page_el = ET.SubElement(
        pcgts,
        f"{{{PAGE_NS}}}Page",
        {"imageFilename": img_name, "imageWidth": str(int(w)), "imageHeight": str(int(h))},
    )
    region_el = ET.SubElement(page_el, f"{{{PAGE_NS}}}TextRegion", {"id": "r_main"})
    ET.SubElement(region_el, f"{{{PAGE_NS}}}Coords", {"points": f"0,0 {w-1},0 {w-1},{h-1} 0,{h-1}"})

    lines = []
    idx = 0
    for tl in root.iter():
        if not tl.tag.endswith("TextLine"):
            continue
        words = [st.attrib.get("CONTENT", "") for st in tl.iter() if st.tag.endswith("String")]
        txt = " ".join(x for x in words if x).strip()
        if not txt:
            continue
        # Extract polygon or bbox
        poly_pts = ""
        for sh in tl.iter():
            if sh.tag.endswith("Polygon") and sh.attrib.get("POINTS"):
                raw = sh.attrib["POINTS"].strip().split()
                if len(raw) >= 6 and len(raw) % 2 == 0:
                    poly_pts = " ".join(
                        f"{max(0, min(w-1, int(float(raw[i]))))},{max(0, min(h-1, int(float(raw[i+1]))))}"
                        for i in range(0, len(raw), 2)
                    )
                break
        if not poly_pts:
            try:
                x0 = max(0, int(float(tl.attrib.get("HPOS", 0))))
                y0 = max(0, int(float(tl.attrib.get("VPOS", 0))))
                lw = max(8, int(float(tl.attrib.get("WIDTH", 10))))
                lh = max(8, int(float(tl.attrib.get("HEIGHT", 10))))
                x1 = min(w - 1, x0 + lw)
                y1 = min(h - 1, y0 + lh)
                if x1 <= x0 + 4 or y1 <= y0 + 2:
                    continue
                poly_pts = f"{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"
            except ValueError:
                continue

        # Extract ALTO BASELINE if present, else synthesize from polygon
        bl_pts = ""
        raw_bl = (tl.attrib.get("BASELINE") or "").strip()
        if raw_bl:
            toks = raw_bl.split()
            if len(toks) >= 4 and len(toks) % 2 == 0 and "," not in toks[0]:
                bl_pts = " ".join(
                    f"{max(0, min(w-1, int(float(toks[i]))))},{max(0, min(h-1, int(float(toks[i+1]))))}"
                    for i in range(0, len(toks), 2)
                )
            elif len(toks) >= 2 and "," in toks[0]:
                bl_pts = " ".join(toks)
        if not bl_pts:
            xs = [int(p.split(",")[0]) for p in poly_pts.split()]
            ys = [int(p.split(",")[1]) for p in poly_pts.split()]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            yb = int(y0 + 0.78 * max(1, y1 - y0))
            if x1 <= x0 + 4:
                continue
            bl_pts = f"{x0},{yb} {x1},{yb}"

        tl_el = ET.SubElement(region_el, f"{{{PAGE_NS}}}TextLine", {"id": f"l_{idx:04d}"})
        ET.SubElement(tl_el, f"{{{PAGE_NS}}}Coords", {"points": poly_pts})
        ET.SubElement(tl_el, f"{{{PAGE_NS}}}Baseline", {"points": bl_pts})
        te_el = ET.SubElement(tl_el, f"{{{PAGE_NS}}}TextEquiv")
        ET.SubElement(te_el, f"{{{PAGE_NS}}}Unicode").text = txt
        lines.append(txt)
        idx += 1

    return ET.tostring(pcgts, encoding="unicode"), len(lines), "\n".join(lines)


def _manuscript_group_key(img_path: Path, input_dir: Path) -> str:
    """Group pages belonging to the same manuscript/folder so holdouts stay manuscript-disjoint."""
    try:
        rel = img_path.relative_to(input_dir)
        parts = rel.parts[:-1]
    except ValueError:
        parts = (img_path.parent.name,)
    # Drop generic folder names
    meaningful = [p for p in parts if p.lower() not in {"extracted", "page", "pages", "alto", "images", "imgs", "jpg", "png", "data", "train", "val"}]
    if meaningful:
        return "/".join(meaningful[:2])
    # Fall back to stem prefix before page/folio number
    m = re.match(r"^([A-Za-z][A-Za-z0-9._-]{2,}?)(?:[_-](?:p|f|fol|page|img|0)?\d{2,}.*)?$", img_path.stem)
    return m.group(1) if m else img_path.stem


def sort_and_quarantine_corpus(
    *,
    corpus_id: str,
    input_dir: Path,
    declared_route: str,
    out_report: Path,
    data_root: Path = Path("data"),
    min_lines: int = 2,
    min_chars: int = 12,
    allow_same_script_mixed_lang: bool = False,
    trust_pure_text_on_novel_domain: bool = False,
    stage_train_dir: Path | None = None,
    holdout_eval_pack: str | None = None,
    holdout_eval_count: int = 0,
    eval_only: bool = False,
    eval_script_label: str = "european",
    eval_lang_label: str = "Historical",
    eval_region_label: str = "Unknown",
    eval_century_label: str = "16th c.",
    max_stage_lines: int = 0,
    workers: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full Section 8 + 13 sorting, quarantining, zero-leakage gating, and optional staging."""
    t0 = time.perf_counter()
    exclusions = collect_global_eval_exclusions(data_root)
    pairs = discover_image_xml_pairs(input_dir)
    print(f"[Gatekeeper:{corpus_id}] Discovered {len(pairs)} image+XML pairs in {input_dir}", flush=True)

    model_dir = default_router_model_dir()
    visual_router = PaleographicCnnRouter.load(model_dir)
    text_sorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")
    dec_script = ROUTER_ROUTES.get(declared_route, {}).get("script", "")

    def _audit_one(pair: dict[str, Any]) -> dict[str, Any]:
        ip: Path = pair["img"]
        xp: Path = pair["xml"]
        fmt: str = pair["format"]
        rec: dict[str, Any] = {
            "corpus_id": corpus_id,
            "image_path": str(ip),
            "xml_path": str(xp),
            "format": fmt,
            "stem": pair["stem"],
            "ms_group": _manuscript_group_key(ip, input_dir),
        }

        # 1. Global Zero-Leakage Check
        leak = is_eval_leakage(ip, xp, exclusions)
        if leak:
            rec.update({"decision": "EXCLUDED_EVAL_LEAKAGE", "reason": leak, "n_lines": 0})
            return rec

        # 2. Image & XML integrity check
        try:
            with Image.open(ip) as im:
                w, h = im.size
        except Exception as exc:
            rec.update({"decision": "QUARANTINE_CORRUPT_OR_EMPTY", "reason": f"BAD_IMAGE: {exc}", "n_lines": 0})
            return rec
        if w < 100 or h < 60:
            rec.update({"decision": "QUARANTINE_CORRUPT_OR_EMPTY", "reason": f"TINY_IMAGE({w}x{h})", "n_lines": 0})
            return rec

        try:
            _xml_s, n_lines, gt_text = extract_lines_and_convert_to_pagexml(xp, fmt, ip.name, w, h)
        except Exception as exc:
            rec.update({"decision": "QUARANTINE_CORRUPT_OR_EMPTY", "reason": f"BAD_XML: {exc}", "n_lines": 0})
            return rec

        rec["n_lines"] = n_lines
        rec["n_chars"] = len(gt_text)
        rec["width"] = w
        rec["height"] = h
        if n_lines < min_lines or len(gt_text.strip()) < min_chars:
            rec.update(
                {
                    "decision": "QUARANTINE_CORRUPT_OR_EMPTY",
                    "reason": f"TOO_FEW_LINES(lines={n_lines}, chars={len(gt_text.strip())})",
                }
            )
            return rec

        # 3. Visual Router + Text Sorter Check (`sort_training_item`)
        try:
            res = sort_training_item(
                visual_router=visual_router,
                text_sorter=text_sorter,
                image_or_path=ip,
                text=gt_text[:4000],
                declared_route=declared_route,
            )
        except Exception as exc:
            rec.update({"decision": "QUARANTINE_CORRUPT_OR_EMPTY", "reason": f"ROUTER_ERR: {exc}"})
            return rec

        bucket = res["bucket"]
        rec["sort_bucket"] = bucket
        rec["sort_action"] = res["action"]
        rec["recommended_route"] = res.get("recommended_route")
        rec["confidence"] = res.get("confidence", 0.0)
        rec["dominant_language"] = res.get("dominant_language")
        rec["warnings"] = res.get("warnings") or []
        vis = res.get("visual") or {}
        if vis.get("scribe_embed") is not None:
            rec["_embed"] = vis["scribe_embed"]

        txt_info = res.get("text") or {}
        txt_script = (txt_info.get("script_profile") or {}).get("dominant_script")
        txt_mixed = bool(txt_info.get("is_mixed_script", False))
        vis_scripts = list((res.get("visual") or {}).get("scripts_detected") or [])
        if bucket == "quarantine_blank":
            rec.update({"decision": "QUARANTINE_BLANK", "reason": res.get("reason", "blank")})
        elif bucket == "quarantine_mismatch":
            if trust_pure_text_on_novel_domain and (not txt_mixed) and txt_script == dec_script and rec["confidence"] < 0.88:
                rec.update({"decision": "ACCEPT", "reason": "visual_novelty_pure_text_accepted"})
            else:
                rec.update({"decision": "QUARANTINE_MISMATCH", "reason": "; ".join(rec["warnings"]) or "mismatch"})
        elif bucket == "mixed_script":
            has_mismatch = any("MISMATCH" in w or "DISAGREEMENT" in w for w in rec["warnings"])
            if (not txt_mixed) and txt_script == dec_script and (trust_pure_text_on_novel_domain or ((not has_mismatch) and (dec_script in vis_scripts or not vis_scripts))):
                rec.update({"decision": "ACCEPT", "reason": "clean_two_column_single_script"})
            else:
                rec.update({"decision": "SPLIT_MIXED_SCRIPT", "reason": "mixed_script"})
        elif bucket in {"mixed_language", "transliterated_latin"}:
            if allow_same_script_mixed_lang and bucket == "mixed_language" and txt_script == dec_script:
                rec.update({"decision": "ACCEPT", "reason": "same_script_multilang_allowed"})
            else:
                rec.update({"decision": "SPLIT_MIXED_LANG_OR_TRANSLIT", "reason": bucket})
        else:
            rec.update({"decision": "ACCEPT", "reason": f"clean_{bucket}"})
        return rec

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for idx, rec in enumerate(ex.map(_audit_one, pairs), 1):
            results.append(rec)
            if idx % 50 == 0 or idx == len(pairs):
                c = Counter(r["decision"] for r in results)
                print(f"  [Audit {idx}/{len(pairs)}] {dict(c)}", flush=True)

    counts = Counter(r["decision"] for r in results)
    accepted = [r for r in results if r["decision"] == "ACCEPT"]

    # 4. Disjoint Holdout Split (by Manuscript Group + Hand Cluster!)
    eval_selected: list[dict[str, Any]] = []
    train_selected: list[dict[str, Any]] = list(accepted)

    if holdout_eval_pack and (eval_only or (holdout_eval_count > 0 and len(accepted) >= holdout_eval_count + 4)):
        if eval_only:
            eval_selected = accepted[:holdout_eval_count] if holdout_eval_count > 0 else list(accepted)
            train_selected = []
        else:
            # Group by manuscript first, then refine with hand-embedding clusters if single-MS
            by_ms: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in accepted:
                by_ms[r["ms_group"]].append(r)

            if len(by_ms) >= 3:
                ms_keys = sorted(by_ms.keys())
                eval_set: set[str] = set()
                for mk in reversed(ms_keys):
                    grp = sorted(by_ms[mk], key=lambda x: x["stem"])
                    if len(eval_selected) >= holdout_eval_count:
                        break
                    need = holdout_eval_count - len(eval_selected)
                    eval_selected.extend(grp[:need])
                    for g in grp:
                        eval_set.add(g["image_path"])
                train_selected = [r for r in accepted if r["image_path"] not in eval_set]
            else:
                embs = [r.get("_embed") for r in accepted]
                if all(e is not None for e in embs) and len(embs) >= 6:
                    clusters = cluster_hands_for_leakage_free_split(
                        np.asarray(embs, dtype=np.float32),
                        [r["image_path"] for r in accepted],
                        sim_threshold=0.90,
                    )
                    by_ip = {r["image_path"]: r for r in accepted}
                    eval_set = set()
                    for cl in reversed(clusters):
                        if len(eval_selected) >= holdout_eval_count:
                            break
                        for ip_s in cl:
                            if len(eval_selected) < holdout_eval_count:
                                eval_selected.append(by_ip[ip_s])
                            eval_set.add(ip_s)
                    if len(eval_selected) < holdout_eval_count or len(accepted) - len(eval_set) < 4:
                        eval_selected = accepted[-holdout_eval_count:]
                        train_selected = accepted[:-holdout_eval_count]
                    else:
                        train_selected = [r for r in accepted if r["image_path"] not in eval_set]
                else:
                    eval_selected = accepted[-holdout_eval_count:]
                    train_selected = accepted[:-holdout_eval_count]

        # Write frozen held-out eval pack (never overwrite if already exists!)
        eval_pack_dir = data_root / "eval" / "packs" / holdout_eval_pack
        eval_imgs_dir = eval_pack_dir / "imgs"
        eval_imgs_dir.mkdir(parents=True, exist_ok=True)
        eval_mf = eval_pack_dir / "manifest.json"
        if not eval_mf.exists():
            eval_items = []
            for idx, r in enumerate(eval_selected):
                ip = Path(r["image_path"])
                xp = Path(r["xml_path"])
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    safe = re.sub(r"[^A-Za-z0-9_]+", "_", f"{corpus_id}_{r['stem']}")[:76]
                    item_id = f"{holdout_eval_pack}_{idx:02d}_{safe}"
                    img_name = f"{item_id}.jpg"
                    _xml_s, n_lines, gt_text = extract_lines_and_convert_to_pagexml(xp, r["format"], img_name, w, h)
                    out_ip = eval_imgs_dir / img_name
                    rgb.save(out_ip, format="JPEG", quality=93)
                eval_items.append(
                    {
                        "item_id": item_id,
                        "source_corpus": corpus_id,
                        "shelfmark": f"{corpus_id} / {r['stem']}",
                        "image_path": str(out_ip).replace("\\", "/"),
                        "gt_text": gt_text,
                        "line_count": n_lines,
                        "language": eval_lang_label,
                        "script": eval_script_label,
                        "region": eval_region_label,
                        "century": eval_century_label,
                        "genre": "Archival Codex / Manuscript",
                        "condition": "standard",
                    }
                )
            eval_mf.write_text(
                json.dumps(
                    {
                        "pack_id": holdout_eval_pack,
                        "description": f"Section 13 strictly held-out pack from {corpus_id} (sorted & hand/MS-disjoint)",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "script": eval_script_label,
                        "item_count": len(eval_items),
                        "items": eval_items,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[EvalPack] Created disjoint {holdout_eval_pack} ({len(eval_items)} folios) -> {eval_mf}", flush=True)
        else:
            print(f"[EvalPack] Reusing frozen {holdout_eval_pack} (never overwritten!)", flush=True)

    # 5. Stage accepted clean training pages into PAGE-XML + JPG if requested
    staged_pages = 0
    staged_lines = 0
    if stage_train_dir is not None:
        stage_train_dir.mkdir(parents=True, exist_ok=True)
        # Re-check global exclusions in case holdout_eval_pack was just created!
        post_exclusions = collect_global_eval_exclusions(data_root)
        rng = np.random.default_rng(seed)
        order = list(range(len(train_selected)))
        if max_stage_lines > 0:
            rng.shuffle(order)
        for oi in order:
            r = train_selected[oi]
            if max_stage_lines > 0 and staged_lines >= max_stage_lines:
                break
            ip = Path(r["image_path"])
            xp = Path(r["xml_path"])
            if is_eval_leakage(ip, xp, post_exclusions):
                continue
            try:
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    safe = f"{re.sub(r'[^A-Za-z0-9]+', '_', corpus_id)[:24]}_{staged_pages:04d}"
                    img_name = f"{safe}.jpg"
                    xml_s, n_lines, _gt = extract_lines_and_convert_to_pagexml(xp, r["format"], img_name, w, h)
                    if n_lines < min_lines:
                        continue
                    rgb.save(stage_train_dir / img_name, format="JPEG", quality=92)
                    (stage_train_dir / f"{safe}.xml").write_text(xml_s, encoding="utf-8")
                    staged_pages += 1
                    staged_lines += n_lines
            except Exception as exc:
                print(f"  [Stage skip] {ip.name}: {exc}", flush=True)
        print(f"[Stage:{corpus_id}] Staged {staged_pages} clean PAGE-XML pages ({staged_lines} lines) -> {stage_train_dir}", flush=True)

    # Strip numpy embeddings before saving JSON report
    clean_items = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    report = {
        "corpus_id": corpus_id,
        "input_dir": str(input_dir),
        "declared_route": declared_route,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_pairs": len(pairs),
        "counts": dict(counts),
        "accepted_pages": len(accepted),
        "accepted_lines": sum(int(r.get("n_lines", 0)) for r in accepted),
        "holdout_eval_pack": holdout_eval_pack,
        "holdout_eval_pages": len(eval_selected),
        "staged_train_pages": staged_pages,
        "staged_train_lines": staged_lines,
        "quarantined_or_split": [r for r in clean_items if r["decision"] != "ACCEPT"],
        "items": clean_items,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Report] Saved {out_report} | counts={dict(counts)} | accepted_lines={report['accepted_lines']}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Section 13 Sort, Quarantine & Zero-Leakage Gatekeeper")
    ap.add_argument("--corpus-id", required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--declared-route", required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    ap.add_argument("--min-lines", type=int, default=2)
    ap.add_argument("--min-chars", type=int, default=12)
    ap.add_argument("--allow-same-script-mixed-lang", action="store_true")
    ap.add_argument("--trust-pure-text-on-novel-domain", action="store_true")
    ap.add_argument("--stage-train-dir", type=Path, default=None)
    ap.add_argument("--holdout-eval-pack", type=str, default=None)
    ap.add_argument("--holdout-eval-count", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-script-label", default="european")
    ap.add_argument("--eval-lang-label", default="Historical")
    ap.add_argument("--eval-region-label", default="Unknown")
    ap.add_argument("--eval-century-label", default="16th c.")
    ap.add_argument("--max-stage-lines", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sort_and_quarantine_corpus(
        corpus_id=args.corpus_id,
        input_dir=args.input_dir,
        declared_route=args.declared_route,
        out_report=args.out_report,
        min_lines=args.min_lines,
        min_chars=args.min_chars,
        allow_same_script_mixed_lang=args.allow_same_script_mixed_lang,
        trust_pure_text_on_novel_domain=args.trust_pure_text_on_novel_domain,
        stage_train_dir=args.stage_train_dir,
        holdout_eval_pack=args.holdout_eval_pack,
        holdout_eval_count=args.holdout_eval_count,
        eval_only=args.eval_only,
        eval_script_label=args.eval_script_label,
        eval_lang_label=args.eval_lang_label,
        eval_region_label=args.eval_region_label,
        eval_century_label=args.eval_century_label,
        max_stage_lines=args.max_stage_lines,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
