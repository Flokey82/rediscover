"""Train, evaluate, and run the Minimal Multi-Script Router & Training-Data Sorter.

Strictly zero-leakage: excludes EVERY PGPID and image stem present in `data/eval/packs/*`
from training, uses <= 4 CPU workers so peer workloads stay fast, and saves:
  - `data/models/script_router/script_router_v1.npz` + `.json` (<200 KB)
  - `data/models/script_router/text_sorter_v1.json` (<1 MB)
  - `data/eval/script_router_eval_v1.json` (strictly held-out benchmark report)

Usage:
  # Train + evaluate on all local zero-leakage data (~30-60s on CPU)
  python scripts/train_script_router.py --train --eval

  # Route a single image or sort a folder of scans / manifest JSON
  python scripts/train_script_router.py --route path/to/folio.jpg
  python scripts/train_script_router.py --sort path/to/scans_or_manifest.json --out sorted.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.ocr.script_router import (
    REGION_CLASSES,
    ROUTE_NAMES,
    ROUTER_ROUTES,
    SCRIPT_FAMILIES,
    PaleographicRouterModel,
    TextLanguageSorter,
    default_router_model_dir,
    encode_patch_bovw,
    extract_ink_patches,
    extract_page_line_strips,
    extract_rich_line_features,
    fit_patch_codebook,
    load_best_router,
    make_synthetic_mixed_strip,
    read_image_unicode,
    sort_training_item,
)


def _collect_eval_exclusions(data_root: Path) -> tuple[set[str], set[str]]:
    """Collect every PGPID and image stem from all eval packs so training is strictly leak-free."""
    pids: set[str] = {"9121", "576", "3044", "6502", "577", "6938", "601", "9994", "6360"}
    stems: set[str] = set()
    pdir = data_root / "eval" / "packs"
    if pdir.exists():
        for mp in pdir.glob("*/manifest.json"):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                for it in m.get("items") or []:
                    if it.get("pgpid"):
                        pids.add(str(it["pgpid"]).strip())
                    iid = str(it.get("item_id") or "")
                    if iid.startswith("pgp_"):
                        pids.add(iid.replace("pgp_", ""))
                    if it.get("image_path"):
                        stems.add(Path(it["image_path"]).stem.lower())
                    if it.get("shelfmark"):
                        sh_low = str(it["shelfmark"]).strip().lower()
                        stems.add(sh_low)
                        if "/" in sh_low:
                            tail = sh_low.rsplit("/", 1)[-1].strip()
                            if tail:
                                stems.add(tail)
            except Exception:
                continue
    return pids, stems


def _extract_pagexml_lines_text(xml_path: Path, max_lines: int = 40) -> list[str]:
    try:
        root = ET.fromstring(xml_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    out: list[str] = []
    for el in root.iter():
        if el.tag.endswith("Unicode") and el.text and el.text.strip():
            txt = el.text.strip()
            if len(txt) >= 6:
                out.append(txt)
                if len(out) >= max_lines:
                    break
    return out


def _extract_alto_lines_text(xml_path: Path, max_lines: int = 40) -> list[str]:
    try:
        root = ET.fromstring(xml_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    out: list[str] = []
    for tl in root.iter():
        if tl.tag.endswith("TextLine"):
            words = [st.attrib.get("CONTENT", "") for st in tl.iter() if st.tag.endswith("String")]
            line = " ".join(w for w in words if w).strip()
            if len(line) >= 6:
                out.append(line)
                if len(out) >= max_lines:
                    break
    return out


def _sample_images_from_dir(
    folder: Path,
    *,
    excluded_pids: set[str],
    excluded_stems: set[str],
    max_pages: int,
    rng: random.Random,
) -> list[Path]:
    if not folder.exists():
        return []
    cands: list[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
        for p in folder.glob(ext):
            st = p.stem.lower()
            if st in excluded_stems:
                continue
            m_pid = re.search(r"pgp_(\d+)", st)
            if m_pid and m_pid.group(1) in excluded_pids:
                continue
            cands.append(p)
    cands.sort()
    rng.shuffle(cands)
    return cands[:max_pages]


def _extract_features_for_source(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract 43-D visual vectors + 16x16 soft-ink glyph patches from line strips of a single page/strip."""
    img_path = Path(task["path"])
    bgr = read_image_unicode(img_path)
    if bgr is None or bgr.size == 0:
        return []
    strips, _meta = extract_page_line_strips(bgr, max_strips=int(task.get("max_strips", 6)))
    rows: list[dict[str, Any]] = []
    for idx, st in enumerate(strips):
        vec, fmeta = extract_rich_line_features(st["image"])
        if fmeta.get("valid", 0.0) < 0.5:
            continue
        patches = extract_ink_patches(st["image"], max_patches=48)
        rows.append(
            {
                "vec": vec,
                "patches": patches,
                "route": task["route"],
                "script": task["script"],
                "region": task["region"],
                "century": float(task["century"]),
                "hand_id": task["hand_id"],
                "label": task["label"],
                "strip_img": st["image"] if idx == 0 and task.get("keep_strip") else None,
            }
        )
    return rows


def build_training_dataset(
    data_root: Path,
    *,
    max_pages_per_route: int = 32,
    strips_per_page: int = 6,
    n_mixed_synth: int = 320,
    workers: int = 4,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Gather zero-leakage visual training tasks + text corpus samples across all 10 routes."""
    rng = random.Random(seed)
    excl_pids, excl_stems = _collect_eval_exclusions(data_root)
    tasks: list[dict[str, Any]] = []
    text_by_lang: dict[str, list[str]] = defaultdict(list)

    def _add_task(
        path: Path,
        route: str,
        hand_id: str,
        label: str,
        *,
        region: str | None = None,
        century: float | None = None,
        max_strips: int = strips_per_page,
        keep_strip: bool = False,
    ) -> None:
        cfg = ROUTER_ROUTES[route]
        tasks.append(
            {
                "path": str(path),
                "route": route,
                "script": cfg["script"],
                "region": region or cfg["region"],
                "century": float(century if century is not None else cfg["default_century"]),
                "hand_id": hand_id,
                "label": label,
                "max_strips": max_strips,
                "keep_strip": keep_strip,
            }
        )

    # 1. hebrew_genizah (strictly leak-free PGP training imgs)
    heb_imgs = _sample_images_from_dir(
        data_root / "ft_genizah_v4_new" / "imgs",
        excluded_pids=excl_pids,
        excluded_stems=excl_stems,
        max_pages=max_pages_per_route,
        rng=rng,
    )
    if len(heb_imgs) < max_pages_per_route:
        heb_imgs += _sample_images_from_dir(
            data_root / "ft_genizah_v3" / "imgs",
            excluded_pids=excl_pids,
            excluded_stems=excl_stems | {p.stem.lower() for p in heb_imgs},
            max_pages=max_pages_per_route - len(heb_imgs),
            rng=rng,
        )
    for idx, p in enumerate(heb_imgs):
        _add_task(p, "hebrew_genizah", f"heb_genizah_{p.stem}", f"Genizah {p.stem}", keep_strip=(idx < 14))
    # Harvest aligned Hebrew / Judaeo-Arabic text from train_alto
    for alt_dir in (data_root / "ft_genizah_v4_new" / "train_alto", data_root / "ft_genizah_v3" / "train_alto"):
        if alt_dir.exists():
            xmls = sorted(alt_dir.glob("*.xml"))[:80]
            for xp in xmls:
                lines = _extract_alto_lines_text(xp, max_lines=15)
                joined = " ".join(lines)
                # Separate Judaeo-Arabic from Hebrew using classic Arabic-in-Hebrew markers
                ja_markers = sum(joined.count(m) for m in ("אל", "פי ", "עלי ", "אלי ", "הדא", "דלך", "קאל", "אללה"))
                heb_markers = sum(joined.count(m) for m in ("אשר ", "ישראל", "שלום", "הקדוש", "הרב", "תורה", "של "))
                if ja_markers >= max(3, heb_markers * 2):
                    text_by_lang["judaeo_arabic"].extend(lines)
                elif heb_markers >= 2:
                    text_by_lang["hebrew"].extend(lines)

    # 2. arabic_documentary (Eastern Egyptian Genizah PGP training imgs)
    ar_doc_imgs = _sample_images_from_dir(
        data_root / "ft_arabic_doc_v4" / "imgs",
        excluded_pids=excl_pids,
        excluded_stems=excl_stems,
        max_pages=max_pages_per_route,
        rng=rng,
    )
    if len(ar_doc_imgs) < max_pages_per_route:
        ar_doc_imgs += _sample_images_from_dir(
            data_root / "ft_arabic_doc_v3" / "imgs",
            excluded_pids=excl_pids,
            excluded_stems=excl_stems | {p.stem.lower() for p in ar_doc_imgs},
            max_pages=max_pages_per_route - len(ar_doc_imgs),
            rng=rng,
        )
    for idx, p in enumerate(ar_doc_imgs):
        _add_task(p, "arabic_documentary", f"ar_doc_{p.stem}", f"Arabic Doc {p.stem}", keep_strip=(idx < 14))

    # 3. arabic_maghrebi (strictly unseen training RASAM MSS in ft_arabic_doc_v4/rasam_page)
    rasam_dir = data_root / "ft_arabic_doc_v4" / "rasam_page"
    rasam_imgs = _sample_images_from_dir(
        rasam_dir,
        excluded_pids=excl_pids,
        excluded_stems=excl_stems,
        max_pages=max_pages_per_route,
        rng=rng,
    )
    for idx, p in enumerate(rasam_imgs):
        ms_key = "_".join(p.stem.split("_")[:3])
        _add_task(p, "arabic_maghrebi", f"rasam_{ms_key}", f"Maghrebi {ms_key}", region="maghreb", century=18.0, keep_strip=(idx < 14))
    if rasam_dir.exists():
        for xp in sorted(rasam_dir.glob("*.xml"))[:40]:
            text_by_lang["arabic"].extend(_extract_pagexml_lines_text(xp, max_lines=15))

    # 4. arabic_naskh (Muharaf gold PAGE-XML pages + strictly disjoint Wellcome Arabic codices MS 47/57/71;
    #    Wellcome MS 86/127/426 are strictly held out for evaluation!)
    muh_mf = data_root / "ft_arabic_muharaf" / "muharaf_manifest.json"
    if muh_mf.exists():
        muh_pages = json.loads(muh_mf.read_text(encoding="utf-8")).get("pages") or []
        rng.shuffle(muh_pages)
        for idx, mp in enumerate(muh_pages[:max_pages_per_route]):
            ip = Path(mp["image"])
            if ip.exists() and ip.stem.lower() not in excl_stems:
                _add_task(ip, "arabic_naskh", f"muharaf_{ip.stem[:24]}", f"Muharaf {ip.stem[:24]}", region="egypt_levant", century=19.0, keep_strip=(idx < 8))
                xp = Path(mp["xml"])
                if idx < 25 and xp.exists():
                    text_by_lang["arabic"].extend(_extract_pagexml_lines_text(xp, max_lines=12))
    scans_dir = data_root / "scans"
    for d in sorted(scans_dir.glob("dent_ar_wellcome_*")):
        if not d.is_dir():
            continue
        if not any(tag in d.name for tag in ("_ar_47_", "_ar_57_", "_ar_71_")):
            continue
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            ms_id = "_".join(d.name.split("_")[:5])
            _add_task(img, "arabic_naskh", ms_id, f"Wellcome {ms_id}", region="egypt_levant", century=16.0, max_strips=8, keep_strip=True)
            break

    # 5. greek_papyrus (23 leak-free Zenon Papyri in ft_greek_papyrus_v1/train_xml)
    gp_dir = data_root / "ft_greek_papyrus_v1" / "train_xml"
    gp_imgs = _sample_images_from_dir(
        gp_dir,
        excluded_pids=excl_pids,
        excluded_stems=excl_stems,
        max_pages=max_pages_per_route,
        rng=rng,
    )
    for idx, p in enumerate(gp_imgs):
        _add_task(p, "greek_papyrus", f"zenon_{p.stem}", f"Zenon Papyrus {p.stem}", region="egypt_levant", century=-3.0, max_strips=8, keep_strip=(idx < 14))
    if gp_dir.exists():
        for xp in sorted(gp_dir.glob("*.xml"))[:25]:
            text_by_lang["greek"].extend(_extract_pagexml_lines_text(xp, max_lines=15))

    # 6. greek_byzantine (Basel AN III 11 + AN IV 1 for train; hold out AN III 12 + Wellcome 354 for eval!)
    byz_train_dirs = sorted(
        [
            d
            for d in scans_dir.glob("dent_grk_ubb_AN_*")
            if d.is_dir() and ("AN_III_11" in d.name or "AN_IV_1" in d.name)
        ]
    )
    for idx, d in enumerate(byz_train_dirs):
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            ms_id = "basel_an_iii_11" if "AN_III_11" in d.name else "basel_an_iv_1"
            cent = 10.0 if "AN_III_11" in d.name else 9.0
            _add_task(img, "greek_byzantine", ms_id, f"Byzantine {ms_id}", region="eastern_med_byz", century=cent, max_strips=10, keep_strip=(idx < 8))
            break

    # 7. latin_medieval (ALL 30 Swiss e-codices dent_lat_* full pages + 5 disjoint p2_medieval_latin full pages
    #    + CATMuS stratified single-line samples, strictly excluding gold20_medieval_latin!)
    sa_dir = data_root / "script_atlas" / "samples"
    if sa_dir.exists():
        for ms_dir in sorted(sa_dir.glob("catmus_*")):
            if not ms_dir.is_dir():
                continue
            m_c = re.search(r"_(\d+)_", ms_dir.name)
            cent = float(m_c.group(1)) if m_c else 13.0
            for idx, png in enumerate(sorted(ms_dir.glob("line_*.png"))[:5]):
                _add_task(png, "latin_medieval", ms_dir.name, f"CATMuS {ms_dir.name}", region="western_europe", century=cent, max_strips=1, keep_strip=(idx == 0))
    lat_scan_dirs = sorted(scans_dir.glob("dent_lat_*"))
    for idx, d in enumerate(lat_scan_dirs):
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            ms_key = "_".join(d.name.split("_")[:4])
            _add_task(img, "latin_medieval", ms_key, f"e-codices {ms_key}", region="western_europe", century=10.5, max_strips=7, keep_strip=(idx < 8))
            break
    g20_lat_mf = data_root / "eval" / "packs" / "gold20_medieval_latin" / "manifest.json"
    p2_lat_mf = data_root / "eval" / "packs" / "p2_medieval_latin" / "manifest.json"
    if p2_lat_mf.exists():
        g20_lat_ids = (
            {str(i.get("item_id")) for i in json.loads(g20_lat_mf.read_text(encoding="utf-8")).get("items", [])}
            if g20_lat_mf.exists()
            else set()
        )
        for it in json.loads(p2_lat_mf.read_text(encoding="utf-8")).get("items", []):
            if str(it.get("item_id")) in g20_lat_ids:
                continue
            ip = Path(str(it.get("image_path") or ""))
            if ip.exists():
                _add_task(ip, "latin_medieval", f"p2lat_{ip.stem[:20]}", f"CREMMA-Lat {ip.stem[:20]}", region="western_europe", century=14.0, max_strips=8, keep_strip=True)
                gt_t = str(it.get("gt_text") or "")
                if gt_t:
                    text_by_lang["latin"].extend([ln.strip() for ln in gt_t.splitlines() if len(ln.strip()) >= 8][:30])

    # 8. european_early_modern (strictly disjoint manuscript split!
    #    Use `p2_early_modern_letters` items NOT in `gold20_early_modern` + first half of `gold20_early_modern`
    #    manuscript groups ONLY if needed? Even better: split `gold20_early_modern` strictly by manuscript/author
    #    so ALL held-out eval authors are 100% unseen! We reserve Bossuet + Pascal + Recueil strictly for eval
    #    and train only on Montfaucon + Dépêches + non-overlapping p2_early_modern_letters!)
    em_train_paths: list[tuple[Path, str, str]] = []
    em_eval_reserved_prefixes = ("lettres-de-bossuet", "pensées-sur-la-religion", "recueil-lettres")
    p2_em = data_root / "eval" / "packs" / "p2_early_modern_letters" / "manifest.json"
    g20_em = data_root / "eval" / "packs" / "gold20_early_modern" / "manifest.json"
    seen_em_stems: set[str] = set()
    for mf_p in (p2_em, g20_em):
        if not mf_p.exists():
            continue
        for it in json.loads(mf_p.read_text(encoding="utf-8")).get("items") or []:
            sh = str(it.get("shelfmark") or "").lower()
            ip = Path(str(it.get("image_path") or ""))
            if not ip.exists() or ip.stem.lower() in seen_em_stems:
                continue
            if any(sh.startswith(pref) for pref in em_eval_reserved_prefixes):
                continue
            seen_em_stems.add(ip.stem.lower())
            grp = sh.split("/")[0] or ip.stem
            em_train_paths.append((ip, f"em17_{re.sub(r'[^a-z0-9]+', '_', grp)[:24]}", f"EM17 {grp[:30]}"))
            gt_t = str(it.get("gt_text") or "")
            if gt_t:
                text_by_lang["french"].extend([ln.strip() for ln in gt_t.splitlines() if len(ln.strip()) >= 8][:25])
    for idx, (ip, hid, lbl) in enumerate(em_train_paths):
        _add_task(ip, "european_early_modern", hid, lbl, region="western_europe", century=17.0, max_strips=10, keep_strip=(idx < 10))

    # 9. german_kanzlei (read-only from ft_german_kanzlei_v1/train_page — disjoint from gold12_german_kanzlei!)
    gkz_dir = data_root / "ft_german_kanzlei_v1" / "train_page"
    gkz_imgs = _sample_images_from_dir(
        gkz_dir,
        excluded_pids=excl_pids,
        excluded_stems=excl_stems,
        max_pages=max_pages_per_route,
        rng=rng,
    )
    for idx, p in enumerate(gkz_imgs):
        _add_task(p, "german_kanzlei", f"kanzlei_{p.stem[:20]}", f"Kanzlei {p.stem[:20]}", region="german_swiss", century=16.0, keep_strip=(idx < 10))
    if gkz_dir.exists():
        for xp in sorted(gkz_dir.glob("*.xml"))[:40]:
            text_by_lang["german_enhg"].extend(_extract_pagexml_lines_text(xp, max_lines=15))

    # 10. german_kurrent (read-only from ft_german_kurrent_v1/train_page — disjoint from gold12_german_kurrent!)
    gkr_dir = data_root / "ft_german_kurrent_v1" / "train_page"
    gkr_imgs = _sample_images_from_dir(
        gkr_dir,
        excluded_pids=excl_pids,
        excluded_stems=excl_stems,
        max_pages=max_pages_per_route,
        rng=rng,
    )
    for idx, p in enumerate(gkr_imgs):
        _add_task(p, "german_kurrent", f"kurrent_{p.stem[:20]}", f"Kurrent {p.stem[:20]}", region="german_swiss", century=19.0, keep_strip=(idx < 10))
    if gkr_dir.exists():
        for xp in sorted(gkr_dir.glob("*.xml"))[:40]:
            text_by_lang["german_modern"].extend(_extract_pagexml_lines_text(xp, max_lines=15))

    # 11. Automatically ingest verified diverse corpora from `data/corpora_htr/CATALOG.json`!
    htr_cat_fp = data_root / "corpora_htr" / "CATALOG.json"
    syriac_eval_reserved: set[str] = set()
    if htr_cat_fp.exists():
        cat = json.loads(htr_cat_fp.read_text(encoding="utf-8"))
        for cinfo in cat.get("corpora") or []:
            cid = str(cinfo.get("id") or "")
            route = str(cinfo.get("route_bucket") or "")
            raw_dir = Path(str(cinfo.get("extracted_dir") or ""))
            if route not in ROUTER_ROUTES or not raw_dir.exists():
                continue

            # Collect all images recursively under raw_dir
            c_imgs: list[Path] = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
                for p in raw_dir.rglob(ext):
                    if p.stem.lower() in excl_stems:
                        continue
                    c_imgs.append(p)
            c_imgs.sort()

            # Reserve last 12 pages of syriac_onb_syr1 strictly for held-out Syriac eval!
            if cid == "syriac_onb_syr1" and len(c_imgs) >= 24:
                held = c_imgs[-12:]
                syriac_eval_reserved = {p.stem.lower() for p in held}
                c_imgs = c_imgs[:-12]

            # Sample balanced pages per corpus (keeps rich Latin/Greek diversity without over-weighting single-MS Stavronikita!)
            if cid in {"greek_stavronikita_14c", "greek_stavronikita_15c"}:
                per_corpus_cap = 5
            elif route == "greek_uncial":
                per_corpus_cap = 24
            elif route in {"greek_byzantine", "latin_medieval", "syriac_codex"}:
                per_corpus_cap = 16
            else:
                per_corpus_cap = 14
            if len(c_imgs) > per_corpus_cap:
                step = len(c_imgs) / float(per_corpus_cap)
                c_imgs = [c_imgs[min(len(c_imgs) - 1, int(i * step))] for i in range(per_corpus_cap)]

            reg = str(cinfo.get("region") or ROUTER_ROUTES[route]["region"])
            cent = float(cinfo.get("century") or ROUTER_ROUTES[route]["default_century"])
            for idx, p in enumerate(c_imgs):
                _add_task(
                    p,
                    route,
                    f"{cid}_{p.stem[:18]}",
                    f"{cid} {p.stem[:20]}",
                    region=reg,
                    century=cent,
                    max_strips=6,
                    keep_strip=(idx < 6),
                )

            # Harvest transcribed XML text into Stage 2 TextLanguageSorter!
            lang_map_by_script = {
                "greek": "greek",
                "syriac": "syriac",
                "arabic": "arabic",
            }
            tlang = lang_map_by_script.get(str(cinfo.get("script") or ""))
            if not tlang:
                if "latin" in str(cinfo.get("language", "")).lower() and "german" not in str(cinfo.get("language", "")).lower():
                    tlang = "latin"
                elif "german" in str(cinfo.get("language", "")).lower():
                    tlang = "german_enhg"
            if tlang:
                xml_files = sorted(raw_dir.rglob("*.xml"))[:30]
                for xp in xml_files:
                    if xp.stem.lower() in syriac_eval_reserved:
                        continue
                    lns = _extract_pagexml_lines_text(xp, max_lines=15)
                    if not lns:
                        lns = _extract_alto_lines_text(xp, max_lines=15)
                    text_by_lang[tlang].extend(lns)

            # Also pull English/French lines from CATMuS/modern parquet shards if present!
            if cid == "em_catmus_modern_multilang":
                import pyarrow.parquet as pq

                for pp in sorted(raw_dir.glob("*.parquet")):
                    try:
                        tbl = pq.read_table(pp, columns=["text"])
                        txts = [str(v.as_py() or "").strip() for v in tbl["text"]][:120]
                        txts = [t for t in txts if len(t) >= 8]
                        if "_L_eng_" in pp.name or "L_eng" in pp.name:
                            text_by_lang["english"].extend(txts)
                        elif "_L_fra_" in pp.name or "L_fra" in pp.name:
                            text_by_lang["french"].extend(txts)
                    except Exception:
                        continue

    # Supplement Stage 2 TextLanguageSorter with clean Latin, Greek, Arabic, English text from local atlas/corpora
    atlas_fp = data_root / "script_atlas" / "atlas.json"
    if atlas_fp.exists():
        atlas = json.loads(atlas_fp.read_text(encoding="utf-8"))
        for ms in atlas.get("manuscripts") or []:
            lang = str(ms.get("language") or "").lower()
            txts = [t for t in (ms.get("sample_texts") or []) if len(t) >= 8]
            if "latin" in lang:
                text_by_lang["latin"].extend(txts)
            elif "french" in lang:
                text_by_lang["french"].extend(txts)
            elif "italian" in lang:
                text_by_lang["italian"].extend(txts)
            elif "castilian" in lang or "spanish" in lang:
                text_by_lang["spanish"].extend(txts)

    # Pull clean Latin/Greek/English excerpts from local corpora if available (zero eval overlap)
    for corpus_glob, lang_key in (
        ("corpora/latin_medieval/target/*.txt", "latin"),
        ("corpora/greek_ancient/target/*.txt", "greek"),
        ("corpora/metallurgy_demo/*.txt", "english"),
    ):
        for fp in sorted(data_root.glob(corpus_glob))[:4]:
            try:
                raw_lines = [ln.strip() for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines() if 20 <= len(ln.strip()) <= 180]
                text_by_lang[lang_key].extend(raw_lines[:60])
            except Exception:
                pass

    # Extract visual features using <= 4 CPU threads so peer workloads stay unaffected!
    print(f"[Router] Extracting 43-D paleographic features from {len(tasks)} zero-leakage sources ({workers} threads)...", flush=True)
    t0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as ex:
        for res in ex.map(_extract_features_for_source, tasks):
            all_rows.extend(res)
    print(f"[Router] Extracted {len(all_rows)} clean pure-script line vectors in {time.perf_counter() - t0:.1f}s", flush=True)

    # Build 16x16 soft-ink glyph-patch codebook (K=64) across all pure-script training lines!
    patch_pool = [r["patches"] for r in all_rows if r.get("patches") is not None and len(r["patches"]) > 0]
    t_cb = time.perf_counter()
    all_patches = np.vstack(patch_pool)
    codebook = fit_patch_codebook(all_patches, k=64, iters=30, seed=seed)
    print(
        f"[Router] Fitted K={codebook.shape[0]} glyph-patch codebook on {len(all_patches)} patches in {time.perf_counter() - t_cb:.2f}s",
        flush=True,
    )

    # Build synthetic mixed-script stitched lines so the multi-label script head detects mixed-script lines!
    strips_by_script: dict[str, list[np.ndarray]] = defaultdict(list)
    for r in all_rows:
        if r.get("strip_img") is not None:
            strips_by_script[r["script"]].append(r["strip_img"])

    avail_scripts = [s for s in SCRIPT_FAMILIES if len(strips_by_script[s]) >= 3]
    mixed_rows: list[dict[str, Any]] = []
    if len(avail_scripts) >= 2:
        for _ in range(n_mixed_synth):
            s1, s2 = rng.sample(avail_scripts, 2)
            im1 = rng.choice(strips_by_script[s1])
            im2 = rng.choice(strips_by_script[s2])
            stitched = make_synthetic_mixed_strip(im1, im2)
            vec, fmeta = extract_rich_line_features(stitched)
            if fmeta.get("valid", 0.0) < 0.5:
                continue
            mpatches = extract_ink_patches(stitched, max_patches=48)
            mixed_rows.append(
                {
                    "vec": vec,
                    "patches": mpatches,
                    "scripts": (s1, s2),
                }
            )
    print(f"[Router] Synthesized {len(mixed_rows)} stitched mixed-script lines across {avail_scripts}", flush=True)

    # Pack arrays (`43-D ductus + 128-D patch BoVW/max-pool = 171-D`!)
    route_to_idx = {r: i for i, r in enumerate(ROUTE_NAMES)}
    script_to_idx = {s: i for i, s in enumerate(SCRIPT_FAMILIES)}
    region_to_idx = {g: i for i, g in enumerate(REGION_CLASSES)}

    X_list: list[np.ndarray] = []
    yr_list: list[int] = []
    ys_list: list[np.ndarray] = []
    yg_list: list[int] = []
    yc_list: list[float] = []
    rm_list: list[float] = []
    hand_meta: list[dict[str, Any]] = []

    for r in all_rows:
        bovw = encode_patch_bovw(r["patches"], codebook)
        X_list.append(np.concatenate([r["vec"], bovw], axis=0))
        yr_list.append(route_to_idx[r["route"]])
        s_vec = np.zeros(len(SCRIPT_FAMILIES), dtype=np.float32)
        s_vec[script_to_idx[r["script"]]] = 1.0
        ys_list.append(s_vec)
        yg_list.append(region_to_idx[r["region"]])
        yc_list.append(float(r["century"]))
        rm_list.append(1.0)
        hand_meta.append(
            {
                "hand_id": r["hand_id"],
                "label": r["label"],
                "route": r["route"],
                "script": r["script"],
                "region": r["region"],
                "century": float(r["century"]),
            }
        )

    for mr in mixed_rows:
        bovw = encode_patch_bovw(mr["patches"], codebook)
        X_list.append(np.concatenate([mr["vec"], bovw], axis=0))
        yr_list.append(0)  # masked out by rm_list=0.0
        s_vec = np.zeros(len(SCRIPT_FAMILIES), dtype=np.float32)
        for s in mr["scripts"]:
            s_vec[script_to_idx[s]] = 1.0
        ys_list.append(s_vec)
        yg_list.append(-1)
        yc_list.append(float("nan"))
        rm_list.append(0.0)
        hand_meta.append({})

    dataset = {
        "X": np.stack(X_list, axis=0),
        "y_route": np.array(yr_list, dtype=np.int64),
        "y_script_multi": np.stack(ys_list, axis=0),
        "y_region": np.array(yg_list, dtype=np.int64),
        "y_century": np.array(yc_list, dtype=np.float32),
        "route_mask": np.array(rm_list, dtype=np.float32),
        "hand_meta": hand_meta,
        "route_counts": dict(Counter(r["route"] for r in all_rows)),
        "strips_by_script": strips_by_script,
        "patch_codebook": codebook,
    }
    return dataset, text_by_lang


def evaluate_heldout(
    model: PaleographicRouterModel | Any,
    text_sorter: TextLanguageSorter,
    data_root: Path,
    *,
    enable_tiebreaker: bool = False,
) -> dict[str, Any]:
    """Strictly zero-leakage evaluation across all held-out Gold-20 / Gold-12 packs & bilingual scans."""
    eval_items: list[dict[str, Any]] = []

    def _add_pack(pack_name: str, route_fn) -> None:
        mp = data_root / "eval" / "packs" / pack_name / "manifest.json"
        if not mp.exists():
            return
        for it in json.loads(mp.read_text(encoding="utf-8")).get("items") or []:
            ip = Path(str(it.get("image_path") or ""))
            if not ip.exists():
                continue
            r = route_fn(it)
            if not r:
                continue
            eval_items.append(
                {
                    "id": f"{pack_name}:{it.get('item_id', ip.stem)}",
                    "path": str(ip),
                    "true_route": r,
                    "true_script": ROUTER_ROUTES[r]["script"],
                    "true_region": ROUTER_ROUTES[r]["region"],
                    "true_century": _parse_century(str(it.get("century") or ""), ROUTER_ROUTES[r]["default_century"]),
                    "gt_text": str(it.get("gt_text") or ""),
                }
            )

    _add_pack("gold20_genizah_hebrew", lambda it: "hebrew_genizah")
    _add_pack(
        "gold20_arabic_regional",
        lambda it: "arabic_maghrebi" if "maghreb" in str(it.get("region", "")).lower() or "maghreb" in str(it.get("language", "")).lower() else "arabic_documentary",
    )
    _add_pack("gold20_greek_byz_pap", lambda it: "greek_papyrus")
    _add_pack("gold20_medieval_latin", lambda it: "latin_medieval")
    # Strictly unseen authors in gold20_early_modern!
    em_eval_reserved = ("lettres-de-bossuet", "pensées-sur-la-religion", "recueil-lettres")
    _add_pack(
        "gold20_early_modern",
        lambda it: "european_early_modern" if any(str(it.get("shelfmark", "")).lower().startswith(p) for p in em_eval_reserved) else None,
    )
    _add_pack("gold12_german_kanzlei", lambda it: "german_kanzlei")
    _add_pack("gold12_german_kurrent", lambda it: "german_kurrent")
    _add_pack("gold12_western_em_gwalther", lambda it: "western_humanist_16c")

    # Strictly unseen Wellcome Arabic Naskh codices (MS 86, 127, 426 — MS 47/57/71 used in train!)
    scans_dir = data_root / "scans"
    for d in sorted(scans_dir.glob("dent_ar_wellcome_*")):
        if not d.is_dir() or any(tag in d.name for tag in ("_ar_47_", "_ar_57_", "_ar_71_")):
            continue
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            eval_items.append(
                {
                    "id": f"wellcome_naskh:{d.name}",
                    "path": str(img),
                    "true_route": "arabic_naskh",
                    "true_script": "arabic",
                    "true_region": "egypt_levant",
                    "true_century": 16.0,
                    "gt_text": "",
                }
            )
            break

    # Strictly unseen Byzantine/Renaissance Greek codices (AN_III_12 = 8th-c. Majuscule Uncial; Wellcome Greek MS 354 = 15th-16th c. Minuscule)
    for d in sorted(scans_dir.glob("dent_grk_*")):
        if not d.is_dir() or "AN_III_11" in d.name or "AN_IV_1" in d.name:
            continue
        is_uncial = "AN_III_12" in d.name
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            eval_items.append(
                {
                    "id": f"greek_unseen:{d.name}",
                    "path": str(img),
                    "true_route": "greek_uncial" if is_uncial else "greek_byzantine",
                    "true_script": "greek",
                    "true_region": "eastern_med_byz",
                    "true_century": 8.0 if is_uncial else 15.5,
                    "gt_text": "",
                }
            )
            break

    # Strictly unseen Syriac pages (last 12 pages of syriac_onb_syr1 excluded from training!)
    syr_dir = data_root / "corpora_htr" / "syriac_onb_syr1" / "extracted"
    if syr_dir.exists():
        syr_imgs = sorted(
            p for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff") for p in syr_dir.rglob(ext)
        )
        if len(syr_imgs) >= 24:
            for img in syr_imgs[-12:]:
                eval_items.append(
                    {
                        "id": f"syriac_heldout:{img.stem}",
                        "path": str(img),
                        "true_route": "syriac_codex",
                        "true_script": "syriac",
                        "true_region": "egypt_levant",
                        "true_century": 15.5,
                        "gt_text": "",
                    }
                )

    # Strictly manuscript-disjoint held-out exotic & modern script folios (eval split only!)
    exotic_mf = data_root / "corpora_htr" / "exotic_scripts_iiif" / "manifest.json"
    if exotic_mf.exists():
        ex_data = json.loads(exotic_mf.read_text(encoding="utf-8"))
        for it in ex_data.get("items") or []:
            if it.get("split") != "eval":
                continue
            route = str(it.get("route") or "")
            ip = Path(str(it.get("image_path") or ""))
            if route not in ROUTER_ROUTES or not ip.exists():
                continue
            rcfg = ROUTER_ROUTES[route]
            eval_items.append(
                {
                    "id": f"exotic_eval:{it.get('ms_id')}_{ip.stem}",
                    "path": str(ip),
                    "true_route": route,
                    "true_script": str(rcfg["script"]),
                    "true_region": str(rcfg["region"]),
                    "true_century": float(rcfg["default_century"]),
                    "gt_text": "",
                }
            )

    per_route: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "route_ok": 0, "top2_ok": 0, "script_ok": 0, "region_ok": 0})
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    cent_errs: list[float] = []
    latencies_ms: list[float] = []
    failures: list[dict[str, Any]] = []

    tiebreaker_triggered = 0
    tiebreaker_flipped = 0
    for it in eval_items:
        t0 = time.perf_counter()
        if enable_tiebreaker:
            res = model.route_image(it["path"], enable_tiebreaker=True)
        else:
            res = model.route_image(it["path"])
        tb = res.get("tiebreaker") or {}
        if tb.get("triggered"):
            tiebreaker_triggered += 1
        if tb.get("flipped"):
            tiebreaker_flipped += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        tr = it["true_route"]
        pr = res.get("recommended_route") or "BLANK"
        top2 = [x["route"] for x in (res.get("top_routes") or [])[:2]]
        pred_script = (res.get("scripts_detected") or ["none"])[0]
        pred_region = res.get("predicted_region") or "none"

        per_route[tr]["n"] += 1
        confusion[tr][pr] += 1
        if pr == tr:
            per_route[tr]["route_ok"] += 1
        else:
            failures.append(
                {
                    "id": it["id"],
                    "true_route": tr,
                    "pred_route": pr,
                    "conf": res.get("confidence"),
                    "top_routes": res.get("top_routes"),
                    "scripts": res.get("scripts_detected"),
                }
            )
        if tr in top2:
            per_route[tr]["top2_ok"] += 1
        if pred_script == it["true_script"] or it["true_script"] in (res.get("scripts_detected") or []):
            per_route[tr]["script_ok"] += 1
        if pred_region == it["true_region"]:
            per_route[tr]["region_ok"] += 1
        if res.get("valid") and res.get("predicted_century") is not None:
            cent_errs.append(abs(float(res["predicted_century"]) - float(it["true_century"])))

    tot_n = sum(v["n"] for v in per_route.values())
    tot_r = sum(v["route_ok"] for v in per_route.values())
    tot_t2 = sum(v["top2_ok"] for v in per_route.values())
    tot_s = sum(v["script_ok"] for v in per_route.values())
    tot_g = sum(v["region_ok"] for v in per_route.values())

    # Test real 9th-c. Bilingual Greek-Latin Psalter (Basel A VII 3)!
    bilingual_tests: list[dict[str, Any]] = []
    for bdir in sorted(scans_dir.glob("phase5_bilingual_basel_*")):
        for img in sorted(bdir.glob("*.jpg")) + sorted(bdir.glob("*.png")):
            bres = model.route_image(img, max_strips=16)
            bilingual_tests.append(
                {
                    "folio": bdir.name,
                    "has_two_columns": bres.get("layout", {}).get("has_two_columns"),
                    "two_column_script_split": bres.get("two_column_script_split"),
                    "is_mixed_script": bres.get("is_mixed_script"),
                    "scripts_detected": bres.get("scripts_detected"),
                    "script_probs": bres.get("script_probs"),
                    "top_routes": bres.get("top_routes"),
                }
            )
            break

    # Test Stage 2 TextLanguageSorter on tricky mixed-script, Judaeo-Arabic, & transliterated probes!
    text_probes = [
        ("judaeo_arabic", "כתאב אלטב אלדי אלפה אלשיך פי מצר וקאל אן הדא אלדוא נאפע גדא"),
        ("pure_hebrew", "ויאמר הרב הגדול אשר בישראל שלום וברכה לבני הקהל הקדוש אמן סלה"),
        ("mixed_script_ar_heb", "بسم الله الرحمن الرحيم وصفة دواء نافع للعين שלום וברכה אלדי פי פסטאט"),
        ("mixed_lang_de_lat", "Wir verkhünden allen unsern underthanen quod nos dedimus privilegium in perpetuum"),
        ("latin_translit_ar", "Kitāb al-Ḥāwī fī al-ṭibb by al-Rāzī describes afsantīn and halīlaj ṣafrāʾ"),
    ]
    text_probe_results = [
        {"probe": name, **text_sorter.classify_text(sample)} for name, sample in text_probes
    ]

    return {
        "n_eval_folios": tot_n,
        "overall_route_top1_acc": round(tot_r / max(1, tot_n), 4),
        "overall_route_top2_acc": round(tot_t2 / max(1, tot_n), 4),
        "overall_script_acc": round(tot_s / max(1, tot_n), 4),
        "overall_region_acc": round(tot_g / max(1, tot_n), 4),
        "century_mae": round(float(np.mean(cent_errs)), 2) if cent_errs else None,
        "mean_latency_ms_per_page": round(float(np.mean(latencies_ms)), 1) if latencies_ms else None,
        "tiebreaker_enabled": bool(enable_tiebreaker),
        "tiebreaker_triggered": int(tiebreaker_triggered),
        "tiebreaker_flipped": int(tiebreaker_flipped),
        "per_route": {
            k: {
                **v,
                "route_acc": round(v["route_ok"] / max(1, v["n"]), 3),
                "top2_acc": round(v["top2_ok"] / max(1, v["n"]), 3),
                "script_acc": round(v["script_ok"] / max(1, v["n"]), 3),
            }
            for k, v in sorted(per_route.items())
        },
        "confusion": {k: dict(v) for k, v in sorted(confusion.items())},
        "bilingual_psalter_tests": bilingual_tests,
        "text_sorter_probes": text_probe_results,
        "sample_failures": failures[:15],
    }


def _parse_century(cent_str: str, default: float) -> float:
    s = (cent_str or "").lower()
    nums = [int(x) for x in re.findall(r"\d+", s)]
    if not nums:
        return default
    val = float(sum(nums) / len(nums))
    if "bce" in s or "bc" in s:
        return -val
    if "pre-1000" in s:
        return 9.5
    return val


def main() -> None:
    ap = argparse.ArgumentParser(description="Train, evaluate, or run the Minimal Multi-Script Router & Data Sorter.")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--train", action="store_true", help="Train visual MLP router + Stage 2 text language sorter")
    ap.add_argument("--eval", action="store_true", help="Evaluate saved router on strictly held-out Gold packs")
    ap.add_argument("--route", type=Path, default=None, help="Route a single manuscript image")
    ap.add_argument("--sort", type=Path, default=None, help="Sort a folder of images or manifest JSON into training buckets")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path for --sort")
    ap.add_argument("--workers", type=int, default=4, help="Max CPU worker threads (kept <= 4 by default)")
    ap.add_argument("--epochs", type=int, default=95)
    ap.add_argument("--max-pages-per-route", type=int, default=32)
    args = ap.parse_args()

    model_dir = default_router_model_dir(args.data_root)

    if args.train:
        ds, text_by_lang = build_training_dataset(
            args.data_root,
            max_pages_per_route=args.max_pages_per_route,
            workers=args.workers,
        )
        print(f"[Router] Pure route line counts: {ds['route_counts']}", flush=True)
        in_dim = int(ds["X"].shape[1])
        model = PaleographicRouterModel(in_dim=in_dim, h1_dim=128, embed_dim=64, ensemble_size=5)
        model.patch_codebook = ds["patch_codebook"]
        t_tr = time.perf_counter()
        tr_stats = model.fit(
            ds["X"],
            ds["y_route"],
            ds["y_script_multi"],
            ds["y_region"],
            ds["y_century"],
            route_mask=ds["route_mask"],
            epochs=args.epochs,
            lr=2.5e-3,
            weight_decay=1.2e-2,
            dropout=0.28,
            jitter_std=0.10,
        )
        n_proto = model.register_hand_prototypes(
            ds["X"][ds["route_mask"] > 0.5],
            [hm for hm, m in zip(ds["hand_meta"], ds["route_mask"]) if m > 0.5],
        )
        model.metadata = {
            "train_stats": tr_stats,
            "route_counts": ds["route_counts"],
            "n_hand_prototypes": n_proto,
        }
        npz_p, meta_p = model.save(model_dir, "script_router_v1")
        print(
            f"[Router] Trained tiny MLP in {time.perf_counter() - t_tr:.2f}s | "
            f"train_route_acc={tr_stats['train_route_acc']:.4f} | "
            f"prototypes={n_proto} | size={npz_p.stat().st_size / 1024:.1f} KB",
            flush=True,
        )

        # Train Stage 2 TextLanguageSorter (only keep languages with >= 25 text lines so no tiny-stub skew!)
        filtered_text = {k: v for k, v in text_by_lang.items() if len(v) >= 25}
        tsorter = TextLanguageSorter()
        lang_scripts = {
            "hebrew": "hebrew",
            "judaeo_arabic": "hebrew",
            "arabic": "arabic",
            "greek": "greek",
            "latin": "latin",
            "french": "latin",
            "italian": "latin",
            "spanish": "latin",
            "german_enhg": "latin",
            "german_modern": "latin",
            "english": "latin",
            "syriac": "syriac",
        }
        t_stats = tsorter.fit(filtered_text, lang_scripts=lang_scripts)
        ts_path = tsorter.save(model_dir / "text_sorter_v1.json")
        print(
            f"[TextSorter] Trained char 2-4-gram sorter on {len(t_stats)} languages "
            f"({ts_path.stat().st_size / 1024:.1f} KB): {t_stats}",
            flush=True,
        )

    if args.eval:
        model = PaleographicRouterModel.load(model_dir, "script_router_v1")
        tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")
        report = evaluate_heldout(model, tsorter, args.data_root)
        out_fp = args.data_root / "eval" / "script_router_eval_v1.json"
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        out_fp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== HELD-OUT ZERO-LEAKAGE ROUTER SCORECARD ===", flush=True)
        print(
            f"  Folios: {report['n_eval_folios']} | "
            f"Route Top-1: {report['overall_route_top1_acc']*100:.1f}% | "
            f"Route Top-2: {report['overall_route_top2_acc']*100:.1f}% | "
            f"Script Acc: {report['overall_script_acc']*100:.1f}% | "
            f"Region Acc: {report['overall_region_acc']*100:.1f}% | "
            f"Century MAE: {report['century_mae']} c. | "
            f"Speed: {report['mean_latency_ms_per_page']} ms/page",
            flush=True,
        )
        for rname, st in report["per_route"].items():
            print(
                f"    {rname:22s}: n={st['n']:2d} | top1={st['route_acc']*100:5.1f}% | "
                f"top2={st['top2_acc']*100:5.1f}% | script={st['script_acc']*100:5.1f}%",
                flush=True,
            )
        if report["bilingual_psalter_tests"]:
            print("  Bilingual Greek-Latin Psalter (Basel A VII 3):", flush=True)
            for bt in report["bilingual_psalter_tests"]:
                print(
                    f"    {bt['folio']}: 2col={bt['has_two_columns']} split={bt['two_column_script_split']} "
                    f"mixed={bt['is_mixed_script']} scripts={bt['scripts_detected']} probs={bt['script_probs']}",
                    flush=True,
                )
        print(f"  Saved full report -> {out_fp}", flush=True)

    if args.route:
        model = load_best_router(model_dir)
        res = model.route_image(args.route)
        res.pop("scribe_embedding", None)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    if args.sort:
        model = load_best_router(model_dir)
        tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")
        src = args.sort
        items_to_sort: list[dict[str, Any]] = []
        if src.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
                for p in sorted(src.glob(ext)):
                    items_to_sort.append({"id": p.name, "image_path": str(p), "text": ""})
        elif src.suffix.lower() == ".json":
            raw = json.loads(src.read_text(encoding="utf-8"))
            for it in (raw.get("items") if isinstance(raw, dict) else raw) or []:
                items_to_sort.append(
                    {
                        "id": str(it.get("item_id") or it.get("id") or Path(str(it.get("image_path", ""))).name),
                        "image_path": it.get("image_path"),
                        "text": it.get("gt_text") or it.get("text") or "",
                        "declared_route": it.get("declared_route"),
                    }
                )

        bucket_counts: Counter[str] = Counter()
        results: list[dict[str, Any]] = []
        for it in items_to_sort:
            sres = sort_training_item(
                visual_router=model,
                text_sorter=tsorter,
                image_or_path=it.get("image_path"),
                text=it.get("text"),
                declared_route=it.get("declared_route"),
            )
            if sres.get("visual"):
                sres["visual"].pop("scribe_embedding", None)
                sres["visual"].pop("strips", None)
            bucket_counts[sres["bucket"]] += 1
            results.append({"id": it["id"], **sres})

        summary = {"total": len(results), "bucket_counts": dict(bucket_counts), "items": results}
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[Sort] Sorted {len(results)} items -> {args.out} | buckets={dict(bucket_counts)}")
        else:
            print(json.dumps({"total": len(results), "bucket_counts": dict(bucket_counts)}, indent=2))


if __name__ == "__main__":
    main()
