"""4-Round Random Archival Sampling & Low-Confidence Failure Triage (ÖNB + WBR + Austrian Holdings).

Randomly samples genuinely non-famous / everyday people's manuscripts, letters, codices,
papyri, Oriental MSS, postcards, ledgers, and a few lesser-known artists' hands across
4 structured rounds from the Austrian National Library (ÖNB Alma SRU + IIIF v3) and
Wienbibliothek im Rathaus (WBR OAI-PMH + IIIF v2), then runs our promoted Wave 9
Rediscover stack (Visual Script Router v2 + Stage-0 damage probe + BLLA Wave 7/9 +
RTX 5060 Ti CUDA PP-OCRv6 / CPU BiLSTM champions) and logs every low-confidence line,
routing mismatch, segmentation drop, and specialist-vs-synth/0shot delta.

Usage:
  .venv/Scripts/python.exe scripts/run_onb_4round_random_sampling.py --round 1 --seed 20261227
  .venv/Scripts/python.exe scripts/run_onb_4round_random_sampling.py --round all --seed 20261227
"""

from __future__ import annotations

import argparse
import json
import random
import re
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, KRAKEN_SEG_MODELS
from rediscover.ocr.escalation import probe_stage0_damage_for_image
from rediscover.ocr.script_router import ROUTER_ROUTES, default_router_model_dir, load_best_router

CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "RediscoverResearchSampler/0.3 (academic-htr-triage; polite-sampler)"}
NS = {"m": "http://www.loc.gov/MARC21/slim", "s": "http://www.loc.gov/zing/srw/"}

OUT_ROOT = ROOT / "data/eval/onb_4round_sampling_20261227"
SCAN_ROOT = ROOT / "data/scans/onb_4round_sampling_20261227"

# Strictly exclude famous historical figures so we audit ordinary, lesser-known, and anonymous hands
FAMOUS_BLOCKLIST: tuple[str, ...] = (
    "mozart", "beethoven", "schubert", "mahler", "klimt", "schiele", "freud", "zweig",
    "grillparzer", "brahms", "bruckner", "strauss", "sträuss", "goethe", "schiller",
    "kafka", "haydn", "liszt", "wagner", "hofmannsthal", "schnitzler", "kraus",
    "nestroy", "stifter", "rilke", "kokoschka", "werfel", "händel", "handel", "bach",
    "schönberg", "schoenberg", "berg, alban", "webern", "wolf, hugo", "musil",
    "roth, joseph", "canetti", "bachmann", "bernhard", "jelinek", "handke",
    "habsburg", "maria theresia", "franz joseph", "sisi", "metternich",
    "eugen von savoyen", "dante", "petrarca", "gluck", "donizetti", "verdi",
    "schumann", "mendelssohn", "chopin", "berlioz", "dvorak", "dvořák",
    "smetana", "bartok", "bartók", "heine", "lessing", "kleist", "büchner",
    "lenau", "raimund", "ebner-eschenbach", "saar, ferdinand", "rosegger",
    "anzengruber", "herzl", "wittgenstein", "popper", "gödel", "mach, ernst",
    "boltzmann", "schrödinger", "meitner", "loos, adolf", "wagner, otto",
    "hoffmann, josef", "moser, koloman", "makart", "waldmüller", "amerling",
    "schwind", "spitzweg", "kubin", "alt, rudolf", "reger, max", "wedekind",
    "janáček", "janacek", "korngold", "zemlinsky", "schreker", "lehár", "lehar",
    "kálmán", "kalman", "millöcker", "suppé", "suppe", "lanner", "czerny",
    "hebbel", "grabbe", "büchner", "fontane", "storm, theodor", "keller, gottfried",
    "meyer, conrad ferdinand", "mann, thomas", "mann, heinrich", "hesse, hermann",
    "brecht", "musil", "broch, hermann", "doderer", "torberg", "polgar", "altenberg",
    "kandinsky", "klee, paul", "feininger", "marc, franz", "macke", "gropius",
    "alban berg", "berg, alban", "busoni", "hindemith", "stravinsky", "strawinsky",
)

# Already-sampled manifests to skip so every document is 100% unseen
SEEN_IDS: set[str] = {
    "10009FF6",  # Fuggerzeitungen Cod. 8952
    "1861226", "3010393", "4239875",  # Wave 7 WBR samples
}


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    return "/mnt/" + s[0].lower() + s[2:].replace("\\", "/")


def _http_get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as resp:
        return resp.read()


def _is_famous(text: str) -> bool:
    low = (text or "").lower()
    return any(f in low for f in FAMOUS_BLOCKLIST)


def _sru_fetch(query: str, *, start: int = 1, max_records: int = 25) -> tuple[int, list[dict[str, Any]]]:
    url = "https://obv-at-oenb.alma.exlibrisgroup.com/view/sru/43ACC_ONB?" + urllib.parse.urlencode(
        {
            "version": "1.2",
            "operation": "searchRetrieve",
            "recordSchema": "marcxml",
            "startRecord": str(max(1, start)),
            "maximumRecords": str(max_records),
            "query": query,
        }
    )
    root = ET.fromstring(_http_get(url, timeout=25))
    total = int(root.findtext(".//s:numberOfRecords", namespaces=NS) or 0)
    items: list[dict[str, Any]] = []
    for rec in root.findall(".//m:record", namespaces=NS):
        f100 = " ".join(
            (s.text or "")
            for df in rec.findall("m:datafield[@tag='100']", namespaces=NS)
            for s in df.findall("m:subfield[@code='a']", namespaces=NS)
        ).strip()
        f245 = " ".join(
            (s.text or "")
            for df in rec.findall("m:datafield[@tag='245']", namespaces=NS)
            for s in df.findall("m:subfield", namespaces=NS)
        ).strip()
        f264 = " ".join(
            (s.text or "")
            for df in rec.findall("m:datafield[@tag='264']", namespaces=NS)
            for s in df.findall("m:subfield[@code='c']", namespaces=NS)
        ).strip()
        f500 = " ".join(
            (s.text or "")
            for df in rec.findall("m:datafield[@tag='500']", namespaces=NS)
            for s in df.findall("m:subfield[@code='a']", namespaces=NS)
        ).strip()
        f041 = " ".join(
            (s.text or "")
            for df in rec.findall("m:datafield[@tag='041']", namespaces=NS)
            for s in df.findall("m:subfield[@code='a']", namespaces=NS)
        ).strip()
        reps = []
        for df in rec.findall("m:datafield[@tag='856']", namespaces=NS):
            for s in df.findall("m:subfield[@code='u']", namespaces=NS):
                if s.text and "/rep/" in s.text:
                    rid = s.text.rsplit("/rep/", 1)[-1].strip().strip("/")
                    if rid and rid not in reps:
                        reps.append(rid)
        if not reps:
            continue
        blob = f"{f100} {f245} {f500}"
        if _is_famous(blob):
            continue
        items.append(
            {
                "source": "ONB",
                "rep_ids": reps,
                "author": f100 or "(anonymous / unattributed)",
                "title": f245,
                "date": f264,
                "lang_code": f041,
                "notes": f500[:240],
            }
        )
    return total, items


def _extract_iiif_v3_image(canvas: dict[str, Any], width: int = 1800) -> str | None:
    try:
        body = canvas["items"][0]["items"][0]["body"]
        if isinstance(body, list):
            body = body[0]
        svc = body.get("service")
        if isinstance(svc, list) and svc:
            sid = svc[0].get("id") or svc[0].get("@id")
            if sid:
                return f"{sid.rstrip('/')}/full/{width},/0/default.jpg"
        return body.get("id")
    except Exception:
        return None


def _extract_iiif_v2_image(canvas: dict[str, Any], width: int = 1800) -> str | None:
    try:
        res = canvas["images"][0]["resource"]
        svc = res.get("service")
        if isinstance(svc, list) and svc:
            svc = svc[0]
        if isinstance(svc, dict):
            sid = svc.get("@id") or svc.get("id")
            if sid:
                return f"{sid.rstrip('/')}/full/{width},/0/default.jpg"
        return res.get("@id") or res.get("id")
    except Exception:
        return None


def _score_textiness(img_bgr: np.ndarray) -> tuple[bool, dict[str, float]]:
    """Heuristic filter rejecting blank flyleaves, covers, pure photos, and musical-staff-only pages."""
    h, w = img_bgr.shape[:2]
    if h < 200 or w < 200:
        return False, {"reason_code": 0.0}
    crop = img_bgr[int(h * 0.08) : int(h * 0.92), int(w * 0.08) : int(w * 0.92)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    std = float(np.std(gray))
    dark_frac = float(((med - gray.astype(np.float32)) > 30.0).mean())
    # Edge density (handwriting has moderate-to-high fine edges; blank paper < 0.004; dark photo covers > 0.35 dark)
    edges = cv2.Canny(gray, 50, 140)
    edge_frac = float((edges > 0).mean())
    # Reject dark full-bleed bindings/photos (median < 95) or near-blank pages
    is_texty = (med >= 105.0) and (0.006 <= dark_frac <= 0.42) and (edge_frac >= 0.012)
    return is_texty, {
        "median_luma": round(med, 1),
        "std_luma": round(std, 1),
        "dark_frac": round(dark_frac, 4),
        "edge_frac": round(edge_frac, 4),
    }


def _fetch_onb_candidate_image(
    item: dict[str, Any],
    *,
    out_dir: Path,
    rng: random.Random,
    prefer_verso: bool = False,
    allow_photo_card: bool = False,
) -> dict[str, Any] | None:
    """Resolve an ÖNB IIIF v3 manifest, pick a genuinely text-bearing canvas, and download it."""
    for rep in item["rep_ids"]:
        if rep in SEEN_IDS:
            continue
        mf_url = f"https://api.onb.ac.at/iiif/presentation/v3/manifest/{rep}"
        try:
            mf = json.loads(_http_get(mf_url, timeout=15).decode("utf-8"))
        except Exception:
            continue
        canvases = mf.get("items") or []
        if not canvases:
            continue

        n = len(canvases)
        # Build ordered candidate canvas indices avoiding covers/flyleaves
        if prefer_verso and n >= 2:
            cand_indices = [1, n - 1, 0]
        elif n == 1:
            cand_indices = [0]
        elif n <= 6:
            cand_indices = list(range(n))
            if n >= 3:
                cand_indices = [1, 2, 0] + [i for i in range(3, n)]
        else:
            # Sample interior pages (15%..85% of book) to avoid bindings & title pages
            lo = max(2, int(n * 0.15))
            hi = min(n - 2, int(n * 0.85))
            pool = list(range(lo, max(lo + 1, hi + 1)))
            rng.shuffle(pool)
            cand_indices = pool[:6]

        for cidx in cand_indices[:5]:
            cv_obj = canvases[cidx]
            img_url = _extract_iiif_v3_image(cv_obj, width=1800)
            if not img_url:
                continue
            try:
                raw = _http_get(img_url, timeout=25)
            except Exception:
                continue
            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            ok, tstats = _score_textiness(bgr)
            if not ok and not allow_photo_card:
                continue
            if not ok and allow_photo_card and tstats.get("edge_frac", 0.0) < 0.008:
                continue
            safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", f"onb_{rep}_c{cidx:04d}")
            out_path = out_dir / f"{safe_id}.jpg"
            out_path.write_bytes(raw)
            SEEN_IDS.add(rep)
            return {
                "doc_id": safe_id,
                "source": "ONB",
                "manifest_url": mf_url,
                "image_url": img_url,
                "rep_id": rep,
                "canvas_idx": cidx,
                "total_canvases": n,
                "rights": mf.get("rights") or "",
                "author": item["author"],
                "title": item["title"],
                "date": item["date"],
                "lang_code": item["lang_code"],
                "notes": item["notes"],
                "image_path": str(out_path),
                "image_shape": [int(bgr.shape[1]), int(bgr.shape[0])],
                "textiness": tstats,
            }
        time.sleep(0.25)
    return None


def _fetch_wbr_nonfamous_pool(rng: random.Random, *, target_n: int = 12, query_terms: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Fetch non-famous Wienbibliothek im Rathaus handwritten correspondence directly via OAI-PMH random date windows."""
    out: list[dict[str, Any]] = []
    # Random date windows across 10 years of WBR digitization (skips page-1 Schiele cluster cleanly!)
    windows = [
        ("2025-01-01", "2025-12-31"),
        ("2024-06-01", "2024-12-31"),
        ("2024-01-01", "2024-05-31"),
        ("2023-06-01", "2023-12-31"),
        ("2022-06-01", "2022-12-31"),
        ("2021-01-01", "2021-12-31"),
        ("2020-01-01", "2020-12-31"),
        ("2019-01-01", "2019-12-31"),
    ]
    rng.shuffle(windows)
    oai_ns = {"o": "http://www.openarchives.org/OAI/2.0/", "dc": "http://purl.org/dc/elements/1.1/"}
    for w_from, w_until in windows:
        if len(out) >= target_n:
            break
        u = (
            "https://www.digital.wienbibliothek.at/wbrobv02/oai/?verb=ListRecords&metadataPrefix=oai_dc&set=wbrobv02"
            f"&from={w_from}&until={w_until}"
        )
        try:
            root = ET.fromstring(_http_get(u, timeout=18))
        except Exception:
            continue
        recs = root.findall(".//o:record", namespaces=oai_ns)
        rng.shuffle(recs)
        for rec in recs:
            if len(out) >= target_n:
                break
            oai_id = rec.findtext(".//o:header/o:identifier", namespaces=oai_ns) or ""
            m = re.search(r":(\d+)$", oai_id.strip())
            if not m:
                continue
            wid = m.group(1)
            if wid in SEEN_IDS:
                continue
            title = rec.findtext(".//dc:title", namespaces=oai_ns) or ""
            creator = rec.findtext(".//dc:creator", namespaces=oai_ns) or "(anonymous / WBR)"
            desc = " ".join(e.text or "" for e in rec.findall(".//dc:description", namespaces=oai_ns))
            blob = f"{creator} {title} {desc}"
            if _is_famous(blob):
                continue
            if query_terms:
                # Soft-prefer matching terms in Round 4, but accept any non-famous correspondence if needed
                pass
            mf_url = f"https://www.digital.wienbibliothek.at/wbrobv02/i3f/v20/{wid}/manifest"
            try:
                mf = json.loads(_http_get(mf_url, timeout=12).decode("utf-8"))
            except Exception:
                continue
            seqs = mf.get("sequences") or []
            canvases = seqs[0].get("canvases", []) if seqs else []
            if not canvases:
                continue
            out.append(
                {
                    "source": "WBR",
                    "wbr_id": wid,
                    "manifest_url": mf_url,
                    "manifest": mf,
                    "author": creator[:45],
                    "title": title or str(mf.get("label") or ""),
                    "meta_txt": desc[:240],
                }
            )
        time.sleep(0.2)
    return out


def _download_wbr_candidate(entry: dict[str, Any], *, out_dir: Path, rng: random.Random) -> dict[str, Any] | None:
    wid = entry["wbr_id"]
    if wid in SEEN_IDS:
        return None
    mf = entry["manifest"]
    canvases = (mf.get("sequences") or [{}])[0].get("canvases") or []
    n = len(canvases)
    cand_indices = [0] if n == 1 else ([1, 0] if n <= 3 else [1, 2, 0])
    for cidx in cand_indices:
        img_url = _extract_iiif_v2_image(canvases[cidx], width=1800)
        if not img_url:
            continue
        try:
            raw = _http_get(img_url, timeout=20)
        except Exception:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        ok, tstats = _score_textiness(bgr)
        if not ok:
            continue
        safe_id = f"wbr_{wid}_c{cidx:04d}"
        out_path = out_dir / f"{safe_id}.jpg"
        out_path.write_bytes(raw)
        SEEN_IDS.add(wid)
        return {
            "doc_id": safe_id,
            "source": "WBR",
            "manifest_url": entry["manifest_url"],
            "image_url": img_url,
            "rep_id": wid,
            "canvas_idx": cidx,
            "total_canvases": n,
            "rights": str(mf.get("license") or ""),
            "author": entry["author"],
            "title": entry["title"],
            "date": "",
            "lang_code": "ger",
            "notes": entry["meta_txt"],
            "image_path": str(out_path),
            "image_shape": [int(bgr.shape[1]), int(bgr.shape[0])],
            "textiness": tstats,
        }
    return None


def _sample_onb_query_pool(
    queries: list[tuple[str, str]],
    *,
    need: int,
    out_dir: Path,
    rng: random.Random,
    prefer_verso: bool = False,
    allow_photo_card: bool = False,
    require_title_not_music: bool = True,
) -> list[dict[str, Any]]:
    """Draw truly random offsets from ÖNB SRU queries and download `need` verified unseen text pages."""
    picked: list[dict[str, Any]] = []
    q_list = list(queries)
    rng.shuffle(q_list)
    music_ban = ("partitur", "symphonie", "sonate", "klavier", "gesang", "orchester", "oper", "lied für", "quartett", "streich", "orgel", "messe in", "konzert für")

    for qtag, query in q_list:
        if len(picked) >= need:
            break
        try:
            total, _ = _sru_fetch(query, start=1, max_records=1)
        except Exception:
            continue
        if total <= 0:
            continue
        # Draw up to 3 random offsets across the result set (bounded by Alma SRU pagination)
        max_start = max(1, min(total, 1500) - 15)
        offsets = sorted({1} | {rng.randint(1, max_start) for _ in range(3)})
        rng.shuffle(offsets)
        per_query_cap = max(2, (need // max(1, len(q_list))) + 2)
        got_here = 0
        for off in offsets:
            if len(picked) >= need or got_here >= per_query_cap:
                break
            try:
                _, rows = _sru_fetch(query, start=off, max_records=18)
            except Exception:
                continue
            rng.shuffle(rows)
            for row in rows:
                if len(picked) >= need or got_here >= per_query_cap:
                    break
                if require_title_not_music:
                    tl = row["title"].lower()
                    if any(mb in tl for mb in music_ban):
                        continue
                doc = _fetch_onb_candidate_image(
                    row,
                    out_dir=out_dir,
                    rng=rng,
                    prefer_verso=prefer_verso,
                    allow_photo_card=allow_photo_card,
                )
                if doc is not None:
                    doc["query_tag"] = qtag
                    picked.append(doc)
                    got_here += 1
                    print(
                        f"  [SAMPLE {len(picked)}/{need}] {doc['doc_id']} | {doc['author'][:26]} | {doc['title'][:58]}",
                        flush=True,
                    )
    return picked


def _select_models_for_doc(route: str, doc: dict[str, Any]) -> tuple[str, list[str]]:
    """Choose primary promoted Wave 9 model + diagnostic comparison models (synth & 0-shot)."""
    r_info = ROUTER_ROUTES.get(route) or {}
    primary = str(r_info.get("kraken_preset") or "ppocrv6_multilingual")
    extras: list[str] = []

    # Pair with Wave 9 synth variant when available
    synth_map = {
        "german_kurrent_ppocrv6_ft": "german_kurrent_ppocrv6_ft_synth_v1",
        "arabic_naskh_ppocrv6_ft": "arabic_naskh_ppocrv6_ft_synth_v1",
        "western_humanist_16c_ppocrv6_ft": "western_humanist_16c_ppocrv6_ft_synth_v1",
        "greek_byz_ren_ppocrv6_ft": "greek_byz_ren_ppocrv6_ft_synth_v1",
        "ethiopic_geez_ppocrv6_ft": "ethiopic_geez_ppocrv6_ft_synth_v1",
        "hebrew_commercial_ppocrv6_ft": "hebrew_commercial_ppocrv6_ft_synth_v1",
        "european_vernacular_em_ppocrv6_ft": "european_vernacular_em_ppocrv6_ft_synth_v1",
        "syriac_codex_ppocrv6_ft": "syriac_codex_ppocrv6_ft_synth_v1",
        "persian_nastaliq_ppocrv6_ft": "persian_nastaliq_ppocrv6_ft_synth_v1",
        "ottoman_riqah_ppocrv6_ft": "ottoman_riqah_ppocrv6_ft_synth_v1",
        "latin_catmus": "latin_medieval_onb_ppocrv6_ft_synth_v1",
        "western_early_modern_ft": "western_humanist_16c_ppocrv6_ft_synth_v1",
        "european_vernacular_em_ft": "european_vernacular_em_ppocrv6_ft_synth_v1",
        "greek_byz_ren_ft": "greek_byz_ren_ppocrv6_ft_synth_v1",
        "syriac_codex_ft": "syriac_codex_ppocrv6_ft_synth_v1",
        "arabic_documentary_ft": "arabic_naskh_ppocrv6_ft_synth_v1",
        "greek_papyrus_ft": "greek_papyrus_commercial_ppocrv6_ft",
    }
    if primary in synth_map:
        extras.append(synth_map[primary])
    if route == "german_kanzlei":
        extras.append("german_kanzlei_ppocrv6_ft")
    if route == "german_kurrent":
        extras.append("modern_cursive_ppocrv6_ft_synth_v1")
    if route == "modern_cursive_19_20c":
        extras.append("german_kurrent_ppocrv6_ft")
    if primary != "ppocrv6_multilingual":
        extras.append("ppocrv6_multilingual")
    # Deduplicate preserving order
    seen = {primary}
    dedup = []
    for e in extras:
        if e not in seen and e in KRAKEN_MODELS:
            dedup.append(e)
            seen.add(e)
    return primary, dedup[:3]


def _run_wsl_batch_ocr(jobs: list[dict[str, Any]], seg_model_id: str = "blla_wave7_commercial") -> dict[str, Any]:
    """Run BLLA segmentation + multi-model HTR on RTX 5060 Ti CUDA (`~/kraken-cuda-venv`) for .safetensors
    and Zen 5 CPU (`~/kraken-venv`) for legacy .mlmodel BiLSTMs, in a single fast batch per round."""
    seg_path = KRAKEN_SEG_MODELS[seg_model_id]["path"]
    seg_w9_path = KRAKEN_SEG_MODELS["blla_wave9_commercial"]["path"]

    # Split requests: .safetensors on RTX 5060 Ti CUDA, .mlmodel on CPU kraken-venv
    cuda_payload = []
    cpu_payload = []
    for j in jobs:
        img_wsl = win_to_wsl(Path(j["image_path"]))
        st_models = []
        ml_models = []
        for pid in j["models"]:
            mp = KRAKEN_MODELS[pid]["path"]
            if mp.endswith(".safetensors"):
                st_models.append({"preset": pid, "path": mp, "rtl": bool(KRAKEN_MODELS[pid].get("rtl", False))})
            else:
                ml_models.append({"preset": pid, "path": mp, "rtl": bool(KRAKEN_MODELS[pid].get("rtl", False))})
        cuda_payload.append(
            {
                "doc_id": j["doc_id"],
                "image_wsl": img_wsl,
                "seg_path": seg_path,
                "seg_w9_path": seg_w9_path,
                "models": st_models,
            }
        )
        if ml_models:
            cpu_payload.append(
                {
                    "doc_id": j["doc_id"],
                    "image_wsl": img_wsl,
                    "seg_path": seg_path,
                    "models": ml_models,
                }
            )

    cuda_script = r"""
import json, os, sys, time, unicodedata
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import torch
from PIL import Image
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

payload = json.loads(sys.stdin.read())
seg_cache = {}
rec_cache = {}
use_gpu = torch.cuda.is_available()

def expand(p):
    return os.path.expanduser(p)

def get_seg(p):
    p = expand(p)
    if p not in seg_cache:
        seg_cache[p] = vgsl.TorchVGSLModel.load_model(p)
    return seg_cache[p]

def get_rec(p, rtl):
    key = (expand(p), bool(rtl))
    if key not in rec_cache:
        net = load_models(key[0], tasks=["recognition"])[0]
        net.prepare_for_inference(RecognitionInferenceConfig(
            accelerator="gpu" if use_gpu else "cpu",
            device=1 if use_gpu else "auto",
            precision="32-true",
            num_threads=4 if use_gpu else 8,
            num_line_workers=0,
            batch_size=16 if use_gpu else 8,
            bidi_reordering="R" if rtl else "L",
        ))
        rec_cache[key] = net
    return rec_cache[key]

results = {}
for item in payload:
    did = item["doc_id"]
    t0 = time.perf_counter()
    im = Image.open(item["image_wsl"]).convert("RGB")
    seg_m = get_seg(item["seg_path"])
    seg = blla.segment(im, model=seg_m, device="cuda:0" if use_gpu else "cpu")
    n_lines_w7 = len(seg.lines)
    n_regions_w7 = len(seg.regions) if hasattr(seg, "regions") and seg.regions else 0
    seg9_m = get_seg(item["seg_w9_path"])
    seg9 = blla.segment(im, model=seg9_m, device="cuda:0" if use_gpu else "cpu")
    n_lines_w9 = len(seg9.lines)
    use_seg = seg9 if (n_lines_w7 == 0 and n_lines_w9 > 0) else seg
    seg_used = "blla_wave9_commercial" if use_seg is seg9 else "blla_wave7_commercial"
    seg_sec = round(time.perf_counter() - t0, 2)

    out_models = {}
    for m in item["models"]:
        tm = time.perf_counter()
        try:
            net = get_rec(m["path"], m.get("rtl", False))
            lines_out = []
            confs = []
            for rec in net.predict(im, use_seg):
                txt = unicodedata.normalize("NFC", (rec.prediction or "").strip())
                c = float(sum(rec.confidences) / len(rec.confidences)) if rec.confidences else 0.0
                if txt:
                    lines_out.append({"text": txt, "conf": round(c, 4)})
                    confs.append(c)
            mean_c = round(sum(confs) / len(confs), 4) if confs else 0.0
            low_lines = [l for l in lines_out if l["conf"] < 0.78]
            out_models[m["preset"]] = {
                "ok": True,
                "n_nonempty": len(lines_out),
                "mean_conf": mean_c,
                "min_conf": round(min(confs), 4) if confs else 0.0,
                "low_conf_lines": len(low_lines),
                "sec": round(time.perf_counter() - tm, 2),
                "preview": [l["text"] for l in lines_out[:6]],
                "worst_lines": sorted(lines_out, key=lambda x: x["conf"])[:3],
            }
        except Exception as exc:
            out_models[m["preset"]] = {"ok": False, "error": str(exc)[:300]}
    results[did] = {
        "seg_used": seg_used,
        "n_lines_w7": n_lines_w7,
        "n_regions_w7": n_regions_w7,
        "n_lines_w9": n_lines_w9,
        "seg_sec": seg_sec,
        "models": out_models,
    }
print("__RESULT_JSON__" + json.dumps(results, ensure_ascii=False))
"""

    tmp_py = OUT_ROOT / "_batch_cuda_eval.py"
    tmp_py.write_text(cuda_script.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    proc = subprocess.run(
        ["wsl", "-e", "/home/frohrweck/kraken-cuda-venv/bin/python", win_to_wsl(tmp_py)],
        input=json.dumps(cuda_payload).encode("utf-8"),
        capture_output=True,
        timeout=600,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    if proc.returncode != 0 or "__RESULT_JSON__" not in stdout:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"CUDA batch OCR failed (rc={proc.returncode}):\nSTDOUT:{stdout[-800:]}\nSTDERR:{err[-800:]}")
    results = json.loads(stdout.split("__RESULT_JSON__", 1)[1].strip())

    # Optional CPU BiLSTM pass for legacy .mlmodel specialists (e.g. latin_catmus, greek_byz_ren_ft)
    if cpu_payload:
        cpu_script = r"""
import json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "6"
from PIL import Image
from kraken import blla, rpred
from kraken.lib import models as kmodels, vgsl

payload = json.loads(sys.stdin.read())
seg_cache = {}
rec_cache = {}
def expand(p): return os.path.expanduser(p)

out = {}
for item in payload:
    did = item["doc_id"]
    im = Image.open(item["image_wsl"]).convert("RGB")
    sp = expand(item["seg_path"])
    if sp not in seg_cache:
        seg_cache[sp] = vgsl.TorchVGSLModel.load_model(sp)
    seg = blla.segment(im, model=seg_cache[sp], device="cpu")
    res = {}
    for m in item["models"]:
        tm = time.perf_counter()
        try:
            mp = expand(m["path"])
            if mp not in rec_cache:
                rec_cache[mp] = kmodels.load_any(mp, device="cpu")
            lines_out, confs = [], []
            for rec in rpred.rpred(network=rec_cache[mp], im=im, bounds=seg):
                txt = (rec.prediction or "").strip()
                c = float(sum(rec.confidences) / len(rec.confidences)) if rec.confidences else 0.0
                if txt:
                    lines_out.append({"text": txt, "conf": round(c, 4)})
                    confs.append(c)
            mean_c = round(sum(confs) / len(confs), 4) if confs else 0.0
            res[m["preset"]] = {
                "ok": True,
                "n_nonempty": len(lines_out),
                "mean_conf": mean_c,
                "min_conf": round(min(confs), 4) if confs else 0.0,
                "low_conf_lines": sum(1 for l in lines_out if l["conf"] < 0.78),
                "sec": round(time.perf_counter() - tm, 2),
                "preview": [l["text"] for l in lines_out[:6]],
                "worst_lines": sorted(lines_out, key=lambda x: x["conf"])[:3],
            }
        except Exception as exc:
            res[m["preset"]] = {"ok": False, "error": str(exc)[:300]}
    out[did] = res
print("__RESULT_JSON__" + json.dumps(out, ensure_ascii=False))
"""
        tmp_cpu = OUT_ROOT / "_batch_cpu_eval.py"
        tmp_cpu.write_text(cpu_script.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
        p2 = subprocess.run(
            ["wsl", "-e", "/home/frohrweck/kraken-venv/bin/python", win_to_wsl(tmp_cpu)],
            input=json.dumps(cpu_payload).encode("utf-8"),
            capture_output=True,
            timeout=600,
        )
        out2 = p2.stdout.decode("utf-8", errors="replace")
        if p2.returncode == 0 and "__RESULT_JSON__" in out2:
            cpu_res = json.loads(out2.split("__RESULT_JSON__", 1)[1].strip())
            for did, mdict in cpu_res.items():
                results[did]["models"].update(mdict)

    return results


def _diagnose_flags(doc: dict[str, Any], route_res: dict[str, Any], ocr_res: dict[str, Any], primary: str) -> list[str]:
    flags: list[str] = []
    r_conf = float(route_res.get("confidence") or 0.0)
    r_name = str(route_res.get("recommended_route") or "")
    if r_conf < 0.65:
        flags.append(f"ROUTER_UNCERTAIN({r_conf:.2f})")
    n_w7 = int(ocr_res.get("n_lines_w7") or 0)
    n_w9 = int(ocr_res.get("n_lines_w9") or 0)
    if n_w7 < 3:
        flags.append(f"SEG_SPARSE_W7({n_w7}L/W9={n_w9}L)")
    elif abs(n_w9 - n_w7) >= max(6, int(0.35 * max(1, n_w7))):
        flags.append(f"SEG_DELTA_W7_W9({n_w7}vs{n_w9})")

    models = ocr_res.get("models") or {}
    pm = models.get(primary) or {}
    p_conf = float(pm.get("mean_conf") or 0.0)
    if not pm.get("ok"):
        flags.append("PRIMARY_ERR")
    elif p_conf < 0.82:
        flags.append(f"LOW_CONF({p_conf:.3f})")

    # Check if a synth or 0-shot model noticeably outperformed primary
    for pid, mv in models.items():
        if pid == primary or not mv.get("ok"):
            continue
        mc = float(mv.get("mean_conf") or 0.0)
        if "_synth_" in pid and mc - p_conf >= 0.015:
            flags.append(f"SYNTH_HIGHER({pid}:{mc:.3f}vs{p_conf:.3f})")
        elif pid == "ppocrv6_multilingual" and mc - p_conf >= 0.025:
            flags.append(f"0SHOT_HIGHER({mc:.3f}vs{p_conf:.3f})")

    # Check catalog language vs predicted script family
    meta_blob = f"{doc.get('title', '')} {doc.get('lang_code', '')} {doc.get('notes', '')}".lower()
    r_script = str((ROUTER_ROUTES.get(r_name) or {}).get("script") or "")
    if ("arab" in meta_blob or "p.vindob. a" in meta_blob) and r_script not in ("arabic",):
        flags.append(f"SCRIPT_MISMATCH(cat=arabic,pred={r_name})")
    elif ("griech" in meta_blob or "p.vindob. g" in meta_blob) and r_script not in ("greek",):
        flags.append(f"SCRIPT_MISMATCH(cat=greek,pred={r_name})")
    elif ("kopt" in meta_blob or "p.vindob. k" in meta_blob) and r_script not in ("coptic", "greek"):
        flags.append(f"SCRIPT_MISMATCH(cat=coptic,pred={r_name})")
    elif ("hebr" in meta_blob) and r_script not in ("hebrew",):
        flags.append(f"SCRIPT_MISMATCH(cat=hebrew,pred={r_name})")
    elif ("pers" in meta_blob or "osman" in meta_blob or "türk" in meta_blob) and r_script not in ("arabic",):
        flags.append(f"SCRIPT_MISMATCH(cat=pers_ott,pred={r_name})")

    # Check short garble token fraction on preview lines
    prev = " ".join(pm.get("preview") or [])
    toks = [t for t in prev.split() if t]
    if len(toks) >= 8:
        short_frac = sum(1 for t in toks if len(t) <= 2) / len(toks)
        if short_frac >= 0.50:
            flags.append(f"FRAGMENTED_TOKENS({short_frac:.0%})")
    return flags


def run_round(round_num: int, *, seed: int, count: int = 8) -> dict[str, Any]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    r_scan_dir = SCAN_ROOT / f"round{round_num}"
    r_scan_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + round_num * 997)

    round_meta: dict[int, tuple[str, str]] = {
        1: ("Round 1: ÖNB & WBR Ordinary / Lesser-Known People's Correspondence", "18th-20th c. everyday letters, diaries & petitions (strictly non-famous)"),
        2: ("Round 2: ÖNB & Habsburg Codices, Charters, Cookbooks & Medical Recipes", "12th-18th c. anonymous scribes, Latin/German codices, Jesuit diaries, recipes"),
        3: ("Round 3: ÖNB Papyrussammlung & Oriental / Non-Latin Manuscripts", "Arabic, Greek & Coptic Vienna papyri + Arabic/Persian/Ottoman/Hebrew/Greek MSS"),
        4: ("Round 4: Tricky Everyday Hands — Postcards, Feldpost, Ledgers & Minor Artists", "Handwritten postcards, Feldpost, financial/account notes & lesser-known painters/architects"),
    }
    r_title, r_desc = round_meta[round_num]
    print(f"\n================ {r_title} ================", flush=True)

    docs: list[dict[str, Any]] = []
    if round_num == 1:
        # Everyday Austrian/Central European surnames + ordinary letters from ÖNB + WBR
        onb_q = [
            ("onb_autog_brief", "alma.all_for_ui=Autograph AND alma.all_for_ui=Brief AND alma.all_for_ui=rep"),
            ("onb_brief_lehrer", "alma.all_for_ui=Brief AND (alma.all_for_ui=Lehrer OR alma.all_for_ui=Arzt OR alma.all_for_ui=Pfarrer OR alma.all_for_ui=Professor) AND alma.all_for_ui=rep"),
            ("onb_brief_surnames", "alma.all_for_ui=Brief AND (alma.all_for_ui=Gruber OR alma.all_for_ui=Bauer OR alma.all_for_ui=Huber OR alma.all_for_ui=Mayer OR alma.all_for_ui=Schmidt OR alma.all_for_ui=Steiner OR alma.all_for_ui=Fischer OR alma.all_for_ui=Wolf) AND alma.all_for_ui=rep"),
            ("onb_nachlass_brief", "alma.all_for_ui=Nachlass AND alma.all_for_ui=Brief AND alma.all_for_ui=rep"),
        ]
        docs.extend(_sample_onb_query_pool(onb_q, need=min(5, count), out_dir=r_scan_dir, rng=rng))
        # Supplement with non-famous Wienbibliothek correspondence
        if len(docs) < count:
            wbr_pool = _fetch_wbr_nonfamous_pool(
                rng,
                target_n=10,
                query_terms=("Gruber", "Huber", "Bauer", "Steiner", "Fischer", "Berger", "Novak", "Fuchs"),
            )
            rng.shuffle(wbr_pool)
            for entry in wbr_pool:
                if len(docs) >= count:
                    break
                d = _download_wbr_candidate(entry, out_dir=r_scan_dir, rng=rng)
                if d:
                    d["query_tag"] = "wbr_nonfamous_corr"
                    docs.append(d)
                    print(f"  [SAMPLE {len(docs)}/{count}] {d['doc_id']} | {d['author'][:26]} | {d['title'][:58]}", flush=True)

    elif round_num == 2:
        onb_q = [
            ("onb_cod_han", "alma.local_field_970=HAN AND alma.all_for_ui=Cod. AND alma.all_for_ui=rep"),
            ("onb_tagebuch", "alma.all_for_ui=Tagebuch AND alma.all_for_ui=Handschrift AND alma.all_for_ui=rep"),
            ("onb_rezept_koch", "(alma.all_for_ui=Kochbuch OR alma.all_for_ui=Arzneibuch OR alma.all_for_ui=Rezeptbuch OR alma.all_for_ui=Collectio) AND alma.all_for_ui=rep"),
            ("onb_chronik_prot", "(alma.all_for_ui=Chronik OR alma.all_for_ui=Protokoll OR alma.all_for_ui=Urbar OR alma.all_for_ui=Stammbuch) AND alma.all_for_ui=Handschrift AND alma.all_for_ui=rep"),
            ("onb_han_latein", "alma.all_for_ui=Handschrift AND (alma.all_for_ui=Diarium OR alma.all_for_ui=Sermones OR alma.all_for_ui=Tractatus OR alma.all_for_ui=Epistolae) AND alma.all_for_ui=rep"),
        ]
        docs.extend(_sample_onb_query_pool(onb_q, need=count, out_dir=r_scan_dir, rng=rng))

    elif round_num == 3:
        onb_q = [
            ("onb_pap_arabic", "alma.all_for_ui=P.Vindob AND alma.all_for_ui=arabisch AND alma.all_for_ui=rep"),
            ("onb_pap_greek", "alma.all_for_ui=P.Vindob AND alma.all_for_ui=griechisch AND alma.all_for_ui=rep"),
            ("onb_pap_coptic", "alma.all_for_ui=P.Vindob AND alma.all_for_ui=koptisch AND alma.all_for_ui=rep"),
            ("onb_cod_oriental", "(alma.all_for_ui=Cod. AND (alma.all_for_ui=arabisch OR alma.all_for_ui=persisch OR alma.all_for_ui=türkisch OR alma.all_for_ui=osmanisch)) AND alma.all_for_ui=rep"),
            ("onb_cod_hebrew_syr", "(alma.all_for_ui=Handschrift AND (alma.all_for_ui=hebräisch OR alma.all_for_ui=syrisch OR alma.all_for_ui=griechisch OR alma.all_for_ui=armenisch)) AND alma.all_for_ui=rep"),
        ]
        docs.extend(_sample_onb_query_pool(onb_q, need=count, out_dir=r_scan_dir, rng=rng, require_title_not_music=False))

    elif round_num == 4:
        # Handwritten postcards / Feldpost (verso message sides!) + minor artists / architects + WBR postcards/receipts
        onb_q = [
            ("onb_feldpost", "alma.all_for_ui=Feldpostkarte AND alma.all_for_ui=rep"),
            ("onb_korr_karte", "alma.all_for_ui=Korrespondenzkarte AND alma.all_for_ui=rep"),
            ("onb_postkarte_hs", "alma.all_for_ui=Postkarte AND alma.all_for_ui=Handschrift AND alma.all_for_ui=rep"),
            ("onb_minor_artist", "alma.all_for_ui=Brief AND (alma.all_for_ui=Maler OR alma.all_for_ui=Bildhauer OR alma.all_for_ui=Architekt OR alma.all_for_ui=Kupferstecher) AND alma.all_for_ui=rep"),
            ("onb_rechnung_notiz", "(alma.all_for_ui=Rechnung OR alma.all_for_ui=Quittung OR alma.all_for_ui=Notizbuch OR alma.all_for_ui=Skizzenbuch) AND alma.all_for_ui=Handschrift AND alma.all_for_ui=rep"),
        ]
        docs.extend(
            _sample_onb_query_pool(
                onb_q,
                need=min(5, count),
                out_dir=r_scan_dir,
                rng=rng,
                prefer_verso=True,
                allow_photo_card=True,
            )
        )
        if len(docs) < count:
            wbr_pool = _fetch_wbr_nonfamous_pool(
                rng,
                target_n=10,
                query_terms=("Korrespondenzkarte", "Ansichtskarte", "Postkarte", "Quittung", "Maler", "Architekt"),
            )
            rng.shuffle(wbr_pool)
            for entry in wbr_pool:
                if len(docs) >= count:
                    break
                d = _download_wbr_candidate(entry, out_dir=r_scan_dir, rng=rng)
                if d:
                    d["query_tag"] = "wbr_tricky_card_or_artist"
                    docs.append(d)
                    print(f"  [SAMPLE {len(docs)}/{count}] {d['doc_id']} | {d['author'][:26]} | {d['title'][:58]}", flush=True)

    print(f"[Round {round_num}] Sampled {len(docs)} unseen archival documents. Running Router v2 + Stage-0 + RTX 5060 Ti OCR...", flush=True)

    router = load_best_router(default_router_model_dir(), prefer_cnn=True)
    ocr_jobs = []
    for doc in docs:
        img_p = Path(doc["image_path"])
        bgr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
        stage0 = probe_stage0_damage_for_image(str(img_p))
        r_res = router.route_image(bgr)
        route = str(r_res.get("recommended_route") or "german_kurrent")
        primary, extras = _select_models_for_doc(route, doc)
        doc["stage0"] = {
            "is_likely_blank": stage0.get("is_likely_blank"),
            "needs_contrast_rescue": stage0.get("needs_contrast_rescue"),
            "bleed_through_score": stage0.get("bleed_through_score"),
            "damage_score": stage0.get("damage_score"),
            "recommended_preprocess": stage0.get("recommended_preprocess"),
        }
        doc["router"] = {
            "recommended_route": route,
            "confidence": round(float(r_res.get("confidence") or 0.0), 4),
            "top3": [(t["route"], round(float(t["prob"]), 3)) for t in (r_res.get("top_routes") or [])[:3]],
            "primary_model": primary,
            "compare_models": extras,
        }
        ocr_jobs.append({"doc_id": doc["doc_id"], "image_path": str(img_p), "models": [primary] + extras})

    ocr_results = _run_wsl_batch_ocr(ocr_jobs) if ocr_jobs else {}

    for doc in docs:
        did = doc["doc_id"]
        ores = ocr_results.get(did) or {}
        primary = doc["router"]["primary_model"]
        doc["ocr"] = ores
        doc["flags"] = _diagnose_flags(doc, doc["router"], ores, primary)

    payload = {
        "round": round_num,
        "title": r_title,
        "description": r_desc,
        "seed": seed,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_docs": len(docs),
        "docs": docs,
    }
    json_path = OUT_ROOT / f"round{round_num}_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write concise Markdown scorecard for this round
    md_lines = [
        f"# {r_title}",
        "",
        f"> {r_desc} | Seed `{seed}` | `{len(docs)}` unseen archival folios evaluated on RTX 5060 Ti CUDA (`blla_wave7_commercial` + `blla_wave9_commercial` probe).",
        "",
        "| Doc ID | Source | Author / Scribe | Title | Route (Conf) | Lines W7/W9 | Primary Model (Conf) | Best Alt (Conf) | Issue Flags |",
        "|---|---|---|---|---|---:|---|---|---|",
    ]
    for doc in docs:
        r = doc["router"]
        o = doc["ocr"]
        pm = (o.get("models") or {}).get(r["primary_model"]) or {}
        p_str = f"`{r['primary_model']}` (**{pm.get('mean_conf', 0):.3f}**)" if pm.get("ok") else f"`{r['primary_model']}` (ERR)"
        # Find best alternative
        best_alt = "-"
        best_c = -1.0
        for pid, mv in (o.get("models") or {}).items():
            if pid == r["primary_model"] or not mv.get("ok"):
                continue
            c = float(mv.get("mean_conf") or 0.0)
            if c > best_c:
                best_c = c
                best_alt = f"`{pid}` ({c:.3f})"
        flags_str = ", ".join(doc["flags"]) if doc["flags"] else "OK"
        md_lines.append(
            f"| `{doc['doc_id']}` | {doc['source']} | {doc['author'][:24]} | {doc['title'][:46]} | "
            f"`{r['recommended_route']}` ({r['confidence']:.2f}) | {o.get('n_lines_w7',0)}/{o.get('n_lines_w9',0)} | "
            f"{p_str} | {best_alt} | {flags_str} |"
        )
    md_lines.append("")
    md_lines.append("## Transcript Previews & Worst Low-Confidence Lines")
    for doc in docs:
        r = doc["router"]
        o = doc["ocr"]
        pm = (o.get("models") or {}).get(r["primary_model"]) or {}
        md_lines.append(f"\n### `{doc['doc_id']}` — {doc['author']} | {doc['title'][:80]}")
        md_lines.append(f"- **Manifest:** {doc['manifest_url']} (canvas `{doc['canvas_idx']}/{doc['total_canvases']}`) · **Route:** `{r['recommended_route']}` (`{r['confidence']:.2f}`, top3={r['top3']})")
        md_lines.append(f"- **Flags:** `{', '.join(doc['flags']) if doc['flags'] else 'NONE'}` · **Stage-0:** `{doc['stage0']}`")
        if pm.get("preview"):
            md_lines.append("- **Primary Preview:** `" + " / ".join(pm["preview"][:4])[:280] + "`")
        if pm.get("worst_lines"):
            wstr = " ; ".join(f"[{w['conf']:.2f}] {w['text'][:65]}" for w in pm["worst_lines"][:3])
            md_lines.append(f"- **Worst Lines:** `{wstr}`")

    md_path = OUT_ROOT / f"round{round_num}_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Round {round_num} DONE] Saved {md_path}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="4-Round ÖNB/WBR Non-Famous Archival Random Sampling & Failure Triage")
    ap.add_argument("--round", required=True, help="1, 2, 3, 4, or all")
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--count", type=int, default=8)
    args = ap.parse_args()

    rounds = [1, 2, 3, 4] if args.round.lower() == "all" else [int(args.round)]
    for rn in rounds:
        run_round(rn, seed=args.seed, count=args.count)


if __name__ == "__main__":
    main()
