"""Rounds 5-8 Random Archival Sampling with Live Stage-0 Hygiene & Stage-2 Router Rescue.

Evaluates 4 brand-new unseen sampling rounds (8 docs each = 32 docs) using the upgraded
Rediscover Stage-0 + Stage-2 pipeline on RTX 5060 Ti CUDA:
  - Stage-0 Color-Calibration Target auto-skip (`detect_archival_color_calibration_target`)
  - Stage-0 Mounted Papyrus Isolation + White Museum-Tag Masking (`isolate_mounted_papyrus_and_mask_tags`)
  - Stage-0 Oversized Display-Hand Downscaling (`normalize_oversized_display_hand`)
  - Stage-0 Multi-Orientation & 90-deg Rotation Probing (`detect_sparse_docket_rotation` + `segment_orientation_layers`)
  - Stage-2 Low-Conf (`< 0.50`) Multilingual Script Rescue & Close-Margin (`< 0.12`) Top-2 Tie-Breaker LIVE on RTX 5060 Ti!

Rounds:
  5: Cramped & Multi-Orientation Postcards (Ansichtskarten, Korrespondenzkarten, Feldpost — WBR + ÖNB)
  6: Modern 20th-Century Handwriting (1920s-1980s everyday letters, diaries, notebooks, ballpoint/pencil — WBR + ÖNB)
  7: Fresh Unpublished ÖNB Papyrussammlung (P.Vindob. Arabic, Coptic & Greek) WITH Stage-0 Papyrus Tag Masker LIVE!
  8: Diverse Provincial Austrian / Habsburg Everyday Hands (Receipts, Petitions, Multilingual Crownland Letters & Minor Artists)

Usage:
  .venv/Scripts/python.exe scripts/run_onb_rounds5_8_sampling.py --round 5 --seed 20261229 --count 8
  .venv/Scripts/python.exe scripts/run_onb_rounds5_8_sampling.py --round all --seed 20261229 --count 8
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
from rediscover.ocr.layout import (
    detect_archival_color_calibration_target,
    detect_sparse_docket_rotation,
    isolate_mounted_papyrus_and_mask_tags,
    normalize_oversized_display_hand,
    segment_orientation_layers,
)
from rediscover.ocr.script_router import (
    ROUTER_ROUTES,
    default_router_model_dir,
    detect_dominant_unicode_script,
    extract_page_line_strips,
    load_best_router,
    tiebreak_route_with_kraken,
)

# Reuse ÖNB/WBR helpers & blocklist from Rounds 1-4
sys.path.insert(0, str(ROOT / "scripts"))
import run_onb_4round_random_sampling as base_s

OUT_ROOT = ROOT / "data/eval/onb_rounds5_8_sampling_20261227"
SCAN_ROOT = ROOT / "data/scans/onb_rounds5_8_sampling_20261227"


def _load_all_prior_seen_ids() -> set[str]:
    seen = set(base_s.SEEN_IDS)
    for p in (ROOT / "data/eval/onb_4round_sampling_20261227").glob("round*_results.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            for doc in d.get("docs") or []:
                if doc.get("rep_id"):
                    seen.add(str(doc["rep_id"]))
        except Exception:
            pass
    for p in OUT_ROOT.glob("round*_results.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            for doc in d.get("docs") or []:
                if doc.get("rep_id"):
                    seen.add(str(doc["rep_id"]))
        except Exception:
            pass
    return seen


def _fetch_wbr_filtered_pool(
    rng: random.Random,
    *,
    need: int,
    out_dir: Path,
    title_keywords: tuple[str, ...] = (),
    year_range: tuple[int, int] | None = None,
    prefer_verso: bool = False,
) -> list[dict[str, Any]]:
    """Sample unseen, non-famous Wienbibliothek im Rathaus items matching optional postcard/year filters."""
    windows = [
        ("2025-07-01", "2025-12-31"),
        ("2025-01-01", "2025-06-30"),
        ("2024-07-01", "2024-12-31"),
        ("2024-01-01", "2024-06-30"),
        ("2023-07-01", "2023-12-31"),
        ("2023-01-01", "2023-06-30"),
        ("2022-01-01", "2022-12-31"),
        ("2021-01-01", "2021-12-31"),
        ("2020-01-01", "2020-12-31"),
        ("2019-01-01", "2019-12-31"),
        ("2018-01-01", "2018-12-31"),
    ]
    rng.shuffle(windows)
    oai_ns = {"o": "http://www.openarchives.org/OAI/2.0/", "dc": "http://purl.org/dc/elements/1.1/"}
    picked: list[dict[str, Any]] = []
    cal_skipped = 0

    for w_from, w_until in windows:
        if len(picked) >= need:
            break
        u = (
            "https://www.digital.wienbibliothek.at/wbrobv02/oai/?verb=ListRecords&metadataPrefix=oai_dc&set=wbrobv02"
            f"&from={w_from}&until={w_until}"
        )
        try:
            root = ET.fromstring(base_s._http_get(u, timeout=18))
        except Exception:
            continue
        recs = root.findall(".//o:record", namespaces=oai_ns)
        rng.shuffle(recs)
        for rec in recs:
            if len(picked) >= need:
                break
            oai_id = rec.findtext(".//o:header/o:identifier", namespaces=oai_ns) or ""
            m = re.search(r":(\d+)$", oai_id.strip())
            if not m:
                continue
            wid = m.group(1)
            if wid in base_s.SEEN_IDS:
                continue
            title = rec.findtext(".//dc:title", namespaces=oai_ns) or ""
            creator = rec.findtext(".//dc:creator", namespaces=oai_ns) or "(anonymous / WBR)"
            date_s = " ".join(e.text or "" for e in rec.findall(".//dc:date", namespaces=oai_ns))
            desc = " ".join(e.text or "" for e in rec.findall(".//dc:description", namespaces=oai_ns))
            blob = f"{creator} {title} {desc} {date_s}"
            if base_s._is_famous(blob):
                continue
            if title_keywords:
                bl = blob.lower()
                if not any(kw in bl for kw in title_keywords):
                    continue
            if year_range is not None:
                yrs = [int(y) for y in re.findall(r"\b(1[789]\d\d|20[012]\d)\b", date_s + " " + title)]
                if not yrs or not any(year_range[0] <= y <= year_range[1] for y in yrs):
                    continue
            mf_url = f"https://www.digital.wienbibliothek.at/wbrobv02/i3f/v20/{wid}/manifest"
            try:
                mf = json.loads(base_s._http_get(mf_url, timeout=12).decode("utf-8"))
            except Exception:
                continue
            canvases = ((mf.get("sequences") or [{}])[0]).get("canvases") or []
            if not canvases:
                continue
            n = len(canvases)
            cands = [1, 0] if (prefer_verso and n >= 2) else ([0] if n == 1 else [1, 2, 0] if n >= 3 else [0, 1])
            for cidx in cands[:3]:
                if cidx >= n:
                    continue
                img_url = base_s._extract_iiif_v2_image(canvases[cidx], width=1800)
                if not img_url:
                    continue
                try:
                    raw = base_s._http_get(img_url, timeout=20)
                except Exception:
                    continue
                bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                if detect_archival_color_calibration_target(bgr).get("is_calibration_target"):
                    cal_skipped += 1
                    continue
                ok, tstats = base_s._score_textiness(bgr)
                if not ok:
                    continue
                safe_id = f"wbr_{wid}_c{cidx:04d}"
                out_p = out_dir / f"{safe_id}.jpg"
                out_p.write_bytes(raw)
                base_s.SEEN_IDS.add(wid)
                doc = {
                    "doc_id": safe_id,
                    "source": "WBR",
                    "manifest_url": mf_url,
                    "image_url": img_url,
                    "rep_id": wid,
                    "canvas_idx": cidx,
                    "total_canvases": n,
                    "rights": str(mf.get("license") or ""),
                    "author": creator[:45],
                    "title": title or str(mf.get("label") or ""),
                    "date": date_s[:30],
                    "lang_code": "ger",
                    "notes": desc[:240],
                    "image_path": str(out_p),
                    "image_shape": [int(bgr.shape[1]), int(bgr.shape[0])],
                    "textiness": tstats,
                    "cal_targets_skipped": cal_skipped,
                }
                picked.append(doc)
                print(f"  [SAMPLE WBR {len(picked)}/{need}] {safe_id} | {doc['author'][:24]} | {doc['date'][:10]} | {doc['title'][:50]}", flush=True)
                break
        time.sleep(0.15)
    return picked


def _sample_onb_clean(
    queries: list[tuple[str, str]],
    *,
    need: int,
    out_dir: Path,
    rng: random.Random,
    prefer_verso: bool = False,
    allow_photo_card: bool = False,
    year_range: tuple[int, int] | None = None,
    require_title_not_music: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Sample unseen ÖNB items while automatically rejecting Kodak/Imago calibration color charts."""
    picked: list[dict[str, Any]] = []
    cal_skipped = 0
    q_list = list(queries)
    rng.shuffle(q_list)
    music_ban = ("partitur", "symphonie", "sonate", "klavier", "gesang", "orchester", "oper", "lied für", "quartett", "streich", "orgel", "messe in", "konzert für")

    for qtag, query in q_list:
        if len(picked) >= need:
            break
        try:
            total, _ = base_s._sru_fetch(query, start=1, max_records=1)
        except Exception:
            continue
        if total <= 0:
            continue
        max_start = max(1, min(total, 1500) - 18)
        offsets = sorted({1} | {rng.randint(1, max_start) for _ in range(4)})
        rng.shuffle(offsets)
        per_q = max(2, (need // max(1, len(q_list))) + 2)
        got = 0
        for off in offsets:
            if len(picked) >= need or got >= per_q:
                break
            try:
                _, rows = base_s._sru_fetch(query, start=off, max_records=18)
            except Exception:
                continue
            rng.shuffle(rows)
            for row in rows:
                if len(picked) >= need or got >= per_q:
                    break
                if require_title_not_music and any(mb in row["title"].lower() for mb in music_ban):
                    continue
                if year_range is not None:
                    yrs = [int(y) for y in re.findall(r"\b(1[789]\d\d|20[012]\d)\b", f"{row['date']} {row['title']} {row['notes']}")]
                    if not yrs or not any(year_range[0] <= y <= year_range[1] for y in yrs):
                        continue
                doc = base_s._fetch_onb_candidate_image(
                    row, out_dir=out_dir, rng=rng, prefer_verso=prefer_verso, allow_photo_card=allow_photo_card
                )
                if doc is None:
                    continue
                # Stage-0 Calibration Target Auto-Skip Gate!
                bgr = cv2.imdecode(np.fromfile(doc["image_path"], dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None and detect_archival_color_calibration_target(bgr).get("is_calibration_target"):
                    cal_skipped += 1
                    print(f"  [SKIP CAL-TARGET] {doc['doc_id']} ({doc['title'][:45]})", flush=True)
                    Path(doc["image_path"]).unlink(missing_ok=True)
                    continue
                doc["query_tag"] = qtag
                picked.append(doc)
                got += 1
                print(f"  [SAMPLE ONB {len(picked)}/{need}] {doc['doc_id']} | {doc['author'][:24]} | {doc['date'][:10]} | {doc['title'][:50]}", flush=True)
    return picked, cal_skipped


def _run_stage2_multilingual_probe_batch(probe_items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Run a fast batched `ppocrv6_multilingual` probe on RTX 5060 Ti CUDA for Stage-2 `<0.50` script rescue!"""
    if not probe_items:
        return {}
    py = r"""
import json, os, sys, unicodedata
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import torch
from PIL import Image
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

items = json.loads(sys.stdin.read())
use_gpu = torch.cuda.is_available()
seg_m = vgsl.TorchVGSLModel.load_model(os.path.expanduser("~/kraken-models/blla_wave7_commercial.mlmodel"))
net = load_models(os.path.expanduser("~/kraken-models/pp-ocrv6-medium.safetensors"), tasks=["recognition"])[0]
net.prepare_for_inference(RecognitionInferenceConfig(
    accelerator="gpu" if use_gpu else "cpu",
    device=1 if use_gpu else "auto",
    precision="32-true",
    num_threads=4,
    num_line_workers=0,
    batch_size=16,
    bidi_reordering="L",
))
out = {}
for it in items:
    try:
        im = Image.open(it["img"]).convert("RGB")
        seg = blla.segment(im, model=seg_m, device="cuda:0" if use_gpu else "cpu")
        txts, confs = [], []
        for r in net.predict(im, seg):
            t = unicodedata.normalize("NFC", (r.prediction or "").strip())
            if t:
                txts.append(t)
                confs.append(sum(r.confidences)/len(r.confidences) if r.confidences else 0.0)
        out[it["doc_id"]] = {
            "ok": True,
            "text": " ".join(txts[:6]),
            "confidence": round(sum(confs)/len(confs), 4) if confs else 0.0,
            "n_lines": len(txts),
        }
    except Exception as exc:
        out[it["doc_id"]] = {"ok": False, "error": str(exc)[:200]}
print("__PROBE_JSON__" + json.dumps(out, ensure_ascii=False))
"""
    tmp = OUT_ROOT / "_batch_stage2_probe.py"
    tmp.write_text(py.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    res = subprocess.run(
        ["wsl", "-e", "/home/frohrweck/kraken-cuda-venv/bin/python", base_s.win_to_wsl(tmp)],
        input=json.dumps(probe_items).encode("utf-8"),
        capture_output=True,
        timeout=300,
    )
    out_s = res.stdout.decode("utf-8", errors="replace")
    if res.returncode != 0 or "__PROBE_JSON__" not in out_s:
        return {}
    return json.loads(out_s.split("__PROBE_JSON__", 1)[1].strip())


def run_round(round_num: int, *, seed: int, count: int = 8) -> dict[str, Any]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    r_scan_dir = SCAN_ROOT / f"round{round_num}"
    r_scan_dir.mkdir(parents=True, exist_ok=True)
    base_s.SEEN_IDS = _load_all_prior_seen_ids()
    rng = random.Random(seed + round_num * 1301)

    meta_map = {
        5: ("Round 5: Cramped & Multi-Orientation Postcards (WBR + ÖNB)", "Ansichtskarten, Korrespondenzkarten & Feldpostkarten — cramped hands, side margins, cancellations"),
        6: ("Round 6: Modern 20th-Century Handwriting (1920s-1980s)", "Non-famous everyday 20c letters, notes & diaries (fountain pen, ballpoint, pencil, mixed typed)"),
        7: ("Round 7: Unpublished ÖNB Papyrussammlung WITH Stage-0 Papyrus Tag Masker LIVE", "Fresh P.Vindob. Arabic, Coptic & Greek papyri verifying Stage-0 tag masking & luminance lift"),
        8: ("Round 8: Provincial Austrian / Habsburg Everyday Hands & Multilingual Mix", "Receipts, petitions, protocols, multilingual Crownland correspondence & 1-2 minor artists"),
    }
    r_title, r_desc = meta_map[round_num]
    print(f"\n================ {r_title} ================", flush=True)

    docs: list[dict[str, Any]] = []
    cal_skipped = 0

    if round_num == 5:
        # 5 WBR postcards + 3 ÖNB postcards/Feldpost
        docs.extend(
            _fetch_wbr_filtered_pool(
                rng,
                need=min(5, count),
                out_dir=r_scan_dir,
                title_keywords=("postkarte", "ansichtskarte", "korrespondenzkarte", "feldpost", "karte"),
                prefer_verso=True,
            )
        )
        if len(docs) < count:
            onb_q = [
                ("onb_korr_karte", "alma.all_for_ui=Korrespondenzkarte AND alma.all_for_ui=rep"),
                ("onb_feldpost", "alma.all_for_ui=Feldpostkarte AND alma.all_for_ui=rep"),
                ("onb_ansichtskarte", "alma.all_for_ui=Ansichtskarte AND alma.all_for_ui=rep"),
                ("onb_postkarte_brief", "alma.all_for_ui=Postkarte AND alma.all_for_ui=Brief AND alma.all_for_ui=rep"),
            ]
            od, cs = _sample_onb_clean(onb_q, need=count - len(docs), out_dir=r_scan_dir, rng=rng, prefer_verso=True, allow_photo_card=True)
            docs.extend(od)
            cal_skipped += cs

    elif round_num == 6:
        # Modern 20th-c handwriting (1920..1985) from WBR + ÖNB
        docs.extend(
            _fetch_wbr_filtered_pool(
                rng,
                need=min(5, count),
                out_dir=r_scan_dir,
                year_range=(1920, 1988),
                prefer_verso=False,
            )
        )
        if len(docs) < count:
            onb_q = [
                ("onb_mod_brief_20c", "alma.all_for_ui=Korrespondenz AND alma.all_for_ui=rep"),
                ("onb_mod_autog_brief", "alma.all_for_ui=Autograph AND alma.all_for_ui=Brief AND alma.all_for_ui=rep"),
                ("onb_mod_tagebuch", "alma.all_for_ui=Tagebuch AND alma.all_for_ui=rep"),
            ]
            od, cs = _sample_onb_clean(onb_q, need=count - len(docs), out_dir=r_scan_dir, rng=rng, year_range=(1918, 1985))
            docs.extend(od)
            cal_skipped += cs

    elif round_num == 7:
        onb_q = [
            ("onb_pap_arab", "alma.all_for_ui=P.Vindob AND alma.all_for_ui=arabisch AND alma.all_for_ui=rep"),
            ("onb_pap_copt", "alma.all_for_ui=P.Vindob AND alma.all_for_ui=koptisch AND alma.all_for_ui=rep"),
            ("onb_pap_grk", "alma.all_for_ui=P.Vindob AND alma.all_for_ui=griechisch AND alma.all_for_ui=rep"),
        ]
        od, cs = _sample_onb_clean(onb_q, need=count, out_dir=r_scan_dir, rng=rng, require_title_not_music=False)
        docs.extend(od)
        cal_skipped += cs

    elif round_num == 8:
        # Diverse provincial Austrian / Habsburg everyday docs: petitions, receipts, multilingual letters, minor artists
        onb_q = [
            ("onb_gesuch_prot", "(alma.all_for_ui=Gesuch OR alma.all_for_ui=Protokoll OR alma.all_for_ui=Quittung OR alma.all_for_ui=Rechnung) AND alma.all_for_ui=rep"),
            ("onb_habsburg_multilang", "(alma.all_for_ui=tschechisch OR alma.all_for_ui=ungarisch OR alma.all_for_ui=italienisch OR alma.all_for_ui=polnisch) AND alma.all_for_ui=Brief AND alma.all_for_ui=rep"),
            ("onb_minor_artist", "alma.all_for_ui=Brief AND (alma.all_for_ui=Maler OR alma.all_for_ui=Architekt OR alma.all_for_ui=Bildhauer) AND alma.all_for_ui=rep"),
            ("onb_cod_misc", "alma.local_field_970=HAN AND (alma.all_for_ui=Cod. OR alma.all_for_ui=Rezeptbuch OR alma.all_for_ui=Urbar) AND alma.all_for_ui=rep"),
        ]
        od, cs = _sample_onb_clean(onb_q, need=min(5, count), out_dir=r_scan_dir, rng=rng)
        docs.extend(od)
        cal_skipped += cs
        if len(docs) < count:
            docs.extend(
                _fetch_wbr_filtered_pool(
                    rng,
                    need=count - len(docs),
                    out_dir=r_scan_dir,
                    year_range=(1800, 1918),
                )
            )

    print(f"[Round {round_num}] Sampled {len(docs)} unseen docs (cal_targets_skipped={cal_skipped}). Running Stage-0 hygiene + Router v2 + Stage-2 rescue...", flush=True)

    # 1. Stage-0 Hygiene (Papyrus Isolation + Oversized Display Downscale + Multi-Orientation Probe) + Visual Router v2
    router = load_best_router(default_router_model_dir(), prefer_cnn=True)
    prep_dir = r_scan_dir / "stage0_prepped"
    prep_dir.mkdir(parents=True, exist_ok=True)
    need_stage2_probe = []

    for doc in docs:
        orig_p = Path(doc["image_path"])
        bgr = cv2.imdecode(np.fromfile(str(orig_p), dtype=np.uint8), cv2.IMREAD_COLOR)
        pap_im, pap_m = isolate_mounted_papyrus_and_mask_tags(bgr)
        work = pap_im if pap_m.get("applied") else bgr
        disp_im, disp_m = normalize_oversized_display_hand(work)
        final_bgr = disp_im if disp_m.get("applied") else work

        rot_m = detect_sparse_docket_rotation(final_bgr)
        # Fast multi-orientation check on postcards & correspondence
        multi_orient = False
        orient_layers = 1
        try:
            _, _, l_meta = segment_orientation_layers(final_bgr)
            orient_layers = int(len(l_meta.get("layers") or [])) if isinstance(l_meta, dict) else 1
            multi_orient = orient_layers >= 2
        except Exception:
            pass

        if pap_m.get("applied") or disp_m.get("applied"):
            eff_p = prep_dir / f"prep_{orig_p.name}"
            cv2.imwrite(str(eff_p), final_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            doc["effective_image_path"] = str(eff_p)
        else:
            doc["effective_image_path"] = str(orig_p)

        doc["stage0_hygiene"] = {
            "papyrus_isolated": bool(pap_m.get("applied")),
            "museum_tag_masked": bool(pap_m.get("has_museum_tag_masked")),
            "oversized_scaled": bool(disp_m.get("applied")),
            "scale": disp_m.get("scale", 1.0),
            "is_rotated_90": bool(rot_m.get("is_rotated_90")),
            "v_h_var_ratio": rot_m.get("v_h_var_ratio", 0.0),
            "multi_orient": multi_orient,
            "orient_layers": orient_layers,
        }

        r_res = router.route_image(final_bgr)
        doc["_raw_route_res"] = r_res
        doc["router_raw"] = {
            "recommended_route": str(r_res.get("recommended_route") or ""),
            "confidence": round(float(r_res.get("confidence") or 0.0), 4),
            "top3": [(t["route"], round(float(t["prob"]), 3)) for t in (r_res.get("top_routes") or [])[:3]],
        }
        # Queue Stage-2 multilingual probe when visual router confidence < 0.50!
        if float(r_res.get("confidence") or 0.0) < 0.50:
            need_stage2_probe.append({"doc_id": doc["doc_id"], "img": base_s.win_to_wsl(Path(doc["effective_image_path"]))})

    # 2. Run Stage-2 `<0.50` Multilingual Script Rescue LIVE in one GPU batch!
    probe_map = _run_stage2_multilingual_probe_batch(need_stage2_probe)
    ocr_jobs = []
    for doc in docs:
        r_res = dict(doc.pop("_raw_route_res"))
        did = doc["doc_id"]
        tb_info = {"triggered": False, "flipped": False, "reason": "confident_top1"}
        if did in probe_map and probe_map[did].get("ok"):
            # Feed the live RTX 5060 Ti multilingual probe straight into our production tiebreak_route_with_kraken!
            eff_bgr = cv2.imdecode(np.fromfile(doc["effective_image_path"], dtype=np.uint8), cv2.IMREAD_COLOR)
            strips, _ = extract_page_line_strips(eff_bgr, max_strips=4)
            if not strips:
                strips = [{"image": eff_bgr[: min(128, eff_bgr.shape[0]), : min(512, eff_bgr.shape[1])], "energy": 1.0}]
            pm = probe_map[did]
            rescued = tiebreak_route_with_kraken(
                r_res,
                strips,
                conf_threshold=0.78,
                close_margin_threshold=0.12,
                multilingual_probe_threshold=0.50,
                enable_multilingual_rescue=True,
                multilingual_scorer=lambda _im, _pm=pm: _pm,
                line_scorer=lambda _im, _rn: {"ok": False},  # script-rescue pass only here; full compare runs below
            )
            r_res = rescued
            tb_info = rescued.get("tiebreaker") or tb_info

        route = str(r_res.get("recommended_route") or "german_kurrent")
        primary, extras = base_s._select_models_for_doc(route, doc)
        # If Round 7 Coptic/Greek papyrus, also include coptic_commercial_ft or greek_papyrus_commercial_ppocrv6_ft for diagnostic comparison!
        tl = doc["title"].lower()
        if "p.vindob. k" in tl and "coptic_commercial_ft" not in ([primary] + extras):
            extras = (["coptic_commercial_ft"] + extras)[:3]
        elif "p.vindob. g" in tl and "greek_papyrus_commercial_ppocrv6_ft" not in ([primary] + extras):
            extras = (["greek_papyrus_commercial_ppocrv6_ft"] + extras)[:3]
        elif "p.vindob. a" in tl and "arabic_naskh_ppocrv6_ft_synth_v1" not in ([primary] + extras):
            extras = (["arabic_naskh_ppocrv6_ft_synth_v1"] + extras)[:3]

        doc["router"] = {
            "recommended_route": route,
            "confidence": round(float(r_res.get("confidence") or 0.0), 4),
            "top3": [(t["route"], round(float(t["prob"]), 3)) for t in (r_res.get("top_routes") or [])[:3]],
            "primary_model": primary,
            "compare_models": extras,
            "stage2_rescue": tb_info,
        }
        ocr_jobs.append({"doc_id": did, "image_path": doc["effective_image_path"], "models": [primary] + extras})

    # 3. Run full RTX 5060 Ti + CPU batch OCR on the Stage-0-hygiened images!
    ocr_results = base_s._run_wsl_batch_ocr(ocr_jobs) if ocr_jobs else {}

    for doc in docs:
        did = doc["doc_id"]
        ores = ocr_results.get(did) or {}
        primary = doc["router"]["primary_model"]
        doc["ocr"] = ores
        flags = base_s._diagnose_flags(doc, doc["router"], ores, primary)
        # Drop spurious 'pers' substring match in German 'Personen'
        flags = [f for f in flags if not ("cat=pers_ott" in f and "pers" not in doc["title"].lower() and "osman" not in doc["title"].lower())]
        if doc["stage0_hygiene"]["papyrus_isolated"]:
            flags.insert(0, "STAGE0_PAPYRUS_ISOLATED")
        if doc["stage0_hygiene"]["oversized_scaled"]:
            flags.insert(0, f"STAGE0_SCALED({doc['stage0_hygiene']['scale']})")
        if doc["stage0_hygiene"]["is_rotated_90"]:
            flags.append(f"ROTATED_90(vh={doc['stage0_hygiene']['v_h_var_ratio']})")
        if doc["stage0_hygiene"]["multi_orient"]:
            flags.append(f"MULTI_ORIENT({doc['stage0_hygiene']['orient_layers']}L)")
        if doc["router"]["stage2_rescue"].get("flipped"):
            flags.insert(0, f"STAGE2_RESCUED({doc['router_raw']['recommended_route']}->{doc['router']['recommended_route']})")
        doc["flags"] = flags

    payload = {
        "round": round_num,
        "title": r_title,
        "description": r_desc,
        "seed": seed,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cal_targets_skipped": cal_skipped,
        "n_docs": len(docs),
        "docs": docs,
    }
    (OUT_ROOT / f"round{round_num}_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean Markdown report
    md = [
        f"# {r_title}",
        "",
        f"> {r_desc} | Seed `{seed}` | `{len(docs)}` unseen docs (`{cal_skipped}` color calibration targets auto-skipped) | Stage-0 Hygiene + Stage-2 Rescue LIVE on RTX 5060 Ti.",
        "",
        "| Doc ID | Src | Author | Date | Title | Raw→Final Route | Lines W7/W9 | Primary (Conf) | Best Alt (Conf) | Hygiene & Flags |",
        "|---|---|---|---|---|---|---:|---|---|---|",
    ]
    for doc in docs:
        rr, rf = doc["router_raw"], doc["router"]
        o = doc["ocr"]
        pm = (o.get("models") or {}).get(rf["primary_model"]) or {}
        p_str = f"`{rf['primary_model']}` (**{pm.get('mean_conf', 0):.3f}**)" if pm.get("ok") else f"`{rf['primary_model']}` (ERR)"
        best_alt, best_c = "-", -1.0
        for pid, mv in (o.get("models") or {}).items():
            if pid == rf["primary_model"] or not mv.get("ok"):
                continue
            c = float(mv.get("mean_conf") or 0.0)
            if c > best_c:
                best_c = c
                best_alt = f"`{pid}` ({c:.3f})"
        r_disp = (
            f"`{rr['recommended_route']}`({rr['confidence']:.2f})→`{rf['recommended_route']}`"
            if rr["recommended_route"] != rf["recommended_route"]
            else f"`{rf['recommended_route']}` ({rf['confidence']:.2f})"
        )
        md.append(
            f"| `{doc['doc_id']}` | {doc['source']} | {doc['author'][:22]} | {doc.get('date','')[:10]} | {doc['title'][:40]} | "
            f"{r_disp} | {o.get('n_lines_w7',0)}/{o.get('n_lines_w9',0)} | {p_str} | {best_alt} | {', '.join(doc['flags']) or 'OK'} |"
        )
    md.append("\n## Transcript Previews & Worst Low-Confidence Lines")
    for doc in docs:
        rf, o = doc["router"], doc["ocr"]
        pm = (o.get("models") or {}).get(rf["primary_model"]) or {}
        md.append(f"\n### `{doc['doc_id']}` — {doc['author']} ({doc.get('date','')}) | {doc['title'][:75]}")
        md.append(f"- **Manifest:** {doc['manifest_url']} (canvas `{doc['canvas_idx']}/{doc['total_canvases']}`) · **Stage-0 Hygiene:** `{doc['stage0_hygiene']}`")
        md.append(f"- **Flags:** `{', '.join(doc['flags']) or 'NONE'}`")
        if pm.get("preview"):
            md.append("- **Primary Preview:** `" + " / ".join(pm["preview"][:4])[:280] + "`")
        if pm.get("worst_lines"):
            wstr = " ; ".join(f"[{w['conf']:.2f}] {w['text'][:65]}" for w in pm["worst_lines"][:3])
            md.append(f"- **Worst Lines:** `{wstr}`")

    md_p = OUT_ROOT / f"round{round_num}_report.md"
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Round {round_num} DONE] Saved {md_p}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True, help="5, 6, 7, 8, or all")
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--count", type=int, default=8)
    args = ap.parse_args()
    rounds = [5, 6, 7, 8] if args.round.lower() == "all" else [int(args.round)]
    for rn in rounds:
        run_round(rn, seed=args.seed, count=args.count)


if __name__ == "__main__":
    main()
