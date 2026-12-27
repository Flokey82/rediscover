"""Full-Volume ÖNB Fuggerzeitungen Pipeline (`Cod. 8949`, 1568-1573, 1,024 Canvases).

End-to-end resumable pipeline:
  1. `download`: Politely fetches all 1,024 IIIF v3 canvases of ÖNB Cod. 8949 (`117C4837`, 1600 px),
     runs blank/flyleaf detection + Visual Script Router v5 (`ARCHIVE_ROUTE_PRIORS["fuggerzeitungen"]`).
  2. `htr`:      Runs a single warm RTX 5060 Ti 16GB CUDA worker (`blla_wave7_commercial` +
                 `german_kanzlei_commercial_ppocrv6_ft` [6.66% CER Tyrol OOD] +
                 `western_humanist_16c_ppocrv6_ft_synth_v1` [5.37% CER Latin/Italian/French])
                 streaming every page to `pages_ocr.jsonl` (~15-20 min for ~800 non-blank pages!).
  3. `triage`:   Groups consecutive pages into logical dispatches and queries local Lemonade Server
                 (`Gemma-4-26B-A4B-it-MTP-GGUF`, thinking disabled) for plain-English summaries,
                 dates, origin cities, actors, signed interactions, topics, and 1-10 discovery scores.
  4. `export`:   Produces standard `correspondence_v1` JSONL, TEI-XML `cmif.xml`, `social_graph.json`,
                 `social_graph.graphml`, `datapackage.json`, `DATA_CARD.md`, AND `DISCOVERY_DIGEST.md`!

Strict Licensing Hygiene:
  - Raw ÖNB images are cached locally for research OCR only and NEVER redistributed.
  - Exported text, English summaries, CMIF XML, and Social Graph metadata are `CC-BY-4.0`,
    `human_verified=false`, with explicit model attribution and ÖNB IIIF anchor URIs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import ssl
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.script_router import load_best_router, read_image_unicode
from rediscover.social.correspondence import (
    ARCHIVE_ROUTE_PRIORS,
    CanvasRef,
    CorrespActor,
    CorrespPlace,
    CorrespondenceRecord,
    OcrProvenance,
    SignedInteraction,
    constrain_route_by_archive_prior,
    export_correspondence_bundle,
)
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

MANIFEST_URL = "https://api.onb.ac.at/iiif/presentation/v3/manifest/117C4837"
VIEWER_BASE = "https://viewer.onb.ac.at/117C4837"
VOLUME_TAG = "Cod_8949_1568_1573"
SHELFMARK = "ÖNB Cod. 8949 (Fuggerzeitungen, Vol. 1, 1568–1573)"
SCAN_DIR = ROOT / "data/scans/fuggerzeitungen_cod8949"
EXPORT_DIR = ROOT / "data/exports/fuggerzeitungen_cod8949_full"
LEMONADE_URL = "http://192.168.86.208:8000/api/v1/chat/completions"
DEFAULT_LLM = "Gemma-4-31B-it-MTP-GGUF"

CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "RediscoverResearch/1.0 (historical-ocr-correspondence; polite-fetcher)"}


def _fetch_bytes(url: str, timeout: int = 35, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def _extract_v3_image_url(canvas: dict[str, Any], width: int = 1600) -> str | None:
    try:
        body = canvas["items"][0]["items"][0]["body"]
        if isinstance(body, list):
            body = body[0]
        svc = body.get("service")
        if isinstance(svc, list) and svc:
            svc_id = svc[0].get("id") or svc[0].get("@id")
            if svc_id:
                return f"{svc_id.rstrip('/')}/full/{width},/0/default.jpg"
        return body.get("id")
    except Exception:
        return None


def _is_likely_blank_or_binding(img_path: Path) -> tuple[bool, float]:
    """Fast conservative check for blank pages, flyleaves, and binding covers."""
    arr = np.fromfile(str(img_path), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True, 0.0
    h, w = bgr.shape[:2]
    crop = bgr[int(h * 0.10) : int(h * 0.90), int(w * 0.12) : int(w * 0.88)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    # Reject dark leather covers/color-bars with no paper interior
    if med < 75.0:
        return True, 0.0
    # Local background-subtracted ink fraction (handles uneven shadow/vignetting cleanly)
    bg = cv2.GaussianBlur(gray, (0, 0), 21)
    diff = bg.astype(np.float32) - gray.astype(np.float32)
    ink_frac = float((diff > 28.0).mean())
    if ink_frac < 0.0022:
        return True, ink_frac
    return False, ink_frac


def stage_download_and_route(max_pages: int | None = None, width: int = 1600) -> Path:
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_fp = SCAN_DIR / "manifest_raw.json"
    if manifest_fp.exists():
        mf = json.loads(manifest_fp.read_text(encoding="utf-8"))
    else:
        print(f"[Download] Fetching ÖNB IIIF v3 manifest {MANIFEST_URL} ...", flush=True)
        mf = json.loads(_fetch_bytes(MANIFEST_URL).decode("utf-8"))
        manifest_fp.write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")

    canvases = mf.get("items", [])
    total = len(canvases) if max_pages is None else min(len(canvases), max_pages)
    print(f"[Download] Volume {VOLUME_TAG}: {total} / {len(canvases)} canvases (width={width}px)", flush=True)

    # 1. Polite concurrent download (3 workers + small pacing)
    tasks: list[tuple[int, str, Path]] = []
    for idx in range(total):
        url = _extract_v3_image_url(canvases[idx], width=width)
        out_p = SCAN_DIR / f"{VOLUME_TAG}_c{idx:04d}.jpg"
        if url and (not out_p.exists() or out_p.stat().st_size < 5000):
            tasks.append((idx, url, out_p))

    if tasks:
        print(f"[Download] Downloading {len(tasks)} uncached canvases (3 polite workers)...", flush=True)
        done = 0
        t0 = time.perf_counter()

        def _dl_one(item: tuple[int, str, Path]) -> tuple[int, int]:
            idx, url, out_p = item
            data = _fetch_bytes(url)
            out_p.write_bytes(data)
            time.sleep(0.12)
            return idx, len(data)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            for idx, nbytes in ex.map(_dl_one, tasks):
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    el = time.perf_counter() - t0
                    print(f"  [DL] {done}/{len(tasks)} canvases ({el:.1f}s, {done/max(0.1,el):.1f} p/s)", flush=True)
    else:
        print(f"[Download] All {total} canvases already cached locally!", flush=True)

    # 2. Fast blank detection + Visual Script Router v5 (constrained by fuggerzeitungen prior!)
    pages_meta_fp = SCAN_DIR / "pages_meta.json"
    existing_by_idx: dict[int, dict[str, Any]] = {}
    if pages_meta_fp.exists():
        try:
            for row in json.loads(pages_meta_fp.read_text(encoding="utf-8")).get("pages", []):
                existing_by_idx[int(row["canvas_index"])] = row
        except Exception:
            pass

    router = load_best_router(ROOT / "data/models/script_router", prefer_cnn=True)
    pages: list[dict[str, Any]] = []
    n_blank = 0
    route_counts: Counter[str] = Counter()
    t0 = time.perf_counter()
    for idx in range(total):
        if idx in existing_by_idx and existing_by_idx[idx].get("routed_preset"):
            row = existing_by_idx[idx]
            pages.append(row)
            if row["is_blank"]:
                n_blank += 1
            else:
                route_counts[row["routed_preset"]] += 1
            continue
        cv = canvases[idx]
        lbl_obj = cv.get("label") or {}
        lbl = str(next(iter(lbl_obj.values()), [str(idx + 1)])[0]) if isinstance(lbl_obj, dict) else str(idx + 1)
        out_p = SCAN_DIR / f"{VOLUME_TAG}_c{idx:04d}.jpg"
        img_url = _extract_v3_image_url(cv, width=width) or ""
        is_blank, ink_frac = _is_likely_blank_or_binding(out_p) if out_p.exists() else (True, 0.0)
        route_name = "blank"
        preset = "none"
        route_conf = 0.0
        if not is_blank:
            try:
                res = router.route_image(read_image_unicode(out_p))
                constrained = constrain_route_by_archive_prior(res, archive_prior="fuggerzeitungen")
                route_name = str(constrained.get("route") or "german_kanzlei")
                route_conf = round(float(constrained.get("route_confidence") or constrained.get("confidence") or 0.0), 3)
            except Exception:
                route_name = "german_kanzlei"
                route_conf = 0.5
            # Route German Kanzlei/Kurrent -> Wave 11 commercial Kanzlei champion (6.66% Tyrol CER!);
            # Route Italian/Latin/French humanist dispatches -> Wave 9 Western Humanist 16c (5.37% CER!)
            if route_name in ("western_humanist_16c", "european_early_modern", "latin_medieval"):
                preset = "western_humanist_16c_ppocrv6_ft_synth_v1"
            else:
                preset = "german_kanzlei_commercial_ppocrv6_ft"
            route_counts[preset] += 1
        else:
            n_blank += 1

        pages.append({
            "canvas_index": idx,
            "canvas_id": cv.get("id", f"{MANIFEST_URL}/canvas/{idx+1}"),
            "canvas_label": lbl,
            "viewer_url": f"{VIEWER_BASE}",
            "image_url": img_url,
            "local_path": str(out_p).replace("\\", "/"),
            "is_blank": is_blank,
            "ink_frac": round(ink_frac, 5),
            "route": route_name,
            "route_conf": route_conf,
            "routed_preset": preset,
        })
        if (idx + 1) % 150 == 0 or (idx + 1) == total:
            el = time.perf_counter() - t0
            print(f"  [Route] {idx+1}/{total} ({el:.1f}s) | blank={n_blank} | presets={dict(route_counts)}", flush=True)

    meta = {
        "volume_tag": VOLUME_TAG,
        "shelfmark": SHELFMARK,
        "manifest_url": MANIFEST_URL,
        "total_canvases": total,
        "non_blank_pages": total - n_blank,
        "blank_pages": n_blank,
        "route_counts": dict(route_counts),
        "pages": pages,
    }
    pages_meta_fp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Download+Route DONE] {total - n_blank} non-blank / {n_blank} blank | {dict(route_counts)}", flush=True)
    return pages_meta_fp


def stage_htr_cuda(pages_meta_fp: Path) -> Path:
    """Single warm RTX 5060 Ti 16GB CUDA worker transcribing all non-blank pages incrementally."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    ocr_jsonl = EXPORT_DIR / "pages_ocr.jsonl"

    worker_py = SCAN_DIR / "_wsl_cuda_htr_worker.py"
    code = r'''
import json, os, sys, time
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

meta_path = Path(sys.argv[1])
out_jsonl = Path(sys.argv[2])

meta = json.loads(meta_path.read_text(encoding="utf-8"))
pages = meta["pages"]

done_idx = set()
if out_jsonl.exists():
    for ln in out_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            done_idx.add(int(json.loads(ln)["canvas_index"]))
        except Exception:
            pass

todo = [p for p in pages if int(p["canvas_index"]) not in done_idx]
print(f"[HTR CUDA] Total={len(pages)} | Already done={len(done_idx)} | Todo={len(todo)}", flush=True)
if not todo:
    print("HTR_CUDA_ALL_DONE")
    sys.exit(0)

t_load = time.perf_counter()
seg_path = os.path.expanduser("~/kraken-models/blla_wave7_commercial.mlmodel")
seg_model = vgsl.TorchVGSLModel.load_model(seg_path)

rec_paths = {
    "german_kanzlei_commercial_ppocrv6_ft": os.path.expanduser("~/kraken-models/german_kanzlei_commercial_ppocrv6_ft.safetensors"),
    "western_humanist_16c_ppocrv6_ft_synth_v1": os.path.expanduser("~/kraken-models/western_humanist_16c_ppocrv6_ft_synth_v1.safetensors"),
}
rec_models = {}
for k, mp in rec_paths.items():
    net = load_models(mp, tasks=["recognition"])[0]
    net.prepare_for_inference(RecognitionInferenceConfig(
        accelerator="gpu",
        device=1,
        precision="32-true",
        num_threads=4,
        num_line_workers=0,
        batch_size=32,
        bidi_reordering="L",
    ))
    rec_models[k] = net

print(f"[HTR CUDA] Loaded BLLA W7 + 2 PP-OCRv6 models in {time.perf_counter()-t_load:.1f}s (VRAM={torch.cuda.memory_allocated()/1e6:.0f} MB)", flush=True)

t0 = time.perf_counter()
n_proc = 0
with out_jsonl.open("a", encoding="utf-8") as fh:
    for p in todo:
        idx = int(p["canvas_index"])
        entry = dict(p)
        if p.get("is_blank"):
            entry.update({"n_lines": 0, "n_words": 0, "confidence": 0.0, "sec": 0.0, "lines": [], "text": ""})
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            continue

        # Convert Windows path to WSL path
        lp = str(p["local_path"]).replace("\\", "/")
        if len(lp) >= 2 and lp[1] == ":":
            lp = f"/mnt/{lp[0].lower()}{lp[2:]}"
        tp = time.perf_counter()
        try:
            im = Image.open(lp).convert("RGB")
            seg = blla.segment(im, model=seg_model, device="cuda:0")
            preset = p.get("routed_preset") or "german_kanzlei_commercial_ppocrv6_ft"
            net = rec_models.get(preset) or rec_models["german_kanzlei_commercial_ppocrv6_ft"]
            recs = list(net.predict(im, seg))
            lines = []
            confs = []
            for r in recs:
                txt = " ".join((r.prediction or "").split())
                if txt:
                    lines.append(txt)
                    if getattr(r, "confidences", None):
                        confs.append(sum(r.confidences) / max(1, len(r.confidences)))
            mean_conf = round(sum(confs) / max(1, len(confs)), 4) if confs else 0.0
            full_text = "\n".join(lines)
            words = sum(len(x.split()) for x in lines)
            dt = round(time.perf_counter() - tp, 2)
            entry.update({
                "n_lines": len(lines),
                "n_words": words,
                "confidence": mean_conf,
                "sec": dt,
                "lines": lines,
                "text": full_text,
            })
        except Exception as exc:
            entry.update({"n_lines": 0, "n_words": 0, "confidence": 0.0, "sec": round(time.perf_counter() - tp, 2), "lines": [], "text": "", "error": str(exc)})
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
        n_proc += 1
        if n_proc % 25 == 0 or n_proc == len(todo):
            el = time.perf_counter() - t0
            rate = n_proc / max(0.1, el)
            rem = (len(todo) - n_proc) / max(0.05, rate)
            head = (entry["lines"][0][:52] if entry.get("lines") else "(empty)")
            print(f"  [HTR] c{idx:04d} ({n_proc}/{len(todo)}, {rate*3600:.0f} pp/hr, ETA {rem/60:.1f}m) | {entry['n_lines']:2d}L conf={entry['confidence']:.2f} | {head}", flush=True)

print(f"HTR_CUDA_ALL_DONE total_nonblank_run={n_proc} elapsed_min={(time.perf_counter()-t0)/60:.2f}", flush=True)
'''
    worker_py.write_text(code, encoding="utf-8", newline="\n")
    cmd = f"~/kraken-cuda-venv/bin/python {win_to_wsl(worker_py)!r} {win_to_wsl(pages_meta_fp)!r} {win_to_wsl(ocr_jsonl)!r}"
    # Stream live output directly to console!
    import subprocess
    proc = subprocess.Popen(
        ["wsl.exe", "--", "bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"WSL CUDA HTR worker failed (rc={rc})")
    return ocr_jsonl


_DISPATCH_HEADER_RE = re.compile(
    r"^\s*(?:au[sß]\s+|ans\s+[A-Z]|von\s+[A-Z]|zeit+ung\s+au[sß]|ne[uw]e\s+zeit|copia\b|extract\b|d[aioe]\s+[A-Z]|av+is[io]\b|schreiben\s+au[sß]|relatio[n]?\b)",
    re.IGNORECASE,
)


def _group_pages_into_dispatches(
    pages: list[dict[str, Any]],
    max_pages_per_block: int = 2,
    max_chars_per_block: int = 7500,
) -> list[list[dict[str, Any]]]:
    """Group consecutive non-blank pages into zero-truncation dispatch blocks (<=2 pages, <=7.5k chars)."""
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_chars = 0
    for p in pages:
        if p.get("is_blank") or int(p.get("n_words") or 0) < 6:
            if cur:
                groups.append(cur)
                cur = []
                cur_chars = 0
            continue
        p_chars = len(str(p.get("text") or ""))
        first_lines = "\n".join((p.get("lines") or [])[:4])
        is_new_hdr = bool(_DISPATCH_HEADER_RE.search(first_lines))
        if cur and (is_new_hdr or len(cur) >= max_pages_per_block or (cur_chars + p_chars) > max_chars_per_block):
            groups.append(cur)
            cur = [p]
            cur_chars = p_chars
        else:
            cur.append(p)
            cur_chars += p_chars
    if cur:
        groups.append(cur)
    return groups


def _call_lemonade_json(model: str, prompt: str, max_tokens: int = 900) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert 16th-century European historian and paleographer analyzing HTR transcripts "
                    "of the ÖNB Fuggerzeitungen (Vol. 1, Cod. 8949, 1568-1573). OCR may contain minor typos; infer "
                    "meaning cautiously without inventing facts not present in the text. Return ONLY valid JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.15,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(LEMONADE_URL, data=data, headers={"Content-Type": "application/json"})
            raw = urllib.request.urlopen(req, timeout=180).read().decode("utf-8")
            resp = json.loads(raw)
            content = (resp["choices"][0]["message"].get("content") or "").strip()
            if content.startswith("```"):
                content = re.sub(r"^```[a-zA-Z]*\s*", "", content)
                content = re.sub(r"\s*```$", "", content)
            m = re.search(r"\{.*\}", content, re.DOTALL)
            if not m:
                raise ValueError(f"No JSON object in Lemonade response: {content[:200]}")
            return json.loads(m.group(0))
        except Exception as exc:
            last_err = exc
            time.sleep(1.5)
    raise RuntimeError(f"Lemonade JSON call failed: {last_err}")


def stage_triage_lemonade(ocr_jsonl: Path, model: str = DEFAULT_LLM) -> Path:
    pages = []
    for ln in ocr_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.strip():
            pages.append(json.loads(ln))
    pages.sort(key=lambda x: int(x["canvas_index"]))
    groups = _group_pages_into_dispatches(pages, max_pages_per_block=2, max_chars_per_block=7500)
    max_blk = max((sum(len(str(p.get("text") or "")) for p in g) for g in groups), default=0)
    print(f"[Triage] Grouped {len(pages)} canvases -> {len(groups)} zero-truncation dispatch blocks (max_chars={max_blk}, model={model})", flush=True)

    triaged_fp = EXPORT_DIR / "dispatches_triaged.jsonl"
    done_ids: set[str] = set()
    if triaged_fp.exists():
        for ln in triaged_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    done_ids.add(str(json.loads(ln)["dispatch_id"]))
                except Exception:
                    pass

    t0 = time.perf_counter()
    done_run = 0
    todo_groups = [(i, g) for i, g in enumerate(groups, 1) if f"cod8949_d{i:04d}" not in done_ids]
    print(f"[Triage] Already triaged={len(done_ids)} | Todo={len(todo_groups)}", flush=True)

    with triaged_fp.open("a", encoding="utf-8") as fh:
        for i, grp in todo_groups:
            did = f"cod8949_d{i:04d}"
            c_range = f"c{grp[0]['canvas_index']:04d}-c{grp[-1]['canvas_index']:04d}"
            joined = "\n\n".join(
                f"--- [Canvas {p['canvas_index']} / Label {p['canvas_label']}] ---\n{p.get('text', '')}"
                for p in grp
            )[:12000]
            prompt = f"""Analyze ALL text across this 16th-century Fuggerzeitungen dispatch block ({SHELFMARK}, {c_range}) — NOTE: 1-2 folios may contain multiple short dispatches starting mid-page (e.g. 'Da Roma', 'Aus Antorff', 'Da Venetia'); capture ALL noteworthy items in english_summary and places_mentioned, and headline/score the most striking scoop! Return ONLY a single JSON object with these exact keys:
{{
  "title_en": "Concise 6-12 word English headline",
  "date_iso": "YYYY-MM-DD or YYYY-MM or YYYY (NOTE: Cod. 8949 strictly covers 1568-1573, so abbreviated years 68/69/70/71/72/73 ALWAYS mean 1568-1573; leave empty if no year is clear)",
  "date_display": "Original dateline wording if present",
  "origin_place_raw": "Original place spelling (e.g. Antorff, Venedig, Constantinopel)",
  "origin_place_modern": "Modern English city name (e.g. Antwerp, Venice, Istanbul, Vienna, Rome, Lyon, Madrid)",
  "dest_place_modern": "Augsburg (or other recipient city if explicitly stated)",
  "sender": "Named sender if stated, else Anonymous Fugger Correspondent",
  "recipient": "Named recipient if stated, else Fugger House (Augsburg)",
  "language": "ISO 639-3 code: deu, ita, lat, or fra",
  "english_summary": "Clear 2-5 sentence plain-English summary covering ALL major events across these pages",
  "key_quote_en": "One vivid short translated excerpt (1 sentence) from the text",
  "actors": [{{"name": "Canonical English name", "role": "ruler/general/diplomat/merchant/cleric/noble/other"}}],
  "places_mentioned": ["Modern English place names mentioned in the text"],
  "interactions": [{{"src": "Actor A", "dst": "Actor B", "kind": "fights/allies_with/negotiates_with/captures/reports_on/executes/trades_with/writes_to", "polarity": 0.0, "topic": "short_topic", "summary": "brief 1-clause description"}}],
  "topics": ["Pick 1-3 from: warfare, naval, ottoman_empire, dutch_revolt, france_wars, diplomacy, trade_prices, plague_disaster, astronomy_portent, crime_executions, religion, court_gossip, espionage, shipwreck_travel"],
  "discovery_score": 5,
  "why_interesting": "One sentence explaining why a historian or curious reader would stop and read this (rate 8-10 ONLY for extraordinary scoops: major battles like Lepanto, St. Bartholomew's massacre, comets/portents/monsters/witchcraft, dramatic executions, vivid eyewitness accounts, spies/ciphers, weird rumors, or striking prices/shipwrecks; 4-7 for solid news; 1-3 for routine fragments or garbled headers)"
}}

DIPLOMATIC OCR TEXT:
{joined}
"""
            try:
                parsed = _call_lemonade_json(model, prompt, max_tokens=1000)
            except Exception as exc:
                parsed = {
                    "title_en": f"Unparsed dispatch {c_range}",
                    "date_iso": "",
                    "date_display": "",
                    "origin_place_raw": "",
                    "origin_place_modern": "",
                    "dest_place_modern": "Augsburg",
                    "sender": "Anonymous Fugger Correspondent",
                    "recipient": "Fugger House (Augsburg)",
                    "language": "deu",
                    "english_summary": f"(LLM parse error: {exc})",
                    "key_quote_en": "",
                    "actors": [],
                    "places_mentioned": [],
                    "interactions": [],
                    "topics": [],
                    "discovery_score": 1,
                    "why_interesting": "",
                    "parse_error": str(exc),
                }
            rec = {
                "dispatch_id": did,
                "canvas_indices": [int(p["canvas_index"]) for p in grp],
                "canvas_labels": [str(p["canvas_label"]) for p in grp],
                "canvas_ids": [str(p["canvas_id"]) for p in grp],
                "image_urls": [str(p["image_url"]) for p in grp],
                "presets_used": sorted({str(p.get("routed_preset") or "") for p in grp}),
                "mean_ocr_conf": round(sum(float(p.get("confidence") or 0.0) for p in grp) / max(1, len(grp)), 4),
                "total_words": sum(int(p.get("n_words") or 0) for p in grp),
                "diplomatic_text": "\n\n".join(str(p.get("text") or "") for p in grp),
                "llm_model": model,
                "human_verified": False,
                "triage": parsed,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done_run += 1
            if done_run % 15 == 0 or done_run == len(todo_groups):
                el = time.perf_counter() - t0
                rate = done_run / max(0.1, el)
                rem = (len(todo_groups) - done_run) / max(0.01, rate)
                sc = parsed.get("discovery_score", 0)
                print(f"  [Triage] {done_run}/{len(todo_groups)} ({el/60:.1f}m, ETA {rem/60:.1f}m) | {did} [{sc}/10] {str(parsed.get('origin_place_modern') or '?'):12s} {str(parsed.get('date_iso') or '?'):10s} | {str(parsed.get('title_en') or '')[:55]}", flush=True)
    return triaged_fp


def stage_export_and_digest(triaged_fp: Path) -> None:
    rows = [json.loads(ln) for ln in triaged_fp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    records: list[CorrespondenceRecord] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for r in rows:
        tr = r.get("triage") or {}
        d_iso = str(tr.get("date_iso") or "").strip()
        yr = None
        m_y = re.match(r"^(15\d\d|16\d\d)", d_iso)
        if m_y:
            yr = int(m_y.group(1))
        canvases = [
            CanvasRef(
                canvas_uri=cid,
                folio_label=lbl,
                role="body",
                image_url=iurl,
            )
            for cid, lbl, iurl in zip(r["canvas_ids"], r["canvas_labels"], r["image_urls"])
        ]
        orig_mod = str(tr.get("origin_place_modern") or "").strip()
        orig_raw = str(tr.get("origin_place_raw") or orig_mod).strip()
        dest_mod = str(tr.get("dest_place_modern") or "Augsburg").strip()
        sender_s = str(tr.get("sender") or "Anonymous Fugger Correspondent").strip()
        recip_s = str(tr.get("recipient") or "Fugger House (Augsburg)").strip()

        actors = []
        for a in (tr.get("actors") or []):
            if isinstance(a, dict) and str(a.get("name") or "").strip():
                nm = str(a["name"]).strip()
                actors.append(CorrespActor(raw=nm, canonical=nm, role=str(a.get("role") or "")))
            elif isinstance(a, str) and a.strip():
                actors.append(CorrespActor(raw=a.strip(), canonical=a.strip()))

        places = []
        for pl in (tr.get("places_mentioned") or []):
            if isinstance(pl, str) and pl.strip():
                places.append(CorrespPlace(raw=pl.strip(), modern=pl.strip()))

        inters = []
        for it in (tr.get("interactions") or []):
            if isinstance(it, dict) and str(it.get("src") or "").strip() and str(it.get("dst") or "").strip():
                inters.append(SignedInteraction.from_dict(it))

        lang = str(tr.get("language") or "deu").strip()[:3] or "deu"
        presets = r.get("presets_used") or ["german_kanzlei_commercial_ppocrv6_ft"]
        records.append(
            CorrespondenceRecord(
                corresp_id=str(r["dispatch_id"]),
                archive="onb_fuggerzeitungen",
                shelfmark=SHELFMARK,
                title=str(tr.get("title_en") or r["dispatch_id"]),
                corresp_kind="avviso_dispatch",
                iiif_manifest_url=MANIFEST_URL,
                source_url=VIEWER_BASE,
                canvases=canvases,
                image_license="ONB-Rights-Inquiry-Required",
                text_license="CC-BY-4.0",
                redistribute_images=False,
                sender=CorrespActor(raw=sender_s, canonical=sender_s, anonymous=("anonymous" in sender_s.lower())),
                recipient=CorrespActor(raw=recip_s, canonical=recip_s),
                origin_place=CorrespPlace(raw=orig_raw, modern=orig_mod) if (orig_raw or orig_mod) else None,
                dest_place=CorrespPlace(raw=dest_mod, modern=dest_mod) if dest_mod else None,
                date_sent_iso=d_iso,
                date_ce=yr,
                date_display=str(tr.get("date_display") or d_iso),
                languages=[lang],
                scripts=["latin"],
                hand_style="german_kanzlei_16c",
                diplomatic_text=str(r.get("diplomatic_text") or ""),
                english_summary=str(tr.get("english_summary") or ""),
                english_translation=str(tr.get("key_quote_en") or ""),
                topics=[str(t) for t in (tr.get("topics") or []) if str(t).strip()],
                ocr_provenance=OcrProvenance(
                    engine="kraken_ppocrv6_cuda",
                    model_id="+".join(presets),
                    seg_model_id="blla_wave7_commercial",
                    mean_confidence=float(r.get("mean_ocr_conf") or 0.0),
                    transcription_method="htr",
                    timestamp_utc=now_iso,
                ),
                translation_model=str(r.get("llm_model") or DEFAULT_LLM),
                human_verified=False,
                mentioned_actors=actors,
                mentioned_places=places,
                interactions=inters,
            )
        )

    bundle_info = export_correspondence_bundle(
        records,
        out_dir=EXPORT_DIR,
        title="ÖNB Fuggerzeitungen Cod. 8949 Full Volume (1568–1573)",
        include_graph=True,
    )
    print(f"[Export] Correspondence bundle written: {bundle_info}", flush=True)

    # Build ranked DISCOVERY_DIGEST.md!
    scored = sorted(
        rows,
        key=lambda x: (
            -int((x.get("triage") or {}).get("discovery_score") or 0),
            -int(x.get("total_words") or 0),
        ),
    )
    origins = Counter(str((r.get("triage") or {}).get("origin_place_modern") or "Unknown") for r in rows)
    topics = Counter(t for r in rows for t in ((r.get("triage") or {}).get("topics") or []))
    years = Counter(str((r.get("triage") or {}).get("date_iso") or "")[:4] for r in rows if re.match(r"^15\d\d", str((r.get("triage") or {}).get("date_iso") or "")))
    gs = bundle_info.get("graph_stats") or {}

    md = [
        "# ÖNB *Fuggerzeitungen* Cod. 8949 (1568–1573) — Full-Volume Intelligence & Discovery Digest",
        "",
        f"- **Source Codex:** [ÖNB Cod. 8949 Viewer]({VIEWER_BASE}) · IIIF v3 Manifest `{MANIFEST_URL}`",
        f"- **Pipeline:** `script_router_cnn_v5.onnx` + `blla_wave7_commercial` + `german_kanzlei_commercial_ppocrv6_ft` (`6.66%` Tyrol OOD CER) + `western_humanist_16c_ppocrv6_ft_synth_v1` → Local Lemonade `{rows[0].get('llm_model', DEFAULT_LLM) if rows else DEFAULT_LLM}` (`human_verified: false`)",
        f"- **Scale:** `{len(rows)}` logical dispatches · `{sum(int(r.get('total_words') or 0) for r in rows):,}` transcribed words · **Social Graph:** `{gs.get('nodes', 0)}` nodes (`{gs.get('actor_nodes', 0)}` actors, `{gs.get('place_nodes', 0)}` places) & `{gs.get('edges', 0)}` dated directed edges!",
        f"- **Years Detected:** " + ", ".join(f"`{y}` ({c})" for y, c in sorted(years.items())),
        f"- **Top Origin Cities:** " + ", ".join(f"**{p}** ({c})" for p, c in origins.most_common(12) if p and p != "Unknown"),
        f"- **Top Themes:** " + ", ".join(f"`{t}` ({c})" for t, c in topics.most_common(10)),
        "",
        "---",
        "",
        "## Top 35 Highest-Discovery Dispatches (Ranked by Historical/Curiosity Score)",
        "",
    ]

    for rank, r in enumerate(scored[:35], 1):
        tr = r.get("triage") or {}
        sc = tr.get("discovery_score", 0)
        c0, c1 = r["canvas_indices"][0], r["canvas_indices"][-1]
        md.extend([
            f"### #{rank} [{sc}/10] {tr.get('title_en') or r['dispatch_id']}",
            f"- **When & Where:** `{tr.get('date_iso') or tr.get('date_display') or 'undated'}` · **{tr.get('origin_place_modern') or tr.get('origin_place_raw') or 'Unknown'}** → {tr.get('dest_place_modern') or 'Augsburg'} · Canvases `c{c0:04d}–c{c1:04d}` (labels `{r['canvas_labels'][0]}–{r['canvas_labels'][-1]}`) · OCR conf `{r['mean_ocr_conf']:.3f}` · Topics: {', '.join(f'`{t}`' for t in (tr.get('topics') or []))}",
            f"- **Summary (English):** {tr.get('english_summary') or ''}",
        ])
        if tr.get("key_quote_en"):
            md.append(f"- **Translated Excerpt:** *\"{tr['key_quote_en']}\"*")
        if tr.get("why_interesting"):
            md.append(f"- **Why It Stands Out:** {tr['why_interesting']}")
        snippet = " / ".join((r.get("diplomatic_text") or "").splitlines()[:3])[:220]
        md.append(f"- **Diplomatic HTR Opening:** `{snippet}`")
        md.append("")

    # Also add a dedicated Weird/Portents/Plagues/Crime/Shipwrecks Spotlight!
    curio_topics = {"astronomy_portent", "plague_disaster", "crime_executions", "shipwreck_travel", "espionage", "court_gossip"}
    curios = [r for r in scored if curio_topics.intersection(set((r.get("triage") or {}).get("topics") or []))][:20]
    if curios:
        md.extend(["---", "", "## Curiosities Spotlight: Portents, Plagues, Spies, Executions & Shipwrecks", ""])
        for r in curios:
            tr = r.get("triage") or {}
            c0 = r["canvas_indices"][0]
            md.append(
                f"- **[{tr.get('discovery_score', 0)}/10] {tr.get('title_en')}** (`{tr.get('date_iso') or '?'}`, {tr.get('origin_place_modern') or '?'}, `c{c0:04d}`, {', '.join(tr.get('topics') or [])}): {tr.get('english_summary')}"
            )

    digest_fp = EXPORT_DIR / "DISCOVERY_DIGEST.md"
    digest_fp.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Export] Discovery Digest written -> {digest_fp}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-volume ÖNB Fuggerzeitungen Cod. 8949 (1568-1573) pipeline.")
    ap.add_argument("--stage", choices=["download", "htr", "triage", "export", "all"], default="all")
    ap.add_argument("--max-pages", type=int, default=None, help="Optional cap for quick test; omit for full 1,024 canvases.")
    ap.add_argument("--llm-model", default=DEFAULT_LLM)
    args = ap.parse_args()

    pages_meta_fp = SCAN_DIR / "pages_meta.json"
    ocr_jsonl = EXPORT_DIR / "pages_ocr.jsonl"
    triaged_fp = EXPORT_DIR / "dispatches_triaged.jsonl"

    if args.stage in ("download", "all"):
        pages_meta_fp = stage_download_and_route(max_pages=args.max_pages)
    if args.stage in ("htr", "all"):
        ocr_jsonl = stage_htr_cuda(pages_meta_fp)
    if args.stage in ("triage", "all"):
        triaged_fp = stage_triage_lemonade(ocr_jsonl, model=args.llm_model)
    if args.stage in ("export", "all"):
        stage_export_and_digest(triaged_fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
