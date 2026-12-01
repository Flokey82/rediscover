"""Low-Confidence Line-Crop Queue & Sequential Multi-Model HTR Arena.

Harvests low-confidence or high-CTC-uncertainty manuscript lines as clean,
padded PNG line strips (`data/arena/crops/`), persists them in `data/arena/queue.json`,
and batch-processes the queue sequentially across multiple models — one model loaded
at a time (load -> batch all lines -> unload -> next model) — so we can compare
Kraken CTC Beam, local Lemonade Vision VLMs (Blind & CTC-Guided), and purpose-built
Hugging Face historical HTR GGUF models side by side under identical metrics.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import httpx
import numpy as np

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, _strip_think
from rediscover.ocr.eval_matrix import score_prediction_vs_gt
from rediscover.ocr.lexicon import lexicon_hits, normalize_ocr_tokens

# Curated, API-verified Hugging Face purpose-built HTR / OCR GGUF + mmproj models
# that run natively on local GPU via Lemonade Server (`recipe: llamacpp`).
HF_HTR_CATALOG: dict[str, dict[str, Any]] = {
    "user.Qari-OCR-0.4.0-VL-4B": {
        "model_name": "user.Qari-OCR-0.4.0-VL-4B",
        "title": "Qari-OCR 0.4.0 VL (4B — Arabic & Islamic HTR)",
        "checkpoint": "marwan-osama/Qari-OCR-0.4.0-VL-4B-Instruct-GGUF:Qwen3-VL-4B-Instruct.Q8_0.gguf",
        "mmproj": "marwan-osama/Qari-OCR-0.4.0-VL-4B-Instruct-GGUF:Qwen3-VL-4B-Instruct.F16-mmproj.gguf",
        "recipe": "llamacpp",
        "vision": True,
        "size_gb": 4.9,
        "scripts": ["arabic", "persian", "ottoman"],
        "default_mode": "ocr_direct",
        "notes": "Purpose-built Qwen3-VL-4B Arabic OCR/HTR checkpoint (Q8_0 + F16 mmproj).",
    },
    "user.Medusa0.1Line-9B": {
        "model_name": "user.Medusa0.1Line-9B",
        "title": "Medusa 0.1 Line (9B — Medieval European HTR)",
        "checkpoint": "mradermacher/Medusa0.1Line-9B-GGUF:Medusa0.1Line-9B.Q4_K_M.gguf",
        "mmproj": "mradermacher/Medusa0.1Line-9B-GGUF:Medusa0.1Line-9B.mmproj-Q8_0.gguf",
        "recipe": "llamacpp",
        "vision": True,
        "size_gb": 6.2,
        "scripts": ["latin", "european"],
        "default_mode": "ocr_direct",
        "notes": "ENC-PSL purpose-built Medieval European line-level HTR model trained on CATMuS.",
    },
    "user.LightOnOCR-3-4B": {
        "model_name": "user.LightOnOCR-3-4B",
        "title": "LightOnOCR 3 (4B — Multilingual Archival OCR)",
        "checkpoint": "richardyoung/LightOnOCR-3-4B-GGUF:LightOnOCR-3-4B-Q4_K_M.gguf",
        "mmproj": "richardyoung/LightOnOCR-3-4B-GGUF:mmproj-LightOnOCR-3-4B-F16.gguf",
        "recipe": "llamacpp",
        "vision": True,
        "size_gb": 3.1,
        "scripts": ["latin", "european", "greek", "arabic", "hebrew"],
        "default_mode": "ocr_direct",
        "notes": "Compact 4B dedicated document/archival OCR VLM with Qwen-vision backbone.",
    },
    "user.LightOnOCR-3-1B-German-Kurrent": {
        "model_name": "user.LightOnOCR-3-1B-German-Kurrent",
        "title": "LightOnOCR 3 1B (Historic German Kurrent HTR)",
        "checkpoint": "b-straub/LightOnOCR-3-1B-Historic-German-Handwriting:text-q8_0.gguf",
        "mmproj": "b-straub/LightOnOCR-3-1B-Historic-German-Handwriting:mmproj-bf16.gguf",
        "recipe": "llamacpp",
        "vision": True,
        "size_gb": 1.6,
        "scripts": ["european", "latin"],
        "default_mode": "ocr_direct",
        "notes": "Specialized 1B historic German Kurrent & 19th-c. archival handwriting model.",
    },
    "user.Chandra-OCR-2": {
        "model_name": "user.Chandra-OCR-2",
        "title": "Chandra OCR 2 (Multilingual Handwriting & Archival)",
        "checkpoint": "mradermacher/chandra-ocr-2-GGUF:chandra-ocr-2.Q4_K_M.gguf",
        "mmproj": "mradermacher/chandra-ocr-2-GGUF:chandra-ocr-2.mmproj-Q8_0.gguf",
        "recipe": "llamacpp",
        "vision": True,
        "size_gb": 5.5,
        "scripts": ["latin", "european", "arabic", "hebrew", "greek"],
        "default_mode": "ocr_direct",
        "notes": "Multilingual handwriting & complex document OCR VLM.",
    },
}

_SCRIPT_LABELS: dict[str, str] = {
    "hebrew": "Hebrew / Judaeo-Arabic cursive (RTL Hebrew script)",
    "arabic": "Historical Arabic manuscript script (RTL Arabic script)",
    "latin": "Medieval Latin manuscript hand (Latin script)",
    "european": "Early Modern European cursive / secretary hand (Latin script)",
    "greek": "Historical Greek manuscript / papyrus hand (Greek script)",
    "syriac": "Historical Syriac script (RTL Syriac script)",
}


def arena_dir(data_root: Path = Path("data")) -> Path:
    d = data_root / "arena"
    (d / "crops").mkdir(parents=True, exist_ok=True)
    return d


def arena_queue_path(data_root: Path = Path("data")) -> Path:
    return arena_dir(data_root) / "queue.json"


def load_arena_queue(data_root: Path = Path("data")) -> dict[str, Any]:
    fp = arena_queue_path(data_root)
    if not fp.exists():
        return {"version": 1, "updated_at": "", "lines": [], "runs": []}
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"version": 1, "updated_at": "", "lines": [], "runs": []}
        data.setdefault("version", 1)
        data.setdefault("lines", [])
        data.setdefault("runs", [])
        return data
    except Exception:
        return {"version": 1, "updated_at": "", "lines": [], "runs": []}


def save_arena_queue(queue: dict[str, Any], data_root: Path = Path("data")) -> Path:
    fp = arena_queue_path(data_root)
    queue["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp = fp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(fp)
    return fp


def _lemonade_base(lemonade_url: str | None = None) -> str:
    url = (lemonade_url or DEFAULT_LEMONADE_URL or "http://127.0.0.1:8000/api/v1").rstrip("/")
    # Fallback cleanly to 127.0.0.1 if LAN IP unreachable
    return url


def _resolve_reachable_lemonade(lemonade_url: str | None = None) -> str:
    candidates = []
    if lemonade_url:
        candidates.append(lemonade_url.rstrip("/"))
    env_url = os.environ.get("LEMONADE_BASE_URL")
    if env_url:
        candidates.append(env_url.rstrip("/"))
    candidates.append("http://127.0.0.1:8000/api/v1")
    if DEFAULT_LEMONADE_URL:
        candidates.append(DEFAULT_LEMONADE_URL.rstrip("/"))
    seen: set[str] = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        try:
            r = httpx.get(f"{c}/health", timeout=2.5)
            if r.status_code == 200:
                return c
        except Exception:
            continue
    return candidates[0]


def lemonade_health(lemonade_url: str | None = None) -> dict[str, Any]:
    base = _resolve_reachable_lemonade(lemonade_url)
    r = httpx.get(f"{base}/health", timeout=8.0)
    r.raise_for_status()
    return r.json()


def lemonade_load_model(model_name: str, lemonade_url: str | None = None, timeout: float = 180.0) -> dict[str, Any]:
    base = _resolve_reachable_lemonade(lemonade_url)
    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=timeout, write=15.0, pool=10.0)) as client:
        r = client.post(f"{base}/load", json={"model_name": model_name})
        r.raise_for_status()
        try:
            return r.json()
        except Exception:
            return {"status": "loaded", "model_name": model_name}


def lemonade_unload_model(model_name: str, lemonade_url: str | None = None, timeout: float = 45.0) -> dict[str, Any]:
    base = _resolve_reachable_lemonade(lemonade_url)
    with httpx.Client(timeout=timeout) as client:
        r = client.post(f"{base}/unload", json={"model_name": model_name})
        if r.status_code >= 400:
            return {"status": "unload_skipped", "code": r.status_code, "detail": r.text[:200]}
        try:
            return r.json()
        except Exception:
            return {"status": "unloaded", "model_name": model_name}


def _find_lemonade_cli() -> str | None:
    import shutil

    found = shutil.which("lemonade")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        cand = Path(local_app) / "lemonade_server" / "bin" / "lemonade.exe"
        if cand.exists():
            return str(cand)
    return None


def lemonade_pull_hf_model(
    catalog_id: str,
    lemonade_url: str | None = None,
    timeout: float = 1200.0,
) -> dict[str, Any]:
    """Register and download a curated Hugging Face GGUF+mmproj HTR model via Lemonade CLI (or API fallback)."""
    import subprocess

    spec = HF_HTR_CATALOG.get(catalog_id)
    if not spec:
        raise ValueError(f"Unknown HF HTR catalog model: {catalog_id}")

    cli = _find_lemonade_cli()
    if cli:
        cmd = [
            cli,
            "pull",
            spec["model_name"],
            "--recipe",
            str(spec.get("recipe", "llamacpp")),
            "--checkpoint",
            "main",
            spec["checkpoint"],
            "--checkpoint",
            "mmproj",
            spec["mmproj"],
            "--label",
            "chat",
            "--label",
            "vision",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"lemonade pull failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
        return {"ok": True, "catalog_id": catalog_id, "method": "cli", "output": (proc.stdout or "")[-400:]}

    base = _resolve_reachable_lemonade(lemonade_url)
    payload = {
        "model_name": spec["model_name"],
        "checkpoints": {"main": spec["checkpoint"], "mmproj": spec["mmproj"]},
        "recipe": spec.get("recipe", "llamacpp"),
        "labels": ["chat", "vision"],
    }
    with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=timeout, write=30.0, pool=15.0)) as client:
        r = client.post(f"{base}/pull", json=payload)
        r.raise_for_status()
        try:
            return {"ok": True, "catalog_id": catalog_id, "method": "api", "lemonade": r.json()}
        except Exception:
            return {"ok": True, "catalog_id": catalog_id, "method": "api", "raw": r.text[:300]}


def list_arena_models(lemonade_url: str | None = None) -> dict[str, Any]:
    """List downloaded Lemonade vision models, curated HF GGUF HTR models, and Kraken checkpoints."""
    base = _resolve_reachable_lemonade(lemonade_url)
    downloaded_vision: list[dict[str, Any]] = []
    downloaded_ids: set[str] = set()
    loaded_ids: set[str] = set()
    lemonade_online = False
    hf_aliases = {cid.removeprefix("user."): cid for cid in HF_HTR_CATALOG}
    try:
        r = httpx.get(f"{base}/models", timeout=6.0)
        r.raise_for_status()
        lemonade_online = True
        for m in r.json().get("data", []):
            mid = str(m.get("id") or "")
            if not m.get("downloaded"):
                continue
            downloaded_ids.add(mid)
            if mid in hf_aliases:
                downloaded_ids.add(hf_aliases[mid])
            labels = set(m.get("labels") or [])
            if "vision" in labels:
                downloaded_vision.append(
                    {
                        "id": mid,
                        "size_gb": m.get("size"),
                        "recipe": m.get("recipe"),
                        "labels": sorted(labels),
                        "checkpoint": m.get("checkpoint", ""),
                        "is_hf_specialist": (mid in HF_HTR_CATALOG) or (mid in hf_aliases),
                    }
                )
        h = httpx.get(f"{base}/health", timeout=4.0).json()
        for lm in h.get("all_models_loaded") or []:
            ck = str(lm.get("checkpoint") or "")
            mn = str(lm.get("model_name") or "")
            if mn:
                loaded_ids.add(mn)
                if mn in hf_aliases:
                    loaded_ids.add(hf_aliases[mn])
            for dv in downloaded_vision:
                if dv["checkpoint"] and dv["checkpoint"] == ck:
                    loaded_ids.add(dv["id"])
    except Exception:
        pass

    hf_catalog = []
    for cid, spec in HF_HTR_CATALOG.items():
        hf_catalog.append(
            {
                **spec,
                "installed": cid in downloaded_ids,
                "loaded": cid in loaded_ids,
            }
        )

    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, is_wsl_kraken_model_installed

    kraken_models = []
    for k, info in KRAKEN_MODELS.items():
        kraken_models.append(
            {
                "preset": k,
                "script": info.get("script", ""),
                "label": info.get("label", k),
                "installed": is_wsl_kraken_model_installed(k),
            }
        )

    return {
        "lemonade_online": lemonade_online,
        "lemonade_url": base,
        "loaded_models": sorted(loaded_ids),
        "vision_models": downloaded_vision,
        "hf_catalog": hf_catalog,
        "kraken_models": kraken_models,
    }


def format_uncertain_hint(text: str, uncertain_chars: list[dict[str, Any]]) -> str:
    """Render Kraken's CTC beam text with inline `[a/b]` uncertainty brackets for VLM refereeing."""
    if not text or not uncertain_chars:
        return text
    by_pos: dict[int, list[str]] = {}
    for uc in uncertain_chars:
        pos = uc.get("pos")
        if not isinstance(pos, int) or pos < 0 or pos >= len(text):
            continue
        alts = []
        best = str(uc.get("best") or text[pos])
        alts.append(best)
        for a in uc.get("alts") or []:
            ch = str(a.get("char") or "")
            if ch and ch not in alts:
                alts.append(ch)
        if len(alts) >= 2:
            by_pos[pos] = alts[:3]
    if not by_pos:
        return text
    out: list[str] = []
    for i, ch in enumerate(text):
        if i in by_pos:
            out.append("[" + "/".join(by_pos[i]) + "]")
        else:
            out.append(ch)
    return "".join(out)


def align_best_gt_line(
    pred_line: str,
    gt_full_text: str,
    script: str,
    min_score: float = 0.18,
) -> tuple[str, float]:
    """Match a single predicted line to its closest human-transcribed GT line (or adjacent 2-line pair)."""
    if not pred_line.strip() or not gt_full_text.strip():
        return "", 0.0
    raw_lines = [ln.strip() for ln in gt_full_text.splitlines() if len(ln.strip()) >= 3]
    if not raw_lines:
        return "", 0.0

    candidates: list[str] = list(raw_lines)
    # Also allow adjacent 2-line pairs in case Kraken merged a short split line
    for i in range(len(raw_lines) - 1):
        candidates.append(f"{raw_lines[i]} {raw_lines[i + 1]}")

    best_gt = ""
    best_score = 0.0
    for cand in candidates:
        m = score_prediction_vs_gt(pred_line, cand, script)
        # Penalize severe length mismatch (e.g. matching a 10-char crop against a 90-char line)
        len_ratio = min(len(pred_line), len(cand)) / max(1, max(len(pred_line), len(cand)))
        comb = (0.65 * float(m["tri_f1"]) + 0.35 * max(0.0, 1.0 - float(m["skel_cer"]))) * (0.4 + 0.6 * len_ratio)
        if comb > best_score:
            best_score = comb
            best_gt = cand
    if best_score < min_score:
        return "", round(best_score, 4)
    return best_gt, round(best_score, 4)


def _crop_line_strip(
    img_bgr: np.ndarray,
    bbox: list[int],
    *,
    pad_x: int = 20,
    pad_y: int = 16,
    min_height: int = 72,
    max_width: int = 1600,
) -> np.ndarray | None:
    """Crop a single padded line strip from a BGR folio image, upscaling gently if small."""
    if not bbox or len(bbox) != 4:
        return None
    h_img, w_img = img_bgr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return None
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(w_img, x1 + pad_x)
    cy1 = min(h_img, y1 + pad_y)
    crop = img_bgr[cy0:cy1, cx0:cx1]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 16:
        return None
    ch, cw = crop.shape[:2]
    scale = 1.0
    if ch < min_height:
        scale = min(2.5, float(min_height) / float(ch))
    if cw * scale > max_width:
        scale = float(max_width) / float(cw)
    if abs(scale - 1.0) > 0.05:
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        crop = cv2.resize(crop, (max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))), interpolation=interp)
    return crop


def score_line_result(
    text: str,
    script: str,
    gt_line: str = "",
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Compute unsupervised `lex3` and (when GT is attached) exact `tri_f1`, `cer`, `skel_cer`."""
    clean = (text or "").strip()
    lex_info = lexicon_hits(clean, script=script)
    out: dict[str, Any] = {
        "lex3": int(lex_info.get("lex3", 0)),
        "tok3": int(lex_info.get("tokens", 0)),
        "lex_rate": float(lex_info.get("lex3_ratio", 0.0)),
    }
    if gt_line and gt_line.strip():
        m = score_prediction_vs_gt(clean, gt_line.strip(), script)
        out.update(
            {
                "tri_f1": round(float(m["tri_f1"]), 4),
                "cer": round(float(m["cer"]), 4),
                "skel_cer": round(float(m["skel_cer"]), 4),
                "word_prec": round(float(m["word_prec"]), 4),
                "word_rec": round(float(m["word_rec"]), 4),
                "gt_word_hits": int(m["gt_word_hits"]),
            }
        )
    return out


def _make_line_id(source_id: str, line_idx: int, bbox: list[int]) -> str:
    raw = f"{source_id}|{line_idx}|{bbox[0]}:{bbox[1]}:{bbox[2]}:{bbox[3]}"
    h = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_id)[:28].strip("_") or "folio"
    return f"{safe}_L{line_idx:02d}_{h}"


def harvest_folio_low_conf_lines(
    image_path: Path,
    *,
    source_id: str = "",
    shelfmark: str = "",
    script: str = "hebrew",
    kraken_preset: str = "",
    gt_full_text: str = "",
    region: str = "",
    century: str = "",
    max_conf: float = 0.72,
    min_uncertain: int = 3,
    max_lines_per_folio: int = 6,
    min_chars: int = 6,
    clean_mat: bool = True,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Run warm Kraken CTC Beam on a folio and harvest its hardest low-confidence line strips into the Arena queue."""
    from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
    from rediscover.ocr.adapters.kraken_wsl import (
        KRAKEN_MODELS,
        default_hebrew_kraken_preset,
        is_wsl_kraken_model_installed,
    )
    from rediscover.ocr.layout import (
        _load_bgr,
        detect_and_level_tilted_scrap,
        erase_non_parchment_mat,
        isolate_parchment_clean,
    )
    from rediscover.ocr.lexicon import load_script_bigrams, load_script_lexicon

    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")

    preset = kraken_preset.strip()
    if not preset or preset not in KRAKEN_MODELS:
        sc = (script or "hebrew").lower()
        if sc == "arabic":
            preset = "arabic_documentary_ft" if is_wsl_kraken_model_installed("arabic_documentary_ft") else "arabic_muharaf"
        elif sc == "latin":
            preset = "latin_catmus"
        elif sc == "european":
            preset = "european_mccatmus"
        elif sc == "greek":
            preset = "greek_papyrus_ft" if is_wsl_kraken_model_installed("greek_papyrus_ft") else "greek_minuscule"
        else:
            preset = default_hebrew_kraken_preset()

    m_info = KRAKEN_MODELS[preset]
    eff_script = str(m_info.get("script") or script or "hebrew")
    rtl = bool(m_info.get("rtl", eff_script in {"hebrew", "arabic", "persian", "ottoman"}))

    # Ensure lexicons exist for beam decoding
    lex_fp = data_root / "corpora" / "pgp" / f"_ocr_lexicon_{eff_script}.json"
    if not lex_fp.exists():
        load_script_lexicon(eff_script, data_root=data_root)
    bg_fp = data_root / "corpora" / "pgp" / f"_ocr_bigrams_{eff_script}.json"
    if not bg_fp.exists():
        load_script_bigrams(eff_script, data_root=data_root)

    bgr = _load_bgr(p)
    work_bgr = bgr
    tmp_img: Path | None = None
    try:
        run_img = p
        if clean_mat:
            p0, m0, _ = isolate_parchment_clean(bgr)
            p1 = erase_non_parchment_mat(p0, m0)
            p2, _, _ = detect_and_level_tilted_scrap(p1, m0)
            work_bgr = p2
            fd_i, iname = tempfile.mkstemp(suffix=".jpg", prefix="arena_harvest_")
            os.close(fd_i)
            tmp_img = Path(iname)
            cv2.imwrite(str(tmp_img), p2, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            run_img = tmp_img

        pg = transcribe_page_kraken_warm(
            run_img,
            page_num=1,
            model_path=m_info["path"],
            script=eff_script,
            rtl=rtl,
            decode_mode="beam",
            lexicon_json=lex_fp if lex_fp.exists() else None,
            bigrams_json=bg_fp if bg_fp.exists() else None,
            beam_width=16,
            alpha_word=0.50,
            gamma_char=0.13,
            beta_space=1.10,
            alpha_bigram=0.45,
            data_root=data_root,
        )
    finally:
        if tmp_img is not None:
            tmp_img.unlink(missing_ok=True)

    lines_det = pg.metadata.get("lines_detail") or []
    candidates: list[tuple[float, int, dict[str, Any]]] = []
    for idx, ln in enumerate(lines_det):
        beam_txt = str(ln.get("text") or "").strip()
        greedy_txt = str(ln.get("greedy") or "").strip()
        bbox = ln.get("bbox")
        conf = float(ln.get("conf", 1.0))
        uncs = ln.get("uncertain_chars") or []
        if not bbox or len(bbox) != 4:
            continue
        if len(beam_txt) < min_chars and len(greedy_txt) < min_chars:
            continue
        # Must be genuinely low-confidence OR have enough uncertain CTC characters
        is_hard = (conf < max_conf) or (len(uncs) >= min_uncertain)
        if not is_hard:
            continue
        # Rank hardest/most informative lines first (moderate length + low conf + high uncertainty)
        hardness = (1.0 - conf) * 2.0 + min(1.5, len(uncs) / 6.0) + min(0.5, len(beam_txt) / 60.0)
        candidates.append((hardness, idx, ln))

    candidates.sort(key=lambda x: -x[0])
    selected = candidates[:max_lines_per_folio]

    queue = load_arena_queue(data_root)
    existing_ids = {item["line_id"] for item in queue["lines"]}
    crops_root = arena_dir(data_root) / "crops"
    sid = source_id or p.stem
    added: list[dict[str, Any]] = []

    for _hardness, idx, ln in selected:
        bbox = [int(v) for v in ln["bbox"]]
        lid = _make_line_id(sid, idx, bbox)
        if lid in existing_ids:
            continue
        crop = _crop_line_strip(work_bgr, bbox)
        if crop is None:
            continue
        crop_path = crops_root / f"{lid}.png"
        cv2.imwrite(str(crop_path), crop)

        beam_txt = str(ln.get("text") or "").strip()
        greedy_txt = str(ln.get("greedy") or "").strip()
        conf = round(float(ln.get("conf", 0.0)), 4)
        uncs = ln.get("uncertain_chars") or []
        hint_txt = format_uncertain_hint(beam_txt, uncs)

        gt_line = ""
        gt_align = 0.0
        if gt_full_text:
            gt_line, gt_align = align_best_gt_line(beam_txt or greedy_txt, gt_full_text, eff_script)

        beam_metrics = score_line_result(beam_txt, eff_script, gt_line=gt_line, data_root=data_root)
        greedy_metrics = score_line_result(greedy_txt, eff_script, gt_line=gt_line, data_root=data_root)

        item = {
            "line_id": lid,
            "source_id": sid,
            "shelfmark": shelfmark or sid,
            "source_image": str(p),
            "crop_rel": f"crops/{lid}.png",
            "crop_width": int(crop.shape[1]),
            "crop_height": int(crop.shape[0]),
            "line_index": idx,
            "bbox": bbox,
            "script": eff_script,
            "rtl": rtl,
            "region": region,
            "century": century,
            "kraken_preset": preset,
            "kraken_conf": conf,
            "uncertain_count": len(uncs),
            "uncertain_chars": uncs[:24],
            "kraken_greedy": greedy_txt,
            "kraken_beam": beam_txt,
            "kraken_hint": hint_txt,
            "gt_line": gt_line,
            "gt_align_score": gt_align,
            "added_at": datetime.now(timezone.utc).isoformat(),
            "results": {
                "kraken_greedy": {
                    "slot": "kraken_greedy",
                    "label": f"Kraken Greedy ({preset})",
                    "backend": "kraken",
                    "model": preset,
                    "mode": "greedy",
                    "text": greedy_txt,
                    "sec": 0.0,
                    "metrics": greedy_metrics,
                },
                "kraken_beam": {
                    "slot": "kraken_beam",
                    "label": f"Kraken CTC Beam ({preset})",
                    "backend": "kraken",
                    "model": preset,
                    "mode": "beam",
                    "text": beam_txt,
                    "sec": round(float(pg.metadata.get("sec", 0.0)) / max(1, len(lines_det)), 3),
                    "metrics": beam_metrics,
                },
            },
        }
        queue["lines"].append(item)
        existing_ids.add(lid)
        added.append(item)

    if added:
        save_arena_queue(queue, data_root)
    return {
        "ok": True,
        "source_id": sid,
        "preset": preset,
        "script": eff_script,
        "folio_total_lines": len(lines_det),
        "candidates_found": len(candidates),
        "added_count": len(added),
        "queue_total": len(queue["lines"]),
        "added_ids": [a["line_id"] for a in added],
    }


def harvest_pack_low_conf_lines(
    pack_id: str,
    *,
    max_folios: int = 5,
    max_lines_per_folio: int = 3,
    max_conf: float = 0.72,
    min_uncertain: int = 3,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Harvest low-confidence line strips with auto-aligned Human GT from an Eval Pack manifest."""
    pack_dir = data_root / "eval" / "packs" / pack_id
    mf = pack_dir / "manifest.json"
    if not mf.exists():
        raise FileNotFoundError(f"Eval pack not found: {mf}")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    items = manifest.get("items") or []

    total_added = 0
    per_folio: list[dict[str, Any]] = []
    processed = 0
    for it in items:
        if processed >= max_folios:
            break
        img_rel = it.get("image_path") or it.get("local_image") or ""
        img_p = Path(img_rel)
        if not img_p.exists():
            cand1 = pack_dir / img_rel
            cand2 = data_root / img_rel
            if cand1.exists():
                img_p = cand1
            elif cand2.exists():
                img_p = cand2
        if not img_p.exists():
            continue
        gt_text = str(it.get("gt_text") or "")
        if not gt_text and it.get("gt_path"):
            gt_p = Path(it["gt_path"]) if Path(it["gt_path"]).is_absolute() else (pack_dir / it["gt_path"])
            if gt_p.exists():
                gt_text = gt_p.read_text(encoding="utf-8", errors="replace")
        script = str(it.get("script") or manifest.get("script") or "hebrew").lower()
        res = harvest_folio_low_conf_lines(
            img_p,
            source_id=str(it.get("item_id") or img_p.stem),
            shelfmark=str(it.get("shelfmark") or it.get("title") or it.get("item_id") or img_p.stem),
            script=script,
            gt_full_text=gt_text,
            region=str(it.get("region") or ""),
            century=str(it.get("century") or ""),
            max_conf=max_conf,
            min_uncertain=min_uncertain,
            max_lines_per_folio=max_lines_per_folio,
            data_root=data_root,
        )
        processed += 1
        total_added += int(res["added_count"])
        per_folio.append(
            {
                "item_id": res["source_id"],
                "added": res["added_count"],
                "candidates": res["candidates_found"],
            }
        )

    queue = load_arena_queue(data_root)
    return {
        "ok": True,
        "pack_id": pack_id,
        "folios_processed": processed,
        "added_count": total_added,
        "queue_total": len(queue["lines"]),
        "per_folio": per_folio,
    }


def _clean_line_output(raw: str, script: str = "") -> str:
    """Sanitize VLM/HTR line output: strip <think>, markdown, commentary labels, and runaway repetition."""
    s = _strip_think(raw or "").strip()
    # Strip fenced blocks
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    # If JSON was accidentally emitted, try extracting text/line
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                for k in ("transcription", "text", "line", "output"):
                    if isinstance(obj.get(k), str) and obj[k].strip():
                        s = obj[k].strip()
                        break
        except Exception:
            pass
    # Strip common English chatter prefixes
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) > 1:
        # Drop meta-header lines like "Transcription:" or "Here is the line:"
        filtered = [
            ln
            for ln in lines
            if not re.match(
                r"^(transcription|transcribed line|output|line|result|here is|note:|translation)\b",
                ln,
                re.I,
            )
        ]
        if filtered:
            # Prefer line containing target script characters for RTL/Greek
            if script == "hebrew":
                heb = [ln for ln in filtered if re.search(r"[\u05D0-\u05EA]", ln)]
                lines = heb or filtered
            elif script == "arabic":
                ar = [ln for ln in filtered if re.search(r"[\u0621-\u064A]", ln)]
                lines = ar or filtered
            elif script == "greek":
                gr = [ln for ln in filtered if re.search(r"[\u0370-\u03FF\u1F00-\u1FFF]", ln)]
                lines = gr or filtered
            else:
                lines = filtered
        s = " ".join(lines[:2]).strip()
    else:
        s = lines[0] if lines else ""

    s = re.sub(r"^(?:transcription|output|line|text)\s*:\s*", "", s, flags=re.I).strip()
    s = s.strip('"\'`“”')
    # Collapse runaway repetition
    s = re.sub(r"(\S.{4,32}?)\1{2,}", r"\1", s).strip()
    return s


def _build_line_vlm_messages(item: dict[str, Any], crop_path: Path, mode: str) -> list[dict[str, Any]]:
    b64 = base64.b64encode(crop_path.read_bytes()).decode("ascii")
    img_url = f"data:image/png;base64,{b64}"
    script = str(item.get("script") or "hebrew").lower()
    script_desc = _SCRIPT_LABELS.get(script, f"{script} historical manuscript")
    era = " · ".join(x for x in [item.get("region", ""), item.get("century", "")] if x)

    if mode == "ocr_direct":
        prompt = (
            f"Transcribe this single cropped line of {script_desc} exactly as written. "
            "Output ONLY the literal transcription in the original script — no translation, no explanation."
        )
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    if mode == "ctc_guided":
        hint = item.get("kraken_hint") or item.get("kraken_beam") or ""
        sys_msg = (
            "You are a paleographic diplomatic transcriber acting as a careful second-opinion referee "
            "on a single cropped line of historical handwriting. "
            "Inspect the ink image closely. Only change characters where the visible ink clearly supports "
            "another letter (especially at bracketed ambiguous candidates like [a/b]). "
            "Resolve EVERY [a/b] bracket to a single concrete character — NEVER leave square brackets in your output. "
            "NEVER translate, modernize, or add commentary. Output ONLY the single transcribed line in its original script."
        )
        user_txt = (
            f"Script: {script_desc}"
            + (f" ({era})" if era else "")
            + f"\nDraft HTR with [a/b] ambiguous glyph positions:\n{hint}\n\n"
            "Return ONLY the best literal transcription of this single line:"
        )
        return [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": user_txt},
                ],
            },
        ]

    # Default: blind single-line diplomatic transcription
    sys_msg = (
        "You are a paleographic diplomatic transcriber reading a single cropped line from a historical manuscript. "
        "Transcribe EVERY visible letter shape faithfully in its original script. "
        "Do NOT translate, modernize spellings, or add any explanation or markdown. "
        "Output ONLY the single transcribed line."
    )
    user_txt = (
        f"Script: {script_desc}"
        + (f" ({era})" if era else "")
        + "\nTranscribe this single manuscript line verbatim (output ONLY the text):"
    )
    return [
        {"role": "system", "content": sys_msg},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_url}},
                {"type": "text", "text": user_txt},
            ],
        },
    ]


def _run_lemonade_single_line(
    item: dict[str, Any],
    crop_path: Path,
    *,
    model_id: str,
    mode: str,
    lemonade_url: str,
    timeout: float = 90.0,
) -> tuple[str, float, str]:
    """Call Lemonade chat completions for a single cropped line image. Returns (text, sec, error)."""
    t0 = time.perf_counter()
    messages = _build_line_vlm_messages(item, crop_path, mode=mode)
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 160,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_budget": 0,
    }
    try:
        with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=timeout, write=20.0, pool=10.0)) as client:
            r = client.post(f"{lemonade_url}/chat/completions", json=payload)
            r.raise_for_status()
            body = r.json()
        msg = body["choices"][0]["message"]
        raw = str(msg.get("content") or "")
        if not raw.strip() and msg.get("reasoning_content"):
            raw = str(msg["reasoning_content"])
        cleaned = _clean_line_output(raw, script=str(item.get("script") or ""))
        return cleaned, round(time.perf_counter() - t0, 3), ""
    except Exception as exc:
        return "", round(time.perf_counter() - t0, 3), f"{type(exc).__name__}: {str(exc)[:180]}"


def _run_kraken_single_line(
    item: dict[str, Any],
    crop_path: Path,
    *,
    preset: str,
    decode_mode: str = "beam",
    data_root: Path = Path("data"),
) -> tuple[str, float, str]:
    """Run an alternate Kraken checkpoint on a single cropped line strip via warm daemon."""
    from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS
    from rediscover.ocr.lexicon import load_script_bigrams, load_script_lexicon

    t0 = time.perf_counter()
    if preset not in KRAKEN_MODELS:
        return "", 0.0, f"Unknown Kraken preset: {preset}"
    m_info = KRAKEN_MODELS[preset]
    script = str(m_info.get("script") or item.get("script") or "hebrew")
    rtl = bool(m_info.get("rtl", script in {"hebrew", "arabic", "persian", "ottoman"}))
    lex_fp = data_root / "corpora" / "pgp" / f"_ocr_lexicon_{script}.json"
    if not lex_fp.exists():
        load_script_lexicon(script, data_root=data_root)
    bg_fp = data_root / "corpora" / "pgp" / f"_ocr_bigrams_{script}.json"
    if not bg_fp.exists():
        load_script_bigrams(script, data_root=data_root)
    try:
        pg = transcribe_page_kraken_warm(
            crop_path,
            page_num=1,
            model_path=m_info["path"],
            script=script,
            rtl=rtl,
            decode_mode=decode_mode,
            lexicon_json=lex_fp if lex_fp.exists() else None,
            bigrams_json=bg_fp if bg_fp.exists() else None,
            beam_width=16,
            alpha_word=0.50,
            gamma_char=0.13,
            beta_space=1.10,
            alpha_bigram=0.45,
            data_root=data_root,
        )
        txt = " ".join(ln.strip() for ln in (pg.text or "").splitlines() if ln.strip())
        return txt, round(time.perf_counter() - t0, 3), ""
    except Exception as exc:
        return "", round(time.perf_counter() - t0, 3), f"{type(exc).__name__}: {str(exc)[:180]}"


def run_arena_sequential_batch(
    model_specs: list[dict[str, Any]],
    *,
    line_ids: list[str] | None = None,
    script_filter: str = "",
    force: bool = False,
    unload_between_models: bool = True,
    keep_last_loaded: bool = True,
    lemonade_url: str | None = None,
    data_root: Path = Path("data"),
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Process queued low-confidence line strips sequentially, one model loaded at a time.

    `model_specs` items look like:
      {"slot": "gemma4_26b_blind", "backend": "lemonade", "model": "Gemma-4-26B-A4B-it-MTP-GGUF", "mode": "blind", "label": "Gemma-4 26B (Blind)"}
      {"slot": "gemma4_26b_guided", "backend": "lemonade", "model": "Gemma-4-26B-A4B-it-MTP-GGUF", "mode": "ctc_guided", "label": "Gemma-4 26B (CTC-Guided)"}
      {"slot": "kraken_arabic_tarima", "backend": "kraken", "preset": "arabic_tarima", "mode": "beam", "label": "Kraken TariMa (Beam)"}
    """
    queue = load_arena_queue(data_root)
    base_dir = arena_dir(data_root)
    target_lines = []
    id_set = set(line_ids) if line_ids else None
    sf = (script_filter or "").strip().lower()
    for item in queue["lines"]:
        if id_set is not None and item["line_id"] not in id_set:
            continue
        if sf and sf != "all" and str(item.get("script") or "").lower() != sf:
            continue
        target_lines.append(item)

    if not target_lines:
        return {"ok": True, "processed_calls": 0, "total_sec": 0.0, "message": "No matching lines in queue.", "summary": summarize_arena_queue(queue)}

    # Group Lemonade specs by underlying model_id so we load each GPU model ONCE, run all its modes, then unload!
    lemonade_groups: list[tuple[str, list[dict[str, Any]]]] = []
    lemonade_group_idx: dict[str, int] = {}
    kraken_specs: list[dict[str, Any]] = []

    for spec in model_specs:
        backend = str(spec.get("backend") or "lemonade").lower()
        if backend == "kraken":
            kraken_specs.append(spec)
        else:
            mid = str(spec.get("model") or "").strip()
            if not mid:
                continue
            if mid not in lemonade_group_idx:
                lemonade_group_idx[mid] = len(lemonade_groups)
                lemonade_groups.append((mid, []))
            lemonade_groups[lemonade_group_idx[mid]][1].append(spec)

    t_batch0 = time.perf_counter()
    processed_calls = 0
    errors: list[str] = []
    run_log: list[dict[str, Any]] = []

    # 1. Run any Kraken alternate checkpoints first (warm daemon, zero GPU swap)
    for spec in kraken_specs:
        preset = str(spec.get("preset") or spec.get("model") or "")
        mode = str(spec.get("mode") or "beam")
        slot = str(spec.get("slot") or f"kraken_{preset}_{mode}")
        label = str(spec.get("label") or f"Kraken {preset} ({mode})")
        t_m0 = time.perf_counter()
        n_done = 0
        for item in target_lines:
            if not force and slot in (item.get("results") or {}) and not item["results"][slot].get("error"):
                continue
            crop_p = base_dir / item["crop_rel"]
            if not crop_p.exists():
                continue
            txt, sec, err = _run_kraken_single_line(item, crop_p, preset=preset, decode_mode=mode, data_root=data_root)
            metrics = score_line_result(txt, str(item.get("script") or "hebrew"), gt_line=str(item.get("gt_line") or ""), data_root=data_root)
            item.setdefault("results", {})[slot] = {
                "slot": slot,
                "label": label,
                "backend": "kraken",
                "model": preset,
                "mode": mode,
                "text": txt,
                "sec": sec,
                "error": err,
                "metrics": metrics,
            }
            processed_calls += 1
            n_done += 1
            if err:
                errors.append(f"{slot}/{item['line_id']}: {err}")
        save_arena_queue(queue, data_root)
        run_log.append({"model": preset, "slot": slot, "lines_run": n_done, "sec": round(time.perf_counter() - t_m0, 2)})

    # 2. Run Lemonade GPU vision models strictly one model loaded at a time!
    if lemonade_groups:
        lem_url = _resolve_reachable_lemonade(lemonade_url)
        # Check which models are currently loaded so we can cleanly unload unrelated models if needed
        for g_idx, (model_id, specs) in enumerate(lemonade_groups):
            # Check if any line actually needs work for this model group
            needed = False
            for spec in specs:
                slot = str(spec.get("slot") or f"{model_id}__{spec.get('mode', 'blind')}")
                for item in target_lines:
                    if force or slot not in (item.get("results") or {}) or item["results"][slot].get("error"):
                        needed = True
                        break
                if needed:
                    break
            if not needed:
                run_log.append({"model": model_id, "status": "cached_skip", "lines_run": 0, "sec": 0.0})
                continue

            if progress_cb:
                progress_cb({"phase": "loading_model", "model": model_id, "group_index": g_idx + 1, "group_total": len(lemonade_groups)})

            t_m0 = time.perf_counter()
            load_err = ""
            try:
                lemonade_load_model(model_id, lemonade_url=lem_url)
            except Exception as exc:
                load_err = f"Load failed for {model_id}: {type(exc).__name__}: {str(exc)[:180]}"
                errors.append(load_err)

            n_done = 0
            if not load_err:
                for spec in specs:
                    mode = str(spec.get("mode") or "blind")
                    slot = str(spec.get("slot") or f"{model_id}__{mode}")
                    label = str(spec.get("label") or f"{model_id} ({mode})")
                    for l_i, item in enumerate(target_lines):
                        if not force and slot in (item.get("results") or {}) and not item["results"][slot].get("error"):
                            continue
                        crop_p = base_dir / item["crop_rel"]
                        if not crop_p.exists():
                            continue
                        if progress_cb:
                            progress_cb(
                                {
                                    "phase": "inferring",
                                    "model": model_id,
                                    "slot": slot,
                                    "line_index": l_i + 1,
                                    "line_total": len(target_lines),
                                    "line_id": item["line_id"],
                                }
                            )
                        txt, sec, err = _run_lemonade_single_line(
                            item,
                            crop_p,
                            model_id=model_id,
                            mode=mode,
                            lemonade_url=lem_url,
                        )
                        metrics = score_line_result(
                            txt,
                            str(item.get("script") or "hebrew"),
                            gt_line=str(item.get("gt_line") or ""),
                            data_root=data_root,
                        )
                        item.setdefault("results", {})[slot] = {
                            "slot": slot,
                            "label": label,
                            "backend": "lemonade",
                            "model": model_id,
                            "mode": mode,
                            "text": txt,
                            "sec": sec,
                            "error": err,
                            "metrics": metrics,
                        }
                        processed_calls += 1
                        n_done += 1
                        if err:
                            errors.append(f"{slot}/{item['line_id']}: {err}")
                    save_arena_queue(queue, data_root)

            is_last = g_idx == len(lemonade_groups) - 1
            if unload_between_models and (not is_last or not keep_last_loaded):
                if progress_cb:
                    progress_cb({"phase": "unloading_model", "model": model_id})
                lemonade_unload_model(model_id, lemonade_url=lem_url)

            run_log.append(
                {
                    "model": model_id,
                    "modes": [str(s.get("mode") or "blind") for s in specs],
                    "lines_run": n_done,
                    "sec": round(time.perf_counter() - t_m0, 2),
                    "error": load_err,
                }
            )

    run_record = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "total_sec": round(time.perf_counter() - t_batch0, 2),
        "processed_calls": processed_calls,
        "models": run_log,
        "error_count": len(errors),
    }
    queue.setdefault("runs", []).insert(0, run_record)
    queue["runs"] = queue["runs"][:25]
    save_arena_queue(queue, data_root)

    return {
        "ok": True,
        "processed_calls": processed_calls,
        "total_sec": run_record["total_sec"],
        "models": run_log,
        "errors": errors[:20],
        "summary": summarize_arena_queue(queue, script_filter=script_filter),
    }


def compute_line_consensus(item: dict[str, Any]) -> dict[str, Any]:
    """Compute cross-model token consensus and agreement ratio for a single queued line."""
    script = str(item.get("script") or "hebrew")
    results = item.get("results") or {}
    # Deduplicate by slot (exclude kraken_greedy so Kraken doesn't double-vote against VLMs)
    voters: dict[str, list[str]] = {}
    for slot, res in results.items():
        if slot == "kraken_greedy":
            continue
        txt = str(res.get("text") or "").strip()
        if not txt or res.get("error"):
            continue
        toks = normalize_ocr_tokens(txt, script)
        if toks:
            voters[slot] = toks
    if len(voters) < 2:
        return {"voter_count": len(voters), "shared_tokens": [], "agreement_ratio": 0.0}

    tok_votes: Counter[str] = Counter()
    for _slot, toks in voters.items():
        for t in set(toks):
            if len(t) >= 2:
                tok_votes[t] += 1
    shared = [tok for tok, cnt in tok_votes.most_common(12) if cnt >= 2]
    all_unique = len(tok_votes)
    ratio = round(len(shared) / max(1, all_unique), 3)
    return {
        "voter_count": len(voters),
        "shared_tokens": shared,
        "agreement_ratio": ratio,
    }


def summarize_arena_queue(queue: dict[str, Any], script_filter: str = "") -> dict[str, Any]:
    """Build per-model aggregate leaderboard across queued lines (optionally filtered by script)."""
    sf = (script_filter or "").strip().lower()
    lines = [
        ln
        for ln in (queue.get("lines") or [])
        if (not sf or sf == "all" or str(ln.get("script") or "").lower() == sf)
    ]
    by_script = Counter(str(ln.get("script") or "unknown") for ln in (queue.get("lines") or []))

    slot_stats: dict[str, dict[str, Any]] = {}
    for ln in lines:
        res_map = ln.get("results") or {}
        beam_res = res_map.get("kraken_beam") or {}
        beam_f1 = (beam_res.get("metrics") or {}).get("tri_f1")
        beam_lex = int((beam_res.get("metrics") or {}).get("lex3", 0))

        for slot, r in res_map.items():
            st = slot_stats.setdefault(
                slot,
                {
                    "slot": slot,
                    "label": r.get("label") or slot,
                    "backend": r.get("backend") or "",
                    "model": r.get("model") or "",
                    "mode": r.get("mode") or "",
                    "n_done": 0,
                    "n_errors": 0,
                    "n_gt": 0,
                    "sum_tri_f1": 0.0,
                    "sum_cer": 0.0,
                    "sum_skel_cer": 0.0,
                    "sum_gt_hits": 0,
                    "sum_lex3": 0,
                    "sum_sec": 0.0,
                    "wins_vs_beam": 0,
                    "losses_vs_beam": 0,
                    "ties_vs_beam": 0,
                },
            )
            if r.get("error"):
                st["n_errors"] += 1
                continue
            st["n_done"] += 1
            st["sum_sec"] += float(r.get("sec", 0.0))
            m = r.get("metrics") or {}
            st["sum_lex3"] += int(m.get("lex3", 0))
            if "tri_f1" in m:
                st["n_gt"] += 1
                f1 = float(m["tri_f1"])
                st["sum_tri_f1"] += f1
                st["sum_cer"] += float(m.get("cer", 0.0))
                st["sum_skel_cer"] += float(m.get("skel_cer", 0.0))
                st["sum_gt_hits"] += int(m.get("gt_word_hits", 0))
                if slot != "kraken_beam" and beam_f1 is not None:
                    if f1 > float(beam_f1) + 0.015:
                        st["wins_vs_beam"] += 1
                    elif f1 < float(beam_f1) - 0.015:
                        st["losses_vs_beam"] += 1
                    else:
                        st["ties_vs_beam"] += 1
            elif slot != "kraken_beam":
                lex = int(m.get("lex3", 0))
                if lex > beam_lex:
                    st["wins_vs_beam"] += 1
                elif lex < beam_lex:
                    st["losses_vs_beam"] += 1
                else:
                    st["ties_vs_beam"] += 1

    leaderboard = []
    for st in slot_stats.values():
        n = max(1, st["n_done"])
        ng = st["n_gt"]
        leaderboard.append(
            {
                "slot": st["slot"],
                "label": st["label"],
                "backend": st["backend"],
                "model": st["model"],
                "mode": st["mode"],
                "n_done": st["n_done"],
                "n_errors": st["n_errors"],
                "n_gt": ng,
                "mean_tri_f1": round(st["sum_tri_f1"] / ng, 4) if ng else None,
                "mean_cer": round(st["sum_cer"] / ng, 4) if ng else None,
                "mean_skel_cer": round(st["sum_skel_cer"] / ng, 4) if ng else None,
                "total_gt_hits": st["sum_gt_hits"],
                "mean_lex3": round(st["sum_lex3"] / n, 2),
                "total_lex3": st["sum_lex3"],
                "mean_sec": round(st["sum_sec"] / n, 2),
                "wins_vs_beam": st["wins_vs_beam"],
                "losses_vs_beam": st["losses_vs_beam"],
                "ties_vs_beam": st["ties_vs_beam"],
            }
        )
    leaderboard.sort(
        key=lambda x: (
            -(x["mean_tri_f1"] if x["mean_tri_f1"] is not None else -1.0),
            -x["mean_lex3"],
        )
    )

    return {
        "total_lines": len(lines),
        "lines_with_gt": sum(1 for ln in lines if ln.get("gt_line")),
        "by_script": dict(by_script),
        "leaderboard": leaderboard,
        "recent_runs": (queue.get("runs") or [])[:10],
    }


def clear_arena_queue(
    *,
    line_ids: list[str] | None = None,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Remove specific line IDs or clear the entire Arena queue (cleaning up orphaned PNG crops)."""
    queue = load_arena_queue(data_root)
    base_dir = arena_dir(data_root)
    if line_ids:
        rm = set(line_ids)
        kept = []
        removed = 0
        for ln in queue["lines"]:
            if ln["line_id"] in rm:
                (base_dir / ln["crop_rel"]).unlink(missing_ok=True)
                removed += 1
            else:
                kept.append(ln)
        queue["lines"] = kept
    else:
        removed = len(queue["lines"])
        for ln in queue["lines"]:
            (base_dir / ln["crop_rel"]).unlink(missing_ok=True)
        queue["lines"] = []
    save_arena_queue(queue, data_root)
    return {"ok": True, "removed": removed, "remaining": len(queue["lines"])}
