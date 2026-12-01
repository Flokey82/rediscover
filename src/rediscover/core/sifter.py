"""Scan Sifter: discover, visually triage, and classify untranscribed/unclassified open IIIF manuscript scans.

Indexes tens of thousands of untranscribed Cairo Genizah fragments with live Cambridge CUDL / Bodleian IIIF
manifests from `data/corpora/pgp/documents.csv` (excluding fragments that already have transcriptions in
`pgp-text-main.zip`), plus Wellcome Collection medical miscellanies, and supports local Lemonade Vision
pre-classification.
"""

from __future__ import annotations

import csv
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import httpx

from rediscover.core.store import RediscoverStore

_PGP_CACHE: dict[str, Any] | None = None

_MED_KEYWORDS = (
    "medic", "prescrip", "pharmac", "herb", "drug", "materia", "recipe",
    "physician", "remedy", "tibb", "potion", "illness", "doctor",
    "eye", "salve", "botan", "disease",
)
_CHEM_KEYWORDS = (
    "alchem", "elixir", "mercury", "sulfur", "sulphur", "vitriol", "alum",
    "alkali", "distill", "glass", "pigment", "ink", "cinnabar", "borax", "ammoniac",
)
_COOK_KEYWORDS = (
    "cook", "bread", "wine", "cheese", "sugar", "honey", "spices", "spice",
    "food", "kitchen", "diet", "sweet", "oil", "vinegar", "confection",
)
_TEXTILE_DYE_KEYWORDS = (
    "silk", "linen", "flax", "indigo", "purple", "dye", "dyer", "cloth",
    "wool", "weaver", "garment", "crimson", "kermes", "lac", "madder",
)
_CRAFT_METAL_KEYWORDS = (
    "gold", "silver", "copper", "iron", "tin", "lead", "smith", "jewel",
    "paper", "parchment", "leather", "perfume", "soap", "wax", "brass", "steel", "workshop",
)


def _extract_first_iiif(raw: str) -> str:
    for part in (raw or "").replace(";", ",").split(","):
        u = part.strip()
        if u.startswith("http://") or u.startswith("https://"):
            return u
    return ""


def _load_pgp_untranscribed_pool(data_root: Path) -> dict[str, Any]:
    """Load and cache untranscribed PGP fragments that have live open IIIF manifest URLs."""
    global _PGP_CACHE
    pgp_dir = data_root / "corpora" / "pgp"
    csv_path = pgp_dir / "documents.csv"
    zip_path = pgp_dir / "pgp-text-main.zip"
    if not csv_path.exists():
        return {"rows": [], "counts": {"total_untranscribed_iiif": 0, "unclassified": 0, "arabic_script": 0, "medical_untrans": 0, "paraliterary_lists": 0}}

    mtime = csv_path.stat().st_mtime
    if _PGP_CACHE is not None and _PGP_CACHE.get("mtime") == mtime and _PGP_CACHE.get("path") == str(csv_path):
        return _PGP_CACHE

    has_transcription: set[str] = set()
    if zip_path.exists():
        try:
            with zipfile.ZipFile(zip_path) as zf:
                for name in zf.namelist():
                    if name.endswith(".txt") and "transcription" in name.lower():
                        stem = name.rsplit("/", 1)[-1].split("_", 1)[0]
                        if stem.upper().startswith("PGPID"):
                            has_transcription.add(stem[5:])
                        else:
                            has_transcription.add(stem)
        except Exception:
            pass

    rows: list[dict[str, Any]] = []
    counts = {
        "total_untranscribed_iiif": 0,
        "unclassified": 0,
        "arabic_script": 0,
        "medical_untrans": 0,
        "alchemy_chemistry": 0,
        "cooking_food": 0,
        "textiles_dyes": 0,
        "metals_crafts": 0,
        "paraliterary_lists": 0,
    }
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            pgpid = str(r.get("pgpid") or "").strip()
            if not pgpid or pgpid in has_transcription:
                continue
            iiif_url = _extract_first_iiif(r.get("iiif_urls") or "")
            if not iiif_url:
                continue
            doc_type = str(r.get("type") or "").strip()
            desc = str(r.get("description") or "").strip()
            tags = str(r.get("tags") or "").strip()
            langs = str(r.get("languages_primary") or "").strip()
            langs_sec = str(r.get("languages_secondary") or "").strip()
            shelfmark = str(r.get("shelfmark") or "").strip()
            region = str(r.get("region") or "").strip()
            pgp_url = str(r.get("url") or "").strip()

            blob = f"{doc_type} {tags} {desc}".lower()
            is_unclassified = (
                doc_type.lower() in {"", "unknown", "unidentified", "miscellaneous"}
                or len(desc) < 20
                or "unidentified" in desc.lower()
            )
            is_arabic = "arabic" in langs.lower() and "judaeo-arabic" not in langs.lower()
            is_medical = any(k in blob for k in _MED_KEYWORDS)
            is_chem = any(k in blob for k in _CHEM_KEYWORDS)
            is_cook = any(k in blob for k in _COOK_KEYWORDS)
            is_textile = any(k in blob for k in _TEXTILE_DYE_KEYWORDS)
            is_craft = any(k in blob for k in _CRAFT_METAL_KEYWORDS)
            is_paraliterary = doc_type in {"Paraliterary text", "List or table"}

            counts["total_untranscribed_iiif"] += 1
            if is_unclassified:
                counts["unclassified"] += 1
            if is_arabic:
                counts["arabic_script"] += 1
            if is_medical:
                counts["medical_untrans"] += 1
            if is_chem:
                counts["alchemy_chemistry"] += 1
            if is_cook:
                counts["cooking_food"] += 1
            if is_textile:
                counts["textiles_dyes"] += 1
            if is_craft:
                counts["metals_crafts"] += 1
            if is_paraliterary:
                counts["paraliterary_lists"] += 1

            rows.append(
                {
                    "scan_id": f"pgp:{pgpid}",
                    "pgpid": pgpid,
                    "source": "pgp_genizah",
                    "shelfmark": shelfmark or f"PGPID {pgpid}",
                    "title": f"{shelfmark} (PGPID {pgpid})" if shelfmark else f"Genizah Fragment PGPID {pgpid}",
                    "manifest_url": iiif_url,
                    "external_url": pgp_url or f"https://geniza.princeton.edu/en/documents/{pgpid}/",
                    "orig_type": doc_type or "(Unclassified)",
                    "languages": langs + (f" / {langs_sec}" if langs_sec else ""),
                    "region": region,
                    "tags": tags,
                    "description": desc,
                    "is_unclassified": is_unclassified,
                    "is_arabic": is_arabic,
                    "is_medical": is_medical,
                    "is_chem": is_chem,
                    "is_cook": is_cook,
                    "is_textile": is_textile,
                    "is_craft": is_craft,
                    "is_paraliterary": is_paraliterary,
                }
            )

    _PGP_CACHE = {"mtime": mtime, "path": str(csv_path), "rows": rows, "counts": counts}
    return _PGP_CACHE


def get_sifter_deck(
    store: RediscoverStore,
    data_root: Path,
    deck: str = "unclassified",
    language: str = "",
    unreviewed_only: bool = True,
    search: str = "",
    limit: int = 30,
    offset: int = 0,
) -> dict[str, Any]:
    """Return a filtered slice of untranscribed/unclassified open IIIF scans ready to sift."""
    pool = _load_pgp_untranscribed_pool(data_root)
    reviewed_map = {
        r["scan_id"]: r for r in store.list_scan_classifications(limit=10000)
    }

    if deck == "wellcome_miscellany":
        from rediscover.ocr.iiif import search_wellcome_manuscripts

        q = search.strip() or "medicine miscellany"
        lang_code = {"Arabic": "ara", "Persian": "per", "Latin": "lat", "Hebrew": "heb"}.get(language, "ara")
        hits = search_wellcome_manuscripts(query=q, language=lang_code, limit=min(20, limit))
        items = []
        for h in hits:
            sid = f"wellcome:{h['work_id']}"
            if unreviewed_only and sid in reviewed_map:
                continue
            items.append(
                {
                    "scan_id": sid,
                    "source": "wellcome",
                    "shelfmark": h["work_id"],
                    "title": h["title"],
                    "manifest_url": h["manifest_url"],
                    "external_url": f"https://wellcomecollection.org/works/{h['work_id']}",
                    "orig_type": "Wellcome Manuscript",
                    "languages": language or "Arabic",
                    "region": "",
                    "tags": ", ".join(h.get("contributors") or []),
                    "description": "",
                    "existing_classification": reviewed_map.get(sid),
                }
            )
        return {
            "deck": deck,
            "pool_counts": pool["counts"],
            "classified_stats": store.get_scan_classification_stats(),
            "deck_total": len(items),
            "offset": 0,
            "items": items[:limit],
        }

    q_low = search.strip().lower()
    lang_low = language.strip().lower()
    matched: list[dict[str, Any]] = []
    for r in pool["rows"]:
        if deck == "unclassified" and not r["is_unclassified"]:
            continue
        elif deck == "arabic_script" and not r["is_arabic"]:
            continue
        elif deck == "medical_untrans" and not r["is_medical"]:
            continue
        elif deck == "alchemy_chemistry" and not r["is_chem"]:
            continue
        elif deck == "cooking_food" and not r["is_cook"]:
            continue
        elif deck == "textiles_dyes" and not r["is_textile"]:
            continue
        elif deck == "metals_crafts" and not r["is_craft"]:
            continue
        elif deck == "paraliterary_lists" and not r["is_paraliterary"]:
            continue

        if lang_low:
            if lang_low == "arabic" and not r["is_arabic"]:
                continue
            elif lang_low != "arabic" and lang_low not in r["languages"].lower():
                continue

        if unreviewed_only and r["scan_id"] in reviewed_map:
            continue

        if q_low and q_low not in f"{r['shelfmark']} {r['description']} {r['tags']} {r['orig_type']} {r['region']}".lower():
            continue

        matched.append({**r, "existing_classification": reviewed_map.get(r["scan_id"])})

    return {
        "deck": deck,
        "pool_counts": pool["counts"],
        "classified_stats": store.get_scan_classification_stats(),
        "deck_total": len(matched),
        "offset": offset,
        "items": matched[offset : offset + limit],
    }


VISION_CLASSIFY_PROMPT = """You are a paleographer and manuscript archivist quickly triaging an UNTRANSCRIBED historical manuscript scan across medicine, cooking, alchemy/chemistry, crafts/pigments/dyes/metals, trade inventories, and general literature.
Examine the image carefully (layout, script, headings, tables/columns, diagrams, ink condition) and classify what it appears to be.
Attempt to read any clearly or partially legible words/phrases in their original script AND translate every recognized word/phrase into English when possible.
Never fabricate whole sentences if unreadable — be honest about damage while still reporting and translating any characters/words you CAN make out.

Return ONLY a valid JSON object:
{
  "category": "one of: medical_recipe, cooking_food, alchemy_chemistry, craft_dye_metal, drug_list, treatise, letter, legal, literary, non_medical, damaged_unreadable",
  "script": "e.g. Arabic (Naskh), Arabic (Maghrebi), Hebrew / Judaeo-Arabic, Latin, Greek, Syriac, Mixed, or Unclear",
  "legibility": "high | medium | low",
  "contains_medical_or_botanical": true or false,
  "contains_technical_recipe": true or false,
  "summary": "1-2 concise sentences describing what you visually see (layout, columns, rubrics, any legible recipe/ingredient/craft/chemical/trade cues, condition).",
  "sample_words": [
    {"text": "original script word/phrase", "transliteration": "Latin transliteration", "translation": "English translation or '?' if uncertain"}
  ],
  "partial_translation": "Best-effort English translation of any legible lines/phrases visible on the fragment (empty string if truly unreadable)."
}"""


def classify_scan_with_vision(
    image_url: str,
    router: Any,
    model: str | None = None,
    metadata_hint: dict[str, Any] | None = None,
    auto_rotate: bool = True,
    dual_view: bool = True,
) -> dict[str, Any]:
    """Run a fast local Lemonade Vision classification pass on an untranscribed manuscript folio.

    Uses auto-crop, orientation detection (`0/90/180/270`), dual-view stain removal (`bg_div_red_clahe`),
    and optional archival metadata hinting so sideways/stained fragments are read accurately.
    """
    import base64
    from rediscover.core.llm.client import extract_json_object
    from rediscover.ocr.adapters.lemonade_vision import (
        _format_metadata_hint_block,
        detect_orientation_vlm,
    )
    from rediscover.ocr.preprocess import prepare_vlm_views

    dl_models = router.list_downloaded_models()
    vis_ids = [m["id"] for m in dl_models if "vision" in (m.get("labels") or [])]
    if not vis_ids:
        raise ValueError("No vision-capable models are downloaded on Lemonade Server.")
    chosen = (model or "").strip() or None
    if chosen and chosen not in vis_ids:
        raise ValueError(f"Model '{chosen}' is text-only (no 'vision' label). Pick a 👁 vision model.")
    if not chosen:
        chosen = router.pick_best_model(role="vision")

    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        resp = client.get(image_url.strip())
        resp.raise_for_status()
        img_bytes = resp.content

    rot_deg = 0
    ori_info: dict[str, Any] | None = None
    views: dict[str, Any] | None = None
    tmp_path: Path | None = None
    try:
        fd, tname = tempfile.mkstemp(suffix=".jpg", prefix="rediscover_sift_")
        os.close(fd)
        tmp_path = Path(tname)
        tmp_path.write_bytes(img_bytes)
        if auto_rotate:
            ori_info = detect_orientation_vlm(tmp_path, router=router, model=chosen)
            rot_deg = int(ori_info.get("rotate_cw_deg", 0))
        views = prepare_vlm_views(tmp_path, rotation_deg=rot_deg, recipe="bg_div_red_clahe", deskew=True, max_dim=1600)
    except Exception:
        views = None
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    meta_block = _format_metadata_hint_block(metadata_hint)
    user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Classify this untranscribed manuscript fragment scan. "
                + (
                    "Image 1 is the cropped upright color parchment; Image 2 is a stain-removed high-contrast view — use both together. "
                    if (views is not None and dual_view)
                    else ""
                )
                + f"Return ONLY the JSON object.{meta_block}"
            ),
        }
    ]
    if views is not None:
        user_content.append(
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(views["color_jpeg"]).decode("ascii")}}
        )
        if dual_view:
            user_content.append(
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(views["enhanced_jpeg"]).decode("ascii")}}
            )
    else:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    payload = {
        "model": chosen,
        "messages": [
            {"role": "system", "content": VISION_CLASSIFY_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.15,
        "frequency_penalty": 0.25,
        "max_tokens": 900,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    parts: list[str] = []
    with httpx.Client(timeout=router.timeout) as client:
        with client.stream(
            "POST",
            f"{router.lemonade_url}/chat/completions",
            headers=router._lemonade_headers(),
            json=payload,
        ) as sresp:
            sresp.raise_for_status()
            for raw_line in sresp.iter_lines():
                line = (raw_line or "").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    import json as _json
                    ch = _json.loads(d)
                    delta = ((ch.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                    if delta:
                        parts.append(delta)
                except Exception:
                    continue

    raw_text = "".join(parts).strip()
    parsed = extract_json_object(raw_text)
    raw_sw = parsed.get("sample_words") if isinstance(parsed.get("sample_words"), list) else []
    norm_sw: list[dict[str, str]] = []
    for item in raw_sw[:8]:
        if isinstance(item, dict):
            txt = str(item.get("text") or item.get("word") or item.get("original") or "").strip()
            tr = str(item.get("transliteration") or "").strip()
            eng = str(item.get("translation") or item.get("english") or item.get("gloss") or "").strip()
            if txt or eng:
                norm_sw.append({"text": txt, "transliteration": tr, "translation": eng})
        elif str(item).strip():
            norm_sw.append({"text": str(item).strip(), "transliteration": "", "translation": ""})
    return {
        "model_used": chosen,
        "category": str(parsed.get("category") or "non_medical").strip(),
        "script": str(parsed.get("script") or (ori_info or {}).get("script") or "Unclear").strip(),
        "legibility": str(parsed.get("legibility") or "medium").strip().lower(),
        "contains_medical_or_botanical": bool(parsed.get("contains_medical_or_botanical", False)),
        "contains_technical_recipe": bool(parsed.get("contains_technical_recipe", parsed.get("contains_medical_or_botanical", False))),
        "summary": str(parsed.get("summary") or "").strip(),
        "sample_words": norm_sw,
        "partial_translation": str(parsed.get("partial_translation") or "").strip(),
        "rotation_deg": rot_deg,
        "deskew_deg": (views["meta"]["deskew_deg"] if views else 0.0),
        "dual_view": bool(views is not None and dual_view),
        "has_rotated_marginalia": bool((ori_info or {}).get("has_rotated_marginalia", False)),
        "marginalia_note": str((ori_info or {}).get("marginalia_note") or ""),
    }
