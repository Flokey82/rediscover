"""Curate the `tricky_gauntlet` special benchmark pack & run a Writing Chaos + Missed-Ink audit across campaigns."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rediscover.ocr.layout import (
    _load_bgr,
    detect_and_level_tilted_scrap,
    detect_bifolium_gutter,
    erase_non_parchment_mat,
    isolate_parchment_clean,
    measure_writing_chaos,
)

DATA_ROOT = Path("data")
PACK_DIR = DATA_ROOT / "eval" / "packs" / "tricky_gauntlet"
AUDIT_OUT = DATA_ROOT / "eval" / "chaos_and_missed_ink_audit.json"

# Hand-curated core tricky manuscripts covering every real-world paleographic failure mode
CURATED_CORE: list[dict[str, str]] = [
    {
        "item_id": "pgp_3044",
        "shelfmark": "T-S 10J6.5",
        "image_path": "data/scans/med_pgp_3044/folio_0001.jpg",
        "category": "multi_directional_margins",
        "notes": "Main horizontal body + diagonal (+52°) & vertical (+79°) right-hand margins (has PGP GT)",
    },
    {
        "item_id": "pgp_9121",
        "shelfmark": "CUL Or.1080 J24",
        "image_path": "data/scans/med_pgp_9121/folio_0001.jpg",
        "category": "curved_wrapping_margins",
        "notes": "Long letter with wrapping right & top marginalia (has PGP GT)",
    },
    {
        "item_id": "pgp_12259",
        "shelfmark": "ENA NS 8.12",
        "image_path": "data/scans/dent_med_pgp_12259/folio_0001.jpg",
        "category": "tilted_stained_scrap",
        "notes": "Tilted -44.1° on JTS graph paper + faint brown ink on amber water stains",
    },
    {
        "item_id": "pgp_12774",
        "shelfmark": "ENA NS 59.20",
        "image_path": "data/scans/dent_med_pgp_12774/folio_0001.jpg",
        "category": "tilted_landscape_scrap",
        "notes": "Tilted -27.5° landscape scrap on graph paper",
    },
    {
        "item_id": "pgp_18710",
        "shelfmark": "T-S 16.270",
        "image_path": "data/scans/dent_med_pgp_18710/folio_0001.jpg",
        "category": "dense_cursive_crowded",
        "notes": "33 tight lines of rapid Oriental/Maghrebi Judaeo-Arabic cursive with extreme ligatures & ring symbols",
    },
    {
        "item_id": "pgp_20487",
        "shelfmark": "T-S Ar.30.99",
        "image_path": "data/scans/dent_med_pgp_20487/folio_0001.jpg",
        "category": "chaotic_multidir_scratchpad",
        "notes": "Portrait folded apothecary notebook: horizontal recipes on top 2/3, 90° vertical recipes across bottom 1/3",
    },
    {
        "item_id": "pgp_21179",
        "shelfmark": "T-S Ar.47.145",
        "image_path": "data/scans/dent_med_pgp_21179/folio_0001.jpg",
        "category": "bifolium_facing_pages",
        "notes": "Open 2-page bifolium spread (19 lines faded left leaf, 12 lines crisp right leaf + vertical right margin)",
    },
    {
        "item_id": "pgp_20345",
        "shelfmark": "T-S Ar.30.222",
        "image_path": "data/scans/dent_med_pgp_20345/folio_0001.jpg",
        "category": "bifolium_upside_down_leaf",
        "notes": "Bifolium with upright right leaf + UPSIDE-DOWN 180° left leaf + Arabic top marginalia",
    },
    {
        "item_id": "pgp_19756",
        "shelfmark": "Or.1080 4.35",
        "image_path": "data/scans/dent_med_pgp_19756/folio_0001.jpg",
        "category": "bifolium_90deg_leaf",
        "notes": "L-shaped bifolium: horizontal left leaf + 90° vertical right leaf",
    },
    {
        "item_id": "pgp_19744",
        "shelfmark": "Or.1080 4.12",
        "image_path": "data/scans/dent_med_pgp_19744/folio_0001.jpg",
        "category": "bifolium_torn_spine_latin",
        "notes": "Severely water-stained Romance/Latin medical bifolium with torn sewing-hole spine",
    },
    {
        "item_id": "pgp_18527",
        "shelfmark": "T-S AS 184.187",
        "image_path": "data/scans/dent_med_pgp_18527/folio_0001.jpg",
        "category": "wrong_script_in_genizah",
        "notes": "Pure Arabic-script medical folio sitting inside a Hebrew Genizah batch",
    },
    {
        "item_id": "pgp_577",
        "shelfmark": "Bodl. MS heb. d 66/50",
        "image_path": "data/scans/join_pgp_577_partA/folio_0001.jpg",
        "category": "washed_out_faded_center",
        "notes": "Severe contrast drop & show-through (has PGP GT)",
    },
]


def _load_gt_lookup() -> dict[str, str]:
    gt_map: dict[str, str] = {}
    for mp in (DATA_ROOT / "eval" / "packs").glob("*/manifest.json"):
        if mp.parent.name == "tricky_gauntlet":
            continue
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            for it in m.get("items") or []:
                if it.get("gt_text"):
                    gt_map[str(it.get("item_id"))] = str(it["gt_text"])
        except Exception:
            continue
    return gt_map


def main() -> None:
    # 1. Collect OCR word counts from all 3 Genizah medical campaigns (150 fragments!)
    ocr_by_id: dict[str, dict[str, Any]] = {}
    for cname in ("dent50_genizah_medical", "dent50_genizah_medical_b2", "dent50_genizah_medical_b3"):
        cf = DATA_ROOT / "eval" / "campaigns" / f"{cname}.json"
        if not cf.exists():
            continue
        data = json.loads(cf.read_text(encoding="utf-8"))
        for r in data.get("results") or []:
            iid = str(r.get("item_id") or "")
            if iid:
                ocr_by_id[iid] = {
                    "campaign": cname,
                    "shelfmark": r.get("shelfmark") or iid,
                    "image_path": r.get("image_path") or "",
                    "ocr_words": int(r.get("word_count") or len(str(r.get("text") or "").split())),
                    "lex3": int(r.get("lex3") or 0),
                    "conf": float(r.get("confidence") or 0.0),
                    "stage": str(r.get("highest_stage") or ""),
                }

    # 2. Measure Writing Chaos + Missed-Ink Coverage across every scanned Genizah medical manuscript + neat Latin anchor!
    audit_rows: list[dict[str, Any]] = []
    # Include a crisp Latin codex anchor to show NEAT_BOOKHAND calibration
    anchors = [
        ("anchor_latin_csg751", "St. Gallen Cod. Sang. 751 p.40", Path("data/scans/dent_lat_csg_751_p040/folio_0001.jpg"), 340),
    ]
    for iid, sm, p, wcnt in anchors:
        if p.exists():
            bgr = _load_bgr(p)
            p0, m0, _ = isolate_parchment_clean(bgr)
            p1 = erase_non_parchment_mat(p0, m0)
            p2, m2, _ = detect_and_level_tilted_scrap(p1, m0)
            ch = measure_writing_chaos(p2, m2, ocr_word_count=wcnt)
            audit_rows.append({"item_id": iid, "shelfmark": sm, "image_path": str(p).replace("\\", "/"), "ocr_words": wcnt, "lex3": 120, "conf": 0.96, **ch})

    for iid, info in sorted(ocr_by_id.items()):
        p = Path(info["image_path"])
        if not p.exists():
            # Fallback to data/scans/dent_med_<iid>/folio_0001.jpg
            p = DATA_ROOT / "scans" / f"dent_med_{iid}" / "folio_0001.jpg"
        if not p.exists():
            continue
        bgr = _load_bgr(p)
        p0, m0, _ = isolate_parchment_clean(bgr)
        p1 = erase_non_parchment_mat(p0, m0)
        p2, m2, deg = detect_and_level_tilted_scrap(p1, m0)
        bif = detect_bifolium_gutter(p2, m2)
        ch = measure_writing_chaos(p2, m2, ocr_word_count=info["ocr_words"])
        audit_rows.append(
            {
                "item_id": iid,
                "shelfmark": info["shelfmark"],
                "campaign": info["campaign"],
                "image_path": str(p).replace("\\", "/"),
                "ocr_words": info["ocr_words"],
                "lex3": info["lex3"],
                "conf": round(info["conf"], 3),
                "deskew_deg": deg,
                "is_bifolium": bif["is_bifolium"],
                **ch,
            }
        )

    # Sort & summarize
    missed = [
        r for r in audit_rows
        if r.get("missed_writing_alert") and r["est_word_blobs"] >= 45 and r["ocr_words"] <= 20
    ]
    missed.sort(key=lambda r: -(r["est_word_blobs"] - r["ocr_words"]))
    chaotic = sorted(audit_rows, key=lambda r: -r["chaos_score"])

    print(f"Audited {len(audit_rows)} manuscripts for Writing Chaos & Missed-Ink Coverage!")
    anchor_r = [r for r in audit_rows if r["item_id"] == "anchor_latin_csg751"]
    if anchor_r:
        a = anchor_r[0]
        print(f"  [Neat Anchor] {a['shelfmark']}: chaos={a['chaos_score']} ({a['chaos_tier']}), blobs={a['est_word_blobs']}, ocr={a['ocr_words']}")

    print("\n=== TOP 10 MOST CHAOTIC WRITINGS ===")
    for r in chaotic[:10]:
        print(
            f"  {r['item_id']:10s} ({r['shelfmark'][:18]:18s}) chaos={r['chaos_score']:.3f} [{r['chaos_tier']:19s}] "
            f"blobs={r['est_word_blobs']:3d} ocr={r['ocr_words']:3d} lex3={r['lex3']:2d} comp={r['components']}"
        )

    print(f"\n=== TOP 10 MISSED-INK MISMATCHES (Heavy Writing Blobs Yet Few OCR Words: {len(missed)} total) ===")
    for r in missed[:10]:
        print(
            f"  {r['item_id']:10s} ({r['shelfmark'][:18]:18s}) blobs={r['est_word_blobs']:3d} -> ocr={r['ocr_words']:2d} "
            f"(capture={r['word_capture_ratio']:.2f}) chaos={r['chaos_score']:.3f} [{r['chaos_tier']}] conf={r['conf']:.2f}"
        )

    # 3. Build `tricky_gauntlet` special benchmark pack (12 curated core + top 4 auto-discovered Missed-Ink suspects!)
    gt_map = _load_gt_lookup()
    pack_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    audit_by_id = {r["item_id"]: r for r in audit_rows}

    def _add_item(entry: dict[str, Any]) -> None:
        iid = entry["item_id"]
        if iid in seen_ids or not Path(entry["image_path"]).exists():
            return
        seen_ids.add(iid)
        a = audit_by_id.get(iid)
        if a is None:
            bgr = _load_bgr(entry["image_path"])
            p0, m0, _ = isolate_parchment_clean(bgr)
            p1 = erase_non_parchment_mat(p0, m0)
            p2, m2, _ = detect_and_level_tilted_scrap(p1, m0)
            a = measure_writing_chaos(p2, m2)
        pack_items.append(
            {
                "item_id": iid,
                "pgpid": iid.replace("pgp_", "") if iid.startswith("pgp_") else "",
                "shelfmark": entry["shelfmark"],
                "image_path": entry["image_path"],
                "gt_text": gt_map.get(iid, ""),
                "language": "Judaeo-Arabic / Mixed",
                "script": "arabic" if entry.get("category") == "wrong_script_in_genizah" else "hebrew",
                "region": "Cairo Genizah",
                "century": "Medieval",
                "genre": entry["category"],
                "condition": entry["category"],
                "notes": entry["notes"],
                "chaos_score": a["chaos_score"],
                "chaos_tier": a["chaos_tier"],
                "est_word_blobs": a["est_word_blobs"],
            }
        )

    for c in CURATED_CORE:
        _add_item(c)
    for m in missed:
        if len(pack_items) >= 16:
            break
        _add_item(
            {
                "item_id": m["item_id"],
                "shelfmark": m["shelfmark"],
                "image_path": m["image_path"],
                "category": "high_ink_low_words_missed",
                "notes": f"Auto-flagged missed-ink mismatch: ~{m['est_word_blobs']} visible word blobs vs only {m['ocr_words']} OCR words (chaos={m['chaos_score']})",
            }
        )

    PACK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "pack_id": "tricky_gauntlet",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": "Curated paleographic stress-test pack covering multi-directional margins, tilted stained scraps, bifolia (incl. 180° & 90° leaves), chaotic scratchpads, dense ligatured cursive, wrong-script sheets, and high-ink/low-word missed-writing suspects.",
        "item_count": len(pack_items),
        "items": pack_items,
    }
    (PACK_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    AUDIT_OUT.write_text(
        json.dumps(
            {
                "total_audited": len(audit_rows),
                "missed_writing_count": len(missed),
                "top_chaotic": chaotic[:15],
                "top_missed_ink": missed[:20],
                "rows": audit_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved tricky_gauntlet ({len(pack_items)} items) -> {PACK_DIR / 'manifest.json'}")
    print(f"Saved full chaos & missed-ink audit -> {AUDIT_OUT}")


if __name__ == "__main__":
    main()
