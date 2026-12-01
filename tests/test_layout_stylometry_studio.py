"""Regression unit tests for Layout/Straightening, Contrast Sweep, Strict Stylometry, and Standalone OCR Studio Cross-Import."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from rediscover.core.stylometry import StylometryIndex
from rediscover.ocr.layout import (
    analyze_manuscript_layout,
    enhance_patch_variants,
    segment_directional_blocks,
    straighten_curved_block,
)
from rediscover.ocr_studio.router import create_ocr_studio_app


def test_layout_multidirectional_and_straightening() -> None:
    # Build synthetic manuscript with horizontal main body on left and vertical 90deg margin on right
    img = np.full((720, 620, 3), (185, 200, 215), dtype=np.uint8)
    # Horizontal lines on left half (x=30..360)
    for y in range(40, 680, 28):
        for x in range(35, 340, 26):
            cv2.rectangle(img, (x, y), (x + 18, y + 9), (32, 28, 25), -1)
    # Vertical lines on right half (x=420..590)
    for x in range(435, 590, 28):
        for y in range(40, 660, 26):
            cv2.rectangle(img, (x, y), (x + 9, y + 18), (32, 28, 25), -1)

    seg = segment_directional_blocks(img, min_block_area_frac=0.05)
    assert seg["multi_directional"] is True
    kinds = {b.kind for b in seg["blocks"]}
    assert "main_horizontal" in kinds
    assert any(k in kinds for k in ("vertical_block", "curved_margin"))

    # Curved/slanted line straightening reconstructs crisp horizontal word strip
    slanted = np.full((260, 420, 3), (195, 205, 215), dtype=np.uint8)
    for i in range(6):
        cx = 50 + i * 62
        cy = 100 + int(18 * np.sin(i * 0.7))
        cv2.rectangle(slanted, (cx, cy), (cx + 34, cy + 12), (28, 25, 22), -1)
    st = straighten_curved_block(slanted, rtl=True)
    assert st["word_count"] >= 4
    assert st["straightened_bgr"].shape[0] >= 32

    # Contrast sweep produces all 6 variants & improves legibility on faded text
    faded = np.full((200, 240, 3), (165, 175, 185), dtype=np.uint8)
    for y in range(30, 170, 26):
        cv2.line(faded, (20, y), (220, y), (138, 145, 152), 4)
    sw = enhance_patch_variants(faded)
    assert len(sw["variants"]) >= 11
    assert "blue_sauvola" in sw["variants"]
    assert sw["best_score"] >= sw["raw_score"]


def test_stylometry_abstention_and_studio_cross_import(tmp_path: Path) -> None:
    # 1. Stylometry abstains on short texts (<45 tokens)
    idx = StylometryIndex()
    res = idx.find_same_author_candidates(text="שלום רב לכבוד אדוני היקר", top_k=5)
    assert res["status"] == "abstained"

    # 2. Standalone OCR Studio cross-import into both Explorer DB & Social DB
    data_root = tmp_path / "data"
    (data_root / "scans" / "sample_ms").mkdir(parents=True)
    sample_img = np.full((240, 240, 3), (190, 200, 210), dtype=np.uint8)
    cv2.putText(sample_img, "TEST", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (30, 30, 30), 3)
    cv2.imwrite(str(data_root / "scans" / "sample_ms" / "folio_0001.jpg"), sample_img)

    exp_db = tmp_path / "rediscover.db"
    conn = sqlite3.connect(str(exp_db))
    conn.execute(
        "CREATE TABLE documents (doc_id TEXT PRIMARY KEY, uri TEXT, title TEXT, author TEXT, date_ah INTEGER, region TEXT, genre TEXT, domain TEXT, source_type TEXT, token_count INTEGER, metadata_json TEXT, date_ce INTEGER)"
    )
    conn.execute(
        "CREATE TABLE passages (passage_id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, seq_idx INTEGER, heading TEXT, page_ref TEXT, raw_text TEXT)"
    )
    conn.commit()
    conn.close()

    soc_db = tmp_path / "social.db"
    app = create_ocr_studio_app(data_root=data_root, db_path=exp_db, social_db_path=soc_db)
    # Invoke route endpoints directly (avoids anyio/TestClient sandbox portal blocking on Windows)
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    assert routes["/"]().status_code == 200
    assert routes["/api/studio/scans"](pool="all")["count"] == 1

    from rediscover.ocr_studio.router import CrossImportExplorerReq, CrossImportSocialReq
    r_exp = routes["/api/studio/cross-import/explorer"](
        CrossImportExplorerReq(doc_id="studio_test_1", title="Test Folio", text="Block one text\n\nBlock two text")
    )
    assert r_exp["ok"] is True and r_exp["passages_imported"] == 2

    r_soc = routes["/api/studio/cross-import/social"](
        CrossImportSocialReq(letter_id="studio:test_1", title="Test Letter", text="שלום רב", translation="Much peace")
    )
    assert r_soc["ok"] is True
