"""Wave 5 Pipeline Quick Wins regression tests:
1. Automatic bifolium spread splitting inside `escalate_ocr_page()` (incl. bound-codex dark spine shadows).
2. CTC Beam coherence / hallucination gate (`avg token length` + `non-stopword ratio` + `CTC entropy`).
3. Block / layer-level ONNX routing for bilingual pages (Greek+Latin, Hebrew+Arabic).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.ctc_beam import compute_ctc_entropy, ctc_prefix_beam_decode
from rediscover.ocr.escalation import (
    escalate_ocr_page,
    extract_spatial_script_blocks,
    route_blocks_and_layers_onnx,
)
from rediscover.ocr.layout import (
    detect_bifolium_gutter,
    erase_non_parchment_mat,
    isolate_parchment_clean,
)
from rediscover.ocr.lexicon import evaluate_ctc_coherence_gate
from rediscover.ocr.schema import OcrLine, OcrPage


def _make_bound_bifolium_image(w: int = 1200, h: int = 820, with_spine_shadow: bool = True) -> np.ndarray:
    """Synthesize an open 2-page bound codex spread with a broad dark vertical gutter shadow."""
    img = np.full((h, w, 3), (196, 212, 224), dtype=np.uint8)
    # Broad low-frequency dark vertical binding shadow in center (~60px wide)
    if with_spine_shadow:
        cx = w // 2
        xs = np.arange(w, dtype=np.float32)
        shadow = np.exp(-0.5 * ((xs - cx) / 28.0) ** 2) * 70.0
        img = np.clip(img.astype(np.float32) - shadow[None, :, None], 25, 255).astype(np.uint8)
    # Crisp text lines on left leaf and right leaf, leaving gutter clear of horizontal strokes
    for y in range(85, h - 70, 38):
        for x0 in range(70, w // 2 - 90, 46):
            cv2.line(img, (x0, y), (x0 + 34, y + (y % 3 - 1)), (32, 34, 38), 3)
        for x0 in range(w // 2 + 80, w - 95, 46):
            cv2.line(img, (x0, y), (x0 + 34, y + (y % 3 - 1)), (32, 34, 38), 3)
    return img


def test_bifolium_auto_split_wired_into_escalate_ocr_page(tmp_path: Path) -> None:
    """Open bound-codex spread with dark spine shadow splits automatically inside escalate_ocr_page()."""
    spread = _make_bound_bifolium_image(with_spine_shadow=True)
    img_p = tmp_path / "wellcome_spread.jpg"
    cv2.imwrite(str(img_p), spread)

    seen_widths: list[int] = []

    def _fake_runner(bgr: np.ndarray, preset: str, rtl: bool) -> OcrPage:
        seen_widths.append(int(bgr.shape[1]))
        txt = "باب ينفع صاحب البرص والبهق يؤخذ من الهليلج الاصفر والبليلج والاملج والافسنتين والعود الهندي بالسوية"
        return OcrPage(
            page_num=1,
            image_path="",
            engine="mock",
            text=txt,
            confidence=0.86,
            lines=[OcrLine(text=txt, confidence=0.86)],
        )

    res = escalate_ocr_page(
        img_p,
        script="arabic",
        kraken_preset="arabic_documentary_ft",
        rtl=True,
        allow_stage2_contrast=False,
        allow_stage3_edge_cases=False,
        use_beam=False,
        enable_line_rescue=False,
        seg_model_id="blla_wave4_archival",
        runner=_fake_runner,
    )
    assert res["is_bifolium"] is True
    assert res["mode"] == "escalation_ladder_bifolium"
    assert res["seg_model_id"] == "blla_wave4_archival"
    assert isinstance(res.get("model_provenance"), dict)
    assert res["model_provenance"].get("preset_id") == "arabic_documentary_ft"
    assert res["coherence_gate"]["passed"] is True
    assert res["needs_investigation"] is False
    # Both split leaves should be roughly half width (~600px + padding), NOT full 1200px
    assert len(seen_widths) >= 2
    assert all(w < 900 for w in seen_widths)
    # RTL reading order: right leaf first (`page_1_right`), left leaf second (`page_2_left`)
    block_ids = [b["block_id"] for b in res["blocks"]]
    assert any("page_1_right" in bid for bid in block_ids)
    assert any("page_2_left" in bid for bid in block_ids)
    assert block_ids[0].startswith("page_1_right")


def test_bifolium_does_not_split_single_landscape_page() -> None:
    """Single landscape leaf with continuous lines across center must NOT be split."""
    img = np.full((700, 1050, 3), (205, 218, 228), dtype=np.uint8)
    for y in range(70, 640, 36):
        cv2.line(img, (60, y), (990, y), (30, 32, 36), 3)
    mask = np.full((700, 1050), 255, dtype=np.uint8)
    bif = detect_bifolium_gutter(img, mask)
    assert bif["is_bifolium"] is False


def test_wellcome_bound_spreads_detected_when_present() -> None:
    """Real Wellcome MS 47 & 127 open spreads (if present locally) trigger high-pass bound-codex detection."""
    targets = [
        Path("data/scans/dent_ar_wellcome_ms_ar_47_p024/folio_0001.jpg"),
        Path("data/scans/dent_ar_wellcome_ms_ar_47_p038/folio_0001.jpg"),
        Path("data/scans/dent_ar_wellcome_ms_ar_47_p050/folio_0001.jpg"),
        Path("data/scans/dent_ar_wellcome_ms_ar_127_p210/folio_0001.jpg"),
    ]
    existing = [p for p in targets if p.exists()]
    if not existing:
        return
    hits = 0
    for p in existing:
        bgr = cv2.imread(str(p))
        pr, m, _ = isolate_parchment_clean(bgr)
        pc = erase_non_parchment_mat(pr, m)
        if detect_bifolium_gutter(pc, m)["is_bifolium"]:
            hits += 1
    assert hits == len(existing)


def test_ctc_entropy_distinguishes_sharp_vs_noisy_lattice() -> None:
    """compute_ctc_entropy returns low normalized entropy for peaked lattices and high for diffuse ones."""
    c_dim, t_dim = 20, 40
    sharp = np.full((c_dim, t_dim), 0.001, dtype=np.float32)
    for t in range(t_dim):
        sharp[1 + (t % 5) if t % 2 == 0 else 0, t] = 0.98
    sharp /= sharp.sum(axis=0, keepdims=True)

    diffuse = np.full((c_dim, t_dim), 1.0 / c_dim, dtype=np.float32)

    e_sharp = compute_ctc_entropy(sharp)
    e_diff = compute_ctc_entropy(diffuse)
    assert e_sharp["norm_entropy"] < 0.12
    assert e_diff["norm_entropy"] > 0.90
    assert e_diff["mean_entropy"] > e_sharp["mean_entropy"] * 5.0

    # Also verify ctc_prefix_beam_decode surfaces ctc_entropy & ctc_norm_entropy
    i2c = {i: chr(0x05D0 + (i - 1)) for i in range(1, c_dim)}
    dec = ctc_prefix_beam_decode(diffuse, i2c, lm=None, beam_width=4)
    assert dec["ctc_norm_entropy"] > 0.90


def test_ctc_coherence_gate_demotes_ena3956_and_short_floods_but_passes_clean_prose() -> None:
    """Coherence gate catches ENA 3956.4-style hallucinations & 2-letter floods while passing real prose."""
    # 1. Exact ENA 3956.4 hallucination pattern (high lex3_ratio ~90%, conf 0.57, heavy function words)
    ena3956_txt = (
        "الي سورة الكرسنة اذا فكتب يجب فاحهها ميل الا "
        "الا نفع من الحراب ما يسار لان عدي عليه على ولا "
        "وليس ولا السم الطرد الفم والا "
        "والاحسا من الاهوية وان بدا فاليوم كان من الا "
        "انه العرق ان الي ا ان التجار يحا "
        "الله الي به عليه فيها اصل اله ار برطيه ان اي اقوه ل "
        "اليه انه الة الا اقرب المر من كل ان لا ما في به لم"
    )
    g_ena = evaluate_ctc_coherence_gate(
        ena3956_txt,
        "arabic",
        confidence=0.57,
        ctc_entropy=1.08,
        ctc_norm_entropy=0.25,
        beam_decoded=True,
    )
    assert g_ena["passed"] is False
    assert g_ena["hallucination_risk"] == "high"
    assert len(g_ena["reasons"]) >= 1

    # 2. Pure 2-letter function-word flood (Hebrew/Arabic)
    flood_txt = " ".join(["في", "من", "ما", "لا", "ان", "او", "به", "له", "كل", "عن", "مع", "لم"] * 4)
    g_flood = evaluate_ctc_coherence_gate(flood_txt, "arabic", confidence=0.64, beam_decoded=True)
    assert g_flood["passed"] is False
    assert g_flood["short_token_ratio"] > 0.80

    # 3. Real Arabic medical prose (Wellcome MS Arabic 47 style)
    good_ar = (
        "باب في علاج اوجاع المعدة الباردة يؤخذ من الهليلج الاصفر والبليلج والاملج "
        "والافسنتين الرومي والمصطكي والعود الهندي والسنبل الطيب والقرفة والقرنفل "
        "والزنجبيل والفلفل الابيض والكمون الكرماني والانيسون والرازيانج يدق الجميع "
        "وينخل ويعجن بعسل منزوع الرغوة والشربة منه مثقالان بماء حار نافع باذن الله"
    )
    g_good = evaluate_ctc_coherence_gate(
        good_ar,
        "arabic",
        confidence=0.81,
        ctc_entropy=0.32,
        ctc_norm_entropy=0.08,
        beam_decoded=True,
    )
    assert g_good["passed"] is True
    assert g_good["hallucination_risk"] == "low"

    # 4. Also verify real ENA 3956.4 & 3956.6 from local remaining_unocrd_scans if present
    rem_p = Path("data/ocr/remaining_unocrd_scans_20261217.ocr.json")
    if rem_p.exists():
        doc = json.loads(rem_p.read_text(encoding="utf-8"))
        for pg in doc.get("pages", []):
            sm = str((pg.get("metadata") or {}).get("shelfmark") or "")
            if sm in {"ENA 3956.4", "ENA 3956.6"}:
                g_real = evaluate_ctc_coherence_gate(
                    pg.get("text", ""),
                    "arabic",
                    confidence=float(pg.get("confidence", 0.0)),
                    beam_decoded=True,
                )
                assert g_real["passed"] is False, f"Expected {sm} to be demoted by coherence gate, got {g_real}"


def test_escalate_auto_demotes_ctc_hallucination_to_needs_investigation(tmp_path: Path) -> None:
    """End-to-end: escalate_ocr_page auto-demotes a high-lex3 function-word hallucination to Stage 4."""
    page = np.full((640, 480, 3), 224, dtype=np.uint8)
    for y in range(80, 560, 40):
        cv2.line(page, (50, y), (430, y), (35, 35, 35), 3)
    img_p = tmp_path / "ena3956_like.jpg"
    cv2.imwrite(str(img_p), page)

    halluc = (
        "الا الي وان من ان عليه على ولا والا كان انه اله اي الم "
        "الا ان الي ما ولا كان الما فان من كل لان ال وان في لا به "
        "الا الي وان من ان عليه على ولا والا كان انه اله اي الم"
    )

    def _halluc_runner(_bgr: np.ndarray, _preset: str, _rtl: bool) -> OcrPage:
        return OcrPage(
            page_num=1,
            image_path="",
            engine="mock",
            text=halluc,
            confidence=0.55,
            lines=[OcrLine(text=halluc, confidence=0.55)],
            metadata={"ctc_entropy": 1.15, "ctc_norm_entropy": 0.27},
        )

    res = escalate_ocr_page(
        img_p,
        script="arabic",
        kraken_preset="arabic_documentary_ft",
        allow_stage2_contrast=False,
        allow_stage3_edge_cases=False,
        allow_bifolium_split=False,
        use_beam=False,
        enable_line_rescue=False,
        runner=_halluc_runner,
    )
    assert res["needs_investigation"] is True
    assert res["highest_stage"] == "stage4_needs_investigation"
    assert res["coherence_gate"]["passed"] is False
    assert any("ctc_coherence_gate:" in r for r in res["investigation_reasons"])


def test_block_level_onnx_routing_bilingual_greek_latin_and_hebrew_arabic(monkeypatch, tmp_path: Path) -> None:
    """Block/layer-level ONNX routing splits bilingual Greek+Latin columns and unequal Hebrew+Arabic bands."""
    # 1. Bilingual 2-column Greek (left, intensity ~180) + Latin (right, intensity ~235) Psalter
    psalter = np.full((900, 960, 3), 235, dtype=np.uint8)
    psalter[:, :450] = 180
    # Draw ink lines in left column (x=40..410) and right column (x=510..920) with a clean valley around x=460
    for y in range(80, 820, 42):
        cv2.line(psalter, (40, y), (410, y), (25, 25, 25), 3)
        cv2.line(psalter, (510, y), (920, y), (25, 25, 25), 3)
    img_p = tmp_path / "bilingual_greek_latin.jpg"
    cv2.imwrite(str(img_p), psalter)

    class _BilingualGreekLatinRouter:
        def route_image(self, img_or_path, enable_tiebreaker: bool = False):
            if isinstance(img_or_path, (str, Path)):
                return {
                    "recommended_route": "greek_byz_ren",
                    "route_label": "Greek Byzantine",
                    "confidence": 0.62,
                    "scripts_detected": ["greek", "latin"],
                    "is_mixed_script": True,
                    "two_column_script_split": True,
                }
            # Distinguish left (darker parchment ~180) vs right (brighter parchment ~235)
            med = float(np.median(img_or_path))
            if med < 205:
                return {"recommended_route": "greek_byz_ren", "confidence": 0.91, "scripts_detected": ["greek"]}
            return {"recommended_route": "latin_medieval", "confidence": 0.93, "scripts_detected": ["latin"]}

    monkeypatch.setattr("rediscover.ocr.escalation._get_cached_visual_router", lambda: _BilingualGreekLatinRouter())

    presets_called: list[str] = []

    def _bilingual_runner(_bgr: np.ndarray, preset: str, _rtl: bool) -> OcrPage:
        presets_called.append(preset)
        if "greek" in preset:
            txt = "εν αρχη ην ο λογοσ και ο λογοσ ην προσ τον θεον και θεοσ ην ο λογοσ"
        else:
            txt = "in principio erat uerbum et uerbum erat apud deum et deus erat uerbum"
        return OcrPage(page_num=1, image_path="", engine="mock", text=txt, confidence=0.90, lines=[OcrLine(text=txt, confidence=0.90)])

    res = escalate_ocr_page(
        img_p,
        script="auto",
        auto_route=True,
        allow_bifolium_split=False,
        allow_detached_split=False,
        allow_stage2_contrast=False,
        allow_stage3_edge_cases=False,
        use_beam=False,
        enable_line_rescue=False,
        runner=_bilingual_runner,
    )
    assert res["mode"] == "escalation_ladder_zone_split"
    assert res["is_bilingual"] is True
    assert set(res["detected_script"].split("+")) == {"greek", "latin"}
    assert any("greek" in p for p in presets_called)
    assert any("latin" in p for p in presets_called)

    # 2. Unequal stacked Hebrew (top 32%) + Arabic (bottom 68%) sheet -> ink valley finds gap near y=320, not 50/50!
    sheet = np.full((1000, 720, 3), 230, dtype=np.uint8)
    for y in range(60, 290, 38):
        cv2.line(sheet, (60, y), (660, y), (30, 30, 30), 3)
    for y in range(390, 930, 38):
        cv2.line(sheet, (60, y), (660, y), (30, 30, 30), 3)
    layouts = extract_spatial_script_blocks(sheet)
    h_lays = [l for l in layouts if l["axis"] == "horizontal_split"]
    assert len(h_lays) == 1
    assert 290 <= h_lays[0]["split_coord"] <= 395

    # 3. Direct layer-level routing unit test (Hebrew main + Arabic margin)
    fake_layers = [
        {"zone_id": "layer_1_h", "family": "h", "image_bgr": np.full((220, 320, 3), 150, dtype=np.uint8)},
        {"zone_id": "layer_2_v", "family": "v", "image_bgr": np.full((220, 320, 3), 230, dtype=np.uint8)},
    ]

    class _HebArRouter:
        def route_image(self, img):
            if float(img.mean()) < 190:
                return {"recommended_route": "hebrew_genizah", "confidence": 0.89, "scripts_detected": ["hebrew"]}
            return {"recommended_route": "arabic_documentary", "confidence": 0.87, "scripts_detected": ["arabic"]}

    rb = route_blocks_and_layers_onnx(fake_layers, router=_HebArRouter())
    assert rb["is_bilingual"] is True
    assert rb["scripts_detected"] == ["hebrew", "arabic"]
    assert rb["routed_blocks"][0]["script"] == "hebrew"
    assert rb["routed_blocks"][1]["script"] == "arabic"


def test_optional_stage0_uvdoc_flattening_runs_pre_crop(tmp_path: Path) -> None:
    """Optional Stage-0 UVDoc flattening runs pre-crop when enabled and is a clean no-op when weights absent."""
    from rediscover.ocr.layout import DEFAULT_UVDOC_MODEL_PATH, flatten_sheet_uvdoc

    img = np.full((600, 460, 3), (205, 215, 225), dtype=np.uint8)
    for y in range(70, 530, 38):
        cv2.line(img, (55, y), (405, y), (30, 30, 30), 3)

    # Missing model path -> graceful no-op
    out_noop, meta_noop = flatten_sheet_uvdoc(img, model_path=tmp_path / "does_not_exist.onnx")
    assert meta_noop["applied"] is False
    assert out_noop.shape == img.shape

    if DEFAULT_UVDOC_MODEL_PATH.exists():
        img_p = tmp_path / "warped_sheet.jpg"
        cv2.imwrite(str(img_p), img)

        def _ok_runner(_bgr: np.ndarray, _preset: str, _rtl: bool) -> OcrPage:
            txt = "باب ينفع صاحب البرص والبهق يؤخذ من الهليلج الاصفر والبليلج والاملج والافسنتين"
            return OcrPage(page_num=1, image_path="", engine="mock", text=txt, confidence=0.86, lines=[OcrLine(text=txt, confidence=0.86)])

        res = escalate_ocr_page(
            img_p,
            script="arabic",
            kraken_preset="arabic_documentary_ft",
            enable_uvdoc_flatten=True,
            allow_bifolium_split=False,
            allow_stage2_contrast=False,
            allow_stage3_edge_cases=False,
            use_beam=False,
            enable_line_rescue=False,
            runner=_ok_runner,
        )
        uv_steps = [t for t in res["trace"] if t.get("stage") == "stage0_uvdoc_flatten"]
        assert len(uv_steps) == 1
        assert uv_steps[0]["applied"] is True

