"""Unit and integration tests for the Minimal Multi-Script Router & Training-Data Sorter."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.script_router import (
    N_VISUAL_FEATURES,
    ROUTE_NAMES,
    SCRIPT_FAMILIES,
    PaleographicRouterModel,
    TextLanguageSorter,
    _is_rubric_or_illumination_strip,
    cluster_hands_for_leakage_free_split,
    encode_patch_bovw,
    extract_combined_line_features,
    extract_ink_patches,
    extract_page_line_strips,
    extract_rich_line_features,
    extract_soft_ink_strip,
    fit_patch_codebook,
    load_best_router,
    make_synthetic_mixed_strip,
    profile_unicode_scripts,
    read_image_unicode,
    soft_ink_to_cnn_tensor,
    sort_training_item,
)


def _make_line_strip(
    *,
    width: int = 360,
    height: int = 64,
    pattern: str = "vertical",
    dots_below: bool = False,
) -> np.ndarray:
    """Create deterministic synthetic manuscript line strips with distinct visual physics."""
    img = np.full((height, width, 3), 235, dtype=np.uint8)
    if pattern == "vertical":
        # Upright Gothic/Hebrew-like vertical strokes + top bar
        cv2.line(img, (15, 16), (width - 15, 16), (25, 25, 25), 3)
        for x in range(20, width - 20, 14):
            cv2.line(img, (x, 16), (x, 44), (20, 20, 20), 2)
    elif pattern == "arabic_like":
        # Continuous low cursive baseline + above/below diacritic dots
        cv2.line(img, (15, 42), (width - 15, 42), (20, 20, 20), 3)
        for x in range(25, width - 25, 28):
            cv2.ellipse(img, (x, 38), (9, 5), 0, 180, 360, (20, 20, 20), 2)
            cv2.circle(img, (x + 4, 18), 2, (15, 15, 15), -1)
            if dots_below:
                cv2.circle(img, (x - 4, 54), 2, (15, 15, 15), -1)
    elif pattern == "slanted_loops":
        # Slanted cursive with enclosed oval loops (Kurrent / Greek / Cursive)
        for x in range(24, width - 24, 18):
            cv2.line(img, (x - 6, 52), (x + 8, 12), (20, 20, 20), 2)
            cv2.ellipse(img, (x + 1, 32), (5, 7), 25, 0, 360, (20, 20, 20), 2)
    return img


def test_rich_line_features_discriminate_visual_physics() -> None:
    blank = np.full((64, 300, 3), 240, dtype=np.uint8)
    v_blank, m_blank = extract_rich_line_features(blank)
    assert v_blank.shape == (N_VISUAL_FEATURES,)
    assert m_blank["valid"] == 0.0

    v_vert, m_vert = extract_rich_line_features(_make_line_strip(pattern="vertical"))
    v_ar, m_ar = extract_rich_line_features(_make_line_strip(pattern="arabic_like", dots_below=True))
    v_sl, m_sl = extract_rich_line_features(_make_line_strip(pattern="slanted_loops"))

    assert m_vert["valid"] == 1.0 and m_ar["valid"] == 1.0 and m_sl["valid"] == 1.0
    assert np.all(np.isfinite(v_vert)) and np.all(np.isfinite(v_ar)) and np.all(np.isfinite(v_sl))
    # Visual signatures must meaningfully separate the three patterns
    assert float(np.linalg.norm(v_vert - v_ar)) > 0.5
    assert float(np.linalg.norm(v_ar - v_sl)) > 0.5


def test_two_column_page_slicer_and_blue_mat_removal() -> None:
    # Build a synthetic 2-column bilingual page surrounded by a CUDL blue mat!
    page = np.full((900, 1100, 3), (200, 110, 25), dtype=np.uint8)  # BGR blue mat
    parch = np.full((740, 920, 3), 232, dtype=np.uint8)
    for row_idx in range(8):
        y = 60 + row_idx * 80
        # Left column text (x=40..390)
        for x in range(50, 380, 14):
            cv2.line(parch, (x, y), (x, y + 26), (25, 25, 25), 2)
        # Right column text (x=530..880) — clean central gutter at x=410..510!
        for x in range(540, 870, 16):
            cv2.ellipse(parch, (x, y + 14), (5, 8), 15, 0, 360, (25, 25, 25), 2)
    page[80:820, 90:1010] = parch

    strips, meta = extract_page_line_strips(page, max_strips=10)
    assert meta["has_two_columns"] is True
    cols = {s["col_idx"] for s in strips}
    assert cols == {0, 1}
    assert len(strips) >= 4


def test_synthetic_mixed_strip_stitching() -> None:
    a = _make_line_strip(width=300, height=58, pattern="vertical")
    b = _make_line_strip(width=420, height=76, pattern="arabic_like", dots_below=True)
    mixed = make_synthetic_mixed_strip(a, b, target_h=64)
    assert mixed.shape[0] == 64
    assert mixed.shape[1] >= 120
    vec, meta = extract_rich_line_features(mixed)
    assert meta["valid"] == 1.0
    assert vec.shape == (N_VISUAL_FEATURES,)


def test_tiny_mlp_train_save_load_and_nearest_hands(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_per = 25
    # 3 distinct synthetic visual classes + 1 mixed-script synthetic cluster
    c0 = rng.normal(loc=0.0, scale=0.25, size=(n_per, N_VISUAL_FEATURES)).astype(np.float32)
    c1 = rng.normal(loc=2.0, scale=0.25, size=(n_per, N_VISUAL_FEATURES)).astype(np.float32)
    c2 = rng.normal(loc=-2.0, scale=0.25, size=(n_per, N_VISUAL_FEATURES)).astype(np.float32)
    cmix = (0.5 * c0 + 0.5 * c1).astype(np.float32)

    X = np.vstack([c0, c1, c2, cmix])
    y_route = np.array([0] * n_per + [1] * n_per + [6] * n_per + [0] * n_per, dtype=np.int64)
    y_script = np.zeros((len(X), len(SCRIPT_FAMILIES)), dtype=np.float32)
    y_script[:n_per, 0] = 1.0  # hebrew
    y_script[n_per : 2 * n_per, 1] = 1.0  # arabic
    y_script[2 * n_per : 3 * n_per, 3] = 1.0  # latin
    y_script[3 * n_per :, 0] = 1.0  # mixed: hebrew + arabic
    y_script[3 * n_per :, 1] = 1.0
    y_region = np.array([0] * n_per + [1] * n_per + [2] * n_per + [-1] * n_per, dtype=np.int64)
    y_cent = np.array([11.0] * n_per + [18.0] * n_per + [14.0] * n_per + [np.nan] * n_per, dtype=np.float32)
    rmask = np.array([1.0] * (3 * n_per) + [0.0] * n_per, dtype=np.float32)

    model = PaleographicRouterModel(h1_dim=48, embed_dim=32)
    stats = model.fit(X, y_route, y_script, y_region, y_cent, route_mask=rmask, epochs=75, batch_size=32)
    assert stats["train_route_acc"] >= 0.95

    pure_meta = (
        [{"hand_id": "scribe_A", "label": "Scribe A", "route": ROUTE_NAMES[0], "script": "hebrew", "region": "egypt_levant", "century": 11.0}] * n_per
        + [{"hand_id": "scribe_B", "label": "Scribe B", "route": ROUTE_NAMES[1], "script": "arabic", "region": "maghreb", "century": 18.0}] * n_per
        + [{"hand_id": "scribe_C", "label": "Scribe C", "route": ROUTE_NAMES[6], "script": "latin", "region": "western_europe", "century": 14.0}] * n_per
    )
    assert model.register_hand_prototypes(X[: 3 * n_per], pure_meta) == 3

    # Save & reload roundtrip
    npz_p, meta_p = model.save(tmp_path, "test_router")
    assert npz_p.exists() and meta_p.exists()
    reloaded = PaleographicRouterModel.load(tmp_path, "test_router")

    pred = reloaded.predict_vectors(X)
    # Pure routes accurate
    assert float(np.mean(pred["route_idx"][: 3 * n_per] == y_route[: 3 * n_per])) >= 0.95
    # Mixed-script synthetic cluster activates BOTH hebrew & arabic!
    mix_sp = pred["script_probs"][3 * n_per :].mean(axis=0)
    assert mix_sp[0] > 0.55 and mix_sp[1] > 0.55

    # Nearest-hand retrieval finds Scribe A for c0 query
    nh = reloaded.nearest_hands(pred["embed"][0], top_k=2)
    assert nh[0]["hand_id"] == "scribe_A"
    assert nh[0]["similarity"] > 0.85


def test_text_language_mixed_script_and_transliteration_sorter(tmp_path: Path) -> None:
    sorter = TextLanguageSorter()
    sorter.fit(
        {
            "hebrew": [
                "ויאמר הרב הגדול אשר בישראל שלום וברכה לבני הקהל הקדוש",
                "אדונינו ישמרהו צורו שנת תורה ומצוה לישראל אמן סלה",
            ],
            "judaeo_arabic": [
                "כתאב אלטב אלדי אלפה אלשיך פי מצר וקאל אן הדא אלדוא נאפע",
                "אלסלאם עלי מולאי אלשיך אלגליל וקד וצל כתאבה אלי פסטאט",
            ],
            "arabic": [
                "بسم الله الرحمن الرحيم كتاب الطب المفيد في علاج الامراض والادوية",
                "قال الشيخ الرئيس في القانون ان هذا الدواء نافع للمعدة والكبد",
            ],
            "latin": [
                "quod nos dedimus privilegium in perpetuum pro salute animae nostrae",
                "herba est calida et sicca in secundo gradu contra dolorem capitis",
            ],
            "german_enhg": [
                "Wir verkhünden allen unsern underthanen und getrewen burgern ze basel",
                "Item der schultheis und rat habent geordnet und gesetzte dise brief",
            ],
        },
        lang_scripts={
            "hebrew": "hebrew",
            "judaeo_arabic": "hebrew",
            "arabic": "arabic",
            "latin": "latin",
            "german_enhg": "latin",
        },
    )
    sp = sorter.save(tmp_path / "ts.json")
    sorter = TextLanguageSorter.load(sp)

    # 1. Judaeo-Arabic (allographic Hebrew-script Arabic) vs Pure Hebrew
    ja = sorter.classify_text("אלשיך קאל פי כתאב אלטב אן הדא אלדוא נאפע פי מצר")
    assert ja["dominant_language"] == "judaeo_arabic"
    assert ja["is_transliterated"] is True
    assert ja["transliteration_type"] == "allographic_judaeo_arabic"

    heb = sorter.classify_text("ויאמר הרב הגדול אשר בישראל שלום וברכה אמן סלה")
    assert heb["dominant_language"] == "hebrew"
    assert heb["is_transliterated"] is False

    # 2. Mixed-script Arabic + Hebrew
    mix_sc = sorter.classify_text("بسم الله الرحمن الرحيم وصفة دواء للعين שלום וברכה אלדי פי פסטאט")
    assert mix_sc["is_mixed_script"] is True
    assert set(mix_sc["script_profile"]["scripts"]) == {"arabic", "hebrew"}

    # 3. Latin scientific transliteration of Arabic
    tr_lat = sorter.classify_text("Kitāb al-Ḥāwī fī al-ṭibb by al-Rāzī describes halīlaj ṣafrāʾ")
    assert tr_lat["is_transliterated"] is True
    assert tr_lat["transliteration_type"] == "latin_scientific_transliteration"

    # 3b. Same-script inline code-switching (Early New High German <-> Latin legal formula)
    mix_lg = sorter.classify_text(
        "Wir verkhünden allen unsern underthanen quod nos dedimus privilegium in perpetuum"
    )
    assert mix_lg["is_mixed_script"] is False
    assert mix_lg["is_mixed_language"] is True
    langs_found = {mix_lg["dominant_language"]} | {cs["language"] for cs in mix_lg["code_switches"]}
    assert langs_found == {"german_enhg", "latin"}

    # 4. Training-item quarantine on declared script mismatch!
    res_mismatch = sort_training_item(
        text_sorter=sorter,
        text="بسم الله الرحمن الرحيم كتاب الطب المفيد في علاج الامراض",
        declared_route="hebrew_genizah",
    )
    assert res_mismatch["bucket"] == "quarantine_mismatch"
    assert any("MISMATCH" in w for w in res_mismatch["warnings"])

    # 5. Blank image quarantine
    blank = np.full((300, 300, 3), 245, dtype=np.uint8)
    dummy_model = PaleographicRouterModel()
    res_blank = sort_training_item(visual_router=dummy_model, image_or_path=blank)
    assert res_blank["bucket"] == "quarantine_blank"


def test_cluster_hands_for_leakage_free_split() -> None:
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.10, 0.0],
            [0.0, 1.0, 0.0],
            [0.05, 0.99, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    groups = cluster_hands_for_leakage_free_split(embs, ["a1", "a2", "b1", "b2", "c1"], sim_threshold=0.90)
    sets = {frozenset(g) for g in groups}
    assert sets == {frozenset({"a1", "a2"}), frozenset({"b1", "b2"}), frozenset({"c1"})}


def test_patch_codebook_rubric_filter_and_ensemble_roundtrip(tmp_path: Path) -> None:
    s_vert = _make_line_strip(pattern="vertical")
    s_ar = _make_line_strip(pattern="arabic_like", dots_below=True)
    s_sl = _make_line_strip(pattern="slanted_loops")

    # 1. Rubric filter drops bright-red rubricated lines while keeping normal black/brown ink
    rubric = np.full((64, 320, 3), 232, dtype=np.uint8)
    for x in range(20, 300, 14):
        cv2.line(rubric, (x, 14), (x, 48), (20, 25, 185), 3)  # vivid BGR red ink
    assert _is_rubric_or_illumination_strip(rubric) is True
    assert _is_rubric_or_illumination_strip(s_vert) is False

    # 2. Extract 16x16 soft-ink patches & fit K=12 visual codebook
    p1 = extract_ink_patches(s_vert, max_patches=32)
    p2 = extract_ink_patches(s_ar, max_patches=32)
    p3 = extract_ink_patches(s_sl, max_patches=32)
    assert p1.shape[1] == 64 and len(p1) >= 8 and len(p2) >= 8 and len(p3) >= 8
    cb = fit_patch_codebook(np.vstack([p1, p2, p3]), k=12, iters=10, seed=7)
    assert cb.shape == (12, 64)

    v1, m1 = extract_combined_line_features(s_vert, cb)
    v2, m2 = extract_combined_line_features(s_ar, cb)
    assert m1["valid"] == 1.0 and m2["valid"] == 1.0
    assert v1.shape == (N_VISUAL_FEATURES + 24,)
    assert float(np.linalg.norm(v1 - v2)) > 0.5

    # 3. Bagged ensemble_size=3 + codebook save/load roundtrip
    rng = np.random.default_rng(11)
    dim = N_VISUAL_FEATURES + 24
    X = np.vstack([
        v1[None, :] + rng.normal(0, 0.08, (15, dim)),
        v2[None, :] + rng.normal(0, 0.08, (15, dim)),
    ]).astype(np.float32)
    y_route = np.array([0] * 15 + [1] * 15, dtype=np.int64)
    y_script = np.zeros((30, len(SCRIPT_FAMILIES)), dtype=np.float32)
    y_script[:15, 0] = 1.0
    y_script[15:, 1] = 1.0
    y_reg = np.array([0] * 30, dtype=np.int64)
    y_cent = np.array([11.0] * 30, dtype=np.float32)

    ens = PaleographicRouterModel(in_dim=dim, h1_dim=48, embed_dim=24, ensemble_size=3)
    ens.patch_codebook = cb
    st = ens.fit(X, y_route, y_script, y_reg, y_cent, epochs=30, batch_size=16)
    assert st["ensemble_size"] == 3 and st["train_route_acc"] >= 0.95

    ens.save(tmp_path, "ens_v2")
    reloaded = PaleographicRouterModel.load(tmp_path, "ens_v2")
    assert reloaded.ensemble_size == 3
    assert reloaded.patch_codebook is not None and reloaded.patch_codebook.shape == (12, 64)
    res = reloaded.route_image(s_ar)
    assert res["valid"] is True and res["recommended_route"] == ROUTE_NAMES[1]


def test_soft_ink_cnn_tensor_and_unicode_reader(tmp_path: Path) -> None:
    strip = _make_line_strip(width=340, height=64, pattern="arabic_like", dots_below=True)
    # Verify Windows-safe non-ASCII Unicode path reading (e.g. Greek ΧΦ53 / German ÖNB)
    uni_path = tmp_path / "ΧΦ53_ÖNB_test.png"
    ok, buf = cv2.imencode(".png", strip)
    assert ok
    uni_path.write_bytes(buf.tobytes())
    loaded = read_image_unicode(uni_path)
    assert loaded is not None and loaded.shape == strip.shape

    su8, meta = extract_soft_ink_strip(loaded, target_h=64, max_w=512)
    assert meta["valid"] == 1.0
    assert su8.dtype == np.uint8 and su8.shape[0] == 64 and su8.shape[1] >= 32

    t3 = soft_ink_to_cnn_tensor(su8, out_h=64, out_w=256)
    assert t3.shape == (3, 64, 256)
    assert t3.dtype == np.float32
    assert np.all(np.isfinite(t3))
    assert float(t3.min()) >= -1.01 and float(t3.max()) <= 1.01

    # Smoke test trained MobileNetV3-Small ONNX artifact if installed locally
    onnx_fp = Path("data/models/script_router/script_router_cnn_v1.onnx")
    if onnx_fp.exists():
        router = load_best_router(onnx_fp.parent, prefer_cnn=True)
        res = router.route_image(strip)
        assert res["valid"] is True
        assert res.get("backend") == "mobilenetv3_onnx"
        assert res["recommended_route"] in ROUTE_NAMES
        assert len(res["scribe_embedding"]) == 128


def test_blue_ballpoint_and_wide_fragment_regression() -> None:
    # 1. Thin blue ballpoint pen strokes on white paper must NOT be erased as CUDL blue mat / illumination!
    blue_page = np.full((64, 520, 3), 248, dtype=np.uint8)
    for x in range(40, 480, 18):
        cv2.line(blue_page, (x, 22), (x + 8, 42), (185, 65, 25), 1)  # thin vivid royal-blue BGR pen stroke
    assert _is_rubric_or_illumination_strip(blue_page) is False
    su8, meta = extract_soft_ink_strip(blue_page, target_h=64, max_w=512)
    assert meta["valid"] == 1.0 and su8.shape[1] >= 32

    # Solid painted blue mat/illumination band (>12% area) IS still rejected
    blue_mat_band = np.full((64, 320, 3), 240, dtype=np.uint8)
    blue_mat_band[:, :120] = (195, 90, 10)  # solid vivid blue block (>35% strip area)
    assert _is_rubric_or_illumination_strip(blue_mat_band) is True

    # 2. Wide multi-line torn fragment (h > 220 and w/h >= 3.0) must slice into multiple lines, not shortcut as 1 line!
    wide_frag = np.full((340, 1200, 3), 232, dtype=np.uint8)
    for ly in (45, 115, 185, 255):
        for x in range(60, 1120, 16):
            cv2.line(wide_frag, (x, ly), (x + 6, ly + 18), (30, 30, 35), 2)
    strips, lmeta = extract_page_line_strips(wide_frag, max_strips=8)
    assert lmeta["is_single_line"] is False
    assert len(strips) >= 3


def test_wave_c_top2_tiebreaker_and_greek_uncial_route() -> None:
    from rediscover.ocr.script_router import ROUTER_ROUTES, tiebreak_route_with_kraken

    # 1. `greek_uncial` is registered as its own 12th route with VLM rescue
    assert "greek_uncial" in ROUTER_ROUTES
    assert ROUTER_ROUTES["greek_uncial"]["script"] == "greek"
    assert ROUTER_ROUTES["greek_uncial"]["vlm_rescue"] is not None

    dummy_strip = _make_line_strip(width=340, height=64, pattern="arabic_like")
    strips = [{"image": dummy_strip, "bbox": [0, 0, 340, 64], "energy": 5.0}]

    # 2. High-confidence prediction (>= 0.78) skips tie-breaker cleanly
    conf_res = {
        "valid": True,
        "recommended_route": "hebrew_genizah",
        "confidence": 0.91,
        "top_routes": [
            {"route": "hebrew_genizah", "prob": 0.91},
            {"route": "arabic_documentary", "prob": 0.06},
        ],
    }
    out_skip = tiebreak_route_with_kraken(dict(conf_res), strips, conf_threshold=0.78)
    assert out_skip["tiebreaker"]["triggered"] is False
    assert out_skip["recommended_route"] == "hebrew_genizah"

    # 3. Ambiguous prediction (< 0.78): Top-2 wins decisively on CTC_conf + lex3 -> flips cleanly!
    ambig_res = {
        "valid": True,
        "recommended_route": "arabic_documentary",
        "kraken_preset": "arabic_documentary_ft",
        "confidence": 0.52,
        "top_routes": [
            {"route": "arabic_documentary", "prob": 0.52},
            {"route": "hebrew_genizah", "prob": 0.36},
        ],
    }

    def _mock_scorer(_img: np.ndarray, route_name: str) -> dict:
        if route_name == "hebrew_genizah":
            return {"ok": True, "confidence": 0.89, "text": "שלום וברכה אלשיך אלגליל פי מצר כתאב"}
        return {"ok": True, "confidence": 0.41, "text": "ززز خخخ ططط"}

    out_flip = tiebreak_route_with_kraken(dict(ambig_res), strips, conf_threshold=0.78, line_scorer=_mock_scorer)
    assert out_flip["tiebreaker"]["triggered"] is True
    assert out_flip["tiebreaker"]["flipped"] is True
    assert out_flip["recommended_route"] == "hebrew_genizah"
    assert out_flip["kraken_preset"] == "hebrew_genizah_ppocrv6_ft"
    assert out_flip["top_routes"][0]["route"] == "hebrew_genizah"

    # 4. Graceful error fallback keeps CNN visual winner
    def _err_scorer(_img: np.ndarray, _route_name: str) -> dict:
        return {"ok": False, "error": "daemon offline"}

    out_err = tiebreak_route_with_kraken(dict(ambig_res), strips, conf_threshold=0.78, line_scorer=_err_scorer)
    assert out_err["tiebreaker"]["triggered"] is True
    assert out_err["tiebreaker"]["flipped"] is False
    assert out_err["recommended_route"] == "arabic_documentary"


def test_universal_18_route_10_script_taxonomy_and_slavonic_preset() -> None:
    """Verify the expanded 18-route / 10-script taxonomy, OCR-ready Slavonic, and triage-only exotic flags."""
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, default_kraken_preset_for_script
    from rediscover.ocr.script_router import REGION_CLASSES, ROUTER_ROUTES, resolve_preset_for_route

    assert len(ROUTE_NAMES) == 26
    assert len(SCRIPT_FAMILIES) == 12
    assert len(REGION_CLASSES) == 9

    for new_route in (
        "persian_nastaliq",
        "ottoman_riqah",
        "hebrew_square_rashi_print",
        "modern_cursive_19_20c",
        "tibetan_uchen",
        "glagolitic",
        "german_fraktur_print",
        "modern_typewriter_print",
    ):
        assert new_route in ROUTER_ROUTES

    assert ROUTER_ROUTES["german_fraktur_print"]["kraken_preset"] == "ppocrv6_multilingual"
    assert ROUTER_ROUTES["modern_typewriter_print"]["kraken_preset"] == "ppocrv6_multilingual"
    assert ROUTER_ROUTES["greek_byzantine"]["kraken_preset"] == "greek_byz_ren_ppocrv6_ft"
    assert ROUTER_ROUTES["greek_uncial"]["kraken_preset"] == "ppocrv6_multilingual"
    assert ROUTER_ROUTES["german_kurrent"]["kraken_preset"] == "german_kurrent_ppocrv6_ft"
    assert ROUTER_ROUTES["german_kanzlei"]["kraken_preset"] == "german_kanzlei_commercial_ppocrv6_ft"
    assert ROUTER_ROUTES["latin_medieval"]["kraken_preset"] == "latin_gothic_mufi_ppocrv6_ft"
    assert ROUTER_ROUTES["arabic_naskh"]["kraken_preset"] == "arabic_naskh_ppocrv6_ft"
    assert ROUTER_ROUTES["modern_cursive_19_20c"]["kraken_preset"] == "modern_cursive_ppocrv6_ft"

    # Verify commercial_only resolver maps every NC default route cleanly to a commercial-safe twin!
    assert resolve_preset_for_route("german_kanzlei", commercial_only=True) == "german_kanzlei_commercial_ppocrv6_ft"
    assert resolve_preset_for_route("hebrew_genizah", commercial_only=True) == "hebrew_commercial_ppocrv6_ft"
    assert resolve_preset_for_route("arabic_documentary", commercial_only=True) == "arabic_naskh_ppocrv6_ft"
    assert resolve_preset_for_route("syriac_codex", commercial_only=True) == "syriac_codex_commercial_ft"
    assert resolve_preset_for_route("coptic_codex", commercial_only=True) == "coptic_commercial_ppocrv6_ft_synth_v1"
    assert resolve_preset_for_route("sanskrit_devanagari", commercial_only=True) == "sanskrit_devanagari_ccby_ft"

    # All 6 exotic / Slavonic / Tibetan routes are now OCR-ready with registered Kraken presets!
    for route_id, expected_script, expected_preset in (
        ("slavonic_cyrillic", "cyrillic", "slavonic_cyrillic"),
        ("coptic_codex", "coptic", "coptic_commercial_ppocrv6_ft_synth_v1"),
        ("ethiopic_geez", "ethiopic", "ethiopic_geez_ppocrv6_ft"),
        ("armenian_bolorgir", "armenian", "armenian_codex_ppocrv6_ft"),
        ("sanskrit_devanagari", "devanagari", "sanskrit_devanagari_ft"),
        ("tibetan_uchen", "tibetan", "tibetan_pecha_ccby_ft"),
    ):
        assert route_id in ROUTER_ROUTES
        assert ROUTER_ROUTES[route_id]["script"] == expected_script
        assert ROUTER_ROUTES[route_id]["ocr_supported"] is True
        assert ROUTER_ROUTES[route_id]["kraken_preset"] == expected_preset
        assert expected_preset in KRAKEN_MODELS
        assert default_kraken_preset_for_script(expected_script) == expected_preset

    # Frontier + Dual-GPU Overnight specialists are registered in KRAKEN_MODELS
    for frontier_pid in (
        "tibetan_pecha_ccby_ft",
        "hebrew_commercial_ppocrv6_ft",
        "hebrew_commercial_ppocrv6_ft_synth_v1",
        "coptic_commercial_ft",
        "greek_papyrus_commercial_ppocrv6_ft",
        "german_kurrent_ppocrv6_ft",
        "german_kurrent_ppocrv6_ft_synth_v1",
        "modern_cursive_ppocrv6_ft_synth_v1",
        "arabic_naskh_ppocrv6_ft",
        "arabic_naskh_ppocrv6_ft_synth_v1",
        "western_humanist_16c_ppocrv6_ft",
        "western_humanist_16c_ppocrv6_ft_synth_v1",
        "latin_medieval_onb_ppocrv6_ft_synth_v1",
        "greek_byz_ren_ppocrv6_ft",
        "greek_byz_ren_ppocrv6_ft_synth_v1",
        "ethiopic_geez_ppocrv6_ft",
        "ethiopic_geez_ppocrv6_ft_synth_v1",
        "german_kanzlei_ppocrv6_ft",
        "european_vernacular_em_ppocrv6_ft",
        "european_vernacular_em_ppocrv6_ft_synth_v1",
        "syriac_codex_ppocrv6_ft",
        "syriac_codex_ppocrv6_ft_synth_v1",
        "persian_nastaliq_ppocrv6_ft_synth_v1",
        "ottoman_riqah_ppocrv6_ft_synth_v1",
    ):
        assert frontier_pid in KRAKEN_MODELS


def test_three_column_slicer_and_low_conf_multilingual_script_rescue() -> None:
    """Verify 3-column manuscript strip splitting and <0.45 multilingual Unicode-script rescue."""
    from rediscover.ocr.script_router import detect_dominant_unicode_script, tiebreak_route_with_kraken

    # 1. Synthetic 3-column codex page (e.g. Codex Vaticanus / 6c Syriac Estrangelo)
    page = np.full((900, 1200, 3), 235, dtype=np.uint8)
    for col_x0, col_x1 in ((70, 340), (460, 740), (860, 1130)):
        for y in range(80, 820, 42):
            for x in range(col_x0, col_x1 - 12, 16):
                cv2.line(page, (x, y), (x + 7, y + 16), (35, 35, 40), 2)
    strips, lmeta = extract_page_line_strips(page, max_strips=12)
    assert lmeta["has_three_columns"] is True
    assert lmeta["n_columns"] == 3
    assert lmeta["has_two_columns"] is False
    assert {st["col_idx"] for st in strips} == {0, 1, 2}

    # 2. Dominant Unicode script detector covers Greek, Hebrew, Arabic, Cyrillic, Latin
    sc, pur, n = detect_dominant_unicode_script("ἔτη ἐν οἷς οὐκ ἔσται ἀροτρίασις οὐδὲ ἀμητός")
    assert sc == "greek" and pur > 0.95 and n >= 20

    # 3. Low-confidence (< 0.45) rescue overrides even when true script is NOT in visual Top-2!
    low_conf = {
        "valid": True,
        "recommended_route": "hebrew_genizah",
        "kraken_preset": "hebrew_genizah_ft",
        "confidence": 0.25,
        "top_routes": [
            {"route": "hebrew_genizah", "prob": 0.25},
            {"route": "german_kanzlei", "prob": 0.21},
            {"route": "greek_byzantine", "prob": 0.14},
        ],
    }

    def _mock_multilingual(_img: np.ndarray) -> dict:
        return {
            "ok": True,
            "confidence": 0.83,
            "text": "ἔτη ἐν οἷς οὐκ ἔσται ἀροτρίασις οὐδὲ ἀμητός ἀπέστειλε",
        }

    rescued = tiebreak_route_with_kraken(
        dict(low_conf),
        strips[:2],
        multilingual_probe_threshold=0.45,
        multilingual_scorer=_mock_multilingual,
    )
    assert rescued["recommended_route"] == "greek_byzantine"
    assert rescued["kraken_preset"] == "greek_byz_ren_ppocrv6_ft"
    assert rescued["tiebreaker"]["flipped"] is True
    assert rescued["tiebreaker"]["reason"] == "multilingual_unicode_script_rescue"
    assert rescued["tiebreaker"]["multilingual_probe"]["detected_script"] == "greek"


def test_stage0_calibration_target_papyrus_tag_and_close_margin_tiebreak() -> None:
    """Verify Wave 9 Stage-0 archival hygiene detectors and close-margin router tie-breaker."""
    from rediscover.ocr.layout import (
        detect_archival_color_calibration_target,
        isolate_mounted_papyrus_and_mask_tags,
        normalize_oversized_display_hand,
    )
    from rediscover.ocr.script_router import ROUTER_ROUTES, tiebreak_route_with_kraken

    # 1. western_humanist_16c upgraded to Wave 9 PP-OCRv6 specialist
    assert ROUTER_ROUTES["western_humanist_16c"]["kraken_preset"] == "western_humanist_16c_ppocrv6_ft"

    # 2. Archival color-calibration target detector catches 6-bar RGBCMY chart & skips normal page
    chart = np.full((360, 480, 3), 240, dtype=np.uint8)
    bgr_bars = [
        (20, 20, 220),   # red
        (20, 220, 220),  # yellow
        (30, 200, 30),   # green
        (220, 210, 20),  # cyan
        (220, 40, 20),   # blue
        (210, 30, 210),  # magenta
    ]
    for idx, col in enumerate(bgr_bars):
        x0 = 30 + idx * 70
        chart[80:220, x0 : x0 + 55] = col
    cal_hit = detect_archival_color_calibration_target(chart)
    assert cal_hit["is_calibration_target"] is True
    assert cal_hit["distinct_hue_bars"] >= 4

    plain_page = np.full((360, 480, 3), (215, 225, 232), dtype=np.uint8)
    for y in range(40, 320, 24):
        cv2.line(plain_page, (40, y), (430, y), (35, 35, 40), 2)
    cal_neg = detect_archival_color_calibration_target(plain_page)
    assert cal_neg["is_calibration_target"] is False

    # 3. Mounted brown papyrus fragment + bottom white shelfmark tag isolation
    mount = np.full((600, 800, 3), (228, 236, 238), dtype=np.uint8)  # bright cream board
    mount[70:360, 120:680] = (95, 132, 168)  # warm-brown papyrus fragment (BGR: R>B+70, S>100)
    for y in range(110, 340, 36):
        cv2.line(mount, (160, y), (620, y), (42, 48, 55), 3)
    # Detached white printed museum shelfmark card at bottom
    mount[450:555, 240:560] = (245, 245, 245)
    cv2.putText(mount, "K 00492 (R/V)", (280, 515), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)
    pap_out, pap_meta = isolate_mounted_papyrus_and_mask_tags(mount)
    assert pap_meta["applied"] is True
    assert pap_meta["has_museum_tag_masked"] is True
    assert pap_out.shape[0] < mount.shape[0]

    # Negative check: normal text page must NOT trigger papyrus isolation
    _, pap_neg = isolate_mounted_papyrus_and_mask_tags(plain_page)
    assert pap_neg["applied"] is False

    # 4. Close-margin tie-breaker triggers even if conf >= conf_threshold when (p1 - p2) < 0.12
    close_res = {
        "valid": True,
        "recommended_route": "european_early_modern",
        "kraken_preset": "european_vernacular_em_ft",
        "confidence": 0.435,
        "top_routes": [
            {"route": "european_early_modern", "prob": 0.435},
            {"route": "german_kurrent", "prob": 0.394},
        ],
    }
    strip = _make_line_strip(width=340, height=64, pattern="slanted_loops")

    def _mock_close(_img: np.ndarray, route_name: str) -> dict:
        if route_name == "german_kurrent":
            return {"ok": True, "confidence": 0.93, "text": "Fortsetzung des Protocolles vom 7. August 1848"}
        return {"ok": True, "confidence": 0.55, "text": "xzq vbn"}

    out_close = tiebreak_route_with_kraken(
        dict(close_res),
        [{"image": strip, "bbox": [0, 0, 340, 64], "energy": 5.0}],
        conf_threshold=0.40,
        close_margin_threshold=0.12,
        enable_multilingual_rescue=False,
        line_scorer=_mock_close,
    )
    assert out_close["tiebreaker"]["triggered"] is True
    assert out_close["tiebreaker"]["flipped"] is True
    assert out_close["recommended_route"] == "german_kurrent"






