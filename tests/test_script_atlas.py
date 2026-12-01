"""Unit tests for the Medieval & Early Modern European Script Taxonomy & Clustering Explorer."""

from __future__ import annotations

import cv2
import numpy as np

from rediscover.ocr.script_atlas import (
    FEATURE_NAMES,
    cluster_and_analyze_atlas,
    extract_text_graphematic_features,
    extract_visual_line_features,
    predict_european_script_route,
)


def _make_vertical_picket_image() -> np.ndarray:
    img = np.full((96, 360, 3), 240, dtype=np.uint8)
    for x in range(20, 340, 14):
        cv2.line(img, (x, 26), (x, 70), (20, 20, 20), 4)
    return img


def _make_slanted_cursive_image() -> np.ndarray:
    img = np.full((96, 360, 3), 240, dtype=np.uint8)
    for x in range(30, 330, 20):
        # Right-leaning strokes with tall ascenders/descenders
        cv2.line(img, (x + 14, 10), (x - 8, 86), (25, 25, 25), 2)
        cv2.ellipse(img, (x + 2, 48), (6, 12), 20, 0, 360, (25, 25, 25), 1)
    return img


def test_visual_features_distinguish_vertical_vs_slanted() -> None:
    f_vert = extract_visual_line_features(_make_vertical_picket_image())
    f_slant = extract_visual_line_features(_make_slanted_cursive_image())

    assert f_vert["verticality_ratio"] > f_slant["verticality_ratio"]
    assert f_vert["stroke_thickness_norm"] > f_slant["stroke_thickness_norm"]
    assert abs(f_slant["slant_deg"]) > abs(f_vert["slant_deg"])


def test_graphematic_features_detect_mufi_abbreviations_and_uncial() -> None:
    mufi = ["uiã : s ꝑ aliis seminiᷤ ꝓpriã His itaq sic p̃libatiᷤ ⁊ qͥd"]
    plain = ["vostre tres humble et tres obeissant serviteur"]
    uncial = ["IN PRINCIPIO ERAT VERBUM ET VERBUM ERAT APUD DEUM"]

    fm = extract_text_graphematic_features(mufi)
    fp = extract_text_graphematic_features(plain)
    fu = extract_text_graphematic_features(uncial)

    assert fm["abbrev_density"] > 0.15
    assert fp["abbrev_density"] < 0.02
    assert fu["upper_ratio"] > 0.95


def test_cluster_and_analyze_atlas_separates_distinct_script_families() -> None:
    def _mk(ms_id: str, sc: str, cent: int, f1: float, vals: dict[str, float]) -> dict:
        feats = {k: 0.0 for k in FEATURE_NAMES}
        feats.update(vals)
        return {
            "id": ms_id,
            "source": "test",
            "shelfmark": ms_id,
            "script_class": sc,
            "script_name": sc,
            "century": cent,
            "language": "Latin",
            "region": "Europe",
            "sample_count": 6,
            "sample_images": [],
            "sample_texts": [],
            "features": feats,
            "benchmark": {"model": "latin_catmus", "tri_f1": f1, "cer": round(1.0 - f1, 3), "mean_conf": 0.9},
        }

    mss = [
        _mk("tex1", "Tex", 13, 0.91, {"ink_density": 0.45, "verticality_ratio": 0.78, "stroke_thickness_norm": 0.22, "abbrev_density": 0.08}),
        _mk("tex2", "Tex", 14, 0.89, {"ink_density": 0.44, "verticality_ratio": 0.76, "stroke_thickness_norm": 0.21, "abbrev_density": 0.09}),
        _mk("cur1", "EM_Curs", 17, 0.52, {"ink_density": 0.14, "slant_deg": 24.0, "stroke_complexity": 0.85, "abbrev_density": 0.01}),
        _mk("cur2", "EM_Curs", 17, 0.56, {"ink_density": 0.15, "slant_deg": 22.0, "stroke_complexity": 0.82, "abbrev_density": 0.01}),
        _mk("unc1", "Unc", 9, 0.62, {"upper_ratio": 0.95, "aspect_compress": 0.85, "ink_density": 0.28, "abbrev_density": 0.02}),
        _mk("unc2", "Unc", 9, 0.65, {"upper_ratio": 0.92, "aspect_compress": 0.88, "ink_density": 0.27, "abbrev_density": 0.03}),
    ]
    res = cluster_and_analyze_atlas(mss, n_clusters=3)
    assert len(res["manuscripts"]) == 6
    assert len(res["clusters"]) == 3
    assert res["pca"]["cluster_purity"] == 1.0
    assert res["pca"]["silhouette"] > 0.4
    assert len(res["research_tracks"]) >= 2


def test_predict_european_script_route_matches_bookhand_vs_cursive() -> None:
    vert_img = _make_vertical_picket_image()
    slant_img = _make_slanted_cursive_image()
    f_vert = extract_visual_line_features(vert_img)
    f_slant = extract_visual_line_features(slant_img)

    fake_atlas = {
        "manuscripts": [
            {"id": "m_tex", "shelfmark": "Textualis 13c", "script_class": "Tex", "century": 13, "features": f_vert},
            {"id": "m_em", "shelfmark": "Montfaucon 17c", "script_class": "EM_Curs", "century": 17, "features": f_slant},
        ]
    }
    r_vert = predict_european_script_route(vert_img, atlas_override=fake_atlas)
    r_slant = predict_european_script_route(slant_img, atlas_override=fake_atlas)

    assert r_vert["recommended_track"] == "medieval_bookhand"
    assert r_vert["stage3e_model"] == "Medusa0.1Line-9B"
    assert r_slant["recommended_track"] == "western_early_modern"
    assert r_slant["stage3e_model"] == "LightOnOCR-3-4B"

