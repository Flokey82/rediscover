"""Error-Driven Defect Weight Optimizer for Wave 4 Synthetic Presets.

Closes the feedback loop between real OCR failures and synthetic degradation probabilities:
  - Ingests `data/eval/ocr_needs_investigation.jsonl` (contrast probes, faintness, rescues, low yield)
  - Ingests `data/eval/chaos_and_missed_ink_audit.json` (layout chaos, orientation entropy,
    crowding, line-spacing variance, ink heterogeneity, missed-writing alerts)
  - Optionally combines Real-vs-Synthetic `calibration_report` drift hints
  - Computes bounded, regularized Wave 4 `DomainPreset` parameter overrides + layout-synthesis
    template weights while enforcing anti-hallucination safety caps.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rediscover.ocr.synthetic.presets import DOMAIN_PRESETS, DomainPreset


def _clamp(val: float, lo: float = 0.04, hi: float = 0.92) -> float:
    return round(max(lo, min(hi, float(val))), 3)


def _load_investigation_jsonl(
    path: Path | None,
    *,
    script: str | None = None,
    preset: str | None = None,
) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    sk = (script or "").strip().lower()
    pk = (preset or "").strip().lower()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if sk:
            det = str(obj.get("detected_script") or obj.get("requested_script") or "").lower()
            if sk not in det:
                continue
        if pk:
            pr = str(obj.get("preset") or "").lower()
            if pk not in pr:
                continue
        rows.append(obj)
    return rows


def _load_chaos_audit(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    items: list[dict[str, Any]] = []
    if isinstance(doc, dict):
        for key in ("top_chaotic", "items", "all_items", "records"):
            if isinstance(doc.get(key), list):
                items.extend([x for x in doc[key] if isinstance(x, dict)])
                if items:
                    break
    elif isinstance(doc, list):
        items = [x for x in doc if isinstance(x, dict)]
    return items


def classify_failure_clusters(
    investigation_rows: list[dict[str, Any]],
    chaos_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bucket real OCR failures into physical degradation & layout failure clusters."""
    counts: Counter[str] = Counter()
    n_inv = len(investigation_rows)
    n_chaos = len(chaos_rows)

    for r in investigation_rows:
        cp = r.get("contrast_probe") or {}
        reasons = " ".join(str(x) for x in (r.get("reasons") or [])).lower()
        rescues = " ".join(str(x) for x in (r.get("edge_rescues") or [])).lower()

        g_con = float(cp.get("global_contrast") or 1.0)
        cv = float(cp.get("contrast_cv") or 0.0)
        ndrop = float(cp.get("max_neighbor_drop") or 0.0)
        bg_std = float(cp.get("bg_std") or 0.0)
        is_faint = bool(cp.get("is_globally_faint")) or g_con < 0.22 or "globally_faint" in reasons
        is_patchy = str(cp.get("status") or "").lower() == "patchy" or cv >= 0.35 or ndrop >= 0.55

        if is_faint:
            counts["globally_faint_washout"] += 1
        if is_patchy:
            counts["patchy_staining_contrast"] += 1
        if bg_std >= 12.0 or "unmasked_full_guard" in rescues or "raw_crop" in rescues:
            counts["heavy_background_clutter_mats"] += 1
        if "strikethrough" in rescues:
            counts["strikethrough_and_crossings"] += 1
        if "mirror_offset" in rescues:
            counts["bleedthrough_and_ghosting"] += 1
        if "macro_scale" in rescues:
            counts["macro_scale_or_crowding"] += 1
        if int(r.get("total_words") or 0) <= 6 or "low_word_yield" in reasons:
            counts["severe_tear_or_low_yield"] += 1

    for c in chaos_rows:
        comp = c.get("components") or {}
        if float(c.get("chaos_score") or 0.0) >= 0.62 or float(comp.get("orientation_entropy") or 0.0) >= 0.40:
            counts["rotated_chaotic_layout"] += 1
        if float(comp.get("crowding_ratio") or 0.0) >= 0.85 or float(comp.get("line_spacing_cv") or 0.0) >= 0.70:
            counts["macro_scale_or_crowding"] += 1
        if float(comp.get("ink_heterogeneity") or 0.0) >= 0.78:
            counts["strikethrough_and_crossings"] += 1
        if bool(c.get("missed_writing_alert")) or float(c.get("word_capture_ratio") or 1.0) < 0.25:
            counts["severe_tear_or_low_yield"] += 1

    inv_denom = max(1, n_inv)
    chaos_denom = max(1, n_chaos)
    all_denom = max(1, n_inv + n_chaos)

    rates = {
        "globally_faint_washout": round(counts["globally_faint_washout"] / inv_denom, 3) if n_inv else 0.0,
        "patchy_staining_contrast": round(counts["patchy_staining_contrast"] / inv_denom, 3) if n_inv else 0.0,
        "heavy_background_clutter_mats": round(counts["heavy_background_clutter_mats"] / inv_denom, 3) if n_inv else 0.0,
        "bleedthrough_and_ghosting": round(counts["bleedthrough_and_ghosting"] / inv_denom, 3) if n_inv else 0.0,
        "strikethrough_and_crossings": round(counts["strikethrough_and_crossings"] / all_denom, 3),
        "severe_tear_or_low_yield": round(counts["severe_tear_or_low_yield"] / all_denom, 3),
        "rotated_chaotic_layout": round(counts["rotated_chaotic_layout"] / chaos_denom, 3) if n_chaos else 0.0,
        "macro_scale_or_crowding": round(counts["macro_scale_or_crowding"] / all_denom, 3),
    }

    return {
        "investigation_records": n_inv,
        "chaos_audit_records": n_chaos,
        "cluster_counts": dict(counts),
        "cluster_rates": rates,
    }


def optimize_preset_weights(
    base_preset_name: str = "genizah_fragment",
    *,
    investigation_jsonl: Path | None = Path("data/eval/ocr_needs_investigation.jsonl"),
    chaos_audit_json: Path | None = Path("data/eval/chaos_and_missed_ink_audit.json"),
    calibration_report: dict[str, Any] | None = None,
    script_filter: str | None = None,
    preset_filter: str | None = None,
    step_strength: float = 0.15,
) -> dict[str, Any]:
    """Derive bounded, evidence-backed Wave 4 synthetic preset & layout-mix overrides."""
    base_preset = DOMAIN_PRESETS.get(base_preset_name)
    if base_preset is None:
        base_preset = DomainPreset(name=base_preset_name, description="Fallback base preset")

    inv_rows = _load_investigation_jsonl(investigation_jsonl, script=script_filter, preset=preset_filter)
    chaos_rows = _load_chaos_audit(chaos_audit_json)
    clusters = classify_failure_clusters(inv_rows, chaos_rows)
    rates = clusters["cluster_rates"]

    base_dict = asdict(base_preset)
    tuned: dict[str, Any] = {
        k: base_dict[k]
        for k in (
            "washout_prob",
            "washout_swipe_prob",
            "erosion_prob",
            "rubrication_prob",
            "bleedthrough_prob",
            "water_stain_prob",
            "foxing_prob",
            "browning_prob",
            "edge_soiling",
            "cockling_prob",
            "water_warp_prob",
            "mat_prob",
            "blur_prob",
            "tears_holes_prob",
            "strikethrough_prob",
        )
    }
    deltas_rationale: list[dict[str, Any]] = []
    step = max(0.03, min(0.22, float(step_strength)))

    def _bump(field: str, rate: float, reason: str, threshold: float = 0.20, scale: float = 1.0) -> None:
        if rate < threshold:
            return
        old = float(tuned[field])
        delta = min(step * scale, (rate - threshold) * 0.45 * scale + 0.04)
        new = _clamp(old + delta)
        if abs(new - old) >= 0.01:
            tuned[field] = new
            deltas_rationale.append(
                {
                    "field": field,
                    "before": round(old, 3),
                    "after": new,
                    "delta": round(new - old, 3),
                    "trigger_rate": rate,
                    "reason": reason,
                }
            )

    _bump("washout_prob", rates["globally_faint_washout"], "High rate of globally faint/low-contrast failures", threshold=0.15)
    _bump("erosion_prob", rates["globally_faint_washout"], "Faint iron-gall ink strokes benefit from stroke-erosion augmentation", threshold=0.20, scale=0.8)
    _bump("water_stain_prob", rates["patchy_staining_contrast"], "Frequent patchy local contrast drops (stain/washout fronts)", threshold=0.25)
    _bump("washout_swipe_prob", rates["patchy_staining_contrast"], "High local neighbor contrast drop (`max_neighbor_drop >= 0.55`)", threshold=0.30)
    _bump("water_warp_prob", rates["patchy_staining_contrast"], "Coupled moisture staining + geometry warping", threshold=0.35, scale=0.7)
    _bump("mat_prob", rates["heavy_background_clutter_mats"], "High background std / archival mount interference (`unmasked_full_guard`)", threshold=0.15)
    _bump("edge_soiling", rates["heavy_background_clutter_mats"], "Cluttered margins / dark archival borders", threshold=0.20, scale=0.6)
    _bump("bleedthrough_prob", rates["bleedthrough_and_ghosting"], "`mirror_offset` ghosting / verso bleed-through rescues", threshold=0.08)
    _bump("strikethrough_prob", rates["strikethrough_and_crossings"], "Ink heterogeneity & strikethrough-clean rescue triggers", threshold=0.12)
    _bump("tears_holes_prob", rates["severe_tear_or_low_yield"], "Low word yield / missed-writing fragments (physical losses)", threshold=0.20, scale=0.8)
    _bump("cockling_prob", rates["rotated_chaotic_layout"], "High layout chaos / orientation entropy in archival scans", threshold=0.25, scale=0.7)
    _bump("blur_prob", rates["macro_scale_or_crowding"], "Crowded / macro-scale scans needing mild optical blur tolerance", threshold=0.20, scale=0.6)

    # Optional closed-loop realism calibration adjustment (prevents synthetic over-cooking!)
    if calibration_report and isinstance(calibration_report.get("metrics"), dict):
        cm = calibration_report["metrics"]
        if "ink_bg_contrast" in cm:
            z = float(cm["ink_bg_contrast"].get("z_shift") or 0.0)
            if z < -0.8:
                old = float(tuned["washout_prob"])
                tuned["washout_prob"] = _clamp(old - 0.10)
                deltas_rationale.append(
                    {"field": "washout_prob", "before": old, "after": tuned["washout_prob"], "delta": round(tuned["washout_prob"] - old, 3), "trigger_rate": z, "reason": "Realism calibrator: synthetic ink already too faint (z < -0.8)"}
                )
        if "log_laplacian_var" in cm:
            z = float(cm["log_laplacian_var"].get("z_shift") or 0.0)
            if z > 0.8:
                old = float(tuned["blur_prob"])
                tuned["blur_prob"] = _clamp(old + 0.10)
                deltas_rationale.append(
                    {"field": "blur_prob", "before": old, "after": tuned["blur_prob"], "delta": round(tuned["blur_prob"] - old, 3), "trigger_rate": z, "reason": "Realism calibrator: synthetic images sharper than real scans (z > +0.8)"}
                )

    # Recommended Multi-Zone Layout Synthesis mix weights for segmentation (`blla`) hardening
    layout_weights = {
        "marginal_glosses": round(0.11 + 0.14 * rates["rotated_chaotic_layout"], 3),
        "frame_catena_inset": round(0.11 + 0.12 * rates["macro_scale_or_crowding"], 3),
        "three_column_codex_and_list": round(0.10 + 0.10 * rates["macro_scale_or_crowding"], 3),
        "synoptic_mixed_orient_table": 0.07,
        "tapered_colophon_and_goblet": 0.06,
        "diagram_and_cartouche_wrap": 0.07,
        "asymmetric_bifolium_and_strip_ruler": round(0.08 + 0.12 * rates["heavy_background_clutter_mats"], 3),
        "diagonal_hashiya_margins": round(0.06 + 0.10 * rates["rotated_chaotic_layout"], 3),
        "bilingual_two_column": 0.07,
        "interlinear_gloss": round(0.07 + 0.10 * rates["macro_scale_or_crowding"], 3),
        "ledger_table": 0.05,
        "cudl_blue_mat_scrap": round(0.08 + 0.12 * rates["heavy_background_clutter_mats"], 3),
        "jts_graph_grid_card": round(0.07 + 0.10 * rates["heavy_background_clutter_mats"], 3),
    }
    lw_sum = sum(layout_weights.values()) or 1.0
    layout_mix = {k: round(v / lw_sum, 3) for k, v in layout_weights.items()}

    # Anti-hallucination training mix guardrails
    rec_tier2_frac = round(min(0.55, max(0.32, 0.35 + 0.35 * rates["severe_tear_or_low_yield"])), 2)
    rec_synth_ratio = 0.33  # Always capped at ~25% combined synthetic share

    return {
        "base_preset": base_preset.name,
        "script_filter": script_filter or "",
        "preset_filter": preset_filter or "",
        "telemetry_summary": clusters,
        "recommended_training_mix": {
            "synthetic_ratio": rec_synth_ratio,
            "tier2_frac": rec_tier2_frac,
            "curriculum_mix": "1:0.38,2:0.32,3:0.14,4:0.09,5:0.05,6:0.02",
        },
        "recommended_preset_overrides": tuned,
        "recommended_layout_synth_mix": layout_mix,
        "changes": deltas_rationale,
    }


def render_optimizer_markdown(plan: dict[str, Any]) -> str:
    """Render the error-driven Wave 4 preset optimization report as Markdown."""
    ts = plan["telemetry_summary"]
    lines = [
        f"# Error-Driven Wave 4 Synthetic Weight Plan — `{plan['base_preset']}`",
        "",
        f"- **Telemetry Analyzed:** `{ts['investigation_records']}` low-confidence investigation logs + `{ts['chaos_audit_records']}` chaos/missed-ink audits",
        f"- **Recommended Training Mix (Anti-Hallucination Safe):** `synthetic_ratio={plan['recommended_training_mix']['synthetic_ratio']}`, `tier2_frac={plan['recommended_training_mix']['tier2_frac']}`",
        "",
        "## Empirical Failure Cluster Rates",
        "| Failure Cluster | Count | Rate |",
        "|---|---:|---:|",
    ]
    for k, rate in ts["cluster_rates"].items():
        cnt = ts["cluster_counts"].get(k, 0)
        lines.append(f"| `{k}` | {cnt} | {rate * 100:.1f}% |")

    lines.extend(["", "## Proposed Preset Parameter Adjustments"])
    if plan["changes"]:
        lines.append("| Parameter | Before | After | Delta | Rationale |")
        lines.append("|---|---:|---:|---:|---|")
        for ch in plan["changes"]:
            lines.append(f"| `{ch['field']}` | {ch['before']} | **{ch['after']}** | {ch['delta']:+.3f} | {ch['reason']} |")
    else:
        lines.append("Baseline preset weights already align with current failure telemetry.")

    lines.extend(["", "## Recommended Multi-Zone Layout Synthesis Mix (for Segmentation Hardening)"])
    for tmpl, w in plan["recommended_layout_synth_mix"].items():
        lines.append(f"- `{tmpl}`: **{w * 100:.1f}%**")
    return "\n".join(lines) + "\n"
