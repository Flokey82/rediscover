"""Build a unified OCR Model-Version Provenance Registry across all OCR'd manuscripts & campaigns.

Scans:
  - `data/ocr/*.ocr.json` (archival OcrDocument bundles)
  - `data/eval/campaigns/*.json` (Dent & Campaign discovery runs)
  - Live WSL2 `~/kraken-models/` SHA-256 digests + `KRAKEN_MODEL_VERSIONS`

Outputs:
  - `data/ocr/ocr_provenance_registry.json` (machine-queryable upgrade index)
  - `data/ocr/ocr_provenance_registry.md` (human-readable summary table with `reocr_recommended` flags)

Enables instant filtering of any previously OCR'd manuscript/folio whose model version or checkpoint
SHA-256 predates the currently promoted specialist fine-tune or Wave 4 archival BLLA segmenter.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rediscover.ocr.adapters.kraken_wsl import (
    KRAKEN_MODELS,
    KRAKEN_MODEL_VERSIONS,
    KRAKEN_SEG_MODEL_VERSIONS,
    resolve_model_version_meta,
    resolve_seg_model_version_meta,
)


SUPERSEDED_BY_SPECIALIST: dict[str, str] = {
    "arabic_muharaf": "arabic_documentary_ft",
    "arabic_tarima": "arabic_documentary_ft",
    "hebrew_biblia": "hebrew_genizah_ft",
    "greek_minuscule": "greek_byz_ren_ft",
    "syriac_sophro_mhiro": "syriac_codex_ft",
}


def fetch_current_wsl_model_hashes(distro: str | None = "Debian") -> dict[str, dict[str, Any]]:
    """Query SHA-256 (12-char) and mtime of every model file in WSL `~/kraken-models/` (CPU-only)."""
    py_code = "\n".join(
        [
            "import hashlib, json, pathlib",
            "from datetime import datetime, timezone",
            "d = pathlib.Path.home() / 'kraken-models'",
            "out = {}",
            "for p in sorted(d.glob('*')):",
            "    if p.is_file() and p.suffix in {'.mlmodel', '.safetensors'}:",
            "        h = hashlib.sha256(p.read_bytes()).hexdigest()[:12]",
            "        st = p.stat()",
            "        out[p.name] = {'sha256_12': h, 'size_bytes': st.st_size, 'mtime_utc': datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()}",
            "print(json.dumps(out))",
        ]
    )
    cmd = ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", "python3", "-c", py_code]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {}


def _infer_preset_from_str(model_str: str) -> str:
    s = (model_str or "").strip()
    if not s:
        return ""
    low = s.lower()
    if "lemonade" in low or "gemma" in low or "qwen" in low or "gemini" in low:
        return s
    # Handle ensemble strings like "arabic_documentary_ft+arabic_documentary_ft_synth_v3 [CTC-Beam]"
    head = s.split("[")[0].split("+")[0].strip()
    if head.startswith("Kraken (") and head.endswith(")"):
        head = head[len("Kraken (") : -1].strip()
    if head in KRAKEN_MODELS:
        return head
    meta = resolve_model_version_meta(head)
    return meta["preset_id"] or head


def _evaluate_upgrade_status(
    *,
    preset_id: str,
    recorded_version: str,
    recorded_sha: str,
    recorded_seg_id: str,
    run_timestamp: str,
    current_hashes: dict[str, dict[str, Any]],
) -> tuple[bool, str, dict[str, Any]]:
    """Determine whether a newer promoted checkpoint exists than what produced this OCR output."""
    if not preset_id or preset_id not in KRAKEN_MODELS:
        return False, "non-Kraken or external VLM model", {}

    info = KRAKEN_MODELS[preset_id]
    fname = Path(info["path"]).name
    cur_file = current_hashes.get(fname, {})
    cur_ver = KRAKEN_MODEL_VERSIONS.get(preset_id, "unknown")
    cur_sha = cur_file.get("sha256_12", "")
    cur_mtime = cur_file.get("mtime_utc", "")

    current_info = {
        "latest_preset_id": preset_id,
        "latest_model_version": cur_ver,
        "latest_sha256_12": cur_sha,
        "latest_mtime_utc": cur_mtime,
    }

    reasons: list[str] = []
    if preset_id in SUPERSEDED_BY_SPECIALIST:
        sup = SUPERSEDED_BY_SPECIALIST[preset_id]
        sup_ver = KRAKEN_MODEL_VERSIONS.get(sup, "latest")
        reasons.append(f"base model superseded by promoted specialist `{sup}@{sup_ver}`")

    if recorded_sha and cur_sha:
        if recorded_sha != cur_sha:
            reasons.append(f"checkpoint hash changed ({recorded_sha} -> {cur_sha} / {cur_ver})")
    else:
        # Prior run pre-dated SHA-256 provenance tracking: compare run timestamp against current model mtime
        if recorded_version and recorded_version != cur_ver and recorded_version != "unrecorded":
            reasons.append(f"version upgraded ({recorded_version} -> {cur_ver})")
        elif run_timestamp and cur_mtime and run_timestamp < cur_mtime:
            reasons.append(f"model retrained after OCR run (run={run_timestamp[:10]} < model={cur_mtime[:10]}, now {cur_ver})")

    if recorded_seg_id in {"", "stock_blla"} and "blla_wave4_archival.mlmodel" in current_hashes:
        # Note archival BLLA availability without forcing re-OCR on crisp folios
        current_info["wave4_blla_available"] = True

    if reasons:
        return True, "; ".join(reasons), current_info
    if recorded_sha and cur_sha and recorded_sha == cur_sha:
        return False, f"up to date ({preset_id}@{cur_ver}, sha256={cur_sha})", current_info
    return False, f"up to date ({preset_id}@{cur_ver})", current_info


def build_registry(data_root: Path, *, query_wsl: bool = True) -> dict[str, Any]:
    current_hashes = fetch_current_wsl_model_hashes() if query_wsl else {}

    # 1. Active model catalog snapshot
    active_models: dict[str, Any] = {}
    for pid, meta in KRAKEN_MODELS.items():
        fname = Path(meta["path"]).name
        fh = current_hashes.get(fname, {})
        active_models[pid] = {
            "model_version": KRAKEN_MODEL_VERSIONS.get(pid, "unknown"),
            "filename": fname,
            "script": meta.get("script", ""),
            "synthetic_augmented": bool(meta.get("synthetic_augmented", False)),
            "sha256_12": fh.get("sha256_12", ""),
            "mtime_utc": fh.get("mtime_utc", ""),
            "installed": bool(fh),
        }

    records: list[dict[str, Any]] = []

    # 2. Scan data/ocr/*.ocr.json (document-level bundles)
    ocr_dir = data_root / "ocr"
    if ocr_dir.exists():
        for p in sorted(ocr_dir.glob("*.ocr.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            pages = doc.get("pages") or []
            meta = doc.get("metadata") or {}
            run_ts = str(meta.get("created_at") or datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat())

            # Collect distinct model provenance signatures across pages
            page_provs = [
                (pg.get("metadata") or {}).get("model_provenance")
                for pg in pages
                if isinstance((pg.get("metadata") or {}).get("model_provenance"), dict)
            ]
            if page_provs:
                # Group by preset_id + model_version + sha256_12
                sigs = Counter(
                    (
                        pr.get("preset_id", ""),
                        pr.get("model_version", ""),
                        pr.get("model_sha256_12", ""),
                        pr.get("seg_model_id", "stock_blla"),
                    )
                    for pr in page_provs
                )
                top_preset, top_ver, top_sha, top_seg = sigs.most_common(1)[0][0]
                distinct_models = [
                    f"{k[0]}@{k[1]}[{k[2][:8] or 'nohash'}]" for k, _ in sigs.most_common()
                ]
            else:
                raw_models = Counter(str(pg.get("model_used") or "") for pg in pages if pg.get("model_used"))
                top_raw = raw_models.most_common(1)[0][0] if raw_models else str(meta.get("primary_preset") or "")
                top_preset = _infer_preset_from_str(top_raw)
                top_ver = "unrecorded"
                top_sha = ""
                top_seg = str(meta.get("seg_model_id") or "stock_blla")
                distinct_models = [top_raw] if top_raw else []

            reocr, reason, latest = _evaluate_upgrade_status(
                preset_id=top_preset,
                recorded_version=top_ver,
                recorded_sha=top_sha,
                recorded_seg_id=top_seg,
                run_timestamp=run_ts,
                current_hashes=current_hashes,
            )
            records.append(
                {
                    "source_kind": "ocr_document",
                    "source_file": str(p.relative_to(data_root)).replace("\\", "/"),
                    "doc_id": doc.get("doc_id", p.stem),
                    "title": doc.get("title", p.stem),
                    "page_count": len(pages),
                    "ocr_timestamp_utc": run_ts,
                    "primary_preset": top_preset,
                    "recorded_model_version": top_ver,
                    "recorded_sha256_12": top_sha,
                    "recorded_seg_model": top_seg,
                    "models_observed": distinct_models,
                    "reocr_recommended": reocr,
                    "reocr_reason": reason,
                    "latest_model_info": latest,
                }
            )

    # 3. Scan data/eval/campaigns/*.json (campaign runs)
    camp_dir = data_root / "eval" / "campaigns"
    if camp_dir.exists():
        for p in sorted(camp_dir.glob("*.json")):
            if p.name.endswith("_pilot_ab.json"):
                continue
            try:
                cdata = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            rows = cdata.get("results") or cdata.get("items") or []
            if not isinstance(rows, list) or not rows:
                continue
            run_ts = str(cdata.get("created_at") or datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat())

            # Tally per-model versions in campaign
            preset_counts: Counter[tuple[str, str, str, str]] = Counter()
            for r in rows:
                if not isinstance(r, dict):
                    continue
                prov = r.get("model_provenance") if isinstance(r.get("model_provenance"), dict) else {}
                pid = (
                    prov.get("preset_id")
                    or r.get("kraken_preset")
                    or _infer_preset_from_str(str(r.get("model_used") or r.get("preset") or cdata.get("preset") or ""))
                )
                ver = prov.get("model_version") or r.get("model_version") or "unrecorded"
                sha = prov.get("model_sha256_12") or r.get("model_sha256_12") or ""
                seg = prov.get("seg_model_id") or r.get("seg_model_id") or "stock_blla"
                preset_counts[(str(pid), str(ver), str(sha), str(seg))] += 1

            if preset_counts:
                top_preset, top_ver, top_sha, top_seg = preset_counts.most_common(1)[0][0]
                distinct_models = [
                    f"{k[0]}@{k[1]}[{k[2][:8] or 'nohash'}] ({cnt}x)" for k, cnt in preset_counts.most_common()
                ]
            else:
                top_preset, top_ver, top_sha, top_seg = "", "unrecorded", "", "stock_blla"
                distinct_models = []

            reocr, reason, latest = _evaluate_upgrade_status(
                preset_id=top_preset,
                recorded_version=top_ver,
                recorded_sha=top_sha,
                recorded_seg_id=top_seg,
                run_timestamp=run_ts,
                current_hashes=current_hashes,
            )
            records.append(
                {
                    "source_kind": "campaign",
                    "source_file": str(p.relative_to(data_root)).replace("\\", "/"),
                    "doc_id": cdata.get("run_id", p.stem),
                    "title": cdata.get("run_id", p.stem),
                    "page_count": len(rows),
                    "ocr_timestamp_utc": run_ts,
                    "primary_preset": top_preset,
                    "recorded_model_version": top_ver,
                    "recorded_sha256_12": top_sha,
                    "recorded_seg_model": top_seg,
                    "models_observed": distinct_models,
                    "reocr_recommended": reocr,
                    "reocr_reason": reason,
                    "latest_model_info": latest,
                }
            )

    reocr_count = sum(1 for r in records if r["reocr_recommended"])
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_ocr_bundles_and_campaigns": len(records),
        "reocr_recommended_count": reocr_count,
        "active_kraken_models": active_models,
        "active_seg_models": {
            "stock_blla": {"version": KRAKEN_SEG_MODEL_VERSIONS["stock_blla"]},
            "blla_wave4_archival": {
                "version": KRAKEN_SEG_MODEL_VERSIONS["blla_wave4_archival"],
                **current_hashes.get("blla_wave4_archival.mlmodel", {}),
            },
        },
        "records": records,
    }


def write_registry(data_root: Path, reg: dict[str, Any]) -> tuple[Path, Path]:
    out_json = data_root / "ocr" / "ocr_provenance_registry.json"
    out_md = data_root / "ocr" / "ocr_provenance_registry.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Rediscover OCR Model-Version Provenance Registry",
        "",
        f"- **Generated (UTC):** `{reg['generated_at_utc']}`",
        f"- **Tracked OCR Documents & Campaigns:** `{reg['total_ocr_bundles_and_campaigns']}` (`{reg['reocr_recommended_count']}` flagged `reocr_recommended` due to newer promoted checkpoints)",
        "",
        "## OCR'd Documents & Campaigns",
        "| Source | Doc / Run ID | Pages | Run Date | Recorded Model & Version | Segmenter | Upgrade Status |",
        "|---|---|---:|---|---|---|---|",
    ]
    for r in reg["records"]:
        sha = f" `{r['recorded_sha256_12'][:8]}`" if r["recorded_sha256_12"] else ""
        model_col = f"`{r['primary_preset']}@{r['recorded_model_version']}`{sha}" if r["primary_preset"] else "—"
        status_badge = "**RE-OCR AVAILABLE**" if r["reocr_recommended"] else "Up to date"
        lines.append(
            f"| `{r['source_kind']}` | `{r['doc_id']}` | {r['page_count']} | `{r['ocr_timestamp_utc'][:10]}` | "
            f"{model_col} | `{r['recorded_seg_model']}` | {status_badge}: {r['reocr_reason']} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_json, out_md


def main() -> int:
    ap = argparse.ArgumentParser(description="Build OCR model-version provenance registry.")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--no-wsl", action="store_true", help="Skip live WSL SHA-256 query.")
    args = ap.parse_args()

    reg = build_registry(args.data_root, query_wsl=not args.no_wsl)
    jpath, mpath = write_registry(args.data_root, reg)
    print(
        f"[provenance-registry] Wrote {jpath} and {mpath} "
        f"({reg['total_ocr_bundles_and_campaigns']} entries, {reg['reocr_recommended_count']} upgradeable).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
