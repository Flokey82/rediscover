# Unified HTR Dataset Registry, Converters & Pre-Flight Audit (`rediscover.ocr.datasets`)

Replaces ad-hoc per-corpus fetch/convert scripts with a single declarative registry, canonical **PAGE-XML 2019 + JPEG** converters, and a pre-flight sanity/zero-leakage/epoch-time gate that catches costly training pitfalls *before* launching Kraken/`ketos`.

---

## Components

1. **Declarative Registry & Dual-Layer License Guardrail (`default_registry.yaml`, `registry.py`):**
   - Tracks Zenodo, HuggingFace, URL, and local HTR corpora with `script`, `route_bucket`, `format`, `annotation_license`, `image_license`, `effective_license`, `commercial_safe`, `unicode_norm`, and `max_line_width`.
   - Enforces strict commercial-safety: `commercial_safe` is forced `False` whenever *either* `annotation_license` or `image_license` carries NC, institutional-NC, or unverified terms (e.g., `CC-BY-4.0` XML paired with Gallica/DigiVatLib/Internet Culturale NC images).
   - Provides `compute_effective_model_license()` and `validate_hf_release_target()` to compute the strictest combined license across `(base_model_license, dataset annotation_licenses, dataset image_licenses)` and block NC/unverified weights from being uploaded to `frohrweck/rediscover-models`.
   - Extend or override locally without editing source code by creating `data/corpora_htr/registry_local.yaml`.
2. **Canonical Converters (`converters.py`):**
   - `alto_xml` → PAGE-XML 2019 (preserves or synthesizes baselines)
   - `cvat_xml` → PAGE-XML 2019 (boxes, polygons, polylines)
   - `line_pairs` (`img` + `.gt.txt`/`.txt`) → single-line PAGE-XML 2019
   - `parquet_lines` & `parquet_nomikos` → PAGE-XML 2019 + JPEGs
   - Automatically scrubs macOS `._*`/`__MACOSX` junk, normalizes Unicode (`NFC`/`NFD`), clamps coordinates, and proportionally rescales oversized lines via `--max-width`.
3. **Pre-Flight Audit (`preflight.py`):**
   - Measures line width/height `p50/p90/p95/p99/max` and flags oversized lines (`>1600px` wide) with an empirical CPU/WSL2 `ketos` min/epoch runtime estimate.
   - Checks **zero-leakage overlap** against `data/eval/packs/*/manifest.json` (exact stem, normalized stem, and image MD5).
   - Audits corrupt files, missing images/baselines, duplicate MD5s, mixed NFC/NFD normalization, and foreign-script leakage (e.g., Georgian characters inside Armenian GT).
   - Emits `PASS`, `WARN`, or `FAIL` (exit code `2` on `FAIL` in CLI).
4. **Resumable Ingest (`ingest.py`):**
   - One-command Fetch → Scrub → Convert → Pre-Flight → `ingest_manifest.json`.

---

## CLI Reference

```powershell
# List all registered corpora (optionally filter by script or commercial-safe license)
rediscover htr-list
rediscover htr-list --script latin --commercial-safe

# Convert any supported format to canonical PAGE-XML 2019 with max-width guard
rediscover htr-convert alto_xml path\to\alto_dir path\to\page_out --max-width 1600
rediscover htr-convert line_pairs path\to\lines_dir path\to\page_out --max-width 1400

# Run pre-flight sanity, width/epoch-time, script-purity & zero-leakage audit BEFORE training
rediscover htr-preflight path\to\staged_pagexml --script devanagari --out-md preflight.md

# Resumable Fetch -> Scrub -> Convert -> Pre-Flight for a registered corpus
rediscover htr-ingest s13_syriac_alqosh65 --max-width 1600
```
