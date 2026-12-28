#!/usr/bin/env python3
"""Scaffold a new End-to-End Rediscover Archival Transcription Project from templates/archival_project/.

Usage:
  .venv/Scripts/python.exe scripts/init_archival_project.py \
      --slug bavarikon_rural_courts \
      --title "Bavarian-Austrian Border Rural Court & Council Books (1598-1799)" \
      --archive "bavarikon / Stadtarchiv Wasserburg am Inn / BSB-MDZ"
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TPL_DIR = ROOT / "templates/archival_project"


def main() -> int:
    ap = argparse.ArgumentParser(description="Initialize a new Rediscover E2E archival transcription project.")
    ap.add_argument("--slug", required=True, help="Snake_case project slug (e.g. bavarikon_rural_courts)")
    ap.add_argument("--title", required=True, help="Human-readable collection title")
    ap.add_argument("--archive", required=True, help="Holding institution / portal name")
    ap.add_argument("--force", action="store_true", help="Overwrite existing files if directory exists")
    args = ap.parse_args()

    slug = args.slug.strip().lower().replace("-", "_").replace(" ", "_")
    proj_dir = ROOT / "projects" / slug
    proj_dir.mkdir(parents=True, exist_ok=True)

    # Also ensure local data working dirs exist cleanly
    for sub in ("scans", "exports", "eval", "releases"):
        (ROOT / "data" / sub / (f"{slug}_qc" if sub == "eval" else slug)).mkdir(parents=True, exist_ok=True)

    repl = {
        "{{SLUG}}": slug,
        "{{TITLE}}": args.title.strip(),
        "{{ARCHIVE}}": args.archive.strip(),
        "{{DATE}}": time.strftime("%Y-%m-%d"),
        "{{ZENODO_URL}}": "https://doi.org/10.5281/zenodo.PENDING",
        "{{HF_URL}}": f"https://huggingface.co/datasets/frohrweck/{slug.replace('_', '-')}",
        "{{RIGHTS_STATEMENT}}": "(Insert verified zero-image or PDM 1.0 rights statement here.)",
        "{{CER_ESTIMATE}}": "3-8%",
    }

    mapping = [
        ("project.yaml", "project.yaml"),
        ("README_TEMPLATE.md", "README.md"),
        ("courtesy_email_template.md", "courtesy_email.md"),
    ]
    for src_name, dst_name in mapping:
        dst = proj_dir / dst_name
        if dst.exists() and not args.force:
            print(f"[SKIP exists] {dst.relative_to(ROOT)}")
            continue
        txt = (TPL_DIR / src_name).read_text(encoding="utf-8")
        for k, v in repl.items():
            txt = txt.replace(k, v)
        dst.write_text(txt, encoding="utf-8", newline="\n")
        print(f"[CREATED] {dst.relative_to(ROOT)}")

    print(f"\nProject scaffold ready at: {proj_dir.relative_to(ROOT)}")
    print("Next step: Follow docs/ARCHIVAL_TRANSCRIPTION_PLAYBOOK.md (Phase 0 -> Phase 6).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
