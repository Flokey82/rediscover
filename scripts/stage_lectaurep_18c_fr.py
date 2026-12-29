#!/usr/bin/env python3
"""Download & stage CC-BY-4.0 LECTAUREP 18c-19c French tabular notary registers (`zenodo.10632593`)."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage_french_18c_maritime import EVAL_ROOT, LECT_DIR, LINES_DIR, OUT_DIR, _extract_xml_corpus
from wave6_ppocrv6_engine import run_wsl, win_to_wsl


def main() -> int:
    t0 = time.time()
    LECT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LINES_DIR.mkdir(parents=True, exist_ok=True)

    xmls = list(LECT_DIR.rglob("*.xml"))
    if len(xmls) < 20:
        wsl_dir = win_to_wsl(LECT_DIR)
        meta_json = LECT_DIR / "_zenodo_meta.json"
        wsl_meta = win_to_wsl(meta_json)
        print("[LECTAUREP] Fetching Zenodo 10632593 metadata via WSL2 OpenSSL curl...", flush=True)
        subprocess.run(
            ["wsl", "--", "curl", "-sS", "--fail", "--max-time", "45", "-o", wsl_meta, "https://zenodo.org/api/records/10632593"],
            check=True,
        )
        rec = json.loads(meta_json.read_text(encoding="utf-8"))
        furl = rec["files"][0]["links"]["self"]
        print(f"[LECTAUREP] Streaming 498 MB CC-BY-4.0 archive via WSL2 curl: {furl}", flush=True)
        subprocess.run(
            ["wsl", "--", "curl", "-L", "--fail", "--retry", "3", "--max-time", "300", "-o", f"{wsl_dir}/lectaurep.zip", furl],
            check=True,
        )
        subprocess.run(["wsl", "--", "unzip", "-q", "-o", f"{wsl_dir}/lectaurep.zip", "-d", wsl_dir], check=True)
        (LECT_DIR / "lectaurep.zip").unlink(missing_ok=True)

    rng = random.Random(1742)
    train_paths: list[str] = []
    n_tr, n_ev = _extract_xml_corpus(
        LECT_DIR,
        "lectaurep",
        rng=rng,
        train_paths=train_paths,
        eval_dir=EVAL_ROOT / "lectaurep_ood",
        max_train=3500,
        max_eval=300,
    )
    if n_tr < 50:
        raise RuntimeError(f"Too few LECTAUREP lines extracted: {n_tr}")
    list_file = OUT_DIR / "lectaurep_train_paths.txt"
    list_file.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    arrow_out = OUT_DIR / "lectaurep_18c_train.arrow"
    run_wsl(f"~/kraken-cuda-venv/bin/ketos compile -F '{win_to_wsl(list_file)}' -o '{win_to_wsl(arrow_out)}' --workers 6")
    print(f"LECTAUREP DONE in {(time.time()-t0)/60:.1f}m -> {arrow_out} ({arrow_out.stat().st_size/1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
