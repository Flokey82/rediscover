"""Download & extract verified Section 13 Multi-Script Expansion corpora into `data/corpora_htr/s13_*`.

Features:
  - Resumable (skips already-extracted files)
  - Strips macOS `._*` and `__MACOSX` junk immediately upon extraction
  - Records exact license, source URL, and file inventory in `manifest.json`
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

USER_AGENT = "Rediscover-Section13-Expansion/1.0"
BASE_DIR = Path("data/corpora_htr")

ZENODO_SPECS: dict[str, dict[str, Any]] = {
    "s13_german_dresden_kurrent": {
        "record_id": 15303243,
        "license": "CC-BY-4.0",
        "domain": "german_kurrent",
        "title": "Dresdner Hofdiarien 1673 (SLUB Mscr.Dresd.K.117, Saxon Kanzleikurrent)",
    },
    "s13_german_kurrent_19c_swiss": {
        "record_id": 4746341,
        "license": "CC-BY-4.0",
        "domain": "german_kurrent",
        "title": "19th-c. German Kurrent Human GT (Minutes of the Swiss Federal Council 1848-1903)",
    },
    "s13_german_bbaw_waterdamaged": {
        "record_id": 21438740,
        "license": "CC-BY-4.0",
        "domain": "german_kanzlei",
        "title": "BBAW Regesta Imperii 15th-c. ENHG Water-Damaged Chancery Human GT",
    },
    "s13_german_bbaw_kanzlei": {
        "record_id": 21257167,
        "license": "CC-BY-4.0",
        "domain": "german_kanzlei",
        "title": "BBAW Regesta Imperii 15th-c. Early New High German Diplomatic Chancery GT",
    },
    "s13_german_icfhr2016_kanzlei": {
        "record_id": 1297399,
        "license": "CC-BY-4.0",
        "domain": "german_kanzlei",
        "title": "ICFHR 2016 Ratsprotokolle (1470-1805 German Chancery GT)",
    },
    "s13_french_cremma17": {
        "record_id": 10813666,
        "license": "CC-BY-4.0",
        "domain": "western_early_modern",
        "title": "CREMMA-MSS-17 Early Modern French GT",
    },
    "s13_french_cremma18": {
        "record_id": 10813111,
        "license": "CC-BY-4.0",
        "domain": "western_early_modern",
        "title": "CREMMA-MSS-18 18th-c. French GT",
    },
    "s13_arabic_agapet": {
        "record_id": 15473122,
        "license": "CC-BY-4.0",
        "domain": "arabic_documentary",
        "title": "Agapet Christian Arabic HTR GT (Sin423, BnF Arabe 76, SA-418)",
    },
    "s13_arabic_haam": {
        "record_id": 21627021,
        "license": "CC-BY-4.0",
        "domain": "arabic_documentary",
        "title": "HAAM Hierarchical Dataset of Ancient Arabic Manuscripts",
    },
    "s13_greek_helldate": {
        "record_id": 15083590,
        "license": "CC-BY-NC-4.0",
        "domain": "greek_papyrus",
        "title": "Hell-Date EGRAPSA Hellenistic Dated Papyri Dataset",
    },
}

HF_SPECS: dict[str, dict[str, Any]] = {
    "s13_syriac_alqosh65": {
        "repo": "nomikos-project/syriac-manuscript-htr",
        "license": "CC-BY-4.0 (annotations)",
        "domain": "syriac_codex",
        "title": "Nomikos East Syriac Manuscript HTR (Alqosh 65)",
        "all_files": True,
    },
    "s13_greek_bnf1360": {
        "repo": "nomikos-project/greek-manuscript-htr",
        "license": "CC-BY-4.0 (annotations)",
        "domain": "greek_byzantine",
        "title": "Nomikos Greek Manuscript HTR (BnF Grec 1360)",
        "all_files": True,
    },
    "s13_coptic_scam_b": {
        "repo": "blowing-up-groundhogs/scam",
        "license": "CC-BY-4.0",
        "domain": "coptic_codex",
        "title": "SCAM-B Napoli Sahidic Coptic (annotations + transcriptions)",
        "prefix_filter": ["README.md", "annotations/", "transcriptions/scam_b/"],
    },
    "s13_sanskrit_himalaya": {
        "repo": "himalaya-ai/devanagari_ocr_dataset",
        "license": "Apache-2.0",
        "domain": "sanskrit_devanagari",
        "title": "Himalaya-AI Devanagari OCR Dataset (Apache-2.0 commercial-safe)",
        "max_batches": 3,
    },
}


def _clean_macos_junk(root: Path) -> int:
    removed = 0
    for p in list(root.rglob("*")):
        if not p.exists():
            continue
        if p.name == "__MACOSX" and p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
        elif p.is_file() and p.name.startswith("._"):
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def _download_file(client: httpx.Client, url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1 << 20):
                f.write(chunk)
    tmp.replace(dest)


def _extract_archive(arch: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    name_l = arch.name.lower()
    if name_l.endswith(".zip"):
        with zipfile.ZipFile(arch, "r") as zf:
            for info in zf.infolist():
                if "__MACOSX" in info.filename or Path(info.filename).name.startswith("._"):
                    continue
                zf.extract(info, out_dir)
    elif name_l.endswith((".tgz", ".tar.gz", ".tar")):
        with tarfile.open(arch, "r:*") as tf:
            members = [
                m for m in tf.getmembers()
                if "__MACOSX" not in m.name and not Path(m.name).name.startswith("._")
            ]
            tf.extractall(out_dir, members=members)


def fetch_zenodo(client: httpx.Client, cid: str, spec: dict[str, Any]) -> None:
    t0 = time.perf_counter()
    cdir = BASE_DIR / cid
    arch_dir = cdir / "archives"
    ext_dir = cdir / "extracted"
    mf_path = cdir / "manifest.json"
    if mf_path.exists():
        print(f"[SKIP] {cid} already fetched ({mf_path})", flush=True)
        return

    rid = spec["record_id"]
    print(f"[ZENODO] Fetching {cid} (record {rid})...", flush=True)
    rec = client.get(f"https://zenodo.org/api/records/{rid}").json()
    files = rec.get("files") or []
    only = set(spec.get("only_files") or [])

    downloaded: list[str] = []
    for f in files:
        key = f["key"]
        if only and key not in only:
            continue
        url = f["links"]["self"]
        sz_mb = f.get("size", 0) / 1e6
        if key.lower().endswith((".zip", ".tgz", ".tar.gz", ".tar")):
            dest = arch_dir / key
            print(f"  downloading {key} ({sz_mb:.1f} MB)...", flush=True)
            _download_file(client, url, dest)
            sub_out = ext_dir / Path(key).stem
            _extract_archive(dest, sub_out)
        else:
            dest = ext_dir / key
            _download_file(client, url, dest)
        downloaded.append(key)

    junk = _clean_macos_junk(ext_dir)
    mf = {
        "id": cid,
        "source_url": f"https://zenodo.org/records/{rid}",
        "license": spec["license"],
        "domain": spec["domain"],
        "title": spec["title"],
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "downloaded_files": downloaded,
        "junk_removed": junk,
    }
    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    print(f"[OK] {cid}: {len(downloaded)} files in {mf['elapsed_sec']}s (junk cleaned: {junk})", flush=True)


def fetch_hf(client: httpx.Client, cid: str, spec: dict[str, Any]) -> None:
    t0 = time.perf_counter()
    cdir = BASE_DIR / cid
    ext_dir = cdir / "extracted"
    mf_path = cdir / "manifest.json"
    if mf_path.exists():
        print(f"[SKIP] {cid} already fetched ({mf_path})", flush=True)
        return

    repo = spec["repo"]
    print(f"[HF] Fetching {cid} ({repo})...", flush=True)
    meta = client.get(f"https://huggingface.co/api/datasets/{repo}").json()
    sibs = [s["rfilename"] for s in meta.get("siblings") or []]
    chosen: list[str] = []
    if spec.get("all_files"):
        chosen = [f for f in sibs if not f.startswith(".")]
    elif spec.get("prefix_filter"):
        prefs = spec["prefix_filter"]
        chosen = [f for f in sibs if any(f.startswith(p) for p in prefs)]
    elif spec.get("max_batches"):
        mb = int(spec["max_batches"])
        for f in sibs:
            if f.startswith("."):
                continue
            if "images_batch_" in f:
                try:
                    num = int(f.split("images_batch_")[1].split(".")[0])
                    if num <= mb:
                        chosen.append(f)
                except ValueError:
                    pass
            else:
                chosen.append(f)

    downloaded: list[str] = []
    for rf in chosen:
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rf}"
        dest = ext_dir / rf
        print(f"  downloading {rf}...", flush=True)
        _download_file(client, url, dest)
        if dest.name.lower().endswith((".tar.gz", ".tgz", ".zip")):
            _extract_archive(dest, ext_dir / dest.stem.replace(".tar", ""))
        downloaded.append(rf)

    junk = _clean_macos_junk(ext_dir)
    mf = {
        "id": cid,
        "source_url": f"https://huggingface.co/datasets/{repo}",
        "license": spec["license"],
        "domain": spec["domain"],
        "title": spec["title"],
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "downloaded_files": downloaded,
        "junk_removed": junk,
    }
    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    print(f"[OK] {cid}: {len(downloaded)} files in {mf['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch Section 13 expansion corpora")
    ap.add_argument("--only", nargs="*", default=None, help="Subset of corpus IDs to fetch")
    args = ap.parse_args()
    wanted = set(args.only) if args.only else None

    with httpx.Client(timeout=180, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for cid, spec in HF_SPECS.items():
            if wanted and cid not in wanted:
                continue
            try:
                fetch_hf(client, cid, spec)
            except Exception as exc:
                print(f"[ERR] {cid}: {exc}", flush=True)
        for cid, spec in ZENODO_SPECS.items():
            if wanted and cid not in wanted:
                continue
            try:
                fetch_zenodo(client, cid, spec)
            except Exception as exc:
                print(f"[ERR] {cid}: {exc}", flush=True)


if __name__ == "__main__":
    main()
