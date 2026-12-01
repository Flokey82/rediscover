"""Download & compile expanded multi-sense open dictionaries for all 4 domains.

Supports `--download-only` (network fetches to `data/corpora/dictionaries/`) and
`--build-only` (offline compilation into `data/vocabs/official_dict*.json` +
`data/vocabs/dictionaries_v2.sqlite` without disturbing a running server).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import httpx

from rediscover.core.dict_sqlite import compile_vocabs_to_sqlite
from rediscover.domains.arabic_premodern.dictionaries import (
    KAIKKI_ARAMAIC_GZ_URL,
    KAIKKI_HEBREW_GZ_URL,
    KAIKKI_PERSIAN_GZ_URL,
    OPENITI_CLASSICAL_LEXICON_BOOKS,
    fetch_and_build_official_dictionaries,
    fetch_openiti_classical_lexicons,
)
from rediscover.domains.classical_dictionaries import (
    DEFAULT_MORPHEUS_LATIN_INDEX,
    KAIKKI_MODERN_GREEK_GZ_URL,
    LOGEION_SHORTDEFS_GREEK_URL,
    LOGEION_SHORTDEFS_LATIN_URL,
    PERSEUS_MORPHEUS_LATIN_URL,
    WHITAKER_DICTLINE_URL,
    fetch_and_build_classical_dictionary,
    parse_morpheus_latin_lemmata,
)
from rediscover.domains.sanskrit_ayurveda.dictionaries import (
    COLOGNE_DICTS,
    KAIKKI_SANSKRIT_GZ_URL,
    fetch_and_build_sanskrit_dictionary,
)


def _download(client: httpx.Client, url: str, dest: Path, min_bytes: int = 10_000) -> str:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return f"cached ({dest.stat().st_size / 1024 / 1024:.1f} MB)"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                return f"HTTP {resp.status_code}"
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=131072):
                    fh.write(chunk)
            tmp.replace(dest)
        if dest.exists() and dest.stat().st_size >= min_bytes:
            return f"downloaded ({dest.stat().st_size / 1024 / 1024:.1f} MB)"
        return f"too small ({dest.stat().st_size if dest.exists() else 0} B)"
    except Exception as exc:
        return f"error: {exc}"


def download_all(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = ROOT / "data/corpora/openiti/OpenITI_metadata_light.csv"

    print("=== 1. OpenITI Classical Arabic Lexicons ===")
    openiti_paths = fetch_openiti_classical_lexicons(meta_cache=meta_cache, cache_dir=cache_dir, timeout=180.0)
    print(f"  OpenITI lexicons cached ({len(openiti_paths)}/{len(OPENITI_CLASSICAL_LEXICON_BOOKS)}): {[p.stem for p in openiti_paths]}")

    downloads = [
        ("Kaikki Persian", KAIKKI_PERSIAN_GZ_URL, cache_dir / "kaikki_persian.jsonl.gz", 200_000),
        ("Kaikki Hebrew", KAIKKI_HEBREW_GZ_URL, cache_dir / "kaikki_hebrew.jsonl.gz", 100_000),
        ("Kaikki Aramaic", KAIKKI_ARAMAIC_GZ_URL, cache_dir / "kaikki_aramaic.jsonl.gz", 20_000),
        ("Logeion ShortDefs Greek", LOGEION_SHORTDEFS_GREEK_URL, cache_dir / "logeion_shortdefs_greek.tsv", 50_000),
        ("Logeion ShortDefs Latin", LOGEION_SHORTDEFS_LATIN_URL, cache_dir / "logeion_shortdefs_latin.tsv", 50_000),
        ("Kaikki Greek (Koine/Mod)", KAIKKI_MODERN_GREEK_GZ_URL, cache_dir / "kaikki_greek_modern.jsonl.gz", 500_000),
        ("Perseus Latin Morpheus", PERSEUS_MORPHEUS_LATIN_URL, cache_dir / "perseus_morpheus_latin_lemmata.txt", 500_000),
        ("Whitaker's Words DICTLINE", WHITAKER_DICTLINE_URL, cache_dir / "whitaker_dictline.gen", 500_000),
        ("Kaikki Sanskrit", KAIKKI_SANSKRIT_GZ_URL, cache_dir / "kaikki_sanskrit.jsonl.gz", 100_000),
    ]
    for spec in COLOGNE_DICTS:
        downloads.append((f"Cologne {spec['id'].upper()}", spec["url"], cache_dir / spec["filename"], 100_000))

    print("\n=== 2. Downloading Expanded Open Dictionaries ===")
    headers = {"User-Agent": "RediscoverResearchBot/0.2 (historical philology project)"}
    with httpx.Client(timeout=180.0, follow_redirects=True, headers=headers) as client:
        for label, url, dest, min_b in downloads:
            status = _download(client, url, dest, min_bytes=min_b)
            print(f"  {label:30s} -> {status}")


def build_all(cache_dir: Path, vocabs_dir: Path, target_sqlite: str) -> None:
    import json

    print("=== 1. Building Perseus Latin Morpheus JSON (if cached) ===")
    la_mph_raw = cache_dir / "perseus_morpheus_latin_lemmata.txt"
    if la_mph_raw.exists() and la_mph_raw.stat().st_size > 500_000:
        mapping = parse_morpheus_latin_lemmata(la_mph_raw)
        out_p = vocabs_dir / DEFAULT_MORPHEUS_LATIN_INDEX.name
        out_p.write_text(json.dumps(mapping, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"  morpheus_latin_lemmas.json -> {len(mapping):,} inflections")
    else:
        print("  (perseus_morpheus_latin_lemmata.txt not present, skipping)")

    print("\n=== 2. Building Arabic + Persian + Hebrew/Aramaic Index ===")
    openiti_files = [
        cache_dir / f"{book_id}.mARkdown"
        for book_id, _ in OPENITI_CLASSICAL_LEXICON_BOOKS
        if (cache_dir / f"{book_id}.mARkdown").exists()
    ]
    ar = fetch_and_build_official_dictionaries(
        cache_dir=cache_dir,
        output_path=vocabs_dir / "official_dictionaries.json",
        openiti_lexicon_files=openiti_files,
        include_crosslingual_kaikki=True,
    )
    print("  arabic_premodern counts:", ar["counts"])

    print("\n=== 3. Building Ancient/Koine Greek Index ===")
    gr = fetch_and_build_classical_dictionary(
        domain="greek_ancient",
        cache_dir=cache_dir,
        output_path=vocabs_dir / "official_dict_greek.json",
        include_extended=True,
    )
    print("  greek_ancient counts:", gr["counts"])

    print("\n=== 4. Building Classical/Medieval Latin Index ===")
    la = fetch_and_build_classical_dictionary(
        domain="latin_medieval",
        cache_dir=cache_dir,
        output_path=vocabs_dir / "official_dict_latin.json",
        include_extended=True,
    )
    print("  latin_medieval counts:", la["counts"])

    print("\n=== 5. Building Expanded Sanskrit/Ayurveda Index ===")
    sk = fetch_and_build_sanskrit_dictionary(
        cache_dir=cache_dir,
        output_path=vocabs_dir / "official_dict_sanskrit.json",
        include_kaikki=True,
    )
    print("  sanskrit_ayurveda counts:", sk["counts"])

    print(f"\n=== 6. Compiling Multi-Sense SQLite ({target_sqlite}) ===")
    res = compile_vocabs_to_sqlite(vocabs_dir=vocabs_dir, target_filename=target_sqlite, fallback_v2_on_lock=True)
    print("  SQLite compiled:", json.dumps(res, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--target-sqlite", default="dictionaries_v2.sqlite")
    args = ap.parse_args()

    cache_dir = ROOT / "data/corpora/dictionaries"
    vocabs_dir = ROOT / "data/vocabs"
    if args.download_only:
        download_all(cache_dir)
    elif args.build_only:
        build_all(cache_dir, vocabs_dir, args.target_sqlite)
    else:
        download_all(cache_dir)
        build_all(cache_dir, vocabs_dir, args.target_sqlite)


if __name__ == "__main__":
    main()
