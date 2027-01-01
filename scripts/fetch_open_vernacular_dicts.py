#!/usr/bin/env python3
"""Fetch clean, open-license official read-only vernacular dictionaries for Rediscover `postcorr`.

Zero Corpus Contamination Invariant:
  These wordlists live under `data/vocabs/open_dicts/` and are loaded STRICTLY as read-only
  dictionary priors (`HistoricalLexicon.dict_forms`) to shield authentic words from false OCR edits
  (e.g., English `now`, `give`, `born`, `duly`, `therewith`, `whereas`; German `sieden`, `mitnehmen`,
  `umsonst`; Dutch maritime vocabulary) — NEVER inserted into manuscript witness counts.

Sources (all open-source official spellcheck dictionaries):
  - English : LibreOffice `en_GB.dic` + `en_US.dic` (MIT/BSD/LGPL SCOWL-derived)
  - German  : LibreOffice `de_DE_frami.dic` (GPL/LGPL/MPL)
  - Dutch   : OpenTaal `basiswoorden-gekeurd.txt` (BSD/CC-BY certified Dutch wordlist)
  - French  : wooorm/dictionaries `fr/index.dic` (MPL Dicollecte)
  - Italian : LibreOffice `it_IT.dic` (GPL/LGPL/MPL)
"""
from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/vocabs/open_dicts"

SOURCES: dict[str, list[tuple[str, str]]] = {
    "english": [
        ("https://raw.githubusercontent.com/LibreOffice/dictionaries/master/en/en_GB.dic", "hunspell"),
        ("https://raw.githubusercontent.com/LibreOffice/dictionaries/master/en/en_US.dic", "hunspell"),
    ],
    "german": [
        ("https://raw.githubusercontent.com/LibreOffice/dictionaries/master/de/de_DE_frami.dic", "hunspell"),
    ],
    "dutch": [
        ("https://raw.githubusercontent.com/OpenTaal/opentaal-wordlist/master/elements/basiswoorden-gekeurd.txt", "plain"),
    ],
    "french": [
        ("https://raw.githubusercontent.com/wooorm/dictionaries/main/dictionaries/fr/index.dic", "hunspell"),
    ],
    "italian": [
        ("https://raw.githubusercontent.com/LibreOffice/dictionaries/master/it_IT/it_IT.dic", "hunspell"),
    ],
}

# Clean alphabetic word token (letters + internal apostrophe/hyphen only, len >= 2)
WORD_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿßẞ][A-Za-zÀ-ÖØ-öø-ÿßẞ'\-]{1,31}$")


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "RediscoverOpenDictFetcher/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read()
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


# Modern Anglicisms/slang that should never appear in 16th-19th c. historical German
GERMAN_MODERN_DROP: set[str] = {
    "out", "ok", "okay", "app", "web", "blog", "chat", "mail", "cool", "wow",
    "hey", "hi", "bye", "online", "offline", "link", "post", "user", "team",
}


def _expand_en_hunspell(stem: str, flags: str) -> set[str]:
    """Expand the core regular English Hunspell inflection flags (S/D/G/Y/R/T/P)."""
    out = {stem}
    if not flags or len(stem) < 3:
        return out
    vowels = "aeiou"
    if "S" in flags:
        if stem.endswith(("s", "x", "z", "ch", "sh")):
            out.add(stem + "es")
        elif stem.endswith("y") and stem[-2] not in vowels:
            out.add(stem[:-1] + "ies")
        else:
            out.add(stem + "s")
    if "D" in flags:
        if stem.endswith("e"):
            out.add(stem + "d")
        elif stem.endswith("y") and stem[-2] not in vowels:
            out.add(stem[:-1] + "ied")
        else:
            out.add(stem + "ed")
    if "G" in flags:
        if stem.endswith("e") and not stem.endswith("ee"):
            out.add(stem[:-1] + "ing")
        else:
            out.add(stem + "ing")
    if "Y" in flags:
        if stem.endswith("y") and stem[-2] not in vowels:
            out.add(stem[:-1] + "ily")
        elif stem.endswith("le") and len(stem) >= 4 and stem[-3] not in vowels:
            out.add(stem[:-1] + "y")
        else:
            out.add(stem + "ly")
    if "R" in flags:
        out.add(stem + ("r" if stem.endswith("e") else "er"))
    if "T" in flags:
        out.add(stem + ("st" if stem.endswith("e") else "est"))
    if "P" in flags:
        out.add((stem[:-1] + "iness") if (stem.endswith("y") and stem[-2] not in vowels) else (stem + "ness"))
    return out


def _parse_words(text: str, mode: str, lang: str = "") -> set[str]:
    out: set[str] = set()
    lines = text.splitlines()
    start_idx = 1 if (mode == "hunspell" and lines and lines[0].strip().isdigit()) else 0
    for ln in lines[start_idx:]:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        flags = ""
        if mode == "hunspell":
            head = s.split("\t", 1)[0].split(" ", 1)[0].strip()
            if "/" in head:
                s, flags = head.split("/", 1)
            else:
                s = head
        else:
            s = s.split("\t", 1)[0].strip()
            if " " in s:
                continue
        if not s or len(s) < 2:
            continue
        # Skip modern ALL-CAPS acronyms/currency codes (e.g. AUD, USD, PDF, PNG, HTML)
        # so historical OCR confusions like `aud -> and` are never falsely shielded.
        if s.isupper() and len(s) <= 6:
            continue
        if WORD_RE.match(s):
            low = s.lower()
            if lang == "german" and low in GERMAN_MODERN_DROP:
                continue
            if lang == "english" and flags:
                for form in _expand_en_hunspell(low, flags):
                    if WORD_RE.match(form):
                        out.add(form)
            else:
                out.add(low)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict] = {}
    for lang, srcs in SOURCES.items():
        words: set[str] = set()
        used_urls: list[str] = []
        for url, mode in srcs:
            txt = _fetch_text(url)
            w = _parse_words(txt, mode, lang=lang)
            words.update(w)
            used_urls.append(url)
        dst = OUT_DIR / f"{lang}.txt"
        dst.write_text("\n".join(sorted(words)) + "\n", encoding="utf-8")
        meta[lang] = {
            "file": dst.name,
            "n_words": len(words),
            "sources": used_urls,
        }
        print(f"[OK] {lang:8s}: {len(words):7,d} clean dictionary forms -> {dst}", flush=True)

    # Canary verification
    en_w = set((OUT_DIR / "english.txt").read_text(encoding="utf-8").splitlines())
    de_w = set((OUT_DIR / "german.txt").read_text(encoding="utf-8").splitlines())
    nl_w = set((OUT_DIR / "dutch.txt").read_text(encoding="utf-8").splitlines())
    print("\n=== CANARY CHECKS ===", flush=True)
    print("  EN must-have:", {w: (w in en_w) for w in ("now", "give", "born", "duly", "aid", "hat", "therewith", "therein", "thereof", "thereupon", "whereas", "hereunder")})
    print("  EN must-NOT-have (typos):", {w: (w in en_w) for w in ("aud", "ond", "lhe", "tbe", "ths", "sard", "bronght", "upou")})
    print("  DE must-have:", {w: (w in de_w) for w in ("sieden", "mithalten", "mitnehmen", "umsonst", "aufbringen", "verschreiben", "zugegen")})
    print("  DE must-NOT-have (typos/noise):", {w: (w in de_w) for w in ("png", "mensthen", "zwisthen", "lösfell", "ont")})
    print("  NL sample:", {w: (w in nl_w) for w in ("schip", "kapitein", "goederen", "lading", "zeilen", "rekening", "ontvangen")})

    (OUT_DIR / "manifest.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "role": "read_only_postcorr_dict_forms",
                "languages": meta,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
