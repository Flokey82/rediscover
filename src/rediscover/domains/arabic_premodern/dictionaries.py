"""Official Arabic Dictionary Cross-Check (Classical Lexicons + Dozy's Supplement + Wiktionary).

Classifies every discovered rare-word cluster into 4 scientifically meaningful lexicon tiers:
  - 'in_classical_dict': attested in canonical classical lexicons (al-Ayn / al-Sihah / Lisan / Wiktionary)
  - 'dozy_only': absent from classical Arabic lexicons, recorded only in Dozy's Supplement (Takmilat al-Ma'ajim)
  - 'unrecorded_variant': exact spelling absent from all official dictionaries, but its dotless positional rasm
    matches an official dictionary headword (candidate scribal tashif / unrecorded historical orthography)
  - 'unattested': neither exact form nor dotless rasm appears in any loaded official dictionary!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from rediscover.domains.arabic_premodern.rasm import (
    normalize_arabic,
    strip_safe_clitics,
    to_rasm,
)

ARABIC_LEX_WORD_RE = re.compile(r"[\u0621-\u064A\u0671\u064B-\u065F\u0670]+")

KAIKKI_ARABIC_URL = "https://kaikki.org/dictionary/Arabic/kaikki.org-dictionary-Arabic.jsonl"
AZERMANE_RAW_BASE = "https://raw.githubusercontent.com/azermane/Arabic-Dictionaries/master"
DOZY_URL = f"{AZERMANE_RAW_BASE}/{quote('تكملة المعاجم العربية.txt')}"
AL_AYN_URL = f"{AZERMANE_RAW_BASE}/Al_Khalil_Al_Ayn.txt"
LISAN345_URL = "https://raw.githubusercontent.com/git85hub/lisan345/main/data/lisan345.csv"


def _extract_tokens_from_lexicon_text(text: str, min_len: int = 3) -> set[str]:
    """Extract normalized Arabic forms and definite-stripped stems from a classical lexicon text."""
    vocab: set[str] = set()
    for surface in ARABIC_LEX_WORD_RE.findall(text):
        norm = normalize_arabic(surface)
        if len(norm) < min_len:
            continue
        vocab.add(norm)
        stripped = strip_safe_clitics(norm)
        if len(stripped) >= min_len:
            vocab.add(stripped)
    return vocab


def fetch_and_build_official_dictionaries(
    cache_dir: Path,
    output_path: Path,
    include_kaikki: bool = True,
    include_dozy: bool = True,
    include_al_ayn: bool = True,
    openiti_lexicon_files: list[Path] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Download open official Arabic dictionaries and compile a fast cross-check index."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Rediscover/0.1"}

    classical_terms: set[str] = set()
    dozy_terms: set[str] = set()
    wiktionary_terms: set[str] = set()
    wiktionary_glosses: dict[str, str] = {}
    sources_meta: list[dict[str, Any]] = []

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        # 1. al-Khalil's Kitab al-'Ayn (8th c. foundational Arabic lexicon)
        if include_al_ayn:
            ayn_path = cache_dir / "Al_Khalil_Al_Ayn.txt"
            if not ayn_path.exists() or ayn_path.stat().st_size < 100_000:
                r = client.get(AL_AYN_URL)
                if r.status_code == 200:
                    ayn_path.write_bytes(r.content)
            if ayn_path.exists() and ayn_path.stat().st_size > 100_000:
                toks = _extract_tokens_from_lexicon_text(ayn_path.read_text(encoding="utf-8", errors="replace"))
                classical_terms.update(toks)
                sources_meta.append(
                    {
                        "name": "Kitab al-'Ayn (al-Khalil ibn Ahmad, d. 170 AH)",
                        "tier": "classical",
                        "source_url": AL_AYN_URL,
                        "terms_indexed": len(toks),
                    }
                )

        # 2. Optional local OpenITI classical lexicons (e.g., al-Sihah, Lisan al-Arab, Qamus)
        for lpath in openiti_lexicon_files or []:
            if lpath.exists() and lpath.stat().st_size > 10_000:
                toks = _extract_tokens_from_lexicon_text(lpath.read_text(encoding="utf-8", errors="replace"))
                classical_terms.update(toks)
                sources_meta.append(
                    {
                        "name": lpath.stem,
                        "tier": "classical",
                        "source_url": f"openiti:{lpath.name}",
                        "terms_indexed": len(toks),
                    }
                )

        # 3. Reinhart Dozy's Supplement aux dictionnaires arabes (Arabic translation Takmilat al-Ma'ajim)
        if include_dozy:
            dozy_path = cache_dir / "Dozy_Takmilat_al_Maajim.txt"
            if not dozy_path.exists() or dozy_path.stat().st_size < 100_000:
                r = client.get(DOZY_URL)
                if r.status_code == 200:
                    dozy_path.write_bytes(r.content)
            if dozy_path.exists() and dozy_path.stat().st_size > 100_000:
                toks = _extract_tokens_from_lexicon_text(dozy_path.read_text(encoding="utf-8", errors="replace"))
                dozy_terms.update(toks)
                sources_meta.append(
                    {
                        "name": "Dozy Supplement aux dictionnaires arabes (Takmilat al-Ma'ajim)",
                        "tier": "dozy_supplement",
                        "source_url": DOZY_URL,
                        "terms_indexed": len(toks),
                    }
                )

        # 4. Arabic Wiktionary (Kaikki JSONL, CC-BY-SA 4.0) — structured headwords, forms & English glosses
        if include_kaikki:
            kaikki_path = cache_dir / "kaikki_arabic.jsonl"
            if not kaikki_path.exists() or kaikki_path.stat().st_size < 1_000_000:
                with client.stream("GET", KAIKKI_ARABIC_URL) as resp:
                    if resp.status_code == 200:
                        with open(kaikki_path, "wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=131072):
                                fh.write(chunk)
            if kaikki_path.exists() and kaikki_path.stat().st_size > 1_000_000:
                w_count = 0
                with open(kaikki_path, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        word = str(obj.get("word") or "")
                        norm = normalize_arabic(word)
                        if len(norm) >= 3:
                            wiktionary_terms.add(norm)
                            stripped = strip_safe_clitics(norm)
                            if len(stripped) >= 3:
                                wiktionary_terms.add(stripped)
                            w_count += 1
                            # Save compact first English gloss for known dictionary hits
                            if norm not in wiktionary_glosses:
                                senses = obj.get("senses") or []
                                for sn in senses:
                                    gl = sn.get("glosses") or []
                                    if gl:
                                        wiktionary_glosses[norm] = str(gl[0])[:140]
                                        break
                        # Also index inflected forms listed in Wiktionary
                        for fm in (obj.get("forms") or [])[:25]:
                            f_norm = normalize_arabic(str(fm.get("form") or ""))
                            if len(f_norm) >= 3:
                                wiktionary_terms.add(f_norm)
                sources_meta.append(
                    {
                        "name": "Arabic Wiktionary (Kaikki JSONL, CC-BY-SA 4.0)",
                        "tier": "wiktionary",
                        "source_url": KAIKKI_ARABIC_URL,
                        "terms_indexed": len(wiktionary_terms),
                        "entries_parsed": w_count,
                    }
                )

    return compile_official_dictionary_index(
        classical_terms=classical_terms,
        dozy_terms=dozy_terms,
        wiktionary_terms=wiktionary_terms,
        wiktionary_glosses=wiktionary_glosses,
        sources_meta=sources_meta,
        output_path=output_path,
    )


def compile_official_dictionary_index(
    classical_terms: set[str],
    dozy_terms: set[str],
    wiktionary_terms: set[str],
    wiktionary_glosses: dict[str, str] | None = None,
    sources_meta: list[dict[str, Any]] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Compile exact + dotless-rasm dictionary lookup tables and optionally write JSON."""
    all_official = classical_terms | dozy_terms | wiktionary_terms
    rasm_to_sample: dict[str, str] = {}
    # Prefer Wiktionary / classical headwords as representative rasm exemplars
    for pool in (wiktionary_terms, classical_terms, dozy_terms):
        for term in pool:
            rk = to_rasm(term)
            if rk and len(rk) >= 3 and rk not in rasm_to_sample:
                rasm_to_sample[rk] = term

    payload = {
        "sources": sources_meta or [],
        "counts": {
            "classical_terms": len(classical_terms),
            "dozy_terms": len(dozy_terms),
            "wiktionary_terms": len(wiktionary_terms),
            "total_unique_terms": len(all_official),
            "total_unique_rasms": len(rasm_to_sample),
        },
        "classical": sorted(classical_terms),
        "dozy": sorted(dozy_terms),
        "wiktionary": sorted(wiktionary_terms),
        "rasm_samples": rasm_to_sample,
        "wiktionary_glosses": wiktionary_glosses or {},
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


class OfficialDictionaryIndex:
    """Fast in-memory cross-checker classifying Arabic clusters against official dictionaries."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self._loaded = False
        self._mtime = 0.0
        self.sources: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {}
        self.classical: set[str] = set()
        self.dozy: set[str] = set()
        self.wiktionary: set[str] = set()
        self.rasm_samples: dict[str, str] = {}
        self.wiktionary_glosses: dict[str, str] = {}

    def _ensure_loaded(self) -> bool:
        if not self.index_path.exists():
            return False
        mt = self.index_path.stat().st_mtime
        if self._loaded and mt == self._mtime:
            return True
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.sources = data.get("sources", [])
        self.counts = data.get("counts", {})
        self.classical = set(data.get("classical", []))
        self.dozy = set(data.get("dozy", []))
        self.wiktionary = set(data.get("wiktionary", []))
        self.rasm_samples = data.get("rasm_samples", {})
        self.wiktionary_glosses = data.get("wiktionary_glosses", {})
        self._mtime = mt
        self._loaded = True
        return True

    def stats(self) -> dict[str, Any]:
        if not self._ensure_loaded():
            return {"loaded": False, "sources": [], "counts": {}}
        return {
            "loaded": True,
            "sources": self.sources,
            "counts": self.counts,
        }

    def check_cluster(
        self,
        canonical_form: str,
        variant_key: str,
        variant_forms: dict[str, int] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Classify a cluster against official Arabic dictionaries (exact + dotless rasm)."""
        if not self._ensure_loaded():
            return {
                "dict_status": "unchecked",
                "in_dictionaries": [],
                "wiktionary_gloss": "",
                "rasm_dict_match": "",
            }

        forms: list[str] = [canonical_form]
        if isinstance(variant_forms, dict):
            forms.extend(list(variant_forms.keys())[:8])
        elif isinstance(variant_forms, list):
            forms.extend(variant_forms[:8])

        cand_norms: list[str] = []
        for f in forms:
            n = normalize_arabic(f)
            if not n:
                continue
            cand_norms.append(n)
            st = strip_safe_clitics(n)
            if st != n:
                cand_norms.append(st)

        in_classical = any(n in self.classical for n in cand_norms)
        in_wikt = any(n in self.wiktionary for n in cand_norms)
        in_dozy = any(n in self.dozy for n in cand_norms)

        dicts_found: list[str] = []
        if in_classical:
            dicts_found.append("classical")
        if in_dozy:
            dicts_found.append("dozy")
        if in_wikt:
            dicts_found.append("wiktionary")

        wgloss = ""
        for n in cand_norms:
            if n in self.wiktionary_glosses:
                wgloss = self.wiktionary_glosses[n]
                break

        if in_classical or in_wikt:
            status = "in_classical_dict"
            rasm_match = ""
        elif in_dozy:
            status = "dozy_only"
            rasm_match = ""
        else:
            # Neither exact form nor stripped stem is in any official dictionary!
            # Check whether its dotless positional rasm matches an official headword
            # (meaning: unrecorded scribal spelling / tashif!) or is completely unattested!
            rasm_match = self.rasm_samples.get(variant_key, "")
            if not rasm_match and cand_norms:
                rasm_match = self.rasm_samples.get(to_rasm(cand_norms[0]), "")
            status = "unrecorded_variant" if rasm_match else "unattested"

        return {
            "dict_status": status,
            "in_dictionaries": dicts_found,
            "wiktionary_gloss": wgloss,
            "rasm_dict_match": rasm_match,
        }
