"""Official Sanskrit Dictionaries via Cologne Digital Sanskrit Lexicon (`sanskrit-lexicon/csl-orig`).

Indexes three monumental Sanskrit lexicons directly from open GitHub text dumps:
  1. Monier-Williams Sanskrit-English Dictionary (mw.txt — 180k+ headwords + English glosses)
  2. Apte's Practical Sanskrit-English Dictionary (ap90.txt — 70k+ headwords + English glosses)
  3. Böhtlingk's Shorter St. Petersburg Sanskrit Dictionary (pw.txt — 130k+ headwords)
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import httpx

from rediscover.domains.sanskrit_ayurveda.normalizer import (
    normalize_sanskrit,
    slp1_to_iast,
    to_sanskrit_phonetic_key,
)

CSL_RAW_BASE = "https://raw.githubusercontent.com/sanskrit-lexicon/csl-orig/master/v02"
KAIKKI_SANSKRIT_GZ_URL = "https://kaikki.org/dictionary/Sanskrit/kaikki.org-dictionary-Sanskrit.jsonl.gz"

COLOGNE_DICTS: tuple[dict[str, str], ...] = (
    {
        "id": "mw",
        "name": "Monier-Williams Sanskrit-English Dictionary (Cologne CSL)",
        "url": f"{CSL_RAW_BASE}/mw/mw.txt",
        "filename": "csl_mw.txt",
        "has_english": "1",
    },
    {
        "id": "ap",
        "name": "Apte Practical Sanskrit-English Dictionary, Revised 1957 (Cologne CSL)",
        "url": f"{CSL_RAW_BASE}/ap/ap.txt",
        "filename": "csl_ap.txt",
        "has_english": "1",
    },
    {
        "id": "ap90",
        "name": "Apte Practical Sanskrit-English Dictionary 1890 (Cologne CSL)",
        "url": f"{CSL_RAW_BASE}/ap90/ap90.txt",
        "filename": "csl_ap90.txt",
        "has_english": "1",
    },
    {
        "id": "shs",
        "name": "Shabda-Sagara Sanskrit-English Dictionary (Cologne CSL)",
        "url": f"{CSL_RAW_BASE}/shs/shs.txt",
        "filename": "csl_shs.txt",
        "has_english": "1",
    },
    {
        "id": "wil",
        "name": "Wilson Sanskrit-English Dictionary (Cologne CSL)",
        "url": f"{CSL_RAW_BASE}/wil/wil.txt",
        "filename": "csl_wil.txt",
        "has_english": "1",
    },
    {
        "id": "bhs",
        "name": "Edgerton Buddhist Hybrid Sanskrit Dictionary (Cologne CSL)",
        "url": f"{CSL_RAW_BASE}/bhs/bhs.txt",
        "filename": "csl_bhs.txt",
        "has_english": "1",
    },
    {
        "id": "pwg",
        "name": "Böhtlingk & Roth Grosses Petersburger Wörterbuch (Cologne CSL)",
        "url": f"{CSL_RAW_BASE}/pwg/pwg.txt",
        "filename": "csl_pwg.txt",
        "has_english": "0",
    },
    {
        "id": "pw",
        "name": "Böhtlingk Shorter St. Petersburg Sanskrit Dictionary (Cologne CSL)",
        "url": f"{CSL_RAW_BASE}/pw/pw.txt",
        "filename": "csl_pw.txt",
        "has_english": "0",
    },
    {
        "id": "vcp",
        "name": "Vacaspatyam Encyclopedic Sanskrit Dictionary (Cologne CSL — rich in Ayurveda/Rasasastra)",
        "url": f"{CSL_RAW_BASE}/vcp/vcp.txt",
        "filename": "csl_vcp.txt",
        "has_english": "0",
    },
    {
        "id": "skd",
        "name": "Sabdakalpadruma Encyclopedic Sanskrit Dictionary (Cologne CSL — rich in Ayurveda/Materia Medica)",
        "url": f"{CSL_RAW_BASE}/skd/skd.txt",
        "filename": "csl_skd.txt",
        "has_english": "0",
    },
)

_K1_RE = re.compile(r"<k1>([^<\r\n]+)")
_XML_TAG_RE = re.compile(r"<[^>]+>")
_BRACE_TAG_RE = re.compile(r"\{[#%@][^}]*\}")
_WS_RE = re.compile(r"\s+")


def _clean_csl_gloss(raw_body: str, max_len: int = 105) -> str:
    """Extract a clean, readable concise English gloss from a Monier-Williams / Apte entry body."""
    if "¦" in raw_body:
        raw_body = raw_body.split("¦", 1)[1]
    s = _XML_TAG_RE.sub(" ", raw_body)
    s = _BRACE_TAG_RE.sub(" ", s)
    s = re.sub(r"\[[^\]]{1,40}\]", " ", s)
    s = _WS_RE.sub(" ", s).strip(" ;:,.-—")
    # Drop leading grammar tokens like "m." / "f." / "n." / "mfn." / "ind."
    s = re.sub(r"^(?:m\.|f\.|n\.|mfn\.|ind\.|cl\.\s*\d+\.?|\(\s*\)|1\.|2\.)+\s*", "", s).strip(" ;:,.-")
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def parse_cologne_csl_file(path: Path, extract_english: bool = True) -> tuple[set[str], dict[str, str]]:
    """Stream-parse a Cologne `csl-orig` dictionary `.txt` file into normalized IAST terms + glosses."""
    terms: set[str] = set()
    glosses: dict[str, str] = {}
    cur_key = ""
    cur_body_parts: list[str] = []

    def _flush() -> None:
        if not cur_key:
            return
        iast = slp1_to_iast(cur_key)
        norm = normalize_sanskrit(iast)
        if len(norm) >= 2:
            terms.add(norm)
            if extract_english and norm not in glosses and cur_body_parts:
                g = _clean_csl_gloss(" ".join(cur_body_parts[:3]))
                if len(g) >= 3 and any("a" <= c <= "z" for c in g.lower()):
                    glosses[norm] = g

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("<L>"):
                _flush()
                m = _K1_RE.search(line)
                cur_key = m.group(1).strip() if m else ""
                cur_body_parts = []
            elif line.startswith("<LEND>"):
                _flush()
                cur_key = ""
                cur_body_parts = []
            elif cur_key and len(cur_body_parts) < 3:
                cur_body_parts.append(line.strip())
    _flush()
    return terms, glosses


def build_sanskrit_dictionary_index(
    classical_terms: set[str],
    glosses: dict[str, str],
    sources_meta: list[dict[str, Any]] | None = None,
    output_path: Path | None = None,
    multi_senses: dict[str, list[list[str]]] | None = None,
) -> dict[str, Any]:
    phonetic_samples: dict[str, str] = {}
    for term in sorted(classical_terms):
        pk = to_sanskrit_phonetic_key(term, min_len=3)
        if pk and pk not in phonetic_samples:
            phonetic_samples[pk] = term

    payload = {
        "domain": "sanskrit_ayurveda",
        "sources": sources_meta or [],
        "counts": {
            "classical_terms": len(classical_terms),
            "total_unique_terms": len(classical_terms),
            "total_unique_phonetic_keys": len(phonetic_samples),
            "gloss_entries": len(glosses),
            "multi_sense_terms": len(multi_senses or {}),
        },
        "classical": sorted(classical_terms),
        "phonetic_samples": phonetic_samples,
        "glosses": glosses,
        "multi_senses": multi_senses or {},
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def _parse_kaikki_sanskrit_gz(path: Path) -> tuple[set[str], dict[str, str]]:
    """Stream-parse Kaikki Sanskrit Wiktionary .jsonl.gz into normalized IAST terms + English glosses."""
    terms: set[str] = set()
    glosses: dict[str, str] = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line[0] != "{":
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            # Kaikki Sanskrit entries store IAST romanization in forms/word/canonical
            cands: list[str] = []
            for fm in obj.get("forms") or []:
                if isinstance(fm, dict):
                    rom = fm.get("roman") or ""
                    if rom and " " not in rom.strip():
                        cands.append(rom)
                    fstr = fm.get("form") or ""
                    if fstr and " " not in fstr.strip() and any("a" <= c <= "z" for c in fstr.lower()):
                        cands.append(fstr)
            w = str(obj.get("word") or "")
            if w and " " not in w.strip() and any("a" <= c <= "z" for c in w.lower()):
                cands.append(w)

            best_gloss = ""
            for sn in obj.get("senses") or []:
                for gl in sn.get("glosses") or []:
                    s = _WS_RE.sub(" ", str(gl or "")).strip(" ;:,.-")
                    if s and len(s) >= 3:
                        best_gloss = s[:160]
                        break
                if best_gloss:
                    break

            for raw in cands:
                n = normalize_sanskrit(raw)
                if len(n) >= 3:
                    terms.add(n)
                    if best_gloss and n not in glosses:
                        glosses[n] = best_gloss
    return terms, glosses


def fetch_and_build_sanskrit_dictionary(
    cache_dir: Path,
    output_path: Path,
    include_kaikki: bool = True,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Download 10 Cologne CSL Sanskrit lexicons (MW, Apte 57/90, SHS, Wilson, BHS, PWG, PW, VCP, SKD) + Kaikki Sanskrit."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Rediscover/0.2"}
    all_terms: set[str] = set()
    all_glosses: dict[str, str] = {}
    multi_senses: dict[str, list[list[str]]] = {}
    sources_meta: list[dict[str, Any]] = []

    def _add_sense(term: str, src: str, gl: str) -> None:
        if not term or not gl:
            return
        lst = multi_senses.setdefault(term, [])
        if len(lst) >= 6:
            return
        if not any(s == src for s, _ in lst):
            lst.append([src, gl[:260]])

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for spec in COLOGNE_DICTS:
            dest = cache_dir / spec["filename"]
            if not dest.exists() or dest.stat().st_size < 100_000:
                try:
                    with client.stream("GET", spec["url"]) as resp:
                        if resp.status_code != 200:
                            continue
                        tmp = dest.with_suffix(".txt.part")
                        with tmp.open("wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=131072):
                                fh.write(chunk)
                        tmp.replace(dest)
                except Exception:
                    continue
            if dest.exists() and dest.stat().st_size >= 100_000:
                terms, glosses = parse_cologne_csl_file(dest, extract_english=(spec["has_english"] == "1"))
                all_terms.update(terms)
                src_tag = f"Cologne {spec['id'].upper()}"
                for k, v in glosses.items():
                    all_glosses.setdefault(k, v)
                    _add_sense(k, src_tag, v)
                sources_meta.append(
                    {
                        "name": spec["name"],
                        "tier": "classical",
                        "source_url": spec["url"],
                        "terms_indexed": len(terms),
                    }
                )

        if include_kaikki:
            k_dest = cache_dir / "kaikki_sanskrit.jsonl.gz"
            if not k_dest.exists() or k_dest.stat().st_size < 100_000:
                try:
                    with client.stream("GET", KAIKKI_SANSKRIT_GZ_URL) as resp:
                        if resp.status_code == 200:
                            tmp = k_dest.with_suffix(".gz.part")
                            with tmp.open("wb") as fh:
                                for chunk in resp.iter_bytes(chunk_size=131072):
                                    fh.write(chunk)
                            tmp.replace(k_dest)
                except Exception:
                    pass
            if k_dest.exists() and k_dest.stat().st_size >= 100_000:
                kt, kg = _parse_kaikki_sanskrit_gz(k_dest)
                all_terms.update(kt)
                for k, v in kg.items():
                    all_glosses.setdefault(k, v)
                    _add_sense(k, "Sanskrit Wiktionary", v)
                sources_meta.append(
                    {
                        "name": "Sanskrit Wiktionary (Kaikki JSONL — IAST lemmas & glosses)",
                        "tier": "wiktionary",
                        "source_url": KAIKKI_SANSKRIT_GZ_URL,
                        "terms_indexed": len(kt),
                    }
                )

    return build_sanskrit_dictionary_index(
        classical_terms=all_terms,
        glosses=all_glosses,
        multi_senses=multi_senses,
        sources_meta=sources_meta,
        output_path=output_path,
    )


def _sanskrit_lemma_candidates(word_norm: str) -> list[str]:
    """Generate clean Sanskrit stem/causative/sandhi/orthographic candidates for Cologne lookup."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(w: str) -> None:
        if w and len(w) >= 3 and w not in seen:
            seen.add(w)
            out.append(w)

    # Anusvara normalization in BOTH directions (DCS uses 'sam-' before sibilants -> MW uses 'saṃ-')
    base_variants = [word_norm]
    if word_norm.startswith("sam") and len(word_norm) >= 5:
        v = "saṃ" + word_norm[3:]
        _add(v)
        base_variants.append(v)
    if "ṃ" in word_norm:
        for nas in ("n", "m", "ṅ", "ñ", "ṇ"):
            _add(word_norm.replace("ṃ", nas))
    elif "m" in word_norm and len(word_norm) >= 5:
        _add(word_norm.replace("m", "ṃ", 1))
    elif "n" in word_norm and len(word_norm) >= 5:
        _add(word_norm.replace("n", "ṃ", 1))

    for wn in base_variants:
        # DCS encodes causative verb lemmas ending in '-ay' (marday, lepay, sveday, śoṣay, jāray),
        # whereas Monier-Williams / Apte / PW list them under '-aya', '-ayati', '-ana', or bare stem!
        if wn.endswith("ay") and len(wn) >= 4:
            _add(wn + "a")
            _add(wn + "ati")
            _add(wn + "ate")
            _add(wn[:-2] + "ana")
            _add(wn[:-2] + "a")
            for pv in ("prati", "pari", "abhi", "adhi", "saṃ", "sam", "pra", "ava", "upa", "anu", "nir", "nis", "vi", "ni", "ud", "ut", "ā"):
                if wn.startswith(pv) and len(wn) - len(pv) >= 4:
                    sub = wn[len(pv) :]
                    _add(sub + "a")
                    _add(sub + "ati")
                    _add(sub[:-2] + "ana")
                    _add(pv + sub[:-2])
        # Indeclinables with -cid / -cit / -cana (kvacid -> kva, kadācid/kadācana -> kadā, kutracid -> kutra)
        for suf in ("cana", "cid", "cit"):
            if wn.endswith(suf) and len(wn) - len(suf) >= 3:
                _add(wn[: -len(suf)])
        # Final sandhi alternations in DCS lemmas: -d <-> -t, -ḥ <-> -s
        if wn.endswith("d"):
            _add(wn[:-1] + "t")
        elif wn.endswith("t"):
            _add(wn[:-1] + "d")
        if wn.endswith("ḥ"):
            _add(wn[:-1] + "s")
            _add(wn[:-1])
        elif wn.endswith("s"):
            _add(wn[:-1] + "ḥ")
        # Adverbial / inflected case forms (-ena, -āya, -āt, -asya, -eṣu, -āni -> -a)
        for suf in ("asya", "ena", "āya", "eṣu", "āni", "āt", "āḥ"):
            if wn.endswith(suf) and len(wn) - len(suf) >= 3:
                _add(wn[: -len(suf)] + "a")
        # Feminine / neuter / stem vowel alternations (harītakī <-> harītaka, -ā <-> -a, -ī <-> -a/-in)
        if wn.endswith("ā") and len(wn) >= 4:
            _add(wn[:-1] + "a")
        if wn.endswith("ī") and len(wn) >= 4:
            _add(wn[:-1] + "a")
            _add(wn[:-1] + "in")
            _add(wn[:-1] + "i")
        if wn.endswith(("am", "aṃ", "aḥ", "as", "an")) and len(wn) >= 5:
            _add(wn[:-2] + "a")
        if wn.endswith(("ka", "kā", "ikā", "ika")) and len(wn) >= 6:
            _add(wn[:-2])
            if wn.endswith(("ikā", "ika")):
                _add(wn[:-3] + "a")
        # Common Sanskrit manuscript v<->b
        if "b" in wn:
            _add(wn.replace("b", "v", 1))
            _add(wn.replace("b", "v"))
        if "v" in wn:
            _add(wn.replace("v", "b", 1))
            _add(wn.replace("v", "b"))
    return out


class SanskritDictionaryIndex:
    """Fast in-memory / SQLite official dictionary cross-checker for `sanskrit_ayurveda`."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self.domain = "sanskrit_ayurveda"
        self._loaded = False
        self._mtime = 0.0
        self.sources: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {}
        self.classical: set[str] = set()
        self.phonetic_samples: dict[str, str] = {}
        self.glosses: dict[str, str] = {}
        self.senses: Any = None

    def _ensure_loaded(self) -> bool:
        from rediscover.core.dict_sqlite import (
            SQLiteGlossMap,
            SQLiteKeyMap,
            SQLiteSensesMap,
            SQLiteTermSet,
            sqlite_dict_ready,
        )

        sq = sqlite_dict_ready(self.index_path, self.domain)
        if sq is not None:
            handle, meta = sq
            mt = float(meta["source_mtime"])
            if self._loaded and mt == self._mtime:
                return True
            self.sources = meta["sources"]
            self.counts = meta["counts"]
            self.classical = SQLiteTermSet(handle, self.domain, "classical")  # type: ignore[assignment]
            self.phonetic_samples = SQLiteKeyMap(handle, self.domain, "phonetic")  # type: ignore[assignment]
            self.glosses = SQLiteGlossMap(handle, self.domain)  # type: ignore[assignment]
            self.senses = SQLiteSensesMap(handle, self.domain)
            self._mtime = mt
            self._loaded = True
            return True

        if not self.index_path.exists():
            return False
        mt = self.index_path.stat().st_mtime
        if self._loaded and mt == self._mtime:
            return True
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.sources = data.get("sources", [])
        self.counts = data.get("counts", {})
        self.classical = set(data.get("classical", []))
        self.phonetic_samples = data.get("phonetic_samples", {})
        self.glosses = data.get("glosses", {})
        self.senses = None
        self._mtime = mt
        self._loaded = True
        return True

    def stats(self) -> dict[str, Any]:
        if not self._ensure_loaded():
            return {"loaded": False, "domain": self.domain, "sources": [], "counts": {}}
        return {
            "loaded": True,
            "domain": self.domain,
            "sources": self.sources,
            "counts": self.counts,
        }

    def get_senses(self, form: str) -> list[dict[str, str]]:
        """Return all multi-source dictionary senses for a normalized Sanskrit headword."""
        if not form or not self._ensure_loaded():
            return []
        if self.senses is not None:
            res = self.senses.get_all(form)
            if res:
                return res
        g = self.glosses.get(form, "") if hasattr(self.glosses, "get") else ""
        return [{"source": "Cologne CSL", "gloss": g}] if g else []

    def _find_compound_hint(self, norm: str) -> list[dict[str, str]]:
        """Non-destructively identify a clean 2-part samasa split (e.g. vajra + mūṣā) for semantic auditing."""
        if len(norm) < 6:
            return []
        for idx in range(3, len(norm) - 2):
            left, right = norm[:idx], norm[idx:]
            if left in self.classical and right in self.classical:
                return [
                    {"part": left, "gloss": self.glosses.get(left, "")},
                    {"part": right, "gloss": self.glosses.get(right, "")},
                ]
            if left.endswith("ā") and (left[:-1] + "a") in self.classical and right in self.classical:
                l_base = left[:-1] + "a"
                return [
                    {"part": l_base, "gloss": self.glosses.get(l_base, "")},
                    {"part": right, "gloss": self.glosses.get(right, "")},
                ]
        return []

    def check_cluster(
        self,
        canonical_form: str,
        variant_key: str,
        variant_forms: dict[str, int] | list[str] | None = None,
        raw_surface_forms: list[str] | None = None,
    ) -> dict[str, Any]:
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
        if raw_surface_forms:
            for sf in raw_surface_forms[:6]:
                if sf and sf not in forms:
                    forms.append(sf)

        cand_norms = [normalize_sanskrit(f) for f in forms]
        cand_norms = [n for n in cand_norms if n]

        exact_hit = next((n for n in cand_norms if n in self.classical), "")
        wgloss = ""
        if exact_hit:
            wgloss = self.glosses.get(exact_hit, "")

        lemma_match = ""
        match_type = "exact" if exact_hit else ""
        if not exact_hit:
            for n in cand_norms:
                for lem in _sanskrit_lemma_candidates(n):
                    if lem in self.classical:
                        lemma_match = lem
                        match_type = "lemmatizer"
                        wgloss = self.glosses.get(lem, "")
                        break
                if lemma_match:
                    break

        dicts_found: list[str] = []
        if exact_hit:
            dicts_found.append("Cologne Sanskrit (MW/Apte/PWG/VCP/SKD)")
        elif lemma_match:
            dicts_found.append(f"Cologne Sanskrit (stem of {lemma_match})")

        matched_senses: list[dict[str, str]] = []
        compound_parts: list[dict[str, str]] = []
        if exact_hit or lemma_match:
            status = "in_classical_dict"
            phon_match = ""
            hit_key = exact_hit or lemma_match
            if self.senses is not None:
                matched_senses = self.senses.get_all(hit_key)
        else:
            phon_match = self.phonetic_samples.get(variant_key, "")
            if not phon_match and cand_norms:
                pk = to_sanskrit_phonetic_key(cand_norms[0], min_len=3)
                if pk:
                    phon_match = self.phonetic_samples.get(pk, "")
            if phon_match and not wgloss:
                wgloss = self.glosses.get(phon_match, "")
            status = "unrecorded_variant" if phon_match else "unattested"
            match_type = "phonetic_key" if phon_match else "none"
            if status == "unattested" and cand_norms:
                compound_parts = self._find_compound_hint(cand_norms[0])

        out: dict[str, Any] = {
            "dict_status": status,
            "in_dictionaries": dicts_found,
            "wiktionary_gloss": wgloss,
            "rasm_dict_match": phon_match,
            "lemma_match": lemma_match,
            "match_type": match_type,
        }
        if matched_senses:
            out["dict_senses"] = matched_senses[:5]
        if compound_parts:
            out["compound_parts"] = compound_parts
        return out
