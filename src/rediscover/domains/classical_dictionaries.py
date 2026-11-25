"""Official Classical Dictionaries for Ancient Greek (Perseus LSJ + Wiktionary) & Latin (Lewis & Short + Wiktionary).

Mirrors `OfficialDictionaryIndex` from `arabic_premodern` so `store.sync_dictionary_statuses()` works identically
across Arabic, Ancient Greek, and Classical/Medieval Latin:
  - 'in_classical_dict': exact headword or inflected form attested in LSJ / Lewis & Short / Wiktionary
  - 'unrecorded_variant': exact spelling absent, but Greek iotacism or Medieval Latin phonetic key matches a known headword
  - 'unattested': neither exact spelling nor phonetic key appears in any loaded official dictionary!

Also harvests concise English glosses directly from Wiktionary & Perseus so Greek and Latin clusters
get instant readable English meanings in the Explorer sidebar even before invoking Lemonade.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import httpx

from rediscover.domains.greek_ancient.normalizer import normalize_greek, to_greek_phonetic_key
from rediscover.domains.latin_medieval.normalizer import normalize_latin, to_latin_phonetic_key

PERSEUS_LSJ_URL = "https://raw.githubusercontent.com/PerseusDL/lexica/master/CTS_XML_TEI/perseus/pdllex/grc/lsj/grc.lsj.perseus-eng1.xml"
PERSEUS_LS_URL = "https://raw.githubusercontent.com/PerseusDL/lexica/master/CTS_XML_TEI/perseus/pdllex/lat/ls/lat.ls.perseus-eng1.xml"
PERSEUS_LSJ_BASE = "https://raw.githubusercontent.com/PerseusDL/lexica/master/CTS_XML_TEI/perseus/pdllex/grc/lsj/"
PERSEUS_LS_BASE = "https://raw.githubusercontent.com/PerseusDL/lexica/master/CTS_XML_TEI/perseus/pdllex/lat/ls/"
KAIKKI_GREEK_GZ_URL = "https://kaikki.org/dictionary/Ancient%20Greek/kaikki.org-dictionary-AncientGreek.jsonl.gz"
KAIKKI_LATIN_GZ_URL = "https://kaikki.org/dictionary/Latin/kaikki.org-dictionary-Latin.jsonl.gz"

# Lightweight Beta Code -> Unicode lowercase Greek mapper for Perseus LSJ `key="..."` attributes
BETA_TO_GREEK: dict[str, str] = {
    "a": "α", "b": "β", "g": "γ", "d": "δ", "e": "ε", "z": "ζ", "h": "η", "q": "θ",
    "i": "ι", "k": "κ", "l": "λ", "m": "μ", "n": "ν", "c": "ξ", "o": "ο", "p": "π",
    "r": "ρ", "s": "σ", "t": "τ", "u": "υ", "f": "φ", "x": "χ", "y": "ψ", "w": "ω",
}

ENTRY_KEY_RE = re.compile(r'<entryFree[^>]*\bkey="([^"]+)"')
GLOSS_TAG_RE = re.compile(r"<(?:tr|hi|gloss)[^>]*>([^<]{2,90})</(?:tr|hi|gloss)>")

# Inflectional endings (normalized, accentless; final sigma written as σ) — longest first.
# Used for lightweight lemma-stem matching so ordinary inflected forms (θερμαίνειν, λεπτότερον,
# absinthii, quodcum) are not mistaken for words "absent from official dictionaries".
GREEK_INFLECTION_ENDINGS = sorted(
    {
        "οτεροσ", "οτερον", "οτερα", "οτερου", "οτερουσ", "οτατοσ", "οτατον", "οτατα", "ωτεροσ", "ωτερον",
        "εστερον", "εστεροσ", "τεροσ", "τερον", "τερα", "τερου", "τατοσ", "τατον", "τατα",
        "ομενοσ", "ομενον", "ομενη", "ομενων", "ομενου", "ομενα", "ουμενοσ", "ουμενον", "ουμενα",
        "μενοσ", "μενον", "μενη", "μενων", "μενου", "μενα", "μενην",
        "ουσαι", "ουσιν", "ουσι", "ουσα", "ουσησ", "ουσαν", "οντοσ", "οντα", "οντεσ", "οντων", "ουντοσ",
        "ουντα", "ουντεσ", "ουντων", "αντοσ", "αντα", "αντεσ", "αντων", "εντοσ", "εντα", "εντων",
        "εσθαι", "ασθαι", "ουσθαι", "εσθω", "ονται", "ουνται", "ωνται", "ονται", "εται", "ειται", "αται",
        "ηται", "ουται", "ηναι", "ησαι", "ασαι", "σασθαι", "θηναι", "ειν", "αιν", "ουν", "ειαι",
        "ιασ", "ιαν", "ιαι", "ιων", "ιου", "ιον", "ιοσ", "ιοισ", "ιαισ", "εωσ", "ευσ", "εων", "εα",
        "οισ", "αισ", "ουσ", "ων", "ου", "ον", "οσ", "ασ", "ησ", "εσ", "ην", "αν", "ιν", "υν", "υσ",
        "ει", "οι", "αι", "η", "α", "ω", "ε", "ι", "υ",
    },
    key=len,
    reverse=True,
)
LATIN_INFLECTION_ENDINGS = sorted(
    {
        "issimum", "issimus", "issima", "issimis", "ibus", "orum", "arum", "untur", "antur", "entur",
        "intur", "ntur", "itur", "atur", "etur", "erunt", "issent", "isset", "isse", "abant", "ebant",
        "ibant", "abat", "ebat", "ibat", "ando", "endo", "andum", "endum", "ent", "unt", "ant", "int",
        "ior", "ius", "ium", "ias", "ios", "iis", "iorum", "iarum", "iae", "iam", "ii", "io", "ia",
        "um", "us", "is", "es", "as", "os", "ae", "am", "em",
        "im", "ur", "at", "et", "it", "a", "e", "i", "o", "u",
    },
    key=len,
    reverse=True,
)
LATIN_ENCLITICS = ("que", "ve", "ne", "cum")


def inflection_stem(word_norm: str, domain: str, min_stem: int = 4) -> str:
    """Strip the longest matching inflectional ending, keeping a stem of >= min_stem letters."""
    w = word_norm or ""
    if domain == "latin_medieval":
        w = w.replace("j", "i").replace("v", "u")
        endings = LATIN_INFLECTION_ENDINGS
    else:
        endings = GREEK_INFLECTION_ENDINGS
    for e in endings:
        if w.endswith(e) and len(w) - len(e) >= min_stem:
            return w[: -len(e)]
    return w


def strip_latin_enclitic(word_norm: str) -> str:
    for enc in LATIN_ENCLITICS:
        if word_norm.endswith(enc) and len(word_norm) - len(enc) >= 2:
            return word_norm[: -len(enc)]
    return word_norm


def beta_code_to_greek_norm(beta: str) -> str:
    """Convert Perseus LSJ Beta Code lemma key (e.g., 'a)gariko/n') into normalized lowercase Greek."""
    low = (beta or "").lower()
    out: list[str] = []
    for ch in low:
        if ch in BETA_TO_GREEK:
            out.append(BETA_TO_GREEK[ch])
        elif "\u0370" <= ch <= "\u1fff":
            out.append(ch)
    return normalize_greek("".join(out))


def _clean_short_gloss(raw: str, max_len: int = 95) -> str:
    s = re.sub(r"\s+", " ", (raw or "")).strip(" ;:,.-")
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def _download_if_missing(client: httpx.Client, url: str, dest: Path, min_bytes: int = 50_000) -> bool:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    with client.stream("GET", url) as resp:
        if resp.status_code != 200:
            return False
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=131072):
                fh.write(chunk)
        tmp.replace(dest)
    return dest.exists() and dest.stat().st_size >= min_bytes


def _parse_perseus_xml(path: Path, lang: str) -> tuple[set[str], dict[str, str]]:
    """Fast streaming regex extractor for Perseus LSJ (Greek) or Lewis & Short (Latin) XML."""
    terms: set[str] = set()
    glosses: dict[str, str] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    # Iterate entryFree blocks cleanly
    for match in ENTRY_KEY_RE.finditer(text):
        raw_key = match.group(1)
        norm = beta_code_to_greek_norm(raw_key) if lang == "greek_ancient" else normalize_latin(raw_key)
        if len(norm) < 3:
            continue
        terms.add(norm)
        if norm not in glosses:
            window = text[match.end() : match.end() + 500]
            end_pos = window.find("</entryFree>")
            if end_pos != -1:
                window = window[:end_pos]
            gm = GLOSS_TAG_RE.search(window)
            if gm:
                g = _clean_short_gloss(gm.group(1))
                if len(g) >= 3 and any("a" <= c <= "z" for c in g.lower()):
                    glosses[norm] = g
    return terms, glosses


def _parse_kaikki_gz(
    path: Path,
    lang: str,
    max_gloss_forms: int = 12,
) -> tuple[set[str], dict[str, str]]:
    """Stream-parse Kaikki Wiktionary .jsonl.gz capturing all lemmas, inflected forms, and English glosses."""
    terms: set[str] = set()
    glosses: dict[str, str] = {}
    norm_fn = normalize_greek if lang == "greek_ancient" else normalize_latin

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line[0] != "{":
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            word = obj.get("word") or ""
            nw = norm_fn(word)
            if len(nw) < 3:
                continue
            terms.add(nw)

            # Extract concise primary English gloss (skip pure "inflection of ..." stubs when possible)
            best_gloss = ""
            fallback_gloss = ""
            for sense in obj.get("senses") or []:
                for gl in sense.get("glosses") or []:
                    gl_clean = _clean_short_gloss(str(gl))
                    if not gl_clean:
                        continue
                    low = gl_clean.lower()
                    if low.startswith(("inflection of", "plural of", "genitive ", "dative ", "accusative ", "nominative ", "vocative ", "ablative ", "feminine ", "masculine ", "neuter ", "alternative form of", "alternative spelling of")):
                        if not fallback_gloss:
                            fallback_gloss = gl_clean
                    else:
                        best_gloss = gl_clean
                        break
                if best_gloss:
                    break
            chosen_gloss = best_gloss or fallback_gloss
            if chosen_gloss and (nw not in glosses or glosses[nw].lower().startswith(("inflection of", "alternative"))):
                glosses[nw] = chosen_gloss

            # Index ALL inflected forms so case/verb inflections are recognized as attested!
            forms_added = 0
            for fobj in obj.get("forms") or []:
                fstr = fobj.get("form") if isinstance(fobj, dict) else None
                if not fstr or " " in fstr.strip():
                    continue
                nf = norm_fn(fstr)
                if len(nf) < 3:
                    continue
                terms.add(nf)
                if best_gloss and nf not in glosses and forms_added < max_gloss_forms:
                    glosses[nf] = best_gloss
                    forms_added += 1
    return terms, glosses


def build_classical_dictionary_index(
    domain: str,
    classical_terms: set[str],
    wiktionary_terms: set[str],
    glosses: dict[str, str] | None = None,
    sources_meta: list[dict[str, Any]] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Compile exact + phonetic-key dictionary lookup JSON for Greek or Latin."""
    key_fn = to_greek_phonetic_key if domain == "greek_ancient" else to_latin_phonetic_key
    all_official = classical_terms | wiktionary_terms
    key_to_sample: dict[str, str] = {}
    for pool in (classical_terms, wiktionary_terms):
        for term in pool:
            pk = key_fn(term, min_len=3)
            if pk and pk not in key_to_sample:
                key_to_sample[pk] = term

    payload = {
        "domain": domain,
        "sources": sources_meta or [],
        "counts": {
            "classical_terms": len(classical_terms),
            "wiktionary_terms": len(wiktionary_terms),
            "total_unique_terms": len(all_official),
            "total_unique_phonetic_keys": len(key_to_sample),
            "gloss_entries": len(glosses or {}),
        },
        "classical": sorted(classical_terms),
        "wiktionary": sorted(wiktionary_terms),
        "phonetic_samples": key_to_sample,
        "glosses": glosses or {},
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def fetch_and_build_classical_dictionary(
    domain: str,
    cache_dir: Path,
    output_path: Path,
    include_kaikki: bool = True,
    include_perseus: bool = True,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Download & compile Perseus LSJ / Lewis & Short + Kaikki Wiktionary for Greek or Latin."""
    if domain not in {"greek_ancient", "latin_medieval"}:
        raise ValueError(f"Unsupported classical dictionary domain: {domain}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "RediscoverResearchBot/0.1 (historical philology project)"}

    classical_terms: set[str] = set()
    wiktionary_terms: set[str] = set()
    glosses: dict[str, str] = {}
    sources_meta: list[dict[str, Any]] = []

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        if include_perseus:
            # Perseus splits LSJ into 27 XML volumes and Lewis & Short into 2 — fetch ALL of them.
            if domain == "greek_ancient":
                parts = [(PERSEUS_LSJ_BASE + f"grc.lsj.perseus-eng{i}.xml", cache_dir / f"perseus_lsj_{i:02d}.xml") for i in range(1, 28)]
                p_name = "Perseus LSJ (Liddell-Scott-Jones Greek-English Lexicon, all 27 volumes)"
            else:
                parts = [(PERSEUS_LS_BASE + f"lat.ls.perseus-eng{i}.xml", cache_dir / f"perseus_lewis_short_{i:02d}.xml") for i in range(1, 3)]
                p_name = "Perseus Lewis & Short (A Latin Dictionary, both volumes)"
            p_terms_all: set[str] = set()
            vols_ok = 0
            for p_url, p_file in parts:
                if _download_if_missing(client, p_url, p_file, min_bytes=20_000):
                    p_terms, p_gloss = _parse_perseus_xml(p_file, lang=domain)
                    p_terms_all.update(p_terms)
                    for k, v in p_gloss.items():
                        glosses.setdefault(k, v)
                    vols_ok += 1
            classical_terms.update(p_terms_all)
            sources_meta.append(
                {
                    "name": p_name,
                    "tier": "classical",
                    "source_url": parts[0][0].rsplit("/", 1)[0],
                    "volumes_indexed": vols_ok,
                    "volumes_expected": len(parts),
                    "terms_indexed": len(p_terms_all),
                }
            )

        if include_kaikki:
            k_url = KAIKKI_GREEK_GZ_URL if domain == "greek_ancient" else KAIKKI_LATIN_GZ_URL
            k_file = cache_dir / ("kaikki_ancient_greek.jsonl.gz" if domain == "greek_ancient" else "kaikki_latin.jsonl.gz")
            k_name = (
                "Wiktionary Ancient Greek (Kaikki JSONL — lemmas + inflections)"
                if domain == "greek_ancient"
                else "Wiktionary Latin (Kaikki JSONL — classical & medieval forms)"
            )
            if _download_if_missing(client, k_url, k_file, min_bytes=500_000):
                k_terms, k_gloss = _parse_kaikki_gz(k_file, lang=domain)
                wiktionary_terms.update(k_terms)
                # Prefer clean Wiktionary English glosses over raw XML snippets
                for k, v in k_gloss.items():
                    if k not in glosses or not v.lower().startswith(("inflection of", "alternative")):
                        glosses[k] = v
                sources_meta.append(
                    {
                        "name": k_name,
                        "tier": "wiktionary",
                        "source_url": k_url,
                        "terms_indexed": len(k_terms),
                    }
                )

    return build_classical_dictionary_index(
        domain=domain,
        classical_terms=classical_terms,
        wiktionary_terms=wiktionary_terms,
        glosses=glosses,
        sources_meta=sources_meta,
        output_path=output_path,
    )


class ClassicalDictionaryIndex:
    """Fast in-memory official dictionary cross-checker for `greek_ancient` and `latin_medieval`."""

    def __init__(self, index_path: Path, domain: str) -> None:
        self.index_path = index_path
        self.domain = domain
        self._loaded = False
        self._mtime = 0.0
        self.sources: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {}
        self.classical: set[str] = set()
        self.wiktionary: set[str] = set()
        self.phonetic_samples: dict[str, str] = {}
        self.glosses: dict[str, str] = {}
        self.stem_samples: dict[str, str] = {}

    def _build_stem_index(self) -> None:
        stems: dict[str, str] = {}
        # Prefer classical-lexicon headwords (LSJ / Lewis & Short) as stem exemplars
        for pool in (self.classical, self.wiktionary):
            for term in pool:
                st = inflection_stem(term, self.domain)
                if len(st) >= 4 and st not in stems:
                    stems[st] = term
        self.stem_samples = stems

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
        self.wiktionary = set(data.get("wiktionary", []))
        self.phonetic_samples = data.get("phonetic_samples", {})
        self.glosses = data.get("glosses", {})
        self._build_stem_index()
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

    def check_cluster(
        self,
        canonical_form: str,
        variant_key: str,
        variant_forms: dict[str, int] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Classify a Greek or Latin cluster against LSJ / Lewis & Short + Wiktionary."""
        if not self._ensure_loaded():
            return {
                "dict_status": "unchecked",
                "in_dictionaries": [],
                "wiktionary_gloss": "",
                "rasm_dict_match": "",
            }

        norm_fn = normalize_greek if self.domain == "greek_ancient" else normalize_latin
        key_fn = to_greek_phonetic_key if self.domain == "greek_ancient" else to_latin_phonetic_key
        classical_label = "LSJ" if self.domain == "greek_ancient" else "Lewis & Short"

        forms: list[str] = [canonical_form]
        if isinstance(variant_forms, dict):
            forms.extend(list(variant_forms.keys())[:8])
        elif isinstance(variant_forms, list):
            forms.extend(variant_forms[:8])

        cand_norms = [norm_fn(f) for f in forms]
        cand_norms = [n for n in cand_norms if n]
        if self.domain == "latin_medieval":
            # Peel enclitics (-que / -ve / -ne / -cum) so 'quodcum', 'aquaque' resolve to their host word
            extra = [strip_latin_enclitic(n) for n in cand_norms]
            cand_norms.extend(e for e in extra if e and e not in cand_norms)

        in_classical = any(n in self.classical for n in cand_norms)
        in_wikt = any(n in self.wiktionary for n in cand_norms)

        dicts_found: list[str] = []
        if in_classical:
            dicts_found.append(classical_label)
        if in_wikt:
            dicts_found.append("Wiktionary")

        wgloss = ""
        for n in cand_norms:
            if n in self.glosses:
                wgloss = self.glosses[n]
                break

        lemma_match = ""
        match_type = "exact" if (in_classical or in_wikt) else ""
        if not (in_classical or in_wikt):
            # Inflected form of a dictionary lemma? (e.g. θερμαίνειν <- θερμαίνω, λεπτότερον <- λεπτός)
            for n in cand_norms:
                st = inflection_stem(n, self.domain)
                if len(st) >= 4 and st in self.stem_samples:
                    lemma_match = self.stem_samples[st]
                    break
            if lemma_match:
                match_type = "inflection_stem"
                dicts_found.append(f"{classical_label}/Wiktionary (inflected form of {lemma_match})")
                if not wgloss:
                    wgloss = self.glosses.get(lemma_match, "")

        if in_classical or in_wikt or lemma_match:
            status = "in_classical_dict"
            phon_match = ""
        else:
            phon_match = self.phonetic_samples.get(variant_key, "")
            if not phon_match and cand_norms:
                pk = key_fn(cand_norms[0], min_len=3)
                if pk:
                    phon_match = self.phonetic_samples.get(pk, "")
            if phon_match and not wgloss:
                wgloss = self.glosses.get(phon_match, "")
            status = "unrecorded_variant" if phon_match else "unattested"
            match_type = "phonetic_key" if phon_match else "none"

        return {
            "dict_status": status,
            "in_dictionaries": dicts_found,
            "wiktionary_gloss": wgloss,
            "rasm_dict_match": phon_match,
            "lemma_match": lemma_match,
            "match_type": match_type,
        }
