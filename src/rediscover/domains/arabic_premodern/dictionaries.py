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

from rediscover.domains.arabic_premodern.judeo_arabic import (
    is_hebrew_script,
    is_known_hebrew_transliterated,
    is_known_hebrew_word,
)
from rediscover.domains.arabic_premodern.rasm import (
    ALL_PROCLITICS,
    ARABIC_STOPWORDS,
    ENCLITICS,
    normalize_arabic,
    strip_safe_clitics,
    to_rasm,
)

# Canonical classical medical/philosophical authors & authorities frequently cited in Arabic tibb
# (Prevents Hippocrates, Galen, Dioscorides, Aristotle, etc. from appearing as "unattested" terms)
CLASSICAL_ARABIC_PROPER_NAMES: dict[str, str] = {
    "بقراط": "Hippocrates (Greek physician)",
    "ابقراط": "Hippocrates (Greek physician)",
    "ابوقراط": "Hippocrates (Greek physician)",
    "افقراط": "Hippocrates (Greek physician)",
    "جالينوس": "Galen of Pergamon (Greek physician)",
    "جالينس": "Galen of Pergamon (Greek physician)",
    "ديسقوريدس": "Pedanius Dioscorides (Greek pharmacologist)",
    "دياسقوريدوس": "Pedanius Dioscorides (Greek pharmacologist)",
    "ديسقوريدوس": "Pedanius Dioscorides (Greek pharmacologist)",
    "ارسطاطاليس": "Aristotle (Greek philosopher)",
    "ارسطو": "Aristotle (Greek philosopher)",
    "افلاطون": "Plato (Greek philosopher)",
    "سقراط": "Socrates (Greek philosopher)",
    "بولس": "Paul of Aegina (Byzantine physician)",
    "فولس": "Paul of Aegina (Byzantine physician)",
    "روفس": "Rufus of Ephesus (Greek physician)",
    "اريباسيوس": "Oribasius (Byzantine physician)",
    "اوريباسيوس": "Oribasius (Byzantine physician)",
    "فيلاغريوس": "Philagrius (Greek physician)",
    "اسكندر": "Alexander of Tralles / Alexander",
    "حنين": "Hunayn ibn Ishaq (translator/physician)",
    "الرازي": "Abu Bakr al-Razi (physician)",
    "رازي": "Abu Bakr al-Razi (physician)",
    "سينا": "Ibn Sina / Avicenna (physician)",
    "ماسويه": "Ibn Masawayh (physician)",
    "ماسرحويه": "Masarjawayh (Syriac-Arabic physician)",
    "ماسرجويه": "Masarjawayh (Syriac-Arabic physician)",
    "بختيشوع": "Bukhtishu (Syriac medical family)",
    "سرابيون": "Ibn Sarabiyun / Serapion (physician)",
    "قسطا": "Qusta ibn Luqa (physician/translator)",
    "اصطفن": "Stephanos (translator of Dioscorides)",
    "ديموقراطيس": "Democritus (Greek philosopher)",
    "ديمقراطيس": "Democritus (Greek philosopher)",
    "افلاطن": "Plato (Greek philosopher)",
    "اغلوقن": "Glaucon (addressee of Galen's Ad Glauconem)",
    "اعلوقن": "Glaucon (addressee of Galen's Ad Glauconem)",
    "تياذوق": "Theodocus (physician to al-Hajjaj)",
    "تيادوق": "Theodocus (physician to al-Hajjaj)",
    "بليناس": "Balinas / Apollonius of Tyana (sage/alchemist)",
    "بلنياس": "Balinas / Apollonius of Tyana (sage/alchemist)",
    "ايروفيلوس": "Herophilus of Chalcedon (Greek anatomist)",
    "ديوقليس": "Diocles of Carystus (Greek physician)",
    "اطيوس": "Aetius of Amida (Byzantine physician)",
    "قواينطوس": "Quintus (Greek physician, teacher of Galen)",
    "اسقليبيادس": "Asclepiades (Greek physician)",
    "ارخيحانس": "Archigenes (Greek physician)",
    "ارخيجانس": "Archigenes (Greek physician)",
    "اندرومخس": "Andromachus (Greek physician)",
    "ثاوفرسطس": "Theophrastus (Greek botanist)",
    "ارسسطراطس": "Erasistratus (Hellenistic Greek anatomist/physician)",
    "طيماوس": "Timaeus (Plato's dialogue / Greek authority)",
    "ابيذيميا": "Epidemics (Hippocratic treatise)",
    "ابيديميا": "Epidemics (Hippocratic treatise)",
    "اقريطي": "Cretan (from Crete / Greek pharmacological provenance)",
    "اسقوطري": "Socotran (from Socotra — provenance of Socotran aloes)",
    "اسقوطره": "Socotra (island, source of Socotran aloes)",
    "اصطخر": "Istakhr (historic city in Fars, Persia)",
    "جوزجان": "Juzjan / Guzgan (historic region in Khurasan)",
    "ميافارقين": "Mayyafariqin (historic city in Diyar Bakr / Upper Mesopotamia)",
}

_QALSADI_LEMMATIZER: Any = None
_SIMPLEMMA_AR_DICT: dict[str, str] | None = None


def _get_qalsadi_lemmatizer() -> Any:
    global _QALSADI_LEMMATIZER
    if _QALSADI_LEMMATIZER is False:
        return None
    if _QALSADI_LEMMATIZER is None:
        try:
            import qalsadi.lemmatizer

            _QALSADI_LEMMATIZER = qalsadi.lemmatizer.Lemmatizer()
        except Exception:
            _QALSADI_LEMMATIZER = False
            return None
    return _QALSADI_LEMMATIZER


def _get_simplemma_ar_dict() -> dict[str, str]:
    """Load simplemma's normalized Arabic form -> lemma table (297k+ forms)."""
    global _SIMPLEMMA_AR_DICT
    if _SIMPLEMMA_AR_DICT is not None:
        return _SIMPLEMMA_AR_DICT
    mapping: dict[str, str] = {}
    try:
        from simplemma.strategies.dictionaries.dictionary_factory import DefaultDictionaryFactory

        raw = DefaultDictionaryFactory().get_dictionary("ar")
        for k, v in raw.items():
            nk = normalize_arabic(k)
            if len(nk) >= 3 and nk not in mapping:
                mapping[nk] = normalize_arabic(v)
    except Exception:
        pass
    _SIMPLEMMA_AR_DICT = mapping
    return mapping


def _expand_arabic_morph_candidates_fast(norm: str) -> list[str]:
    """Fast O(1) proclitic, enclitic, suffix, and simplemma-'ar' candidate generator (zero SQLite calls)."""
    cands: list[str] = []
    seen: set[str] = set()

    def _add(w: str) -> None:
        if w and len(w) >= 3 and w not in seen:
            seen.add(w)
            cands.append(w)

    _add(norm)
    if "ء" in norm:
        _add(norm.replace("ء", ""))
    st = strip_safe_clitics(norm)
    _add(st)

    # 1. Peel valid proclitics (ال، وال، بال، لل، و، ف، ب، ل، ك، س) + fused vocative يا- + وس-/فس-
    prefix_stems: list[str] = [norm]
    if "ء" in norm:
        prefix_stems.append(norm.replace("ء", ""))
    if st != norm:
        prefix_stems.append(st)
    if norm.startswith("يا") and len(norm) >= 6:
        _add(norm[2:])
        prefix_stems.append(norm[2:])
    if norm.startswith(("وس", "فس")) and len(norm) >= 5:
        _add(norm[2:])
        prefix_stems.append(norm[2:])
    # Common Classical Arabic orthographic hamza-to-waw variants (ثواليل -> ثاليل, استمراوه -> استمراء)
    if "وا" in norm and len(norm) >= 5:
        _add(norm.replace("وا", "ا", 1))
    if norm.endswith(("اوه", "اوها", "اوهم")) and len(norm) >= 6:
        idx_aw = norm.rfind("او")
        if idx_aw >= 3:
            _add(norm[:idx_aw] + "اء")
            _add(norm[:idx_aw] + "ا")
    # Middle / Judeo-Arabic plural verb missing alif al-wiqaya (يقولو -> يقولوا / يقول, اشهدو -> اشهدوا)
    if norm.endswith("و") and len(norm) >= 4:
        _add(norm + "ا")
        _add(norm[:-1])
    # Form VII masdar انفعال (انضغاط -> انضغط; require full Form VII stem, not bare 3-letter root, to avoid place-name collisions like بانجخاش -> جخش)
    if norm.startswith("ان") and len(norm) == 6 and norm[4] == "ا":
        _add("ان" + norm[2:4] + norm[5])
    # Form X masdar / participle / imperfect (استحصاف / يستحجر / تستدخل -> استحصف / استحجر / استدخل)
    if norm.startswith("است") and len(norm) == 7 and norm[5] == "ا":
        _add("است" + norm[3:5] + norm[6])
        _add(norm[3:5] + norm[6])
    elif norm.startswith(("مست", "يست", "تست", "نست")) and len(norm) >= 6:
        _add("است" + norm[3:])
    # Form II masdar تفعيل (تلزيج -> تلزج)
    if norm.startswith("ت") and len(norm) == 5 and norm[3] == "ي":
        _add("ت" + norm[1:3] + norm[4])
    for pref in ALL_PROCLITICS:
        if norm.startswith(pref) and len(norm) - len(pref) >= 3:
            pstem = norm[len(pref) :]
            _add(pstem)
            prefix_stems.append(pstem)
            if pstem.endswith("و") and len(pstem) >= 4:
                _add(pstem + "ا")
                _add(pstem[:-1])
            if pstem.startswith("ان") and len(pstem) == 6 and pstem[4] == "ا":
                _add("ان" + pstem[2:4] + pstem[5])
            if pstem.startswith(("مست", "يست", "تست", "نست")) and len(pstem) >= 6:
                _add("است" + pstem[3:])
            if pref.endswith("لل"):
                _add("ل" + pstem)

    # 2. Peel enclitic pronouns & regular inflectional suffixes on each prefix stem
    for stem in prefix_stems[:6]:
        if stem.endswith("يه") and len(stem) >= 5:
            _add(stem[:-1])
            _add(stem[:-2])
        for suf in ENCLITICS:
            if stem.endswith(suf) and len(stem) - len(suf) >= 3:
                core = stem[: -len(suf)]
                _add(core)
                if core.endswith("ت") and len(core) >= 3:
                    _add(core[:-1] + "ه")
                if core.endswith("ات") and len(core) >= 4:
                    _add(core[:-2] + "ه")
                    _add(core[:-2])
                if suf in ("ين", "ون") and len(core) >= 3:
                    _add(core + "ي")
                if core.endswith("ي") and len(core) >= 4:
                    _add(core[:-1] + "ء")
                    _add(core[:-1])
                if core.endswith("ا") and len(core) >= 3:
                    _add(core[:-1] + "ي")
                if core.endswith(("ات", "ين", "ون")) and len(core) >= 5:
                    inner = core[:-2]
                    _add(inner)
                    _add(inner + "ه")
                    _add(inner + "ي")
                if core.startswith("ان") and len(core) == 6 and core[4] == "ا":
                    _add("ان" + core[2:4] + core[5])
                if core.startswith("است") and len(core) == 7 and core[5] == "ا":
                    _add("است" + core[3:5] + core[6])
                if core.endswith("و") and len(core) >= 4:
                    _add(core + "ا")
                    _add(core[:-1])

    # 3. Official simplemma Arabic dictionary lemma lookup (O(1) dict hit)
    sm_ar = _get_simplemma_ar_dict()
    for base in list(cands[:4]):
        lem = sm_ar.get(base)
        if lem:
            _add(lem)

    return cands


_QALSADI_CACHE: dict[str, str] = {}


def _qalsadi_lemma_cached(word: str) -> str:
    """Cached Qalsadi Arabic morphological lemmatizer fallback (called ONLY when O(1) checks miss)."""
    if not word or len(word) < 4:
        return ""
    if word in _QALSADI_CACHE:
        return _QALSADI_CACHE[word]
    qlem = _get_qalsadi_lemmatizer()
    if qlem is None:
        _QALSADI_CACHE[word] = ""
        return ""
    try:
        ql = normalize_arabic(qlem.lemmatize(word))
        res = ql if (ql and ql != word and len(ql) >= 3) else ""
    except Exception:
        res = ""
    _QALSADI_CACHE[word] = res
    return res

import gzip

ARABIC_LEX_WORD_RE = re.compile(r"[\u0621-\u064A\u0671\u064B-\u065F\u0670]+")
ARABIC_PURE_SINGLE_RE = re.compile(r"^[\u0621-\u064A]+$")

KAIKKI_ARABIC_URL = "https://kaikki.org/dictionary/Arabic/kaikki.org-dictionary-Arabic.jsonl"
KAIKKI_PERSIAN_GZ_URL = "https://kaikki.org/dictionary/Persian/kaikki.org-dictionary-Persian.jsonl.gz"
KAIKKI_HEBREW_GZ_URL = "https://kaikki.org/dictionary/Hebrew/kaikki.org-dictionary-Hebrew.jsonl.gz"
KAIKKI_ARAMAIC_GZ_URL = "https://kaikki.org/dictionary/Aramaic/kaikki.org-dictionary-Aramaic.jsonl.gz"
AZERMANE_RAW_BASE = "https://raw.githubusercontent.com/azermane/Arabic-Dictionaries/master"
DOZY_URL = f"{AZERMANE_RAW_BASE}/{quote('تكملة المعاجم العربية.txt')}"
AL_AYN_URL = f"{AZERMANE_RAW_BASE}/Al_Khalil_Al_Ayn.txt"
LISAN345_URL = "https://raw.githubusercontent.com/git85hub/lisan345/main/data/lisan345.csv"

# Monumental Classical Arabic lexicons available as clean non-OCR texts in OpenITI
OPENITI_CLASSICAL_LEXICON_BOOKS: tuple[tuple[str, str], ...] = (
    ("0321IbnDuraydAzdi.JamharatLugha", "Jamharat al-Lugha (Ibn Durayd, d. 321 AH)"),
    ("0393IbnHammadJawhari.SihahTajLugha", "al-Sihah (al-Jawhari, d. 393 AH)"),
    ("0458IbnSidaMursi.Mukhassas", "al-Mukhassas (Ibn Sida, d. 458 AH — Thematic Thesaurus)"),
    ("0458IbnSidaMursi.MuhkamWaMuhit", "al-Muhkam wa-l-Muhit al-A'zam (Ibn Sida, d. 458 AH)"),
    ("0606IbnAthirMajdDin.NihayaFiGharib", "al-Nihaya fi Gharib al-Hadith (Ibn al-Athir, d. 606 AH)"),
    ("0610Mutarrizi.MughribFiTartibMucrib", "al-Mughrib (al-Mutarrizi, d. 610 AH)"),
    ("0711IbnManzurIfriqi.LisanCarab", "Lisan al-'Arab (Ibn Manzur, d. 711 AH)"),
    ("0817MajdDinFiruzabadi.QamusMuhit", "al-Qamus al-Muhit (al-Firuzabadi, d. 817 AH)"),
    ("1205MurtadaZabidi.TajCarus", "Taj al-'Arus (al-Zabidi, d. 1205 AH — 40-vol encyclopedia)"),
)

_PERSIAN_TO_ARABIC_PRIMARY = str.maketrans({"پ": "ب", "چ": "ج", "ژ": "ز", "گ": "ك", "ک": "ك", "ی": "ي", "ۀ": "ه"})
_PERSIAN_TO_ARABIC_ALT = str.maketrans({"پ": "ف", "چ": "ش", "ژ": "ج", "گ": "ق", "ک": "ك", "ی": "ي", "ۀ": "ه"})


def _persian_to_arabic_forms(word: str) -> list[str]:
    """Convert Persian-script word (e.g. شیرخشت / خشکریشه / مرداسنگ) into normalized Arabic spelling variants."""
    if not word or "#" in word or "(" in word:
        return []
    raw = word.strip()
    out: list[str] = []
    for tbl in (_PERSIAN_TO_ARABIC_PRIMARY, _PERSIAN_TO_ARABIC_ALT):
        n = normalize_arabic(raw.translate(tbl))
        if " " in n:
            parts = [p for p in n.split() if ARABIC_PURE_SINGLE_RE.match(p)]
            if len(parts) == 2:
                joined = "".join(parts)
                if len(joined) >= 4 and joined not in out:
                    out.append(joined)
        elif len(n) >= 3 and ARABIC_PURE_SINGLE_RE.match(n) and n not in out:
            out.append(n)
    return out


def _clean_arabic_wikt_token(raw: str) -> tuple[str, bool]:
    """Sanitize a Kaikki Arabic headword/form, rejecting wikitext '# inflection...' junk.

    Returns `(normalized_token, is_collapsed_compound)`.
    """
    if not raw:
        return "", False
    s = raw.strip()
    if not s or s[0] in "#(-[:*" or "\n" in s or "#" in s:
        return "", False
    norm = normalize_arabic(s)
    if not norm:
        return "", False
    if " " in norm:
        parts = [p for p in norm.split() if p]
        # Allow 2-word pure Arabic compounds (e.g. 'جند بيدستر' -> 'جندبيدستر', 'جوز بوا' -> 'جوزبوا')
        if len(parts) == 2 and all(len(p) >= 2 and ARABIC_PURE_SINGLE_RE.match(p) for p in parts):
            joined = "".join(parts)
            return (joined, True) if len(joined) >= 4 else ("", False)
        return "", False
    if len(norm) >= 3 and ARABIC_PURE_SINGLE_RE.match(norm):
        return norm, False
    return "", False


def _extract_kaikki_senses(obj: dict[str, Any], max_senses: int = 5) -> list[str]:
    """Collect up to `max_senses` distinct concise English glosses from a Kaikki entry."""
    out: list[str] = []
    seen: set[str] = set()
    for sn in obj.get("senses") or []:
        for gl in sn.get("glosses") or []:
            s = re.sub(r"\s+", " ", str(gl or "")).strip(" ;:,.-")
            if not s or len(s) < 2:
                continue
            low = s.lower()
            if low in seen:
                continue
            seen.add(low)
            out.append(s[:180])
            if len(out) >= max_senses:
                return out
    return out


def fetch_openiti_classical_lexicons(
    meta_cache: Path,
    cache_dir: Path,
    timeout: float = 120.0,
) -> list[Path]:
    """Download clean OpenITI classical Arabic lexicons (Sihah, Mukhassas, Lisan al-Arab, Qamus)."""
    from rediscover.domains.arabic_premodern.fetcher import _row_text_url, fetch_openiti_metadata

    cache_dir.mkdir(parents=True, exist_ok=True)
    wanted = {book_id: label for book_id, label in OPENITI_CLASSICAL_LEXICON_BOOKS}
    existing_paths: list[Path] = []
    missing_ids: set[str] = set()
    for book_id in wanted:
        dest = cache_dir / f"{book_id}.mARkdown"
        if dest.exists() and dest.stat().st_size > 100_000:
            existing_paths.append(dest)
        else:
            missing_ids.add(book_id)

    if not missing_ids:
        return existing_paths

    rows = fetch_openiti_metadata(meta_cache, force=False)
    urls_by_book: dict[str, str] = {}
    for row in rows:
        status = (row.get("status") or "").strip().lower()
        if status and status != "pri":
            continue
        bid = (row.get("book") or "").strip()
        if bid in missing_ids and bid not in urls_by_book:
            u = _row_text_url(row)
            if u:
                urls_by_book[bid] = u

    headers = {"User-Agent": "Rediscover/0.2"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for book_id in wanted:
            if book_id not in missing_ids:
                continue
            url = urls_by_book.get(book_id)
            if not url:
                continue
            dest = cache_dir / f"{book_id}.mARkdown"
            try:
                with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        continue
                    tmp = dest.with_suffix(".mARkdown.part")
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=131072):
                            fh.write(chunk)
                    tmp.replace(dest)
                if dest.exists() and dest.stat().st_size > 100_000:
                    existing_paths.append(dest)
            except Exception:
                continue
    return existing_paths


def _extract_tokens_from_lexicon_text(text: str, min_len: int = 3) -> set[str]:
    """Extract normalized Arabic forms and definite-stripped stems from a classical lexicon text."""
    if "#META#Header#End#" in text:
        text = text.split("#META#Header#End#", 1)[1]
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
    include_crosslingual_kaikki: bool = True,
    openiti_lexicon_files: list[Path] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Download open official Arabic + Persian/Hebrew/Aramaic dictionaries and compile a fast cross-check index."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Rediscover/0.2"}

    classical_terms: set[str] = set()
    dozy_terms: set[str] = set()
    wiktionary_terms: set[str] = set()
    persian_terms: set[str] = set()
    hebrew_aramaic_terms: set[str] = set()
    wiktionary_glosses: dict[str, str] = {}
    multi_senses: dict[str, list[list[str]]] = {}
    sources_meta: list[dict[str, Any]] = []

    def _add_sense(term: str, src: str, gloss: str) -> None:
        if not term or not gloss:
            return
        lst = multi_senses.setdefault(term, [])
        if len(lst) >= 6:
            return
        if not any(s == src for s, _ in lst):
            lst.append([src, gloss[:300]])

    def _stream_dl(client: httpx.Client, url: str, dest: Path, min_bytes: int = 100_000) -> bool:
        if dest.exists() and dest.stat().st_size >= min_bytes:
            return True
        try:
            with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    return False
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        fh.write(chunk)
                tmp.replace(dest)
            return dest.exists() and dest.stat().st_size >= min_bytes
        except Exception:
            return False

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        # 1. al-Khalil's Kitab al-'Ayn (8th c. foundational Arabic lexicon)
        if include_al_ayn:
            ayn_path = cache_dir / "Al_Khalil_Al_Ayn.txt"
            _stream_dl(client, AL_AYN_URL, ayn_path, min_bytes=100_000)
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

        # 2. Local OpenITI classical lexicons (Jamhara, Sihah, Mukhassas, Muhkam, Nihaya, Mughrib, Lisan, Qamus, Taj al-'Arus)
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

        # 3. Reinhart Dozy's Supplement aux dictionnaires arabes (Takmilat al-Ma'ajim)
        if include_dozy:
            dozy_path = cache_dir / "Dozy_Takmilat_al_Maajim.txt"
            _stream_dl(client, DOZY_URL, dozy_path, min_bytes=100_000)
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

        # 4. Arabic Wiktionary (Kaikki JSONL, CC-BY-SA 4.0) — cleaned headwords, 2-word compounds & multi-sense glosses
        if include_kaikki:
            kaikki_path = cache_dir / "kaikki_arabic.jsonl"
            _stream_dl(client, KAIKKI_ARABIC_URL, kaikki_path, min_bytes=1_000_000)
            if kaikki_path.exists() and kaikki_path.stat().st_size > 1_000_000:
                w_count = 0
                with open(kaikki_path, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if not line or line[0] != "{":
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        norm, _is_cmp = _clean_arabic_wikt_token(str(obj.get("word") or ""))
                        if norm:
                            wiktionary_terms.add(norm)
                            stripped = strip_safe_clitics(norm)
                            if len(stripped) >= 3:
                                wiktionary_terms.add(stripped)
                            w_count += 1
                            senses = _extract_kaikki_senses(obj, max_senses=4)
                            if senses:
                                joined_s = "; ".join(senses)[:280]
                                if norm not in wiktionary_glosses:
                                    wiktionary_glosses[norm] = senses[0][:160]
                                _add_sense(norm, "Arabic Wiktionary", joined_s)
                        for fm in (obj.get("forms") or [])[:25]:
                            f_raw = fm.get("form") if isinstance(fm, dict) else ""
                            f_norm, _ = _clean_arabic_wikt_token(str(f_raw or ""))
                            if f_norm:
                                wiktionary_terms.add(f_norm)
                sources_meta.append(
                    {
                        "name": "Arabic Wiktionary (Kaikki JSONL, cleaned, CC-BY-SA 4.0)",
                        "tier": "wiktionary",
                        "source_url": KAIKKI_ARABIC_URL,
                        "terms_indexed": len(wiktionary_terms),
                        "entries_parsed": w_count,
                    }
                )

        # 5. Cross-lingual loanword & Genizah Wiktionary dumps (Persian, Hebrew, Aramaic)
        if include_crosslingual_kaikki:
            # 5a. Persian (materia medica, alchemy, cookery loans into Arabic)
            fa_path = cache_dir / "kaikki_persian.jsonl.gz"
            if _stream_dl(client, KAIKKI_PERSIAN_GZ_URL, fa_path, min_bytes=200_000):
                fa_cnt = 0
                with gzip.open(fa_path, "rt", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if not line or line[0] != "{":
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        ar_forms = _persian_to_arabic_forms(str(obj.get("word") or ""))
                        if not ar_forms:
                            continue
                        senses = _extract_kaikki_senses(obj, max_senses=3)
                        joined_s = "; ".join(senses)[:260] if senses else ""
                        for af in ar_forms:
                            persian_terms.add(af)
                            fa_cnt += 1
                            if joined_s:
                                wiktionary_glosses.setdefault(af, f"(Persian) {senses[0][:145]}")
                                _add_sense(af, "Persian Wiktionary", joined_s)
                sources_meta.append(
                    {
                        "name": "Persian Wiktionary (Kaikki JSONL — Persian loans & materia medica)",
                        "tier": "persian",
                        "source_url": KAIKKI_PERSIAN_GZ_URL,
                        "terms_indexed": len(persian_terms),
                    }
                )

            # 5b. Hebrew & Aramaic (Cairo Genizah Judeo-Arabic code-switching)
            for lang_lbl, url, fname in (
                ("Hebrew Wiktionary", KAIKKI_HEBREW_GZ_URL, "kaikki_hebrew.jsonl.gz"),
                ("Aramaic Wiktionary", KAIKKI_ARAMAIC_GZ_URL, "kaikki_aramaic.jsonl.gz"),
            ):
                p_gz = cache_dir / fname
                if _stream_dl(client, url, p_gz, min_bytes=50_000):
                    before = len(hebrew_aramaic_terms)
                    with gzip.open(p_gz, "rt", encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            if not line or line[0] != "{":
                                continue
                            try:
                                obj = json.loads(line)
                            except Exception:
                                continue
                            raw_w = str(obj.get("word") or "").strip()
                            if not raw_w or " " in raw_w or not is_hebrew_script(raw_w):
                                continue
                            n_ar = normalize_arabic(raw_w)
                            if len(n_ar) < 3 or not ARABIC_PURE_SINGLE_RE.match(n_ar):
                                continue
                            hebrew_aramaic_terms.add(n_ar)
                            senses = _extract_kaikki_senses(obj, max_senses=3)
                            if senses:
                                joined_s = "; ".join(senses)[:240]
                                wiktionary_glosses.setdefault(n_ar, f"({lang_lbl.split()[0]}) {senses[0][:145]}")
                                _add_sense(n_ar, lang_lbl, joined_s)
                    sources_meta.append(
                        {
                            "name": f"{lang_lbl} (Kaikki JSONL — Genizah Hebrew/Aramaic)",
                            "tier": "hebrew_aramaic",
                            "source_url": url,
                            "terms_indexed": len(hebrew_aramaic_terms) - before,
                        }
                    )

    return compile_official_dictionary_index(
        classical_terms=classical_terms,
        dozy_terms=dozy_terms,
        wiktionary_terms=wiktionary_terms,
        persian_terms=persian_terms,
        hebrew_aramaic_terms=hebrew_aramaic_terms,
        wiktionary_glosses=wiktionary_glosses,
        multi_senses=multi_senses,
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
    persian_terms: set[str] | None = None,
    hebrew_aramaic_terms: set[str] | None = None,
    multi_senses: dict[str, list[list[str]]] | None = None,
) -> dict[str, Any]:
    """Compile exact + dotless-rasm dictionary lookup tables and optionally write JSON."""
    pers = persian_terms or set()
    hebar = hebrew_aramaic_terms or set()
    all_official = classical_terms | dozy_terms | wiktionary_terms | pers | hebar
    rasm_to_sample: dict[str, str] = {}
    # Prefer Wiktionary / classical headwords as representative rasm exemplars (only clean single words!)
    for pool in (wiktionary_terms, classical_terms, dozy_terms, pers):
        for term in pool:
            if not ARABIC_PURE_SINGLE_RE.match(term):
                continue
            rk = to_rasm(term)
            if rk and len(rk) >= 3 and rk not in rasm_to_sample:
                rasm_to_sample[rk] = term

    payload = {
        "sources": sources_meta or [],
        "counts": {
            "classical_terms": len(classical_terms),
            "dozy_terms": len(dozy_terms),
            "wiktionary_terms": len(wiktionary_terms),
            "persian_terms": len(pers),
            "hebrew_aramaic_terms": len(hebar),
            "total_unique_terms": len(all_official),
            "total_unique_rasms": len(rasm_to_sample),
            "multi_sense_terms": len(multi_senses or {}),
        },
        "classical": sorted(classical_terms),
        "dozy": sorted(dozy_terms),
        "wiktionary": sorted(wiktionary_terms),
        "persian": sorted(pers),
        "hebrew_aramaic": sorted(hebar),
        "rasm_samples": rasm_to_sample,
        "wiktionary_glosses": wiktionary_glosses or {},
        "multi_senses": multi_senses or {},
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


class OfficialDictionaryIndex:
    """Fast in-memory / SQLite cross-checker classifying Arabic clusters against official dictionaries."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self._loaded = False
        self._mtime = 0.0
        self.sources: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {}
        self.classical: set[str] = set()
        self.dozy: set[str] = set()
        self.wiktionary: set[str] = set()
        self.persian: set[str] = set()
        self.hebrew_aramaic: set[str] = set()
        self.lane: set[str] = set()
        self.rasm_samples: dict[str, str] = {}
        self.wiktionary_glosses: dict[str, str] = {}
        self.senses: Any = None

    def _ensure_loaded(self) -> bool:
        from rediscover.core.dict_sqlite import (
            SQLiteGlossMap,
            SQLiteKeyMap,
            SQLiteSensesMap,
            SQLiteTermSet,
            sqlite_dict_ready,
        )

        sq = sqlite_dict_ready(self.index_path, "arabic_premodern")
        if sq is not None:
            handle, meta = sq
            mt = float(meta["source_mtime"])
            if self._loaded and mt == self._mtime:
                return True
            self.sources = meta["sources"]
            self.counts = meta["counts"]
            self.classical = SQLiteTermSet(handle, "arabic_premodern", "classical")  # type: ignore[assignment]
            self.dozy = SQLiteTermSet(handle, "arabic_premodern", "dozy")  # type: ignore[assignment]
            self.wiktionary = SQLiteTermSet(handle, "arabic_premodern", "wiktionary")  # type: ignore[assignment]
            self.persian = SQLiteTermSet(handle, "arabic_premodern", "persian")  # type: ignore[assignment]
            self.hebrew_aramaic = SQLiteTermSet(handle, "arabic_premodern", "hebrew_aramaic")  # type: ignore[assignment]
            self.lane = SQLiteTermSet(handle, "arabic_premodern", "lane")  # type: ignore[assignment]
            self.rasm_samples = SQLiteKeyMap(handle, "arabic_premodern", "rasm")  # type: ignore[assignment]
            self.wiktionary_glosses = SQLiteGlossMap(handle, "arabic_premodern")  # type: ignore[assignment]
            self.senses = SQLiteSensesMap(handle, "arabic_premodern")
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
        self.dozy = set(data.get("dozy", []))
        self.wiktionary = set(data.get("wiktionary", []))
        self.persian = set(data.get("persian", []))
        self.hebrew_aramaic = set(data.get("hebrew_aramaic", []))
        self.lane = set(data.get("lane", []))
        self.rasm_samples = data.get("rasm_samples", {})
        self.wiktionary_glosses = data.get("wiktionary_glosses", {})
        self.senses = None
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

    def get_senses(self, form: str) -> list[dict[str, str]]:
        """Return all multi-source dictionary senses for a normalized Arabic headword."""
        if not form or not self._ensure_loaded():
            return []
        if self.senses is not None:
            res = self.senses.get_all(form)
            if res:
                return res
        g = self.wiktionary_glosses.get(form, "") if hasattr(self.wiktionary_glosses, "get") else ""
        return [{"source": "Wiktionary", "gloss": g}] if g else []

    def check_cluster(
        self,
        canonical_form: str,
        variant_key: str,
        variant_forms: dict[str, int] | list[str] | None = None,
        raw_surface_forms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Classify a cluster against official Arabic + Persian/Hebrew/Aramaic dictionaries."""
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
            # Recover loanwords whose initial ب/ك/ف/و was stripped during clustering (e.g. البرباريس -> برباريس)
            for sf in raw_surface_forms[:10]:
                if sf and sf not in forms:
                    forms.append(sf)

        # 0. Check for known classical proper names (Hippocrates, Galen, Dioscorides, etc.)
        for f in forms:
            nf = normalize_arabic(f)
            sf = strip_safe_clitics(nf)
            for probe in (nf, sf):
                if probe in CLASSICAL_ARABIC_PROPER_NAMES:
                    return {
                        "dict_status": "in_classical_dict",
                        "in_dictionaries": ["classical_proper_name"],
                        "wiktionary_gloss": CLASSICAL_ARABIC_PROPER_NAMES[probe],
                        "rasm_dict_match": "",
                        "match_type": "proper_name",
                    }

        # 1. Exact & safe-clitic lookup first (preserves exact vs morphological match provenance)
        exact_norms: list[str] = []
        for f in forms:
            n = normalize_arabic(f)
            if not n:
                continue
            if n not in exact_norms:
                exact_norms.append(n)
            st = strip_safe_clitics(n)
            if st != n and st not in exact_norms:
                exact_norms.append(st)

        in_classical = any(n in self.classical or n in ARABIC_STOPWORDS or n in self.lane for n in exact_norms)
        in_wikt = any(n in self.wiktionary for n in exact_norms)
        in_dozy = any(n in self.dozy for n in exact_norms)
        in_persian = any(n in self.persian for n in exact_norms)
        in_hebar = any(n in self.hebrew_aramaic for n in exact_norms)

        # 2. Fast O(1) morphological / enclitic / Simplemma Arabic lemma check
        morph_lemma = ""
        match_type = "exact" if (in_classical or in_wikt or in_dozy or in_persian or in_hebar) else ""
        if not (in_classical or in_wikt or in_dozy or in_persian or in_hebar):
            morph_cands: list[str] = []
            seen_m: set[str] = set(exact_norms)
            for n in exact_norms[:4]:
                for mc in _expand_arabic_morph_candidates_fast(n):
                    if mc not in seen_m:
                        seen_m.add(mc)
                        morph_cands.append(mc)
            # Also check loanword voicing (ت<->د, قلقند->قلقنت) & وا<->او metathesis (زرواند->زراوند)
            for n in exact_norms[:2]:
                if "وا" in n and len(n) >= 5:
                    mt = n.replace("وا", "او", 1)
                    if mt not in seen_m:
                        seen_m.add(mt)
                        morph_cands.append(mt)
                if n.endswith("د") and len(n) >= 5:
                    vt = n[:-1] + "ت"
                    if vt not in seen_m:
                        seen_m.add(vt)
                        morph_cands.append(vt)
            for mc in morph_cands:
                if mc in self.classical or mc in ARABIC_STOPWORDS or mc in self.lane:
                    in_classical = True
                    morph_lemma = mc
                    match_type = "morphological_lemma"
                    break
                if mc in self.wiktionary:
                    in_wikt = True
                    morph_lemma = mc
                    match_type = "morphological_lemma"
                    break
                if mc in self.dozy:
                    in_dozy = True
                    morph_lemma = mc
                    match_type = "morphological_lemma"
                    break
                if mc in self.persian:
                    in_persian = True
                    morph_lemma = mc
                    match_type = "persian_loanword"
                    break
                if mc in self.hebrew_aramaic:
                    in_hebar = True
                    morph_lemma = mc
                    match_type = "hebrew_lexicon"
                    break
            # 2b. Cached Qalsadi lemmatizer fallback ONLY on canonical form if all O(1) checks missed
            if not (in_classical or in_wikt or in_dozy or in_persian or in_hebar) and exact_norms:
                ql = _qalsadi_lemma_cached(exact_norms[0])
                if ql:
                    if ql in self.classical or ql in ARABIC_STOPWORDS or ql in self.lane:
                        in_classical = True
                        morph_lemma = ql
                        match_type = "qalsadi_lemma"
                    elif ql in self.wiktionary:
                        in_wikt = True
                        morph_lemma = ql
                        match_type = "qalsadi_lemma"
                    elif ql in self.dozy:
                        in_dozy = True
                        morph_lemma = ql
                        match_type = "qalsadi_lemma"

        dicts_found: list[str] = []
        if in_classical:
            dicts_found.append("classical" + (f" (lemma:{morph_lemma})" if morph_lemma else ""))
        if in_dozy:
            dicts_found.append("dozy" + (f" (lemma:{morph_lemma})" if morph_lemma and not in_classical else ""))
        if in_wikt:
            dicts_found.append("wiktionary" + (f" (lemma:{morph_lemma})" if morph_lemma and not in_classical else ""))
        if in_persian:
            dicts_found.append("persian_wiktionary" + (f" (lemma:{morph_lemma})" if morph_lemma else ""))
        if in_hebar:
            dicts_found.append("hebrew_aramaic_wiktionary" + (f" (lemma:{morph_lemma})" if morph_lemma else ""))

        wgloss = ""
        matched_senses: list[dict[str, str]] = []
        probe_list = [*exact_norms, morph_lemma] if morph_lemma else exact_norms
        for n in probe_list:
            if not n:
                continue
            if not wgloss and n in self.wiktionary_glosses:
                wgloss = self.wiktionary_glosses[n]
            if not matched_senses and self.senses is not None:
                matched_senses = self.senses.get_all(n)
            if wgloss and matched_senses:
                break

        if in_classical or in_wikt or in_persian:
            status = "in_classical_dict"
            rasm_match = ""
        elif in_dozy:
            status = "dozy_only"
            rasm_match = ""
        elif in_hebar:
            status = "hebrew_known"
            rasm_match = ""
        else:
            # 3. Check for Hebrew/Aramaic code-switching from Cairo Genizah letters (via simplemma 'he')
            is_heb = any(is_known_hebrew_word(f) for f in forms if is_hebrew_script(f)) or any(
                is_known_hebrew_transliterated(n) for n in exact_norms[:3]
            )
            if is_heb:
                return {
                    "dict_status": "hebrew_known",
                    "in_dictionaries": ["hebrew_aramaic_lexicon"],
                    "wiktionary_gloss": wgloss or "Hebrew/Aramaic term (Cairo Genizah code-switching)",
                    "rasm_dict_match": "",
                    "match_type": "hebrew_lexicon",
                }
            # 4. Neither exact form nor morphological lemma is in any official dictionary!
            rasm_match = self.rasm_samples.get(variant_key, "")
            if not rasm_match and exact_norms:
                rasm_match = self.rasm_samples.get(to_rasm(exact_norms[0]) or "", "")
            if rasm_match and not ARABIC_PURE_SINGLE_RE.match(rasm_match):
                rasm_match = ""
            status = "unrecorded_variant" if rasm_match else "unattested"
            match_type = "rasm_match" if rasm_match else "none"

        out: dict[str, Any] = {
            "dict_status": status,
            "in_dictionaries": dicts_found,
            "wiktionary_gloss": wgloss,
            "rasm_dict_match": rasm_match,
            "lemma_match": morph_lemma,
            "match_type": match_type,
        }
        if matched_senses:
            out["dict_senses"] = matched_senses[:5]
        return out
