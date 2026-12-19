"""Multi-script corpus-derived OCR lexicon (`lex3`) for unsupervised OCR quality scoring.

Validated on ground-truth folios: the number of recognised tokens (len >= 3) attested frequently in
human-transcribed primary corpora ("lex3") rank-correlates with true GT token hits at Spearman rho
0.79-0.95 on readable pages — markedly better than CTC confidence alone or generic script purity.

Supports:
  - `hebrew` (PGP Genizah transcriptions)
  - `arabic` (PGP Arabic + `rediscover.db` `arabic_premodern` non-OCR primary treatises)
  - `greek` (`rediscover.db` `greek_ancient`, polytonic-accent-stripped)
  - `latin` (`rediscover.db` `latin_medieval`, lowercased)
  - `sanskrit` (`rediscover.db` `sanskrit_ayurveda`, Devanagari/IAST)
  - `european` (high-frequency Early Modern English/Dutch/French/German historical letter vocabulary)
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

_HEB = re.compile(r"[\u05D0-\u05EA]+")
_AR = re.compile(r"[\u0621-\u064A\u0671]+")
_SYR = re.compile(r"[\u0710-\u072F]+")
_GRK = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+")
_LAT = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
_DEV = re.compile(r"[\u0900-\u097F]+")
_COP = re.compile(r"[\u2C80-\u2CFF\u0370-\u03FF]+")
_ARM = re.compile(r"[\u0531-\u058F]+")
_ETH = re.compile(r"[\u1200-\u135F]+")
_CYR = re.compile(r"[\u0400-\u052F\uA640-\uA69F]+")
_CACHE: dict[str, Counter] = {}
_BIGRAM_CACHE: dict[str, Counter] = {}

# Expanded high-frequency Early Modern European correspondence & scholarly vocabulary
# (French / English / Dutch / German + 17th-c. orthographic variants like estoit, avoit, roy, estre, mesme)
_EARLY_MODERN_SEED = (
    # English (16th-18th c. letters, maritime, commerce, everyday)
    "the and that for with this have from your you are was were his her they their them will would shall "
    "should could been being hath doth unto upon into about after before between under over through "
    "dear sir madam lord lady friend brother sister father mother wife husband son daughter captain ship "
    "vessel cargo freight goods letter letters received send sent write written writing news health god "
    "pray please money pounds shillings guilders livres francs port london amsterdam rotterdam paris "
    "cadiz lisbon bordeaux hamburg jamaica barbados surinam boston new york cape hope sea wind voyage "
    "here there where when what which whom whose while since until because therefore however nevertheless "
    "great little much many more most some such same other every each both either neither none nothing "
    "time days year years month week morning evening night today tomorrow yesterday present future past "
    "house home town city country land water fire earth wood iron gold silver sugar coffee tea tobacco "
    "wine beer bread meat salt fish cloth silk linen wool leather paper book books ink pen hand hands "
    "heart mind life death peace war king queen prince court council state parliament army fleet sail "
    "master mate crew passenger merchant factor agent account accounts bill bills bond debt credit price "
    "value weight measure hundred thousand quarter half part share order orders command service duty "
    "humble servant obedient affectionate loving kind favour favor honour honor grace mercy blessing "
    "hope wish desire fear doubt trust believe think know understand remember forget hear heard speak "
    "spoke tell told give gave take took make made come came went gone bring brought keep kept leave "
    "left find found show showed look looked seem seemed remain remained return returned arrive arrived "
    # Dutch (17th-18th c. Prize Papers & VOC correspondence)
    "van het een met voor niet maar zijn haar ook nog wel bij tot uit door naar over ons onze mijn uw "
    "brief schip goederen heer mevrouw groeten gezondheid god dank handel koopman kapitein zee haven "
    "deze deze dat die wie wat waar wanneer waarom hoe veel meer meest alle alles geen niets iets "
    "hebben heeft hadden zal zullen kan kunnen moet moeten wil willen mag mogen wordt worden werd "
    "huis stad land water wind reis brieven ontvangen zenden gezonden schrijven geschreven tijding "
    "vader moeder broeder zuster vrouw man zoon dochter vriend vrienden liefde vrede oorlog koning "
    "geld gulden stuiver rekening schuld prijs waren suiker koffie thee tabak wijn zout linnen zijde "
    "dag dagen maand jaar jaren tijd uur heden morgen gisteren altijd nooit wederom omtrent tusschen "
    # French (17th-18th c. letters, Montfaucon, Bossuet, Pascal, court dispatches + archaic spelling)
    "les des une pour dans avec sur par mais plus tout tous toute toutes cette ces cet sont nous vous "
    "leur leurs bien fait faire lettre lettres monsieur messieurs madame mademoiselle cher chere ami "
    "amie navire port mer argent nouvelles nouvelle sante dieu prie prier envoyer envoye recu recevoir "
    "marchandise marchandises que qui quoi dont lequel laquelle lesquels lesquelles pas est sont aux "
    "son ses mon mes ton tes vos nos lui elle ils elles tres comme avoir estre etre dire dit dit "
    "voir savoir scavoir pouvoir vouloir donner prendre mettre venir aller tenir rendre laisser passer "
    "trouver parler croire penser juger sentir entendre connaitre connoistre reconnoistre paroitre "
    "temps tems jour jours mois annee annees heure heures chose choses homme hommes femme femmes "
    "roi roy reine reyne prince princesse duc comte marquis cardinal eveque evesque abbe pere mere "
    "frere soeur fils fille oncle neveu cousin seigneur monseigneur majeste altesse excellence "
    "france paris rome europe hollande angleterre espagne allemagne italie flandre lyon rouen marseille "
    "eglise religion foy foi grace charite verite justice raison esprit coeur ame corps vie mort "
    "guerre paix armee armees troupes flotte vaisseau vaisseaux ville villes pays royaume etat estat "
    "cour conseil ministre ambassadeur secretaire parlement chambre affaire affaires sujet sujets "
    "honneur service affection estime amitie bonte faveur oblige obligeant humble obeissant serviteur "
    "beaucoup encore toujours jamais point rien sans sous chez contre entre apres avant depuis pendant "
    "selon aussi donc car parce quand alors meme mesme autre autres grand grande grands grandes petit "
    "petite bon bonne bons bonnes vrai vray faux digne plusieurs quelque quelques quelquun celui celle "
    "ceux celles cela ceci icy ici peu trop assez mal mieux moins autant tant combien pourquoi comment "
    "disent disoit avoit avoient avais avait avaient estoit estoient etait etaient fut furent sera "
    "seront seroit serait auroit aurait faudroit faudrait pourroit pourrait devoit devait doit doivent "
    "faut peut peuvent veut veulent sait scait font vont vient viennent prend prennent donne donnent "
    "livre livres ouvrage ouvrages manuscrit manuscrits chapitre page pages feuille feuilles mot mots "
    "discours memoire memoires histoire recit preuve preuves doute doutes question questions reponse "
    "nature monde ordre principe principes effet effets cause causes moyen moyens fin fins lieu lieux "
    "part partie parties sorte sortes maniere manieres etat estat qualite quantite nombre mesure "
    "premier premiere second seconde troisieme dernier derniere seul seule propre commun public prive "
    # German (17th-18th c. correspondence)
    "der die das und den dem des ein eine einer einem einen mit von auf aus fur fuer nicht aber auch "
    "noch sein seine ihrer wir sie ihr euch uns mein dein ist sind war waren wird werden hat haben "
    "hatte kann konnen muss mussen will wollen soll sollen durch uber unter zwischen nach vor bei "
    "brief briefe schiff herr herrn frau freund bruder schwester vater mutter sohn tochter geld waren "
    "hafen see wind reise gesundheit gott gruss zeit tag tage jahr jahre stadt land haus hand herz "
    "krieg frieden konig furst graf kaiser reich kirche wort worte buch bucher schreiben geschrieben"
).split()


def _default_root() -> Path:
    return Path(__file__).resolve().parents[3] / "data"


def _strip_accents(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def normalize_ocr_tokens(text: str, script: str = "hebrew") -> list[str]:
    sc = (script or "hebrew").strip().lower()
    if sc == "hebrew":
        from rediscover.domains.arabic_premodern.judeo_arabic import normalize_judeo_arabic

        clean = re.sub(r"[\u0591-\u05C7]", "", text or "")
        return [normalize_judeo_arabic(t) for t in _HEB.findall(clean)]
    if sc in {"arabic", "persian", "ottoman"}:
        from rediscover.domains.arabic_premodern.rasm import normalize_arabic

        clean = (text or "").replace("\u06A9", "\u0643").replace("\u06CC", "\u064A").replace("\u06C0", "\u0647")
        clean = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", clean)
        return [normalize_arabic(t) for t in _AR.findall(clean)]
    if sc == "syriac":
        # Strip ALL Unicode combining marks (including seyame U+0308, dot above U+0307, dot below U+0323,
        # and Syriac vowel points U+0730-074A) plus Syriac punctuation/tatweel so words stay intact!
        nfd = unicodedata.normalize("NFD", text or "")
        clean = "".join(
            ch for ch in nfd
            if unicodedata.category(ch) != "Mn" and not ("\u0700" <= ch <= "\u070F" or "\u0730" <= ch <= "\u074A" or ch == "\u0640")
        )
        return _SYR.findall(clean)
    if sc == "greek":
        return [_strip_accents(t).lower().replace("ς", "σ") for t in _GRK.findall(text or "")]
    if sc == "latin":
        # Expand medieval Latin MUFI graphematic abbreviations (e.g. CATMuS-Medieval: solutũ -> solutum,
        # ꝑ -> per, ꝓ -> pro, ꝯ/ꝰ -> us, ꝵ -> rum, ᷑ -> ur, ⁊ -> et, q -> que) before tokenizing!
        s = unicodedata.normalize("NFD", text or "")
        s = re.sub(r"([aeiouAEIOU])[\u0303\u0304]", r"\1m", s)
        for src, dst in (
            ("ꝑ", "per"), ("Ꝑ", "per"), ("ꝓ", "pro"), ("Ꝓ", "pro"),
            ("ꝯ", "us"), ("ꝰ", "us"), ("ꝵ", "rum"), ("᷑", "ur"),
            ("⁊", "et"), ("ł", "l"), ("", "ue"), ("̾", "er"),
            ("ͦ", "o"), ("ͥ", "i"), ("ͣ", "a"), ("ͤ", "e"),
        ):
            s = s.replace(src, dst)
        return [_strip_accents(t).lower() for t in _LAT.findall(s)]
    if sc in {"european", "english", "german"}:
        return [_strip_accents(t).lower() for t in _LAT.findall(text or "")]
    if sc in {"sanskrit", "devanagari"}:
        dev = _DEV.findall(text or "")
        if dev:
            return dev
        return [_strip_accents(t).lower() for t in _LAT.findall(text or "")]
    if sc == "coptic":
        return [_strip_accents(t).lower() for t in _COP.findall(text or "")]
    if sc == "armenian":
        return [_strip_accents(t).lower() for t in _ARM.findall(text or "")]
    if sc in {"ethiopic", "geez"}:
        return _ETH.findall(text or "")
    if sc in {"cyrillic", "slavonic"}:
        # Strip Church Slavonic combining titlos/accents/superscripts (Mn) so words match cleanly
        clean = _strip_accents(text or "")
        return [t.lower() for t in _CYR.findall(clean)]
    return [_strip_accents(t).lower() for t in _LAT.findall(text or "")]


def _load_db_domain_lexicon(domain: str, script: str, root: Path, max_passages: int = 8000) -> Counter:
    db_path = root / "rediscover.db"
    c: Counter = Counter()
    if not db_path.exists():
        return c
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT p.raw_text FROM passages p
            JOIN documents d ON d.doc_id = p.doc_id
            WHERE d.domain = ? AND LOWER(COALESCE(d.source_type, '')) NOT LIKE '%ocr%'
            LIMIT ?
            """,
            (domain, max_passages),
        ).fetchall()
        for (txt,) in rows:
            if txt:
                c.update(normalize_ocr_tokens(txt, script))
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return c


def load_script_lexicon(script: str = "hebrew", data_root: Path | None = None, exclude_pgpids: set[str] | None = None) -> Counter:
    """Universal corpus-derived token frequency table for any supported script (cached on disk)."""
    sc = (script or "hebrew").strip().lower()
    if sc in {"persian", "ottoman"}:
        sc = "arabic"
    if sc == "english":
        sc = "european"
    if sc == "devanagari":
        sc = "sanskrit"
    if sc == "slavonic":
        sc = "cyrillic"
    if sc == "geez":
        sc = "ethiopic"
    key = f"{sc}:{','.join(sorted(exclude_pgpids or []))}"
    if key in _CACHE:
        return _CACHE[key]

    root = data_root or _default_root()
    cache_dir = root / "corpora" / "pgp"
    cache_fp = cache_dir / f"_ocr_lexicon_{sc}.json"
    if not exclude_pgpids and cache_fp.exists():
        try:
            c = Counter(json.loads(cache_fp.read_text(encoding="utf-8")))
            if c:
                _CACHE[key] = c
                return c
        except Exception:
            pass

    c: Counter = Counter()
    if sc == "hebrew":
        zp = cache_dir / "pgp-text-main.zip"
        if zp.exists():
            with zipfile.ZipFile(zp) as zf:
                for n in zf.namelist():
                    low = n.lower()
                    if not low.endswith(".txt") or "transcription" not in low:
                        continue
                    parts = n.split("/")
                    if exclude_pgpids and len(parts) >= 2 and parts[-2] in exclude_pgpids:
                        continue
                    c.update(normalize_ocr_tokens(zf.read(n).decode("utf-8", "replace"), "hebrew"))
    elif sc == "arabic":
        # Combine PGP Arabic + non-OCR primary Arabic treatises in rediscover.db!
        zp = cache_dir / "pgp-text-main.zip"
        if zp.exists():
            with zipfile.ZipFile(zp) as zf:
                for n in zf.namelist():
                    low = n.lower()
                    if not low.endswith(".txt") or "transcription" not in low:
                        continue
                    parts = n.split("/")
                    if exclude_pgpids and len(parts) >= 2 and parts[-2] in exclude_pgpids:
                        continue
                    c.update(normalize_ocr_tokens(zf.read(n).decode("utf-8", "replace"), "arabic"))
        c.update(_load_db_domain_lexicon("arabic_premodern", "arabic", root, max_passages=25000))
    elif sc == "syriac":
        import xml.etree.ElementTree as ET

        syr_dir = root / "corpora_htr" / "syriac_onb_syr1"
        if syr_dir.exists():
            xmls = sorted(syr_dir.rglob("*.xml"))
            # Strictly exclude the last 12 sorted pages (held-out Gold-12 eval + router test slice!)
            for xp in xmls[:-12]:
                try:
                    rt = ET.parse(xp).getroot()
                    txt = " ".join((u.text or "") for u in rt.findall(".//{*}TextLine//{*}Unicode") if u.text)
                    c.update(normalize_ocr_tokens(txt, "syriac"))
                except Exception:
                    pass
    elif sc == "greek":
        c.update(_load_db_domain_lexicon("greek_ancient", "greek", root, max_passages=8000))
    elif sc == "latin":
        c.update(_load_db_domain_lexicon("latin_medieval", "latin", root, max_passages=8000))
    elif sc == "sanskrit":
        c.update(_load_db_domain_lexicon("sanskrit_ayurveda", "sanskrit", root, max_passages=6000))
    elif sc == "european":
        for w in _EARLY_MODERN_SEED:
            c[w] = max(c.get(w, 0), 50)
        # Early Modern European correspondence (16th-18th c.) regularly code-switches into Latin
        # (e.g. Montfaucon scholarly letters) -> blend high-frequency non-OCR Latin vocabulary!
        lat_lex = load_script_lexicon("latin", data_root=root)
        for lw, lf in lat_lex.most_common(12000):
            if len(lw) >= 3 and lf >= 5:
                c[lw] = max(c.get(lw, 0), min(40, lf))

    if not exclude_pgpids and c and sc != "european":
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_fp.write_text(json.dumps({k: v for k, v in c.items() if v >= 2}, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    _CACHE[key] = c
    return c


def load_script_bigrams(
    script: str = "hebrew",
    data_root: Path | None = None,
    exclude_pgpids: set[str] | None = None,
    max_bigrams: int = 80_000,
) -> Counter:
    """Corpus-derived word-bigram frequency table (strictly non-OCR primary texts, zero-leakage safe)."""
    sc = (script or "hebrew").strip().lower()
    if sc in {"persian", "ottoman"}:
        sc = "arabic"
    if sc == "english":
        sc = "european"
    if sc == "devanagari":
        sc = "sanskrit"
    if sc == "slavonic":
        sc = "cyrillic"
    if sc == "geez":
        sc = "ethiopic"
    key = f"{sc}:{','.join(sorted(exclude_pgpids or []))}"
    if key in _BIGRAM_CACHE:
        return _BIGRAM_CACHE[key]

    root = data_root or _default_root()
    cache_dir = root / "corpora" / "pgp"
    cache_fp = cache_dir / f"_ocr_bigrams_{sc}.json"
    if not exclude_pgpids and cache_fp.exists():
        try:
            raw = json.loads(cache_fp.read_text(encoding="utf-8"))
            c = Counter(raw)
            if c:
                _BIGRAM_CACHE[key] = c
                return c
        except Exception:
            pass

    c: Counter = Counter()

    def _add_text(txt: str) -> None:
        toks = normalize_ocr_tokens(txt, sc)
        for a, b in zip(toks, toks[1:]):
            if a and b:
                c[f"{a} {b}"] += 1

    if sc in {"hebrew", "arabic"}:
        zp = cache_dir / "pgp-text-main.zip"
        if zp.exists():
            with zipfile.ZipFile(zp) as zf:
                for n in zf.namelist():
                    low = n.lower()
                    if not low.endswith(".txt") or "transcription" not in low or "translation" in low:
                        continue
                    parts = n.split("/")
                    if exclude_pgpids:
                        if len(parts) >= 2 and parts[-2] in exclude_pgpids:
                            continue
                        m_pid = re.search(r"PGPID(\d+)_", n)
                        if m_pid and m_pid.group(1) in exclude_pgpids:
                            continue
                    _add_text(zf.read(n).decode("utf-8", "replace"))
    db_domain = {
        "arabic": ("arabic_premodern", 25000),
        "greek": ("greek_ancient", 8000),
        "latin": ("latin_medieval", 8000),
        "sanskrit": ("sanskrit_ayurveda", 6000),
    }.get(sc)
    if db_domain:
        dom, lim = db_domain
        db_path = root / "rediscover.db"
        if db_path.exists():
            conn = sqlite3.connect(str(db_path))
            try:
                rows = conn.execute(
                    """
                    SELECT p.raw_text FROM passages p
                    JOIN documents d ON d.doc_id = p.doc_id
                    WHERE d.domain = ? AND LOWER(COALESCE(d.source_type, '')) NOT LIKE '%ocr%'
                    LIMIT ?
                    """,
                    (dom, lim),
                ).fetchall()
                for (txt,) in rows:
                    if txt:
                        _add_text(txt)
            except sqlite3.Error:
                pass
            finally:
                conn.close()

    pruned = Counter(dict(c.most_common(max_bigrams)))
    pruned = Counter({k: v for k, v in pruned.items() if v >= 3})
    if not exclude_pgpids and pruned and sc != "european":
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_fp.write_text(json.dumps(dict(pruned), ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    _BIGRAM_CACHE[key] = pruned
    return pruned


def load_pgp_lexicon(script: str = "hebrew", data_root: Path | None = None, exclude_pgpids: set[str] | None = None) -> Counter:
    """Backwards-compatible alias for `load_script_lexicon`."""
    return load_script_lexicon(script=script, data_root=data_root, exclude_pgpids=exclude_pgpids)


# Ultra-frequent 3-letter Arabic & Hebrew function/stop-words that CTC Beam Search can hallucinate
# repeatedly on blank/noisy micro-crops (e.g., "الا الي انا انة..." or "אל אלא ולא...").
# They still count in `lex3` for reporting compatibility, but are heavily downweighted in `lex_weighted`
# and `lexical_page_score` so repetitive stop-word loops can never beat clean content-word readings.
_OCR_STOPWORDS_3: dict[str, frozenset[str]] = {
    "arabic": frozenset({
        "الا", "الي", "الى", "انا", "اما", "اذا", "انه", "انها", "التي", "التى", "الذي",
        "كان", "علي", "على", "هذا", "هذه", "ذلك", "اله", "الما", "ايه", "فيه", "منه",
        "عنه", "لهم", "بها", "لها", "عليها", "اليه", "الام", "انة", "راي", "اي", "وما",
    }),
    "hebrew": frozenset({
        "אלא", "ולא", "אלי", "עלי", "הוא", "היא", "אשר", "אין", "אלה", "אמא", "אנא",
        "פיה", "מנה", "להם", "אנה", "והוא", "היה", "כאן", "איד", "ואל", "איל",
    }),
}


def lexicon_hits(text: str, script: str = "hebrew", min_len: int = 3, min_freq: int = 5, lexicon: Counter | None = None) -> dict:
    """Return lexical plausibility stats of an OCR output (`lex3` = # tokens attested in the corpus)."""
    sc = (script or "hebrew").strip().lower()
    if sc in {"persian", "ottoman"}:
        sc = "arabic"
    lex = lexicon if lexicon is not None else load_pgp_lexicon(sc)
    toks = normalize_ocr_tokens(text, sc)
    long_toks = [t for t in toks if len(t) >= min_len]
    hits = [t for t in long_toks if lex.get(t, 0) >= min_freq]
    hit_counts = Counter(hits)
    stops = _OCR_STOPWORDS_3.get(sc, frozenset())
    # Anti-repetition & stop-word cap: stop-words get 0.18 weight (max 2x), while real 4+ char content
    # words get strong weight so CTC hallucination loops ("الا الي انا ..." / "אל אלא ולא ...") never win.
    weighted_hits = 0.0
    content_hits = 0
    for t, cnt in hit_counts.items():
        if t in stops:
            weighted_hits += 0.18 * min(cnt, 2)
        else:
            content_hits += cnt
            w = 0.65 if len(t) == 3 else (1.10 if len(t) == 4 else (1.45 if len(t) == 5 else 1.75))
            weighted_hits += w * min(cnt, 3)
    uniq_long = len(set(long_toks))
    uniq_hits = len(hit_counts)
    uniq_content = sum(1 for t in hit_counts if t not in stops)
    return {
        "tokens": len(toks),
        "lex3": len(hits),
        "unique_lex3": uniq_hits,
        "content_lex3": content_hits,
        "unique_content_lex3": uniq_content,
        "lex3_ratio": round(len(hits) / max(1, len(long_toks)), 4),
        "unique_lex3_ratio": round(uniq_hits / max(1, uniq_long), 4),
        "lex_weighted": round(weighted_hits, 2),
        "lex4": sum(1 for t in hits if len(t) >= 4 and t not in stops),
    }


def lexical_page_score(text: str, confidence: float, script: str = "hebrew") -> float:
    """Selection score for competing OCR variants of the SAME page/region (higher is better).

    Combines length-weighted content word mass, lexical precision ratio (`lex3_ratio`), vocabulary
    diversity (anti-repetition), and CTC confidence so noisy/stop-word-loop variants cannot beat clean reads.
    """
    sc = (script or "hebrew").strip().lower()
    if sc not in {"hebrew", "arabic", "persian", "ottoman", "syriac", "greek", "latin", "sanskrit", "european", "english", "german"}:
        return 0.0
    st = lexicon_hits(text, sc)
    if st["lex3"] == 0:
        return 0.0
    conf = max(0.0, min(1.0, float(confidence or 0.0)))
    ratio = float(st["lex3_ratio"])
    # Sharper penalty below conf 0.45 so ultra-low-confidence (0.08-0.38) hallucinations never outscore clean reads
    conf_factor = (0.45 + 0.55 * conf) if conf >= 0.45 else max(0.08, 0.08 + 1.37 * conf)
    div_raw = float(st["unique_content_lex3"] if st["content_lex3"] > 0 else st["unique_lex3"]) / max(
        1.0, 0.35 * float(st["lex3"])
    )
    div_factor = min(1.0, max(0.12, div_raw))
    # Additional damping when a long output is overwhelmingly stop-words with almost no 4+ char content words
    if st["lex3"] >= 10 and st["lex4"] <= 1:
        div_factor *= 0.45
    return round(st["lex_weighted"] * conf_factor * (0.55 + 0.45 * ratio) * div_factor, 3)
