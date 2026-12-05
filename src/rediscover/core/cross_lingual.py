"""Cross-Language Linking, Unknown Translation Discovery & Cross-Cultural Propagation Timelines.

Links actual ingested clusters across ALL live domains in Rediscover (`greek_ancient` <-> `arabic_premodern`
<-> Digital Syriac Corpus <-> `latin_medieval` <-> `sanskrit_ayurveda` <-> any `custom_*` collection) via
three complementary signals:
  1. Exact Classical / Eurasian Equivalence (Greco-Arabic-Latin + Silk-Road / Indian-Ocean Sanskrit bridges)
  2. Universal Eurasian Consonant-Skeleton Alignment (discovers UNKNOWN / uncataloged loanwords across scripts!)
  3. Cross-Lingual Recipe-Guild Anchor Projection (discovers potential NON-COGNATE translations / calques
     that share the same co-occurring anchor ingredients across cultures!)

Also places every linked substance on a unified BCE/CE timeline to identify the First Mention by Culture
and trace cross-cultural propagation (Sanskrit -> Greek -> Syriac -> Classical Arabic -> Cairo Genizah ->
Cookbooks -> Latin -> Custom Collections).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import defaultdict
from typing import Any

from rediscover.core.store import RediscoverStore
from rediscover.domains.arabic_premodern.rasm import normalize_arabic, romanize_arabic
from rediscover.domains.classical_etymons import lookup_classical_etymons
from rediscover.domains.greek_ancient.normalizer import normalize_greek, romanize_greek
from rediscover.domains.latin_medieval.normalizer import normalize_latin, to_latin_phonetic_key
from rediscover.domains.sanskrit_ayurveda.normalizer import normalize_sanskrit, to_sanskrit_phonetic_key
from rediscover.domains.syriac.corpus import SyriacEtymonIndex


def hijri_to_ce(date_ah: int | None) -> int | None:
    """Convert a Hijri year (AH) into approximate Common Era year (CE)."""
    if date_ah is None or date_ah <= 0:
        return None
    return int(round(622 + date_ah * 0.9702))


def format_year_ce(year: int | None) -> str:
    if year is None:
        return "undated"
    if year < 0:
        return f"{abs(year)} BCE"
    return f"{year} CE"


# Common Greek inflectional noun/adjective endings stripped lightly for cross-lingual loanword matching
GREEK_ENDING_RE = re.compile(r"(?:ion|ios|iou|iois|iwn|on|os|ou|ois|es|as|is|in|an|en|wn|oi|ai|a|e)$")
# Matching Arabic transliterations of Greek suffixes (-ion/-on -> -yūn/-ūn/-īn; -os/-is -> -ūs/-īs)
ARABIC_GREEK_LOAN_SUFFIX_RE = re.compile(r"(?:يون|ون|ين|وس|يس)$")
# Common Latin declensional endings stripped lightly for cross-lingual loanword matching
LATIN_ENDING_RE = re.compile(r"(?:orum|arum|ibus|ium|ius|ior|ea|ia|um|us|is|es|ae|am|em|as|os|a|e|i|o)$")
# Common IAST Sanskrit nominal endings stripped lightly for cross-lingual consonant-skeleton alignment
SANSKRIT_ENDING_RE = re.compile(r"(?:asya|ebhyah|anam|ena|ani|am|as|ah|a|i|u)$")

# Curated Eurasian Silk-Road & Indian-Ocean Sanskrit <-> Arabic <-> Greek <-> Latin pharmacological/mineral bridges.
# Tuple: (sanskrit_forms, arabic_forms_or_rom, greek_hints, latin_hints, english_meaning)
EURASIAN_SANSKRIT_BRIDGES: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], str], ...] = (
    (("kuṣṭha", "kustha"), ("قسط", "qusṭ", "qust", "qst"), ("κόστος", "kostos"), ("costus", "costum"), "costus root (Saussurea costus)"),
    (("śarkarā", "sarkara"), ("سكر", "sukkar", "skr"), ("σάκχαρον", "sakcharon"), ("saccharum", "zuccarum"), "cane sugar"),
    (("pippalī", "pippala", "pippali"), ("فلفل", "دارفلفل", "fulful", "dārfulful", "flfl"), ("πέπερι", "peperi"), ("piper", "piperis"), "long pepper / pepper (Piper longum)"),
    (("marica", "marīca"), ("فلفل", "fulful"), ("πέπερι",), ("piper",), "black pepper (Piper nigrum)"),
    (("śṛṅgavera", "śuṇṭhī", "sunthi"), ("زنجبيل", "zanjabīl", "zanjabil", "znjbl"), ("ζιγγίβερις", "zingiberis"), ("zingiber", "zingiberis"), "ginger (Zingiber officinale)"),
    (("karpūra", "karpura"), ("كافور", "kāfūr", "kafur", "kfr"), ("καφουρά", "kaphoura"), ("camphora", "caphura"), "camphor (Cinnamomum camphora)"),
    (("candana",), ("صندل", "ṣandal", "sandal", "sndl"), ("σάνταλον", "santalon"), ("santalum", "sandalum"), "sandalwood (Santalum album)"),
    (("triphalā", "triphala"), ("اطريفل", "إطريفل", "اطريفال", "iṭrīfal", "itrifal"), (), ("tryphera",), "triphala (three-myrobalan compound)"),
    (("harītakī", "haritaki", "pathyā", "abhayā"), ("هليلج", "إهليلج", "اهليلج", "halīlaj", "halilaj"), ("μυροβάλανος",), ("myrobalanum", "mirabolani"), "chebulic myrobalan (Terminalia chebula)"),
    (("āmalakī", "amalaki", "āmalaka", "dhātrī"), ("املج", "أملج", "amlaj"), (), ("emblica",), "emblic myrobalan / amla (Phyllanthus emblica)"),
    (("vibhītaka", "bibhītaka", "vibhitaka", "akṣa"), ("بليلج", "balīlaj", "balilaj"), (), ("bellerica",), "belleric myrobalan (Terminalia bellirica)"),
    (("tuttha", "tutthaka"), ("توتيا", "توتياء", "tūtiyā", "tutiya"), (), ("tutia", "tuthia"), "tutty / copper or zinc sulfate mineral"),
    (("nīla", "nīlī", "nīlinī", "nila"), ("نيلج", "نيل", "nīlaj", "nilaj"), ("ἰνδικόν", "indikon"), ("indicum",), "indigo dye/plant (Indigofera tinctoria)"),
    (("tāmbūla", "tambula"), ("تنبول", "تانبول", "tanbūl", "tanbul"), (), ("tambol",), "betel leaf (Piper betle)"),
    (("elā", "sūkṣmailā", "ela"), ("قاقلة", "هال", "هيل", "qāqulla", "hal"), ("καρδάμωμον", "kardamomon"), ("cardamomum",), "cardamom (Elettaria cardamomum)"),
    (("kuṅkuma", "kunkuma"), ("كركم", "زعفران", "kurkum", "zaʿfarān"), ("κρόκος", "krokos"), ("crocus", "curcuma"), "saffron / crocus / curcuma"),
    (("haridrā", "haridra", "niśā", "rajanī"), ("كركم", "عروق", "kurkum"), (), ("curcuma",), "turmeric (Curcuma longa)"),
    (("nārikela", "narikela"), ("نارجيل", "nārjīl", "narjil"), (), ("nux indica",), "coconut (Cocos nucifera)"),
    (("nāraṅga", "naranga"), ("نارنج", "nāranj", "naranj"), (), ("arangia", "aurantium"), "bitter orange (Citrus aurantium)"),
    (("kakkola", "kaṅkola", "kankola"), ("قاقلة", "كبابة", "qāqulla", "kabāba"), (), ("cubeba",), "cubeb / aromatic berry"),
    (("hiṅgu", "hingu"), ("حلتيت", "انجدان", "ḥiltīt", "hiltit"), ("σίλφιον", "silphion"), ("asafoetida", "laserpitium"), "asafoetida resin (Ferula assa-foetida)"),
    (("guggulu", "guggula"), ("مقل", "muql"), ("βδέλλιον", "bdellion"), ("bdellium",), "bdellium / guggul gum-resin (Commiphora)"),
    (("aguru", "agaru"), ("عود", "العود", "ʿūd", "oud"), ("ἀγάλοχον", "agalochon"), ("agalochum", "lignum aloes"), "agarwood / aloeswood (Aquilaria)"),
    (("lavaṅga", "lavanga"), ("قرنفل", "qaranful"), ("καρυόφυλλον",), ("caryophyllum", "gariofilum"), "clove (Syzygium aromaticum)"),
    (("jātīphala", "jatiphala"), ("جوزبوا", "جوز بوا", "jawz buwwā"), (), ("nux muscata",), "nutmeg (Myristica fragrans)"),
    (("vacā", "vaca"), ("وج", "wajj"), ("ἄκορον", "akoron"), ("acorum", "calamus"), "sweet flag (Acorus calamus)"),
    (("bhaṅga", "bhanga", "vijayā"), ("بنج", "قنب", "banj", "qinnab"), ("κάνναβις", "kannabis"), ("cannabis",), "hemp / cannabis / henbane"),
    (("śilājatu", "silajatu", "śilājita"), ("مومياء", "موميا", "mūmiyā"), (), ("mumia",), "shilajit / mineral pitch (bitumen)"),
    (("gandhaka",), ("كبريت", "kibrīt"), ("θεῖον", "theion"), ("sulphur", "sulfur"), "sulfur"),
    (("pārada", "rasa"), ("زئبق", "ziʾbaq"), ("ὑδράργυρος", "hydrargyros"), ("hydrargyrum", "argentum vivum"), "mercury / quicksilver"),
    (("manaḥśilā", "manahsila"), ("زرنيخ احمر", "رهج", "rahj"), ("σανδαράχη", "sandarache"), ("sandaraca",), "realgar (red arsenic sulfide)"),
    (("haritāla", "haritala"), ("زرنيخ", "zirnīkh", "zarnikh"), ("ἀρσενικόν", "arsenikon"), ("auripigmentum", "arsenicum"), "orpiment (yellow arsenic sulfide)"),
    (("viḍaṅga", "vidanga"), ("برنج", "بيرنج", "bīranj", "biranj"), (), (), "embelia / false black pepper (Embelia ribes)"),
    (("khadira",), ("كات", "قاقيا", "kāt"), ("ἀκακία", "akakia"), ("acacia",), "catechu / acacia heartwood (Senegalia catechu)"),
    (("mañjiṣṭhā", "manjistha"), ("فوة", "fuwwa"), ("ἐρυθρόδανον",), ("rubia",), "Indian madder dye root (Rubia cordifolia)"),
    (("yaṣṭimadhu", "madhuka", "yaṣṭī"), ("سوس", "عرق سوس", "sūs"), ("γλυκύρριζα", "glykyrrhiza"), ("glycyrrhiza", "liquiritia"), "licorice root (Glycyrrhiza glabra)"),
    (("mustaka", "musta", "mustā"), ("سعد", "suʿd"), ("κύπειρος", "kypeiros"), ("cyperus",), "nut-grass rhizome (Cyperus rotundus)"),
    (("karpāsa", "karpasa"), ("قطن", "قرباص", "quṭn"), ("κάρπασος", "karpasos"), ("carbasus",), "cotton (Gossypium)"),
    (("patra", "tejapatra"), ("ساذج", "sādhaj"), ("μαλάβαθρον", "malabathron"), ("malabathrum",), "Indian bay leaf / malabathrum (Cinnamomum tamala)"),
    (("tvak", "dārusitā"), ("دارصيني", "قرفة", "dārṣīnī"), ("κιννάμωμον", "kinnamomon"), ("cinnamomum",), "cinnamon bark"),
)


def universal_consonant_skeleton(
    text: str,
    domain: str = "arabic_premodern",
) -> str:
    """Map Greek, Arabic, Syriac, Latin, Sanskrit, or custom-domain terms into a shared Eurasian consonant skeleton.

    Preserves strong consonantal identity while unifying well-attested historical sound shifts across
    Sanskrit <-> Greek <-> Syriac <-> Arabic <-> Medieval Latin:
      - Labials: p/ph/f/b/bh/v -> P
      - Velars/Uvulars/Palatals: k/kh/ch/c/g/gh/q/j/jh -> K
      - Dentals/Retroflexes: t/th/d/dh/ṭ/ḍ -> T
      - Sibilants: s/sh/ś/ṣ/z/x -> S
      - Liquids/Nasals: r, l, m, n stay distinct
    """
    raw = text or ""
    eff_domain = domain
    # Auto-detect script for generic/custom domains so custom_* collections bridge seamlessly!
    if domain not in {"greek_ancient", "latin_medieval", "arabic_premodern", "sanskrit_ayurveda"}:
        if any("\u0600" <= ch <= "\u06FF" for ch in raw):
            eff_domain = "arabic_premodern"
        elif any("\u0370" <= ch <= "\u03FF" or "\u1F00" <= ch <= "\u1FFF" for ch in raw):
            eff_domain = "greek_ancient"
        elif any(ch in "āīūṛṝḷḹṅñṭḍṇśṣṃḥ" for ch in raw.lower()):
            eff_domain = "sanskrit_ayurveda"

    if eff_domain == "greek_ancient":
        rom = romanize_greek(raw)
        # Peel common Greek declensional suffix when stem remains >= 4 chars
        stripped = GREEK_ENDING_RE.sub("", rom)
        if len(stripped) >= 4:
            rom = stripped
    elif eff_domain == "latin_medieval":
        norm_la = normalize_latin(raw)
        stripped_la = LATIN_ENDING_RE.sub("", norm_la)
        rom = stripped_la if len(stripped_la) >= 4 else norm_la
    elif eff_domain == "arabic_premodern":
        norm = normalize_arabic(raw)
        if norm.startswith("ال") and len(norm) >= 5:
            norm = norm[2:]
        stripped_ar = ARABIC_GREEK_LOAN_SUFFIX_RE.sub("", norm)
        if len(stripped_ar) >= 4:
            norm = stripped_ar
        rom = romanize_arabic(norm)
    elif eff_domain == "sanskrit_ayurveda":
        norm_sa = normalize_sanskrit(raw)
        # Map Sanskrit vocalic r/l and diacritics cleanly to ASCII before suffix stripping
        rom_sa = (
            norm_sa.replace("ṛ", "r").replace("ṝ", "r").replace("ḷ", "l").replace("ḹ", "l")
            .replace("ś", "s").replace("ṣ", "s").replace("ṭ", "t").replace("ḍ", "d")
            .replace("ṇ", "n").replace("ṅ", "n").replace("ñ", "n").replace("ṃ", "m").replace("ḥ", "h")
        )
        rom_sa = unicodedata.normalize("NFKD", rom_sa)
        rom_sa = "".join(ch for ch in rom_sa if not unicodedata.combining(ch))
        stripped_sa = SANSKRIT_ENDING_RE.sub("", rom_sa)
        rom = stripped_sa if len(stripped_sa) >= 4 else rom_sa
    else:
        rom = raw

    s = unicodedata.normalize("NFKD", rom or "").lower()
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z]", "", s)

    # Multi-character digraphs first
    for src, dst in (
        ("ph", "P"),
        ("bh", "P"),
        ("ch", "K"),
        ("kh", "K"),
        ("gh", "K"),
        ("jh", "K"),
        ("th", "T"),
        ("dh", "T"),
        ("sh", "S"),
        ("ps", "PS"),
        ("ks", "KS"),
        ("x", "KS"),
        ("qu", "K"),
    ):
        s = s.replace(src, dst)

    # Single-letter phonetic classes
    trans = {
        "p": "P", "f": "P", "b": "P", "v": "P",
        "k": "K", "c": "K", "q": "K", "g": "K",
        "t": "T", "d": "T",
        "s": "S", "z": "S",
        "r": "R", "l": "L", "m": "M", "n": "N",
        "j": "K",
    }
    out: list[str] = []
    for ch in s:
        mapped = trans.get(ch, ch if ch.isupper() else "")
        if mapped and (not out or out[-1] != mapped):
            out.append(mapped)
    return "".join(out)


def _skeleton_similarity(a: str, b: str) -> float:
    """Fast length-normalized Levenshtein similarity between two consonant skeletons."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if abs(len(a) - len(b)) > 1:
        return 0.0
    # Check 1-edit distance (sub/ins/del)
    if len(a) == len(b):
        diffs = sum(1 for x, y in zip(a, b) if x != y)
        return round(1.0 - diffs / len(a), 3) if diffs <= 1 else 0.0
    short, long = (a, b) if len(a) < len(b) else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return 0.0
            j += 1
    return round(1.0 - 1.0 / len(long), 3)


def _earliest_attestation_for_cluster(
    store: RediscoverStore,
    cluster_id: int,
    domain: str,
) -> dict[str, Any]:
    """Return earliest dated witness + cultural breakdown (source_types) for a cluster."""
    rows = store.conn.execute(
        """
        SELECT d.doc_id, d.title, d.author, d.date_ah, d.date_ce, d.region, d.source_type, COUNT(*) AS hits
        FROM occurrences o
        JOIN documents d ON d.doc_id = o.doc_id
        WHERE o.cluster_id = ?
        GROUP BY d.doc_id
        ORDER BY d.date_ce ASC NULLS LAST, d.doc_id
        """,
        (cluster_id,),
    ).fetchall()

    earliest: dict[str, Any] | None = None
    by_source: dict[str, dict[str, Any]] = {}
    for r in rows:
        raw_date = r["date_ah"]
        ce_year = r["date_ce"]
        if ce_year is None and raw_date is not None:
            ce_year = hijri_to_ce(raw_date) if domain == "arabic_premodern" else raw_date
        st = r["source_type"] or domain
        rec = {
            "doc_id": r["doc_id"],
            "title": r["title"] or r["doc_id"],
            "author": r["author"] or "",
            "raw_date": raw_date,
            "year_ce": ce_year,
            "year_label": format_year_ce(ce_year),
            "region": r["region"] or "",
            "source_type": st,
            "hits": int(r["hits"]),
        }
        if earliest is None or (ce_year is not None and (earliest["year_ce"] is None or ce_year < earliest["year_ce"])):
            earliest = rec
        prev = by_source.get(st)
        if prev is None or (ce_year is not None and (prev["year_ce"] is None or ce_year < prev["year_ce"])):
            by_source[st] = rec

    return {
        "earliest": earliest,
        "by_source": by_source,
        "witness_count": len(rows),
    }


GLOSS_STOPWORDS = {
    "with", "from", "used", "plant", "plants", "root", "roots", "seed", "seeds", "juice", "resin",
    "form", "kind", "type", "species", "medicinal", "genus", "common", "various", "which", "that",
    "this", "into", "other", "something", "made", "make", "having", "being", "also", "especially",
    "alternative", "spelling", "inflection", "singular", "plural", "genitive", "dative", "accusative",
    "ablative", "nominative", "vocative", "masculine", "feminine", "neuter", "present", "perfect",
    "active", "passive", "person", "second", "third", "first", "infinitive", "participle", "tree",
    "trees", "herb", "herbs", "leaf", "leaves", "drug", "remedy", "compound", "substance", "black",
    "white", "small", "large", "great", "wild", "greek", "latin", "arabic", "persian", "syriac",
    "physician", "author", "name", "person", "place", "city", "word", "thing", "part", "parts",
    "juice", "salve", "ointment", "powder", "sweet", "bitter", "horned", "native", "kind", "sort",
}


def _gloss_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]{4,}", (text or "").lower()) if t not in GLOSS_STOPWORDS}


def _gloss_head_tokens(text: str, n: int = 3) -> list[str]:
    """Head NOUNS of a gloss: the last content word of each '/'- or ','-separated phrase before any
    parenthesis (English noun phrases are head-final: 'stone pine' -> pine, 'sweet marjoram' -> marjoram)."""
    head = re.split(r"[(;:]", (text or "").lower(), maxsplit=1)[0]
    out: list[str] = []
    for phrase in re.split(r"[/,]| or ", head):
        toks = [t for t in re.findall(r"[a-z]{4,}", phrase) if t not in GLOSS_STOPWORDS]
        if toks and toks[-1] not in out and toks[-1] not in PIVOT_GENERIC_HEADS:
            out.append(toks[-1])
    return out[:n]


# Head nouns too generic or botanically ambiguous to pivot a non-cognate translation on
# ("basilic VEIN" -> vena, "black CUMIN" [Nigella] != true cumin [Cuminum], "horned POPPY" [Glaucium] != Papaver,
# "pine TAR/pitch" [pissa] != pine nut/tree [pineis], "rock PARSLEY" [petroselinon] != celery [apium])
PIVOT_GENERIC_HEADS = {
    "vein", "veins", "bark", "swelling", "stone", "stones", "water", "wine", "honey", "milk", "salt",
    "bone", "bones", "blood", "flesh", "skin", "fruit", "flower", "flowers", "body", "head", "disease",
    "pain", "fever", "food", "meat", "earth", "fire", "metal", "gum", "pitch", "sap", "wood", "grain",
    "pine", "poppy", "cumin", "parsley", "celery", "mint", "reed", "moss", "lily", "rose", "plum", "pear",
}

# Botanically distinct taxa/substances (matched by prefix) that share a loose English word
# and must NEVER be conflated
_BOTANICAL_VETO_PREFIX_PAIRS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("nigell", "melanthi"), ("cumin", "cymin")),
    (("glauci", "horned"), ("papaver", "opium", "somnifer")),
    (("pitch", "tar", "piss", "bitumen"), ("pine", "strobil", "cone")),
    (("petroselin",), ("apiu", "apio", "apium", "celer", "smallag")),
)


def _has_any_prefix(words: set[str], prefixes: tuple[str, ...]) -> bool:
    return any(w.startswith(p) for w in words for p in prefixes)


def gloss_compatible(meaning_a: str, meaning_b: str) -> bool:
    """Semantic & botanical sanity check between two English glosses (True when either side is unknown).

    Prevents phonetic look-alikes with incompatible dictionary meanings (e.g. Greek `kardamomon`
    'cardamom' vs. Latin `certaminibus` 'contests') AND botanically distinct taxa sharing a loose
    English word (e.g. Nigella 'black cumin' vs. true Cuminum, Glaucium vs. Papaver) from linking.
    """
    low_a = (meaning_a or "").lower()
    low_b = (meaning_b or "").lower()
    words_a = set(re.findall(r"[a-z]{3,}", low_a))
    words_b = set(re.findall(r"[a-z]{3,}", low_b))
    for group_x, group_y in _BOTANICAL_VETO_PREFIX_PAIRS:
        if (_has_any_prefix(words_a, group_x) and _has_any_prefix(words_b, group_y)) or (
            _has_any_prefix(words_b, group_x) and _has_any_prefix(words_a, group_y)
        ):
            return False
    ta, tb = _gloss_tokens(meaning_a), _gloss_tokens(meaning_b)
    if not ta or not tb:
        return True
    for x in ta:
        for y in tb:
            if x == y or (len(x) >= 5 and len(y) >= 5 and x[:5] == y[:5]):
                return True
    return False


def _cluster_meaning(c: dict[str, Any]) -> str:
    return (c.get("english_gloss") or c.get("dict_gloss") or "").strip()


def _load_domain_clusters_light(
    store: RediscoverStore,
    domain: str,
    limit: int = 3500,
) -> list[dict[str, Any]]:
    rows = store.conn.execute(
        """
        SELECT c.cluster_id, c.canonical_form, c.variant_key, c.doc_count, c.total_occurrences,
               c.dict_status, c.dict_meta_json, d.english_gloss, d.transliteration, d.category
        FROM clusters c
        LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
        WHERE c.domain = ? AND c.near_known_flag = 0
        ORDER BY c.doc_count DESC, c.total_occurrences DESC
        LIMIT ?
        """,
        (domain, limit),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        rom = r["transliteration"] or store._romanize_for_domain(domain, r["canonical_form"])
        skel = universal_consonant_skeleton(r["canonical_form"], domain=domain)
        try:
            dict_gloss = (json.loads(r["dict_meta_json"] or "{}") or {}).get("wiktionary_gloss", "") or ""
        except (ValueError, TypeError):
            dict_gloss = ""
        out.append(
            {
                "cluster_id": int(r["cluster_id"]),
                "domain": domain,
                "canonical_form": r["canonical_form"],
                "romanized": rom,
                "variant_key": r["variant_key"],
                "doc_count": int(r["doc_count"]),
                "total_occurrences": int(r["total_occurrences"]),
                "dict_status": r["dict_status"] or "unchecked",
                "english_gloss": r["english_gloss"] or "",
                "dict_gloss": dict_gloss,
                "category": r["category"] or "",
                "skeleton": skel,
            }
        )
    return out


def compute_cross_lingual_bridges(
    store: RediscoverStore,
    syriac_index: SyriacEtymonIndex | None = None,
    limit_cognates: int = 60,
    limit_guild_candidates: int = 30,
) -> dict[str, Any]:
    """Discover N-way links across Greek <-> Syriac <-> Arabic/Genizah <-> Live Latin <-> Live Sanskrit <-> Custom domains."""
    ar_clusters = _load_domain_clusters_light(store, "arabic_premodern", limit=3500)
    gr_clusters = _load_domain_clusters_light(store, "greek_ancient", limit=4500)
    la_clusters = _load_domain_clusters_light(store, "latin_medieval", limit=5000)
    sa_clusters = _load_domain_clusters_light(store, "sanskrit_ayurveda", limit=4500)

    # Also detect any active custom_* collections for N-way bridging
    custom_domains = [
        str(r[0])
        for r in store.conn.execute(
            "SELECT DISTINCT domain FROM documents WHERE domain LIKE 'custom_%' ORDER BY domain"
        ).fetchall()
    ]

    if not ar_clusters or not gr_clusters:
        return {
            "arabic_clusters_scanned": len(ar_clusters),
            "greek_clusters_scanned": len(gr_clusters),
            "latin_clusters_scanned": len(la_clusters),
            "sanskrit_clusters_scanned": len(sa_clusters),
            "custom_domains_scanned": custom_domains,
            "anchor_pair_count": 0,
            "latin_anchor_pair_count": 0,
            "sanskrit_anchor_pair_count": 0,
            "cognate_bridge_count": 0,
            "trilingual_bridge_count": 0,
            "quadrilingual_bridge_count": 0,
            "sanskrit_linked_count": 0,
            "nway_bridge_count": 0,
            "cognate_bridges": [],
            "nway_bridges": [],
            "unknown_translation_candidates": [],
            "unknown_latin_candidates": [],
            "unknown_sanskrit_candidates": [],
            "first_mention_summary": {},
        }

    # Index Greek clusters by normalized form AND universal consonant skeleton
    gr_by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gr_by_skel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for gc in gr_clusters:
        gn = normalize_greek(gc["canonical_form"])
        if gn:
            gr_by_norm[gn].append(gc)
        if len(gc["skeleton"]) >= 4:
            gr_by_skel[gc["skeleton"]].append(gc)

    # Index Live Latin clusters by normalized form, medieval phonetic key, AND universal consonant skeleton
    la_by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    la_by_pkey: dict[str, list[dict[str, Any]]] = defaultdict(list)
    la_by_skel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lc in la_clusters:
        ln = normalize_latin(lc["canonical_form"])
        if ln:
            la_by_norm[ln].append(lc)
        pk = to_latin_phonetic_key(lc["canonical_form"])
        if pk:
            la_by_pkey[pk].append(lc)
        if len(lc["skeleton"]) >= 4:
            la_by_skel[lc["skeleton"]].append(lc)

    # Index Live Sanskrit clusters by normalized IAST, Prakrit/MS phonetic key, universal skeleton & gloss heads
    sa_by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sa_by_pkey: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sa_by_skel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sa_by_gloss_token: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sc in sa_clusters:
        sn = normalize_sanskrit(sc["canonical_form"])
        if sn:
            sa_by_norm[sn].append(sc)
        spk = to_sanskrit_phonetic_key(sc["canonical_form"])
        if spk:
            sa_by_pkey[spk].append(sc)
        if len(sc["skeleton"]) >= 4:
            sa_by_skel[sc["skeleton"]].append(sc)
        if sc["doc_count"] >= 2:
            for t in _gloss_head_tokens(_cluster_meaning(sc)):
                sa_by_gloss_token[t].append(sc)

    def _find_sanskrit_cluster_by_hints(hints: tuple[str, ...]) -> dict[str, Any] | None:
        for h in hints:
            sn = normalize_sanskrit(h)
            if sn in sa_by_norm:
                return sa_by_norm[sn][0]
            spk = to_sanskrit_phonetic_key(h)
            if spk and spk in sa_by_pkey:
                return sa_by_pkey[spk][0]
        return None

    def _match_live_sanskrit(
        meaning: str,
        gr_skel: str,
        ar_skel: str,
        ar_form: str = "",
        ar_rom: str = "",
        gr_form: str = "",
        la_form: str = "",
    ) -> tuple[dict[str, Any] | None, str]:
        """Match a Greco-Arabic(-Latin) bridge against live `sanskrit_ayurveda` clusters."""
        if not sa_clusters:
            return None, ""
        ar_norm = normalize_arabic(ar_form) if ar_form else ""
        ar_rom_low = (ar_rom or "").lower()
        gr_norm = normalize_greek(gr_form) if gr_form else ""
        la_norm = normalize_latin(la_form) if la_form else ""
        # 1. Curated Eurasian Silk-Road Sanskrit bridge lookup
        for sa_hints, ar_hints, gr_hints, la_hints, _eng in EURASIAN_SANSKRIT_BRIDGES:
            hit = False
            for ah in ar_hints:
                an = normalize_arabic(ah) if any("\u0600" <= ch <= "\u06FF" for ch in ah) else ""
                if (an and ar_norm and (an == ar_norm or ar_norm.lstrip("ال") == an)) or (
                    not an and ar_rom_low and ah.lower() == ar_rom_low
                ):
                    hit = True
                    break
            if not hit and gr_norm:
                for gh in gr_hints:
                    gn = normalize_greek(gh)
                    if gn and (gn == gr_norm or (len(gn) >= 5 and gr_norm.startswith(gn[:5]))):
                        hit = True
                        break
            if not hit and la_norm:
                for lh in la_hints:
                    ln = normalize_latin(lh)
                    if ln and (ln == la_norm or (len(ln) >= 5 and la_norm.startswith(ln[:5]))):
                        hit = True
                        break
            if hit:
                cand = _find_sanskrit_cluster_by_hints(sa_hints)
                if cand is not None:
                    return cand, "known_eurasian_bridge"
        # 2. Universal Eurasian consonant-skeleton match (>= 5 consonants + gloss_compatible)
        for sk in (gr_skel, ar_skel):
            if len(sk) >= 5 and sk in sa_by_skel:
                for cand in sa_by_skel[sk]:
                    if gloss_compatible(meaning, _cluster_meaning(cand)):
                        return cand, "skeleton"
        # 3. English-gloss head-noun pivot (with semantic & botanical veto)
        mhead = _gloss_head_tokens(meaning)
        if mhead:
            best, best_score = None, 0
            for t in mhead:
                for cand in sa_by_gloss_token.get(t, []):
                    cgloss = _cluster_meaning(cand)
                    if not cgloss or not gloss_compatible(meaning, f"{cand.get('canonical_form', '')} {cgloss}"):
                        continue
                    chead = _gloss_head_tokens(cgloss)
                    if t not in chead:
                        continue
                    score = len(set(mhead) & set(chead)) * 10 + min(cand["doc_count"], 9)
                    if score > best_score:
                        best, best_score = cand, score
            if best is not None:
                return best, "english_pivot"
        return None, ""

    LATIN_GENERIC_HINT_WORDS = {
        "vena", "aqua", "oleum", "herba", "pulvis", "radix", "semen", "cortex",
        "flos", "folia", "succus", "succum", "lapis", "sal", "terra", "vinum",
        "mel", "acetum", "unguentum", "emplastrum", "syrupus", "pillulae",
    }

    # English-gloss pivot index (head content words of official Latin dictionary glosses)
    la_by_gloss_token: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lc in la_clusters:
        if lc["doc_count"] >= 2:
            for t in _gloss_head_tokens(lc.get("dict_gloss", "")):
                la_by_gloss_token[t].append(lc)

    def _match_live_latin(
        latin_hint: str, gr_skel: str, ar_skel: str, meaning: str = ""
    ) -> tuple[dict[str, Any] | None, str]:
        """Return (latin_cluster, match_kind). Exact/phonetic hint matches are trusted; looser
        stem/skeleton fallbacks must pass an English-gloss semantic sanity check."""
        if not la_clusters:
            return None, ""
        # 1. Exact, medieval phonetic-key, or prefix stem match on known Latin etymon hint
        if latin_hint:
            for ltok in re.split(r"[/,\s()]+", latin_hint):
                ln = normalize_latin(ltok)
                if len(ln) < 4 or ln in LATIN_GENERIC_HINT_WORDS:
                    continue
                if ln in la_by_norm:
                    return la_by_norm[ln][0], "exact_hint"
                lpk = to_latin_phonetic_key(ln)
                if lpk and lpk in la_by_pkey:
                    return la_by_pkey[lpk][0], "phonetic_hint"
                stem = LATIN_ENDING_RE.sub("", ln)
                if len(stem) >= 5:
                    for k_ln, lst in la_by_norm.items():
                        if k_ln.startswith(stem) and gloss_compatible(meaning, _cluster_meaning(lst[0])):
                            return lst[0], "stem_hint"
                    stem_pk = to_latin_phonetic_key(stem)
                    if stem_pk and len(stem_pk) >= 5:
                        for k_pk, lst in la_by_pkey.items():
                            if k_pk.startswith(stem_pk) and gloss_compatible(meaning, _cluster_meaning(lst[0])):
                                return lst[0], "stem_hint"
        # 2. Universal consonant-skeleton match (>= 5 consonants) + semantic sanity check
        for sk in (gr_skel, ar_skel):
            if len(sk) >= 5 and sk in la_by_skel:
                for cand in la_by_skel[sk]:
                    if gloss_compatible(meaning, _cluster_meaning(cand)):
                        return cand, "skeleton"
        # 3. English-gloss pivot: non-cognate Latin translation whose official dictionary gloss
        #    shares its HEAD content word with the known meaning (e.g. 'pepper' -> piper)
        mhead = _gloss_head_tokens(meaning)
        if mhead:
            best, best_score = None, 0
            for t in mhead:
                for cand in la_by_gloss_token.get(t, []):
                    cgloss = cand.get("dict_gloss", "")
                    if not gloss_compatible(meaning, f"{cand.get('canonical_form', '')} {cgloss}"):
                        continue
                    chead = _gloss_head_tokens(cgloss)
                    if t not in chead:
                        continue
                    score = len(set(mhead) & set(chead)) * 10 + min(cand["doc_count"], 9)
                    if score > best_score:
                        best, best_score = cand, score
            if best is not None:
                return best, "english_pivot"
        return None, ""

    # 1. Discover Known + Newly Discovered Loanword Cognate Pairs (Arabic <-> Greek)
    cognate_pairs: list[dict[str, Any]] = []
    seen_pair: set[tuple[int, int]] = set()
    anchor_ar_to_gr: dict[int, int] = {}

    for ac in ar_clusters:
        acid = ac["cluster_id"]
        # 1a. Known Greco-Arabic classical etymon match against ACTUAL ingested Greek clusters!
        etymons = lookup_classical_etymons([ac["canonical_form"]], romanized=ac["romanized"], max_results=2)
        matched_known = False
        for et in etymons:
            for gtok in re.split(r"[/,\s()]+", et["greek"]):
                gn = normalize_greek(gtok)
                g_cands = gr_by_norm.get(gn, [])
                if not g_cands and len(gn) >= 5:
                    # Also check inflected Greek forms starting with same 5-char stem (e.g., ἀγαρικοῦ / ἀγαρικόν)
                    stem = gn[: max(5, len(gn) - 2)]
                    for k_gn, lst in gr_by_norm.items():
                        if k_gn.startswith(stem):
                            g_cands = lst
                            break
                if g_cands:
                    gc = g_cands[0]
                    pair_key = (acid, gc["cluster_id"])
                    if pair_key not in seen_pair:
                        seen_pair.add(pair_key)
                        anchor_ar_to_gr.setdefault(acid, gc["cluster_id"])
                        cognate_pairs.append(
                            {
                                "arabic": ac,
                                "greek": gc,
                                "match_kind": "known_greco_arabic_bridge",
                                "similarity": 1.0,
                                "latin_medieval": et.get("latin", ""),
                                "known_meaning": et.get("english", ""),
                                "is_unknown_discovery": False,
                            }
                        )
                        matched_known = True
                        break
            if matched_known:
                break

        # 1b. Pure Phonetic Consonant-Skeleton Discovery (finds UNCATALOGED / UNKNOWN loanwords!)
        if not matched_known and len(ac["skeleton"]) >= 5:
            sk = ac["skeleton"]
            g_hits = [g for g in gr_by_skel.get(sk, []) if gloss_compatible(_cluster_meaning(ac), _cluster_meaning(g))]
            if g_hits:
                gc = g_hits[0]
                # Require consonant length >= 5 to avoid short coincidental matches
                pair_key = (acid, gc["cluster_id"])
                if pair_key not in seen_pair:
                    seen_pair.add(pair_key)
                    anchor_ar_to_gr.setdefault(acid, gc["cluster_id"])
                    cognate_pairs.append(
                        {
                            "arabic": ac,
                            "greek": gc,
                            "match_kind": "discovered_phonetic_loanword",
                            "similarity": 0.95,
                            "latin_medieval": "",
                            "known_meaning": ac.get("english_gloss") or "",
                            "is_unknown_discovery": True,
                        }
                    )

    # Sort cognate bridges: known high-doc bridges + novel uncataloged phonetic discoveries!
    cognate_pairs.sort(
        key=lambda p: (
            0 if p["match_kind"] == "known_greco_arabic_bridge" else 1,
            -(p["arabic"]["doc_count"] + p["greek"]["doc_count"]),
        )
    )

    # Enrich top cognate bridges with Syriac cognates + LIVE Latin + LIVE Sanskrit witnesses + Unified CE/BCE Timeline!
    enriched_bridges: list[dict[str, Any]] = []
    first_culture_counts: dict[str, int] = defaultdict(int)
    anchor_ar_to_la: dict[int, int] = {}
    anchor_ar_to_sa: dict[int, int] = {}
    trilingual_count = 0
    quadrilingual_count = 0
    sanskrit_linked_count = 0
    seen_ar_sa_pairs: set[tuple[int, int]] = set()

    for p in cognate_pairs[:limit_cognates]:
        ac = p["arabic"]
        gc = p["greek"]
        gr_time = _earliest_attestation_for_cluster(store, gc["cluster_id"], "greek_ancient")
        ar_time = _earliest_attestation_for_cluster(store, ac["cluster_id"], "arabic_premodern")
        syr_hits = (
            syriac_index.lookup_arabic_cognates([ac["canonical_form"]], max_results=2)
            if syriac_index
            else []
        )
        lc, latin_match_kind = _match_live_latin(
            p["latin_medieval"], gc["skeleton"], ac["skeleton"], p["known_meaning"] or _cluster_meaning(ac)
        )
        la_time = (
            _earliest_attestation_for_cluster(store, lc["cluster_id"], "latin_medieval")
            if lc
            else None
        )
        if lc:
            trilingual_count += 1
            anchor_ar_to_la.setdefault(ac["cluster_id"], lc["cluster_id"])

        sc, sanskrit_match_kind = _match_live_sanskrit(
            p["known_meaning"] or _cluster_meaning(ac),
            gc["skeleton"],
            ac["skeleton"],
            ar_form=ac["canonical_form"],
            ar_rom=ac["romanized"],
            gr_form=gc["canonical_form"],
            la_form=(lc["canonical_form"] if lc else p["latin_medieval"]),
        )
        sa_time = (
            _earliest_attestation_for_cluster(store, sc["cluster_id"], "sanskrit_ayurveda")
            if sc
            else None
        )
        if sc:
            sanskrit_linked_count += 1
            anchor_ar_to_sa.setdefault(ac["cluster_id"], sc["cluster_id"])
            seen_ar_sa_pairs.add((ac["cluster_id"], sc["cluster_id"]))
            if lc:
                quadrilingual_count += 1

        # Build unified chronological propagation chain (BCE -> CE)
        timeline: list[dict[str, Any]] = []
        added_greek_stop = False
        for st_key, st_label in (
            ("first1kgreek", "Ancient Greek"),
            ("cookbook_dietetics", "Greek Dietetics / Regimen"),
            ("greek_papyrus", "Greco-Egyptian Papyrus"),
            ("byzantine_greek", "Late Antique / Byzantine Greek"),
        ):
            rec = gr_time["by_source"].get(st_key)
            if rec:
                added_greek_stop = True
                timeline.append(
                    {
                        "culture": st_label,
                        "language": "Greek",
                        "form": gc["canonical_form"],
                        "romanized": gc["romanized"],
                        "year_ce": rec["year_ce"],
                        "year_label": rec["year_label"],
                        "witness": rec["doc_id"],
                        "region": rec["region"] or ("Egypt" if st_key == "greek_papyrus" else "Eastern Mediterranean"),
                    }
                )
        if not added_greek_stop and gr_time["earliest"]:
            ge = gr_time["earliest"]
            culture_lbl = "Greco-Egyptian Papyrus" if ge["source_type"] == "greek_papyrus" else "Ancient Greek"
            timeline.append(
                {
                    "culture": culture_lbl,
                    "language": "Greek",
                    "form": gc["canonical_form"],
                    "romanized": gc["romanized"],
                    "year_ce": ge["year_ce"],
                    "year_label": ge["year_label"],
                    "witness": ge["doc_id"],
                    "region": ge["region"] or "Eastern Mediterranean",
                }
            )
        if syr_hits:
            sh = syr_hits[0]
            timeline.append(
                {
                    "culture": "Late Antique Syriac",
                    "language": "Syriac",
                    "form": sh["syriac"],
                    "romanized": sh["romanized"],
                    "year_ce": 550,  # Approx Late Antique Syriac transmission stratum (4th-9th c.)
                    "year_label": "≈ 4th–9th c. CE (est.)", "is_estimate": True, "estimate_basis": "Syriac corpus consonant-skeleton cognate; Syriac witness not individually dated",
                    "witness": (sh.get("docs") or ["Digital Syriac Corpus"])[0][:70],
                    "region": "Syria / Mesopotamia",
                }
            )
        for st_key, st_label, lang_lbl in (
            ("openiti", "Classical Arabic Medicine", "Arabic"),
            ("cookbook_dietetics", "Arabic Cookbooks & Dietetics", "Arabic"),
            ("genizah_pgp", "Cairo Genizah (Judaeo-Arabic)", "Judaeo-Arabic"),
            ("ocr", "Wellcome Arabic MS (OCR)", "Arabic"),
        ):
            rec = ar_time["by_source"].get(st_key)
            if rec:
                timeline.append(
                    {
                        "culture": st_label,
                        "language": lang_lbl,
                        "form": ac["canonical_form"],
                        "romanized": ac["romanized"],
                        "year_ce": rec["year_ce"],
                        "year_label": rec["year_label"],
                        "witness": rec["doc_id"],
                        "region": rec["region"] or ("Egypt" if st_key == "genizah_pgp" else ""),
                    }
                )
        if lc and la_time:
            added_live_latin = False
            for st_key, st_label in (
                ("latin_classical", "Classical Roman Medicine/Botany"),
                ("cookbook_dietetics", "Roman/Frankish Cookery (Latin)"),
                ("medieval_latin", "Late Antique / Medieval Latin"),
                ("medieval_herbal", "Medieval Monastic Herbal (Latin)"),
            ):
                rec = la_time["by_source"].get(st_key)
                if rec:
                    added_live_latin = True
                    timeline.append(
                        {
                            "culture": st_label,
                            "language": "Latin",
                            "form": lc["canonical_form"],
                            "romanized": lc["romanized"],
                            "year_ce": rec["year_ce"],
                            "year_label": rec["year_label"],
                            "witness": rec["doc_id"],
                            "region": rec["region"] or "Western Europe",
                        }
                    )
            if not added_live_latin and la_time["earliest"]:
                le = la_time["earliest"]
                timeline.append(
                    {
                        "culture": "Latin Medical Tradition",
                        "language": "Latin",
                        "form": lc["canonical_form"],
                        "romanized": lc["romanized"],
                        "year_ce": le["year_ce"],
                        "year_label": le["year_label"],
                        "witness": le["doc_id"],
                        "region": le["region"] or "Western Europe",
                    }
                )
        elif p["latin_medieval"]:
            timeline.append(
                {
                    "culture": "Medieval Latin (Salerno/Toledo)",
                    "language": "Latin",
                    "form": p["latin_medieval"],
                    "romanized": p["latin_medieval"],
                    "year_ce": 1150,
                    "year_label": "≈ 12th c. CE (est.)",
                    "witness": "Circa Instans / Antidotarium tradition (reference lexicon, not an ingested witness)",
                    "region": "Western Europe / Salerno",
                    "is_estimate": True,
                    "estimate_basis": "Reference etymon from curated Greco-Arabic-Latin lexicon; no dated Latin witness ingested",
                }
            )

        if sc and sa_time:
            added_live_sa = False
            for st_key, st_label in (
                ("dcs_ayurveda", "Sanskrit Ayurveda"),
                ("dcs_nighantu", "Sanskrit Nighaṇṭu Lexicon"),
                ("dcs_rasasastra", "Sanskrit Rasaśāstra (Alchemy)"),
            ):
                rec = sa_time["by_source"].get(st_key)
                if rec:
                    added_live_sa = True
                    timeline.append(
                        {
                            "culture": st_label,
                            "language": "Sanskrit",
                            "form": sc["canonical_form"],
                            "romanized": sc["romanized"],
                            "year_ce": rec["year_ce"],
                            "year_label": rec["year_label"],
                            "witness": rec["doc_id"],
                            "region": rec["region"] or "South Asia / India",
                        }
                    )
            if not added_live_sa and sa_time["earliest"]:
                se = sa_time["earliest"]
                timeline.append(
                    {
                        "culture": "Sanskrit Ayurveda",
                        "language": "Sanskrit",
                        "form": sc["canonical_form"],
                        "romanized": sc["romanized"],
                        "year_ce": se["year_ce"],
                        "year_label": se["year_label"],
                        "witness": se["doc_id"],
                        "region": se["region"] or "South Asia / India",
                    }
                )

        timeline.sort(key=lambda t: t["year_ce"] if t["year_ce"] is not None else 9999)
        dated_stops = [t for t in timeline if not t.get("is_estimate") and t["year_ce"] is not None]
        first_stop = dated_stops[0] if dated_stops else (timeline[0] if timeline else None)
        if first_stop:
            first_culture_counts[first_stop["culture"]] += 1

        span_years = None
        dated_years = [t["year_ce"] for t in dated_stops]
        if len(dated_years) >= 2:
            span_years = max(dated_years) - min(dated_years)

        enriched_bridges.append(
            {
                "match_kind": p["match_kind"],
                "is_unknown_discovery": p["is_unknown_discovery"],
                "is_trilingual": bool(lc),
                "is_quadrilingual": bool(lc and sc),
                "latin_match_kind": latin_match_kind if lc else "",
                "sanskrit_match_kind": sanskrit_match_kind if sc else "",
                "similarity": p["similarity"],
                "known_meaning": p["known_meaning"] or ac.get("english_gloss") or "",
                "latin_medieval": p["latin_medieval"] or (lc["canonical_form"] if lc else ""),
                "arabic": {
                    "cluster_id": ac["cluster_id"],
                    "canonical_form": ac["canonical_form"],
                    "romanized": ac["romanized"],
                    "doc_count": ac["doc_count"],
                    "dict_status": ac["dict_status"],
                    "english_gloss": ac["english_gloss"],
                },
                "greek": {
                    "cluster_id": gc["cluster_id"],
                    "canonical_form": gc["canonical_form"],
                    "romanized": gc["romanized"],
                    "doc_count": gc["doc_count"],
                    "dict_gloss": gc.get("dict_gloss", ""),
                },
                "latin": (
                    {
                        "cluster_id": lc["cluster_id"],
                        "canonical_form": lc["canonical_form"],
                        "romanized": lc["romanized"],
                        "doc_count": lc["doc_count"],
                        "dict_gloss": lc.get("dict_gloss", ""),
                    }
                    if lc
                    else None
                ),
                "sanskrit": (
                    {
                        "cluster_id": sc["cluster_id"],
                        "canonical_form": sc["canonical_form"],
                        "romanized": sc["romanized"],
                        "doc_count": sc["doc_count"],
                        "english_gloss": _cluster_meaning(sc),
                    }
                    if sc
                    else None
                ),
                "dated_strata": len([t for t in timeline if not t.get("is_estimate")]),
                "syriac_cognates": [
                    {"syriac": h["syriac"], "romanized": h["romanized"]} for h in syr_hits
                ],
                "first_mention_culture": first_stop["culture"] if first_stop else "Unknown",
                "first_mention_year": first_stop["year_label"] if first_stop else "undated",
                "propagation_span_years": span_years,
                "culture_count": len(timeline),
                "propagation_timeline": timeline,
            }
        )

    # 2. Cross-Lingual Anchor Guild Projection: Discover POTENTIAL UNKNOWN NON-COGNATE TRANSLATIONS!
    # If Arabic cluster A co-occurs in recipes with anchor drugs {anchor_1, anchor_2, anchor_3}
    # and Greek cluster G co-occurs with the EXACT SAME Greek anchor drugs, then A <-> G is a
    # candidate non-cognate translation / calque (even with 0 phonetic similarity!).
    unknown_candidates: list[dict[str, Any]] = []
    if len(anchor_ar_to_gr) >= 3:
        anchor_ar_ids = set(anchor_ar_to_gr.keys())
        anchor_gr_to_ar = {v: k for k, v in anchor_ar_to_gr.items()}
        anchor_gr_ids = set(anchor_gr_to_ar.keys())

        # Load Arabic cluster_edges touching anchor_ar_ids
        ar_profiles: dict[int, dict[int, float]] = defaultdict(dict)
        ar_placeholders = ",".join("?" for _ in anchor_ar_ids)
        for r in store.conn.execute(
            f"""
            SELECT src_cluster_id, dst_cluster_id, weight
            FROM cluster_edges
            WHERE domain = 'arabic_premodern'
              AND (src_cluster_id IN ({ar_placeholders}) OR dst_cluster_id IN ({ar_placeholders}))
            """,
            [*anchor_ar_ids, *anchor_ar_ids],
        ).fetchall():
            u, v, w = int(r["src_cluster_id"]), int(r["dst_cluster_id"]), float(r["weight"])
            if u in anchor_ar_ids and v not in anchor_ar_ids:
                ar_profiles[v][u] = max(ar_profiles[v].get(u, 0.0), w)
            if v in anchor_ar_ids and u not in anchor_ar_ids:
                ar_profiles[u][v] = max(ar_profiles[u].get(v, 0.0), w)

        # Load Greek cluster_edges touching anchor_gr_ids, projecting Greek anchor IDs -> Arabic anchor ID space!
        gr_profiles: dict[int, dict[int, float]] = defaultdict(dict)
        gr_placeholders = ",".join("?" for _ in anchor_gr_ids)
        for r in store.conn.execute(
            f"""
            SELECT src_cluster_id, dst_cluster_id, weight
            FROM cluster_edges
            WHERE domain = 'greek_ancient'
              AND (src_cluster_id IN ({gr_placeholders}) OR dst_cluster_id IN ({gr_placeholders}))
            """,
            [*anchor_gr_ids, *anchor_gr_ids],
        ).fetchall():
            u, v, w = int(r["src_cluster_id"]), int(r["dst_cluster_id"]), float(r["weight"])
            if u in anchor_gr_ids and v not in anchor_gr_ids:
                gr_profiles[v][anchor_gr_to_ar[u]] = max(gr_profiles[v].get(anchor_gr_to_ar[u], 0.0), w)
            if v in anchor_gr_ids and u not in anchor_gr_ids:
                gr_profiles[u][anchor_gr_to_ar[v]] = max(gr_profiles[u].get(anchor_gr_to_ar[v], 0.0), w)

        ar_by_id = {c["cluster_id"]: c for c in ar_clusters}
        gr_by_id = {c["cluster_id"]: c for c in gr_clusters}

        # Filter to rich profiles (>= 2 shared anchors) and compute cosine similarity
        ar_rich = [
            (cid, prof, math.sqrt(sum(v * v for v in prof.values())))
            for cid, prof in ar_profiles.items()
            if len(prof) >= 2 and cid in ar_by_id
        ][:220]
        gr_rich = [
            (cid, prof, math.sqrt(sum(v * v for v in prof.values())))
            for cid, prof in gr_profiles.items()
            if len(prof) >= 2 and cid in gr_by_id
        ][:220]

        for acid, aprof, anorm in ar_rich:
            if anorm <= 0:
                continue
            best_match = None
            best_sim = 0.0
            best_shared: list[int] = []
            for gcid, gprof, gnorm in gr_rich:
                if gnorm <= 0:
                    continue
                shared = [k for k in aprof if k in gprof]
                if len(shared) < 2:
                    continue
                dot = sum(aprof[k] * gprof[k] for k in shared)
                sim = dot / (anorm * gnorm)
                if sim > best_sim:
                    best_sim = sim
                    best_match = gcid
                    best_shared = shared
            if best_match is not None and best_sim >= 0.45:
                ac = ar_by_id[acid]
                gc = gr_by_id[best_match]
                unknown_candidates.append(
                    {
                        "arabic": {
                            "cluster_id": ac["cluster_id"],
                            "canonical_form": ac["canonical_form"],
                            "romanized": ac["romanized"],
                            "doc_count": ac["doc_count"],
                            "english_gloss": ac["english_gloss"],
                            "dict_status": ac["dict_status"],
                        },
                        "greek": {
                            "cluster_id": gc["cluster_id"],
                            "canonical_form": gc["canonical_form"],
                            "romanized": gc["romanized"],
                            "doc_count": gc["doc_count"],
                        },
                        "guild_cosine": round(best_sim, 3),
                        "shared_anchor_count": len(best_shared),
                        "shared_anchors": [
                            ar_by_id[k]["romanized"] for k in best_shared[:5] if k in ar_by_id
                        ],
                        "hypothesis_kind": "non_cognate_recipe_equivalent",
                    }
                )

        unknown_candidates.sort(key=lambda x: (-x["shared_anchor_count"], -x["guild_cosine"]))

    # 2b. Arabic <-> Latin Recipe-Guild Anchor Projection (when live Latin anchors exist!)
    latin_unknown_candidates: list[dict[str, Any]] = []
    if len(anchor_ar_to_la) >= 3:
        anchor_ar_la_ids = set(anchor_ar_to_la.keys())
        anchor_la_to_ar = {v: k for k, v in anchor_ar_to_la.items()}
        anchor_la_ids = set(anchor_la_to_ar.keys())
        ar_prof_la: dict[int, dict[int, float]] = defaultdict(dict)
        la_prof: dict[int, dict[int, float]] = defaultdict(dict)

        ph_ar = ",".join("?" for _ in anchor_ar_la_ids)
        for r in store.conn.execute(
            f"""
            SELECT src_cluster_id, dst_cluster_id, weight
            FROM cluster_edges
            WHERE domain = 'arabic_premodern'
              AND (src_cluster_id IN ({ph_ar}) OR dst_cluster_id IN ({ph_ar}))
            """,
            [*anchor_ar_la_ids, *anchor_ar_la_ids],
        ).fetchall():
            u, v, w = int(r["src_cluster_id"]), int(r["dst_cluster_id"]), float(r["weight"])
            if u in anchor_ar_la_ids and v not in anchor_ar_la_ids:
                ar_prof_la[v][u] = max(ar_prof_la[v].get(u, 0.0), w)
            if v in anchor_ar_la_ids and u not in anchor_ar_la_ids:
                ar_prof_la[u][v] = max(ar_prof_la[u].get(v, 0.0), w)

        ph_la = ",".join("?" for _ in anchor_la_ids)
        for r in store.conn.execute(
            f"""
            SELECT src_cluster_id, dst_cluster_id, weight
            FROM cluster_edges
            WHERE domain = 'latin_medieval'
              AND (src_cluster_id IN ({ph_la}) OR dst_cluster_id IN ({ph_la}))
            """,
            [*anchor_la_ids, *anchor_la_ids],
        ).fetchall():
            u, v, w = int(r["src_cluster_id"]), int(r["dst_cluster_id"]), float(r["weight"])
            if u in anchor_la_ids and v not in anchor_la_ids:
                la_prof[v][anchor_la_to_ar[u]] = max(la_prof[v].get(anchor_la_to_ar[u], 0.0), w)
            if v in anchor_la_ids and u not in anchor_la_ids:
                la_prof[u][anchor_la_to_ar[v]] = max(la_prof[u].get(anchor_la_to_ar[v], 0.0), w)

        ar_by_id = {c["cluster_id"]: c for c in ar_clusters}
        la_by_id = {c["cluster_id"]: c for c in la_clusters}
        ar_rich_la = [
            (cid, prof, math.sqrt(sum(v * v for v in prof.values())))
            for cid, prof in ar_prof_la.items()
            if len(prof) >= 2 and cid in ar_by_id
        ][:200]
        la_rich = [
            (cid, prof, math.sqrt(sum(v * v for v in prof.values())))
            for cid, prof in la_prof.items()
            if len(prof) >= 2 and cid in la_by_id
        ][:200]
        for acid, aprof, anorm in ar_rich_la:
            if anorm <= 0:
                continue
            best_m = None
            best_s = 0.0
            best_sh: list[int] = []
            for lcid, lprof, lnorm in la_rich:
                if lnorm <= 0:
                    continue
                sh = [k for k in aprof if k in lprof]
                if len(sh) < 2:
                    continue
                sim = sum(aprof[k] * lprof[k] for k in sh) / (anorm * lnorm)
                if sim > best_s:
                    best_s, best_m, best_sh = sim, lcid, sh
            if best_m is not None and best_s >= 0.45:
                ac = ar_by_id[acid]
                lc = la_by_id[best_m]
                latin_unknown_candidates.append(
                    {
                        "pair_domains": "arabic_latin",
                        "arabic": {
                            "cluster_id": ac["cluster_id"],
                            "canonical_form": ac["canonical_form"],
                            "romanized": ac["romanized"],
                            "doc_count": ac["doc_count"],
                            "english_gloss": ac["english_gloss"],
                            "dict_status": ac["dict_status"],
                        },
                        "latin": {
                            "cluster_id": lc["cluster_id"],
                            "canonical_form": lc["canonical_form"],
                            "romanized": lc["romanized"],
                            "doc_count": lc["doc_count"],
                        },
                        "guild_cosine": round(best_s, 3),
                        "shared_anchor_count": len(best_sh),
                        "shared_anchors": [
                            ar_by_id[k]["romanized"] for k in best_sh[:5] if k in ar_by_id
                        ],
                        "hypothesis_kind": "non_cognate_arabic_latin_equivalent",
                    }
                )
        latin_unknown_candidates.sort(key=lambda x: (-x["shared_anchor_count"], -x["guild_cosine"]))

    # 2c. Direct N-Way Bridges: Sanskrit <-> Arabic / Greek / Latin (Silk-Road & Indian-Ocean transfers that
    #     bypassed Greek or connect directly) + Custom Collection (`custom_*`) <-> Classical Domains!
    nway_bridges: list[dict[str, Any]] = []
    ar_by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ar_by_skel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ac in ar_clusters:
        an = normalize_arabic(ac["canonical_form"])
        if an:
            ar_by_norm[an].append(ac)
            if an.startswith("ال") and len(an) >= 5:
                ar_by_norm[an[2:]].append(ac)
        if len(ac["skeleton"]) >= 4:
            ar_by_skel[ac["skeleton"]].append(ac)

    def _build_nway_timeline(nodes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        dom_meta = {
            "sanskrit_ayurveda": ("Sanskrit Ayurveda", "Sanskrit", "South Asia / India"),
            "greek_ancient": ("Ancient Greek", "Greek", "Eastern Mediterranean"),
            "arabic_premodern": ("Classical Arabic / Genizah", "Arabic", "Islamic World"),
            "latin_medieval": ("Classical & Medieval Latin", "Latin", "Western Europe"),
        }
        tl: list[dict[str, Any]] = []
        for dom_k, cl in nodes.items():
            tinfo = _earliest_attestation_for_cluster(store, cl["cluster_id"], dom_k)
            ea = tinfo.get("earliest")
            if not ea:
                continue
            cult, lang, default_reg = dom_meta.get(
                dom_k, (dom_k.replace("custom_", "Custom: ").replace("_", " ").title(), dom_k, "")
            )
            tl.append(
                {
                    "culture": cult,
                    "language": lang,
                    "form": cl["canonical_form"],
                    "romanized": cl["romanized"],
                    "year_ce": ea["year_ce"],
                    "year_label": ea["year_label"],
                    "witness": ea["doc_id"],
                    "region": ea["region"] or default_reg,
                }
            )
        tl.sort(key=lambda t: t["year_ce"] if t["year_ce"] is not None else 9999)
        return tl

    seen_nway_keys: set[tuple[tuple[str, int], ...]] = set()
    if sa_clusters:
        # 2c-i. Curated Eurasian Silk-Road / Indian-Ocean Sanskrit bridges
        for sa_hints, ar_hints, gr_hints, la_hints, eng_meaning in EURASIAN_SANSKRIT_BRIDGES:
            sc = _find_sanskrit_cluster_by_hints(sa_hints)
            if sc is None:
                continue
            nodes: dict[str, dict[str, Any]] = {"sanskrit_ayurveda": sc}
            # Match Arabic
            for ah in ar_hints:
                if any("\u0600" <= ch <= "\u06FF" for ch in ah):
                    an = normalize_arabic(ah)
                    cands = ar_by_norm.get(an) or ar_by_norm.get(an.lstrip("ال")) or []
                    if cands:
                        nodes["arabic_premodern"] = cands[0]
                        break
            # Match Greek
            for gh in gr_hints:
                gn = normalize_greek(gh)
                cands = gr_by_norm.get(gn, [])
                if not cands and len(gn) >= 5:
                    st = gn[: max(5, len(gn) - 2)]
                    for k_gn, lst in gr_by_norm.items():
                        if k_gn.startswith(st):
                            cands = lst
                            break
                if cands:
                    nodes["greek_ancient"] = cands[0]
                    break
            # Match Latin
            for lh in la_hints:
                ln = normalize_latin(lh)
                cands = la_by_norm.get(ln) or la_by_pkey.get(to_latin_phonetic_key(ln) or "", [])
                if cands:
                    nodes["latin_medieval"] = cands[0]
                    break
            if len(nodes) < 2:
                continue
            if "arabic_premodern" in nodes:
                ac = nodes["arabic_premodern"]
                anchor_ar_to_sa.setdefault(ac["cluster_id"], sc["cluster_id"])
                if (ac["cluster_id"], sc["cluster_id"]) in seen_ar_sa_pairs and "greek_ancient" in nodes:
                    # Already featured inside the main 4-way Greco-Arabic-Latin-Sanskrit table
                    continue
                seen_ar_sa_pairs.add((ac["cluster_id"], sc["cluster_id"]))
            sig_key = tuple(sorted((d, c["cluster_id"]) for d, c in nodes.items()))
            if sig_key in seen_nway_keys:
                continue
            seen_nway_keys.add(sig_key)
            tl = _build_nway_timeline(nodes)
            dated_s = [t for t in tl if t["year_ce"] is not None]
            first_s = dated_s[0] if dated_s else (tl[0] if tl else None)
            span_y = (max(t["year_ce"] for t in dated_s) - min(t["year_ce"] for t in dated_s)) if len(dated_s) >= 2 else None
            nway_bridges.append(
                {
                    "bridge_kind": "silk_road_sanskrit",
                    "match_kind": "known_eurasian_bridge",
                    "is_unknown_discovery": False,
                    "known_meaning": eng_meaning or _cluster_meaning(sc),
                    "domain_count": len(nodes),
                    "domains": list(nodes.keys()),
                    "nodes": {
                        d: {
                            "cluster_id": c["cluster_id"],
                            "canonical_form": c["canonical_form"],
                            "romanized": c["romanized"],
                            "doc_count": c["doc_count"],
                            "english_gloss": _cluster_meaning(c),
                        }
                        for d, c in nodes.items()
                    },
                    "first_mention_culture": first_s["culture"] if first_s else "Unknown",
                    "first_mention_year": first_s["year_label"] if first_s else "undated",
                    "propagation_span_years": span_y,
                    "propagation_timeline": tl,
                }
            )

        # 2c-ii. Discovered Sanskrit <-> Arabic / Latin Phonetic Consonant-Skeleton Loanwords (len >= 5 + gloss_compatible)
        for sc in sa_clusters:
            sk = sc["skeleton"]
            if len(sk) < 5:
                continue
            sc_mean = _cluster_meaning(sc)
            ar_hits = [a for a in ar_by_skel.get(sk, []) if gloss_compatible(sc_mean, _cluster_meaning(a))]
            la_hits = [l for l in la_by_skel.get(sk, []) if gloss_compatible(sc_mean, _cluster_meaning(l))]
            if not ar_hits and not la_hits:
                continue
            nodes = {"sanskrit_ayurveda": sc}
            if ar_hits:
                if (ar_hits[0]["cluster_id"], sc["cluster_id"]) in seen_ar_sa_pairs:
                    continue
                nodes["arabic_premodern"] = ar_hits[0]
                seen_ar_sa_pairs.add((ar_hits[0]["cluster_id"], sc["cluster_id"]))
                anchor_ar_to_sa.setdefault(ar_hits[0]["cluster_id"], sc["cluster_id"])
            if la_hits:
                nodes["latin_medieval"] = la_hits[0]
            sig_key = tuple(sorted((d, c["cluster_id"]) for d, c in nodes.items()))
            if sig_key in seen_nway_keys:
                continue
            seen_nway_keys.add(sig_key)
            tl = _build_nway_timeline(nodes)
            dated_s = [t for t in tl if t["year_ce"] is not None]
            first_s = dated_s[0] if dated_s else (tl[0] if tl else None)
            span_y = (max(t["year_ce"] for t in dated_s) - min(t["year_ce"] for t in dated_s)) if len(dated_s) >= 2 else None
            nway_bridges.append(
                {
                    "bridge_kind": "discovered_sanskrit_phonetic",
                    "match_kind": "discovered_phonetic_loanword",
                    "is_unknown_discovery": True,
                    "known_meaning": sc_mean or (ar_hits[0].get("english_gloss") if ar_hits else ""),
                    "domain_count": len(nodes),
                    "domains": list(nodes.keys()),
                    "nodes": {
                        d: {
                            "cluster_id": c["cluster_id"],
                            "canonical_form": c["canonical_form"],
                            "romanized": c["romanized"],
                            "doc_count": c["doc_count"],
                            "english_gloss": _cluster_meaning(c),
                        }
                        for d, c in nodes.items()
                    },
                    "first_mention_culture": first_s["culture"] if first_s else "Unknown",
                    "first_mention_year": first_s["year_label"] if first_s else "undated",
                    "propagation_span_years": span_y,
                    "propagation_timeline": tl,
                }
            )

    # 2c-iii. Custom Collection (`custom_*`) <-> Classical Domains N-Way Bridges
    for cdom in custom_domains:
        c_clusters = _load_domain_clusters_light(store, cdom, limit=1500)
        added_custom = 0
        for cc in c_clusters:
            cf = cc["canonical_form"]
            sk = cc["skeleton"]
            sk_lat = universal_consonant_skeleton(cf, domain="latin_medieval")
            c_mean = _cluster_meaning(cc)
            nodes = {cdom: cc}
            # Exact normalized match (len >= 5) or universal consonant-skeleton match (len >= 5) + gloss guard
            la_norm_cf = normalize_latin(cf)
            if len(la_norm_cf) >= 5 and la_norm_cf in la_by_norm:
                hits = [x for x in la_by_norm[la_norm_cf] if gloss_compatible(c_mean, _cluster_meaning(x))]
                if hits:
                    nodes["latin_medieval"] = hits[0]
            for tgt_dom, sk_idx in (
                ("latin_medieval", la_by_skel),
                ("greek_ancient", gr_by_skel),
                ("arabic_premodern", ar_by_skel),
                ("sanskrit_ayurveda", sa_by_skel),
            ):
                if tgt_dom in nodes:
                    continue
                cand_sks = [s for s in (sk, sk_lat) if len(s) >= 5]
                for csk in cand_sks:
                    hits = [x for x in sk_idx.get(csk, []) if gloss_compatible(c_mean, _cluster_meaning(x))]
                    if hits:
                        nodes[tgt_dom] = hits[0]
                        break
            if len(nodes) < 2:
                continue
            sig_key = tuple(sorted((d, c["cluster_id"]) for d, c in nodes.items()))
            if sig_key in seen_nway_keys:
                continue
            seen_nway_keys.add(sig_key)
            tl = _build_nway_timeline(nodes)
            dated_s = [t for t in tl if t["year_ce"] is not None]
            first_s = dated_s[0] if dated_s else (tl[0] if tl else None)
            span_y = (max(t["year_ce"] for t in dated_s) - min(t["year_ce"] for t in dated_s)) if len(dated_s) >= 2 else None
            nway_bridges.append(
                {
                    "bridge_kind": "custom_collection_bridge",
                    "match_kind": "discovered_phonetic_loanword",
                    "is_unknown_discovery": True,
                    "known_meaning": c_mean or next((_cluster_meaning(x) for d, x in nodes.items() if d != cdom and _cluster_meaning(x)), ""),
                    "domain_count": len(nodes),
                    "domains": list(nodes.keys()),
                    "nodes": {
                        d: {
                            "cluster_id": c["cluster_id"],
                            "canonical_form": c["canonical_form"],
                            "romanized": c["romanized"],
                            "doc_count": c["doc_count"],
                            "english_gloss": _cluster_meaning(c),
                        }
                        for d, c in nodes.items()
                    },
                    "first_mention_culture": first_s["culture"] if first_s else "Unknown",
                    "first_mention_year": first_s["year_label"] if first_s else "undated",
                    "propagation_span_years": span_y,
                    "propagation_timeline": tl,
                }
            )
            added_custom += 1
            if added_custom >= 20:
                break

    nway_bridges.sort(
        key=lambda b: (
            0 if not b["is_unknown_discovery"] else 1,
            -b["domain_count"],
            -sum(n["doc_count"] for n in b["nodes"].values()),
        )
    )

    # 2d. Arabic <-> Sanskrit 2nd-Order Recipe-Guild Anchor Projection (discovers non-cognate Ayurvedic/Islamic equivalents!)
    sanskrit_unknown_candidates: list[dict[str, Any]] = []
    if len(anchor_ar_to_sa) >= 3:
        anchor_ar_sa_ids = set(anchor_ar_to_sa.keys())
        anchor_sa_to_ar = {v: k for k, v in anchor_ar_to_sa.items()}
        anchor_sa_ids = set(anchor_sa_to_ar.keys())
        ar_prof_sa: dict[int, dict[int, float]] = defaultdict(dict)
        sa_prof: dict[int, dict[int, float]] = defaultdict(dict)

        ph_ar_s = ",".join("?" for _ in anchor_ar_sa_ids)
        for r in store.conn.execute(
            f"""
            SELECT src_cluster_id, dst_cluster_id, weight
            FROM cluster_edges
            WHERE domain = 'arabic_premodern'
              AND (src_cluster_id IN ({ph_ar_s}) OR dst_cluster_id IN ({ph_ar_s}))
            """,
            [*anchor_ar_sa_ids, *anchor_ar_sa_ids],
        ).fetchall():
            u, v, w = int(r["src_cluster_id"]), int(r["dst_cluster_id"]), float(r["weight"])
            if u in anchor_ar_sa_ids and v not in anchor_ar_sa_ids:
                ar_prof_sa[v][u] = max(ar_prof_sa[v].get(u, 0.0), w)
            if v in anchor_ar_sa_ids and u not in anchor_ar_sa_ids:
                ar_prof_sa[u][v] = max(ar_prof_sa[u].get(v, 0.0), w)

        ph_sa = ",".join("?" for _ in anchor_sa_ids)
        for r in store.conn.execute(
            f"""
            SELECT src_cluster_id, dst_cluster_id, weight
            FROM cluster_edges
            WHERE domain = 'sanskrit_ayurveda'
              AND (src_cluster_id IN ({ph_sa}) OR dst_cluster_id IN ({ph_sa}))
            """,
            [*anchor_sa_ids, *anchor_sa_ids],
        ).fetchall():
            u, v, w = int(r["src_cluster_id"]), int(r["dst_cluster_id"]), float(r["weight"])
            if u in anchor_sa_ids and v not in anchor_sa_ids:
                sa_prof[v][anchor_sa_to_ar[u]] = max(sa_prof[v].get(anchor_sa_to_ar[u], 0.0), w)
            if v in anchor_sa_ids and u not in anchor_sa_ids:
                sa_prof[u][anchor_sa_to_ar[v]] = max(sa_prof[u].get(anchor_sa_to_ar[v], 0.0), w)

        ar_by_id = {c["cluster_id"]: c for c in ar_clusters}
        sa_by_id = {c["cluster_id"]: c for c in sa_clusters}
        ar_rich_sa = [
            (cid, prof, math.sqrt(sum(v * v for v in prof.values())))
            for cid, prof in ar_prof_sa.items()
            if len(prof) >= 2 and cid in ar_by_id
        ][:200]
        sa_rich = [
            (cid, prof, math.sqrt(sum(v * v for v in prof.values())))
            for cid, prof in sa_prof.items()
            if len(prof) >= 2 and cid in sa_by_id
        ][:200]
        for acid, aprof, anorm in ar_rich_sa:
            if anorm <= 0:
                continue
            best_m = None
            best_s = 0.0
            best_sh: list[int] = []
            for scid, sprof, snorm in sa_rich:
                if snorm <= 0:
                    continue
                sh = [k for k in aprof if k in sprof]
                if len(sh) < 2:
                    continue
                sim = sum(aprof[k] * sprof[k] for k in sh) / (anorm * snorm)
                if sim > best_s:
                    best_s, best_m, best_sh = sim, scid, sh
            if best_m is not None and best_s >= 0.45:
                ac = ar_by_id[acid]
                sc = sa_by_id[best_m]
                sanskrit_unknown_candidates.append(
                    {
                        "pair_domains": "arabic_sanskrit",
                        "arabic": {
                            "cluster_id": ac["cluster_id"],
                            "canonical_form": ac["canonical_form"],
                            "romanized": ac["romanized"],
                            "doc_count": ac["doc_count"],
                            "english_gloss": ac["english_gloss"],
                            "dict_status": ac["dict_status"],
                        },
                        "sanskrit": {
                            "cluster_id": sc["cluster_id"],
                            "canonical_form": sc["canonical_form"],
                            "romanized": sc["romanized"],
                            "doc_count": sc["doc_count"],
                            "english_gloss": _cluster_meaning(sc),
                        },
                        "guild_cosine": round(best_s, 3),
                        "shared_anchor_count": len(best_sh),
                        "shared_anchors": [
                            ar_by_id[k]["romanized"] for k in best_sh[:5] if k in ar_by_id
                        ],
                        "hypothesis_kind": "non_cognate_arabic_sanskrit_equivalent",
                    }
                )
        sanskrit_unknown_candidates.sort(key=lambda x: (-x["shared_anchor_count"], -x["guild_cosine"]))

    return {
        "arabic_clusters_scanned": len(ar_clusters),
        "greek_clusters_scanned": len(gr_clusters),
        "latin_clusters_scanned": len(la_clusters),
        "sanskrit_clusters_scanned": len(sa_clusters),
        "custom_domains_scanned": custom_domains,
        "anchor_pair_count": len(anchor_ar_to_gr),
        "latin_anchor_pair_count": len(anchor_ar_to_la),
        "sanskrit_anchor_pair_count": len(anchor_ar_to_sa),
        "cognate_bridge_count": len(cognate_pairs),
        "trilingual_bridge_count": trilingual_count,
        "quadrilingual_bridge_count": quadrilingual_count,
        "sanskrit_linked_count": sanskrit_linked_count,
        "nway_bridge_count": len(nway_bridges),
        "cognate_bridges": enriched_bridges,
        "nway_bridges": nway_bridges[:limit_cognates],
        "unknown_translation_candidates": unknown_candidates[:limit_guild_candidates],
        "unknown_latin_candidates": latin_unknown_candidates[:limit_guild_candidates],
        "unknown_sanskrit_candidates": sanskrit_unknown_candidates[:limit_guild_candidates],
        "first_mention_summary": dict(first_culture_counts),
    }


def find_cross_lingual_for_cluster(
    store: RediscoverStore,
    cluster_id: int,
    syriac_index: SyriacEtymonIndex | None = None,
) -> dict[str, Any]:
    """Build live N-way cross-language links + First Mention timeline for any classical, Sanskrit, or custom cluster."""
    detail = store.cluster_detail(cluster_id)
    if not detail:
        return {"matches": [], "propagation_timeline": []}

    dom = detail["domain"]
    active_domains = [
        str(r[0])
        for r in store.conn.execute(
            "SELECT DISTINCT domain FROM clusters ORDER BY domain"
        ).fetchall()
    ]
    preferred_order = ["sanskrit_ayurveda", "greek_ancient", "arabic_premodern", "latin_medieval"]
    ordered_domains = [d for d in preferred_order if d in active_domains] + [
        d for d in active_domains if d not in preferred_order
    ]
    other_domains = [d for d in ordered_domains if d != dom]
    own_skel = universal_consonant_skeleton(detail["canonical_form"], domain=dom)
    own_time = _earliest_attestation_for_cluster(store, cluster_id, dom)
    own_meaning = (
        ((detail.get("dossier") or {}).get("english_gloss") or "")
        or ((detail.get("dict_meta") or {}).get("wiktionary_gloss") or "")
    )

    domain_labels = {
        "sanskrit_ayurveda": "Sanskrit Ayurveda",
        "greek_ancient": "Ancient Greek",
        "arabic_premodern": "Classical Arabic / Genizah",
        "latin_medieval": "Classical & Medieval Latin",
    }
    for d in active_domains:
        if d not in domain_labels:
            domain_labels[d] = d.replace("custom_", "Custom: ").replace("_", " ").title()

    matches: list[dict[str, Any]] = []
    seen: set[int] = set()

    # Check curated Eurasian Sanskrit bridge hints when either side is Sanskrit/Arabic/Greek/Latin
    eurasian_targets: dict[str, set[str]] = defaultdict(set)
    if dom in {"sanskrit_ayurveda", "arabic_premodern", "greek_ancient", "latin_medieval"}:
        own_cf = detail["canonical_form"]
        own_rom = (detail.get("romanized") or "").lower()
        for sa_h, ar_h, gr_h, la_h, _eng in EURASIAN_SANSKRIT_BRIDGES:
            hit = False
            if dom == "sanskrit_ayurveda":
                sn = normalize_sanskrit(own_cf)
                spk = to_sanskrit_phonetic_key(own_cf)
                hit = any(normalize_sanskrit(h) == sn or (spk and to_sanskrit_phonetic_key(h) == spk) for h in sa_h)
            elif dom == "arabic_premodern":
                an = normalize_arabic(own_cf)
                hit = any(
                    (normalize_arabic(h) in (an, an.lstrip("ال")) if any("\u0600" <= c <= "\u06FF" for c in h) else h.lower() == own_rom)
                    for h in ar_h
                )
            elif dom == "greek_ancient":
                gn = normalize_greek(own_cf)
                hit = any(normalize_greek(h) == gn for h in gr_h)
            elif dom == "latin_medieval":
                ln = normalize_latin(own_cf)
                hit = any(normalize_latin(h) == ln for h in la_h)
            if hit:
                eurasian_targets["sanskrit_ayurveda"].update(sa_h)
                eurasian_targets["arabic_premodern"].update(ar_h)
                eurasian_targets["greek_ancient"].update(gr_h)
                eurasian_targets["latin_medieval"].update(la_h)

    for other_dom in other_domains:
        other_clusters = _load_domain_clusters_light(store, other_dom, limit=4500)
        if not other_clusters:
            continue

        # 0. Curated Eurasian Silk-Road / Indian-Ocean bridge lookup
        if eurasian_targets.get(other_dom):
            hints = eurasian_targets[other_dom]
            for oc in other_clusters:
                if oc["cluster_id"] in seen:
                    continue
                matched_eur = False
                if other_dom == "sanskrit_ayurveda":
                    sn = normalize_sanskrit(oc["canonical_form"])
                    spk = to_sanskrit_phonetic_key(oc["canonical_form"])
                    matched_eur = any(normalize_sanskrit(h) == sn or (spk and to_sanskrit_phonetic_key(h) == spk) for h in hints)
                elif other_dom == "arabic_premodern":
                    an = normalize_arabic(oc["canonical_form"])
                    matched_eur = any(
                        normalize_arabic(h) in (an, an.lstrip("ال"))
                        for h in hints
                        if any("\u0600" <= c <= "\u06FF" for c in h)
                    )
                elif other_dom == "greek_ancient":
                    gn = normalize_greek(oc["canonical_form"])
                    matched_eur = any(normalize_greek(h) == gn for h in hints)
                elif other_dom == "latin_medieval":
                    ln = normalize_latin(oc["canonical_form"])
                    matched_eur = any(normalize_latin(h) == ln for h in hints)
                if matched_eur:
                    seen.add(oc["cluster_id"])
                    ot = _earliest_attestation_for_cluster(store, oc["cluster_id"], other_dom)
                    matches.append(
                        {
                            **oc,
                            "match_kind": "known_eurasian_bridge",
                            "similarity": 1.0,
                            "latin_medieval": oc["canonical_form"] if other_dom == "latin_medieval" else "",
                            "earliest": ot["earliest"],
                        }
                    )
                    break

        # 1. Known classical etymon lookup (Arabic -> Greek or Latin)
        if dom == "arabic_premodern":
            etymons = lookup_classical_etymons(
                [detail["canonical_form"]], romanized=detail["romanized"], max_results=3
            )
            if other_dom == "greek_ancient":
                gr_by_norm = defaultdict(list)
                for oc in other_clusters:
                    gr_by_norm[normalize_greek(oc["canonical_form"])].append(oc)
                for et in etymons:
                    for gtok in re.split(r"[/,\s()]+", et["greek"]):
                        gn = normalize_greek(gtok)
                        cands = gr_by_norm.get(gn, [])
                        if not cands and len(gn) >= 5:
                            stem = gn[: max(5, len(gn) - 2)]
                            for k_gn, lst in gr_by_norm.items():
                                if k_gn.startswith(stem):
                                    cands = lst
                                    break
                        for gc in cands[:1]:
                            if gc["cluster_id"] not in seen:
                                seen.add(gc["cluster_id"])
                                ot = _earliest_attestation_for_cluster(store, gc["cluster_id"], other_dom)
                                matches.append(
                                    {
                                        **gc,
                                        "match_kind": "known_greco_arabic_bridge",
                                        "similarity": 1.0,
                                        "latin_medieval": et.get("latin", ""),
                                        "earliest": ot["earliest"],
                                    }
                                )
            elif other_dom == "latin_medieval":
                la_by_norm = defaultdict(list)
                for oc in other_clusters:
                    la_by_norm[normalize_latin(oc["canonical_form"])].append(oc)
                for et in etymons:
                    for ltok in re.split(r"[/,\s()]+", et.get("latin", "")):
                        ln = normalize_latin(ltok)
                        if len(ln) < 4:
                            continue
                        cands = la_by_norm.get(ln, [])
                        if not cands:
                            stem = LATIN_ENDING_RE.sub("", ln)
                            if len(stem) >= 5:
                                for k_ln, lst in la_by_norm.items():
                                    if k_ln.startswith(stem):
                                        cands = lst
                                        break
                        for lc in cands[:1]:
                            if lc["cluster_id"] not in seen:
                                seen.add(lc["cluster_id"])
                                ot = _earliest_attestation_for_cluster(store, lc["cluster_id"], other_dom)
                                matches.append(
                                    {
                                        **lc,
                                        "match_kind": "known_greco_arabic_bridge",
                                        "similarity": 1.0,
                                        "latin_medieval": lc["canonical_form"],
                                        "earliest": ot["earliest"],
                                    }
                                )

        # 1b. Reverse known classical etymon lookup (Greek or Latin -> Arabic/Greek/Latin)
        elif dom in {"greek_ancient", "latin_medieval"}:
            from rediscover.domains.classical_etymons import CLASSICAL_ETYMONS

            own_norm = normalize_greek(detail["canonical_form"]) if dom == "greek_ancient" else normalize_latin(detail["canonical_form"])
            own_stem = (GREEK_ENDING_RE.sub("", romanize_greek(detail["canonical_form"])) if dom == "greek_ancient" else LATIN_ENDING_RE.sub("", own_norm))
            matched_ets: list[dict[str, Any]] = []
            for gr_sc, gr_tr, lat_m, eng_m, _cat, _ar_h in CLASSICAL_ETYMONS:
                field_txt = gr_sc if dom == "greek_ancient" else lat_m
                for tok in re.split(r"[/,\s()]+", field_txt):
                    tn = normalize_greek(tok) if dom == "greek_ancient" else normalize_latin(tok)
                    if len(tn) < 4:
                        continue
                    if tn == own_norm or (len(own_stem) >= 5 and tn.startswith(own_stem[:5])):
                        matched_ets.append({"greek": gr_sc, "latin": lat_m, "english": eng_m})
                        break
            for et in matched_ets[:3]:
                if other_dom == "arabic_premodern":
                    for oc in other_clusters:
                        if oc["cluster_id"] in seen:
                            continue
                        ar_et = lookup_classical_etymons([oc["canonical_form"]], romanized=oc["romanized"], max_results=2)
                        if any(x.get("greek") == et.get("greek") for x in ar_et):
                            seen.add(oc["cluster_id"])
                            ot = _earliest_attestation_for_cluster(store, oc["cluster_id"], other_dom)
                            matches.append({**oc, "match_kind": "known_greco_arabic_bridge", "similarity": 1.0, "latin_medieval": et.get("latin", ""), "earliest": ot["earliest"]})
                            break
                elif other_dom == "greek_ancient":
                    for gtok in re.split(r"[/,\s()]+", et.get("greek", "")):
                        gn = normalize_greek(gtok)
                        if len(gn) < 4:
                            continue
                        for oc in other_clusters:
                            if oc["cluster_id"] in seen:
                                continue
                            ocn = normalize_greek(oc["canonical_form"])
                            if ocn == gn or (len(gn) >= 5 and ocn.startswith(gn[: max(5, len(gn) - 2)])):
                                seen.add(oc["cluster_id"])
                                ot = _earliest_attestation_for_cluster(store, oc["cluster_id"], other_dom)
                                matches.append({**oc, "match_kind": "known_greco_arabic_bridge", "similarity": 1.0, "latin_medieval": et.get("latin", ""), "earliest": ot["earliest"]})
                                break
                elif other_dom == "latin_medieval":
                    for ltok in re.split(r"[/,\s()]+", et.get("latin", "")):
                        ln = normalize_latin(ltok)
                        if len(ln) < 4:
                            continue
                        lpk = to_latin_phonetic_key(ln)
                        for oc in other_clusters:
                            if oc["cluster_id"] in seen:
                                continue
                            if normalize_latin(oc["canonical_form"]) == ln or (lpk and to_latin_phonetic_key(oc["canonical_form"]) == lpk):
                                seen.add(oc["cluster_id"])
                                ot = _earliest_attestation_for_cluster(store, oc["cluster_id"], other_dom)
                                matches.append({**oc, "match_kind": "known_greco_arabic_bridge", "similarity": 1.0, "latin_medieval": oc["canonical_form"], "earliest": ot["earliest"]})
                                break

        # 2. Phonetic consonant-skeleton match across live corpora (discovers unknown loanwords across ALL 3 languages!)
        if len(own_skel) >= 4:
            dom_added = 0
            for oc in other_clusters:
                if oc["cluster_id"] in seen or len(oc["skeleton"]) < 4:
                    continue
                sim = _skeleton_similarity(own_skel, oc["skeleton"])
                min_sim = 1.0 if len(own_skel) == 4 else 0.85
                if sim >= min_sim and gloss_compatible(own_meaning, _cluster_meaning(oc)):
                    seen.add(oc["cluster_id"])
                    ot = _earliest_attestation_for_cluster(store, oc["cluster_id"], other_dom)
                    matches.append(
                        {
                            **oc,
                            "match_kind": "discovered_phonetic_loanword",
                            "similarity": sim,
                            "latin_medieval": oc["canonical_form"] if other_dom == "latin_medieval" else "",
                            "earliest": ot["earliest"],
                        }
                    )
                    dom_added += 1
                    if dom_added >= 3:
                        break

    # Build unified chronological propagation timeline across all matched languages
    timeline: list[dict[str, Any]] = []
    if own_time["earliest"]:
        oe = own_time["earliest"]
        timeline.append(
            {
                "culture": domain_labels.get(dom, dom),
                "form": detail["canonical_form"],
                "romanized": detail["romanized"],
                "year_ce": oe["year_ce"],
                "year_label": oe["year_label"],
                "witness": oe["doc_id"],
            }
        )
    added_doms: set[str] = {dom}
    for m in matches:
        mdom = m.get("domain", "")
        if m.get("earliest") and mdom not in added_doms:
            added_doms.add(mdom)
            me = m["earliest"]
            timeline.append(
                {
                    "culture": domain_labels.get(mdom, mdom),
                    "form": m["canonical_form"],
                    "romanized": m["romanized"],
                    "year_ce": me["year_ce"],
                    "year_label": me["year_label"],
                    "witness": me["doc_id"],
                }
            )
    if syriac_index and dom == "arabic_premodern":
        syr = syriac_index.lookup_arabic_cognates([detail["canonical_form"]], max_results=1)
        if syr:
            timeline.append(
                {
                    "culture": "Late Antique Syriac",
                    "form": syr[0]["syriac"],
                    "romanized": syr[0]["romanized"],
                    "year_ce": 550,
                    "year_label": "≈ 4th–9th c. CE (est.)", "is_estimate": True, "estimate_basis": "Syriac corpus consonant-skeleton cognate; Syriac witness not individually dated",
                    "witness": (syr[0].get("docs") or ["Digital Syriac Corpus"])[0][:60],
                }
            )
    timeline.sort(key=lambda t: t["year_ce"] if t["year_ce"] is not None else 9999)
    dated = [t for t in timeline if not t.get("is_estimate") and t["year_ce"] is not None]
    return {
        "cluster_id": cluster_id,
        "domain": dom,
        "universal_skeleton": own_skel,
        "first_mention": dated[0] if dated else (timeline[0] if timeline else None),
        "matches": matches,
        "propagation_timeline": timeline,
    }


XLINK_CACHE_KEY = "cross_lingual_bridges"


def get_cross_lingual_bridges_cached(
    store: RediscoverStore,
    syriac_index: SyriacEtymonIndex | None = None,
    limit_cognates: int = 80,
    limit_guild_candidates: int = 30,
    force: bool = False,
) -> dict[str, Any]:
    """Precomputed cross-lingual bridges, invalidated automatically whenever clusters, dossiers,
    or dictionary statuses change (signature-based cache in `computed_cache`)."""
    key = f"{XLINK_CACHE_KEY}:{limit_cognates}:{limit_guild_candidates}"
    sig = store.cluster_signature()
    if not force:
        cached = store.get_cached(key, sig)
        if cached is not None:
            cached["from_cache"] = True
            return cached
    res = compute_cross_lingual_bridges(
        store=store,
        syriac_index=syriac_index,
        limit_cognates=limit_cognates,
        limit_guild_candidates=limit_guild_candidates,
    )
    store.put_cached(key, sig, res)
    res["from_cache"] = False
    return res
