"""Author Index, Explicit Citation Network & Vocabulary-Affinity Graph across historical corpora.

Mines explicit textual citations (e.g., al-Razi -> Galen, Ibn al-Baytar -> Dioscorides,
Vitruvius -> Archimedes/Theophrastus, Galen -> Hippocrates) directly from ingested passages
with clickable primary-source evidence snippets, combined with shared rare-vocabulary affinity.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from rediscover.core.store import RediscoverStore

# Canonical author profiles: (author_id, display_name, era_ce, region, domain_patterns)
# domain_patterns maps domain -> regex matching explicit textual citations of this authority!
AUTHORITIES: tuple[dict[str, Any], ...] = (
    # --- Classical Greco-Roman Authorities (cited across Greek, Arabic & Latin!) ---
    {
        "id": "hippocrates",
        "name": "Hippocrates of Cos",
        "era_ce": -400,
        "region": "Greece / Cos",
        "doc_prefixes": ("0400BCEHippocrates",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:أبقراط|ابقراط|بقراط)"),
            "greek_ancient": re.compile(r"(?:Ἱπποκράτ|Ιπποκράτ|Ἱπποκρατ)", re.I),
            "latin_medieval": re.compile(r"\b(?:Hippocrat\w*|Yppocrat\w*)\b", re.I),
        },
    },
    {
        "id": "aristotle",
        "name": "Aristotle",
        "era_ce": -340,
        "region": "Greece / Athens",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:أرسطو|ارسطو|أرسطاطاليس|ارسطاطاليس|أرسططاليس)"),
            "greek_ancient": re.compile(r"(?:Ἀριστοτέλ|Αριστοτέλ|Ἀριστοτελ)", re.I),
            "latin_medieval": re.compile(r"\bAristotel\w*\b", re.I),
        },
    },
    {
        "id": "theophrastus",
        "name": "Theophrastus",
        "era_ce": -287,
        "region": "Greece / Athens",
        "doc_prefixes": ("0287BCETheophrastus",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ثاوفرسطس|ثاوفراسطس|ثيوفرسطس)"),
            "greek_ancient": re.compile(r"(?:Θεόφραστ|Θεοφράστ|Θεοφραστ)", re.I),
            "latin_medieval": re.compile(r"\bTheophrast\w*\b", re.I),
        },
    },
    {
        "id": "archimedes",
        "name": "Archimedes of Syracuse",
        "era_ce": -212,
        "region": "Sicily / Syracuse",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:أرشميدس|ارشميدس|أرخميدس)"),
            "greek_ancient": re.compile(r"(?:Ἀρχιμήδ|Αρχιμήδ|Ἀρχιμηδ)", re.I),
            "latin_medieval": re.compile(r"\bArchimed\w*\b", re.I),
        },
    },
    {
        "id": "ctesibius",
        "name": "Ctesibius of Alexandria",
        "era_ce": -250,
        "region": "Egypt / Alexandria",
        "doc_prefixes": (),
        "patterns": {
            "greek_ancient": re.compile(r"(?:Κτησιβί|Κτησίβι)", re.I),
            "latin_medieval": re.compile(r"\bCtesibi\w*\b", re.I),
        },
    },
    {
        "id": "cato",
        "name": "Cato the Elder",
        "era_ce": -160,
        "region": "Italy / Rome",
        "doc_prefixes": ("0160BCECato",),
        "patterns": {
            "latin_medieval": re.compile(r"\bCat(?:o|onis|oni|onem|one)\b"),
        },
    },
    {
        "id": "nicander",
        "name": "Nicander of Colophon",
        "era_ce": -150,
        "region": "Anatolia / Colophon",
        "doc_prefixes": ("0150BCENicander",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:نيقندر|نيقندرس)"),
            "greek_ancient": re.compile(r"(?:Νίκανδρ|Νικάνδρ)", re.I),
            "latin_medieval": re.compile(r"\bNicand(?:er|r\w+)\b", re.I),
        },
    },
    {
        "id": "varro",
        "name": "Marcus Terentius Varro",
        "era_ce": -37,
        "region": "Italy / Rome",
        "doc_prefixes": ("0037BCEVarro",),
        "patterns": {
            "latin_medieval": re.compile(r"\bVarr(?:o|onis|oni|onem|one)\b"),
        },
    },
    {
        "id": "vitruvius",
        "name": "Vitruvius",
        "era_ce": -25,
        "region": "Italy / Rome",
        "doc_prefixes": ("0025BCEVitruvius",),
        "patterns": {
            "latin_medieval": re.compile(r"\bVitruvi\w*\b", re.I),
        },
    },
    {
        "id": "celsus",
        "name": "Aulus Cornelius Celsus",
        "era_ce": 35,
        "region": "Italy / Rome",
        "doc_prefixes": ("0035Celsus",),
        "patterns": {
            "latin_medieval": re.compile(r"\bCels(?:us|i|o|um)\b"),
        },
    },
    {
        "id": "hero",
        "name": "Hero of Alexandria",
        "era_ce": 60,
        "region": "Egypt / Alexandria",
        "doc_prefixes": ("0060HeroAlexandrinus",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:هيرن|إيرن)"),
            "greek_ancient": re.compile(r"(?:Ἥρων|Ηρων)"),
        },
    },
    {
        "id": "dioscorides",
        "name": "Pedanius Dioscorides",
        "era_ce": 65,
        "region": "Anatolia / Cilicia",
        "doc_prefixes": ("0065Dioscorides",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ديسقوريدوس|ديسقوريدس|دياسقوريدوس|دياسقوريدس|ديسقريدوس)"),
            "greek_ancient": re.compile(r"(?:Διοσκορίδ|Διοσκουρίδ)", re.I),
            "latin_medieval": re.compile(r"\bDioscorid\w*\b", re.I),
        },
    },
    {
        "id": "columella",
        "name": "Columella",
        "era_ce": 65,
        "region": "Hispania / Rome",
        "doc_prefixes": ("0065Columella",),
        "patterns": {
            "latin_medieval": re.compile(r"\bColumell\w*\b", re.I),
        },
    },
    {
        "id": "pliny",
        "name": "Pliny the Elder",
        "era_ce": 77,
        "region": "Italy / Rome",
        "doc_prefixes": ("0077Pliny",),
        "patterns": {
            "latin_medieval": re.compile(r"\bPlini\w*\b", re.I),
        },
    },
    {
        "id": "rufus",
        "name": "Rufus of Ephesus",
        "era_ce": 100,
        "region": "Ephesus / Egypt",
        "doc_prefixes": ("0100RufusEphesius",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:روفس|روفوس)"),
            "greek_ancient": re.compile(r"(?:Ῥοῦφ|Ῥούφ|Ροῦφ)", re.I),
            "latin_medieval": re.compile(r"\bRuf(?:us|i|o|um)\b"),
        },
    },
    {
        "id": "soranus",
        "name": "Soranus of Ephesus",
        "era_ce": 110,
        "region": "Ephesus / Rome",
        "doc_prefixes": ("0110Soranus",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:سورانوس|سورانس)"),
            "greek_ancient": re.compile(r"(?:Σωραν)", re.I),
            "latin_medieval": re.compile(r"\bSoran\w*\b", re.I),
        },
    },
    {
        "id": "galen",
        "name": "Galen of Pergamon",
        "era_ce": 200,
        "region": "Pergamon / Rome",
        "doc_prefixes": ("0200Galen",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:جالينوس|جالينس)"),
            "greek_ancient": re.compile(r"(?:Γαλην)", re.I),
            "latin_medieval": re.compile(r"\bGalen\w*\b", re.I),
        },
    },
    {
        "id": "oribasius",
        "name": "Oribasius of Pergamon",
        "era_ce": 360,
        "region": "Pergamon / Byzantium",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:أوريباسيوس|اوريباسيوس|أريباسيوس)"),
            "greek_ancient": re.compile(r"(?:Ὀρειβάσι|Ὀριβάσι)", re.I),
            "latin_medieval": re.compile(r"\bOribasi\w*\b", re.I),
        },
    },
    {
        "id": "paul_aegina",
        "name": "Paul of Aegina",
        "era_ce": 650,
        "region": "Alexandria / Byzantium",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:فولس|بولس الأجانيطي|فولوس)"),
        },
    },
    {
        "id": "apicius",
        "name": "Apicius",
        "era_ce": 400,
        "region": "Italy / Rome",
        "doc_prefixes": ("0400Apicius",),
        "patterns": {
            "latin_medieval": re.compile(r"\bApici\w*\b", re.I),
        },
    },
    {
        "id": "anthimus",
        "name": "Anthimus",
        "era_ce": 511,
        "region": "Gaul / Frankish Kingdom",
        "doc_prefixes": ("0511Anthimus",),
        "patterns": {},
    },
    {
        "id": "isidore",
        "name": "Isidore of Seville",
        "era_ce": 625,
        "region": "Hispania / Seville",
        "doc_prefixes": ("0625Isidore",),
        "patterns": {
            "latin_medieval": re.compile(r"\bIsidor\w*\b", re.I),
        },
    },
    {
        "id": "walafrid_strabo",
        "name": "Walafrid Strabo",
        "era_ce": 840,
        "region": "Germany / Reichenau",
        "doc_prefixes": ("0840WalafridStrabo",),
        "patterns": {},
    },
    {
        "id": "macer_floridus",
        "name": "Odo of Meung (Macer Floridus)",
        "era_ce": 1070,
        "region": "France / Loire Valley",
        "doc_prefixes": ("1070MacerFloridus",),
        "patterns": {},
    },
    # --- Premodern Islamicate & Judaeo-Arabic Authorities ---
    {
        "id": "jabir",
        "name": "Jābir ibn Ḥayyān",
        "era_ce": 800,
        "region": "Iraq / Kufa",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:جابر بن حيان|جابر بن حيّان)"),
        },
    },
    {
        "id": "masarjawayh",
        "name": "Māsarjawayh",
        "era_ce": 710,
        "region": "Iraq / Basra",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ماسرجويه|ماسرجيس)"),
        },
    },
    {
        "id": "ibn_masawayh",
        "name": "Yūḥannā ibn Māsawayh",
        "era_ce": 857,
        "region": "Iraq / Baghdad",
        "doc_prefixes": ("0243YuhannaIbnMasawayh",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن ماسويه|يوحنا بن ماسويه)"),
        },
    },
    {
        "id": "jahiz",
        "name": "al-Jāḥiẓ",
        "era_ce": 869,
        "region": "Iraq / Basra",
        "doc_prefixes": ("0255Jahiz",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:الجاحظ)"),
        },
    },
    {
        "id": "kindi",
        "name": "Yaʿqūb al-Kindī",
        "era_ce": 870,
        "region": "Iraq / Baghdad",
        "doc_prefixes": ("0256IbnIshaqKindi",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:يعقوب الكندي|أبو يوسف الكندي|قال الكندي)"),
        },
    },
    {
        "id": "hunayn",
        "name": "Ḥunayn ibn Isḥāq",
        "era_ce": 873,
        "region": "Iraq / Baghdad",
        "doc_prefixes": ("0259HunaynIbnIshaq",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:حنين بن إسحاق|حنين بن اسحاق|قال حنين|ذكر حنين)"),
        },
    },
    {
        "id": "tabari_ali",
        "name": "ʿAlī ibn Sahl al-Ṭabarī",
        "era_ce": 874,
        "region": "Tabaristan / Iraq",
        "doc_prefixes": ("0260IbnSahlTabari",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:علي بن ربن|ابن ربن الطبري|فردوس الحكمة)"),
        },
    },
    {
        "id": "ibn_wahshiyya",
        "name": "Ibn Waḥshiyya",
        "era_ce": 904,
        "region": "Iraq",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن وحشية|الفلاحة النبطية)"),
        },
    },
    {
        "id": "razi",
        "name": "Abū Bakr al-Rāzī (Rhazes)",
        "era_ce": 925,
        "region": "Persia / Rayy & Baghdad",
        "doc_prefixes": ("0313IbnZakariyyaRazi", "0313Razi"),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:الرازي|محمد بن زكريا|أبو بكر الرازي)"),
        },
    },
    {
        "id": "israili",
        "name": "Isḥāq ibn Sulaymān al-Isrāʾīlī",
        "era_ce": 932,
        "region": "Maghrib / Kairouan",
        "doc_prefixes": ("0320Israili",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:إسحاق بن سليمان|اسحاق بن سليمان|الإسرائيلي|ابن سليمان الإسرائيلي)"),
        },
    },
    {
        "id": "majusi",
        "name": "ʿAlī ibn al-ʿAbbās al-Majūsī",
        "era_ce": 994,
        "region": "Persia / Shiraz",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:المجوسي|علي بن العباس|كامل الصناعة)"),
        },
    },
    {
        "id": "ibn_jazzar",
        "name": "Ibn al-Jazzār",
        "era_ce": 1004,
        "region": "Maghrib / Kairouan",
        "doc_prefixes": ("0395IbnJazzar",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن الجزار)"),
        },
    },
    {
        "id": "zahrawi",
        "name": "Abū al-Qāsim al-Zahrāwī (Abulcasis)",
        "era_ce": 1013,
        "region": "al-Andalus / Córdoba",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:الزهراوي|أبو القاسم الزهراوي)"),
        },
    },
    {
        "id": "ibn_sina",
        "name": "Ibn Sīnā (Avicenna)",
        "era_ce": 1037,
        "region": "Persia / Central Asia",
        "doc_prefixes": ("0428IbnSina",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن سينا|الشيخ الرئيس|صاحب القانون)"),
        },
    },
    {
        "id": "biruni",
        "name": "Abū Rayḥān al-Bīrūnī",
        "era_ce": 1048,
        "region": "Central Asia / Ghazna",
        "doc_prefixes": ("0440AbuRayhanBiruni",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:البيروني|أبو الريحان)"),
        },
    },
    {
        "id": "ibn_badis",
        "name": "al-Muʿizz ibn Bādīs",
        "era_ce": 1062,
        "region": "Maghrib / Kairouan",
        "doc_prefixes": ("0454IbnBadisSanhaji",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن باديس|عمدة الكتاب)"),
        },
    },
    {
        "id": "ibn_bassal",
        "name": "Ibn Baṣṣāl",
        "era_ce": 1105,
        "region": "al-Andalus / Toledo",
        "doc_prefixes": ("0499IbnBassal",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن بصال|ابن بصّال)"),
        },
    },
    {
        "id": "ghafiqi",
        "name": "Abū Jaʿfar al-Ghāfiqī",
        "era_ce": 1165,
        "region": "al-Andalus / Córdoba",
        "doc_prefixes": (),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:الغافقي)"),
        },
    },
    {
        "id": "ibn_zuhr",
        "name": "Ibn Zuhr (Avenzoar)",
        "era_ce": 1162,
        "region": "al-Andalus / Seville",
        "doc_prefixes": ("0557IbnZuhr",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن زهر)"),
        },
    },
    {
        "id": "ibn_awwam",
        "name": "Ibn al-ʿAwwām",
        "era_ce": 1185,
        "region": "al-Andalus / Seville",
        "doc_prefixes": ("0580IbnCawwam",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن العوام)"),
        },
    },
    {
        "id": "shayzari",
        "name": "al-Shayzarī",
        "era_ce": 1193,
        "region": "Syria / Aleppo",
        "doc_prefixes": ("0590IbnNasrJalalDinShayzari",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:الشيزري)"),
        },
    },
    {
        "id": "ibn_rushd",
        "name": "Ibn Rushd (Averroes)",
        "era_ce": 1198,
        "region": "al-Andalus / Córdoba",
        "doc_prefixes": ("0595IbnRushdHafid",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن رشد)"),
        },
    },
    {
        "id": "maimonides",
        "name": "Mūsā ibn Maymūn (Maimonides)",
        "era_ce": 1204,
        "region": "al-Andalus / Egypt",
        "doc_prefixes": ("0601MusaIbnMaymun",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن ميمون|موسى بن ميمون)"),
        },
    },
    {
        "id": "ibn_baytar",
        "name": "Ibn al-Bayṭār",
        "era_ce": 1248,
        "region": "al-Andalus / Egypt & Syria",
        "doc_prefixes": ("0646IbnBaytarAndalusi",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن البيطار)"),
        },
    },
    {
        "id": "qazwini",
        "name": "Zakariyyā al-Qazwīnī",
        "era_ce": 1283,
        "region": "Iraq / Persia",
        "doc_prefixes": ("0682ZakariyaQazwini",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:القزويني)"),
        },
    },
    {
        "id": "ibn_nafis",
        "name": "Ibn al-Nafīs",
        "era_ce": 1288,
        "region": "Syria / Egypt",
        "doc_prefixes": ("0687IbnNafis",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن النفيس)"),
        },
    },
    {
        "id": "ibn_ukhuwwa",
        "name": "Ibn al-Ukhuwwa",
        "era_ce": 1329,
        "region": "Egypt / Cairo",
        "doc_prefixes": ("0729IbnUkhuwwa",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:ابن الأخوة|ابن الاخوة)"),
        },
    },
    {
        "id": "jaldaki",
        "name": "ʿIzz al-Dīn al-Jildakī",
        "era_ce": 1342,
        "region": "Egypt / Persia",
        "doc_prefixes": ("0753CizzDinJaldaki",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:الجلدكي)"),
        },
    },
    {
        "id": "antaki",
        "name": "Dāwūd al-Anṭākī",
        "era_ce": 1599,
        "region": "Syria / Egypt",
        "doc_prefixes": ("1008DawudAntaki",),
        "patterns": {
            "arabic_premodern": re.compile(r"(?:داود الأنطاكي|الأنطاكي)"),
        },
    },
)

_AUTH_BY_ID: dict[str, dict[str, Any]] = {a["id"]: a for a in AUTHORITIES}


def _slugify_author(raw: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (raw or "").lower()).strip("_")
    return s or "unknown_author"


def _humanize_openiti_author(prefix: str) -> str:
    # Strip leading 4-digit Hijri year and split CamelCase
    core = re.sub(r"^\d{3,4}(?:BCE)?", "", prefix).strip()
    if not core:
        return prefix
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", core)


def canonical_author_for_doc(doc: dict[str, Any]) -> tuple[str, str]:
    """Return (author_id, display_name) for a document row."""
    did = str(doc.get("doc_id") or "")
    st = str(doc.get("source_type") or "")
    if st == "genizah_pgp":
        return "cairo_genizah_archive", "Cairo Genizah Archive (Fustat)"

    for auth in AUTHORITIES:
        for pref in auth.get("doc_prefixes") or ():
            if did.startswith(pref):
                return auth["id"], auth["name"]

    raw_author = str(doc.get("author") or "").strip()
    if raw_author and raw_author.lower() not in {"unknown", "anonymous", ""}:
        # Prefer readable CamelCase prefix if author is Arabic-only? Keep both cleanly!
        pref = did.split(".")[0] if "." in did else did
        lat_hint = _humanize_openiti_author(pref)
        if any("\u0600" <= ch <= "\u06ff" for ch in raw_author) and lat_hint and lat_hint != pref:
            return _slugify_author(lat_hint), f"{lat_hint} ({raw_author})"
        return _slugify_author(raw_author), raw_author

    pref = did.split(".")[0] if "." in did else did
    human = _humanize_openiti_author(pref)
    return _slugify_author(human), human


def build_author_citation_network(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    force: bool = False,
) -> dict[str, Any]:
    """Build (and cache) the Author Index, Explicit Citation Graph & Vocabulary Affinity Graph."""
    cache_key = f"author_citations_v1:{domain}"
    sig = store.corpus_signature(domain)
    if not force:
        cached = store.get_cached(cache_key, sig)
        if cached is not None:
            return cached

    doc_rows = [
        dict(r)
        for r in store.conn.execute(
            """
            SELECT doc_id, title, author, date_ah, date_ce, region, genre,
                   source_type, discipline, token_count
            FROM documents
            WHERE domain = ?
            ORDER BY date_ce ASC NULLS LAST, doc_id
            """,
            (domain,),
        ).fetchall()
    ]

    # Map doc_id -> (author_id, author_name)
    doc_to_author: dict[str, str] = {}
    authors: dict[str, dict[str, Any]] = {}

    for d in doc_rows:
        aid, aname = canonical_author_for_doc(d)
        doc_to_author[d["doc_id"]] = aid
        if aid not in authors:
            auth_meta = _AUTH_BY_ID.get(aid)
            authors[aid] = {
                "author_id": aid,
                "name": aname,
                "in_corpus": True,
                "era_ce": auth_meta["era_ce"] if auth_meta else d.get("date_ce"),
                "era_ah": d.get("date_ah") if domain == "arabic_premodern" else None,
                "region": (auth_meta["region"] if auth_meta else "") or (d.get("region") or ""),
                "doc_count": 0,
                "token_count": 0,
                "disciplines": Counter(),
                "works": [],
                "cites_total": 0,
                "cited_by_total": 0,
                "cites_authors": 0,
                "cited_by_authors": 0,
            }
        a = authors[aid]
        a["doc_count"] += 1
        a["token_count"] += int(d.get("token_count") or 0)
        if d.get("discipline"):
            a["disciplines"][d["discipline"]] += 1
        if d.get("date_ce") is not None and (a["era_ce"] is None or d["date_ce"] < a["era_ce"]):
            a["era_ce"] = d["date_ce"]
        if not a["region"] and d.get("region"):
            a["region"] = d["region"]
        if len(a["works"]) < 40:
            a["works"].append(
                {
                    "doc_id": d["doc_id"],
                    "title": d["title"] or d["doc_id"],
                    "date_ah": d["date_ah"],
                    "date_ce": d["date_ce"],
                    "discipline": d["discipline"] or "medicine",
                    "source_type": d["source_type"] or "openiti",
                    "token_count": int(d.get("token_count") or 0),
                }
            )

    # Active explicit-citation patterns for this domain
    active_pats: list[tuple[str, re.Pattern[str]]] = []
    for auth in AUTHORITIES:
        pat = (auth.get("patterns") or {}).get(domain)
        if pat is not None:
            active_pats.append((auth["id"], pat))

    # Mine explicit author citations across passages (single linear pass!)
    cite_counts: Counter[tuple[str, str]] = Counter()
    cite_docs: dict[tuple[str, str], set[str]] = defaultdict(set)
    cite_samples: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    if active_pats:
        # Build combined pre-filter regex so 90%+ non-citing passages skip in C speed!
        combined = re.compile("|".join(f"(?:{p.pattern})" for _, p in active_pats), re.I if domain != "arabic_premodern" else 0)
        prows = store.conn.execute(
            """
            SELECT p.doc_id, p.seq_idx, p.raw_text
            FROM passages p
            JOIN documents d ON d.doc_id = p.doc_id
            WHERE d.domain = ?
            """,
            (domain,),
        )
        for r in prows:
            txt = r["raw_text"] or ""
            if not txt or not combined.search(txt):
                continue
            src_doc = r["doc_id"]
            src_auth = doc_to_author.get(src_doc)
            if not src_auth:
                continue
            seq_idx = int(r["seq_idx"])
            for target_id, pat in active_pats:
                if target_id == src_auth:
                    continue
                m = pat.search(txt)
                if not m:
                    continue
                hits_here = len(pat.findall(txt))
                key = (src_auth, target_id)
                cite_counts[key] += hits_here
                cite_docs[key].add(src_doc)
                if len(cite_samples[key]) < 3:
                    st_i = max(0, m.start() - 95)
                    en_i = min(len(txt), m.end() + 115)
                    snip = txt[st_i:en_i].replace("\n", " ").strip()
                    cite_samples[key].append(
                        {
                            "doc_id": src_doc,
                            "seq_idx": seq_idx,
                            "matched": m.group(0),
                            "snippet": snip,
                        }
                    )

    # Ensure cited external authorities (e.g. Galen/Dioscorides inside Arabic corpus!) appear as nodes
    for (src_id, dst_id), cnt in cite_counts.items():
        if dst_id not in authors:
            meta = _AUTH_BY_ID.get(dst_id, {})
            authors[dst_id] = {
                "author_id": dst_id,
                "name": meta.get("name", dst_id),
                "in_corpus": False,
                "era_ce": meta.get("era_ce"),
                "era_ah": None,
                "region": meta.get("region", ""),
                "doc_count": 0,
                "token_count": 0,
                "disciplines": Counter(),
                "works": [],
                "cites_total": 0,
                "cited_by_total": 0,
                "cites_authors": 0,
                "cited_by_authors": 0,
            }
        authors[src_id]["cites_total"] += cnt
        authors[src_id]["cites_authors"] += 1
        authors[dst_id]["cited_by_total"] += cnt
        authors[dst_id]["cited_by_authors"] += 1

    citation_edges = [
        {
            "src_author_id": src_id,
            "src_name": authors[src_id]["name"],
            "dst_author_id": dst_id,
            "dst_name": authors[dst_id]["name"],
            "citations": cnt,
            "citing_docs": len(cite_docs[(src_id, dst_id)]),
            "samples": cite_samples[(src_id, dst_id)],
        }
        for (src_id, dst_id), cnt in cite_counts.most_common(400)
    ]

    # Vocabulary affinity between in-corpus authors (from doc_edges)
    aff_weight: Counter[tuple[str, str]] = Counter()
    aff_shared: Counter[tuple[str, str]] = Counter()
    for er in store.conn.execute(
        "SELECT src_doc_id, dst_doc_id, weight, shared_cluster_count FROM doc_edges WHERE domain = ?",
        (domain,),
    ).fetchall():
        ua = doc_to_author.get(er["src_doc_id"])
        va = doc_to_author.get(er["dst_doc_id"])
        if not ua or not va or ua == va:
            continue
        pair = (ua, va) if ua < va else (va, ua)
        aff_weight[pair] += float(er["weight"] or 0.0)
        aff_shared[pair] = max(aff_shared[pair], int(er["shared_cluster_count"] or 0))

    affinity_edges = [
        {
            "author_a": ua,
            "name_a": authors[ua]["name"],
            "author_b": va,
            "name_b": authors[va]["name"],
            "weight": round(w, 2),
            "max_shared_clusters": aff_shared[(ua, va)],
        }
        for (ua, va), w in aff_weight.most_common(180)
        if aff_shared[(ua, va)] >= 3
    ]

    # Finalize serializable author list
    author_list: list[dict[str, Any]] = []
    for a in authors.values():
        discs = [k for k, _ in a["disciplines"].most_common()]
        author_list.append(
            {
                "author_id": a["author_id"],
                "name": a["name"],
                "in_corpus": a["in_corpus"],
                "era_ce": a["era_ce"],
                "era_ah": a["era_ah"],
                "region": a["region"],
                "doc_count": a["doc_count"],
                "token_count": a["token_count"],
                "disciplines": discs,
                "primary_discipline": discs[0] if discs else "medicine",
                "works": a["works"],
                "cites_total": a["cites_total"],
                "cited_by_total": a["cited_by_total"],
                "cites_authors": a["cites_authors"],
                "cited_by_authors": a["cited_by_authors"],
            }
        )

    author_list.sort(
        key=lambda x: (
            -(x["cited_by_total"] + x["cites_total"]),
            -x["doc_count"],
            -x["token_count"],
            x["name"],
        )
    )

    payload = {
        "domain": domain,
        "author_count": len(author_list),
        "in_corpus_authors": sum(1 for a in author_list if a["in_corpus"]),
        "cited_external_authorities": sum(1 for a in author_list if not a["in_corpus"]),
        "total_citations_mined": sum(e["citations"] for e in citation_edges),
        "citation_edge_count": len(citation_edges),
        "authors": author_list,
        "citation_edges": citation_edges,
        "affinity_edges": affinity_edges,
    }
    store.put_cached(cache_key, sig, payload)
    return payload


def get_author_profile(
    store: RediscoverStore,
    domain: str,
    author_id: str,
) -> dict[str, Any]:
    """Return a focused profile for a single author: works, outgoing citations, incoming citations & vocab peers."""
    net = build_author_citation_network(store, domain=domain)
    author = next((a for a in net["authors"] if a["author_id"] == author_id), None)
    if not author:
        raise ValueError(f"Author '{author_id}' not found in '{domain}'")

    outgoing = [e for e in net["citation_edges"] if e["src_author_id"] == author_id]
    incoming = [e for e in net["citation_edges"] if e["dst_author_id"] == author_id]
    peers = []
    for ae in net["affinity_edges"]:
        if ae["author_a"] == author_id:
            peers.append({"author_id": ae["author_b"], "name": ae["name_b"], "weight": ae["weight"], "shared_clusters": ae["max_shared_clusters"]})
        elif ae["author_b"] == author_id:
            peers.append({"author_id": ae["author_a"], "name": ae["name_a"], "weight": ae["weight"], "shared_clusters": ae["max_shared_clusters"]})
    peers.sort(key=lambda x: -x["weight"])

    return {
        "author": author,
        "cites": outgoing,
        "cited_by": incoming,
        "vocabulary_peers": peers[:15],
    }
