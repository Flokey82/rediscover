"""Recipe, Method & Technical Process Sifter + Cross-Manuscript Variant Family Evolution Engine.

Extracts procedural knowledge units (medical remedies, culinary recipes, alchemical procedures,
ink/dye/pigment formulas, metallurgy/craft methods, perfumes, agronomy processes) across Arabic,
Greek, Latin & technical corpora, clusters near-identical and modified variants via IDF-weighted
material + operation-sequence similarity, computes chronological mutation diffs (+Added, -Dropped,
Substitutions, Category Drift), and supports on-demand Lemonade evolutionary analysis.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any


def _strip_diacritics(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")

from rediscover.core.store import RediscoverStore

PROCEDURE_CATEGORIES: tuple[dict[str, str], ...] = (
    {"id": "medical_treatment", "label": "Medical Remedy / Treatment", "short": "Medical", "icon": "🧪", "color": "#58a6ff"},
    {"id": "culinary_recipe", "label": "Culinary Recipe / Beverage", "short": "Cooking", "icon": "🍲", "color": "#f0883e"},
    {"id": "alchemical_procedure", "label": "Alchemical / Chemical Process", "short": "Alchemy/Chem", "icon": "⚗️", "color": "#bc8cff"},
    {"id": "ink_dye_pigment", "label": "Ink, Dye, Pigment & Glass", "short": "Ink/Dye/Pigment", "icon": "🎨", "color": "#39c5cf"},
    {"id": "metallurgy_craft", "label": "Metallurgy, Alloy & Workshop Craft", "short": "Metallurgy/Craft", "icon": "🔨", "color": "#ff7b72"},
    {"id": "perfume_oil", "label": "Perfume, Oil & Aromatic Distillate", "short": "Perfume/Oil", "icon": "🌸", "color": "#f778ba"},
    {"id": "agronomy_method", "label": "Agronomy, Grafting & Preservation", "short": "Agronomy", "icon": "🌾", "color": "#3fb950"},
    {"id": "ritual_magic_protocol", "label": "Ritual, Magic & Liturgy", "short": "Ritual/Magic", "icon": "🕯️", "color": "#d2a8ff"},
    {"id": "civic_festival_protocol", "label": "Festival, Ceremony & Civic Plan", "short": "Civic/Festival", "icon": "🏛️", "color": "#e3b341"},
    {"id": "legal_admin_protocol", "label": "Legal, Charter & Admin Procedure", "short": "Legal/Admin", "icon": "📜", "color": "#79c0ff"},
    {"id": "astronomy_math_algorithm", "label": "Astronomy, Calendar & Computation", "short": "Astro/Math", "icon": "🌙", "color": "#a5d6ff"},
    {"id": "engineering_construction", "label": "Engineering & Construction Method", "short": "Engineering", "icon": "⚙️", "color": "#ffa657"},
    {"id": "general_instruction", "label": "General Multi-Step Instruction", "short": "Protocol", "icon": "📋", "color": "#8b949e"},
)
PROC_CAT_MAP: dict[str, dict[str, str]] = {c["id"]: c for c in PROCEDURE_CATEGORIES}

# Domain-specific procedural opener / imperative & dosage cues
_OPENER_RE: dict[str, re.Pattern[str]] = {
    "arabic_premodern": re.compile(
        r"(?:يؤخذ|يوخذ|خذ\s|صفة\s|صنعة\s|عمل\s|باب\s+في\s+عمل|باب\s+عمل|تركيب\s|نسخة\s|دواء\s+ينفع|طلاء\s+لل|معجون\s|شراب\s|كحل\s|مرهم\s|مداد\s|حبر\s|صباغ\s|إرسال\s+العلق|ارسال\s+العلق|يرسل\s+العلق|يطرح\s+العلق|بالعلق|بالحجامة|بالفصد)"
    ),
    "greek_ancient": re.compile(
        r"(?:\bλαβ[εέὼώ]|\bσκευασ|\bσύνθεσι|\bσυντίθ|\bμίξον|\bτρίψας|\bἑψήσας|\bἔμπλαστρ|\bκολλύρι|\bἀντίδοτ|\bκατάπλασμ|\bφλεβοτομ|\bσικύ[αη]|\bβδέλλ(?:α|αι|η|ῃ|ας|αν|ων)\b)",
        re.I,
    ),
    "latin_medieval": re.compile(
        r"\b(?:recipe|accipe|accipies|compositio|confectio|modus|sic\s+fac|teres|misce|coques|decoque|tempera|unguentum|emplastrum|conditum|liquamen|phlebotom\w*|cucurbitul\w*|hirud(?:o|in\w*)|sanguisug\w*)\b",
        re.I,
    ),
    "sanskrit_ayurveda": re.compile(
        r"\b(?:kvātha|kaṣāya|cūrṇa|ghṛta|taila|lepa|kalka|bhasma|piṣṭi|guṭikā|vaṭī|avaleha|āsava|ariṣṭa|añjana|marday\w*|bhāvay\w*|sveday\w*|pācay\w*|puṭa\w*|yantra\w*|raktamokṣa\w*|jalauk\w*)\b",
        re.I,
    ),
    "historical_technical": re.compile(
        r"\b(?:take\s|melt|calcine|distill|grind|dissolve|assay|cupel|temper|boil|mix|sublime|roast|smelt|steep|"
        r"assemble|proclaim|sacrifice|offer|purify|consecrate|procession|perform|prepare|recite|distribute|"
        r"libation|incense|festival|ordinance|ritual|namburbi|bit\s+rimki|eclipse|banquet|burnish|knead)\b",
        re.I,
    ),
}

_MEASURE_RE: dict[str, re.Pattern[str]] = {
    "arabic_premodern": re.compile(
        r"(?:درهم|دراهم|مثقال|مثاقيل|أوقية|اوقية|أواق|رطل|أرطال|جزء|أجزاء|اجزاء|نصف|ربع|ثلث|دانق|دوانيق|قيراط|كف|قبضة|أصابع)"
    ),
    "greek_ancient": re.compile(
        r"(?:\bδραχμ|\bοὐγκί|\bοὐγγί|\bλίτρ|\bκοτύλ|\bμέρος|\bμέρη|\bἥμισυ|\bὀβολ|\bξέστ)",
        re.I,
    ),
    "latin_medieval": re.compile(
        r"\b(?:unci\w*|libr\w*|drachm\w*|denari\w*|partes|pars|sextari\w*|cyath\w*|pond\w*|manipul\w*|modiu\w*)\b",
        re.I,
    ),
    "sanskrit_ayurveda": re.compile(
        r"\b(?:pala\w*|karṣa\w*|tolaka\w*|māṣa\w*|bhāga\w*|prastha\w*|kuḍava\w*|droṇa\w*|āḍhaka\w*|guñjā\w*|sama\w*bhāga\w*|ardha\w*)\b",
        re.I,
    ),
    "historical_technical": re.compile(
        r"\b(?:ounce|ounces|pound|pounds|dram|part|parts|grain|grains|measure|drachma\w*|shilling\w*|"
        r"three\s+days|fourteen\s+days|fifteen\s+days|twenty\s+days|eight\s+days|seven|nine|twelve|twenty-seven|"
        r"half|quarter|two-thirds|one\s+third|three\s+times|two\s+hours|twelfth\s+day|fourteenth\s+day|nineteenth|twentieth)\b",
        re.I,
    ),
}

# Universal ordered operation primitives (shared across Arabic, Greek, Latin, Sanskrit & English!)
OPERATION_RULES: tuple[tuple[str, dict[str, re.Pattern[str]]], ...] = (
    ("GRIND", {
        "arabic_premodern": re.compile(r"(?:يدق|يسحق|يطحن|ينخل|سحقا|دقا|مسحوق)"),
        "greek_ancient": re.compile(r"(?:\bτρίβ|\bτρίψ|\bλειώ|\bλεαίν|\bκόψ|\bκοπτ)", re.I),
        "latin_medieval": re.compile(r"\b(?:ter\w+|contund\w*|pist\w*|pulver\w*|mol\w+)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:marday\w*|peṣay\w*|cūrṇay\w*|cūrṇa\w*|kalka\w*|khalva\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:grind|pound|pulveriz\w*|crush)\b", re.I),
    }),
    ("DISSOLVE_STEEP", {
        "arabic_premodern": re.compile(r"(?:ينقع|يذاب|يحل|يبل|يغمر|يخمر)"),
        "greek_ancient": re.compile(r"(?:\bβρέξ|\bδιαλύ|\bτήκ|\bἐμβρέχ)", re.I),
        "latin_medieval": re.compile(r"\b(?:macer\w*|infund\w*|dissolv\w*|moll\w+)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:bhāvay\w*|bhāvanā\w*|plāvay\w*|kṣālay\w*|sicya\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:dissolve|steep|soak|macerate)\b", re.I),
    }),
    ("MIX", {
        "arabic_premodern": re.compile(r"(?:يخلط|يعجن|يمزج|يداف|يضرب|يلت)"),
        "greek_ancient": re.compile(r"(?:\bμίγ|\bμίξ|\bἀναμί|\bφύρ|\bδεύ)", re.I),
        "latin_medieval": re.compile(r"\b(?:misc\w*|commisc\w*|temper\w*|subig\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:miśray\w*|yojay\w*|saṃyoj\w*|ekīkṛ\w*|aloḍy\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:mix|blend|knead|combine)\b", re.I),
    }),
    ("BOIL_HEAT", {
        "arabic_premodern": re.compile(r"(?:يطبخ|يغلي|يفور|ينضج|على نار|بنار|يسخن|يوقد)"),
        "greek_ancient": re.compile(r"(?:\bἕψ|\bἑψ|\bζέσ|\bθερμαίν|\bπυρ[οόώ])", re.I),
        "latin_medieval": re.compile(r"\b(?:coqu\w*|decoqu\w*|ferve\w*|bulli\w*|ign\w+)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:pac\w*|pācay\w*|kvath\w*|kvāth\w*|sveday\w*|tāpay\w*|mandāgni\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:boil|simmer|heat|cook|fire)\b", re.I),
    }),
    ("CALCINE_ROAST", {
        "arabic_premodern": re.compile(r"(?:يكلس|يحرق|يقلى|يشوى|محرق|مكلس|تشميع)"),
        "greek_ancient": re.compile(r"(?:\bκαύσ|\bκεκαυ|\bφρύγ|\bὀπτή|\bὀπτῶ)", re.I),
        "latin_medieval": re.compile(r"\b(?:ur\w+|combur\w*|torre\w*|ass\w+|calcin\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:puṭa\w*|bhasm\w*|māraṇa\w*|jāraṇa\w*|dah\w*|bharjay\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:calcine|roast|burn|char)\b", re.I),
    }),
    ("DISTILL_SUBLIME", {
        "arabic_premodern": re.compile(r"(?:يقطر|تقطير|يصعد|تصعيد|أنبيق|انبيق|قرعة|أثال)"),
        "greek_ancient": re.compile(r"(?:\bἄμβιξ|\bσταλάζ|\bἀποστάζ)", re.I),
        "latin_medieval": re.compile(r"\b(?:destill\w*|distill\w*|sublim\w*|alembic\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:pātana\w*|ūrdhvapāt\w*|adhaḥpāt\w*|tiryakpāt\w*|yantra\w*|mūṣā\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:distill\w*|sublim\w*|alembic|retort)\b", re.I),
    }),
    ("MELT_SMELT", {
        "arabic_premodern": re.compile(r"(?:يسبك|سبك|بواتق|بوتقة|كور|يصهر|إذابة)"),
        "greek_ancient": re.compile(r"(?:\bχωνεύ|\bτήκ|\bχώνη|\bκάμιν)", re.I),
        "latin_medieval": re.compile(r"\b(?:fund\w*|liquefac\w*|confl\w*|fornac\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:drāvay\w*|dhmā\w*|mūṣā\w*|koṣṭhī\w*|galay\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:smelt|melt|cupel|crucible|furnace|fuse)\b", re.I),
    }),
    ("STRAIN_FILTER", {
        "arabic_premodern": re.compile(r"(?:يصفى|يصفي|يعصر|يروق|خرقة|مصفاة)"),
        "greek_ancient": re.compile(r"(?:\bδιηθ|\bἐκθλίβ|\bπιέζ)", re.I),
        "latin_medieval": re.compile(r"\b(?:col\w+|percol\w*|exprim\w*|cribr\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:vastrapūt\w*|pūt\w*|galit\w*|niṣpīḍ\w*|svarasa\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:strain|filter|press|sieve)\b", re.I),
    }),
    ("DYE_COAT", {
        "arabic_premodern": re.compile(r"(?:يصبغ|صباغ|يطلي|طلاء|تذهيب|يلون|يكتب به|مداد)"),
        "greek_ancient": re.compile(r"(?:\bβάπτ|\bχρώζ|\bχρί[εσ]|\bἀλείφ)", re.I),
        "latin_medieval": re.compile(r"\b(?:ting\w*|tinct\w*|color\w*|inlin\w*|oblin\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:lepay\w*|pralep\w*|rañjay\w*|vedh\w*|abhyaṅg\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:dye|tint|gild|coat|paint|stain)\b", re.I),
    }),
    ("DRY_COOL", {
        "arabic_premodern": re.compile(r"(?:يجفف|يبرد|في الظل|في الشمس|يترك|يجمد)"),
        "greek_ancient": re.compile(r"(?:\bξηραίν|\bψύχ|\bἡλι[οόώ])", re.I),
        "latin_medieval": re.compile(r"\b(?:sicc\w*|refriger\w*|sole|umbr\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:śoṣay\w*|śīt\w*|ātapa\w*|chāyā\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:dry|cool|cure|solidify)\b", re.I),
    }),
    ("APPLY_ADMINISTER", {
        "arabic_premodern": re.compile(r"(?:يشرب|يكتحل|يضمد|يحتمل|يتغرغر|يسعط|يدهن|يأكل|يؤكل)"),
        "greek_ancient": re.compile(r"(?:\bπίν|\bἐπιχρί|\bκαταπλάσσ|\bἐνστάζ|\bδίδου)", re.I),
        "latin_medieval": re.compile(r"\b(?:bib\w+|inung\w*|impon\w*|fove\w*|ed\w+|sum\w+)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:pāyay\w*|pib\w*|bhakṣay\w*|nasya\w*|basti\w*|añjan\w*|lihy\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:apply|drink|ingest|anoint|pour)\b", re.I),
    }),
    ("BLOODLET_LEECH", {
        "arabic_premodern": re.compile(
            r"(?:يفصد|بفصد|بالفصد|الفصد|فصد\s|فصادة|الحجامة|بالحجامة|حجامة|يحجم|إرسال\s+العلق|ارسال\s+العلق|يرسل\s+العلق|يطرح\s+العلق|طرح\s+العلق|وضع\s+العلق|يوضع\s+العلق|تعليق\s+العلق|استعمال\s+العلق|يمص\s+العلق|بالعلق(?=\s|[،.,؛:]|$)|إخراج\s+الدم)"
        ),
        "greek_ancient": re.compile(
            r"(?:\bφλεβοτομ|\bσικύ[αη]|\bσικυ[αά]ζ|\bβδέλλ(?:α|αι|η|ῃ|ας|αν|ων)\b)",
            re.I,
        ),
        "latin_medieval": re.compile(
            r"\b(?:phlebotom\w*|venae?\s*sect\w*|sanguin\w*\s+(?:mitt|detrah|minu)\w*|cucurbitul\w*|hirud(?:o|in\w*)|sanguisug\w*)\b",
            re.I,
        ),
        "sanskrit_ayurveda": re.compile(
            r"\b(?:raktamokṣa\w*|sirāvyadh\w*|jalauk\w*|alābu\w*|śṛṅg\w*rakt\w*)\b",
            re.I,
        ),
        "historical_technical": re.compile(
            r"\b(?:bloodlet\w*|phlebotom\w*|venesect\w*|leech\w*|cupping)\b",
            re.I,
        ),
    }),
    ("INVOKE_RECITE", {
        "arabic_premodern": re.compile(r"(?:يقرأ|يتلو|يعزم|عزيمة|رقية|يرقي|يدعو|قسم|يقسم)"),
        "greek_ancient": re.compile(r"(?:\bἐπικαλ|\bἐπῳδ|\bλέγε\b|\bεὖχ|\bὁρκίζ)", re.I),
        "latin_medieval": re.compile(r"\b(?:invoc\w*|recit\w*|carmen|incant\w*|orati\w*|coniur\w*|dic\s+ter)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:mantra\w*|japa\w*|stotra\w*|uccāray\w*|svāhā|namaḥ)\b", re.I),
        "historical_technical": re.compile(r"\b(?:invoke|recite|chant|conjure|pronounce|proclaim)\b", re.I),
    }),
    ("INSCRIBE_SEAL", {
        "arabic_premodern": re.compile(r"(?:يكتب|ينقش|طلسم|خاتم|يختم|وفق|حرز|رقعة)"),
        "greek_ancient": re.compile(r"(?:\bγράψ|\bγράφ|\bχαράξ|\bσφραγίζ|\bφυλακτήρι)", re.I),
        "latin_medieval": re.compile(r"\b(?:scrib\w*|inscrib\w*|sigill\w*|character\w*|breve|amulet\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:likh\w*|yantra\w*|kavaca\w*|mudrā\w*|dhāray\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:inscribe|engrave|seal|write\s+upon|carve|stamp)\b", re.I),
    }),
    ("PURIFY_CONSECRATE", {
        "arabic_premodern": re.compile(r"(?:يتطهر|طهارة|يبخر|بخور|يغتسل|تقديس|يصوم)"),
        "greek_ancient": re.compile(r"(?:\bἁγν|\bκαθαρ|\bθυμι|\bθύ[εοω]|\bσπένδ)", re.I),
        "latin_medieval": re.compile(r"\b(?:purific\w*|consecr\w*|lustra\w*|suffumig\w*|benedic\w*|ieiun\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:śuddhi\w*|śodhan\w*|dhūpa\w*|homa\w*|snāna\w*|pūjā\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:purify|consecrate|fumigate|anoint|fast|bless|sanctify)\b", re.I),
    }),
    ("PROCESSION_GATHER", {
        "arabic_premodern": re.compile(r"(?:موكب|يجتمع|محفل|عيد|احتفال|موسم|يزين|ينادي)"),
        "greek_ancient": re.compile(r"(?:\bπομπ|\bἑορτ|\bπανήγυρ|\bσυνάγ|\bθυσί)", re.I),
        "latin_medieval": re.compile(r"\b(?:pompa\w*|fest\w*|ludi\b|convivi\w*|processi\w*|congreg\w*|sollemn\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:utsava\w*|yātrā\w*|sabhā\w*|samāja\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:procession|festival|assemble|gather|parade|banquet|proclaim|stage)\b", re.I),
    }),
    ("SCHEDULE_TIME", {
        "arabic_premodern": re.compile(r"(?:ساعة|طالع|هلال|بدر|أول الشهر|ليلة|فجر|شروق)"),
        "greek_ancient": re.compile(r"(?:\bσελήν|\bὥρ[αη]|\bνουμηνί|\bἀνατολ|\bἡμέρ)", re.I),
        "latin_medieval": re.compile(r"\b(?:kalend\w*|idib\w*|nonis|luna\w*|hora\w*|solstiti\w*|die\s+\w+)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:muhūrta\w*|tithi\w*|nakṣatra\w*|pūrṇimā\w*|amāvāsyā\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:schedule|day\s+before|new\s+moon|full\s+moon|hour\s+of|dawn|calendar|eve\s+of)\b", re.I),
    }),
    ("ALLOCATE_PROVISION", {
        "arabic_premodern": re.compile(r"(?:ينفق|نفقة|جراية|يوزع|يفرض|خراج|رزق|يعد)"),
        "greek_ancient": re.compile(r"(?:\bχορηγ|\bδαπάν|\bδιανομ|\bμερίζ|\bπαρέχ)", re.I),
        "latin_medieval": re.compile(r"\b(?:expens\w*|distrib\w*|assign\w*|provis\w*|stipendi\w*|tribut\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:dāna\w*|dakṣiṇā\w*|bhāga\w*|vyaya\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:allocate|provision|budget|distribute|supply|requisition|assign)\b", re.I),
    }),
    ("SWEAR_WITNESS", {
        "arabic_premodern": re.compile(r"(?:يشهد|شهود|عقد|وثيقة|إقرار|يمين|يحلف|قاضي)"),
        "greek_ancient": re.compile(r"(?:\bμάρτυ|\bὅρκ|\bσυνθήκ|\bψηφίσμ|\bσυμβόλ)", re.I),
        "latin_medieval": re.compile(r"\b(?:testes|testimoni\w*|iurament\w*|charta\w*|pact\w*|decret\w*|notari\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:sākṣi\w*|śapatha\w*|lekhy\w*|vyavahāra\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:witness|swear|oath|notarize|ratify|decree|attest|charter)\b", re.I),
    }),
    ("MEASURE_COMPUTE", {
        "arabic_premodern": re.compile(r"(?:يحسب|حساب|جدول|إسطرلاب|اسطرلاب|درجة|دقيقة|يضرب|يقسم)"),
        "greek_ancient": re.compile(r"(?:\bλογισμ|\bἀριθμ|\bμοῖρ|\bκανών|\bμετρ)", re.I),
        "latin_medieval": re.compile(r"\b(?:comput\w*|calcul\w*|tabul\w*|gradu\w*|mensur\w*|astrolab\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:gaṇita\w*|sūtra\w*|bhāga\w*|liptā\w*|jyā\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:compute|calculate|tabulate|measure|survey|triangulate|calibrate)\b", re.I),
    }),
)

# Canonical multilingual base materials (strict word boundaries to prevent substring false positives!)
_AB = r"(?<![\u0621-\u064A])"
BASE_MATERIALS: tuple[tuple[str, str, dict[str, re.Pattern[str]]], ...] = (
    ("honey", "Honey", {
        "arabic_premodern": re.compile(rf"{_AB}(?:عسل|العسل|بعسل|وعسل)"),
        "greek_ancient": re.compile(r"\bμέλι(?:τος|τι|τα)?\b|\bμελιτ", re.I),
        "latin_medieval": re.compile(r"\bmel(?:lis|le|li|la)?\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:madhu\w*|kṣaudra\w*|mākṣika\w*)\b", re.I),
    }),
    ("sugar", "Cane Sugar", {
        "arabic_premodern": re.compile(rf"{_AB}(?:سكر|السكر|وسكر|طبرزد|فانيذ)"),
        "greek_ancient": re.compile(r"\bσάκχαρ", re.I),
        "latin_medieval": re.compile(r"\b(?:sacchar\w*|zuccar\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:śarkarā\w*|sitā\w*|guḍa\w*|khaṇḍa\w*)\b", re.I),
    }),
    ("vinegar", "Vinegar", {
        "arabic_premodern": re.compile(rf"{_AB}(?:الخل|بخل|وخل|خل\s+خمر|خل\s+ثقيف|خل\s+حاذق|خل)(?=\s|[،.,؛:]|$)"),
        "greek_ancient": re.compile(r"\bὄξ(?:ος|ους|ει|η|ύμελι)\b", re.I),
        "latin_medieval": re.compile(r"\bacet\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:kāñjika\w*|śukta\w*|cukra\w*|āranāla\w*)\b", re.I),
    }),
    ("wine", "Wine", {
        "arabic_premodern": re.compile(rf"{_AB}(?:خمر|الخمر|بخمر|نبيذ|شراب\s+عتيق)"),
        "greek_ancient": re.compile(r"\bοἶν\w*|\bοἴν\w*", re.I),
        "latin_medieval": re.compile(r"\bvin(?:um|i|o|is)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:surā\w*|madya\w*|āsava\w*|ariṣṭa\w*|sīdhu\w*)\b", re.I),
    }),
    ("olive_oil", "Olive Oil", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زيت|الزيت|بزيت|وزيت|زيتون)"),
        "greek_ancient": re.compile(r"\bἔλαι\w*|\bἐλαί\w*", re.I),
        "latin_medieval": re.compile(r"\bole(?:um|i|o)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:eraṇḍataila\w*|taila\w*)\b", re.I),
    }),
    ("sesame_oil", "Sesame Oil", {
        "arabic_premodern": re.compile(rf"{_AB}(?:شيرج|الشيرج|دهن\s+الحل|سمسم|السمسم)"),
        "greek_ancient": re.compile(r"\bσήσαμ\w*|\bσησαμ\w*", re.I),
        "latin_medieval": re.compile(r"\bsesam\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:tilataila\w*|tila\w*)\b", re.I),
    }),
    ("rosewater", "Rosewater / Rose", {
        "arabic_premodern": re.compile(rf"{_AB}(?:[وب]?ماء\s+ورد|[وب]?ماء\s+الورد|[وب]?دهن\s+الورد|ورد\s+أحمر|الورد\s+الأحمر|جوري)"),
        "greek_ancient": re.compile(r"\bῥόδ(?:ον|ου|ων|α|ινον|ίνου)|\bῥοδίν\w*", re.I),
        "latin_medieval": re.compile(r"\bros(?:a|ae|arum|ace\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:śatapatrī\w*|taruṇī\w*)\b", re.I),
    }),
    ("salt", "Salt", {
        "arabic_premodern": re.compile(rf"{_AB}(?:ملح|الملح|بملح|وملح|اندراني|أندراني)"),
        "greek_ancient": re.compile(r"\bἅλ(?:ς|ὸς|ὶ|α|ῶν|ας|ασί)\b|\bἁλ(?:ὸς|ὶ|ῶν|ασί)\b", re.I),
        "latin_medieval": re.compile(r"\bsal(?:is|e|em)?\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:saindhava\w*|lavaṇa\w*|sauvarcala\w*|viḍa\w*)\b", re.I),
    }),
    ("wax", "Beeswax", {
        "arabic_premodern": re.compile(rf"{_AB}(?:شمع|الشمع|بشمع|وشمع|موم)"),
        "greek_ancient": re.compile(r"\bκηρ(?:ὸς|οῦ|ῷ|ὸν|ωτ)\w*", re.I),
        "latin_medieval": re.compile(r"\bcer(?:a|ae|am)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:madhūcchiṣṭa\w*|siktha\w*)\b", re.I),
    }),
    ("gum_arabic", "Gum Arabic", {
        "arabic_premodern": re.compile(rf"{_AB}(?:صمغ|الصمغ|بصمغ|وصمغ)"),
        "greek_ancient": re.compile(r"\bκόμμ\w*", re.I),
        "latin_medieval": re.compile(r"\bgumm\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:babbūla\w*|niryāsa\w*)\b", re.I),
    }),
    ("alum", "Alum", {
        "arabic_premodern": re.compile(rf"{_AB}(?:الشب|بشب|وشب|شب\s+يماني|شب\s+أبيض|شب\s+مدور|شب\s+رطب)"),
        "greek_ancient": re.compile(r"\bστυπτηρί\w*", re.I),
        "latin_medieval": re.compile(r"\balum(?:en|in\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:sphaṭikā\w*|tuvarī\w*|saurāṣṭrī\w*)\b", re.I),
    }),
    ("vitriol", "Vitriol / Copperas", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زاج|الزاج|وزاج|بزاج|قلقنت|قلقطار|قلفطار)"),
        "greek_ancient": re.compile(r"\bχάλκανθ\w*|\bχαλκίτ\w*|\bμίσυ\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:chalcanth\w*|atrament\w*|vitriol\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:kāsīsa\w*|tuttha\w*|sasyaka\w*)\b", re.I),
    }),
    ("gallnut", "Oak Gallnut", {
        "arabic_premodern": re.compile(rf"{_AB}(?:عفص|العفص|وعفص|بعفص)"),
        "greek_ancient": re.compile(r"\bκηκί[δσ]\w*", re.I),
        "latin_medieval": re.compile(r"\bgall(?:a|ae|am|is)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:māyāphala\w*|mājūphala\w*)\b", re.I),
    }),
    ("sulfur", "Sulfur", {
        "arabic_premodern": re.compile(rf"{_AB}(?:كبريت|الكبريت|وكبريت|بكبريت)"),
        "greek_ancient": re.compile(r"\bθεί(?:ου|ῳ|ον)\s+(?:ἀπύρ|ἄπυρ)|\bθεῖον\s+ἄπυρον", re.I),
        "latin_medieval": re.compile(r"\b(?:sulphur\w*|sulfur\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:gandhaka\w*|bali\w*)\b", re.I),
    }),
    ("mercury", "Mercury / Quicksilver", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زئبق|الزئبق|زيبق|الزيبق)"),
        "greek_ancient": re.compile(r"\bὑδράργυρ\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:argentum\s+vivum|hydrargyr\w*|mercuri\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:pārada\w*|sūta\w*|rasendra\w*|rasarāja\w*)\b", re.I),
    }),
    ("borax", "Borax / Natron", {
        "arabic_premodern": re.compile(rf"{_AB}(?:بورق|البورق|وبورق|تنكار|نطرون|النطرون)"),
        "greek_ancient": re.compile(r"\bνίτρ\w*|\bλίτρ(?:ου|ον|ῳ)\b", re.I),
        "latin_medieval": re.compile(r"\b(?:nitr(?:um|i|o)|borac\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:ṭaṅkaṇa\w*|saubhāgya\w*|kṣāra\w*)\b", re.I),
    }),
    ("sal_ammoniac", "Sal Ammoniac", {
        "arabic_premodern": re.compile(rf"{_AB}(?:نوشادر|النوشادر|نشادر|النشادر)"),
        "greek_ancient": re.compile(r"\bἀμμωνιακ\w*", re.I),
        "latin_medieval": re.compile(r"\bammoniac\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:navasāra\w*|narāsāra\w*|cūlikālavaṇa\w*)\b", re.I),
    }),
    ("cinnabar", "Cinnabar / Vermilion", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زنجفر|الزنجفر|سنجفر|السنجفر)"),
        "greek_ancient": re.compile(r"\bκιννάβαρ\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:cinnabar\w*|minium|minii)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:hiṅgula\w*|darada\w*|mleccha\w*)\b", re.I),
    }),
    ("verdigris", "Verdigris", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زنجار|الزنجار|وزنجار|بزنجار)"),
        "greek_ancient": re.compile(r"\bἰ(?:ὸς|οῦ|ῷ|ὸν)\s+χαλκ|\bξυστ\w*\s+ἰ(?:ὸς|οῦ|ὸν)\b|\bἰὸς\s+ξυστός\b", re.I),
        "latin_medieval": re.compile(r"\baerug\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:tāmramala\w*|pittala\w*)\b", re.I),
    }),
    ("arsenic_orpiment", "Orpiment / Realgar", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زرنيخ|الزرنيخ|وزرنيخ|بزرنيخ)"),
        "greek_ancient": re.compile(r"\bἀρσενικ\w*|\bσανδαράχ\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:auripigment\w*|sandarac\w*|arsenic\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:haritāla\w*|tāla\w*|manaḥśilā\w*|śilā\w*)\b", re.I),
    }),
    ("indigo", "Indigo", {
        "arabic_premodern": re.compile(rf"{_AB}(?:نيلج|النيلج|نيلة|النيلة|الوسمة)"),
        "greek_ancient": re.compile(r"\bἰνδικ(?:ὸν|οῦ|ῷ)\b", re.I),
        "latin_medieval": re.compile(r"\bindic(?:um|i|o)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:nīlī\w*|nīlinī\w*)\b", re.I),
    }),
    ("lapis_lazuli", "Lapis Lazuli", {
        "arabic_premodern": re.compile(rf"{_AB}(?:لازورد|اللازورد)"),
        "greek_ancient": re.compile(r"\bκυαν\w*|\bσάπφειρ\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:caerule\w*|lazul\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:rājāvarta\w*|vaidūrya\w*)\b", re.I),
    }),
    ("saffron", "Saffron", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زعفران|الزعفران|وزعفران|بزعفران)"),
        "greek_ancient": re.compile(r"\bκρόκ(?:ος|ου|ῳ|ον|ινον|ίνου)\b", re.I),
        "latin_medieval": re.compile(r"\bcroc(?:um|i|o|us)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:kuṅkuma\w*|kāśmīra\w*)\b", re.I),
    }),
    ("camphor", "Camphor", {
        "arabic_premodern": re.compile(rf"{_AB}(?:كافور|الكافور|وكافور|بكافور)"),
        "greek_ancient": re.compile(r"\bκαφουρ\w*", re.I),
        "latin_medieval": re.compile(r"\bcamphor\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:karpūra\w*|ghanasāra\w*)\b", re.I),
    }),
    ("musk", "Musk", {
        "arabic_premodern": re.compile(rf"{_AB}(?:مسك|المسك|ومسك|بمسك)"),
        "greek_ancient": re.compile(r"\bμόσχ(?:ος|ου|ῳ|ον)\b", re.I),
        "latin_medieval": re.compile(r"\bmusc(?:us|i|o)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:kastūrī\w*|mṛganābhi\w*)\b", re.I),
    }),
    ("myrrh", "Myrrh", {
        "arabic_premodern": re.compile(rf"{_AB}(?:مر\s+صافي|المر(?=\s)|مر\s+بطارخ|مر\s+أحمر|مر\s+مكي)"),
        "greek_ancient": re.compile(r"\bσμύρν\w*|\bζμύρν\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:myrrh\w*|murr\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:bola\w*|rasagandha\w*|guggulu\w*)\b", re.I),
    }),
    ("frankincense", "Frankincense", {
        "arabic_premodern": re.compile(rf"{_AB}(?:كندر|الكندر|وكندر|لبان|اللبان)"),
        "greek_ancient": re.compile(r"\bλίβαν\w*|\bλιβανωτ\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:thus|turis|ture|olib\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:kunduru\w*|śallakī\w*)\b", re.I),
    }),
    ("aloes", "Aloes / Aloeswood", {
        "arabic_premodern": re.compile(rf"{_AB}(?:صبر|الصبر|سقطري|عود\s+هندي)"),
        "greek_ancient": re.compile(r"\bἀλό(?:η|ης|ῃ|ην)\b", re.I),
        "latin_medieval": re.compile(r"\balo(?:e|es|en)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:kumārī\w*|aguru\w*|kṛṣṇāguru\w*)\b", re.I),
    }),
    ("pepper", "Pepper", {
        "arabic_premodern": re.compile(rf"{_AB}(?:فلفل|الفلفل|وفلفل|بفلفل|دارفلفل)"),
        "greek_ancient": re.compile(r"\bπέπερ\w*|\bπεπέρ\w*", re.I),
        "latin_medieval": re.compile(r"\bpiper\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:marica\w*|pippalī\w*|trikaṭu\w*)\b", re.I),
    }),
    ("ginger", "Ginger", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زنجبيل|الزنجبيل|وزنجبيل)"),
        "greek_ancient": re.compile(r"\bζιγγίβερ\w*", re.I),
        "latin_medieval": re.compile(r"\bzingiber\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:śuṇṭhī\w*|nāgara\w*|ārdraka\w*|viśvabheṣaja\w*)\b", re.I),
    }),
    ("cinnamon", "Cinnamon / Cassia", {
        "arabic_premodern": re.compile(rf"{_AB}(?:دارصيني|الدارصيني|قرفة|القرفة|سليخة|السليخة)"),
        "greek_ancient": re.compile(r"\bκιννάμωμ\w*|\bκασί(?:α|ας|ᾳ|αν)\b", re.I),
        "latin_medieval": re.compile(r"\b(?:cinnam\w*|casi\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:tvak\w*|dārusitā\w*|patraka\w*)\b", re.I),
    }),
    ("myrobalan", "Myrobalan", {
        "arabic_premodern": re.compile(rf"{_AB}(?:إهليلج|اهليلج|هليلج|الهليلج|بليلج|أملج|الأملج)"),
        "greek_ancient": re.compile(r"\bμυροβάλαν\w*", re.I),
        "latin_medieval": re.compile(r"\bmyrobalan\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:harītakī\w*|triphalā\w*|āmalakī\w*|bibhītaka\w*|vibhītaka\w*|abhayā\w*)\b", re.I),
    }),
    ("scammony", "Scammony", {
        "arabic_premodern": re.compile(rf"{_AB}(?:سقمونيا|السقمونيا|محمودة|المحموده)"),
        "greek_ancient": re.compile(r"\bσκαμμωνί\w*", re.I),
        "latin_medieval": re.compile(r"\bscammon\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:trivṛt\w*|nikumbha\w*)\b", re.I),
    }),
    ("colocynth", "Colocynth", {
        "arabic_premodern": re.compile(rf"{_AB}(?:حنظل|الحنظل|شحم\s+الحنظل)"),
        "greek_ancient": re.compile(r"\bκολοκυνθ\w*", re.I),
        "latin_medieval": re.compile(r"\bcolocynth\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:indravāruṇī\w*|viśālā\w*)\b", re.I),
    }),
    ("opium_poppy", "Opium / Poppy", {
        "arabic_premodern": re.compile(rf"{_AB}(?:أفيون|افيون|الأفيون|خشخاش|الخشخاش)"),
        "greek_ancient": re.compile(r"\bὄπι(?:ον|ου|ῳ)\b|\bμήκων\w*|\bμηκών\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:opi(?:um|i|o)|papaver\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:ahiphena\w*|khasakhasa\w*)\b", re.I),
    }),
    ("wormwood", "Wormwood", {
        "arabic_premodern": re.compile(rf"{_AB}(?:أفسنتين|افسنتين|الأفسنتين|شيح|الشيح)"),
        "greek_ancient": re.compile(r"\bἀψίνθ\w*", re.I),
        "latin_medieval": re.compile(r"\babsinth\w*\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:damanaka\w*|chauhara\w*)\b", re.I),
    }),
    ("gold", "Gold", {
        "arabic_premodern": re.compile(rf"{_AB}(?:الذهب|تبر|التبر|إبريز|برادة\s+الذهب|ورق\s+الذهب|ذهب\s+مصفى|ذهب\s+إبريز)"),
        "greek_ancient": re.compile(r"\bχρυσ(?:ὸς|οῦ|ῷ|ὸν|ίον|ίου)\b", re.I),
        "latin_medieval": re.compile(r"\baur(?:um|i|o|ea)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:suvarṇa\w*|svarṇa\w*|kanaka\w*|hema\w*)\b", re.I),
    }),
    ("silver", "Silver", {
        "arabic_premodern": re.compile(rf"{_AB}(?:فضة|الفضة|لجين|اللجين)"),
        "greek_ancient": re.compile(r"\bἄργυρ\w*|\bἀργύρ\w*", re.I),
        "latin_medieval": re.compile(r"\bargent(?:um|i|o)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:rajata\w*|tāra\w*|rūpya\w*)\b", re.I),
    }),
    ("copper", "Copper / Brass", {
        "arabic_premodern": re.compile(rf"{_AB}(?:نحاس|النحاس|ونحاس|إقليميا|توبال\s+النحاس)"),
        "greek_ancient": re.compile(r"\bχαλκ(?:ὸς|οῦ|ῷ|ὸν|οῦς|άνθ)\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:aeris|aere|cupr\w*|orichalc\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:tāmra\w*|śulba\w*|śulva\w*)\b", re.I),
    }),
    ("iron_steel", "Iron / Steel", {
        "arabic_premodern": re.compile(rf"{_AB}(?:حديد|الحديد|فولاذ|الفولاذ|خبث\s+الحديد)"),
        "greek_ancient": re.compile(r"\bσίδηρ\w*|\bσιδήρ\w*", re.I),
        "latin_medieval": re.compile(r"\bferr(?:um|i|o)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:loha\w*|lauha\w*|maṇḍūra\w*|kāntaloha\w*)\b", re.I),
    }),
    ("lead", "Lead / Litharge", {
        "arabic_premodern": re.compile(rf"{_AB}(?:رصاص|الرصاص|أسرب|الأسرب|مرتك|المرتك|مرداسنج|إسفيداج|اسفيداج)"),
        "greek_ancient": re.compile(r"\bμόλυβδ\w*|\bλιθάργυρ\w*|\bψιμύθι\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:plumb\w*|lithargyr\w*|ceruss\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:nāga\w*bhasma|sīsaka\w*|vaṅga\w*|sindūra\w*)\b", re.I),
    }),
    ("lime_mortar", "Lime / Chalk", {
        "arabic_premodern": re.compile(rf"{_AB}(?:نورة|النورة|كلس|الكلس|جير|الجير|جبس|الجبس)"),
        "greek_ancient": re.compile(r"\bἄσβεστ\w*|\bγύψ\w*|\bτίταν\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:calc(?:is|em|e)|gyps\w*|haren\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:sudhā\w*|cūrṇa\w*śaṅkha|śaṅkha\w*bhasma)\b", re.I),
    }),
    ("egg", "Egg / Albumen", {
        "arabic_premodern": re.compile(rf"{_AB}(?:بيض\s|البيض|صفار|بياض\s+البيض|بيضة)"),
        "greek_ancient": re.compile(r"\bᾠ(?:ὸν|οῦ|ῷ|ὰ|ῶν|οῖς)\b|\bὠ(?:ὸν|οῦ|ῷ|ὰ|ῶν|οῖς)\b", re.I),
        "latin_medieval": re.compile(r"\bov(?:um|i|o|a|orum)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:aṇḍa\w*)\b", re.I),
    }),
    ("milk_butter", "Milk / Ghee / Butter", {
        "arabic_premodern": re.compile(rf"{_AB}(?:لبن|اللبن|بلبن|سمن|السمن|بسمن|زبد|الزبد)"),
        "greek_ancient": re.compile(r"\bγάλα\w*|\bβούτυρ\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:lac|lactis|butyr\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:ghṛta\w*|sarpi\w*|kṣīra\w*|dugdha\w*|takra\w*|dadhi\w*)\b", re.I),
    }),
    ("pitch_resin", "Pitch / Pine Resin", {
        "arabic_premodern": re.compile(rf"{_AB}(?:زفت|الزفت|قطران|القطران|راتينج|الراتينج|قلفونيا|مصطكي|المصطكي)"),
        "greek_ancient": re.compile(r"\bπίσσ\w*|\bπίττ\w*|\bῥητίν\w*|\bμαστίχ\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:pic(?:is|em|e)|resin\w*|mastic\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:sarjarasa\w*|rāla\w*|devadāru\w*)\b", re.I),
    }),
    ("lac_kermes", "Lac / Kermes Red", {
        "arabic_premodern": re.compile(rf"{_AB}(?:اللك|لك\s+مغسول|لك\s+أحمر|قرمز|القرمز|بقم|البقم|فوة|الفوة)"),
        "greek_ancient": re.compile(r"\bκόκκ(?:ος|ου|ῳ|ον)\b|\bἐρυθρόδαν\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:cocc\w*|rubia|purpur\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:lākṣā\w*|mañjiṣṭhā\w*)\b", re.I),
    }),
    ("antimony_kohl", "Antimony / Stibium", {
        "arabic_premodern": re.compile(rf"{_AB}(?:إثمد|اثمد|الإثمد|كحل\s+أصفهاني|توتياء|التوتياء)"),
        "greek_ancient": re.compile(r"\bστίμμ\w*|\bκαδμεί\w*|\bκαδμί\w*", re.I),
        "latin_medieval": re.compile(r"\b(?:stibi\w*|cadmi\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:añjana\w*|sauvīrāñjana\w*|rasāñjana\w*|srotoñjana\w*)\b", re.I),
    }),
    ("leeches", "Leeches (Hirudo / ʿAlaq)", {
        "arabic_premodern": re.compile(r"(?:بالعلق(?=\s|[،.,؛:]|$)|إرسال\s+العلق|ارسال\s+العلق|يرسل\s+العلق|يطرح\s+العلق|طرح\s+العلق|وضع\s+العلق|يوضع\s+العلق|تعليق\s+العلق|استعمال\s+العلق|يمص\s+العلق|علق\s+الماء|ابتلاع\s+العلق)"),
        "greek_ancient": re.compile(r"\bβδέλλ(?:α|αι|η|ῃ|ας|αν|ων)\b", re.I),
        "latin_medieval": re.compile(r"\b(?:hirud(?:o|in\w*)|sanguisug\w*)\b", re.I),
        "sanskrit_ayurveda": re.compile(r"\b(?:jalauk\w*)\b", re.I),
    }),
)
BASE_MAT_LABEL: dict[str, str] = {m[0]: m[1] for m in BASE_MATERIALS}

# Broad English/multilingual material & ceremonial-provision patterns for `historical_technical` & English `custom_*` packs
_ENGLISH_EXTRA_MATERIALS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("honey", "Honey", re.compile(r"\bhoney\b", re.I)),
    ("vinegar", "Vinegar", re.compile(r"\bvinegar\b", re.I)),
    ("wine", "Wine / Ale / Beer", re.compile(r"\b(?:wine|hippocras|ale|beer|libation|oinospondos)\b", re.I)),
    ("salt", "Salt", re.compile(r"\bsalt\b", re.I)),
    ("wax", "Beeswax", re.compile(r"\b(?:beeswax|wax)\b", re.I)),
    ("gum_arabic", "Gum Arabic", re.compile(r"\bgum\s+arabic\b", re.I)),
    ("alum", "Alum", re.compile(r"\balum\b", re.I)),
    ("vitriol", "Vitriol / Copperas", re.compile(r"\b(?:vitriol|atrament\w*|copperas)\b", re.I)),
    ("gallnut", "Oak Gallnut / Bark", re.compile(r"\b(?:oak\s+gall\w*|gallnut\w*|hawthorn\s+bark)\b", re.I)),
    ("sulfur", "Sulfur", re.compile(r"\bsulph?ur\b", re.I)),
    ("mercury", "Mercury / Quicksilver", re.compile(r"\b(?:mercury|quicksilver|argentum\s+vivum)\b", re.I)),
    ("gold", "Gold / Gold Leaf", re.compile(r"\b(?:gold\s+leaf|gold\s+dust|gold\s+ink|gold)\b", re.I)),
    ("silver", "Silver", re.compile(r"\bsilver\b", re.I)),
    ("copper", "Copper / Bronze", re.compile(r"\b(?:copper|bronze|verdigris)\b", re.I)),
    ("lead", "Lead / Cerussa / Minium", re.compile(r"\b(?:lead|cerussa|minium|litharge)\b", re.I)),
    ("egg", "Egg / Glair", re.compile(r"\b(?:egg\s+white|egg\s+yolk|glair)\b", re.I)),
    ("pitch_resin", "Pitch / Pine Rosin / Mastic", re.compile(r"\b(?:pitch|rosin|resin|mastic|bitumen)\b", re.I)),
    ("cinnabar", "Vermilion / Cinnabar", re.compile(r"\b(?:vermilion|cinnabar\w*)\b", re.I)),
    ("saltpeter", "Saltpeter (Sal Nitrum)", re.compile(r"\b(?:saltpeter|sal\s+nitrum|nitre|aqua\s+fortis)\b", re.I)),
    ("lapis_ultramarine", "Lapis Lazuli / Ultramarine", re.compile(r"\b(?:lapis\s+lazuli|ultramarine|azure)\b", re.I)),
    ("clay_lute", "Clay Lute / Crucible / Cupel", re.compile(r"\b(?:clay\s+lute|luted|cupel|cineritium|crucible|aludel|alembic\w*|cucurbit|porphyry)\b", re.I)),
    ("incense", "Frankincense / Incense", re.compile(r"\b(?:frankincense|incense|juniper|cedar|suffimenta)\b", re.I)),
    ("torches", "Torches / Cressets / Lamps", re.compile(r"\b(?:torch\w*|cresset\w*|oil\s+lamp\w*|tallow)\b", re.I)),
    ("barley_cakes", "Barley / Grain / Cakes / Bread", re.compile(r"\b(?:barley|groats|oulai|wheat|flour|cakes?|liba|porridge|spiced\s+bread|wafers?)\b", re.I)),
    ("sacrificial_victim", "Sacrificial Victim (Ox / Sheep / Piglet)", re.compile(r"\b(?:sheep|lamb|piglet\w*|ox|oxen|ewes|she-goats|white\s+cow|victim)\b", re.I)),
    ("wreaths_banners", "Laurel Wreaths / Banners / Fillets", re.compile(r"\b(?:laurel|wreath\w*|banner\w*|fillet\w*|boughs)\b", re.I)),
)
for _mid, _mlbl, _ in _ENGLISH_EXTRA_MATERIALS:
    BASE_MAT_LABEL.setdefault(_mid, _mlbl)


# Deterministic universal protocol facet extractors (Actors/Roles, Timing/Calendar, Venues, Spoken Formulas)
_FACET_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "actors": (
        ("Priest / Flamen", re.compile(r"\b(?:priest\w*|flamen|hieropoioi|magister|arval|exorcist|asipu|ašipu|kalu|lamentation\s+priest|كاهن|إمام|ἱερε)\w*", re.I)),
        ("Herald / Crier", re.compile(r"\b(?:herald\w*|kerykes|crier|منادي|κήρυκ)\w*", re.I)),
        ("Magistrate / Mayor / Demarch", re.compile(r"\b(?:magistrate\w*|mayor|alderman|aldermen|demarch|prostates|quindecimviri|princeps|sheriff\w*|constable\w*|قاضي|والي|ἄρχων)\w*", re.I)),
        ("Guild / Artisan / Scribe", re.compile(r"\b(?:guild\w*|tanners|goldsmiths|artisan\w*|scribe\w*|clerk|scholar\w*|physician\w*|doctor\w*|طبيب|صانع)\w*", re.I)),
        ("Choir / Musicians / Torchbearers", re.compile(r"\b(?:choir|musician\w*|waits|drummer\w*|torchbearer\w*|cresset-bearer\w*|attendant\w*|players|citizens)\b", re.I)),
        ("King / Substitute King", re.compile(r"\b(?:substitute\s+king|sar\s+puhi|king|lord\s+mayor|ملك|βασιλε)\w*", re.I)),
    ),
    "timing": (
        ("Dawn / Sunrise / Morning", re.compile(r"\b(?:before\s+sunrise|at\s+sunrise|at\s+dawn|dawn|half\s+past\s+four|morning|فجر|شروق|ἕω)\b", re.I)),
        ("Night / Dusk / Eve", re.compile(r"\b(?:at\s+night|second\s+hour\s+of\s+the\s+night|nocturnal|before\s+dusk|eve\s+of|nine\s+of\s+the\s+clock|overnight|ليلة|νυκτ)\b", re.I)),
        ("Lunar / Eclipse / Astrological", re.compile(r"\b(?:lunar\s+eclipse|eclipse|full\s+moon|new\s+moon|lunar\s+watch|lunar\s+dates|fourteenth\s+day|jupiter|opposition|هلال|بدر|طالع|σελήν)\w*", re.I)),
        ("Calendar Feast / Named Month", re.compile(r"\b(?:metageitnion|boedromion|anthesterion|batromios|corpus\s+christi|midsummer|saint\s+john|may\s+\d+|june\s+\d+|january|kalend\w*|idib\w*)\b", re.I)),
        ("Multi-Day Curing / Duration", re.compile(r"\b(?:three\s+days|eight\s+days|fourteen\s+days|fifteen\s+days|twenty\s+days|two\s+full\s+hours|until\s+cool|until\s+reduced)\b", re.I)),
    ),
    "venues": (
        ("Sanctuary / Temple / Altar", re.compile(r"\b(?:sanctuary|temple|altar\w*|precinct|sacred\s+grove|lucus|capitoline|palatine|pagos|tarentum|معبد|مذبح|ἱερόν|βωμ)\w*", re.I)),
        ("Agora / Civic Hall / Gates", re.compile(r"\b(?:agora|guildhall|cheapside|micklegate|conduit|civic\s+stations|four\s+main\s+gates|city\s+gate|market|palace|محفل|سوق)\b", re.I)),
        ("Riverbank / Bath-House", re.compile(r"\b(?:riverbank|tiber|bit\s+rimki|bath-house|reed\s+huts|flowing\s+river)\b", re.I)),
        ("Furnace / Workshop / Hearth", re.compile(r"\b(?:furnace|muffle|hearth|aludel|alembic|cucurbit|cupel|crucible|porphyry|mortar|بوتقة|كور|أنبيق|κάμιν)\w*", re.I)),
    ),
    "formulas": (
        ("Proclamation / Decree", re.compile(r"\b(?:proclaim\w*|decree|indictio|king'?s\s+peace|public\s+stele|order\s+of\s+march|ينادي|مرسوم)\b", re.I)),
        ("Hymn / Incantation / Prayer", re.compile(r"\b(?:carmen\s+saeculare|carmen\s+arvale|incantation|invocation|prayer|chant\w*|recite\w*|binding\s+formula|euphemia|ritual\s+silence|عزيمة|رقية|دعاء|mantra)\b", re.I)),
        ("Quality / Completion Test", re.compile(r"\b(?:fulguration|flashing\s+bright\s+button|watch\s+the\s+smoke|test\s+on\s+parchment|avoid\s+adulteration|prohibition|ou\s+phora|forfeit\s+a\s+fine)\b", re.I)),
    ),
}


def extract_protocol_facets(text: str) -> dict[str, list[str]]:
    """Deterministically detect multi-discipline protocol facets (actors, timing, venues, formulas)."""
    out: dict[str, list[str]] = {}
    for facet_key, rules in _FACET_PATTERNS.items():
        hits: list[str] = []
        for label, pat in rules:
            if pat.search(text or ""):
                hits.append(label)
        out[facet_key] = hits
    return out


def compute_protocol_pair_diff(
    var_a: dict[str, Any],
    var_b: dict[str, Any],
) -> dict[str, Any]:
    """Compute a structured side-by-side comparison between any two procedure witnesses A and B."""
    mats_a = list(var_a.get("material_labels") or [])
    mats_b = list(var_b.get("material_labels") or [])
    set_a, set_b = set(mats_a), set(mats_b)
    shared_mats = [m for m in mats_a if m in set_b]
    only_a_mats = [m for m in mats_a if m not in set_b]
    only_b_mats = [m for m in mats_b if m not in set_a]

    ops_a = list(var_a.get("ops") or [])
    ops_b = list(var_b.get("ops") or [])
    op_set_a, op_set_b = set(ops_a), set(ops_b)
    shared_ops = [op for op in ops_a if op in op_set_b]
    only_a_ops = [op for op in ops_a if op not in op_set_b]
    only_b_ops = [op for op in ops_b if op not in op_set_a]

    # Ordered union step alignment for visual side-by-side flowchart diff
    step_alignment: list[dict[str, Any]] = []
    seen_ops: set[str] = set()
    for op in ops_a + ops_b:
        if op in seen_ops:
            continue
        seen_ops.add(op)
        in_a = op in op_set_a
        in_b = op in op_set_b
        status = "shared" if (in_a and in_b) else ("dropped_in_b" if in_a else "added_in_b")
        step_alignment.append(
            {
                "op": op,
                "status": status,
                "pos_a": (ops_a.index(op) + 1) if in_a else None,
                "pos_b": (ops_b.index(op) + 1) if in_b else None,
            }
        )

    facets_a = var_a.get("facets") or extract_protocol_facets(var_a.get("snippet") or "")
    facets_b = var_b.get("facets") or extract_protocol_facets(var_b.get("snippet") or "")
    facet_diff: dict[str, dict[str, list[str]]] = {}
    for fk in ("actors", "timing", "venues", "formulas"):
        fa = set(facets_a.get(fk) or [])
        fb = set(facets_b.get(fk) or [])
        facet_diff[fk] = {
            "shared": sorted(fa & fb),
            "only_a": sorted(fa - fb),
            "only_b": sorted(fb - fa),
        }

    # Known substitutions between A and B (label-level fallback when raw base_mats keys aren't present)
    low_a = {m.lower() for m in only_a_mats}
    low_b = {m.lower() for m in only_b_mats}
    subs: list[str] = []
    for ma_k, mb_k, desc in KNOWN_SUBSTITUTIONS:
        la_lbl = BASE_MAT_LABEL.get(ma_k, ma_k).lower()
        lb_lbl = BASE_MAT_LABEL.get(mb_k, mb_k).lower()
        if la_lbl in low_a and lb_lbl in low_b:
            subs.append(f"{BASE_MAT_LABEL[ma_k]} → {BASE_MAT_LABEL[mb_k]} ({desc})")
        elif lb_lbl in low_a and la_lbl in low_b:
            subs.append(f"{BASE_MAT_LABEL[mb_k]} → {BASE_MAT_LABEL[ma_k]} ({desc})")

    ya, yb = var_a.get("date_ce"), var_b.get("date_ce")
    year_delta = (int(yb) - int(ya)) if (ya is not None and yb is not None) else None
    mat_union = max(1, len(set_a | set_b))
    op_union = max(1, len(op_set_a | op_set_b))
    mat_jaccard = round(len(set_a & set_b) / mat_union, 3)
    op_jaccard = round(len(op_set_a & op_set_b) / op_union, 3)

    return {
        "witness_a": {
            "proc_id": var_a.get("proc_id", ""),
            "doc_id": var_a.get("doc_id", ""),
            "doc_title": var_a.get("doc_title") or var_a.get("doc_id", ""),
            "date_ce": ya,
            "date_ah": var_a.get("date_ah"),
            "region": var_a.get("region", ""),
            "discipline": var_a.get("discipline", ""),
            "category": var_a.get("category", ""),
            "ops": ops_a,
            "material_labels": mats_a,
            "facets": facets_a,
            "snippet": var_a.get("snippet", ""),
        },
        "witness_b": {
            "proc_id": var_b.get("proc_id", ""),
            "doc_id": var_b.get("doc_id", ""),
            "doc_title": var_b.get("doc_title") or var_b.get("doc_id", ""),
            "date_ce": yb,
            "date_ah": var_b.get("date_ah"),
            "region": var_b.get("region", ""),
            "discipline": var_b.get("discipline", ""),
            "category": var_b.get("category", ""),
            "ops": ops_b,
            "material_labels": mats_b,
            "facets": facets_b,
            "snippet": var_b.get("snippet", ""),
        },
        "year_delta": year_delta,
        "region_shift": (
            f"{var_a.get('region') or 'unknown'} → {var_b.get('region') or 'unknown'}"
            if (var_a.get("region") and var_b.get("region") and var_a.get("region") != var_b.get("region"))
            else ""
        ),
        "category_shift": (
            f"{PROC_CAT_MAP.get(var_a.get('category', ''), {}).get('short', var_a.get('category', ''))} → "
            f"{PROC_CAT_MAP.get(var_b.get('category', ''), {}).get('short', var_b.get('category', ''))}"
            if var_a.get("category") != var_b.get("category")
            else ""
        ),
        "material_jaccard": mat_jaccard,
        "op_jaccard": op_jaccard,
        "shared_materials": shared_mats,
        "only_a_materials": only_a_mats,
        "only_b_materials": only_b_mats,
        "shared_ops": shared_ops,
        "only_a_ops": only_a_ops,
        "only_b_ops": only_b_ops,
        "step_alignment": step_alignment,
        "substitutions": subs,
        "facet_diff": facet_diff,
    }

# Known historical material substitution pairs (for automatic substitution detection!)
KNOWN_SUBSTITUTIONS: tuple[tuple[str, str, str], ...] = (
    ("honey", "sugar", "Sweetener shift (honey ↔ cane sugar)"),
    ("olive_oil", "sesame_oil", "Regional oil swap (Mediterranean olive ↔ Eastern sesame)"),
    ("wine", "vinegar", "Solvent/medium shift (wine ↔ vinegar)"),
    ("myrrh", "frankincense", "Resin swap (myrrh ↔ frankincense)"),
    ("cinnabar", "lac_kermes", "Red colorant shift (mineral cinnabar ↔ organic lac/kermes)"),
    ("vitriol", "alum", "Mordant/mineral salt swap (vitriol ↔ alum)"),
    ("gold", "saffron", "Gilding/colorant swap (real gold ↔ saffron tint)"),
    ("lead", "antimony_kohl", "Metallic ophthalmic swap (lead/litharge ↔ antimony/cadmia)"),
    ("pepper", "ginger", "Heating spice swap (pepper ↔ ginger)"),
    ("scammony", "colocynth", "Purgative swap (scammony ↔ colocynth)"),
)


def _classify_procedure_category(
    discipline: str,
    text: str,
    ops: list[str],
    base_mats: set[str],
) -> str:
    low = text.lower()
    if discipline == "ritual_magic_liturgy" or (
        set(ops) & {"INVOKE_RECITE", "INSCRIBE_SEAL", "PURIFY_CONSECRATE"}
        and (
            any(k in text for k in ("طلسم", "عزيمة", "رقية", "وفق", "حرز", "خاتم", "بخور"))
            or any(k in low for k in ("amulet", "talisman", "incant", "ritual", "consecr", "invoc", "mantra", "φυλακτ", "ἐπῳδ"))
        )
    ):
        return "ritual_magic_protocol"
    if discipline == "civic_festival_admin" or (
        "PROCESSION_GATHER" in ops
        and (
            "ALLOCATE_PROVISION" in ops
            or "SCHEDULE_TIME" in ops
            or any(k in low for k in ("festival", "procession", "banquet", "pompa", "ludi", "ceremon", "ordinance", "πομπ", "ἑορτ"))
            or any(k in text for k in ("موكب", "احتفال", "موسم", "محفل", "عيد"))
        )
    ):
        return "civic_festival_protocol"
    if discipline == "legal_diplomatic" or (
        "SWEAR_WITNESS" in ops
        and any(k in low for k in ("charter", "contract", "witness", "oath", "notar", "decret", "charta", "testes", "ὅρκ", "ψηφίσμ"))
    ):
        return "legal_admin_protocol"
    if discipline == "astronomy_calendar_math" or (
        "MEASURE_COMPUTE" in ops
        and any(k in low for k in ("astrolab", "comput", "calcul", "tabul", "gradu", "ephemer", "eclipse", "جدول", "إسطرلاب", "اسطرلاب"))
    ):
        return "astronomy_math_algorithm"
    if "DISTILL_SUBLIME" in ops or base_mats & {"mercury", "sulfur", "sal_ammoniac", "arsenic_orpiment"}:
        if any(k in text for k in ("إكسير", "اكسير", "القرعة", "الأنبيق", "تدبير", "تشميع", "تكليس", "تصعيد")) or discipline == "alchemy_chemistry":
            return "alchemical_procedure"
    if any(k in text for k in ("مداد", "حبر", "ليقة", "صباغ", "يصبغ", "تذهيب", "كاغد", "زنجفر", "لازورد")) or any(k in low for k in ("minium", "atrament", "purpur", "tingit", "tinctur", "pigment")):
        return "ink_dye_pigment"
    if "MELT_SMELT" in ops or any(k in text for k in ("فولاذ", "سبك", "بوتقة", "تصفية الذهب", "الفضة")) or any(k in low for k in ("calcis", "harena", "fornac", "conflat", "cupel", "assay")):
        return "metallurgy_craft"
    if any(k in text for k in ("غالية", "ند", "بخور", "عطر", "ماء الورد", "دهن البنفسج", "طيب")) or "odor" in low:
        return "perfume_oil"
    if discipline == "cooking" or any(k in text for k in ("طبيخ", "سكباج", "زيرباج", "فالوذج", "خبيص", "هريسة", "ثريد", "شواء", "حساء")) or any(k in low for k in ("liquamen", "garum", "patina", "iuscell")):
        return "culinary_recipe"
    if discipline == "agronomy_botany" and any(k in text for k in ("تطعيم", "غرس", "زراعة", "سماد", "أرض", "شجر")) or any(k in low for k in ("insitio", "stercus", "serend", "vinea")):
        return "agronomy_method"
    if discipline == "engineering":
        return "engineering_construction"
    if discipline == "crafts_manufacturing":
        return "metallurgy_craft"
    if discipline == "medicine":
        return "medical_treatment"
    return "general_instruction" if discipline in {"general_humanities", "trade_guilds"} else "medical_treatment"


def _extract_proc_title(text: str, heading: str) -> str:
    if heading and len(heading.strip()) >= 4 and not heading.strip().lower().startswith("p."):
        h = re.sub(r"\s+", " ", heading).strip()
        if len(h) <= 70:
            return h
    # Take first clean sentence/clause up to 75 chars
    first = re.split(r"[\n.؛;:؟!]", text.strip())[0]
    first = re.sub(r"\s+", " ", first).strip()
    return (first[:72] + "…") if len(first) > 75 else first


def _op_seq_similarity(ops_a: list[str], ops_b: list[str]) -> float:
    if not ops_a or not ops_b:
        return 0.0
    sa, sb = set(ops_a), set(ops_b)
    jacc = len(sa & sb) / max(1, len(sa | sb))
    # Bigram order overlap bonus
    ba = set(zip(ops_a, ops_a[1:])) if len(ops_a) >= 2 else set()
    bb = set(zip(ops_b, ops_b[1:])) if len(ops_b) >= 2 else set()
    ord_sim = (len(ba & bb) / max(1, len(ba | bb))) if (ba and bb) else jacc
    return 0.6 * jacc + 0.4 * ord_sim


def _weighted_jaccard(mats_a: set[str], mats_b: set[str], idf: dict[str, float]) -> float:
    if not mats_a or not mats_b:
        return 0.0
    inter = mats_a & mats_b
    if not inter:
        return 0.0
    union = mats_a | mats_b
    num = sum(idf.get(m, 1.5) for m in inter)
    den = sum(idf.get(m, 1.5) for m in union)
    return num / max(1e-9, den)


def build_procedure_index(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    force: bool = False,
    max_procedures: int = 1200,
) -> dict[str, Any]:
    """Extract procedural records, cluster similar variants into families & compute evolution diffs (cached)."""
    cache_key = f"procedures_index_v3:{domain}"
    sig = store.corpus_signature(domain)
    if not force:
        cached = store.get_cached(cache_key, sig)
        if cached is not None:
            return cached

    rule_domain = domain
    if rule_domain not in _OPENER_RE:
        from rediscover.domains.custom_collection.config import load_collection_config

        cfg = load_collection_config(domain)
        lp = cfg.language_profile if cfg is not None else "multilingual_unicode"
        rule_domain = {
            "arabic": "arabic_premodern",
            "greek": "greek_ancient",
            "latin": "latin_medieval",
            "sanskrit": "sanskrit_ayurveda",
        }.get(lp, "historical_technical")

    opener_re = _OPENER_RE.get(rule_domain, _OPENER_RE["historical_technical"])
    measure_re = _MEASURE_RE.get(rule_domain, _MEASURE_RE["historical_technical"])
    op_pats = [(op_name, rules[rule_domain]) for op_name, rules in OPERATION_RULES if rule_domain in rules]
    mat_pats = [(mid, rules[rule_domain]) for mid, _, rules in BASE_MATERIALS if rule_domain in rules]
    if rule_domain == "historical_technical":
        existing_mids = {mid for mid, _ in mat_pats}
        for mid, _mlbl, pat in _ENGLISH_EXTRA_MATERIALS:
            if mid not in existing_mids:
                mat_pats.append((mid, pat))
                existing_mids.add(mid)
    if rule_domain == "greek_ancient":
        opener_re = re.compile(_strip_diacritics(opener_re.pattern), re.I)
        measure_re = re.compile(_strip_diacritics(measure_re.pattern), re.I)
        op_pats = [(op_name, re.compile(_strip_diacritics(p.pattern), re.I)) for op_name, p in op_pats]
        mat_pats = [(mid, re.compile(_strip_diacritics(p.pattern), re.I)) for mid, p in mat_pats]

    # Pre-fetch rare clusters per passage (prefer substance/material dossiers; skip linguistic/person/place noise)
    cluster_info: dict[int, tuple[str, str, float, bool]] = {}
    _NOISE_CATS = {"linguistic_or_ocr_noise", "person_source", "place", "measurement", "disease_symptom", "anatomy"}
    for cr in store.conn.execute(
        """
        SELECT c.cluster_id, c.canonical_form, c.idf_score, d.english_gloss, d.transliteration, d.category
        FROM clusters c
        LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
        WHERE c.domain = ? AND c.near_known_flag = 0 AND c.doc_count >= 2
        """,
        (domain,),
    ).fetchall():
        cat = str(cr["category"] or "").strip().lower()
        if cat in _NOISE_CATS:
            continue
        cid = int(cr["cluster_id"])
        rom = cr["transliteration"] or store._romanize_for_domain(domain, cr["canonical_form"])
        lbl = f"{cr['english_gloss']} ({rom})" if cr["english_gloss"] else rom
        has_gloss = bool(cr["english_gloss"])
        cluster_info[cid] = (f"cl:{cid}", lbl, max(1.2, float(cr["idf_score"] or 2.0)), has_gloss)

    # Scan candidate passages (limit raw scan efficiently, prioritizing procedural passages)
    prows = store.conn.execute(
        """
        SELECT p.passage_id, p.doc_id, p.seq_idx, p.heading, p.page_ref, p.raw_text,
               d.title, d.author, d.date_ah, d.date_ce, d.region, d.discipline, d.source_type
        FROM passages p
        JOIN documents d ON d.doc_id = p.doc_id
        WHERE d.domain = ? AND length(p.raw_text) >= 65
        """,
        (domain,),
    ).fetchall()

    candidates: list[dict[str, Any]] = []
    for r in prows:
        txt = r["raw_text"] or ""
        mtxt = _strip_diacritics(txt) if domain == "greek_ancient" else txt
        has_opener = bool(opener_re.search(mtxt))
        has_measure = bool(measure_re.search(mtxt))
        if not has_opener and not has_measure:
            continue

        # Extract ordered operation sequence by first occurrence position
        found_ops: list[tuple[int, str]] = []
        for op_name, opat in op_pats:
            m = opat.search(mtxt)
            if m:
                found_ops.append((m.start(), op_name))
        if not found_ops and not (has_opener and has_measure):
            continue
        found_ops.sort(key=lambda x: x[0])
        ops = [op for _, op in found_ops]

        # Extract base materials
        base_mats = {mid for mid, mpat in mat_pats if mpat.search(mtxt)}

        # Procedural score: require real recipe/process density (not passing mentions!)
        proc_score = (2.0 if has_opener else 0.0) + (1.5 if has_measure else 0.0) + min(4.0, len(ops) * 0.9) + min(4.0, len(base_mats) * 0.7)
        if proc_score < 4.2 or (len(ops) < 1 and len(base_mats) < 2):
            continue

        candidates.append(
            {
                "passage_id": int(r["passage_id"]),
                "doc_id": r["doc_id"],
                "seq_idx": int(r["seq_idx"]),
                "heading": r["heading"] or "",
                "page_ref": r["page_ref"] or "",
                "title": _extract_proc_title(txt, r["heading"] or ""),
                "doc_title": r["title"] or r["doc_id"],
                "author": r["author"] or "",
                "date_ah": r["date_ah"],
                "date_ce": r["date_ce"],
                "region": r["region"] or "",
                "discipline": r["discipline"] or "medicine",
                "source_type": r["source_type"] or "openiti",
                "snippet": txt[:420].strip() + ("…" if len(txt) > 420 else ""),
                "ops": ops,
                "base_mats": base_mats,
                "facets": extract_protocol_facets(txt),
                "proc_score": round(proc_score, 2),
                "has_opener": has_opener,
                "has_measure": has_measure,
            }
        )

    # Balance candidates across documents & disciplines so 1 huge encyclopedia doesn't crowd out smaller craft/cookbook manuals!
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_doc[c["doc_id"]].append(c)
    selected: list[dict[str, Any]] = []
    # Allow up to 65 top procedures per book (more for non-medical technical books so crafts/alchemy/cooking shine!)
    for did, clist in by_doc.items():
        clist.sort(key=lambda x: (-x["proc_score"], x["seq_idx"]))
        cap = 80 if clist[0]["discipline"] != "medicine" else 45
        selected.extend(clist[:cap])
    selected.sort(key=lambda x: (-x["proc_score"], x["date_ce"] if x["date_ce"] is not None else 9999))
    selected = selected[:max_procedures]

    # Attach rare cluster materials in ONE bulk SQL query for all selected passages!
    pids = [c["passage_id"] for c in selected]
    pid_to_rare: dict[int, set[str]] = defaultdict(set)
    mat_labels: dict[str, str] = {f"bm:{k}": v for k, v in BASE_MAT_LABEL.items()}
    mat_idf: dict[str, float] = {}

    if pids:
        for i in range(0, len(pids), 400):
            chunk = pids[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            for row in store.conn.execute(
                f"SELECT DISTINCT passage_id, cluster_id FROM occurrences WHERE passage_id IN ({ph})",
                chunk,
            ).fetchall():
                cid = int(row["cluster_id"])
                info = cluster_info.get(cid)
                if info:
                    ckey, clbl, cidf, has_gloss = info
                    pid_to_rare[int(row["passage_id"])].add(ckey)
                    mat_labels[ckey] = clbl
                    mat_idf[ckey] = cidf if has_gloss else min(cidf, 2.2)

    # Finalize material sets + compute empirical IDF for base materials
    # Keep all detected base materials + up to 4 highest-IDF rare clusters (preferring glossed substances)
    # so random inflected verbs/adverbs never drown out genuine shared recipe ingredients.
    mat_df: Counter[str] = Counter()
    for c in selected:
        bm_keys = {f"bm:{m}" for m in c["base_mats"]}
        rare_cap = 3 if len(bm_keys) >= 3 else 5
        rare_sorted = sorted(pid_to_rare.get(c["passage_id"], set()), key=lambda k: -mat_idf.get(k, 1.0))[:rare_cap]
        all_mats = bm_keys | set(rare_sorted)
        c["materials"] = sorted(all_mats)
        c["material_labels"] = [mat_labels.get(m, m) for m in sorted(all_mats)[:12]]
        c["category"] = _classify_procedure_category(c["discipline"], c["snippet"], c["ops"], c["base_mats"])
        c["proc_id"] = f"{c['doc_id']}:{c['seq_idx']}"
        for m in all_mats:
            mat_df[m] += 1

    n_procs = max(1, len(selected))
    ubiq_cut = max(15, int(n_procs * 0.45))
    ubiq_mats = {m for m, df in mat_df.items() if df > ubiq_cut}
    for m, df in mat_df.items():
        if m not in mat_idf:
            mat_idf[m] = round(math.log((n_procs + 1) / (df + 1)) + 1.0, 3)

    # Build inverted index for fast cross-manuscript similarity matching (excluding ubiquitous stop-materials)
    inv: dict[str, list[int]] = defaultdict(list)
    for idx, c in enumerate(selected):
        c["match_materials"] = [m for m in c["materials"] if m not in ubiq_mats] or c["materials"]
        for m in c["match_materials"]:
            inv[m].append(idx)

    # Pairwise cross-manuscript similarity edges (only link distinct manuscripts!)
    pair_shared: Counter[tuple[int, int]] = Counter()
    for idxs in inv.values():
        if len(idxs) > 220:
            idxs = idxs[:220]
        L = len(idxs)
        for i in range(L):
            a = idxs[i]
            da = selected[a]["doc_id"]
            for j in range(i + 1, L):
                b = idxs[j]
                if da == selected[b]["doc_id"]:
                    continue
                pair = (a, b) if a < b else (b, a)
                pair_shared[pair] += 1

    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    sim_edges: list[tuple[int, int, float]] = []
    for (a, b), sh in pair_shared.items():
        if sh < 2:
            continue
        pa, pb = selected[a], selected[b]
        ma, mb = set(pa["match_materials"]), set(pb["match_materials"])
        if len(ma) < 2 or len(mb) < 2:
            continue
        wj = _weighted_jaccard(ma, mb, mat_idf)
        if wj < 0.24:
            continue
        opsim = _op_seq_similarity(pa["ops"], pb["ops"])
        cat_bonus = 1.0 if pa["category"] == pb["category"] else 0.2
        sim = round(0.62 * wj + 0.26 * opsim + 0.12 * cat_bonus, 3)
        if sim >= 0.36:
            sim_edges.append((a, b, sim))
            adj[a].append((b, sim))
            adj[b].append((a, sim))

    # Keep top-5 strongest cross-manuscript neighbors per procedure to avoid giant hairball clusters
    sim_edges.sort(key=lambda x: -x[2])
    kept_adj: dict[int, dict[int, float]] = defaultdict(dict)
    for a, b, sim in sim_edges:
        if len(kept_adj[a]) < 4 and len(kept_adj[b]) < 4:
            kept_adj[a][b] = sim
            kept_adj[b][a] = sim

    # Extract connected components as Variant Families (capped cleanly at 12 most-central variants per family)
    visited: set[int] = set()
    families: list[dict[str, Any]] = []
    proc_to_family: dict[str, int] = {}

    for start in sorted(kept_adj.keys(), key=lambda i: -len(kept_adj[i])):
        if start in visited:
            continue
        # Bounded BFS so a family stays tight & coherent (max 10 members, prefer highest similarity!)
        comp = [start]
        visited.add(start)
        frontier = sorted(kept_adj[start].items(), key=lambda kv: -kv[1])
        seen_docs = {selected[start]["doc_id"]}
        while frontier and len(comp) < 10:
            nxt, _ = frontier.pop(0)
            if nxt in visited:
                continue
            visited.add(nxt)
            comp.append(nxt)
            seen_docs.add(selected[nxt]["doc_id"])
            for nb, w in sorted(kept_adj[nxt].items(), key=lambda kv: -kv[1]):
                if nb not in visited and w >= 0.42:
                    frontier.append((nb, w))
            frontier.sort(key=lambda kv: -kv[1])

        if len(seen_docs) < 2:
            continue

        # Sort family variants chronologically (earliest witness first = base!)
        members = [selected[i] for i in comp]
        members.sort(key=lambda x: (x["date_ce"] is None, x["date_ce"] if x["date_ce"] is not None else 9999, -x["proc_score"]))
        base = members[0]
        base_mats = set(base["materials"])
        base_ops = set(base["ops"])
        base_bm = set(base["base_mats"])

        # Core shared materials appearing in >= 2 family members
        fam_mat_counts: Counter[str] = Counter()
        for m in members:
            for mk in m["materials"]:
                fam_mat_counts[mk] += 1
        core_mats = [mat_labels.get(mk, mk) for mk, cnt in fam_mat_counts.most_common(8) if cnt >= 2]

        # Build chronological mutation timeline!
        variants_out: list[dict[str, Any]] = []
        sims_to_base: list[float] = []
        for idx_m, m in enumerate(members):
            cur_mats = set(m["materials"])
            cur_ops = set(m["ops"])
            cur_bm = set(m["base_mats"])
            if idx_m == 0:
                sim_base = 1.0
                added_m, dropped_m, added_o, dropped_o, subs = [], [], [], [], []
                cat_drift = ""
            else:
                wj = _weighted_jaccard(base_mats, cur_mats, mat_idf)
                osim = _op_seq_similarity(base["ops"], m["ops"])
                cbon = 1.0 if base["category"] == m["category"] else 0.2
                sim_base = round(0.62 * wj + 0.26 * osim + 0.12 * cbon, 3)
                sims_to_base.append(sim_base)
                added_m = [mat_labels.get(x, x) for x in sorted(cur_mats - base_mats, key=lambda k: -mat_idf.get(k, 1.0))[:6]]
                dropped_m = [mat_labels.get(x, x) for x in sorted(base_mats - cur_mats, key=lambda k: -mat_idf.get(k, 1.0))[:6]]
                added_o = sorted(cur_ops - base_ops)
                dropped_o = sorted(base_ops - cur_ops)
                subs = []
                for ma_k, mb_k, desc in KNOWN_SUBSTITUTIONS:
                    if (ma_k in base_bm and ma_k not in cur_bm and mb_k in cur_bm and mb_k not in base_bm):
                        subs.append(f"{BASE_MAT_LABEL[ma_k]} → {BASE_MAT_LABEL[mb_k]} ({desc})")
                    elif (mb_k in base_bm and mb_k not in cur_bm and ma_k in cur_bm and ma_k not in base_bm):
                        subs.append(f"{BASE_MAT_LABEL[mb_k]} → {BASE_MAT_LABEL[ma_k]} ({desc})")
                cat_drift = (
                    f"{PROC_CAT_MAP.get(base['category'], {}).get('short', base['category'])} → {PROC_CAT_MAP.get(m['category'], {}).get('short', m['category'])}"
                    if m["category"] != base["category"]
                    else ""
                )
            variants_out.append(
                {
                    "proc_id": m["proc_id"],
                    "passage_id": m["passage_id"],
                    "doc_id": m["doc_id"],
                    "doc_title": m["doc_title"],
                    "seq_idx": m["seq_idx"],
                    "title": m["title"],
                    "date_ah": m["date_ah"],
                    "date_ce": m["date_ce"],
                    "region": m["region"],
                    "discipline": m["discipline"],
                    "category": m["category"],
                    "ops": m["ops"],
                    "material_labels": m["material_labels"],
                    "facets": m.get("facets") or {},
                    "snippet": m["snippet"],
                    "is_base": idx_m == 0,
                    "similarity_to_base": sim_base,
                    "added_materials": added_m,
                    "dropped_materials": dropped_m,
                    "added_ops": added_o,
                    "dropped_ops": dropped_o,
                    "substitutions": subs,
                    "category_drift": cat_drift,
                }
            )

        avg_sim = round(sum(sims_to_base) / max(1, len(sims_to_base)), 3) if sims_to_base else 1.0
        tier = "near_identical" if avg_sim >= 0.72 else ("modified_variant" if avg_sim >= 0.48 else "cross_adaptation")
        dated_years = [m["date_ce"] for m in members if m["date_ce"] is not None]
        earliest = min(dated_years) if dated_years else None
        latest = max(dated_years) if dated_years else None
        discs = sorted({m["discipline"] for m in members})
        cats = sorted({m["category"] for m in members})
        cat_primary = Counter(m["category"] for m in members).most_common(1)[0][0]
        label = ", ".join(core_mats[:3]) if core_mats else base["title"][:50]

        fid = len(families) + 1
        for m in members:
            proc_to_family[m["proc_id"]] = fid
        families.append(
            {
                "family_id": fid,
                "label": label,
                "category": cat_primary,
                "categories": cats,
                "disciplines": discs,
                "is_cross_discipline": len(discs) >= 2,
                "is_cross_category": len(cats) >= 2,
                "variant_count": len(members),
                "manuscript_count": len(seen_docs),
                "avg_similarity": avg_sim,
                "match_tier": tier,
                "earliest_year": earliest,
                "latest_year": latest,
                "year_span": (latest - earliest) if (earliest is not None and latest is not None) else 0,
                "core_materials": core_mats,
                "has_substitutions": any(v["substitutions"] for v in variants_out),
                "variants": variants_out,
            }
        )

    families.sort(
        key=lambda f: (
            -(1 if f["is_cross_discipline"] else 0),
            -f["manuscript_count"],
            -f["avg_similarity"],
            -f["year_span"],
        )
    )
    # Re-assign clean 1..N IDs after sorting
    old_to_new: dict[int, int] = {}
    for new_id, f in enumerate(families, 1):
        old_to_new[f["family_id"]] = new_id
        f["family_id"] = new_id
    for k, old_id in list(proc_to_family.items()):
        proc_to_family[k] = old_to_new.get(old_id, old_id)

    # Compact serializable procedures list (drop raw sets)
    cat_counts: Counter[str] = Counter()
    procs_out: list[dict[str, Any]] = []
    for idx_c, c in enumerate(selected):
        cat_counts[c["category"]] += 1
        procs_out.append(
            {
                "proc_id": c["proc_id"],
                "passage_id": c["passage_id"],
                "doc_id": c["doc_id"],
                "doc_title": c["doc_title"],
                "seq_idx": c["seq_idx"],
                "title": c["title"],
                "date_ah": c["date_ah"],
                "date_ce": c["date_ce"],
                "region": c["region"],
                "discipline": c["discipline"],
                "source_type": c["source_type"],
                "category": c["category"],
                "ops": c["ops"],
                "material_labels": c["material_labels"],
                "facets": c.get("facets") or {},
                "snippet": c["snippet"],
                "proc_score": c["proc_score"],
                "family_id": proc_to_family.get(c["proc_id"]),
                "similar_count": len(kept_adj.get(idx_c, {})),
            }
        )

    payload = {
        "domain": domain,
        "total_extracted": len(procs_out),
        "family_count": len(families),
        "cross_discipline_families": sum(1 for f in families if f["is_cross_discipline"]),
        "category_counts": dict(cat_counts),
        "categories": [dict(c) for c in PROCEDURE_CATEGORIES],
        "families": families,
        "procedures": procs_out,
    }
    store.put_cached(cache_key, sig, payload)
    return payload


EVOLUTION_SYNTHESIS_PROMPT = """You are a historian of premodern science, medicine, cookery, alchemy, and craft technology.
You are given multiple dated historical manuscript passages grouped into a candidate variant family of a recipe, medical treatment, alchemical procedure, ink/dye formula, or craft method — sorted chronologically from earliest to latest.

Analyze how this procedure evolved across manuscripts, centuries, and regions. Never invent details not grounded in the snippets, and note honestly if any witness looks unrelated or from a different formula.
Return ONLY a valid JSON object:
{
  "family_title": "Clear English name for this shared formula, treatment, or process",
  "archetype_purpose": "1-sentence description of what this procedure produces or treats",
  "core_backbone": ["list of essential shared materials or steps present across versions"],
  "evolution_narrative": "2-4 sentence plain-English explanation of how the recipe/process changed over time, region, or discipline.",
  "key_modifications": [
    {"witness": "doc_id (year)", "proc_id": "exact proc_id", "change_type": "addition | omission | substitution | ratio_shift | purpose_drift | near_copy | possible_outlier", "detail": "Concise 1-sentence description of what changed in this version"}
  ],
  "historical_drivers": "Brief note on why these modifications likely happened (e.g., trade availability of sugar/camphor, regional substitutes, or adaptation from craft to medicine)."
}"""


RECIPE_EVOLUTION_SKEPTIC_PROMPT = """You are an adversarial Skeptic Historian of Premodern Medicine, Alchemy, Cookery & Technology auditing an automatically clustered Recipe / Procedure Variant Family.

Your job is to catch FALSE LUMPING — where automated keyword/ingredient clustering accidentally merged unrelated recipes, treatments, or non-recipe passages into one family.

Audit every witness carefully against these 5 failure checks:
1. DIFFERENT PURPOSE OR PRODUCT: e.g. a culinary dish lumped with an eye salve or dye merely because both share honey, vinegar, salt, or boiling.
2. DIFFERENT CORE ACTIVE MATERIAL OR HOMOGRAPH TRAP: e.g. lead-based ointment lumped with copper pigment, or homographs (colocynth vs leeches, bdellium resin vs leeches, etc.).
3. INCOMPATIBLE PROCESS / APPARATUS: e.g. cold maceration/poultice vs dry sublimation/cupellation.
4. FALSE EVOLUTIONARY LINEAGE: two standard independent formulas in the same genre treated as a chronological "mutation" of one another without shared signature ingredients or unique structure.
5. NOT A PROCEDURE: theoretical commentary, symptom list, or lexical entry misclassified as a recipe/treatment.

Be rigorous and specific. Only flag a witness as an outlier if the passage text actually supports the objection. Use the EXACT `proc_id` strings provided in the input.

Return ONLY a valid JSON object:
{
  "coherence_verdict": "coherent | mostly_coherent | mixed_family | spurious_lump",
  "coherence_score": 0.0,
  "summary": "2-3 sentence blunt critical assessment of whether these passages truly belong to one recipe/procedure family.",
  "true_core_proc_ids": ["exact proc_id of passages that genuinely belong to the main recipe family"],
  "flagged_outliers": [
    {
      "proc_id": "exact proc_id from input",
      "witness": "doc_title (year)",
      "flag_type": "unrelated_recipe | different_purpose | different_base_material | homograph_trap | not_a_procedure",
      "severity": "high | medium | low",
      "reason": "Specific 1-2 sentence explanation grounded in the passage text explaining why it does not belong with the others.",
      "suggested_verdict": "unrelated_lump | false_positive"
    }
  ],
  "suggested_subgroups": [
    {"label": "Short name for distinct subgroup if mixed", "proc_ids": ["exact proc_id"], "purpose": "What this subgroup actually makes or treats"}
  ],
  "evolution_critique": "1-2 sentence audit of whether any claimed historical evolution or substitutions are genuinely supported or overstated."
}"""


def _format_family_variants_for_prompt(fam: dict[str, Any], max_variants: int = 10) -> str:
    variants = (fam.get("variants") or [])[:max_variants]
    blocks: list[str] = []
    for i, v in enumerate(variants, 1):
        yr = f"{v['date_ce']} CE" if v.get("date_ce") is not None else "undated"
        diff_bits = []
        if v.get("added_materials"):
            diff_bits.append(f"+added: {', '.join(v['added_materials'][:5])}")
        if v.get("dropped_materials"):
            diff_bits.append(f"-dropped: {', '.join(v['dropped_materials'][:5])}")
        if v.get("substitutions"):
            diff_bits.append(f"swaps: {'; '.join(v['substitutions'][:2])}")
        if v.get("category_drift"):
            diff_bits.append(f"drift: {v['category_drift']}")
        blocks.append(
            f"[Variant {i} | proc_id={v['proc_id']}] {v['doc_id']} ({v['doc_title']}, {yr}, "
            f"{v['region'] or 'unknown region'}, discipline={v['discipline']}, category={v['category']}, "
            f"sim_to_base={int(round(v['similarity_to_base']*100))}%)\n"
            f"  Materials: {', '.join((v.get('material_labels') or [])[:8]) or '—'}\n"
            f"  Ops: {' -> '.join(v['ops']) or '—'} | Diff: {' | '.join(diff_bits) or 'earliest base witness'}\n"
            f"  Text: {v['snippet']}"
        )
    return "\n\n".join(blocks)


def critique_procedure_family_evolution(
    store: RediscoverStore,
    router: Any,
    domain: str,
    family_id: int,
    evolution: dict[str, Any] | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Run an adversarial Skeptic audit on a procedure family to flag unrelated lumped recipes."""
    idx = build_procedure_index(store, domain=domain)
    fam = next((f for f in idx["families"] if f["family_id"] == family_id), None)
    if not fam:
        raise ValueError(f"Procedure family #{family_id} not found in '{domain}'")

    valid_variants = {str(v["proc_id"]): v for v in (fam.get("variants") or [])[:10]}
    blocks_txt = _format_family_variants_for_prompt(fam, max_variants=10)
    ev_block = ""
    if evolution:
        ev_block = (
            f"\nClaimed Evolution Synthesis to audit:\n"
            f"- Title: {evolution.get('family_title', '')}\n"
            f"- Purpose: {evolution.get('archetype_purpose', '')}\n"
            f"- Narrative: {evolution.get('evolution_narrative', '')}\n"
        )

    user_prompt = (
        f"Domain: {domain}\n"
        f"Procedure Family #{family_id} ({fam['label']}) — {fam['variant_count']} variants across {fam['manuscript_count']} manuscripts\n"
        f"Core shared materials: {', '.join(fam['core_materials'])}\n"
        f"{ev_block}\n"
        f"Witness passages in this family:\n\n{blocks_txt}"
    )
    parsed, model_used = router.chat_json(
        system_prompt=RECIPE_EVOLUTION_SKEPTIC_PROMPT,
        user_prompt=user_prompt,
        model=model,
        role="dossier",
        temperature=0.15,
    )

    # Normalize & validate proc_ids strictly against the family's real witnesses
    verdict = str(parsed.get("coherence_verdict") or "mostly_coherent").strip().lower()
    if verdict not in {"coherent", "mostly_coherent", "mixed_family", "spurious_lump"}:
        verdict = "mostly_coherent"
    try:
        coh_score = round(max(0.0, min(1.0, float(parsed.get("coherence_score", 0.5)))), 2)
    except Exception:
        coh_score = 0.5

    raw_outliers = parsed.get("flagged_outliers") if isinstance(parsed.get("flagged_outliers"), list) else []
    outliers: list[dict[str, Any]] = []
    seen_out: set[str] = set()
    for item in raw_outliers:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("proc_id") or "").strip()
        if pid not in valid_variants:
            # Fuzzy fallback: match by doc_id substring if LLM slightly formatted proc_id
            w_hint = str(item.get("witness") or pid).lower()
            matched = next(
                (k for k, v in valid_variants.items() if k not in seen_out and (v["doc_id"].lower() in w_hint or (v.get("doc_title") or "").lower() in w_hint)),
                None,
            )
            if not matched:
                continue
            pid = matched
        if pid in seen_out:
            continue
        seen_out.add(pid)
        v_obj = valid_variants[pid]
        sug = str(item.get("suggested_verdict") or "unrelated_lump").strip().lower()
        if sug not in {"unrelated_lump", "false_positive"}:
            sug = "unrelated_lump"
        sev = str(item.get("severity") or "high").strip().lower()
        if sev not in {"high", "medium", "low"}:
            sev = "medium"
        outliers.append(
            {
                "proc_id": pid,
                "doc_id": v_obj["doc_id"],
                "seq_idx": v_obj["seq_idx"],
                "title": v_obj.get("title") or "",
                "witness": str(item.get("witness") or f"{v_obj.get('doc_title') or v_obj['doc_id']}").strip(),
                "flag_type": str(item.get("flag_type") or "unrelated_recipe").strip(),
                "severity": sev,
                "reason": str(item.get("reason") or "Flagged as unrelated to the core procedure family.").strip(),
                "suggested_verdict": sug,
            }
        )

    raw_core = parsed.get("true_core_proc_ids") if isinstance(parsed.get("true_core_proc_ids"), list) else []
    core_ids = [str(x).strip() for x in raw_core if str(x).strip() in valid_variants and str(x).strip() not in seen_out]
    if not core_ids:
        core_ids = [k for k in valid_variants if k not in seen_out]

    raw_subs = parsed.get("suggested_subgroups") if isinstance(parsed.get("suggested_subgroups"), list) else []
    subgroups: list[dict[str, Any]] = []
    for sg in raw_subs:
        if not isinstance(sg, dict):
            continue
        sg_pids = [str(x).strip() for x in (sg.get("proc_ids") or []) if str(x).strip() in valid_variants]
        if sg_pids:
            subgroups.append(
                {
                    "label": str(sg.get("label") or "Subgroup").strip(),
                    "proc_ids": sg_pids,
                    "purpose": str(sg.get("purpose") or "").strip(),
                }
            )

    # Hard consistency guard: if >= 1 high-severity outlier is flagged, verdict cannot claim pure 'coherent'
    if any(o["severity"] == "high" for o in outliers) and verdict == "coherent":
        verdict = "mixed_family"

    return {
        "family_id": family_id,
        "domain": domain,
        "model_used": model_used,
        "coherence_verdict": verdict,
        "coherence_score": coh_score,
        "summary": str(parsed.get("summary") or "").strip(),
        "true_core_proc_ids": core_ids,
        "flagged_outliers": outliers,
        "outlier_count": len(outliers),
        "suggested_subgroups": subgroups,
        "evolution_critique": str(parsed.get("evolution_critique") or "").strip(),
    }


def analyze_procedure_family_evolution(
    store: RediscoverStore,
    router: Any,
    domain: str,
    family_id: int,
    model: str | None = None,
    include_skeptic: bool = True,
) -> dict[str, Any]:
    """Use Lemonade LLM to produce an evolutionary synthesis + optional adversarial Skeptic audit."""
    idx = build_procedure_index(store, domain=domain)
    fam = next((f for f in idx["families"] if f["family_id"] == family_id), None)
    if not fam:
        raise ValueError(f"Procedure family #{family_id} not found in '{domain}'")

    blocks_txt = _format_family_variants_for_prompt(fam, max_variants=10)
    user_prompt = (
        f"Domain: {domain}\n"
        f"Procedure Family #{family_id} ({fam['label']}) — {fam['variant_count']} variants across {fam['manuscript_count']} manuscripts\n"
        f"Core shared materials: {', '.join(fam['core_materials'])}\n\n"
        + blocks_txt
    )
    parsed, model_used = router.chat_json(
        system_prompt=EVOLUTION_SYNTHESIS_PROMPT,
        user_prompt=user_prompt,
        model=model,
        role="dossier",
        temperature=0.2,
    )
    skeptic: dict[str, Any] | None = None
    if include_skeptic:
        try:
            skeptic = critique_procedure_family_evolution(
                store=store,
                router=router,
                domain=domain,
                family_id=family_id,
                evolution=parsed,
                model=model,
            )
        except Exception as exc:
            skeptic = {
                "coherence_verdict": "error",
                "summary": f"Skeptic audit failed: {exc}",
                "flagged_outliers": [],
                "outlier_count": 0,
                "suggested_subgroups": [],
            }
    return {
        "family_id": family_id,
        "domain": domain,
        "model_used": model_used,
        "evolution": parsed,
        "skeptic": skeptic,
    }


def get_structured_procedure_extraction_prompt(
    domain: str = "arabic_premodern",
    lens: str = "general_research",
) -> str:
    from rediscover.core.lenses import get_research_lens

    lang_map = {
        "arabic_premodern": "premodern Classical Arabic / Judaeo-Arabic (medicine, pharmacology, cookery, alchemy, crafts, rituals/talismans, civic/hisba administration, law, astronomy)",
        "greek_ancient": "Ancient / Late Antique / Byzantine Greek (medicine, papyri, magical papyri/PGM, civic/festival decrees, alchemy, dietetics, stones, engineering)",
        "latin_medieval": "Classical Roman / Medieval Latin (medicine, herbals, cookery, pigments, metallurgy, charters/legal procedures, liturgy/rituals, civic ordinances, architecture, agronomy)",
        "sanskrit_ayurveda": "Classical / Medieval Sanskrit (Ayurveda, Rasaśāstra alchemy/yantra, rituals/mantra/pūjā, festivals, astronomy/gaṇita, gemology, agronomy)",
        "historical_technical": "Early Modern & historical technical/archival texts (chemistry, assaying, metallurgy, pigments, recipes, rituals, civic/festival planning, legal/administrative instructions)",
    }
    lang_desc = lang_map.get(domain, lang_map["historical_technical"])
    lens_cfg = get_research_lens(lens)
    cat_list = " | ".join(c["id"] for c in PROCEDURE_CATEGORIES)
    return f"""You are an expert historian and structured multi-step protocol extractor for {lang_desc}.
Active Research Lens: {lens_cfg['label']} — prioritize extracting {lens_cfg['protocol_focus']}.

Read the provided historical passage carefully and extract EVERY actionable multi-step procedure, protocol, recipe, chemical/alchemical method, medical/clinical treatment, magical or liturgical ritual, festival/ceremony plan, civic/legal workflow, engineering/craft formula, or computational algorithm described in it.

CRITICAL RULES:
1. If the passage is purely theoretical discussion, narrative biography, symptom description, or glossary definitions WITHOUT an actionable multi-step procedure, ritual, plan, or formula, set `"has_procedure": false` and `"procedures": []`. NEVER hallucinate instructions where none exist!
2. If a passage contains 2 or more distinct procedures/protocols, extract EACH as a separate object in `"procedures"`.
3. Keep rare or technical material, reagent, ritual object, office/role, or apparatus names transliterated alongside their English meaning in `original_term`.
4. Adapt fields naturally to the genre:
   - For chemistry/alchemy/medicine/cookery/crafts: capture `ingredients` (with quantities/units/roles), `apparatus_and_tools`, `operations`, `method_steps`, `cautions_and_tests`.
   - For magical/liturgical rituals: also capture `conditions_and_timing` (astrological/lunar phase, fasting/purity), `locations_and_setting`, `actors_and_roles`, `spoken_formulas_or_clauses` (incantations/prayers/names invoked), and consecrated objects/materials.
   - For festival/civic/legal/administrative planning: capture `actors_and_roles` (officials, guilds, participants), `conditions_and_timing` (calendar dates, lead-up schedule), `locations_and_setting` (venues, routes), `ingredients` (provisions, budgets, offerings, documents), `spoken_formulas_or_clauses` (oaths, proclamations, clauses), and ordered `method_steps`.

Return ONLY a valid JSON object matching this exact schema:
{{
  "has_procedure": true,
  "passage_kind": "recipe | medical_treatment | surgical_clinical | alchemical_process | craft_formula | agronomy | ritual_magic | civic_festival_plan | legal_admin_procedure | astronomical_algorithm | engineering_method | general_instruction | theoretical_non_recipe | glossary_only",
  "procedures": [
    {{
      "title": "Concise descriptive English title",
      "original_name": "Original-script or transliterated historical name/rubric if explicitly named, else ''",
      "category": "{cat_list}",
      "preparation_type": "e.g. electuary, decoction, bhasma_calcination, sublimation, iron_gall_ink, dish, ritual_invocation, amulet_talisman, purification_rite, festival_plan, procession_protocol, civic_ordinance, legal_workflow, astronomical_algorithm, construction_method, general_protocol, other",
      "ingredients": [
        {{"name": "Material, ingredient, reagent, offering, provision, or required item", "original_term": "transliteration/source term", "quantity": "amount or 'unspecified'", "unit": "drachm/part/ounce/torches/dinars/etc or ''", "role": "active | base | solvent | binder | reagent | offering | provision | prop | document | other", "preparation_note": "e.g. roasted, consecrated, freshly slaughtered, sealed"}}
      ],
      "actors_and_roles": [
        {{"role": "Official, practitioner, officiant, magistrate, guild, witness, or participants", "responsibilities": "what this actor performs or provides"}}
      ],
      "conditions_and_timing": "Calendar date, astrological/lunar window, purity/fasting precondition, season, temperature, or ''",
      "locations_and_setting": ["e.g. workshop, temple courtyard, crossroads, town square, bathhouse"],
      "apparatus_and_tools": ["e.g. earthenware pot, mortar, alembic, cupping glass, silver lamella, banners, seal"],
      "spoken_formulas_or_clauses": ["Exact or summarized incantation, prayer, oath, decree clause, or proclamation (or [])"],
      "operations": ["GRIND", "DISSOLVE_STEEP", "MIX", "BOIL_HEAT", "CALCINE_ROAST", "DISTILL_SUBLIME", "STRAIN_FILTER", "APPLY_ADMINISTER", "BLOODLET_LEECH", "INVOKE_RECITE", "INSCRIBE_SEAL", "PURIFY_CONSECRATE", "PROCESSION_GATHER", "SCHEDULE_TIME", "ALLOCATE_PROVISION", "SWEAR_WITNESS", "MEASURE_COMPUTE"],
      "method_steps": ["Step 1...", "Step 2..."],
      "application_or_dosage": "Administration route, dosage, execution/delivery instructions, or operational trigger",
      "indications_or_purpose": ["Ailment treated, chemical product, ritual efficacy, festival/civic outcome, or technical goal"],
      "authority_cited": "Ancient/medieval authority, ruler, council, or tradition named in passage (e.g. Galen, Caraka, Hermes, City Council) or ''",
      "cautions_and_tests": "Contraindications, heat/timing cues, taboos, penalties, adulteration/completion tests, or ''",
      "confidence": "high | medium | low"
    }}
  ],
  "notes": "Brief 1-sentence note if passage was rejected as non-procedural or partially damaged."
}}"""


def extract_structured_procedures(
    router: Any,
    text: str,
    domain: str = "arabic_premodern",
    doc_id: str = "",
    doc_title: str = "",
    seq_idx: int = 0,
    passage_id: int | None = None,
    model: str | None = None,
    store: RediscoverStore | None = None,
    persist: bool = True,
    lens: str = "general_research",
) -> dict[str, Any]:
    """Deep LLM-based multi-step protocol, recipe, ritual, civic & technical procedure extractor."""
    snippet = (text or "").strip()
    if not snippet:
        raise ValueError("Passage text is empty")
    meta_hdr = f"Source: {doc_title or doc_id or 'custom passage'} (domain={domain}, lens={lens}, seq={seq_idx})\n\n"
    parsed, model_used = router.chat_json(
        system_prompt=get_structured_procedure_extraction_prompt(domain, lens=lens),
        user_prompt=f"{meta_hdr}Historical passage:\n{snippet[:4500]}",
        model=model,
        role="dossier",
        temperature=0.1,
    )
    has_proc = bool(parsed.get("has_procedure", False))
    raw_procs = parsed.get("procedures") if isinstance(parsed.get("procedures"), list) else []
    valid_cats = set(PROC_CAT_MAP.keys())
    clean_procs: list[dict[str, Any]] = []
    for p in raw_procs:
        if not isinstance(p, dict):
            continue
        title = str(p.get("title") or "").strip()
        if not title and not p.get("method_steps") and not p.get("ingredients") and not p.get("actors_and_roles"):
            continue
        cat = str(p.get("category") or "general_instruction").strip().lower()
        if cat not in valid_cats:
            cat = "general_instruction"
        conf = str(p.get("confidence") or "medium").strip().lower()
        if conf not in {"high", "medium", "low"}:
            conf = "medium"
        ings_clean = []
        for ing in (p.get("ingredients") if isinstance(p.get("ingredients"), list) else []):
            if isinstance(ing, dict) and (ing.get("name") or ing.get("original_term")):
                ings_clean.append(
                    {
                        "name": str(ing.get("name") or ing.get("original_term") or "").strip(),
                        "original_term": str(ing.get("original_term") or "").strip(),
                        "quantity": str(ing.get("quantity") or "").strip(),
                        "unit": str(ing.get("unit") or "").strip(),
                        "role": str(ing.get("role") or "").strip(),
                        "preparation_note": str(ing.get("preparation_note") or "").strip(),
                    }
                )
            elif isinstance(ing, str) and ing.strip():
                ings_clean.append({"name": ing.strip(), "original_term": "", "quantity": "", "unit": "", "role": "", "preparation_note": ""})
        actors_clean = []
        for act in (p.get("actors_and_roles") if isinstance(p.get("actors_and_roles"), list) else []):
            if isinstance(act, dict) and (act.get("role") or act.get("responsibilities")):
                actors_clean.append(
                    {
                        "role": str(act.get("role") or "").strip(),
                        "responsibilities": str(act.get("responsibilities") or "").strip(),
                    }
                )
            elif isinstance(act, str) and act.strip():
                actors_clean.append({"role": act.strip(), "responsibilities": ""})
        clean_procs.append(
            {
                "title": title or "Historical Protocol",
                "original_name": str(p.get("original_name") or "").strip(),
                "category": cat,
                "preparation_type": str(p.get("preparation_type") or "other").strip(),
                "ingredients": ings_clean,
                "actors_and_roles": actors_clean,
                "conditions_and_timing": str(p.get("conditions_and_timing") or "").strip(),
                "locations_and_setting": [str(x).strip() for x in (p.get("locations_and_setting") or []) if str(x).strip()],
                "apparatus_and_tools": [str(x).strip() for x in (p.get("apparatus_and_tools") or []) if str(x).strip()],
                "spoken_formulas_or_clauses": [str(x).strip() for x in (p.get("spoken_formulas_or_clauses") or []) if str(x).strip()],
                "operations": [str(x).strip() for x in (p.get("operations") or []) if str(x).strip()],
                "method_steps": [str(x).strip() for x in (p.get("method_steps") or []) if str(x).strip()],
                "application_or_dosage": str(p.get("application_or_dosage") or "").strip(),
                "indications_or_purpose": [str(x).strip() for x in (p.get("indications_or_purpose") or []) if str(x).strip()],
                "authority_cited": str(p.get("authority_cited") or "").strip(),
                "cautions_and_tests": str(p.get("cautions_and_tests") or "").strip(),
                "confidence": conf,
                "lens_used": lens,
            }
        )
    if not clean_procs:
        has_proc = False

    saved_rows: list[dict[str, Any]] = []
    if persist and store is not None and doc_id and clean_procs:
        saved_rows = store.save_extracted_procedures(
            domain=domain,
            doc_id=doc_id,
            seq_idx=seq_idx,
            passage_id=passage_id,
            model_used=model_used,
            procedures=clean_procs,
        )
    return {
        "domain": domain,
        "lens": lens,
        "doc_id": doc_id,
        "seq_idx": seq_idx,
        "passage_id": passage_id,
        "has_procedure": has_proc,
        "passage_kind": str(parsed.get("passage_kind") or ("recipe" if has_proc else "theoretical_non_recipe")),
        "procedure_count": len(clean_procs),
        "procedures": clean_procs,
        "notes": str(parsed.get("notes") or "").strip(),
        "model_used": model_used,
        "saved_count": len(saved_rows),
    }
