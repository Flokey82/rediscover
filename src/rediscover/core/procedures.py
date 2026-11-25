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
)
PROC_CAT_MAP: dict[str, dict[str, str]] = {c["id"]: c for c in PROCEDURE_CATEGORIES}

# Domain-specific procedural opener / imperative & dosage cues
_OPENER_RE: dict[str, re.Pattern[str]] = {
    "arabic_premodern": re.compile(
        r"(?:يؤخذ|يوخذ|خذ\s|صفة\s|صنعة\s|عمل\s|باب\s+في\s+عمل|باب\s+عمل|تركيب\s|نسخة\s|دواء\s+ينفع|طلاء\s+لل|معجون\s|شراب\s|كحل\s|مرهم\s|مداد\s|حبر\s|صباغ\s)"
    ),
    "greek_ancient": re.compile(
        r"(?:λαβ[εέὼώ]|σκευασ|σύνθεσι|συντίθ|μίξον|τρίψας|ἑψήσας|ἔμπλαστρ|κολλύρι|ἀντίδοτ|κατάπλασμ)",
        re.I,
    ),
    "latin_medieval": re.compile(
        r"\b(?:recipe|accipe|accipies|compositio|confectio|modus|sic\s+fac|teres|misce|coques|decoque|tempera|unguentum|emplastrum|conditum|liquamen)\b",
        re.I,
    ),
    "historical_technical": re.compile(
        r"\b(?:take\s|melt|calcine|distill|grind|dissolve|assay|cupel|temper|boil|mix)\b",
        re.I,
    ),
}

_MEASURE_RE: dict[str, re.Pattern[str]] = {
    "arabic_premodern": re.compile(
        r"(?:درهم|دراهم|مثقال|مثاقيل|أوقية|اوقية|أواق|رطل|أرطال|جزء|أجزاء|اجزاء|نصف|ربع|ثلث|دانق|دوانيق|قيراط|كف|قبضة|أصابع)"
    ),
    "greek_ancient": re.compile(
        r"(?:δραχμ|οὐγκί|οὐγγί|λίτρ|κοτύλ|μέρος|μέρη|ἥμισυ|ὀβολ|ξέστ)",
        re.I,
    ),
    "latin_medieval": re.compile(
        r"\b(?:unci\w*|libr\w*|drachm\w*|denari\w*|partes|pars|sextari\w*|cyath\w*|pond\w*|manipul\w*|modiu\w*)\b",
        re.I,
    ),
    "historical_technical": re.compile(r"\b(?:ounce|pound|dram|part|parts|grain|grains|measure)\b", re.I),
}

# Universal ordered operation primitives (shared across Arabic, Greek, Latin & English!)
OPERATION_RULES: tuple[tuple[str, dict[str, re.Pattern[str]]], ...] = (
    ("GRIND", {
        "arabic_premodern": re.compile(r"(?:يدق|يسحق|يطحن|ينخل|سحقا|دقا|مسحوق)"),
        "greek_ancient": re.compile(r"(?:τρίβ|τρίψ|λειώ|κόψ|κοπ)", re.I),
        "latin_medieval": re.compile(r"\b(?:ter\w+|contund\w*|pist\w*|pulver\w*|mol\w+)\b", re.I),
        "historical_technical": re.compile(r"\b(?:grind|pound|pulveriz\w*|crush)\b", re.I),
    }),
    ("DISSOLVE_STEEP", {
        "arabic_premodern": re.compile(r"(?:ينقع|يذاب|يحل|يبل|يغمر|يخمر)"),
        "greek_ancient": re.compile(r"(?:βρέξ|διαλύ|τήκ|ἐμβρέχ)", re.I),
        "latin_medieval": re.compile(r"\b(?:macer\w*|infund\w*|dissolv\w*|moll\w+)\b", re.I),
        "historical_technical": re.compile(r"\b(?:dissolve|steep|soak|macerate)\b", re.I),
    }),
    ("MIX", {
        "arabic_premodern": re.compile(r"(?:يخلط|يعجن|يمزج|يداف|يضرب|يلت)"),
        "greek_ancient": re.compile(r"(?:μίγ|μίξ|ἀναμί|φύρ|δεύ)", re.I),
        "latin_medieval": re.compile(r"\b(?:misc\w*|commisc\w*|temper\w*|subig\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:mix|blend|knead|combine)\b", re.I),
    }),
    ("BOIL_HEAT", {
        "arabic_premodern": re.compile(r"(?:يطبخ|يغلي|يفور|ينضج|على نار|بنار|يسخن|يوقد)"),
        "greek_ancient": re.compile(r"(?:ἕψ|ἑψ|ζέσ|θερμ|πυρ)", re.I),
        "latin_medieval": re.compile(r"\b(?:coqu\w*|decoqu\w*|ferve\w*|bulli\w*|ign\w+)\b", re.I),
        "historical_technical": re.compile(r"\b(?:boil|simmer|heat|cook|fire)\b", re.I),
    }),
    ("CALCINE_ROAST", {
        "arabic_premodern": re.compile(r"(?:يكلس|يحرق|يقلى|يشوى|محرق|مكلس|تشميع)"),
        "greek_ancient": re.compile(r"(?:καύ|καί|φρύγ|ὀπτ)", re.I),
        "latin_medieval": re.compile(r"\b(?:ur\w+|combur\w*|torre\w*|ass\w+|calcin\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:calcine|roast|burn|char)\b", re.I),
    }),
    ("DISTILL_SUBLIME", {
        "arabic_premodern": re.compile(r"(?:يقطر|تقطير|يصعد|تصعيد|أنبيق|انبيق|قرعة|أثال)"),
        "greek_ancient": re.compile(r"(?:ἄμβιξ|σταλάζ|ἀποστάζ)", re.I),
        "latin_medieval": re.compile(r"\b(?:destill\w*|distill\w*|sublim\w*|alembic\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:distill\w*|sublim\w*|alembic|retort)\b", re.I),
    }),
    ("MELT_SMELT", {
        "arabic_premodern": re.compile(r"(?:يسبك|سبك|بواتق|بوتقة|كور|يصهر|إذابة)"),
        "greek_ancient": re.compile(r"(?:χωνεύ|τήκ|χώνη|κάμιν)", re.I),
        "latin_medieval": re.compile(r"\b(?:fund\w*|liquefac\w*|confl\w*|fornac\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:smelt|melt|cupel|crucible|furnace|fuse)\b", re.I),
    }),
    ("STRAIN_FILTER", {
        "arabic_premodern": re.compile(r"(?:يصفى|يصفي|يعصر|يروق|خرقة|مصفاة)"),
        "greek_ancient": re.compile(r"(?:διηθ|ἐκθλίβ|πιέζ)", re.I),
        "latin_medieval": re.compile(r"\b(?:col\w+|percol\w*|exprim\w*|cribr\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:strain|filter|press|sieve)\b", re.I),
    }),
    ("DYE_COAT", {
        "arabic_premodern": re.compile(r"(?:يصبغ|صباغ|يطلي|طلاء|تذهيب|يلون|يكتب به|مداد)"),
        "greek_ancient": re.compile(r"(?:βάπτ|χρώζ|χρί|ἀλείφ)", re.I),
        "latin_medieval": re.compile(r"\b(?:ting\w*|tinct\w*|color\w*|inlin\w*|oblin\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:dye|tint|gild|coat|paint|stain)\b", re.I),
    }),
    ("DRY_COOL", {
        "arabic_premodern": re.compile(r"(?:يجفف|يبرد|في الظل|في الشمس|يترك|يجمد)"),
        "greek_ancient": re.compile(r"(?:ξηραίν|ψύχ|ἡλι)", re.I),
        "latin_medieval": re.compile(r"\b(?:sicc\w*|refriger\w*|sole|umbr\w*)\b", re.I),
        "historical_technical": re.compile(r"\b(?:dry|cool|cure|solidify)\b", re.I),
    }),
    ("APPLY_ADMINISTER", {
        "arabic_premodern": re.compile(r"(?:يشرب|يكتحل|يضمد|يحتمل|يتغرغر|يسعط|يدهن|يأكل|يؤكل)"),
        "greek_ancient": re.compile(r"(?:πίν|ἐπιχρί|καταπλάσσ|ἐνστάζ|δίδου)", re.I),
        "latin_medieval": re.compile(r"\b(?:bib\w+|inung\w*|impon\w*|fove\w*|ed\w+|sum\w+)\b", re.I),
        "historical_technical": re.compile(r"\b(?:apply|drink|ingest|anoint|pour)\b", re.I),
    }),
)

# Canonical multilingual base materials (tracks common ingredients & historic substitutions!)
BASE_MATERIALS: tuple[tuple[str, str, dict[str, re.Pattern[str]]], ...] = (
    ("honey", "Honey", {"arabic_premodern": re.compile(r"(?:عسل|العسل)"), "greek_ancient": re.compile(r"μέλιτ?|μελιτ", re.I), "latin_medieval": re.compile(r"\bmell?\w*\b", re.I)}),
    ("sugar", "Cane Sugar", {"arabic_premodern": re.compile(r"(?:سكر|السكر|طبرزد|فانيذ)"), "greek_ancient": re.compile(r"σάκχαρ", re.I), "latin_medieval": re.compile(r"\bsacchar\w*|zuccar\w*\b", re.I)}),
    ("vinegar", "Vinegar", {"arabic_premodern": re.compile(r"(?:خل\s|الخل|خل خمر)"), "greek_ancient": re.compile(r"ὄξο|ὄξει|ὀξ", re.I), "latin_medieval": re.compile(r"\bacet\w*\b", re.I)}),
    ("wine", "Wine", {"arabic_premodern": re.compile(r"(?:خمر|الخمر|نبيذ|شراب عتيق)"), "greek_ancient": re.compile(r"οἶν|οἴν", re.I), "latin_medieval": re.compile(r"\bvin(?:um|i|o|is)\b", re.I)}),
    ("olive_oil", "Olive Oil", {"arabic_premodern": re.compile(r"(?:زيت|الزيت|زيتون)"), "greek_ancient": re.compile(r"ἔλαι|ἐλαί", re.I), "latin_medieval": re.compile(r"\bole(?:um|i|o)\b", re.I)}),
    ("sesame_oil", "Sesame Oil", {"arabic_premodern": re.compile(r"(?:شيرج|الشيرج|دهن الحل|سمسم)"), "greek_ancient": re.compile(r"σήσαμ", re.I), "latin_medieval": re.compile(r"\bsesam\w*\b", re.I)}),
    ("rosewater", "Rosewater / Rose", {"arabic_premodern": re.compile(r"(?:ماء ورد|ماء الورد|دهن الورد|ورد أحمر|جوري)"), "greek_ancient": re.compile(r"ῥόδ|ῥοδίν", re.I), "latin_medieval": re.compile(r"\bros(?:a|ae|arum|ace\w*)\b", re.I)}),
    ("salt", "Salt", {"arabic_premodern": re.compile(r"(?:ملح|الملح|اندراني)"), "greek_ancient": re.compile(r"ἅλ(?:ς|ὸς|ὶ|α)", re.I), "latin_medieval": re.compile(r"\bsal(?:is|e|em)?\b", re.I)}),
    ("wax", "Beeswax", {"arabic_premodern": re.compile(r"(?:شمع|الشمع|موم)"), "greek_ancient": re.compile(r"κηρ[οόώ]", re.I), "latin_medieval": re.compile(r"\bcer(?:a|ae|am)\b", re.I)}),
    ("gum_arabic", "Gum Arabic", {"arabic_premodern": re.compile(r"(?:صمغ|الصمغ|صمغ عربي)"), "greek_ancient": re.compile(r"κόμμ", re.I), "latin_medieval": re.compile(r"\bgumm\w*\b", re.I)}),
    ("alum", "Alum", {"arabic_premodern": re.compile(r"(?:شب|الشب|شب يماني)"), "greek_ancient": re.compile(r"στυπτηρί", re.I), "latin_medieval": re.compile(r"\balum(?:en|in\w*)\b", re.I)}),
    ("vitriol", "Vitriol / Copperas", {"arabic_premodern": re.compile(r"(?:زاج|الزاج|قلقنت|قلقطار|قلفطار)"), "greek_ancient": re.compile(r"χάλκανθ|χαλκίτ|μίσυ", re.I), "latin_medieval": re.compile(r"\b(?:chalcanth\w*|atrament\w*|vitriol\w*)\b", re.I)}),
    ("gallnut", "Oak Gallnut", {"arabic_premodern": re.compile(r"(?:عفص|العفص)"), "greek_ancient": re.compile(r"κηκί[δσ]", re.I), "latin_medieval": re.compile(r"\bgall(?:a|ae|am|is)\b", re.I)}),
    ("sulfur", "Sulfur", {"arabic_premodern": re.compile(r"(?:كبريت|الكبريت)"), "greek_ancient": re.compile(r"θεῖον|θείου", re.I), "latin_medieval": re.compile(r"\bsulphur\w*|sulfur\w*\b", re.I)}),
    ("mercury", "Mercury / Quicksilver", {"arabic_premodern": re.compile(r"(?:زئبق|الزئبق|زيبق)"), "greek_ancient": re.compile(r"ὑδράργυρ", re.I), "latin_medieval": re.compile(r"\b(?:argentum\s+vivum|hydrargyr\w*|mercuri\w*)\b", re.I)}),
    ("borax", "Borax / Natron", {"arabic_premodern": re.compile(r"(?:بورق|البورق|تنكار|نطرون)"), "greek_ancient": re.compile(r"νίτρ|λίτρ", re.I), "latin_medieval": re.compile(r"\bnitr(?:um|i|o)\b|\bborac\w*\b", re.I)}),
    ("sal_ammoniac", "Sal Ammoniac", {"arabic_premodern": re.compile(r"(?:نوشادر|النوشادر|نشادر)"), "greek_ancient": re.compile(r"ἀμμωνιακ", re.I), "latin_medieval": re.compile(r"\bammoniac\w*\b", re.I)}),
    ("cinnabar", "Cinnabar / Vermilion", {"arabic_premodern": re.compile(r"(?:زنجفر|الزنجفر|سنجفر)"), "greek_ancient": re.compile(r"κιννάβαρ", re.I), "latin_medieval": re.compile(r"\b(?:cinnabar\w*|minium|minii)\b", re.I)}),
    ("verdigris", "Verdigris", {"arabic_premodern": re.compile(r"(?:زنجار|الزنجار)"), "greek_ancient": re.compile(r"ἰὸς\s+χαλκ|ἰοῦ", re.I), "latin_medieval": re.compile(r"\baerug\w*\b", re.I)}),
    ("arsenic_orpiment", "Orpiment / Realgar", {"arabic_premodern": re.compile(r"(?:زرنيخ|الزرنيخ)"), "greek_ancient": re.compile(r"ἀρσενικ|σανδαράχ", re.I), "latin_medieval": re.compile(r"\b(?:auripigment\w*|sandarac\w*|arsenic\w*)\b", re.I)}),
    ("indigo", "Indigo", {"arabic_premodern": re.compile(r"(?:نيلج|النيلج|نيلة|الوسمة)"), "greek_ancient": re.compile(r"ἰνδικόν|ἰνδικοῦ", re.I), "latin_medieval": re.compile(r"\bindic(?:um|i|o)\b", re.I)}),
    ("lapis_lazuli", "Lapis Lazuli", {"arabic_premodern": re.compile(r"(?:لازورد|اللازورد)"), "greek_ancient": re.compile(r"κυαν|σάπφειρ", re.I), "latin_medieval": re.compile(r"\b(?:caerule\w*|lazul\w*)\b", re.I)}),
    ("saffron", "Saffron", {"arabic_premodern": re.compile(r"(?:زعفران|الزعفران)"), "greek_ancient": re.compile(r"κρόκ[οου]", re.I), "latin_medieval": re.compile(r"\bcroc(?:um|i|o|us)\b", re.I)}),
    ("camphor", "Camphor", {"arabic_premodern": re.compile(r"(?:كافور|الكافور)"), "greek_ancient": re.compile(r"καφουρ", re.I), "latin_medieval": re.compile(r"\bcamphor\w*\b", re.I)}),
    ("musk", "Musk", {"arabic_premodern": re.compile(r"(?:مسك|المسك)"), "greek_ancient": re.compile(r"μόσχ", re.I), "latin_medieval": re.compile(r"\bmusc(?:us|i|o)\b", re.I)}),
    ("myrrh", "Myrrh", {"arabic_premodern": re.compile(r"(?:مر\s+صافي|المر\s|مر\s+بطارخ|مر\s+أحمر)"), "greek_ancient": re.compile(r"σμύρν", re.I), "latin_medieval": re.compile(r"\bmyrrh\w*|murr\w*\b", re.I)}),
    ("frankincense", "Frankincense", {"arabic_premodern": re.compile(r"(?:كندر|الكندر|لبان)"), "greek_ancient": re.compile(r"λίβαν|λιβανωτ", re.I), "latin_medieval": re.compile(r"\b(?:thus|turis|ture|olib\w*)\b", re.I)}),
    ("aloes", "Aloes / Aloeswood", {"arabic_premodern": re.compile(r"(?:صبر|الصبر|سقطري|عود هندي)"), "greek_ancient": re.compile(r"ἀλόη|ἀλόης", re.I), "latin_medieval": re.compile(r"\balo(?:e|es|en)\b", re.I)}),
    ("pepper", "Pepper", {"arabic_premodern": re.compile(r"(?:فلفل|الفلفل|دارفلفل)"), "greek_ancient": re.compile(r"πέπερ|πεπέρ", re.I), "latin_medieval": re.compile(r"\bpiper\w*\b", re.I)}),
    ("ginger", "Ginger", {"arabic_premodern": re.compile(r"(?:زنجبيل|الزنجبيل)"), "greek_ancient": re.compile(r"ζιγγίβερ", re.I), "latin_medieval": re.compile(r"\bzingiber\w*\b", re.I)}),
    ("cinnamon", "Cinnamon / Cassia", {"arabic_premodern": re.compile(r"(?:دارصيني|قرفة|سليخة)"), "greek_ancient": re.compile(r"κιννάμωμ|κασία", re.I), "latin_medieval": re.compile(r"\b(?:cinnam\w*|casi\w*)\b", re.I)}),
    ("myrobalan", "Myrobalan", {"arabic_premodern": re.compile(r"(?:إهليلج|اهليلج|هليلج|بليلج|أملج)"), "greek_ancient": re.compile(r"μυροβάλαν", re.I), "latin_medieval": re.compile(r"\bmyrobalan\w*\b", re.I)}),
    ("scammony", "Scammony", {"arabic_premodern": re.compile(r"(?:سقمونيا|السقمونيا|محمودة)"), "greek_ancient": re.compile(r"σκαμμωνί", re.I), "latin_medieval": re.compile(r"\bscammon\w*\b", re.I)}),
    ("colocynth", "Colocynth", {"arabic_premodern": re.compile(r"(?:حنظل|الحنظل|شحم الحنظل)"), "greek_ancient": re.compile(r"κολοκυνθ", re.I), "latin_medieval": re.compile(r"\bcolocynth\w*\b", re.I)}),
    ("opium_poppy", "Opium / Poppy", {"arabic_premodern": re.compile(r"(?:أفيون|افيون|خشخاش)"), "greek_ancient": re.compile(r"ὄπι|μήκων", re.I), "latin_medieval": re.compile(r"\b(?:opi\w*|papaver\w*)\b", re.I)}),
    ("wormwood", "Wormwood", {"arabic_premodern": re.compile(r"(?:أفسنتين|افسنتين|شيح)"), "greek_ancient": re.compile(r"ἀψίνθ", re.I), "latin_medieval": re.compile(r"\babsinth\w*\b", re.I)}),
    ("gold", "Gold", {"arabic_premodern": re.compile(r"(?:ذهب|الذهب|تبر|إبريز)"), "greek_ancient": re.compile(r"χρυσ[οόώ]", re.I), "latin_medieval": re.compile(r"\baur(?:um|i|o|ea)\b", re.I)}),
    ("silver", "Silver", {"arabic_premodern": re.compile(r"(?:فضة|الفضة|لجين)"), "greek_ancient": re.compile(r"ἄργυρ|ἀργύρ", re.I), "latin_medieval": re.compile(r"\bargent(?:um|i|o)\b", re.I)}),
    ("copper", "Copper / Brass", {"arabic_premodern": re.compile(r"(?:نحاس|النحاس|صفر|إقليميا|توبال)"), "greek_ancient": re.compile(r"χαλκ[οόώ]", re.I), "latin_medieval": re.compile(r"\b(?:aeris|aere|cupr\w*|orichalc\w*)\b", re.I)}),
    ("iron_steel", "Iron / Steel", {"arabic_premodern": re.compile(r"(?:حديد|الحديد|فولاذ|الفولاذ|خبث الحديد)"), "greek_ancient": re.compile(r"σίδηρ|σιδήρ", re.I), "latin_medieval": re.compile(r"\bferr(?:um|i|o)\b", re.I)}),
    ("lead", "Lead / Litharge", {"arabic_premodern": re.compile(r"(?:رصاص|الرصاص|أسرب|مرتك|مرداسنج|إسفيداج)"), "greek_ancient": re.compile(r"μόλυβδ|λιθάργυρ|ψιμύθι", re.I), "latin_medieval": re.compile(r"\b(?:plumb\w*|lithargyr\w*|ceruss\w*)\b", re.I)}),
    ("lime_mortar", "Lime / Chalk", {"arabic_premodern": re.compile(r"(?:نورة|النورة|كلس|الكلس|جير|جبس)"), "greek_ancient": re.compile(r"ἄσβεστ|γύψ|τίταν", re.I), "latin_medieval": re.compile(r"\b(?:calc(?:is|em|e)|gyps\w*|haren\w*)\b", re.I)}),
    ("egg", "Egg / Albumen", {"arabic_premodern": re.compile(r"(?:بيض|البيض|صفار|بياض البيض)"), "greek_ancient": re.compile(r"ᾠ[οόώ]|ὠ[οόώ]", re.I), "latin_medieval": re.compile(r"\bov(?:um|i|o|a|orum)\b", re.I)}),
    ("milk_butter", "Milk / Ghee / Butter", {"arabic_premodern": re.compile(r"(?:لبن|اللبن|سمن|السمن|زبد)"), "greek_ancient": re.compile(r"γάλα|βούτυρ", re.I), "latin_medieval": re.compile(r"\b(?:lac|lactis|butyr\w*)\b", re.I)}),
    ("pitch_resin", "Pitch / Pine Resin", {"arabic_premodern": re.compile(r"(?:زفت|الزفت|قطران|راتينج|قلفونيا|مصطكي)"), "greek_ancient": re.compile(r"πίσσ|ῥητίν|μαστίχ", re.I), "latin_medieval": re.compile(r"\b(?:pic(?:is|em|e)|resin\w*|mastic\w*)\b", re.I)}),
    ("lac_kermes", "Lac / Kermes Red", {"arabic_premodern": re.compile(r"(?:لك\s|اللك|قرمز|القرمز|بقم|فوة)"), "greek_ancient": re.compile(r"κόκκ|ἐρυθρόδαν", re.I), "latin_medieval": re.compile(r"\b(?:cocc\w*|rubia|purpur\w*)\b", re.I)}),
    ("antimony_kohl", "Antimony / Stibium", {"arabic_premodern": re.compile(r"(?:إثمد|اثمد|كحل أصفهاني|توتياء)"), "greek_ancient": re.compile(r"στίμμ|καδμεί", re.I), "latin_medieval": re.compile(r"\b(?:stibi\w*|cadmi\w*)\b", re.I)}),
)
BASE_MAT_LABEL: dict[str, str] = {m[0]: m[1] for m in BASE_MATERIALS}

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
    if discipline == "crafts_manufacturing" or discipline == "engineering":
        return "metallurgy_craft"
    return "medical_treatment"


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
    cache_key = f"procedures_index_v1:{domain}"
    sig = store.cluster_signature()
    if not force:
        cached = store.get_cached(cache_key, sig)
        if cached is not None:
            return cached

    opener_re = _OPENER_RE.get(domain, _OPENER_RE["arabic_premodern"])
    measure_re = _MEASURE_RE.get(domain, _MEASURE_RE["arabic_premodern"])
    op_pats = [(op_name, rules[domain]) for op_name, rules in OPERATION_RULES if domain in rules]
    mat_pats = [(mid, rules[domain]) for mid, _, rules in BASE_MATERIALS if domain in rules]
    if domain == "greek_ancient":
        opener_re = re.compile(_strip_diacritics(opener_re.pattern), re.I)
        measure_re = re.compile(_strip_diacritics(measure_re.pattern), re.I)
        op_pats = [(op_name, re.compile(_strip_diacritics(p.pattern), re.I)) for op_name, p in op_pats]
        mat_pats = [(mid, re.compile(_strip_diacritics(p.pattern), re.I)) for mid, p in mat_pats]

    # Pre-fetch rare clusters per passage (only clean clusters appearing in >= 2 docs)
    # Build passage_id -> list of (cluster_key, display_label, idf)
    cluster_info: dict[int, tuple[str, str, float]] = {}
    for cr in store.conn.execute(
        """
        SELECT c.cluster_id, c.canonical_form, c.idf_score, d.english_gloss, d.transliteration
        FROM clusters c
        LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
        WHERE c.domain = ? AND c.near_known_flag = 0 AND c.doc_count >= 2
        """,
        (domain,),
    ).fetchall():
        cid = int(cr["cluster_id"])
        rom = cr["transliteration"] or store._romanize_for_domain(domain, cr["canonical_form"])
        lbl = f"{cr['english_gloss']} ({rom})" if cr["english_gloss"] else rom
        cluster_info[cid] = (f"cl:{cid}", lbl, max(1.2, float(cr["idf_score"] or 2.0)))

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
                    ckey, clbl, cidf = info
                    pid_to_rare[int(row["passage_id"])].add(ckey)
                    mat_labels[ckey] = clbl
                    mat_idf[ckey] = cidf

    # Finalize material sets + compute empirical IDF for base materials
    # Keep all detected base materials + top-8 highest-IDF rare clusters per passage so long Greek/Latin
    # passages with dozens of non-recipe rare words do not dilute recipe similarity.
    mat_df: Counter[str] = Counter()
    for c in selected:
        bm_keys = {f"bm:{m}" for m in c["base_mats"]}
        rare_sorted = sorted(pid_to_rare.get(c["passage_id"], set()), key=lambda k: -mat_idf.get(k, 1.0))[:8]
        all_mats = bm_keys | set(rare_sorted)
        c["materials"] = sorted(all_mats)
        c["material_labels"] = [mat_labels.get(m, m) for m in sorted(all_mats)[:12]]
        c["category"] = _classify_procedure_category(c["discipline"], c["snippet"], c["ops"], c["base_mats"])
        c["proc_id"] = f"{c['doc_id']}:{c['seq_idx']}"
        for m in all_mats:
            mat_df[m] += 1

    n_procs = max(1, len(selected))
    for m, df in mat_df.items():
        if m not in mat_idf:
            mat_idf[m] = round(math.log((n_procs + 1) / (df + 1)) + 1.0, 3)

    # Build inverted index for fast cross-manuscript similarity matching
    inv: dict[str, list[int]] = defaultdict(list)
    for idx, c in enumerate(selected):
        for m in c["materials"]:
            # Skip ultra-ubiquitous materials (> 45% of all procedures) from candidate seeding
            if mat_df[m] <= max(10, int(n_procs * 0.45)):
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
        ma, mb = set(pa["materials"]), set(pb["materials"])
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
You are given multiple dated historical manuscript variants of a SIMILAR recipe, medical treatment, alchemical procedure, ink/dye formula, or craft method — sorted chronologically from earliest to latest.

Analyze how this procedure evolved across manuscripts, centuries, and regions. Never invent details not grounded in the snippets.
Return ONLY a valid JSON object:
{
  "family_title": "Clear English name for this shared formula, treatment, or process",
  "archetype_purpose": "1-sentence description of what this procedure produces or treats",
  "core_backbone": ["list of essential shared materials or steps present across versions"],
  "evolution_narrative": "2-4 sentence plain-English explanation of how the recipe/process changed over time, region, or discipline.",
  "key_modifications": [
    {"witness": "doc_id (year)", "change_type": "addition | omission | substitution | ratio_shift | purpose_drift | near_copy", "detail": "Concise 1-sentence description of what changed in this version"}
  ],
  "historical_drivers": "Brief note on why these modifications likely happened (e.g., trade availability of sugar/camphor, regional substitutes, or adaptation from craft to medicine)."
}"""


def analyze_procedure_family_evolution(
    store: RediscoverStore,
    router: Any,
    domain: str,
    family_id: int,
    model: str | None = None,
) -> dict[str, Any]:
    """Use Lemonade LLM to produce a plain-English evolutionary synthesis of a procedure variant family."""
    idx = build_procedure_index(store, domain=domain)
    fam = next((f for f in idx["families"] if f["family_id"] == family_id), None)
    if not fam:
        raise ValueError(f"Procedure family #{family_id} not found in '{domain}'")

    variants = fam["variants"][:5]
    blocks: list[str] = []
    for i, v in enumerate(variants, 1):
        yr = f"{v['date_ce']} CE" if v.get("date_ce") is not None else "undated"
        diff_bits = []
        if v.get("added_materials"):
            diff_bits.append(f"+added: {', '.join(v['added_materials'][:4])}")
        if v.get("dropped_materials"):
            diff_bits.append(f"-dropped: {', '.join(v['dropped_materials'][:4])}")
        if v.get("substitutions"):
            diff_bits.append(f"swaps: {'; '.join(v['substitutions'][:2])}")
        if v.get("category_drift"):
            diff_bits.append(f"drift: {v['category_drift']}")
        blocks.append(
            f"[Variant {i}] {v['doc_id']} ({v['doc_title']}, {yr}, {v['region'] or 'unknown region'}, "
            f"discipline={v['discipline']}, sim_to_base={int(round(v['similarity_to_base']*100))}%)\n"
            f"  Ops: {' -> '.join(v['ops']) or '—'} | Diff: {' | '.join(diff_bits) or 'earliest base witness'}\n"
            f"  Text: {v['snippet']}"
        )

    user_prompt = (
        f"Domain: {domain}\n"
        f"Procedure Family #{family_id} ({fam['label']}) — {fam['variant_count']} variants across {fam['manuscript_count']} manuscripts\n"
        f"Core shared materials: {', '.join(fam['core_materials'])}\n\n"
        + "\n\n".join(blocks)
    )
    parsed, model_used = router.chat_json(
        system_prompt=EVOLUTION_SYNTHESIS_PROMPT,
        user_prompt=user_prompt,
        model=model,
        role="dossier",
        temperature=0.2,
    )
    return {
        "family_id": family_id,
        "domain": domain,
        "model_used": model_used,
        "evolution": parsed,
    }
