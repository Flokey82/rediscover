"""Classical Greek (Dioscorides / Galen) and Medieval Latin (Circa Instans) Etymon Bridge.

Closes the full Mediterranean & Islamicate medical transmission chain:
  Ancient Greek -> Late Antique Syriac -> Classical Arabic -> Judaeo-Arabic (Cairo Genizah) -> Medieval Latin.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from rediscover.domains.arabic_premodern.rasm import normalize_arabic, romanize_arabic

# Curated scholarly lexicon of Greco-Arabic & Medieval Latin materia medica, anatomy, pathology,
# dosage units, and physician authorities (Dioscorides De Materia Medica, Galen, Antidotarium Nicolai, Circa Instans).
# Format: (greek_script, greek_translit, latin_medieval, english_meaning, category, arabic_keys_hint)
CLASSICAL_ETYMONS: list[tuple[str, str, str, str, str, tuple[str, ...]]] = [
    ("ἀγαρικόν", "agarikon", "agaricum", "Agarikon fungus (Laricifomes officinalis)", "plant", ("غاريقون", "اغاريقون")),
    ("πράσιον", "prasion", "prassium / marrubium", "White horehound (Marrubium vulgare)", "plant", ("فراسيون",)),
    ("ἀψίνθιον", "apsinthion", "absinthium", "Wormwood (Artemisia absinthium)", "plant", ("افسنتين", "افسنتيون")),
    ("σκαμμωνία", "skammonia", "scammonea", "Scammony resin (Convolvulus scammonia)", "plant", ("سقمونيا", "محمودة")),
    ("ἐπίθυμον", "epithymon", "epithymum", "Dodder of thyme (Cuscuta epithymum)", "plant", ("افتيمون", "افيثيمون")),
    ("ἀκακία", "akakia", "acacia", "Acacia gum / pod juice (Vachellia nilotica)", "plant", ("اقاقيا",)),
    ("ἴρις", "iris", "iris / ireos", "Orris root (Iris germanica / florentina)", "plant", ("ايرسا", "ارسا")),
    ("καδμεία / κλιμία", "kadmeia / klimia", "cadmia / climia", "Calamine / zinc-copper furnace slag", "mineral", ("اقليميا", "قليميا")),
    ("κηρωτή", "kerote", "cerotum", "Wax salve / cerate ointment", "compound_drug", ("قيروطي",)),
    ("θηριακή", "theriake", "theriaca", "Theriac (compound antidote against poisons)", "compound_drug", ("ترياق", "درياق")),
    ("ἱερά (πικρά)", "hiera pikra", "hiera picra", "Hiera electuary (bitter purging paste)", "compound_drug", ("ايارج", "فيقرا")),
    ("διαχύλων", "diachylon", "diachylon", "Diachylon mucilage plaster/ointment", "compound_drug", ("دياخيلون",)),
    ("στομαχικόν", "stomachikon", "stomachicum", "Stomachic compound electuary", "compound_drug", ("اصطمخيقون", "اسطمخيقون")),
    ("εὐφόρβιον", "euphorbion", "euphorbium", "Euphorbium spurge resin (Euphorbia resinifera)", "plant", ("فربيون", "افربيون")),
    ("κόστος", "kostos", "costus", "Costus root (Dolomiaea costus)", "plant", ("قسط", "قسطوس")),
    ("ἀριστολοχία", "aristolochia", "aristolochia", "Birthwort root (Aristolochia)", "plant", ("ارسطولوخيا",)),
    ("γεντιανή", "gentiane", "gentiana", "Gentian root (Gentiana lutea)", "plant", ("جنطيانا", "جنطيا")),
    ("μελαγχολία", "melancholia", "melancholia", "Melancholia / black-bile disorder", "disease_symptom", ("ماليخوليا", "ملنخوليا")),
    ("φλεγμονή", "phlegmone", "phlegmone", "Phlegmone / hot inflammatory swelling", "disease_symptom", ("فلغموني",)),
    ("βασιλική (φλέψ)", "basilike phleps", "vena basilica", "Basilic vein (phlebotomy site)", "anatomy", ("باسليق",)),
    ("χυμός", "chymos", "chymus", "Chyme / bodily humor fluid", "anatomy", ("كيموس", "كيموسات")),
    ("φλέγμα", "phlegma", "phlegma", "Phlegm (one of the four humors)", "anatomy", ("بلغم", "بلغميا")),
    ("ἐπιδημία", "epidemia", "epidemia", "Epidemic disease (Hippocratic Epidemics)", "disease_symptom", ("افيذيميا", "ابيديميا")),
    ("κατὰ γένη", "kata gene", "De compositione per genera", "Galen's On Compound Drugs by Genre (Katagenes)", "person_source", ("قاطاجانس", "قاطاجاني")),
    ("ὀβολός", "obolos", "obolus", "Obol (Greek apothecary weight ~0.7g)", "measurement", ("ابولوس", "ابولسات", "اوبولوس")),
    ("κύαθος", "kyathos", "cyathus", "Kyathos (Greek liquid ladle measure ~45ml)", "measurement", ("قوانوس", "قوانوسات", "قواثوس")),
    ("κοτύλη", "kotyle", "cotyla", "Kotyle (Greek liquid measure ~270ml)", "measurement", ("قوطولي", "قوطولوس")),
    ("οὐγκία", "ounkia", "uncia", "Ounce (apothecary weight)", "measurement", ("اوقية", "اواق")),
    ("ὀξύμελι", "oxymeli", "oxymel", "Oxymel (honey-vinegar syrup)", "compound_drug", ("سكنجبين", "اكسومالي")),
    ("ὑδρόμελι", "hydromeli", "hydromel", "Hydromel (honey-water)", "compound_drug", ("ادرومالي",)),
    ("ἀλόη", "aloe", "aloe socotrina", "Aloes resin (Aloe perryi / vera)", "plant", ("صبر", "سقطري")),
    ("ὕσσωπος", "hyssopos", "hyssopus", "Hyssop herb (Hyssopus officinalis)", "plant", ("زوفا", "زوفى")),
    ("σάμψυχον / ἀμάρακον", "sampsychon", "majorana", "Sweet marjoram (Origanum majorana)", "plant", ("مرزنجوش", "مردقوش", "سمسق")),
    ("χαμαίμηλον", "chamaimelon", "camomilla", "Chamomile (Matricaria chamomilla)", "plant", ("بابونج", "اقحوان")),
    ("ἀσπάραγος", "asparagos", "asparagus", "Asparagus", "plant", ("هليون",)),
    ("βερβερίς", "berberis", "berberis", "Barberry (Berberis vulgaris)", "plant", ("برباريس", "رباريس", "انبرباريس")),
    ("πύρεθρον", "pyrethron", "pyrethrum", "Pellitory root (Anacyclus pyrethrum)", "plant", ("عاقرقرحا", "قرحا")),
    ("καστόριον", "kastorion", "castoreum", "Castoreum (beaver scent sac)", "animal_product", ("جندبيدستر", "قسطوريون")),
    ("ὑοσκύαμος", "hyoskyamos", "hyoscyamus", "Henbane (Hyoscyamus niger)", "plant", ("بنج", "سيكران", "اوسقياموس")),
    ("μανδραγόρας", "mandragoras", "mandragora", "Mandrake root (Mandragora officinarum)", "plant", ("يبروح", "لفاح", "مندراغورس")),
    ("κενταύριον", "kentaurion", "centaurea", "Centaury herb (Centaurium erythraea)", "plant", ("قنطوريون",)),
    ("πολυπόδιον", "polypodion", "polypodium", "Polypody fern root (Polypodium vulgare)", "plant", ("بسفايج", "بولوبوديون")),
    ("ἄσαρον", "asaron", "asarum", "Asarabacca root (Asarum europaeum)", "plant", ("اسارون",)),
    ("ἄκορον", "akoron", "acorus", "Sweet flag rhizome (Acorus calamus)", "plant", ("وج", "اقورون")),
    ("εὐπατόριον", "eupatorion", "eupatorium", "Agrimony / Eupatorium herb", "plant", ("غافث", "اوفاطوريون")),
    ("βούγλωσσον", "bouglosson", "borago / buglossa", "Borage / ox-tongue herb", "plant", ("لسان الثور", "بوغلصن")),
    ("κολοκυνθίς", "kolokynthis", "coloquintida", "Colocynth pulp (Citrullus colocynthis)", "plant", ("حنظل", "شحم الحنظل")),
    ("μαστίχη", "mastiche", "mastix", "Mastic resin (Pistacia lentiscus)", "plant", ("مصطكى", "مصطكا")),
    ("στύραξ", "styrax", "storax", "Storax resin (Liquidambar / Styrax)", "plant", ("ميعة", "اصطرك")),
    ("χαλβάνη", "chalbane", "galbanum", "Galbanum gum-resin (Ferula galbaniflua)", "plant", ("قنة", "بارزد")),
    ("σαγαπηνόν", "sagapenon", "sagapenum", "Sagapenum gum-resin (Ferula persica)", "plant", ("سكبينج",)),
    ("ὀποπάναξ", "opopanax", "opopanax", "Opopanax gum-resin", "plant", ("جاوشير", "جوشير")),
    ("ἀμμωνιακόν", "ammoniakon", "gummi ammoniacum", "Gum ammoniac (Dorema ammoniacum)", "plant", ("اشق", "وشق")),
    ("σαρκοκόλλα", "sarkokolla", "sarcocolla", "Sarcocolla resin (Astragalus sarcocolla)", "plant", ("عنزروت", "انزروت")),
    ("γλαύκιον", "glaukion", "glaucium / memitha", "Horned poppy juice (Glaucium corniculatum)", "plant", ("ماميثا",)),
    ("λίθαργυρος", "lithargyros", "lithargyrum", "Litharge (lead monoxide)", "mineral", ("مرداسنج", "مرقشيتا")),
    ("ψιμύθιον", "psimythion", "cerussa", "White lead (ceruse)", "mineral", ("اسفيذاج", "اسفيداج")),
    ("κιννάβαρι", "kinnabari", "cinnabaris", "Cinnabar (mercuric sulfide / dragon's blood)", "mineral", ("زنجفر", "قنبار")),
    ("ἀρσενικόν", "arsenikon", "auripigmentum", "Orpiment / yellow arsenic sulfide", "mineral", ("زرنيخ",)),
    ("χαλκῖτις", "chalkitis", "colcothar / chalcitis", "Copper vitriol ore", "mineral", ("قلقطار", "قلقديس", "زاج")),
    ("σπόγγος", "spongos", "spongia", "Sea sponge", "animal_product", ("اسفنج",)),
    ("κοράλλιον", "korallion", "corallium", "Red coral", "mineral", ("بسد", "مرجان", "قرليون")),
    ("Ἱπποκράτης", "Hippokrates", "Hippocrates", "Hippocrates of Cos (Greek physician)", "person_source", ("ابقراط", "بقراط")),
    ("Γαληνός", "Galenos", "Galenus", "Galen of Pergamon (Greek physician)", "person_source", ("جالينوس",)),
    ("Διοσκουρίδης", "Dioskurides", "Dioscorides", "Pedanius Dioscorides (De Materia Medica)", "person_source", ("ديسقوريدس", "ديوسقوريدس")),
    ("Ὀριβάσιος", "Oribasios", "Oribasius", "Oribasius of Pergamon (Byzantine physician)", "person_source", ("اوريباسيوس", "اريباسيوس")),
    ("Φιλάγριος", "Philagrios", "Philagrius", "Philagrius of Epirus (Greek physician)", "person_source", ("فيلغريوس", "فليغريوس")),
    ("Παῦλος Αἰγινήτης", "Paulos Aiginetes", "Paulus Aegineta", "Paul of Aegina (Byzantine medical encyclopedist)", "person_source", ("فولس", "بولس")),
    ("Ἀντύλλος", "Antyllos", "Antyllus", "Antyllus (Greek surgeon & physician)", "person_source", ("انطيلس",)),
    ("Μάγνος", "Magnos", "Magnus", "Magnus of Emesa / Nisibis (Greek physician)", "person_source", ("ماغنس", "مغنس")),
    ("Ῥοῦφος", "Rouphos", "Rufus Ephesius", "Rufus of Ephesus (Greek physician)", "person_source", ("روفس",)),
    ("Ἀρχιγένης", "Archigenes", "Archigenes", "Archigenes of Apamea (Greek physician)", "person_source", ("ارخيجانس", "اركيجانس")),
    ("Ἀνδρόμαχος", "Andromachos", "Andromachus", "Andromachus (inventor of Theriac)", "person_source", ("اندروماخس",)),
    ("Κρίτων", "Kriton", "Crito", "Crito of Heraclea (Greek cosmetologist/physician)", "person_source", ("قريطون",)),
    ("Ἀσκληπιάδης", "Asklepiades", "Asclepiades", "Asclepiades Pharmakion", "person_source", ("اسقليبياذس",)),
    ("ἀρτεμισία", "artemisia", "artemisia", "Mugwort (Artemisia vulgaris)", "plant", ("برنجاسف", "ارطاماسيا")),
    ("πετροσέλινον", "petroselinon", "petroselinum", "Rock parsley (Petroselinum)", "plant", ("فطراساليون", "بطراساليون")),
    ("σέσελι", "seseli", "seseli", "Hartwort / Meadow saxifrage (Seseli)", "plant", ("سساليوس", "ساساليوس")),
    ("ἄμμι", "ammi", "ammi / ameos", "Ajwain / Bishop's weed (Trachyspermum ammi)", "plant", ("نانخواه", "نانخوه", "اموس")),
    ("γλυκύρριζα", "glykyrrhiza", "liquiritia", "Licorice root (Glycyrrhiza glabra)", "plant", ("سوس", "رب السوس")),
    ("μυροβάλανος", "myrobalanos", "myrobalanus", "Myrobalan fruit (Terminalia chebula)", "plant", ("اهليلج", "هليلج", "بليلج", "املج")),
    ("ἀνακάρδιον", "anakardion", "anacardium", "Marking nut (Semecarpus anacardium)", "plant", ("بلاذر",)),
    ("κιννάμωμον", "kinnamomon", "cinnamomum", "Cinnamon bark", "plant", ("دارصيني", "قرفة", "قنامومن")),
    ("νάρδος", "nardos", "spica nardi", "Spikenard (Nardostachys jatamansi)", "plant", ("سنبل", "ناردين")),
    ("καρδάμωμον", "kardamomon", "cardamomum", "Cardamom seed", "plant", ("قاقلة", "هال", "قردمانا")),
    ("κύπερος", "kyperos", "cyperus", "Nutgrass / galingale sedge (Cyperus rotundus)", "plant", ("سعد", "قوباروس")),
    ("σχοῖνος", "schoinos", "squinanthum", "Camel grass / lemongrass (Cymbopogon schoenanthus)", "plant", ("اذخر",)),
    ("ζιγγίβερι", "zingiberi", "zingiber", "Ginger rhizome", "plant", ("زنجبيل",)),
    ("κρόκος", "krokos", "crocus", "Saffron (Crocus sativus)", "plant", ("زعفران", "قروقوماغما")),
    ("ψύλλιον", "psyllion", "psyllium", "Fleawort / psyllium seed (Plantago afra)", "plant", ("بزرقطونا", "اسفيوس")),
    ("καρυόφυλλον", "karyophyllon", "caryophyllus", "Clove (Syzygium aromaticum)", "plant", ("قرنفل",)),
    ("ξυλαλόη", "xylaloe", "lignum aloes", "Agarwood / aloeswood (Aquilaria)", "plant", ("عود", "النجوج")),
    ("λάδανον", "ladanon", "ladanum", "Labdanum resin (Cistus creticus)", "plant", ("لاذن", "لادن")),
    ("βδέλλιον", "bdellion", "bdellium", "Bdellium resin (Commiphora mukul)", "plant", ("مقل",)),
    ("σμύρνα", "smyrna", "myrrha", "Myrrh resin (Commiphora myrrha)", "plant", ("مر",)),
    ("λίβανος", "libanos", "olibanum", "Frankincense (Boswellia sacra)", "plant", ("كندر", "لبان")),
    ("φού", "phou", "valeriana / fu", "Valerian root (Valeriana)", "plant", ("فو",)),
    ("σταφὶς ἀγρία", "staphis agria", "staphisagria", "Stavesacre seed (Delphinium staphisagria)", "plant", ("ميويزج", "زبيب الجبل")),
    ("ἑλλέβορος", "helleboros", "helleborus", "Hellebore root (Veratrum / Helleborus)", "plant", ("خربق",)),
    ("πίσσα", "pissa", "pix liquida", "Pitch / pine tar", "mineral", ("زفت", "قطران")),
    ("ἄσφαλτος", "asphaltos", "bitumen / mumia", "Bitumen / natural asphalt", "mineral", ("قفر اليهود", "حمر", "مومياء")),
    ("νίτρον", "nitron", "nitrum / borax", "Natron / borax mineral salt", "mineral", ("بورق", "نطرون")),
    ("στυπτηρία", "stypteria", "alumen", "Alum salt", "mineral", ("شب",)),
    ("κύαμος", "kyamos", "faba", "Broad bean / fava bean (Vicia faba)", "food_dish", ("باقلاء", "باقلا")),
    ("κεράτιον", "keration", "siliqua / carob", "Carob pod & carat weight (Ceratonia siliqua)", "plant", ("خرنوب", "قيراط")),
    ("στρόβιλος / πίτυς", "strobilos", "pinea", "Pine nut / stone pine (Pinus pinea)", "plant", ("صنوبر",)),
    ("μελάνθιον", "melanthion", "nigella", "Black cumin (Nigella sativa)", "plant", ("شونيز", "حبة سوداء")),
    ("δίκταμνον", "diktamnon", "dictamnus", "Dittany of Crete (Origanum dictamnus)", "plant", ("مشكطرامشيع", "دقطامنن")),
    ("γλήχων", "glechon", "pulegium", "Pennyroyal mint (Mentha pulegium)", "plant", ("فوذنج", "فودنج")),
    ("θύμος", "thymos", "thymus", "Thyme (Thymus)", "plant", ("حاشا", "صعتر")),
    ("σίλφιον", "silphion", "asafoetida / laser", "Asafoetida / silphium resin (Ferula assa-foetida)", "plant", ("حلتيت", "انجدان")),
    ("καππάρις", "kapparis", "capparis", "Caper root/bud (Capparis spinosa)", "plant", ("كبر", "اصف")),
    ("ῥῆον", "rheon", "rhabarbarum", "Rhubarb root (Rheum)", "plant", ("راوند",)),
    ("ζαράουανδ", "aristolochia", "aristolochia rotunda/longa", "Birthwort (Persian zarāwand -> Arabic)", "plant", ("زراوند",)),
    ("φαρμακοποιία / γραφίδιον", "graphidion", "antidotarium", "Formulary / Pharmacopoeia (Aqrābādhīn)", "compound_drug", ("اقراباذين", "قراباذين")),
]


def _latin_phonetic_skeleton(text: str) -> str:
    """Fold Greek/Latin transliteration or Arabic romanization into a consonant skeleton."""
    s = unicodedata.normalize("NFKD", text or "").lower()
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z]", "", s)
    # Phonetic equivalences across Greek -> Syriac -> Arabic -> Latin
    for a, b in (
        ("ph", "f"),
        ("ch", "k"),
        ("kh", "k"),
        ("gh", "g"),
        ("th", "t"),
        ("dh", "d"),
        ("sh", "s"),
        ("ps", "bs"),
        ("ks", "ks"),
        ("x", "ks"),
        ("qu", "k"),
        ("c", "k"),
        ("q", "k"),
        ("p", "f"),
        ("v", "w"),
        ("y", "i"),
        ("j", "g"),
    ):
        s = s.replace(a, b)
    # Strip vowels & h
    s = re.sub(r"[aeiouh]", "", s)
    # Collapse consecutive duplicates
    out: list[str] = []
    for ch in s:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


# Pre-index by exact normalized Arabic hint AND Greek/Latin phonetic consonant skeleton
_BY_ARABIC_NORM: dict[str, list[dict[str, Any]]] = {}
_BY_SKELETON: dict[str, list[dict[str, Any]]] = {}

for _grk, _grk_tr, _lat, _eng, _cat, _ar_hints in CLASSICAL_ETYMONS:
    _entry = {
        "greek": _grk,
        "greek_translit": _grk_tr,
        "latin": _lat,
        "english": _eng,
        "category": _cat,
    }
    for _ah in _ar_hints:
        _n = normalize_arabic(_ah)
        if _n:
            _BY_ARABIC_NORM.setdefault(_n, []).append(_entry)
            _sk_ar = _latin_phonetic_skeleton(romanize_arabic(_n))
            if len(_sk_ar) >= 4:
                _BY_SKELETON.setdefault(_sk_ar, []).append(_entry)
    for _tok in re.split(r"[/,\s]+", _grk_tr):
        _sk = _latin_phonetic_skeleton(_tok)
        if len(_sk) >= 4:
            _BY_SKELETON.setdefault(_sk, []).append(_entry)


def lookup_classical_etymons(
    arabic_forms: list[str],
    romanized: str = "",
    max_results: int = 4,
) -> list[dict[str, Any]]:
    """Find matching Ancient Greek (Dioscorides/Galen) & Medieval Latin etymons for an Arabic cluster."""
    seen: set[str] = set()
    hits: list[dict[str, Any]] = []

    def _add(entry: dict[str, Any], match_type: str) -> None:
        key = entry["greek_translit"]
        if key in seen:
            return
        seen.add(key)
        hits.append({**entry, "match_type": match_type})

    # 1. Exact Arabic lexical match (highest precision)
    for f in arabic_forms:
        n = normalize_arabic(f)
        if not n:
            continue
        for cand in (n, n[2:] if n.startswith("ال") and len(n) >= 5 else ""):
            if cand and cand in _BY_ARABIC_NORM:
                for e in _BY_ARABIC_NORM[cand]:
                    _add(e, "exact_greco_arabic")

    # 2. Phonetic consonant-skeleton match (catches Greek loanwords with spelling drift!)
    if len(hits) < max_results:
        skels = []
        if romanized:
            skels.append(_latin_phonetic_skeleton(romanized))
        for f in arabic_forms[:3]:
            n = normalize_arabic(f)
            if n:
                skels.append(_latin_phonetic_skeleton(romanize_arabic(n)))
        for sk in skels:
            if len(sk) >= 4 and sk in _BY_SKELETON:
                for e in _BY_SKELETON[sk]:
                    _add(e, "phonetic_skeleton")

    return hits[:max_results]
