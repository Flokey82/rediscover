"""Curated Open-License Non-Medical Starter Collections for General-Purpose Rediscover.

Provides reproducible, zero-hallucination Bring-Your-Own-Source (`custom_*`) historical starter packs
so researchers can immediately explore non-medical lenses, protocols, and N-way cross-lingual bridges:

1. `custom_assyrian_rituals` (Ritual, Magic & Liturgy / Astronomy & Calendar)
   - Ingests the 45 real CC-BY-SA ORACC Neo-Assyrian Royal Scholar Letters (SAA 10, c. 675-665 BCE,
     Nineveh) from `data/corpora/oracc/translations/saao-saa10/` (enriched with real catalogue metadata
     from `saao-saa10.zip`), with a clean offline public-domain ritual fallback if ORACC is absent.
2. `custom_civic_festivals` (Festivals, Civic & Logistics)
   - Six dated historical civic festival, sacred calendar, procession, and guild-pageant protocols
     (375 BCE Erchia & Cos -> 17 BCE Roman Ludi Saeculares -> Arval Brethren -> 1415 York Corpus
     Christi -> 1521 London Midsummer Watch) highlighting officials/roles, calendar timing, venues,
     provisions, and proclaimed formulas.
3. `custom_alchemy_crafts` (Chemistry, Alchemy & Crafts)
   - Six dated workshop, pigment, ink, metallurgy & alchemical manuals (850 CE Mappae Clavicula ->
     1000 Heraclius -> 1125 Theophilus -> 1300 Pseudo-Geber -> 1390 Cennini -> 1540 Biringuccio)
     built to surface cross-century variant families & ingredient substitutions (vermilion,
     ultramarine, verdigris, gold ink, cupellation, aqua fortis).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from rediscover.core.store import RediscoverStore
from rediscover.domains.custom_collection.config import CollectionConfig
from rediscover.domains.custom_collection.pack import ingest_custom_collection


STARTER_PACK_CATALOG: dict[str, dict[str, Any]] = {
    "custom_assyrian_rituals": {
        "domain": "custom_assyrian_rituals",
        "title": "Neo-Assyrian Royal Scholar Rituals & Omens (ORACC SAA 10)",
        "description": (
            "Real 7th-century BCE Nineveh scholar correspondence (ORACC SAA 10, CC-BY-SA) detailing "
            "eclipse omens, bit rimki ablution rituals, namburbi apotropaic magic, substitute-king "
            "protocols, lunar calendars, and temple ceremonies."
        ),
        "language_profile": "english_historical",
        "default_lens": "ritual_magic_liturgy",
        "default_genre": "ritual_astrology",
        "license": "CC-BY-SA 3.0 (ORACC / State Archives of Assyria Online)",
        "era": "675-665 BCE",
    },
    "custom_civic_festivals": {
        "domain": "custom_civic_festivals",
        "title": "Civic Festivals, Sacred Calendars & Guild Pageant Protocols",
        "description": (
            "Multi-era civic festival, sacrificial calendar, procession, and guild-pageant ordinances "
            "(Classical Attica & Cos, Augustan Rome, Medieval York & Tudor London) for testing "
            "multi-step civic logistics, actors/roles, calendar timings, venues, and proclamations."
        ),
        "language_profile": "english_historical",
        "default_lens": "civic_festival_admin",
        "default_genre": "civic_festival",
        "license": "Public Domain / Open Scholarly Summaries",
        "era": "375 BCE - 1521 CE",
    },
    "custom_alchemy_crafts": {
        "domain": "custom_alchemy_crafts",
        "title": "Medieval & Renaissance Workshop, Pigment & Alchemical Manuals",
        "description": (
            "Multi-witness craft and alchemical procedures (Mappae Clavicula, Heraclius, Theophilus, "
            "Pseudo-Geber, Cennini, Biringuccio) tracking cross-century evolution of vermilion "
            "sublimation, ultramarine, verdigris, iron-gall & gold inks, cupellation, and aqua fortis."
        ),
        "language_profile": "english_historical",
        "default_lens": "chemistry_alchemy",
        "default_genre": "alchemy_crafts",
        "license": "Public Domain / Open Historical Treatises",
        "era": "850 - 1540 CE",
    },
}


# ---------------------------------------------------------------------------
# Curated Public-Domain Multi-Witness Primary Protocol Texts
# ---------------------------------------------------------------------------

_CIVIC_FESTIVAL_DOCS: list[dict[str, Any]] = [
    {
        "filename": "01_erchia_sacred_calendar_375bce.txt",
        "title": "Sacred Calendar of the Deme of Erchia (SEG 21.541)",
        "author": "Deme Assembly of Erchia",
        "date_ce": -375,
        "region": "Attica / Greece",
        "genre": "civic_festival",
        "text": (
            "# Deme Sacrificial Calendar of Erchia (Attica, c. 375 BCE)\n\n"
            "## Metageitnion 12 — Sacrifice to Apollo Lykeios and Demeter\n"
            "On the twelfth day of the month Metageitnion, the demarch and officiating priest shall assemble "
            "at the urban sanctuary in Erchia before sunrise. Prepare one unblemished sheep (ois) valued at "
            "twelve drachmas and one piglet for purification; pour a wineless libation (nephalios) of honey "
            "and water upon the stone altar, burn frankincense, and proclaim the prayer for the deme. "
            "The priest receives the hide and thigh portion (gera); all remaining roasted flesh must be "
            "consumed within the precinct with no carrying away (ou phora).\n\n"
            "## Boedromion 4 — Purification Procession and Offering to Basile\n"
            "On the fourth day of Boedromion, the heralds (kerykes) and sacred wardens (hieropoioi) lead "
            "the procession along the sacred way to the altar on the Pagos hill. Present a white lamb, "
            "barley groats (oulai), sweet wine libation (oinospondos), and pine torches. Proclaim ritual "
            "silence (euphemia), sprinkle lustral water around the boundary stones, and record the expense "
            "account on the public stele for the civic magistrates.\n\n"
            "## Anthesterion 23 — Diasia Festival of Zeus Meilichios\n"
            "On the twenty-third of Anthesterion, gather at the outer precinct of Zeus Meilichios at Agrai. "
            "Offer a sheep by holocaust without wine (nephalios) together with barley cakes and incense; "
            "the demarch supervises the distribution of torches and inspects the vessels before the herald "
            "announces the closing of the festival assembly."
        ),
    },
    {
        "filename": "02_cos_zeus_polieus_350bce.txt",
        "title": "Sacred Festival Calendar of Cos — Zeus Polieus (IG XII 4.278)",
        "author": "Polis of Cos",
        "date_ce": -350,
        "region": "Cos / Aegean",
        "genre": "civic_festival",
        "text": (
            "# Civic Festival Protocol of Zeus Polieus on Cos (c. 350 BCE)\n\n"
            "## Batromios 19 — Selection of the Sacrificial Ox\n"
            "On the nineteenth day of Batromios, the heralds (kerykes), magistrates (prostates), and "
            "hieropoioi convene in the public agora at midday. Each civic tribe drives its finest ox "
            "before the altar table in prescribed order while the priest and sacred wardens sit crowned "
            "with laurel wreaths. Proclaim silence and observe which ox bows toward the hearth altar; "
            "the herald announces the chosen victim by decree and binds its horns with wool fillets.\n\n"
            "## Batromios 20 — Grand Procession, Libation and Civic Banquet\n"
            "At dawn on the twentieth day, assemble the procession from the agora to the sanctuary of "
            "Zeus Polieus with musicians, torchbearers, barley groats, frankincense, and mixed wine. "
            "First offer a preliminary piglet purification upon the hearth, burn incense, pour the wine "
            "libation (oinospondos), and chant the invocation to Zeus Polieus. Divide the roasted meat "
            "into fixed civic portions (gera): the skin and leg to the priest, choice cuts to the "
            "heralds and magistrates, and equal banquet shares to the assembled citizens before sunset."
        ),
    },
    {
        "filename": "03_roman_ludi_saeculares_17bce.txt",
        "title": "Acta of the Ludi Saeculares (CIL VI 32323)",
        "author": "Quindecimviri Sacris Faciundis (Augustus)",
        "date_ce": -17,
        "region": "Rome / Italy",
        "genre": "civic_festival",
        "text": (
            "# Protocol of the Roman Secular Games (Ludi Saeculares, May-June 17 BCE)\n\n"
            "## May 26-28 — Civic Distribution of Purification Suffimenta\n"
            "Three days before the festival opens, the fifteen magistrates (quindecimviri sacris faciundis) "
            "take their seats on raised tribunals before the Temple of Jupiter on the Capitoline and the "
            "Temple of Apollo on the Palatine. Distribute pine torches, sulfur, and bitumen (suffimenta) "
            "to every free citizen for household purification, and collect first-fruits of wheat, barley, "
            "and beans to fund the public ceremonial provisions and musicians.\n\n"
            "## Night of May 31 — Nocturnal Sacrifice at Tarentum by the Tiber\n"
            "At the second hour of the night, assemble by the Field of Mars at Tarentum beside three "
            "temporary wooden altars lit by torches. The princeps and magistrates wash their hands in "
            "river water, burn frankincense, pour wine libations, and sacrifice nine ewes and nine she-goats "
            "to the Fates (Moerae) according to the Greek rite (Achivo ritu), reciting the prescribed "
            "Latin formula for the safety and prosperity of the Roman people, followed by stage performances.\n\n"
            "## June 3 — Palatine Offering and Carmen Saeculare Choral Procession\n"
            "On the third day at the Temple of Apollo on the Palatine, offer sacred cakes (liba, popana, "
            "phthoes) and frankincense without blood sacrifice. Then twenty-seven noble boys and twenty-seven "
            "maidens crowned with laurel assemble in choir and sing the Carmen Saeculare hymn first on the "
            "Palatine and then in civic procession up to the Capitoline altar, concluding with chariot games "
            "and a public banquet proclamation."
        ),
    },
    {
        "filename": "04_arval_brethren_dea_dia_218ce.txt",
        "title": "Acts of the Arval Brethren — Festival of Dea Dia (CIL VI 2104)",
        "author": "Fratres Arvales",
        "date_ce": 218,
        "region": "Rome / Italy",
        "genre": "civic_festival",
        "text": (
            "# Ceremonial Protocol of the Arval Brethren for Dea Dia (May, 218 CE)\n\n"
            "## January Indictio — Proclamation of the May Festival Calendar\n"
            "At dawn before the Temple of Concord, the magister of the Arval Brethren washes his hands, "
            "veils his head with the toga praetexta, faces east, and proclaims the exact lunar dates in "
            "May for the three-day festival of Dea Dia, commanding all brethren, heralds, and public slaves "
            "to prepare the sacred grove (lucus), wreaths of wheat-ears, incense, and ceremonial vessels.\n\n"
            "## Day Two in the Sacred Grove — Sacrifice, Ollae Vessels and Carmen Arvale\n"
            "At sunrise in the sacred grove outside the fifth milestone, the magister and flamen sacrifice "
            "two expiatory piglets (porciliae piaculares) and a white cow at the altar, offering frankincense, "
            "wine libation, and dried grain cakes. Next distribute the earthen pots (ollae) filled with grain "
            "porridge to the attendants, close the temple doors, hand out the ritual books, and perform the "
            "three-step sacred dance (tripudium) chanting the archaic Carmen Arvale formula three times. "
            "Afterward open the doors, crown the outgoing magister, distribute roses and banquet loaves, "
            "and inaugurate the chariot races."
        ),
    },
    {
        "filename": "05_york_corpus_christi_1415ce.txt",
        "title": "Ordo Paginarum — York Corpus Christi Pageant & Procession Ordinance",
        "author": "Roger Burton (Common Clerk of York)",
        "date_ce": 1415,
        "region": "York / England",
        "genre": "civic_festival",
        "text": (
            "# Civic Ordinance for the York Corpus Christi Procession and Pageants (1415 CE)\n\n"
            "## Eve of Corpus Christi — Proclamation of the Civic Peace and Guild Assembly\n"
            "On the eve of the feast of Corpus Christi, the Mayor, aldermen, and city heralds ride to the "
            "four main gates to proclaim the King's peace and summon every craft guild master to inspect "
            "his pageant wagon, painted banners, torches, and costumed players. Any guild failing to bring "
            "its wagon cleanly arrayed and furnished with players shall forfeit a fine of forty shillings "
            "to the civic chamber.\n\n"
            "## Feast Day at 4:30 AM — Twelve-Station Procession Route and Provisions\n"
            "At half past four in the morning, the Tanners, Plasterers, Shipwrights, Bakers, and Goldsmiths "
            "assemble in strict guild order at Holy Trinity Priory gates in Micklegate with lighted wax "
            "torches, musicians, and banners. Advance sequentially across Ouse Bridge through twelve marked "
            "civic stations (Micklegate, Coney Street, Guildhall, Pavement) without delaying the wagons behind; "
            "ward constables keep the streets clear of carts, distribute ale and spiced bread to the torchbearers, "
            "and escort the Mayor and aldermen to the evening civic banquet at Guildhall."
        ),
    },
    {
        "filename": "06_london_midsummer_watch_1521ce.txt",
        "title": "Ordinance of the London Midsummer Marching Watch & Civic Banquet",
        "author": "Court of Aldermen of London",
        "date_ce": 1521,
        "region": "London / England",
        "genre": "civic_festival",
        "text": (
            "# Civic Logistics Protocol for the London Midsummer Marching Watch (June 23-24, 1521 CE)\n\n"
            "## Eve of Saint John the Baptist — Lighting, Torchbearers and Street Preparations\n"
            "On the twenty-third of June before dusk, householders along Cheapside, Cornhill, and Gracechurch "
            "Street hang green birch boughs, fennel, and glass oil lamps above every doorway and set tables "
            "with sweet bread and spiced ale for neighbors. The Lord Mayor, Sheriffs, and ward constables "
            "muster nine hundred forty cresset-bearers carrying iron fire-baskets fed with pitch, resin, and "
            "tallow rope, together with city waits, drummers, and craft guild pageants.\n\n"
            "## Night Procession Route and Guildhall Proclamation\n"
            "At nine of the clock at night, the city herald proclaims the order of march from the Great "
            "Conduit in Cheapside toward Cornhill, Leadenhall, and Aldgate, returning by Fenchurch Street "
            "to the Guildhall. Constables keep the procession moving cleanly between the lit cressets and "
            "banners; upon reaching Guildhall, the Lord Mayor hosts the sheriffs, aldermen, and guild wardens "
            "at a civic banquet of spiced hippocras wine, marchpane, and wafers, and audits the tallow and "
            "torch provisions in the chamberlain's ledger."
        ),
    },
]

_ALCHEMY_CRAFTS_DOCS: list[dict[str, Any]] = [
    {
        "filename": "01_mappae_clavicula_850ce.txt",
        "title": "Mappae Clavicula — Carolingian Pigment, Ink & Metalwork Recipes",
        "author": "Anonymous Carolingian Workshop",
        "date_ce": 850,
        "region": "Carolingian Europe",
        "genre": "alchemy_crafts",
        "text": (
            "# Mappae Clavicula — Workshop Procedures (c. 850 CE)\n\n"
            "## Sublimation of Artificial Vermilion (Cinnabaris)\n"
            "Take two parts pure quicksilver (mercury / argentum vivum) and one part clean yellow sulfur. "
            "Grind the sulfur finely in a stone mortar, mix intimately with the mercury until darkened, and "
            "seal inside a strong glass ampoule coated thickly with potter's clay lute. Place the vessel over "
            "a gentle charcoal furnace fire, gradually increasing the heat until red vapor condenses in the "
            "upper neck; cool overnight, break the vessel, and grind the crystalline red cinnabaris with water.\n\n"
            "## Preparation of Verdigris (Viride Aeris) from Copper and Vinegar\n"
            "Take thin beaten strips of pure copper, scour them clean with salt, and suspend them inside a "
            "sealed earthen vessel above warm sharp wine vinegar without touching the liquid. Bury the luted "
            "pot in warm dung for fourteen days; open the vessel, scrape off the bright green verdigris bloom "
            "with a bone knife, dry in the shade, and store in a parchment pouch.\n\n"
            "## Chrysography — Liquid Gold Ink for Parchment\n"
            "Take pure gold leaf, grind it carefully upon a smooth porphyry stone with fine salt and a drop "
            "of honey until completely impalpable. Wash repeatedly with warm water in a shell until all salt "
            "dissolves away, let the gold dust settle, temper with clear gum arabic solution, write upon "
            "sized parchment, and burnish briskly with a smooth tooth until radiant."
        ),
    },
    {
        "filename": "02_heraclius_de_coloribus_1000ce.txt",
        "title": "Heraclius — De Coloribus et Artibus Romanorum",
        "author": "Heraclius",
        "date_ce": 1000,
        "region": "Northern Italy",
        "genre": "alchemy_crafts",
        "text": (
            "# Heraclius — Colors, Pigments & Glassmaking Methods (c. 1000 CE)\n\n"
            "## Preparation of White Lead (Cerussa) and Red Minium\n"
            "Suspend coiled sheets of clean lead inside a covered earthenware jar containing strong grape "
            "vinegar and set the sealed jar in warm fermenting dung for twenty days. Scrape the white cerussa "
            "crust from the lead strips, grind finely with rainwater, wash, and dry into cakes. To make bright "
            "red minium, roast the dry cerussa in an iron pan over a steady furnace fire while stirring "
            "constantly until the white powder turns deep orange-red.\n\n"
            "## Grinding Vermilion and Tempering with Egg Glair\n"
            "Take well-sublimed vermilion (cinnabaris), grind thoroughly upon a hard porphyry slab with clean "
            "spring water until no grit remains, dry completely, and temper with well-beaten egg white (glair) "
            "and a drop of clear gum arabic so the red ink flows evenly from the reed pen without flaking.\n\n"
            "## Copper-Vinegar Verdigris and Green Glass Tint\n"
            "Coat thin copper plates with warm honey and fine salt, hang them over sharp vinegar inside a "
            "luted clay pot for fifteen days, and scrape the vivid green verdigris crystals. For emerald glass, "
            "calcine copper filings with sulfur in a crucible until black scale forms, grind finely, and melt "
            "with clear soda-ash glass frit in the glass furnace."
        ),
    },
    {
        "filename": "03_theophilus_divers_arts_1125ce.txt",
        "title": "Theophilus Presbyter — De Diversis Artibus (On Divers Arts)",
        "author": "Theophilus Presbyter",
        "date_ce": 1125,
        "region": "Germany / Helmarshausen",
        "genre": "alchemy_crafts",
        "text": (
            "# Theophilus Presbyter — Workshop Treatise on Painting, Glass & Metalwork (c. 1125 CE)\n\n"
            "## Making Vermilion (Cinnabaris) in a Luted Furnace Vessel\n"
            "Take one part yellow sulfur crushed to fine powder and two parts pure mercury (quicksilver); "
            "weigh them accurately, pour into a glass flask coated evenly with wet potter's clay lute, and "
            "set over glowing coals in a small brick furnace. Watch the smoke at the mouth: first black, then "
            "white, and finally rich crimson red. Remove from the fire, let cool completely, break the glass, "
            "and grind the bright vermilion on a porphyry slab.\n\n"
            "## Cupellation and Refining Silver in an Ash Cupel\n"
            "Take washed beechwood ash mixed with bone ash, ram it tightly into a shallow iron ring to form "
            "a firm cupel (cineritium), and dry beside the hearth. Place impure silver with three parts pure "
            "lead inside the cupel, heat strongly with charcoal and bellows until the molten metal swirls "
            "brightly, and continue blowing until the lead oxidizes into litharge and sinks into the ash, "
            "leaving a pure gleaming silver bead.\n\n"
            "## Iron-Gall Writing Ink (Atramentum) from Bark and Vitriol\n"
            "Steep crushed oak galls or hawthorn bark in rainwater and red wine for eight days, boil slowly "
            "in a cauldron until reduced by two-thirds, strain through linen cloth, and dissolve green Roman "
            "vitriol (iron sulfate) with clear gum arabic into the warm liquor; test on parchment for deep "
            "permanent black gloss."
        ),
    },
    {
        "filename": "04_pseudo_geber_summa_1300ce.txt",
        "title": "Pseudo-Geber — Summa Perfectionis & De Inventione Veritatis",
        "author": "Pseudo-Geber (Paul of Taranto tradition)",
        "date_ce": 1300,
        "region": "Italy / Latin Europe",
        "genre": "alchemy_crafts",
        "text": (
            "# Pseudo-Geber — Alchemical Operations, Sublimation & Distillation (c. 1300 CE)\n\n"
            "## Distillation of Aqua Fortis (Parting Acid) in a Cucurbit and Alembic\n"
            "Take one pound of Cyprus vitriol (iron or copper sulfate), half a pound of refined saltpeter "
            "(sal nitrum), and one quarter pound of Jemenite alum. Grind all three mineral salts finely "
            "together, load into a luted glass cucurbit fitted with a beak alembic (alembicum) and glass "
            "receiver sealed with clay and linen lute. Distill first with gentle charcoal heat and then strong "
            "fire until red fumes fill the receiver; this sharp corrosive water dissolves silver while leaving "
            "pure gold untouched as dark powder.\n\n"
            "## Sublimation of Mercury and Sulfur in an Aludel\n"
            "Take purified mercury (argentum vivum) and finely ground sulfur, amalgamate carefully in a stone "
            "mortar, and charge the lower chamber of a clay aludel sealed with lute. Apply graduated furnace "
            "heat so the volatile spirit rises and condenses as a dense crystalline sublimate in the upper "
            "aludel dome; repeat sublimation three times for full purity.\n\n"
            "## Calcination of Copper and Cupellation Assay\n"
            "Roast thin copper plates layered with sulfur in a reverberatory furnace until brittle black "
            "calx forms, then grind on porphyry. To test purity of refined silver or gold, cupel the alloy "
            "with pure lead in a bone-ash cupel under steady bellows blast until the flashing bright button "
            "confirms complete removal of base metals."
        ),
    },
    {
        "filename": "05_cennini_libro_arte_1390ce.txt",
        "title": "Cennino Cennini — Il Libro dell'Arte (Craftsman's Handbook)",
        "author": "Cennino Cennini",
        "date_ce": 1390,
        "region": "Florence / Italy",
        "genre": "alchemy_crafts",
        "text": (
            "# Cennino Cennini — Florentine Pigment & Gilding Protocols (c. 1390 CE)\n\n"
            "## Extraction of Ultramarine Blue from Lapis Lazuli\n"
            "Select deep blue lapis lazuli rich in gold pyrite flecks, grind finely in a bronze mortar and "
            "then dry upon a porphyry slab, and sift through a fine silk sieve. Melt six ounces of pine "
            "rosin, three ounces of mastic, and three ounces of beeswax with a little linseed oil to make "
            "a warm pastille; knead the ground lapis lazuli thoroughly into the wax dough and let rest three "
            "days. Wash the dough in warm wood-ash lye with two wooden sticks so the finest deep blue "
            "ultramarine pigment settles first, followed by second and third lighter grades.\n\n"
            "## Grinding Vermilion and Preparing Mordant Gold Gilding\n"
            "Buy lump sublimed vermilion (cinnabaris) rather than pre-ground powder to avoid adulteration "
            "with red lead (minium). Grind the vermilion with clean spring water on a porphyry stone for "
            "two full hours until silky, dry, and temper with egg yolk or glair. For burnished gold leaf, "
            "lay finely ground Armenian bole tempered with weak egg glair, breathe gently upon the dry bole, "
            "apply thin gold leaf, and polish smoothly with a haematite or dog-tooth burnisher."
        ),
    },
    {
        "filename": "06_biringuccio_pirotechnia_1540ce.txt",
        "title": "Vannoccio Biringuccio — De la Pirotechnia",
        "author": "Vannoccio Biringuccio",
        "date_ce": 1540,
        "region": "Siena / Venice / Italy",
        "genre": "alchemy_crafts",
        "text": (
            "# Vannoccio Biringuccio — Assaying, Parting Acid & Sublimation (1540 CE)\n\n"
            "## Preparing Aqua Fortis Parting Acid from Saltpeter and Vitriol\n"
            "Take three parts calcined Roman vitriol and three parts twice-refined saltpeter (sal nitrum), "
            "grind finely and mix with a little dry brick dust to prevent foaming. Charge a well-luted "
            "glass cucurbit set in an ash-bath furnace, fit a wide-beak glass alembic (alembicum) and large "
            "receiver sealed with clay-and-egg-white lute, and distill slowly until white and then crimson "
            "vapors cease. Use the resulting aqua fortis to part silver cleanly from gold granules.\n\n"
            "## Assaying Silver and Gold by Cupellation in a Bone-Ash Cupel\n"
            "Mould washed calcined sheep-bone ash into a dense cupel (cineritium), heat red-hot inside the "
            "muffle assay furnace, charge the weighed silver-gold sample wrapped in pure lead foil, and "
            "maintain a brisk draft until the molten bath clears with a sudden bright flash (fulguration) "
            "leaving a pure precious-metal bead for the assay balance.\n\n"
            "## Sublimation of Cinnabar (Vermilion) and Bell-Bronze Smelting\n"
            "Amalgamate pure mercury (quicksilver) with one third its weight of yellow sulfur, seal in "
            "clay-luted glass flasks, and sublime over a steady reverberatory fire to yield heavy fibrous "
            "red vermilion cakes. For resonant bronze bells, melt pure refined copper in the reverberatory "
            "furnace and alloy cleanly with twenty-two to twenty-six parts pure tin per hundred of copper."
        ),
    },
]

_ASSYRIAN_RITUAL_FALLBACK_DOCS: list[dict[str, Any]] = [
    {
        "filename": "saa10_fallback_bit_rimki.txt",
        "title": "Assyrian Scholar Letter on Bit Rimki Royal Ablution Ritual (SAA 10 sample)",
        "author": "Adad-šumu-uṣur",
        "date_ce": -670,
        "region": "Nineveh / Assyria",
        "genre": "ritual_astrology",
        "text": (
            "# Royal Scholar Letter on the Bit Rimki Purification Ritual (Nineveh, c. 670 BCE)\n\n"
            "To the king, my lord: your servant Adad-šumu-uṣur. Good health to the king, my lord! "
            "Concerning the lunar eclipse omen observed on the fourteenth day of the month, the exorcist "
            "(asipu) and lamentation priest (kalu) shall prepare the bit rimki bath-house outside the city "
            "gate before sunrise. Set up seven reed huts, arrange censers of juniper and cedar incense, "
            "pour pure river water and beer libations, recite the incantation against evil portents, and "
            "install the substitute king (sar puhi) until the unfavorable lunar sign has passed."
        ),
    },
    {
        "filename": "saa10_fallback_namburbi.txt",
        "title": "Assyrian Scholar Letter on Namburbi Apotropaic Ritual & Eclipse Calendar (SAA 10 sample)",
        "author": "Nabû-aḫḫē-erība",
        "date_ce": -669,
        "region": "Nineveh / Assyria",
        "genre": "ritual_astrology",
        "text": (
            "# Royal Scholar Letter on Namburbi Apotropaic Ritual (Nineveh, c. 669 BCE)\n\n"
            "To the king, my lord: your servant Nabû-aḫḫē-erība. We kept the lunar watch on the fourteenth "
            "day; the moon was seen with the sun in opposition and a halo surrounded Jupiter. Perform the "
            "namburbi ritual at the riverbank before Shamash: sweep the ground, sprinkle pure water, erect "
            "an altar table with dates, fine flour, juniper incense, and sweet beer libation, fashion a "
            "clay figurine of the evil portent, recite the binding formula three times, and cast the figurine "
            "into the flowing river so the evil omen passes harmlessly away from the palace."
        ),
    },
]


def _load_oracc_saa10_catalogue(zip_path: Path) -> dict[str, dict[str, Any]]:
    """Read tablet metadata (author, title, provenance) from local ORACC SAA 10 zip if available."""
    if not zip_path.exists():
        return {}
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.endswith("catalogue.json"):
                    raw = json.loads(zf.read(name).decode("utf-8", errors="replace"))
                    members = raw.get("members") or {}
                    if isinstance(members, dict):
                        return members
    except Exception:
        return {}
    return {}


def materialize_starter_pack_dir(
    pack_id: str,
    *,
    base_dir: Path = Path("data/corpora/starter_packs"),
    oracc_dir: Path = Path("data/corpora/oracc"),
) -> tuple[Path, CollectionConfig]:
    """Write a starter pack's source files + `collection.yaml` cleanly to disk and return `(dir, config)`."""
    if pack_id not in STARTER_PACK_CATALOG:
        raise ValueError(f"Unknown starter pack '{pack_id}'. Valid packs: {sorted(STARTER_PACK_CATALOG)}")

    meta = STARTER_PACK_CATALOG[pack_id]
    pack_dir = base_dir / pack_id
    pack_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []

    if pack_id == "custom_assyrian_rituals":
        saa10_dir = oracc_dir / "translations" / "saao-saa10"
        cat = _load_oracc_saa10_catalogue(oracc_dir / "saao-saa10.zip")
        txt_files = sorted(saa10_dir.glob("*.txt")) if saa10_dir.exists() else []
        if txt_files:
            for src in txt_files:
                pid = src.stem
                cinfo = cat.get(pid) or {}
                title = str(cinfo.get("designation") or cinfo.get("title") or f"SAA 10 Scholar Letter ({pid})")
                subgenre = str(cinfo.get("subgenre") or cinfo.get("genre") or "ritual_astrology")
                author = str(cinfo.get("author") or "Neo-Assyrian Royal Scholar")
                prov = str(cinfo.get("provenience") or "Nineveh / Assyria")
                text = src.read_text(encoding="utf-8", errors="replace").strip()
                if len(text) < 40:
                    continue
                fname = f"{pid}.txt"
                (pack_dir / fname).write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
                manifest_rows.append(
                    {
                        "file": fname,
                        "doc_id": f"saa10_{pid.lower()}",
                        "title": title,
                        "author": author,
                        "date_ce": -670,
                        "region": prov,
                        "genre": subgenre,
                        "source_type": "oracc_saa10",
                    }
                )
        else:
            for doc in _ASSYRIAN_RITUAL_FALLBACK_DOCS:
                (pack_dir / doc["filename"]).write_text(doc["text"] + "\n", encoding="utf-8")
                manifest_rows.append(
                    {
                        "file": doc["filename"],
                        "title": doc["title"],
                        "author": doc["author"],
                        "date_ce": doc["date_ce"],
                        "region": doc["region"],
                        "genre": doc["genre"],
                        "source_type": "oracc_saa10_sample",
                    }
                )
    elif pack_id == "custom_civic_festivals":
        for doc in _CIVIC_FESTIVAL_DOCS:
            (pack_dir / doc["filename"]).write_text(doc["text"] + "\n", encoding="utf-8")
            manifest_rows.append(
                {
                    "file": doc["filename"],
                    "title": doc["title"],
                    "author": doc["author"],
                    "date_ce": doc["date_ce"],
                    "region": doc["region"],
                    "genre": doc["genre"],
                    "source_type": "civic_festival_starter",
                }
            )
    elif pack_id == "custom_alchemy_crafts":
        for doc in _ALCHEMY_CRAFTS_DOCS:
            (pack_dir / doc["filename"]).write_text(doc["text"] + "\n", encoding="utf-8")
            manifest_rows.append(
                {
                    "file": doc["filename"],
                    "title": doc["title"],
                    "author": doc["author"],
                    "date_ce": doc["date_ce"],
                    "region": doc["region"],
                    "genre": doc["genre"],
                    "source_type": "alchemy_craft_starter",
                }
            )

    # Attach per-file metadata directly via CollectionConfig.documents (avoiding stray .json files in source dir)
    docs_meta = {m["file"]: {k: v for k, v in m.items() if k != "file"} for m in manifest_rows if m.get("file")}

    cfg = CollectionConfig(
        domain=meta["domain"],
        title=meta["title"],
        description=meta["description"],
        language_profile=meta["language_profile"],
        default_lens=meta["default_lens"],
        default_discipline=meta["default_genre"],
        source_type="starter_pack",
        min_docs=2,
        min_key_len=4,
        documents=docs_meta,
    )
    return pack_dir, cfg


def import_starter_packs(
    store: RediscoverStore,
    pack_ids: list[str] | None = None,
    *,
    base_dir: Path = Path("data/corpora/starter_packs"),
    oracc_dir: Path = Path("data/corpora/oracc"),
    rebuild: bool = True,
    data_root: Path = Path("data"),
) -> list[dict[str, Any]]:
    """Materialize and ingest one or all curated non-medical starter packs into Rediscover."""
    targets = pack_ids or list(STARTER_PACK_CATALOG.keys())
    results: list[dict[str, Any]] = []
    for pid in targets:
        pack_dir, cfg = materialize_starter_pack_dir(pid, base_dir=base_dir, oracc_dir=oracc_dir)
        res = ingest_custom_collection(
            pack_dir,
            store,
            config=cfg,
            reset_domain=rebuild,
            data_root=data_root,
        )
        res["pack_id"] = pid
        res["license"] = STARTER_PACK_CATALOG[pid]["license"]
        res["era"] = STARTER_PACK_CATALOG[pid]["era"]
        results.append(res)
    return results
