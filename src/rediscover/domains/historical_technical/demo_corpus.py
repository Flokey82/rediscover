"""Built-in 6-text early modern metallurgy, glassmaking, and patent starter demo corpus."""

from __future__ import annotations

from pathlib import Path

DEMO_TEXTS: dict[str, str] = {
    "1540_Biringuccio_Pirotechnia.md": """---
doc_id: 1540Biringuccio.Pirotechnia
title: De la Pirotechnia (Excerpts on Brass, Glass & Assaying)
author: Vannoccio Biringuccio
year: 1540
region: Italy
genre: metallurgy
---
# On Colouring Brass and Preparing Giallamina
In the foundries of Lombardy the workmen take pure copper and fuse it with calamyne stone, which the Germans call galmey and others tutia, pounded finely with charcoal dust. When the hearth reaches full heat, the vapour of this calamyne penetrates the copper and turns it into golden brass, while a white sublimate called tuty settles on the upper chimney bricks.

# On Smalt and Zaffre in Glassmaking
To tint glass an azure blue, the Venetian masters roast a dark Saxony mineral called cobaltum until its arsenical fume departs, leaving a roasted earth named zaffre. Fused with potash and crushed quartz, this zaffre yields brilliant smalt glass. For crimson enamel they add cinnabar or red realgar alongside antimonie regulus.
""",
    "1556_Agricola_DeReMetallica.md": """---
doc_id: 1556Agricola.DeReMetallica
title: De Re Metallica (Assaying & Bismuth Smelting)
author: Georgius Agricola
year: 1556
region: Saxony
genre: mining_metallurgy
---
# On Wismut and Galmey Ores
In the Schneeberg veins miners frequently encounter a brittle silvery substance called wismut, which melts readily over a gentle wood fire and separates from cobaltum ores. Alongside lead veins they dig kalamine, also termed galmei, which when roasted yields dense white cadmia and tutia in the flue chambers.

# On Cupellation and Litharge
For testing silver ores the assayer prepares a bone-ash cupel and melts the ore with granulated lead and a pinch of borax or salnitre. As the bellows blow across the molten bath, base impurities oxidize into litharge and spume, leaving a bright silver button behind after cupelation.
""",
    "1574_Ercker_Assaying.md": """---
doc_id: 1574Ercker.TreatiseOnOres
title: Treatise on Ores and Assaying (Bohemia)
author: Lazarus Ercker
year: 1574
region: Bohemia
genre: assaying
---
# On Bismuth, Spelter and Antimony
The Bohemian assayers distinguish wismuth from tin by its crystalline fracture and lower melting heat. When distilling zinciferous ores from Goslar, a metallic fume condenses in the receiver as speltre, which resembles the tutty scraped from brass furnaces. Adding crude antimony and saltpetre purifies gold through antimony parting.

# On Touchstones and Cupellation
During cupellation the assayer watches for the fulguration flash across the bone-ash test. Excess copper is carried away by fresh lead into the litharge slag, while stubborn sulphurous ores require prior roasting with zynnabar-free fluxes and vitrioll washes.
""",
    "1612_Neri_ArtOfGlass.md": """---
doc_id: 1612Neri.ArteVetraria
title: L'Arte Vetraria (Florentine Glassmaking & Pigments)
author: Antonio Neri
year: 1612
region: Italy
genre: glassmaking
---
# On Zaffera, Smalt and Manganese
To clear green tints from crystal glass the glassmakers add a little magnesia or pyrolusite called glassmakers soap, whereas a larger portion produces amethyst violet. For deep sapphire colour they mix roasted zaffera with soda ash to make zmalt. Copper scale and calcined vitriol yield sea-green tones, while cinaber and antimonie produce opaque scarlet glazes.
""",
    "1640_Barba_ArtOfMetals.md": """---
doc_id: 1640Barba.ArteDeLosMetales
title: Arte de los Metales (Potosi Amalgamation & Ores)
author: Alvaro Alonso Barba
year: 1640
region: Peru_Andes
genre: metallurgy
---
# On Cinnabar, Magistral and Silver Amalgamation
In the high Andes of Potosi silver ores are crushed in stamp mills and mixed in copper cauldrons with brine, roasted copper vitriole called magistral, and quicksilver distilled from Huancavelica cinnabar. Unlike European cupellation with litharge and salnitre, the cazo amalgamation process recovers silver directly from stubborn soroche and negrillo veins.
""",
    "1738_Champion_ZincPatent.md": """---
doc_id: 1738Champion.BritishZincPatent
title: British Patent No. 564 — Distilling Spelter from Calamine
author: William Champion
year: 1738
region: England
genre: patent
---
# Specification for Extracting Metallic Spelter
Whereas heretofore brass makers combined copper directly with calamine stone without isolating the metal, this invention places roasted calamine and charcoal inside sealed clay retorts descending through the furnace floor into water troughs. The descending vapour condenses into pure metallic spelter, free of litharge and antimonie impurities, far surpassing imported Indian tutty or Goslar galmey.
""",
}


def write_metallurgy_demo_corpus(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for filename, content in DEMO_TEXTS.items():
        p = out_dir / filename
        p.write_text(content.strip() + "\n", encoding="utf-8")
        paths.append(p)
    return paths
