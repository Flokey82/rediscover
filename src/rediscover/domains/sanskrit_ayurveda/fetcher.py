"""Digital Corpus of Sanskrit (DCS) CoNLL-U fetcher for Ayurveda, Nighantus & Rasasastra."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

DCS_REPO_URL = "https://github.com/OliverHellwig/sanskrit.git"

# Curated Ayurveda, Botanical Nighantu, Rasasastra Alchemy, Gemology, Agronomy & Trade works
# All verified directory names in OliverHellwig/sanskrit/dcs/data/conllu/files/ (pre-sandhi-split CoNLL-U!)
CURATED_SANSKRIT_AYURVEDA: list[dict[str, Any]] = [
    # --- Core Ayurvedic Medical & Surgical Canons ---
    {
        "dcs_dir": "Carakasaṃhitā",
        "doc_id": "0100Caraka.Carakasamhita",
        "title": "Caraka Saṃhitā (Foundational Ayurvedic Medicine & Materia Medica)",
        "author": "Caraka",
        "date_ah": 100,
        "region": "North India / Kashmir",
        "genre": "ayurveda_medicine",
        "source_type": "dcs_ayurveda",
    },
    {
        "dcs_dir": "Suśrutasaṃhitā",
        "doc_id": "0100Susruta.Susrutasamhita",
        "title": "Suśruta Saṃhitā (Ayurvedic Surgery, Toxicology & Pharmacology)",
        "author": "Suśruta",
        "date_ah": 100,
        "region": "North India / Varanasi",
        "genre": "ayurveda_medicine",
        "source_type": "dcs_ayurveda",
    },
    {
        "dcs_dir": "Aṣṭāṅgahṛdayasaṃhitā",
        "doc_id": "0600Vagbhata.Astangahrdayasamhita",
        "title": "Aṣṭāṅgahṛdaya Saṃhitā (Vāgbhaṭa — Translated into Arabic & Tibetan!)",
        "author": "Vāgbhaṭa",
        "date_ah": 600,
        "region": "Sindh / Western India",
        "genre": "ayurveda_medicine",
        "source_type": "dcs_ayurveda",
    },
    {
        "dcs_dir": "Aṣṭāṅgasaṃgraha",
        "doc_id": "0600Vagbhata.Astangasamgraha",
        "title": "Aṣṭāṅgasaṃgraha (Vāgbhaṭa — Compendium of Eight-Limbed Medicine)",
        "author": "Vāgbhaṭa",
        "date_ah": 600,
        "region": "Sindh / Western India",
        "genre": "ayurveda_medicine",
        "source_type": "dcs_ayurveda",
    },
    {
        "dcs_dir": "Ayurvedarasāyana",
        "doc_id": "1300Hemadri.Ayurvedarasayana",
        "title": "Āyurvedarasāyana (Hemādri Commentary on Aṣṭāṅgahṛdaya)",
        "author": "Hemādri",
        "date_ah": 1300,
        "region": "Deccan / Maharashtra",
        "genre": "ayurveda_medicine",
        "source_type": "dcs_ayurveda",
    },
    {
        "dcs_dir": "Carakatattvapradīpikā",
        "doc_id": "1100Sivadassena.Carakatattvapradipika",
        "title": "Carakatattvapradīpikā (Commentary on Caraka Saṃhitā)",
        "author": "Śivadāsasena",
        "date_ah": 1500,
        "region": "Bengal",
        "genre": "ayurveda_medicine",
        "source_type": "dcs_ayurveda",
    },
    {
        "dcs_dir": "Śārṅgadharasaṃhitā",
        "doc_id": "1300Sarngadhara.Sarngadharasamhita",
        "title": "Śārṅgadhara Saṃhitā (Pharmaceutical Compounding, Weights & Decoctions)",
        "author": "Śārṅgadhara",
        "date_ah": 1300,
        "region": "North India / Rajasthan",
        "genre": "ayurveda_pharmacology",
        "source_type": "dcs_ayurveda",
    },
    {
        "dcs_dir": "Śārṅgadharasaṃhitādīpikā",
        "doc_id": "1450Adhamalla.Sarngadharasamhitadipika",
        "title": "Śārṅgadhara Saṃhitā Dīpikā (Āḍhamalla Pharmacological Commentary)",
        "author": "Āḍhamalla",
        "date_ah": 1450,
        "region": "North India",
        "genre": "ayurveda_pharmacology",
        "source_type": "dcs_ayurveda",
    },
    {
        "dcs_dir": "Bhāvaprakāśa",
        "doc_id": "1550Bhavamisra.Bhavaprakasa",
        "title": "Bhāvaprakāśa (Bhāvamiśra — Late Medieval Materia Medica & Trade Drugs)",
        "author": "Bhāvamiśra",
        "date_ah": 1550,
        "region": "North India / Varanasi",
        "genre": "ayurveda_pharmacology",
        "source_type": "dcs_ayurveda",
    },
    # --- Nighaṇṭus (Dedicated Sanskrit Botanical & Drug Synonym Dictionaries!) ---
    {
        "dcs_dir": "Aṣṭāṅganighaṇṭu",
        "doc_id": "0800Vahata.Astanganighantu",
        "title": "Aṣṭāṅganighaṇṭu (Early Ayurvedic Botanical Synonym Glossary)",
        "author": "Vāhaṭa",
        "date_ah": 800,
        "region": "India",
        "genre": "nighantu_botany",
        "source_type": "dcs_nighantu",
    },
    {
        "dcs_dir": "Dhanvantarinighaṇṭu",
        "doc_id": "1000Dhanvantari.Dhanvantarinighantu",
        "title": "Dhanvantari Nighaṇṭu (Classical Botanical & Drug Synonym Lexicon)",
        "author": "Mahendra Bhogika",
        "date_ah": 1000,
        "region": "India",
        "genre": "nighantu_botany",
        "source_type": "dcs_nighantu",
    },
    {
        "dcs_dir": "Nighaṇṭuśeṣa",
        "doc_id": "1150Hemacandra.Nighantusesa",
        "title": "Nighaṇṭuśeṣa (Hemacandra — Botanical Synonym Dictionary)",
        "author": "Hemacandra",
        "date_ah": 1150,
        "region": "Gujarat",
        "genre": "nighantu_botany",
        "source_type": "dcs_nighantu",
    },
    {
        "dcs_dir": "Madanapālanighaṇṭu",
        "doc_id": "1374Madanapala.Madanapalanighantu",
        "title": "Madanapāla Nighaṇṭu (Materia Medica, Foods & Spices Lexicon)",
        "author": "Madanapāla",
        "date_ah": 1374,
        "region": "North India / Delhi",
        "genre": "nighantu_botany",
        "source_type": "dcs_nighantu",
    },
    {
        "dcs_dir": "Kaiyadevanighaṇṭu",
        "doc_id": "1425Kaiyadeva.Kaiyadevanighantu",
        "title": "Kaiyadeva Nighaṇṭu (Pathyāpathyavibodhaka — Drugs, Foods & Drinks)",
        "author": "Kaiyadeva",
        "date_ah": 1425,
        "region": "Western India / Gujarat",
        "genre": "nighantu_botany",
        "source_type": "dcs_nighantu",
    },
    {
        "dcs_dir": "Rājanighaṇṭu",
        "doc_id": "1450Narahari.Rajanighantu",
        "title": "Rāja Nighaṇṭu (Narahari — Encyclopedic Plant, Mineral & Spice Synonyms)",
        "author": "Narahari",
        "date_ah": 1450,
        "region": "Kashmir / Deccan",
        "genre": "nighantu_botany",
        "source_type": "dcs_nighantu",
    },
    # --- Rasaśāstra (Alchemy, Mercury, Minerals, Metals & Distillation!) ---
    {
        "dcs_dir": "Rasahṛdayatantra",
        "doc_id": "1000Govinda.Rasahrdayatantra",
        "title": "Rasahṛdayatantra (Govinda Bhagavatpāda — Early Indian Mercury Alchemy)",
        "author": "Govinda Bhagavatpāda",
        "date_ah": 1000,
        "region": "India",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasārṇava",
        "doc_id": "1100Anon.Rasarnava",
        "title": "Rasārṇava (Ocean of Alchemy — Metals, Minerals, Salts & Apparatus)",
        "author": "Anonymous (Tantric Alchemy)",
        "date_ah": 1100,
        "region": "India",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasārṇavakalpa",
        "doc_id": "1100Anon.Rasarnavakalpa",
        "title": "Rasārṇavakalpa (Alchemical Herbs, Mercury & Transmutation)",
        "author": "Anonymous",
        "date_ah": 1100,
        "region": "India",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasendracūḍāmaṇi",
        "doc_id": "1200Somadeva.Rasendracudamani",
        "title": "Rasendracūḍāmaṇi (Somadeva — Alchemical Processes & Distillation)",
        "author": "Somadeva",
        "date_ah": 1200,
        "region": "South India / Karnataka",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasaratnasamuccaya",
        "doc_id": "1300Vagbhata.Rasaratnasamuccaya",
        "title": "Rasaratnasamuccaya (Vāgbhaṭa — Magnum Opus of Iatrochemistry & Apparatus)",
        "author": "Vāgbhaṭa (Rasa)",
        "date_ah": 1300,
        "region": "Deccan / India",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasaratnākara",
        "doc_id": "1300Nityanatha.Rasaratnakara",
        "title": "Rasaratnākara (Nityanātha Siddha — Minerals, Gems & Elixirs)",
        "author": "Nityanātha Siddha",
        "date_ah": 1300,
        "region": "Deccan / India",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasaprakāśasudhākara",
        "doc_id": "1300Yasodhara.Rasaprakasasudhakara",
        "title": "Rasaprakāśasudhākara (Yaśodhara — Zinc Distillation & Alchemy)",
        "author": "Yaśodhara",
        "date_ah": 1300,
        "region": "Western India / Gujarat",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasendracintāmaṇi",
        "doc_id": "1350Ramacandra.Rasendracintamani",
        "title": "Rasendracintāmaṇi (Rāmacandra Guha — Iatrochemistry)",
        "author": "Rāmacandra Guha",
        "date_ah": 1350,
        "region": "India",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasendrasārasaṃgraha",
        "doc_id": "1400Gopalakrsna.Rasendrasarasamgraha",
        "title": "Rasendrasārasaṃgraha (Gopālakṛṣṇa — Compound Mineral Remedies)",
        "author": "Gopālakṛṣṇa",
        "date_ah": 1400,
        "region": "Bengal / India",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    {
        "dcs_dir": "Rasakāmadhenu",
        "doc_id": "1600Cudamani.Rasakamadhenu",
        "title": "Rasakāmadhenu (Cūḍāmaṇi Miśra — Alchemical Compendium)",
        "author": "Cūḍāmaṇi Miśra",
        "date_ah": 1600,
        "region": "North India",
        "genre": "rasasastra_alchemy",
        "source_type": "dcs_rasasastra",
    },
    # --- Gemology, Agronomy, Statecraft & Lexicography ---
    {
        "dcs_dir": "Arthaśāstra",
        "doc_id": "0200Kautilya.Arthasastra",
        "title": "Arthaśāstra (Kauṭilya — Mines, Metallurgy, Spices, Poisons & Trade)",
        "author": "Kauṭilya",
        "date_ah": 200,
        "region": "North India / Magadha",
        "genre": "trade_metallurgy",
        "source_type": "dcs_technical",
    },
    {
        "dcs_dir": "Amarakośa",
        "doc_id": "0400Amarasimha.Amarakosa",
        "title": "Amarakośa (Classical Sanskrit Thesaurus — Plants, Minerals, Animals)",
        "author": "Amarasiṃha",
        "date_ah": 400,
        "region": "North India",
        "genre": "lexicon_botany",
        "source_type": "dcs_nighantu",
    },
    {
        "dcs_dir": "Agastīyaratnaparīkṣā",
        "doc_id": "0600Agastya.Agastiyaratnapariksa",
        "title": "Agastīyaratnaparīkṣā (Gemology & Precious Stones)",
        "author": "Agastya",
        "date_ah": 600,
        "region": "India",
        "genre": "gemology_minerals",
        "source_type": "dcs_technical",
    },
    {
        "dcs_dir": "Kṛṣiparāśara",
        "doc_id": "0900Parasara.Krsiparasara",
        "title": "Kṛṣiparāśara (Classical Sanskrit Agriculture, Crops & Weather)",
        "author": "Parāśara",
        "date_ah": 900,
        "region": "Bengal / Eastern India",
        "genre": "agriculture_botany",
        "source_type": "dcs_technical",
    },
    {
        "dcs_dir": "Ratnadīpikā",
        "doc_id": "1400Candesvara.Ratnadipika",
        "title": "Ratnadīpikā (Caṇḍeśvara — Gemology & Mineral Appraisal)",
        "author": "Caṇḍeśvara",
        "date_ah": 1400,
        "region": "Bihar / Mithila",
        "genre": "gemology_minerals",
        "source_type": "dcs_technical",
    },
]

# Non-medical Sanskrit prose/narrative/ritual texts from DCS for empirical Layer-0 general Sanskrit vocab
CURATED_SANSKRIT_BACKGROUND: list[dict[str, str]] = [
    {"dcs_dir": "Aitareyabrāhmaṇa", "doc_id": "BG_Aitareyabrahmana"},
    {"dcs_dir": "Pāraskaragṛhyasūtra", "doc_id": "BG_Paraskaragrhyasutra"},
    {"dcs_dir": "Agnipurāṇa", "doc_id": "BG_Agnipurana"},
    {"dcs_dir": "Avadānaśataka", "doc_id": "BG_Avadanasataka"},
    {"dcs_dir": "Abhidharmakośa", "doc_id": "BG_Abhidharmakosa"},
]


def _merge_conllu_dir(src_dir: Path, dest_file: Path) -> int:
    """Concatenate all chapter `.conllu` files in a DCS text directory into one clean `.conllu` file."""
    files = sorted(src_dir.glob("*.conllu"))
    if not files:
        return 0
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    with dest_file.open("w", encoding="utf-8") as out:
        for idx, f in enumerate(files):
            if idx > 0:
                out.write("\n")
            out.write(f.read_text(encoding="utf-8", errors="replace"))
    return len(files)


def fetch_dcs_sanskrit_corpus(
    cache_dir: Path,
    target_dir: Path,
    background_dir: Path,
    min_free_gb: float = 15.0,
    on_progress: Any = None,
) -> dict[str, Any]:
    """Sparse-checkout curated Ayurveda, Nighantu & Rasasastra CoNLL-U texts from OliverHellwig/sanskrit."""
    def _log(msg: str) -> None:
        if callable(on_progress):
            on_progress(msg)

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    background_dir.mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(cache_dir.parent).free / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Refusing DCS sparse checkout: only {free_gb:.1f} GB free (disk floor: {min_free_gb:.1f} GB)."
        )

    sparse_paths = [f"dcs/data/conllu/files/{item['dcs_dir']}" for item in CURATED_SANSKRIT_AYURVEDA] + [
        f"dcs/data/conllu/files/{item['dcs_dir']}" for item in CURATED_SANSKRIT_BACKGROUND
    ]

    if not (cache_dir / ".git").exists():
        _log("Cloning Digital Corpus of Sanskrit (sparse shallow checkout of 35 curated works)...")
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                DCS_REPO_URL,
                str(cache_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    else:
        _log(f"Using cached DCS repository at {cache_dir}")

    _log(f"Setting sparse-checkout for {len(sparse_paths)} Sanskrit treatises...")
    subprocess.run(
        ["git", "-C", str(cache_dir), "sparse-checkout", "set", "--no-cone", *sparse_paths],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )

    conllu_root = cache_dir / "dcs" / "data" / "conllu" / "files"
    manifest: list[dict[str, Any]] = []
    exported_target = 0
    exported_bg = 0

    for item in CURATED_SANSKRIT_AYURVEDA:
        src_dir = conllu_root / item["dcs_dir"]
        if not src_dir.exists():
            continue
        fname = f"{item['doc_id']}.conllu"
        dest = target_dir / fname
        n_ch = _merge_conllu_dir(src_dir, dest)
        if n_ch > 0:
            exported_target += 1
            manifest.append(
                {
                    **item,
                    "filename": fname,
                    "chapters": n_ch,
                    "uri": f"dcs:{item['dcs_dir']}",
                }
            )

    for item in CURATED_SANSKRIT_BACKGROUND:
        src_dir = conllu_root / item["dcs_dir"]
        if not src_dir.exists():
            continue
        fname = f"{item['doc_id']}.conllu"
        dest = background_dir / fname
        if _merge_conllu_dir(src_dir, dest) > 0:
            exported_bg += 1

    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _log(f"Exported {exported_target} Sanskrit technical works + {exported_bg} background works -> {target_dir}")
    return {
        "target_count": exported_target,
        "background_count": exported_bg,
        "manifest_path": str(target_dir / "manifest.json"),
    }
