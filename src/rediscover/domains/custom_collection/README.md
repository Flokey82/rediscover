# Bring Your Own Source Material (`custom_collection`)

Drop in **any** historical or modern source material — chemistry notebooks, magical papyri (*PGM*), civic & festival ordinances, legal charters, travel diaries, or custom OCR JSONs — and immediately explore rare terms, manuscript/material networks, multi-step protocols, N-way cross-lingual bridges, and Agentic Research playbooks without writing a Python `DomainPack`.

---

## Built-In Curated Non-Medical Starter Packs

Load 3 ready-to-explore, open-license non-medical historical collections via CLI (`rediscover import-starter-packs`) or via the 1-click buttons in **Mission Control → Bring Your Own Source Material**:

| Pack Domain | Default Lens | Era | Contents |
|---|---|---|---|
| `custom_assyrian_rituals` | `ritual_magic_liturgy` | 675–665 BCE | 45 real CC-BY-SA ORACC SAA 10 Nineveh scholar letters (eclipse omens, *bīt rimki*, *namburbi*, substitute-king rituals) |
| `custom_civic_festivals` | `civic_festival_admin` | 375 BCE – 1521 CE | 6 dated festival & guild-pageant protocols (Erchia, Cos, Roman *Ludi Saeculares*, Arval Brethren, York Corpus Christi, London Midsummer Watch) |
| `custom_alchemy_crafts` | `chemistry_alchemy` | 850 – 1540 CE | 6 dated craft & alchemical manuals (*Mappae Clavicula*, Heraclius, Theophilus, Pseudo-Geber, Cennini, Biringuccio) with cross-century variant families |

---

## Supported Formats

| Extension | How It Is Parsed |
|---|---|
| `.txt`, `.md`, `.markdown` | Optional YAML frontmatter (`--- ... ---`) or leading `Title:` / `Author:` / `Date:` / `Region:` / `Genre:` lines; chunked cleanly along Markdown headings and paragraphs |
| `.csv`, `.tsv` | Tabular rows mapped to passages (`text`/`raw_text`/`content`/`transcription` + optional `heading`, `page_ref`, `title`, `author`, `date_ce`, `region`, `genre`) |
| `.json`, `.jsonl` | Single-document objects (`passages` / `records` / `text`), JSON arrays, or newline-delimited JSONL records |
| `.xml`, `.tei` | Extracts `<title>`, `<author>`, `<date>`, and body `<p>` / `<ab>` / `<entry>` blocks |
| `.ocr.json` | Native Rediscover OCR output with pixel bounding boxes for folio/word crop viewing |

---

## Quickstart (CLI)

```powershell
# Import a folder of sources into a new custom domain
rediscover import-collection path\to\my_sources `
  --domain custom_festivals `
  --title "Aegean Festivals & Rituals" `
  --language multilingual_unicode `
  --lens civic_festival_admin `
  --min-docs 2

# List all imported custom collections
rediscover custom-collections
```

Available `--language` profiles: `multilingual_unicode`, `english_historical`, `latin`, `greek`, `arabic`, `sanskrit`.

Available built-in `--lens` options (`rediscover lenses`): `general_research`, `medicine_pharmacology`, `chemistry_alchemy`, `ritual_magic_liturgy`, `civic_festival_admin`, `crafts_cookery_agronomy`, `legal_diplomatic`.

---

## Optional `collection.yaml` Manifest

Place a `collection.yaml` inside your source folder (or edit the saved copy under `data/collections/<domain>/collection.yaml`) to configure defaults, custom stopwords, or per-file metadata:

```yaml
domain: custom_festivals
title: Aegean Festivals & Rituals
language_profile: multilingual_unicode
default_lens: civic_festival_admin
default_discipline: civic_festival_admin
min_docs: 2
min_key_len: 4
extra_stopwords:
  - folio
  - fragment
documents:
  ephesus_decree.md:
    author: Municipal Council
    date_ce: 140
    region: Ephesus
```

You can also add custom **Research Lenses** in `data/lenses/*.yaml` and custom **Agentic Playbooks** in `data/playbooks/*.yaml`, or import folders / pasted texts directly in the Explorer UI under **Mission Control → 📂 Bring Your Own Source Material**.
