# Rediscover Workspace Rules

Rediscover is a domain-agnostic historical text, rare-word, protocol, and manuscript HTR/OCR research platform running on Windows (Python `.venv`) with local **Lemonade Server** (`http://192.168.86.208:8000/api/v1`) and **WSL2 Kraken HTR**.

## 1. Scientific Rigor & Zero-Contamination Invariants
- **Separate Primary Evidence from AI Hypotheses:** Always keep corpus witness evidence distinct from AI-generated dossiers/hypotheses (`human_verified: false`). Never invent cognates, ghost words, or overconfident glosses when context is thin.
- **Zero Corpus/Dictionary Pollution:** Never insert external dictionary entries into manuscript-derived corpora, token counts, or attestation statistics. Dictionaries are read-only reference layers; external confirmations should be recorded as metadata (e.g., `found externally` with dictionary name + URL), not as manuscript occurrences.
- **Zero OCR Feedback Loop:** Lacuna/Hangman prediction and language/reference models must train strictly on **human-transcribed primary corpora**, never on OCR predictions.
- **Diplomatic OCR Only:** VLM OCR prompts must enforce literal diplomatic transcription rather than silent "autocorrection" of unfamiliar terms into common words.
- **Clean Provenance for Sharable Weights:** Always prioritize human ground truth. Never distill proprietary cloud APIs (Gemini/OpenAI/Anthropic) into training data for publicly sharable model weights.
- **Dual-Publishing Policy for Public Datasets (Hugging Face + Zenodo DOI):** We maintain both a Hugging Face account (`frohrweck`) and a Zenodo account for permanent academic DOIs. Whenever publishing a public historical transcript or benchmark dataset to Hugging Face (`frohrweck/<dataset>`), also package and deposit a clean, zero-restricted-image versioned release on **Zenodo** (with `CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt`, and `datapackage.json`) to mint a permanent citable DOI, and cross-link the Zenodo DOI inside the Hugging Face Dataset Card and repo docs. Always publish Layer 1 diplomatic HTR (`human_verified: false`) separately from Layer 2 AI translations/enrichments.
- **Full-Alphabet, Case/Digit/Symbol, Distribution & Sub-Style Coverage (HTR Training Rule):** Before fine-tuning any HTR specialist, audit the entire known alphabet of the script (`scripts/audit_corpus_char_coverage.py`) with **lowercase and uppercase counted strictly separately**, plus positional finals, script-specific diacritics, **numbers/digits**, **archival symbols**, and **illuminated/decorated initials**. Check empirical letter frequencies against natural-language priors (`1 - JSD`) and verify **even within-script sub-style spread** (e.g., slanted vs. straight/upright, formal charter vs. flowing cursive, regional variants like Sahidic vs. Bohairic) using `balance_training_lines()` (`src/rediscover/ocr/datasets/char_balancer.py`, train-split only) and fill `0×` gaps via targeted corpus pulls or Synth Lab rather than shipping blind-spot models.

## 2. Parallel-Session, Server & Hardware Discipline
- **Respect Concurrent Sessions:** Multiple Antigravity conversations routinely operate on this repository in parallel (e.g., one running overnight WSL2 Kraken training or Lemonade batch analysis while another builds features or runs audits).
- **Never Disrupt Running Services Without Asking:** Do **not** kill or restart running servers (`:8088` Explorer, `:8089` Social Graph, `:8090` OCR Studio, or Lemonade Server) or interrupt active WSL2 Kraken training / queued batch jobs unless the user explicitly asks.
- **Honor Active Training File Boundaries:** When another conversation is actively training HTR models, do **not** run WSL2 commands or edit training-owned paths (`scripts/run_s13_*`, `src/rediscover/ocr/adapters/kraken_wsl.py`, `src/rediscover/ocr/synthetic/*`, `data/ft_*`, `data/eval/section13_*`, or `OCR_ROADMAP.md` until coordinated).
- **Guard Disk Space & CPU (Chrome Remote Desktop):** Check disk budgets (`min_free_gb`, `max_scan_cache_gb`) before bulk downloads or corpus pulls. Avoid pegging all CPU cores unnecessarily because the user connects via Chrome Remote Desktop.

## 3. Local LLM (Lemonade), Attribution & Accessibility
- **Prefer MTP Variants:** On Lemonade, always default to MTP model variants (`Gemma-4-31B-it-MTP-GGUF`, `Gemma-4-26B-A4B-it-MTP-GGUF`, `Qwen3.6-27B-MTP-GGUF`) over non-MTP equivalents.
- **Batch Auditing & Structured JSON:** For structured JSON extraction and dictionary/batch verification, prefer dense MTP models (`Gemma-4-31B-it-MTP-GGUF` or `Qwen3.6-27B-MTP-GGUF`) with **thinking disabled** (`disable_thinking=True`) to avoid truncation and timeout loops.
- **Record Model Attribution:** Always persist which model generated or audited each dossier, protocol card, or dictionary check (including negative "model did not know this word" outcomes).
- **Always Provide Readable English & Romanization:** The user does **not** natively read Arabic, Hebrew, Greek, Syriac, or other historical scripts. Every UI surface, dossier, and report must expose Latin romanization and plain-English glosses/translations alongside original script.
- **Token Economy:** Keep Antigravity token usage lean; delegate simple codebase surveys or mechanical tasks to lighter subagent models (`flash` / `flash_lite`) when appropriate.

## 4. General-Purpose Design, Platform & Documentation Sync
- **Keep Rediscover Multi-Discipline:** Medicine is one lens alongside chemistry/alchemy, rituals/magic, civic/festival protocols, law/charters, crafts, and Bring-Your-Own-Source (`custom_*`) collections. Whenever expanding domain/lens support, update LLM prompts, UI filters, and schemas together so nothing stays hardcoded to medical Arabic.
- **Keep Rules, Skills, README & Roadmaps in Sync:** Whenever establishing or changing best practices, training policies, CLI commands, model rules, or major capabilities, update **all relevant human-facing and agent-facing docs together** so they never drift:
  - Agent guardrails & runbooks: `AGENTS.md` and `.agents/skills/*/SKILL.md`
  - Master HTR/OCR fine-tuning playbook: `docs/FINETUNING_RECIPE.md` (follow it before every fine-tuning run and update it whenever a new training recipe, hyperparameter, architecture, or empirical failure lesson is verified)
  - Master Corpus & License Atlas: `docs/CORPUS_AND_LICENSE_ATLAS.md` (keep in sync with `src/rediscover/ocr/datasets/default_registry.yaml` and `data/corpora_htr/CATALOG.json` whenever discovering, ingesting, or training on a corpus — always verifying both `annotation_license` and `image_license`)
  - Public documentation & roadmaps: `README.md`, `PROJECT.md`, `RESEARCH_ROADMAP.md`, relevant module `README.md` files, and `OCR_ROADMAP.md` (coordinate with any active training conversation before editing `OCR_ROADMAP.md`).
- **Windows & Repo Pitfalls:**
  - Never issue parallel `edit_file` calls targeting the same file on Windows (triggers file-mapping lock errors); apply same-file edits sequentially.
  - Validate Explorer JS changes with `.venv\Scripts\python.exe scripts/check_js.py src/rediscover/ui/static` (the directory argument is required).
  - Prefer small Python scripts over complex PowerShell quoting when running non-trivial inspection commands.
