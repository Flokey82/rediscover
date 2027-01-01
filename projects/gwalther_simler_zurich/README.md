# Rudolf Gwalther Correspondence & ZB Zurich Simler Collection (1535-1586+) (`gwalther_simler_zurich`)

**Holding Archive:** Zentralbibliothek Zurich (e-manuscripta.ch)  
**Status:** Phase 0 — Discovery & Rights Audit  
**Playbook:** [`docs/ARCHIVAL_TRANSCRIPTION_PLAYBOOK.md`](../../docs/ARCHIVAL_TRANSCRIPTION_PLAYBOOK.md)

## Release Links
- **Layer 1 Diplomatic HTR (`v1.0`, `human_verified: false`):**
  - **Zenodo DOI:** *(pending Phase 4)*
  - **Hugging Face Dataset:** `https://huggingface.co/datasets/frohrweck/gwalther_simler_zurich`
- **Layer 2 Translations, Digest & Social Graph (`v2.0`):**
  - *(pending Phase 5)*

## Checklist
- [ ] **Phase 0:** Live manifest rights verified (`image_license` vs. `metadata_license`) & 1–2 sample pages visually inspected
- [ ] **Phase 1:** Polite pre-download completed (`fail=0`, `download.lock`, `min_free_gb >= 80`) & blank filter/routing built
- [ ] **Phase 2:** Stratified 3-page/book A/B HTR benchmark & visual BLLA overlay QC passed (`data/eval/gwalther_simler_zurich_qc/BENCHMARK_REPORT.md`)
- [ ] **Phase 3:** Dual-GPU Layer 1 diplomatic HTR completed (`0` errors, `DONE.json` per volume)
- [ ] **Phase 4:** QA audit (`zero_local_path_leakage`, `zero_raw_images` if restricted, `SHA256SUMS.txt`) → Zenodo DOI minted → Hugging Face pushed → GitHub docs synced
- [ ] **Phase 5:** Layer 2 zero-truncation local LLM **two-pass bilingual translations (`EN` + `DE`)**, `DISCOVERY_DIGEST_EN.md`, `DISCOVERY_DIGEST_DE.md`, CMIF & Social Graph generated; German reading edition uploaded to Google Drive (ask user explicitly before sharing!)
- [ ] **Phase 6:** Courtesy email drafted to holding archive & reviewed before sending

## Benchmark & Visual QC Notes
*(Record winning models, estimated visual CER, and any paleographic/segmentation gaps discovered during Phase 2 here.)*
