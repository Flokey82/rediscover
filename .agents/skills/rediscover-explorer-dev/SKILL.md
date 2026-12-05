---
name: rediscover-explorer-dev
description: Development and verification runbook for Rediscover Explorer UI, OCR Studio UI, FastAPI routes, DomainPacks, BYOS custom collections, and the rebuild-proof Curation Vault. Activate when editing src/rediscover/ui/, src/rediscover/core/, src/rediscover/domains/, or debugging Explorer/Mission Control/OCR Studio features.
---

# Rediscover Explorer, DomainPack & Curation Dev Runbook

Follow this runbook when building, modifying, or debugging Rediscover's web UIs, backend APIs, research playbooks, DomainPacks, or Curation Vault.

## 1. Curation Vault & Evidence Preservation Invariants
- **Never Break Rebuild-Proof Persistence:** All human verifications (`human_verified`), edited glosses, dossiers, hypotheses, notes, bookmarks, OCR flags, and `dossier_revisions` must persist in `data/curation/curation.db` and sync to git-tracked `data/curation/curation_export.json`. Any new curation field must round-trip cleanly through export/restore across full DB rebuilds.
- **Meaningful Evolution History Only:** When re-analyzing a cluster, preserve the prior interpretation in `dossier_revisions` **only when there is a substantive factual or nuance shift** — discard trivial rephrasings.
- **Preserve Existing Translations:** Clicking "Re-analyze & Translate" must retain (or cleanly re-translate all) existing manual passage translations and feed all available translated passages as context — never silently drop prior translations.
- **External Dictionary Tracking:** Never add external dictionary hits into manuscript attestation tables. Support marking words as `found externally` with dictionary name and reference URL, and record which LLM model evaluated each cluster.

## 2. UI / UX Invariants (Learned From User Feedback)
Apply these standards across Explorer (`:8088`), Social Graph (`:8089`), and OCR Studio (`:8090`):
1. **CRD-Friendly Responsive Layout:** The user connects via Chrome Remote Desktop at modest resolutions — ensure central panels never squish or push side drawers off-screen (`min-width: 0`, proper overflow scrolling, collapsible drawers).
2. **Collapsible Controls & Bounded Queues:** Keep filter panels collapsible with active-filter counts and Reset; keep Live Processing Queues (SSE) **fixed-length and paged** so they never grow unboundedly.
3. **Long-Running Batch Controls:** Provide **Pause** and **Cancel** controls on large batch jobs without discarding already-completed items.
4. **URL State Routing:** Sync active tab, domain, selected scan/cluster, and eval run to URL query/hash parameters so browser refresh restores the exact view.
5. **Fast Inspection Workflows:**
   - Auto-refresh Mission Control counts whenever the user switches domains.
   - Support keyboard navigation in Lightbox & triage views (`←`/`→` for prev/next item, single-key flag hotkeys, `Esc` to close).
   - Ensure IIIF batch fetchers pull **`N` new uncached items** rather than re-checking the same already-cached `N` items.
6. **Defensive LLM Rendering:** Normalize nested objects/arrays returned by LLMs before inserting into DOM strings so `[object Object]` never appears in tooltips, cues, or dossiers.
7. **Always Render Human-Readable Output:** Render Lab Reports as formatted Markdown, show model badges + confidence/mystery tags on timelines, and expose Latin romanization + plain-English glosses everywhere.

## 3. Multi-Discipline Lenses & BYOS DomainPacks
- **Hydrate UI From Backend Schema:** Keep discipline lenses, presets, and protocol filters driven by `/api/explorer/schema` rather than hardcoding medical-only labels in JS.
- **No Arabic Fallbacks for Custom Domains:** When `domain` starts with `custom_` (Bring-Your-Own-Source collections) or uses non-Arabic packs, never fall back to Arabic *rasm* keyers, Arabic prompts, or Hijri dates.
- **Propagate Prompt Updates Together:** Whenever adding a new discipline lens or agentic playbook, update `disciplines.py`, `dossier.py`, `procedures.py`, CLI options, and UI selectors in lockstep.

## 4. Verification & Safe Delivery Checklist
1. **JS Syntax Check (Required Argument):**
   ```powershell
   .venv\Scripts\python.exe scripts/check_js.py src/rediscover/ui/static
   ```
2. **Fast Offline Pytest Suite:**
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/test_general_research_and_htr_datasets.py tests/test_synth_lab.py tests/test_hardening.py tests/test_memory_and_evolution.py tests/test_arabic_and_pipeline.py
   ```
3. **Zero Disruption Check:** Do **not** restart `:8088`, `:8089`, or `:8090` servers unless the user explicitly asks; if code changes require a restart to take effect, tell the user clearly so they can decide when to restart around queued batches.
4. **Keep Docs & Rules in Sync:** Update `README.md`, `PROJECT.md`, any touched module `README.md`, and `AGENTS.md` / this `SKILL.md` whenever user-facing workflows, architecture, or best practices change.
