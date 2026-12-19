"""Build Citable Multi-Script FAIR Scientific Release v0.3.0 Bundle (`data/exports/fair_v0.3/`).

Exports all 4 primary historical domains (`arabic_premodern`, `greek_ancient`, `latin_medieval`,
`sanskrit_ayurveda`) using `export_fair_release(..., version="0.3.0")` (Frictionless CSVs, TEI Lex-0 XML,
OntoLex-Lemon JSON-LD, corpus lockfiles), bundles Campaign 1 / Campaign 3 / Campaign 4 reports,
and writes unified top-level `CITATION.cff`, `datapackage.json`, `DATA_CARD.md`, and `SHA256SUMS.txt`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.core.exporter import export_fair_release
from rediscover.core.store import RediscoverStore

DB_PATH = Path("data/rediscover.db")
OUT_ROOT = Path("data/exports/fair_v0.3")
VERSION = "0.3.0"
DOMAINS = (
    "arabic_premodern",
    "greek_ancient",
    "latin_medieval",
    "sanskrit_ayurveda",
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    store = RediscoverStore(DB_PATH)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    domain_summaries: dict[str, Any] = {}
    for dom in DOMAINS:
        print(f"[FAIR v{VERSION}] Exporting {dom}...", flush=True)
        res = export_fair_release(
            store,
            OUT_ROOT / dom,
            domain=dom,
            max_tei_entries=500,
            version=VERSION,
        )
        domain_summaries[dom] = res
        print(f"  -> {res['summary']}", flush=True)

    # Bundle Campaign 1, Campaign 3, and Campaign 4 reports (text/JSON only — zero raw scans!)
    reports_dir = OUT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    bundled_reports: list[str] = []
    for src in (
        Path("data/eval/track4_campaign1_audit.json"),
        Path("data/eval/track4_campaign1_audit.md"),
        Path("data/eval/track4_xling_guild_validation.json"),
        Path("data/eval/track4_xling_guild_validation.md"),
        Path("data/eval/wave4_blla_ab.md"),
        Path("data/eval/wave4_blla_ab.json"),
        Path("data/eval/reaudit_26b_priority_queue.md"),
        Path("data/eval/reaudit_26b_report.md"),
        Path("data/eval/external_dict_prescreen_report.md"),
        Path("data/eval/zero_ext_analysis_report.md"),
        Path("data/eval/new_evidence_reanalysis_report.md"),
        Path("data/exports/campaign4_ms9_aminiyya/DATA_CARD.md"),
        Path("data/exports/campaign4_ms9_aminiyya/diplomatic_edition.txt"),
        Path("data/exports/campaign4_ms426_imtihan/DATA_CARD.md"),
        Path("data/exports/campaign4_ms426_imtihan/diplomatic_edition.txt"),
    ):
        if src.exists():
            if "campaign4_ms9_aminiyya" in str(src):
                dst_name = f"campaign4_ms9_{src.name}"
            elif "campaign4_ms426_imtihan" in str(src):
                dst_name = f"campaign4_ms426_{src.name}"
            else:
                dst_name = src.name
            shutil.copy2(src, reports_dir / dst_name)
            bundled_reports.append(f"reports/{dst_name}")

    # Load Campaign 1 & 3 summaries for unified DATA_CARD
    c1 = json.loads(Path("data/eval/track4_campaign1_audit.json").read_text(encoding="utf-8")) if Path("data/eval/track4_campaign1_audit.json").exists() else {}
    c3 = json.loads(Path("data/eval/track4_xling_guild_validation.json").read_text(encoding="utf-8")) if Path("data/eval/track4_xling_guild_validation.json").exists() else {}

    total_clusters = sum(int(v["clusters_exported"]) for v in domain_summaries.values())
    total_tei = sum(int(v["tei_entries"]) for v in domain_summaries.values())
    total_tiers: dict[str, int] = {}
    total_ext_sigs: dict[str, int] = {}
    for dom in DOMAINS:
        for tier_k, cnt in (domain_summaries[dom].get("ai_model_tier_breakdown") or {}).items():
            total_tiers[tier_k] = total_tiers.get(tier_k, 0) + int(cnt)
        for sig_k, cnt in (domain_summaries[dom].get("external_dict_signal_breakdown") or {}).items():
            total_ext_sigs[sig_k] = total_ext_sigs.get(sig_k, 0) + int(cnt)

    # Top-level CITATION.cff
    citation_cff = f"""cff-version: 1.2.0
message: "If you use the Rediscover FAIR v{VERSION} dataset, diplomatic editions, or HTR models, please cite this release."
title: "Rediscover FAIR Release v{VERSION}: Multi-Script Historical Lexicons, Unedited Manuscript Editions (Wellcome MS Arabic 9 & 426), and Cross-Lingual Recipe-Guild Validation"
authors:
  - alias: "Flokey82"
    website: "https://github.com/Flokey82/rediscover"
version: "{VERSION}"
date-released: "{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
license: CC-BY-NC-SA-4.0
repository-code: "https://github.com/Flokey82/rediscover"
url: "https://huggingface.co/frohrweck/rediscover-models"
keywords:
  - computational-philology
  - digital-humanities
  - historical-ocr
  - htr
  - arabic-medicine
  - ancient-greek
  - medieval-latin
  - sanskrit-ayurveda
  - tei-lex-0
  - ontolex-lemon
  - fair-data
"""
    (OUT_ROOT / "CITATION.cff").write_text(citation_cff, encoding="utf-8")

    # Top-level unified Frictionless datapackage.json
    resources: list[dict[str, Any]] = []
    for dom in DOMAINS:
        for fn in domain_summaries[dom]["files"]:
            resources.append(
                {
                    "name": f"{dom}_{Path(fn).stem}".replace(".", "_"),
                    "path": f"{dom}/{fn}",
                    "domain": dom,
                }
            )
    for rep in bundled_reports:
        resources.append({"name": Path(rep).stem.replace(".", "_"), "path": rep, "kind": "research_report"})

    datapackage = {
        "profile": "tabular-data-package",
        "name": "rediscover-fair-release-v0-3",
        "title": f"Rediscover Multi-Script Historical Lexicon, Cross-Lingual Guilds & Manuscript Edition Release (v{VERSION})",
        "version": VERSION,
        "created": generated_at,
        "licenses": [{"name": "CC-BY-NC-SA-4.0", "path": "https://creativecommons.org/licenses/by-nc-sa/4.0/"}],
        "domains": list(DOMAINS),
        "totals": {
            "clusters_exported": total_clusters,
            "tei_lex0_entries": total_tei,
            "campaign1_audited_clusters": c1.get("ok_count", 0),
            "campaign3_validated_guild_pairs": len(c3.get("validated_non_cognate_pairs") or []),
            "campaign3_verdicts": c3.get("verdict_counts") or {},
            "ai_model_tier_breakdown": total_tiers,
            "external_dict_signal_breakdown": total_ext_sigs,
        },
        "resources": resources,
    }
    (OUT_ROOT / "datapackage.json").write_text(json.dumps(datapackage, ensure_ascii=False, indent=2), encoding="utf-8")

    # Top-level unified DATA_CARD.md
    dom_rows = "\n".join(
        f"| `{dom}` | {domain_summaries[dom]['clusters_exported']:,} | {domain_summaries[dom]['tei_entries']:,} | "
        f"`{json.dumps(domain_summaries[dom].get('ai_model_tier_breakdown') or {})}` | "
        f"`{json.dumps(domain_summaries[dom]['dict_status_breakdown'])}` |"
        for dom in DOMAINS
    )
    verdict_str = " · ".join(f"`{k}`: **{v}**" for k, v in sorted((c3.get("verdict_counts") or {}).items()))
    data_card = f"""# Rediscover FAIR Scientific Release v{VERSION}

- **Generated (UTC):** {generated_at}
- **Data License (Combined Multi-Corpus Bundle):** `CC-BY-NC-SA-4.0` *(honoring upstream ShareAlike & NonCommercial terms across First1KGreek `CC-BY-SA-4.0`, OpenITI, PGP, Perseus/TLG, CSEL/MGH, DCS/GRETIL, and Digital Syriac Corpus; zero raw copyrighted library scans bundled; standalone Wellcome MS Arabic 9 & MS Arabic 426 diplomatic editions are `CC-BY-4.0`)*
- **Code License:** `Apache-2.0` ([`Flokey82/rediscover`](https://github.com/Flokey82/rediscover))
- **Pretrained Open Models:** [`frohrweck/rediscover-models`](https://huggingface.co/frohrweck/rediscover-models) (10-script Clean HTR + Wave 3 Synthetic-Hardened + Wave 4 Archival BLLA)

## 1. Multi-Script FAIR Domain Bundles ({total_clusters:,} Clean Variant Clusters · {total_tei:,} TEI Lex-0 / OntoLex Entries)

- **Aggregate AI Model Tier Breakdown:** `{json.dumps(total_tiers)}` *(every exported cluster, TEI Lex-0 `<sense>`, and OntoLex-Lemon JSON-LD entry explicitly stamps `model_used` + `model_tier`: `dense_verified` vs. `lightweight_moe_triage`; see `reports/reaudit_26b_report.md` and `reports/reaudit_26b_priority_queue.md` for dense-31B upgrade audit status)*
- **Online Dictionary Prescreen Indicator:** `{json.dumps(total_ext_sigs)}` *(read-only external lookup indicator: `exact_headword_hit` = verify possible local-dict false positive, `fuzzy_or_proper_hit` = variant/proper noun, `zero_external_hits` = strong unknown candidate; see `reports/external_dict_prescreen_report.md`)*

| Domain | Clean Clusters Exported | TEI Lex-0 / OntoLex Entries | AI Model Tier Breakdown | Dictionary Cross-Check Breakdown |
|---|---:|---:|---|---|
{dom_rows}

## 2. Included Track 1–4 Research Milestones
1. **Campaign 1 — Clean Unmatched Latin, Greek & Wellcome MS 9 Dossier Audit (`reports/track4_campaign1_audit.md`):**
   - Audited `{c1.get('ok_count', 0)}` clusters on local Lemonade `{c1.get('model_used', 'Gemma-4-31B-it-MTP-GGUF')}` (`disable_thinking=True`), bringing both `latin_medieval` (`386/386`) and `greek_ancient` (`448/448`) `unattested` clusters to **100% dossier coverage**, plus top `unrecorded_variant` leads and 15 rare hospital-drug terms from Campaign 4's Wellcome MS Arabic 9.
2. **Campaign 3 — Greek ↔ Arabic ↔ Sanskrit Non-Cognate Recipe-Guild Validation (`reports/track4_xling_guild_validation.md`):**
   - Validated `{len(c3.get('validated_non_cognate_pairs') or [])}` computationally discovered non-cognate cross-lingual recipe-guild pairs ({verdict_str or 'see report'}) alongside `{c3.get('bridge_counts', {}).get('trilingual_bridges', 0)}` trilingual and `{c3.get('bridge_counts', {}).get('quadrilingual_bridges', 0)}` quadrilingual Eurasian bridges.
3. **Campaign 4 — First Full Unedited Manuscript Editions (`reports/campaign4_ms9_diplomatic_edition.txt`, `reports/campaign4_ms426_diplomatic_edition.txt`):**
   - **Edition #1 (`Wellcome MS Arabic 9`, Treatise 5):** Identified from its closing colophon (`f.234r`, 16 Ramadan 597 AH / June 1201 CE) as *al-Maqāla al-Amīniyya fī al-Adwiya al-Māristāniyya* (attr. Ibn al-Tilmīdh) and transcribed all `172` non-blank pages (`32,843` tokens, `81.9%` `lex3` hits, `99.9%` clickable word crops in Explorer).
   - **Edition #2 (`Wellcome MS Arabic 426`, *Imtiḥān al-alibbāʾ*):** Decoded all `66` archival leaves (`9,186` tokens, `87.8%` `lex3` hits, `63/66 GOLD_HIGH` / `98.5%` legible, `100.0%` clickable word crops in Explorer) and recovered its `c.33R` colophon (**24 August 1777 CE**, perpetual *waqf* for Basilian priest Dīmītriyūs Basīlīs).
4. **Wave 4 Archival BLLA Segmenter (`reports/wave4_blla_ab.md`):**
   - Published `blla_wave4_archival.mlmodel` (`4.9 MB`, `synthetic_augmented: True`) with a 3/3 zero-leakage A/B sweep (`+0.0190` Arabic, `+0.0064` zero-shot Hebrew, `+0.0162` water-damaged German `6W/0L/0T`).

## 3. Epistemic Rigor & Zero-Contamination Invariants
- **Primary Witness vs. AI Hypothesis Firewall:** All AI-generated glosses, categories, and cross-lingual guild verdicts are explicitly attributed (`model_used`) and marked `human_verified: false` unless audited by a human scholar.
- **Zero Dictionary Pollution:** External dictionaries are read-only reference layers; external confirmations never alter manuscript attestation counts.
- **Cryptographic Integrity:** Every file in this bundle is checksummed in `SHA256SUMS.txt`.
"""
    (OUT_ROOT / "DATA_CARD.md").write_text(data_card, encoding="utf-8")

    # Write SHA256SUMS.txt covering all files in OUT_ROOT (excluding SHA256SUMS.txt itself)
    sha_lines: list[str] = []
    for fp in sorted(p for p in OUT_ROOT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        rel = fp.relative_to(OUT_ROOT).as_posix()
        sha_lines.append(f"{_sha256(fp)}  {rel}")
    (OUT_ROOT / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"\n[FAIR v{VERSION}] Complete! {len(sha_lines)} checksummed files -> {OUT_ROOT.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
