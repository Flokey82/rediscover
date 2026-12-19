"""FAIR Scientific Release Exporter (JOHD / Zenodo / TEI Lex-0 / OntoLex-Lemon / CLDF).

Generates a self-contained, citable, reproducible open-science release bundle strictly separating:
  1. Primary Witness Evidence (OpenITI URIs, PGP IDs, IIIF manifests + bboxes)
  2. Deterministic Computational Outputs (rasm keys, IDF/PMI, dictionary status, Syriac skeletons)
  3. AI Working Hypotheses (explicitly stamped with model_id, confidence, and human_verified=false)
"""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.dom import minidom

from rediscover.core.quality import audit_corpus_ocr_quality
from rediscover.core.store import RediscoverStore
from rediscover.core.synonyms import list_explicit_synonyms
from rediscover.domains.arabic_premodern.dictionaries import OfficialDictionaryIndex
from rediscover.domains.syriac.corpus import SyriacEtymonIndex

# Canonical Wikidata QIDs for major historical materia medica substances (Linked Open Data grounding)
WIKIDATA_MATERIA_MEDICA_QIDS: dict[str, tuple[str, str]] = {
    "افسنتين": ("Q25686", "Artemisia absinthium (wormwood)"),
    "سقمونيا": ("Q1426630", "Convolvulus scammonia (scammony)"),
    "غاريقون": ("Q1539398", "Laricifomes officinalis (agaric)"),
    "فرفيون": ("Q161175", "Euphorbia resinifera (euphorbium)"),
    "اهليلج": ("Q2724852", "Terminalia chebula (myrobalan)"),
    "هليلج": ("Q2724852", "Terminalia chebula (myrobalan)"),
    "افتيمون": ("Q158980", "Cuscuta epithymum (dodder)"),
    "بابونج": ("Q28437", "Matricaria chamomilla (chamomile)"),
    "زعفران": ("Q161171", "Crocus sativus (saffron)"),
    "كافور": ("Q181559", "Camphor"),
    "قسط": ("Q1341443", "Dolomiaea costus (costus)"),
    "صبر": ("Q127134", "Aloe (medicinal aloes)"),
    "مر": ("Q203635", "Myrrh"),
    "كندر": ("Q173486", "Frankincense"),
    "مصطكي": ("Q146519", "Mastic (Pistacia lentiscus)"),
    "حلتيت": ("Q156898", "Asafoetida (Ferula assa-foetida)"),
    "سكبينج": ("Q2211216", "Sagapenum"),
    "اشق": ("Q1095367", "Gum ammoniac (Dorema ammoniacum)"),
    "جندبيدستر": ("Q221275", "Castoreum"),
    "افيون": ("Q46452", "Opium"),
    "حنظل": ("Q244720", "Citrullus colocynthis (colocynth)"),
    "زنجبيل": ("Q35625", "Zingiber officinale (ginger)"),
    "فلفل": ("Q43084", "Piper nigrum (pepper)"),
    "دارصيني": ("Q28165", "Cinnamomum (cinnamon)"),
    "شونيز": ("Q160575", "Nigella sativa (black seed)"),
    "سنبل": ("Q2723640", "Nardostachys jatamansi (spikenard)"),
    "زاج": ("Q187792", "Vitriol / iron-copper sulfate"),
    "زنجار": ("Q211867", "Verdigris"),
    "زنجفر": ("Q104614", "Cinnabar"),
    "زرنيخ": ("Q105456", "Orpiment / arsenic sulfide"),
    "لازورد": ("Q216798", "Lapis lazuli"),
    "اثمد": ("Q106204", "Stibnite / kohl"),
    "نوشادر": ("Q190024", "Sal ammoniac"),
    "بورق": ("Q185006", "Borax / natron"),
    "absinthium": ("Q25686", "Artemisia absinthium (wormwood)"),
    "scammonia": ("Q1426630", "Convolvulus scammonia (scammony)"),
    "αψινθιον": ("Q25686", "Artemisia absinthium (wormwood)"),
    "σκαμμωνια": ("Q1426630", "Convolvulus scammonia (scammony)"),
}


DOMAIN_ISO_LANG: dict[str, str] = {
    "arabic_premodern": "ar",
    "greek_ancient": "grc",
    "latin_medieval": "la",
    "sanskrit_ayurveda": "sa",
    "historical_technical": "en",
}


_MOE_OR_LIGHT_RE = re.compile(
    r"(?<![a-z0-9])(26b-a4b|a4b|a3b|12b|e4b|8b|7b|4b|3b|flash|mini|lite)(?![a-z0-9])"
)
_DENSE_VERIFIED_RE = re.compile(
    r"(?<![a-z0-9])(31b|27b|32b|70b|72b|pro|opus|sonnet)(?![a-z0-9])"
)


def classify_ai_model_tier(model_used: str | None) -> str:
    """Classify an AI dossier generator model into transparent epistemic review tiers."""
    m = (model_used or "").strip().lower()
    if not m or m == "none":
        return "none"
    if _MOE_OR_LIGHT_RE.search(m):
        return "lightweight_moe_triage"
    if _DENSE_VERIFIED_RE.search(m):
        return "dense_verified"
    return "standard_local"


def _pretty_xml(elem: ET.Element) -> str:
    rough = ET.tostring(elem, encoding="utf-8")
    parsed = minidom.parseString(rough)
    return parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def _domain_data_license(domain: str) -> tuple[str, str]:
    """Return the strictest upstream-compatible SPDX data license + URL for a domain bundle."""
    if domain in ("greek_ancient", "latin_medieval"):
        return ("CC-BY-SA-4.0", "https://creativecommons.org/licenses/by-sa/4.0/")
    return ("CC-BY-NC-SA-4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/")


def _sanitize_bbox_json(raw: Any) -> str:
    """Strip local absolute filesystem paths from OCR `bbox_json` before FAIR export."""
    if not raw:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    try:
        obj = json.loads(s)
    except Exception:
        return s
    if isinstance(obj, dict) and obj.get("image_path"):
        norm = str(obj["image_path"]).replace("\\", "/")
        low = norm.lower()
        for marker in ("/data/scans/", "/scans/"):
            idx = low.find(marker)
            if idx != -1:
                norm = norm[idx + len(marker) :]
                break
        else:
            # Fallback: keep at most last 2 path components (e.g. leaves/opening_0176.jpg)
            parts = [p for p in norm.split("/") if p and ":" not in p]
            norm = "/".join(parts[-2:]) if len(parts) >= 2 else (parts[-1] if parts else "")
        obj = {**obj, "image_path": norm}
        return json.dumps(obj, ensure_ascii=False)
    return s


def export_fair_release(
    store: RediscoverStore,
    out_dir: Path,
    domain: str = "arabic_premodern",
    dict_index: OfficialDictionaryIndex | None = None,
    syriac_index: SyriacEtymonIndex | None = None,
    max_tei_entries: int = 500,
    version: str = "0.1.0",
) -> dict[str, Any]:
    """Export a full FAIR scientific dataset bundle to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    stats = store.summary_stats(domain=domain)

    # Fetch all clean clusters (up to full corpus) with dossiers & dictionary status
    clusters = store.top_clusters(
        domain=domain,
        limit=25_000,
        exclude_near_known=True,
        min_docs=2,
    )

    # Optional read-only online dictionary prescreen signal map (zero corpus pollution)
    ext_audit_map: dict[int, dict[str, Any]] = {}
    try:
        from rediscover.core.lexicon_audit import get_audit_map_for_clusters

        audit_db = store.db_path.parent / "vocabs" / "lexicon_audit.sqlite"
        if audit_db.exists():
            ext_audit_map = get_audit_map_for_clusters(audit_db, [int(c["cluster_id"]) for c in clusters])
    except Exception:
        ext_audit_map = {}

    # 1. Tabular CSV: clusters.csv (Frictionless + CLDF-compatible wordlist/lexicon table)
    clusters_csv = out_dir / "clusters.csv"
    cluster_fields = [
        "cluster_id",
        "domain",
        "canonical_form",
        "romanized",
        "variant_key",
        "variant_count",
        "variant_forms_json",
        "doc_count",
        "total_occurrences",
        "idf_score",
        "attestation_kind",
        "community_id",
        "dict_status",
        "in_dictionaries",
        "rasm_dict_match",
        "external_dict_signal",
        "external_hit_count",
        "external_top_source",
        "external_top_url",
        "syriac_cognates",
        "ai_english_gloss",
        "ai_category",
        "ai_confidence",
        "ai_is_mystery",
        "ai_homograph_flag",
        "ai_model_used",
        "ai_model_tier",
        "human_verified",
    ]
    syriac_rows: list[dict[str, Any]] = []
    enriched_clusters: list[dict[str, Any]] = []

    with open(clusters_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cluster_fields)
        writer.writeheader()
        for c in clusters:
            dmeta = c.get("dict_meta") or {}
            syr_hits = (
                syriac_index.lookup_arabic_cognates([c["canonical_form"]], max_results=3)
                if syriac_index and domain == "arabic_premodern"
                else []
            )
            for sh in syr_hits:
                syriac_rows.append(
                    {
                        "cluster_id": c["cluster_id"],
                        "arabic_canonical": c["canonical_form"],
                        "arabic_romanized": c["romanized"],
                        "syriac_form": sh["syriac"],
                        "syriac_romanized": sh["romanized"],
                        "semitic_skeleton": sh.get("skeleton", ""),
                        "match_type": sh.get("match_type", ""),
                        "syriac_attestations": sh.get("count", 0),
                        "syriac_works": "; ".join(sh.get("docs") or []),
                    }
                )
            eff_model = c.get("model_used") or ("none" if not c.get("english_gloss") else "lemonade")
            eff_tier = classify_ai_model_tier(eff_model)
            ext_info = ext_audit_map.get(int(c["cluster_id"])) or {}
            ext_sig = str(ext_info.get("external_dict_signal") or ("confirmed_external_manual" if c.get("dict_status") == "found_externally" else "unchecked"))
            ext_cnt = int(ext_info.get("external_hit_count") or 0)
            ext_src = str(ext_info.get("external_found_source") or ext_info.get("external_top_source") or "")
            ext_url = str(ext_info.get("external_found_url") or ext_info.get("external_top_url") or "")
            row = {
                "cluster_id": c["cluster_id"],
                "domain": domain,
                "canonical_form": c["canonical_form"],
                "romanized": c["romanized"],
                "variant_key": c["variant_key"],
                "variant_count": len(c.get("variant_forms") or {}),
                "variant_forms_json": json.dumps(c.get("variant_forms") or {}, ensure_ascii=False),
                "doc_count": c["doc_count"],
                "total_occurrences": c["total_occurrences"],
                "idf_score": c["idf_score"],
                "attestation_kind": c["attestation_kind"],
                "community_id": c.get("community_id", ""),
                "dict_status": c.get("dict_status") or "unchecked",
                "in_dictionaries": ",".join(dmeta.get("in_dictionaries") or []),
                "rasm_dict_match": dmeta.get("rasm_dict_match", ""),
                "external_dict_signal": ext_sig,
                "external_hit_count": ext_cnt,
                "external_top_source": ext_src,
                "external_top_url": ext_url,
                "syriac_cognates": "; ".join(f"{h['romanized']} ({h['syriac']})" for h in syr_hits),
                "ai_english_gloss": c.get("english_gloss") or "",
                "ai_category": c.get("category") or "",
                "ai_confidence": c.get("confidence") or "",
                "ai_is_mystery": bool(c.get("is_mystery")),
                "ai_homograph_flag": bool(c.get("homograph_flag")),
                "ai_model_used": eff_model,
                "ai_model_tier": eff_tier,
                "human_verified": bool(c.get("human_verified")),
            }
            writer.writerow(row)
            enriched_clusters.append(
                {
                    **c,
                    "syriac_hits": syr_hits,
                    "ai_model_used": eff_model,
                    "ai_model_tier": eff_tier,
                    "external_dict_signal": ext_sig,
                }
            )

    # 2. Tabular CSV: documents.csv (full primary corpus catalog with URIs & metadata)
    docs_csv = out_dir / "documents.csv"
    doc_rows = [
        dict(r)
        for r in store.conn.execute(
            "SELECT doc_id, uri, title, author, date_ah, region, genre, source_type, token_count, community_id "
            "FROM documents WHERE domain = ? ORDER BY date_ah ASC NULLS LAST, doc_id",
            (domain,),
        ).fetchall()
    ]
    with open(docs_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["doc_id", "uri", "title", "author", "date_ah", "region", "genre", "source_type", "token_count", "community_id"],
        )
        w.writeheader()
        for dr in doc_rows:
            w.writerow(dr)

    # 3. Tabular CSV: syriac_cognates.csv (CLDF cross-script cognate table)
    syriac_csv = out_dir / "syriac_cognates.csv"
    with open(syriac_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "cluster_id", "arabic_canonical", "arabic_romanized", "syriac_form",
                "syriac_romanized", "semitic_skeleton", "match_type", "syriac_attestations", "syriac_works",
            ],
        )
        w.writeheader()
        for sr in syriac_rows:
            w.writerow(sr)

    # 3b. Tabular CSV: explicit_synonyms.csv (Primary-Witness Multilingual Synonym Concordance!)
    syn_items = list_explicit_synonyms(store, domain=domain, limit=10_000)
    syn_csv = out_dir / "explicit_synonyms.csv"
    with open(syn_csv, "w", encoding="utf-8", newline="") as fh:
        sw = csv.DictWriter(
            fh,
            fieldnames=[
                "syn_id", "domain", "doc_id", "doc_title", "date_ah", "date_ce",
                "passage_heading", "anchor_cluster_id", "anchor_form", "anchor_romanized",
                "target_language", "foreign_form", "foreign_romanized", "verbatim_context",
            ],
        )
        sw.writeheader()
        for it in syn_items:
            sw.writerow(
                {
                    "syn_id": it.get("syn_id", ""),
                    "domain": it.get("domain", domain),
                    "doc_id": it.get("doc_id", ""),
                    "doc_title": it.get("doc_title") or "",
                    "date_ah": it.get("date_ah") or "",
                    "date_ce": it.get("date_ce") or "",
                    "passage_heading": it.get("passage_heading") or "",
                    "anchor_cluster_id": it.get("cluster_id") or "",
                    "anchor_form": it.get("anchor_canonical") or it.get("anchor_form") or "",
                    "anchor_romanized": it.get("anchor_romanized") or "",
                    "target_language": it.get("language", ""),
                    "foreign_form": it.get("foreign_form", ""),
                    "foreign_romanized": it.get("foreign_romanized") or "",
                    "verbatim_context": it.get("context", ""),
                }
            )

    # 4. Tabular CSV: attestations_sample.csv (primary witness provenance for top/analyzed/unattested clusters)
    # Prioritize unattested, unrecorded_variant, analyzed dossiers, and top clusters
    priority_clusters = sorted(
        enriched_clusters,
        key=lambda c: (
            0 if c.get("dict_status") in {"unattested", "unrecorded_variant"} else 1,
            0 if c.get("english_gloss") else 1,
            -int(c["doc_count"]),
        ),
    )[:max_tei_entries]

    att_csv = out_dir / "attestations.csv"
    with open(att_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "cluster_id", "canonical_form", "romanized", "doc_id", "date_ah",
                "region", "passage_key", "surface_form", "context_before", "context_after", "bbox_json",
            ],
        )
        w.writeheader()
        att_by_cid: dict[int, list[dict[str, Any]]] = {}
        for c in priority_clusters:
            cid = int(c["cluster_id"])
            samples = store.cluster_samples(cid, per_doc=1, max_docs=6)
            att_by_cid[cid] = samples
            for s in samples:
                w.writerow(
                    {
                        "cluster_id": cid,
                        "canonical_form": c["canonical_form"],
                        "romanized": c["romanized"],
                        "doc_id": s["doc_id"],
                        "date_ah": s.get("date_ah") or "",
                        "region": s.get("region") or "",
                        "passage_key": f"{s['doc_id']}:{s.get('seq_idx', s['passage_id'])}",
                        "surface_form": s["surface_form"],
                        "context_before": s["context_before"][-90:],
                        "context_after": s["context_after"][:90],
                        "bbox_json": _sanitize_bbox_json(s.get("bbox_json")),
                    }
                )

    # 5. TEI Lex-0 XML (lexicon.tei.xml) — international DH lexicographical standard!
    data_license_spdx, data_license_url = _domain_data_license(domain)
    tei_ns = "http://www.tei-c.org/ns/1.0"
    ET.register_namespace("", tei_ns)
    tei = ET.Element(f"{{{tei_ns}}}TEI")
    header = ET.SubElement(tei, f"{{{tei_ns}}}teiHeader")
    fdesc = ET.SubElement(header, f"{{{tei_ns}}}fileDesc")
    tstmt = ET.SubElement(fdesc, f"{{{tei_ns}}}titleStmt")
    ET.SubElement(tstmt, f"{{{tei_ns}}}title").text = f"Rediscover Historical Variant Lexicon ({domain}, v{version})"
    ET.SubElement(tstmt, f"{{{tei_ns}}}respStmt").text = (
        "Automated extraction by Rediscover; primary manuscript witness strings strictly separated from AI hypotheses."
    )
    pdesc = ET.SubElement(fdesc, f"{{{tei_ns}}}publicationStmt")
    ET.SubElement(pdesc, f"{{{tei_ns}}}p").text = f"Generated {generated_at}. License: {data_license_spdx}."

    text_el = ET.SubElement(tei, f"{{{tei_ns}}}text")
    body_el = ET.SubElement(text_el, f"{{{tei_ns}}}body")

    for c in priority_clusters:
        cid = int(c["cluster_id"])
        entry = ET.SubElement(
            body_el,
            f"{{{tei_ns}}}entry",
            attrib={
                "xml:id": f"rediscover_{domain}_{cid}",
                "type": c.get("dict_status") or "unchecked",
            },
        )
        form_lem = ET.SubElement(entry, f"{{{tei_ns}}}form", attrib={"type": "lemma"})
        ET.SubElement(form_lem, f"{{{tei_ns}}}orth", attrib={"type": "canonical"}).text = c["canonical_form"]
        ET.SubElement(form_lem, f"{{{tei_ns}}}orth", attrib={"type": "transliteration"}).text = c["romanized"]
        ET.SubElement(form_lem, f"{{{tei_ns}}}orth", attrib={"type": "rasm_skeleton"}).text = c["variant_key"]

        for vform, vcnt in list((c.get("variant_forms") or {}).items())[:8]:
            fv = ET.SubElement(entry, f"{{{tei_ns}}}form", attrib={"type": "variant", "n": str(vcnt)})
            ET.SubElement(fv, f"{{{tei_ns}}}orth").text = vform

        if c.get("english_gloss"):
            m_used = str(c.get("ai_model_used") or c.get("model_used") or "lemonade")
            m_tier = str(c.get("ai_model_tier") or classify_ai_model_tier(m_used))
            sense = ET.SubElement(
                entry,
                f"{{{tei_ns}}}sense",
                attrib={
                    "cert": str(c.get("confidence") or "medium"),
                    "resp": "#human_verified" if c.get("human_verified") else "#ai_hypothesis",
                    "ana": f"#{m_tier}",
                },
            )
            ET.SubElement(sense, f"{{{tei_ns}}}def", attrib={"xml:lang": "en"}).text = c["english_gloss"]
            ET.SubElement(sense, f"{{{tei_ns}}}note", attrib={"type": "model_attribution"}).text = (
                f"model={m_used}; tier={m_tier}; human_verified={str(bool(c.get('human_verified'))).lower()}"
            )

        for sh in (c.get("syriac_hits") or [])[:2]:
            etym = ET.SubElement(entry, f"{{{tei_ns}}}etym", attrib={"type": "syriac_cognate"})
            ET.SubElement(etym, f"{{{tei_ns}}}mentioned", attrib={"xml:lang": "syc"}).text = sh["syriac"]
            ET.SubElement(etym, f"{{{tei_ns}}}gloss").text = f"{sh['romanized']} ({sh['match_type']})"

        for att in att_by_cid.get(cid, [])[:3]:
            cit = ET.SubElement(entry, f"{{{tei_ns}}}cit", attrib={"type": "example"})
            ET.SubElement(cit, f"{{{tei_ns}}}quote").text = (
                f"{att['context_before'][-60:]} {att['surface_form']} {att['context_after'][:60]}".strip()
            )
            ET.SubElement(cit, f"{{{tei_ns}}}bibl").text = (
                f"{att['doc_id']} (seq {att.get('seq_idx', att['passage_id'])})"
            )

    tei_path = out_dir / "lexicon.tei.xml"
    tei_path.write_text(_pretty_xml(tei), encoding="utf-8")

    # 6. OntoLex-Lemon JSON-LD (lexicon.ontolex.jsonld) — Linked Open Data!
    ontolex_entries = []
    for c in priority_clusters:
        cid = int(c["cluster_id"])
        entry_obj: dict[str, Any] = {
            "@id": f"urn:rediscover:{domain}:cluster:{cid}",
            "@type": "ontolex:LexicalEntry",
            "ontolex:canonicalForm": {
                "@type": "ontolex:Form",
                "ontolex:writtenRep": c["canonical_form"],
                "rediscover:romanized": c["romanized"],
                "rediscover:rasmKey": c["variant_key"],
            },
            "ontolex:otherForm": [
                {"@type": "ontolex:Form", "ontolex:writtenRep": vf, "frac:frequency": vc}
                for vf, vc in list((c.get("variant_forms") or {}).items())[:8]
            ],
            "rediscover:dictionaryStatus": c.get("dict_status") or "unchecked",
            "rediscover:attestationKind": c["attestation_kind"],
            "rediscover:documentCount": c["doc_count"],
            "frac:attestation": [
                {
                    "prov:wasDerivedFrom": att["doc_id"],
                    "rediscover:surfaceForm": att["surface_form"],
                    "rediscover:passageKey": f"{att['doc_id']}:{att.get('seq_idx', att['passage_id'])}",
                }
                for att in att_by_cid.get(cid, [])[:4]
            ],
        }
        if c.get("english_gloss"):
            m_used = str(c.get("ai_model_used") or c.get("model_used") or "lemonade")
            m_tier = str(c.get("ai_model_tier") or classify_ai_model_tier(m_used))
            entry_obj["ontolex:sense"] = {
                "@type": "ontolex:LexicalSense",
                "skos:definition": {"@value": c["english_gloss"], "@language": "en"},
                "rediscover:epistemicLayer": "human_verified" if c.get("human_verified") else "ai_hypothesis",
                "rediscover:humanVerified": bool(c.get("human_verified")),
                "prov:wasAttributedTo": m_used,
                "rediscover:modelTier": m_tier,
            }
        wd_hit = WIKIDATA_MATERIA_MEDICA_QIDS.get(c["canonical_form"])
        if wd_hit:
            entry_obj["skos:exactMatch"] = {
                "@id": f"http://www.wikidata.org/entity/{wd_hit[0]}",
                "rdfs:label": wd_hit[1],
            }
        ontolex_entries.append(entry_obj)

    ontolex_doc = {
        "@context": {
            "ontolex": "http://www.w3.org/ns/lemon/ontolex#",
            "lime": "http://www.w3.org/ns/lemon/lime#",
            "frac": "http://www.w3.org/ns/lemon/frac#",
            "skos": "http://www.w3.org/2004/02/skos/core#",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "prov": "http://www.w3.org/ns/prov#",
            "rediscover": "https://rediscover-project.org/ns#",
        },
        "@id": f"urn:rediscover:{domain}:lexicon:v{version}",
        "@type": "lime:Lexicon",
        "lime:language": DOMAIN_ISO_LANG.get(domain, "en"),
        "prov:generatedAtTime": generated_at,
        "lime:entry": ontolex_entries,
    }
    ontolex_path = out_dir / "lexicon.ontolex.jsonld"
    ontolex_path.write_text(json.dumps(ontolex_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # 7. Reproducibility Lockfile (corpus_lock.json) + Frictionless datapackage.json
    audit = audit_corpus_ocr_quality(store, domain=domain, max_sample_passages=10)
    dict_status_counts: dict[str, int] = {}
    ext_signal_counts: dict[str, int] = {}
    ai_model_counts: dict[str, int] = {}
    ai_tier_counts: dict[str, int] = {}
    tei_model_counts: dict[str, int] = {}
    for c in enriched_clusters:
        ds = c.get("dict_status") or "unchecked"
        dict_status_counts[ds] = dict_status_counts.get(ds, 0) + 1
        es = str(c.get("external_dict_signal") or "unchecked")
        if es != "unchecked":
            ext_signal_counts[es] = ext_signal_counts.get(es, 0) + 1
        am = str(c.get("ai_model_used") or "none")
        if am != "none":
            ai_model_counts[am] = ai_model_counts.get(am, 0) + 1
            at = str(c.get("ai_model_tier") or "none")
            ai_tier_counts[at] = ai_tier_counts.get(at, 0) + 1
    for c in priority_clusters:
        am = str(c.get("ai_model_used") or "none")
        if am != "none":
            tei_model_counts[am] = tei_model_counts.get(am, 0) + 1

    lockfile = {
        "schema_version": "1.1",
        "release_version": version,
        "generated_at": generated_at,
        "domain": domain,
        "license_code": "Apache-2.0",
        "license_data": data_license_spdx,
        "corpus_summary": stats,
        "dictionary_status_breakdown": dict_status_counts,
        "external_dict_signal_breakdown": ext_signal_counts,
        "ai_model_attribution_breakdown": {
            "all_exported_clusters": ai_model_counts,
            "by_model_tier": ai_tier_counts,
            "priority_tei_ontolex_entries": tei_model_counts,
        },
        "official_dictionaries": dict_index.stats() if dict_index else {"loaded": False},
        "syriac_etymon_index": syriac_index.stats() if syriac_index else {"loaded": False},
        "ocr_quality_audit_summary": {
            "total_passages_scanned": audit["total_passages_scanned"],
            "total_suspect_passages": audit["total_suspect_passages"],
            "suspect_document_count": audit["suspect_document_count"],
            "user_flagged_items": len(audit["user_flags"]),
            "top_suspect_documents": audit["suspect_documents"][:10],
        },
        "epistemic_provenance_policy": (
            "Primary manuscript witness strings, OpenITI URIs, PGP IDs, and IIIF bounding boxes are strictly "
            "separated from deterministic algorithmic fields (rasm, IDF/PMI, dictionary lookup) and AI hypotheses "
            "(all ai_* fields carry human_verified=false unless explicitly audited)."
        ),
    }
    lock_path = out_dir / "corpus_lock.json"
    lock_path.write_text(json.dumps(lockfile, ensure_ascii=False, indent=2), encoding="utf-8")

    datapackage = {
        "profile": "tabular-data-package",
        "name": f"rediscover-{domain.replace('_', '-')}",
        "title": f"Rediscover Historical Variant Lexicon & Transmission Dataset ({domain})",
        "version": version,
        "created": generated_at,
        "licenses": [{"name": data_license_spdx, "path": data_license_url}],
        "resources": [
            {"name": "clusters", "path": "clusters.csv", "format": "csv", "mediatype": "text/csv"},
            {"name": "documents", "path": "documents.csv", "format": "csv", "mediatype": "text/csv"},
            {"name": "attestations", "path": "attestations.csv", "format": "csv", "mediatype": "text/csv"},
            {"name": "syriac_cognates", "path": "syriac_cognates.csv", "format": "csv", "mediatype": "text/csv"},
            {"name": "explicit_synonyms", "path": "explicit_synonyms.csv", "format": "csv", "mediatype": "text/csv"},
            {"name": "tei_lex0", "path": "lexicon.tei.xml", "format": "xml", "mediatype": "application/xml"},
            {"name": "ontolex_lemon", "path": "lexicon.ontolex.jsonld", "format": "json", "mediatype": "application/ld+json"},
            {"name": "corpus_lock", "path": "corpus_lock.json", "format": "json", "mediatype": "application/json"},
        ],
    }
    dp_path = out_dir / "datapackage.json"
    dp_path.write_text(json.dumps(datapackage, ensure_ascii=False, indent=2), encoding="utf-8")

    # 8. JOHD / Zenodo-Ready DATA_CARD.md + CITATION.cff
    data_card = f"""# Rediscover Historical Variant Lexicon & Transmission Dataset (`{domain}`, v{version})

- **Generated:** {generated_at}
- **Data License:** {data_license_spdx} *(preserving upstream OpenITI, Princeton Geniza Project, First1KGreek, Digital Syriac Corpus, Wellcome Collection, DCS/GRETIL, and Wiktionary attributions)*
- **Code License:** Apache-2.0
- **FAIR Standards:** Frictionless Data Package (`datapackage.json`), TEI Lex-0 (`lexicon.tei.xml`), OntoLex-Lemon JSON-LD (`lexicon.ontolex.jsonld`), Reproducibility Lockfile (`corpus_lock.json`)

## 1. Corpus & Lexicon Overview
- **Documents:** {stats['documents']:,} ({stats['tokens']:,} tokens across {stats['passages']:,} passages)
- **Clean Multi-Document Variant Clusters:** {stats['clusters_clean']:,} ({stats['clusters_independent_clean']:,} independent, {stats['clusters_verbatim_reuse']:,} verbatim reuse)
- **Dictionary Cross-Check Breakdown:** `{json.dumps(dict_status_counts)}`
- **Online Dictionary Prescreen Breakdown:** `{json.dumps(ext_signal_counts)}` *(read-only external verification indicator: `exact_headword_hit` = verify possible local-dict FP, `fuzzy_or_proper_hit` = possible variant/proper noun, `zero_external_hits` = strong unknown candidate)*
- **Cross-Script Syriac Cognate Links Exported:** {len(syriac_rows):,}
- **AI Working Dossiers Included:** {stats['dossiers']:,} *(strictly tagged `human_verified: false`)*
- **AI Model Attribution (All Exported):** `{json.dumps(ai_model_counts)}`
- **AI Model Tier Breakdown:** `{json.dumps(ai_tier_counts)}` *(priority TEI/OntoLex entries: `{json.dumps(tei_model_counts)}`)*

## 2. Epistemic Provenance Policy & Methodological Caveats
Every exported record maintains a strict 3-layer firewall:
1. **Primary Witness Evidence:** Verbatim source forms, OpenITI URIs, Princeton Geniza Project IDs (strictly primary transcriptions, excluding modern translations), explicit authorial synonym statements (`explicit_synonyms.csv`), and IIIF/Kraken pixel bounding boxes (`attestations.csv`, `<cit>` in TEI Lex-0).
2. **Deterministic Computation:** Positional dotless *rasm* keys, IDF/PMI weights, Leiden communities, official dictionary + morphological lemmatizer lookup (`dict_status='unattested'` denotes *dictionary-unmatched candidates* awaiting human audit, not proof of non-existence in the historical language), and automated upstream OCR-noise scores (`corpus_lock.json`).
3. **AI Working Hypotheses:** All `ai_*` columns (`ai_english_gloss`, `ai_category`, `ai_confidence`) and `<sense resp="#ai_hypothesis">` elements represent model-assisted working hypotheses awaiting human philological verification unless `human_verified=true`.
4. **Chronological Caveat:** Document dates (`date_ah` / `date_ce`) generally reflect the **author's floruit or death date** (OpenITI / classical convention), *not* the physical copy date of surviving manuscripts; scribal *taṣḥīf* variants may originate in later copyist strata. Modern Linnaean binomials in glosses are conventional scholarly proposals, not invariant historical taxa.

## 3. Files Included
- `clusters.csv` — Full clean variant-cluster table (canonical form, Latin romanization, *rasm* key, variants, official dictionary status, Syriac cognates, AI hypotheses)
- `documents.csv` — Full document catalog with URIs, Hijri dates, canonical regions, and source datasets
- `attestations.csv` — Primary witness concordance contexts & pixel bboxes for priority clusters
- `syriac_cognates.csv` — Cross-Semitic Syriac consonant-skeleton cognate links
- `explicit_synonyms.csv` — {len(syn_items):,} verbatim primary-witness multilingual synonym statements ("called in Persian / Berber / Greek / Syriac / Romance...") anchored to chapter headings & passages
- `lexicon.tei.xml` — TEI Lex-0 XML export of top {len(priority_clusters)} priority/unattested clusters
- `lexicon.ontolex.jsonld` — OntoLex-Lemon Linked Open Data JSON-LD export (with Wikidata `skos:exactMatch` QIDs for canonical substances)
- `corpus_lock.json` — Immutable reproducibility & upstream OCR audit manifest
- `datapackage.json` — Frictionless Data Package descriptor
- `CITATION.cff` — Machine-readable citation metadata for Zenodo / GitHub DOI archiving
"""
    (out_dir / "DATA_CARD.md").write_text(data_card, encoding="utf-8")

    citation_cff = f"""cff-version: 1.2.0
message: "If you use this dataset or software, please cite it using the metadata below."
title: "Rediscover: Cross-Script Variant Lexicon and Transmission Network ({domain})"
authors:
  - alias: "Flokey82"
    website: "https://github.com/Flokey82/rediscover"
version: "{version}"
date-released: "{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
license: {data_license_spdx}
keywords:
  - computational-philology
  - digital-humanities
  - arabic-medicine
  - materia-medica
  - cairo-genizah
  - syriac
  - tei-lex-0
  - ontolex-lemon
"""
    (out_dir / "CITATION.cff").write_text(citation_cff, encoding="utf-8")

    return {
        "out_dir": str(out_dir.resolve()),
        "version": version,
        "clusters_exported": len(clusters),
        "tei_entries": len(priority_clusters),
        "syriac_cognates_exported": len(syriac_rows),
        "dict_status_breakdown": dict_status_counts,
        "external_dict_signal_breakdown": ext_signal_counts,
        "ai_model_breakdown": ai_model_counts,
        "ai_model_tier_breakdown": ai_tier_counts,
        "files": [
            "clusters.csv",
            "documents.csv",
            "attestations.csv",
            "syriac_cognates.csv",
            "explicit_synonyms.csv",
            "lexicon.tei.xml",
            "lexicon.ontolex.jsonld",
            "corpus_lock.json",
            "datapackage.json",
            "DATA_CARD.md",
            "CITATION.cff",
        ],
        "summary": f"Exported FAIR release v{version} ({len(clusters):,} clusters, {len(priority_clusters)} TEI/OntoLex entries) -> {out_dir}",
    }
