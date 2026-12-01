"""Structured Pharmacology & Dietetics Extraction (Dosage Forms x Target Organs/Ailments Matrix)."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from rediscover.core.store import RediscoverStore

DOSAGE_FORMS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("Electuary / Paste (Maʿjūn)", "معجون", re.compile(r"(?:معجون|المعاجين|معاجين|جوارش|ايارج|ترياق|لعوق)")),
    ("Syrup / Potion (Sharāb)", "شراب", re.compile(r"(?:شراب|الاشربة|اشربة|سكنجبين|جلاب|ربوب|مطبوخ)")),
    ("Eye Salve / Collyrium (Kuḥl / Shiyāf)", "كحل", re.compile(r"(?:كحل|اكحال|شياف|اشياف|ذرور|برود)")),
    ("Ointment / Plaster (Marham / Qīrūṭī)", "مرهم", re.compile(r"(?:مرهم|مراهم|ضماد|ضمادات|قيروطي|لطوخ|طلاء|دياخيلون)")),
    ("Poultice / Compress (Naṭūl / Kimād)", "نطول", re.compile(r"(?:نطول|نطولات|كماد|كمادات|تكميد)")),
    ("Pill / Pastille (Ḥabb / Qurṣ)", "حب", re.compile(r"(?:حبوب|اقراص|قرص|بندقة|بنادق|حب\s)")),
    ("Powder / Snuff (Safūf / Saʿūṭ)", "سفوف", re.compile(r"(?:سفوف|سفوفات|سعوط|عطوس|عطوسات|نشوق|سنون)")),
    ("Medicated Oil (Duhn)", "دهن", re.compile(r"(?:دهن|ادهان|ادهن|زيت)")),
    ("Bloodletting, Cupping & Leeching (Faṣd / Ḥijāma / ʿAlaq)", "فصد", re.compile(r"(?:الفصد|بالفصد|بفصد|يفصد|فصد\s|فصادة|الحجامة|بالحجامة|حجامة|يحجم|إرسال\s+العلق|ارسال\s+العلق|يرسل\s+العلق|يطرح\s+العلق|وضع\s+العلق|بالعلق(?=\s|[،.,؛:]|$))")),
    ("Culinary Dish / Broth (Ṭabīkh / Maraq)", "طبيخ", re.compile(r"(?:طبيخ|مرق|مرقة|شواء|حساء|ثريد|سكباج|زيرباج|هريسة|فالوذج|خبيص)")),
    ("Distillation / Calcination (Taqṭīr / Taklīs)", "تقطير", re.compile(r"(?:تقطير|يقطر|انبيق|قرعة|تكليس|يكلس|تصعيد|يصعد|تشميع|حل|عقد|اكسير)")),
    ("Ink, Dye, Pigment & Alloy (Ṣibāgh / Midād / Sabk)", "صباغ", re.compile(r"(?:مداد|حبر|صباغ|يصبغ|ليقة|سبك|يسبك|فولاذ|زجاج|مينا|طلاء الذهب|تذهيب|ورق|كاغد)")),
)

AILMENT_SYSTEMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Eye / Ophthalmic", re.compile(r"(?:العين|الرمد|البياض|الظفرة|الماء النازل|البصر|الجفن|دمعة|العشا)")),
    ("Respiratory / Chest", re.compile(r"(?:السعال|الربو|الصدر|الرئة|الريه|قصبة|النفس|البحة|السل|ذات الجنب)")),
    ("Stomach & Digestion", re.compile(r"(?:المعدة|المعده|الهضم|الاسهال|القولنج|المغص|القيء|الغثيان|الامعاء|الطحال)")),
    ("Liver & Humors", re.compile(r"(?:الكبد|اليرقان|الاستسقاء|الصفراء|السوداء|البلغم|الاخلاط|المزاج)")),
    ("Head & Neurological", re.compile(r"(?:الصداع|الشقيقة|الصرع|الفالج|اللقوة|الدوار|السرسام|الماليخوليا|الدماغ|الرعشة)")),
    ("Skin, Hair & Wounds", re.compile(r"(?:الجرب|الحكة|البهاق|البرص|القروح|الجراح|الاورام|الورم|الثعلب|الشعر|الصلع)")),
    ("Kidney & Urinary", re.compile(r"(?:الكلى|الكلي|المثانة|المثانه|الحصى|الحصاة|البول|تقطير البول)")),
    ("Fevers & Infections", re.compile(r"(?:الحمى|الحميات|الغب|الربع|الوباء|الطاعون|العفونة)")),
    ("Poisons & Bites", re.compile(r"(?:السموم|السم|الافاعي|العقرب|نهش|لسع|الكلب الكلب|ترياق)")),
    ("Joints & Gout", re.compile(r"(?:المفاصل|النقرس|عرق النسا|الظهر|الركبة|الفخذ)")),
    ("Alchemy, Metals & Stones", re.compile(r"(?:الذهب|الفضة|النحاس|الحديد|الرصاص|الزئبق|الكبريت|الزاج|النوشادر|البورق|الفولاذ|الاحجار|الجواهر)")),
    ("Inks, Dyes, Textiles & Crafts", re.compile(r"(?:المداد|الحبر|الصباغ|النيلي|الارجوان|الزنجفر|اللازورد|الزنجار|العفص|القرطاس|الورق|الصابون|الجلد|الدباغة)")),
)


def compute_pharmacology_matrix(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    source_type: str | None = None,
    discipline: str | None = None,
    max_passages: int = 12_000,
) -> dict[str, Any]:
    """Compute Procedural Form x Target Purpose/Material co-occurrence matrix + top rare clusters."""
    conn = store.conn
    wh = ["d.domain = ?"]
    prms: list[Any] = [domain]
    if source_type:
        wh.append("d.source_type = ?")
        prms.append(source_type)
    if discipline:
        wh.append("d.discipline = ?")
        prms.append(discipline)
    prms.append(max_passages)
    rows = conn.execute(
        f"""
        SELECT p.passage_id, p.doc_id, p.raw_text
        FROM passages p
        JOIN documents d ON d.doc_id = p.doc_id
        WHERE {' AND '.join(wh)}
        LIMIT ?
        """,
        prms,
    ).fetchall()

    form_names = [f[0] for f in DOSAGE_FORMS]
    ailment_names = [a[0] for a in AILMENT_SYSTEMS]

    cell_counts: dict[tuple[str, str], int] = Counter()
    form_totals: Counter[str] = Counter()
    ailment_totals: Counter[str] = Counter()
    ailment_passages: dict[str, list[int]] = defaultdict(list)

    for r in rows:
        txt = r["raw_text"]
        matched_forms = [fname for fname, _, pat in DOSAGE_FORMS if pat.search(txt)]
        matched_ailments = [aname for aname, pat in AILMENT_SYSTEMS if pat.search(txt)]
        for fn in matched_forms:
            form_totals[fn] += 1
        for an in matched_ailments:
            ailment_totals[an] += 1
            if len(ailment_passages[an]) < 150:
                ailment_passages[an].append(int(r["passage_id"]))
        for fn in matched_forms:
            for an in matched_ailments:
                cell_counts[(fn, an)] += 1

    # Surface top rare clusters associated with each organ/ailment system!
    top_terms_by_ailment: dict[str, list[dict[str, Any]]] = {}
    for an in ailment_names:
        pids = ailment_passages.get(an, [])
        if not pids:
            top_terms_by_ailment[an] = []
            continue
        placeholders = ",".join("?" for _ in pids)
        crows = conn.execute(
            f"""
            SELECT c.cluster_id, c.canonical_form, c.variant_key, c.doc_count, c.dict_status,
                   d.english_gloss, d.transliteration, d.category, COUNT(*) AS hits
            FROM occurrences o
            JOIN clusters c ON c.cluster_id = o.cluster_id
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE o.passage_id IN ({placeholders})
              AND c.domain = ? AND c.near_known_flag = 0
            GROUP BY c.cluster_id
            ORDER BY hits DESC, c.doc_count DESC
            LIMIT 8
            """,
            [*pids, domain],
        ).fetchall()
        top_terms_by_ailment[an] = [
            {
                "cluster_id": int(cr["cluster_id"]),
                "canonical_form": cr["canonical_form"],
                "romanized": cr["transliteration"] or store._romanize_for_domain(domain, cr["canonical_form"]),
                "english_gloss": cr["english_gloss"] or "",
                "dict_status": cr["dict_status"] or "unchecked",
                "hits": int(cr["hits"]),
                "doc_count": int(cr["doc_count"]),
            }
            for cr in crows
        ]

    cells = []
    max_val = 1
    for fn in form_names:
        for an in ailment_names:
            val = int(cell_counts.get((fn, an), 0))
            if val > max_val:
                max_val = val
            cells.append({"form": fn, "ailment": an, "count": val})

    return {
        "domain": domain,
        "source_type": source_type or "all",
        "passages_analyzed": len(rows),
        "forms": [{"name": fn, "count": int(form_totals[fn])} for fn in form_names],
        "ailments": [{"name": an, "count": int(ailment_totals[an])} for an in ailment_names],
        "max_cell": max_val,
        "cells": cells,
        "top_terms_by_ailment": top_terms_by_ailment,
    }
