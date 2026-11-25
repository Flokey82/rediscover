"""Plain-English Semantic & Cross-Lingual Search across premodern Arabic/Genizah passages & dossiers.

Combines:
  1. Direct matches across cached English dossiers & transliterations (instant)
  2. Bilingual English -> Classical Arabic medical/botanical/culinary concept expansion
     (instant built-in thesaurus + optional fast Lemonade Arabic query-term expansion)
  3. SQLite FTS5 candidate passage retrieval across all 32,000+ passages
  4. Optional cross-lingual reranking via Lemonade's `bge-reranker-v2-m3-GGUF` (English <-> Arabic!)
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from rediscover.core.llm.client import LLMRouter
from rediscover.core.store import RediscoverStore

# Fast zero-latency English -> Classical Arabic medical, botanical & culinary concept map
EN_TO_AR_CONCEPTS: dict[str, list[str]] = {
    "eye": ["العين", "الرمد", "كحل", "شياف", "البصر", "الجفن"],
    "cataract": ["الماء", "البياض", "العين", "كحل", "شياف"],
    "cataracts": ["الماء", "البياض", "العين", "كحل", "شياف"],
    "cough": ["السعال", "الصدر", "الرية", "الرئة", "الربو"],
    "asthma": ["الربو", "النفس", "الصدر", "السعال"],
    "stomach": ["المعدة", "المعده", "الهضم", "القيء", "الغثيان"],
    "digestion": ["الهضم", "المعدة", "الامعاء", "جوارش"],
    "liver": ["الكبد", "اليرقان", "الاستسقاء"],
    "spleen": ["الطحال", "السوداء"],
    "headache": ["الصداع", "الشقيقة", "الدماغ", "الراس"],
    "epilepsy": ["الصرع", "الدماغ", "السرسام"],
    "melancholia": ["الماليخوليا", "السوداء", "الدماغ"],
    "fever": ["الحمى", "الحميات", "الغب", "الربع"],
    "scorpion": ["العقرب", "لسع", "السموم", "الترياق"],
    "snake": ["الافاعي", "الافعى", "نهش", "الترياق", "السموم"],
    "poison": ["السموم", "السم", "الترياق", "بادزهر"],
    "hair": ["الشعر", "الثعلب", "الصلع", "الخضاب"],
    "alopecia": ["الثعلب", "الشعر", "تمرط"],
    "skin": ["الجرب", "الحكة", "البهاق", "البرص", "القروح"],
    "wound": ["القروح", "الجراح", "مرهم", "ضماد"],
    "kidney": ["الكلى", "الحصى", "المثانة", "البول"],
    "bladder": ["المثانة", "الحصى", "البول"],
    "gout": ["النقرس", "المفاصل", "النسا"],
    "joint": ["المفاصل", "النقرس", "عرق النسا"],
    "honey": ["العسل", "شراب", "سكنجبين"],
    "vinegar": ["الخل", "سكنجبين", "سكباج"],
    "spice": ["توابل", "ابازير", "فلفل", "دارصيني", "زعفران", "زنجبيل"],
    "soup": ["مرق", "حساء", "طبيخ", "شعير"],
    "broth": ["مرق", "مرقة", "حساء", "طبيخ"],
    "sauce": ["مري", "كامخ", "صباغ", "خل"],
    "sweet": ["حلوى", "فالوذج", "خبيص", "سكر", "عسل"],
    "bread": ["خبز", "دقيق", "حنطة", "شعير"],
    "wine": ["شراب", "خمر", "نبيذ", "طلاء"],
    "oil": ["دهن", "زيت", "ادهان"],
    "ointment": ["مرهم", "قيروطي", "ضماد", "طلاء"],
    "syrup": ["شراب", "سكنجبين", "جلاب", "رب"],
    "electuary": ["معجون", "ايارج", "ترياق", "جوارش"],
    "pill": ["حب", "حبوب", "قرص", "اقراص"],
    "wormwood": ["افسنتين", "افسنتيون"],
    "chamomile": ["بابونج", "اقحوان"],
    "scammony": ["سقمونيا"],
    "myrobalan": ["اهليلج", "هليلج", "املج", "بليلج"],
    "aloe": ["صبر", "سقطري"],
    "frankincense": ["كندر", "لبان"],
    "myrrh": ["مر"],
    "saffron": ["زعفران"],
    "ginger": ["زنجبيل"],
    "pepper": ["فلفل"],
    "cinnamon": ["دارصيني", "قرفة"],
    "opium": ["افيون", "خشخاش"],
    "rose": ["ورد", "جلاب", "دهن الورد"],
    "violet": ["بنفسج"],
    "garlic": ["ثوم"],
    "onion": ["بصل"],
    "cumin": ["كمون", "شونيز"],
    "mint": ["نعنع", "فوذنج"],
}


def _expand_english_to_arabic(
    query: str,
    router: LLMRouter | None = None,
    use_llm_expansion: bool = True,
) -> list[str]:
    """Expand an English query into Classical Arabic search keywords."""
    q_low = query.lower()
    ar_terms: list[str] = []
    seen: set[str] = set()

    # 1. Instant local medical/culinary dictionary expansion
    words = re.findall(r"[a-z]+", q_low)
    for w in words:
        for cand in (w, w.rstrip("s")):
            for ar in EN_TO_AR_CONCEPTS.get(cand, []):
                if ar not in seen:
                    seen.add(ar)
                    ar_terms.append(ar)

    # 2. If few local matches and Lemonade is available, ask fast pinned model for 5 Classical Arabic terms
    if use_llm_expansion and router is not None and len(ar_terms) < 3:
        try:
            prompt = (
                f"Give 5 concise Classical Arabic (premodern medical/culinary) single-word search terms "
                f"(no diacritics, separated by spaces, Arabic script only) for the English concept: '{query}'."
            )
            txt, _ = router.chat_text(
                system_prompt="Return ONLY 4 to 6 unvocalized Classical Arabic search words separated by spaces.",
                user_prompt=prompt,
                temperature=0.05,
                max_tokens=60,
                disable_thinking=True,
                stream=True,
            )
            for tok in re.findall(r"[\u0621-\u064A]{3,}", txt):
                if tok not in seen:
                    seen.add(tok)
                    ar_terms.append(tok)
        except Exception:
            pass

    return ar_terms[:10]


def _rerank_with_lemonade(
    query: str,
    documents: list[str],
    router: LLMRouter,
    model: str = "bge-reranker-v2-m3-GGUF",
) -> list[float] | None:
    """Optional cross-lingual English<->Arabic reranking via Lemonade's bge-reranker-v2-m3-GGUF."""
    if not documents:
        return []
    try:
        r = httpx.post(
            f"{router.lemonade_url}/reranking",
            headers=router._lemonade_headers(),
            json={"model": model, "query": query, "documents": documents},
            timeout=25.0,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        results = data.get("results") or []
        scores = [0.0] * len(documents)
        for item in results:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(scores):
                scores[idx] = float(item.get("relevance_score", 0.0))
        return scores
    except Exception:
        return None


def semantic_search_corpus(
    store: RediscoverStore,
    query: str,
    domain: str = "arabic_premodern",
    router: LLMRouter | None = None,
    limit: int = 20,
    use_reranker: bool = True,
) -> dict[str, Any]:
    """Search clusters (dossiers) and full Arabic/Genizah passages using a plain-English query."""
    q_clean = query.strip()
    is_arabic_query = bool(re.search(r"[\u0600-\u06FF\u0590-\u05FF]", q_clean))

    # 1. Matching Clusters (dossiers + romanizations + glosses)
    words = [w for w in re.findall(r"[A-Za-z0-9\u0600-\u06FF]{3,}", q_clean) if w.lower() not in {"the", "for", "and", "with", "from"}]
    cluster_hits: list[dict[str, Any]] = []
    seen_cids: set[int] = set()
    for term in ([q_clean] + words[:4]):
        for c in store.top_clusters(domain=domain, limit=10, search=term):
            cid = int(c["cluster_id"])
            if cid not in seen_cids:
                seen_cids.add(cid)
                cluster_hits.append(c)

    # 2. Expand English -> Classical Arabic search terms and pull FTS5 candidate passages
    if is_arabic_query:
        ar_terms = [q_clean]
    else:
        ar_terms = _expand_english_to_arabic(q_clean, router=router, use_llm_expansion=True)

    candidates: list[dict[str, Any]] = []
    seen_pids: set[int] = set()
    per_term_lim = max(6, min(20, 45 // max(1, len(ar_terms))))
    for ar in ar_terms:
        try:
            for hit in store.search_passages(ar, domain=domain, limit=per_term_lim):
                pid = int(hit["passage_id"])
                if pid not in seen_pids:
                    seen_pids.add(pid)
                    hit["matched_concept"] = ar
                    candidates.append(hit)
        except Exception:
            continue

    # 3. Cross-lingual rerank via bge-reranker-v2-m3-GGUF (when available & non-empty)
    reranked = False
    if use_reranker and router is not None and len(candidates) > 1:
        plain_snips = [re.sub(r"</?mark>", "", c["snippet"]) for c in candidates[:30]]
        scores = _rerank_with_lemonade(q_clean, plain_snips, router=router)
        if scores and any(s > 0 for s in scores):
            reranked = True
            for c, sc in zip(candidates[:30], scores):
                c["relevance_score"] = round(sc, 4)
            candidates = sorted(
                candidates[:30],
                key=lambda x: -float(x.get("relevance_score", 0.0)),
            )

    return {
        "query": q_clean,
        "domain": domain,
        "expanded_arabic_terms": ar_terms,
        "reranked_with_bge": reranked,
        "matching_clusters": cluster_hits[:12],
        "passages": candidates[:limit],
    }
