"""Ground-Truth Constrained Lacuna & Torn-Edge Restoration Engine.

Recovers missing characters/words at torn manuscript edges strictly from HUMAN-TRANSCRIBED
primary-source corpora (NEVER indexing OCR predictions or LLM-restored text, preventing any
feedback-loop contamination):
  - Cairo Genizah scholarly transcriptions (`data/corpora/pgp/pgp-text-main.zip` + `documents.csv`)
  - Rediscover human-edited primary corpora in `data/rediscover.db` (excluding OCR/predicted docs)

Combines:
  1. Exact visible character constraints at the tear (`prefix[?]suffix`)
  2. Physical character-width budget (`min_missing_chars .. max_missing_chars`)
  3. Region + Timeframe (±120y) + Genre weighting over real attested n-grams (left-2, left-1, right-1, right-2)
  4. Recto ↔ Verso cross-context matching (e.g. intact verso address matching torn recto name)
  5. Strict abstention when no high-quality attested completion exists
"""

from __future__ import annotations

import csv
import math
import re
import sqlite3
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Tokenizers for Hebrew/Judaeo-Arabic, Arabic, Greek, and Latin scripts (excluding Arabic punctuation U+060C/U+061B/U+061F)
_SCRIPT_TOKEN_RE = re.compile(
    r"[\u0590-\u05FF]+|[\u0621-\u064A\u0671-\u06D3]+|[\u0370-\u03FF\u1F00-\u1FFF]+|[A-Za-zÀ-ÖØ-öø-ÿ]+"
)
_LACUNA_MARKER_RE = re.compile(r"\[\?+\]|\[\.{2,}\]|\[\s*\]|□|\uFFFD")
_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_HEB_DIACRITICS_RE = re.compile(r"[\u0591-\u05C7]")
_PGP_YEAR_RE = re.compile(r"\b(8\d{2}|9\d{2}|1[0-5]\d{2})\b")
# Editorial structural labels in PGP transcriptions (NOT manuscript text)
_PGP_EDITORIAL_LINE_RE = re.compile(
    r"(?im)^\s*(recto|verso|address|margin|right margin|left margin|top margin|bottom margin|"
    r"column\s*\w*|side\s*\w*|folio\s*\w*|page\s*\w*|fragment\s*\w*|upside down|"
    r"perpendicular|diagonal|between the lines|above the line|below the line)\b.*$"
)
# Bare clitic / article prefixes that match thousands of unrelated nouns (must require strong context)
_CLITIC_PREFIXES = {"ال", "وال", "بال", "لل", "فال", "كال", "אל", "ואל", "באל", "לאל", "מן", "פי"}


def normalize_token_for_lacuna(tok: str, script: str = "auto") -> str:
    """Light script-preserving normalization (strips vowel marks/tatweel, keeps exact letters)."""
    s = (tok or "").strip()
    if not s:
        return ""
    s = _AR_DIACRITICS_RE.sub("", s)
    s = _HEB_DIACRITICS_RE.sub("", s)
    # Normalize Hebrew final forms for matching while preserving original display forms separately
    if script == "latin" or (s and s[0].isascii()):
        s = s.lower()
    return s


def _canonical_hebrew_finals(s: str) -> str:
    return s.translate(str.maketrans("ךםןףץ", "כמנפצ"))


def _match_key(tok: str) -> str:
    return _canonical_hebrew_finals(normalize_token_for_lacuna(tok))


def _detect_script_from_text(text: str) -> str:
    counts = {
        "hebrew": len(re.findall(r"[\u05D0-\u05EA]", text)),
        "arabic": len(re.findall(r"[\u0621-\u064A]", text)),
        "greek": len(re.findall(r"[\u0370-\u03FF\u1F00-\u1FFF]", text)),
        "latin": len(re.findall(r"[A-Za-z]", text)),
    }
    best = max(counts, key=counts.get)  # type: ignore[arg-type]
    return best if counts[best] > 0 else "arabic"


def _parse_pgp_year(raw: str) -> int | None:
    m = _PGP_YEAR_RE.search(raw or "")
    return int(m.group(1)) if m else None


@dataclass
class GroundTruthDoc:
    doc_id: str
    corpus: str
    script: str
    region: str = ""
    date_ce: int | None = None
    genre: str = ""
    title: str = ""
    tokens: list[str] = field(default_factory=list)


class GroundTruthLacunaIndex:
    """In-memory ground-truth-only n-gram & lexicon index for constrained torn-edge restoration.

    Strictly indexes ONLY human-transcribed primary texts (never OCR output or previous guesses).
    Supports leave-one-document-out (`exclude_doc_id`) for leakage-free evaluation!
    """

    def __init__(self) -> None:
        self.docs: dict[str, GroundTruthDoc] = {}
        # By script -> word -> list of (doc_id, token_idx)
        self.word_postings: dict[str, dict[str, list[tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
        # By script -> (prev_word_key, next_word_key) -> Counter[word_display]
        self.surround_counts: dict[str, dict[tuple[str, str], Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        # By script -> prev_word_key -> Counter[word_display]
        self.left_bigram: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        # By script -> next_word_key -> Counter[word_display]
        self.right_bigram: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        # By script -> (prev2_key, prev1_key) -> Counter[word_display]
        self.left_trigram: dict[str, dict[tuple[str, str], Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        # By script -> (next1_key, next2_key) -> Counter[word_display]
        self.right_trigram: dict[str, dict[tuple[str, str], Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        # By script -> 2-char prefix -> set of attested words (for fast prefix filtering)
        self.prefix2_vocab: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        # By script -> 2-char suffix -> set of attested words (for fast suffix filtering)
        self.suffix2_vocab: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        # By script -> word_freq
        self.word_freq: dict[str, Counter[str]] = defaultdict(Counter)
        self._loaded_sources: set[str] = set()

    def add_ground_truth_doc(self, doc: GroundTruthDoc) -> None:
        if not doc.tokens or doc.doc_id in self.docs:
            return
        self.docs[doc.doc_id] = doc
        sc = doc.script
        toks = doc.tokens
        keys = [_match_key(t) for t in toks]
        n = len(toks)
        wp = self.word_postings[sc]
        lb = self.left_bigram[sc]
        rb = self.right_bigram[sc]
        lt = self.left_trigram[sc]
        rt = self.right_trigram[sc]
        sur = self.surround_counts[sc]
        p2 = self.prefix2_vocab[sc]
        s2 = self.suffix2_vocab[sc]
        wf = self.word_freq[sc]

        for i, tok in enumerate(toks):
            k = keys[i]
            if len(k) < 1:
                continue
            wf[tok] += 1
            if len(wp[k]) < 400:
                wp[k].append((doc.doc_id, i))
            if len(k) >= 2:
                p2[k[:2]].add(tok)
                s2[k[-2:]].add(tok)
            if i >= 1 and keys[i - 1]:
                lb[keys[i - 1]][tok] += 1
            if i + 1 < n and keys[i + 1]:
                rb[keys[i + 1]][tok] += 1
            if i >= 1 and i + 1 < n and keys[i - 1] and keys[i + 1]:
                sur[(keys[i - 1], keys[i + 1])][tok] += 1
            if i >= 2 and keys[i - 2] and keys[i - 1]:
                lt[(keys[i - 2], keys[i - 1])][tok] += 1
            if i + 2 < n and keys[i + 1] and keys[i + 2]:
                rt[(keys[i + 1], keys[i + 2])][tok] += 1

    def load_pgp_transcriptions(
        self,
        pgp_dir: Path | str = Path("data/corpora/pgp"),
        max_docs: int = 6500,
    ) -> dict[str, int]:
        """Load strictly HUMAN-TRANSCRIBED Cairo Genizah documents from local PGP dump."""
        pdir = Path(pgp_dir)
        key = f"pgp:{pdir.resolve()}"
        if key in self._loaded_sources:
            return {"docs_added": 0, "cached": 1}
        csv_path = pdir / "documents.csv"
        zip_path = pdir / "pgp-text-main.zip"
        if not csv_path.exists() or not zip_path.exists():
            return {"docs_added": 0, "missing": 1}

        meta_by_pid: dict[str, dict[str, str]] = {}
        with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for r in csv.DictReader(fh):
                pid = str(r.get("pgpid") or "").strip()
                if pid:
                    meta_by_pid[pid] = r

        added = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in zf.namelist():
                if added >= max_docs:
                    break
                if not name.endswith(".txt") or "transcription" not in name.lower():
                    continue
                m = re.search(r"PGPID(\d+)_", name)
                if not m:
                    continue
                pid = m.group(1)
                doc_id = f"pgp:{pid}"
                if doc_id in self.docs:
                    continue
                try:
                    raw = zf.read(name).decode("utf-8", errors="replace")
                except Exception:
                    continue
                # Strip editorial headers (Recto/Verso/Address/Margin) and bracketed lacunae
                # so we ONLY index genuinely visible transcribed manuscript words!
                clean = _PGP_EDITORIAL_LINE_RE.sub(" ", raw)
                clean = re.sub(r"\[[^\]]*\]", " ", clean)
                script = _detect_script_from_text(clean[:1500])
                raw_toks = [normalize_token_for_lacuna(t, script=script) for t in _SCRIPT_TOKEN_RE.findall(clean)]
                # Keep only tokens matching the manuscript's primary script (filters stray English editor notes)
                if script == "hebrew":
                    toks = [t for t in raw_toks if t and any("\u0590" <= ch <= "\u05FF" for ch in t)]
                elif script == "arabic":
                    toks = [t for t in raw_toks if t and any("\u0600" <= ch <= "\u06FF" for ch in t)]
                else:
                    toks = [t for t in raw_toks if len(t) >= 1]
                if len(toks) < 6:
                    continue
                row = meta_by_pid.get(pid, {})
                date_ce = _parse_pgp_year(
                    (row.get("doc_date_standard") or "") + " " + (row.get("inferred_date_standard") or "")
                )
                reg_parts = [
                    (row.get(k) or "").strip()
                    for k in ("region", "origin", "location")
                    if (row.get(k) or "").strip()
                ]
                region = ", ".join(dict.fromkeys(reg_parts)) or "Egypt"
                genre = (row.get("type") or "").strip()
                shelf = (row.get("shelfmark") or f"PGP #{pid}").strip()
                self.add_ground_truth_doc(
                    GroundTruthDoc(
                        doc_id=doc_id,
                        corpus="pgp_genizah",
                        script=script,
                        region=region,
                        date_ce=date_ce,
                        genre=genre,
                        title=f"{shelf} (PGP #{pid})",
                        tokens=toks,
                    )
                )
                added += 1

        self._loaded_sources.add(key)
        return {"docs_added": added, "total_docs": len(self.docs)}

    def load_rediscover_ground_truth(
        self,
        db_path: Path | str = Path("data/rediscover.db"),
        domain: str = "arabic_premodern",
        max_docs: int = 200,
    ) -> dict[str, int]:
        """Load strictly non-OCR human-edited manuscripts from `data/rediscover.db`."""
        p = Path(db_path)
        key = f"db:{p.resolve()}:{domain}"
        if key in self._loaded_sources or not p.exists():
            return {"docs_added": 0}

        script_map = {
            "arabic_premodern": "arabic",
            "greek_ancient": "greek",
            "latin_medieval": "latin",
            "sanskrit_ayurveda": "latin",
        }
        script = script_map.get(domain, "arabic")
        conn = sqlite3.connect(str(p))
        conn.row_factory = sqlite3.Row
        added = 0
        try:
            docs = conn.execute(
                """
                SELECT doc_id, title, author, date_ah, date_ce, region, genre, source_type
                FROM documents
                WHERE domain = ? AND LOWER(COALESCE(source_type, '')) NOT LIKE '%ocr%'
                LIMIT ?
                """,
                (domain, max_docs),
            ).fetchall()
            for d in docs:
                did = str(d["doc_id"])
                if did in self.docs:
                    continue
                passages = conn.execute(
                    "SELECT raw_text FROM passages WHERE doc_id = ? ORDER BY seq_idx ASC LIMIT 250",
                    (did,),
                ).fetchall()
                joined = " ".join(str(r["raw_text"] or "") for r in passages)
                toks = [normalize_token_for_lacuna(t, script=script) for t in _SCRIPT_TOKEN_RE.findall(joined)]
                toks = [t for t in toks if len(t) >= 1]
                if len(toks) < 10:
                    continue
                date_ce = int(d["date_ce"]) if d["date_ce"] is not None else None
                if date_ce is None and d["date_ah"] is not None:
                    dah = int(d["date_ah"])
                    date_ce = int(round(622 + dah * 0.97)) if (domain == "arabic_premodern" and 1 <= dah <= 1400) else dah
                self.add_ground_truth_doc(
                    GroundTruthDoc(
                        doc_id=did,
                        corpus=f"rediscover:{domain}",
                        script=script,
                        region=str(d["region"] or ""),
                        date_ce=date_ce,
                        genre=str(d["genre"] or d["source_type"] or ""),
                        title=str(d["title"] or did),
                        tokens=toks[:12000],
                    )
                )
                added += 1
        finally:
            conn.close()
        self._loaded_sources.add(key)
        return {"docs_added": added, "total_docs": len(self.docs)}

    def restore_lacuna(
        self,
        *,
        left_context: str = "",
        visible_prefix: str = "",
        visible_suffix: str = "",
        right_context: str = "",
        script: str = "auto",
        region: str = "",
        date_ce: int | None = None,
        genre: str = "",
        verso_text: str = "",
        min_missing_chars: int = 1,
        max_missing_chars: int = 10,
        top_k: int = 5,
        exclude_doc_id: str | None = None,
        min_confidence: float = 0.25,
    ) -> dict[str, Any]:
        """Predict ranked, strictly attested restorations for a single torn-edge lacuna.

        Never generates unattested hallucinations: every candidate is backed by real human-transcribed
        occurrences in `self.docs` (excluding `exclude_doc_id` if provided).
        """
        sample_blob = f"{left_context} {visible_prefix} {visible_suffix} {right_context}"
        sc = _detect_script_from_text(sample_blob) if script in {"auto", ""} else script.lower()

        left_toks = [_match_key(t) for t in _SCRIPT_TOKEN_RE.findall(left_context)]
        right_toks = [_match_key(t) for t in _SCRIPT_TOKEN_RE.findall(right_context)]
        pref_norm = _match_key(visible_prefix)
        suf_norm = _match_key(visible_suffix)
        verso_keys = {_match_key(t) for t in _SCRIPT_TOKEN_RE.findall(verso_text)} if verso_text else set()

        l1 = left_toks[-1] if len(left_toks) >= 1 else ""
        l2 = left_toks[-2] if len(left_toks) >= 2 else ""
        r1 = right_toks[0] if len(right_toks) >= 1 else ""
        r2 = right_toks[1] if len(right_toks) >= 2 else ""

        min_len = len(pref_norm) + len(suf_norm) + max(0, int(min_missing_chars))
        max_len = len(pref_norm) + len(suf_norm) + max(min_missing_chars, int(max_missing_chars))

        def _fits_physical_constraints(word: str) -> bool:
            k = _match_key(word)
            if not (min_len <= len(k) <= max_len):
                return False
            if pref_norm and not k.startswith(pref_norm):
                return False
            if suf_norm and not k.endswith(suf_norm):
                return False
            return True

        # Gather candidate pool strictly from real attested n-grams + prefix/suffix vocab.
        # If `exclude_doc_id` is given (leave-one-document-out evaluation), compute that document's
        # exact n-gram counts so we subtract them cleanly — ZERO self-leakage!
        ex_sur: Counter[str] = Counter()
        ex_lt: Counter[str] = Counter()
        ex_rt: Counter[str] = Counter()
        ex_lb: Counter[str] = Counter()
        ex_rb: Counter[str] = Counter()
        ex_wf: Counter[str] = Counter()
        if exclude_doc_id and exclude_doc_id in self.docs:
            ex_doc = self.docs[exclude_doc_id]
            etoks = ex_doc.tokens
            ekeys = [_match_key(t) for t in etoks]
            en = len(etoks)
            for i, tok in enumerate(etoks):
                ex_wf[tok] += 1
                if l1 and r1 and i >= 1 and i + 1 < en and ekeys[i - 1] == l1 and ekeys[i + 1] == r1:
                    ex_sur[tok] += 1
                if l2 and l1 and i >= 2 and ekeys[i - 2] == l2 and ekeys[i - 1] == l1:
                    ex_lt[tok] += 1
                if r1 and r2 and i + 2 < en and ekeys[i + 1] == r1 and ekeys[i + 2] == r2:
                    ex_rt[tok] += 1
                if l1 and i >= 1 and ekeys[i - 1] == l1:
                    ex_lb[tok] += 1
                if r1 and i + 1 < en and ekeys[i + 1] == r1:
                    ex_rb[tok] += 1

        cand_scores: dict[str, float] = defaultdict(float)
        cand_signals: dict[str, set[str]] = defaultdict(set)
        cand_context_hits: dict[str, int] = defaultdict(int)
        cand_strong_ctx: dict[str, int] = defaultdict(int)

        def _score_counter(
            ctr: Counter[str],
            ex_ctr: Counter[str],
            weight: float,
            sig_name: str,
            cap: int = 200,
            is_strong: bool = False,
        ) -> None:
            total_ctx = max(1, sum(ctr.values()) - sum(ex_ctr.values()))
            for word, raw_cnt in ctr.most_common(cap):
                cnt = raw_cnt - ex_ctr.get(word, 0)
                if cnt <= 0 or not _fits_physical_constraints(word):
                    continue
                wf = max(1, self.word_freq[sc][word] - ex_wf.get(word, 0))
                # Blend log-frequency with conditional specificity (PMI-like dampening of generic filler words)
                cond_prob = cnt / total_ctx
                specificity = cnt / (wf ** 0.25)
                cand_scores[word] += weight * (0.65 * math.log1p(cnt) + 0.35 * math.log1p(specificity) + 1.4 * cond_prob)
                cand_signals[word].add(sig_name)
                cand_context_hits[word] += cnt
                if is_strong:
                    cand_strong_ctx[word] += cnt

        # 1. Highest-precision: surrounding (l1, _, r1) & trigrams (l2, l1, _) / (_, r1, r2)
        if l1 and r1:
            _score_counter(self.surround_counts[sc].get((l1, r1), Counter()), ex_sur, 8.0, "surround_exact", cap=260, is_strong=True)
        if l2 and l1:
            _score_counter(self.left_trigram[sc].get((l2, l1), Counter()), ex_lt, 5.6, "left_trigram", cap=260, is_strong=True)
        if r1 and r2:
            _score_counter(self.right_trigram[sc].get((r1, r2), Counter()), ex_rt, 5.2, "right_trigram", cap=260, is_strong=True)
        if l1:
            _score_counter(self.left_bigram[sc].get(l1, Counter()), ex_lb, 2.7, "left_bigram", cap=500)
        if r1:
            _score_counter(self.right_bigram[sc].get(r1, Counter()), ex_rb, 2.4, "right_bigram", cap=500)

        # 2. If visible prefix/suffix exists (>= 2 chars), also inspect attested lexicon matches directly!
        pref_informative = bool(pref_norm and (len(pref_norm) >= 3 or pref_norm not in _CLITIC_PREFIXES))
        suf_informative = len(suf_norm) >= 2
        if len(pref_norm) >= 2:
            pw = 1.15 if pref_informative else 0.35
            for word in self.prefix2_vocab[sc].get(pref_norm[:2], ()):
                freq = self.word_freq[sc][word] - ex_wf.get(word, 0)
                if freq > 0 and _fits_physical_constraints(word):
                    cand_scores[word] += pw * math.log1p(freq)
                    cand_signals[word].add("prefix_attested")
        if len(suf_norm) >= 2:
            for word in self.suffix2_vocab[sc].get(suf_norm[-2:], ()):
                freq = self.word_freq[sc][word] - ex_wf.get(word, 0)
                if freq > 0 and _fits_physical_constraints(word):
                    cand_scores[word] += 1.05 * math.log1p(freq)
                    cand_signals[word].add("suffix_attested")

        # 3. Evaluate top candidate words with exact document-level provenance (excluding held-out doc!)
        #    and boost same-region, same-timeframe (±120y), same-genre, and recto<->verso matches!
        reg_low = (region or "").strip().lower()
        gen_low = (genre or "").strip().lower()
        wp = self.word_postings[sc]

        shortlist = sorted(cand_scores.items(), key=lambda x: -x[1])[:45]
        evaluated: list[dict[str, Any]] = []

        for word, base_sc in shortlist:
            k = _match_key(word)
            postings = wp.get(k, [])
            valid_docs: set[str] = set()
            same_region_docs: set[str] = set()
            same_era_docs: set[str] = set()
            same_genre_docs: set[str] = set()
            same_region_ctx_matches = 0
            citations: list[dict[str, Any]] = []

            for did, pos in postings:
                if exclude_doc_id and did == exclude_doc_id:
                    continue
                doc = self.docs.get(did)
                if not doc:
                    continue
                valid_docs.add(did)
                reg_ok = bool(reg_low and doc.region and (reg_low in doc.region.lower() or doc.region.lower() in reg_low))
                era_ok = bool(date_ce is not None and doc.date_ce is not None and abs(doc.date_ce - date_ce) <= 120)
                gen_ok = bool(gen_low and doc.genre and (gen_low in doc.genre.lower() or doc.genre.lower() in gen_low))
                if reg_ok:
                    same_region_docs.add(did)
                if era_ok:
                    same_era_docs.add(did)
                if gen_ok:
                    same_genre_docs.add(did)

                dtoks = doc.tokens
                ctx_hit = False
                if l1 and pos >= 1 and _match_key(dtoks[pos - 1]) == l1:
                    ctx_hit = True
                if r1 and pos + 1 < len(dtoks) and _match_key(dtoks[pos + 1]) == r1:
                    ctx_hit = True
                if ctx_hit:
                    if reg_ok:
                        same_region_ctx_matches += 1
                    if len(citations) < 3:
                        s0 = max(0, pos - 4)
                        s1 = min(len(dtoks), pos + 5)
                        citations.append(
                            {
                                "doc_id": did,
                                "title": doc.title,
                                "region": doc.region,
                                "date_ce": doc.date_ce,
                                "genre": doc.genre,
                                "snippet": " ".join(dtoks[s0:s1]),
                            }
                        )

            total_non_ex_freq = self.word_freq[sc][word] - ex_wf.get(word, 0)
            if total_non_ex_freq <= 0:
                continue

            exact_ctx_matches = cand_context_hits.get(word, 0)
            strong_ctx_matches = cand_strong_ctx.get(word, 0)
            if exact_ctx_matches == 0 and not (pref_norm or suf_norm):
                continue

            # Grounded score: exact subtracted n-gram score + regional, temporal, genre & recto-verso multipliers
            score = base_sc + 0.65 * math.log1p(same_region_ctx_matches)
            meta_mult = 1.0
            if same_region_docs:
                meta_mult += 0.25 * min(1.0, len(same_region_docs) / 3.0)
            if same_era_docs:
                meta_mult += 0.20 * min(1.0, len(same_era_docs) / 3.0)
            if same_genre_docs:
                meta_mult += 0.18 * min(1.0, len(same_genre_docs) / 3.0)
            verso_hit = k in verso_keys
            if verso_hit:
                meta_mult += 1.15
                cand_signals[word].add("recto_verso_match")
            score *= meta_mult

            # Ensure at least one citation even for prefix/suffix-only attestations
            if not citations:
                for did, pos in postings:
                    if exclude_doc_id and did == exclude_doc_id:
                        continue
                    doc = self.docs.get(did)
                    if not doc:
                        continue
                    s0 = max(0, pos - 4)
                    s1 = min(len(doc.tokens), pos + 5)
                    citations.append(
                        {
                            "doc_id": did,
                            "title": doc.title,
                            "region": doc.region,
                            "date_ce": doc.date_ce,
                            "genre": doc.genre,
                            "snippet": " ".join(doc.tokens[s0:s1]),
                        }
                    )
                    if len(citations) >= 2:
                        break

            # Compute exact missing character span restored
            restored_span = word[len(visible_prefix) : (len(word) - len(visible_suffix) if visible_suffix else len(word))]
            evaluated.append(
                {
                    "completed_word": word,
                    "restored_span": restored_span,
                    "raw_score": round(score, 3),
                    "exact_context_hits": exact_ctx_matches,
                    "strong_context_hits": strong_ctx_matches,
                    "attested_docs": max(len(valid_docs), 1),
                    "same_region_docs": len(same_region_docs),
                    "same_era_docs": len(same_era_docs),
                    "same_genre_docs": len(same_genre_docs),
                    "verso_match": verso_hit,
                    "signals": sorted(cand_signals[word]),
                    "citations": citations,
                }
            )

        if not evaluated:
            return {
                "status": "unconstrained",
                "script": sc,
                "constraints": {
                    "visible_prefix": visible_prefix,
                    "visible_suffix": visible_suffix,
                    "char_budget": [min_missing_chars, max_missing_chars],
                    "region": region,
                    "date_ce": date_ce,
                    "genre": genre,
                },
                "candidates": [],
                "note": "No ground-truth attested completions match the visible edge letters, character budget, and context.",
            }

        evaluated.sort(key=lambda x: (-x["raw_score"], -x["strong_context_hits"], -x["exact_context_hits"], -x["attested_docs"]))
        top_raw = evaluated[0]["raw_score"]
        margin = (top_raw - evaluated[1]["raw_score"]) if len(evaluated) >= 2 else top_raw
        # Softmax with sharp temperature (0.50) so clear winners stand out cleanly from ambiguous ties
        sum_exp = sum(math.exp(max(-12.0, min(10.0, (e["raw_score"] - top_raw) * 0.50))) for e in evaluated[:10])

        final_cands: list[dict[str, Any]] = []
        has_edge_clue = pref_informative or suf_informative
        for idx_c, e in enumerate(evaluated[:top_k]):
            rel_prob = math.exp(max(-12.0, min(10.0, (e["raw_score"] - top_raw) * 0.50))) / max(1e-6, sum_exp)
            has_surround = "surround_exact" in e["signals"]
            ev_strength = min(
                1.0,
                (0.45 if has_surround else (0.32 if e["strong_context_hits"] >= 1 else 0.0))
                + min(0.28, e["exact_context_hits"] * 0.06)
                + (0.24 if has_edge_clue else (0.08 if (pref_norm or suf_norm) else 0.0))
                + (0.38 if e["verso_match"] else 0.0)
                + min(0.15, math.log1p(e["attested_docs"]) * 0.04),
            )
            conf = round(max(0.05, min(0.98, 0.62 * rel_prob + 0.38 * ev_strength)), 2)
            if conf < min_confidence:
                continue
            # Strictly calibrated HIGH tier ("only high-quality guesses"):
            # Requires overwhelming dominance over runner-up AND either exact surrounding/trigram attestation
            # or recto<->verso cross-confirmation with visible edge letters.
            is_high = (
                idx_c == 0
                and rel_prob >= 0.78
                and margin >= 3.5
                and conf >= 0.80
                and (
                    (has_surround and (e["strong_context_hits"] >= 2 or has_edge_clue))
                    or (e["strong_context_hits"] >= 3 and has_edge_clue)
                    or (e["verso_match"] and has_edge_clue and margin >= 4.0)
                )
            )
            tier = "high" if is_high else "medium"
            final_cands.append({**e, "confidence": conf, "tier": tier})

        return {
            "status": "restored" if final_cands else "unconstrained",
            "script": sc,
            "constraints": {
                "visible_prefix": visible_prefix,
                "visible_suffix": visible_suffix,
                "char_budget": [min_missing_chars, max_missing_chars],
                "region": region,
                "date_ce": date_ce,
                "genre": genre,
            },
            "candidates": final_cands,
            "ground_truth_docs_indexed": len(self.docs),
        }

    def restore_text_lacunae(
        self,
        text: str,
        *,
        script: str = "auto",
        region: str = "",
        date_ce: int | None = None,
        genre: str = "",
        verso_text: str = "",
        top_k: int = 4,
        max_lacunae: int = 20,
        exclude_doc_id: str | None = None,
    ) -> dict[str, Any]:
        """Scan a folio transcription containing `[?]` / `[...]` markers and restore each torn edge."""
        sc = _detect_script_from_text(text) if script in {"auto", ""} else script.lower()
        # Tokenize keeping [?] markers glued to adjacent visible partial letters
        raw_tokens = re.findall(
            r"(?:[\u0590-\u05FF\u0600-\u06FF\u0370-\u03FF\u1F00-\u1FFF A-Za-zÀ-ÖØ-öø-ÿ]*?(?:\[\?+\]|\[\.{2,}\]|□)[\u0590-\u05FF\u0600-\u06FF\u0370-\u03FF\u1F00-\u1FFF A-Za-zÀ-ÖØ-öø-ÿ]*)|\S+",
            text or "",
        )
        # Simpler, rock-solid whitespace-token scan preserving glued prefixes/suffixes like `אלמ[?]` or `[?]לום`
        ws_tokens = (text or "").split()
        results: list[dict[str, Any]] = []
        for idx, tok in enumerate(ws_tokens):
            if len(results) >= max_lacunae:
                break
            m = _LACUNA_MARKER_RE.search(tok)
            if not m:
                continue
            vis_pref = re.sub(r"[^\u0590-\u05FF\u0600-\u06FF\u0370-\u03FF\u1F00-\u1FFFA-Za-z]", "", tok[: m.start()])
            vis_suf = re.sub(r"[^\u0590-\u05FF\u0600-\u06FF\u0370-\u03FF\u1F00-\u1FFFA-Za-z]", "", tok[m.end() :])
            left_words = [t for t in ws_tokens[max(0, idx - 3) : idx] if not _LACUNA_MARKER_RE.search(t)]
            right_words = [t for t in ws_tokens[idx + 1 : min(len(ws_tokens), idx + 4)] if not _LACUNA_MARKER_RE.search(t)]
            if not left_words and not right_words and len(vis_pref) + len(vis_suf) < 2:
                continue
            res = self.restore_lacuna(
                left_context=" ".join(left_words[-2:]),
                visible_prefix=vis_pref,
                visible_suffix=vis_suf,
                right_context=" ".join(right_words[:2]),
                script=sc,
                region=region,
                date_ce=date_ce,
                genre=genre,
                verso_text=verso_text,
                min_missing_chars=1,
                max_missing_chars=8 if (vis_pref or vis_suf) else 10,
                top_k=top_k,
                exclude_doc_id=exclude_doc_id,
            )
            results.append(
                {
                    "token_index": idx,
                    "original_token": tok,
                    "left_context": " ".join(left_words[-2:]),
                    "right_context": " ".join(right_words[:2]),
                    "visible_prefix": vis_pref,
                    "visible_suffix": vis_suf,
                    **res,
                }
            )
        restored_cnt = sum(1 for r in results if r["status"] == "restored")
        high_cnt = sum(1 for r in results if r["candidates"] and r["candidates"][0].get("tier") == "high")
        return {
            "script": sc,
            "lacunae_found": len(results),
            "lacunae_restored": restored_cnt,
            "high_confidence_count": high_cnt,
            "ground_truth_docs_indexed": len(self.docs),
            "items": results,
        }


_GLOBAL_LACUNA_INDEX: GroundTruthLacunaIndex | None = None


def get_ground_truth_lacuna_index(data_root: Path | str = Path("data")) -> GroundTruthLacunaIndex:
    """Lazy-load and cache the ground-truth-only lacuna index (PGP Genizah + non-OCR Rediscover corpora)."""
    global _GLOBAL_LACUNA_INDEX
    if _GLOBAL_LACUNA_INDEX is None:
        droot = Path(data_root)
        idx = GroundTruthLacunaIndex()
        idx.load_pgp_transcriptions(droot / "corpora" / "pgp")
        for dom in ("arabic_premodern", "greek_ancient", "latin_medieval"):
            idx.load_rediscover_ground_truth(droot / "rediscover.db", domain=dom, max_docs=120)
        _GLOBAL_LACUNA_INDEX = idx
    return _GLOBAL_LACUNA_INDEX
