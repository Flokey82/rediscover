"""ArabicPremodernPack implementation of the DomainPack protocol."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord
from rediscover.domains.arabic_premodern.openiti import parse_openiti_file
from rediscover.domains.arabic_premodern.rasm import (
    ARABIC_STOPWORDS,
    ARABIC_WORD_RE,
    detect_fused_known_words,
    is_known_arabic,
    levenshtein_is_one,
    normalize_arabic,
    romanize_arabic,
    strip_safe_clitics,
    to_rasm,
)


class ArabicPremodernPack:
    name: str = "arabic_premodern"

    def __init__(self, min_rasm_len: int = 4, positional_rasm: bool = True) -> None:
        self.min_rasm_len = min_rasm_len
        self.positional_rasm = positional_rasm
        self._hf_by_prefix: dict[tuple[int, str], list[str]] = defaultdict(list)
        self._hf_by_suffix: dict[tuple[int, str], list[str]] = defaultdict(list)
        self._indexed_hf_id: int = -1

    def parse_file(
        self, path: Path, metadata: dict[str, Any] | None = None
    ) -> tuple[DocumentRecord, list[PassageRecord]]:
        return parse_openiti_file(path, metadata=metadata)

    def tokenize(self, text: str) -> list[tuple[str, int, int]]:
        return [(m.group(0), m.start(), m.end()) for m in ARABIC_WORD_RE.finditer(text)]

    def normalize(self, token: str) -> str:
        return normalize_arabic(token)

    def strip_definite_clitics(
        self, normalized_token: str, known_corpus_stems: set[str] | None = None
    ) -> str:
        return strip_safe_clitics(normalized_token, known_corpus_stems=known_corpus_stems)

    def variant_key(self, normalized_token: str) -> str | None:
        return to_rasm(
            normalized_token,
            positional=self.positional_rasm,
            min_len=self.min_rasm_len,
        )

    def is_known(self, normalized_token: str, reference_vocab: set[str]) -> bool:
        return is_known_arabic(normalized_token, reference_vocab)

    def _ensure_hf_index(self, high_freq_vocab: set[str]) -> None:
        if id(high_freq_vocab) == self._indexed_hf_id:
            return
        self._hf_by_prefix.clear()
        self._hf_by_suffix.clear()
        for w in high_freq_vocab:
            lw = len(w)
            if lw < 3:
                continue
            self._hf_by_prefix[(lw, w[0])].append(w)
            self._hf_by_suffix[(lw, w[-1])].append(w)
        self._indexed_hf_id = id(high_freq_vocab)

    def near_known_neighbor(
        self,
        normalized_token: str,
        variant_key: str,
        high_freq_vocab: set[str],
        high_freq_keys: dict[str, str],
    ) -> str | None:
        """Check whether an unknown candidate is a missing-space merge, rasm collision, or edit-1 typo."""
        # 0. Missing-space OCR/edition merge of two known words (e.g. قديكون -> قد+يكون)
        fused = detect_fused_known_words(normalized_token, high_freq_vocab)
        if fused:
            return f"split:{fused}"

        # 1. O(1) dotless rasm collision with a high-frequency known word (likely tashif/typo of common word)
        if variant_key in high_freq_keys:
            return f"rasm:{high_freq_keys[variant_key]}"

        # 2. Fast bucketed Levenshtein-1 check against high-frequency known words
        if not high_freq_vocab or len(normalized_token) < 4:
            return None
        self._ensure_hf_index(high_freq_vocab)
        lw = len(normalized_token)
        first, last = normalized_token[0], normalized_token[-1]

        candidates: set[str] = set()
        for target_len in (lw - 1, lw, lw + 1):
            candidates.update(self._hf_by_prefix.get((target_len, first), ()))
            candidates.update(self._hf_by_suffix.get((target_len, last), ()))

        for cand in candidates:
            if levenshtein_is_one(normalized_token, cand):
                return f"edit1:{cand}"
        return None

    def context_tokens(self, text: str) -> set[str]:
        tokens: set[str] = set()
        for m in ARABIC_WORD_RE.finditer(text):
            norm = normalize_arabic(m.group(0))
            if len(norm) >= 3 and norm not in ARABIC_STOPWORDS:
                tokens.add(strip_safe_clitics(norm))
        return tokens

    def romanize(self, token: str) -> str:
        return romanize_arabic(token)
