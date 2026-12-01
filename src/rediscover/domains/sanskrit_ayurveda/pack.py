"""SanskritAyurvedaPack implementing DomainPack for Sanskrit Ayurveda, Nighantus & Rasasastra."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord
from rediscover.domains.arabic_premodern.rasm import levenshtein_is_one
from rediscover.domains.sanskrit_ayurveda.normalizer import (
    SANSKRIT_STOPWORDS,
    SANSKRIT_WORD_RE,
    is_known_sanskrit,
    normalize_sanskrit,
    parse_sanskrit_conllu_file,
    to_sanskrit_phonetic_key,
)


class SanskritAyurvedaPack:
    name: str = "sanskrit_ayurveda"

    def __init__(self, min_key_len: int = 4) -> None:
        self.min_key_len = min_key_len
        self._hf_by_prefix: dict[tuple[int, str], list[str]] = defaultdict(list)
        self._indexed_hf_id: int = -1

    def parse_file(
        self, path: Path, metadata: dict[str, Any] | None = None
    ) -> tuple[DocumentRecord, list[PassageRecord]]:
        return parse_sanskrit_conllu_file(path, metadata=metadata)

    def tokenize(self, text: str) -> list[tuple[str, int, int]]:
        return [(m.group(0), m.start(), m.end()) for m in SANSKRIT_WORD_RE.finditer(text)]

    def normalize(self, token: str) -> str:
        return normalize_sanskrit(token)

    def strip_definite_clitics(
        self, normalized_token: str, known_corpus_stems: set[str] | None = None
    ) -> str:
        return normalized_token

    def variant_key(self, normalized_token: str) -> str | None:
        return to_sanskrit_phonetic_key(normalized_token, min_len=self.min_key_len)

    def is_known(self, normalized_token: str, reference_vocab: set[str]) -> bool:
        return is_known_sanskrit(normalized_token, reference_vocab)

    def near_known_neighbor(
        self,
        normalized_token: str,
        variant_key: str,
        high_freq_vocab: set[str],
        high_freq_keys: dict[str, str],
    ) -> str | None:
        if variant_key in high_freq_keys:
            return f"key:{high_freq_keys[variant_key]}"
        if not high_freq_vocab or len(normalized_token) < 5:
            return None
        if id(high_freq_vocab) != self._indexed_hf_id:
            self._hf_by_prefix.clear()
            for w in high_freq_vocab:
                if len(w) >= 4:
                    self._hf_by_prefix[(len(w), w[0])].append(w)
            self._indexed_hf_id = id(high_freq_vocab)

        lw = len(normalized_token)
        first = normalized_token[0]
        for tl in (lw - 1, lw, lw + 1):
            for cand in self._hf_by_prefix.get((tl, first), ()):
                if levenshtein_is_one(normalized_token, cand):
                    return f"edit1:{cand}"
        return None

    def context_tokens(self, text: str) -> set[str]:
        toks: set[str] = set()
        for m in SANSKRIT_WORD_RE.finditer(text):
            norm = normalize_sanskrit(m.group(0))
            if len(norm) >= 4 and norm not in SANSKRIT_STOPWORDS:
                toks.add(norm)
        return toks

    def romanize(self, token: str) -> str:
        return token
