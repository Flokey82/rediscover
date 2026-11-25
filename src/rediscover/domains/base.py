from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from rediscover.core.models import DocumentRecord, PassageRecord


@runtime_checkable
class DomainPack(Protocol):
    """Pluggable language/subject adapter keeping the core engine domain-agnostic."""

    name: str

    def parse_file(
        self, path: Path, metadata: dict | None = None
    ) -> tuple[DocumentRecord, list[PassageRecord]]:
        """Parse a corpus file into a DocumentRecord and ordered PassageRecords."""
        ...

    def tokenize(self, text: str) -> list[tuple[str, int, int]]:
        """Return (surface_token, char_start, char_end) spans."""
        ...

    def normalize(self, token: str) -> str:
        """Canonical orthographic normalization (still preserving letter identity)."""
        ...

    def strip_definite_clitics(
        self, normalized_token: str, known_corpus_stems: set[str] | None = None
    ) -> str:
        """Strip safe clitics/articles before computing variant keys for unknown words."""
        ...

    def variant_key(self, normalized_token: str) -> str | None:
        """Return script-specific variant grouping key (e.g., Arabic rasm), or None if ineligible."""
        ...

    def is_known(self, normalized_token: str, reference_vocab: set[str]) -> bool:
        """Check whether token belongs to the reference vocabulary (handling morphology/clitics)."""
        ...

    def near_known_neighbor(
        self,
        normalized_token: str,
        variant_key: str,
        high_freq_vocab: set[str],
        high_freq_keys: dict[str, str],
    ) -> str | None:
        """Detect likely single-character typos/OCR errors close to high-frequency known words."""
        ...

    def context_tokens(self, text: str) -> set[str]:
        """Extract normalized content tokens from a context window for reuse similarity."""
        ...

    def romanize(self, token: str) -> str:
        """Return a readable Latin-script transliteration for non-Latin scripts."""
        ...
