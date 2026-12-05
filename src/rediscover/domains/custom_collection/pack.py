"""Generic CustomCollectionPack implementing DomainPack for Bring-Your-Own-Source-Material.

Supports any language/script profile (`multilingual_unicode`, `english_historical`,
`latin`, `greek`, `arabic`, `sanskrit`) and any source format (`.txt`, `.md`, `.csv`,
`.tsv`, `.json`, `.jsonl`, `.xml`/TEI, `.ocr.json`).
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord
from rediscover.core.network import build_networks as _build_networks
from rediscover.core.pipeline import load_reference_vocab, run_pipeline
from rediscover.core.store import RediscoverStore
from rediscover.domains.arabic_premodern.rasm import levenshtein_is_one, romanize_arabic
from rediscover.domains.custom_collection.config import (
    CollectionConfig,
    load_collection_config,
    sanitize_domain_slug,
    save_collection_config,
)
from rediscover.domains.custom_collection.parsers import discover_source_files, parse_source_file
from rediscover.domains.greek_ancient.normalizer import romanize_greek

# General-purpose multilingual prose function words (intentionally domain-neutral — no medical or craft terms!)
MULTILINGUAL_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        # English function & general prose words
        "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his", "from",
        "they", "say", "her", "she", "will", "one", "all", "would", "there", "their", "what",
        "out", "about", "who", "get", "which", "when", "make", "can", "like", "time", "just",
        "him", "know", "take", "into", "year", "your", "good", "some", "could", "them", "see",
        "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also",
        "back", "after", "use", "two", "how", "our", "work", "first", "well", "way", "even",
        "new", "want", "because", "any", "these", "give", "day", "most", "may", "must", "shall",
        "should", "upon", "unto", "thereof", "wherein", "whereof", "hereby", "therein", "through",
        "without", "within", "between", "under", "above", "before", "being", "been", "were", "was",
        "are", "had", "has", "does", "did", "done", "made", "such", "same", "more", "much",
        "very", "each", "both", "many", "still", "while", "where", "until", "till", "though",
        "every", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twelve",
        "forty", "hundred", "half", "third", "second", "fourth", "place", "placed", "put", "set",
        "bring", "keep", "find", "found", "call", "called", "name", "named", "known", "used",
        "often", "always", "never", "either", "neither", "hence", "thus", "therefore", "however",
        "certain", "several", "various", "great", "small", "large", "long", "short", "high", "low",
        "days", "night", "morning", "evening", "hour", "hours", "month", "years", "before", "after",
        "shall", "must", "should", "against", "among", "around", "during", "toward", "towards",
        # German / French / Italian / Spanish common function words
        "der", "die", "das", "und", "den", "von", "mit", "ist", "ein", "eine", "einer", "nicht",
        "auf", "dem", "des", "sich", "als", "auch", "aus", "bei", "nach", "oder", "sind", "wird",
        "les", "des", "une", "pour", "dans", "par", "sur", "avec", "plus", "sont", "mais", "qui",
        "que", "aux", "ces", "tout", "comme", "elle", "nous", "vous", "leur", "sans", "sous",
        "della", "delle", "degli", "nella", "con", "per", "che", "non", "sono", "come", "anche",
        "los", "las", "del", "por", "para", "con", "una", "como", "pero", "sobre", "entre",
    }
)

UNICODE_WORD_RE = re.compile(r"[^\W\d_]{2,}(?:['\-][^\W\d_]+)*", re.UNICODE)
_DOUBLE_CHAR_RE = re.compile(r"(.)\1+")


def _strip_diacritics_latin(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _universal_normalize(token: str) -> str:
    w = unicodedata.normalize("NFKC", token or "").lower().strip("'-")
    w = w.replace("ſ", "s").replace("æ", "ae").replace("œ", "oe")
    return w


def _universal_variant_key(normalized_token: str, min_len: int = 4) -> str | None:
    w = _universal_normalize(normalized_token)
    if len(w) < min_len:
        return None
    # Preserve non-Latin scripts cleanly while folding Latin diacritics & historical spelling drift
    if any("\u0600" <= ch <= "\u06FF" for ch in w):
        from rediscover.domains.arabic_premodern.rasm import to_rasm

        return to_rasm(w, min_len=min_len)
    if any("\u0370" <= ch <= "\u03FF" or "\u1F00" <= ch <= "\u1FFF" for ch in w):
        from rediscover.domains.greek_ancient.normalizer import to_iotacism_key

        return to_iotacism_key(w, min_len=min_len)

    folded = _strip_diacritics_latin(w)
    if all("a" <= ch <= "z" or ch in "'-" for ch in folded):
        folded = folded.replace("ph", "f").replace("ck", "k").replace("qu", "kw").replace("y", "i").replace("v", "u")
        folded = _DOUBLE_CHAR_RE.sub(r"\1", folded)
    if len(folded) < max(3, min_len - 1):
        return None
    return folded


def _build_delegate(language_profile: str, min_key_len: int = 4) -> Any | None:
    lp = (language_profile or "multilingual_unicode").strip().lower()
    if lp == "arabic":
        from rediscover.domains.arabic_premodern.pack import ArabicPremodernPack

        return ArabicPremodernPack(min_rasm_len=min_key_len)
    if lp == "greek":
        from rediscover.domains.greek_ancient.pack import GreekAncientPack

        return GreekAncientPack(min_key_len=min_key_len)
    if lp == "latin":
        from rediscover.domains.latin_medieval.pack import LatinMedievalPack

        return LatinMedievalPack(min_key_len=min_key_len)
    if lp == "sanskrit":
        from rediscover.domains.sanskrit_ayurveda.pack import SanskritAyurvedaPack

        return SanskritAyurvedaPack(min_key_len=min_key_len)
    if lp == "english_historical":
        from rediscover.domains.historical_technical.pack import HistoricalTechnicalPack

        return HistoricalTechnicalPack(min_key_len=min_key_len)
    return None


class CustomCollectionPack:
    """DomainPack for arbitrary user-supplied historical or modern text collections."""

    def __init__(
        self,
        domain: str = "custom_collection",
        language_profile: str = "multilingual_unicode",
        source_type: str = "custom",
        default_genre: str = "",
        min_key_len: int = 4,
        extra_stopwords: set[str] | list[str] | None = None,
    ) -> None:
        self.name: str = sanitize_domain_slug(domain)
        self.language_profile = (language_profile or "multilingual_unicode").strip().lower()
        self.source_type = source_type or "custom"
        self.default_genre = default_genre or ""
        self.min_key_len = max(3, int(min_key_len))
        self._delegate = _build_delegate(self.language_profile, min_key_len=self.min_key_len)
        self._stopwords = set(MULTILINGUAL_FUNCTION_WORDS) | {
            _universal_normalize(w) for w in (extra_stopwords or []) if w
        }
        self._hf_by_prefix: dict[tuple[int, str], list[str]] = defaultdict(list)
        self._indexed_hf_id: int = -1

    def parse_file(
        self, path: Path, metadata: dict[str, Any] | None = None
    ) -> tuple[DocumentRecord, list[PassageRecord]]:
        return parse_source_file(
            path,
            metadata=metadata,
            domain=self.name,
            source_type=self.source_type,
            default_genre=self.default_genre,
        )

    def tokenize(self, text: str) -> list[tuple[str, int, int]]:
        if self._delegate is not None:
            return self._delegate.tokenize(text)
        return [(m.group(0), m.start(), m.end()) for m in UNICODE_WORD_RE.finditer(text)]

    def normalize(self, token: str) -> str:
        if self._delegate is not None:
            return self._delegate.normalize(token)
        return _universal_normalize(token)

    def strip_definite_clitics(
        self, normalized_token: str, known_corpus_stems: set[str] | None = None
    ) -> str:
        if self._delegate is not None:
            return self._delegate.strip_definite_clitics(normalized_token, known_corpus_stems)
        return normalized_token

    def variant_key(self, normalized_token: str) -> str | None:
        if self._delegate is not None:
            return self._delegate.variant_key(normalized_token)
        return _universal_variant_key(normalized_token, min_len=self.min_key_len)

    def is_known(self, normalized_token: str, reference_vocab: set[str]) -> bool:
        if normalized_token in self._stopwords:
            return True
        if self._delegate is not None:
            return self._delegate.is_known(normalized_token, reference_vocab)
        if not normalized_token or len(normalized_token) < 3:
            return True
        if normalized_token in reference_vocab:
            return True
        # Light plural/suffix check for European prose stopwords
        for suf in ("s", "es", "ed", "ing", "ly"):
            if len(normalized_token) > len(suf) + 3 and normalized_token.endswith(suf):
                stem = normalized_token[: -len(suf)]
                if stem in self._stopwords or stem in reference_vocab:
                    return True
        return False

    def near_known_neighbor(
        self,
        normalized_token: str,
        variant_key: str,
        high_freq_vocab: set[str],
        high_freq_keys: dict[str, str],
    ) -> str | None:
        if self._delegate is not None:
            return self._delegate.near_known_neighbor(normalized_token, variant_key, high_freq_vocab, high_freq_keys)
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
        if self._delegate is not None:
            return self._delegate.context_tokens(text)
        toks: set[str] = set()
        for surf, _, _ in self.tokenize(text):
            norm = self.normalize(surf)
            if len(norm) >= 4 and norm not in self._stopwords:
                toks.add(norm)
        return toks

    def romanize(self, token: str) -> str:
        if self._delegate is not None:
            return self._delegate.romanize(token)
        if any("\u0600" <= ch <= "\u06FF" for ch in token):
            return romanize_arabic(token)
        if any("\u0370" <= ch <= "\u03FF" or "\u1F00" <= ch <= "\u1FFF" for ch in token):
            return romanize_greek(token)
        return token


def ingest_custom_collection(
    source_path: Path,
    store: RediscoverStore,
    *,
    config: CollectionConfig | None = None,
    domain: str | None = None,
    title: str | None = None,
    language_profile: str | None = None,
    default_lens: str | None = None,
    default_discipline: str | None = None,
    min_docs: int | None = None,
    reset_domain: bool = True,
    build_networks: bool = True,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Ingest a folder or single file of arbitrary source material into Rediscover and build its graphs."""
    if not source_path.exists():
        raise FileNotFoundError(f"Source path not found: {source_path}")

    folder_cfg = load_collection_config(source_path, data_root=data_root)
    base_cfg = config or folder_cfg or CollectionConfig(
        domain=domain or source_path.stem,
        title=title or source_path.stem.replace("_", " ").replace("-", " ").title(),
    )
    # Apply explicit overrides cleanly
    if domain:
        base_cfg.domain = sanitize_domain_slug(domain)
    if title:
        base_cfg.title = title
    if language_profile:
        base_cfg.language_profile = language_profile
    if default_lens:
        base_cfg.default_lens = default_lens
    if default_discipline is not None:
        base_cfg.default_discipline = default_discipline
    if min_docs is not None:
        base_cfg.min_docs = max(1, int(min_docs))

    files = discover_source_files(source_path)
    if not files:
        raise ValueError(f"No supported source files found under {source_path}")

    # Auto-adjust min_docs to 1 if only a single document is provided so single-text exploration still works!
    eff_min_docs = base_cfg.min_docs
    if len(files) == 1 and eff_min_docs > 1:
        eff_min_docs = 1

    vocab_paths = [Path(vp) for vp in base_cfg.reference_vocabs if vp]
    ref_vocab, hf_vocab = load_reference_vocab(vocab_paths) if vocab_paths else (set(), set())
    ref_vocab = set(ref_vocab) | set(MULTILINGUAL_FUNCTION_WORDS) | {w.lower() for w in base_cfg.extra_stopwords}
    hf_vocab = set(hf_vocab) | set(MULTILINGUAL_FUNCTION_WORDS)

    pack = CustomCollectionPack(
        domain=base_cfg.domain,
        language_profile=base_cfg.language_profile,
        source_type=base_cfg.source_type,
        default_genre=base_cfg.default_discipline,
        min_key_len=base_cfg.min_key_len,
        extra_stopwords=base_cfg.extra_stopwords,
    )

    stats = run_pipeline(
        pack=pack,
        store=store,
        corpus_files=files,
        metadata_by_filename=base_cfg.documents,
        reference_vocab=ref_vocab,
        high_freq_vocab=hf_vocab,
        min_docs=eff_min_docs,
        reset_domain=reset_domain,
    )

    net_stats: dict[str, Any] = {}
    if build_networks:
        try:
            net_stats = _build_networks(store, domain=base_cfg.domain)
        except Exception as exc:
            net_stats = {"warning": str(exc)}

    cfg_path = save_collection_config(base_cfg, data_root=data_root)
    return {
        "domain": base_cfg.domain,
        "title": base_cfg.title,
        "language_profile": base_cfg.language_profile,
        "default_lens": base_cfg.default_lens,
        "files_ingested": len(files),
        "config_path": str(cfg_path),
        "pipeline": stats,
        "network": net_stats,
    }


def ingest_inline_texts(
    items: list[dict[str, Any]],
    store: RediscoverStore,
    *,
    domain: str,
    title: str = "",
    language_profile: str = "multilingual_unicode",
    default_lens: str = "general_research",
    default_discipline: str = "",
    min_docs: int = 1,
    reset_domain: bool = True,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Save pasted/inline source documents under `data/collections/<domain>/sources/` and ingest them."""
    slug = sanitize_domain_slug(domain)
    src_dir = data_root / "collections" / slug / "sources"
    src_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for idx, it in enumerate(items, start=1):
        txt = str(it.get("text") or "").strip()
        if not txt:
            continue
        raw_id = str(it.get("doc_id") or it.get("title") or f"source_{idx:02d}")
        fname = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id).strip("_")[:60] or f"source_{idx:02d}"
        header_lines: list[str] = []
        if it.get("title"):
            header_lines.append(f"Title: {str(it['title']).strip()}")
        if it.get("author"):
            header_lines.append(f"Author: {str(it['author']).strip()}")
        if it.get("date_ce") is not None and str(it.get("date_ce")).strip():
            header_lines.append(f"Date: {str(it['date_ce']).strip()}")
        if it.get("region"):
            header_lines.append(f"Region: {str(it['region']).strip()}")
        if it.get("genre") or default_discipline:
            header_lines.append(f"Genre: {str(it.get('genre') or default_discipline).strip()}")
        body = ("\n".join(header_lines) + "\n\n" + txt) if header_lines else txt
        (src_dir / f"{fname}.md").write_text(body, encoding="utf-8")
        written += 1

    if written == 0:
        raise ValueError("No non-empty source texts provided.")

    return ingest_custom_collection(
        src_dir,
        store=store,
        domain=slug,
        title=title or slug.replace("_", " ").title(),
        language_profile=language_profile,
        default_lens=default_lens,
        default_discipline=default_discipline,
        min_docs=min_docs,
        reset_domain=reset_domain,
        data_root=data_root,
    )
