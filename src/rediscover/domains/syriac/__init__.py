"""Digital Syriac Corpus TEI-XML support and Syriac <-> Arabic consonant-skeleton etymon bridge."""

from rediscover.domains.syriac.syriac_rasm import (
    arabic_to_semitic_skeleton,
    normalize_syriac,
    romanize_syriac,
    syriac_to_arabic_rasm,
    syriac_to_semitic_skeleton,
)

__all__ = [
    "normalize_syriac",
    "romanize_syriac",
    "syriac_to_arabic_rasm",
    "syriac_to_semitic_skeleton",
    "arabic_to_semitic_skeleton",
]
