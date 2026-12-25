"""Wave 7/8 Per-Scribe Allograph 'Living Font' Synthetic Handwriting Harvester & Renderer.

Pure-CPU (0% GPU, 0% WSL2) zero-leakage scribal handwriting synthesizer (`§14.6`):
  1. **Zero-Leakage Allograph Harvester (`harvest_allograph_bank` & `harvest_from_char_boxes`):**
     - Strictly enforces `load_eval_exclude_stems(Path("data/eval"))` so zero held-out eval
       manuscripts ever enter a scribal glyph bank (`eval_overlap_count == 0`).
     - Dual alignment backend:
       (a) Pure-CPU Monotonic Word-Gate + Character-Level DP Aligner (default) with
           vertical ink-projection valley scoring, script-aware character width priors,
           automatic hanging-topline vs bottom-baseline normalization, detached niqqud
           cleanup, and per-character `24x24` medoid outlier pruning.
       (b) Clean CTC forced-alignment importer (`harvest_from_char_boxes`) accepting
           pre-aligned character/PAW boxes so cursive joining scripts (Arabic/Syriac/Kurrent)
           can plug straight in once Wave 6 recognition models are ready.
  2. **Visual Alphabet Contact Sheet (`render_allograph_contact_sheet`):**
     - Renders every harvested character with Unicode reference glyph + readable ASCII
       romanization/name + variant count + up to 10 harvested scribal allographs composited
       on warm parchment with a faint horizontal baseline guide for immediate visual QC.
  3. **On-the-Fly 'Living Font' Line Renderer (`render_living_font_line` & `render_living_font_lines`):**
     - Synthesizes arbitrary novel text in a real medieval scribe's hand with RTL/LTR ordering,
       anti-repeat variant sampling, smooth random-walk baseline micro-drift, kerning/tilt/scale/
       pressure jitter, optional mild elastic warp, exact per-character bounding boxes, and
       standard `IsolatedLine` output ready for `compose_multi_orient_page()`.
"""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rediscover.ocr.synth_lab.multi_orient_composer import (
    IsolatedLine,
    _build_exclude_lookup,
    _is_stem_excluded,
    extract_ink_layer,
    infer_script_from_text,
    load_eval_exclude_stems,
    load_isolated_line_bank,
)

# ---------------------------------------------------------------------------
# Script Metadata, Readable Romanization Labels & Width Priors
# ---------------------------------------------------------------------------

RTL_SCRIPTS: frozenset[str] = frozenset({"hebrew", "arabic", "syriac", "aramaic", "thaana"})

# Hebrew combining marks (niqqud, cantillation, dagesh, shin/sin dots, rafe)
_HEBREW_COMBINING_LO = 0x0591
_HEBREW_COMBINING_HI = 0x05C7

# Readable ASCII romanization / short names for non-Latin scripts (AGENTS.md accessibility)
_HEBREW_LABELS: dict[str, str] = {
    "\u05d0": "alef (')",
    "\u05d1": "bet (b/v)",
    "\u05d2": "gimel (g)",
    "\u05d3": "dalet (d)",
    "\u05d4": "he (h)",
    "\u05d5": "vav (v/w)",
    "\u05d6": "zayin (z)",
    "\u05d7": "het (ch)",
    "\u05d8": "tet (t)",
    "\u05d9": "yod (y)",
    "\u05da": "kaf-fin (-kh)",
    "\u05db": "kaf (k/kh)",
    "\u05dc": "lamed (l)",
    "\u05dd": "mem-fin (-m)",
    "\u05de": "mem (m)",
    "\u05df": "nun-fin (-n)",
    "\u05e0": "nun (n)",
    "\u05e1": "samekh (s)",
    "\u05e2": "ayin (')",
    "\u05e3": "pe-fin (-f)",
    "\u05e4": "pe (p/f)",
    "\u05e5": "tsadi-fin (-ts)",
    "\u05e6": "tsadi (ts)",
    "\u05e7": "qof (q)",
    "\u05e8": "resh (r)",
    "\u05e9": "shin (sh/s)",
    "\u05ea": "tav (t)",
}

_GREEK_LABELS: dict[str, str] = {
    "α": "alpha (a)",
    "β": "beta (b)",
    "γ": "gamma (g)",
    "δ": "delta (d)",
    "ε": "epsilon (e)",
    "ζ": "zeta (z)",
    "η": "eta (e)",
    "θ": "theta (th)",
    "ι": "iota (i)",
    "κ": "kappa (k)",
    "λ": "lambda (l)",
    "μ": "mu (m)",
    "ν": "nu (n)",
    "ξ": "xi (x)",
    "ο": "omicron (o)",
    "π": "pi (p)",
    "ρ": "rho (r)",
    "ς": "sigma-fin (-s)",
    "σ": "sigma (s)",
    "τ": "tau (t)",
    "υ": "upsilon (u)",
    "φ": "phi (ph)",
    "χ": "chi (ch)",
    "ψ": "psi (ps)",
    "ω": "omega (o)",
    "Α": "Alpha (A)",
    "Β": "Beta (B)",
    "Γ": "Gamma (G)",
    "Δ": "Delta (D)",
    "Ε": "Epsilon (E)",
    "Ζ": "Zeta (Z)",
    "Η": "Eta (E)",
    "Θ": "Theta (Th)",
    "Ι": "Iota (I)",
    "Κ": "Kappa (K)",
    "Λ": "Lambda (L)",
    "Μ": "Mu (M)",
    "Ν": "Nu (N)",
    "Ξ": "Xi (X)",
    "Ο": "Omicron (O)",
    "Π": "Pi (P)",
    "Ρ": "Rho (R)",
    "Σ": "Sigma (S)",
    "Τ": "Tau (T)",
    "Υ": "Upsilon (U)",
    "Φ": "Phi (Ph)",
    "Χ": "Chi (Ch)",
    "Ψ": "Psi (Ps)",
    "Ω": "Omega (O)",
}

# Relative character advance width priors for monotonic DP character segmentation
_CHAR_WIDTH_PRIORS: dict[str, float] = {
    # Hebrew (square medieval book hand)
    "\u05d9": 0.46,  # yod
    "\u05d5": 0.50,  # vav
    "\u05df": 0.50,  # nun-final
    "\u05d6": 0.56,  # zayin
    "\u05e0": 0.76,  # nun
    "\u05d2": 0.78,  # gimel
    "\u05e8": 0.86,  # resh
    "\u05d3": 0.88,  # dalet
    "\u05db": 0.88,  # kaf
    "\u05da": 0.88,  # kaf-final
    "\u05dc": 0.90,  # lamed
    "\u05e3": 0.90,  # pe-final
    "\u05e5": 0.92,  # tsadi-final
    "\u05e4": 0.96,  # pe
    "\u05e6": 0.96,  # tsadi
    "\u05e2": 0.96,  # ayin
    "\u05d1": 1.00,  # bet
    "\u05d4": 1.04,  # he
    "\u05d7": 1.04,  # het
    "\u05e1": 1.04,  # samekh
    "\u05e7": 1.04,  # qof
    "\u05d8": 1.08,  # tet
    "\u05de": 1.08,  # mem
    "\u05dd": 1.08,  # mem-final
    "\u05ea": 1.08,  # tav
    "\u05d0": 1.08,  # alef
    "\u05e9": 1.28,  # shin
    # Latin lowercase
    "i": 0.44,
    "l": 0.48,
    "j": 0.50,
    "t": 0.68,
    "f": 0.68,
    "r": 0.70,
    "s": 0.82,
    "ſ": 0.62,
    "c": 0.86,
    "e": 0.88,
    "v": 0.92,
    "x": 0.92,
    "z": 0.88,
    "a": 0.98,
    "b": 0.98,
    "d": 0.98,
    "g": 0.98,
    "h": 0.98,
    "k": 0.96,
    "n": 1.00,
    "o": 0.96,
    "p": 0.98,
    "q": 0.98,
    "u": 1.00,
    "y": 0.94,
    "m": 1.58,
    "w": 1.50,
    # Latin uppercase (medieval initials & Lombardic/Humanist capitals are noticeably wider than lowercase)
    "I": 0.58,
    "J": 0.78,
    "L": 1.05,
    "F": 1.12,
    "S": 1.18,
    "T": 1.24,
    "B": 1.26,
    "C": 1.24,
    "E": 1.26,
    "P": 1.26,
    "V": 1.28,
    "X": 1.30,
    "K": 1.32,
    "R": 1.32,
    "A": 1.34,
    "D": 1.34,
    "U": 1.34,
    "G": 1.36,
    "O": 1.36,
    "N": 1.38,
    "H": 1.40,
    "Q": 1.40,
    "M": 1.82,
    "W": 1.82,
    # Greek
    "ι": 0.46,
    "ρ": 0.84,
    "ς": 0.82,
    "τ": 0.88,
    "υ": 0.92,
    "λ": 0.92,
    "μ": 1.22,
    "ω": 1.36,
    "Μ": 1.45,
    "Ω": 1.38,
}

_EDITORIAL_NOISE_RE = re.compile(r"[\[\]\(\)<>\{\}\?\*\|/\\]")


def is_rtl_script(script: str, sample_text: str = "") -> bool:
    """Return True if the script (or sample text) reads right-to-left."""
    sc = (script or "").strip().lower()
    if sc in RTL_SCRIPTS:
        return True
    if sc and sc != "unknown":
        return False
    inferred = infer_script_from_text(sample_text)
    return inferred in RTL_SCRIPTS


def char_width_prior(ch: str) -> float:
    """Return relative horizontal advance prior for character `ch` (1.0 = normal letter)."""
    if ch in _CHAR_WIDTH_PRIORS:
        return _CHAR_WIDTH_PRIORS[ch]
    if ch.isupper() and len(ch) == 1:
        return 1.28
    return 1.0


def readable_char_label(ch: str) -> str:
    """Return an ASCII-readable romanization / Unicode name label for any script glyph."""
    if not ch:
        return "?"
    cp = ord(ch[0])
    if len(ch) == 1 and ch in _HEBREW_LABELS:
        return f"{_HEBREW_LABELS[ch]} [U+{cp:04X}]"
    if len(ch) == 1 and ch in _GREEK_LABELS:
        return f"{_GREEK_LABELS[ch]} [U+{cp:04X}]"
    if len(ch) == 1 and 0x21 <= cp <= 0x7E:
        return f"'{ch}' [U+{cp:04X}]"
    # General Unicode fallback: compact ASCII name
    try:
        uname = unicodedata.name(ch[0])
        for prefix in (
            "HEBREW LETTER ",
            "ARABIC LETTER ",
            "SYRIAC LETTER ",
            "GREEK SMALL LETTER ",
            "GREEK CAPITAL LETTER ",
            "COPTIC SMALL LETTER ",
            "COPTIC CAPITAL LETTER ",
            "LATIN SMALL LETTER ",
            "LATIN CAPITAL LETTER ",
            "CYRILLIC SMALL LETTER ",
            "CYRILLIC CAPITAL LETTER ",
        ):
            if uname.startswith(prefix):
                uname = uname[len(prefix) :]
                break
        uname = uname.lower().replace(" ", "-")[:18]
    except ValueError:
        uname = f"char-{cp:04x}"
    return f"{uname} [U+{cp:04X}]"


def strip_combining_marks(text: str, *, preserve_hebrew_finals: bool = True) -> str:
    """Strip combining diacritics/niqqud/cantillation while preserving base & final forms.

    Preserves Hebrew final forms (`ך ם ן ף ץ`) and Greek final sigma (`ς`) as distinct
    base letters (never applies NFKC compatibility collapsing).
    """
    _ = preserve_hebrew_finals  # Always preserved by using NFD (canonical decomposition only)
    out: list[str] = []
    for ch in text or "":
        cp = ord(ch)
        if _HEBREW_COMBINING_LO <= cp <= _HEBREW_COMBINING_HI:
            continue
        # Canonical NFD splits Latin/Greek precomposed accented chars into base + Mn marks,
        # without collapsing Hebrew final letters (ך ם ן ף ץ) or Greek ς!
        decomp = unicodedata.normalize("NFD", ch)
        for sub in decomp:
            scp = ord(sub)
            if _HEBREW_COMBINING_LO <= scp <= _HEBREW_COMBINING_HI:
                continue
            if unicodedata.category(sub) in {"Mn", "Me", "Cf"}:
                continue
            out.append(sub)
    return "".join(out)


def _is_base_letter(ch: str) -> bool:
    if not ch or len(ch) != 1:
        return False
    cat = unicodedata.category(ch)
    return cat.startswith("L")


# ---------------------------------------------------------------------------
# Data Models: AllographGlyph & AllographBank
# ---------------------------------------------------------------------------


@dataclass
class AllographGlyph:
    """A single harvested scribal allograph glyph with exact baseline & provenance."""

    char: str
    alpha: np.ndarray  # uint8 HxW ink alpha in 0..255
    baseline_y: float  # y-coordinate of canonical bottom baseline relative to alpha row 0
    advance_px: float
    origin_id: str
    script: str
    source_stem: str
    line_id: str
    confidence: float
    is_rtl: bool
    left_char: str = ""
    right_char: str = ""
    quality_score: float = 0.0

    def __post_init__(self) -> None:
        if self.alpha.dtype != np.uint8:
            self.alpha = np.clip(np.round(self.alpha), 0, 255).astype(np.uint8)
        if self.alpha.ndim == 3:
            self.alpha = self.alpha[:, :, 0]


# Canonical normalized canvas geometry for per-character consensus heatmaps & cross-bank priors
CANONICAL_CONSENSUS_SIZE: int = 64
CANONICAL_CONSENSUS_ANCHOR_X: int = 32
CANONICAL_CONSENSUS_ANCHOR_Y: int = 44  # 44px above baseline (ascenders), 20px below (descenders)
CANONICAL_CONSENSUS_BODY_H: float = 30.0

DEFAULT_CORPUS_CATALOG_PATH: Path = Path("data/corpora_htr/CATALOG.json")

# Fallback license metadata for local HTR corpora outside CATALOG.json
_KNOWN_EXTRA_CORPUS_LICENSES: dict[str, dict[str, str]] = {
    "coptic_scam": {
        "title": "SCAM-A Coptic Codex Ground Truth",
        "license": "CC-BY-NC-SA-4.0",
        "source_url": "",
    },
    "s13_coptic_scam_b": {
        "title": "SCAM-B Coptic Codex Ground Truth",
        "license": "CC-BY-NC-SA-4.0",
        "source_url": "",
    },
    "sanskrit_himalaya_apache": {
        "title": "Himalaya-AI Devanagari Document Lines",
        "license": "Apache-2.0",
        "source_url": "",
    },
    "sanskrit_egangotri": {
        "title": "eGangotri Devanagari Pothi Manuscripts",
        "license": "CC-BY-NC-4.0",
        "source_url": "",
    },
    "s13_arabic_agapet": {
        "title": "Agapet Arabic Manuscript HTR Ground Truth",
        "license": "CC-BY-4.0",
        "source_url": "",
    },
    "s13_greek_helldate": {
        "title": "Hell-Date Ancient Greek Papyri Ground Truth",
        "license": "CC-BY-NC-4.0",
        "source_url": "https://zenodo.org/records/15083590",
    },
    "w5_greek_icdar2023_papyri": {
        "title": "ICDAR 2023 Greek Papyri Ground Truth",
        "license": "CC-BY-NC-4.0",
        "source_url": "https://zenodo.org/records/13825619",
    },
    "armenian_nomikos": {
        "title": "Nomikos Medieval Armenian Codex Ground Truth (BnF Gallica / UCLA NC images)",
        "license": "CC-BY-NC-4.0",
        "source_url": "https://huggingface.co/datasets/nomikos-project/armenian-manuscript-htr",
    },
    "s13_greek_bnf1360": {
        "title": "Nomikos Greek Manuscript HTR — BnF Grec 1360 (Gallica NC images)",
        "license": "CC-BY-NC-4.0",
        "source_url": "https://huggingface.co/datasets/nomikos-project/greek-manuscript-htr",
    },
    "s13_syriac_alqosh65": {
        "title": "Nomikos East Syriac Manuscript HTR — Alqosh 65 (holding-collection image terms)",
        "license": "CC-BY-NC-4.0",
        "source_url": "https://huggingface.co/datasets/nomikos-project/syriac-manuscript-htr",
    },
    "s13_arabic_muharaf_pagexml": {
        "title": "Muharaf Dataset with Standard PageXML",
        "license": "CC-BY-NC-SA-4.0",
        "source_url": "https://zenodo.org/records/21453896",
    },
    "ethiopic_hhd": {
        "title": "HHD Historical Ethiopic (Ge'ez) Ground Truth",
        "license": "CC-BY-4.0",
        "source_url": "https://huggingface.co/datasets/OCR-Ethiopic/HHD-Ethiopic",
    },
}

_CATALOG_CACHE: dict[str, dict[str, dict[str, str]]] = {}


def _load_corpus_catalog_map(catalog_path: Path | None = DEFAULT_CORPUS_CATALOG_PATH) -> dict[str, dict[str, str]]:
    """Load corpus_id -> {corpus_id, title, license, source_url} from CATALOG.json + known fallbacks."""
    out: dict[str, dict[str, str]] = {
        k: {"corpus_id": k, **v} for k, v in _KNOWN_EXTRA_CORPUS_LICENSES.items()
    }
    if catalog_path is None:
        return out
    p = Path(catalog_path)
    if not p.exists():
        return out
    key = str(p.resolve())
    if key in _CATALOG_CACHE:
        return _CATALOG_CACHE[key]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        for rec in data.get("corpora") or []:
            cid = str(rec.get("id") or "").strip()
            if not cid:
                continue
            out[cid] = {
                "corpus_id": cid,
                "title": str(rec.get("title") or cid),
                "license": str(rec.get("effective_license") or rec.get("license") or "UNKNOWN").strip(),
                "annotation_license": str(rec.get("annotation_license") or rec.get("license") or "UNKNOWN").strip(),
                "image_license": str(rec.get("image_license") or rec.get("license") or "UNKNOWN").strip(),
                "source_url": str(rec.get("source_url") or "").strip(),
            }
    except Exception:
        pass
    _CATALOG_CACHE[key] = out
    return out


def is_license_commercial_safe(license_str: str) -> bool:
    """Return True strictly for recognized open licenses permitting commercial reuse (no NC/research-only/unknown)."""
    low = (license_str or "").strip().lower()
    if not low or low in {"unknown", "unspecified", "proprietary", "all-rights-reserved", "other", "mixed"}:
        return False
    if any(tok in low for tok in ("-nc", "nc-", "non-commercial", "noncommercial", "research", "institutional", "gallica", "digivatlib", "holding", "nd", "restricted")):
        return False
    return any(
        tok in low
        for tok in ("cc0", "pdm", "public domain", "apache", "mit", "bsd", "cc-by", "cc by", "isc", "unlicense")
    )


def combine_licenses(licenses: Sequence[str]) -> tuple[str, bool]:
    """Compute the strictest combined derivative license and `(license_str, commercial_safe)` across donors."""
    cleaned = [str(x or "").strip() for x in licenses if str(x or "").strip()]
    if not cleaned:
        return "UNKNOWN", False
    # If every donor shares the exact same license string, preserve it verbatim
    uniq_low = {c.lower() for c in cleaned}
    if len(uniq_low) == 1:
        single = cleaned[0]
        return single, is_license_commercial_safe(single)

    lows = [c.lower() for c in cleaned]
    has_unknown = any(x in {"unknown", "unspecified", "proprietary"} for x in lows)
    has_nc = any(any(t in x for t in ("-nc", "non-commercial", "noncommercial", "research")) for x in lows)
    has_sa = any(("-sa" in x or "sharealike" in x or "share-alike" in x) for x in lows)
    has_by = any(any(t in x for t in ("cc-by", "cc by", "apache", "mit", "bsd")) for x in lows)

    if has_nc and has_sa:
        return "CC-BY-NC-SA-4.0", False
    if has_nc:
        return "CC-BY-NC-4.0", False
    if has_unknown:
        return "UNKNOWN", False
    if has_sa:
        return "CC-BY-SA-4.0", True
    if has_by:
        return "CC-BY-4.0", True
    return "CC0-1.0", True


def resolve_corpus_license(
    source_path: Path | str,
    *,
    catalog_path: Path | None = DEFAULT_CORPUS_CATALOG_PATH,
) -> dict[str, str]:
    """Resolve `{corpus_id, title, license, source_url}` for a source path via `CATALOG.json`."""
    cmap = _load_corpus_catalog_map(catalog_path)
    p = Path(source_path)
    # Check path parts from leaf upward so nested paths like data/corpora_htr/hebrew_biblia_med/extracted match
    for part in reversed(p.parts):
        if part in cmap:
            return dict(cmap[part])
    cid = p.name or str(source_path)
    return {"corpus_id": cid, "title": cid, "license": "UNKNOWN", "source_url": ""}


def _dedupe_attributions(attrs: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for a in attrs:
        cid = str(a.get("corpus_id") or a.get("title") or "").strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        out.append(
            {
                "corpus_id": cid,
                "title": str(a.get("title") or cid),
                "license": str(a.get("license") or "UNKNOWN"),
                "source_url": str(a.get("source_url") or ""),
            }
        )
    return out


@dataclass
class ScriptConsensusPrior:
    """Generalized per-script consensus support heatmaps pooled across multiple manuscripts/origins.

    Every mask `masks_by_char[ch]` is a `float32` `(64, 64)` array in `[0, 1]` anchored at
    `(anchor_x=32, anchor_y=44)` with canonical body height `30.0 px`, allowing exact
    Empirical Bayes shrinkage with any document-specific consensus map `M_doc(c)`.
    """

    script: str
    masks_by_char: dict[str, np.ndarray] = field(default_factory=dict)
    sample_counts: dict[str, int] = field(default_factory=dict)
    origin_counts: dict[str, int] = field(default_factory=dict)
    source_bank_ids: list[str] = field(default_factory=list)
    canonical_size: int = CANONICAL_CONSENSUS_SIZE
    anchor_xy: tuple[int, int] = (CANONICAL_CONSENSUS_ANCHOR_X, CANONICAL_CONSENSUS_ANCHOR_Y)
    canonical_body_h: float = CANONICAL_CONSENSUS_BODY_H
    license: str = "UNKNOWN"
    commercial_safe: bool = False
    source_attributions: list[dict[str, str]] = field(default_factory=list)

    def save(self, out_dir: Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        char_index: dict[str, dict[str, Any]] = {}
        for idx, ch in enumerate(sorted(self.masks_by_char.keys(), key=lambda c: (ord(c[0]) if c else 0, c))):
            key = f"pm_{idx:05d}"
            arrays[key] = np.ascontiguousarray(self.masks_by_char[ch], dtype=np.float32)
            char_index[ch] = {
                "key": key,
                "sample_count": int(self.sample_counts.get(ch, 0)),
                "origin_count": int(self.origin_counts.get(ch, 0)),
            }
        np.savez_compressed(out_dir / "prior_masks.npz", **arrays)
        payload = {
            "version": 2,
            "script": self.script,
            "license": str(self.license),
            "commercial_safe": bool(self.commercial_safe),
            "source_attributions": _dedupe_attributions(self.source_attributions),
            "canonical_size": int(self.canonical_size),
            "anchor_xy": [int(self.anchor_xy[0]), int(self.anchor_xy[1])],
            "canonical_body_h": float(self.canonical_body_h),
            "source_bank_ids": list(self.source_bank_ids),
            "char_count": len(char_index),
            "chars": char_index,
        }
        (out_dir / "prior_index.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, prior_dir: Path) -> "ScriptConsensusPrior":
        prior_dir = Path(prior_dir)
        data = json.loads((prior_dir / "prior_index.json").read_text(encoding="utf-8"))
        masks_by_char: dict[str, np.ndarray] = {}
        sample_counts: dict[str, int] = {}
        origin_counts: dict[str, int] = {}
        with np.load(prior_dir / "prior_masks.npz") as npz:
            for ch, rec in (data.get("chars") or {}).items():
                key = rec["key"]
                if key not in npz:
                    continue
                masks_by_char[ch] = np.asarray(npz[key], dtype=np.float32)
                sample_counts[ch] = int(rec.get("sample_count", 0))
                origin_counts[ch] = int(rec.get("origin_count", 0))
        anch = data.get("anchor_xy") or [CANONICAL_CONSENSUS_ANCHOR_X, CANONICAL_CONSENSUS_ANCHOR_Y]
        lic = str(data.get("license") or "UNKNOWN")
        return cls(
            script=str(data.get("script", "unknown")),
            masks_by_char=masks_by_char,
            sample_counts=sample_counts,
            origin_counts=origin_counts,
            source_bank_ids=list(data.get("source_bank_ids") or []),
            canonical_size=int(data.get("canonical_size", CANONICAL_CONSENSUS_SIZE)),
            anchor_xy=(int(anch[0]), int(anch[1])),
            canonical_body_h=float(data.get("canonical_body_h", CANONICAL_CONSENSUS_BODY_H)),
            license=lic,
            commercial_safe=bool(data.get("commercial_safe", is_license_commercial_safe(lic))),
            source_attributions=list(data.get("source_attributions") or []),
        )


@dataclass
class AllographBank:
    """Per-scribe / per-corpus bank of real harvested allograph glyphs."""

    bank_id: str
    script: str
    is_rtl: bool
    origin_ids: list[str]
    median_line_height_px: float
    space_advance_px: float
    glyphs_by_char: dict[str, list[AllographGlyph]] = field(default_factory=dict)
    consensus_masks: dict[str, np.ndarray] = field(default_factory=dict)
    zero_leakage_verified: bool = False
    eval_overlap_count: int = 0
    harvest_stats: dict[str, Any] = field(default_factory=dict)
    spacing_stats: dict[str, Any] = field(default_factory=dict)
    ink_color_stats: dict[str, Any] = field(default_factory=dict)
    license: str = "UNKNOWN"
    commercial_safe: bool = False
    source_attributions: list[dict[str, str]] = field(default_factory=list)

    @property
    def total_glyphs(self) -> int:
        return sum(len(v) for v in self.glyphs_by_char.values())

    @property
    def char_count(self) -> int:
        return len(self.glyphs_by_char)

    def sorted_chars(self) -> list[str]:
        return sorted(self.glyphs_by_char.keys(), key=lambda c: (ord(c[0]) if c else 0, c))

    def summary(self) -> dict[str, Any]:
        return {
            "bank_id": self.bank_id,
            "script": self.script,
            "is_rtl": self.is_rtl,
            "license": str(self.license),
            "commercial_safe": bool(self.commercial_safe),
            "source_attributions": _dedupe_attributions(self.source_attributions),
            "origin_ids": list(self.origin_ids),
            "char_count": self.char_count,
            "total_glyphs": self.total_glyphs,
            "consensus_mask_count": len(self.consensus_masks),
            "median_line_height_px": round(float(self.median_line_height_px), 2),
            "space_advance_px": round(float(self.space_advance_px), 2),
            "zero_leakage_verified": bool(self.zero_leakage_verified),
            "eval_overlap_count": int(self.eval_overlap_count),
            "chars_per_variant_min": min((len(v) for v in self.glyphs_by_char.values()), default=0),
            "chars_per_variant_median": float(
                np.median([len(v) for v in self.glyphs_by_char.values()]) if self.glyphs_by_char else 0.0
            ),
            "spacing_stats": dict(self.spacing_stats),
            "ink_color_stats": dict(self.ink_color_stats),
            "harvest_stats": dict(self.harvest_stats),
        }

    def save(self, out_dir: Path) -> Path:
        """Persist bank metadata (`bank_index.json`) and compressed bitmaps + consensus masks (`glyphs.npz`)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        arrays: dict[str, np.ndarray] = {}
        glyphs_index: dict[str, list[dict[str, Any]]] = {}
        g_idx = 0

        for ch in self.sorted_chars():
            recs: list[dict[str, Any]] = []
            for g in self.glyphs_by_char[ch]:
                key = f"g_{g_idx:06d}"
                g_idx += 1
                arrays[key] = np.ascontiguousarray(g.alpha, dtype=np.uint8)
                recs.append(
                    {
                        "key": key,
                        "char": g.char,
                        "height": int(g.alpha.shape[0]),
                        "width": int(g.alpha.shape[1]),
                        "baseline_y": round(float(g.baseline_y), 3),
                        "advance_px": round(float(g.advance_px), 3),
                        "origin_id": g.origin_id,
                        "script": g.script,
                        "source_stem": g.source_stem,
                        "line_id": g.line_id,
                        "confidence": round(float(g.confidence), 4),
                        "quality_score": round(float(g.quality_score), 4),
                        "is_rtl": bool(g.is_rtl),
                        **(
                            {"left_char": g.left_char} if g.left_char else {}
                        ),
                        **(
                            {"right_char": g.right_char} if g.right_char else {}
                        ),
                    }
                )
            glyphs_index[ch] = recs

        consensus_index: dict[str, str] = {}
        for cm_idx, ch in enumerate(sorted(self.consensus_masks.keys(), key=lambda c: (ord(c[0]) if c else 0, c))):
            cm_key = f"cm_{cm_idx:05d}"
            arrays[cm_key] = np.ascontiguousarray(self.consensus_masks[ch], dtype=np.float32)
            consensus_index[ch] = cm_key

        npz_path = out_dir / "glyphs.npz"
        np.savez_compressed(npz_path, **arrays)

        index_payload = {
            "version": 3,
            "bank_id": self.bank_id,
            "script": self.script,
            "is_rtl": bool(self.is_rtl),
            "license": str(self.license),
            "commercial_safe": bool(self.commercial_safe),
            "source_attributions": _dedupe_attributions(self.source_attributions),
            "origin_ids": list(self.origin_ids),
            "median_line_height_px": round(float(self.median_line_height_px), 3),
            "space_advance_px": round(float(self.space_advance_px), 3),
            "zero_leakage_verified": bool(self.zero_leakage_verified),
            "eval_overlap_count": int(self.eval_overlap_count),
            "char_count": len(glyphs_index),
            "total_glyphs": g_idx,
            "consensus_mask_geometry": {
                "size": CANONICAL_CONSENSUS_SIZE,
                "anchor_xy": [CANONICAL_CONSENSUS_ANCHOR_X, CANONICAL_CONSENSUS_ANCHOR_Y],
                "canonical_body_h": CANONICAL_CONSENSUS_BODY_H,
            },
            "consensus_masks": consensus_index,
            "spacing_stats": dict(self.spacing_stats),
            "ink_color_stats": dict(self.ink_color_stats),
            "harvest_stats": dict(self.harvest_stats),
            "glyphs_by_char": glyphs_index,
        }
        idx_path = out_dir / "bank_index.json"
        idx_path.write_text(json.dumps(index_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, bank_dir: Path) -> "AllographBank":
        """Load a saved `AllographBank` from `bank_index.json` + `glyphs.npz`."""
        bank_dir = Path(bank_dir)
        idx_path = bank_dir / "bank_index.json"
        npz_path = bank_dir / "glyphs.npz"
        if not idx_path.exists():
            raise FileNotFoundError(f"Missing bank_index.json in {bank_dir}")
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing glyphs.npz in {bank_dir}")

        data = json.loads(idx_path.read_text(encoding="utf-8"))
        glyphs_by_char: dict[str, list[AllographGlyph]] = {}
        consensus_masks: dict[str, np.ndarray] = {}
        with np.load(npz_path) as npz:
            for ch, recs in (data.get("glyphs_by_char") or {}).items():
                loaded: list[AllographGlyph] = []
                for rec in recs:
                    key = rec["key"]
                    if key not in npz:
                        continue
                    arr = np.asarray(npz[key], dtype=np.uint8)
                    loaded.append(
                        AllographGlyph(
                            char=str(rec.get("char", ch)),
                            alpha=arr,
                            baseline_y=float(rec["baseline_y"]),
                            advance_px=float(rec["advance_px"]),
                            origin_id=str(rec.get("origin_id", "")),
                            script=str(rec.get("script", data.get("script", "unknown"))),
                            source_stem=str(rec.get("source_stem", "")),
                            line_id=str(rec.get("line_id", "")),
                            confidence=float(rec.get("confidence", 0.5)),
                            is_rtl=bool(rec.get("is_rtl", data.get("is_rtl", False))),
                            left_char=str(rec.get("left_char", "")),
                            right_char=str(rec.get("right_char", "")),
                            quality_score=float(rec.get("quality_score", 0.0)),
                        )
                    )
                if loaded:
                    glyphs_by_char[ch] = loaded
            for ch, cm_key in (data.get("consensus_masks") or {}).items():
                if cm_key in npz:
                    consensus_masks[ch] = np.asarray(npz[cm_key], dtype=np.float32)

        lic = str(data.get("license") or "UNKNOWN")
        return cls(
            bank_id=str(data["bank_id"]),
            script=str(data.get("script", "unknown")),
            is_rtl=bool(data.get("is_rtl", False)),
            origin_ids=list(data.get("origin_ids") or []),
            median_line_height_px=float(data.get("median_line_height_px", 48.0)),
            space_advance_px=float(data.get("space_advance_px", 18.0)),
            glyphs_by_char=glyphs_by_char,
            consensus_masks=consensus_masks,
            zero_leakage_verified=bool(data.get("zero_leakage_verified", False)),
            eval_overlap_count=int(data.get("eval_overlap_count", 0)),
            harvest_stats=dict(data.get("harvest_stats") or {}),
            spacing_stats=dict(data.get("spacing_stats") or {}),
            ink_color_stats=dict(data.get("ink_color_stats") or {}),
            license=lic,
            commercial_safe=bool(data.get("commercial_safe", is_license_commercial_safe(lic))),
            source_attributions=list(data.get("source_attributions") or []),
        )


# ---------------------------------------------------------------------------
# Line Rectification, Body-Band Analysis & Ink Cleanup Helpers
# ---------------------------------------------------------------------------


def _rectify_line_alpha(
    alpha: np.ndarray,
    baseline: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, float]:
    """Deskew a slightly tilted line alpha map so vertical cuts are perpendicular to writing.

    Returns `(rectified_alpha, baseline_y_scalar)`.
    """
    h, w = alpha.shape[:2]
    if len(baseline) >= 2:
        pts = np.asarray(sorted(baseline, key=lambda p: p[0]), dtype=np.float64)
        dx = float(pts[-1, 0] - pts[0, 0])
        dy = float(pts[-1, 1] - pts[0, 1])
        if abs(dx) > 10.0:
            slope = dy / dx
            angle_deg = math.degrees(math.atan(slope))
            bl_mid_y = float(np.median(pts[:, 1]))
            if 0.45 < abs(angle_deg) <= 12.0:
                cx, cy = (w - 1) * 0.5, bl_mid_y
                # Rotate by +angle_deg (OpenCV CCW positive) to cancel positive-downward slope
                M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
                rect = cv2.warpAffine(
                    alpha,
                    M,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                return np.clip(rect, 0.0, 1.0), float(bl_mid_y)
            return alpha, float(bl_mid_y)
    return alpha, float(0.74 * (h - 1))


def _estimate_core_body_band(
    alpha: np.ndarray,
    raw_bl_y: float,
    *,
    script: str,
) -> tuple[int, int, float, float]:
    """Locate the core x-height letter band `[y_top, y_bot]` and canonical bottom baseline.

    Handles both standard bottom-baseline corpora (Latin/Greek/Arabic) AND medieval
    Hebrew hanging-topline corpora (where XML `<Baseline>` runs along the top bar of letters
    while niqqud dots sit detached underneath).

    Returns `(y_body_top, y_body_bot, canonical_bottom_bl_y, body_height_px)`.
    """
    h, w = alpha.shape[:2]
    row_sum = np.sum(alpha, axis=1)
    peak = float(np.max(row_sum)) if row_sum.size else 0.0
    if peak < 1e-4:
        yb = max(4.0, min(float(h - 2), raw_bl_y))
        bh = max(12.0, 0.45 * h)
        return max(0, int(round(yb - bh))), min(h, int(round(yb + 2))), yb, bh

    # Smooth vertical ink profile lightly
    row_sm = cv2.GaussianBlur(row_sum.reshape(-1, 1).astype(np.float32), (1, 5), 0).ravel()
    peak_sm = float(np.max(row_sm))
    peak_y = int(np.argmax(row_sm))

    # Find contiguous core band around the vertical ink density peak (>= 28% of peak row ink).
    # Detached niqqud bands have a dip below 25% of peak between letter bottoms and dots!
    thresh = 0.28 * peak_sm
    y0 = peak_y
    while y0 > 0 and row_sm[y0 - 1] >= thresh:
        y0 -= 1
    y1 = peak_y
    while y1 < h - 1 and row_sm[y1 + 1] >= thresh:
        y1 += 1

    body_h = float(max(8, y1 - y0 + 1))

    # For scripts with detached lower vocalization (Hebrew), double check if raw_bl_y is a hanging topline
    if script == "hebrew":
        # If XML baseline sits near the top half of the body band (hanging topline),
        # canonical bottom baseline is y1 (bottom of core square letters, above niqqud).
        if raw_bl_y <= y0 + 0.52 * body_h:
            canon_bl = float(y1)
        else:
            # Already a bottom baseline: blend smoothly with detected y1
            canon_bl = float(min(max(raw_bl_y, y0 + 0.65 * body_h), y1 + 0.15 * body_h))
    else:
        # Latin/Greek/etc.: XML baseline usually sits tightly on bottom of x-height letters
        if y0 <= raw_bl_y <= y1 + 0.35 * body_h:
            canon_bl = float(raw_bl_y)
        else:
            canon_bl = float(y1)

    return int(y0), int(y1), float(canon_bl), float(body_h)


def _strip_detached_sub_baseline_marks(
    alpha: np.ndarray,
    y_body_top: int,
    y_body_bot: int,
) -> np.ndarray:
    """Remove detached niqqud/cantillation dots below the Hebrew main letter body band.

    Connected descenders (`ך ן ף ץ ק`) overlap the main body band `[y_body_top, y_body_bot]`
    and are 100% preserved; tiny detached dots strictly below `y_body_bot` are cleared so
    harvested base letters are clean and reusable in arbitrary new words.
    """
    h, w = alpha.shape[:2]
    body_h = max(8.0, float(y_body_bot - y_body_top + 1))
    bin_mask = (alpha > 0.14).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if n_lbl <= 1:
        return alpha

    out = alpha.copy()
    sub_cut = y_body_bot + max(1, int(round(0.02 * body_h)))
    sup_cut = y_body_top - max(3, int(round(0.18 * body_h)))

    for lbl in range(1, n_lbl):
        ly = int(stats[lbl, cv2.CC_STAT_TOP])
        lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        # Detached mark completely below the letter bottoms (niqqud / te'amim)
        if ly >= sub_cut:
            out[labels == lbl] = 0.0
            continue
        # Small detached niqqud dash/dot sitting right at/below the lower rim of the body band
        if ly >= y_body_bot - max(2, int(round(0.10 * body_h))) and lh <= 0.34 * body_h and area < int(0.28 * body_h * body_h):
            out[labels == lbl] = 0.0
            continue
        # Tiny detached cantillation mark floating well above the topline (keep lamed ascender which touches body!)
        if (ly + lh - 1) <= sup_cut and lh < 0.45 * body_h and area < int(0.5 * body_h * body_h):
            out[labels == lbl] = 0.0
            continue
        # Tiny isolated noise speck anywhere
        if area <= 3 and lw <= 2 and lh <= 2:
            out[labels == lbl] = 0.0

    return out


def _clean_glyph_edge_slivers(glyph_alpha: np.ndarray) -> np.ndarray:
    """Drop tiny clipped neighbor-letter slivers touching only the extreme left/right cut edge."""
    h, w = glyph_alpha.shape[:2]
    if h < 6 or w < 6:
        return glyph_alpha

    bin_mask = (glyph_alpha > 0.12).astype(np.uint8)
    total_area = int(np.count_nonzero(bin_mask))
    if total_area < 12:
        return glyph_alpha

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if n_lbl <= 2:
        return glyph_alpha

    out = glyph_alpha.copy()
    max_sliver_w = max(2, int(round(0.20 * w)))
    for lbl in range(1, n_lbl):
        lx = int(stats[lbl, cv2.CC_STAT_LEFT])
        lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        cx = float(centroids[lbl, 0])
        touches_left = lx == 0
        touches_right = (lx + lw) >= w
        if not (touches_left ^ touches_right):
            continue
        near_edge = (touches_left and cx < 0.16 * w) or (touches_right and cx > 0.84 * w)
        if near_edge and lw <= max_sliver_w and area < 0.13 * total_area:
            out[labels == lbl] = 0.0
    return out


def _strip_detached_adjacent_line_ink(
    glyph_alpha: np.ndarray,
    local_body_top: int,
    local_body_bot: int,
    local_baseline_y: float,
    *,
    char: str = "",
) -> np.ndarray:
    """Strip disconnected ascender/descender intrusions from adjacent lines above or below.

    In densely packed medieval manuscripts (e.g. 13th-century Paris Bible Gothic Textura),
    vertical crop windows routinely catch ascender caps from the line below or descender tips
    from the line above. Because authentic letter strokes (including real descenders like
    `g p q y f x`) connect continuously through the main body band, any disconnected island
    floating strictly below the baseline or clipped to the top/bottom crop edge with a clear
    gap from the primary glyph body is cleanly removed.
    """
    h, w = glyph_alpha.shape[:2]
    if h < 6 or w < 3:
        return glyph_alpha

    bin_mask = (glyph_alpha > 0.12).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if n_lbl <= 2:
        return glyph_alpha

    body_h = max(8.0, float(local_body_bot - local_body_top + 1))
    has_descender = (char in _DESCENDER_CHARS) or (char in {"x", "X"})

    # Identify primary body components (overlapping the core x-height band, or largest overall)
    primary_labels: set[int] = set()
    max_lbl = 1
    max_area = -1
    for lbl in range(1, n_lbl):
        ly = int(stats[lbl, cv2.CC_STAT_TOP])
        lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area > max_area:
            max_area = area
            max_lbl = lbl
        # Component overlaps core vertical body band `[local_body_top, local_body_bot]`
        if (ly + lh - 1) >= local_body_top and ly <= local_body_bot:
            primary_labels.add(lbl)
    if not primary_labels:
        primary_labels.add(max_lbl)

    primary_bot = max(
        int(stats[lbl, cv2.CC_STAT_TOP]) + int(stats[lbl, cv2.CC_STAT_HEIGHT]) - 1
        for lbl in primary_labels
    )

    out = glyph_alpha.copy()
    bl_i = float(local_baseline_y)
    sub_gap_min = max(3, int(round(0.12 * body_h)))
    sup_cut = local_body_top - max(3, int(round(0.16 * body_h)))

    for lbl in range(1, n_lbl):
        if lbl in primary_labels:
            continue
        ly = int(stats[lbl, cv2.CC_STAT_TOP])
        lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        ly1 = ly + lh - 1

        # Tiny isolated dust speck anywhere
        if area <= 4 and lw <= 2 and lh <= 2:
            out[labels == lbl] = 0.0
            continue

        # Disconnected component strictly below baseline -> ascender cap from the line below!
        if not has_descender:
            if ly >= int(round(bl_i)) + 1 or (ly >= local_body_bot + 1 and ly1 >= h - 2):
                out[labels == lbl] = 0.0
                continue
        else:
            # For descender letters (g, p, q, y, f, x), keep broken strokes closely hugging
            # the primary stroke, but strip disconnected line-below blobs touching bottom edge
            # or separated by a clear whitespace gap below the primary stroke / baseline.
            if ly >= int(round(bl_i)) + max(2, int(round(0.10 * body_h))):
                gap_below_primary = ly - primary_bot
                if ly1 >= h - 2 or gap_below_primary >= sub_gap_min:
                    out[labels == lbl] = 0.0
                    continue

        # Disconnected component clipped at the very top edge far above body band -> line-above descender!
        if ly <= 1 and ly1 <= sup_cut:
            out[labels == lbl] = 0.0
            continue

    return out


# ---------------------------------------------------------------------------
# Stage B & C: Monotonic Word-Level Gate + Character-Level DP Aligner
# ---------------------------------------------------------------------------


_ABBREV_COMBINING_RE = re.compile(r"[\u0303\u0304\u0305\u033e\u1dc0-\u1dff]")


def _parse_gt_tokens(text: str, *, preserve_diacritics: bool = False) -> list[dict[str, Any]] | None:
    """Parse GT line text into visual tokens; return None if line has editorial markup.

    When `preserve_diacritics=True`, preserves NFC-precomposed accented base letters (e.g.
    `ā`, `é`, `ά`, `ῆ`, `ἀ`) so `_harvest_diacritic_bank()` can extract 100% real scribe-drawn
    accents and breathings before falling back to quill-nib stroke synthesis.
    """
    if not text or _EDITORIAL_NOISE_RE.search(text):
        return None
    raw_tokens = text.strip().split()
    if not raw_tokens:
        return None

    parsed: list[dict[str, Any]] = []
    for tok in raw_tokens:
        has_abbrev_mark = bool(_ABBREV_COMBINING_RE.search(unicodedata.normalize("NFD", tok)))
        if preserve_diacritics:
            nfc_tok = unicodedata.normalize("NFC", tok)
            letters = [ch for ch in nfc_tok if unicodedata.category(ch).startswith("L")]
            has_punct = has_abbrev_mark or (len(letters) != len(nfc_tok))
        else:
            stripped = strip_combining_marks(tok)
            letters = [ch for ch in stripped if _is_base_letter(ch)]
            has_punct = has_abbrev_mark or (len(letters) != len(stripped))
        if not letters:
            # Standalone punctuation token like ':' or '·' makes word-count mapping ambiguous
            return None
        clean_letters = "".join(letters)
        parsed.append(
            {
                "raw": tok,
                "letters": clean_letters,
                "has_punct": has_punct,
                "width_prior": sum(
                    char_width_prior(strip_combining_marks(c)[:1] or c) for c in clean_letters
                ),
            }
        )
    return parsed


def _find_ink_gaps(col_ink: np.ndarray, x_start: int, x_end: int) -> list[tuple[int, int, float]]:
    """Return all candidate white/valley gaps `(gx0, gx1, min_norm_ink)` inside `[x_start, x_end]`."""
    sub = col_ink[x_start : x_end + 1]
    pos = sub[sub > 1e-4]
    if pos.size < 6:
        return []
    scale = float(np.percentile(pos, 80))
    if scale < 1e-4:
        return []
    norm = sub / scale

    # Zero / near-zero valley columns in thresholded body projection
    is_gap = norm <= 0.085
    gaps: list[tuple[int, int, float]] = []
    i = 0
    n = len(is_gap)
    while i < n:
        if is_gap[i]:
            j = i
            while j < n and is_gap[j]:
                j += 1
            # Ignore leading/trailing margin gaps
            if i > 0 and j < n:
                gaps.append((x_start + i, x_start + j, float(np.min(norm[i:j]))))
            i = j
        else:
            i += 1
    return gaps


def _align_words_monotonic(
    col_ink: np.ndarray,
    gt_tokens_vis: list[dict[str, Any]],
    body_h: float,
    *,
    is_rtl: bool = False,
) -> tuple[list[tuple[int, int]], list[bool], float, float] | None:
    """Align visual ink spans to `gt_tokens_vis` (already in left-to-right visual order).

    Returns `(word_spans, word_ok_flags, median_word_gap_px, alignment_score)` or `None`.
    Individual words with extreme justification dilation (e.g. flush-left Hebrew dilated `ר/ד`)
    or medieval abbreviations (`propter` -> `pp`) are flagged `word_ok=False` so clean words
    on the same line still harvest cleanly without corrupting alignment.
    """
    nz = np.nonzero(col_ink > max(0.05, 0.05 * float(np.max(col_ink))))[0]
    if nz.size < 12:
        return None
    x_start, x_end = int(nz[0]), int(nz[-1])
    total_vis_w = float(x_end - x_start + 1)
    if total_vis_w < max(20.0, body_h * 0.7):
        return None

    n_words = len(gt_tokens_vis)
    gt_priors = np.asarray([max(0.5, float(t["width_prior"])) for t in gt_tokens_vis], dtype=np.float64)
    gt_sum = float(np.sum(gt_priors))
    if gt_sum <= 0.0:
        return None

    if n_words == 1:
        # Reject if there is a massive internal gap suggesting multiple words
        gaps = _find_ink_gaps(col_ink, x_start, x_end)
        est_pitch = total_vis_w / max(1.0, gt_sum)
        if any((g1 - g0) > max(14.0, 1.85 * est_pitch) for g0, g1, _ in gaps):
            return None
        return [(x_start, x_end + 1)], [True], max(10.0, est_pitch * 0.72), 0.90

    gaps = _find_ink_gaps(col_ink, x_start, x_end)
    n_needed = n_words - 1
    if len(gaps) < n_needed:
        return None

    # Estimate expected character pitch to set sensible minimum word-gap width
    est_pitch = total_vis_w / max(1.0, gt_sum + 0.75 * n_needed)
    min_word_gap = max(2.0, 0.22 * est_pitch)

    cand_gaps = [g for g in gaps if (g[1] - g[0]) >= min_word_gap]
    if len(cand_gaps) < n_needed:
        cand_gaps = sorted(gaps, key=lambda g: -(g[1] - g[0]))[: max(n_needed + 6, n_needed * 2)]
        cand_gaps.sort(key=lambda g: g[0])
    elif len(cand_gaps) > max(28, n_needed * 5):
        cand_gaps = sorted(cand_gaps, key=lambda g: -(g[1] - g[0]))[: max(28, n_needed * 5)]
        cand_gaps.sort(key=lambda g: g[0])

    M = len(cand_gaps)
    if M < n_needed:
        return None

    gap_widths = np.asarray([float(g[1] - g[0]) for g in cand_gaps], dtype=np.float64)
    # Use 90th percentile instead of max so one huge hemistich caesura doesn't crush normal word gaps
    ref_gw = max(4.0, float(np.percentile(gap_widths, 90)))
    gap_scores = np.clip(gap_widths / ref_gw, 0.05, 1.0)
    gt_fracs = gt_priors / gt_sum

    INF = 1e18
    dp = np.full((n_needed + 1, M), INF, dtype=np.float64)
    parent = np.full((n_needed + 1, M), -1, dtype=np.int32)

    est_gap_total = float(np.sum(np.sort(gap_widths)[-n_needed:]))
    est_words_total = max(12.0, total_vis_w - est_gap_total)

    # Allow wider tolerance on flush-left Hebrew word (visual idx 0) where scribes stretch justification letters
    tol_word0 = 1.05 if is_rtl else 0.78

    exp_w0 = gt_fracs[0] * est_words_total
    for j in range(M - n_needed + 1):
        w0 = float(cand_gaps[j][0] - x_start)
        if w0 < max(4.0, 0.32 * exp_w0):
            continue
        ratio_err = abs(math.log(max(1.0, w0) / max(1.0, exp_w0)))
        if ratio_err > tol_word0:
            continue
        gap_pen = 0.65 * (1.0 - gap_scores[j])
        dp[1, j] = ratio_err * ratio_err * 2.0 + gap_pen

    for k in range(2, n_needed + 1):
        exp_wk = gt_fracs[k - 1] * est_words_total
        for j in range(k - 1, M - (n_needed - k)):
            best_val = INF
            best_p = -1
            gx0 = cand_gaps[j][0]
            gap_pen = 0.65 * (1.0 - gap_scores[j])
            for p in range(k - 2, j):
                if dp[k - 1, p] >= INF * 0.5:
                    continue
                wk = float(gx0 - cand_gaps[p][1])
                if wk < max(4.0, 0.32 * exp_wk):
                    continue
                ratio_err = abs(math.log(max(1.0, wk) / max(1.0, exp_wk)))
                if ratio_err > 0.78:
                    continue
                cand_val = dp[k - 1, p] + ratio_err * ratio_err * 2.0 + gap_pen
                if cand_val < best_val:
                    best_val = cand_val
                    best_p = p
            dp[k, j] = best_val
            parent[k, j] = best_p

    exp_wlast = gt_fracs[-1] * est_words_total
    best_final = INF
    best_last_j = -1
    for j in range(n_needed - 1, M):
        if dp[n_needed, j] >= INF * 0.5:
            continue
        wlast = float(x_end + 1 - cand_gaps[j][1])
        if wlast < max(4.0, 0.32 * exp_wlast):
            continue
        ratio_err = abs(math.log(max(1.0, wlast) / max(1.0, exp_wlast)))
        if ratio_err > 0.78:
            continue
        tot = dp[n_needed, j] + ratio_err * ratio_err * 2.0
        if tot < best_final:
            best_final = tot
            best_last_j = j

    if best_last_j < 0:
        return None

    chosen_idx: list[int] = [0] * n_needed
    cur = best_last_j
    for k in range(n_needed, 0, -1):
        chosen_idx[k - 1] = cur
        cur = int(parent[k, cur])

    chosen_gaps = [cand_gaps[i] for i in chosen_idx]
    spans: list[tuple[int, int]] = []
    prev_x = x_start
    for g0, g1, _ in chosen_gaps:
        spans.append((prev_x, g0))
        prev_x = g1
    spans.append((prev_x, x_end + 1))

    # Strict Word-Level Alignment Gate using robust median pitch (immune to 1 dilated/abbreviated word!)
    vis_widths = np.asarray([float(max(1, s1 - s0)) for s0, s1 in spans], dtype=np.float64)
    per_word_pitch = vis_widths / gt_priors
    med_pitch = float(np.median(per_word_pitch))
    if med_pitch < 0.25 * body_h or med_pitch > 1.50 * body_h:
        return None

    word_ratios = per_word_pitch / max(1e-4, med_pitch)
    word_ok = [bool(0.75 <= float(r_i) <= 1.32) for r_i in word_ratios]
    # Require majority of words on the line to have consistent character pitch
    if sum(word_ok) < max(1, int(math.ceil(n_words * 0.60))):
        return None

    # Median relative error over clean words must be tight
    clean_errs = [abs(float(r_i) - 1.0) for r_i, ok in zip(word_ratios, word_ok) if ok]
    mean_clean_err = float(np.mean(clean_errs)) if clean_errs else 1.0
    if mean_clean_err > 0.20:
        return None

    chosen_gws = np.asarray([float(g1 - g0) for g0, g1, _ in chosen_gaps], dtype=np.float64)
    med_word_gap = float(np.median(chosen_gws))
    chosen_set = set(chosen_idx)
    unchosen_gws = [float(cand_gaps[i][1] - cand_gaps[i][0]) for i in range(M) if i not in chosen_set]
    if unchosen_gws and max(unchosen_gws) > max(med_word_gap * 2.1, med_pitch * 1.9):
        return None

    align_score = float(max(0.0, min(1.0, 1.0 - mean_clean_err * 2.5)))
    return spans, word_ok, med_word_gap, align_score


def _build_dp_strip_templates(
    canonical_masks: dict[str, np.ndarray],
    body_h: float,
    *,
    strip_h: int = 16,
) -> dict[str, np.ndarray]:
    """Project canonical `(64, 64)` letter templates into compact `(strip_h, tw)` body strips for 2D template-guided DP.

    Vertical band matches Pass 2's `body_slice` (`y_top - 0.14*body_h .. y_bot + 0.14*body_h`),
    and horizontal scale matches `body_h / CANONICAL_CONSENSUS_BODY_H` 1:1 so `cv2.matchTemplate`
    operates directly in pixel coordinates of the scale-normalized word image.
    """
    out: dict[str, np.ndarray] = {}
    ay = float(CANONICAL_CONSENSUS_ANCHOR_Y)
    cbh = float(CANONICAL_CONSENSUS_BODY_H)
    ty0 = max(0, int(round(ay - 1.14 * cbh)))
    ty1 = min(CANONICAL_CONSENSUS_SIZE, int(round(ay + 0.14 * cbh)))
    if ty1 - ty0 < 8:
        return out
    sx = max(0.35, float(body_h) / cbh)

    for ch, m64 in canonical_masks.items():
        if m64 is None or m64.shape != (CANONICAL_CONSENSUS_SIZE, CANONICAL_CONSENSUS_SIZE):
            continue
        band = np.clip(m64[ty0:ty1, :].astype(np.float32), 0.0, 1.0)
        col_max = np.max(band, axis=0)
        nz = np.nonzero(col_max >= 0.16)[0]
        if nz.size < 3:
            continue
        x0 = max(0, int(nz[0]) - 1)
        x1 = min(CANONICAL_CONSENSUS_SIZE, int(nz[-1]) + 2)
        crop = band[:, x0:x1]
        tw = max(4, min(int(round(body_h * 2.4)), int(round(crop.shape[1] * sx))))
        if tw < 4:
            continue
        interp = cv2.INTER_AREA if strip_h < crop.shape[0] else cv2.INTER_LINEAR
        t16 = cv2.resize(crop, (tw, int(strip_h)), interpolation=interp).astype(np.float32)
        if float(np.std(t16)) > 1e-3:
            out[ch] = t16
    return out


def _segment_word_chars_dp(
    word_alpha_body: np.ndarray,
    chars_vis: str,
    body_h: float,
    *,
    char_templates_16: dict[str, np.ndarray] | None = None,
    char_width_overrides: dict[str, float] | None = None,
    lambda_tmpl: float = 2.4,
) -> tuple[list[tuple[int, int]], list[float], float] | None:
    """Monotonic character-level DP inside a single matched visual word.

    Uses:
      (a) Vertical ink-projection valley depth (strongly penalizing cuts through dense ink),
      (b) Character-class (or scribe-learned Pass-2B) relative width priors,
      (c) Non-empty ink mass per character slice & consistent stroke pitch,
      (d) Optional Pass-2B 2D shape-template normalized cross-correlation (`cv2.matchTemplate`)
          so touching letters (like Gothic `e`+`x` or `m`+`n`) split cleanly at their true
          paleographic boundary even when no white valley exists.

    Returns `(char_spans_local, char_confs, mean_cut_density)` or `None` if gated out.
    """
    K = len(chars_vis)
    h, w = word_alpha_body.shape[:2]
    if K == 0 or w < max(4, K * 3) or h < 6:
        return None

    body_clean = np.where(word_alpha_body > 0.14, word_alpha_body, 0.0)
    col_raw = np.sum(body_clean, axis=0).astype(np.float64)
    pos = col_raw[col_raw > 1e-4]
    if pos.size < max(4, K * 2):
        return None

    # Tightly trim leading/trailing empty columns of this word
    nz = np.nonzero(col_raw > max(0.04, 0.03 * float(np.percentile(pos, 75))))[0]
    if nz.size < max(4, K * 2):
        return None
    trim_l, trim_r = int(nz[0]), int(nz[-1]) + 1
    W = trim_r - trim_l
    if W < max(4, K * 3):
        return None

    if K == 1:
        # Single-letter word: check plausible width
        if W < max(3, int(0.18 * body_h)) or W > int(2.2 * body_h):
            return None
        return [(trim_l, trim_r)], [0.88], 0.0

    def _eff_prior(c: str) -> float:
        base_p = char_width_prior(c)
        if char_width_overrides and c in char_width_overrides:
            return float(0.65 * float(char_width_overrides[c]) + 0.35 * base_p)
        return base_p

    priors = np.asarray([_eff_prior(c) for c in chars_vis], dtype=np.float64)
    prior_sum = float(np.sum(priors))
    unit_px = W / max(0.5, prior_sum)

    # Plausible pitch relative to body height (rejects abbreviated words or wildly stretched words!)
    if unit_px < 0.24 * body_h or unit_px > 1.55 * body_h:
        return None
    exp_w = priors * unit_px

    # Optional Pass-2B 2D shape-template correlation maps (`score_by_center[ch][x] in [-1, 1]`)
    tmpl_center_scores: dict[str, np.ndarray] = {}
    if char_templates_16 and lambda_tmpl > 0.0:
        word_sub = body_clean[:, trim_l:trim_r].astype(np.float32)
        strip_h = 16
        word_16 = cv2.resize(
            word_sub,
            (W, strip_h),
            interpolation=cv2.INTER_AREA if strip_h < word_sub.shape[0] else cv2.INTER_LINEAR,
        ).astype(np.float32)
        if float(np.std(word_16)) > 1e-3:
            k_dil = np.ones((1, 5), dtype=np.uint8)
            for ch_u in set(chars_vis):
                t16 = char_templates_16.get(ch_u)
                if t16 is None or t16.shape[0] != strip_h:
                    continue
                tw = int(t16.shape[1])
                if tw < 4 or tw > W + 12:
                    continue
                pad_x = max(8, tw // 2 + 2)
                w_pad = np.pad(word_16, ((0, 0), (pad_x, pad_x)), mode="constant", constant_values=0.0)
                if w_pad.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(w_pad, t16, cv2.TM_CCOEFF_NORMED)
                res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                # ±2 px horizontal micro-shift tolerance so slight slant never drops correlation
                res_tol = cv2.dilate(res, k_dil)[0]
                r_len = int(res_tol.shape[0])
                centers = np.arange(W, dtype=np.int32) + pad_x - (tw // 2)
                centers = np.clip(centers, 0, max(0, r_len - 1))
                tmpl_center_scores[ch_u] = res_tol[centers].astype(np.float64)

    sub_col = col_raw[trim_l:trim_r]
    p85 = float(np.percentile(sub_col[sub_col > 1e-4], 85)) if np.any(sub_col > 1e-4) else 1.0
    col_norm = np.clip(sub_col / max(1e-4, p85), 0.0, 2.0)

    # Valley cut cost at boundary x in [0..W]: evaluate minimum across [x-1, x] so exact crack wins
    cut_dens = np.zeros(W + 1, dtype=np.float64)
    for x in range(1, W):
        c_here = min(col_norm[x - 1], col_norm[x])
        c_avg = 0.5 * (col_norm[x - 1] + col_norm[x])
        cut_dens[x] = 0.65 * c_here + 0.35 * c_avg

    # Prefix sum of ink mass for O(1) non-empty slice checks
    ink_prefix = np.concatenate([[0.0], np.cumsum(col_norm)])
    mean_col_ink = max(0.05, float(ink_prefix[-1]) / float(W))

    # DP table: dp[k, x] = min cost to place first k chars ending at x (0..W)
    INF = 1e18
    dp = np.full((K + 1, W + 1), INF, dtype=np.float64)
    parent = np.full((K + 1, W + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0

    # Precompute cumulative min/max feasible x bounds to keep DP super fast
    # Wide 3-minim letters (m/w/M/W) keep >= 0.62 * ew and standard 2-minim letters (u/n/a/o/h/...)
    # keep >= 0.60 * ew so DP never splits a 2-minim 'u' down its center valley into a 1-minim 'i'!
    w_mins = [
        max(
            3,
            int(
                math.floor(
                    (0.62 if float(priors[i]) >= 1.35 else (0.60 if float(priors[i]) >= 0.90 else 0.48)) * ew
                )
            ),
        )
        for i, ew in enumerate(exp_w)
    ]
    w_maxs = [
        max(w_mins[i] + 2, int(math.ceil((1.78 if chars_vis[i].isupper() else 1.52) * ew)))
        for i, ew in enumerate(exp_w)
    ]
    cum_min = np.concatenate([[0], np.cumsum(w_mins)])
    cum_max = np.concatenate([[0], np.cumsum(w_maxs)])
    rem_min = np.concatenate([np.cumsum(w_mins[::-1])[::-1], [0]])
    rem_max = np.concatenate([np.cumsum(w_maxs[::-1])[::-1], [0]])

    # Cost weights
    lambda_w = 2.6
    lambda_cut = 3.2

    for k in range(1, K + 1):
        ch_k = chars_vis[k - 1]
        sc_vec = tmpl_center_scores.get(ch_k)
        ew = float(exp_w[k - 1])
        w_lo = w_mins[k - 1]
        w_hi = w_maxs[k - 1]
        x_lo = max(int(cum_min[k]), int(W - rem_max[k]))
        x_hi = min(int(cum_max[k]), int(W - rem_min[k]))
        if x_lo > x_hi:
            return None

        inv_ew = 1.0 / max(4.0, ew)
        is_internal_cut = k < K

        for x in range(x_lo, x_hi + 1):
            px_lo = max(0, x - w_hi)
            px_hi = min(x - w_lo, W)
            if px_lo > px_hi:
                continue

            prev_costs = dp[k - 1, px_lo : px_hi + 1]
            if float(np.min(prev_costs)) >= INF * 0.5:
                continue

            px_arr = np.arange(px_lo, px_hi + 1, dtype=np.int32)
            seg_ws = (x - px_arr).astype(np.float64)
            w_cost = lambda_w * (((seg_ws - ew) * inv_ew) ** 2)

            # Penalize nearly empty slices so narrow letters don't land in empty space
            seg_ink = (ink_prefix[x] - ink_prefix[px_lo : px_hi + 1]) / np.maximum(1.0, seg_ws)
            empty_pen = np.where(seg_ink < 0.16 * mean_col_ink, 6.0, 0.0)

            t_cost: Any = 0.0
            if sc_vec is not None:
                mids = np.clip((px_arr + x) >> 1, 0, W - 1)
                t_cost = float(lambda_tmpl) * np.clip(1.0 - sc_vec[mids], 0.0, 1.5)

            v_cost = 0.0
            if is_internal_cut:
                cd = cut_dens[x]
                # Nonlinear penalty: 0 for true white valleys, steep penalty for cutting vertical stems
                v_cost = lambda_cut * (cd ** 1.35) + (4.5 if cd > 0.72 else 0.0)

            total = prev_costs + w_cost + empty_pen + t_cost + v_cost
            bi = int(np.argmin(total))
            dp[k, x] = float(total[bi])
            parent[k, x] = int(px_lo + bi)

    if dp[K, W] >= INF * 0.5:
        return None

    # Backtrack optimal character boundaries
    cuts = [0] * (K + 1)
    cuts[K] = W
    cur_x = W
    for k in range(K, 0, -1):
        prev_x = int(parent[k, cur_x])
        if prev_x < 0:
            return None
        cuts[k - 1] = prev_x
        cur_x = prev_x

    internal_cut_dens = [float(cut_dens[cuts[i]]) for i in range(1, K)]
    mean_cut_d = float(np.mean(internal_cut_dens)) if internal_cut_dens else 0.0
    max_cut_d = float(np.max(internal_cut_dens)) if internal_cut_dens else 0.0

    # Strict cut quality gate: reject words where cuts slice across solid ink
    if mean_cut_d > 0.42 or max_cut_d > 0.88:
        return None

    spans_out: list[tuple[int, int]] = []
    confs_out: list[float] = []
    for i in range(K):
        c0, c1 = cuts[i], cuts[i + 1]
        seg_w = float(c1 - c0)
        seg_ink = float(ink_prefix[c1] - ink_prefix[c0]) / max(1.0, seg_w)
        if seg_ink < 0.12 * mean_col_ink:
            return None
        l_cut = float(cut_dens[c0]) if i > 0 else 0.0
        r_cut = float(cut_dens[c1]) if i < K - 1 else 0.0
        w_err = abs(seg_w - exp_w[i]) / max(4.0, exp_w[i])
        conf = max(0.05, min(1.0, 1.0 - 0.55 * max(l_cut, r_cut) - 0.35 * w_err))
        spans_out.append((trim_l + c0, trim_l + c1))
        confs_out.append(float(conf))

    return spans_out, confs_out, mean_cut_d


# ---------------------------------------------------------------------------
# Stage D: Per-Character 24x24 Medoid Outlier Pruning
# ---------------------------------------------------------------------------


def _embed_glyph_24x24(alpha_u8: np.ndarray) -> np.ndarray:
    """Embed a glyph alpha bitmap into an aspect-preserving centered 24x24 float32 patch."""
    h, w = alpha_u8.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((24, 24), dtype=np.float32)
    scale = 20.0 / float(max(h, w))
    nw = max(1, min(22, int(round(w * scale))))
    nh = max(1, min(22, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(alpha_u8.astype(np.float32) / 255.0, (nw, nh), interpolation=interp)
    canvas = np.zeros((24, 24), dtype=np.float32)
    y0 = (24 - nh) // 2
    x0 = (24 - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _glyph_edge_sharpness(alpha_u8: np.ndarray) -> float:
    """Scale- and darkness-invariant ink-edge sharpness metric (`p90(|grad(alpha)|) / p95(alpha)`)."""
    if alpha_u8.size < 16 or alpha_u8.shape[0] < 4 or alpha_u8.shape[1] < 3:
        return 0.0
    af = alpha_u8.astype(np.float32) / 255.0
    ink = af > 0.12
    if int(np.count_nonzero(ink)) < 6:
        return 0.0
    gx = cv2.Sobel(af, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(af, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    grad = np.hypot(gx, gy)
    peak = max(0.25, float(np.percentile(af[ink], 95)))
    edge_g = float(np.percentile(grad[ink], 90))
    return float(edge_g / peak)


def _harmonize_glyph_sharpness(
    alpha_u8: np.ndarray,
    target_sharpness: float,
    *,
    max_amount: float = 0.55,
) -> tuple[np.ndarray, bool]:
    """Apply mild, halo-free alpha-space unsharp masking ONLY to noticeably soft/low-DPI glyphs."""
    cur_sh = _glyph_edge_sharpness(alpha_u8)
    if cur_sh <= 1e-4 or cur_sh >= float(target_sharpness) * 0.88:
        return alpha_u8, False
    deficit = (float(target_sharpness) - cur_sh) / max(0.15, float(target_sharpness))
    amount = max(0.18, min(float(max_amount), 0.78 * deficit))
    af = alpha_u8.astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(af, (0, 0), sigmaX=1.15, sigmaY=1.15)
    sharp = np.clip(af + amount * (af - blur), 0.0, 1.0)
    # Strict zero-ink mask prevents any background ringing halo outside real strokes
    sharp = np.where(af >= 0.06, sharp, 0.0)
    return np.clip(np.round(sharp * 255.0), 0, 255).astype(np.uint8), True


def _harmonize_glyph_tonal_curve(
    alpha_u8: np.ndarray,
    target_p50: float = 0.72,
    *,
    pull: float = 0.65,
    gamma_bounds: tuple[float, float] = (0.65, 1.48),
) -> tuple[np.ndarray, bool]:
    """Gently nudge a glyph's ink optical-density curve (peak + midtone gamma) toward the bank target.

    First normalizes the stroke peak (`p92`) smoothly into `[0.88, 0.98]`, then solves the
    bounded midtone gamma `g = log(target_p50) / log(cur_p50)` blended by `pull` so pale/washed
    variants and ultra-heavy variants share the same coherent tonal region without losing natural
    stroke gradation or introducing background artifacts (`alpha == 0` stays strictly `0`).
    """
    af = alpha_u8.astype(np.float32) / 255.0
    ink = af > 0.14
    if int(np.count_nonzero(ink)) < 8:
        return alpha_u8, False

    vals = af[ink]
    p92 = float(np.percentile(vals, 92))
    if p92 < 0.18:
        return alpha_u8, False

    # Gentle peak alignment (65% toward 0.94 so natural pressure variation survives)
    norm_scale = 1.0 + pull * ((0.94 / max(0.22, p92)) - 1.0)
    norm_scale = max(0.75, min(1.55, norm_scale))
    adj = np.clip(af * norm_scale, 0.0, 1.0)

    ink_adj = adj[ink]
    cur_p50 = float(np.median(ink_adj))
    tgt = max(0.45, min(0.86, float(target_p50)))
    if abs(cur_p50 - tgt) < 0.03 and abs(norm_scale - 1.0) < 0.04:
        return alpha_u8, False

    # Solve midtone gamma and blend gently toward 1.0 so we never clip natural ink texture
    raw_gamma = math.log(max(0.08, tgt)) / math.log(max(0.08, min(0.96, cur_p50)))
    eff_gamma = 1.0 + pull * (raw_gamma - 1.0)
    eff_gamma = max(float(gamma_bounds[0]), min(float(gamma_bounds[1]), eff_gamma))

    curved = np.where(af > 0.0, np.power(np.clip(adj, 0.0, 1.0), eff_gamma), 0.0)
    return np.clip(np.round(curved * 255.0), 0, 255).astype(np.uint8), True


def _sample_harmonized_ink_bgr(
    base_bgr: tuple[int, int, int],
    rng: random.Random,
    *,
    lab_jitter: float = 2.5,
    sat_jitter: float = 0.08,
) -> tuple[int, int, int]:
    """Sample a gently perturbed ink color inside the same CIE L*a*b* & HSV saturation region."""
    if lab_jitter <= 0.05 and sat_jitter <= 0.005:
        return (int(base_bgr[0]), int(base_bgr[1]), int(base_bgr[2]))
    px = np.array([[[int(base_bgr[0]), int(base_bgr[1]), int(base_bgr[2])]]], dtype=np.uint8)
    lab = cv2.cvtColor(px, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[0, 0, 0] = np.clip(lab[0, 0, 0] + rng.gauss(0.0, lab_jitter * 1.15), 8.0, 145.0)
    lab[0, 0, 1] = np.clip(lab[0, 0, 1] + rng.gauss(0.0, lab_jitter * 0.65), 112.0, 165.0)
    lab[0, 0, 2] = np.clip(lab[0, 0, 2] + rng.gauss(0.0, lab_jitter * 0.80), 116.0, 168.0)
    bgr_jit = cv2.cvtColor(np.round(lab).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if sat_jitter > 0.005:
        hsv = cv2.cvtColor(bgr_jit, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[0, 0, 1] = np.clip(hsv[0, 0, 1] * rng.uniform(1.0 - sat_jitter, 1.0 + sat_jitter), 0.0, 220.0)
        bgr_jit = cv2.cvtColor(np.round(hsv).astype(np.uint8), cv2.COLOR_HSV2BGR)
    return (int(bgr_jit[0, 0, 0]), int(bgr_jit[0, 0, 1]), int(bgr_jit[0, 0, 2]))


def _prune_char_outliers_medoid(
    candidates: list[AllographGlyph],
    *,
    outlier_prune_frac: float = 0.18,
    max_variants_per_char: int = 32,
) -> tuple[list[AllographGlyph], int]:
    """Prune misaligned outliers per character via 24x24 cosine+L1+aspect medoid distance.

    Returns `(kept_glyphs, pruned_count)`.
    """
    n = len(candidates)
    if n == 0:
        return [], 0
    if n < 5:
        kept = sorted(candidates, key=lambda g: -g.confidence)[:max_variants_per_char]
        return kept, max(0, n - len(kept))

    # Build 24x24 normalized feature vectors + aspect ratios + baseline-normalized height
    feats = np.stack([_embed_glyph_24x24(g.alpha).ravel() for g in candidates], axis=0)  # (n, 576)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    unit_feats = feats / np.maximum(norms, 1e-6)

    aspects = np.asarray(
        [float(max(1, g.alpha.shape[1])) / float(max(1, g.alpha.shape[0])) for g in candidates],
        dtype=np.float64,
    )
    heights = np.asarray([max(1.0, float(g.alpha.shape[0])) for g in candidates], dtype=np.float64)
    med_h = float(np.median(heights))
    advances = np.asarray([max(1.0, float(g.advance_px)) for g in candidates], dtype=np.float64)
    med_adv = float(np.median(advances))

    # Pairwise distance matrix: 0.55 * cosine_dist + 0.35 * mean_L1 + 0.10 * |log(aspect_i/aspect_j)|
    cos_sim = np.clip(unit_feats @ unit_feats.T, -1.0, 1.0)
    cos_dist = 1.0 - cos_sim
    # Vectorized L1 distance (fast because n is typically 5..250; cap pairwise matrix if huge)
    if n > 260:
        # Pre-select top 260 by confidence to keep O(n^2) instantaneous on CPU
        top_idx = np.argsort([-g.confidence for g in candidates])[:260]
        sub_cands = [candidates[int(i)] for i in top_idx]
        kept, sub_pruned = _prune_char_outliers_medoid(
            sub_cands,
            outlier_prune_frac=outlier_prune_frac,
            max_variants_per_char=max_variants_per_char,
        )
        return kept, (n - len(kept))

    l1_dist = np.mean(np.abs(feats[:, None, :] - feats[None, :, :]), axis=2)
    # Normalize L1 to roughly [0, 1] scale
    l1_scale = max(0.05, float(np.percentile(l1_dist, 80)))
    l1_norm = np.clip(l1_dist / l1_scale, 0.0, 2.0) * 0.5
    log_asp = np.log(np.maximum(0.05, aspects))
    asp_dist = np.abs(log_asp[:, None] - log_asp[None, :])

    dist_mat = 0.55 * cos_dist + 0.30 * l1_norm + 0.15 * asp_dist
    medoid_idx = int(np.argmin(np.sum(dist_mat, axis=1)))
    d_to_med = dist_mat[:, medoid_idx]

    # Penalize extreme width OR height outliers (prevents tiny dot specks from sneaking past 24x24 scaling!)
    adv_err = np.abs(np.log(advances / max(1.0, med_adv)))
    h_err = np.abs(np.log(heights / max(1.0, med_h)))
    score_dist = d_to_med + 0.25 * adv_err + 0.45 * h_err

    # Prune top `outlier_prune_frac` furthest candidates, plus any extreme outliers or tiny speck crops
    n_keep_prune = max(4, int(round(n * (1.0 - max(0.0, min(0.45, outlier_prune_frac))))))
    order = list(np.argsort(score_dist))
    med_d = float(np.median(score_dist))
    mad_d = float(np.median(np.abs(score_dist - med_d)))
    hard_cap = med_d + max(0.28, 3.0 * mad_d)

    survivors = [
        int(i)
        for i in order[:n_keep_prune]
        if (float(heights[int(i)]) >= 0.48 * med_h)
        and (float(score_dist[int(i)]) <= hard_cap or len(order) <= 5)
    ]
    if len(survivors) < min(4, n):
        non_tiny = [int(i) for i in order if float(heights[int(i)]) >= 0.45 * med_h]
        survivors = non_tiny[: min(4, len(non_tiny))] if non_tiny else [int(i) for i in order[: min(4, n)]]

    # Rank survivors by combined medoid centrality + alignment confidence + edge sharpness, preferring line diversity
    sharp_vals = np.asarray([_glyph_edge_sharpness(g.alpha) for g in candidates], dtype=np.float64)
    med_sh = max(0.30, float(np.median(sharp_vals)))
    ranked = sorted(
        survivors,
        key=lambda i: float(score_dist[i]) - 0.25 * float(candidates[i].confidence) - 0.22 * (float(sharp_vals[i]) / med_sh),
    )

    # Diversity-preserving selection up to `max_variants_per_char`
    selected: list[AllographGlyph] = []
    seen_lines: dict[str, int] = defaultdict(int)
    # First pass: at most 2 variants per line so bank captures broad scribal variation
    for idx in ranked:
        if len(selected) >= max_variants_per_char:
            break
        g = candidates[idx]
        if seen_lines[g.line_id] < 2:
            selected.append(g)
            seen_lines[g.line_id] += 1
    # Second pass: fill remaining slots if needed
    if len(selected) < max_variants_per_char:
        selected_ids = {id(g) for g in selected}
        for idx in ranked:
            if len(selected) >= max_variants_per_char:
                break
            g = candidates[idx]
            if id(g) not in selected_ids:
                selected.append(g)

    pruned_count = max(0, n - len(selected))
    return selected, pruned_count


def _glyph_horizontal_centroid(alpha_f: np.ndarray) -> float:
    """Compute robust horizontal ink center (alpha-weighted median x, resistant to edge bleed)."""
    mask = alpha_f > 0.12
    if np.any(mask):
        col_mass = np.sum(np.where(mask, alpha_f, 0.0), axis=0, dtype=np.float64)
        total = float(np.sum(col_mass))
        if total > 1e-6:
            cum = np.cumsum(col_mass)
            return float(int(np.searchsorted(cum, 0.5 * total)))
    return 0.5 * (alpha_f.shape[1] - 1)


def _project_heatmap_to_canonical(
    heatmap: np.ndarray,
    anchor_x: float,
    anchor_y: float,
    body_h: float,
    *,
    canonical_size: int = CANONICAL_CONSENSUS_SIZE,
    canonical_anchor: tuple[int, int] = (CANONICAL_CONSENSUS_ANCHOR_X, CANONICAL_CONSENSUS_ANCHOR_Y),
    canonical_body_h: float = CANONICAL_CONSENSUS_BODY_H,
) -> np.ndarray:
    """Warp a local consensus heatmap into the canonical `(64, 64)` anchored frame."""
    sc = float(canonical_body_h) / max(8.0, float(body_h))
    cax, cay = float(canonical_anchor[0]), float(canonical_anchor[1])
    M = np.array(
        [
            [sc, 0.0, cax - sc * float(anchor_x)],
            [0.0, sc, cay - sc * float(anchor_y)],
        ],
        dtype=np.float32,
    )
    out = cv2.warpAffine(
        heatmap.astype(np.float32),
        M,
        (canonical_size, canonical_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return np.clip(out, 0.0, 1.0)


def _project_canonical_to_local(
    canon_heatmap: np.ndarray,
    out_w: int,
    out_h: int,
    anchor_x: float,
    anchor_y: float,
    body_h: float,
    *,
    canonical_anchor: tuple[int, int] = (CANONICAL_CONSENSUS_ANCHOR_X, CANONICAL_CONSENSUS_ANCHOR_Y),
    canonical_body_h: float = CANONICAL_CONSENSUS_BODY_H,
) -> np.ndarray:
    """Warp a canonical `(64, 64)` script prior heatmap into a document's local `(out_h, out_w)` frame."""
    sc = max(8.0, float(body_h)) / float(canonical_body_h)
    cax, cay = float(canonical_anchor[0]), float(canonical_anchor[1])
    M = np.array(
        [
            [sc, 0.0, float(anchor_x) - sc * cax],
            [0.0, sc, float(anchor_y) - sc * cay],
        ],
        dtype=np.float32,
    )
    out = cv2.warpAffine(
        canon_heatmap.astype(np.float32),
        M,
        (int(out_w), int(out_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return np.clip(out, 0.0, 1.0)


def _compute_canonical_consensus_map(
    glyphs: Sequence[AllographGlyph],
    *,
    body_h: float,
    max_shift_px: int = 3,
) -> np.ndarray | None:
    """Compute a normalized canonical `(64, 64)` consensus heatmap `M_c` for a group of glyphs."""
    n = len(glyphs)
    if n == 0:
        return None
    alphas_f = [g.alpha.astype(np.float32) / 255.0 for g in glyphs]
    centroids_x = [_glyph_horizontal_centroid(af) for af in alphas_f]

    pad = max_shift_px + 6
    max_left = max(int(math.ceil(cx)) for cx in centroids_x)
    max_right = max(int(math.ceil(g.alpha.shape[1] - cx)) for g, cx in zip(glyphs, centroids_x))
    max_above = max(int(math.ceil(max(0.0, g.baseline_y))) for g in glyphs)
    max_below = max(int(math.ceil(max(0.0, g.alpha.shape[0] - g.baseline_y))) for g in glyphs)

    anchor_x = max_left + pad
    anchor_y = max_above + pad
    W_c = anchor_x + max_right + pad
    H_c = anchor_y + max_below + pad
    if H_c < 6 or W_c < 6 or H_c > 512 or W_c > 512:
        return None

    stack = np.zeros((n, H_c, W_c), dtype=np.float32)
    for i, (g, af, cx) in enumerate(zip(glyphs, alphas_f, centroids_x)):
        gh, gw = af.shape[:2]
        ox = int(round(anchor_x - cx))
        oy = int(round(anchor_y - g.baseline_y))
        dy0, dy1 = max(0, oy), min(H_c, oy + gh)
        dx0, dx1 = max(0, ox), min(W_c, ox + gw)
        if dy1 > dy0 and dx1 > dx0:
            stack[i, dy0:dy1, dx0:dx1] = af[dy0 - oy : dy1 - oy, dx0 - ox : dx1 - ox]

    if n >= 3 and max_shift_px > 0:
        ref = np.median(stack, axis=0)
        if float(np.linalg.norm(ref)) > 1e-4:
            max_dy = min(3, max_shift_px)
            aligned = np.zeros_like(stack)
            for i in range(n):
                cur = stack[i]
                best_sc = -1.0
                bdx, bdy = 0, 0
                for dy in range(-max_dy, max_dy + 1):
                    for dx in range(-max_shift_px, max_shift_px + 1):
                        sy0, sy1 = max(0, -dy), min(H_c, H_c - dy)
                        sx0, sx1 = max(0, -dx), min(W_c, W_c - dx)
                        ry0, ry1 = max(0, dy), min(H_c, H_c + dy)
                        rx0, rx1 = max(0, dx), min(W_c, W_c + dx)
                        sc = float(np.sum(cur[sy0:sy1, sx0:sx1] * ref[ry0:ry1, rx0:rx1]))
                        if sc > best_sc:
                            best_sc = sc
                            bdx, bdy = dx, dy
                sy0, sy1 = max(0, -bdy), min(H_c, H_c - bdy)
                sx0, sx1 = max(0, -bdx), min(W_c, W_c - bdx)
                ry0, ry1 = max(0, bdy), min(H_c, H_c + bdy)
                rx0, rx1 = max(0, bdx), min(W_c, W_c + bdx)
                aligned[i, ry0:ry1, rx0:rx1] = cur[sy0:sy1, sx0:sx1]
            stack = aligned

    presence = np.mean((stack > 0.14).astype(np.float32), axis=0)
    mean_a = np.mean(stack, axis=0)
    m_local = 0.68 * presence + 0.32 * mean_a
    return _project_heatmap_to_canonical(m_local, anchor_x, anchor_y, body_h)


def build_script_consensus_prior(
    banks: Sequence[AllographBank],
    *,
    script: str | None = None,
    max_weight_per_origin: int = 24,
    commercial_safe_only: bool = False,
) -> ScriptConsensusPrior:
    """Pool normalized per-character consensus heatmaps across multiple banks/origins of a script.

    Weights each bank's contribution by `min(n_variants, max_weight_per_origin)` so no single
    large manuscript dominates the generalized script prior. Automatically propagates the strictest
    combined upstream license and refuses non-commercial banks when `commercial_safe_only=True`.
    """
    eff_script = (script or "").strip().lower()
    if not eff_script:
        for b in banks:
            if b.script and b.script != "unknown":
                eff_script = b.script.lower()
                break
        if not eff_script:
            eff_script = "unknown"

    accum: dict[str, np.ndarray] = {}
    weight_sum: dict[str, float] = defaultdict(float)
    sample_counts: dict[str, int] = defaultdict(int)
    origin_counts: dict[str, int] = defaultdict(int)
    bank_ids: list[str] = []
    used_licenses: list[str] = []
    used_attrs: list[dict[str, str]] = []

    for bank in banks:
        if eff_script != "unknown" and bank.script.lower() not in {eff_script, "unknown"}:
            continue
        if commercial_safe_only and not (bank.commercial_safe and is_license_commercial_safe(bank.license)):
            raise ValueError(
                f"Bank '{bank.bank_id}' has non-commercial/unverified license '{bank.license}' "
                f"and cannot be included when commercial_safe_only=True"
            )
        bank_ids.append(bank.bank_id)
        used_licenses.append(bank.license)
        used_attrs.extend(bank.source_attributions)
        body_h = max(16.0, float(bank.harvest_stats.get("canonical_body_height_px") or (bank.median_line_height_px / 1.65)))
        chars = set(bank.consensus_masks.keys()) | set(bank.glyphs_by_char.keys())
        for ch in chars:
            glist = bank.glyphs_by_char.get(ch) or []
            n_g = len(glist)
            cm = bank.consensus_masks.get(ch)
            if cm is None and n_g > 0:
                cm = _compute_canonical_consensus_map(glist, body_h=body_h)
            if cm is None or cm.shape != (CANONICAL_CONSENSUS_SIZE, CANONICAL_CONSENSUS_SIZE):
                continue
            w = float(min(max(1, n_g), max(1, int(max_weight_per_origin))))
            if ch not in accum:
                accum[ch] = np.zeros((CANONICAL_CONSENSUS_SIZE, CANONICAL_CONSENSUS_SIZE), dtype=np.float64)
            accum[ch] += cm.astype(np.float64) * w
            weight_sum[ch] += w
            sample_counts[ch] += max(1, n_g)
            origin_counts[ch] += 1

    masks_out: dict[str, np.ndarray] = {}
    for ch, acc in accum.items():
        ws = max(1e-6, weight_sum[ch])
        masks_out[ch] = np.clip((acc / ws).astype(np.float32), 0.0, 1.0)

    comb_lic, comb_safe = combine_licenses(used_licenses)
    return ScriptConsensusPrior(
        script=eff_script,
        masks_by_char=masks_out,
        sample_counts=dict(sample_counts),
        origin_counts=dict(origin_counts),
        source_bank_ids=bank_ids,
        license=comb_lic,
        commercial_safe=comb_safe,
        source_attributions=_dedupe_attributions(used_attrs),
    )


def _apply_consensus_envelope_mask(
    glyphs: list[AllographGlyph],
    *,
    char: str = "",
    body_h: float = 40.0,
    script_prior: ScriptConsensusPrior | None = None,
    min_group_size: int = 5,
    prior_blend_threshold: int = 10,
    prior_k: float = 6.0,
    consensus_low_thresh: float = 0.26,
    dilate_radius_px: int = 3,
    max_shift_px: int = 4,
) -> tuple[list[AllographGlyph], int, np.ndarray | None, str]:
    """Hierarchical (Document-First + Empirical Bayes Script-Prior Fallback) consensus trimming.

    Document-First Blending Rule:
      - If `n_doc >= prior_blend_threshold` (default 10): use 100% document-specific `M_doc`
        (`mode="doc_only"`), preserving that scribe's unique slant, width, and flourishes untouched.
      - Else if `script_prior` contains `char`: blend via Empirical Bayes shrinkage
        `w_doc = n_doc / (n_doc + prior_k)` -> `M_eff = w_doc * M_doc + (1 - w_doc) * M_script`
        (`mode="prior_blended"`), cleanly de-bleeding even rare letters with `n_doc = 1..9`!
      - Else if `n_doc >= min_group_size` (default 5): use 100% `M_doc` (`mode="doc_only"`).
      - Else: safely skip trimming (`mode="skipped"`) while still returning canonical `M_doc`.

    Returns `(trimmed_glyphs, trimmed_count, canonical_m_doc, mode)`.
    """
    n = len(glyphs)
    if n == 0:
        return [], 0, None, "skipped"

    ch_key = char or glyphs[0].char
    prior_canon = (
        script_prior.masks_by_char.get(ch_key)
        if (script_prior is not None and ch_key in script_prior.masks_by_char)
        else None
    )

    # Step 1: Compute per-glyph horizontal ink centroid and baseline anchor
    alphas_f = [g.alpha.astype(np.float32) / 255.0 for g in glyphs]
    centroids_x = [_glyph_horizontal_centroid(af) for af in alphas_f]

    # Compute shared canvas bounds accommodating all glyphs + micro-shift + prior margin
    pad = max_shift_px + dilate_radius_px + max(6, int(round(body_h * 0.25)))
    max_left = max(int(math.ceil(cx)) for cx in centroids_x)
    max_right = max(int(math.ceil(g.alpha.shape[1] - cx)) for g, cx in zip(glyphs, centroids_x))
    max_above = max(int(math.ceil(max(0.0, g.baseline_y))) for g in glyphs)
    max_below = max(int(math.ceil(max(0.0, g.alpha.shape[0] - g.baseline_y))) for g in glyphs)

    anchor_x = max_left + pad
    anchor_y = max_above + pad
    W_c = anchor_x + max_right + pad
    H_c = anchor_y + max_below + pad
    if H_c < 8 or W_c < 8 or H_c > 512 or W_c > 512:
        return list(glyphs), 0, None, "skipped"

    # Step 2: Initial placement onto shared canvas
    stack = np.zeros((n, H_c, W_c), dtype=np.float32)
    base_offsets: list[tuple[int, int]] = []
    for i, (g, af, cx) in enumerate(zip(glyphs, alphas_f, centroids_x)):
        gh, gw = af.shape[:2]
        ox = int(round(anchor_x - cx))
        oy = int(round(anchor_y - g.baseline_y))
        base_offsets.append((ox, oy))
        dy0, dy1 = max(0, oy), min(H_c, oy + gh)
        dx0, dx1 = max(0, ox), min(W_c, ox + gw)
        if dy1 > dy0 and dx1 > dx0:
            stack[i, dy0:dy1, dx0:dx1] = af[dy0 - oy : dy1 - oy, dx0 - ox : dx1 - ox]

    # Project generalized script prior into this document's local canvas frame (if available)
    prior_local: np.ndarray | None = None
    if prior_canon is not None:
        prior_local = _project_canonical_to_local(
            prior_canon,
            W_c,
            H_c,
            anchor_x,
            anchor_y,
            body_h,
            canonical_anchor=script_prior.anchor_xy if script_prior is not None else (CANONICAL_CONSENSUS_ANCHOR_X, CANONICAL_CONSENSUS_ANCHOR_Y),
            canonical_body_h=script_prior.canonical_body_h if script_prior is not None else CANONICAL_CONSENSUS_BODY_H,
        )

    # Decide hierarchical mode BEFORE micro-shift alignment so rare letters (n < 5) align to prior!
    if n >= prior_blend_threshold:
        mode = "doc_only"
        w_doc = 1.0
    elif prior_local is not None:
        mode = "prior_blended"
        w_doc = float(n) / float(n + max(0.5, float(prior_k)))
    elif n >= min_group_size:
        mode = "doc_only"
        w_doc = 1.0
    else:
        mode = "skipped"
        w_doc = 1.0

    # Step 3: Micro-shift alignment against robust target (document median, or script prior for rare n < 4)
    if mode == "prior_blended" and n < 5 and prior_local is not None:
        ref = prior_local
    else:
        ref = np.median(stack, axis=0)

    ref_norm = float(np.linalg.norm(ref))
    shifts: list[tuple[int, int]] = [(0, 0)] * n
    if ref_norm > 1e-4 and max_shift_px > 0 and (n >= 3 or (mode == "prior_blended" and prior_local is not None)):
        # Allow enough horizontal travel to recover from one-sided neighbor bleed shifting the initial center
        eff_max_dx = max(max_shift_px, min(10, int(round(0.20 * body_h)))) + (
            2 if (mode == "prior_blended" and n < 5) else 0
        )
        max_dy = min(3, max_shift_px)
        aligned = np.zeros_like(stack)
        for i in range(n):
            cur = stack[i]
            best_score = -1.0
            best_dx, best_dy = 0, 0
            for dy in range(-max_dy, max_dy + 1):
                for dx in range(-eff_max_dx, eff_max_dx + 1):
                    sy0, sy1 = max(0, -dy), min(H_c, H_c - dy)
                    sx0, sx1 = max(0, -dx), min(W_c, W_c - dx)
                    ry0, ry1 = max(0, dy), min(H_c, H_c + dy)
                    rx0, rx1 = max(0, dx), min(W_c, W_c + dx)
                    sc = float(np.sum(cur[sy0:sy1, sx0:sx1] * ref[ry0:ry1, rx0:rx1]))
                    if sc > best_score:
                        best_score = sc
                        best_dx, best_dy = dx, dy
            shifts[i] = (best_dx, best_dy)
            sy0, sy1 = max(0, -best_dy), min(H_c, H_c - best_dy)
            sx0, sx1 = max(0, -best_dx), min(W_c, W_c - best_dx)
            ry0, ry1 = max(0, best_dy), min(H_c, H_c + best_dy)
            rx0, rx1 = max(0, best_dx), min(W_c, W_c + best_dx)
            aligned[i, ry0:ry1, rx0:rx1] = cur[sy0:sy1, sx0:sx1]
    else:
        aligned = stack

    # Step 4: Document consensus heatmap M_doc(y, x) & canonical export
    presence_freq = np.mean((aligned > 0.14).astype(np.float32), axis=0)
    mean_alpha = np.mean(aligned, axis=0)
    m_doc = (0.68 * presence_freq + 0.32 * mean_alpha).astype(np.float32)
    canonical_m_doc = _project_heatmap_to_canonical(m_doc, anchor_x, anchor_y, body_h)

    if mode == "skipped":
        return list(glyphs), 0, canonical_m_doc, "skipped"

    # Effective consensus heatmap M_eff: 100% document-specific when n >= 10, Empirical Bayes blend when rare
    if mode == "prior_blended" and prior_local is not None:
        m_eff = (w_doc * m_doc + (1.0 - w_doc) * prior_local).astype(np.float32)
    else:
        m_eff = m_doc

    core_mask = (m_eff >= float(consensus_low_thresh)).astype(np.uint8)
    if int(np.count_nonzero(core_mask)) < 8:
        peak_m = float(np.max(m_eff))
        if peak_m < 1e-4:
            return list(glyphs), 0, canonical_m_doc, mode
        core_mask = (m_eff >= 0.45 * peak_m).astype(np.uint8)

    # Dilate generously so real scribal variation inside the character is 100% untouched
    k_sz = max(3, int(dilate_radius_px) * 2 + 1)
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    envelope = cv2.dilate(core_mask, dil_kernel, iterations=1)

    # Smooth 1.5px soft falloff outside E_c (identically 1.0 everywhere inside E_c!)
    dist_out = cv2.distanceTransform(1 - (envelope > 0).astype(np.uint8), cv2.DIST_L2, 3)
    soft_support = np.clip(1.0 - dist_out / 1.8, 0.0, 1.0).astype(np.float32)

    # Step 5: Map envelope back to each glyph's individual frame & trim only exterior neighbor bleed
    trimmed_out: list[AllographGlyph] = []
    trimmed_count = 0

    for i, (g, af) in enumerate(zip(glyphs, alphas_f)):
        gh, gw = af.shape[:2]
        ox, oy = base_offsets[i]
        dx, dy = shifts[i]
        cy0 = oy + dy
        cx0 = ox + dx
        env_local = np.zeros((gh, gw), dtype=np.uint8)
        soft_local = np.zeros((gh, gw), dtype=np.float32)

        y_dst0 = max(0, -cy0)
        x_dst0 = max(0, -cx0)
        y_src0 = max(0, cy0)
        x_src0 = max(0, cx0)
        copy_h = min(gh - y_dst0, H_c - y_src0)
        copy_w = min(gw - x_dst0, W_c - x_src0)
        if copy_h <= 0 or copy_w <= 0:
            trimmed_out.append(g)
            continue

        env_local[y_dst0 : y_dst0 + copy_h, x_dst0 : x_dst0 + copy_w] = envelope[
            y_src0 : y_src0 + copy_h, x_src0 : x_src0 + copy_w
        ]
        soft_local[y_dst0 : y_dst0 + copy_h, x_dst0 : x_dst0 + copy_w] = soft_support[
            y_src0 : y_src0 + copy_h, x_src0 : x_src0 + copy_w
        ]

        orig_mass = float(np.sum(af))
        if orig_mass < 1e-4:
            trimmed_out.append(g)
            continue

        cleaned = af.copy()

        # First drop any disconnected component whose ink lies mostly (> 65%) outside the envelope
        bin_g = (af > 0.12).astype(np.uint8)
        n_cc, cc_lbl, _, _ = cv2.connectedComponentsWithStats(bin_g, connectivity=8)
        if n_cc > 2:
            for lbl in range(1, n_cc):
                comp_mask = cc_lbl == lbl
                comp_mass = float(np.sum(af[comp_mask]))
                if comp_mass <= 1e-5:
                    continue
                in_env_mass = float(np.sum(af[comp_mask & (env_local > 0)]))
                if (in_env_mass / comp_mass) < 0.35:
                    cleaned[comp_mask] = 0.0

        # Apply soft envelope support (1.0 everywhere inside E_c -> zero blur/averaging of true strokes!)
        cleaned = cleaned * soft_local

        new_mass = float(np.sum(cleaned))
        if new_mass < 0.45 * orig_mass or int(np.count_nonzero(cleaned > 0.10)) < 6:
            trimmed_out.append(g)
            continue

        # Suppress ultra-faint dust halos (< 0.10) before tight bounding-box trim
        cleaned = np.where(cleaned >= 0.10, cleaned, 0.0)
        ys, xs = np.nonzero(cleaned >= 0.14)
        if ys.size < 4:
            ys, xs = np.nonzero(cleaned >= 0.10)
        if ys.size < 4:
            trimmed_out.append(g)
            continue
        py0 = max(0, int(ys.min()) - 1)
        py1 = min(gh, int(ys.max()) + 2)
        px0 = max(0, int(xs.min()) - 1)
        px1 = min(gw, int(xs.max()) + 2)
        tight = cleaned[py0:py1, px0:px1]
        if tight.shape[0] < 4 or tight.shape[1] < 2:
            trimmed_out.append(g)
            continue

        removed_frac = (orig_mass - new_mass) / orig_mass
        width_shrank = tight.shape[1] < gw
        height_shrank = tight.shape[0] < gh
        # Snap slightly floating/sinking variants smoothly onto the character's consensus baseline via dy
        snapped_bl = float(g.baseline_y + dy - py0)
        if removed_frac >= 0.012 or width_shrank or height_shrank or abs(dy) >= 2 or abs(float(g.advance_px) - float(tight.shape[1])) > 0.5:
            if removed_frac >= 0.012 or width_shrank:
                trimmed_count += 1
            new_u8 = np.clip(np.round(tight * 255.0), 0, 255).astype(np.uint8)
            new_adv = float(tight.shape[1])
            trimmed_out.append(
                AllographGlyph(
                    char=g.char,
                    alpha=new_u8,
                    baseline_y=snapped_bl,
                    advance_px=new_adv,
                    origin_id=g.origin_id,
                    script=g.script,
                    source_stem=g.source_stem,
                    line_id=g.line_id,
                    confidence=g.confidence,
                    is_rtl=g.is_rtl,
                    left_char=g.left_char,
                    right_char=g.right_char,
                )
            )
        else:
            trimmed_out.append(g)

    return trimmed_out, trimmed_count, canonical_m_doc, mode


def trim_glyphs_via_consensus_mask(
    glyphs: list[AllographGlyph],
    *,
    body_h: float = 40.0,
    script_prior: ScriptConsensusPrior | None = None,
    min_group_size: int = 5,
    prior_blend_threshold: int = 10,
    prior_k: float = 6.0,
    consensus_low_thresh: float = 0.26,
    dilate_radius_px: int = 3,
    max_shift_px: int = 4,
) -> tuple[list[AllographGlyph], int]:
    """Strip rare left/right neighbor-letter bleed using hierarchical document+prior consensus masking.

    Returns `(trimmed_glyphs, consensus_trimmed_count)`.
    """
    trimmed, n_trim, _cm, _mode = _apply_consensus_envelope_mask(
        glyphs,
        body_h=body_h,
        script_prior=script_prior,
        min_group_size=min_group_size,
        prior_blend_threshold=prior_blend_threshold,
        prior_k=prior_k,
        consensus_low_thresh=consensus_low_thresh,
        dilate_radius_px=dilate_radius_px,
        max_shift_px=max_shift_px,
    )
    return trimmed, n_trim


# ---------------------------------------------------------------------------
# Public Harvesters: Monotonic DP (`harvest_allograph_bank`) & CTC Box API
# ---------------------------------------------------------------------------


_DESCENDER_CHARS: frozenset[str] = frozenset(
    "fgjpqyFJQ"
    "βγζημξρςφχψ"
    "ךןףץק"
    "ϥϧϩϫϭϯ"
    "\ua751\ua753\ua757"
)

_HIGH_HANGING_CHARS: frozenset[str] = frozenset(
    "י"  # Hebrew yod hangs cleanly from topline
    "'"
    "\u02e2\u1d52\ua770"  # superscript paleographic modifiers
)

# Script-specific core x-height anchor letters (excluding tall ascenders, descenders, capitals, & tiny letters).
# Used to measure true local neighborhood scale and cross-manuscript x-height ratios without flattening ascenders
# (like Carolingian b/d/h/l or Hebrew ל) or inflating small letters (like Hebrew י).
_CORE_XHEIGHT_CHARS: dict[str, frozenset[str]] = {
    "latin": frozenset("acemnorsuvwxz"),
    "greek": frozenset("αεικμνοπσςτυω"),
    "hebrew": frozenset("אבגדהוזחטכמםנסעפצרשת"),
    "coptic": frozenset("ⲁⲃⲅⲇⲉⲍⲏⲑⲓⲕⲗⲙⲛⲝⲟⲡⲣⲥⲧⲩⲫⲭⲯⲱ"),
    "cyrillic": frozenset("авежзклмноспстухцчшщъыьэюя"),
}


def _core_xheight_set_for_script(script: str) -> frozenset[str]:
    sc = (script or "").strip().lower()
    if sc in _CORE_XHEIGHT_CHARS:
        return _CORE_XHEIGHT_CHARS[sc]
    return frozenset().union(*_CORE_XHEIGHT_CHARS.values())


def _glyph_primary_ink_height(alpha_u8: np.ndarray) -> float:
    """Measure robust physical vertical ink span (`p95 - p5` of primary ink component) in pixels."""
    ys = _primary_ink_ys(alpha_u8, thresh=48)
    if ys.size < 4:
        return float(max(4, alpha_u8.shape[0]))
    return max(4.0, float(np.percentile(ys, 95) - np.percentile(ys, 5)) + 1.0)


def _measure_bank_core_xheight(
    glyphs_by_char: dict[str, list[AllographGlyph]],
    script: str,
    fallback_body_h: float,
) -> float:
    """Measure a bank's true median core x-height strictly from script-appropriate anchor letters."""
    anchors = _core_xheight_set_for_script(script)
    per_char_meds: list[float] = []
    for ch, glist in glyphs_by_char.items():
        if ch in anchors and glist:
            hs = [_glyph_primary_ink_height(g.alpha) for g in glist]
            if hs:
                per_char_meds.append(float(np.median(hs)))
    if len(per_char_meds) >= 3:
        return max(10.0, float(np.median(per_char_meds)))
    return max(10.0, float(fallback_body_h))


def _rescale_single_glyph_factor(
    g: AllographGlyph,
    scale: float,
    *,
    resnap_baseline: bool = False,
) -> AllographGlyph:
    """Proportionally rescale a single glyph bitmap + baseline + advance by `scale`."""
    sc = float(scale)
    if 0.96 <= sc <= 1.04:
        return g
    gh, gw = g.alpha.shape[:2]
    nw = max(2, int(round(gw * sc)))
    nh = max(3, int(round(gh * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
    resized = np.clip(cv2.resize(g.alpha, (nw, nh), interpolation=interp), 0, 255).astype(np.uint8)
    new_bl = float(g.baseline_y) * (float(nh) / float(max(1, gh)))
    if resnap_baseline:
        new_bl = _snap_glyph_baseline_y(g.char, resized, new_bl)
    new_adv = float(g.advance_px) * (float(nw) / float(max(1, gw)))
    return AllographGlyph(
        char=g.char,
        alpha=resized,
        baseline_y=new_bl,
        advance_px=new_adv,
        origin_id=g.origin_id,
        script=g.script,
        source_stem=g.source_stem,
        line_id=g.line_id,
        confidence=g.confidence,
        is_rtl=g.is_rtl,
        left_char=g.left_char,
        right_char=g.right_char,
        quality_score=g.quality_score,
    )


def _normalize_neighborhood_scale_drift(
    line_glyph_records: dict[str, list[tuple[float, str, AllographGlyph]]],
    script: str,
    *,
    pull: float = 0.78,
    min_scale: float = 0.76,
    max_scale: float = 1.32,
    neighbor_k: int = 6,
) -> tuple[dict[str, list[AllographGlyph]], int, float]:
    """Catch per-line and perspective scale drift using rolling local core-anchor letter heights.

    For every glyph on a line with `>= 3` script-specific core x-height anchors (e.g. `a c e m n o r s u`
    in Latin, `α ε ι κ ν ο π σ τ υ ω` in Greek, square box letters in Hebrew), computes the local
    neighborhood's median anchor height from the `neighbor_k` nearest anchors and scales *every* letter
    in that neighborhood — including ascenders (`b d h l ל`), descenders (`g p q ק`), capitals, and
    short `י` — by the same proportional factor `canon_xh / local_xh` so typographic ratios stay intact.
    """
    anchors = _core_xheight_set_for_script(script)
    all_anchor_hs: list[float] = []
    line_anchors: dict[str, list[tuple[float, float]]] = {}

    for lid, recs in line_glyph_records.items():
        anc_list: list[tuple[float, float]] = []
        for gx_mid, ch, g in recs:
            if ch in anchors:
                ih = _glyph_primary_ink_height(g.alpha)
                anc_list.append((gx_mid, ih))
                all_anchor_hs.append(ih)
        if anc_list:
            line_anchors[lid] = anc_list

    if len(all_anchor_hs) < 6:
        out_raw: dict[str, list[AllographGlyph]] = defaultdict(list)
        for recs in line_glyph_records.values():
            for _x, ch, g in recs:
                out_raw[ch].append(g)
        return out_raw, 0, float(np.median(all_anchor_hs)) if all_anchor_hs else 0.0

    canon_xh = float(np.median(all_anchor_hs))
    out_by_char: dict[str, list[AllographGlyph]] = defaultdict(list)
    rescaled_count = 0

    for lid, recs in line_glyph_records.items():
        anc_list = line_anchors.get(lid) or []
        for gx_mid, ch, g in recs:
            if len(anc_list) >= 3:
                # Rolling nearest core-anchor neighborhood along the line (handles curved-folio perspective!)
                nearest = sorted(anc_list, key=lambda kv: abs(kv[0] - gx_mid))[:neighbor_k]
                local_xh = float(np.median([h_val for _, h_val in nearest]))
                if local_xh >= 6.0:
                    raw_ratio = canon_xh / local_xh
                    if abs(raw_ratio - 1.0) > 0.055:
                        eff_sc = 1.0 + float(pull) * (raw_ratio - 1.0)
                        eff_sc = max(float(min_scale), min(float(max_scale), eff_sc))
                        g2 = _rescale_single_glyph_factor(g, eff_sc, resnap_baseline=False)
                        if g2 is not g:
                            rescaled_count += 1
                            g = g2
            out_by_char[ch].append(g)

    return out_by_char, rescaled_count, canon_xh


def _harmonize_char_height_outliers(
    glyphs_by_char: dict[str, list[AllographGlyph]],
    *,
    tol_frac: float = 0.11,
    pull: float = 0.65,
    min_scale: float = 0.82,
    max_scale: float = 1.22,
) -> tuple[dict[str, list[AllographGlyph]], int]:
    """Gently pull individual per-character height outliers (`> tol_frac` from that char's own median) back in line."""
    out: dict[str, list[AllographGlyph]] = {}
    n_adj = 0
    for ch, glist in glyphs_by_char.items():
        if len(glist) < 4:
            out[ch] = list(glist)
            continue
        hs = [_glyph_primary_ink_height(g.alpha) for g in glist]
        med_h = float(np.median(hs))
        if med_h < 6.0:
            out[ch] = list(glist)
            continue
        updated: list[AllographGlyph] = []
        for g, ih in zip(glist, hs):
            if ih >= 4.0 and abs(ih - med_h) / med_h > float(tol_frac):
                raw_r = med_h / ih
                eff_sc = max(float(min_scale), min(float(max_scale), 1.0 + float(pull) * (raw_r - 1.0)))
                g2 = _rescale_single_glyph_factor(g, eff_sc, resnap_baseline=True)
                if g2 is not g:
                    n_adj += 1
                    g = g2
            updated.append(g)
        out[ch] = updated
    return out, n_adj


def _primary_ink_ys(alpha_u8: np.ndarray, thresh: int = 48) -> np.ndarray:
    """Return y-coordinates of primary ink component(s), ignoring detached stray specks."""
    bin_m = (alpha_u8 >= thresh).astype(np.uint8)
    n_cc, lbl, _, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    if n_cc <= 2:
        return np.nonzero(bin_m)[0]
    masses: list[tuple[int, float]] = []
    tot = 0.0
    for c in range(1, n_cc):
        m = float(np.sum(alpha_u8[lbl == c]))
        masses.append((c, m))
        tot += m
    if tot <= 1e-5:
        return np.nonzero(bin_m)[0]
    # Keep components holding >= 12% of ink mass (keeps Hebrew ה left leg while dropping tiny 3-5% stray dots!)
    keep_mask = np.zeros_like(bin_m)
    max_c = max(masses, key=lambda kv: kv[1])[0]
    for c, m in masses:
        if c == max_c or (m / tot) >= 0.12:
            keep_mask[lbl == c] = 1
    ys = np.nonzero(keep_mask)[0]
    return ys if ys.size >= 4 else np.nonzero(bin_m)[0]


def _snap_glyph_baseline_y(ch: str, alpha_u8: np.ndarray, baseline_y: float) -> float:
    """Anchor standard letters to their primary ink foot and bound descenders so noisy baselines never sink glyphs."""
    if not ch or ch in _HIGH_HANGING_CHARS or not ch.isalpha():
        return float(baseline_y)
    ys = _primary_ink_ys(alpha_u8, thresh=48)
    if ys.size < 6:
        return float(baseline_y)
    y_top = float(np.percentile(ys, 5))
    y_foot = float(np.percentile(ys, 94))
    ink_h = max(4.0, y_foot - y_top)

    if ch in _DESCENDER_CHARS:
        # A genuine descender's baseline always sits below its upper bowl/body (~44%..80% of ink height).
        # If a noisy source PAGE-XML baseline sits near the very top (causing a "submarine p") or below
        # the tail, clamp it cleanly into the physical bowl-bottom zone.
        lo_bl = y_top + 0.44 * ink_h
        hi_bl = y_top + 0.80 * ink_h
        if baseline_y < lo_bl or baseline_y > hi_bl:
            # Estimate bowl-to-stem transition row in the lower-middle band when visible
            row_w = np.sum(alpha_u8 >= 48, axis=1).astype(np.float32)
            r0 = int(max(0, round(y_top)))
            r_mid = int(min(len(row_w) - 1, round(y_top + 0.55 * ink_h)))
            r1 = int(min(len(row_w), round(y_top + 0.78 * ink_h)))
            bowl_peak = float(np.max(row_w[r0 : max(r0 + 1, r_mid + 1)])) if r_mid >= r0 else 0.0
            inferred = y_top + 0.58 * ink_h
            if bowl_peak >= 4.0 and r1 > r_mid:
                # Find the lowest row in [lo_bl..hi_bl] still carrying bowl width (>= 55% of bowl peak)
                bowl_rows = [
                    r for r in range(int(round(lo_bl)), min(len(row_w), int(round(hi_bl)) + 1))
                    if row_w[r] >= 0.55 * bowl_peak
                ]
                if bowl_rows:
                    inferred = float(max(bowl_rows))
            return float(max(lo_bl, min(hi_bl, inferred)))
        return float(baseline_y)

    # Standard baseline-sitting letter: anchor tightly to primary ink foot (eliminates systematic drift & bounce!)
    return float(0.95 * y_foot + 0.05 * float(baseline_y))


def _crop_glyph_from_alpha(
    alpha: np.ndarray,
    x0: int,
    x1: int,
    canon_bl_y: float,
    y_body_top: int,
    y_body_bot: int,
    *,
    char: str = "",
    is_hebrew_clean: bool = False,
) -> tuple[np.ndarray, float, float] | None:
    """Slice a single character column `[x0, x1]`, clean edge slivers & adjacent-line bleed, return `(alpha_u8, bl_y, adv_px)`."""
    h, w = alpha.shape[:2]
    cx0 = max(0, int(x0))
    cx1 = min(w, int(x1))
    if cx1 - cx0 < 2:
        return None

    body_h = max(8.0, float(y_body_bot - y_body_top + 1))
    has_desc = (char in _DESCENDER_CHARS) or (char in {"x", "X"}) or (not char)
    # Tighter lower margin for non-descenders so dense codices don't grab ascenders from the line below
    vy0 = max(0, int(math.floor(y_body_top - 1.15 * body_h)))
    vy1 = min(h, int(math.ceil(y_body_bot + (1.00 if has_desc else 0.42) * body_h)))
    patch = alpha[vy0:vy1, cx0:cx1].copy()
    if patch.size == 0:
        return None

    patch = _clean_glyph_edge_slivers(patch)
    local_top = max(0, y_body_top - vy0)
    local_bot = min(patch.shape[0] - 1, y_body_bot - vy0)
    local_bl_patch = float(canon_bl_y - vy0)
    patch = _strip_detached_adjacent_line_ink(
        patch,
        local_top,
        local_bot,
        local_bl_patch,
        char=char,
    )
    if is_hebrew_clean:
        # Also remove any detached Hebrew niqqud / te'amim dots below local body bottom
        patch = _strip_detached_sub_baseline_marks(patch, local_top, local_bot)

    # Zero ultra-faint dust halos (< 0.10) before tight ink bounding-box crop
    patch = np.where(patch >= 0.10, patch, 0.0)
    ink_mask = patch >= 0.14
    if int(np.count_nonzero(ink_mask)) < 6:
        ink_mask = patch >= 0.10
    if int(np.count_nonzero(ink_mask)) < 6:
        return None

    ys, xs = np.nonzero(ink_mask)
    py0 = max(0, int(ys.min()) - 1)
    py1 = min(patch.shape[0], int(ys.max()) + 2)
    px0 = max(0, int(xs.min()) - 1)
    px1 = min(patch.shape[1], int(xs.max()) + 2)
    tight = patch[py0:py1, px0:px1]
    if tight.shape[0] < 4 or tight.shape[1] < 2:
        return None

    # Reject wildly clipped or bloated aspect ratios
    if tight.shape[1] > int(2.6 * body_h) or tight.shape[0] > int(3.2 * body_h):
        return None

    # Exact baseline_y relative to row 0 of `tight`; advance_px strictly matches tight glyph width (no double-spacing!)
    local_bl_y = float(canon_bl_y - (vy0 + py0))
    advance_px = float(tight.shape[1])
    alpha_u8 = np.clip(np.round(tight * 255.0), 0, 255).astype(np.uint8)
    return alpha_u8, local_bl_y, advance_px


def harvest_allograph_bank(
    sources: Path | Sequence[Path] | None = None,
    *,
    lines: Sequence[IsolatedLine] | None = None,
    bank_id: str | None = None,
    script: str | None = None,
    is_rtl: bool | None = None,
    eval_root: Path | None = Path("data/eval"),
    exclude_stems: set[str] | None = None,
    script_prior: ScriptConsensusPrior | None = None,
    max_lines: int = 400,
    max_lines_per_origin: int = 250,
    max_variants_per_char: int = 32,
    min_variants_per_char: int = 1,
    outlier_prune_frac: float = 0.18,
    target_body_height_px: float | None = None,
    template_guided: bool = True,
    preserve_diacritics: bool = False,
    catalog_path: Path | None = DEFAULT_CORPUS_CATALOG_PATH,
    license_override: str | None = None,
    seed: int = 42,
) -> AllographBank:
    """Harvest a zero-leakage per-scribe `AllographBank` via Pure-CPU Monotonic Word+Char DP.

    Either `sources` (PAGE-XML / ALTO-XML / line-pair directory) or pre-loaded `lines`
    must be provided. Strictly enforces `exclude_stems` (loaded automatically from
    `eval_root` when not explicitly passed) so `eval_overlap_count == 0`, and automatically
    resolves upstream corpus license & attribution metadata from `CATALOG.json`.
    """
    quarantine_enforced = False
    if exclude_stems is not None:
        eff_exclude = set(exclude_stems)
        quarantine_enforced = True
    elif eval_root is not None and Path(eval_root).exists():
        eff_exclude = load_eval_exclude_stems(Path(eval_root))
        quarantine_enforced = True
    else:
        eff_exclude = set()

    raw_ex, norm_ex = _build_exclude_lookup(eff_exclude)
    resolved_attrs: list[dict[str, str]] = []

    if lines is not None:
        loaded_lines = [
            ln for ln in lines if not _is_stem_excluded(ln.source_stem, raw_ex, norm_ex)
        ]
        quarantined_lines = len(lines) - len(loaded_lines)
        default_bank_id = bank_id or (loaded_lines[0].origin_id if loaded_lines else "custom_bank")
        for oid in sorted({ln.origin_id for ln in loaded_lines if ln.origin_id}):
            resolved_attrs.append(resolve_corpus_license(oid, catalog_path=catalog_path))
    elif sources is not None:
        src_list = [Path(sources)] if isinstance(sources, (str, Path)) else [Path(s) for s in sources]
        for sp in src_list:
            resolved_attrs.append(resolve_corpus_license(sp, catalog_path=catalog_path))
        loaded_lines = load_isolated_line_bank(
            src_list,
            max_lines=max_lines,
            max_lines_per_origin=max_lines_per_origin,
            exclude_stems=eff_exclude,
            default_script=script,
            seed=seed,
        )
        quarantined_lines = 0
        default_bank_id = bank_id or (src_list[0].name if src_list else "harvested_bank")
    else:
        raise ValueError("Either `sources` or `lines` must be provided")

    resolved_attrs = _dedupe_attributions(resolved_attrs)
    if license_override:
        eff_license = str(license_override).strip()
        eff_commercial_safe = is_license_commercial_safe(eff_license)
    else:
        lic_inputs = [a["license"] for a in resolved_attrs if a.get("license")]
        if script_prior is not None and script_prior.license and script_prior.license != "UNKNOWN":
            lic_inputs.append(script_prior.license)
            resolved_attrs = _dedupe_attributions(resolved_attrs + list(script_prior.source_attributions))
        eff_license, eff_commercial_safe = combine_licenses(lic_inputs)

    # Determine script & direction
    if script:
        eff_script = script.strip().lower()
    else:
        script_counts: dict[str, int] = defaultdict(int)
        for ln in loaded_lines:
            sc = ln.script if (ln.script and ln.script != "unknown") else infer_script_from_text(ln.text)
            script_counts[sc] += 1
        eff_script = max(script_counts.items(), key=lambda kv: kv[1])[0] if script_counts else "unknown"

    eff_rtl = is_rtl if is_rtl is not None else is_rtl_script(eff_script)
    clean_bank_id = re.sub(r"[^a-zA-Z0-9_\-]+", "_", default_bank_id).strip("_") or f"{eff_script}_bank"

    # Pass 1: extract rectified ink alpha and measure body heights + ink chromaticity across lines
    prepared: list[tuple[IsolatedLine, np.ndarray, int, int, float, float, list[dict[str, Any]]]] = []
    body_heights: list[float] = []
    ink_bgr_samples: list[np.ndarray] = []
    skipped_markup = 0
    skipped_low_ink = 0

    for ln in loaded_lines:
        # When harvesting a specific script (e.g. "latin"), skip lines belonging to a different script
        # (prevents mixed-script datasets like TranscriboQuest from leaking Greek letters into a Latin bank).
        if eff_script and eff_script != "unknown":
            line_sc = infer_script_from_text(ln.text)
            if line_sc and line_sc != "unknown" and line_sc != eff_script:
                skipped_markup += 1
                continue
        tokens = _parse_gt_tokens(ln.text, preserve_diacritics=preserve_diacritics)
        if not tokens:
            skipped_markup += 1
            continue
        alpha_raw = extract_ink_layer(ln.image_bgr)
        if float(np.max(alpha_raw)) < 0.25 or int(np.count_nonzero(alpha_raw > 0.14)) < 40:
            skipped_low_ink += 1
            continue
        strong_ink = alpha_raw > 0.48
        if len(ink_bgr_samples) < 80 and int(np.count_nonzero(strong_ink)) >= 20:
            ink_bgr_samples.append(np.median(ln.image_bgr[strong_ink], axis=0).astype(np.float32))
        alpha_rect, raw_bl_y = _rectify_line_alpha(alpha_raw, ln.baseline)
        y_top, y_bot, canon_bl, body_h = _estimate_core_body_band(alpha_rect, raw_bl_y, script=eff_script)
        if body_h < 8.0:
            skipped_low_ink += 1
            continue
        if eff_script == "hebrew":
            alpha_rect = _strip_detached_sub_baseline_marks(alpha_rect, y_top, y_bot)
        prepared.append((ln, alpha_rect, y_top, y_bot, canon_bl, body_h, tokens))
        body_heights.append(body_h)

    if not prepared:
        return AllographBank(
            bank_id=clean_bank_id,
            script=eff_script,
            is_rtl=eff_rtl,
            origin_ids=sorted({ln.origin_id for ln in loaded_lines}),
            median_line_height_px=48.0,
            space_advance_px=18.0,
            glyphs_by_char={},
            zero_leakage_verified=quarantine_enforced,
            eval_overlap_count=0,
            harvest_stats={
                "backend": "monotonic_dp_cpu",
                "lines_loaded": len(loaded_lines),
                "lines_prepared": 0,
                "lines_word_aligned": 0,
                "words_aligned": 0,
                "words_char_segmented": 0,
                "raw_glyphs_harvested": 0,
                "glyphs_pruned_medoid": 0,
                "quarantined_lines": quarantined_lines,
                "skipped_markup": skipped_markup,
                "skipped_low_ink": skipped_low_ink,
            },
        )

    med_body_h = float(np.median(body_heights))
    canon_body_h = float(
        target_body_height_px
        if target_body_height_px is not None
        else max(28.0, min(58.0, med_body_h))
    )

    word_gaps_norm: list[float] = []
    lines_word_aligned = 0
    words_total = 0
    # Cache scale-normalized aligned words so Pass 2B (Template-Guided DP) runs without re-aligning lines
    aligned_word_jobs: list[
        tuple[IsolatedLine, np.ndarray, int, int, int, int, float, float, float, str, int, int]
    ] = []

    # Pass 2 (Stage 1): Align words monotonically & collect normalized word jobs
    for ln, alpha_rect, y_top, y_bot, canon_bl, body_h, tokens in prepared:
        # Reject extreme size outlier lines (footnotes / display headers)
        if body_h < 0.52 * med_body_h or body_h > 1.85 * med_body_h:
            continue

        # Normalize line alpha cleanly to `canon_body_h` so every glyph in the bank shares one scribal scale
        scale = canon_body_h / max(6.0, body_h)
        if abs(scale - 1.0) > 0.03:
            nh = max(12, int(round(alpha_rect.shape[0] * scale)))
            nw = max(16, int(round(alpha_rect.shape[1] * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            alpha_s = np.clip(cv2.resize(alpha_rect, (nw, nh), interpolation=interp), 0.0, 1.0)
            y_top_s = max(0, min(nh - 2, int(round(y_top * scale))))
            y_bot_s = max(y_top_s + 4, min(nh - 1, int(round(y_bot * scale))))
            canon_bl_s = float(canon_bl * scale)
            body_h_s = float(canon_body_h)
        else:
            alpha_s = alpha_rect
            y_top_s, y_bot_s, canon_bl_s, body_h_s = y_top, y_bot, canon_bl, body_h

        # Build clean thresholded body vertical projection (eliminates low-alpha grain/bleed in word gaps!)
        pad_v = max(2, int(round(0.14 * body_h_s)))
        by0 = max(0, y_top_s - pad_v)
        by1 = min(alpha_s.shape[0], y_bot_s + pad_v + 1)
        body_slice = alpha_s[by0:by1, :]
        body_thresh = np.where(body_slice > 0.16, body_slice, 0.0)
        col_ink = np.sum(body_thresh, axis=0)
        # Tiny 1D smoothing bridges single-pixel ink breaks without filling real valleys
        col_ink = cv2.GaussianBlur(col_ink.reshape(1, -1).astype(np.float32), (3, 1), 0.50).ravel()

        # Visual left-to-right token order
        tokens_vis = list(reversed(tokens)) if eff_rtl else list(tokens)
        word_res = _align_words_monotonic(col_ink, tokens_vis, body_h_s, is_rtl=eff_rtl)
        if word_res is None:
            continue

        word_spans, word_ok_flags, med_gap, word_align_score = word_res
        lines_word_aligned += 1
        word_gaps_norm.append(med_gap)

        for tok, (wx0, wx1), w_ok in zip(tokens_vis, word_spans, word_ok_flags):
            words_total += 1
            # Skip pitch-outlier words (dilated justification words / medieval abbreviations) & punct tokens
            if not w_ok or tok["has_punct"]:
                continue
            letters = tok["letters"]
            if len(letters) < 1 or len(letters) > 16:
                continue
            chars_vis = letters[::-1] if eff_rtl else letters
            aligned_word_jobs.append(
                (
                    ln,
                    alpha_s,
                    y_top_s,
                    y_bot_s,
                    by0,
                    by1,
                    canon_bl_s,
                    body_h_s,
                    word_align_score,
                    chars_vis,
                    wx0,
                    wx1,
                )
            )

    def _run_char_dp_pass(
        *,
        char_templates_16: dict[str, np.ndarray] | None = None,
        char_width_overrides: dict[str, float] | None = None,
    ) -> tuple[
        dict[str, list[AllographGlyph]],
        list[float],
        list[float],
        list[float],
        dict[str, list[float]],
        int,
        set[str],
        int,
    ]:
        line_records: dict[str, list[tuple[float, str, AllographGlyph]]] = defaultdict(list)
        p_dx: list[float] = []
        p_dy: list[float] = []
        p_yoff: list[float] = []
        p_bg: dict[str, list[float]] = defaultdict(list)
        p_wseg = 0
        p_origins: set[str] = set()

        for (
            ln,
            alpha_s,
            y_top_s,
            y_bot_s,
            by0,
            by1,
            canon_bl_s,
            body_h_s,
            word_align_score,
            chars_vis,
            wx0,
            wx1,
        ) in aligned_word_jobs:
            word_body = alpha_s[by0:by1, wx0:wx1]
            seg_res = _segment_word_chars_dp(
                word_body,
                chars_vis,
                body_h_s,
                char_templates_16=char_templates_16,
                char_width_overrides=char_width_overrides,
            )
            if seg_res is None:
                continue
            char_spans_local, char_confs, _mean_cut = seg_res
            p_wseg += 1

            n_ch = len(chars_vis)
            prev_pair_info: tuple[str, int, float | None] | None = None
            for idx_c, (ch, (lx0, lx1), c_conf) in enumerate(zip(chars_vis, char_spans_local, char_confs)):
                gx0 = wx0 + lx0
                gx1 = wx0 + lx1
                left_c = chars_vis[idx_c - 1] if idx_c > 0 else ""
                right_c = chars_vis[idx_c + 1] if (idx_c + 1) < n_ch else ""

                # Measure exact horizontal ink span & vertical baseline-foot variation between adjacent letters
                sl_ink = alpha_s[by0:by1, gx0:gx1]
                ys_sl, xs_sl = np.nonzero(sl_ink > 0.18)
                cur_x0: int | None = None
                cur_x1: int | None = None
                cur_y_off: float | None = None
                if xs_sl.size >= 4:
                    cur_x0 = int(gx0 + int(xs_sl.min()))
                    cur_x1 = int(gx0 + int(xs_sl.max()))
                    if ch.isalpha() and ch not in _DESCENDER_CHARS and ch not in _HIGH_HANGING_CHARS:
                        y_foot_abs = float(by0) + float(np.percentile(ys_sl, 94))
                        cur_y_off = y_foot_abs - float(canon_bl_s)
                        if abs(cur_y_off) <= 0.45 * body_h_s:
                            p_yoff.append(cur_y_off)
                        else:
                            cur_y_off = None
                if prev_pair_info is not None and cur_x0 is not None:
                    p_ch, p_x1, p_y_off = prev_pair_info
                    dx_g = float(cur_x0 - p_x1)
                    if -0.25 * body_h_s <= dx_g <= 0.65 * body_h_s:
                        p_dx.append(dx_g)
                        p_bg[f"{p_ch}{ch}"].append(dx_g)
                    if p_y_off is not None and cur_y_off is not None:
                        dy_s = float(cur_y_off - p_y_off)
                        if abs(dy_s) <= 0.40 * body_h_s:
                            p_dy.append(dy_s)
                prev_pair_info = (ch, cur_x1, cur_y_off) if cur_x1 is not None else None

                cropped = _crop_glyph_from_alpha(
                    alpha_s,
                    gx0,
                    gx1,
                    canon_bl_s,
                    y_top_s,
                    y_bot_s,
                    char=ch,
                    is_hebrew_clean=(eff_script == "hebrew"),
                )
                if cropped is None:
                    continue
                alpha_u8, local_bl, adv_px = cropped
                final_conf = float(0.65 * c_conf + 0.35 * word_align_score)
                glyph_obj = AllographGlyph(
                    char=ch,
                    alpha=alpha_u8,
                    baseline_y=local_bl,
                    advance_px=adv_px,
                    origin_id=ln.origin_id,
                    script=eff_script,
                    source_stem=ln.source_stem,
                    line_id=ln.line_id,
                    confidence=final_conf,
                    is_rtl=eff_rtl,
                    left_char=left_c,
                    right_char=right_c,
                )
                line_key = f"{ln.source_stem}::{ln.line_id}"
                line_records[line_key].append((0.5 * float(gx0 + gx1), ch, glyph_obj))
                p_origins.add(ln.origin_id)

        p_raw, n_nb_rescaled, _canon_xh = _normalize_neighborhood_scale_drift(line_records, eff_script)
        return p_raw, p_dx, p_dy, p_yoff, p_bg, p_wseg, p_origins, n_nb_rescaled

    # Pass 2A: Bootstrap valley+width DP harvest
    raw_by_char, dx_gaps, dy_steps, y_offsets_base, bigram_dx_samples, words_segmented, origin_set, nb_rescaled_count = (
        _run_char_dp_pass()
    )

    # Pass 2B (EM Template-Guided DP Re-Alignment): build scribe-specific consensus templates & widths
    # from Pass 2A (+ script_prior for rare chars like 'x', 'k', 'z') and re-segment touching letters
    # using 2D shape correlation (`cv2.matchTemplate`) so fused pairs like `e`+`x` split cleanly at the root!
    used_template_guided = False
    if template_guided and len(aligned_word_jobs) >= 8 and len(raw_by_char) >= 6:
        boot_masks: dict[str, np.ndarray] = {}
        if script_prior is not None:
            for pch, pm in script_prior.masks_by_char.items():
                if int(script_prior.sample_counts.get(pch, 0)) >= 6:
                    boot_masks[pch] = pm.astype(np.float32)

        adv_by_ch: dict[str, float] = {}
        for ch, glist in raw_by_char.items():
            if len(glist) >= 4:
                boot_kept, _ = _prune_char_outliers_medoid(
                    glist,
                    outlier_prune_frac=0.22,
                    max_variants_per_char=min(18, max_variants_per_char),
                )
                if len(boot_kept) >= 4:
                    cm_b = _compute_canonical_consensus_map(boot_kept, body_h=canon_body_h, max_shift_px=2)
                    if cm_b is not None:
                        boot_masks[ch] = cm_b
                    adv_by_ch[ch] = float(np.median([g.advance_px for g in boot_kept]))

        learned_widths: dict[str, float] = {}
        if len(adv_by_ch) >= 5:
            unit_ests = [adv / max(0.35, char_width_prior(c)) for c, adv in adv_by_ch.items()]
            med_unit = max(4.0, float(np.median(unit_ests)))
            for c, adv in adv_by_ch.items():
                learned_widths[c] = float(max(0.35, min(2.15, adv / med_unit)))

        dp_templates_16 = _build_dp_strip_templates(boot_masks, canon_body_h)
        if len(dp_templates_16) >= 6:
            p2_raw, p2_dx, p2_dy, p2_yoff, p2_bg, p2_wseg, p2_origins, p2_nb_rescaled = _run_char_dp_pass(
                char_templates_16=dp_templates_16,
                char_width_overrides=learned_widths or None,
            )
            p1_total = sum(len(v) for v in raw_by_char.values())
            p2_total = sum(len(v) for v in p2_raw.values())
            if p2_total >= int(0.60 * p1_total) and p2_total > 0:
                raw_by_char = p2_raw
                dx_gaps = p2_dx
                dy_steps = p2_dy
                y_offsets_base = p2_yoff
                bigram_dx_samples = p2_bg
                words_segmented = p2_wseg
                origin_set = p2_origins
                nb_rescaled_count = p2_nb_rescaled
                used_template_guided = True

    # Pass 3: Per-character 24x24 medoid outlier pruning + hierarchical consensus edge-bleed trimming
    raw_total = sum(len(v) for v in raw_by_char.values())
    pruned_total = 0
    medoid_by_char: dict[str, list[AllographGlyph]] = {}
    for ch in sorted(raw_by_char.keys(), key=lambda c: ord(c[0])):
        kept, n_pruned = _prune_char_outliers_medoid(
            raw_by_char[ch],
            outlier_prune_frac=outlier_prune_frac,
            max_variants_per_char=max_variants_per_char,
        )
        pruned_total += n_pruned
        if kept:
            medoid_by_char[ch] = kept

    # Auto-build in-memory cross-origin ScriptConsensusPrior when multiple origins are harvested together
    eff_prior = script_prior
    if eff_prior is None and len(origin_set) >= 2:
        by_origin: dict[str, dict[str, list[AllographGlyph]]] = defaultdict(lambda: defaultdict(list))
        for ch, glist in medoid_by_char.items():
            for g in glist:
                by_origin[g.origin_id][ch].append(g)
        sub_banks: list[AllographBank] = []
        for oid, omap in by_origin.items():
            sub_banks.append(
                AllographBank(
                    bank_id=oid,
                    script=eff_script,
                    is_rtl=eff_rtl,
                    origin_ids=[oid],
                    median_line_height_px=float(canon_body_h * 1.65),
                    space_advance_px=float(max(12.0, canon_body_h * 0.48)),
                    glyphs_by_char=dict(omap),
                    harvest_stats={"canonical_body_height_px": canon_body_h},
                )
            )
        if len(sub_banks) >= 2:
            eff_prior = build_script_consensus_prior(sub_banks, script=eff_script)

    consensus_trimmed_total = 0
    consensus_doc_only_chars = 0
    consensus_prior_blended_chars = 0
    broken_template_pruned_total = 0
    consensus_masks: dict[str, np.ndarray] = {}
    final_by_char: dict[str, list[AllographGlyph]] = {}

    for ch in sorted(medoid_by_char.keys(), key=lambda c: ord(c[0])):
        kept, n_trimmed, canon_mask, c_mode = _apply_consensus_envelope_mask(
            medoid_by_char[ch],
            char=ch,
            body_h=canon_body_h,
            script_prior=eff_prior,
        )
        consensus_trimmed_total += n_trimmed
        if c_mode == "doc_only":
            consensus_doc_only_chars += 1
        elif c_mode == "prior_blended":
            consensus_prior_blended_chars += 1
        if canon_mask is not None:
            consensus_masks[ch] = canon_mask
        if len(kept) >= min_variants_per_char:
            snapped = [
                AllographGlyph(
                    char=g.char,
                    alpha=g.alpha,
                    baseline_y=_snap_glyph_baseline_y(g.char, g.alpha, g.baseline_y),
                    advance_px=g.advance_px,
                    origin_id=g.origin_id,
                    script=g.script,
                    source_stem=g.source_stem,
                    line_id=g.line_id,
                    confidence=g.confidence,
                    is_rtl=g.is_rtl,
                    left_char=g.left_char,
                    right_char=g.right_char,
                )
                for g in kept
            ]
            # Template-overlay sanity check: spot & prune severe diversions from expected letter shape!
            ref_tmpl: np.ndarray | None = None
            pr_mask = eff_prior.masks_by_char.get(ch) if eff_prior is not None else None
            pr_cnt = int(eff_prior.sample_counts.get(ch, 0)) if eff_prior is not None else 0
            if pr_mask is not None and pr_cnt >= 6:
                if canon_mask is not None and len(snapped) >= 6:
                    ref_tmpl = (0.50 * canon_mask + 0.50 * pr_mask).astype(np.float32)
                else:
                    ref_tmpl = pr_mask.astype(np.float32)
            elif canon_mask is not None and len(snapped) >= 6:
                ref_tmpl = canon_mask.astype(np.float32)

            if ref_tmpl is not None:
                verified, n_broken, _ = _prune_broken_glyphs_against_template(
                    snapped,
                    ref_tmpl,
                    canon_body_h,
                    min_cosine=0.57,
                    min_soft_iou=0.25,
                )
                broken_template_pruned_total += n_broken
                snapped = verified

            if len(snapped) >= min_variants_per_char:
                final_by_char[ch] = snapped

    # Cross-character rival-template confusion gate: prune misaligned variants that match a different
    # letter's template decisively better (e.g., 2-minim cropped 'm' -> 'n', mis-sliced 'e' -> 'a'/'o'/'s')
    final_by_char, rival_confused_pruned_total = _prune_rival_confused_glyphs(
        final_by_char,
        consensus_masks,
        canon_body_h,
        script_prior=eff_prior,
    )

    # Neighbor-context bigram fusion gate: prune accidentally fused 2-letter crops (e.g. Gothic 'ex' as 'x')
    final_by_char, fused_bigram_pruned_total, _ = _prune_fused_bigram_glyphs(
        final_by_char,
        consensus_masks,
        canon_body_h,
        script_prior=eff_prior,
    )

    # Gentle per-character height outlier harmonization (pulls stray tiny/oversized variants back to char median)
    final_by_char, height_harmonized_count = _harmonize_char_height_outliers(final_by_char)
    measured_core_xh = _measure_bank_core_xheight(final_by_char, eff_script, canon_body_h)

    # Bank-wide mild sharpness + tonal-curve harmonization: bring soft/pale/heavy outlier glyphs
    # gently into the same coherent optical density & crispness region (zero exterior halos!)
    all_sh = [
        _glyph_edge_sharpness(g.alpha)
        for glist in final_by_char.values()
        for g in glist
    ]
    all_sh_pos = [s for s in all_sh if s > 0.05]
    target_sh = float(max(0.46, min(0.74, float(np.percentile(all_sh_pos, 75))))) if all_sh_pos else 0.56

    all_p50 = []
    for glist in final_by_char.values():
        for g in glist:
            ink_v = g.alpha[g.alpha > 36]
            if ink_v.size >= 8:
                p92 = max(45.0, float(np.percentile(ink_v, 92)))
                all_p50.append(float(np.median(ink_v)) / p92)
    target_p50 = float(max(0.58, min(0.80, float(np.median(all_p50))))) if all_p50 else 0.72

    sharp_harmonized_count = 0
    curve_harmonized_count = 0
    if all_sh_pos:
        for ch, glist in list(final_by_char.items()):
            updated: list[AllographGlyph] = []
            for g in glist:
                cur_a = g.alpha
                cur_a, did_sh = _harmonize_glyph_sharpness(cur_a, target_sharpness=target_sh)
                if did_sh:
                    sharp_harmonized_count += 1
                cur_a, did_cv = _harmonize_glyph_tonal_curve(cur_a, target_p50=target_p50)
                if did_cv:
                    curve_harmonized_count += 1
                if did_sh or did_cv:
                    updated.append(
                        AllographGlyph(
                            char=g.char,
                            alpha=cur_a,
                            baseline_y=g.baseline_y,
                            advance_px=g.advance_px,
                            origin_id=g.origin_id,
                            script=g.script,
                            source_stem=g.source_stem,
                            line_id=g.line_id,
                            confidence=g.confidence,
                            is_rtl=g.is_rtl,
                            left_char=g.left_char,
                            right_char=g.right_char,
                        )
                    )
                else:
                    updated.append(g)
            final_by_char[ch] = updated

    # Score every final glyph with composite paleographic `quality_score` and sort variants best-first
    final_by_char = _score_and_rank_bank_glyphs(
        final_by_char,
        consensus_masks,
        canon_body_h,
        script_prior=eff_prior,
        max_variants_per_char=max_variants_per_char,
    )
    all_q = [g.quality_score for gl in final_by_char.values() for g in gl if g.quality_score > 0.0]
    mean_q = round(float(np.mean(all_q)), 4) if all_q else 0.0

    # Summarize real manuscript ink CIE L*a*b* & HSV saturation region
    if ink_bgr_samples:
        med_bgr_arr = np.median(np.stack(ink_bgr_samples, axis=0), axis=0)
        med_bgr = [int(max(12, min(140, round(float(v))))) for v in med_bgr_arr]
    else:
        med_bgr = [34, 42, 52]
    px_ink = np.array([[med_bgr]], dtype=np.uint8)
    lab_ink = cv2.cvtColor(px_ink, cv2.COLOR_BGR2LAB)[0, 0]
    hsv_ink = cv2.cvtColor(px_ink, cv2.COLOR_BGR2HSV)[0, 0]
    ink_color_stats: dict[str, Any] = {
        "median_bgr": med_bgr,
        "median_lab": [int(lab_ink[0]), int(lab_ink[1]), int(lab_ink[2])],
        "median_hsv_sat": int(hsv_ink[1]),
        "target_p50_density": round(target_p50, 3),
        "samples": len(ink_bgr_samples),
    }

    # Independent final zero-leakage verification over every single kept glyph
    eval_overlap = 0
    if raw_ex or norm_ex:
        for glist in final_by_char.values():
            for g in glist:
                if _is_stem_excluded(g.source_stem, raw_ex, norm_ex):
                    eval_overlap += 1

    med_space = (
        float(np.median(word_gaps_norm))
        if word_gaps_norm
        else float(max(12.0, canon_body_h * 0.48))
    )
    med_space = float(max(canon_body_h * 0.30, min(canon_body_h * 1.15, med_space)))
    median_line_h = float(canon_body_h * 1.65)

    # Summarize measured horizontal & vertical inter-letter spacing dynamics for this scribe
    spacing_stats: dict[str, Any] = {
        "pair_count": len(dx_gaps),
        "dy_pair_count": len(dy_steps),
        "dx_gap_median_px": round(float(np.median(dx_gaps)), 2) if dx_gaps else round(max(1.0, canon_body_h * 0.06), 2),
        "dx_gap_std_px": round(float(np.std(dx_gaps)), 2) if len(dx_gaps) >= 2 else 1.2,
        "dx_gap_p10_px": round(float(np.percentile(dx_gaps, 10)), 2) if dx_gaps else 0.0,
        "dx_gap_p90_px": round(float(np.percentile(dx_gaps, 90)), 2) if dx_gaps else round(max(2.5, canon_body_h * 0.14), 2),
        "touch_rate": round(float(sum(1 for g in dx_gaps if g <= 1.0) / float(len(dx_gaps))), 4) if dx_gaps else 0.15,
        "dy_step_std_px": round(float(np.std(dy_steps)), 2) if len(dy_steps) >= 2 else 1.2,
        "dy_step_iqr_px": round(float(np.percentile(dy_steps, 75) - np.percentile(dy_steps, 25)), 2) if len(dy_steps) >= 4 else 1.4,
        "dy_offset_std_px": round(float(np.std(y_offsets_base)), 2) if len(y_offsets_base) >= 2 else 1.4,
        "word_gap_median_px": round(float(med_space), 2),
        "word_gap_std_px": round(float(np.std(word_gaps_norm)), 2) if len(word_gaps_norm) >= 2 else round(float(med_space * 0.18), 2),
        "bigram_dx_median_px": {
            bg: round(float(np.median(vals)), 2)
            for bg, vals in sorted(bigram_dx_samples.items(), key=lambda kv: -len(kv[1]))[:120]
            if len(vals) >= 3
        },
    }

    return AllographBank(
        bank_id=clean_bank_id,
        script=eff_script,
        is_rtl=eff_rtl,
        origin_ids=sorted(origin_set) if origin_set else sorted({ln.origin_id for ln in loaded_lines}),
        median_line_height_px=median_line_h,
        space_advance_px=med_space,
        glyphs_by_char=final_by_char,
        consensus_masks=consensus_masks,
        zero_leakage_verified=bool(quarantine_enforced and eval_overlap == 0),
        eval_overlap_count=int(eval_overlap),
        spacing_stats=spacing_stats,
        ink_color_stats=ink_color_stats,
        license=eff_license,
        commercial_safe=eff_commercial_safe,
        source_attributions=resolved_attrs,
        harvest_stats={
            "backend": "monotonic_dp_cpu",
            "template_guided_pass2": bool(used_template_guided),
            "lines_loaded": len(loaded_lines),
            "lines_prepared": len(prepared),
            "lines_word_aligned": lines_word_aligned,
            "words_aligned": words_total,
            "words_char_segmented": words_segmented,
            "raw_glyphs_harvested": raw_total,
            "glyphs_pruned_medoid": pruned_total,
            "glyphs_pruned_broken_template": broken_template_pruned_total,
            "glyphs_pruned_rival_confused": rival_confused_pruned_total,
            "glyphs_pruned_fused_bigram": fused_bigram_pruned_total,
            "consensus_trimmed_count": consensus_trimmed_total,
            "consensus_doc_only_chars": consensus_doc_only_chars,
            "consensus_prior_blended_chars": consensus_prior_blended_chars,
            "bank_target_sharpness": round(target_sh, 3),
            "glyphs_sharpness_harmonized": sharp_harmonized_count,
            "bank_target_p50_density": round(target_p50, 3),
            "glyphs_curve_harmonized": curve_harmonized_count,
            "core_xheight_px": round(measured_core_xh, 2),
            "glyphs_neighborhood_rescaled": nb_rescaled_count,
            "glyphs_height_harmonized": height_harmonized_count,
            "mean_quality_score": mean_q,
            "final_glyphs": sum(len(v) for v in final_by_char.values()),
            "final_chars": len(final_by_char),
            "canonical_body_height_px": round(canon_body_h, 2),
            "quarantined_lines": quarantined_lines,
            "skipped_markup": skipped_markup,
            "skipped_low_ink": skipped_low_ink,
        },
    )


def harvest_from_char_boxes(
    line_records: Sequence[dict[str, Any]],
    *,
    bank_id: str,
    script: str = "unknown",
    is_rtl: bool | None = None,
    eval_root: Path | None = Path("data/eval"),
    exclude_stems: set[str] | None = None,
    script_prior: ScriptConsensusPrior | None = None,
    min_conf: float = 0.25,
    max_variants_per_char: int = 32,
    outlier_prune_frac: float = 0.18,
    strip_diacritics: bool = False,
    target_body_height_px: float | None = None,
) -> AllographBank:
    """CTC Forced-Alignment Importer: harvest an `AllographBank` from pre-aligned char/PAW boxes.

    Each item in `line_records` is a dict containing:
      - `image_bgr`: `np.ndarray` (H, W, 3) OR `image_path`: `Path | str`
      - `char_boxes`: list of `{"char": str, "bbox": [x0, y0, x1, y1], "conf": float (optional)}`
      - `baseline_y`: float OR `baseline`: list of `(x, y)` points
      - Optional: `origin_id`, `source_stem`, `line_id`, `script`.

    Designed so joining cursive scripts (Arabic / Syriac / German Kurrent PAWs) produced by
    CTC forced alignment can plug straight into the same `AllographBank` & Living Font renderer.
    """
    quarantine_enforced = False
    if exclude_stems is not None:
        eff_exclude = set(exclude_stems)
        quarantine_enforced = True
    elif eval_root is not None and Path(eval_root).exists():
        eff_exclude = load_eval_exclude_stems(Path(eval_root))
        quarantine_enforced = True
    else:
        eff_exclude = set()

    raw_ex, norm_ex = _build_exclude_lookup(eff_exclude)
    eff_script = (script or "unknown").strip().lower()
    eff_rtl = is_rtl if is_rtl is not None else is_rtl_script(eff_script)
    clean_bank_id = re.sub(r"[^a-zA-Z0-9_\-]+", "_", bank_id).strip("_") or f"{eff_script}_ctc_bank"

    raw_by_char: dict[str, list[AllographGlyph]] = defaultdict(list)
    box_heights: list[float] = []
    space_gaps: list[float] = []
    origin_set: set[str] = set()
    quarantined_records = 0
    processed_records = 0

    for idx, rec in enumerate(line_records):
        src_stem = str(rec.get("source_stem") or "")
        if not src_stem and rec.get("image_path"):
            src_stem = Path(rec["image_path"]).stem
        if src_stem and _is_stem_excluded(src_stem, raw_ex, norm_ex):
            quarantined_records += 1
            continue

        img_bgr = rec.get("image_bgr")
        if img_bgr is None and rec.get("image_path"):
            p = Path(rec["image_path"])
            if p.exists():
                data = np.fromfile(str(p), dtype=np.uint8)
                img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            continue

        char_boxes = rec.get("char_boxes") or []
        if not char_boxes:
            continue

        alpha = extract_ink_layer(img_bgr)
        h, w = alpha.shape[:2]

        bl_pts = rec.get("baseline")
        if rec.get("baseline_y") is not None:
            bl_y = float(rec["baseline_y"])
        elif bl_pts and len(bl_pts) >= 1:
            bl_y = float(np.median([p[1] for p in bl_pts]))
        else:
            bl_y = float(0.75 * (h - 1))

        origin_id = str(rec.get("origin_id") or clean_bank_id)
        line_id = str(rec.get("line_id") or f"ctc_l{idx:04d}")
        rec_script = str(rec.get("script") or eff_script)
        processed_records += 1

        # Sort boxes left-to-right to measure inter-word gaps if spaces present
        sorted_boxes = sorted(char_boxes, key=lambda b: float(b["bbox"][0]))
        prev_x1: float | None = None

        for b in sorted_boxes:
            ch_raw = str(b.get("char") or "")
            conf = float(b.get("conf", 1.0))
            if conf < min_conf:
                continue
            bbox = b.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [int(round(float(v))) for v in bbox]
            x0 = max(0, min(w - 1, x0))
            x1 = max(x0 + 1, min(w, x1))
            y0 = max(0, min(h - 1, y0))
            y1 = max(y0 + 1, min(h, y1))

            if ch_raw.isspace():
                space_gaps.append(float(x1 - x0))
                prev_x1 = float(x1)
                continue

            ch = strip_combining_marks(ch_raw) if strip_diacritics else ch_raw
            if not ch:
                continue

            if prev_x1 is not None and (x0 - prev_x1) > 0.35 * (y1 - y0):
                space_gaps.append(float(x0 - prev_x1))
            prev_x1 = float(x1)

            patch = alpha[y0:y1, x0:x1]
            if patch.size == 0 or int(np.count_nonzero(patch > 0.10)) < 4:
                continue

            # Tight vertical crop inside box
            ys, xs = np.nonzero(patch > 0.10)
            py0 = max(0, int(ys.min()) - 1)
            py1 = min(patch.shape[0], int(ys.max()) + 2)
            px0 = max(0, int(xs.min()) - 1)
            px1 = min(patch.shape[1], int(xs.max()) + 2)
            tight = patch[py0:py1, px0:px1]
            if tight.shape[0] < 3 or tight.shape[1] < 2:
                continue

            local_bl = float(bl_y - (y0 + py0))
            adv = float(max(tight.shape[1], x1 - x0))
            box_heights.append(float(y1 - y0))

            alpha_u8 = np.clip(np.round(tight * 255.0), 0, 255).astype(np.uint8)
            raw_by_char[ch].append(
                AllographGlyph(
                    char=ch,
                    alpha=alpha_u8,
                    baseline_y=local_bl,
                    advance_px=adv,
                    origin_id=origin_id,
                    script=rec_script,
                    source_stem=src_stem,
                    line_id=line_id,
                    confidence=conf,
                    is_rtl=eff_rtl,
                )
            )
            origin_set.add(origin_id)

    # Optional scale normalization if target_body_height_px is specified
    med_h = float(np.median(box_heights)) if box_heights else 40.0
    if target_body_height_px is not None and med_h > 4.0:
        sc = float(target_body_height_px) / med_h
        if abs(sc - 1.0) > 0.04:
            for ch, glist in raw_by_char.items():
                for g in glist:
                    nh = max(3, int(round(g.alpha.shape[0] * sc)))
                    nw = max(2, int(round(g.alpha.shape[1] * sc)))
                    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
                    g.alpha = cv2.resize(g.alpha, (nw, nh), interpolation=interp)
                    g.baseline_y *= sc
                    g.advance_px *= sc
            med_h = float(target_body_height_px)
            space_gaps = [sg * sc for sg in space_gaps]

    raw_total = sum(len(v) for v in raw_by_char.values())
    pruned_total = 0
    consensus_trimmed_total = 0
    consensus_doc_only_chars = 0
    consensus_prior_blended_chars = 0
    consensus_masks: dict[str, np.ndarray] = {}
    final_by_char: dict[str, list[AllographGlyph]] = {}
    for ch in sorted(raw_by_char.keys(), key=lambda c: (ord(c[0]) if c else 0, c)):
        kept, n_pruned = _prune_char_outliers_medoid(
            raw_by_char[ch],
            outlier_prune_frac=outlier_prune_frac,
            max_variants_per_char=max_variants_per_char,
        )
        pruned_total += n_pruned
        kept, n_trimmed, canon_mask, c_mode = _apply_consensus_envelope_mask(
            kept,
            char=ch,
            body_h=med_h,
            script_prior=script_prior,
        )
        consensus_trimmed_total += n_trimmed
        if c_mode == "doc_only":
            consensus_doc_only_chars += 1
        elif c_mode == "prior_blended":
            consensus_prior_blended_chars += 1
        if canon_mask is not None:
            consensus_masks[ch] = canon_mask
        if kept:
            final_by_char[ch] = kept

    eval_overlap = 0
    if raw_ex or norm_ex:
        for glist in final_by_char.values():
            for g in glist:
                if g.source_stem and _is_stem_excluded(g.source_stem, raw_ex, norm_ex):
                    eval_overlap += 1

    med_space = float(np.median(space_gaps)) if space_gaps else float(max(12.0, med_h * 0.48))
    return AllographBank(
        bank_id=clean_bank_id,
        script=eff_script,
        is_rtl=eff_rtl,
        origin_ids=sorted(origin_set) if origin_set else [clean_bank_id],
        median_line_height_px=float(med_h * 1.45),
        space_advance_px=med_space,
        glyphs_by_char=final_by_char,
        consensus_masks=consensus_masks,
        zero_leakage_verified=bool(quarantine_enforced and eval_overlap == 0),
        eval_overlap_count=int(eval_overlap),
        harvest_stats={
            "backend": "ctc_char_boxes",
            "records_input": len(line_records),
            "records_processed": processed_records,
            "quarantined_records": quarantined_records,
            "raw_glyphs_harvested": raw_total,
            "glyphs_pruned_medoid": pruned_total,
            "glyphs_pruned_broken_template": 0,
            "consensus_trimmed_count": consensus_trimmed_total,
            "consensus_doc_only_chars": consensus_doc_only_chars,
            "consensus_prior_blended_chars": consensus_prior_blended_chars,
            "canonical_body_height_px": round(med_h, 2),
            "final_glyphs": sum(len(v) for v in final_by_char.values()),
            "final_chars": len(final_by_char),
        },
    )


# ---------------------------------------------------------------------------
# Visual Alphabet Contact Sheet (`render_allograph_contact_sheet`)
# ---------------------------------------------------------------------------


def _load_unicode_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Locate a crisp Unicode-capable TrueType font (supports Hebrew, Greek, Latin, Arabic)."""
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
    ]
    for fp in candidates:
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_allograph_contact_sheet(
    bank: AllographBank,
    out_path: Path | None = None,
    *,
    max_variants_shown: int = 10,
    cell_w: int = 62,
    row_h: int = 68,
    parchment_rgb: tuple[int, int, int] = (242, 234, 216),
    ink_rgb: tuple[int, int, int] = (34, 28, 22),
) -> np.ndarray:
    """Render a visual alphabet contact sheet with readable ASCII/romanization labels & baseline guide.

    Each row displays:
      - Reference Unicode glyph + readable ASCII romanization/name + `(N vars)`
      - Up to `max_variants_shown` harvested scribal variants composited onto warm parchment
        aligned to a faint horizontal baseline guide line.

    Returns BGR `np.ndarray` (and optionally saves to `out_path`).
    """
    chars = bank.sorted_chars()
    label_w = 270
    n_cols_cells = max(1, int(max_variants_shown))
    block_w = label_w + n_cols_cells * cell_w + 16
    header_h = 64

    # Use 2 side-by-side columns when there are many characters so the sheet stays legible
    n_panel_cols = 2 if len(chars) > 28 else 1
    n_rows_per_col = max(1, int(math.ceil(len(chars) / float(n_panel_cols)))) if chars else 1
    total_w = n_panel_cols * block_w + (n_panel_cols - 1) * 14
    total_h = header_h + n_rows_per_col * row_h + 16

    img_pil = Image.new("RGB", (total_w, total_h), (28, 30, 35))
    draw = ImageDraw.Draw(img_pil)

    font_title = _load_unicode_font(19)
    font_sub = _load_unicode_font(13)
    font_glyph_ref = _load_unicode_font(28)
    font_lbl = _load_unicode_font(13)

    # Header banner
    zl_badge = (
        f"ZERO-LEAKAGE OK (eval_overlap={bank.eval_overlap_count})"
        if bank.zero_leakage_verified and bank.eval_overlap_count == 0
        else f"UNVERIFIED / overlap={bank.eval_overlap_count}"
    )
    dir_str = "RTL" if bank.is_rtl else "LTR"
    lic_tag = f"{bank.license} ({'Commercial-Safe' if bank.commercial_safe else 'NC/Verify'})"
    title = f"Living Font Allograph Bank: {bank.bank_id}  [{bank.script.upper()} | {dir_str}]"
    sub = (
        f"Chars: {bank.char_count}  |  Variants: {bank.total_glyphs}  |  "
        f"License: {lic_tag}  |  {zl_badge}"
    )
    draw.text((14, 10), title, fill=(246, 240, 224), font=font_title)
    draw.text(
        (14, 38),
        sub,
        fill=(132, 232, 152) if (bank.zero_leakage_verified and bank.eval_overlap_count == 0) else (246, 178, 96),
        font=font_sub,
    )

    if not chars:
        draw.text((20, header_h + 20), "(No glyphs harvested)", fill=(220, 200, 180), font=font_title)
        bgr = cv2.cvtColor(np.asarray(img_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            img_pil.save(out_path, quality=92)
        return bgr

    # Convert to numpy RGB for crisp alpha compositing of scribal glyphs, then back to PIL for labels
    canvas_rgb = np.asarray(img_pil, dtype=np.uint8).copy()

    # Baseline sits at 70% down each cell row so ascenders & descenders both have breathing room
    cell_bl_offset = int(round(row_h * 0.70))
    # Target scale so the bank's typical body height fits comfortably inside ~52% of row_h
    est_body_h = max(16.0, bank.median_line_height_px / 1.65)
    display_scale = min(1.15, (row_h * 0.50) / est_body_h)

    ink_arr = np.asarray(ink_rgb, dtype=np.float32)[None, None, :]

    for idx, ch in enumerate(chars):
        panel_col = idx // n_rows_per_col
        panel_row = idx % n_rows_per_col
        bx0 = panel_col * (block_w + 14)
        ry0 = header_h + panel_row * row_h

        # Alternating subtle parchment tint on the variant strip
        strip_bg = parchment_rgb if (panel_row % 2 == 0) else (
            max(0, parchment_rgb[0] - 8),
            max(0, parchment_rgb[1] - 8),
            max(0, parchment_rgb[2] - 8),
        )
        # Label column dark slate card
        canvas_rgb[ry0 : ry0 + row_h - 2, bx0 : bx0 + label_w] = (38, 42, 48) if (panel_row % 2 == 0) else (44, 48, 55)
        # Parchment strip for glyph cells
        sx0 = bx0 + label_w
        sx1 = bx0 + block_w - 8
        canvas_rgb[ry0 : ry0 + row_h - 2, sx0:sx1] = strip_bg

        # Faint horizontal baseline guide across the parchment strip
        bl_row_y = ry0 + cell_bl_offset
        if 0 <= bl_row_y < total_h:
            canvas_rgb[bl_row_y, sx0:sx1] = (198, 176, 152)

        # Subtle vertical cell dividers
        for c_i in range(n_cols_cells):
            vx = sx0 + c_i * cell_w
            canvas_rgb[ry0 : ry0 + row_h - 2, vx : vx + 1] = (218, 206, 184)

        variants = bank.glyphs_by_char.get(ch) or []
        for v_i, g in enumerate(variants[:n_cols_cells]):
            gh, gw = g.alpha.shape[:2]
            if gh < 2 or gw < 2:
                continue
            sc = display_scale
            # Ensure unusually tall or wide variants never overflow their cell
            sc = min(sc, (cell_w - 10) / float(gw), (row_h - 10) / float(gh))
            nh = max(2, int(round(gh * sc)))
            nw = max(2, int(round(gw * sc)))
            interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
            a_rs = cv2.resize(g.alpha.astype(np.float32) / 255.0, (nw, nh), interpolation=interp)
            bl_scaled = g.baseline_y * sc

            cell_x0 = sx0 + v_i * cell_w
            gx = cell_x0 + (cell_w - nw) // 2
            gy = int(round(bl_row_y - bl_scaled))
            # Clamp gently inside row if extreme ascender/descender
            gy = max(ry0 + 2, min(ry0 + row_h - 4 - nh, gy))

            # Composite ink onto parchment cell
            dy0 = max(ry0, gy)
            dy1 = min(ry0 + row_h - 2, gy + nh)
            dx0 = max(cell_x0, gx)
            dx1 = min(cell_x0 + cell_w, gx + nw)
            if dy1 <= dy0 or dx1 <= dx0:
                continue
            sy0_g = dy0 - gy
            sx0_g = dx0 - gx
            a_crop = a_rs[sy0_g : sy0_g + (dy1 - dy0), sx0_g : sx0_g + (dx1 - dx0), None]
            bg_roi = canvas_rgb[dy0:dy1, dx0:dx1].astype(np.float32)
            blended = bg_roi * (1.0 - a_crop) + ink_arr * a_crop
            canvas_rgb[dy0:dy1, dx0:dx1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    # Render Unicode reference glyphs + readable ASCII romanization labels via PIL
    final_pil = Image.fromarray(canvas_rgb)
    draw2 = ImageDraw.Draw(final_pil)
    for idx, ch in enumerate(chars):
        panel_col = idx // n_rows_per_col
        panel_row = idx % n_rows_per_col
        bx0 = panel_col * (block_w + 14)
        ry0 = header_h + panel_row * row_h
        n_vars = len(bank.glyphs_by_char.get(ch) or [])
        lbl = readable_char_label(ch)

        # Reference Unicode glyph badge on left
        draw2.text((bx0 + 12, ry0 + 14), ch, fill=(248, 224, 156), font=font_glyph_ref)
        # Readable ASCII label + variant count
        draw2.text((bx0 + 54, ry0 + 15), lbl[:28], fill=(236, 238, 242), font=font_lbl)
        draw2.text((bx0 + 54, ry0 + 36), f"{n_vars} variants", fill=(148, 206, 244), font=font_lbl)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".png":
            final_pil.save(out_path, format="PNG")
        else:
            final_pil.save(out_path, format="JPEG", quality=92)

    return cv2.cvtColor(np.asarray(final_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# On-the-Fly "Living Font" Line Renderer (`render_living_font_line`)
# ---------------------------------------------------------------------------


def _order_text_visual(text: str, is_rtl: bool) -> list[tuple[str, int]]:
    """Return `[(char, logical_index), ...]` in visual left-to-right laydown order."""
    indexed = [(ch, idx) for idx, ch in enumerate(text)]
    if not is_rtl:
        return indexed
    # Reverse full sequence for RTL, while keeping embedded ASCII digit runs left-to-right
    rev = list(reversed(indexed))
    out: list[tuple[str, int]] = []
    i = 0
    while i < len(rev):
        if rev[i][0].isascii() and rev[i][0].isdigit():
            j = i
            while j < len(rev) and rev[j][0].isascii() and rev[j][0].isdigit():
                j += 1
            out.extend(reversed(rev[i:j]))
            i = j
        else:
            out.append(rev[i])
            i += 1
    return out


def _lookup_char_variants(
    ch: str,
    bank: AllographBank,
) -> tuple[str | None, list[AllographGlyph], float]:
    """Resolve a character to available allograph variants + optional scale factor."""
    if ch in bank.glyphs_by_char and bank.glyphs_by_char[ch]:
        return ch, bank.glyphs_by_char[ch], 1.0
    stripped = strip_combining_marks(ch)
    if stripped and stripped in bank.glyphs_by_char and bank.glyphs_by_char[stripped]:
        return stripped, bank.glyphs_by_char[stripped], 1.0
    # Case fallback for bicameral scripts (Latin / Greek / Cyrillic)
    if stripped:
        lo = stripped.lower()
        if lo in bank.glyphs_by_char and bank.glyphs_by_char[lo]:
            return lo, bank.glyphs_by_char[lo], (1.14 if stripped.isupper() else 1.0)
        up = stripped.upper()
        if up in bank.glyphs_by_char and bank.glyphs_by_char[up]:
            return up, bank.glyphs_by_char[up], (0.88 if stripped.islower() else 1.0)
    return None, [], 1.0


def _apply_mild_elastic_warp(
    alpha_f: np.ndarray,
    rng: random.Random,
    *,
    amplitude_px: float = 0.65,
) -> np.ndarray:
    """Apply subtle low-frequency elastic displacement so strokes feel naturally handwritten."""
    h, w = alpha_f.shape[:2]
    if h < 12 or w < 24 or amplitude_px <= 0.05:
        return alpha_f
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    gw = max(4, w // 48)
    gh = max(3, h // 24)
    dx = cv2.resize(
        np_rng.normal(0.0, amplitude_px, size=(gh, gw)).astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    dy = cv2.resize(
        np_rng.normal(0.0, amplitude_px * 0.75, size=(gh, gw)).astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    warped = cv2.remap(
        alpha_f,
        xx + dx,
        yy + dy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return np.clip(warped, 0.0, 1.0)


def _synth_punct_glyph(ch: str, body_h: float) -> tuple[np.ndarray, float, float] | None:
    """Synthesize a clean ink-style punctuation mark (period, comma, colon) when not in bank."""
    r = max(2, int(round(body_h * 0.075)))
    if ch == ".":
        sz = r * 2 + 3
        a = np.zeros((sz, sz), dtype=np.float32)
        cv2.circle(a, (sz // 2, sz // 2), r, 0.90, -1, lineType=cv2.LINE_AA)
        return a, float(sz - 1), float(sz + 3)
    if ch == ":":
        hh = max(10, int(round(body_h * 0.55)))
        ww = r * 2 + 3
        a = np.zeros((hh, ww), dtype=np.float32)
        cv2.circle(a, (ww // 2, r + 1), r, 0.88, -1, lineType=cv2.LINE_AA)
        cv2.circle(a, (ww // 2, hh - r - 2), r, 0.88, -1, lineType=cv2.LINE_AA)
        return a, float(hh), float(ww + 4)
    if ch == ",":
        hh = r * 4 + 3
        ww = r * 2 + 4
        a = np.zeros((hh, ww), dtype=np.float32)
        cv2.circle(a, (ww // 2, r + 1), r, 0.88, -1, lineType=cv2.LINE_AA)
        cv2.line(a, (ww // 2 + r // 2, r + 2), (ww // 2 - r // 2, hh - 2), 0.78, max(1, r - 1), lineType=cv2.LINE_AA)
        return a, float(r * 2 + 1), float(ww + 3)
    return None


def render_living_font_line(
    text: str,
    bank: AllographBank,
    *,
    rng: random.Random | None = None,
    seed: int = 42,
    line_id: str | None = None,
    baseline_drift_px: float = 1.5,
    vertical_jitter_px: float | None = None,
    horizontal_jitter_px: float | None = None,
    use_measured_spacing: bool = True,
    tilt_deg_max: float = 2.2,
    scale_jitter: float = 0.05,
    kerning_jitter: float = 0.10,
    opacity_range: tuple[float, float] = (0.85, 1.0),
    elastic_warp: bool = True,
    bg_bgr: tuple[int, int, int] = (238, 241, 244),
    ink_bgr: tuple[int, int, int] = (26, 30, 36),
    use_measured_ink_color: bool = False,
    color_jitter_lab: float = 2.5,
    quality_power: float = 2.5,
    return_char_boxes: bool = False,
) -> IsolatedLine | tuple[IsolatedLine, list[dict[str, Any]]]:
    """Render arbitrary `text` on-the-fly in a harvested scribe's allograph hand.

    Features:
      - Exact RTL (`bank.is_rtl=True`) vs LTR visual glyph laydown while keeping logical
        Unicode order verbatim in `IsolatedLine.text`.
      - Anti-repeat variant sampling: never reuses the identical allograph bitmap on
        consecutive occurrences when `>= 2` variants exist.
      - Data-driven horizontal & vertical scribal jitter: combines smooth random-walk
        baseline drift (`baseline_drift_px`), independent per-letter vertical bounce
        (`vertical_jitter_px`, auto-calibrated from `bank.spacing_stats['dy_step_std_px']`
        when `use_measured_spacing=True`), empirical inter-letter gaps + bigram kerning +
        `horizontal_jitter_px`, per-glyph tilt, scale/pressure jitter, and optional elastic warp.
      - Outputs a clean parchment-ready `IsolatedLine` (`origin_id=f"living_font_{bank.bank_id}"`)
        that plugs directly into `compose_multi_orient_page()`, plus optional exact per-character
        ground-truth boxes (`return_char_boxes=True`).
    """
    if not bank.glyphs_by_char:
        raise ValueError(f"AllographBank '{bank.bank_id}' has no harvested glyphs")

    r = rng if rng is not None else random.Random(seed)
    logical_text = (text or "").strip()
    if not logical_text:
        raise ValueError("Cannot render empty text")

    visual_seq = _order_text_visual(logical_text, bank.is_rtl)
    body_h = max(16.0, bank.median_line_height_px / 1.65)
    sp_stats = bank.spacing_stats if (use_measured_spacing and bank.spacing_stats) else {}
    bigram_dx_map: dict[str, float] = dict(sp_stats.get("bigram_dx_median_px") or {})

    if sp_stats and int(sp_stats.get("pair_count", 0)) >= 8:
        inter_glyph_gap = float(max(-1.0, min(body_h * 0.22, float(sp_stats.get("dx_gap_median_px", body_h * 0.06)))))
        eff_h_jitter = float(
            horizontal_jitter_px
            if horizontal_jitter_px is not None
            else max(0.5, min(3.8, float(sp_stats.get("dx_gap_std_px", 1.2)) * 0.45))
        )
        eff_v_jitter = float(
            vertical_jitter_px
            if vertical_jitter_px is not None
            else max(0.35, min(3.2, float(sp_stats.get("dy_step_std_px", 1.2)) * 0.42))
        )
        word_gap_std = float(sp_stats.get("word_gap_std_px", bank.space_advance_px * 0.16))
    else:
        inter_glyph_gap = max(1.0, body_h * 0.06)
        eff_h_jitter = float(horizontal_jitter_px if horizontal_jitter_px is not None else max(0.5, body_h * 0.035))
        eff_v_jitter = float(vertical_jitter_px if vertical_jitter_px is not None else 0.55)
        word_gap_std = float(bank.space_advance_px * 0.16)

    # Anti-repeat tracking: last chosen variant index per bank key + unused pool preference
    last_idx: dict[str, int] = {}
    used_counts: dict[str, list[int]] = {}

    # Stage 1: Sample & transform each glyph, compute exact layout positions
    placements: list[dict[str, Any]] = []
    cursor_x = 14.0
    drift_y = 0.0
    global_slope = math.tan(math.radians(r.uniform(-0.35, 0.35)))
    prev_ch_vis: str | None = None

    for ch, logical_idx in visual_seq:
        if ch.isspace():
            sp = r.gauss(bank.space_advance_px, max(1.0, word_gap_std * 0.65))
            sp = max(bank.space_advance_px * 0.72, min(bank.space_advance_px * 1.38, sp))
            cursor_x += max(6.0, sp)
            # Gentle baseline drift step across word space
            drift_y = max(-baseline_drift_px, min(baseline_drift_px, 0.65 * drift_y + r.gauss(0.0, 0.45)))
            prev_ch_vis = None
            continue

        resolved_key, variants, fallback_scale = _lookup_char_variants(ch, bank)
        if not variants:
            # Handle simple punctuation cleanly if missing from bank
            punct = _synth_punct_glyph(ch, body_h)
            if punct is not None:
                p_alpha, p_bl, p_adv = punct
                placements.append(
                    {
                        "char": ch,
                        "logical_index": logical_idx,
                        "variant_idx": -1,
                        "alpha": p_alpha,
                        "x0": cursor_x,
                        "bl_y": drift_y + global_slope * cursor_x,
                        "v_jitter": 0.0,
                        "glyph_bl_y": p_bl,
                        "opacity": r.uniform(opacity_range[0], opacity_range[1]),
                    }
                )
                cursor_x += p_adv
                prev_ch_vis = None
            continue

        assert resolved_key is not None
        n_v = len(variants)
        if resolved_key not in used_counts:
            used_counts[resolved_key] = [0] * n_v

        if n_v == 1:
            v_idx = 0
        else:
            prev_i = last_idx.get(resolved_key, -1)
            cands = [i for i in range(n_v) if i != prev_i]
            has_q = any(float(variants[i].quality_score) > 0.0 for i in cands)
            if float(quality_power) > 0.0 and has_q:
                # Quality-weighted probabilistic sampling with gentle usage decay + strict anti-repeat:
                # highest-ranking variants are drawn most often while preserving genuine scribal diversity!
                qp = max(0.0, float(quality_power))
                weights = [
                    (max(0.15, float(variants[i].quality_score) if variants[i].quality_score > 0.0 else float(variants[i].confidence)) ** qp)
                    / (1.0 + 0.65 * float(used_counts[resolved_key][i]))
                    for i in cands
                ]
                v_idx = r.choices(cands, weights=weights, k=1)[0]
            else:
                # Uniform anti-repeat least-used pool when quality_power == 0 or legacy unranked bank
                min_use = min(used_counts[resolved_key][i] for i in cands)
                pool = [i for i in cands if used_counts[resolved_key][i] <= min_use + 1] or cands
                v_idx = r.choice(pool)

        last_idx[resolved_key] = v_idx
        used_counts[resolved_key][v_idx] += 1
        glyph = variants[v_idx]

        # Apply empirical bigram horizontal offset + horizontal jitter BEFORE placing this glyph
        if prev_ch_vis is not None:
            bg_key = f"{prev_ch_vis}{ch}"
            gap_base = float(bigram_dx_map.get(bg_key, inter_glyph_gap))
            gap_base = max(-1.5, min(body_h * 0.25, gap_base))
            dx_jit = r.gauss(0.0, eff_h_jitter) if eff_h_jitter > 0.0 else 0.0
            dx_jit = max(-eff_h_jitter * 2.0, min(eff_h_jitter * 2.0, dx_jit))
            cursor_x += max(-1.8, gap_base + dx_jit)

        # Subtle per-glyph scale + tilt jitter + uniform inkwell optical-density normalization
        sc = fallback_scale * r.uniform(1.0 - scale_jitter, 1.0 + scale_jitter)
        tilt = r.uniform(-tilt_deg_max, tilt_deg_max)
        g_alpha = glyph.alpha.astype(np.float32) / 255.0
        ink_px = g_alpha[g_alpha > 0.14]
        if ink_px.size >= 8:
            p92 = float(np.percentile(ink_px, 92))
            if 0.25 < p92 < 0.96:
                g_alpha = np.clip(g_alpha / p92, 0.0, 1.0)
        gh, gw = g_alpha.shape[:2]

        # Rotate & scale around glyph center while tracking exact baseline_y
        nw = max(2, int(math.ceil(gw * sc)) + 4)
        nh = max(2, int(math.ceil(gh * sc)) + 4)
        cx_in, cy_in = (gw - 1) * 0.5, (gh - 1) * 0.5
        cx_out, cy_out = (nw - 1) * 0.5, (nh - 1) * 0.5
        M = cv2.getRotationMatrix2D((cx_in, cy_in), tilt, sc)
        M[0, 2] += cx_out - cx_in
        M[1, 2] += cy_out - cy_in
        g_xform = cv2.warpAffine(
            g_alpha,
            M,
            (nw, nh),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        g_xform = np.clip(g_xform, 0.0, 1.0)
        # Transform glyph baseline anchor point (cx_in, glyph.baseline_y)
        new_bl_y = float(M[1, 0] * cx_in + M[1, 1] * glyph.baseline_y + M[1, 2])

        # Trim zero/dust-alpha padding tightly after affine warp (prevents faint halos inflating bboxes!)
        g_xform = np.where(g_xform >= 0.08, g_xform, 0.0)
        nz_y, nz_x = np.nonzero(g_xform >= 0.12)
        if nz_y.size == 0:
            nz_y, nz_x = np.nonzero(g_xform >= 0.08)
        if nz_y.size > 0:
            ty0, ty1 = int(nz_y.min()), int(nz_y.max()) + 1
            tx0, tx1 = int(nz_x.min()), int(nz_x.max()) + 1
            g_xform = g_xform[ty0:ty1, tx0:tx1]
            new_bl_y -= float(ty0)

        # Smooth random-walk baseline drift + independent per-letter vertical bounce jitter
        drift_y = 0.72 * drift_y + r.gauss(0.0, baseline_drift_px * 0.35)
        drift_y = max(-baseline_drift_px, min(baseline_drift_px, drift_y))
        v_jit = r.gauss(0.0, eff_v_jitter) if eff_v_jitter > 0.0 else 0.0
        v_jit = max(-eff_v_jitter * 2.2, min(eff_v_jitter * 2.2, v_jit))
        target_bl = drift_y + global_slope * cursor_x

        placements.append(
            {
                "char": ch,
                "logical_index": logical_idx,
                "variant_idx": v_idx,
                "alpha": g_xform,
                "x0": cursor_x,
                "bl_y": target_bl,
                "v_jitter": v_jit,
                "glyph_bl_y": new_bl_y,
                "opacity": r.uniform(opacity_range[0], opacity_range[1]),
            }
        )

        # Advance strictly by tight ink width (inter-letter gap + horizontal jitter already applied above!)
        base_adv = float(g_xform.shape[1])
        adv_step = base_adv * r.uniform(1.0 - kerning_jitter * 0.50, 1.0 + kerning_jitter * 0.50)
        cursor_x += max(2.0, adv_step)
        prev_ch_vis = ch

    if not placements:
        raise ValueError(f"None of the characters in {logical_text!r} could be rendered from bank '{bank.bank_id}'")

    # Stage 2: Compute tight canvas bounding box with generous breathing margin
    pad_x = 14
    pad_y = max(10, int(round(body_h * 0.25)))
    min_y = min(p["bl_y"] + p["v_jitter"] - p["glyph_bl_y"] for p in placements)
    max_y = max(p["bl_y"] + p["v_jitter"] - p["glyph_bl_y"] + p["alpha"].shape[0] for p in placements)
    max_x = max(p["x0"] + p["alpha"].shape[1] for p in placements)

    y_shift = float(-math.floor(min_y) + pad_y)
    canvas_h = max(24, int(math.ceil(max_y + y_shift)) + pad_y)
    canvas_w = max(40, int(math.ceil(max_x)) + pad_x)

    alpha_canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    eff_ink_bgr: tuple[int, int, int] = (int(ink_bgr[0]), int(ink_bgr[1]), int(ink_bgr[2]))
    if use_measured_ink_color and bank.ink_color_stats and bank.ink_color_stats.get("median_bgr"):
        mb = bank.ink_color_stats["median_bgr"]
        eff_ink_bgr = (int(mb[0]), int(mb[1]), int(mb[2]))
    ink_color_canvas = np.broadcast_to(
        np.asarray(eff_ink_bgr, dtype=np.float32)[None, None, :],
        (canvas_h, canvas_w, 3),
    ).copy()
    char_boxes: list[dict[str, Any]] = []
    bl_samples: list[tuple[float, float]] = []

    for p in placements:
        ga = p["alpha"] * float(p["opacity"])
        gh, gw = ga.shape[:2]
        ix0 = int(round(p["x0"]))
        iy0 = int(round(p["bl_y"] + p["v_jitter"] + y_shift - p["glyph_bl_y"]))

        dy0 = max(0, iy0)
        dy1 = min(canvas_h, iy0 + gh)
        dx0 = max(0, ix0)
        dx1 = min(canvas_w, ix0 + gw)
        if dy1 <= dy0 or dx1 <= dx0:
            continue

        sy0 = dy0 - iy0
        sx0 = dx0 - ix0
        sub_a = ga[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
        # Max/screen compositing prevents unnatural dark double-stamping if serifs slightly kiss
        roi = alpha_canvas[dy0:dy1, dx0:dx1]
        alpha_canvas[dy0:dy1, dx0:dx1] = np.clip(roi + sub_a - roi * sub_a, 0.0, 1.0)

        # Harmonize per-glyph CIE L*a*b* & HSV saturation gently within the same inkwell color region
        g_col = _sample_harmonized_ink_bgr(eff_ink_bgr, r, lab_jitter=color_jitter_lab)
        col_arr = np.asarray(g_col, dtype=np.float32)[None, None, :]
        w_col = np.clip(sub_a, 0.0, 1.0)[:, :, None]
        ink_color_canvas[dy0:dy1, dx0:dx1] = ink_color_canvas[dy0:dy1, dx0:dx1] * (1.0 - w_col) + col_arr * w_col

        char_boxes.append(
            {
                "char": p["char"],
                "logical_index": int(p["logical_index"]),
                "variant_idx": int(p["variant_idx"]),
                "bbox": [int(dx0), int(dy0), int(dx1), int(dy1)],
            }
        )
        bl_samples.append((0.5 * (dx0 + dx1), float(p["bl_y"] + y_shift)))

    if elastic_warp:
        alpha_canvas = _apply_mild_elastic_warp(alpha_canvas, r, amplitude_px=0.55)

    # Composite alpha_canvas + harmonized Lab/saturation ink color onto clean background
    bg_arr = np.asarray(bg_bgr, dtype=np.float32)[None, None, :]
    a3 = alpha_canvas[:, :, None]
    img_bgr = np.clip(np.round(bg_arr * (1.0 - a3) + ink_color_canvas * a3), 0, 255).astype(np.uint8)

    # Construct smooth exact baseline polyline across the rendered text span
    x_left = max(4.0, float(min(b["bbox"][0] for b in char_boxes)) - 2.0)
    x_right = min(float(canvas_w - 5), float(max(b["bbox"][2] for b in char_boxes)) + 2.0)
    bl_samples.sort(key=lambda pt: pt[0])
    sx_arr = np.asarray([pt[0] for pt in bl_samples], dtype=np.float64)
    sy_arr = np.asarray([pt[1] for pt in bl_samples], dtype=np.float64)
    n_bl_pts = max(4, min(18, int(round((x_right - x_left) / 36.0)) + 2))
    sample_xs = np.linspace(x_left, x_right, num=n_bl_pts)
    sample_ys = np.interp(sample_xs, sx_arr, sy_arr)
    # Clip baseline strictly inside image bounds
    baseline = [
        (float(x), float(max(2.0, min(canvas_h - 3.0, y))))
        for x, y in zip(sample_xs, sample_ys)
    ]

    # Tight outer polygon around rendered ink
    y_top_poly = max(2.0, float(min(b["bbox"][1] for b in char_boxes)) - 4.0)
    y_bot_poly = min(float(canvas_h - 3), float(max(b["bbox"][3] for b in char_boxes)) + 4.0)
    polygon = [
        (x_left, y_top_poly),
        (x_right, y_top_poly),
        (x_right, y_bot_poly),
        (x_left, y_bot_poly),
    ]

    iso = IsolatedLine(
        image_bgr=img_bgr,
        baseline=baseline,
        polygon=polygon,
        text=logical_text,
        origin_id=f"living_font_{bank.bank_id}",
        script=bank.script,
        source_stem=f"living_font_{bank.bank_id}",
        line_id=line_id or f"lf_{bank.bank_id}_{r.randint(10000, 99999)}",
    )
    if return_char_boxes:
        return iso, char_boxes
    return iso


def render_living_font_lines(
    texts: Sequence[str],
    bank: AllographBank,
    *,
    seed: int = 42,
    return_char_boxes: bool = False,
    **kwargs: Any,
) -> list[IsolatedLine] | tuple[list[IsolatedLine], list[list[dict[str, Any]]]]:
    """Batch-render a sequence of arbitrary strings in `bank`'s scribal hand."""
    rng = random.Random(seed)
    lines_out: list[IsolatedLine] = []
    boxes_out: list[list[dict[str, Any]]] = []

    for idx, txt in enumerate(texts):
        clean = (txt or "").strip()
        if not clean:
            continue
        lid = f"lf_{bank.bank_id}_l{idx:04d}"
        res = render_living_font_line(
            clean,
            bank,
            rng=rng,
            line_id=lid,
            return_char_boxes=return_char_boxes,
            **kwargs,
        )
        if return_char_boxes:
            iso, cboxes = res  # type: ignore[misc]
            lines_out.append(iso)
            boxes_out.append(cboxes)
        else:
            lines_out.append(res)  # type: ignore[arg-type]

    if return_char_boxes:
        return lines_out, boxes_out
    return lines_out


# ---------------------------------------------------------------------------
# Cross-Author Paleographic Similarity & Multi-Scribe Style Blending
# ---------------------------------------------------------------------------

BLEND_MODES: tuple[str, ...] = ("similar", "diverse", "chimera_per_char")


def _bank_char_template(bank: AllographBank, ch: str) -> np.ndarray | None:
    """Return canonical 64x64 consensus template for `ch`, computing on-the-fly if absent."""
    cm = bank.consensus_masks.get(ch)
    if cm is not None and cm.size > 0:
        return cm.astype(np.float32)
    glyphs = bank.glyphs_by_char.get(ch)
    if not glyphs:
        return None
    body_h = float(bank.harvest_stats.get("canonical_body_height_px") or (bank.median_line_height_px / 1.65))
    body_h = max(16.0, body_h)
    # Build lightweight canonical stack even for 1..4 variants
    h_c = max(48, int(round(body_h * 2.2)))
    w_c = max(48, int(round(body_h * 2.2)))
    bl_c = int(round(h_c * 0.68))
    cx_c = w_c // 2
    acc = np.zeros((h_c, w_c), dtype=np.float32)
    for g in glyphs:
        af = g.alpha.astype(np.float32) / 255.0
        gh, gw = af.shape[:2]
        cx = int(round(_glyph_horizontal_centroid(af)))
        ox = cx_c - cx
        oy = bl_c - int(round(g.baseline_y))
        y0, x0 = max(0, oy), max(0, ox)
        y1, x1 = min(h_c, oy + gh), min(w_c, ox + gw)
        if y1 > y0 and x1 > x0:
            acc[y0:y1, x0:x1] += af[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
    m_doc = acc / float(max(1, len(glyphs)))
    return _project_heatmap_to_canonical(m_doc, anchor_x=float(cx_c), anchor_y=float(bl_c), body_h=body_h)


def _glyph_to_canonical_64(g: AllographGlyph, body_h: float) -> np.ndarray:
    """Project a single glyph's ink alpha onto the canonical `(64, 64)` anchored template frame."""
    bh = max(14.0, float(body_h))
    af = g.alpha.astype(np.float32) / 255.0
    cx = float(_glyph_horizontal_centroid(af))
    return _project_heatmap_to_canonical(af, anchor_x=cx, anchor_y=float(g.baseline_y), body_h=bh)


def _prune_broken_glyphs_against_template(
    glyphs: list[AllographGlyph],
    ref_template: np.ndarray | None,
    body_h: float,
    *,
    min_cosine: float = 0.57,
    min_soft_iou: float = 0.25,
    max_shift: int = 5,
) -> tuple[list[AllographGlyph], int, list[dict[str, Any]]]:
    """Overlay each harvested glyph against its expected character template and prune severe diversions."""
    if not glyphs or ref_template is None or ref_template.size == 0:
        return list(glyphs), 0, []

    kept: list[AllographGlyph] = []
    flagged: list[dict[str, Any]] = []
    for idx, g in enumerate(glyphs):
        g_can = _glyph_to_canonical_64(g, body_h)
        cos, iou = _template_pair_similarity(g_can, ref_template, max_shift=max_shift)
        if cos < float(min_cosine) or iou < float(min_soft_iou):
            flagged.append(
                {
                    "char": g.char,
                    "label": readable_char_label(g.char),
                    "variant_idx": idx,
                    "cosine": round(float(cos), 4),
                    "soft_iou": round(float(iou), 4),
                    "source_stem": g.source_stem,
                    "reason": f"template_diversion (cos={cos:.2f}, iou={iou:.2f})",
                }
            )
        else:
            kept.append(g)
    return kept, len(flagged), flagged


# Legitimate paleographic twin pairs whose medieval letterforms naturally overlap closely
# (e.g. Gothic minims `u`/`n`, `u`/`v`, Hebrew `ד`/`ר`, `ה`/`ח`) — exempt from rival-template pruning.
_PALEOGRAPHIC_TWIN_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset(("u", "n")),
        frozenset(("u", "v")),
        frozenset(("i", "l")),
        frozenset(("I", "l")),
        frozenset(("I", "j")),
        frozenset(("c", "e")),
        frozenset(("ד", "ר")),
        frozenset(("ה", "ח")),
        frozenset(("ו", "ז")),
        frozenset(("ב", "כ")),
        frozenset(("ן", "ו")),
        frozenset(("ν", "υ")),
    }
)


def _prune_rival_confused_glyphs(
    final_by_char: dict[str, list[AllographGlyph]],
    consensus_masks: dict[str, np.ndarray],
    body_h: float,
    *,
    script_prior: ScriptConsensusPrior | None = None,
    min_cos_margin: float = 0.08,
    min_iou_margin: float = 0.05,
    min_rival_samples: int = 6,
    max_shift: int = 4,
) -> tuple[dict[str, list[AllographGlyph]], int]:
    """Prune misaligned glyphs that match a DIFFERENT character's template decisively better than their own.

    Catches classic DP-shift mistakes that single-template checks miss — such as a 2-minim cropped `'m'`
    matching `'n'` (`+0.13` cosine), a mis-sliced `'x'` matching `'r'` (`+0.15`), or an `'a'`/`'o'`/`'s'`
    landing in the `'e'` bucket (`+0.08–0.14`).
    """
    # Collect well-attested same-bank rival templates
    rival_templates: dict[str, np.ndarray] = {}
    for ch, glist in final_by_char.items():
        if len(glist) >= min_rival_samples and ch in consensus_masks:
            rival_templates[ch] = consensus_masks[ch].astype(np.float32)

    if len(rival_templates) < 2:
        return final_by_char, 0

    pruned_total = 0
    cleaned_map: dict[str, list[AllographGlyph]] = {}
    for ch, glist in final_by_char.items():
        own_tmpl = consensus_masks.get(ch)
        pr_mask = script_prior.masks_by_char.get(ch) if script_prior is not None else None
        pr_cnt = int(script_prior.sample_counts.get(ch, 0)) if script_prior is not None else 0
        min_doc_own = 4 if ch.isupper() else 5
        if pr_mask is not None and pr_cnt >= 6:
            if own_tmpl is not None and len(glist) >= 6:
                own_ref = (0.55 * own_tmpl + 0.45 * pr_mask).astype(np.float32)
            else:
                own_ref = pr_mask.astype(np.float32)
        elif own_tmpl is not None and len(glist) >= min_doc_own:
            own_ref = own_tmpl.astype(np.float32)
        else:
            cleaned_map[ch] = list(glist)
            continue

        # Only compete against rivals of the same case (for bicameral scripts) and not twin pairs
        ch_is_upper = ch.isupper()
        ch_is_lower = ch.islower()
        cand_rivals = [
            (rch, rtmpl)
            for rch, rtmpl in rival_templates.items()
            if rch != ch
            and frozenset((ch, rch)) not in _PALEOGRAPHIC_TWIN_PAIRS
            and (not (ch_is_upper or ch_is_lower) or (rch.isupper() == ch_is_upper and rch.islower() == ch_is_lower))
        ]
        if not cand_rivals:
            cleaned_map[ch] = list(glist)
            continue

        kept: list[AllographGlyph] = []
        scored_all: list[tuple[float, AllographGlyph]] = []
        is_wide_char = char_width_prior(ch) >= 0.90
        is_wide_upper = ch_is_upper and char_width_prior(ch) >= 1.15
        single_minim_rivals = frozenset("ilιו")
        has_pr = pr_mask is not None and pr_cnt >= 6
        for g in glist:
            # Reject severely clipped narrow slivers pretending to be wide capitals (e.g., half-clipped H/N/Q)
            if is_wide_upper and float(g.alpha.shape[1]) < 0.50 * body_h:
                scored_all.append((0.1, g))
                continue
            g_can = _glyph_to_canonical_64(g, body_h)
            own_cos, own_iou = _template_pair_similarity(g_can, own_ref, max_shift=max_shift)
            pr_cos, pr_iou = (
                _template_pair_similarity(g_can, pr_mask.astype(np.float32), max_shift=max_shift)
                if has_pr and pr_mask is not None
                else (own_cos, own_iou)
            )
            is_confused = False
            worst_margin = -1.0
            for rch, rtmpl in cand_rivals:
                r_cos, r_iou = _template_pair_similarity(g_can, rtmpl, max_shift=max_shift)
                cm = r_cos - own_cos
                im = r_iou - own_iou
                if cm > worst_margin:
                    worst_margin = cm
                if cm >= float(min_cos_margin) and im >= float(min_iou_margin):
                    is_confused = True
                    break
                # Extra guard for rare uppercase letters: if a rival capital (e.g. 'A') matches strongly
                # (>= 0.78) and beats a weak own consensus (>= +0.05), evict the mislabeled capital!
                if ch_is_upper and r_cos >= 0.78 and cm >= 0.05 and im >= 0.03:
                    is_confused = True
                    break
                # Extra guard: a wide/2-minim letter (like 'u', 'n', 'm', 'a', 'o') must NEVER collapse
                # into a single-minim stem ('i'/'l'/'ι'/'ו') even if local doc consensus had narrow bleed!
                if is_wide_char and rch in single_minim_rivals:
                    if (cm >= 0.02 and im >= 0.05) or (has_pr and (r_cos - pr_cos) >= 0.04 and (r_iou - pr_iou) >= 0.08):
                        is_confused = True
                        break
            scored_all.append((0.5 * (own_cos + pr_cos) - max(0.0, worst_margin), g))
            if not is_confused:
                kept.append(g)

        if kept:
            pruned_total += len(glist) - len(kept)
            cleaned_map[ch] = kept
        elif scored_all:
            # Always keep the single cleanest fallback rather than emptying a rare character completely
            best_g = max(scored_all, key=lambda kv: kv[0])[1]
            pruned_total += max(0, len(glist) - 1)
            cleaned_map[ch] = [best_g]
        else:
            cleaned_map[ch] = list(glist)

    return cleaned_map, pruned_total


def _canonical_ink_width_64(tmpl: np.ndarray, thresh: float = 0.20) -> float:
    """Measure horizontal ink span of a canonical `(64, 64)` template."""
    col_max = np.max(tmpl, axis=0)
    nz = np.nonzero(col_max >= thresh)[0]
    if nz.size < 2:
        return 14.0
    return float(int(nz[-1]) - int(nz[0]) + 1)


def _stitch_bigram_template_64(
    left_t: np.ndarray,
    right_t: np.ndarray,
    shift_px: int,
) -> np.ndarray:
    """Synthesize a tight 2-letter composite template in canonical `(64, 64)` space."""
    h, w = left_t.shape[:2]
    out = np.zeros((h, w), dtype=np.float32)
    sl = max(1, int(shift_px) // 2)
    sr = max(1, int(shift_px) - sl)
    if sl < w:
        out[:, : w - sl] = np.maximum(out[:, : w - sl], left_t[:, sl:])
    if sr < w:
        out[:, sr:] = np.maximum(out[:, sr:], right_t[:, : w - sr])
    return out


def _prune_fused_bigram_glyphs(
    final_by_char: dict[str, list[AllographGlyph]],
    consensus_masks: dict[str, np.ndarray],
    body_h: float,
    *,
    script_prior: ScriptConsensusPrior | None = None,
    min_cos_gain: float = 0.055,
    min_iou_gain: float = 0.065,
    max_shift: int = 4,
) -> tuple[dict[str, list[AllographGlyph]], int, list[dict[str, Any]]]:
    """Detect & prune accidentally fused 2-letter crops (e.g. Gothic `ex` harvested as `x`).

    Uses each harvested glyph's recorded visual neighbors (`left_char`, `right_char`) to synthesize
    composite 2-letter templates `M[left_char + ch]` and `M[ch + right_char]` in canonical `(64, 64)`
    space. Any glyph that matches a stitched neighbor bigram decisively better than its own single-
    letter template (`delta_cos >= min_cos_gain` AND `delta_iou >= min_iou_gain`) is pruned as a
    fused bigram, while preserving at least the cleanest single fallback for rare characters.
    """

    def _get_tmpl(c: str) -> np.ndarray | None:
        if not c:
            return None
        cm = consensus_masks.get(c)
        glist = final_by_char.get(c) or []
        pr = script_prior.masks_by_char.get(c) if script_prior is not None else None
        pr_cnt = int(script_prior.sample_counts.get(c, 0)) if script_prior is not None else 0
        if cm is not None and len(glist) >= 5:
            if pr is not None and pr_cnt >= 6:
                return (0.60 * cm + 0.40 * pr).astype(np.float32)
            return cm.astype(np.float32)
        if pr is not None and pr_cnt >= 6:
            return pr.astype(np.float32)
        return cm.astype(np.float32) if cm is not None else None

    # Cache synthesized bigram templates `(left_c, right_c)` -> list of `(64, 64)` composites
    bigram_cache: dict[tuple[str, str], list[np.ndarray]] = {}

    def _get_bigram_composites(lc: str, rc: str) -> list[np.ndarray]:
        key = (lc, rc)
        if key in bigram_cache:
            return bigram_cache[key]
        tl = _get_tmpl(lc)
        tr = _get_tmpl(rc)
        if tl is None or tr is None:
            bigram_cache[key] = []
            return []
        wl = _canonical_ink_width_64(tl)
        wr = _canonical_ink_width_64(tr)
        base_shift = max(10, min(24, int(round(0.42 * (wl + wr)))))
        comps = [
            _stitch_bigram_template_64(tl, tr, max(8, base_shift + delta))
            for delta in (-2, 1, 4)
        ]
        bigram_cache[key] = comps
        return comps

    pruned_total = 0
    flagged_log: list[dict[str, Any]] = []
    cleaned_map: dict[str, list[AllographGlyph]] = {}

    for ch, glist in final_by_char.items():
        own_ref = _get_tmpl(ch)
        if own_ref is None:
            cleaned_map[ch] = list(glist)
            continue
        own_w = _canonical_ink_width_64(own_ref)

        kept: list[AllographGlyph] = []
        scored_all: list[tuple[float, AllographGlyph]] = []
        for idx, g in enumerate(glist):
            if not g.left_char and not g.right_char:
                kept.append(g)
                scored_all.append((1.0, g))
                continue

            g_can = _glyph_to_canonical_64(g, body_h)
            g_w = _canonical_ink_width_64(g_can, thresh=0.16)
            own_cos, own_iou = _template_pair_similarity(g_can, own_ref, max_shift=max_shift)

            is_fused = False
            best_gain = -1.0
            fused_label = ""
            if g_w >= 0.95 * own_w:
                cand_pairs: list[tuple[str, str]] = []
                if g.left_char and g.left_char != ch:
                    cand_pairs.append((g.left_char, ch))
                if g.right_char and g.right_char != ch:
                    cand_pairs.append((ch, g.right_char))
                for lc, rc in cand_pairs:
                    for comp_t in _get_bigram_composites(lc, rc):
                        b_cos, b_iou = _template_pair_similarity(g_can, comp_t, max_shift=max_shift)
                        dc = b_cos - own_cos
                        di = b_iou - own_iou
                        if (dc + di) > best_gain:
                            best_gain = dc + di
                        if dc >= float(min_cos_gain) and di >= float(min_iou_gain):
                            is_fused = True
                            fused_label = f"{lc}{rc}"
                            break
                    if is_fused:
                        break

            scored_all.append((own_cos - max(0.0, best_gain), g))
            if is_fused:
                flagged_log.append(
                    {
                        "char": ch,
                        "variant_idx": idx,
                        "fused_bigram": fused_label,
                        "own_cosine": round(float(own_cos), 4),
                        "source_stem": g.source_stem,
                    }
                )
            else:
                kept.append(g)

        if kept:
            pruned_total += len(glist) - len(kept)
            cleaned_map[ch] = kept
        elif scored_all:
            best_g = max(scored_all, key=lambda kv: kv[0])[1]
            pruned_total += max(0, len(glist) - 1)
            cleaned_map[ch] = [best_g]
        else:
            cleaned_map[ch] = list(glist)

    return cleaned_map, pruned_total, flagged_log


def _score_and_rank_bank_glyphs(
    glyphs_by_char: dict[str, list[AllographGlyph]],
    consensus_masks: dict[str, np.ndarray],
    body_h: float,
    *,
    script_prior: ScriptConsensusPrior | None = None,
    max_variants_per_char: int | None = None,
) -> dict[str, list[AllographGlyph]]:
    """Compute a composite paleographic `quality_score` in `[0, 1]` for every glyph and sort best-first.

    Combines four signals:
      - `0.42`: Template fidelity (`0.60 * cosine + 0.40 * min(1, soft_iou / 0.65)`) vs consensus template
      - `0.20`: Normalized ink-edge sharpness (`_glyph_edge_sharpness / bank_p85_sharpness`)
      - `0.20`: Alignment confidence (`g.confidence`)
      - `0.18`: Rival-letter safety margin (how cleanly the glyph beats non-twin rival templates)

    Variants are returned strictly sorted by descending `quality_score` so top-ranked glyphs lead
    and quality-weighted sampling (`quality_power`) favors museum-grade forms while retaining variety.
    """
    all_sh = [
        _glyph_edge_sharpness(g.alpha)
        for gl in glyphs_by_char.values()
        for g in gl
    ]
    pos_sh = [s for s in all_sh if s > 0.05]
    ref_sh = float(max(0.32, float(np.percentile(pos_sh, 85)))) if pos_sh else 0.55

    # Well-attested rival templates (top-12 most frequent characters keep scoring fast on CPU)
    rival_pool: list[tuple[str, np.ndarray]] = [
        (ch, consensus_masks[ch].astype(np.float32))
        for ch, gl in sorted(glyphs_by_char.items(), key=lambda kv: -len(kv[1]))
        if len(gl) >= 5 and ch in consensus_masks
    ][:14]

    ranked_out: dict[str, list[AllographGlyph]] = {}
    for ch, glist in glyphs_by_char.items():
        if not glist:
            continue
        cm = consensus_masks.get(ch)
        pr = script_prior.masks_by_char.get(ch) if script_prior is not None else None
        pr_cnt = int(script_prior.sample_counts.get(ch, 0)) if script_prior is not None else 0
        own_ref: np.ndarray | None = None
        if cm is not None and len(glist) >= 5:
            if pr is not None and pr_cnt >= 6:
                own_ref = (0.60 * cm + 0.40 * pr).astype(np.float32)
            else:
                own_ref = cm.astype(np.float32)
        elif pr is not None and pr_cnt >= 6:
            own_ref = pr.astype(np.float32)
        elif cm is not None:
            own_ref = cm.astype(np.float32)

        ch_up, ch_lo = ch.isupper(), ch.islower()
        cand_rivals = [
            (rch, rtmpl)
            for rch, rtmpl in rival_pool
            if rch != ch
            and frozenset((ch, rch)) not in _PALEOGRAPHIC_TWIN_PAIRS
            and (not (ch_up or ch_lo) or (rch.isupper() == ch_up and rch.islower() == ch_lo))
        ][:8]

        scored: list[AllographGlyph] = []
        for g in glist:
            sh_norm = min(1.0, _glyph_edge_sharpness(g.alpha) / ref_sh)
            conf_norm = max(0.0, min(1.0, float(g.confidence)))

            tmpl_fid = 0.68
            rival_safety = 0.72
            if own_ref is not None:
                g_can = _glyph_to_canonical_64(g, body_h)
                o_cos, o_iou = _template_pair_similarity(g_can, own_ref, max_shift=3)
                tmpl_fid = max(0.0, min(1.0, 0.60 * o_cos + 0.40 * min(1.0, o_iou / 0.65)))
                if cand_rivals:
                    best_rc = max(
                        _template_pair_similarity(g_can, rtmpl, max_shift=2)[0]
                        for _rch, rtmpl in cand_rivals
                    )
                    margin = o_cos - best_rc
                    rival_safety = max(0.0, min(1.0, 0.68 + 2.2 * margin))

            q_score = round(
                max(0.05, min(1.0, 0.42 * tmpl_fid + 0.20 * sh_norm + 0.20 * conf_norm + 0.18 * rival_safety)),
                4,
            )
            scored.append(
                AllographGlyph(
                    char=g.char,
                    alpha=g.alpha,
                    baseline_y=g.baseline_y,
                    advance_px=g.advance_px,
                    origin_id=g.origin_id,
                    script=g.script,
                    source_stem=g.source_stem,
                    line_id=g.line_id,
                    confidence=g.confidence,
                    is_rtl=g.is_rtl,
                    left_char=g.left_char,
                    right_char=g.right_char,
                    quality_score=q_score,
                )
            )
        scored.sort(key=lambda gg: (-gg.quality_score, -gg.confidence))
        if max_variants_per_char is not None and max_variants_per_char > 0:
            scored = scored[: int(max_variants_per_char)]
        ranked_out[ch] = scored
    return ranked_out


def audit_bank_glyph_integrity(
    bank: AllographBank,
    *,
    script_prior: ScriptConsensusPrior | None = None,
    min_cosine: float = 0.57,
    min_soft_iou: float = 0.25,
    max_shift: int = 5,
) -> dict[str, Any]:
    """Overlay every harvested glyph against its expected template to flag broken/misaligned letters.

    Uses `script_prior` (pooled across real manuscripts of the same script) when well-attested
    (`sample_count >= 6`) and falls back to the bank's own `consensus_masks[ch]` for common letters
    (`n >= 6`). Returns per-character mean template similarity and all flagged suspect variants.
    """
    body_h = max(16.0, float(bank.harvest_stats.get("canonical_body_height_px") or (bank.median_line_height_px / 1.65)))
    flagged_all: list[dict[str, Any]] = []
    per_char_scores: dict[str, dict[str, Any]] = {}
    total_checked = 0

    for ch in bank.sorted_chars():
        glist = bank.glyphs_by_char[ch]
        n_doc = len(glist)
        ref_t: np.ndarray | None = None
        ref_src = "none"
        pr_mask = script_prior.masks_by_char.get(ch) if script_prior is not None else None
        pr_cnt = int(script_prior.sample_counts.get(ch, 0)) if script_prior is not None else 0
        doc_mask = bank.consensus_masks.get(ch)

        if pr_mask is not None and pr_cnt >= 6:
            if doc_mask is not None and n_doc >= 6:
                ref_t = (0.50 * doc_mask + 0.50 * pr_mask).astype(np.float32)
                ref_src = "doc+prior"
            else:
                ref_t = pr_mask.astype(np.float32)
                ref_src = "script_prior"
        elif doc_mask is not None and n_doc >= 6:
            ref_t = doc_mask.astype(np.float32)
            ref_src = "doc_consensus"

        if ref_t is None:
            continue

        cos_vals: list[float] = []
        n_bad = 0
        for idx, g in enumerate(glist):
            total_checked += 1
            g_can = _glyph_to_canonical_64(g, body_h)
            cos, iou = _template_pair_similarity(g_can, ref_t, max_shift=max_shift)
            cos_vals.append(cos)
            if cos < float(min_cosine) or iou < float(min_soft_iou):
                n_bad += 1
                flagged_all.append(
                    {
                        "char": ch,
                        "label": readable_char_label(ch),
                        "variant_idx": idx,
                        "cosine": round(float(cos), 4),
                        "soft_iou": round(float(iou), 4),
                        "source_stem": g.source_stem,
                        "ref_source": ref_src,
                    }
                )
        per_char_scores[ch] = {
            "label": readable_char_label(ch),
            "variants": n_doc,
            "ref_source": ref_src,
            "mean_cosine": round(float(np.mean(cos_vals)), 4),
            "min_cosine": round(float(np.min(cos_vals)), 4),
            "flagged_variants": n_bad,
        }

    flagged_all.sort(key=lambda d: (d["soft_iou"], d["cosine"]))
    return {
        "bank_id": bank.bank_id,
        "script": bank.script,
        "min_cosine_threshold": float(min_cosine),
        "min_soft_iou_threshold": float(min_soft_iou),
        "total_glyphs_checked": total_checked,
        "flagged_count": len(flagged_all),
        "pass_rate": round(1.0 - (len(flagged_all) / float(max(1, total_checked))), 4),
        "flagged_glyphs": flagged_all,
        "per_char": per_char_scores,
    }


def _char_geom_stats(glyphs: Sequence[AllographGlyph]) -> tuple[float, float]:
    """Return `(median_aspect_ratio_w_over_h, median_norm_stroke_radius)` for a character's glyphs."""
    ars: list[float] = []
    sws: list[float] = []
    for g in glyphs:
        gh, gw = g.alpha.shape[:2]
        if gh < 3 or gw < 2:
            continue
        ars.append(float(gw) / float(gh))
        bin_g = (g.alpha >= 64).astype(np.uint8)
        if int(np.count_nonzero(bin_g)) >= 6:
            dt = cv2.distanceTransform(bin_g, cv2.DIST_L2, 3)
            vals = dt[bin_g > 0]
            if vals.size:
                sws.append(float(np.percentile(vals, 85)) / float(max(8, gh)))
    ar = float(np.median(ars)) if ars else 0.75
    sw = float(np.median(sws)) if sws else 0.12
    return ar, sw


def _template_pair_similarity(ma: np.ndarray, mb: np.ndarray, max_shift: int = 3) -> tuple[float, float]:
    """Compute shift-tolerant `(shape_cosine, soft_iou)` between two canonical 64x64 templates."""
    a = np.clip(ma.astype(np.float32), 0.0, 1.0)
    b = np.clip(mb.astype(np.float32), 0.0, 1.0)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-5 or nb < 1e-5:
        return 0.0, 0.0

    best_cos = 0.0
    best_iou = 0.0
    h, w = a.shape[:2]
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            ya0, ya1 = max(0, dy), min(h, h + dy)
            xa0, xa1 = max(0, dx), min(w, w + dx)
            yb0, yb1 = max(0, -dy), min(h, h - dy)
            xb0, xb1 = max(0, -dx), min(w, w - dx)
            sa = a[ya0:ya1, xa0:xa1]
            sb = b[yb0:yb1, xb0:xb1]
            cos = float(np.sum(sa * sb)) / (na * nb)
            if cos > best_cos:
                best_cos = cos
                denom = float(np.sum(np.maximum(sa, sb)))
                best_iou = float(np.sum(np.minimum(sa, sb))) / max(1e-5, denom)
    return float(max(0.0, min(1.0, best_cos))), float(max(0.0, min(1.0, best_iou)))


_ASCENDER_CHARS_BY_SCRIPT: dict[str, frozenset[str]] = {
    "latin": frozenset("bdhkl"),
    "greek": frozenset("βδθλ"),
    "hebrew": frozenset("ל"),
    "coptic": frozenset("ⲃⲇⲑⲗ"),
}


def describe_hand_style(bank: AllographBank) -> dict[str, Any]:
    """Automatically extract quantitative paleographic hand-style descriptors from raw glyph pixels.

    Requires zero date or catalog metadata — measures directly from the harvested glyphs:
      - `slant_deg`: forward cursive/italic stroke slant in degrees (`0°` = upright, `+12°..+25°` = cursive)
      - `ascender_ratio`: median height of ascender letters (`b d h k l` / `β δ θ λ` / `ל`) / `core_xheight`
      - `stroke_weight`: normalized pen-nib stroke radius relative to `core_xheight`
      - `vertical_dominance`: fraction of vertical stroke energy `|gx| / (|gx| + |gy|)` (high in Gothic Textura)
      - `core_aspect_ratio`: median width/height of core x-height letters
      - `hand_style_archetype`: human-readable paleographic style class (e.g. `heavy_upright_compact_bookhand`)
    """
    sc = (bank.script or "unknown").strip().lower()
    core_set = _core_xheight_set_for_script(sc)
    asc_set = _ASCENDER_CHARS_BY_SCRIPT.get(sc, frozenset("bdhklβδθλλ"))

    fallback_bh = max(16.0, float(bank.harvest_stats.get("canonical_body_height_px") or (bank.median_line_height_px / 1.65)))
    core_xh = _measure_bank_core_xheight(bank.glyphs_by_char, sc, fallback_bh)

    slant_samples: list[float] = []
    stroke_rads: list[float] = []
    vert_doms: list[float] = []
    core_ars: list[float] = []
    asc_heights: list[float] = []

    for ch, glist in bank.glyphs_by_char.items():
        if not glist:
            continue
        is_core = ch in core_set
        is_asc = ch in asc_set
        if not (is_core or is_asc or ch in {"i", "l", "f", "t", "r", "ι", "ρ"}):
            continue
        for g in glist[:10]:
            gh, gw = g.alpha.shape[:2]
            if gh < 8 or gw < 3:
                continue
            af = g.alpha.astype(np.float32) / 255.0
            gx = cv2.Sobel(af, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(af, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            # Strong vertical-ish edge pixels measure exact stroke slant (`+deg` = forward italic `/`)
            strong = mag > max(0.35, float(np.percentile(mag, 78)))
            vert_e = strong & (np.abs(gx) > 0.45 * mag)
            if int(np.count_nonzero(vert_e)) >= 8:
                sgn = np.where(gx[vert_e] >= 0.0, 1.0, -1.0)
                ang = np.degrees(np.arctan2(gy[vert_e] * sgn, np.abs(gx[vert_e]) + 1e-6))
                slant_samples.append(float(np.median(ang)))

            if is_core:
                ih = _glyph_primary_ink_height(g.alpha)
                core_ars.append(float(gw) / max(4.0, ih))
                if int(np.count_nonzero(strong)) >= 8:
                    sum_gx = float(np.sum(np.abs(gx[strong])))
                    sum_gy = float(np.sum(np.abs(gy[strong])))
                    vert_doms.append(sum_gx / max(1e-5, sum_gx + sum_gy))
                bin_g = (g.alpha >= 64).astype(np.uint8)
                if int(np.count_nonzero(bin_g)) >= 8:
                    dt = cv2.distanceTransform(bin_g, cv2.DIST_L2, 3)
                    vals = dt[bin_g > 0]
                    if vals.size:
                        stroke_rads.append(float(np.percentile(vals, 85)) / max(8.0, core_xh))
            if is_asc:
                asc_heights.append(_glyph_primary_ink_height(g.alpha))

    slant_deg = float(np.median(slant_samples)) if slant_samples else 0.0
    stroke_weight = float(np.median(stroke_rads)) if stroke_rads else 0.12
    vertical_dom = float(np.median(vert_doms)) if vert_doms else 0.54
    core_ar = float(np.median(core_ars)) if core_ars else 0.85
    asc_ratio = (float(np.median(asc_heights)) / max(8.0, core_xh)) if len(asc_heights) >= 2 else 1.48
    touch_rate = float((bank.spacing_stats or {}).get("touch_rate", 0.50))

    # Classify into interpretable paleographic hand-style archetype
    if slant_deg >= 7.5:
        archetype = "slanted_fine_cursive" if stroke_weight <= 0.135 else "slanted_bookhand"
    elif stroke_weight >= 0.135:
        archetype = (
            "heavy_upright_compact_bookhand"
            if asc_ratio <= 1.62
            else "heavy_upright_tall_bookhand"
        )
    else:
        archetype = (
            "upright_fine_minuscule"
            if asc_ratio <= 1.65
            else "tall_fine_minuscule"
        )

    return {
        "bank_id": bank.bank_id,
        "script": bank.script,
        "hand_style_archetype": archetype,
        "slant_deg": round(slant_deg, 2),
        "ascender_ratio": round(asc_ratio, 3),
        "stroke_weight": round(stroke_weight, 4),
        "vertical_dominance": round(vertical_dom, 4),
        "core_aspect_ratio": round(core_ar, 3),
        "core_xheight_px": round(core_xh, 2),
        "touch_rate": round(touch_rate, 3),
    }


def compare_hand_styles(style_a: dict[str, Any], style_b: dict[str, Any]) -> float:
    """Compute paleographic hand-style compatibility in `[0, 1]` from two `describe_hand_style` profiles."""
    sl_a, sl_b = float(style_a.get("slant_deg", 0.0)), float(style_b.get("slant_deg", 0.0))
    sw_a, sw_b = float(style_a.get("stroke_weight", 0.12)), float(style_b.get("stroke_weight", 0.12))
    ar_a, ar_b = float(style_a.get("ascender_ratio", 1.5)), float(style_b.get("ascender_ratio", 1.5))
    vd_a, vd_b = float(style_a.get("vertical_dominance", 0.54)), float(style_b.get("vertical_dominance", 0.54))

    slant_sim = max(0.0, 1.0 - abs(sl_a - sl_b) / 16.0)
    stroke_sim = max(0.0, 1.0 - abs(sw_a - sw_b) / max(0.055, max(sw_a, sw_b)))
    asc_sim = max(0.0, 1.0 - abs(ar_a - ar_b) / 0.72)
    vert_sim = max(0.0, 1.0 - abs(vd_a - vd_b) / 0.16)
    return round(0.32 * slant_sim + 0.28 * stroke_sim + 0.22 * asc_sim + 0.18 * vert_sim, 4)


def compare_allograph_banks(
    bank_a: AllographBank,
    bank_b: AllographBank,
    *,
    min_variants: int = 1,
) -> dict[str, Any]:
    """Quantitatively compare letterform similarity between two scribal AllographBanks.

    Compares every shared character across aligned 64x64 consensus templates (shape cosine +
    soft IoU), aspect ratio, and normalized pen stroke width. Returns overall similarity in
    `[0, 1]`, per-character breakdown, and the most similar & most divergent letters.
    """
    shared = sorted(
        ch
        for ch in (set(bank_a.glyphs_by_char.keys()) & set(bank_b.glyphs_by_char.keys()))
        if len(bank_a.glyphs_by_char[ch]) >= min_variants and len(bank_b.glyphs_by_char[ch]) >= min_variants
    )
    if not shared:
        return {
            "bank_a": bank_a.bank_id,
            "bank_b": bank_b.bank_id,
            "shared_char_count": 0,
            "overall_similarity": 0.0,
            "shape_cosine": 0.0,
            "soft_iou": 0.0,
            "aspect_similarity": 0.0,
            "stroke_similarity": 0.0,
            "most_similar_chars": [],
            "most_divergent_chars": [],
            "per_char": {},
        }

    per_char: dict[str, dict[str, Any]] = {}
    w_sum = 0.0
    sim_acc = 0.0
    cos_acc = 0.0
    iou_acc = 0.0
    ar_acc = 0.0
    sw_acc = 0.0

    for ch in shared:
        ma = _bank_char_template(bank_a, ch)
        mb = _bank_char_template(bank_b, ch)
        if ma is None or mb is None:
            continue
        cos, iou = _template_pair_similarity(ma, mb)
        ar_a, sw_a = _char_geom_stats(bank_a.glyphs_by_char[ch])
        ar_b, sw_b = _char_geom_stats(bank_b.glyphs_by_char[ch])
        ar_sim = max(0.0, 1.0 - abs(math.log(max(0.1, ar_a) / max(0.1, ar_b))) / 1.2)
        sw_sim = max(0.0, 1.0 - abs(sw_a - sw_b) / max(0.06, max(sw_a, sw_b)))
        score = 0.50 * cos + 0.25 * iou + 0.15 * ar_sim + 0.10 * sw_sim

        na = len(bank_a.glyphs_by_char[ch])
        nb = len(bank_b.glyphs_by_char[ch])
        wt = math.sqrt(float(min(na, nb)))
        w_sum += wt
        sim_acc += wt * score
        cos_acc += wt * cos
        iou_acc += wt * iou
        ar_acc += wt * ar_sim
        sw_acc += wt * sw_sim

        per_char[ch] = {
            "char": ch,
            "label": readable_char_label(ch),
            "similarity": round(score, 4),
            "shape_cosine": round(cos, 4),
            "soft_iou": round(iou, 4),
            "aspect_sim": round(ar_sim, 4),
            "stroke_sim": round(sw_sim, 4),
            "variants_a": na,
            "variants_b": nb,
        }

    if w_sum <= 1e-6:
        return {
            "bank_a": bank_a.bank_id,
            "bank_b": bank_b.bank_id,
            "shared_char_count": 0,
            "overall_similarity": 0.0,
            "shape_cosine": 0.0,
            "soft_iou": 0.0,
            "aspect_similarity": 0.0,
            "stroke_similarity": 0.0,
            "most_similar_chars": [],
            "most_divergent_chars": [],
            "per_char": {},
        }

    # Prefer well-attested characters when ranking most-similar vs most-divergent examples
    ranked_pool = [v for v in per_char.values() if min(v["variants_a"], v["variants_b"]) >= 2]
    if len(ranked_pool) < 4:
        ranked_pool = list(per_char.values())
    ranked_hi = sorted(ranked_pool, key=lambda d: d["similarity"], reverse=True)
    ranked_lo = sorted(ranked_pool, key=lambda d: d["similarity"])

    # Optional spacing & vertical cadence similarity when both banks carry measured spacing_stats
    spacing_sim: float | None = None
    sa, sb = bank_a.spacing_stats or {}, bank_b.spacing_stats or {}
    if int(sa.get("pair_count", 0)) >= 5 and int(sb.get("pair_count", 0)) >= 5:
        dx_a = float(sa.get("dx_gap_median_px", 2.0))
        dx_b = float(sb.get("dx_gap_median_px", 2.0))
        tr_a = float(sa.get("touch_rate", 0.15))
        tr_b = float(sb.get("touch_rate", 0.15))
        dy_a = float(sa.get("dy_step_std_px", 1.2))
        dy_b = float(sb.get("dy_step_std_px", 1.2))
        s_dx = max(0.0, 1.0 - abs(dx_a - dx_b) / max(4.0, abs(dx_a) + abs(dx_b) + 2.0))
        s_tr = max(0.0, 1.0 - abs(tr_a - tr_b))
        s_dy = max(0.0, 1.0 - abs(dy_a - dy_b) / max(2.5, max(dy_a, dy_b)))
        spacing_sim = round(0.40 * s_dx + 0.30 * s_tr + 0.30 * s_dy, 4)

    style_a = describe_hand_style(bank_a)
    style_b = describe_hand_style(bank_b)
    hand_style_sim = compare_hand_styles(style_a, style_b)
    letterform_sim = sim_acc / w_sum
    overall_sim = 0.80 * letterform_sim + 0.20 * hand_style_sim

    return {
        "bank_a": bank_a.bank_id,
        "bank_b": bank_b.bank_id,
        "shared_char_count": len(per_char),
        "overall_similarity": round(overall_sim, 4),
        "letterform_similarity": round(letterform_sim, 4),
        "hand_style_similarity": round(hand_style_sim, 4),
        "hand_style_a": style_a["hand_style_archetype"],
        "hand_style_b": style_b["hand_style_archetype"],
        "shape_cosine": round(cos_acc / w_sum, 4),
        "soft_iou": round(iou_acc / w_sum, 4),
        "aspect_similarity": round(ar_acc / w_sum, 4),
        "stroke_similarity": round(sw_acc / w_sum, 4),
        "spacing_similarity": spacing_sim,
        "most_similar_chars": ranked_hi[:6],
        "most_divergent_chars": ranked_lo[:6],
        "per_char": per_char,
    }


def build_bank_similarity_matrix(
    banks: Sequence[AllographBank],
    *,
    min_variants: int = 1,
) -> dict[str, Any]:
    """Compute full pairwise paleographic similarity matrix across a list of AllographBanks."""
    n = len(banks)
    ids = [b.bank_id for b in banks]
    mat = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    pairs: list[dict[str, Any]] = []

    for i in range(n):
        for j in range(i + 1, n):
            rep = compare_allograph_banks(banks[i], banks[j], min_variants=min_variants)
            sim = float(rep["overall_similarity"])
            mat[i][j] = sim
            mat[j][i] = sim
            pairs.append(rep)

    pairs_sorted = sorted(pairs, key=lambda d: d["overall_similarity"], reverse=True)
    return {
        "bank_ids": ids,
        "matrix": mat,
        "pairs_by_similarity": pairs_sorted,
    }


def _rescale_glyph_to_body_h(
    g: AllographGlyph,
    src_body_h: float,
    target_body_h: float,
) -> AllographGlyph:
    """Proportionally rescale an AllographGlyph so multiple donor scribes share uniform line height."""
    sc = float(target_body_h) / max(10.0, float(src_body_h))
    if 0.94 <= sc <= 1.06:
        return g
    gh, gw = g.alpha.shape[:2]
    nw = max(2, int(round(gw * sc)))
    nh = max(3, int(round(gh * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(g.alpha, (nw, nh), interpolation=interp)
    resized = np.clip(resized, 0, 255).astype(np.uint8)
    new_bl = float(g.baseline_y) * (float(nh) / float(max(1, gh)))
    new_adv = float(g.advance_px) * (float(nw) / float(max(1, gw)))
    return AllographGlyph(
        char=g.char,
        alpha=resized,
        baseline_y=_snap_glyph_baseline_y(g.char, resized, new_bl),
        advance_px=new_adv,
        origin_id=g.origin_id,
        script=g.script,
        source_stem=g.source_stem,
        line_id=g.line_id,
        confidence=g.confidence,
        is_rtl=g.is_rtl,
        left_char=g.left_char,
        right_char=g.right_char,
        quality_score=g.quality_score,
    )


def blend_allograph_banks(
    banks: Sequence[AllographBank],
    *,
    bank_id: str = "blended_scribe",
    mode: str = "similar",
    anchor_index: int = 0,
    weights: Sequence[float] | None = None,
    min_similarity: float = 0.55,
    max_variants_per_char: int = 32,
    normalize_scale: bool = True,
    commercial_safe_only: bool = False,
    script_prior: ScriptConsensusPrior | None = None,
    seed: int = 42,
) -> AllographBank:
    """Combine allographs from multiple authors/scribes into a novel blended Living Font bank.

    Supported `mode` values:
      - `similar`: keeps donors with paleographic similarity `>= min_similarity` to `banks[anchor_index]`
        and weights sampling by similarity (produces a historically plausible unseen school hybrid).
      - `diverse`: blends across all donors favoring *divergent* hands (`1.15 - sim` weighting) and
        interleaves variants per occurrence (less homogeneous, maximum anti-overfitting diversity).
      - `chimera_per_char`: assigns each character predominantly to one donor scribe (chosen
        deterministically per letter) to invent a brand-new internally consistent "chimera" scribe
        whose exact combination of letterforms never existed historically.

    Automatically propagates the strictest combined upstream license and merges `source_attributions`.
    When `commercial_safe_only=True`, raises `ValueError` if any selected donor bank is non-commercial
    or has an unverified license so NC/SA contamination cannot happen silently.
    """
    if not banks:
        raise ValueError("blend_allograph_banks requires at least one AllographBank")
    if commercial_safe_only:
        bad = [
            f"{b.bank_id} ({b.license})"
            for b in banks
            if not (b.commercial_safe and is_license_commercial_safe(b.license))
        ]
        if bad:
            raise ValueError(
                f"Cannot blend non-commercial/unverified donor bank(s) when commercial_safe_only=True: {', '.join(bad)}"
            )
    eff_mode = mode if mode in BLEND_MODES else "similar"
    rng = random.Random(seed)
    a_idx = max(0, min(len(banks) - 1, int(anchor_index)))
    anchor = banks[a_idx]

    # Measure similarity of every bank against the anchor scribe
    sims_to_anchor: list[float] = []
    for i, b in enumerate(banks):
        if i == a_idx:
            sims_to_anchor.append(1.0)
        else:
            rep = compare_allograph_banks(anchor, b)
            sims_to_anchor.append(float(rep["overall_similarity"]))

    # Choose active donors & normalized blending weights
    if weights is not None and len(weights) == len(banks):
        selected_indices = [i for i, w in enumerate(weights) if float(w) > 0.0]
        raw_w = [max(0.0, float(weights[i])) for i in selected_indices]
    elif eff_mode == "similar":
        selected_indices = [i for i, s in enumerate(sims_to_anchor) if s >= float(min_similarity)]
        if len(selected_indices) < min(2, len(banks)):
            # Always keep anchor + closest neighbor so a blend happens when >=2 banks exist
            order = sorted(range(len(banks)), key=lambda i: sims_to_anchor[i], reverse=True)
            selected_indices = order[: min(2, len(banks))]
        raw_w = [max(0.15, sims_to_anchor[i] ** 2) for i in selected_indices]
    elif eff_mode == "diverse":
        selected_indices = list(range(len(banks)))
        # Favor divergent styles so rarer/distinct hands shine instead of being drowned out
        raw_w = [max(0.25, 1.15 - 0.65 * sims_to_anchor[i]) if i != a_idx else 0.70 for i in selected_indices]
    else:  # chimera_per_char
        selected_indices = list(range(len(banks)))
        raw_w = [1.0 for _ in selected_indices]

    w_tot = sum(raw_w) or 1.0
    donor_weights = {i: (w / w_tot) for i, w in zip(selected_indices, raw_w)}
    used_banks = [banks[i] for i in selected_indices]

    # Shared canonical body height + script-aware true core x-height across selected donors
    # (aligning by core x-height prevents tall-ascender scripts like Carolingian from shrinking lowercase letters!)
    body_hs = [
        max(16.0, float(b.harvest_stats.get("canonical_body_height_px") or (b.median_line_height_px / 1.65)))
        for b in used_banks
    ]
    target_body_h = float(np.median(body_hs)) if body_hs else 40.0
    core_xhs = [
        _measure_bank_core_xheight(b.glyphs_by_char, b.script or anchor.script, body_hs[idx_p])
        for idx_p, b in enumerate(used_banks)
    ]
    target_core_xh = float(np.median(core_xhs)) if core_xhs else target_body_h

    # Union of all characters across selected donors (automatically fills rare missing letters!)
    all_chars = sorted(
        {ch for b in used_banks for ch in b.glyphs_by_char.keys()},
        key=lambda c: ord(c[0]),
    )

    blended_glyphs: dict[str, list[AllographGlyph]] = {}
    blended_masks: dict[str, np.ndarray] = {}
    per_char_donor: dict[str, list[str]] = {}

    for ch in all_chars:
        avail: list[tuple[int, AllographBank, float, list[AllographGlyph]]] = []
        for idx_pos, orig_i in enumerate(selected_indices):
            b = banks[orig_i]
            glist = b.glyphs_by_char.get(ch)
            if not glist:
                continue
            src_xh = core_xhs[idx_pos]
            scaled = (
                [_rescale_glyph_to_body_h(g, src_xh, target_core_xh) for g in glist]
                if normalize_scale
                else list(glist)
            )
            avail.append((orig_i, b, donor_weights[orig_i], scaled))
        if not avail:
            continue

        chosen_glyphs: list[AllographGlyph] = []
        used_donor_ids: list[str] = []

        if eff_mode == "chimera_per_char":
            # Assign this character primarily to ONE donor scribe (consistent fictional scribe!),
            # picking that donor's highest-ranking variants first!
            pick_pos = rng.choices(range(len(avail)), weights=[a[2] for a in avail], k=1)[0]
            _oi, primary_b, _pw, p_glyphs = avail[pick_pos]
            pool_p = sorted(p_glyphs, key=lambda gg: (-gg.quality_score, -gg.confidence))
            chosen_glyphs = pool_p[:max_variants_per_char]
            used_donor_ids = [primary_b.bank_id]
        else:
            # Take highest-ranking variants from each available donor proportional to donor_weights
            # so multi-author hybrids combine the cleanest allographs across every donor!
            avail_w_sum = sum(a[2] for a in avail) or 1.0
            buckets: list[tuple[str, list[AllographGlyph]]] = []
            for _oi, b, dw, glist in avail:
                quota = max(1, int(round(max_variants_per_char * (dw / avail_w_sum))))
                pool_b = sorted(glist, key=lambda gg: (-gg.quality_score, -gg.confidence))
                buckets.append((b.bank_id, pool_b[:quota]))
                used_donor_ids.append(b.bank_id)
            # Round-robin interleave across donor buckets so sampling visits all authors naturally
            max_len = max(len(b[1]) for b in buckets)
            for k in range(max_len):
                for _bid, b_list in buckets:
                    if k < len(b_list) and len(chosen_glyphs) < max_variants_per_char:
                        chosen_glyphs.append(b_list[k])

        if chosen_glyphs:
            blended_glyphs[ch] = chosen_glyphs
            per_char_donor[ch] = used_donor_ids
            # Compute blended consensus mask
            m_acc = np.zeros((64, 64), dtype=np.float32)
            m_w = 0.0
            for _oi, b, dw, _gl in avail:
                if b.bank_id not in used_donor_ids:
                    continue
                tmpl = _bank_char_template(b, ch)
                if tmpl is not None:
                    m_acc += tmpl * dw
                    m_w += dw
            if m_w > 1e-6:
                blended_masks[ch] = (m_acc / m_w).astype(np.float32)

    all_origins = sorted({oid for b in used_banks for oid in b.origin_ids})
    med_space = float(np.median([b.space_advance_px for b in used_banks]))
    zero_leak = all(b.zero_leakage_verified for b in used_banks)
    eval_ov = sum(int(b.eval_overlap_count) for b in used_banks)
    comb_lic, comb_safe = combine_licenses([b.license for b in used_banks])
    merged_attrs = _dedupe_attributions([a for b in used_banks for a in b.source_attributions])

    # Harmonize tonal curves across blended donor scribes & blend ink CIE L*a*b* color region
    ic_donors = [(b.ink_color_stats, donor_weights[i]) for i, b in zip(selected_indices, used_banks) if (b.ink_color_stats or {}).get("median_bgr")]
    blended_ink_color: dict[str, Any] = {}
    target_blend_p50 = 0.72
    if ic_donors:
        iw_tot = sum(w for _, w in ic_donors) or 1.0
        target_blend_p50 = float(
            max(0.58, min(0.80, sum(float(c.get("target_p50_density", 0.72)) * w for c, w in ic_donors) / iw_tot))
        )
        lab_acc = np.zeros(3, dtype=np.float64)
        for c, w in ic_donors:
            px = np.array([[c["median_bgr"]]], dtype=np.uint8)
            lab_acc += cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float64) * w
        lab_avg = np.clip(np.round(lab_acc / iw_tot), 0, 255).astype(np.uint8)
        bgr_avg = cv2.cvtColor(lab_avg.reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
        hsv_avg = cv2.cvtColor(bgr_avg.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
        blended_ink_color = {
            "median_bgr": [int(bgr_avg[0]), int(bgr_avg[1]), int(bgr_avg[2])],
            "median_lab": [int(lab_avg[0]), int(lab_avg[1]), int(lab_avg[2])],
            "median_hsv_sat": int(hsv_avg[1]),
            "target_p50_density": round(target_blend_p50, 3),
            "samples": sum(int(c.get("samples", 0)) for c, _ in ic_donors),
        }
        # Gently nudge every blended donor glyph's tonal curve into the shared ink density region
        for ch, glist in list(blended_glyphs.items()):
            blended_glyphs[ch] = [
                AllographGlyph(
                    char=g.char,
                    alpha=_harmonize_glyph_tonal_curve(g.alpha, target_p50=target_blend_p50)[0],
                    baseline_y=g.baseline_y,
                    advance_px=g.advance_px,
                    origin_id=g.origin_id,
                    script=g.script,
                    source_stem=g.source_stem,
                    line_id=g.line_id,
                    confidence=g.confidence,
                    is_rtl=g.is_rtl,
                    left_char=g.left_char,
                    right_char=g.right_char,
                    quality_score=g.quality_score,
                )
                for g in glist
            ]

    # Gently harmonize residual cross-donor height outliers per character before final quality ranking
    blended_glyphs, bl_height_harm = _harmonize_char_height_outliers(blended_glyphs)

    # Evict any single-minim / rival-confused donor glyphs from the pooled hybrid before final ranking
    blended_glyphs, _bl_rival_pruned = _prune_rival_confused_glyphs(
        blended_glyphs,
        blended_masks,
        target_body_h,
        script_prior=script_prior,
    )

    # Re-score & rank the merged hybrid glyph pool best-first against the unified hybrid consensus
    blended_glyphs = _score_and_rank_bank_glyphs(
        blended_glyphs,
        blended_masks,
        target_body_h,
        script_prior=script_prior,
        max_variants_per_char=max_variants_per_char,
    )
    bl_q = [g.quality_score for gl in blended_glyphs.values() for g in gl if g.quality_score > 0.0]
    bl_mean_q = round(float(np.mean(bl_q)), 4) if bl_q else 0.0

    # Blend measured horizontal & vertical spacing statistics across donor scribes
    sp_donors = [(b.spacing_stats, donor_weights[i]) for i, b in zip(selected_indices, used_banks) if int((b.spacing_stats or {}).get("pair_count", 0)) >= 5]
    blended_spacing: dict[str, Any] = {}
    if sp_donors:
        sw_tot = sum(w for _, w in sp_donors) or 1.0
        div_boost = 1.18 if eff_mode == "diverse" else 1.0
        blended_spacing = {
            "pair_count": sum(int(s.get("pair_count", 0)) for s, _ in sp_donors),
            "dy_pair_count": sum(int(s.get("dy_pair_count", 0)) for s, _ in sp_donors),
            "dx_gap_median_px": round(sum(float(s.get("dx_gap_median_px", 2.0)) * w for s, w in sp_donors) / sw_tot, 2),
            "dx_gap_std_px": round((sum(float(s.get("dx_gap_std_px", 1.2)) * w for s, w in sp_donors) / sw_tot) * div_boost, 2),
            "touch_rate": round(sum(float(s.get("touch_rate", 0.15)) * w for s, w in sp_donors) / sw_tot, 4),
            "dy_step_std_px": round((sum(float(s.get("dy_step_std_px", 1.2)) * w for s, w in sp_donors) / sw_tot) * div_boost, 2),
            "dy_offset_std_px": round((sum(float(s.get("dy_offset_std_px", 1.4)) * w for s, w in sp_donors) / sw_tot) * div_boost, 2),
            "word_gap_median_px": round(med_space, 2),
            "word_gap_std_px": round((sum(float(s.get("word_gap_std_px", med_space * 0.18)) * w for s, w in sp_donors) / sw_tot) * div_boost, 2),
            "bigram_dx_median_px": {},
        }

    return AllographBank(
        bank_id=bank_id,
        script=anchor.script,
        is_rtl=anchor.is_rtl,
        origin_ids=all_origins,
        median_line_height_px=float(target_body_h * 1.65),
        space_advance_px=med_space,
        glyphs_by_char=blended_glyphs,
        consensus_masks=blended_masks,
        zero_leakage_verified=zero_leak,
        eval_overlap_count=eval_ov,
        spacing_stats=blended_spacing,
        ink_color_stats=blended_ink_color,
        license=comb_lic,
        commercial_safe=comb_safe,
        source_attributions=merged_attrs,
        harvest_stats={
            "backend": "cross_author_blend",
            "blend_mode": eff_mode,
            "anchor_bank": anchor.bank_id,
            "donor_banks": [
                {
                    "bank_id": banks[i].bank_id,
                    "weight": round(donor_weights[i], 4),
                    "similarity_to_anchor": round(sims_to_anchor[i], 4),
                }
                for i in selected_indices
            ],
            "canonical_body_height_px": round(target_body_h, 2),
            "core_xheight_px": round(target_core_xh, 2),
            "glyphs_height_harmonized": bl_height_harm,
            "mean_quality_score": bl_mean_q,
            "final_chars": len(blended_glyphs),
            "final_glyphs": sum(len(v) for v in blended_glyphs.values()),
            "per_char_donor_sample": {k: per_char_donor[k] for k in list(per_char_donor.keys())[:24]},
        },
    )


LICENSE_POLICIES: tuple[str, ...] = ("same_license", "commercial_safe", "any")


def _norm_license_bucket(lic: str) -> str:
    s = re.sub(r"\s+", "-", (lic or "").strip()).upper()
    return s if s else "UNKNOWN"


def scout_and_build_hybrid_fonts(
    banks: Sequence[AllographBank],
    *,
    min_similarity: float = 0.74,
    min_style_similarity: float = 0.72,
    allow_mixed_styles: bool = False,
    max_donors_per_hybrid: int = 4,
    min_cluster_size: int = 2,
    include_singletons: bool = False,
    blend_mode: str = "similar",
    max_variants_per_char: int = 28,
    min_quality_score: float = 0.56,
    license_policy: str = "same_license",
    ignore_licenses: bool = False,
    script_prior: ScriptConsensusPrior | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Scout paleographically similar manuscripts (matching both hand style & license) and build quality-ranked hybrids.

    Style-First Complete-Linkage Clustering:
      - Automatically classifies every manuscript's physical hand style (`describe_hand_style`: slant,
        ascender ratio, stroke weight, vertical dominance -> archetype such as
        `heavy_upright_compact_bookhand` vs `slanted_fine_cursive`).
      - Uses **complete-linkage** clustering: every pair of manuscripts in a hybrid cluster must satisfy
        `overall_similarity >= min_similarity` AND (unless `allow_mixed_styles=True`)
        `hand_style_similarity >= min_style_similarity`, so upright Gothic bookhands never mix with
        slanted Humanist cursive.

    License Inheritance Policy:
      - `"same_license"` *(default)*: Strictly groups manuscripts sharing the **exact same parent
        license** so every hybrid cleanly inherits its parent license without viral downgrading.
      - `"commercial_safe"`: Keeps only commercial-safe open licenses, prioritizing exact-license pairs.
      - `"any"` (or explicit escape hatch `ignore_licenses=True`): Ignores license boundaries during
        clustering while still accurately recording the strictest combined derivative license & attributions.
    """
    eff_policy = "any" if ignore_licenses else (license_policy or "same_license").strip().lower()
    if eff_policy not in LICENSE_POLICIES:
        raise ValueError(f"Unsupported license_policy '{eff_policy}'; choose one of {LICENSE_POLICIES}")

    valid_banks = [b for b in banks if b.glyphs_by_char]
    hand_style_map: dict[str, dict[str, Any]] = {b.bank_id: describe_hand_style(b) for b in valid_banks}
    skipped_license_ids: list[str] = []

    # Step 1: Partition candidate banks by script + license policy
    partitions: list[tuple[str, list[AllographBank]]] = []
    by_script: dict[str, list[AllographBank]] = defaultdict(list)
    for b in valid_banks:
        by_script[(b.script or "unknown").lower()].append(b)

    for sc, sc_banks in sorted(by_script.items()):
        if eff_policy == "any":
            partitions.append((f"{sc}_all_licenses", sc_banks))
        elif eff_policy == "same_license":
            by_lic: dict[str, list[AllographBank]] = defaultdict(list)
            for b in sc_banks:
                lk = _norm_license_bucket(b.license)
                if lk in {"UNKNOWN", "UNSPECIFIED", "PROPRIETARY", "ALL-RIGHTS-RESERVED"}:
                    skipped_license_ids.append(b.bank_id)
                    continue
                by_lic[lk].append(b)
            for lk, lbanks in sorted(
                by_lic.items(),
                key=lambda kv: (not is_license_commercial_safe(kv[0]), -len(kv[1]), kv[0]),
            ):
                partitions.append((f"{sc}_{lk.lower()}", lbanks))
        else:
            safe_banks: list[AllographBank] = []
            for b in sc_banks:
                if b.commercial_safe and is_license_commercial_safe(b.license):
                    safe_banks.append(b)
                else:
                    skipped_license_ids.append(b.bank_id)
            if safe_banks:
                partitions.append((f"{sc}_commercial_safe", safe_banks))

    hybrids: list[AllographBank] = []
    cluster_reports: list[dict[str, Any]] = []
    unclustered_ids: list[str] = []

    def _cluster_partition(
        part_banks: list[AllographBank],
        prefer_same_license_bonus: float = 0.0,
    ) -> tuple[list[tuple[list[AllographBank], float, float]], list[AllographBank]]:
        if len(part_banks) < 2:
            return [], list(part_banks)
        smat = build_bank_similarity_matrix(part_banks)
        mat = smat["matrix"]
        n = len(part_banks)
        styles = [hand_style_map[b.bank_id] for b in part_banks]
        s_mat = [[1.0 if i == j else compare_hand_styles(styles[i], styles[j]) for j in range(n)] for i in range(n)]

        # Rank candidate seed pairs above both `min_similarity` and `min_style_similarity`
        # (giving an extra priority bonus when both hands share the exact same paleographic archetype!)
        pair_list: list[tuple[float, float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                raw_sim = float(mat[i][j])
                st_sim = float(s_mat[i][j])
                if raw_sim < float(min_similarity):
                    continue
                if not allow_mixed_styles and st_sim < float(min_style_similarity):
                    continue
                same_lic = _norm_license_bucket(part_banks[i].license) == _norm_license_bucket(part_banks[j].license)
                same_arch = styles[i]["hand_style_archetype"] == styles[j]["hand_style_archetype"]
                rank_sc = raw_sim + (0.04 if same_arch else 0.0) + (prefer_same_license_bonus if same_lic else 0.0)
                pair_list.append((rank_sc, raw_sim, i, j))
        pair_list.sort(key=lambda t: (-t[0], -t[1]))

        assigned: set[int] = set()
        clusters_out: list[tuple[list[AllographBank], float, float]] = []

        for _rsc, _raw, i, j in pair_list:
            if i in assigned or j in assigned:
                continue
            members = [i, j]
            assigned.add(i)
            assigned.add(j)

            # Complete-linkage growth: EVERY member pair must satisfy similarity + hand-style compatibility!
            while len(members) < max(2, int(max_donors_per_hybrid)):
                best_cand = -1
                best_rank = -1.0
                for cand in range(n):
                    if cand in assigned:
                        continue
                    min_pair_s = min(float(mat[cand][m]) for m in members)
                    min_style_s = min(float(s_mat[cand][m]) for m in members)
                    if min_pair_s < float(min_similarity):
                        continue
                    if not allow_mixed_styles and min_style_s < float(min_style_similarity):
                        continue
                    avg_s = float(np.mean([mat[cand][m] for m in members]))
                    same_all_lic = all(
                        _norm_license_bucket(part_banks[cand].license) == _norm_license_bucket(part_banks[m].license)
                        for m in members
                    )
                    same_all_arch = all(
                        styles[cand]["hand_style_archetype"] == styles[m]["hand_style_archetype"]
                        for m in members
                    )
                    rk = avg_s + (0.04 if same_all_arch else 0.0) + (prefer_same_license_bonus if same_all_lic else 0.0)
                    if rk > best_rank:
                        best_rank = rk
                        best_cand = cand
                if best_cand < 0:
                    break
                members.append(best_cand)
                assigned.add(best_cand)

            # Order anchor first by highest (char_count * centrality_similarity)
            def _anchor_key(m_idx: int) -> tuple[float, int]:
                cent = float(np.mean([mat[m_idx][o] for o in members if o != m_idx]))
                return (cent * math.sqrt(max(1, part_banks[m_idx].char_count)), part_banks[m_idx].total_glyphs)

            members.sort(key=_anchor_key, reverse=True)
            pair_sims = [
                float(mat[members[a]][members[b]])
                for a in range(len(members))
                for b in range(a + 1, len(members))
            ]
            pair_st_sims = [
                float(s_mat[members[a]][members[b]])
                for a in range(len(members))
                for b in range(a + 1, len(members))
            ]
            mean_sim = float(np.mean(pair_sims)) if pair_sims else 1.0
            mean_st_sim = float(np.mean(pair_st_sims)) if pair_st_sims else 1.0
            clusters_out.append(([part_banks[m] for m in members], mean_sim, mean_st_sim))

        leftovers = [part_banks[idx] for idx in range(n) if idx not in assigned]
        return clusters_out, leftovers

    cluster_idx = 0
    for part_label, part_banks in partitions:
        bonus = 0.05 if eff_policy == "commercial_safe" else 0.0
        clusters, leftovers = _cluster_partition(part_banks, prefer_same_license_bonus=bonus)

        for mem_banks, mean_sim, mean_st_sim in clusters:
            if len(mem_banks) < max(1, int(min_cluster_size)):
                unclustered_ids.extend(b.bank_id for b in mem_banks)
                continue
            cluster_idx += 1
            sc_tag = (mem_banks[0].script or "unknown").lower()
            lic_slug = re.sub(r"[^a-z0-9]+", "_", combine_licenses([b.license for b in mem_banks])[0].lower()).strip("_")
            hybrid_id = f"hybrid_{sc_tag}_{cluster_idx:02d}_{lic_slug}"
            hybrid = blend_allograph_banks(
                mem_banks,
                bank_id=hybrid_id,
                mode=blend_mode,
                anchor_index=0,
                min_similarity=max(0.0, float(min_similarity) * 0.85),
                max_variants_per_char=max_variants_per_char,
                commercial_safe_only=(eff_policy == "commercial_safe"),
                script_prior=script_prior,
                seed=seed + cluster_idx,
            )
            # Prune low-quality clipped/noisy rare outliers below `min_quality_score` (always keeping >=1 clean
            # lowercase glyph, while allowing genuinely noisy rare uppercase fragments to be dropped!)
            if float(min_quality_score) > 0.0:
                q_floor = float(min_quality_score)
                for ch_k in list(hybrid.glyphs_by_char.keys()):
                    gl = hybrid.glyphs_by_char[ch_k]
                    good = [g for g in gl if (g.quality_score <= 0.0 or g.quality_score >= q_floor)]
                    if good:
                        hybrid.glyphs_by_char[ch_k] = good
                    elif ch_k.isupper() and len(gl) <= 3:
                        # Drop badly clipped/corrupted rare capitals rather than polluting the hybrid!
                        del hybrid.glyphs_by_char[ch_k]
                    else:
                        hybrid.glyphs_by_char[ch_k] = gl[:1]

            hyb_style = describe_hand_style(hybrid)
            hybrid.harvest_stats["scout_partition"] = part_label
            hybrid.harvest_stats["scout_license_policy"] = eff_policy
            hybrid.harvest_stats["scout_ignore_licenses"] = bool(ignore_licenses)
            hybrid.harvest_stats["scout_mean_similarity"] = round(mean_sim, 4)
            hybrid.harvest_stats["scout_mean_style_similarity"] = round(mean_st_sim, 4)
            hybrid.harvest_stats["scout_cluster_members"] = [b.bank_id for b in mem_banks]
            hybrid.harvest_stats["hand_style"] = hyb_style
            hybrids.append(hybrid)
            cluster_reports.append(
                {
                    "hybrid_id": hybrid.bank_id,
                    "script": hybrid.script,
                    "hand_style_archetype": hyb_style["hand_style_archetype"],
                    "hand_style": hyb_style,
                    "members": [b.bank_id for b in mem_banks],
                    "member_styles": [hand_style_map[b.bank_id]["hand_style_archetype"] for b in mem_banks],
                    "member_licenses": [b.license for b in mem_banks],
                    "inherited_license": hybrid.license,
                    "commercial_safe": hybrid.commercial_safe,
                    "mean_similarity": round(mean_sim, 4),
                    "mean_style_similarity": round(mean_st_sim, 4),
                    "char_count": hybrid.char_count,
                    "total_glyphs": hybrid.total_glyphs,
                    "mean_quality_score": hybrid.harvest_stats.get("mean_quality_score", 0.0),
                }
            )

        for solo in leftovers:
            if include_singletons:
                hybrids.append(solo)
            else:
                unclustered_ids.append(solo.bank_id)

    return {
        "license_policy": eff_policy,
        "ignore_licenses": bool(ignore_licenses),
        "allow_mixed_styles": bool(allow_mixed_styles),
        "min_similarity": float(min_similarity),
        "min_style_similarity": float(min_style_similarity),
        "input_bank_count": len(valid_banks),
        "hand_styles": hand_style_map,
        "hybrid_count": len(hybrids),
        "hybrids": hybrids,
        "clusters": cluster_reports,
        "unclustered_bank_ids": unclustered_ids,
        "skipped_license_bank_ids": skipped_license_ids,
    }


_CANONICAL_ALPHABETS: dict[str, str] = {
    "latin": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "greek": "αβγδεζηθικλμνξοπρςστυφχψω",
    "hebrew": "אבגדהוזחטיךכלםמןנסעףפץצקרשת",
    "coptic": "ⲁⲃⲅⲇⲉⲍⲏⲑⲓⲕⲗⲙⲛⲝⲟⲡⲣⲥⲧⲩⲫⲭⲯⲱϣϥϧϩϫϭϯ",
}


def _adapt_glyph_to_hand_style(
    g: AllographGlyph,
    donor_style: dict[str, Any],
    target_style: dict[str, Any],
    *,
    target_p50: float = 0.72,
    adapt_slant: bool = True,
    adapt_stroke_weight: bool = True,
    adapt_tonal_curve: bool = True,
    donor_bank_id: str = "",
) -> AllographGlyph:
    """Physically adapt a borrowed donor glyph into a target scribe's hand style (0% GPU).

    Applies four clean paleographic transforms while preserving real human stroke topology:
      1. Exact core x-height proportional rescaling (`target_core_xh / donor_core_xh`)
      2. Baseline-anchored forward/backward slant shear (`target_slant_deg - donor_slant_deg`)
      3. Gentle sub-pixel pen-nib stroke weight adaptation (morphological thicken/thin)
      4. Tonal-curve midtone optical-density harmonization (`_harmonize_glyph_tonal_curve`)
    """
    src_xh = max(10.0, float(donor_style.get("core_xheight_px", 30.0)))
    tgt_xh = max(10.0, float(target_style.get("core_xheight_px", 30.0)))

    # 1. Core x-height proportional rescaling
    cur = _rescale_single_glyph_factor(g, tgt_xh / src_xh, resnap_baseline=False)
    alpha_u8 = cur.alpha.copy()
    bl_y = float(cur.baseline_y)

    # 2. Baseline-anchored slant shear adaptation (`+deg` leans top to the right `/`)
    if adapt_slant:
        src_sl = float(donor_style.get("slant_deg", 0.0))
        tgt_sl = float(target_style.get("slant_deg", 0.0))
        delta_deg = max(-18.0, min(18.0, 0.82 * (tgt_sl - src_sl)))
        if abs(delta_deg) >= 2.5:
            shear_x = math.tan(math.radians(delta_deg))
            gh, gw = alpha_u8.shape[:2]
            pad_x = max(2, int(math.ceil(abs(shear_x) * gh)) + 2)
            # x' = x - shear_x * (y - bl_y) + pad_x  (keeps baseline fixed while tilting top!)
            M = np.array(
                [
                    [1.0, -shear_x, float(pad_x) + shear_x * bl_y],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            )
            warped = cv2.warpAffine(
                alpha_u8.astype(np.float32),
                M,
                (gw + 2 * pad_x, gh),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            warped = np.clip(warped, 0.0, 255.0)
            warped = np.where(warped >= 22.0, warped, 0.0)
            ys, xs = np.nonzero(warped >= 30.0)
            if ys.size >= 4:
                py0, py1 = max(0, int(ys.min()) - 1), min(warped.shape[0], int(ys.max()) + 2)
                px0, px1 = max(0, int(xs.min()) - 1), min(warped.shape[1], int(xs.max()) + 2)
                alpha_u8 = np.clip(np.round(warped[py0:py1, px0:px1]), 0, 255).astype(np.uint8)
                bl_y -= float(py0)

    # 3. Gentle sub-pixel pen-nib stroke weight adaptation
    if adapt_stroke_weight:
        src_sw = max(0.04, float(donor_style.get("stroke_weight", 0.12)))
        tgt_sw = max(0.04, float(target_style.get("stroke_weight", 0.12)))
        sw_ratio = tgt_sw / src_sw
        af = alpha_u8.astype(np.float32) / 255.0
        if sw_ratio >= 1.18:
            # Thicken fine strokes smoothly toward broad-nib target
            r_px = min(2.0, max(0.35, (tgt_sw - src_sw) * tgt_xh * 0.72))
            k_sz = 3 if r_px <= 1.15 else 5
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            pad_d = k_sz // 2
            af_pad = np.pad(af, ((pad_d, pad_d), (pad_d, pad_d)), mode="constant", constant_values=0.0)
            dil = cv2.dilate(af_pad, ker, iterations=1)
            blend_w = min(0.85, r_px / (1.0 if k_sz == 3 else 2.0))
            mixed = np.clip((1.0 - blend_w) * af_pad + blend_w * dil, 0.0, 1.0)
            mixed = np.where(mixed >= 0.10, mixed, 0.0)
            ys, xs = np.nonzero(mixed >= 0.14)
            if ys.size >= 4:
                py0, py1 = max(0, int(ys.min()) - 1), min(mixed.shape[0], int(ys.max()) + 2)
                px0, px1 = max(0, int(xs.min()) - 1), min(mixed.shape[1], int(xs.max()) + 2)
                alpha_u8 = np.clip(np.round(mixed[py0:py1, px0:px1] * 255.0), 0, 255).astype(np.uint8)
                bl_y = bl_y + float(pad_d - py0)
        elif sw_ratio <= 0.84:
            # Thin heavy broad-nib strokes smoothly without breaking delicate loops
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            ero = cv2.erode(af, ker, iterations=1)
            # Only thin where eroded stroke still retains substantial ink mass (prevents hairline breakage)
            if float(np.sum(ero > 0.20)) >= 0.42 * max(1.0, float(np.sum(af > 0.20))):
                blend_w = min(0.65, (1.0 - sw_ratio) * 1.4)
                mixed = np.clip((1.0 - blend_w) * af + blend_w * ero, 0.0, 1.0)
                alpha_u8 = np.clip(np.round(mixed * 255.0), 0, 255).astype(np.uint8)

    # 4. Tonal-curve optical density alignment
    if adapt_tonal_curve:
        alpha_u8, _ = _harmonize_glyph_tonal_curve(alpha_u8, target_p50=target_p50)

    bl_final = _snap_glyph_baseline_y(cur.char, alpha_u8, bl_y)
    base_q = float(cur.quality_score) if cur.quality_score > 0.0 else float(cur.confidence)
    # Slight priority discount so genuine native glyphs rank ahead of backfilled ones when both exist
    adapted_q = round(max(0.35, min(0.92, base_q * 0.88)), 4)
    src_tag = donor_bank_id or cur.origin_id
    return AllographGlyph(
        char=cur.char,
        alpha=alpha_u8,
        baseline_y=bl_final,
        advance_px=float(alpha_u8.shape[1]),
        origin_id=f"backfill_adapted::{src_tag}",
        script=cur.script,
        source_stem=cur.source_stem,
        line_id=cur.line_id,
        confidence=round(float(cur.confidence) * 0.92, 4),
        is_rtl=cur.is_rtl,
        left_char=cur.left_char,
        right_char=cur.right_char,
        quality_score=adapted_q,
    )


# Paleographic Tier-2 component synthesis tables
_HOMOMORPHIC_SMALLCAPS: dict[str, str] = {
    # Latin: structurally homomorphic uppercase <- lowercase ONLY (never fake a->A, b->B, d->D, e->E, g->G, r->R!)
    "C": "c",
    "K": "k",
    "O": "o",
    "P": "p",
    "S": "s",
    "U": "u",
    "V": "v",
    "W": "w",
    "X": "x",
    "Y": "y",
    "Z": "z",
    # Greek: structurally homomorphic capitals only
    "Κ": "κ",
    "Ο": "ο",
    "Τ": "τ",
    "Χ": "χ",
}

_MEDIEVAL_EQUIVALENTS: dict[str, dict[str, tuple[str, ...]]] = {
    "latin": {
        "V": ("U",),
        "U": ("V",),
        "J": ("I",),
        "I": ("J",),
    },
}

_COMPOUND_LIGATURES: dict[str, tuple[tuple[str, str, float], ...]] = {
    "w": (("v", "v", 0.14), ("u", "u", 0.14)),
    "W": (("V", "V", 0.14), ("U", "U", 0.14), ("v", "v", 0.14), ("u", "u", 0.14)),
    "æ": (("a", "e", 0.22),),
    "Æ": (("A", "E", 0.20), ("a", "e", 0.22)),
    "œ": (("o", "e", 0.24),),
    "Œ": (("O", "E", 0.22), ("o", "e", 0.24)),
    "ĳ": (("i", "j", 0.10),),
    "Ĳ": (("I", "J", 0.10), ("i", "j", 0.10)),
}

_BELOW_COMBINING_MARKS: frozenset[str] = frozenset({"\u0327", "\u0328", "\u0345"})


def _preserve_nib_stroke_weight_after_upscale(
    alpha_u8: np.ndarray,
    scale_factor: float,
    *,
    target_p50: float = 0.72,
) -> np.ndarray:
    """Counteract stroke-width bloat when scaling a lowercase glyph up to capital height."""
    if scale_factor <= 1.12 or alpha_u8.size == 0:
        return alpha_u8
    af = alpha_u8.astype(np.float32) / 255.0
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ero = cv2.erode(af, ker, iterations=1)
    # Guard delicate hairlines: only thin when substantial stroke core survives erosion
    if float(np.sum(ero > 0.20)) >= 0.44 * max(1.0, float(np.sum(af > 0.20))):
        blend_w = min(0.58, max(0.18, (scale_factor - 1.0) * 0.92))
        af = np.clip((1.0 - blend_w) * af + blend_w * ero, 0.0, 1.0)
    out_u8 = np.clip(np.round(af * 255.0), 0, 255).astype(np.uint8)
    out_u8, _ = _harmonize_glyph_tonal_curve(out_u8, target_p50=target_p50)
    return out_u8


def _harvest_diacritic_bank(
    glyph_map: dict[str, list[AllographGlyph]],
    *,
    max_per_mark: int = 8,
) -> dict[str, list[np.ndarray]]:
    """Harvest real scribe-drawn diacritic strokes by isolating marks above/below accented glyphs.

    For every character `ch` in `glyph_map` whose NFD decomposition is `base + single_mark`
    (e.g., `ā`, `ē`, `ά`, `έ`, `ἀ`, `ῆ`, `ç`), isolates the real handwritten mark component
    strictly above the unaccented base letter's ink top (or below its baseline for cedilla /
    Greek iota subscript), preserving the scribe's authentic pen texture and slant!
    """
    diacritics: dict[str, list[np.ndarray]] = defaultdict(list)

    # Precompute median base ink-top-above-baseline and height for unaccented base letters
    base_top_med: dict[str, float] = {}
    for bch, gl in glyph_map.items():
        if len(bch) != 1 or not gl:
            continue
        if len(unicodedata.normalize("NFD", bch)) != 1:
            continue
        tops = []
        for g in gl[:12]:
            ys = np.nonzero(g.alpha >= 32)[0]
            if ys.size >= 4:
                tops.append(float(g.baseline_y) - float(ys.min()))
        if tops:
            base_top_med[bch] = float(np.median(tops))

    for ch, gl in glyph_map.items():
        if not gl or len(ch) != 1:
            continue
        nfd = unicodedata.normalize("NFD", ch)
        if len(nfd) != 2:
            continue
        base_ch, mark = nfd[0], nfd[1]
        if unicodedata.category(mark) != "Mn":
            continue
        is_below = mark in _BELOW_COMBINING_MARKS
        b_top = base_top_med.get(base_ch)

        for g in gl[:12]:
            if len(diacritics[mark]) >= max_per_mark:
                break
            a = g.alpha
            gh, gw = a.shape[:2]
            if gh < 8 or gw < 4:
                continue
            bw = (a >= 30).astype(np.uint8)
            num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
            if num_cc < 3:
                continue  # Need at least base + separate mark component

            # Pick the main body component (largest area near the baseline)
            areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_cc)]
            main_idx = 1 + int(np.argmax(areas))
            main_area = max(1, int(stats[main_idx, cv2.CC_STAT_AREA]))
            main_top = int(stats[main_idx, cv2.CC_STAT_TOP])
            main_bot = main_top + int(stats[main_idx, cv2.CC_STAT_HEIGHT])

            cand_indices: list[int] = []
            for idx in range(1, num_cc):
                if idx == main_idx:
                    continue
                area = int(stats[idx, cv2.CC_STAT_AREA])
                if area < 4 or area > int(0.65 * main_area):
                    continue
                cy = float(centroids[idx][1])
                ctop = int(stats[idx, cv2.CC_STAT_TOP])
                cbot = ctop + int(stats[idx, cv2.CC_STAT_HEIGHT])
                if is_below:
                    if cy > float(g.baseline_y) + 1.0 and ctop >= main_bot - 3:
                        cand_indices.append(idx)
                else:
                    # Strictly above the base letter's ink crown
                    crown_y = (float(g.baseline_y) - b_top) if b_top is not None else float(main_top)
                    if cy < min(float(main_top) + 2.0, crown_y + 2.0) and cbot <= main_top + 4:
                        cand_indices.append(idx)

            if not cand_indices:
                continue
            # Combine candidate mark components (handles 2-dot diaeresis `¨` naturally!)
            mask = np.zeros_like(a, dtype=bool)
            for idx in cand_indices:
                mask |= labels == idx
            ys, xs = np.nonzero(mask)
            if ys.size < 4:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            sprite = np.where(mask[y0:y1, x0:x1], a[y0:y1, x0:x1], 0).astype(np.uint8)
            sh, sw = sprite.shape[:2]
            # Reject degenerate hairline noise or oversized full-letter chunks
            if sh >= 2 and sw >= 2 and sh <= max(18, int(round(gh * 0.48))):
                diacritics[mark].append(sprite)

    return dict(diacritics)


def _render_quill_diacritic_stroke(
    mark: str,
    *,
    core_xh: float,
    stroke_weight: float,
    slant_deg: float,
    target_p50: float,
    variant_idx: int = 0,
) -> np.ndarray | None:
    """Synthesize an organic quill-nib-matched diacritic sprite when unattested in the scribe's hand."""
    xh = max(14.0, float(core_xh))
    pen_px = max(1.6, min(5.5, float(stroke_weight) * xh * 0.62))
    t_px = max(1, int(round(pen_px)))
    # Subtle deterministic per-variant wobble so 4 variants don't look stamp-identical
    jitter = ((variant_idx % 4) - 1.5) * 0.06
    sl_rad = math.radians(max(-16.0, min(16.0, float(slant_deg))))

    if mark == "\u0304":  # Macron (medieval Latin nasal bar)
        w = max(10, int(round(xh * (0.62 + jitter))))
        h = max(5, int(round(pen_px * 2.4)))
        canvas = np.zeros((h, w), dtype=np.uint8)
        y_mid = h // 2
        pts = np.array(
            [
                [1, y_mid + (1 if variant_idx % 2 == 0 else 0)],
                [w // 2, max(1, y_mid - 1)],
                [w - 2, y_mid],
            ],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], False, 235, thickness=t_px, lineType=cv2.LINE_AA)
    elif mark in {"\u0303", "\u0342"}:  # Tilde / Greek perispomeni
        w = max(11, int(round(xh * (0.58 + jitter))))
        h = max(7, int(round(pen_px * 3.0)))
        canvas = np.zeros((h, w), dtype=np.uint8)
        xs = np.linspace(1.5, w - 2.5, 9)
        amp = max(1.4, (h - pen_px) * 0.34)
        phase = 0.25 * (variant_idx % 3)
        if mark == "\u0342":  # Greek perispomeni: smooth arch/tilde
            ys = (h * 0.55) - amp * np.sin(np.linspace(0.0, math.pi * 1.45, 9) + phase)
        else:
            ys = (h * 0.5) - amp * np.sin(np.linspace(0.0, 2.0 * math.pi, 9) + phase)
        pts = np.stack([np.round(xs), np.round(np.clip(ys, 1, h - 2))], axis=1).astype(np.int32)
        cv2.polylines(canvas, [pts], False, 235, thickness=t_px, lineType=cv2.LINE_AA)
    elif mark == "\u0301":  # Acute / Greek oxia
        w = max(7, int(round(xh * 0.30)))
        h = max(7, int(round(xh * 0.30)))
        canvas = np.zeros((h, w), dtype=np.uint8)
        dx = int(round(math.sin(sl_rad) * 1.5))
        cv2.line(canvas, (max(1, 2 - dx), h - 2), (min(w - 2, w - 2 + dx), 1), 235, thickness=t_px, lineType=cv2.LINE_AA)
    elif mark == "\u0300":  # Grave / Greek varia
        w = max(7, int(round(xh * 0.30)))
        h = max(7, int(round(xh * 0.30)))
        canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.line(canvas, (1, 1), (w - 2, h - 2), 235, thickness=t_px, lineType=cv2.LINE_AA)
    elif mark == "\u0302":  # Circumflex
        w = max(10, int(round(xh * 0.46)))
        h = max(7, int(round(xh * 0.26)))
        canvas = np.zeros((h, w), dtype=np.uint8)
        pts = np.array([[1, h - 2], [w // 2, 1], [w - 2, h - 2]], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, 235, thickness=t_px, lineType=cv2.LINE_AA)
    elif mark == "\u0308":  # Diaeresis
        w = max(10, int(round(xh * 0.44)))
        r = max(1, int(round(pen_px * 0.72)))
        h = max(5, r * 2 + 3)
        canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(canvas, (max(r + 1, w // 4), h // 2), r, 235, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (min(w - r - 2, (3 * w) // 4), h // 2), r, 235, -1, lineType=cv2.LINE_AA)
    elif mark in {"\u0313", "\u0314"}:  # Greek smooth (psili ʼ) / rough (dasia ʽ) breathing
        w = max(7, int(round(xh * 0.26)))
        h = max(8, int(round(xh * 0.28)))
        canvas = np.zeros((h, w), dtype=np.uint8)
        cx = w // 2
        cy = h // 2
        ax = max(2, w // 2 - 1)
        ay = max(2, h // 2 - 1)
        if mark == "\u0313":  # Smooth: right-opening curve `)`
            cv2.ellipse(canvas, (cx - 1, cy), (ax, ay), 0, -70, 75, 235, thickness=t_px, lineType=cv2.LINE_AA)
        else:  # Rough: left-opening curve `(`
            cv2.ellipse(canvas, (cx + 1, cy), (ax, ay), 0, 105, 250, 235, thickness=t_px, lineType=cv2.LINE_AA)
    elif mark == "\u0327":  # Cedilla
        w = max(8, int(round(xh * 0.30)))
        h = max(8, int(round(xh * 0.28)))
        canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(canvas, (w // 2, h // 2), (max(2, w // 3), max(2, h // 3)), 0, -60, 150, 235, thickness=t_px, lineType=cv2.LINE_AA)
    elif mark == "\u0345":  # Greek iota subscript (ypogegrammeni)
        w = max(5, int(round(xh * 0.18)))
        h = max(7, int(round(xh * 0.26)))
        canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.line(canvas, (w // 2, 1), (max(1, w // 2 - 1), h - 2), 235, thickness=t_px, lineType=cv2.LINE_AA)
    else:
        return None

    # Organic ink-edge softening + scribe tonal curve harmonization
    soft = cv2.GaussianBlur(canvas.astype(np.float32), (3, 3), 0.55)
    soft_u8 = np.clip(np.round(soft), 0, 255).astype(np.uint8)
    soft_u8, _ = _harmonize_glyph_tonal_curve(soft_u8, target_p50=target_p50)
    ys, xs = np.nonzero(soft_u8 >= 24)
    if ys.size < 3:
        return None
    return soft_u8[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _synthesize_diacritic_glyph(
    ch: str,
    bank: AllographBank,
    *,
    glyph_pool_override: dict[str, list[AllographGlyph]] | None = None,
    harvested_diacritics: dict[str, list[np.ndarray]] | None = None,
    target_style: dict[str, Any] | None = None,
    target_p50: float = 0.72,
    max_variants: int = 4,
) -> tuple[list[AllographGlyph], str]:
    """Synthesize accented/polytonic glyphs (`ā`, `ē`, `ά`, `ἄ`, `ῆ`, `ῇ`, `ç`) from base + scribe marks."""
    if len(ch) != 1:
        return [], ""
    nfd = unicodedata.normalize("NFD", ch)
    if len(nfd) < 2:
        return [], ""
    base_ch = nfd[0]
    marks = [m for m in nfd[1:] if unicodedata.category(m) == "Mn"]
    if not marks:
        return [], ""

    src_map = glyph_pool_override if glyph_pool_override is not None else bank.glyphs_by_char
    base_pool = list(src_map.get(base_ch) or [])
    if not base_pool:
        return [], ""

    st = target_style or describe_hand_style(bank)
    core_xh = float(st.get("core_xheight_px", 28.0))
    sw = float(st.get("stroke_weight", 0.14))
    sl = float(st.get("slant_deg", 0.0))
    harv = harvested_diacritics or {}

    out: list[AllographGlyph] = []
    used_harvested_any = False
    n_p = len(base_pool)
    for k in range(min(max_variants, max(1, n_p))):
        gb = base_pool[k % n_p]
        above_sprites: list[tuple[str, np.ndarray]] = []
        below_sprites: list[tuple[str, np.ndarray]] = []
        ok = True
        for m in marks:
            h_list = harv.get(m) or []
            if h_list:
                sp = h_list[k % len(h_list)]
                used_harvested_any = True
            else:
                sp_opt = _render_quill_diacritic_stroke(
                    m,
                    core_xh=core_xh,
                    stroke_weight=sw,
                    slant_deg=sl,
                    target_p50=target_p50,
                    variant_idx=k,
                )
                if sp_opt is None:
                    ok = False
                    break
                sp = sp_opt
            if m in _BELOW_COMBINING_MARKS:
                below_sprites.append((m, sp))
            else:
                above_sprites.append((m, sp))
        if not ok:
            continue

        # Compose multi-mark clusters (Polytonic Greek breathing + accent side-by-side, perispomeni stacked above!)
        above_block: np.ndarray | None = None
        if len(above_sprites) == 1:
            above_block = above_sprites[0][1]
        elif len(above_sprites) >= 2:
            # Separate perispomeni/circumflex (stacks above) from breathing+acute/grave (side-by-side)
            top_tier = [sp for m, sp in above_sprites if m in {"\u0342", "\u0302", "\u0304", "\u0303"}]
            row_tier = [sp for m, sp in above_sprites if m not in {"\u0342", "\u0302", "\u0304", "\u0303"}]
            row_block: np.ndarray | None = None
            if row_tier:
                gap_x = max(1, int(round(core_xh * 0.06)))
                rh = max(s.shape[0] for s in row_tier)
                rw = sum(s.shape[1] for s in row_tier) + gap_x * (len(row_tier) - 1)
                row_block = np.zeros((rh, rw), dtype=np.uint8)
                cx = 0
                for s in row_tier:
                    ry = rh - s.shape[0]
                    row_block[ry : ry + s.shape[0], cx : cx + s.shape[1]] = np.maximum(
                        row_block[ry : ry + s.shape[0], cx : cx + s.shape[1]], s
                    )
                    cx += s.shape[1] + gap_x
            if top_tier and row_block is not None:
                top_s = top_tier[0]
                gap_y = max(1, int(round(core_xh * 0.05)))
                bh = top_s.shape[0] + gap_y + row_block.shape[0]
                bw = max(top_s.shape[1], row_block.shape[1])
                above_block = np.zeros((bh, bw), dtype=np.uint8)
                tx = (bw - top_s.shape[1]) // 2
                rx = (bw - row_block.shape[1]) // 2
                above_block[: top_s.shape[0], tx : tx + top_s.shape[1]] = top_s
                above_block[top_s.shape[0] + gap_y :, rx : rx + row_block.shape[1]] = np.maximum(
                    above_block[top_s.shape[0] + gap_y :, rx : rx + row_block.shape[1]], row_block
                )
            elif top_tier:
                above_block = top_tier[0]
            else:
                above_block = row_block

        ba = gb.alpha
        bh, bw = ba.shape[:2]
        ys_b, xs_b = np.nonzero(ba >= 28)
        b_ink_top = int(ys_b.min()) if ys_b.size else 0
        b_ink_cx = float(np.mean(xs_b)) if xs_b.size else (bw * 0.5)
        gap_above = max(2, int(round(core_xh * 0.10)))
        gap_below = max(1, int(round(core_xh * 0.08)))

        pad_top = 0
        if above_block is not None:
            needed_top = above_block.shape[0] + gap_above - b_ink_top
            pad_top = max(0, needed_top)
        pad_bot = 0
        if below_sprites:
            below_h = max(s.shape[0] for _, s in below_sprites)
            bl_int = int(round(gb.baseline_y))
            needed_bot = (bl_int + gap_below + below_h) - bh
            pad_bot = max(0, needed_bot)

        req_w = bw
        if above_block is not None:
            req_w = max(req_w, above_block.shape[1] + 2)
        if below_sprites:
            req_w = max(req_w, max(s.shape[1] for _, s in below_sprites) + 2)
        pad_l = max(0, (req_w - bw) // 2)
        H = bh + pad_top + pad_bot
        W = max(req_w, bw + pad_l)
        canvas = np.zeros((H, W), dtype=np.uint8)
        canvas[pad_top : pad_top + bh, pad_l : pad_l + bw] = ba
        cx_full = pad_l + b_ink_cx

        if above_block is not None:
            ah, aw = above_block.shape[:2]
            ay1 = pad_top + b_ink_top - gap_above
            ay0 = max(0, ay1 - ah)
            # Slight slant shift for slanted hands so accent sits optically centered over the letter crown
            sl_shift = math.tan(math.radians(max(-14.0, min(14.0, sl)))) * (ah * 0.45 + gap_above)
            ax0 = int(round(cx_full + sl_shift - aw * 0.5))
            ax0 = max(0, min(W - aw, ax0))
            canvas[ay0 : ay0 + ah, ax0 : ax0 + aw] = np.maximum(
                canvas[ay0 : ay0 + ah, ax0 : ax0 + aw], above_block
            )

        if below_sprites:
            _, bsp = below_sprites[0]
            sh, sw_b = bsp.shape[:2]
            sy0 = min(H - sh, pad_top + int(round(gb.baseline_y)) + gap_below)
            sx0 = max(0, min(W - sw_b, int(round(cx_full - sw_b * 0.5))))
            canvas[sy0 : sy0 + sh, sx0 : sx0 + sw_b] = np.maximum(
                canvas[sy0 : sy0 + sh, sx0 : sx0 + sw_b], bsp
            )

        bl_y = float(gb.baseline_y) + float(pad_top)
        base_q = float(gb.quality_score) if gb.quality_score > 0.0 else float(gb.confidence)
        tag = "diacritic_synth_harvested" if used_harvested_any else "diacritic_synth_nib"
        out.append(
            AllographGlyph(
                char=ch,
                alpha=canvas,
                baseline_y=bl_y,
                advance_px=float(canvas.shape[1]),
                origin_id=f"{tag}::{bank.bank_id}",
                script=bank.script,
                source_stem=gb.source_stem,
                line_id=f"synth_diac_{ord(ch):04X}_{k}",
                confidence=round(float(gb.confidence) * (0.93 if used_harvested_any else 0.89), 4),
                is_rtl=bank.is_rtl,
                quality_score=round(max(0.42, min(0.91, base_q * (0.90 if used_harvested_any else 0.85))), 4),
            )
        )

    method_name = "diacritic_harvested_synthesis" if used_harvested_any else "diacritic_nib_synthesis"
    return out, method_name


def _synthesize_smallcaps_glyph(
    ch: str,
    bank: AllographBank,
    *,
    glyph_pool_override: dict[str, list[AllographGlyph]] | None = None,
    target_style: dict[str, Any] | None = None,
    target_p50: float = 0.72,
    max_variants: int = 4,
) -> list[AllographGlyph]:
    """Synthesize missing structurally homomorphic capitals (C,K,O,P,S,U,V,W,X,Y,Z; Greek Κ,Ο,Τ,Χ)
    by upscaling the scribe's own lowercase letter while preserving the exact pen-nib stroke weight.
    """
    lower_src = _HOMOMORPHIC_SMALLCAPS.get(ch)
    if not lower_src:
        return []
    src_map = glyph_pool_override if glyph_pool_override is not None else bank.glyphs_by_char
    base_pool = list(src_map.get(lower_src) or [])
    if not base_pool:
        return []

    st = target_style or describe_hand_style(bank)
    core_xh = max(14.0, float(st.get("core_xheight_px", 28.0)))
    # Measure target capital height from existing capitals in the hand (bounded nicely!)
    cap_heights = []
    for c_k, gl_k in src_map.items():
        if len(c_k) == 1 and c_k.isupper() and gl_k:
            for gg in gl_k[:6]:
                ys = np.nonzero(gg.alpha >= 32)[0]
                if ys.size >= 4:
                    cap_heights.append(float(ys.max() - ys.min() + 1))
    tgt_cap_h = float(np.median(cap_heights)) if len(cap_heights) >= 3 else (core_xh * 1.38)
    tgt_cap_h = float(max(core_xh * 1.24, min(core_xh * 1.58, tgt_cap_h)))

    out: list[AllographGlyph] = []
    for k, gb in enumerate(base_pool[:max_variants]):
        ys = np.nonzero(gb.alpha >= 32)[0]
        src_h = float(ys.max() - ys.min() + 1) if ys.size >= 4 else float(gb.alpha.shape[0])
        sc = float(max(1.12, min(1.55, tgt_cap_h / max(8.0, src_h))))
        nh = max(8, int(round(gb.alpha.shape[0] * sc)))
        nw = max(6, int(round(gb.alpha.shape[1] * sc)))
        up = cv2.resize(gb.alpha, (nw, nh), interpolation=cv2.INTER_CUBIC)
        up = np.where(up >= 20, up, 0).astype(np.uint8)
        up = _preserve_nib_stroke_weight_after_upscale(up, sc, target_p50=target_p50)
        bl_est = float(gb.baseline_y) * sc
        bl_y = _snap_glyph_baseline_y(ch, up, bl_est)
        base_q = float(gb.quality_score) if gb.quality_score > 0.0 else float(gb.confidence)
        out.append(
            AllographGlyph(
                char=ch,
                alpha=up,
                baseline_y=bl_y,
                advance_px=float(up.shape[1]),
                origin_id=f"smallcaps_synth::{bank.bank_id}",
                script=bank.script,
                source_stem=gb.source_stem,
                line_id=f"synth_sc_{ord(ch):04X}_{k}",
                confidence=round(float(gb.confidence) * 0.88, 4),
                is_rtl=bank.is_rtl,
                quality_score=round(max(0.38, min(0.88, base_q * 0.84)), 4),
            )
        )
    return out


def _synthesize_medieval_equivalent(
    ch: str,
    bank: AllographBank,
    *,
    glyph_pool_override: dict[str, list[AllographGlyph]] | None = None,
    max_variants: int = 4,
) -> list[AllographGlyph]:
    """Historically authentic medieval allograph fallback (e.g., Latin U<->V and I<->J)."""
    sc = (bank.script or "unknown").strip().lower()
    src_candidates = (_MEDIEVAL_EQUIVALENTS.get(sc) or {}).get(ch)
    if not src_candidates:
        return []
    src_map = glyph_pool_override if glyph_pool_override is not None else bank.glyphs_by_char
    for src_c in src_candidates:
        gl = list(src_map.get(src_c) or [])
        if not gl:
            continue
        out: list[AllographGlyph] = []
        for k, gb in enumerate(gl[:max_variants]):
            base_q = float(gb.quality_score) if gb.quality_score > 0.0 else float(gb.confidence)
            out.append(
                AllographGlyph(
                    char=ch,
                    alpha=gb.alpha.copy(),
                    baseline_y=float(gb.baseline_y),
                    advance_px=float(gb.advance_px),
                    origin_id=f"medieval_equiv_synth::{bank.bank_id}::{src_c}",
                    script=bank.script,
                    source_stem=gb.source_stem,
                    line_id=f"synth_equiv_{ord(ch):04X}_{k}",
                    confidence=round(float(gb.confidence) * 0.88, 4),
                    is_rtl=bank.is_rtl,
                    quality_score=round(max(0.38, min(0.86, base_q * 0.83)), 4),
                )
            )
        return out
    return []


def _synthesize_compound_glyph(
    ch: str,
    bank: AllographBank,
    *,
    glyph_pool_override: dict[str, list[AllographGlyph]] | None = None,
    target_p50: float = 0.72,
    max_variants: int = 4,
) -> list[AllographGlyph]:
    """Synthesize paleographically authentic compound & ligature glyphs from the scribe's own strokes.

    Supports medieval `w`/`W` (*double-u* `v+v`/`u+u`), `æ`/`Æ` (`a+e`/`A+E`), `œ`/`Œ` (`o+e`/`O+E`),
    and `ĳ`/`Ĳ` (`i+j`/`I+J`), using uppercase strokes first for capitals (or stroke-weight-preserved
    capital scaling when only lowercase strokes exist).
    """
    recipes = _COMPOUND_LIGATURES.get(ch)
    if not recipes:
        return []
    src_map = glyph_pool_override if glyph_pool_override is not None else bank.glyphs_by_char
    pool_a: list[AllographGlyph] = []
    pool_b: list[AllographGlyph] = []
    overlap_frac = 0.14
    chosen_lower_for_cap = False
    for c1, c2, ov in recipes:
        g1_l = list(src_map.get(c1) or [])
        g2_l = list(src_map.get(c2) or [])
        if g1_l and g2_l:
            pool_a, pool_b = g1_l, g2_l
            overlap_frac = float(ov)
            chosen_lower_for_cap = bool(ch.isupper() and c1.islower())
            break
    if not pool_a or not pool_b:
        return []
    scale_cap = 1.36 if chosen_lower_for_cap else 1.0

    out: list[AllographGlyph] = []
    n_a, n_b = len(pool_a), len(pool_b)
    n_iter = min(max_variants, max(1, max(n_a, n_b)))
    for k in range(n_iter):
        g1 = pool_a[k % n_a]
        g2 = pool_b[(k + (1 if pool_a is pool_b and n_b >= 2 else 0)) % n_b]
        a1 = g1.alpha.astype(np.float32) / 255.0
        a2 = g2.alpha.astype(np.float32) / 255.0
        h1, w1 = a1.shape[:2]
        h2, w2 = a2.shape[:2]
        overlap = max(1, int(round(overlap_frac * min(w1, w2))))
        top1, bot1 = int(round(g1.baseline_y)), h1 - int(round(g1.baseline_y))
        top2, bot2 = int(round(g2.baseline_y)), h2 - int(round(g2.baseline_y))
        max_top = max(top1, top2)
        max_bot = max(bot1, bot2)
        H = max(4, max_top + max_bot)
        W = max(4, w1 + w2 - overlap)
        canvas = np.zeros((H, W), dtype=np.float32)
        y1 = max_top - top1
        y2 = max_top - top2
        canvas[y1 : y1 + h1, :w1] = np.maximum(canvas[y1 : y1 + h1, :w1], a1)
        x2 = max(0, w1 - overlap)
        canvas[y2 : y2 + h2, x2 : x2 + w2] = np.maximum(canvas[y2 : y2 + h2, x2 : x2 + w2], a2)
        a_u8 = np.clip(np.round(canvas * 255.0), 0, 255).astype(np.uint8)
        bl_est = float(max_top)
        if abs(scale_cap - 1.0) > 0.02:
            nh = max(6, int(round(a_u8.shape[0] * scale_cap)))
            nw = max(6, int(round(a_u8.shape[1] * scale_cap)))
            a_u8 = cv2.resize(a_u8, (nw, nh), interpolation=cv2.INTER_CUBIC)
            a_u8 = _preserve_nib_stroke_weight_after_upscale(a_u8, scale_cap, target_p50=target_p50)
            bl_est *= scale_cap
        bl_y = _snap_glyph_baseline_y(ch, a_u8, bl_est)
        q_avg = 0.5 * (
            (g1.quality_score or g1.confidence) + (g2.quality_score or g2.confidence)
        )
        out.append(
            AllographGlyph(
                char=ch,
                alpha=a_u8,
                baseline_y=bl_y,
                advance_px=float(a_u8.shape[1]),
                origin_id=f"compound_synth::{bank.bank_id}",
                script=bank.script,
                source_stem=g1.source_stem,
                line_id=f"synth_{ord(ch):04X}_{k}",
                confidence=round(min(g1.confidence, g2.confidence) * 0.90, 4),
                is_rtl=bank.is_rtl,
                quality_score=round(max(0.40, min(0.90, q_avg * 0.86)), 4),
            )
        )
    return out


def backfill_missing_glyphs(
    target_bank: AllographBank,
    donor_banks: Sequence[AllographBank] = (),
    *,
    target_chars: Sequence[str] | str | None = None,
    min_variants: int = 2,
    max_backfill_per_char: int = 6,
    license_policy: str = "same_license",
    ignore_licenses: bool = False,
    adapt_slant: bool = True,
    adapt_stroke_weight: bool = True,
    adapt_tonal_curve: bool = True,
    allow_compound_synthesis: bool = True,
    allow_diacritic_synthesis: bool = True,
    allow_smallcaps_synthesis: bool = True,
    allow_medieval_equivalents: bool = True,
    new_bank_id: str | None = None,
) -> tuple[AllographBank, dict[str, Any]]:
    """Fill missing or under-attested letters in `target_bank` via Tier-1 + Tier-2 backfill (0% GPU).

    Cascade order per missing/rare character:
      1. **Tier 1 — Style-Adapted Cross-Donor Borrowing**: borrows real human-penned glyphs strictly
         from license-compatible donors ranked by physical hand-style compatibility, adapting core
         x-height, baseline-anchored slant, pen-nib stroke weight, and tonal curve.
      2. **Tier 2a — Diacritic & Accent Synthesis**: decomposes precomposed accented/polytonic chars
         via Unicode NFD (`ā`, `ē`, `ō`, `ά`, `ἄ`, `ῆ`, `ῇ`, `ç`), harvesting real scribe-drawn
         diacritic strokes from existing accented glyphs in the bank (or synthesizing quill-nib-
         matched strokes when unattested) and compositing onto the scribe's own base letters.
      3. **Tier 2b — Paleographic Compounds & Ligatures**: synthesizes `w`/`W` (*double-u*),
         `æ`/`Æ`, `œ`/`Œ`, `ĳ`/`Ĳ` directly from the scribe's own strokes.
      4. **Tier 2c — Homomorphic Small-Caps**: upscales structurally homomorphic lowercase glyphs
         (`C,K,O,P,S,U,V,W,X,Y,Z`; Greek `Κ,Ο,Τ,Χ`) with pen-nib stroke-weight preservation.
      5. **Tier 2d — Medieval Allograph Equivalents**: historically exact fallbacks (`U<->V`, `I<->J`).

    Can also run with `donor_banks=()` for pure Tier-2 zero-donor self-synthesis.
    Returns `(filled_bank, backfill_report)` with full license & attribution provenance.
    """
    eff_policy = "any" if ignore_licenses else (license_policy or "same_license").strip().lower()
    if eff_policy not in LICENSE_POLICIES:
        raise ValueError(f"Unsupported license_policy '{eff_policy}'; choose one of {LICENSE_POLICIES}")

    sc = (target_bank.script or "unknown").strip().lower()
    tgt_style = describe_hand_style(target_bank)
    tgt_p50 = float((target_bank.ink_color_stats or {}).get("target_p50_density", 0.72))
    tgt_lic_norm = _norm_license_bucket(target_bank.license)

    # Filter eligible donor banks by script + license policy
    eligible_donors: list[tuple[float, AllographBank, dict[str, Any]]] = []
    skipped_donors: list[str] = []
    for db in donor_banks:
        if db.bank_id == target_bank.bank_id or not db.glyphs_by_char:
            continue
        if sc != "unknown" and (db.script or "unknown").strip().lower() not in {sc, "unknown"}:
            continue
        d_lic_norm = _norm_license_bucket(db.license)
        if eff_policy == "same_license":
            if d_lic_norm != tgt_lic_norm or d_lic_norm in {"UNKNOWN", "UNSPECIFIED", "PROPRIETARY"}:
                skipped_donors.append(db.bank_id)
                continue
        elif eff_policy == "commercial_safe":
            if not (db.commercial_safe and is_license_commercial_safe(db.license)):
                skipped_donors.append(db.bank_id)
                continue
        d_style = describe_hand_style(db)
        st_sim = compare_hand_styles(tgt_style, d_style)
        eligible_donors.append((st_sim, db, d_style))

    eligible_donors.sort(key=lambda t: -t[0])

    # Determine desired character set
    if target_chars is None:
        desired = list(_CANONICAL_ALPHABETS.get(sc, ""))
        if not desired:
            desired = sorted({c for _, db, _ in eligible_donors for c in db.glyphs_by_char.keys()})
    elif isinstance(target_chars, str):
        desired = list(dict.fromkeys(ch for ch in target_chars if not ch.isspace()))
    else:
        desired = list(dict.fromkeys(str(ch) for ch in target_chars if str(ch).strip()))

    # Deep copy mutable glyph dict & consensus masks so original `target_bank` stays untouched
    new_glyphs: dict[str, list[AllographGlyph]] = {ch: list(gl) for ch, gl in target_bank.glyphs_by_char.items()}
    new_masks: dict[str, np.ndarray] = {ch: m.copy() for ch, m in target_bank.consensus_masks.items()}
    used_donor_banks: dict[str, AllographBank] = {}
    backfill_log: dict[str, dict[str, Any]] = {}
    method_counts: dict[str, int] = defaultdict(int)
    still_missing: list[str] = []

    # Pre-harvest real scribe-drawn diacritics from any existing accented glyphs in `target_bank`
    harvested_diacritics = (
        _harvest_diacritic_bank(new_glyphs) if allow_diacritic_synthesis else {}
    )

    for ch in desired:
        existing = new_glyphs.get(ch) or []
        if len(existing) >= int(min_variants):
            continue
        need = max(0, min(int(max_backfill_per_char), max(int(min_variants), int(max_backfill_per_char)) - len(existing)))
        if need <= 0:
            continue

        added: list[AllographGlyph] = []
        donors_used_here: list[str] = []
        for st_sim, db, d_style in eligible_donors:
            if len(added) >= need:
                break
            d_gl = db.glyphs_by_char.get(ch) or []
            if not d_gl:
                continue
            # Take highest-ranking donor glyphs first
            ranked_d = sorted(d_gl, key=lambda gg: (-gg.quality_score, -gg.confidence))
            for dg in ranked_d[: need - len(added)]:
                adapted = _adapt_glyph_to_hand_style(
                    dg,
                    d_style,
                    tgt_style,
                    target_p50=tgt_p50,
                    adapt_slant=adapt_slant,
                    adapt_stroke_weight=adapt_stroke_weight,
                    adapt_tonal_curve=adapt_tonal_curve,
                    donor_bank_id=db.bank_id,
                )
                added.append(adapted)
            donors_used_here.append(db.bank_id)
            used_donor_banks[db.bank_id] = db
            if ch not in new_masks and ch in db.consensus_masks:
                new_masks[ch] = db.consensus_masks[ch].copy()

        method = "donor_style_adapted"
        if not added and allow_diacritic_synthesis:
            diac_gl, diac_method = _synthesize_diacritic_glyph(
                ch,
                target_bank,
                glyph_pool_override=new_glyphs,
                harvested_diacritics=harvested_diacritics,
                target_style=tgt_style,
                target_p50=tgt_p50,
                max_variants=min(4, need),
            )
            if diac_gl:
                added.extend(diac_gl)
                method = diac_method

        if not added and allow_compound_synthesis:
            synth_gl = _synthesize_compound_glyph(
                ch,
                target_bank,
                glyph_pool_override=new_glyphs,
                target_p50=tgt_p50,
                max_variants=min(4, need),
            )
            if synth_gl:
                added.extend(synth_gl)
                method = "compound_synthesis"

        if not added and allow_smallcaps_synthesis:
            sc_gl = _synthesize_smallcaps_glyph(
                ch,
                target_bank,
                glyph_pool_override=new_glyphs,
                target_style=tgt_style,
                target_p50=tgt_p50,
                max_variants=min(4, need),
            )
            if sc_gl:
                added.extend(sc_gl)
                method = "smallcaps_synthesis"

        if not added and allow_medieval_equivalents:
            eq_gl = _synthesize_medieval_equivalent(
                ch,
                target_bank,
                glyph_pool_override=new_glyphs,
                max_variants=min(4, need),
            )
            if eq_gl:
                added.extend(eq_gl)
                method = "medieval_equiv_synthesis"

        if added:
            merged = list(existing) + added
            merged.sort(key=lambda gg: (-gg.quality_score, -gg.confidence))
            new_glyphs[ch] = merged
            method_counts[method] += 1
            backfill_log[ch] = {
                "method": method,
                "existing_before": len(existing),
                "added": len(added),
                "donors": donors_used_here,
            }
        elif not existing:
            still_missing.append(ch)

    # Combine provenance & licenses cleanly across target + actually-used donors only!
    all_used = [target_bank] + list(used_donor_banks.values())
    comb_lic, comb_safe = combine_licenses([b.license for b in all_used])
    comb_attrs = _dedupe_attributions([a for b in all_used for a in b.source_attributions])
    comb_origins = sorted({oid for b in all_used for oid in b.origin_ids})
    new_stats = dict(target_bank.harvest_stats)
    new_stats["backfill_license_policy"] = eff_policy
    new_stats["backfill_chars_filled"] = len(backfill_log)
    new_stats["backfill_glyphs_added"] = sum(v["added"] for v in backfill_log.values())
    new_stats["backfill_donors_used"] = sorted(used_donor_banks.keys())
    new_stats["backfill_method_counts"] = dict(method_counts)
    new_stats["final_chars"] = len(new_glyphs)
    new_stats["final_glyphs"] = sum(len(v) for v in new_glyphs.values())

    filled = AllographBank(
        bank_id=new_bank_id or f"{target_bank.bank_id}_filled",
        script=target_bank.script,
        is_rtl=target_bank.is_rtl,
        origin_ids=comb_origins,
        median_line_height_px=target_bank.median_line_height_px,
        space_advance_px=target_bank.space_advance_px,
        glyphs_by_char=new_glyphs,
        consensus_masks=new_masks,
        zero_leakage_verified=all(b.zero_leakage_verified for b in all_used),
        eval_overlap_count=sum(int(b.eval_overlap_count) for b in all_used),
        spacing_stats=dict(target_bank.spacing_stats),
        ink_color_stats=dict(target_bank.ink_color_stats),
        license=comb_lic,
        commercial_safe=comb_safe,
        source_attributions=comb_attrs,
        harvest_stats=new_stats,
    )
    report = {
        "target_bank_id": target_bank.bank_id,
        "filled_bank_id": filled.bank_id,
        "license_policy": eff_policy,
        "inherited_license": comb_lic,
        "commercial_safe": comb_safe,
        "chars_before": target_bank.char_count,
        "chars_after": filled.char_count,
        "chars_filled": len(backfill_log),
        "glyphs_added": sum(v["added"] for v in backfill_log.values()),
        "donors_used": sorted(used_donor_banks.keys()),
        "donors_skipped_license": skipped_donors,
        "harvested_diacritic_marks": {
            f"U+{ord(m):04X}": len(v) for m, v in sorted(harvested_diacritics.items())
        },
        "method_counts": dict(method_counts),
        "still_missing": still_missing,
        "details": backfill_log,
    }
    return filled, report


def render_similarity_and_blend_sheet(
    banks: Sequence[AllographBank],
    sim_matrix: dict[str, Any],
    rendered_samples: Sequence[tuple[str, IsolatedLine]],
    *,
    title: str = "Paleographic Scribe Similarity & Cross-Author Living Font Blend",
) -> np.ndarray:
    """Render a clean visual diagnostic sheet with similarity heatmap + comparative Living Font lines."""
    W = 1440
    n = len(banks)
    ids = list(sim_matrix.get("bank_ids") or [b.bank_id for b in banks])
    mat = sim_matrix.get("matrix") or [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    # Top panel: similarity heatmap (left) + most similar/divergent pairs summary (right)
    cell_sz = max(56, min(88, 340 // max(1, n)))
    top_h = max(320, 110 + n * cell_sz + 30)
    line_row_h = 84
    bot_h = max(140, 56 + len(rendered_samples) * line_row_h + 24)
    H = 54 + top_h + bot_h

    canvas = np.full((H, W, 3), (244, 241, 234), dtype=np.uint8)
    # Header banner
    cv2.rectangle(canvas, (0, 0), (W, 52), (24, 28, 36), -1)
    cv2.putText(canvas, title[:105], (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (242, 244, 248), 2, cv2.LINE_AA)

    # Left: Pairwise similarity heatmap
    hm_x0 = 240
    hm_y0 = 112
    cv2.putText(canvas, "Pairwise Scribe Letterform Similarity (0.0 - 1.0)", (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (38, 42, 52), 1, cv2.LINE_AA)
    for i in range(n):
        short_lbl = ids[i][:24]
        cv2.putText(canvas, short_lbl, (20, hm_y0 + i * cell_sz + cell_sz // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (35, 38, 46), 1, cv2.LINE_AA)
        cv2.putText(canvas, ids[i][:10], (hm_x0 + i * cell_sz + 4, hm_y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (35, 38, 46), 1, cv2.LINE_AA)
        for j in range(n):
            val = float(mat[i][j])
            # Warm teal/green for high similarity, pale amber/coral for divergent styles
            t = max(0.0, min(1.0, (val - 0.30) / 0.70))
            b_c = int(round(90 + 95 * t))
            g_c = int(round(125 + 95 * t))
            r_c = int(round(220 - 140 * t))
            x0 = hm_x0 + j * cell_sz
            y0 = hm_y0 + i * cell_sz
            cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + cell_sz - 2, y0 + cell_sz - 2), (b_c, g_c, r_c), -1)
            cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + cell_sz - 2, y0 + cell_sz - 2), (180, 178, 172), 1)
            txt_col = (20, 24, 30) if t < 0.75 else (250, 250, 252)
            cv2.putText(canvas, f"{val:.2f}", (x0 + cell_sz // 2 - 18, y0 + cell_sz // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 1, cv2.LINE_AA)

    # Right: Most Similar & Most Divergent letter highlights from the most distinct pair
    rx0 = max(720, hm_x0 + n * cell_sz + 40)
    pairs = sim_matrix.get("pairs_by_similarity") or []
    if pairs:
        div_pair = pairs[-1]
        cv2.putText(
            canvas,
            f"Most Divergent Pair: {div_pair['bank_a'][:18]} vs {div_pair['bank_b'][:18]} (sim={div_pair['overall_similarity']:.2f})",
            (rx0, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (38, 42, 52),
            1,
            cv2.LINE_AA,
        )
        y_info = 114
        cv2.putText(canvas, "Most Similar Letters:", (rx0, y_info), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 110, 65), 1, cv2.LINE_AA)
        y_info += 24
        for item in (div_pair.get("most_similar_chars") or [])[:5]:
            cv2.putText(
                canvas,
                f"  {item['label'][:24]:24s}  sim={item['similarity']:.2f} (cos={item['shape_cosine']:.2f})",
                (rx0, y_info),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (42, 46, 54),
                1,
                cv2.LINE_AA,
            )
            y_info += 22
        y_info += 12
        cv2.putText(canvas, "Most Divergent Letters (strongest style shift):", (rx0, y_info), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 62, 165), 1, cv2.LINE_AA)
        y_info += 24
        for item in (div_pair.get("most_divergent_chars") or [])[:5]:
            cv2.putText(
                canvas,
                f"  {item['label'][:24]:24s}  sim={item['similarity']:.2f} (cos={item['shape_cosine']:.2f})",
                (rx0, y_info),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (42, 46, 54),
                1,
                cv2.LINE_AA,
            )
            y_info += 22

    # Bottom panel: side-by-side rendered lines (originals vs similar / chimera / diverse blends)
    by0 = 54 + top_h
    cv2.line(canvas, (18, by0 - 8), (W - 18, by0 - 8), (195, 190, 180), 2)
    cv2.putText(canvas, "Original Scribes vs. Cross-Author Blended Living Font Styles", (24, by0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (32, 36, 44), 1, cv2.LINE_AA)

    y_row = by0 + 44
    for label, iso in rendered_samples:
        cv2.rectangle(canvas, (20, y_row), (W - 20, y_row + line_row_h - 8), (250, 248, 242), -1)
        cv2.rectangle(canvas, (20, y_row), (W - 20, y_row + line_row_h - 8), (210, 205, 196), 1)
        cv2.putText(canvas, label[:34], (30, y_row + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 44, 54), 1, cv2.LINE_AA)
        img = iso.image_bgr
        ih, iw = img.shape[:2]
        avail_w = W - 360
        avail_h = line_row_h - 18
        sc = min(1.0, min(avail_w / float(max(1, iw)), avail_h / float(max(1, ih))))
        nw = max(4, int(round(iw * sc)))
        nh = max(4, int(round(ih * sc)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
        px = 330
        py = y_row + max(4, (line_row_h - 8 - nh) // 2)
        canvas[py : py + nh, px : px + nw] = resized
        y_row += line_row_h

    return canvas

