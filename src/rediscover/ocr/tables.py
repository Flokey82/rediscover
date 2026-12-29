"""2D Archival Table Reconstructor & Historical Currency Checksum Verification.

Reconstructs structured tables (JSON with pixel bboxes, CSV, Markdown) from 2D
OCR/HTR line and word polygons — handling both explicitly ruled ledgers and
unruled / dotted-leader early modern account books, cargo manifests, and fine
registers (e.g., 18th-c. Prize Papers sales statements, Bavarian Wendelbücher).

Scientific rigor & zero-contamination invariant:
  - Layer 1 (`reconstruct_archival_table`) is purely geometric and diplomatic:
    it preserves exact transcribed cell text and pixel bboxes without LLM
    rewriting or silent digit correction.
  - Deterministic arithmetic verification (`verify_ledger_totals`) sums parsed
    currency columns in historical bases (livres/sous/deniers 20/12, Dutch
    gulden/stuivers/penningen 20/16, South German fl/kr/pf 60/4, or decimal) and
    flags any discrepancy against a spanning curly-brace or Summa/Total row so
    human reviewers or Layer 2 inspection know exactly which cells to check.
"""

from __future__ import annotations

import csv
import io
import re
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Currency systems & historical accounting parser
# ---------------------------------------------------------------------------

CURRENCY_SYSTEMS: dict[str, dict[str, Any]] = {
    "lsd": {
        "name": "Livres / Sous / Deniers (£ / s / d)",
        "major_unit": "lt",
        "minor_unit": "s",
        "sub_unit": "d",
        "major_to_minor": 20,
        "minor_to_sub": 12,
    },
    "dutch_fl": {
        "name": "Gulden / Stuivers / Penningen",
        "major_unit": "fl",
        "minor_unit": "st",
        "sub_unit": "p",
        "major_to_minor": 20,
        "minor_to_sub": 16,
    },
    "bavarian_fl": {
        "name": "Gulden / Kreuzer / Pfennig",
        "major_unit": "fl",
        "minor_unit": "kr",
        "sub_unit": "pf",
        "major_to_minor": 60,
        "minor_to_sub": 4,
    },
    "decimal": {
        "name": "Decimal (100)",
        "major_unit": "",
        "minor_unit": "c",
        "sub_unit": "",
        "major_to_minor": 100,
        "minor_to_sub": 1,
    },
}

# Dotted / dashed / comma leader separator inside merged ledger lines
_LEADER_RE = re.compile(
    r"(?P<left>.+?)\s*(?:(?:\.|,|·|•|_|-|…)\s*){4,}\s*(?P<right>\S.*)$"
)

# Historical invoice / ledger line with dot/space/ditto/currency leader before trailing amount
_INVOICE_TAIL_RE = re.compile(
    r"^(?P<left>.{5,}?)(?:\s{2,}(?:[.,·•_…\-'\"]+\s*)*|\s*(?:[.,·•_…\-]{2,}\s*)+)"
    r"(?P<right>(?:(?:pr|fl|lt|lb|[\"'`f£#/])\s*){0,2}\d[\d.,/\s\-'\"]{0,14})$",
    re.IGNORECASE,
)

# Simple trailing numeric quantity / amount for post-gutter bridged row recovery
_TRAILING_NUM_RE = re.compile(
    r"^(?P<left>.{4,}?)(?:\s{2,}|\s*[-.,]{2,}\s*|\s+)(?P<right>(?:[\"'`f£fl#]\s*)?\d[\d.,/\-]*\.?)$"
)

# Guard against splitting dates like "June 25. 1746." or "7br: 18. 1746."
_DATE_TAIL_RE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|7br|8br|9br|10br|anno|year)\w*[.,:\s]+\d{1,2}[.,:\s]+\d{4}\.?$",
    re.IGNORECASE,
)

# Keywords indicating a declared summary / total row
_TOTAL_ROW_RE = re.compile(
    r"\b(?:summa|summ[ae]|total|totaux|somme|montant|zusammen|zusam[m]?en|sa\.?|latus|transport|übertrag)\b",
    re.IGNORECASE,
)

# Currency suffixes / markers commonly written or misread by HTR near amounts
_CURRENCY_UNIT_RE = re.compile(
    r"(?:£|₶|livres?|lt\.?|lb\.?|tt|#|fl\.?|gulden|kr\.?|x[r]?\.?|pf\.?|dn\.?|d\.?|s\.?|sols?|sous?|st\.?|p\.?|/|\|)",
    re.IGNORECASE,
)


@dataclass
class HistoricalAmount:
    raw: str
    major: int
    minor: int = 0
    sub: int = 0
    system: str = "lsd"
    subunits_total: int = 0
    parse_confidence: float = 1.0

    def format(self) -> str:
        spec = CURRENCY_SYSTEMS.get(self.system, CURRENCY_SYSTEMS["lsd"])
        u1, u2, u3 = spec["major_unit"], spec["minor_unit"], spec["sub_unit"]
        if self.system == "decimal":
            return f"{self.major}.{self.minor:02d}"
        parts = [f"{self.major}{(' ' + u1) if u1 else ''}"]
        if self.minor or self.sub:
            parts.append(f"{self.minor}{u2}")
        if self.sub and u3:
            parts.append(f"{self.sub}{u3}")
        return " ".join(parts)


@dataclass
class TableCell:
    row_idx: int
    col_idx: int
    text: str
    bbox: list[int] | None = None
    confidence: float = 1.0
    role: str = "body"  # header | item | amount | total | marginal


@dataclass
class TableRow:
    row_idx: int
    cells: list[str]
    cell_bboxes: list[list[int] | None] = field(default_factory=list)
    cell_confidences: list[float] = field(default_factory=list)
    y_center: float = 0.0
    role: str = "item"  # header | item | subtotal | total


@dataclass
class SpanningTotal:
    text: str
    bbox: list[int] | None = None
    confidence: float = 1.0
    row_span: tuple[int, int] | None = None
    brace_bbox: list[int] | None = None
    parsed_amount: dict[str, Any] | None = None


@dataclass
class ArchivalTableResult:
    is_table: bool
    n_cols: int = 0
    n_rows: int = 0
    detection_mode: str = "none"  # ruled | gutter | leader | hybrid | none
    column_xs_norm: list[float] = field(default_factory=list)
    headers: list[str] = field(default_factory=list)
    header_lines: list[dict[str, Any]] = field(default_factory=list)
    rows: list[TableRow] = field(default_factory=list)
    summary_totals: list[SpanningTotal] = field(default_factory=list)
    braces_detected: list[dict[str, Any]] = field(default_factory=list)
    checksum: dict[str, Any] | None = None
    markdown: str = ""
    csv_text: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def subunits_from_parts(major: int, minor: int, sub: int, system: str = "lsd") -> int:
    spec = CURRENCY_SYSTEMS.get(system, CURRENCY_SYSTEMS["lsd"])
    m2m = int(spec["major_to_minor"])
    m2s = int(spec["minor_to_sub"])
    return (int(major) * m2m + int(minor)) * m2s + int(sub)


def parts_from_subunits(total_sub: int, system: str = "lsd") -> tuple[int, int, int]:
    spec = CURRENCY_SYSTEMS.get(system, CURRENCY_SYSTEMS["lsd"])
    m2m = int(spec["major_to_minor"])
    m2s = int(spec["minor_to_sub"])
    sign = -1 if total_sub < 0 else 1
    rem = abs(int(total_sub))
    sub = rem % m2s
    rem //= m2s
    minor = rem % m2m
    major = rem // m2m
    return (sign * major, minor, sub)


def format_subunits(total_sub: int, system: str = "lsd") -> str:
    sign = "-" if total_sub < 0 else ""
    major, minor, sub = parts_from_subunits(abs(total_sub), system=system)
    amt = HistoricalAmount(
        raw="",
        major=major,
        minor=minor,
        sub=sub,
        system=system,
        subunits_total=abs(total_sub),
    )
    return f"{sign}{amt.format()}"


def infer_currency_system(texts: list[str]) -> str:
    """Heuristically choose the best historical currency base from cell text."""
    joined = " ".join(texts).lower()
    if any(tok in joined for tok in ("kr", "xr", "kreuzer", "pfennig", "pf.")):
        return "bavarian_fl"
    if any(tok in joined for tok in ("stuiv", "penning", "guld", "st.")):
        return "dutch_fl"
    # Check if any 2nd numeric field exceeds 19 (strongly indicates base-60 kr or decimal)
    max_second = 0
    for t in texts:
        nums = [int(m) for m in re.findall(r"\d+", t)]
        if len(nums) >= 2 and nums[1] < 100:
            max_second = max(max_second, nums[1])
    if 20 <= max_second <= 59:
        return "bavarian_fl"
    return "lsd"


def parse_historical_amount(
    text: str,
    *,
    system: str = "lsd",
) -> HistoricalAmount | None:
    """Parse an archival accounting cell into (major, minor, sub) units.

    Handles common early modern ledger formats:
      - ``67625`` / ``67625 lt`` / ``67625#``
      - ``1397 ,, 10`` / ``548..5..``
      - ``887 ,, 16 9`` / ``7584 17 4`` / ``2650 ,, 12 ,, 10``
      - ``154594 lt 1 / 8 d`` / ``£12 5s 6d`` / ``14 fl 30 kr 2 pf``
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    # Reject item/shelfmark/folio index prefixes (`No 41`, `N: 4`, `CP2`, `fol. 12`)
    if re.match(r"^(?:n[o°º.: ]+\d|cp\s*\d|fol\.?\s*\d|art\.?\s*\d)", raw, re.IGNORECASE):
        return None

    spec = CURRENCY_SYSTEMS.get(system, CURRENCY_SYSTEMS["lsd"])
    m2m = int(spec["major_to_minor"])
    m2s = int(spec["minor_to_sub"])

    # Normalize spacer runs (``,,``, ``..``, ``/``, currency tags) into single spaces
    cleaned = _CURRENCY_UNIT_RE.sub(" ", raw)
    cleaned = re.sub(r"[.,;:_'\"`~\\-]+", " ", cleaned)
    # Reject cells that are mostly alphabetical prose (e.g., commodity names with qty)
    letters = sum(ch.isalpha() for ch in cleaned)
    digits = sum(ch.isdigit() for ch in cleaned)
    if digits == 0 or letters > max(2, digits):
        return None

    groups = re.findall(r"\d+", cleaned)
    if not groups or len(groups) > 4:
        return None

    # Handle thousand-separator grouping when 4 groups appear (e.g., "154 594 1 8")
    if len(groups) == 4 and len(groups[1]) == 3:
        groups = [groups[0] + groups[1], groups[2], groups[3]]
    elif len(groups) > 3:
        return None

    nums = [int(g) for g in groups]
    major = nums[0]
    minor = nums[1] if len(nums) >= 2 else 0
    sub = nums[2] if len(nums) >= 3 else 0

    conf = 1.0
    if minor >= m2m:
        # Often indicates an HTR misread digit or glued thousand group (e.g. "154 594")
        if len(nums) == 2 and len(groups[1]) == 3 and minor >= 100:
            major = int(groups[0] + groups[1])
            minor = 0
            conf = 0.85
        else:
            conf = 0.35
    if m2s > 1 and sub >= m2s:
        conf = min(conf, 0.35)

    total_sub = subunits_from_parts(major, minor, sub, system=system)
    return HistoricalAmount(
        raw=raw,
        major=major,
        minor=minor,
        sub=sub,
        system=system,
        subunits_total=total_sub,
        parse_confidence=conf,
    )


# ---------------------------------------------------------------------------
# Image-level spanning curly-brace detector (`}`)
# ---------------------------------------------------------------------------

def detect_spanning_braces(
    bgr: np.ndarray,
    *,
    min_height_frac: float = 0.18,
    max_width_frac: float = 0.08,
    min_vertical_fill: float = 0.45,
) -> list[dict[str, Any]]:
    """Detect tall hand-drawn curly braces (`}`) or spanning brackets on ledger pages.

    Distinguishes decorative curly braces (often wavy/serrated strokes with a
    middle cusp spanning 20%–90% of page height in the right half of an account
    sheet) from normal text lines and page margins.
    """
    if bgr is None or bgr.ndim < 2:
        return []
    import cv2

    h, w = bgr.shape[:2]
    if h < 160 or w < 160:
        return []

    sw = min(w, 600)
    sh = max(120, int(round(sw * h / float(w))))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = small[:, :, 2] if small.ndim == 3 else small

    # Adaptive local background normalization (keeps wavy/thin brace ink intact)
    bg = cv2.medianBlur(gray, 25)
    diff = cv2.subtract(bg, gray)
    dark = (diff > 22).astype(np.uint8) * 255

    # Gently bridge 1-2px vertical pen skips inside a wavy curly brace
    k_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k_bridge)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    sx = float(w) / float(sw)
    sy = float(h) / float(sh)

    braces: list[dict[str, Any]] = []
    for lbl in range(1, n_labels):
        cx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        cy0 = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        h_frac = ch / float(sh)
        w_frac = cw / float(sw)

        if h_frac < min_height_frac or w_frac > max_width_frac or cw < 3:
            continue
        # Spanning curly braces summing ledger rows sit in the right half of the page
        # (never at x < 0.48, which catches left-side book binding spines on bound booklets,
        # nor past 0.94, which catches right paper edges against dark archival backdrops).
        x_center_norm = (cx0 + 0.5 * cw) / float(sw)
        if x_center_norm < 0.48 or x_center_norm > 0.94:
            continue

        # Check continuous vertical row coverage inside the component bbox
        comp_mask = (labels[cy0 : cy0 + ch, cx0 : cx0 + cw] == lbl)
        row_has_ink = comp_mask.any(axis=1)
        v_fill = float(row_has_ink.mean()) if ch > 0 else 0.0
        if v_fill < min_vertical_fill:
            continue

        # Measure horizontal thickness per row — braces are thin strokes, not solid black bars
        row_widths = comp_mask.sum(axis=1)
        med_stroke_w = float(np.median(row_widths[row_has_ink])) if row_has_ink.any() else 0.0
        if med_stroke_w > max(12.0, 0.025 * sw):
            continue

        braces.append(
            {
                "bbox": [
                    int(round(cx0 * sx)),
                    int(round(cy0 * sy)),
                    int(round((cx0 + cw) * sx)),
                    int(round((cy0 + ch) * sy)),
                ],
                "x_center_norm": round(x_center_norm, 4),
                "y_start_norm": round(cy0 / float(sh), 4),
                "y_end_norm": round((cy0 + ch) / float(sh), 4),
                "height_frac": round(h_frac, 4),
                "vertical_fill": round(v_fill, 4),
            }
        )

    braces.sort(key=lambda b: b["height_frac"], reverse=True)
    return braces


def detect_facing_page_spine_bleed(
    bgr: np.ndarray | None,
    norm_lines: list[dict[str, Any]],
    *,
    page_w: int,
) -> dict[str, Any] | None:
    """Detect an open-booklet facing-page sliver (left or right) separated by a binding spine crease.

    When bound archival booklets (e.g. TNA HCA Prize Papers interrogations and invoices) are
    photographed flat one page at a time, 12%–25% of the adjacent facing page commonly bleeds
    across the outer edge (`x=0` on recto pages, or `x=W` on verso pages). Stripping fragments
    on the bleed side of the spine prevents:
      1. 1-column prose pages from looking like 2-column tables, and
      2. genuine invoices/cargo manifests from polluting Column 1 with facing-page scraps.
    """
    if bgr is None or bgr.ndim < 2 or page_w <= 0 or len(norm_lines) < 4:
        return None
    import cv2

    h, w = bgr.shape[:2]
    if h < 200 or w < 200:
        return None

    sw = min(w, 600)
    sh = max(120, int(round(sw * h / float(w))))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    # Inspect vertical middle 65% (avoids top archive ruler and bottom scan mat)
    y0, y1 = int(0.20 * sh), int(0.85 * sh)
    crop = gray[y0:y1, :].astype(np.float32)
    main_med = float(np.median(crop[:, int(0.35 * sw) : int(0.65 * sw)]))
    if main_med < 80.0:
        return None

    col_med = np.median(crop, axis=0)
    k = max(11, int(0.05 * sw) | 1)
    bg = cv2.blur(col_med.reshape(1, -1), (k, 1)).ravel()
    dip = bg - col_med

    def _check_side(side: str) -> dict[str, Any] | None:
        if side == "left":
            edge_med = float(np.median(crop[:, int(0.01 * sw) : int(0.10 * sw)]))
            x_lo, x_hi = int(0.11 * sw), int(0.27 * sw)
        else:
            edge_med = float(np.median(crop[:, int(0.90 * sw) : int(0.99 * sw)]))
            x_lo, x_hi = int(0.73 * sw), int(0.89 * sw)

        # Facing page paper MUST extend to the clipped outer border (not black velvet mat)
        if edge_med < 0.55 * main_med:
            return None

        search = dip[x_lo:x_hi]
        if search.size == 0:
            return None
        best_i = int(np.argmax(search))
        best_dip = float(search[best_i])
        spine_x = x_lo + best_i
        if best_dip < 6.5:
            return None

        # Verify continuous vertical dark crease across >= 60% of the page body
        strip_min = crop[:, max(0, spine_x - 2) : min(sw, spine_x + 3)].min(axis=1)
        left_ref = np.median(crop[:, max(0, spine_x - 18) : max(1, spine_x - 5)], axis=1)
        right_ref = np.median(crop[:, min(sw - 1, spine_x + 5) : min(sw, spine_x + 18)], axis=1)
        local_ref = 0.5 * (left_ref + right_ref)
        dark_frac = float(((local_ref - strip_min) > 14.0).mean())
        if dark_frac < 0.60:
            return None

        spine_norm = spine_x / float(sw)
        spine_px = spine_norm * float(page_w)
        tol_px = 0.015 * float(page_w)

        # Zero-crossing invariant: text on the facing page does NOT bridge across the binding spine
        crossing = sum(
            1 for f in norm_lines if f["x0"] < (spine_px - tol_px) and f["x1"] > (spine_px + tol_px)
        )
        if crossing / float(len(norm_lines)) > 0.10:
            return None

        if side == "left":
            bleed_cnt = sum(1 for f in norm_lines if f["cx"] < spine_px)
            main_cnt = len(norm_lines) - bleed_cnt
        else:
            bleed_cnt = sum(1 for f in norm_lines if f["cx"] > spine_px)
            main_cnt = len(norm_lines) - bleed_cnt

        if bleed_cnt == 0 or main_cnt < 4:
            return None

        return {
            "side": side,
            "spine_x_norm": round(spine_norm, 4),
            "dip": round(best_dip, 1),
            "dark_frac": round(dark_frac, 3),
            "bleed_lines": bleed_cnt,
        }

    # Prefer whichever side has the clearer spine crease
    cands = [c for c in (_check_side("left"), _check_side("right")) if c is not None]
    if not cands:
        return None
    cands.sort(key=lambda c: (c["dark_frac"], c["dip"]), reverse=True)
    return cands[0]


# ---------------------------------------------------------------------------
# Geometric fragment normalization, dotted-leader splitting & column inference
# ---------------------------------------------------------------------------

def _normalize_line_entry(ln: Any) -> dict[str, Any] | None:
    """Accept either a dict line record or an OcrLine dataclass."""
    if isinstance(ln, dict):
        text = str(ln.get("text") or "").strip()
        bbox = ln.get("bbox")
        conf = float(ln.get("confidence", ln.get("conf", 1.0)) or 1.0)
        words = ln.get("words") or []
    else:
        text = str(getattr(ln, "text", "") or "").strip()
        bbox = getattr(ln, "bbox", None)
        conf = float(getattr(ln, "confidence", 1.0) or 1.0)
        words = [
            {
                "text": str(getattr(w, "text", "")),
                "bbox": getattr(w, "bbox", None),
                "confidence": float(getattr(w, "confidence", 1.0) or 1.0),
            }
            for w in (getattr(ln, "words", None) or [])
        ]

    if not text or not bbox or len(bbox) != 4:
        return None
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return None
    return {
        "text": text,
        "bbox": [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))],
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "w": x1 - x0,
        "h": y1 - y0,
        "cx": 0.5 * (x0 + x1),
        "cy": 0.5 * (y0 + y1),
        "confidence": conf,
        "words": words,
    }


def _strip_leader_dots(text: str) -> str:
    """Trim trailing or leading decorative dot/comma leader runs from a cell."""
    t = re.sub(r"\s*(?:[.,·•_…\-]\s*){4,}$", "", text).strip()
    t = re.sub(r"^(?:[.,·•_…\-]\s*){4,}\s*", "", t).strip()
    return t


def _is_date_or_year_tail(full_text: str, right_text: str) -> bool:
    """Return True when a trailing number looks like a calendar year/date rather than a price/qty."""
    if _DATE_TAIL_RE.search(full_text.strip()):
        return True
    toks = re.findall(r"\d+", right_text)
    if len(toks) == 1 and len(toks[0]) == 4 and 1400 <= int(toks[0]) <= 1999:
        # Plain 4-digit year with no currency symbol
        if not re.search(r"[f£fl#\"']", right_text, re.IGNORECASE):
            return True
    return False


def split_bridged_ledger_line(
    frag: dict[str, Any],
    *,
    page_w: int,
    med_h: float,
    rule_px: list[float] | None = None,
    allow_invoice_tail_split: bool = False,
) -> list[dict[str, Any]]:
    """Split a single wide OCR line into column fragments when BLLA bridged a gutter or dot leader."""
    text = frag["text"]
    x0, y0, x1, y1 = frag["x0"], frag["y0"], frag["x1"], frag["y1"]
    words = frag.get("words") or []

    # Case A: Word-level bboxes available -> split on explicit rules OR wide inter-word gap
    valid_words = []
    for wd in words:
        wt = str(wd.get("text") or "").strip()
        wb = wd.get("bbox")
        if wt and wb and len(wb) == 4 and float(wb[2]) > float(wb[0]):
            valid_words.append(
                {
                    "text": wt,
                    "x0": float(wb[0]),
                    "y0": float(wb[1]),
                    "x1": float(wb[2]),
                    "y1": float(wb[3]),
                    "cx": 0.5 * (float(wb[0]) + float(wb[2])),
                    "conf": float(wd.get("confidence", frag["confidence"]) or frag["confidence"]),
                }
            )

    if len(valid_words) >= 2:
        valid_words.sort(key=lambda w: w["x0"])
        gap_thresh = max(3.2 * med_h, 0.085 * float(page_w))
        groups: list[list[dict[str, Any]]] = [[valid_words[0]]]
        for wd in valid_words[1:]:
            prev = groups[-1][-1]
            # Ignore pure dot-leader pseudo-words when checking splits
            is_dot_tok = bool(re.fullmatch(r"[.,·•_…\-]{2,}", wd["text"]))
            prev_is_dot = bool(re.fullmatch(r"[.,·•_…\-]{2,}", prev["text"]))
            crossed_rule = bool(
                rule_px and any(prev["cx"] < rx < wd["cx"] for rx in rule_px)
            )
            wide_gap = (wd["x0"] - prev["x1"]) >= gap_thresh
            if is_dot_tok:
                # Start a break sentinel without keeping the dot run
                if groups[-1]:
                    groups.append([])
                continue
            if not groups[-1] or prev_is_dot or crossed_rule or wide_gap:
                if groups[-1]:
                    groups.append([wd])
                else:
                    groups[-1].append(wd)
            else:
                groups[-1].append(wd)

        clean_groups = [g for g in groups if g]
        if len(clean_groups) >= 2:
            out: list[dict[str, Any]] = []
            for g in clean_groups:
                gx0 = min(w["x0"] for w in g)
                gy0 = min(w["y0"] for w in g)
                gx1 = max(w["x1"] for w in g)
                gy1 = max(w["y1"] for w in g)
                gtxt = _strip_leader_dots(" ".join(w["text"] for w in g))
                if not gtxt:
                    continue
                out.append(
                    {
                        "text": gtxt,
                        "bbox": [int(round(gx0)), int(round(gy0)), int(round(gx1)), int(round(gy1))],
                        "x0": gx0,
                        "y0": gy0,
                        "x1": gx1,
                        "y1": gy1,
                        "w": gx1 - gx0,
                        "h": gy1 - gy0,
                        "cx": 0.5 * (gx0 + gx1),
                        "cy": 0.5 * (gy0 + gy1),
                        "confidence": float(statistics.mean(w["conf"] for w in g)),
                        "words": [],
                        "split_source": "word_gap",
                    }
                )
            if out:
                return out

    # Case B: Text contains a dotted/dashed leader run inside a wide line without word bboxes
    m = _LEADER_RE.match(text)
    if m and (frag["w"] >= 0.42 * float(page_w)):
        left_txt = _strip_leader_dots(m.group("left"))
        right_txt = _strip_leader_dots(m.group("right"))
        if left_txt and right_txt:
            total_chars = max(1, len(text))
            left_end = x0 + frag["w"] * min(0.55, max(0.18, len(left_txt) / float(total_chars)))
            right_start = x1 - frag["w"] * min(0.35, max(0.10, len(right_txt) / float(total_chars)))
            if right_start <= left_end:
                mid = 0.5 * (x0 + x1)
                left_end = mid - 4.0
                right_start = mid + 4.0
            return [
                {
                    "text": left_txt,
                    "bbox": [int(round(x0)), int(round(y0)), int(round(left_end)), int(round(y1))],
                    "x0": x0,
                    "y0": y0,
                    "x1": left_end,
                    "y1": y1,
                    "w": left_end - x0,
                    "h": y1 - y0,
                    "cx": 0.5 * (x0 + left_end),
                    "cy": frag["cy"],
                    "confidence": frag["confidence"],
                    "words": [],
                    "split_source": "dotted_leader",
                },
                {
                    "text": right_txt,
                    "bbox": [int(round(right_start)), int(round(y0)), int(round(x1)), int(round(y1))],
                    "x0": right_start,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "w": x1 - right_start,
                    "h": y1 - y0,
                    "cx": 0.5 * (right_start + x1),
                    "cy": frag["cy"],
                    "confidence": frag["confidence"],
                    "words": [],
                    "split_source": "dotted_leader",
                },
            ]

    # Case C: Historical invoice line with dot/ditto/space leader before a trailing amount/qty
    # (enabled only when the page shows repeated invoice-leader rows, preventing prose false splits)
    if allow_invoice_tail_split and (frag["w"] >= 0.34 * float(page_w)):
        m2 = _INVOICE_TAIL_RE.match(text.strip())
        if m2:
            left_txt = _strip_leader_dots(m2.group("left"))
            right_txt = _strip_leader_dots(m2.group("right"))
            if (
                left_txt
                and right_txt
                and not _is_date_or_year_tail(text, right_txt)
                and _is_numeric_cell(right_txt)
            ):
                # Place right price cleanly at the right end of the line and leave a real leader
                # whitespace gap (~4% of page_w) between the item description and the amount so
                # X-occupancy gutter inference sees a clear column valley.
                right_w = min(0.22 * frag["w"], max(0.06 * float(page_w), frag["w"] * (len(right_txt) / float(max(1, len(text))))))
                right_start = max(x0 + 0.52 * frag["w"], x1 - right_w)
                gap_px = max(0.035 * float(page_w), 24.0)
                left_end = max(x0 + 10.0, min(right_start - gap_px, x0 + 0.72 * frag["w"]))
                if left_end >= right_start - 10.0:
                    mid = 0.5 * (x0 + x1)
                    left_end = max(x0 + 10.0, mid - 0.015 * float(page_w))
                    right_start = min(x1 - 6.0, mid + 0.015 * float(page_w))
                return [
                    {
                        "text": left_txt,
                        "bbox": [int(round(x0)), int(round(y0)), int(round(left_end)), int(round(y1))],
                        "x0": x0,
                        "y0": y0,
                        "x1": left_end,
                        "y1": y1,
                        "w": left_end - x0,
                        "h": y1 - y0,
                        "cx": 0.5 * (x0 + left_end),
                        "cy": frag["cy"],
                        "confidence": frag["confidence"],
                        "words": [],
                        "split_source": "invoice_tail",
                    },
                    {
                        "text": right_txt,
                        "bbox": [int(round(right_start)), int(round(y0)), int(round(x1)), int(round(y1))],
                        "x0": right_start,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "w": x1 - right_start,
                        "h": y1 - y0,
                        "cx": 0.5 * (right_start + x1),
                        "cy": frag["cy"],
                        "confidence": frag["confidence"],
                        "words": [],
                        "split_source": "invoice_tail",
                    },
                ]

    # Otherwise keep single fragment (with leader dots cleanly trimmed)
    cleaned = _strip_leader_dots(text)
    if cleaned != text and cleaned:
        frag = {**frag, "text": cleaned}
    return [frag]


def infer_column_gutters(
    fragments: list[dict[str, Any]],
    *,
    page_w: int,
    rule_xs_norm: list[float] | None = None,
    n_bins: int = 200,
) -> tuple[list[float], str]:
    """Infer normalized X-coordinate column splits from vertical rules and/or X-occupancy valleys."""
    rules = sorted(
        float(r) for r in (rule_xs_norm or []) if 0.05 < float(r) < 0.95
    )

    if len(fragments) < 4 or page_w <= 0:
        return (rules, "ruled" if rules else "none")

    # Build horizontal ink-interval occupancy histogram over normalized [0, 1].
    # Measure actual text-block width (`content_w`) rather than raw scan width (`page_w`) so
    # black photography borders or stripped left facing-page margins cannot distort the cutoff:
    # full-width prose/attestation lines (>= 0.68 * content_w) are excluded so they cannot bridge
    # and hide the real whitespace gutter between items & amounts.
    xs0 = sorted(f["x0"] for f in fragments)
    xs1 = sorted(f["x1"] for f in fragments)
    p05_x0 = xs0[max(0, int(0.05 * len(xs0)))]
    p95_x1 = xs1[min(len(xs1) - 1, int(0.95 * len(xs1)))]
    content_w = max(0.35 * float(page_w), p95_x1 - p05_x0)

    narrow = [f for f in fragments if f["w"] < 0.68 * content_w]
    if len(narrow) < 6:
        narrow = [f for f in fragments if f["w"] < 0.85 * content_w]

    hist = np.zeros(n_bins, dtype=np.float32)
    for f in narrow:
        b0 = max(0, min(n_bins - 1, int(np.floor((f["x0"] / float(page_w)) * n_bins))))
        b1 = max(b0 + 1, min(n_bins, int(np.ceil((f["x1"] / float(page_w)) * n_bins))))
        hist[b0:b1] += 1.0

    peak = float(hist.max()) if hist.size else 0.0
    if peak < 3.0:
        return (rules, "ruled" if rules else "none")

    # Find contiguous low-occupancy valleys separating real populated columns
    low_thresh = max(1.0, 0.16 * peak)
    valley_mask = hist <= low_thresh

    gutters: list[float] = []
    i = int(0.08 * n_bins)
    end_limit = int(0.94 * n_bins)
    while i < end_limit:
        if valley_mask[i]:
            j = i
            while j < end_limit and valley_mask[j]:
                j += 1
            # Require at least 2% page width gutter AND real column peaks on both sides
            left_peak = float(hist[:i].max()) if i > 0 else 0.0
            right_peak = float(hist[j:].max()) if j < n_bins else 0.0
            valley_width_norm = (j - i) / float(n_bins)
            if valley_width_norm >= 0.02 and left_peak >= 2.0 and right_peak >= 1.0:
                # Pick center of the valley
                gx = 0.5 * (i + j) / float(n_bins)
                gutters.append(round(gx, 4))
            i = j
        else:
            i += 1

    # Merge explicit vertical rules with inferred whitespace gutters (deduplicating within 4%)
    merged = list(rules)
    for g in gutters:
        if not any(abs(g - r) < 0.045 for r in merged):
            merged.append(g)
    merged.sort()

    if rules and len(merged) > len(rules):
        mode = "hybrid"
    elif rules:
        mode = "ruled"
    elif gutters:
        mode = "gutter"
    else:
        mode = "none"
    return (merged, mode)


# ---------------------------------------------------------------------------
# Main entry point: 2D Archival Table Reconstructor + Currency Checksum
# ---------------------------------------------------------------------------

def _is_numeric_cell(text: str) -> bool:
    t = str(text or "").strip()
    if not t:
        return False
    return parse_historical_amount(t, system="lsd") is not None


def verify_ledger_totals(
    rows: list[TableRow],
    summary_totals: list[SpanningTotal],
    *,
    currency_system: str = "auto",
) -> dict[str, Any] | None:
    """Detect the primary amount column, sum all item rows, and cross-check any declared total."""
    if not rows:
        return None
    n_cols = len(rows[0].cells)
    if n_cols < 2:
        return None

    # Identify the rightmost column with high numeric density (>= 50% of item rows)
    item_rows = [r for r in rows if r.role == "item"]
    if len(item_rows) < 2:
        return None

    amount_col: int | None = None
    # Never treat Col 0 as monetary amount column (Col 0 holds dates/item numbers/margin refs like `No 1`)
    for ci in range(n_cols - 1, 0, -1):
        col_vals = [r.cells[ci] for r in item_rows if r.cells[ci].strip()]
        if len(col_vals) < 2:
            continue
        num_hits = sum(1 for v in col_vals if _is_numeric_cell(v))
        if num_hits / float(len(col_vals)) >= 0.55:
            amount_col = ci
            break

    if amount_col is None:
        return None

    sample_texts = [r.cells[amount_col] for r in rows if r.cells[amount_col].strip()]
    sample_texts.extend(st.text for st in summary_totals if st.text.strip())
    sys_id = infer_currency_system(sample_texts) if currency_system == "auto" else currency_system
    if sys_id not in CURRENCY_SYSTEMS:
        sys_id = "lsd"

    total_sub = 0
    parsed_count = 0
    suspicious_rows: list[dict[str, Any]] = []
    parsed_rows: list[dict[str, Any]] = []

    for r in item_rows:
        raw_val = r.cells[amount_col].strip()
        cell_conf = (
            r.cell_confidences[amount_col]
            if amount_col < len(r.cell_confidences)
            else 1.0
        )
        if not raw_val:
            continue
        amt = parse_historical_amount(raw_val, system=sys_id)
        if amt is None:
            suspicious_rows.append(
                {
                    "row_idx": r.row_idx,
                    "raw": raw_val,
                    "ocr_conf": round(cell_conf, 4),
                    "reason": "unparseable_amount",
                }
            )
            continue
        parsed_count += 1
        total_sub += amt.subunits_total
        parsed_rows.append(
            {
                "row_idx": r.row_idx,
                "raw": raw_val,
                "formatted": amt.format(),
                "subunits": amt.subunits_total,
                "parse_conf": amt.parse_confidence,
                "ocr_conf": round(cell_conf, 4),
            }
        )
        if amt.parse_confidence < 0.8 or cell_conf < 0.85:
            suspicious_rows.append(
                {
                    "row_idx": r.row_idx,
                    "raw": raw_val,
                    "formatted": amt.format(),
                    "ocr_conf": round(cell_conf, 4),
                    "parse_conf": amt.parse_confidence,
                    "reason": "low_ocr_or_parse_confidence",
                }
            )

    # Locate declared total: prefer spanning curly-brace summary_totals, else bottom total row
    declared_amt: HistoricalAmount | None = None
    declared_source = "none"
    for st in summary_totals:
        pa = parse_historical_amount(st.text, system=sys_id)
        if pa is not None:
            st.parsed_amount = {
                "major": pa.major,
                "minor": pa.minor,
                "sub": pa.sub,
                "formatted": pa.format(),
                "subunits": pa.subunits_total,
                "system": sys_id,
            }
            if declared_amt is None or pa.subunits_total > declared_amt.subunits_total:
                declared_amt = pa
                declared_source = "spanning_brace_total"

    # Also check bottom total row — prefer whichever declared total is larger (grand total > section subtotal!)
    for r in reversed(rows):
        if r.role == "total":
            pa = parse_historical_amount(r.cells[amount_col], system=sys_id)
            if pa is not None and (declared_amt is None or pa.subunits_total > declared_amt.subunits_total):
                declared_amt = pa
                declared_source = f"total_row_{r.row_idx}"
                break

    result: dict[str, Any] = {
        "currency_system": sys_id,
        "currency_name": CURRENCY_SYSTEMS[sys_id]["name"],
        "amount_col_idx": amount_col,
        "rows_summed": parsed_count,
        "computed_subunits": total_sub,
        "computed_formatted": format_subunits(total_sub, system=sys_id),
        "declared_source": declared_source,
        "declared_raw": declared_amt.raw if declared_amt else None,
        "declared_subunits": declared_amt.subunits_total if declared_amt else None,
        "declared_formatted": declared_amt.format() if declared_amt else None,
        "exact_match": None,
        "delta_subunits": None,
        "delta_formatted": None,
        "suspicious_rows": suspicious_rows,
    }
    if declared_amt is not None:
        delta = total_sub - declared_amt.subunits_total
        result["exact_match"] = (delta == 0)
        result["delta_subunits"] = delta
        result["delta_formatted"] = format_subunits(delta, system=sys_id)
    return result


def table_to_markdown(result: ArchivalTableResult) -> str:
    """Render a reconstructed archival table to GitHub-flavored Markdown."""
    if not result.is_table or not result.rows:
        return ""

    def _esc(val: str) -> str:
        return val.replace("|", "\\|").replace("\n", " ").strip()

    md: list[str] = []
    if result.header_lines:
        title_txt = " — ".join(h["text"] for h in result.header_lines if h.get("text"))
        if title_txt:
            md.append(f"**{title_txt}**\n")

    headers = result.headers or [f"Col {i + 1}" for i in range(result.n_cols)]
    md.append("| " + " | ".join(_esc(h) for h in headers) + " |")
    md.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in result.rows:
        vals = [_esc(v) for v in row.cells]
        if row.role == "total":
            vals = [f"**{v}**" if v else "" for v in vals]
        md.append("| " + " | ".join(vals) + " |")

    if result.summary_totals:
        md.append("")
        for st in result.summary_totals:
            span_note = (
                f" (rows {st.row_span[0] + 1}–{st.row_span[1] + 1})"
                if st.row_span
                else ""
            )
            md.append(f"> **Spanning Total{span_note}:** `{st.text}`")

    if result.checksum:
        cs = result.checksum
        line = (
            f"> **Arithmetic Check ({cs['currency_name']}):** "
            f"sum of {cs['rows_summed']} rows = `{cs['computed_formatted']}`"
        )
        if cs.get("declared_formatted"):
            status = "EXACT MATCH" if cs["exact_match"] else f"DELTA `{cs['delta_formatted']}`"
            line += f" vs declared `{cs['declared_formatted']}` → **{status}**"
        md.append(line)

    return "\n".join(md)


def table_to_csv(result: ArchivalTableResult) -> str:
    """Render a reconstructed archival table to RFC-4180 CSV."""
    if not result.is_table or not result.rows:
        return ""
    buf = io.StringIO()
    writer = csv.writer(buf)
    headers = result.headers or [f"Col {i + 1}" for i in range(result.n_cols)]
    writer.writerow(["row_idx", "role", *headers])
    for row in result.rows:
        writer.writerow([row.row_idx, row.role, *row.cells])
    for st in result.summary_totals:
        pad = [""] * max(0, len(headers) - 1)
        writer.writerow(["summary", "spanning_total", *pad, st.text])
    return buf.getvalue()


def reconstruct_archival_table(
    lines: list[Any],
    *,
    page_w: int | None = None,
    page_h: int | None = None,
    rule_xs_norm: list[float] | None = None,
    bgr: np.ndarray | None = None,
    currency_system: str = "auto",
    min_multi_col_row_frac: float = 0.45,
) -> ArchivalTableResult:
    """Reconstruct a structured 2D archival table from OCR/HTR line polygons.

    Works on:
      1. Explicitly ruled ledgers/rosters (`detect_vertical_table_rules`),
      2. Unruled multi-column account books with whitespace column gutters,
      3. Dotted-leader cargo manifests & invoices (`item ........ amount`), AND
      4. Right-margin curly-brace grand totals (`}`) that span multiple rows.
    """
    norm_lines = [nl for nl in (_normalize_line_entry(ln) for ln in lines) if nl is not None]
    if len(norm_lines) < 4:
        return ArchivalTableResult(is_table=False, diagnostics={"reason": "too_few_lines"})

    if bgr is not None:
        h_img, w_img = bgr.shape[:2]
        page_w = page_w or int(w_img)
        page_h = page_h or int(h_img)
    else:
        page_w = page_w or int(max(f["x1"] for f in norm_lines) * 1.05)
        page_h = page_h or int(max(f["y1"] for f in norm_lines) * 1.05)

    # Optional image-level vertical rules, facing-page spine bleed, & curly-brace detection
    braces: list[dict[str, Any]] = []
    spine_bleed: dict[str, Any] | None = None
    if bgr is not None:
        if rule_xs_norm is None:
            from rediscover.ocr.preprocess import detect_vertical_table_rules

            rule_xs_norm = detect_vertical_table_rules(bgr)
        braces = detect_spanning_braces(bgr)
        spine_bleed = detect_facing_page_spine_bleed(bgr, norm_lines, page_w=page_w)
        if spine_bleed is not None:
            spine_px = spine_bleed["spine_x_norm"] * float(page_w)
            if spine_bleed["side"] == "left":
                norm_lines = [f for f in norm_lines if f["cx"] >= spine_px]
            else:
                norm_lines = [f for f in norm_lines if f["cx"] <= spine_px]
            # Drop any detected rule sitting on/outside the stripped binding spine
            if rule_xs_norm:
                sx_n = spine_bleed["spine_x_norm"]
                if spine_bleed["side"] == "left":
                    rule_xs_norm = [r for r in rule_xs_norm if float(r) > sx_n + 0.03]
                else:
                    rule_xs_norm = [r for r in rule_xs_norm if float(r) < sx_n - 0.03]

    # Filter out outer scan-border / paper-edge rules that have zero text outside them
    if rule_xs_norm and norm_lines:
        filtered_rules: list[float] = []
        for r in rule_xs_norm:
            rf = float(r)
            if not (0.05 < rf < 0.95):
                continue
            rx = rf * float(page_w)
            if rf >= 0.85 and not any(f["cx"] > rx for f in norm_lines):
                continue
            if rf <= 0.15 and not any(f["cx"] < rx for f in norm_lines):
                continue
            filtered_rules.append(rf)
        rule_xs_norm = filtered_rules

    if len(norm_lines) < 4:
        return ArchivalTableResult(
            is_table=False,
            braces_detected=braces,
            diagnostics={"reason": "too_few_lines_after_spine_strip", "spine_bleed": spine_bleed},
        )

    rule_px = sorted(float(r) * float(page_w) for r in (rule_xs_norm or []) if 0.05 < float(r) < 0.95)
    med_h = float(statistics.median(f["h"] for f in norm_lines))
    med_h = max(10.0, med_h)

    # Pre-check whether this page exhibits repeated historical invoice-leader lines
    invoice_tail_hits = 0
    for f in norm_lines:
        if f["w"] >= 0.34 * float(page_w):
            m2 = _INVOICE_TAIL_RE.match(f["text"].strip())
            if m2 and not _is_date_or_year_tail(f["text"], m2.group("right")) and _is_numeric_cell(m2.group("right")):
                invoice_tail_hits += 1
    allow_invoice_tail = invoice_tail_hits >= 3

    # Step 1: Split lines bridged across vertical rules, wide word gaps, or dotted/invoice leaders
    frags: list[dict[str, Any]] = []
    leader_splits = 0
    for f in norm_lines:
        parts = split_bridged_ledger_line(
            f,
            page_w=page_w,
            med_h=med_h,
            rule_px=rule_px,
            allow_invoice_tail_split=allow_invoice_tail,
        )
        if len(parts) > 1 and any(p.get("split_source") in ("dotted_leader", "invoice_tail") for p in parts):
            leader_splits += 1
        frags.extend(parts)

    # Step 2: Separate full-width top banners / titles & small archival stamp marks above body
    frags.sort(key=lambda f: (f["cy"], f["x0"]))
    header_lines: list[dict[str, Any]] = []
    body_frags: list[dict[str, Any]] = []

    # Group into preliminary Y-bands to locate where multi-fragment rows start
    prelim_tol = max(12.0, 0.55 * med_h)
    bands: list[list[dict[str, Any]]] = []
    for f in frags:
        if bands and abs(f["cy"] - statistics.mean(x["cy"] for x in bands[-1])) <= prelim_tol:
            bands[-1].append(f)
        else:
            bands.append([f])

    first_multi_band = next((idx for idx, b in enumerate(bands) if len(b) >= 2), None)
    for idx, b in enumerate(bands):
        if first_multi_band is not None and idx < first_multi_band and idx <= 2:
            # Top single-line title banner or centered archive stamp (e.g., "(L5A)")
            if len(b) == 1 and (b[0]["w"] >= 0.45 * float(page_w) or len(b[0]["text"]) <= 8):
                header_lines.append({"text": b[0]["text"], "bbox": b[0]["bbox"]})
                continue
        body_frags.extend(b)

    if len(body_frags) < 4:
        return ArchivalTableResult(
            is_table=False,
            header_lines=header_lines,
            braces_detected=braces,
            diagnostics={"reason": "too_few_body_fragments", "spine_bleed": spine_bleed},
        )

    # Step 3: Infer column boundaries (explicit rules + whitespace gutters)
    col_xs_norm, mode = infer_column_gutters(body_frags, page_w=page_w, rule_xs_norm=rule_xs_norm)
    if leader_splits >= 2 and mode == "gutter":
        mode = "leader"
    if not col_xs_norm:
        return ArchivalTableResult(
            is_table=False,
            header_lines=header_lines,
            braces_detected=braces,
            diagnostics={"reason": "no_column_gutters", "spine_bleed": spine_bleed},
        )

    edges_px = [0.0] + [x * float(page_w) for x in col_xs_norm] + [float(page_w) + 1.0]
    n_raw_cols = len(edges_px) - 1

    def _col_for_x(cx: float) -> int:
        for ci in range(n_raw_cols):
            if edges_px[ci] <= cx < edges_px[ci + 1]:
                return ci
        return n_raw_cols - 1

    # Post-gutter bridged row recovery: if the rightmost gutter separates an item column from a
    # clearly numeric right-hand column (>= 60% numeric), split any wide line bridging that gutter
    # that ends in a standalone numeric qty/amount (e.g. "Potts of Butter 25." on p014).
    right_gx = col_xs_norm[-1] * float(page_w)
    right_col_frags = [f for f in body_frags if f["cx"] >= right_gx]
    if len(right_col_frags) >= 3:
        r_num_frac = sum(1 for f in right_col_frags if _is_numeric_cell(f["text"])) / float(len(right_col_frags))
        if r_num_frac >= 0.60:
            recovered: list[dict[str, Any]] = []
            for f in body_frags:
                if f["x0"] < (right_gx - 0.10 * float(page_w)) and f["x1"] > (right_gx + 0.03 * float(page_w)):
                    m3 = _TRAILING_NUM_RE.match(f["text"].strip())
                    if m3:
                        ltxt = _strip_leader_dots(m3.group("left"))
                        rtxt = _strip_leader_dots(m3.group("right"))
                        if (
                            ltxt
                            and rtxt
                            and not _is_date_or_year_tail(f["text"], rtxt)
                            and _is_numeric_cell(rtxt)
                        ):
                            lx1 = max(f["x0"] + 10.0, right_gx - 6.0)
                            rx0 = min(f["x1"] - 6.0, right_gx + 6.0)
                            recovered.append(
                                {
                                    "text": ltxt,
                                    "bbox": [int(round(f["x0"])), int(round(f["y0"])), int(round(lx1)), int(round(f["y1"]))],
                                    "x0": f["x0"],
                                    "y0": f["y0"],
                                    "x1": lx1,
                                    "y1": f["y1"],
                                    "w": lx1 - f["x0"],
                                    "h": f["h"],
                                    "cx": 0.5 * (f["x0"] + lx1),
                                    "cy": f["cy"],
                                    "confidence": f["confidence"],
                                    "words": [],
                                    "split_source": "post_gutter_num",
                                }
                            )
                            recovered.append(
                                {
                                    "text": rtxt,
                                    "bbox": [int(round(rx0)), int(round(f["y0"])), int(round(f["x1"])), int(round(f["y1"]))],
                                    "x0": rx0,
                                    "y0": f["y0"],
                                    "x1": f["x1"],
                                    "y1": f["y1"],
                                    "w": f["x1"] - rx0,
                                    "h": f["h"],
                                    "cx": 0.5 * (rx0 + f["x1"]),
                                    "cy": f["cy"],
                                    "confidence": f["confidence"],
                                    "words": [],
                                    "split_source": "post_gutter_num",
                                }
                            )
                            continue
                recovered.append(f)
            body_frags = recovered

    col_buckets: dict[int, list[dict[str, Any]]] = {ci: [] for ci in range(n_raw_cols)}
    for f in body_frags:
        ci = _col_for_x(f["cx"])
        col_buckets[ci].append(f)

    # Step 4: Detect sparse right-margin spanning totals (next to curly braces or isolated far-right)
    min_col_entries = 2 if rule_px else 3
    active_cols = [ci for ci in range(n_raw_cols) if len(col_buckets[ci]) >= min_col_entries]
    if len(active_cols) < 2:
        return ArchivalTableResult(
            is_table=False,
            header_lines=header_lines,
            braces_detected=braces,
            diagnostics={"reason": "fewer_than_2_active_cols", "col_counts": {k: len(v) for k, v in col_buckets.items()}},
        )

    max_active_col = max(active_cols)
    summary_totals: list[SpanningTotal] = []
    for ci in range(max_active_col + 1, n_raw_cols):
        for f in col_buckets[ci]:
            # Check if a detected brace sits directly to the left of this fragment
            matched_brace = None
            for br in braces:
                bx1 = br["bbox"][2]
                by0, by1 = br["bbox"][1], br["bbox"][3]
                if bx1 <= f["cx"] and (by0 - med_h) <= f["cy"] <= (by1 + med_h):
                    matched_brace = br
                    break
            if matched_brace is not None or _is_numeric_cell(f["text"]):
                summary_totals.append(
                    SpanningTotal(
                        text=f["text"],
                        bbox=f["bbox"],
                        confidence=f["confidence"],
                        brace_bbox=matched_brace["bbox"] if matched_brace else None,
                    )
                )

    # Also catch brace-linked totals sitting to the right of any detected curly brace inside the last active column.
    # CRITICAL: A real curly brace points to 1-3 floating grand/section totals — NEVER >= 4 stacked rows
    # (if >= 4 numeric items sit right of a vertical line, that line is a column divider, NOT a brace!).
    if braces:
        last_ci = max_active_col
        kept_last: list[dict[str, Any]] = []
        pulled_br: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for f in col_buckets[last_ci]:
            matched_br = None
            for br in braces:
                bx1 = br["bbox"][2]
                by0, by1 = br["bbox"][1], br["bbox"][3]
                if f["x0"] >= bx1 - 12 and (by0 - med_h) <= f["cy"] <= (by1 + med_h):
                    matched_br = br
                    break
            if matched_br is not None and _is_numeric_cell(f["text"]):
                pulled_br.append((f, matched_br))
            else:
                kept_last.append(f)
        if 1 <= len(pulled_br) <= 3 and len(kept_last) >= min_col_entries:
            col_buckets[last_ci] = kept_last
            for f, br in pulled_br:
                summary_totals.append(
                    SpanningTotal(
                        text=f["text"],
                        bbox=f["bbox"],
                        confidence=f["confidence"],
                        brace_bbox=br["bbox"],
                    )
                )

    # Drop outer-edge facing-page bifolio bleed columns (e.g. left strip x_max <= 0.22*W behind a spine rule
    # when >= 2 genuine interior columns remain on the main page!)
    if len(active_cols) >= 3:
        first_ci = active_cols[0]
        first_x1_max = max(f["x1"] for f in col_buckets[first_ci])
        if first_x1_max <= 0.22 * float(page_w) and rule_px and any(abs(rx - first_x1_max) <= 0.08 * float(page_w) for rx in rule_px):
            active_cols = active_cols[1:]

    # Also catch isolated far-right spanning totals (even without brace image match) when a right-hand
    # fragment sits cleanly to the right of the main amount column's right edge (e.g. `154594` / `28139`)
    last_ci = max(active_cols)
    last_frags = col_buckets[last_ci]
    if len(last_frags) >= 5:
        x0s = sorted(f["x0"] for f in last_frags)
        x1s = sorted(f["x1"] for f in last_frags)
        med_x0 = x0s[len(x0s) // 2]
        p75_x1 = x1s[int(len(x1s) * 0.75)]
        kept_last2: list[dict[str, Any]] = []
        pulled_right: list[dict[str, Any]] = []
        for f in last_frags:
            if f["x0"] >= max(p75_x1 + 0.02 * float(page_w), med_x0 + 0.10 * float(page_w)) and _is_numeric_cell(f["text"]):
                pulled_right.append(f)
            else:
                kept_last2.append(f)
        if 1 <= len(pulled_right) <= 3 and len(kept_last2) >= min_col_entries:
            col_buckets[last_ci] = kept_last2
            for f in pulled_right:
                matched_br = next(
                    (br for br in braces if (br["bbox"][1] - med_h) <= f["cy"] <= (br["bbox"][3] + med_h)),
                    None,
                )
                summary_totals.append(
                    SpanningTotal(
                        text=f["text"],
                        bbox=f["bbox"],
                        confidence=f["confidence"],
                        brace_bbox=matched_br["bbox"] if matched_br else None,
                    )
                )

    # Step 5: Cluster active-column fragments into horizontal rows
    col_remap = {old_ci: new_ci for new_ci, old_ci in enumerate(active_cols)}
    n_cols = len(active_cols)
    active_frags: list[tuple[int, dict[str, Any]]] = []
    for old_ci in active_cols:
        for f in col_buckets[old_ci]:
            active_frags.append((col_remap[old_ci], f))

    # Compute typical vertical row pitch inside the densest column so tightly spaced ledger rows never merge!
    densest_col = max(active_cols, key=lambda ci: len(col_buckets[ci]))
    col_cys = sorted(f["cy"] for f in col_buckets[densest_col])
    dys = [col_cys[i + 1] - col_cys[i] for i in range(len(col_cys) - 1) if (col_cys[i + 1] - col_cys[i]) > 6.0]
    med_dy = float(statistics.median(dys)) if len(dys) >= 3 else med_h * 1.4

    active_frags.sort(key=lambda t: (t[1]["cy"], t[0]))
    row_tol = max(12.0, min(0.60 * med_h, 0.72 * med_dy))
    row_clusters: list[dict[str, Any]] = []
    for new_ci, f in active_frags:
        # Match to the latest row within vertical tolerance UNLESS that column is already occupied
        # by a distinct vertically separated entry (prevents tight ledger amounts like 35515 & 760 from merging!)
        if row_clusters:
            rc = row_clusters[-1]
            col_already_used = any(it[0] == new_ci for it in rc["items"])
            dy = abs(f["cy"] - rc["cy_anchor"])
            if dy <= row_tol and (not col_already_used or dy <= 0.25 * med_h):
                rc["items"].append((new_ci, f))
                rc["cy_anchor"] = float(statistics.mean(it[1]["cy"] for it in rc["items"]))
                continue
        row_clusters.append({"cy_anchor": f["cy"], "items": [(new_ci, f)]})

    rows: list[TableRow] = []
    multi_col_rows = 0
    for r_idx, rc in enumerate(row_clusters):
        cell_texts = [""] * n_cols
        cell_bboxes: list[list[int] | None] = [None] * n_cols
        cell_confs = [1.0] * n_cols
        by_col: dict[int, list[dict[str, Any]]] = {}
        for new_ci, f in rc["items"]:
            by_col.setdefault(new_ci, []).append(f)
        if len(by_col) >= 2:
            multi_col_rows += 1
        for ci, flist in by_col.items():
            flist.sort(key=lambda z: (z["x0"], z["cy"]))
            cell_texts[ci] = " ".join(z["text"] for z in flist).strip()
            cell_bboxes[ci] = [
                int(min(z["bbox"][0] for z in flist)),
                int(min(z["bbox"][1] for z in flist)),
                int(max(z["bbox"][2] for z in flist)),
                int(max(z["bbox"][3] for z in flist)),
            ]
            cell_confs[ci] = round(float(statistics.mean(z["confidence"] for z in flist)), 4)

        joined_row = " ".join(cell_texts)
        role = "total" if _TOTAL_ROW_RE.search(joined_row) and r_idx >= max(1, len(row_clusters) - 2) else "item"
        rows.append(
            TableRow(
                row_idx=r_idx,
                cells=cell_texts,
                cell_bboxes=cell_bboxes,
                cell_confidences=cell_confs,
                y_center=round(rc["cy_anchor"], 1),
                role=role,
            )
        )

    # Auto-tag an unlabeled bottom grand-total row (empty left item col + large numeric amount > 1.5x max item)
    if len(rows) >= 4 and n_cols >= 2 and rows[-1].role == "item":
        last_r = rows[-1]
        if not last_r.cells[0].strip() and last_r.cells[-1].strip():
            last_amt = parse_historical_amount(last_r.cells[-1], system="lsd")
            prev_amts = [
                a.subunits_total
                for r in rows[:-1]
                for a in [parse_historical_amount(r.cells[-1], system="lsd")]
                if a is not None
            ]
            if last_amt is not None and prev_amts and last_amt.subunits_total >= 1.5 * max(prev_amts):
                last_r.role = "total"

    # Guard against prose, sparse marginalia, and bifolio facing-page prose spreads!
    multi_frac = multi_col_rows / float(max(1, len(rows)))
    if len(rows) < 2 or multi_frac < min_multi_col_row_frac:
        return ArchivalTableResult(
            is_table=False,
            header_lines=header_lines,
            braces_detected=braces,
            diagnostics={
                "reason": "low_multi_col_alignment",
                "multi_col_row_frac": round(multi_frac, 3),
                "n_rows": len(rows),
            },
        )

    # Check per-column structural signature so 1-col letters with wide-margin notes OR open-booklet
    # facing-page prose spreads (truncated left page edge + wrapped legal/letter paragraphs) are rejected!
    col_stats: list[dict[str, float]] = []
    for ci in range(n_cols):
        vals = [r.cells[ci].strip() for r in rows if r.cells[ci].strip()]
        fill_frac = len(vals) / float(max(1, len(rows)))
        avg_chars = (sum(len(v) for v in vals) / float(len(vals))) if vals else 0.0
        avg_words = (sum(len(v.split()) for v in vals) / float(len(vals))) if vals else 0.0
        num_frac = (
            sum(1 for v in vals if _is_numeric_cell(v) or bool(re.search(r"\d", v) and len(v) <= 22))
            / float(len(vals))
        ) if vals else 0.0
        lower_start_frac = (
            sum(1 for v in vals if v and v[0].islower()) / float(len(vals))
        ) if vals else 0.0
        col_stats.append(
            {
                "fill_frac": fill_frac,
                "avg_chars": avg_chars,
                "avg_words": avg_words,
                "num_frac": num_frac,
                "lower_start_frac": lower_start_frac,
            }
        )

    # Require at least 2 columns with >= 35% row occupancy (rejects sparse margin stamps/indices)
    populated_cols = sum(1 for cs in col_stats if cs["fill_frac"] >= 0.35)
    if populated_cols < 2:
        return ArchivalTableResult(
            is_table=False,
            header_lines=header_lines,
            braces_detected=braces,
            diagnostics={"reason": "sparse_margin_column", "col_stats": col_stats},
        )

    # Reject bifolio facing-page prose spreads & legal translations (2-col, 3-col, etc.):
    # A true archival table has at least one compact/numeric/structured column (amounts, quantities,
    # item numbers like `No 44`, or dates). If any populated column is flowing wrapped prose
    # (avg >= 36 chars, avg >= 4.5 words, numeric < 0.25) AND NO populated column is structured/numeric
    # (max num_frac < 0.35), it is a prose document with marginalia or facing-page bleed, NOT a table!
    pop_stats = [cs for cs in col_stats if cs["fill_frac"] >= 0.25]
    has_flowing_prose = any(
        cs["avg_chars"] >= 36.0 and cs["avg_words"] >= 4.5 and cs["num_frac"] < 0.25
        for cs in pop_stats
    )
    has_clipped_edge_col = any(
        cs["lower_start_frac"] >= 0.50 and cs["num_frac"] < 0.20 and cs["avg_chars"] <= 20.0
        for cs in pop_stats
    )
    has_numeric_col = any(cs["num_frac"] >= 0.35 for cs in pop_stats)
    if (has_flowing_prose or has_clipped_edge_col) and not has_numeric_col:
        return ArchivalTableResult(
            is_table=False,
            header_lines=header_lines,
            braces_detected=braces,
            diagnostics={"reason": "bifolio_prose_spread_or_letter", "col_stats": col_stats},
        )

    # Attach exact row spans to brace-linked summary totals
    for st in summary_totals:
        if st.brace_bbox and rows:
            by0, by1 = st.brace_bbox[1], st.brace_bbox[3]
            spanned = [r.row_idx for r in rows if (by0 - med_h) <= r.y_center <= (by1 + med_h)]
            if spanned:
                st.row_span = (min(spanned), max(spanned))
        elif rows:
            st.row_span = (0, len(rows) - 1)

    # Infer intuitive column headers (Amount for rightmost numeric column)
    headers = [f"Col {i + 1}" for i in range(n_cols)]
    checksum = verify_ledger_totals(rows, summary_totals, currency_system=currency_system)
    if checksum is not None:
        amt_ci = checksum["amount_col_idx"]
        headers[amt_ci] = f"Amount ({CURRENCY_SYSTEMS[checksum['currency_system']]['major_unit'] or 'val'})"
        if n_cols == 2 and amt_ci == 1:
            headers[0] = "Item / Entry"

    result = ArchivalTableResult(
        is_table=True,
        n_cols=n_cols,
        n_rows=len(rows),
        detection_mode=mode,
        column_xs_norm=[round(edges_px[active_cols[i + 1]] / float(page_w), 4) for i in range(n_cols - 1)],
        headers=headers,
        header_lines=header_lines,
        rows=rows,
        summary_totals=summary_totals,
        braces_detected=braces,
        checksum=checksum,
        diagnostics={
            "multi_col_row_frac": round(multi_frac, 3),
            "leader_splits": leader_splits,
            "raw_cols": n_raw_cols,
            "active_cols": active_cols,
            "med_line_h": round(med_h, 1),
            "spine_bleed": spine_bleed,
        },
    )
    result.markdown = table_to_markdown(result)
    result.csv_text = table_to_csv(result)
    return result
