"""Cross-linking engine connecting rare/analyzed terms inside English translations and Arabic snippets."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any

LATIN_TOKEN_RE = re.compile(r"[A-Za-z\u00c0-\u024fʿʾ'‘’][A-Za-z\u00c0-\u024fʿʾ'‘’\-]{2,}")
VOWELS_RE = re.compile(r"[aeiouy]+")
DOUBLE_RE = re.compile(r"([a-z])\1+")
TRANSLIT_MARK_RE = re.compile(r"[\u00c0-\u024f\u1e00-\u1effʿʾ'‘’]")

# Ordinary English words & demonyms that must never accidentally match Arabic/Greek/Latin skeletons
COMMON_ENGLISH_SKIP: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "which", "they", "them", "their",
        "there", "these", "those", "where", "when", "what", "while", "whom", "whose", "into",
        "onto", "over", "under", "upon", "about", "above", "below", "between", "through", "during",
        "before", "after", "since", "until", "against", "without", "within", "along", "around",
        "good", "best", "better", "weak", "weakest", "strong", "great", "small", "large", "long",
        "length", "short", "thick", "thin", "heavy", "light", "fresh", "very", "much", "more",
        "most", "some", "many", "only", "also", "then", "than", "even", "ever", "never", "still",
        "such", "same", "other", "another", "each", "every", "both", "either", "neither", "none",
        "first", "second", "third", "fourth", "fifth", "sixth", "seven", "eight", "nine", "ten",
        "one", "two", "three", "four", "five", "six", "twenty", "hundred", "days", "day", "night",
        "overnight", "times", "time", "once", "twice", "units", "unit", "part", "parts", "amount",
        "grade", "degree", "height", "cubit", "form", "kind", "type", "sort", "quality", "variety",
        "varieties", "difference", "effect", "error", "trace", "traces", "amount", "reason",
        "being", "been", "have", "has", "had", "does", "did", "done", "will", "would", "could",
        "should", "shall", "might", "must", "cannot", "may", "become", "becomes", "became",
        "said", "says", "called", "call", "named", "known", "mentioned", "known", "found", "made",
        "make", "take", "taken", "takes", "give", "given", "gives", "place", "placed", "put",
        "keep", "kept", "hold", "held", "hang", "hung", "draw", "draws", "drawn", "pull", "pulled",
        "remove", "removed", "removes", "clear", "clears", "clean", "cleanse", "cleansing",
        "cure", "cures", "cured", "heal", "heals", "treat", "treated", "harm", "harms", "harmed",
        "prevent", "prevents", "benefit", "benefits", "beneficial", "useful", "used", "uses",
        "drink", "drunk", "drinks", "eat", "eaten", "eats", "cook", "cooked", "cooks", "boil",
        "boiled", "boils", "burn", "burned", "burnt", "wash", "washed", "dry", "dried", "wet",
        "soak", "soaked", "steep", "steeped", "pound", "pounded", "grind", "ground", "mix",
        "mixed", "melt", "melted", "dissolve", "dissolves", "dissolved", "split", "open",
        "stuff", "stuffed", "layer", "layered", "rub", "rubbed", "coat", "coated", "cool", "cold",
        "warm", "hot", "heat", "soft", "hard", "sharp", "bitter", "sweet", "sour", "salty",
        "white", "black", "red", "green", "blue", "yellow", "dark", "pale", "bright", "pure",
        "water", "honey", "oil", "fat", "grain", "solid", "liquid", "ash", "ashes", "dirt",
        "dust", "earth", "soil", "soils", "stone", "stones", "stony", "sand", "clay", "glass",
        "salt", "vinegar", "sugar", "milk", "wine", "fire", "smoke", "flame", "steam", "air",
        "wind", "winds", "lead", "gold", "silver", "iron", "copper", "sulfur", "wax", "gum",
        "syrup", "dregs", "extract", "juice", "powder", "paste", "decoction", "infusion",
        "proven", "remedy", "contains", "purifies", "specifically", "reliable", "especially",
        "however", "therefore", "according", "whereas", "because", "although", "though",
        "body", "stomach", "liver", "head", "heart", "blood", "brain", "skin", "eyes", "eye",
        "pain", "heel", "leg", "legs", "foot", "feet", "hand", "hands", "mouth", "throat",
        "chest", "lung", "lungs", "kidney", "kidneys", "viscera", "belly", "womb", "nerve",
        "nervous", "phlegm", "sputum", "asthma", "breath", "cough", "fever", "edema", "dropsy",
        "itch", "poison", "poisons", "venom", "toxin", "toxic", "lust", "waste", "wastes",
        "pregnancy", "urination", "discharge", "difficulty", "mature", "matured", "excite",
        "expel", "alleviate", "alleviates", "promote", "promotes", "correct", "corrected",
        "join", "joined", "reach", "reaching", "cling", "grow", "grows", "grown", "harvest",
        "harvested", "frequent", "frequents", "animal", "house", "houses", "mouse", "weasel",
        "bird", "birds", "egg", "eggs", "shell", "shells", "eggshells", "arrow", "arrows",
        "infect", "crucible", "flake", "flakes", "agent", "people", "man", "men", "woman",
        "book", "books", "chapter", "medicine", "drug", "plant", "herb", "herbs", "root",
        "roots", "seed", "seeds", "leaf", "leaves", "flower", "flowers", "fruit", "tree",
        "radish", "legume", "legumes", "coriander", "jujube", "senna", "safflower", "soapwort",
        "alkali", "soda", "fumigate", "apparatus", "respiratory", "longing", "unspecified",
        "colocynth", "frankincense", "arsenic", "aloes", "socotrine", "litharge", "oxide",
        "greek", "arabic", "persian", "latin", "syriac", "hebrew", "indian", "egypt", "egyptian",
        "iraq", "iraqi", "syria", "syrian", "roman", "byzantine", "taurus", "gemini", "aries",
    }
)

_ENGLISH_INFLECTION_RE = re.compile(
    r"(?:ing|ed|tion|sion|ment|ness|able|ible|less|ious|eous|ical|ally|ised|ized)$"
)


def latin_fold(text: str) -> str:
    """Fold accented scholarly transliteration into lowercase ASCII (ghārīqūn -> ghariqun)."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    ascii_only = (
        ascii_only.lower()
        .replace("ʿ", "")
        .replace("ʾ", "")
        .replace("'", "")
        .replace("‘", "")
        .replace("’", "")
        .replace("-", "")
    )
    return re.sub(r"[^a-z]", "", ascii_only)


def phonetic_skeleton(text: str) -> str:
    """Consonant-heavy phonetic key bridging Arabic romanization & LLM transliterations."""
    s = latin_fold(text)
    if not s:
        return ""
    if s.startswith(("al", "el")) and len(s) >= 5:
        s = s[2:]
    s = (
        s.replace("gh", "k")
        .replace("kh", "h")
        .replace("sh", "s")
        .replace("th", "t")
        .replace("dh", "d")
        .replace("ph", "f")
        .replace("ch", "k")
        .replace("q", "k")
        .replace("c", "k")
        .replace("g", "k")
        .replace("z", "s")
        .replace("v", "f")
        .replace("j", "k")
    )
    cons = VOWELS_RE.sub("", s)
    cons = DOUBLE_RE.sub(r"\1", cons)
    return cons


def _max_folded_sim(folded_word: str, candidate_folded: set[str]) -> float:
    if not candidate_folded:
        return 0.0
    w_no_al = folded_word[2:] if folded_word.startswith(("al", "el")) and len(folded_word) >= 5 else folded_word
    best = 0.0
    for cf in candidate_folded:
        r = SequenceMatcher(None, folded_word, cf).ratio()
        if r > best:
            best = r
        if w_no_al != folded_word:
            r2 = SequenceMatcher(None, w_no_al, cf).ratio()
            if r2 > best:
                best = r2
    return best


def _match_candidate_term(
    raw_tok: str,
    folded_word: str,
    skel_word: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match an English/transliterated word against passage co-occurring & analyzed clusters."""
    if len(folded_word) < 3:
        return None

    has_translit_mark = bool(TRANSLIT_MARK_RE.search(raw_tok)) or raw_tok.lower().startswith(("al-", "el-"))
    looks_english_inflected = (not has_translit_mark) and bool(_ENGLISH_INFLECTION_RE.search(folded_word))
    w_no_al = folded_word[2:] if folded_word.startswith(("al", "el")) and len(folded_word) >= 5 else folded_word

    # 1. Exact folded match against romanized form, transliteration, or single-word English gloss head
    #    For non-passage global dossiers, require either >= 5 chars or an explicit transliteration mark.
    for c in candidates:
        in_p = c.get("_in_passage", True)
        if folded_word in c["_folded_keys"] or (w_no_al != folded_word and w_no_al in c["_folded_keys"]):
            if in_p or has_translit_mark or len(folded_word) >= 5:
                return c

    # Never allow loose consonant-skeleton or prefix matching on plain English inflections (-ing, -ed, -tion...)
    if looks_english_inflected:
        return None

    # Only run phonetic-skeleton / prefix matching against candidates that ACTUALLY occur in this passage
    # (or when no passage_id context was supplied, i.e., _in_passage defaults True).
    fuzzy_pool = [c for c in candidates if c.get("_in_passage", True)]
    if not fuzzy_pool:
        return None

    # 2. Exact consonant phonetic skeleton match — guarded by string similarity so unrelated English
    #    words that happen to share consonants (e.g. 'cooked' vs 'ghidha', 'hung' vs 'khawaniq') never match!
    if len(skel_word) >= 3:
        best_c: dict[str, Any] | None = None
        best_sim = 0.0
        for c in fuzzy_pool:
            if skel_word in c["_skeletons"]:
                sim = _max_folded_sim(folded_word, c["_folded_keys"])
                min_req = 0.50 if has_translit_mark else 0.64
                if sim >= min_req and sim > best_sim:
                    best_sim = sim
                    best_c = c
        if best_c is not None:
            return best_c
    elif len(skel_word) == 2 and len(folded_word) >= 4:
        # Handle short vowel-rich Greek/Persian loanwords like irsa / aīrsā (skeleton 'rs')
        for c in fuzzy_pool:
            if skel_word in c["_short_exact_skels"]:
                sim = _max_folded_sim(folded_word, c["_folded_keys"])
                if sim >= 0.78:
                    return c

    # 3. Prefix/stem match for truncated transliterations (e.g. "'anzar" -> "ʿnzrūt")
    if len(folded_word) >= 4 and len(skel_word) >= 3:
        for c in fuzzy_pool:
            for cs in c["_skeletons"]:
                if len(cs) >= 4 and (cs.startswith(skel_word) or skel_word.startswith(cs)):
                    if abs(len(cs) - len(skel_word)) <= 2:
                        sim = _max_folded_sim(folded_word, c["_folded_keys"])
                        if sim >= (0.52 if has_translit_mark else 0.70):
                            return c
    return None


def prepare_crosslink_candidates(raw_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Precompute folded and phonetic match keys for a list of cluster tooltip records."""
    prepared: list[dict[str, Any]] = []
    for c in raw_candidates:
        in_passage = bool(c.get("_in_passage", True))
        # Never globally cross-link OCR/linguistic noise dossiers from outside the passage
        if not in_passage and str(c.get("category") or "") == "linguistic_or_ocr_noise":
            continue

        folded_keys: set[str] = set()
        skels: set[str] = set()
        short_skels: set[str] = set()

        for field in (c.get("romanized"), c.get("transliteration")):
            if field:
                f = latin_fold(str(field))
                if len(f) >= 3 and f not in COMMON_ENGLISH_SKIP:
                    folded_keys.add(f)
                    if f.startswith("al") and len(f) >= 5 and f[2:] not in COMMON_ENGLISH_SKIP:
                        folded_keys.add(f[2:])
                sk = phonetic_skeleton(str(field))
                if len(sk) >= 3:
                    skels.add(sk)
                elif len(sk) == 2 and len(f) >= 4:
                    short_skels.add(sk)

        # Also index single-word head term from English gloss if present and non-generic (e.g., "Costus", "Agarikon")
        gloss = str(c.get("english_gloss") or "")
        if gloss:
            head = re.split(r"[—\-:(,]", gloss)[0].strip()
            head_words = [w for w in head.split() if len(w) >= 4]
            if len(head_words) == 1:
                fh = latin_fold(head_words[0])
                if len(fh) >= 5 and fh not in COMMON_ENGLISH_SKIP:
                    folded_keys.add(fh)
                    sh = phonetic_skeleton(head_words[0])
                    if len(sh) >= 3:
                        skels.add(sh)

        if not folded_keys and not skels and not short_skels:
            continue

        prepared.append(
            {
                **c,
                "_in_passage": in_passage,
                "_folded_keys": folded_keys,
                "_skeletons": skels,
                "_short_exact_skels": short_skels,
            }
        )
    return prepared


def find_english_crosslinks(
    english_text: str,
    candidates: list[dict[str, Any]],
    exclude_cluster_id: int | None = None,
) -> list[dict[str, Any]]:
    """Find clickable cross-link spans inside an English translated snippet.

    Returns ordered non-overlapping span dicts:
      {"start": int, "end": int, "matched_text": str, "cluster_id": int}
    """
    if not english_text or not candidates:
        return []
    prepared = (
        candidates
        if "_folded_keys" in candidates[0]
        else prepare_crosslink_candidates(candidates)
    )
    filtered = [
        c for c in prepared if exclude_cluster_id is None or c["cluster_id"] != exclude_cluster_id
    ]
    if not filtered:
        return []

    links: list[dict[str, Any]] = []
    for m in LATIN_TOKEN_RE.finditer(english_text):
        raw_tok = m.group(0)
        folded = latin_fold(raw_tok)
        if not folded or folded in COMMON_ENGLISH_SKIP or len(folded) < 3:
            continue
        skel = phonetic_skeleton(raw_tok)
        hit = _match_candidate_term(raw_tok, folded, skel, filtered)
        if hit:
            links.append(
                {
                    "start": m.start(),
                    "end": m.end(),
                    "matched_text": raw_tok,
                    "cluster_id": int(hit["cluster_id"]),
                }
            )
    return links
