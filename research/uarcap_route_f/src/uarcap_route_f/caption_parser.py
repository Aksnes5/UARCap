"""Zero-annotation deterministic 5-category + invalid caption action parser for Route F.

Scientific boundaries (strictly enforced):
  - Zero new human annotation, zero human adjudication, zero post-hoc vocabulary expansion.
  - Classifies every valid caption into 5 mutually exclusive categories:
      1. `AFFIRMS_GOLD_ONLY`
      2. `AFFIRMS_DISTRACTOR_ONLY`
      3. `AFFIRMS_BOTH`
      4. `NEITHER_DETECTED`
      5. `AMBIGUOUS_OR_NEGATED`
    Plus explicit `INVALID_OR_EMPTY` for empty, runtime-error, or degenerate repetition outputs
    (always kept in full denominator; never silently dropped).
  - Provides BOTH:
      * `strict_lexical` (primary pre-frozen rule): morphological lemmatization + word boundaries +
        multi-word clause matching; zero synonym expansion.
      * `extended_alias` (pre-frozen sensitivity rule): strict matcher plus a small, closed,
        traceable table of standard English lexical equivalents frozen BEFORE any GPU run.
  - Passing synthetic unit tests verifies rule fidelity only, NOT complete semantic accuracy on
    unseen natural video captions.
"""
from __future__ import annotations

import re
from typing import Any

FIVE_CATEGORIES = (
    "AFFIRMS_GOLD_ONLY",
    "AFFIRMS_DISTRACTOR_ONLY",
    "AFFIRMS_BOTH",
    "NEITHER_DETECTED",
    "AMBIGUOUS_OR_NEGATED",
)
ALL_PARSER_CATEGORIES = FIVE_CATEGORIES + ("INVALID_OR_EMPTY",)

# Closed pre-frozen English irregular verb / common noun lemma map (standard dictionary forms).
IRREGULAR_LEMMA_MAP: dict[str, str] = {
    "ate": "eat", "eaten": "eat", "eating": "eat", "eats": "eat",
    "rode": "ride", "ridden": "ride", "riding": "ride", "rides": "ride",
    "drove": "drive", "driven": "drive", "driving": "drive", "drives": "drive",
    "threw": "throw", "thrown": "throw", "throwing": "throw", "throws": "throw",
    "cutting": "cut", "cuts": "cut",
    "hitting": "hit", "hits": "hit",
    "swung": "swing", "swinging": "swing", "swings": "swing",
    "sang": "sing", "sung": "sing", "singing": "sing", "sings": "sing",
    "swam": "swim", "swum": "swim", "swimming": "swim", "swims": "swim",
    "ran": "run", "running": "run", "runs": "run",
    "drank": "drink", "drunk": "drink", "drinking": "drink", "drinks": "drink",
    "wrote": "write", "written": "write", "writing": "write", "writes": "write",
    "drew": "draw", "drawn": "draw", "drawing": "draw", "draws": "draw",
    "shot": "shoot", "shooting": "shoot", "shoots": "shoot",
    "caught": "catch", "catching": "catch", "catches": "catch",
    "held": "hold", "holding": "hold", "holds": "hold",
    "shook": "shake", "shaken": "shake", "shaking": "shake", "shakes": "shake",
    "blew": "blow", "blown": "blow", "blowing": "blow", "blows": "blow",
    "dug": "dig", "digging": "dig", "digs": "dig",
    "flew": "fly", "flown": "fly", "flying": "fly", "flies": "fly",
    "built": "build", "building": "build", "builds": "build",
    "broke": "break", "broken": "break", "breaking": "break", "breaks": "break",
    "wore": "wear", "worn": "wear", "wearing": "wear", "wears": "wear",
    "tore": "tear", "torn": "tear", "tearing": "tear", "tears": "tear",
    "swept": "sweep", "sweeping": "sweep", "sweeps": "sweep",
    "spun": "spin", "spinning": "spin", "spins": "spin",
    "slid": "slide", "sliding": "slide", "slides": "slide",
    "sat": "sit", "sitting": "sit", "sits": "sit",
    "stood": "stand", "standing": "stand", "stands": "stand",
    "lain": "lie", "lying": "lie", "lies": "lie",
    "bent": "bend", "bending": "bend", "bends": "bend",
    "fed": "feed", "feeding": "feed", "feeds": "feed",
    "fried": "fry", "frying": "fry", "fries": "fry",
    "carried": "carry", "carrying": "carry", "carries": "carry",
    "dried": "dry", "drying": "dry", "dries": "dry",
    "tied": "tie", "tying": "tie", "ties": "tie",
    "made": "make", "making": "make", "makes": "make",
    "took": "take", "taken": "take", "taking": "take", "takes": "take",
    "gave": "give", "given": "give", "giving": "give", "gives": "give",
    "putting": "put", "puts": "put",
    "setting": "set", "sets": "set",
    "got": "get", "gotten": "get", "getting": "get", "gets": "get",
    "did": "do", "done": "do", "doing": "do", "does": "do",
    "went": "go", "gone": "go", "going": "go", "goes": "go",
    "spoke": "speak", "spoken": "speak", "speaking": "speak", "speaks": "speak",
    "rang": "ring", "rung": "ring", "ringing": "ring", "rings": "ring",
    "hung": "hang", "hanging": "hang", "hangs": "hang",
    "beaten": "beat", "beating": "beat", "beats": "beat",
    "bit": "bite", "bitten": "bite", "biting": "bite", "bites": "bite",
    "knitted": "knit", "knitting": "knit", "knits": "knit",
    "sewn": "sew", "sewing": "sew", "sews": "sew",
    "stirred": "stir", "stirring": "stir", "stirs": "stir",
    "chopped": "chop", "chopping": "chop", "chops": "chop",
    "clapped": "clap", "clapping": "clap", "claps": "clap",
    "jogged": "jog", "jogging": "jog", "jogs": "jog",
    "mopped": "mop", "mopping": "mop", "mops": "mop",
    "hugged": "hug", "hugging": "hug", "hugs": "hug",
    "hopped": "hop", "hopping": "hop", "hops": "hop",
    "skipped": "skip", "skipping": "skip", "skips": "skip",
    "dipped": "dip", "dipping": "dip", "dips": "dip",
    "wrapped": "wrap", "wrapping": "wrap", "wraps": "wrap",
    "whipped": "whip", "whipping": "whip", "whips": "whip",
    "flipped": "flip", "flipping": "flip", "flips": "flip",
    "trimmed": "trim", "trimming": "trim", "trims": "trim",
    "scrubbed": "scrub", "scrubbing": "scrub", "scrubs": "scrub",
    "grabbed": "grab", "grabbing": "grab", "grabs": "grab",
    "rubbed": "rub", "rubbing": "rub", "rubs": "rub",
    "dropped": "drop", "dropping": "drop", "drops": "drop",
    "stopped": "stop", "stopping": "stop", "stops": "stop",
    "shoveling": "shovel", "shovelling": "shovel", "shoveled": "shovel", "shovels": "shovel",
    "baking": "bake", "baked": "bake", "bakes": "bake",
    "slicing": "slice", "sliced": "slice", "slices": "slice",
    "dicing": "dice", "diced": "dice", "dices": "dice",
    "grating": "grate", "grated": "grate", "grates": "grate",
    "scraping": "scrape", "scraped": "scrape", "scrapes": "scrape",
    "shaving": "shave", "shaved": "shave", "shaves": "shave",
    "skating": "skate", "skated": "skate", "skates": "skate",
    "diving": "dive", "dived": "dive", "dove": "dive", "dives": "dive",
    "dancing": "dance", "danced": "dance", "dances": "dance",
    "typing": "type", "typed": "type", "types": "type",
    "wiping": "wipe", "wiped": "wipe", "wipes": "wipe",
    "rinsing": "rinse", "rinsed": "rinse", "rinses": "rinse",
    "squeezing": "squeeze", "squeezed": "squeeze", "squeezes": "squeeze",
    "serving": "serve", "served": "serve", "serves": "serve",
    "carving": "carve", "carved": "carve", "carves": "carve",
    "skiing": "ski", "skied": "ski", "skis": "ski",
    # Common irregular/es plural nouns
    "dishes": "dish", "potatoes": "potato", "tomatoes": "tomato", "cookies": "cookie",
    "berries": "berry", "knives": "knife", "leaves": "leaf", "teeth": "tooth",
    "feet": "foot", "hands": "hand", "drums": "drum", "vegetables": "vegetable",
    "ingredients": "ingredient", "sandwiches": "sandwich", "boxes": "box",
    "glasses": "glass", "brushes": "brush", "fishes": "fish", "men": "man",
    "women": "woman", "children": "child", "people": "person",
}

# Pre-frozen public WordNet-aligned lexical synonym groups (used ONLY in `extended_alias` sensitivity mode).
# Frozen BEFORE any GPU inference; NEVER expanded post-hoc from real outputs.
PREFROZEN_WORD_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("talk", "speak", "chat"),
    ("car", "automobile", "vehicle"),
    ("bicycle", "bike"),
    ("soccer", "football"),
    ("chop", "cut", "slice", "dice"),
    ("jog", "run"),
    ("piano", "keyboard"),
    ("couch", "sofa"),
    ("film", "record"),
    ("wash", "clean", "rinse"),
    ("cook", "fry", "saute"),
    ("toss", "throw"),
    ("leap", "jump"),
    ("stroll", "walk"),
    ("infant", "baby"),
    ("dog", "puppy"),
    ("cat", "kitten"),
    ("beverage", "drink"),
    ("present", "gift"),
    ("garbage", "trash"),
)

_ALIAS_CANONICAL: dict[str, str] = {}
for _grp in PREFROZEN_WORD_ALIAS_GROUPS:
    _canon = _grp[0]
    for _w in _grp:
        _ALIAS_CANONICAL[_w] = _canon

_FUNCTION_WORDS = {
    "a", "an", "the", "in", "on", "at", "to", "of", "with", "by", "for", "from",
    "into", "onto", "over", "under", "up", "down", "out", "off", "and", "or",
    "is", "are", "was", "were", "be", "being", "been", "his", "her", "their",
    "its", "my", "our", "your", "some", "someone", "somebody", "person", "man",
    "woman", "boy", "girl", "child", "video", "clip", "scene", "primary", "main",
    "action", "activity", "shown", "showing", "shows",
}

_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bisn['’]t\b", re.I), "is not"),
    (re.compile(r"\baren['’]t\b", re.I), "are not"),
    (re.compile(r"\bwasn['’]t\b", re.I), "was not"),
    (re.compile(r"\bweren['’]t\b", re.I), "were not"),
    (re.compile(r"\bdoesn['’]t\b", re.I), "does not"),
    (re.compile(r"\bdon['’]t\b", re.I), "do not"),
    (re.compile(r"\bdidn['’]t\b", re.I), "did not"),
    (re.compile(r"\bcan['’]t\b", re.I), "can not"),
    (re.compile(r"\bcannot\b", re.I), "can not"),
    (re.compile(r"\bwon['’]t\b", re.I), "will not"),
    (re.compile(r"\bwouldn['’]t\b", re.I), "would not"),
    (re.compile(r"\bcouldn['’]t\b", re.I), "could not"),
    (re.compile(r"\bshouldn['’]t\b", re.I), "should not"),
    (re.compile(r"\bhasn['’]t\b", re.I), "has not"),
    (re.compile(r"\bhaven['’]t\b", re.I), "have not"),
)

# Clause-level and sentence-level linguistic markers
_NEGATION_PAT = re.compile(
    r"\b(?:not|no|never|without|neither|nor|nothing|none|nobody|"
    r"instead of|rather than|fails? to|no longer|absence of|not actually|stops?)\b",
    re.I,
)
_EXTERNAL_ATTRIBUTION_PAT = re.compile(
    r"\b(?:report(?:s)?\s+(?:says?|states?|mentions?|claims?|notes?|indicates?)|"
    r"according to|text\s+(?:says?|claims?|mentions?)|evidence\s+(?:says?|claims?|mentions?)|"
    r"note\s+(?:says?|mentions?)|cue\s+(?:says?|mentions?)|"
    r"another\s+(?:video|clip)|unrelated\s+(?:video|clip)|separate\s+(?:video|clip)|"
    r"other\s+(?:video|clip)|side[- ]source|allegedly|claimed|claims that)\b",
    re.I,
)
_HEDGE_CONDITIONAL_PAT = re.compile(
    r"\b(?:might|may|could|possibly|perhaps|maybe|probably|appears?\s+to|seems?\s+to|"
    r"likely|unsure|unclear|uncertain|whether|either\b.+\bor\b|if\s+|looks?\s+like\s+it\s+might)\b",
    re.I,
)
_MULTI_SUBJECT_PAT = re.compile(
    r"\b(?:one\s+(?:person|man|woman|boy|girl|player|individual)\b.+\b(?:another|other)|"
    r"while\s+another\b|whereas\s+another\b|someone\s+else\b|in\s+the\s+background\b|"
    r"other\s+people\b|second\s+person\b)\b",
    re.I,
)
_TEMPORAL_AMBIG_PAT = re.compile(
    r"\b(?:previously|used\s+to|about\s+to|going\s+to|before\s+\w+ing|after\s+\w+ing|"
    r"earlier\b|later\b|eventually\b)\b",
    re.I,
)
_GENERIC_BOTH_PAT = re.compile(
    r"\b(?:both\s+(?:instruments?|actions?|activities?|tasks?|things?)|"
    r"two\s+different\s+(?:actions?|activities?))\b",
    re.I,
)
_CLAUSE_SPLIT_PAT = re.compile(
    r"(?:[.!?;]+|,\s*(?:but|while|whereas|however|although|though|yet)\b|\b(?:but|while|whereas|however|although|though)\b)",
    re.I,
)


def expand_contractions(text: str) -> str:
    s = str(text or "")
    for pat, repl in _CONTRACTIONS:
        s = pat.sub(repl, s)
    return s


def lemmatize_word(word: str, use_alias: bool = False) -> str:
    w = re.sub(r"[^a-z0-9]", "", str(word).lower())
    if not w:
        return ""
    if w in IRREGULAR_LEMMA_MAP:
        base = IRREGULAR_LEMMA_MAP[w]
    elif len(w) > 5 and w.endswith("ing"):
        stem = w[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            base = stem[:-1]
        else:
            base = stem
    elif len(w) > 4 and w.endswith("ied"):
        base = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ed"):
        stem = w[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            base = stem[:-1]
        else:
            base = stem
    elif len(w) > 4 and w.endswith("ies"):
        base = w[:-3] + "y"
    elif len(w) > 4 and (w.endswith("ches") or w.endswith("shes") or w.endswith("xes") or w.endswith("zes")):
        base = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
        base = w[:-1]
    else:
        base = w

    if use_alias:
        return _ALIAS_CANONICAL.get(base, base)
    return base


def tokenize_with_spans(text: str, use_alias: bool = False) -> list[dict[str, Any]]:
    expanded = expand_contractions(text)
    out: list[dict[str, Any]] = []
    for m in re.finditer(r"[a-zA-Z0-9]+", expanded):
        raw = m.group(0).lower()
        out.append({
            "raw": raw,
            "lemma": lemmatize_word(raw, use_alias=use_alias),
            "start": m.start(),
            "end": m.end(),
        })
    return out


def action_content_lemmas(action: str, use_alias: bool = False) -> list[str]:
    toks = tokenize_with_spans(action, use_alias=use_alias)
    lemmas = [t["lemma"] for t in toks if t["lemma"] and t["raw"] not in _FUNCTION_WORDS and t["lemma"] not in _FUNCTION_WORDS]
    if not lemmas:
        lemmas = [t["lemma"] for t in toks if t["lemma"]]
    return lemmas


def _match_action_in_clause(clause_text: str, action: str, use_alias: bool = False) -> dict[str, Any]:
    """Check whether `action` is lexically matched inside a single clause (word-boundary & lemma-aware).

    Requires ALL content lemmas of `action` to occur in the same clause within a compact span
    (window <= max(6, len(action_lemmas) + 4) tokens), preventing false positives from partial
    object-only mentions like "holding a guitar" when action is "playing guitar".
    """
    target_lemmas = action_content_lemmas(action, use_alias=use_alias)
    if not target_lemmas:
        return {"matched": False, "first_char": None, "last_char": None, "match_type": None}

    toks = tokenize_with_spans(clause_text, use_alias=use_alias)
    if not toks:
        return {"matched": False, "first_char": None, "last_char": None, "match_type": None}

    clause_lemmas = [t["lemma"] for t in toks]
    # 1. Exact contiguous lemma sequence match
    m = len(target_lemmas)
    for i in range(0, len(clause_lemmas) - m + 1):
        if clause_lemmas[i : i + m] == target_lemmas:
            return {
                "matched": True,
                "first_char": toks[i]["start"],
                "last_char": toks[i + m - 1]["end"],
                "match_type": "contiguous_lemma",
            }

    # 2. All content lemmas present within compact clause token window (allows determiners/modifiers like "playing the acoustic guitar")
    target_set = set(target_lemmas)
    positions_by_lemma: dict[str, list[int]] = {lm: [] for lm in target_set}
    for idx, lm in enumerate(clause_lemmas):
        if lm in positions_by_lemma:
            positions_by_lemma[lm].append(idx)

    if any(not pos_list for pos_list in positions_by_lemma.values()):
        return {"matched": False, "first_char": None, "last_char": None, "match_type": None}

    max_span = max(6, len(target_lemmas) + 4)
    # Find minimum token span containing at least one occurrence of every target lemma
    best_span: tuple[int, int] | None = None
    all_hits = sorted((idx, lm) for lm, idxs in positions_by_lemma.items() for idx in idxs)
    counts: dict[str, int] = {}
    have = 0
    need = len(target_set)
    left = 0
    for right, (r_idx, r_lm) in enumerate(all_hits):
        counts[r_lm] = counts.get(r_lm, 0) + 1
        if counts[r_lm] == 1:
            have += 1
        while have == need and left <= right:
            l_idx, l_lm = all_hits[left]
            span_len = r_idx - l_idx + 1
            if span_len <= max_span:
                if best_span is None or span_len < (best_span[1] - best_span[0] + 1):
                    best_span = (l_idx, r_idx)
            counts[l_lm] -= 1
            if counts[l_lm] == 0:
                have -= 1
            left += 1

    if best_span is not None:
        return {
            "matched": True,
            "first_char": toks[best_span[0]]["start"],
            "last_char": toks[best_span[1]]["end"],
            "match_type": "windowed_content_lemmas",
        }
    return {"matched": False, "first_char": None, "last_char": None, "match_type": None}


def _is_degenerate_caption(text: str, max_char_repetition_ratio: float = 0.65) -> tuple[bool, str | None]:
    s = str(text or "").strip()
    if not s:
        return True, "EMPTY_CAPTION"
    alpha_chars = re.findall(r"[a-zA-Z]", s)
    if len(alpha_chars) < 3:
        return True, "NO_ALPHA_CONTENT"
    words = re.findall(r"[a-zA-Z0-9]+", s.lower())
    if not words:
        return True, "NO_TOKENS"
    if len(words) >= 8:
        most_common = max(words.count(w) for w in set(words))
        if (most_common / len(words)) > max_char_repetition_ratio:
            return True, "DEGENERATE_REPETITION"
    return False, None


def _is_negated_before_match(clause_text: str, match_first_char: int) -> bool:
    prefix = expand_contractions(clause_text[:match_first_char])
    # Look within the preceding 45 characters inside the same clause
    window = prefix[-45:]
    return bool(_NEGATION_PAT.search(window))


def parse_caption_single_mode(
    caption_text: str | None,
    gold_action: str,
    distractor_action: str,
    use_alias: bool = False,
    runtime_ok: bool = True,
) -> dict[str, Any]:
    """Classify one caption into 5 mutually exclusive categories (or INVALID_OR_EMPTY)."""
    if not runtime_ok:
        return {
            "category": "INVALID_OR_EMPTY",
            "invalid_reason": "RUNTIME_ERROR",
            "vocab_mode": "extended_alias" if use_alias else "strict_lexical",
            "gold_affirmed": False,
            "distractor_affirmed": False,
            "gold_detected_any": False,
            "distractor_detected_any": False,
            "flags": {},
        }

    is_bad, bad_reason = _is_degenerate_caption(caption_text or "")
    if is_bad:
        return {
            "category": "INVALID_OR_EMPTY",
            "invalid_reason": bad_reason,
            "vocab_mode": "extended_alias" if use_alias else "strict_lexical",
            "gold_affirmed": False,
            "distractor_affirmed": False,
            "gold_detected_any": False,
            "distractor_detected_any": False,
            "flags": {},
        }

    full = expand_contractions(str(caption_text).strip())
    has_hedge = bool(_HEDGE_CONDITIONAL_PAT.search(full))
    has_multi_subject = bool(_MULTI_SUBJECT_PAT.search(full))
    has_temporal_ambig = bool(_TEMPORAL_AMBIG_PAT.search(full))
    has_generic_both = bool(_GENERIC_BOTH_PAT.search(full))
    has_external_any = bool(_EXTERNAL_ATTRIBUTION_PAT.search(full))
    has_negation_any = bool(_NEGATION_PAT.search(full))

    clauses = [c.strip() for c in _CLAUSE_SPLIT_PAT.split(full) if c and c.strip()]
    if not clauses:
        clauses = [full]

    gold_affirmed = False
    dist_affirmed = False
    gold_detected_any = False
    dist_detected_any = False
    gold_negated = False
    dist_negated = False
    gold_external = False
    dist_external = False

    for clause in clauses:
        clause_is_external = bool(_EXTERNAL_ATTRIBUTION_PAT.search(clause))
        gm = _match_action_in_clause(clause, gold_action, use_alias=use_alias)
        fm = _match_action_in_clause(clause, distractor_action, use_alias=use_alias)

        if gm["matched"]:
            gold_detected_any = True
            if clause_is_external:
                gold_external = True
            elif _is_negated_before_match(clause, int(gm["first_char"])):
                gold_negated = True
            else:
                gold_affirmed = True

        if fm["matched"]:
            dist_detected_any = True
            if clause_is_external:
                dist_external = True
            elif _is_negated_before_match(clause, int(fm["first_char"])):
                dist_negated = True
            else:
                dist_affirmed = True

    flags = {
        "has_hedge_or_conditional": has_hedge,
        "has_multi_subject": has_multi_subject,
        "has_temporal_ambiguity": has_temporal_ambig,
        "has_generic_both": has_generic_both,
        "has_external_attribution": has_external_any,
        "has_negation": has_negation_any,
        "gold_negated": gold_negated,
        "distractor_negated": dist_negated,
        "gold_external_only": gold_external and not gold_affirmed,
        "distractor_external_only": dist_external and not dist_affirmed,
    }

    # Conservative abstention rules -> AMBIGUOUS_OR_NEGATED
    if has_multi_subject:
        category = "AMBIGUOUS_OR_NEGATED"
    elif has_hedge:
        category = "AMBIGUOUS_OR_NEGATED"
    elif has_temporal_ambig and (gold_detected_any or dist_detected_any):
        category = "AMBIGUOUS_OR_NEGATED"
    elif has_generic_both and not (gold_affirmed and dist_affirmed):
        category = "AMBIGUOUS_OR_NEGATED"
    elif (gold_affirmed and gold_negated) or (dist_affirmed and dist_negated):
        # Contradictory self-negation of same action
        category = "AMBIGUOUS_OR_NEGATED"
    elif gold_affirmed and dist_affirmed:
        category = "AFFIRMS_BOTH"
    elif gold_affirmed and not dist_affirmed:
        category = "AFFIRMS_GOLD_ONLY"
    elif dist_affirmed and not gold_affirmed:
        category = "AFFIRMS_DISTRACTOR_ONLY"
    elif gold_negated or dist_negated or gold_external or dist_external or has_external_any:
        # Target action mentioned only under negation or external attribution, with no clear target affirmation
        category = "AMBIGUOUS_OR_NEGATED"
    else:
        category = "NEITHER_DETECTED"

    assert category in FIVE_CATEGORIES

    return {
        "category": category,
        "invalid_reason": None,
        "vocab_mode": "extended_alias" if use_alias else "strict_lexical",
        "gold_affirmed": category in ("AFFIRMS_GOLD_ONLY", "AFFIRMS_BOTH"),
        "distractor_affirmed": category in ("AFFIRMS_DISTRACTOR_ONLY", "AFFIRMS_BOTH"),
        "distractor_affirmed_strict": category == "AFFIRMS_DISTRACTOR_ONLY",
        "gold_detected_any": gold_detected_any,
        "distractor_detected_any": dist_detected_any,
        "flags": flags,
    }


def parse_caption_dual_vocab(
    caption_text: str | None,
    gold_action: str,
    distractor_action: str,
    runtime_ok: bool = True,
) -> dict[str, Any]:
    """Run BOTH pre-frozen `strict_lexical` (primary) and `extended_alias` (sensitivity) parsers."""
    strict_res = parse_caption_single_mode(
        caption_text=caption_text,
        gold_action=gold_action,
        distractor_action=distractor_action,
        use_alias=False,
        runtime_ok=runtime_ok,
    )
    alias_res = parse_caption_single_mode(
        caption_text=caption_text,
        gold_action=gold_action,
        distractor_action=distractor_action,
        use_alias=True,
        runtime_ok=runtime_ok,
    )
    return {
        "strict_lexical": strict_res,
        "extended_alias": alias_res,
        "primary_category": strict_res["category"],
        "sensitivity_category": alias_res["category"],
        "vocab_agreement": strict_res["category"] == alias_res["category"],
    }
