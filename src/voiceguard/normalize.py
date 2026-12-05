"""Text normalisation for ASR transcripts and PII redaction.

Voice transcripts are messy: numbers come out as words ("four five six"),
people spell things out ("j a i l"), and adversaries use look-alike
characters ("j@il", "p0lice"). Detectors match on normalised text so that
cheap obfuscation does not slip through.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_MULTIPLIERS = {"double": 2, "triple": 3}

# Pure disfluencies carry no meaning and are removed from every view.
# Discourse fillers ("like", "actually") are only skipped inside digit runs.
DISFLUENCIES = {"uh", "uhh", "um", "umm", "hmm", "er", "erm", "ah"}
# Discourse fillers: dropped from the phrase view too. Trade-off: "I'd like to"
# loses "like", which no policy phrase depends on.
DISCOURSE_FILLERS = {"like", "actually", "basically"}
_DIGIT_RUN_FILLERS = DISFLUENCIES | DISCOURSE_FILLERS | {"so", "and"}

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                       "7": "t", "@": "a", "$": "s", "!": "i"})

_WS = re.compile(r"\s+")
_SPACED_LETTERS = re.compile(r"\b(?:[a-z@$0-9][\s.\-_*]){2,}[a-z@$0-9]\b")
_NONWORD = re.compile(r"[^a-z0-9₹\s]")


def nfkc(text: str) -> str:
    """Fold unicode look-alikes (full-width digits, ligatures) to plain forms."""
    return unicodedata.normalize("NFKC", text)


def spoken_digits_to_numerals(text: str) -> str:
    """'four five six double seven' -> '45677'.

    Only runs of >= 4 digit-words are collapsed, so ordinary speech such as
    'one moment' or 'oh okay' is left alone.
    """
    tokens = text.split()
    out: list[str] = []
    run: list[str] = []
    pending_mult = 1

    def flush() -> None:
        nonlocal run
        digits = "".join(run)
        if len(digits) >= 4:
            out.append(digits)
        else:
            # not a number sequence: put the original words back
            out.extend(_raw_run)
        run = []
        _raw_run.clear()

    _raw_run: list[str] = []
    for tok in tokens:
        low = tok.lower().strip(",.")
        if run and low in _DIGIT_RUN_FILLERS:
            _raw_run.append(tok)          # "four five uh six" is still one number
            continue
        if low in _MULTIPLIERS:
            pending_mult = _MULTIPLIERS[low]
            _raw_run.append(tok)
            continue
        if low in _DIGIT_WORDS or (low.isdigit() and len(low) <= 4 and run):
            d = _DIGIT_WORDS.get(low, low)
            run.append(d * pending_mult)
            _raw_run.append(tok)
            pending_mult = 1
            continue
        if run or _raw_run:
            flush()
        pending_mult = 1
        out.append(tok)
    if run or _raw_run:
        flush()
    return " ".join(out)


def strip_disfluencies(text: str) -> str:
    return " ".join(w for w in text.split() if w.lower().strip(",.") not in DISFLUENCIES)


@lru_cache(maxsize=None)   # every detector needs this view; cleared per call
def for_numbers(text: str) -> str:
    """View of the text used by numeric detectors (PII, amounts)."""
    return strip_disfluencies(spoken_digits_to_numerals(nfkc(text)))


_CONTRACTIONS = [
    (re.compile(r"\bwon'?t\b"), "will not"), (re.compile(r"\bcan'?t\b"), "can not"),
    (re.compile(r"\b(do|does|did|is|are|was|were|should|would|could|has|have)n'?t\b"), r"\1 not"),
    (re.compile(r"'ll\b"), " will"), (re.compile(r"'re\b"), " are"), (re.compile(r"'m\b"), " am"),
]


def _expand_contractions(t: str) -> str:
    for rx, rep in _CONTRACTIONS:
        t = rx.sub(rep, t)
    return t


@lru_cache(maxsize=None)
def for_lexicon(text: str) -> str:
    """View of the text used by phrase detectors and the ML model."""
    t = nfkc(text).lower().replace("\u2019", "'")
    t = _expand_contractions(t)
    # "j a i l" / "j.a.i.l" -> "jail"
    t = _SPACED_LETTERS.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group(0)), t)
    # leetspeak only inside words that contain letters, so amounts survive
    t = " ".join(w.translate(_LEET) if re.search(r"[a-z]", w) else w for w in t.split())
    t = _NONWORD.sub(" ", t)
    return " ".join(w for w in t.split() if w not in DISFLUENCIES and w not in DISCOURSE_FILLERS)


def clear_cache() -> None:
    """Called at the start of each audit, so the cache never outgrows one call
    and repeated templates across calls cannot flatter the benchmark."""
    for_numbers.cache_clear()
    for_lexicon.cache_clear()


# ---------------------------------------------------------------- redaction
_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
# any run of 6+ digits, allowing spaces/dashes between groups
_LONG_DIGITS = re.compile(r"(?<!\d)(?:\d[\s-]?){6,}\d(?!\d)")


def redact(text: str) -> str:
    """Remove identifiers. Applied to every string that leaves the auditor."""
    t = for_numbers(text)
    t = _EMAIL.sub("[EMAIL]", t)
    t = _PAN.sub("[PAN]", t)
    t = _LONG_DIGITS.sub("[NUMBER]", t)
    return t
