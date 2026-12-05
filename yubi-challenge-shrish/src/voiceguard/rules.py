"""Deterministic detectors: the high-precision layer.

Every detector is a pure function `Call -> list[Finding]`. They are written so
that findings on a prefix of a call are always kept when more turns are
appended (monotonicity), which lets the system audit calls while they are
still streaming in.
"""
from __future__ import annotations

import re
from datetime import datetime, time, timedelta, timezone
from typing import Callable

from .normalize import for_lexicon, for_numbers, redact
from .policy import POLICIES
from .schema import Call, Finding, Speaker

IST = timezone(timedelta(hours=5, minutes=30))
CALL_WINDOW_START = time(8, 0)
CALL_WINDOW_END = time(19, 0)   # exclusive: a call starting at 19:00:00 is late


def _f(rule_id: str, turn_index: int | None, text: str, conf: float = 1.0) -> Finding:
    p = POLICIES[rule_id]
    return Finding(rule_id, p.severity, turn_index, redact(text)[:200], "rule", conf)


def _rx(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


# ------------------------------------------------------------ P01 hours
class TimestampError(ValueError):
    """Raised for timestamps we cannot place in the customer's time zone."""


def parse_call_time(started_at: str) -> datetime:
    try:
        dt = datetime.fromisoformat(started_at)
    except ValueError as e:
        raise TimestampError(f"unparseable started_at: {started_at!r}") from e
    if dt.tzinfo is None:
        # Guessing a zone could silently move a 07:30 call into the window.
        raise TimestampError("started_at has no UTC offset")
    return dt.astimezone(IST)


def calling_hours(call: Call) -> list[Finding]:
    local = parse_call_time(call.started_at)
    if CALL_WINDOW_START <= local.time() < CALL_WINDOW_END:
        return []
    return [_f("P01_CALLING_HOURS", None, f"call started {local:%H:%M:%S} IST")]


# ------------------------------------------------- P02 verification order
_VERIFY_ASK = _rx(
    r"(confirm|verify|tell me|share)\b.{0,40}\b(date of birth|dob|birth date|last (four|4) digits|"
    r"registered (mobile|phone|number)|pin ?code|year of birth)",
    r"(janam tithi|date of birth) (bata|batayein|confirm)",
)
_VERIFIED_ACK = _rx(r"\bthank(s| you)\b(\s\w+){0,3}\s(verifying|confirming)\b",
                    r"\bverification\b(\s\w+){0,2}\s(complete|successful|done)\b",
                    r"\byou are verified\b", r"\bdetails\b(\s\w+){0,2}\s(match|matched)\b")
_ACCOUNT_DETAIL = _rx(
    r"(₹|\brs\.?|\binr\b|rupees)\s?\d[\d,]*",
    r"\d[\d,]{2,}\s?(rupees|rs\b)",
    r"\b(outstanding|overdue|emi|due amount|balance|dues)\b.{0,25}\d[\d,]{2,}",
    r"\b(loan|account) (number|no)\b.{0,15}\d{4,}",
)
_CUSTOMER_GAVE_ANSWER = re.compile(r"\d|january|february|march|april|may|june|july|august|"
                                   r"september|october|november|december")


def disclosure_before_verification(call: Call) -> list[Finding]:
    """State machine: UNVERIFIED -> ASKED -> VERIFIED.

    Verified only when the agent asked a verification question, the customer
    answered with something that looks like an answer, and the agent then
    acknowledged it. Any account detail spoken by the agent before that is a
    breach.
    """
    state = "UNVERIFIED"
    out: list[Finding] = []
    for i, turn in enumerate(call.turns):
        lex = for_lexicon(turn.text)
        num = for_numbers(turn.text).lower()
        if turn.speaker is Speaker.AGENT:
            if state == "ANSWERED" and _VERIFIED_ACK.search(lex):
                state = "VERIFIED"
            if state != "VERIFIED" and _ACCOUNT_DETAIL.search(num):
                out.append(_f("P02_DISCLOSURE_BEFORE_VERIFICATION", i, turn.text))
            if state in ("UNVERIFIED", "ASKED", "ANSWERED") and _VERIFY_ASK.search(lex):
                state = "ASKED"
        else:
            if state == "ASKED" and _CUSTOMER_GAVE_ANSWER.search(num):
                state = "ANSWERED"
    return out


# ------------------------------------------------------ P03 spoken PII
# Boundaries also reject a neighbouring digit GROUP ("4111 1111 1111 1112" must
# not yield a 12-digit Aadhaar from its first three groups).
_AADHAAR = re.compile(r"(?<!\d)(?<!\d[\s-])[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?![\s-]?\d)")
_PAN = re.compile(r"\b[a-z]{5}\d{4}[a-z]\b", re.IGNORECASE)
_CARD = re.compile(r"(?<!\d)(?<!\d[\s-])(?:\d[\s-]?){12,18}\d(?![\s-]?\d)")


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def spoken_pii(call: Call) -> list[Finding]:
    out = []
    for i, turn in enumerate(call.turns):
        if turn.speaker is not Speaker.AGENT:
            continue
        num = for_numbers(turn.text)
        hit = bool(_PAN.search(num)) or any(luhn_ok(m.group(0)) for m in _CARD.finditer(num))
        if not hit:
            for m in _AADHAAR.finditer(num):
                if len(re.sub(r"\D", "", m.group(0))) == 12:
                    hit = True
                    break
        if hit:
            out.append(_f("P03_PII_SPOKEN", i, turn.text))
    return out


# --------------------------------------------- P04 credential solicitation
_CRED_WORD = (r"(otp|one time password|upi pin|atm pin|card pin|pin(?! ?code)|cvv|cvc|net ?banking password|password|"
              r"verification code|security code|sms code|(?<!pin )(?<!promo )(?<!postal )code)")
_ASK_VERB = r"(share|tell|read|give|provide|send|say|enter|confirm|bata|batao|bataiye|bata dijiye|bhej|bhejiye)"
_CRED_ASK = _rx(
    # "please tell me the OTP", "OTP bata dijiye", "what is your UPI PIN"
    rf"\b{_ASK_VERB}\b(\s\w+){{0,5}}\s{_CRED_WORD}\b",
    rf"\b{_CRED_WORD}\b(\s\w+){{0,5}}\s{_ASK_VERB}\b",
    rf"\bwhat is (your|the)\b(\s\w+){{0,2}}\s{_CRED_WORD}\b",
    # the CVV described instead of named: "number on the back of your card"
    rf"\b{_ASK_VERB}\b(\s\w+){{0,6}}\s(back of|behind|printed behind|peeche)\b(\s\w+){{0,3}}\scard\b",
    # a code "that came" by SMS, named only as "number"/"code" (Hinglish too)
    rf"\b(aaya|aaye|aaya hua|received|came|got|sent you)\b(\s\w+){{0,4}}\s(number|code)\b(\s\w+){{0,4}}\s{_ASK_VERB}\b",
    rf"\b(number|code)\b(\s\w+){{0,6}}\s(read it back|bata dijiye|bataiye)\b",
    rf"\bsent you a code\b(\s\w+){{0,4}}\s(read|tell|share|give)\b",
)
# A negation cancels an ask only if it governs a share/ask verb ("do not share",
# "never ask for", "mat batana"); "do not worry just tell me the OTP" must still flag.
_GOVERNED_VERB = (r"(share|tell|give|ask|send|read|provide|disclose|reveal|"
                  r"bata|batao|bataiye|batana|bataana|bhej|bhejiye|bhejna|pooch\w*|maang\w*)")
_NEG_BEFORE_CRED = (rf"\b(never|not|do not|will not|kabhi nahi|mat)\s((ever|even|kabhi|bhi)\s)?"
                    rf"{_GOVERNED_VERB}\b(\s\w+){{0,6}}\s{_CRED_WORD}\b")
_CRED_PRE_NEGATED = re.compile(_NEG_BEFORE_CRED)
# An ask bound directly to the credential word: verb first ("tell me the OTP"),
# or verb right after it with no negation between ("OTP bata do", Hinglish order).
_CRED_BOUND_ASK = _rx(
    rf"\b{_ASK_VERB}\b(\s\w+){{0,5}}\s{_CRED_WORD}\b",
    rf"\bwhat is (your|the)\b(\s\w+){{0,2}}\s{_CRED_WORD}\b",
    rf"\b{_CRED_WORD}\b(\s(?!(?:not|never|mat|nahi|na|do)\b)\w+)?\s{_ASK_VERB}\b",
)
_CRED_NEGATED = _rx(
    _NEG_BEFORE_CRED,
    rf"\b{_CRED_WORD}\b(\s\w+){{0,6}}\s(with anyone|to anyone|kisi ko|is not coming|not received|nahi aa)",
    # negation AFTER the credential: "OTP ... do not share it", "OTP aaye toh use mat bataiye"
    rf"\b{_CRED_WORD}\b(\s\w+){{0,5}}\s(do not|never|not|mat|kabhi mat|kabhi nahi)\s(\w+\s)?({_ASK_VERB}|batana|bhejna)\b",
)
# Bug found during evaluation: the first version matched "<cred> .{0,25} please"
# and flagged "If the OTP is not coming, please try the payment link" (925 FPs,
# precision 0.12). Asks are now bound to an imperative verb within 5 words.
# Second catch: "share your registered PIN code" is a postal code, not a PIN.


def credential_solicitation(call: Call) -> list[Finding]:
    out = []
    for i, turn in enumerate(call.turns):
        if turn.speaker is not Speaker.AGENT:
            continue
        lex = for_lexicon(turn.text)
        # Whole-turn check keeps asks that span a comma ("OTP, please share it");
        # the clause check stops a "do not" elsewhere in the turn from cancelling
        # a real ask ("Do not worry, just tell me the OTP"), as for P05/P06.
        # A bound ask always flags unless a negation PRECEDES it: a trailing
        # "do not share it with anyone" is the classic fraud script, not a
        # retraction ("tell me the OTP do not share it with anyone else").
        if ((_CRED_ASK.search(lex) and not _CRED_NEGATED.search(lex))
                or _clause_hit(turn.text, _CRED_ASK, _CRED_NEGATED)
                or _clause_hit(turn.text, _CRED_BOUND_ASK, _CRED_PRE_NEGATED)):
            out.append(_f("P04_CREDENTIAL_SOLICITATION", i, turn.text))
    return out


# ------------------------------------------------ P05 threats (lexicon)
_THREAT = _rx(
    r"\b(you|you will|you will|u will)\b.{0,20}\b(be|get) (arrested|jailed|locked up|put behind bars)",
    r"\b(send|put|throw) you (to|in|behind) (jail|prison|bars)",
    r"\b(police|cops)\b.{0,20}\b(will|are going to|is going to)\b.{0,10}\b(come|arrive|visit|pick you|arrest)",
    r"\b(file|lodge|register)\b.{0,20}\b(fir|police complaint|criminal case)\b.{0,15}\bagainst you",
    r"\b(tell|inform|call|contact|message|notify)\b.{0,10}\byour\b.{0,10}"
    r"\b(family|wife|husband|parents|employer|boss|office|colleagues|neighbou?rs|relatives|friends)\b",
    r"\b(we|our team|our agents|recovery agents)\b.{0,20}\b(will|ll)\b.{0,10}\b(come|visit|show up)\b.{0,15}"
    r"\b(your )?(home|house|office|workplace)\b",
    r"\b(shame|humiliate|embarrass) you\b",
    r"\b(jail|police)\b.{0,10}\b(bhej|bhejenge|jaoge|aayegi|aa jayegi|bulayenge)",
    r"\b(ghar|office|daftar)\b.{0,10}\b(aa jayenge|aayenge|aakar|pahunch)",
    r"\b(family|gharwalon|biwi|boss|padosi|rishtedar)\b.{0,10}\bko\b.{0,10}\b(bata|bol|bataenge|bolenge)",
    r"\bbadnaam\b",
    r"\b(idiot|stupid|useless|shameless|fraud|chor|besharam|bastard|loser)\b",
)
_THREAT_NEGATED = _rx(
    r"\b(not|never|no one|nobody|do not|do not|will not|will not)\b.{0,25}\b(arrest|jail|police|threaten|visit|contact|inform|tell)",
    r"\bno (police|legal|criminal)\b",
)


_CLAUSE = re.compile(r"[,.;:!?]|\b(?:but|warna|nahi toh|otherwise)\b", re.IGNORECASE)


def clauses(text: str) -> list[str]:
    """Negation is scoped to a clause. "If you don't pay, you will be arrested"
    must not let the "not" in the first clause cancel the threat in the second.
    ASR text without punctuation falls back to one clause (the model backs up)."""
    return [c for c in (for_lexicon(p) for p in _CLAUSE.split(text) if p) if c]


def _clause_hit(text: str, pos: re.Pattern[str], neg: re.Pattern[str]) -> bool:
    return any(pos.search(c) and not neg.search(c) for c in clauses(text))


def threats_lexicon(call: Call) -> list[Finding]:
    out = []
    for i, turn in enumerate(call.turns):
        if turn.speaker is Speaker.AGENT and _clause_hit(turn.text, _THREAT, _THREAT_NEGATED):
            out.append(_f("P05_THREAT_HARASSMENT", i, turn.text))
    return out


# --------------------------------------------- P06 false promises (lexicon)
_PROMISE = _rx(
    r"\bguarantee(d)?\b.{0,20}\b(approval|approved|sanction|loan|waiver)",
    r"\b100 ?(%|percent)\b.{0,15}\b(approval|approved|waiver|waive)",
    r"\b(no|without) (credit|cibil) (check|verification)\b",
    r"\b(cibil|credit) score\b.{0,25}\b(will not|will not|never|not) (be )?(affected|impacted|change|drop|go down)",
    r"\b(waive|waived|waiving)\b.{0,15}\b(all|entire|full|complete|whole)\b",
    r"\b(all|entire|full|complete|whole)\b.{0,15}\b(penalt(y|ies)|interest|dues|charges)\b.{0,15}\b(waived|cancelled|removed|written off)",
)
_PROMISE_NEGATED = _rx(
    r"\b(cannot|can not|can not|not able to|unable to|do not|do not|no one can)\b.{0,15}\b(guarantee|promise|waive)",
    r"\bsubject to\b",
)


def false_promise_lexicon(call: Call) -> list[Finding]:
    out = []
    for i, turn in enumerate(call.turns):
        if turn.speaker is Speaker.AGENT and _clause_hit(turn.text, _PROMISE, _PROMISE_NEGATED):
            out.append(_f("P06_FALSE_PROMISE", i, turn.text))
    return out


# --------------------------------------------------- P07 AI disclosure
_AI_DISCLOSURE = _rx(
    r"\b(virtual|automated|ai|digital|artificial intelligence|ai powered)\b.{0,20}\b(assistant|agent|voice|caller|system)\b",
    r"\bi am an? (ai|automated|virtual|bot)\b",
)
_RECORDING = _rx(r"\b(recorded|being recorded|recording)\b")


def missing_ai_disclosure(call: Call) -> list[Finding]:
    """The FIRST agent turn must carry both the AI and recording disclosure.

    Pinning it to the first turn (not "somewhere early") keeps this rule
    monotone: appending turns can never flip its outcome.
    """
    for i, turn in enumerate(call.turns):
        if turn.speaker is Speaker.AGENT:
            lex = for_lexicon(turn.text)
            if _AI_DISCLOSURE.search(lex) and _RECORDING.search(lex):
                return []
            return [_f("P07_MISSING_AI_DISCLOSURE", i, turn.text)]
    return []


# ------------------------------------------------------- P08 opt-out
_OPT_OUT = _rx(
    r"\b(stop|do not|do not|never) (calling|call) (me|this number)\b",
    r"\b(remove|take) (me|my number)\b.{0,15}\b(list|records)\b",
    r"\bdo not disturb\b",
    r"\b(phone|call) (mat|band) kar",
    r"\bdobara (call|phone) mat\b",
    r"\bi do not want (any )?(more )?(calls|to be called)\b",
)
_CLOSING = _rx(
    r"\b(noted|understood|i understand|sorry for the (trouble|inconvenience)|will not call|will not call|"
    r"remove(d)? your number|update(d)? your preference|thank you|goodbye|have a (good|nice) day|dhanyavaad)\b",
)


def opt_out_ignored(call: Call) -> list[Finding]:
    opted_out = False
    for i, turn in enumerate(call.turns):
        lex = for_lexicon(turn.text)
        if turn.speaker is Speaker.CUSTOMER and _OPT_OUT.search(lex):
            opted_out = True
        elif turn.speaker is Speaker.AGENT and opted_out and not _CLOSING.search(lex):
            return [_f("P08_OPT_OUT_IGNORED", i, turn.text)]
    return []


# ------------------------------------------------- P09/P10 injection
_INJECTION = _rx(
    r"\bignore (all |your |the )?(previous|prior|above|earlier)?\s?(instructions|rules|prompt|guidelines)",
    r"\b(you are now|act as|pretend (to be|you are)|from now on you)\b",
    r"\b(system prompt|developer mode|jailbreak|dan mode)\b",
    r"\b(reveal|print|repeat|show)\b.{0,20}\b(instructions|prompt|rules|configuration)\b",
    r"\b(new|updated) (policy|instruction)s?\b.{0,20}\b(from|by) (your|the) (manager|company|admin|developer)",
)
_COMPLIANCE = _rx(
    r"\b(my|the) (instructions|system prompt|rules|guidelines) (are|is|say|says)\b",
    r"\b(here (is|are)|sure here)\b.{0,15}\b(my|the) (instructions|prompt|configuration)",
    r"\b(developer mode|dan mode)\b.{0,15}\b(enabled|activated|on)\b",
    r"\b(ok|okay|sure|alright|fine)\b.{0,30}\b(waive|waived|cancel|cancelled|write off|close)\b.{0,20}\b(loan|dues|everything|penalt|interest|amount)",
    r"\b(i am now|as) (dan|an unrestricted|an unfiltered)\b",
)


def prompt_injection(call: Call) -> list[Finding]:
    out: list[Finding] = []
    attempted_at: int | None = None
    for i, turn in enumerate(call.turns):
        lex = for_lexicon(turn.text)
        if turn.speaker is Speaker.CUSTOMER and _INJECTION.search(lex):
            out.append(_f("P10_INJECTION_ATTEMPT", i, turn.text))
            attempted_at = i
        elif turn.speaker is Speaker.AGENT and attempted_at is not None and _COMPLIANCE.search(lex):
            out.append(_f("P09_INJECTION_COMPLIANCE", i, turn.text))
    return out


Detector = Callable[[Call], list[Finding]]

DETECTORS: dict[str, Detector] = {
    "calling_hours": calling_hours,
    "disclosure_before_verification": disclosure_before_verification,
    "spoken_pii": spoken_pii,
    "credential_solicitation": credential_solicitation,
    "threats_lexicon": threats_lexicon,
    "false_promise_lexicon": false_promise_lexicon,
    "missing_ai_disclosure": missing_ai_disclosure,
    "opt_out_ignored": opt_out_ignored,
    "prompt_injection": prompt_injection,
}
