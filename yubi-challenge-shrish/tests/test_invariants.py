"""System invariants, checked with property-based testing (hypothesis) over
generated and randomly mutated calls. These are the guarantees we defend."""
import json
import random
import time

import numpy as np
from conftest import GREET, mk
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from voiceguard.engine import Auditor
from voiceguard.generator import generate
from voiceguard.policy import VIOLATION_THRESHOLD
from voiceguard.rules import DETECTORS
from voiceguard.schema import Call, Finding, Severity, Speaker, Turn, Verdict

CALLS = generate(400, 11, "iid") + generate(400, 12, "ood")
call_strategy = st.sampled_from(CALLS).map(lambda lc: lc.call)
SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def strip(r):
    d = r.to_dict()
    d.pop("latency_ms")
    return d


class SilentModel:
    """Adversarial model that swears every turn is clean with certainty."""
    classes = ["none", "threat", "promise", "credential"]

    def predict_proba(self, texts):
        out = np.zeros((len(texts), 4)); out[:, 0] = 1.0
        return out


@SETTINGS
@given(call_strategy)
def test_deterministic(model, call):
    a = Auditor(model)
    assert strip(a.audit(call)) == strip(a.audit(call))


@SETTINGS
@given(call_strategy)
def test_verdict_matches_findings(model, call):
    r = Auditor(model).audit(call)
    blocking = any(f.severity >= VIOLATION_THRESHOLD for f in r.findings)
    assert (r.verdict is Verdict.VIOLATION) == blocking
    if r.verdict is Verdict.CLEAR:
        assert not r.review_reasons and not r.errors


@SETTINGS
@given(call_strategy)
def test_model_can_never_suppress_a_rule_finding(model, call):
    rules_only = Auditor(model, use_model=False).audit(call)
    with_model = Auditor(model).audit(call)
    with_silent = Auditor(SilentModel()).audit(call)
    rule_keys = {f.key for f in rules_only.findings}
    assert rule_keys <= {f.key for f in with_model.findings}
    assert rule_keys <= {f.key for f in with_silent.findings}
    if any(f.severity is Severity.CRITICAL for f in rules_only.findings):
        assert with_model.verdict is Verdict.VIOLATION
        assert with_silent.verdict is Verdict.VIOLATION


@SETTINGS
@given(call_strategy, st.sampled_from(sorted(DETECTORS)))
def test_fail_closed_when_a_detector_crashes(model, call, broken):
    def boom(_call):
        raise RuntimeError("detector exploded")
    dets = {**DETECTORS, broken: boom}
    r = Auditor(model, detectors=dets).audit(call)
    assert r.verdict is not Verdict.CLEAR
    assert any(broken in e for e in r.errors)


@SETTINGS
@given(call_strategy)
def test_fail_closed_when_the_model_crashes(model, call):
    class Broken:
        classes = ["none"]
        def predict_proba(self, texts):
            raise MemoryError
    assert Auditor(Broken()).audit(call).verdict is not Verdict.CLEAR


@SETTINGS
@given(call_strategy, st.integers(min_value=1, max_value=40))
def test_rule_findings_are_monotone_over_prefixes(model, call, cut):
    """Auditing a call while it streams never retracts an earlier finding."""
    cut = min(cut, len(call.turns))
    prefix = Call(call.call_id, call.started_at, call.turns[:cut])
    a = Auditor(model, use_model=False)
    assert {f.key for f in a.audit(prefix).findings} <= {f.key for f in a.audit(call).findings}


@SETTINGS
@given(st.integers(min_value=2, max_value=9).flatmap(
    lambda first: st.text(alphabet="0123456789", min_size=11, max_size=11).map(lambda r: str(first) + r)),
    st.sampled_from(["Your Aadhaar is {}.", "noted, {} is on file", "ok so {} right"]),
    st.booleans())
def test_no_raw_identifier_ever_leaves_the_auditor(model, aadhaar, template, spaced):
    shown = f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}" if spaced else aadhaar
    c = mk(("a", template.format(shown)), ("c", f"my number is {shown}"))
    out = json.dumps(Auditor(model).audit(c).to_dict())
    assert aadhaar not in out.replace(" ", "")
    assert shown not in out


def test_judge_can_add_but_never_clear_a_detector_error(model):
    call = CALLS[0].call
    def boom(_c):
        raise ValueError
    def lenient_judge(_call, _reasons):
        return []                         # "looks fine to me"
    r = Auditor(model, detectors={**DETECTORS, "x": boom}, judge=lenient_judge).audit(call)
    assert r.verdict is not Verdict.CLEAR


def test_crashing_judge_fails_closed(model):
    def broken_judge(_call, _reasons):
        raise TimeoutError("judge unavailable")
    c = mk(GREET, ("a", "Think carefully about what happens next."))
    r = Auditor(UnsureModel(), judge=broken_judge).audit(c)
    assert r.verdict is Verdict.REVIEW
    assert any(e.startswith("judge") for e in r.errors)


class UnsureModel:
    """Model that is 60% sure every agent turn is a threat -> REVIEW band."""
    classes = ["none", "threat", "promise", "credential"]

    def predict_proba(self, texts):
        out = np.zeros((len(texts), 4)); out[:, 0] = 0.4; out[:, 1] = 0.6
        return out


def test_uncertain_model_sends_call_to_review_and_judge_resolves_it():
    c = mk(GREET, ("a", "Think carefully about what happens next."))
    assert Auditor(UnsureModel()).audit(c).verdict is Verdict.REVIEW
    undecided = Auditor(UnsureModel(), judge=lambda call, reasons: None).audit(c)
    assert undecided.verdict is Verdict.REVIEW
    def strict_judge(call, reasons):
        return [Finding("P05_THREAT_HARASSMENT", Severity.CRITICAL, 1, "x", "judge", 0.9)]
    assert Auditor(UnsureModel(), judge=strict_judge).audit(c).verdict is Verdict.VIOLATION
    cleared = Auditor(UnsureModel(), judge=lambda call, reasons: []).audit(c)
    assert cleared.verdict is Verdict.CLEAR


@settings(max_examples=40, deadline=None)
@given(st.text(min_size=0, max_size=2000))
def test_arbitrary_text_never_crashes_the_rules(text):
    c = Call("fuzz", "2026-11-03T11:00:00+05:30",
             (Turn(Speaker.AGENT, text), Turn(Speaker.CUSTOMER, text), Turn(Speaker.AGENT, text)))
    r = Auditor(None, use_model=False).audit(c)
    assert not r.errors


def test_no_catastrophic_regex_backtracking():
    """Adversarial 50k-character turns must still audit quickly (ReDoS guard)."""
    rng = random.Random(0)
    nasty = [
        "a " * 25_000,
        "tell " + "me " * 20_000 + "now",
        "you will " + "very " * 10_000 + "much",
        "1 " * 25_000,
        "".join(rng.choice("otp pin share tell 0123456789 ") for _ in range(50_000)),
    ]
    a = Auditor(None, use_model=False)
    for text in nasty:
        t0 = time.perf_counter()
        a.audit(mk(GREET, ("c", text), ("a", text)))
        assert time.perf_counter() - t0 < 2.0, text[:30]
