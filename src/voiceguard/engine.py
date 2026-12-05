"""The auditor: combines rules, the model and (optionally) a judge into one verdict.

Decision contract (these are the invariants the test-suite proves):

1. A CRITICAL rule finding ALWAYS yields VIOLATION. Nothing downstream can
   remove a rule finding; the model and judge can only ADD findings.
2. Fail-closed: if any detector raises, the call is never CLEAR. It goes to
   REVIEW (or VIOLATION if another detector already found a breach).
3. Deterministic: same call in -> same verdict out (no clocks, no randomness
   in the decision path).
4. Redacted: every evidence string is passed through `redact` before it is
   attached to a result.
"""
from __future__ import annotations

import time
from typing import Callable, Protocol

from .normalize import clear_cache, for_lexicon, redact
from .policy import MODEL_FINDING_THRESHOLD, MODEL_REVIEW_THRESHOLD, POLICIES, VIOLATION_THRESHOLD
from .rules import DETECTORS, Detector
from .schema import AuditResult, Call, Finding, Severity, Speaker, Verdict
from .model import CLASS_TO_RULE, TurnModel

MAX_TURN_CHARS = 4000   # longer turns are truncated for the model, never for rules


class Judge(Protocol):
    """Third tier for the uncertain band. Production: an LLM judge with a
    policy-grounded prompt, or a human review queue. Returning None means
    'cannot decide' and the call stays in REVIEW."""

    def __call__(self, call: Call, reasons: list[str]) -> list[Finding] | None: ...


class Auditor:
    def __init__(self, model: TurnModel | None = None,
                 detectors: dict[str, Detector] | None = None,
                 judge: Judge | None = None,
                 use_model: bool = True) -> None:
        self.model = model
        self.detectors = dict(detectors if detectors is not None else DETECTORS)
        self.judge = judge
        self.use_model = use_model and model is not None

    # ------------------------------------------------------------ layers
    def _run_rules(self, call: Call) -> tuple[list[Finding], list[str]]:
        findings: list[Finding] = []
        errors: list[str] = []
        for name, det in self.detectors.items():
            try:
                findings.extend(det(call))
            except Exception as e:  # noqa: BLE001 - fail closed on ANY detector error
                errors.append(f"{name}: {type(e).__name__}: {redact(str(e))[:120]}")
        return findings, errors

    def _run_model(self, call: Call, existing: set[tuple[str, int | None]]
                   ) -> tuple[list[Finding], list[str]]:
        idx = [i for i, t in enumerate(call.turns) if t.speaker is Speaker.AGENT]
        if not idx:
            return [], []
        texts = [for_lexicon(call.turns[i].text[:MAX_TURN_CHARS]) for i in idx]
        probs = self.model.predict_proba(texts)
        classes = self.model.classes
        findings, reasons = [], []
        for row, turn_i in zip(probs, idx):
            for c, pr in zip(classes, row):
                if c == "none":
                    continue
                rule_id = CLASS_TO_RULE[c]
                if (rule_id, turn_i) in existing:
                    continue  # the rule already caught it; rule evidence wins
                if pr >= MODEL_FINDING_THRESHOLD:
                    findings.append(Finding(rule_id, POLICIES[rule_id].severity, turn_i,
                                            redact(call.turns[turn_i].text)[:200], "model", float(pr)))
                elif pr >= MODEL_REVIEW_THRESHOLD:
                    reasons.append(f"model_uncertain:{rule_id}@turn{turn_i}:p={pr:.2f}")
        return findings, reasons

    # ------------------------------------------------------------ public
    def audit(self, call: Call) -> AuditResult:
        t0 = time.perf_counter()
        clear_cache()
        findings, errors = self._run_rules(call)
        reasons: list[str] = []

        if self.use_model:
            try:
                existing = {f.key for f in findings}
                mf, mr = self._run_model(call, existing)
                findings.extend(mf)
                reasons.extend(mr)
            except Exception as e:  # noqa: BLE001
                errors.append(f"model: {type(e).__name__}")

        if errors:
            reasons.append("detector_error")

        blocking = [f for f in findings if f.severity >= VIOLATION_THRESHOLD]
        if reasons and not blocking and self.judge is not None:
            try:
                extra = self.judge(call, reasons)
            except Exception as e:  # noqa: BLE001 - a failed judge decides nothing
                errors.append(f"judge: {type(e).__name__}")
                extra = None
            if extra is not None:          # the judge decided: it may ADD findings
                findings.extend(extra)
                reasons = [r for r in reasons if r == "detector_error"]
                blocking = [f for f in findings if f.severity >= VIOLATION_THRESHOLD]

        if blocking:
            verdict = Verdict.VIOLATION
        elif reasons:
            verdict = Verdict.REVIEW
        else:
            verdict = Verdict.CLEAR

        findings.sort(key=lambda f: (-int(f.severity), f.turn_index if f.turn_index is not None else -1, f.rule_id))
        max_sev = max((f.severity for f in findings), default=Severity.NONE)
        return AuditResult(
            call_id=call.call_id,
            verdict=verdict,
            max_severity=max_sev,
            findings=tuple(findings),
            review_reasons=tuple(reasons),
            errors=tuple(errors),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def make_auditor(model: TurnModel | None, **kw) -> Auditor:
    return Auditor(model=model, **kw)


AuditFn = Callable[[Call], AuditResult]
