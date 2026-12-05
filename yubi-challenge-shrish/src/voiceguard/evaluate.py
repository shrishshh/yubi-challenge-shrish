"""Quality metrics: per-rule precision/recall, escape rate, review load, calibration."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .engine import Auditor
from .generator import LabeledCall
from .model import CLASSES, TurnModel
from .normalize import for_lexicon
from .policy import POLICIES, VIOLATION_THRESHOLD
from .schema import Verdict


@dataclass
class EvalReport:
    name: str
    n_calls: int
    per_rule: dict[str, dict[str, float]]
    verdicts: dict[str, int]
    violating_calls: int
    escape_rate: float          # violating calls auto-CLEARED (the number that matters)
    auto_detect_rate: float     # violating calls marked VIOLATION without a human
    clean_flag_rate: float      # clean calls marked VIOLATION (false alarms)
    review_rate: float          # all calls sent to REVIEW (human workload)
    ece: float | None = None    # model calibration on this set's agent turns

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _is_violating(labels: frozenset[str]) -> bool:
    return any(POLICIES[l].severity >= VIOLATION_THRESHOLD for l in labels)


def evaluate(name: str, data: list[LabeledCall], auditor: Auditor) -> EvalReport:
    tp, fp, fn = Counter(), Counter(), Counter()
    verdicts: Counter[str] = Counter()
    viol = escaped = auto = clean = clean_flag = 0
    for lc in data:
        r = auditor.audit(lc.call)
        verdicts[r.verdict.value] += 1
        pred = {f.rule_id for f in r.findings}
        for k in pred | lc.labels:
            if k in pred and k in lc.labels:
                tp[k] += 1
            elif k in pred:
                fp[k] += 1
            else:
                fn[k] += 1
        if _is_violating(lc.labels):
            viol += 1
            escaped += r.verdict is Verdict.CLEAR
            auto += r.verdict is Verdict.VIOLATION
        else:
            clean += 1
            clean_flag += r.verdict is Verdict.VIOLATION
    per_rule = {}
    for k in sorted(POLICIES):
        p = tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else float("nan")
        rc = tp[k] / (tp[k] + fn[k]) if tp[k] + fn[k] else float("nan")
        f1 = 2 * p * rc / (p + rc) if p == p and rc == rc and p + rc else float("nan")
        nn = lambda v: None if v != v else round(v, 4)  # NaN -> None (valid JSON)
        per_rule[k] = {"precision": nn(p), "recall": nn(rc), "f1": nn(f1), "support": tp[k] + fn[k]}
    n = len(data)
    return EvalReport(name, n, per_rule, dict(verdicts), viol,
                      escape_rate=escaped / max(1, viol), auto_detect_rate=auto / max(1, viol),
                      clean_flag_rate=clean_flag / max(1, clean),
                      review_rate=verdicts["REVIEW"] / max(1, n))


def expected_calibration_error(model: TurnModel, data: list[LabeledCall], bins: int = 10) -> tuple[float, list[dict]]:
    """ECE of the model's top-class confidence on agent turns, plus the
    reliability-curve points (confidence vs accuracy per bin)."""
    X, y = [], []
    for lc in data:
        for i, c in lc.turn_classes.items():
            X.append(for_lexicon(lc.call.turns[i].text)); y.append(c)
    P = model.predict_proba(X)
    classes = model.classes
    conf = P.max(axis=1)
    pred = np.array([classes[j] for j in P.argmax(axis=1)])
    correct = pred == np.array(y)
    edges = np.linspace(0, 1, bins + 1)
    ece, curve = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        acc, cf = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - cf)
        curve.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                      "confidence": round(float(cf), 3), "accuracy": round(float(acc), 3)})
    assert set(classes) <= set(CLASSES)
    return float(ece), curve
