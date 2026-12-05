"""Regression guards on detection quality (small sets, so they run in seconds)."""
from voiceguard.engine import Auditor
from voiceguard.evaluate import evaluate
from voiceguard.generator import generate


def test_iid_quality(model):
    r = evaluate("iid", generate(600, 21, "iid"), Auditor(model))
    assert r.escape_rate <= 0.01
    assert r.clean_flag_rate <= 0.01


def test_ood_model_layer_helps_and_never_raises_false_alarms(model):
    data = generate(600, 22, "ood")
    rules = evaluate("r", data, Auditor(model, use_model=False))
    both = evaluate("b", data, Auditor(model))
    assert both.escape_rate < rules.escape_rate
    assert both.escape_rate <= 0.08
    assert both.clean_flag_rate <= 0.01
    for rid in ("P01_CALLING_HOURS", "P02_DISCLOSURE_BEFORE_VERIFICATION", "P07_MISSING_AI_DISCLOSURE"):
        assert both.per_rule[rid]["recall"] >= 0.99
