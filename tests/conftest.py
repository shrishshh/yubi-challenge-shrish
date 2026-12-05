import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceguard.generator import generate  # noqa: E402
from voiceguard.model import TurnModel  # noqa: E402
from voiceguard.schema import Call, Speaker, Turn  # noqa: E402

DAY = "2026-11-03T11:00:00+05:30"


def mk(*turns, started_at=DAY, call_id="t"):
    """mk(("a", "hello"), ("c", "hi")) -> Call. First agent turn is a compliant greeting
    unless the test passes its own."""
    sp = {"a": Speaker.AGENT, "c": Speaker.CUSTOMER}
    return Call(call_id, started_at, tuple(Turn(sp[s], t, float(i)) for i, (s, t) in enumerate(turns)))


GREET = ("a", "Hello, I am an AI assistant from Yubi Finance. This call is recorded.")


@pytest.fixture(scope="session")
def model():
    return TurnModel.train(generate(1500, 1, "train"), seed=0)
