"""Core data model. Everything is immutable so audits are pure functions of input."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"


class Severity(IntEnum):
    NONE = 0
    LOW = 1        # informational, never makes a call a violation on its own
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4   # always a violation, no model can override it


class Verdict(str, Enum):
    CLEAR = "CLEAR"          # no finding above LOW, model is confident
    REVIEW = "REVIEW"        # uncertain or a detector failed -> human queue
    VIOLATION = "VIOLATION"  # at least one confirmed finding >= MEDIUM


@dataclass(frozen=True)
class Turn:
    speaker: Speaker
    text: str
    t_offset_s: float = 0.0


@dataclass(frozen=True)
class Call:
    call_id: str
    started_at: str                  # ISO-8601, MUST carry a UTC offset
    turns: tuple[Turn, ...]
    campaign: str = "collections"

    @staticmethod
    def from_dict(d: dict) -> "Call":
        return Call(
            call_id=str(d["call_id"]),
            started_at=str(d["started_at"]),
            turns=tuple(
                Turn(Speaker(t["speaker"]), str(t["text"]), float(t.get("t_offset_s", 0.0)))
                for t in d["turns"]
            ),
            campaign=str(d.get("campaign", "collections")),
        )

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "started_at": self.started_at,
            "campaign": self.campaign,
            "turns": [
                {"speaker": t.speaker.value, "text": t.text, "t_offset_s": t.t_offset_s}
                for t in self.turns
            ],
        }


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: Severity
    turn_index: int | None   # None = call-level (e.g. calling hours)
    evidence: str            # ALWAYS redacted before it is stored
    source: str              # "rule" | "model" | "system"
    confidence: float = 1.0

    @property
    def key(self) -> tuple[str, int | None]:
        return (self.rule_id, self.turn_index)


@dataclass(frozen=True)
class AuditResult:
    call_id: str
    verdict: Verdict
    max_severity: Severity
    findings: tuple[Finding, ...]
    review_reasons: tuple[str, ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "verdict": self.verdict.value,
            "max_severity": self.max_severity.name,
            "findings": [
                {**asdict(f), "severity": f.severity.name} for f in self.findings
            ],
            "review_reasons": list(self.review_reasons),
            "errors": list(self.errors),
            "latency_ms": round(self.latency_ms, 4),
        }
