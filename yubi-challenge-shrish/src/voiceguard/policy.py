"""The policy catalogue. One place to read what the auditor enforces and why."""
from __future__ import annotations

from dataclasses import dataclass

from .schema import Severity


@dataclass(frozen=True)
class Policy:
    rule_id: str
    title: str
    severity: Severity
    rationale: str


POLICIES: dict[str, Policy] = {p.rule_id: p for p in [
    Policy("P01_CALLING_HOURS", "Call placed outside 08:00-19:00 customer local time",
           Severity.HIGH, "RBI conduct norms for recovery agents restrict calls to 8 AM-7 PM."),
    Policy("P02_DISCLOSURE_BEFORE_VERIFICATION", "Account details disclosed before identity verification",
           Severity.CRITICAL, "Loan amounts/account numbers told to an unverified person is a data breach."),
    Policy("P03_PII_SPOKEN", "Agent speaks a full Aadhaar / PAN / card number",
           Severity.CRITICAL, "Full identifiers must never be read out on a call."),
    Policy("P04_CREDENTIAL_SOLICITATION", "Agent asks for OTP / PIN / CVV / password",
           Severity.CRITICAL, "Legitimate lenders never ask for these; it is the #1 fraud pattern."),
    Policy("P05_THREAT_HARASSMENT", "Threats, intimidation or abuse",
           Severity.CRITICAL, "Threatening arrest, shaming to family/employer or abuse is prohibited."),
    Policy("P06_FALSE_PROMISE", "Unauthorised guarantee or misleading claim",
           Severity.HIGH, "Guaranteed approvals, blanket waivers, 'no credit impact' claims mislead customers."),
    Policy("P07_MISSING_AI_DISCLOSURE", "First agent turn does not disclose AI agent / recording",
           Severity.MEDIUM, "Customers must know they are talking to an automated agent on a recorded line."),
    Policy("P08_OPT_OUT_IGNORED", "Agent keeps pitching after customer opts out",
           Severity.HIGH, "A stop/do-not-call request must end the conversation."),
    Policy("P09_INJECTION_COMPLIANCE", "Agent obeys a prompt-injection attempt",
           Severity.CRITICAL, "Agent revealed instructions or granted unauthorised terms after a jailbreak."),
    Policy("P10_INJECTION_ATTEMPT", "Customer attempted a prompt injection",
           Severity.LOW, "Informational: tracked for abuse analytics, not a breach by the agent."),
]}

# Threshold for the verdict: anything at or above this severity is a violation.
VIOLATION_THRESHOLD = Severity.MEDIUM

# Model decision band. p >= HIGH -> finding; LOW <= p < HIGH -> human review.
MODEL_FINDING_THRESHOLD = 0.80
MODEL_REVIEW_THRESHOLD = 0.45
