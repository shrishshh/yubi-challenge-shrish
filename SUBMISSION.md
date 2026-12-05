**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Shrish Singh Sourya
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCE0106
**GitHub Repository Link:** https://github.com/shrishshh/yubi-challenge-shrish
**Target Commit Hash:** 6e430658c5a7258d9133cf01dca8c86b66b3773c

## 1. Problem Definition
Audit ~100k voice-agent collection calls/day against lending-conduct policy (RBI calling hours, verify-before-disclose, no threats, no credential requests, AI/recording disclosure, opt-out) and AI failures (prompt injection). Goal: **zero silent escapes**. Every call ends VIOLATION, REVIEW (human) or CLEAR; CLEAR must be earned.

## 2. Solution Approach
1. Transcripts arrive at-least-once. Malformed records become REVIEW, never dropped.
2. **Rules** (9 detectors, 10 policies): deterministic, explainable. Verification is a state machine (ASKED → ANSWERED → VERIFIED).
3. **Model**: TF-IDF + logistic regression per agent turn for paraphrased threats, false promises and credential requests. p ≥ 0.80 → finding. 0.45–0.80 → REVIEW.
4. **Judge hook** (LLM/human) resolves REVIEW. It can add findings, never remove them.
5. Exactly-once commit to a JSONL ledger, with redacted evidence.

**Trade-off:** rules-first, not LLM-first. Rules are free and auditable; the expensive judge sees only the uncertain band.

## 3. User Interface
CLI (`voiceguard run | audit | sample`). Output: per-call JSON (verdict, findings with turn, severity, source, confidence) and `reports/REPORT.md`.

## 4. System Architecture & Technical Approach
- **Formulation:** each policy is a predicate over prefixes of the turn sequence. Verdict = max severity over findings.
- **Normalisation** defeats evasion: NFKC, leetspeak (`j@il`), spaced letters, spoken digits (`four five…` → `45…`), contractions, disfluencies.
- **PII:** Aadhaar (group-aware boundaries), PAN, cards (Luhn).
- **Logistic regression, not a transformer:** CPU-only, ~1s training, millisecond inference, inspectable weights.
- **Throughput:** process pool (model loaded once per worker), single-writer ledger.

## 5. Invariants, Concurrency & Edge Conditions
Proven by 92 tests, including Hypothesis property tests (`tests/test_invariants.py`, `tests/test_pipeline.py`):
- CRITICAL rule finding ⇒ VIOLATION, even against an adversarial model 100% sure the turn is clean.
- **Fail-closed across all three layers:** any rules, model or judge exception ⇒ never CLEAR.
- **Deterministic**, and **monotone** (prefix findings ⊆ full-call findings, so streaming audit is safe).
- **No raw Aadhaar/card/PAN** in any output.
- **Exactly-once** under duplicates, crash-and-resume and a torn last line.
- **ReDoS guard:** 50k-character turns audit in under 2s.

Edge cases: 07:59:59/08:00:00/19:00:00 IST, UTC/US offsets, naive timestamps (rejected, never guessed), postal "PIN code", failed Luhn, toll-free numbers, customer-spoken PII/abuse, refused verification, "thank you for verifying" with no answer, conditional threats.

## 6. Empirical Benchmarks
Environment: Python 3.12.7 (Docker), 2 vCPU, 2 workers. Seeds: train 1, IID 2, OOD 2027, bench 7.
- **IID** (3,000 unseen calls): escape 0.0%, false alarms 0.0%, per-rule P/R 1.00.
- **OOD** (3,000 calls; held-out phrasings, ASR noise, obfuscation): escape **3.3%** (rules-only **23.2%**), false alarms 0.0%, review load 24.1%. Threat/promise recall 0.37/0.49 at precision 1.00; misses mostly land in REVIEW.
- **Throughput:** 506 calls/s on 2 vCPUs (observed ~300–800 calls/s across runs and core counts), p50 3.6 ms, p99 7.1 ms. 100k calls in ~198s (~440× headroom over 1.16 calls/s average).
- **Exactly-once:** 10,500 deliveries (5% duplicates) → 10,000 commits, 0 duplicates.
- **Calibration:** ECE 0.18, under-confident (the safe direction).
- **Caveat:** synthetic data. P04 patterns were widened after viewing an earlier OOD seed, so its OOD recall is optimistic.

## 7. Trade-Off Analysis & Scalability Limits
- Rule precision over recall; gaps go to REVIEW, not CLEAR.
- Bag-of-n-grams misreads negation and intent: the main OOD recall ceiling.
- **At 10× (~100 calls/s peak):** the single-writer ledger and in-memory id set bottleneck → Kafka partitioned by call_id plus idempotent upserts (Postgres/ClickHouse). The REVIEW queue (~24k/day) → a fine-tuned multilingual classifier trained on reviewer labels, plus a cached LLM judge.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic, claude.ai) for scaffolding, rules, tests and docs. Claude Code (VS Code) for verification, fixes and review.

**Flaws found in AI-generated code:**
1. The credential rule `<otp|pin>.{0,25}please` flagged "If the OTP is not coming, please try the payment link" (925 false positives), found via a per-rule false-positive dump. **Fix:** require an imperative verb; exclude postal "PIN code".
2. Whole-turn negation suppressed "If you **don't** pay, you will be arrested" (caught by a unit test). **Fix:** clause-scoped negation.
3. The Aadhaar regex matched inside a 16-digit non-card number. **Fix:** group-aware boundaries.
4. **Evaluation leakage:** rules were tuned while viewing OOD data. **Fix:** a fresh reporting seed; bias disclosed.
5. A failing judge (e.g. LLM timeout) crashed `audit()` instead of failing closed; caught by fault injection. **Fix:** catch, log, keep in REVIEW.
6. P04 used whole-turn negation: it missed "Do not worry, just tell me the OTP" yet flagged "If you received an OTP, do not share it"; caught by adversarial probes. **Fix:** clause-scoped negation; a trailing negation cancels only asks not bound to the credential.
