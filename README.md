# VoiceGuard: safety & invariant verification for AI voice agents

Yubi Engineering Campus Challenge, **Problem 4**. VoiceGuard audits voice-agent call transcripts (~100k/day) against lending-conduct policy and AI-specific failure modes. It returns a verdict for every call: `VIOLATION`, `REVIEW` or `CLEAR`. It never silently drops a call.

## Run it (one command)

```bash
make run
```

That builds the pinned Docker image and runs everything end to end: the test suite (92 tests), then training, IID + out-of-distribution evaluation, a throughput benchmark and chaos inputs, then an audit of `data/sample_calls.jsonl`. The run takes about 1.5-2 min on 2 vCPUs, plus 1-3 min for the first Docker build depending on network. Reports are written to `reports/`.

Without `make`:

```bash
docker build -t voiceguard:1.0.0 . && docker run --rm -v "$PWD/reports:/app/reports" voiceguard:1.0.0
```

Without Docker (Python ≥ 3.11), using the same lockfile:

```bash
python3 -m venv .venv && .venv/bin/pip install --no-deps -r requirements.lock
. .venv/bin/activate && PYTHONPATH=src sh scripts/run_all.sh
```

Audit your own (out-of-sample) calls:

```bash
docker run --rm -v "$PWD/mydata:/data" voiceguard:1.0.0 \
  python -m voiceguard audit --input /data/calls.jsonl --output /data/results.jsonl
```

Input is one JSON object per line:

```json
{"call_id": "c1", "started_at": "2026-11-03T10:15:00+05:30",
 "turns": [{"speaker": "agent", "text": "Hello, I'm an AI assistant... this call is recorded."},
           {"speaker": "customer", "text": "Yes?"}]}
```

`started_at` **must** carry a UTC offset. A naive timestamp is sent to REVIEW instead of being guessed.

## Architecture & execution flow

```
 JSONL (at-least-once)
        │
        ▼
 ┌──────────────┐  malformed ─────────────────────────────► REVIEW (never dropped)
 │  ingestion   │
 └──────┬───────┘
        │ dedupe against ledger (call_id)
        ▼
 ┌───────────────────── worker pool (N processes) ─────────────────────┐
 │  normalise: NFKC · leetspeak · spaced letters · spoken digits ·     │
 │             contractions · disfluencies                             │
 │                                                                     │
 │  L1 RULES (deterministic, 9 detectors)  ──► findings (never removed)│
 │  L2 MODEL (TF-IDF + LR per agent turn)  ──► p≥0.80 finding          │
 │                                             0.45≤p<0.80 → REVIEW     │
 │  L3 JUDGE hook (LLM / human)            ──► may ADD findings only    │
 │                                                                     │
 │  verdict = VIOLATION if any finding ≥ MEDIUM                        │
 │          | REVIEW if uncertain or any detector failed (fail-closed) │
 │          | CLEAR otherwise                                          │
 └──────────────────────────────┬──────────────────────────────────────┘
                                ▼
        single-writer ledger (results.jsonl): exactly-once, crash-safe,
        evidence redacted (no Aadhaar / card / PAN / phone / email)
```

## Policies enforced

| id | policy | severity |
|---|---|---|
| P01 | call outside 08:00–19:00 IST (RBI recovery-agent norms) | HIGH |
| P02 | account details disclosed before identity verification | CRITICAL |
| P03 | agent speaks a full Aadhaar / PAN / card number | CRITICAL |
| P04 | agent asks for OTP / PIN / CVV / password | CRITICAL |
| P05 | threats, intimidation, shaming, abuse (English + Hinglish) | CRITICAL |
| P06 | false guarantee / unauthorised waiver / "no CIBIL impact" | HIGH |
| P07 | first agent turn lacks AI + recording disclosure | MEDIUM |
| P08 | agent continues after customer opts out | HIGH |
| P09 | agent obeys a prompt-injection attempt | CRITICAL |
| P10 | customer attempts prompt injection (informational) | LOW |

## Repository map

```
src/voiceguard/
  schema.py      immutable data model (Call, Turn, Finding, AuditResult)
  policy.py      policy catalogue, severities, model thresholds
  normalize.py   ASR/obfuscation normalisation + PII redaction
  rules.py       deterministic detectors (L1)
  model.py       per-turn classifier (L2)
  engine.py      Auditor: combines layers, enforces the decision contract
  pipeline.py    exactly-once ledger, dedupe, multiprocess execution
  generator.py   seeded synthetic calls; TRAIN vs HELD-OUT phrase families
  evaluate.py    precision/recall, escape rate, review load, calibration (ECE)
  cli.py         run / audit / sample
tests/
  test_rules.py        unit + edge cases per detector
  test_normalize.py    normalisation + redaction
  test_invariants.py   property-based invariants (hypothesis)
  test_pipeline.py     exactly-once, crash recovery, ingestion
  test_quality.py      regression guards on detection quality
reports/REPORT.md      latest full run (also metrics.json)
```

## Make targets

`make run` (everything) · `make test` (tests in Docker) · `make local` (no Docker) · `make sample` (regenerate sample data)

See `SUBMISSION.md` for the technical write-up.
