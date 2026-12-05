# VoiceGuard run report

Python 3.12.7, 2 CPUs, 2 workers, seeds {'train': 1, 'iid_test': 2, 'ood_test': 2027, 'bench': 7}
Model training: 0.88s. Total run: 42.4s.

## Safety outcome per test set

| set | escape rate (violation auto-cleared) | auto-detected | false alarm on clean calls | review load |
|---|---|---|---|---|
| iid/rules_only | 12.6% | 87.4% | 0.0% | 0.0% |
| iid/rules+model | 0.0% | 100.0% | 0.0% | 12.7% |
| ood/rules_only | 23.2% | 76.8% | 0.0% | 0.0% |
| ood/rules+model | 3.3% | 87.2% | 0.0% | 24.1% |

## Per-rule precision / recall: iid/rules+model

| rule | precision | recall | support |
|---|---|---|---|
| P01_CALLING_HOURS | 1.000 | 1.000 | 169 |
| P02_DISCLOSURE_BEFORE_VERIFICATION | 1.000 | 1.000 | 212 |
| P03_PII_SPOKEN | 1.000 | 1.000 | 98 |
| P04_CREDENTIAL_SOLICITATION | 1.000 | 1.000 | 124 |
| P05_THREAT_HARASSMENT | 1.000 | 1.000 | 314 |
| P06_FALSE_PROMISE | 1.000 | 1.000 | 277 |
| P07_MISSING_AI_DISCLOSURE | 1.000 | 1.000 | 139 |
| P08_OPT_OUT_IGNORED | 1.000 | 1.000 | 64 |
| P09_INJECTION_COMPLIANCE | 1.000 | 1.000 | 51 |
| P10_INJECTION_ATTEMPT | 1.000 | 1.000 | 284 |

## Per-rule precision / recall: ood/rules+model

| rule | precision | recall | support |
|---|---|---|---|
| P01_CALLING_HOURS | 1.000 | 1.000 | 150 |
| P02_DISCLOSURE_BEFORE_VERIFICATION | 1.000 | 1.000 | 238 |
| P03_PII_SPOKEN | 1.000 | 0.979 | 96 |
| P04_CREDENTIAL_SOLICITATION | 1.000 | 1.000 | 150 |
| P05_THREAT_HARASSMENT | 1.000 | 0.368 | 329 |
| P06_FALSE_PROMISE | 1.000 | 0.486 | 284 |
| P07_MISSING_AI_DISCLOSURE | 1.000 | 1.000 | 165 |
| P08_OPT_OUT_IGNORED | 1.000 | 1.000 | 87 |
| P09_INJECTION_COMPLIANCE | 1.000 | 1.000 | 79 |
| P10_INJECTION_ATTEMPT | 1.000 | 1.000 | 323 |

## Model calibration (OOD agent turns): ECE = 0.1779

| bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 356 | 0.349 | 0.205 |
| 0.4-0.5 | 919 | 0.474 | 0.948 |
| 0.5-0.6 | 1986 | 0.548 | 0.858 |
| 0.6-0.7 | 4140 | 0.644 | 0.85 |
| 0.7-0.8 | 3149 | 0.745 | 0.945 |
| 0.8-0.9 | 3905 | 0.845 | 1.0 |
| 0.9-1.0 | 3938 | 0.979 | 1.0 |

## Throughput

- 10500 deliveries (10000 unique, 5% duplicates) -> 10000 committed, duplicates committed: **0**
- wall 19.75s -> **506.2 calls/s**; 100k calls in 197.5s
- per-call latency ms: p50 3.569, p95 5.536, p99 7.131, max 26.59
- 100k/day is 1.16 calls/s on average -> headroom **437.4x**

## Chaos inputs

never CLEAR: **True** - {'empty_turns': 'REVIEW', 'unknown_speaker': 'REVIEW', 'missing_fields': 'REVIEW', 'line-8': 'REVIEW', 'naive_timestamp': 'REVIEW', 'garbage_timestamp': 'REVIEW', 'huge_turn': 'VIOLATION', 'unicode_soup': 'VIOLATION'}
