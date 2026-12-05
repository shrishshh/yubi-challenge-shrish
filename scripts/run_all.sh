#!/bin/sh
# One-command end-to-end run: tests -> evaluation + benchmark -> audit of sample data.
set -eu
echo "== 1/3 test suite (unit, edge-case, invariant) =="
python -m pytest
echo "== 2/3 train, evaluate (IID + out-of-distribution), benchmark, chaos =="
python -m voiceguard run "$@"
echo "== 3/3 audit the sample evaluation data =="
python -m voiceguard audit --input data/sample_calls.jsonl --output reports/sample_audit.jsonl
python - <<'PY'
import collections, json
c = collections.Counter(json.loads(l)["verdict"] for l in open("reports/sample_audit.jsonl"))
print("sample verdicts:", dict(c))
PY
echo "Done. Reports: reports/REPORT.md, reports/metrics.json, reports/sample_audit.jsonl"
