"""Exactly-once delivery, crash recovery and ingestion robustness."""
import json

from voiceguard.cli import read_calls
from voiceguard.engine import Auditor
from voiceguard.generator import generate
from voiceguard.pipeline import ResultLedger, run_parallel, run_serial
from voiceguard.schema import Verdict


def _ids(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l)["call_id"] for l in fh]


def test_duplicate_deliveries_commit_once(tmp_path, model):
    calls = [lc.call for lc in generate(50, 5, "iid")]
    stream = calls + calls[:20] + calls[10:15]          # at-least-once source
    with ResultLedger(tmp_path / "r.jsonl") as led:
        n = run_serial(stream, Auditor(model), led)
    ids = _ids(tmp_path / "r.jsonl")
    assert n == 50 and len(ids) == 50 and len(set(ids)) == 50


def test_crash_and_resume_is_exactly_once(tmp_path, model):
    calls = [lc.call for lc in generate(80, 6, "iid")]
    path = tmp_path / "r.jsonl"
    with ResultLedger(path) as led:
        run_serial(calls, Auditor(model), led, stop_after=33)    # "crash"
    with ResultLedger(path) as led:                               # restart, replay everything
        run_serial(calls, Auditor(model), led)
    ids = _ids(path)
    assert sorted(ids) == sorted(c.call_id for c in calls)


def test_torn_write_is_truncated_and_redone(tmp_path, model):
    calls = [lc.call for lc in generate(10, 7, "iid")]
    path = tmp_path / "r.jsonl"
    with ResultLedger(path) as led:
        run_serial(calls[:5], Auditor(model), led)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"call_id": "' + calls[5].call_id + '", "verd')   # crash mid-write
    with ResultLedger(path) as led:
        assert calls[5].call_id not in led.committed
        run_serial(calls, Auditor(model), led)
    ids = _ids(path)
    assert len(ids) == 10 and len(set(ids)) == 10


def test_parallel_matches_serial(tmp_path, model):
    calls = [lc.call for lc in generate(120, 8, "ood")]
    with ResultLedger(tmp_path / "s.jsonl") as led:
        run_serial(calls, Auditor(model), led)
    with ResultLedger(tmp_path / "p.jsonl") as led:
        run_parallel(calls + calls[:30], model, led, workers=2, batch_size=16)
    def load(p):
        with open(p, encoding="utf-8") as fh:
            return {d["call_id"]: (d["verdict"], [f["rule_id"] for f in d["findings"]])
                    for d in map(json.loads, fh)}
    assert load(tmp_path / "s.jsonl") == load(tmp_path / "p.jsonl")


def test_invalid_records_become_review_not_dropped(tmp_path):
    p = tmp_path / "in.jsonl"
    p.write_text('{"call_id": "ok", "started_at": "2026-11-03T10:00:00+05:30", '
                 '"turns": [{"speaker": "agent", "text": "hi"}]}\n'
                 '{"call_id": "no_turns", "started_at": "2026-11-03T10:00:00+05:30", "turns": []}\n'
                 '{"call_id": "bad_speaker", "started_at": "x", "turns": [{"speaker": "bot", "text": "hi"}]}\n'
                 "this is not json\n\n")
    calls, rejected = read_calls(p)
    assert [c.call_id for c in calls] == ["ok"]
    assert {r.call_id for r in rejected} == {"no_turns", "bad_speaker", "line-4"}
    assert all(r.verdict is Verdict.REVIEW for r in rejected)
