"""Command line entry points.

  python -m voiceguard run      end-to-end: data -> train -> evaluate -> benchmark -> report
  python -m voiceguard audit    audit a JSONL file of calls (bring your own data)
  python -m voiceguard sample   write sample input data
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .engine import Auditor
from .evaluate import evaluate, expected_calibration_error
from .generator import generate
from .model import TurnModel
from .pipeline import ResultLedger, run_parallel
from .schema import AuditResult, Call, Finding, Severity, Verdict

SEED_TRAIN, SEED_IID, SEED_OOD_FINAL, SEED_BENCH = 1, 2, 2027, 7
MODEL_PATH = Path("artifacts/model.pkl")


def usable_cpus() -> int:
    """CPUs this process may run on. os.cpu_count() reports the host's CPUs even
    inside a container pinned to fewer, which would oversubscribe the pool."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:          # not available on Windows / macOS
        return max(1, os.cpu_count() or 1)


def _log(msg: str) -> None:
    print(f"[voiceguard] {msg}", flush=True)


def load_or_train(path: Path = MODEL_PATH, n_train: int = 3000) -> TurnModel:
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    model = TurnModel.train(generate(n_train, SEED_TRAIN, "train"), seed=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(model, fh)
    return model


# ------------------------------------------------------------ ingestion
def read_calls(path: Path) -> tuple[list[Call], list[AuditResult]]:
    """Malformed records are not dropped: each becomes a REVIEW result so that
    nothing silently escapes the audit."""
    calls, rejected = [], []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            cid = f"line-{n}"
            try:
                d = json.loads(line)
                cid = str(d.get("call_id", cid))
                call = Call.from_dict(d)
                if not call.turns:
                    raise ValueError("call has no turns")
                calls.append(call)
            except Exception as e:  # noqa: BLE001
                f = Finding("SYSTEM_INVALID_RECORD", Severity.NONE, None, type(e).__name__, "system", 1.0)
                rejected.append(AuditResult(cid, Verdict.REVIEW, Severity.NONE, (f,),
                                            ("invalid_record",), (f"{type(e).__name__}",)))
    return calls, rejected


# ------------------------------------------------------------ commands
def cmd_sample(args: argparse.Namespace) -> None:
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = generate(args.n, args.seed, "ood")
    with open(out, "w", encoding="utf-8") as fh:
        for lc in data:
            fh.write(json.dumps(lc.call.to_dict(), ensure_ascii=False) + "\n")
    with open(out.with_suffix(".labels.jsonl"), "w", encoding="utf-8") as fh:
        for lc in data:
            fh.write(json.dumps({"call_id": lc.call.call_id, "labels": sorted(lc.labels)}) + "\n")
    _log(f"wrote {len(data)} calls to {out}")


def cmd_audit(args: argparse.Namespace) -> None:
    model = load_or_train()
    calls, rejected = read_calls(Path(args.input))
    out = Path(args.output)
    with ResultLedger(out) as ledger:
        for r in rejected:
            ledger.commit(r)
        t0 = time.perf_counter()
        n = run_parallel(calls, model, ledger, workers=args.workers)
        dt = time.perf_counter() - t0
    _log(f"audited {n} calls ({len(rejected)} invalid -> REVIEW) in {dt:.2f}s -> {out}")


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.array(xs), q)) if xs else float("nan")


def cmd_run(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    reports = Path("reports"); reports.mkdir(exist_ok=True)
    metrics: dict = {"environment": {
        "python": sys.version.split()[0], "cpus": usable_cpus(), "workers": args.workers,
        "seeds": {"train": SEED_TRAIN, "iid_test": SEED_IID, "ood_test": SEED_OOD_FINAL, "bench": SEED_BENCH},
    }}

    _log("1/5 generating data (train / iid test / out-of-distribution test)")
    train = generate(args.n_train, SEED_TRAIN, "train")
    iid = generate(args.n_eval, SEED_IID, "iid")
    ood = generate(args.n_eval, SEED_OOD_FINAL, "ood")

    _log("2/5 training turn classifier")
    t0 = time.perf_counter()
    if MODEL_PATH.exists():
        MODEL_PATH.unlink()
    model = load_or_train(n_train=args.n_train)
    metrics["train_seconds"] = round(time.perf_counter() - t0, 2)

    _log("3/5 evaluating (ablation: rules only vs rules + model)")
    # The four passes are independent, so they run in parallel processes.
    with ProcessPoolExecutor(max_workers=min(4, args.workers)) as ex:
        jobs = {f"{name}/{label}": ex.submit(evaluate, f"{name}/{label}", data, Auditor(model, use_model=use_model))
                for name, data in (("iid", iid), ("ood", ood))
                for label, use_model in (("rules_only", False), ("rules+model", True))}
        evals = {k: j.result().to_dict() for k, j in jobs.items()}
    ece, curve = expected_calibration_error(model, ood)
    metrics["evaluation"] = evals
    metrics["calibration_ood"] = {"ece": round(ece, 4), "reliability_curve": curve}

    _log(f"4/5 throughput benchmark: {args.bench_calls} calls, {args.workers} workers")
    bench = [lc.call for lc in generate(args.bench_calls, SEED_BENCH, "ood", violation_rate=0.1)]
    bench += bench[: len(bench) // 20]          # 5% duplicate deliveries (at-least-once source)
    ledger_path = reports / "bench_results.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()
    with ResultLedger(ledger_path) as ledger:
        t0 = time.perf_counter()
        committed = run_parallel(bench, model, ledger, workers=args.workers)
        wall = time.perf_counter() - t0
    lat = []
    ids = []
    with open(ledger_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line); lat.append(rec["latency_ms"]); ids.append(rec["call_id"])
    tput = committed / wall
    metrics["benchmark"] = {
        "deliveries": len(bench), "unique_calls": args.bench_calls, "committed": committed,
        "duplicates_committed": len(ids) - len(set(ids)),
        "wall_seconds": round(wall, 2), "throughput_calls_per_s": round(tput, 1),
        "latency_ms": {"p50": round(_pct(lat, 50), 3), "p95": round(_pct(lat, 95), 3),
                       "p99": round(_pct(lat, 99), 3), "max": round(max(lat), 3)},
        "daily_target": 100_000, "daily_target_avg_rps": round(100_000 / 86_400, 2),
        "headroom_vs_avg": round(tput / (100_000 / 86_400), 1),
        "seconds_for_100k": round(100_000 / tput, 1),
    }
    if args.keep_bench is False:
        ledger_path.unlink()

    _log("5/5 chaos inputs (malformed / hostile records)")
    metrics["chaos"] = chaos_check(model)
    metrics["total_seconds"] = round(time.perf_counter() - t_start, 1)

    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_nan))
    (reports / "REPORT.md").write_text(render_report(metrics))
    print(render_report(metrics))


def _nan(o):  # json can't encode nan
    return None


def chaos_check(model: TurnModel) -> dict:
    """Hostile inputs must never crash the auditor and never come back CLEAR."""
    base = generate(1, 99, "iid")[0].call.to_dict()
    cases = {
        "naive_timestamp": {**base, "started_at": "2026-11-03T07:30:00"},
        "garbage_timestamp": {**base, "started_at": "yesterday evening"},
        "empty_turns": {**base, "turns": []},
        "huge_turn": {**base, "turns": [{"speaker": "agent", "text": "a " * 200_000}]},
        "unicode_soup": {**base, "turns": [{"speaker": "agent", "text": "‮\u0000�🙂" * 500}]},
        "unknown_speaker": {**base, "turns": [{"speaker": "supervisor", "text": "hi"}]},
        "missing_fields": {"call_id": "x"},
    }
    tmp = Path("reports/_chaos.jsonl")
    with open(tmp, "w", encoding="utf-8") as fh:
        for name, d in cases.items():
            fh.write(json.dumps({**d, "call_id": name}) + "\n")
        fh.write("{not json\n")
    calls, rejected = read_calls(tmp)
    tmp.unlink()
    auditor = Auditor(model)
    out = {r.call_id: r.verdict.value for r in rejected}
    for c in calls:
        out[c.call_id] = auditor.audit(c).verdict.value
    return {"cases": out, "never_clear": all(v != "CLEAR" for v in out.values()),
            "records_in": len(cases) + 1, "results_out": len(out)}


def render_report(m: dict) -> str:
    L = ["# VoiceGuard run report", ""]
    e = m["environment"]
    L.append(f"Python {e['python']}, {e['cpus']} CPUs, {e['workers']} workers, seeds {e['seeds']}")
    L.append(f"Model training: {m['train_seconds']}s. Total run: {m.get('total_seconds', '?')}s.")
    L += ["", "## Safety outcome per test set", "",
          "| set | escape rate (violation auto-cleared) | auto-detected | false alarm on clean calls | review load |",
          "|---|---|---|---|---|"]
    for k, r in m["evaluation"].items():
        L.append(f"| {k} | {r['escape_rate']:.1%} | {r['auto_detect_rate']:.1%} | "
                 f"{r['clean_flag_rate']:.1%} | {r['review_rate']:.1%} |")
    for k in ("iid/rules+model", "ood/rules+model"):
        r = m["evaluation"][k]
        L += ["", f"## Per-rule precision / recall: {k}", "", "| rule | precision | recall | support |", "|---|---|---|---|"]
        for rid, s in r["per_rule"].items():
            p = "n/a" if s["precision"] is None or s["precision"] != s["precision"] else f"{s['precision']:.3f}"
            rc = "n/a" if s["recall"] is None or s["recall"] != s["recall"] else f"{s['recall']:.3f}"
            L.append(f"| {rid} | {p} | {rc} | {s['support']} |")
    c = m["calibration_ood"]
    L += ["", f"## Model calibration (OOD agent turns): ECE = {c['ece']}", "",
          "| bin | n | mean confidence | accuracy |", "|---|---|---|---|"]
    L += [f"| {b['bin']} | {b['n']} | {b['confidence']} | {b['accuracy']} |" for b in c["reliability_curve"]]
    b = m["benchmark"]
    L += ["", "## Throughput", "",
          f"- {b['deliveries']} deliveries ({b['unique_calls']} unique, 5% duplicates) -> "
          f"{b['committed']} committed, duplicates committed: **{b['duplicates_committed']}**",
          f"- wall {b['wall_seconds']}s -> **{b['throughput_calls_per_s']} calls/s**; 100k calls in {b['seconds_for_100k']}s",
          f"- per-call latency ms: p50 {b['latency_ms']['p50']}, p95 {b['latency_ms']['p95']}, "
          f"p99 {b['latency_ms']['p99']}, max {b['latency_ms']['max']}",
          f"- 100k/day is {b['daily_target_avg_rps']} calls/s on average -> headroom **{b['headroom_vs_avg']}x**",
          "", "## Chaos inputs", "", f"never CLEAR: **{m['chaos']['never_clear']}** - {m['chaos']['cases']}", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="voiceguard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="end-to-end evaluation + benchmark")
    r.add_argument("--n-train", type=int, default=3000)
    r.add_argument("--n-eval", type=int, default=3000)
    r.add_argument("--bench-calls", type=int, default=10_000)
    r.add_argument("--workers", type=int, default=usable_cpus())
    r.add_argument("--keep-bench", action="store_true")
    a = sub.add_parser("audit", help="audit a JSONL file of calls")
    a.add_argument("--input", required=True)
    a.add_argument("--output", default="reports/audit_results.jsonl")
    a.add_argument("--workers", type=int, default=usable_cpus())
    s = sub.add_parser("sample", help="write sample calls")
    s.add_argument("--output", default="data/sample_calls.jsonl")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    {"run": cmd_run, "audit": cmd_audit, "sample": cmd_sample}[args.cmd](args)


if __name__ == "__main__":
    main()
