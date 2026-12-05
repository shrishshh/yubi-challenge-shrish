"""Streaming audit pipeline with exactly-once results.

Call events arrive at-least-once (retries, replays after a crash). We make
the OUTPUT exactly-once by making the commit idempotent:

* The results file IS the ledger. One JSON line per audited call.
* On start-up the file is scanned, a torn last line (crash mid-write) is
  truncated, and the set of committed call_ids is rebuilt.
* A call is dispatched only if its id is not committed and not in flight.
* Only the parent process writes, so there is a single writer and commits
  are ordered.

Workers are separate processes (CPU-bound regex + model), each loading the
model once via the pool initializer.
"""
from __future__ import annotations

import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator

from .engine import Auditor
from .model import TurnModel
from .schema import AuditResult, Call


class ResultLedger:
    def __init__(self, path: str | Path, fsync: bool = False) -> None:
        self.path = Path(path)
        self.fsync = fsync
        self.committed: set[str] = set()
        self._recover()
        self._fh = open(self.path, "a", encoding="utf-8")

    def _recover(self) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()
            return
        good_bytes = 0
        with open(self.path, "rb") as fh:
            for raw in fh:
                if not raw.endswith(b"\n"):
                    break                      # torn write from a crash
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    break
                self.committed.add(rec["call_id"])
                good_bytes += len(raw)
        with open(self.path, "r+b") as fh:
            fh.truncate(good_bytes)

    def commit(self, result: AuditResult) -> bool:
        """Returns False (and writes nothing) if already committed."""
        if result.call_id in self.committed:
            return False
        self._fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
        self._fh.flush()
        if self.fsync:
            os.fsync(self._fh.fileno())
        self.committed.add(result.call_id)
        return True

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "ResultLedger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def dedupe(calls: Iterable[Call], committed: set[str]) -> Iterator[Call]:
    seen: set[str] = set()
    for c in calls:
        if c.call_id in committed or c.call_id in seen:
            continue
        seen.add(c.call_id)
        yield c


def run_serial(calls: Iterable[Call], auditor: Auditor, ledger: ResultLedger,
               stop_after: int | None = None) -> int:
    """stop_after simulates a crash after N commits (used by tests)."""
    n = 0
    for c in dedupe(calls, ledger.committed):
        if ledger.commit(auditor.audit(c)):
            n += 1
        if stop_after is not None and n >= stop_after:
            break
    return n


# ---------------------------------------------------------- multiprocess
_WORKER: Auditor | None = None


def _init_worker(model_blob: bytes | None, use_model: bool) -> None:
    global _WORKER
    model = pickle.loads(model_blob) if model_blob else None
    _WORKER = Auditor(model=model, use_model=use_model)


def _audit_batch(calls: list[dict]) -> list[AuditResult]:
    assert _WORKER is not None
    return [_WORKER.audit(Call.from_dict(d)) for d in calls]


def run_parallel(calls: Iterable[Call], model: TurnModel | None, ledger: ResultLedger,
                 workers: int, batch_size: int = 256, use_model: bool = True) -> int:
    blob = pickle.dumps(model) if model is not None else None
    batches: list[list[dict]] = []
    cur: list[dict] = []
    for c in dedupe(calls, ledger.committed):
        cur.append(c.to_dict())
        if len(cur) == batch_size:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)
    n = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(blob, use_model)) as ex:
        for results in ex.map(_audit_batch, batches):
            for r in results:
                n += ledger.commit(r)
    return n
