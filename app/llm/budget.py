"""Cost accounting that never overspends, even under parallel load.

Protocol for every model call:
  1. reserve(worst_case_cost)   - checked against BOTH the request cap and the global budget,
                                  counting money already reserved by in-flight calls.
                                  Raises BudgetExceeded before any money is spent.
  2. make the call
  3. commit(actual_cost, tokens) or release() if the provider did not bill us.

All mutations happen under one asyncio.Lock, so totals stay exact with any number of
concurrent requests. Global spend is persisted to SQLite so a restart doesn't reset it.
(The service runs as a single async worker; multi-process would need the lock in the DB.)
"""
from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.llm.types import BudgetExceeded

_EPS = 1e-12
_WAIT_MARGIN_S = 1.0   # stop waiting for reservations this long before the deadline: a clear 402, not a 504


@dataclass
class CallRecord:
    step: str
    model_id: str
    cost_usd: float
    input_tokens: int
    output_tokens: int
    cached: bool = False
    latency_ms: float = 0.0


@dataclass
class RequestBudget:
    """Per-request accumulator. Owned by one request; mutated only via the ledger lock."""
    cap_usd: float | None
    deadline: float | None = None     # time.monotonic() by which the request must finish (API calls)
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list[CallRecord] = field(default_factory=list)

    @property
    def remaining(self) -> float:
        if self.cap_usd is None:
            return float("inf")
        return self.cap_usd - self.spent_usd - self.reserved_usd


@dataclass
class Reservation:
    amount: float
    request: RequestBudget
    done: bool = False


class BudgetLedger:
    def __init__(self, total_usd: float | None, persist_path: Path | None = None):
        self.total_usd = total_usd
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self._lock = asyncio.Condition()     # one lock for all accounting; notified when money frees up
        self._db: sqlite3.Connection | None = None
        if persist_path is not None:
            persist_path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(persist_path, check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS ledger (id INTEGER PRIMARY KEY CHECK (id = 1), "
                "spent REAL, input_tokens INTEGER, output_tokens INTEGER, calls INTEGER)"
            )
            row = self._db.execute("SELECT spent, input_tokens, output_tokens, calls FROM ledger").fetchone()
            if row:
                self.spent_usd, self.input_tokens, self.output_tokens, self.calls = row
            else:
                self._db.execute("INSERT INTO ledger VALUES (1, 0, 0, 0, 0)")
                self._db.commit()

    @property
    def remaining(self) -> float:
        if self.total_usd is None:
            return float("inf")
        return self.total_usd - self.spent_usd - self.reserved_usd

    async def reserve(self, amount: float, req: RequestBudget) -> Reservation:
        """Reserve the worst-case cost of a call against the request cap and the total budget.

        If the total budget has the money but other calls' unsettled worst-case reservations are in
        the way, wait for them to settle (up to the request's deadline) rather than refuse: most
        calls cost far less than their worst case. A reservation is still only granted when it
        fits alongside everything reserved, so the budget can never be crossed."""
        async with self._lock:
            while True:
                if amount > req.remaining + _EPS:
                    raise BudgetExceeded("request", amount, req.remaining)
                if amount <= self.remaining + _EPS:
                    req.reserved_usd += amount
                    self.reserved_usd += amount
                    return Reservation(amount, req)
                left = None if req.deadline is None else req.deadline - time.monotonic() - _WAIT_MARGIN_S
                money_exists = self.total_usd is not None and amount <= self.total_usd - self.spent_usd + _EPS
                if not (money_exists and self.reserved_usd > 0 and left is not None and left > 0):
                    raise BudgetExceeded("total", amount, self.remaining)
                try:
                    await asyncio.wait_for(self._lock.wait(), left)
                except TimeoutError:
                    raise BudgetExceeded("total", amount, self.remaining) from None

    async def commit(self, res: Reservation, cost: float, input_tokens: int, output_tokens: int,
                     step: str, model_id: str, latency_ms: float = 0.0) -> None:
        async with self._lock:
            self._settle(res)
            req = res.request
            req.spent_usd += cost
            req.input_tokens += input_tokens
            req.output_tokens += output_tokens
            req.calls.append(CallRecord(step, model_id, cost, input_tokens, output_tokens, latency_ms=latency_ms))
            self.spent_usd += cost
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.calls += 1
            self._persist()
            self._lock.notify_all()

    async def release(self, res: Reservation) -> None:
        async with self._lock:
            self._settle(res)
            self._lock.notify_all()

    async def record_cached(self, req: RequestBudget, step: str, model_id: str,
                            input_tokens: int, output_tokens: int, cost: float, latency_ms: float = 0.0) -> None:
        """A cache hit costs nothing now; we still record what it *would* cost (and how long the
        original call took) so optimizer reports stay comparable."""
        async with self._lock:
            req.calls.append(CallRecord(step, model_id, cost, input_tokens, output_tokens, cached=True,
                                        latency_ms=latency_ms))

    def _settle(self, res: Reservation) -> None:
        if res.done:
            return
        res.done = True
        res.request.reserved_usd -= res.amount
        self.reserved_usd -= res.amount

    def _persist(self) -> None:
        if self._db is not None:
            self._db.execute(
                "UPDATE ledger SET spent=?, input_tokens=?, output_tokens=?, calls=? WHERE id=1",
                (self.spent_usd, self.input_tokens, self.output_tokens, self.calls),
            )
            self._db.commit()

    def snapshot(self) -> dict:
        return {
            "total_budget_usd": self.total_usd,
            "spent_usd": round(self.spent_usd, 6),
            "reserved_usd": round(self.reserved_usd, 6),
            "remaining_usd": None if self.total_usd is None else round(self.remaining, 6),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "calls": self.calls,
        }
