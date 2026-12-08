"""Per-model client-side rate limiter (requests/minute and tokens/minute).

Sliding window over the last `window_s` seconds. Callers reserve an *estimated* token count
before the call and reconcile it with the real count afterwards. Waiters are served in
FIFO order (asyncio.Lock is fair), so a burst of 25+ requests is smoothed into the
configured limits instead of tripping provider 429s.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque


class _Event:
    __slots__ = ("t", "tokens")

    def __init__(self, t: float, tokens: int):
        self.t = t
        self.tokens = tokens


class RateLimiter:
    def __init__(self, rpm: int, tpm: int, window_s: float = 60.0, clock=time.monotonic,
                 tpd: int | None = None, day_s: float = 86400.0):
        self.rpm = max(1, rpm)
        self.tpm = max(1, tpm)
        self.tpd = tpd          # optional provider daily token cap (free tiers)
        self.window_s = window_s
        self.day_s = day_s
        self._clock = clock
        self._events: deque[_Event] = deque()
        self._day: deque[_Event] = deque()   # same event objects, 24 h window
        self._lock = asyncio.Lock()
        self._paused_until = 0.0
        self.pause_reason = ""

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0].t >= self.window_s:
            self._events.popleft()
        while self._day and now - self._day[0].t >= self.day_s:
            self._day.popleft()

    def day_remaining(self) -> float:
        """Tokens left under the daily cap (inf when no cap is configured)."""
        if self.tpd is None:
            return float("inf")
        self._prune(self._clock())
        return self.tpd - sum(e.tokens for e in self._day)

    def _wait_time(self, now: float, tokens: int) -> float:
        self._prune(now)
        if now < self._paused_until:
            return self._paused_until - now
        if self.tpd is not None and self._day:
            used_day = sum(e.tokens for e in self._day)
            if used_day + tokens > self.tpd:
                need, freed = used_day + tokens - self.tpd, 0
                for e in self._day:
                    freed += e.tokens
                    if freed >= need:
                        return e.t + self.day_s - now
                return self.day_s
        if len(self._events) >= self.rpm:
            return self._events[0].t + self.window_s - now
        used = sum(e.tokens for e in self._events)
        # A single call larger than the whole TPM budget is allowed only into an empty window.
        if used + tokens > self.tpm and self._events:
            # Wait until enough old events expire to make room.
            need = used + tokens - self.tpm
            freed = 0
            for e in self._events:
                freed += e.tokens
                if freed >= need:
                    return e.t + self.window_s - now
            return self._events[-1].t + self.window_s - now
        return 0.0

    async def acquire(self, tokens: int) -> _Event:
        """Block until the call fits in both windows; returns a handle for reconcile()."""
        async with self._lock:  # holding the lock while sleeping keeps strict FIFO order
            while True:
                now = self._clock()
                wait = self._wait_time(now, tokens)
                if wait <= 0:
                    ev = _Event(now, tokens)
                    self._events.append(ev)
                    if self.tpd is not None:
                        self._day.append(ev)
                    return ev
                await asyncio.sleep(min(wait, 5.0) + 0.001)

    def estimated_wait(self, tokens: int) -> float:
        """Lower bound on how long a new caller would wait (ignores callers already queued)."""
        return max(0.0, self._wait_time(self._clock(), tokens))

    def reconcile(self, ev: _Event, actual_tokens: int) -> None:
        ev.tokens = actual_tokens

    def pause(self, seconds: float, reason: str = "") -> None:
        """Provider said 429: stop sending to this model for `seconds`."""
        until = self._clock() + seconds
        if until >= self._paused_until:
            self._paused_until, self.pause_reason = until, reason

    def daily_blocked(self, tokens: int) -> bool:
        """True if the model is out of its daily quota (provider said so, or our own tokens_per_day)."""
        now = self._clock()
        if now < self._paused_until and self.pause_reason == "daily":
            return True
        return self.tpd is not None and self.day_remaining() < tokens

    # -- introspection for tests / metrics
    def window_usage(self) -> tuple[int, int]:
        self._prune(self._clock())
        return len(self._events), sum(e.tokens for e in self._events)
