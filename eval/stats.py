"""Confidence intervals for eval metrics.

34 scenarios is a small sample: one answer more or less right moves the mean by ~0.02, so every headline number
is reported with a 95% interval, and two runs are compared per scenario (paired), which removes the variation
between easy and hard scenarios from the comparison.
"""
from __future__ import annotations

import random
from statistics import fmean


def _percentiles(values: list[float], level: float) -> tuple[float, float]:
    values = sorted(values)
    lo_i = int((1 - level) / 2 * (len(values) - 1))
    hi_i = int((1 + level) / 2 * (len(values) - 1) + 0.5)
    return values[lo_i], values[hi_i]


def bootstrap_mean_ci(xs: list[float], n_boot: int = 10_000, level: float = 0.95,
                      seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high): percentile bootstrap over scenarios. Fixed seed, so a report reproduces exactly."""
    if not xs:
        return 0.0, 0.0, 0.0
    if len(xs) == 1:
        return xs[0], xs[0], xs[0]
    rng = random.Random(seed)
    n = len(xs)
    means = [fmean(rng.choices(xs, k=n)) for _ in range(n_boot)]
    lo, hi = _percentiles(means, level)
    return fmean(xs), lo, hi


def paired_diff_ci(a: list[float], b: list[float], **kw) -> tuple[float, float, float]:
    """(mean of b - a, low, high) over the same scenarios in the same order. An interval that excludes 0 means
    the change is unlikely to be noise."""
    if len(a) != len(b):
        raise ValueError("paired comparison needs the same scenarios in both runs")
    return bootstrap_mean_ci([y - x for x, y in zip(a, b, strict=True)], **kw)
