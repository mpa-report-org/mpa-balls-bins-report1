"""Closed-form quantities from Lecture 3 (Concentration Bounds), used to check experiments.

Notation follows the lecture: n bits, K = O ones, promise K >= t n, target (1 +- eps) K,
s = sample size, p = s / n the per-bit Bernoulli rate of ParallelEstimator.
"""
from __future__ import annotations

import math

from scipy import stats


def s_theory(n: int, t: float, eps: float) -> float:
    """Simplified sufficient sample size s >= 9 ln n / (t eps^2) (Lecture 3, p. 3)."""
    return 9.0 * math.log(n) / (t * eps * eps)


def s_theory_tight(n: int, t: float, eps: float) -> float:
    """Unsimplified bound s >= 3 (ln 2 + 2 ln n) / (t eps^2) before using ln 2 <= ln n."""
    return 3.0 * (math.log(2) + 2.0 * math.log(n)) / (t * eps * eps)


def sample_size(n: int, t: float, eps: float, ratio: float = 1.0) -> int:
    """Integer sample size used in the experiments: ceil(ratio * s_theory)."""
    return max(1, math.ceil(ratio * s_theory(n, t, eps)))


def chernoff_failure_bound(mean_x: float, eps: float) -> float:
    """Lemma 1: Pr[|X - E X| >= eps E X] <= 2 exp(-eps^2 E X / 3) (capped at 1)."""
    return min(1.0, 2.0 * math.exp(-eps * eps * mean_x / 3.0))


def _success_from_binomial(trials: int, prob: float, scale: float, K: int, eps: float) -> float:
    """Pr[|scale * X - K| <= eps K] for X ~ Bin(trials, prob)."""
    if K == 0:
        return float("nan")
    lo = math.ceil((1 - eps) * K / scale - 1e-9)
    hi = math.floor((1 + eps) * K / scale + 1e-9)
    if hi < lo:
        return 0.0
    dist = stats.binom(trials, prob)
    return float(dist.cdf(hi) - dist.cdf(lo - 1))


def exact_success(variant: str, n: int, K: int, s: int, eps: float) -> float:
    """Exact success probability where the sampling distribution is a plain binomial.

    exact_wr : Algorithm 1, s draws with replacement -> X ~ Bin(s, K/n),     Y = n X / s
    bern_ht  : Algorithm 2 as written, each bit with p -> X ~ Bin(K, p),     Y = n X / s
    Other variants have no simple closed form; NaN is returned.
    """
    if variant == "exact_wr":
        return _success_from_binomial(s, K / n, n / s, K, eps)
    if variant == "bern_ht":
        p = min(1.0, s / n)
        return _success_from_binomial(K, p, n / s, K, eps)
    return float("nan")


def estimator_variance(variant: str, n: int, K: int, s: int) -> float:
    """Var(Y) for the two binomial variants (the extra Bernoulli-count noise shows up here).

    exact_wr : n^2/s * (K/n)(1 - K/n) = (K n / s)(1 - K/n)
    bern_ht  : (n/s)^2 * K p (1 - p)  = (K n / s)(1 - s/n)
    """
    if variant == "exact_wr":
        return K * n / s * (1 - K / n)
    if variant == "bern_ht":
        p = min(1.0, s / n)
        return (n / s) ** 2 * K * p * (1 - p)
    return float("nan")
