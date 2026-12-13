"""Sampling estimators for the number of ones K, as machine-local + coordinator steps.

Variants (the undersampling ablation). s is the target sample size, p = s/n.

  exact_wr          Algorithm 1 semantics: exactly s draws with replacement, uniform over
                    all n bits. In MPC the coordinator draws the per-machine quotas
                    s_i ~ Multinomial(s, n_i/n) and broadcasts them (one extra round);
                    machine i then draws s_i local positions with replacement.
                    Y = n X / s. With z = 1 this is literally Algorithm 1.
  bern_ht           Algorithm 2 (ParallelEstimator) as written: every bit kept
                    independently with prob. p; Y = n X / s. The realised sample size
                    |A| ~ Bin(n, p) is random and often < s (undersampling); this
                    estimator ignores that (Horvitz-Thompson: still unbiased).
  bern_ratio        Same sample, but corrects for the realised size: Y = n X / |A|.
  bern_oversample   Lecture's fix (p. 4): keep each bit with p' = min(1, 2 p ln n) so that
                    |A| >= s w.h.p., then the coordinator draws exactly s of A uniformly
                    without replacement; Y = n X_s / s. If |A| < s anyway (shortfall) it
                    falls back to Y = n X / |A| and the trial is flagged.
  quota_naive       Each machine draws a fixed floor(s/z) with replacement and the
                    coordinator pretends it got s: Y = n X / s. Integer rounding and
                    unequal n_i make this undersample and bias low as z grows.
  quota_pooled      Same samples, divides by the realised total z*floor(s/z):
                    fixes the count, still biased when machines hold unequal n_i.
  quota_stratified  Machine i draws s_i = ceil(s n_i / n) and reports n_i X_i / s_i;
                    Y = sum_i n_i X_i / s_i. Unbiased for any partition sizes.

Every machine returns, per trial, (ones X_i, sample size |A_i|, partial estimate). That is
O(1) words per machine: the communication the coordinator needs. Shipping the sampled bits
themselves (Algorithm 2, line 3) is available as comm="sample" in the performance code.
"""
from __future__ import annotations

import math

import numpy as np

VARIANTS = ["exact_wr", "bern_ht", "bern_ratio", "bern_oversample",
            "quota_naive", "quota_pooled", "quota_stratified"]
BERNOULLI = {"bern_ht", "bern_ratio", "bern_oversample"}
QUOTA = {"quota_naive", "quota_pooled", "quota_stratified"}

SCAN_CHUNK = 1 << 22


def bits_at(packed: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Bit values at positions `pos` of an LSB-first packed array (no unpacking)."""
    return (packed[pos >> 3] >> (pos & 7).astype(np.uint8)) & 1


def bernoulli_rate(variant: str, n: int, s: int) -> float:
    p = s / n
    if variant == "bern_oversample":
        p = 2.0 * p * math.log(n)
    return min(1.0, p)


def quota(variant: str, n: int, s: int, z: int, n_i: int) -> int:
    if variant in ("quota_naive", "quota_pooled"):
        return s // z
    if variant == "quota_stratified":
        return max(1, math.ceil(s * n_i / n))
    raise ValueError(variant)


def trial_rng(sample_seed: int, config_id: int, trial: int, pid: int) -> np.random.Generator:
    """Independent stream per (experiment config, trial, machine)."""
    return np.random.default_rng(np.random.SeedSequence(sample_seed, spawn_key=(config_id, trial, pid)))


# ----------------------------------------------------------------------------- local step
def local_bernoulli(packed: np.ndarray, n_i: int, p: float, rng: np.random.Generator,
                    method: str = "binomial", keep_sample: bool = False):
    """Keep every local bit independently with probability p.

    binomial : draw |A_i| ~ Bin(n_i, p), then |A_i| distinct uniform positions (p <= 0.02),
               or walk with Geometric(p) gaps between kept bits (p > 0.02). Both have the
               same distribution as per-bit coins, with O(|A_i|) work.
    scan     : one coin per local bit (O(n_i) work), the literal description.
    Returns (ones, size, sampled_bits or None).
    """
    if p >= 1.0:
        bits = np.unpackbits(packed, bitorder="little")[:n_i]
        return int(bits.sum(dtype=np.int64)), n_i, (bits if keep_sample else None)
    if method == "binomial" and p > 0.02:
        # dense rate: gaps between kept bits are Geometric(p) -> exact Bernoulli process, O(p n_i)
        pos_parts, last, chunk = [], -1, int(n_i * p * 1.05) + 64
        while last < n_i - 1:
            g = np.cumsum(rng.geometric(p, size=chunk)) + last
            pos_parts.append(g)
            last = int(g[-1])
        pos = np.concatenate(pos_parts)
        pos = pos[pos < n_i]
        sb = bits_at(packed, pos)
        return int(sb.sum(dtype=np.int64)), int(pos.size), (sb if keep_sample else None)
    if method == "binomial":
        m = int(rng.binomial(n_i, p))
        if m == 0:
            return 0, 0, (np.zeros(0, np.uint8) if keep_sample else None)
        pos = rng.choice(n_i, size=m, replace=False)
        sb = bits_at(packed, pos)
        return int(sb.sum(dtype=np.int64)), m, (sb if keep_sample else None)
    if method == "scan":
        ones = size = 0
        kept = []
        for lo in range(0, n_i, SCAN_CHUNK):
            hi = min(n_i, lo + SCAN_CHUNK)
            bits = np.unpackbits(packed[lo >> 3:(hi + 7) >> 3], bitorder="little")[:hi - lo]
            mask = rng.random(hi - lo) < p
            sb = bits[mask]
            ones += int(sb.sum(dtype=np.int64))
            size += int(mask.sum())
            if keep_sample:
                kept.append(sb)
        return ones, size, (np.concatenate(kept) if keep_sample and kept else None)
    raise ValueError(method)


def local_with_replacement(packed: np.ndarray, n_i: int, m: int, rng: np.random.Generator,
                           keep_sample: bool = False):
    if m <= 0:
        return 0, 0, (np.zeros(0, np.uint8) if keep_sample else None)
    sb = bits_at(packed, rng.integers(0, n_i, size=m))
    return int(sb.sum(dtype=np.int64)), m, (sb if keep_sample else None)


def local_step(part, variant: str, n: int, s: int, z: int, sample_seed: int, config_id: int,
               trials: range, quotas: np.ndarray | None = None, method: str = "binomial") -> np.ndarray:
    """Run the machine-local step for a batch of independent trials.

    Returns an array (len(trials), 3): ones X_i, sample size |A_i|, partial estimate.
    `quotas` (trials x z) is the coordinator's broadcast for exact_wr.
    """
    pid, n_i, _k_i, packed = part
    out = np.zeros((len(trials), 3), dtype=np.float64)
    for row, tr in enumerate(trials):
        rng = trial_rng(sample_seed, config_id, tr, pid)
        if variant in BERNOULLI:
            ones, size, _ = local_bernoulli(packed, n_i, bernoulli_rate(variant, n, s), rng, method)
            partial = 0.0
        elif variant == "exact_wr":
            ones, size, _ = local_with_replacement(packed, n_i, int(quotas[row, pid]), rng)
            partial = 0.0
        elif variant in QUOTA:
            m = quota(variant, n, s, z, n_i)
            ones, size, _ = local_with_replacement(packed, n_i, m, rng)
            partial = n_i * ones / m if m else 0.0
        else:
            raise ValueError(variant)
        out[row] = (ones, size, partial)
    return out


# ----------------------------------------------------------------------------- coordinator
def coordinator_quotas(n: int, s: int, sizes: list[int], sample_seed: int, config_id: int,
                       trials: range) -> np.ndarray:
    """exact_wr round 1: s_i ~ Multinomial(s, n_i / n) per trial (broadcast to machines)."""
    probs = np.asarray(sizes, dtype=np.float64) / n
    out = np.zeros((len(trials), len(sizes)), dtype=np.int64)
    for row, tr in enumerate(trials):
        rng = trial_rng(sample_seed, config_id, tr, -1 & 0xFFFFFFFF)
        out[row] = rng.multinomial(s, probs)
    return out


def coordinator_estimate(variant: str, n: int, s: int, ones: float, size: float, partial: float,
                         rng: np.random.Generator) -> tuple[float, int]:
    """Final estimate Y from the aggregated (X, |A|, sum of partials). Returns (Y, fallback flag)."""
    ones, size = int(round(ones)), int(round(size))
    if variant in ("exact_wr", "bern_ht", "quota_naive"):
        return n * ones / s, 0
    if variant in ("bern_ratio", "quota_pooled"):
        return (n * ones / size if size else 0.0), int(size == 0)
    if variant == "bern_oversample":
        if size >= s:
            # uniform s-subset of A without replacement: ones in it are hypergeometric
            x = int(rng.hypergeometric(ones, size - ones, s)) if s < size else ones
            return n * x / s, 0
        return (n * ones / size if size else 0.0), 1
    if variant == "quota_stratified":
        return float(partial), 0
    raise ValueError(variant)


def run_reference(parts, variant: str, n: int, s: int, sample_seed: int = 1, config_id: int = 0,
                  trials: range = range(1), method: str = "binomial") -> list[dict]:
    """Same computation without Spark: map over machines in-process, then coordinate."""
    z = len(parts)
    sizes = [p[1] for p in parts]
    quotas = coordinator_quotas(n, s, sizes, sample_seed, config_id, trials) if variant == "exact_wr" else None
    agg = sum(local_step(p, variant, n, s, z, sample_seed, config_id, trials, quotas, method) for p in parts)
    return finish_trials(agg, variant, n, s, sample_seed, config_id, trials)


def finish_trials(agg: np.ndarray, variant: str, n: int, s: int, sample_seed: int, config_id: int,
                  trials: range) -> list[dict]:
    rows = []
    for row, tr in enumerate(trials):
        rng = trial_rng(sample_seed, config_id, tr, 0xFFFFFFFE)
        y, fb = coordinator_estimate(variant, n, s, *agg[row], rng=rng)
        rows.append({"trial": tr, "Y": y, "X": int(round(agg[row, 0])),
                     "sample_size": int(round(agg[row, 1])), "fallback": fb})
    return rows
