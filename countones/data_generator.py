"""Distributed synthetic input: n bits with exactly K ones, held by z machines (partitions).

The driver only decides z integers per machine (local size n_i and local ones k_i); every
machine then generates its own bits from a seed. The full input is never built centrally.

A partition record is a tuple (pid, n_i, k_i, packed) where `packed` is a uint8 array of
the machine's n_i bits, 8 per byte, LSB-first (same format as data/generate_synthetic.py).

Layout / balance options (ablations):
  sizes  = "balanced"  every machine holds n/z bits (the lecture's assumption)
           "skewed"    Zipf sizes n_i ~ 1/(i+1): machine 0 holds far more than the rest
  layout = "random"    the K ones are a uniform random K-subset of all n positions
                       (k_i is multivariate hypergeometric across machines)
           "clustered" the ones are packed onto the first machines (sorted input)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Partition = tuple  # (pid, n_i, k_i, packed uint8 array)


@dataclass
class Plan:
    n: int
    K: int
    z: int
    sizes: list[int]
    ones: list[int]
    data_seed: int
    layout: str = "random"
    balance: str = "balanced"
    source: str = "generate"
    path: str | None = None
    offsets: list[int] = field(default_factory=list)

    @property
    def density(self) -> float:
        return self.K / self.n


def split_sizes(n: int, z: int, balance: str = "balanced", align: int = 1) -> list[int]:
    """Local sizes n_i, sum = n, each >= 1. `align` rounds all but the last to a multiple."""
    if z < 1 or z > n:
        raise ValueError(f"need 1 <= z <= n, got z={z}, n={n}")
    if balance == "balanced":
        w = np.ones(z)
    elif balance == "skewed":
        w = 1.0 / np.arange(1, z + 1)
    else:
        raise ValueError(balance)
    raw = np.floor(w / w.sum() * n).astype(np.int64)
    if align > 1:
        raw = (raw // align) * align
    raw = np.maximum(raw, align if align > 1 else 1)
    raw[-1] = n - raw[:-1].sum()
    if raw[-1] < 1:
        raise ValueError("partition sizes do not fit; lower z")
    return [int(x) for x in raw]


def split_ones(sizes: list[int], K: int, layout: str, rng: np.random.Generator) -> list[int]:
    if K > sum(sizes):
        raise ValueError("K > n")
    if layout == "random":
        if sum(sizes) < 10**9:  # numpy's limit for multivariate_hypergeometric
            return [int(x) for x in rng.multivariate_hypergeometric(np.asarray(sizes, dtype=np.int64), K, method="marginals")]
        return split_ones(sizes, K, "proportional", rng)
    if layout == "proportional":
        # k_i = K n_i / n rounded by largest remainder (exact total); ones still uniform within
        # each machine. Used for n >= 1e9, where the exact hypergeometric split is unavailable.
        raw = np.asarray(sizes, dtype=np.float64) * K / sum(sizes)
        out = np.floor(raw).astype(np.int64)
        out[np.argsort(raw - out)[::-1][:K - int(out.sum())]] += 1
        return [int(x) for x in out]
    if layout == "clustered":
        out, left = [], K
        for m in sizes:
            k = min(m, left)
            out.append(k)
            left -= k
        return out
    raise ValueError(layout)


def make_plan(n: int, density: float | None = None, K: int | None = None, z: int = 8,
              balance: str = "balanced", layout: str = "random", data_seed: int = 12345) -> Plan:
    if K is None:
        K = int(round(density * n))
    sizes = split_sizes(n, z, balance)
    rng = np.random.default_rng(np.random.SeedSequence([data_seed, n, K, z, 7]))
    ones = split_ones(sizes, K, layout, rng)
    if layout == "random" and n >= 10**9:
        layout = "proportional"  # recorded so the results show which split was used
    return Plan(n=n, K=K, z=z, sizes=sizes, ones=ones, data_seed=data_seed, layout=layout, balance=balance)


GEN_CHUNK = 1 << 24  # bits per generation chunk (multiple of 8): bounds worker memory


def generate_partition(pid: int, n_i: int, k_i: int, data_seed: int) -> Partition:
    """Bits of one machine: exactly k_i ones at uniform positions among n_i (seeded).

    Streamed in chunks: k_i is split over the chunks by sequential hypergeometric draws,
    then each chunk gets a uniform subset, so the result is a uniform k_i-subset of n_i.
    """
    rng = np.random.default_rng(np.random.SeedSequence([data_seed, pid, n_i, k_i]))
    out = []
    left_n, left_k = n_i, k_i
    while left_n > 0:
        m = min(GEN_CHUNK, left_n)
        if left_k == 0:
            k = 0
        elif left_k == left_n:
            k = m
        else:
            k = int(rng.hypergeometric(left_k, left_n - left_k, m))
        bits = np.zeros(m, dtype=np.uint8)
        if k:
            bits[rng.choice(m, size=k, replace=False)] = 1
        out.append(np.packbits(bits, bitorder="little"))
        left_n -= m
        left_k -= k
    return (pid, n_i, k_i, out[0] if len(out) == 1 else np.concatenate(out))


def plan_from_bin(path: str | Path, n: int, K: int, z: int) -> Plan:
    """Partition an existing .bin file (data/synthetic/...) into z byte-aligned slices."""
    sizes = split_sizes(n, z, "balanced", align=8)
    offsets = [0] + list(np.cumsum(sizes)[:-1])
    return Plan(n=n, K=K, z=z, sizes=sizes, ones=[-1] * z, data_seed=0,
                source="file", path=str(path), offsets=[int(o) for o in offsets])


def read_partition(pid: int, path: str, offset_bits: int, n_i: int) -> Partition:
    """Each machine reads only its own byte range of the file."""
    start, nbytes = offset_bits // 8, (n_i + 7) // 8
    with open(path, "rb") as f:
        f.seek(start)
        packed = np.frombuffer(f.read(nbytes), dtype=np.uint8).copy()
    bits = np.unpackbits(packed, bitorder="little")[:n_i]
    k_i = int(bits.sum(dtype=np.int64))
    return (pid, n_i, k_i, np.packbits(bits, bitorder="little"))


def build_local(plan: Plan) -> list[Partition]:
    """In-process version (tests and the reference simulator)."""
    if plan.source == "file":
        return [read_partition(i, plan.path, plan.offsets[i], plan.sizes[i]) for i in range(plan.z)]
    return [generate_partition(i, plan.sizes[i], plan.ones[i], plan.data_seed) for i in range(plan.z)]


def build_rdd(sc, plan: Plan):
    """Distributed version: one Spark partition per machine; generation happens on executors."""
    if plan.source == "file":
        spec = [(i, plan.path, plan.offsets[i], plan.sizes[i]) for i in range(plan.z)]
        rdd = sc.parallelize(spec, plan.z).map(lambda a: read_partition(*a))
    else:
        seed = plan.data_seed
        spec = [(i, plan.sizes[i], plan.ones[i]) for i in range(plan.z)]
        rdd = sc.parallelize(spec, plan.z).map(lambda a: generate_partition(a[0], a[1], a[2], seed))
    return rdd
