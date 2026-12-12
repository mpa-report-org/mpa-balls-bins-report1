#!/usr/bin/env python3
"""
Synthetic bin generator for the balls-into-bins experiments (Section 4.1).

A "bin" is a bit-vector of length n with exactly K ones (balls). The K one-
positions are a uniformly random K-subset of {0, ..., n-1}. Each instance is
parameterised along the three axes the assignment asks for:

  * size n          : 10^4 up to whatever --max-n your machine handles
  * density K/n     : uniform (~1/2), moderate (~0.1), near the promise (~t)
  * promise position: just above K = t*n, well above it, and below it
                      (sanity check, the promise is violated -> expect failure)

Regimes produced per (n, t):

  uniform       K = n/2
  moderate      K = n/10
  promise_just  K = ceil((1 + eps) * t * n)   (just above the promise)
  promise_well  K = ceil(well * t * n)        (well above the promise)
  promise_below K = floor(below * t * n)      (violates the promise)

Output format (one pair per instance):

  <name>.bin   n bits packed 8 per byte, LSB-first: bit i lives in
               byte i >> 3 at position i & 7. File size = ceil(n / 8) bytes.
  manifest.csv one row per instance: file, n, K, density, t, regime, seed,
               sha256 of the .bin file.

Generation is streamed in chunks (sequential hypergeometric split of K over
the chunks, then an exact uniform subset inside each chunk), so memory stays
bounded even for n = 10^9 or more. Everything is seeded, so the same command
always produces byte-identical files: the data never has to be committed.

Examples:
  python data/generate_synthetic.py                      # small tier (committed)
  python data/generate_synthetic.py --tier large         # 10^7 .. 10^9 (gitignored)
  python data/generate_synthetic.py --tier large --max-n 1e8
  python data/generate_synthetic.py --sizes 1e4 1e5 --t 0.05 --reps 3 --out data/custom
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np

CHUNK_BITS = 1 << 24  # 16 Mi bits per chunk (multiple of 8)

TIERS = {
    # committed to git: largest file is 125 KB
    "small": [10**4, 10**5, 10**6],
    # gitignored: regenerate locally, largest file is 125 MB
    "large": [10**7, 10**8, 10**9],
}

HERE = Path(__file__).resolve().parent


def regimes(n: int, t: float, eps: float, well: float, below: float) -> list[tuple[str, int, float]]:
    """Return (regime, K, t-used) triples for one n and one promise threshold t."""
    tn = t * n
    out = [
        ("uniform", n // 2, t),
        ("moderate", n // 10, t),
        ("promise_just", min(n, max(math.ceil((1 + eps) * tn), math.floor(tn) + 1)), t),
        ("promise_well", min(n, math.ceil(well * tn)), t),
        ("promise_below", max(0, math.floor(below * tn)), t),
    ]
    return out


def write_bin(path: Path, n: int, K: int, seed: int) -> str:
    """Stream a random n-bit vector with exactly K ones to `path`; return sha256."""
    rng = np.random.default_rng(seed)
    h = hashlib.sha256()
    remaining_n, remaining_k = n, K
    with open(path, "wb") as f:
        while remaining_n > 0:
            m = min(CHUNK_BITS, remaining_n)
            # how many of the remaining ones fall into this chunk (exact, uniform)
            if remaining_k == 0:
                k = 0
            elif remaining_k == remaining_n:
                k = m
            else:
                k = int(rng.hypergeometric(remaining_k, remaining_n - remaining_k, m))
            bits = np.zeros(m, dtype=np.uint8)
            if k:
                bits[rng.choice(m, size=k, replace=False)] = 1
            packed = np.packbits(bits, bitorder="little").tobytes()
            f.write(packed)
            h.update(packed)
            remaining_n -= m
            remaining_k -= k
    assert remaining_k == 0
    return h.hexdigest()


def fmt_n(n: int) -> str:
    e = int(round(math.log10(n)))
    return f"1e{e}" if 10**e == n else str(n)


def fmt_t(t: float) -> str:
    return f"{t:g}".replace(".", "p")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tier", choices=TIERS, default="small", help="preset size range (default: small)")
    p.add_argument("--sizes", type=float, nargs="+", help="explicit list of n (overrides --tier)")
    p.add_argument("--max-n", type=float, help="drop sizes above this (use for 'largest comfortable n')")
    p.add_argument("--t", type=float, nargs="+", default=[0.01, 0.001], help="promise thresholds t (default: 0.01 0.001)")
    p.add_argument("--eps", type=float, default=0.01, help="promise_just: K = (1+eps) t n (default 0.01)")
    p.add_argument("--well", type=float, default=3.0, help="promise_well: K = well * t n (default 3)")
    p.add_argument("--below", type=float, default=0.5, help="promise_below: K = below * t n (default 0.5)")
    p.add_argument("--reps", type=int, default=1, help="independent instances per configuration (default 1)")
    p.add_argument("--seed", type=int, default=20261212, help="base seed (default 20261212)")
    p.add_argument("--out", type=Path, help="output dir (default: data/synthetic/<tier>)")
    a = p.parse_args(argv)

    sizes = [int(s) for s in a.sizes] if a.sizes else TIERS[a.tier]
    if a.max_n:
        sizes = [n for n in sizes if n <= a.max_n]
    out = a.out or HERE / "synthetic" / ("custom" if a.sizes else a.tier)
    out.mkdir(parents=True, exist_ok=True)

    rows, seen = [], set()
    t0 = time.time()
    for n in sizes:
        for t in a.t:
            for regime, K, tt in regimes(n, t, a.eps, a.well, a.below):
                # uniform / moderate do not depend on t: emit them once per n
                key = (n, regime, None if regime in ("uniform", "moderate") else tt)
                if key in seen:
                    continue
                seen.add(key)
                for r in range(a.reps):
                    tag = "" if regime in ("uniform", "moderate") else f"_t{fmt_t(tt)}"
                    name = f"n{fmt_n(n)}_{regime}{tag}_r{r}.bin"
                    # deterministic per-instance seed, independent of generation order
                    seed = int.from_bytes(hashlib.sha256(f"{a.seed}|{name}".encode()).digest()[:8], "little")
                    digest = write_bin(out / name, n, K, seed)
                    rows.append([name, n, K, K / n, tt if tag else "", regime, seed, digest])
                    print(f"  {name:45s} K={K:<11d} K/n={K / n:.5f}", flush=True)

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "n", "K", "density", "t", "regime", "seed", "sha256"])
        w.writerows(rows)
    total = sum((out / r[0]).stat().st_size for r in rows)
    print(f"{len(rows)} instances, {total / 1e6:.1f} MB -> {out} ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
