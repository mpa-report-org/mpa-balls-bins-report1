#!/usr/bin/env python3
"""
Load / verify bins written by generate_synthetic.py.

  from data.load_bins import load_bin, load_manifest
  bits = load_bin("data/synthetic/small/n1e4_uniform_r0.bin", n=10_000)  # uint8 0/1 array

  python data/load_bins.py data/synthetic/small   # check popcount + sha256 of every file
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np


def load_bin(path: str | Path, n: int) -> np.ndarray:
    """Return the bin as a length-n uint8 array of 0/1 (bit i = byte i>>3, bit i&7)."""
    raw = np.fromfile(path, dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:n]


def load_manifest(folder: str | Path) -> list[dict]:
    with open(Path(folder) / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n"], r["K"] = int(r["n"]), int(r["K"])
    return rows


def verify(folder: str | Path) -> bool:
    folder, ok = Path(folder), True
    for r in load_manifest(folder):
        path = folder / r["file"]
        if not path.exists():
            print(f"MISSING {r['file']}")
            ok = False
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        k = int(load_bin(path, r["n"]).sum(dtype=np.int64))
        good = digest == r["sha256"] and k == r["K"]
        ok &= good
        print(f"{'ok ' if good else 'BAD'} {r['file']}  K={k}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if all(verify(d) for d in (sys.argv[1:] or ["data/synthetic/small"])) else 1)
