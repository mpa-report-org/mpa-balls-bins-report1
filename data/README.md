# Synthetic datasets (Section 4.1)

A **bin** is an `n`-bit vector with exactly `K` ones (balls) at uniformly
random positions. Instances vary along the three axes from the assignment:

| Axis | Values |
|---|---|
| size `n` | `10^4, 10^5, 10^6` (committed), `10^7, 10^8, 10^9` (generate locally) |
| density `K/n` | uniform `1/2`, moderate `0.1`, near the promise `≈ t` |
| position vs promise `K = tn` | just above `(1.01·tn)`, well above `(3·tn)`, below `(0.5·tn)` = sanity check, should fail |

Default promise thresholds: `t ∈ {0.01, 0.001}`. Change them with `--t`.

## What is in git

Only `synthetic/small/` (24 files, about 1.1 MB in total). Everything bigger is
**gitignored**: the generator is seeded, so the same command produces
byte-identical files on every machine. Check this with the `sha256` column in
`manifest.csv`.

## Regenerate / generate more

Requires Python 3.9+ and numpy.

```bash
# small tier (already committed, rebuilds identically)
python data/generate_synthetic.py

# large tier: 10^7, 10^8, 10^9 bits -> data/synthetic/large/ (about 1.1 GB, a few minutes)
python data/generate_synthetic.py --tier large

# cap at whatever your machine handles comfortably
python data/generate_synthetic.py --tier large --max-n 1e8

# tiny tier used by the `bins` experiment (10^3 bits, below where sampling pays off)
python data/generate_synthetic.py --sizes 1000 --out data/synthetic/tiny

# custom: own sizes / thresholds / repetitions -> data/synthetic/custom/
python data/generate_synthetic.py --sizes 1e4 1e6 --t 0.05 --reps 5

# verify popcount + checksum of every file in a folder
python data/load_bins.py data/synthetic/small
```

Generation is streamed in 16 Mi-bit chunks, so memory stays low even at `n = 10^9`
(about 2 s per 10^7 bits, single-threaded).

## File format

- `<name>.bin`: `n` bits packed 8 per byte, **LSB-first**. Bit `i` is
  `(byte[i >> 3] >> (i & 7)) & 1`. The file size is `ceil(n/8)` bytes.
- `manifest.csv`: `file, n, K, density, t, regime, seed, sha256`.
- Names look like `n1e6_promise_just_t0p01_r0.bin`
  (`n`, regime, `t` with `.`→`p`, repetition).

Loading the data:

```python
from data.load_bins import load_bin, load_manifest
for row in load_manifest("data/synthetic/small"):
    bits = load_bin(f"data/synthetic/small/{row['file']}", row["n"])  # uint8 0/1 array
```

```c
// C / C++: read the file into uint8_t buf[]; then
int bit = (buf[i >> 3] >> (i & 7)) & 1;
```

## Why synthetic (justification for the report)

Synthetic bins let us control `n`, `K` and the distance to the promise
`K = tn` independently and exactly, which is what the scaling and
promise-sensitivity experiments need. Real data cannot be tuned to sit just
above, well above, or below a chosen threshold. The one-positions are a uniformly
random `K`-subset (exact `K`, not Bernoulli), so the density is exactly the
one we intend to test.
