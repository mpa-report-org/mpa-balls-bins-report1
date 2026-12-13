# Counting ones in a bin: an MPC sampling estimator on PySpark

2IMA35 Massively Parallel Algorithms, Report 1. We implement and evaluate the
estimator from Lecture 3 (`docs/03_Chernoff_Bound.pdf`). The input is n bits with
K ≥ tn ones. The goal is Y with (1 − ε)K ≤ Y ≤ (1 + ε)K, with probability at least
1 − 1/n².

- **Algorithm 1 (single machine):** draw exactly s = 9 ln n / (t ε²) bits uniformly
  with replacement, let X be the ones among them, and report Y = nX/s.
- **Algorithm 2 (ParallelEstimator):** z machines each hold about n/z bits. Every
  machine keeps each local bit independently with probability p = s/n, then sends
  what it sampled to a coordinator. The coordinator reports Y = nX/s.

## The multi-machine undersampling problem

In Algorithm 2 the machines cannot coordinate, so the realised sample size
|A| ~ Bin(n, s/n) is random, and in about half the runs it is below s. Fixed per-machine
quotas such as floor(s/z) undersample deterministically and collapse when z > s. We
implement and compare every way of handling this (`countones/estimator.py`):

| variant | sampling | estimate | what it tests |
|---|---|---|---|
| `exact_wr` | coordinator draws quotas s_i ~ Multinomial(s, n_i/n) and broadcasts them; machine i draws s_i with replacement | nX/s | Algorithm 1 semantics in MPC (exactly s, one extra round); with z = 1 it *is* Algorithm 1 |
| `bern_ht` | Bernoulli(p = s/n) per bit | nX/s | Algorithm 2 as written (ignores the shortfall; unbiased) |
| `bern_ratio` | Bernoulli(p) | nX/\|A\| | corrects for the realised sample size |
| `bern_oversample` | Bernoulli(p' = min(1, 2p ln n)), then the coordinator subsamples exactly s | nX_s/s | the lecture's fix (p. 4); falls back to nX/\|A\| and flags the trial if \|A\| < s |
| `quota_naive` | floor(s/z) per machine, with replacement | nX/s | the naive split; biased low as z grows |
| `quota_pooled` | floor(s/z) per machine | nX/Σs_i | fixes the count, still biased with unequal n_i |
| `quota_stratified` | ceil(s·n_i/n) per machine | Σ n_i X_i / s_i | unbiased for any partition sizes |

Each machine sends only (X_i, |A_i|, partial estimate), which is O(1) words. Shipping
the sampled bits themselves, as Algorithm 2 line 3 describes, is measured as a
communication ablation in the performance experiments.

## Layout

```
countones/
  theory.py                 s_theory, Chernoff bound, exact binomial success probabilities
  data_generator.py         distributed seeded input (exact K), balanced/skewed sizes,
                            random/clustered ones, or byte-range reads of stored .bin files
  estimator.py              machine-local step + coordinator step for every variant
  spark_runner.py           local[k] Spark setup; runs a batch of trials as one Spark job
  metrics.py                success rate + Wilson CI, errors, Spark REST shuffle/memory metrics
  accuracy_experiments.py   accuracy + ablations (200 trials per setting)
  performance_experiments.py  timing, speedup, efficiency, communication, memory
tests/test_estimator.py     known-answer and statistical tests (+ one Spark integration test)
data/                       stored bins and their generator (see data/README.md)
results/                    summary CSVs and figures (per-trial dumps in results/raw/ are gitignored)
docs/                       lecture notes, assignment, rubric
```

## Setup

Spark 4.x needs **Java 17 or 21** (not 25).

**Linux / WSL (recommended, used for the reported numbers).** On Windows, PySpark
cannot fork Python workers, so every Spark task starts a new interpreter. On the test
laptop that cost about 5 s per task, which makes timings meaningless. Under Linux the
worker daemon forks, so tasks cost milliseconds.

```bash
python3 -m venv ~/venvs/countones && ~/venvs/countones/bin/pip install -r requirements.txt
export PYSPARK_PYTHON=~/venvs/countones/bin/python
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export SPARK_LOCAL_IP=127.0.0.1        # WSL: otherwise Spark binds to a DNS-tunnel address and hangs
```

**Windows (works, but slow per task).**

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
```

`spark_runner.py` picks up a JDK 17 from `C:\Program Files\Eclipse Adoptium`. It also
forces a short JVM temp dir (`C:/sparktmp`), because the JVM's AF_UNIX pipe fails on
long `%TEMP%` paths.

## Running

```bash
python -m pytest -q tests                      # SKIP_SPARK=1 to skip the Spark integration test

python -m countones.accuracy_experiments                 # all accuracy experiments, 200 trials each
python -m countones.accuracy_experiments main sweep      # a subset
python -m countones.performance_experiments              # timing / scaling / communication
python -m countones.plots                                # figures -> results/figures/
```

Accuracy experiments (every one runs **all** variants, so each ablation axis covers
each variant):

| name | varies | fixed |
|---|---|---|
| `main` | n = 10³ … 10⁹ × K/n ∈ {0.08, 0.11, 0.5} | t = 0.1, ε = 0.2, s = s_theory, z = 8 (64 at 10⁹) |
| `sweep` | s/s_theory ∈ {0.01 … 2} | n ∈ {10⁶, 10⁸}, three densities |
| `machines` | z = 1 … 2048 | n = 10⁶, K/n = 0.11, s/s_theory ∈ {0.05, 1} |
| `layout` | random/clustered ones × balanced/skewed sizes × z ∈ {8, 64} | n = 10⁶ |
| `epst` | t ∈ {0.05, 0.1, 0.2} × ε ∈ {0.1, 0.2, 0.3} | K/n = 1.1t |
| `density` | K/n = 0.01 … 0.9 (below/at/above the promise) | t = 0.1 |
| `bins` | every stored bin in `data/synthetic/{tiny,small,large}` | ε = 0.2, t from the manifest |

If s_theory ≥ n we cap s = n (`s_capped`). At that point the Bernoulli variants read
every bit and are exact, and sampling has no advantage over exact counting.

## Data

Inputs are synthetic with known K (see `data/README.md`). The experiments generate them
on the executors from seeds. The driver only decides the z local sizes and local one
counts, so the full input is never collected centrally. Only the small stored tier
(n ≤ 10⁶, about 1 MB) is in git. Generate the others locally; they are gitignored:

```bash
python data/generate_synthetic.py --sizes 1000 --out data/synthetic/tiny
python data/generate_synthetic.py --tier large --max-n 1e8      # 10^7, 10^8 (~110 MB)
```

## Caveats for interpreting results

- 200/200 successes means 100 % observed success. It does not show that the failure
  probability is at most 1/n².
- Inputs below the promise are outside the guarantee. They may still succeed when s is
  large relative to 1/(K/n).
- `local[8]` is 8 threads (4 physical cores) on one laptop, not 8 MPC machines. Spark
  stages are not automatically MPC rounds.
- Accuracy runs batch the 200 trials, and all settings for one input, into one Spark job.
  Each trial uses its own seed per (trial, machine), so statistically these are
  independent executions. Performance runs time single executions.
