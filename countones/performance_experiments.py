"""Performance experiments: phase timings, speedup/efficiency, communication and memory.

One timed repetition = one execution of the estimator (a single trial) as a Spark job:

  round 0 (exact_wr only)  coordinator draws quotas, broadcasts them to the machines
  local step               every machine samples its own bits and counts sampled ones
  communication            every machine sends its message to ONE coordinator partition
                           (reduceByKey into 1 partition = a real shuffle, so Spark
                           measures the bytes); comm="counts" sends (X_i, |A_i|, partial),
                           comm="sample" sends the sampled bits A_i (Algorithm 2, line 3)
  coordinator              final estimate on the driver

Algorithms compared (each is a row label "algo"):
  exact_count              baseline: every machine counts all its ones (exact, O(n/z) work)
  bern_ht/binomial         Algorithm 2, O(s/z) local work
  bern_ht/scan             Algorithm 2 with one coin per bit, O(n/z) local work
  bern_ht/sample           Algorithm 2 shipping the sampled bits (communication ablation)
  bern_oversample          lecture's oversample + subsample fix
  exact_wr                 exact-s sampling with an extra broadcast round
  quota_stratified         per-machine quotas with stratified estimate

Experiments
  strong    cores in {1,2,4,8} x n in {1e6,1e7,1e8,1e9}, z = 8 fixed (same layout for all)
  weak      n = 2.5e7 * cores, z = 8
  parts     cores = 8, n = 1e8, z in {8,16,32,64,128,256}

Warm-up 1 run, then --reps measured runs (default 5); reports the median. Spark is started
once per core count, not per trial; inputs are cached once per (n, z).
"""
from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_generator as dg
from . import estimator as est
from . import metrics, spark_runner, theory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

T_PROMISE, EPS, DENSITY = 0.1, 0.2, 0.11
DATA_SEED, SAMPLE_SEED = 20261212, 4242

ALGOS = [  # (label, variant, local method, comm)
    ("exact_count", "exact_count", "-", "counts"),
    ("bern_ht/binomial", "bern_ht", "binomial", "counts"),
    ("bern_ht/scan", "bern_ht", "scan", "counts"),
    ("bern_ht/sample", "bern_ht", "binomial", "sample"),
    ("bern_oversample", "bern_oversample", "binomial", "counts"),
    ("exact_wr", "exact_wr", "-", "counts"),
    ("quota_stratified", "quota_stratified", "-", "counts"),
]


def _rss_bytes() -> int:
    """Peak RSS of this Python worker process (Linux/macOS; psutil current RSS on Windows)."""
    try:
        import resource
    except ImportError:
        import psutil
        return int(psutil.Process().memory_info().rss)
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if platform.system() == "Darwin" else r * 1024)


def perf_local(part, variant, method, comm, n, s, z, cid, trial, quotas):
    """Local step of one execution; returns (0, message) for the shuffle to the coordinator."""
    pid, n_i, _k, packed = part
    t0 = time.perf_counter()
    rng = est.trial_rng(SAMPLE_SEED, cid, trial, pid)
    keep = comm == "sample"
    partial = 0.0
    if variant == "exact_count":
        bits = np.unpackbits(packed, bitorder="little")[:n_i]
        ones, size, sb = int(bits.sum(dtype=np.int64)), n_i, None
    elif variant in est.BERNOULLI:
        ones, size, sb = est.local_bernoulli(packed, n_i, est.bernoulli_rate(variant, n, s), rng, method, keep)
    elif variant == "exact_wr":
        ones, size, sb = est.local_with_replacement(packed, n_i, int(quotas[pid]), rng, keep)
    else:
        m = est.quota(variant, n, s, z, n_i)
        ones, size, sb = est.local_with_replacement(packed, n_i, m, rng, keep)
        partial = n_i * ones / m if m else 0.0
    compute = time.perf_counter() - t0
    if keep:
        payload = [(np.packbits(sb, bitorder="little").tobytes(), int(sb.size))]
        ones = 0  # coordinator recounts from the shipped bits
    else:
        payload = []
    msg = {"ones": ones, "size": size, "partial": partial, "samples": payload,
           "compute": [compute], "rss": [_rss_bytes()], "local_bytes": [int(packed.nbytes)]}
    return (0, msg)


def merge(a, b):
    return {"ones": a["ones"] + b["ones"], "size": a["size"] + b["size"], "partial": a["partial"] + b["partial"],
            "samples": a["samples"] + b["samples"], "compute": a["compute"] + b["compute"],
            "rss": a["rss"] + b["rss"], "local_bytes": a["local_bytes"] + b["local_bytes"]}


def coordinate(variant, n, s, msg, rng):
    ones, size = msg["ones"], msg["size"]
    if msg["samples"]:  # union of shipped samples A = A_1 u ... u A_z
        bits = np.concatenate([np.unpackbits(np.frombuffer(b, np.uint8), bitorder="little")[:m]
                               for b, m in msg["samples"]]) if size else np.zeros(0, np.uint8)
        if variant == "bern_oversample" and bits.size > s:
            bits = bits[rng.choice(bits.size, size=s, replace=False)]
            return n * int(bits.sum()) / s
        ones = int(bits.sum())
    if variant == "exact_count":
        return float(ones)
    y, _ = est.coordinator_estimate(variant, n, s, ones, size, msg["partial"], rng)
    return y


def time_once(sc, rdd, plan, algo, trial, cid):
    label, variant, method, comm = algo
    n, z = plan.n, plan.z
    s = theory.sample_size(n, T_PROMISE, EPS)
    group = f"{label}-{n}-{z}-{trial}-{time.time_ns()}"
    sc.setJobGroup(group, group)
    t0 = time.perf_counter()
    quotas = None
    if variant == "exact_wr":  # round 0: coordinator -> machines
        quotas = est.coordinator_quotas(n, s, plan.sizes, SAMPLE_SEED, cid, range(trial, trial + 1))[0]
    bq = sc.broadcast(quotas)
    t_bcast = time.perf_counter() - t0

    def step(part):
        return perf_local(part, variant, method, comm, n, s, z, cid, trial, bq.value)

    t1 = time.perf_counter()
    (_, msg), = rdd.map(step).reduceByKey(merge, numPartitions=1).collect()
    t_job = time.perf_counter() - t1
    t2 = time.perf_counter()
    y = coordinate(variant, n, s, msg, est.trial_rng(SAMPLE_SEED, cid, trial, 0xFFFFFFFE))
    t_coord = time.perf_counter() - t2
    total = time.perf_counter() - t0
    bq.unpersist()
    sm = metrics.stage_metrics(sc, group)
    return {
        "algo": label, "variant": variant, "method": method, "comm": comm, "n": n, "z": z, "s": s,
        "trial": trial, "Y": y, "rel_err": abs(y - plan.K) / plan.K,
        "total_s": total, "broadcast_s": t_bcast, "job_s": t_job, "coordinator_s": t_coord,
        "local_max_s": max(msg["compute"]), "local_sum_s": sum(msg["compute"]),
        "local_mean_s": float(np.mean(msg["compute"])),
        "worker_rss_max_bytes": max(msg["rss"]), "local_input_bytes_max": max(msg["local_bytes"]),
        "sample_size": msg["size"],
        "mpc_rounds": 2 if variant == "exact_wr" else 1,
        "spark_stages": sm.get("stages"), "spark_tasks": sm.get("numTasks"),
        "shuffle_write_bytes": sm.get("shuffleWriteBytes"), "shuffle_write_records": sm.get("shuffleWriteRecords"),
        "shuffle_read_bytes": sm.get("shuffleReadBytes"), "result_bytes": sm.get("resultSize"),
        "executor_run_ms": sm.get("executorRunTime"), "executor_cpu_ns": sm.get("executorCpuTime"),
        "gc_ms": sm.get("jvmGcTime"), "peak_exec_mem_bytes": sm.get("peakExecutionMemory"),
    }


def bench_input(sc, plan, cores, reps, exp, algos):
    rdd = dg.build_rdd(sc, plan)
    gen_s, total = spark_runner.materialise(rdd)
    assert total == plan.K
    cached_bytes = metrics.cached_rdd_bytes(sc)
    rows = []
    for algo in algos:
        cid = hash((exp, algo[0], plan.n, plan.z)) & 0x7FFFFFFF
        for rep in range(reps + 1):
            r = time_once(sc, rdd, plan, algo, rep, cid)
            r.update({"experiment": exp, "cores": cores, "rep": rep, "warmup": rep == 0,
                      "input_gen_s": gen_s, "cached_input_bytes": cached_bytes, "K": plan.K})
            rows.append(r)
        meas = [x for x in rows if x["algo"] == algo[0] and not x["warmup"]]
        print(f"  {exp:6s} cores={cores} n={plan.n:<11d} z={plan.z:<4d} {algo[0]:18s} median total "
              f"{np.median([x['total_s'] for x in meas]):.3f}s  local max {np.median([x['local_max_s'] for x in meas]):.4f}s"
              f"  shuffle {meas[-1]['shuffle_write_bytes']}B", flush=True)
    mem = metrics.executor_memory(sc)
    for r in rows:
        r.update(mem)
    rdd.unpersist()
    return rows


def run(exps, cores_list, sizes, reps, algos):
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for cores in cores_list:
        spark = spark_runner.get_spark(cores, app=f"perf-{cores}", ui=True,
                                       driver_mem=os.environ.get("COUNTONES_DRIVER_MEM", "3g"))
        sc = spark.sparkContext
        try:
            if "strong" in exps:
                for n in sizes:
                    plan = dg.make_plan(n, density=DENSITY, z=8, data_seed=DATA_SEED)
                    rows += bench_input(sc, plan, cores, reps, "strong", algos)
            if "weak" in exps:
                n = int(2.5e7 * cores)
                plan = dg.make_plan(n, density=DENSITY, z=8, data_seed=DATA_SEED)
                rows += bench_input(sc, plan, cores, reps, "weak", algos)
            if "parts" in exps and cores == max(cores_list):
                for z in [8, 16, 32, 64, 128, 256]:
                    plan = dg.make_plan(10**8, density=DENSITY, z=z, data_seed=DATA_SEED)
                    rows += bench_input(sc, plan, cores, reps, "parts", algos)
        finally:
            spark.stop()
        pd.DataFrame(rows).to_csv(RESULTS / "performance_runs.csv", index=False)
    df = pd.DataFrame(rows)
    summarise(df).to_csv(RESULTS / "performance_summary.csv", index=False)
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    m = df[~df["warmup"]]
    keys = ["experiment", "algo", "n", "z", "cores"]
    agg = m.groupby(keys).agg(
        reps=("total_s", "size"), total_s=("total_s", "median"), job_s=("job_s", "median"),
        broadcast_s=("broadcast_s", "median"), coordinator_s=("coordinator_s", "median"),
        local_max_s=("local_max_s", "median"), local_sum_s=("local_sum_s", "median"),
        input_gen_s=("input_gen_s", "first"), s=("s", "first"), sample_size=("sample_size", "median"),
        shuffle_write_bytes=("shuffle_write_bytes", "median"), shuffle_read_bytes=("shuffle_read_bytes", "median"),
        result_bytes=("result_bytes", "median"), spark_stages=("spark_stages", "median"),
        mpc_rounds=("mpc_rounds", "first"), worker_rss_max_bytes=("worker_rss_max_bytes", "max"),
        local_input_bytes_max=("local_input_bytes_max", "first"), cached_input_bytes=("cached_input_bytes", "first"),
        jvm_heap_peak=("jvm_heap_peak", "max"), mean_rel_err=("rel_err", "mean"),
    ).reset_index()
    # speedup vs 1 core for the same (experiment, algo, n, z); efficiency = speedup / cores
    base = agg[agg["cores"] == 1].set_index(["experiment", "algo", "n", "z"])
    def sp(row, col):
        k = (row["experiment"], row["algo"], row["n"], row["z"])
        return base.loc[k, col] / row[col] if k in base.index else np.nan
    agg["speedup_total"] = agg.apply(lambda r: sp(r, "total_s"), axis=1)
    agg["efficiency_total"] = agg["speedup_total"] / agg["cores"]
    # ESTIMATE, not a measurement: if the z local steps were perfectly packed onto
    # min(p, z) cores, the compute critical path would be local_sum / min(p, z). The rest of
    # the wall time is Spark scheduling, (de)serialisation, shuffle and driver work.
    agg["est_compute_path_s"] = agg["local_sum_s"] / np.minimum(agg["cores"], agg["z"])
    agg["est_framework_share"] = 1 - (agg["est_compute_path_s"] + agg["coordinator_s"]) / agg["total_s"]
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="*", default=["strong", "weak", "parts"])
    ap.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--sizes", type=float, nargs="+", default=[1e6, 1e7, 1e8, 1e9])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--algos", nargs="+", default=[a[0] for a in ALGOS])
    ap.add_argument("--summarise-only", action="store_true", help="rebuild the summary from performance_runs.csv")
    a = ap.parse_args(argv)
    if a.summarise_only:
        summarise(pd.read_csv(RESULTS / "performance_runs.csv")).to_csv(RESULTS / "performance_summary.csv", index=False)
        return
    algos = [x for x in ALGOS if x[0] in a.algos]
    run(set(a.experiments), sorted(a.cores), [int(n) for n in a.sizes], a.reps, algos)


if __name__ == "__main__":
    main()
