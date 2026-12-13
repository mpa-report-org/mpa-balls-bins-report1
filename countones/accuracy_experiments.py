"""Accuracy experiments and ablations (200 independent trials per setting by default).

Every experiment runs *all* estimator variants on the same cached input, so each ablation
axis is covered for every variant (no variant is only tested where it looks good).

  main      n x density at s = s_theory                    (required 200-trial accuracy)
  sweep     s / s_theory from 0.01 to 2                     (sample-complexity curve)
  machines  number of machines z = 1 .. 2048                (multi-machine undersampling)
  layout    random/clustered ones x balanced/skewed sizes   (data placement)
  epst      promise t x accuracy eps                        (parameter sensitivity)
  density   K/n from far below to far above the promise     (promise violation)
  bins      the 24 committed bins in data/synthetic/small   (cross-check on stored data)

Outputs: results/accuracy_<exp>.csv (one row per setting x variant) and
results/raw/accuracy_<exp>_trials.csv.gz (one row per trial, gitignored).
"""
from __future__ import annotations

import argparse
import itertools
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_generator as dg
from . import estimator as est
from . import metrics, spark_runner, theory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"

T_PROMISE, EPS = 0.1, 0.2
DENSITIES = [0.08, 0.11, 0.50]  # below, near, above the promise t = 0.1
RATIOS_SWEEP = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
DATA_SEED = 20261212
SAMPLE_SEED = 777


def config_id(*key) -> int:
    return zlib.crc32(repr(key).encode()) & 0x7FFFFFFF


def run_setting(sc, rdd, plan, t, eps, ratio, trials, variants, exp, extra, raw_rows, cap_at_n=False):
    """All variants for one (input, t, eps, ratio). Returns summary rows.

    cap_at_n: if s_theory > n, use s = n (reading everything is cheaper than sampling).
    """
    s = theory.sample_size(plan.n, t, eps, ratio)
    capped = cap_at_n and s > plan.n
    if capped:
        s = plan.n
    st = theory.s_theory(plan.n, t, eps)
    rows = []
    for v in variants:
        cid = config_id(exp, plan.n, plan.K, plan.z, plan.layout, plan.balance, t, eps, ratio, v)
        t0 = time.perf_counter()
        tr = spark_runner.run_trials_spark(sc, rdd, plan, v, s, range(trials), SAMPLE_SEED, cid)
        el = time.perf_counter() - t0
        summ = metrics.summarise_trials(tr, plan.K, s, eps)
        mean_x = s * plan.K / plan.n
        row = {
            "experiment": exp, "variant": v, "n": plan.n, "K": plan.K, "density": plan.density,
            "t": t, "eps": eps, "ratio": ratio, "s": s, "s_theory": st, "q": s / plan.n,
            "p_bernoulli": est.bernoulli_rate(v, plan.n, s) if v in est.BERNOULLI else np.nan,
            "z": plan.z, "layout": plan.layout, "balance": plan.balance,
            "promise_holds": plan.K >= t * plan.n,
            "local_mem_ok": min(plan.sizes) >= s,  # lecture: b = n/z >= s
            "min_local_n": min(plan.sizes), "max_local_n": max(plan.sizes),
            **summ,
            "theory_success": theory.exact_success(v, plan.n, plan.K, s, eps),
            "chernoff_fail_bound": theory.chernoff_failure_bound(mean_x, eps),
            "chernoff_fail_bound_promise": theory.chernoff_failure_bound(s * t, eps),
            "theory_rel_sd": np.sqrt(theory.estimator_variance(v, plan.n, plan.K, s)) / plan.K,
            "s_capped": capped,
            "seconds": el,
            **extra,
        }
        rows.append(row)
        for r in tr:
            raw_rows.append({"experiment": exp, "variant": v, "n": plan.n, "K": plan.K, "z": plan.z,
                             "layout": plan.layout, "balance": plan.balance, "t": t, "eps": eps,
                             "ratio": ratio, "s": s, **r,
                             "rel_err": abs(r["Y"] - plan.K) / plan.K if plan.K else np.nan, **extra})
        print(f"  {exp:8s} n={plan.n:<9d} d={plan.density:.4f} z={plan.z:<5d} {plan.layout[:4]}/{plan.balance[:4]}"
              f" t={t} eps={eps} r={ratio:<5} s={s:<7d} {v:17s} succ={summ['success_rate']:.3f}"
              f" bias={summ['rel_bias']:+.4f} short={summ['shortfall_rate']:.2f} ({el:.1f}s)", flush=True)
    return rows


def with_input(sc, plan):
    rdd = dg.build_rdd(sc, plan)
    secs, total = spark_runner.materialise(rdd)
    if plan.source == "generate":
        assert total == plan.K, (total, plan.K)
    else:
        plan.K = total
    return rdd


def exp_main(sc, trials, variants):
    out, raw = [], []
    for n in [10**5, 5 * 10**5, 10**6, 10**7]:
        for d in DENSITIES:
            plan = dg.make_plan(n, density=d, z=8, data_seed=DATA_SEED)
            rdd = with_input(sc, plan)
            out += run_setting(sc, rdd, plan, T_PROMISE, EPS, 1.0, trials, variants, "main", {}, raw)
            rdd.unpersist()
    return out, raw


def exp_sweep(sc, trials, variants):
    out, raw = [], []
    for d in DENSITIES:
        plan = dg.make_plan(10**6, density=d, z=8, data_seed=DATA_SEED)
        rdd = with_input(sc, plan)
        for r in RATIOS_SWEEP:
            out += run_setting(sc, rdd, plan, T_PROMISE, EPS, r, trials, variants, "sweep", {}, raw)
        rdd.unpersist()
    return out, raw


def exp_machines(sc, trials, variants):
    out, raw = [], []
    for z in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
        plan = dg.make_plan(10**6, density=0.11, z=z, data_seed=DATA_SEED)
        rdd = with_input(sc, plan)
        for r in [0.05, 1.0]:
            out += run_setting(sc, rdd, plan, T_PROMISE, EPS, r, trials, variants, "machines", {}, raw)
        rdd.unpersist()
    return out, raw


def exp_layout(sc, trials, variants):
    out, raw = [], []
    for d, z, layout, bal in itertools.product([0.11, 0.5], [8, 64], ["random", "clustered"], ["balanced", "skewed"]):
        plan = dg.make_plan(10**6, density=d, z=z, layout=layout, balance=bal, data_seed=DATA_SEED)
        rdd = with_input(sc, plan)
        for r in [0.1, 1.0]:
            out += run_setting(sc, rdd, plan, T_PROMISE, EPS, r, trials, variants, "layout", {}, raw)
        rdd.unpersist()
    return out, raw


def exp_epst(sc, trials, variants):
    out, raw = [], []
    for t in [0.05, 0.1, 0.2]:
        plan = dg.make_plan(10**6, density=1.1 * t, z=8, data_seed=DATA_SEED)
        rdd = with_input(sc, plan)
        for eps, r in itertools.product([0.1, 0.2, 0.3], [0.1, 1.0]):
            out += run_setting(sc, rdd, plan, t, eps, r, trials, variants, "epst", {}, raw)
        rdd.unpersist()
    return out, raw


def exp_density(sc, trials, variants):
    out, raw = [], []
    for d in [0.01, 0.02, 0.04, 0.06, 0.08, 0.09, 0.1, 0.11, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9]:
        plan = dg.make_plan(10**6, density=d, z=8, data_seed=DATA_SEED)
        rdd = with_input(sc, plan)
        for r in [0.1, 1.0]:
            out += run_setting(sc, rdd, plan, T_PROMISE, EPS, r, trials, variants, "density", {}, raw)
        rdd.unpersist()
    return out, raw


def exp_bins(sc, trials, variants):
    from data.load_bins import load_manifest
    folder = ROOT / "data" / "synthetic" / "small"
    out, raw = [], []
    for row in load_manifest(folder):
        t = float(row["t"]) if row["t"] else T_PROMISE
        plan = dg.plan_from_bin(folder / row["file"], row["n"], row["K"], z=8)
        rdd = with_input(sc, plan)
        assert plan.K == row["K"]
        out += run_setting(sc, rdd, plan, t, EPS, 1.0, trials, variants, "bins",
                           {"file": row["file"], "regime": row["regime"]}, raw, cap_at_n=True)
        rdd.unpersist()
    return out, raw


EXPERIMENTS = {"main": exp_main, "sweep": exp_sweep, "machines": exp_machines, "layout": exp_layout,
               "epst": exp_epst, "density": exp_density, "bins": exp_bins}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="*", help=f"subset of {list(EXPERIMENTS)} (default: all)")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--variants", nargs="+", default=est.VARIANTS)
    a = ap.parse_args(argv)
    bad = set(a.experiments) - set(EXPERIMENTS)
    if bad:
        ap.error(f"unknown experiments {bad}")
    RESULTS.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    spark = spark_runner.get_spark(a.cores, app="accuracy", ui=False)
    sc = spark.sparkContext
    try:
        for name in a.experiments or list(EXPERIMENTS):
            t0 = time.time()
            print(f"== {name}", flush=True)
            rows, raw = EXPERIMENTS[name](sc, a.trials, a.variants)
            pd.DataFrame(rows).to_csv(RESULTS / f"accuracy_{name}.csv", index=False)
            pd.DataFrame(raw).to_csv(RAW / f"accuracy_{name}_trials.csv.gz", index=False)
            print(f"== {name} done in {time.time() - t0:.0f}s, {len(rows)} rows", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
