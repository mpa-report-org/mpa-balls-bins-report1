"""Spark session setup (local[k]) and the distributed execution of one estimator config.

Windows notes, learned the hard way on the test laptop:
  * Spark 4.x needs Java 17/21; JDK 25 is not supported. JAVA_HOME is pointed at a JDK 17
    if one is found and JAVA_HOME is unset.
  * The JVM's internal pipe uses an AF_UNIX socket in %TEMP%; a long temp path breaks it
    ("Invalid argument: connect"). We force a short tmp dir (SPARK_SHORT_TMP, default
    C:/sparktmp).
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np

from . import estimator as est


def _prepare_env() -> None:
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    # Python workers must be able to import this package
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pp = os.environ.get("PYTHONPATH", "")
    if root not in pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = root + (os.pathsep + pp if pp else "")
    if os.name == "nt":
        if not os.environ.get("JAVA_HOME") or "jdk-25" in os.environ.get("JAVA_HOME", ""):
            cands = sorted(glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-17*")) + \
                sorted(glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-21*"))
            if cands:
                os.environ["JAVA_HOME"] = cands[-1]
        tmp = os.environ.get("SPARK_SHORT_TMP", "C:/sparktmp")
        os.makedirs(tmp, exist_ok=True)
        opt = f"-Djdk.net.unixdomain.tmpdir={tmp} -Djava.io.tmpdir={tmp}"
        if opt not in os.environ.get("JAVA_TOOL_OPTIONS", ""):
            os.environ["JAVA_TOOL_OPTIONS"] = (os.environ.get("JAVA_TOOL_OPTIONS", "") + " " + opt).strip()
        os.environ.setdefault("SPARK_LOCAL_DIRS", tmp)


def get_spark(cores: int = 8, app: str = "count-ones", driver_mem: str = "4g", ui: bool = True):
    _prepare_env()
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.master(f"local[{cores}]").appName(app)
             .config("spark.driver.memory", driver_mem)
             .config("spark.ui.enabled", "true" if ui else "false")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.python.worker.reuse", "true")
             .config("spark.default.parallelism", str(cores))
             .config("spark.sql.shuffle.partitions", str(cores))
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def run_trials_spark(sc, rdd, plan, variant: str, s: int, trials: range, sample_seed: int,
                     config_id: int, method: str = "binomial") -> list[dict]:
    """Run a batch of independent trials of one estimator on the cached distributed input.

    Trials are batched in one Spark job: each machine runs its local step for all trials
    (independent seeds), returns a (T, 3) array, and the arrays are summed on the way to the
    coordinator. Statistically this is T separate executions of the algorithm.
    """
    n, z = plan.n, plan.z
    quotas = None
    if variant == "exact_wr":
        quotas = est.coordinator_quotas(n, s, plan.sizes, sample_seed, config_id, trials)
    bq = sc.broadcast(quotas)

    def step(part):
        return est.local_step(part, variant, n, s, z, sample_seed, config_id, trials, bq.value, method)

    agg = rdd.map(step).treeReduce(np.add, depth=2)
    bq.unpersist()
    return est.finish_trials(agg, variant, n, s, sample_seed, config_id, trials)


def run_many_spark(sc, rdd, plan, jobs: list[dict], trials: range, sample_seed: int,
                   method: str = "binomial") -> list[list[dict]]:
    """Several (variant, s, config_id) settings on the same input in ONE Spark job.

    Same per-trial seeds as run_trials_spark, so results are identical; this only amortises
    Spark's per-job scheduling cost (large on Windows, where Python workers are not forked).
    """
    n, z = plan.n, plan.z
    specs = []
    for j in jobs:
        q = None
        if j["variant"] == "exact_wr":
            q = est.coordinator_quotas(n, j["s"], plan.sizes, sample_seed, j["cid"], trials)
        specs.append((j["variant"], j["s"], j["cid"], q))
    bspecs = sc.broadcast(specs)

    def step(part):
        return np.stack([est.local_step(part, v, n, s, z, sample_seed, cid, trials, q, method)
                         for v, s, cid, q in bspecs.value])

    agg = rdd.map(step).treeReduce(np.add, depth=2)
    bspecs.unpersist()
    return [est.finish_trials(agg[i], v, n, s, sample_seed, cid, trials)
            for i, (v, s, cid, _q) in enumerate(specs)]


def materialise(rdd) -> tuple[float, int]:
    """Cache and force the input; returns (seconds, total ones) as a sanity check."""
    t0 = time.perf_counter()
    rdd.cache()
    total = rdd.map(lambda p: p[2]).sum()
    return time.perf_counter() - t0, int(total)
