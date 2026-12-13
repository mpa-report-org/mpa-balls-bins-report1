"""Known-answer and statistical sanity tests (no Spark needed except the last test)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from countones import data_generator as dg  # noqa: E402
from countones import estimator as est  # noqa: E402
from countones import theory  # noqa: E402


@pytest.mark.parametrize("balance", ["balanced", "skewed"])
@pytest.mark.parametrize("layout", ["random", "clustered"])
def test_generator_exact_K(balance, layout):
    plan = dg.make_plan(10_003, density=0.11, z=7, balance=balance, layout=layout)
    parts = dg.build_local(plan)
    assert sum(p[1] for p in parts) == plan.n
    for pid, n_i, k_i, packed in parts:
        bits = np.unpackbits(packed, bitorder="little")[:n_i]
        assert bits.sum() == k_i
    assert sum(p[2] for p in parts) == plan.K


def test_generator_reproducible():
    a = dg.build_local(dg.make_plan(5000, density=0.3, z=4))
    b = dg.build_local(dg.make_plan(5000, density=0.3, z=4))
    for pa, pb in zip(a, b):
        assert np.array_equal(pa[3], pb[3])


def test_bits_at_matches_unpack():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 1001).astype(np.uint8)
    packed = np.packbits(bits, bitorder="little")
    pos = rng.integers(0, 1001, 500)
    assert np.array_equal(est.bits_at(packed, pos), bits[pos])


def test_file_partitions_match_manifest():
    folder = ROOT / "data" / "synthetic" / "small"
    from data.load_bins import load_manifest
    row = next(r for r in load_manifest(folder) if r["n"] == 100_000)
    plan = dg.plan_from_bin(folder / row["file"], row["n"], row["K"], z=6)
    parts = dg.build_local(plan)
    assert sum(p[1] for p in parts) == row["n"]
    assert sum(p[2] for p in parts) == row["K"]


@pytest.mark.parametrize("variant", ["bern_ht", "bern_ratio", "bern_oversample"])
def test_full_sampling_is_exact(variant):
    """With s = n (p = 1) every Bernoulli variant sees every bit: Y = K exactly."""
    plan = dg.make_plan(4000, density=0.2, z=5)
    parts = dg.build_local(plan)
    for r in est.run_reference(parts, variant, plan.n, plan.n, trials=range(3)):
        assert r["Y"] == pytest.approx(plan.K)
        assert r["sample_size"] == plan.n


@pytest.mark.parametrize("method", ["binomial", "scan"])
def test_local_methods_agree_in_distribution(method):
    plan = dg.make_plan(20_000, density=0.25, z=4)
    parts = dg.build_local(plan)
    s = 2000
    rows = est.run_reference(parts, "bern_ht", plan.n, s, trials=range(400), method=method)
    sizes = np.array([r["sample_size"] for r in rows])
    ys = np.array([r["Y"] for r in rows])
    # |A| ~ Bin(n, s/n): mean s, sd ~ sqrt(s)
    assert abs(sizes.mean() - s) < 4 * np.sqrt(s) / np.sqrt(len(rows)) * 3
    assert abs(ys.mean() / plan.K - 1) < 0.02


@pytest.mark.parametrize("variant", est.VARIANTS)
def test_unbiased_or_known_bias(variant):
    plan = dg.make_plan(30_000, density=0.11, z=8)
    parts = dg.build_local(plan)
    s = 1500
    rows = est.run_reference(parts, variant, plan.n, s, sample_seed=3, trials=range(600))
    ys = np.array([r["Y"] for r in rows])
    rel_bias = ys.mean() / plan.K - 1
    se = ys.std() / np.sqrt(len(ys)) / plan.K
    if variant == "quota_naive":
        expected = (s // 8) * 8 / s - 1  # deterministic undersampling factor
        assert abs(rel_bias - expected) < 4 * se + 1e-3
    else:
        assert abs(rel_bias) < 4 * se + 2e-3


def test_quota_naive_collapses_when_z_exceeds_s():
    plan = dg.make_plan(10_000, density=0.5, z=64)
    parts = dg.build_local(plan)
    r = est.run_reference(parts, "quota_naive", plan.n, 50)[0]
    assert r["sample_size"] == 0 and r["Y"] == 0  # floor(50/64) = 0 samples on every machine
    r = est.run_reference(parts, "quota_stratified", plan.n, 50)[0]
    assert r["sample_size"] >= 50


def test_exact_wr_draws_exactly_s():
    plan = dg.make_plan(10_000, density=0.3, z=8, balance="skewed")
    parts = dg.build_local(plan)
    for r in est.run_reference(parts, "exact_wr", plan.n, 777, trials=range(20)):
        assert r["sample_size"] == 777


def test_theory_numbers():
    n, t, eps = 10**6, 0.1, 0.2
    assert theory.s_theory(n, t, eps) == pytest.approx(9 * np.log(n) / (t * eps**2))
    s = theory.sample_size(n, t, eps)
    assert theory.exact_success("exact_wr", n, int(0.11 * n), s, eps) > 1 - 1e-9
    assert theory.chernoff_failure_bound(s * t, eps) <= 1 / n**2 + 1e-15


@pytest.mark.skipif(os.environ.get("SKIP_SPARK") == "1", reason="SKIP_SPARK=1")
def test_spark_matches_reference():
    from countones import spark_runner as sr
    spark = sr.get_spark(2, ui=False)
    try:
        plan = dg.make_plan(20_000, density=0.11, z=4)
        rdd = dg.build_rdd(spark.sparkContext, plan)
        _, total = sr.materialise(rdd)
        assert total == plan.K
        parts = dg.build_local(plan)
        for v in est.VARIANTS:
            a = sr.run_trials_spark(spark.sparkContext, rdd, plan, v, 900, range(5), 11, 2)
            b = est.run_reference(parts, v, plan.n, 900, sample_seed=11, config_id=2, trials=range(5))
            assert [x["Y"] for x in a] == pytest.approx([x["Y"] for x in b])
    finally:
        spark.stop()
