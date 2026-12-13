"""Summary statistics, timing helpers and Spark REST metrics (shuffle bytes, memory)."""
from __future__ import annotations

import json
import math
import urllib.request

import numpy as np


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    if trials == 0:
        return float("nan"), float("nan")
    ph = successes / trials
    den = 1 + z * z / trials
    c = (ph + z * z / (2 * trials)) / den
    h = z * math.sqrt(ph * (1 - ph) / trials + z * z / (4 * trials * trials)) / den
    return max(0.0, c - h), min(1.0, c + h)


def summarise_trials(rows: list[dict], K: int, s: int, eps: float) -> dict:
    y = np.array([r["Y"] for r in rows], dtype=np.float64)
    a = np.array([r["sample_size"] for r in rows], dtype=np.float64)
    fb = np.array([r["fallback"] for r in rows])
    rel = np.abs(y - K) / K if K else np.full_like(y, np.nan)
    ok = rel <= eps + 1e-12
    lo, hi = wilson(int(ok.sum()), len(ok))
    short = np.maximum(0.0, s - a) / s
    return {
        "trials": len(rows),
        "successes": int(ok.sum()),
        "success_rate": float(ok.mean()),
        "success_ci_lo": lo,
        "success_ci_hi": hi,
        "mean_rel_err": float(rel.mean()),
        "median_rel_err": float(np.median(rel)),
        "p95_rel_err": float(np.quantile(rel, 0.95)),
        "max_rel_err": float(rel.max()),
        "rel_bias": float(y.mean() / K - 1) if K else float("nan"),
        "rel_sd": float(y.std(ddof=1) / K) if K and len(y) > 1 else float("nan"),
        "sample_mean": float(a.mean()),
        "sample_min": int(a.min()),
        "sample_max": int(a.max()),
        "shortfall_rate": float((a < s).mean()),
        "mean_shortfall_frac": float(short.mean()),
        "max_shortfall_frac": float(short.max()),
        "fallback_rate": float(fb.mean()),
    }


# ----------------------------------------------------------------------------- Spark REST
def _get(url: str):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode())


def stage_metrics(sc, job_group: str) -> dict:
    """Sum shuffle / result / runtime metrics over every stage of every job in a job group."""
    ui = sc.uiWebUrl
    if not ui:
        return {}
    app = sc.applicationId
    tracker = sc.statusTracker()
    stage_ids = []
    for jid in tracker.getJobIdsForGroup(job_group):
        info = tracker.getJobInfo(jid)
        if info:
            stage_ids.extend(info.stageIds)
    keys = ["shuffleWriteBytes", "shuffleWriteRecords", "shuffleReadBytes", "shuffleReadRecords",
            "executorRunTime", "executorCpuTime", "resultSize", "jvmGcTime", "peakExecutionMemory",
            "numTasks", "inputBytes", "memoryBytesSpilled", "diskBytesSpilled"]
    out = {k: 0 for k in keys}
    out["stages"] = 0
    for sid in stage_ids:
        try:
            data = _get(f"{ui}/api/v1/applications/{app}/stages/{sid}")
        except Exception:
            continue
        for att in data[:1]:
            out["stages"] += 1
            for k in keys:
                v = att.get(k)
                if isinstance(v, (int, float)):
                    out[k] += v
    return out


def executor_memory(sc) -> dict:
    """Driver/executor JVM memory from the REST API (local mode: one 'driver' executor)."""
    ui = sc.uiWebUrl
    if not ui:
        return {}
    try:
        ex = _get(f"{ui}/api/v1/applications/{sc.applicationId}/executors")
    except Exception:
        return {}
    d = ex[0] if ex else {}
    peak = d.get("peakMemoryMetrics", {}) or {}
    return {
        "storage_memory_used": d.get("memoryUsed"),
        "max_storage_memory": d.get("maxMemory"),
        "jvm_heap_peak": peak.get("JVMHeapMemory"),
        "jvm_offheap_peak": peak.get("JVMOffHeapMemory"),
        "python_worker_rss_peak": peak.get("ProcessTreePythonRSSMemory"),
    }


def cached_rdd_bytes(sc) -> int | None:
    ui = sc.uiWebUrl
    if not ui:
        return None
    try:
        rdds = _get(f"{ui}/api/v1/applications/{sc.applicationId}/storage/rdd")
    except Exception:
        return None
    return int(sum(r.get("memoryUsed", 0) for r in rdds))
