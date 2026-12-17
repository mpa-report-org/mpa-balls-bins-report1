"""Report figures from results/*.csv -> results/figures/*.png (and .pdf for LaTeX).

Each variant keeps one fixed colour and marker in every figure. Colours come from a
CVD-validated categorical order (adjacent-pair safe); markers give a second, non-colour
encoding so lines stay distinguishable in greyscale print.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import estimator as est  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
VCOL = {v: PALETTE[i] for i, v in enumerate(est.VARIANTS)}
VMK = {v: MARKERS[i] for i, v in enumerate(est.VARIANTS)}
TEXT, GRID = "#191919", "#dddddd"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4.5, "savefig.dpi": 200,
    "figure.constrained_layout.use": True,
})


STH = r"s_{\mathrm{th}}"   # mathtext for the theoretical sample size, as in the report


def fmt_n(n) -> str:
    """Input size as mathtext, e.g. 10**6 -> $10^{6}$."""
    e = int(round(np.log10(n)))
    return f"$10^{{{e}}}$" if 10**e == n else f"${n:.1e}$"


def fmt_ratio(r) -> str:
    """s as a multiple of s_th, e.g. 0.05 -> $s = 0.05\\,s_{th}$, 1 -> $s = s_{th}$."""
    return f"$s = {STH}$" if r == 1 else f"$s = {r:g}\\,{STH}$"


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  wrote", FIG / f"{name}.png")


def _load(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


def _variant_lines(ax, df, x, y, lo=None, hi=None, variants=est.VARIANTS):
    for v in variants:
        d = df[df["variant"] == v].sort_values(x)
        if d.empty:
            continue
        ax.plot(d[x], d[y], color=VCOL[v], marker=VMK[v], label=v)
        if lo is not None:
            ax.fill_between(d[x], d[lo], d[hi], color=VCOL[v], alpha=0.05, linewidth=0)


def fig_sweep():
    df = _load("accuracy_sweep.csv")
    if df is None:
        return
    for n in sorted(df["n"].unique()):
        d = df[df["n"] == n]
        dens = sorted(d["density"].unique())
        fig, axes = plt.subplots(1, len(dens), figsize=(3.3 * len(dens), 3.0), sharey=True)
        for ax, de in zip(np.atleast_1d(axes), dens):
            dd = d[d["density"] == de]
            _variant_lines(ax, dd, "ratio", "success_rate", "success_ci_lo", "success_ci_hi")
            th = dd[dd["variant"] == "exact_wr"].sort_values("ratio")
            ax.plot(th["ratio"], th["theory_success"], color="#555555", ls="--", lw=1, label="exact binomial prediction")
            ax.axvline(1.0, color="#999999", lw=0.8, ls=":")
            ax.set_xscale("log")
            promise = "below" if de < 0.1 else ("near" if de < 0.2 else "above")
            ax.set_title(f"$K/n = {de:g}$ ({promise} the promise $t = 0.1$)")
            ax.set_xlabel(f"sample size as a fraction of the theory, $s/{STH}$ (log)")
        np.atleast_1d(axes)[0].set_ylabel("empirical success rate (200 trials)")
        np.atleast_1d(axes)[-1].legend(loc="lower right", frameon=False)
        fig.suptitle(f"How small can the sample be? Success rate against sample size, $n =$ {fmt_n(n)}, "
                     r"$\varepsilon = 0.2$ (bands: 95% Wilson intervals)")
        _save(fig, f"sweep_success_n{n:.0e}".replace("+", ""))

        fig, axes = plt.subplots(1, len(dens), figsize=(3.3 * len(dens), 3.0), sharey=True)
        for ax, de in zip(np.atleast_1d(axes), dens):
            dd = d[d["density"] == de]
            _variant_lines(ax, dd, "ratio", "mean_rel_err")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.axhline(0.2, color="#999999", lw=0.8, ls=":")
            ax.set_title(f"$K/n = {de:g}$")
            ax.set_xlabel(f"$s/{STH}$ (log)")
        np.atleast_1d(axes)[0].set_ylabel(r"mean relative error $|\widehat{K}-K|/K$ (log)")
        np.atleast_1d(axes)[-1].legend(loc="lower left", frameon=False)
        _save(fig, f"sweep_error_n{n:.0e}".replace("+", ""))


def fig_machines():
    df = _load("accuracy_machines.csv")
    if df is None:
        return
    ratios = sorted(df["ratio"].unique())
    fig, axes = plt.subplots(2, len(ratios), figsize=(4.4 * len(ratios), 5.8), sharex=True)
    for j, r in enumerate(ratios):
        d = df[df["ratio"] == r]
        ax = axes[0, j]
        _variant_lines(ax, d, "z", "rel_bias")
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_title(f"{fmt_ratio(r)} ({int(d['s'].iloc[0]):,} bits)")
        ax.set_ylabel(r"relative bias $E[\widehat{K}]/K - 1$")
        ax = axes[1, j]
        d = d.assign(size_ratio=d["sample_mean"] / d["s"])
        _variant_lines(ax, d, "z", "size_ratio")
        ax.axhline(1, color="#555555", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("number of machines $z$ (log scale)")
        ax.set_ylabel("realised sample size / target $s$ (log)")
    axes[0, -1].legend(frameon=False, fontsize=7)
    fig.suptitle("Does splitting the sample over more machines bias the estimate? "
                 "($n = 10^6$, $K/n = 0.11$, 200 trials)")
    _save(fig, "machines_bias")

    fig, axes = plt.subplots(1, len(ratios), figsize=(3.6 * len(ratios), 3.0), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), ratios):
        _variant_lines(ax, df[df["ratio"] == r], "z", "success_rate", "success_ci_lo", "success_ci_hi")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("number of machines $z$ (log scale)")
        ax.set_title(fmt_ratio(r))
    np.atleast_1d(axes)[0].set_ylabel("success rate")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7)
    _save(fig, "machines_success")


def fig_undersampling_hist():
    p = RES / "raw" / "accuracy_main_trials.csv.gz"
    if not p.exists():
        return
    raw = pd.read_csv(p)
    raw = raw[(raw["n"] == 10**6) & raw["variant"].isin(["bern_ht", "bern_ratio", "bern_oversample", "exact_wr"])]
    if raw.empty:
        return
    raw = raw[raw["K"] == raw["K"].min()]
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    b = raw[raw["variant"] == "bern_ht"]
    rel = b["sample_size"] / b["s"]
    lim = max(abs(rel - 1).max(), 1e-3) * 1.15
    edges = np.linspace(1 - lim, 1 + lim, 31)
    ax.hist(rel, bins=edges, color=VCOL["bern_ht"], label="bern_ht (Algorithm 2 as written)",
            edgecolor="white", linewidth=0.5)
    # exact-s variants all sit at exactly 1: draw as a single reference line, not a 200-trial spike
    ax.axvline(1, color=VCOL["exact_wr"], lw=2.0, label="exact_wr: exactly $s$ in every trial")
    sd = np.sqrt(b["s"].iloc[0] * (1 - b["s"].iloc[0] / b["n"].iloc[0])) / b["s"].iloc[0]
    xs = np.linspace(1 - lim, 1 + lim, 200)
    ax.plot(xs, len(rel) * (edges[1] - edges[0]) * np.exp(-0.5 * ((xs - 1) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
            color=TEXT, lw=1.0, ls="--", label="theory: normal approximation")
    short = (rel < 1).mean()
    ax.set_xlabel("realised sample size $|A|$ / target $s$")
    ax.set_ylabel("trials")
    ax.set_title(f"Sample smaller than $s$ in {short:.0%} of trials "
                 f"($n = 10^6$, $K/n = {b['K'].iloc[0] / b['n'].iloc[0]:g}$, 200 trials)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    _save(fig, "undersampling_hist")


def fig_main():
    df = _load("accuracy_main.csv")
    if df is None:
        return
    dens = sorted(df["density"].unique())
    fig, axes = plt.subplots(1, len(dens), figsize=(3.3 * len(dens), 3.0), sharey=True)
    for ax, de in zip(np.atleast_1d(axes), dens):
        d = df[df["density"] == de]
        # error 0 (Bernoulli variants keep every bit when s >= n) cannot sit on a log axis:
        # break the line there instead of drawing it down to -inf
        _variant_lines(ax, d.assign(mean_rel_err=d["mean_rel_err"].where(d["mean_rel_err"] > 0)),
                       "n", "mean_rel_err")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(0.2, color="#999999", lw=0.8, ls=":")
        cap = d[d["s_capped"]]["n"]
        if len(cap):
            ax.axvspan(d["n"].min() * 0.8, cap.max() * 1.2, color="#eeeeee", zorder=0)
        ax.set_title(f"$K/n = {de:g}$")
        ax.set_xlabel("input size $n$ (log)")
    np.atleast_1d(axes)[0].set_ylabel("mean relative error (log)")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Does the error grow with $n$? Mean relative error at the theoretical sample size $s = {STH}$ "
                 f"(grey: ${STH} \\geq n$)")
    _save(fig, "main_error_vs_n")


def fig_density():
    df = _load("accuracy_density.csv")
    if df is None:
        return
    ratios = sorted(df["ratio"].unique())
    fig, axes = plt.subplots(1, len(ratios), figsize=(3.8 * len(ratios), 3.0), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), ratios):
        d = df[df["ratio"] == r]
        _variant_lines(ax, d, "density", "success_rate", "success_ci_lo", "success_ci_hi")
        th = d[d["variant"] == "exact_wr"].sort_values("density")
        ax.plot(th["density"], th["theory_success"], color="#555555", ls="--", lw=1, label="exact binomial prediction")
        ax.axvline(0.1, color="#555555", lw=0.8, ls="--")
        ax.text(0.1, 0.02, " promise t", color="#555555", fontsize=7,
                transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xlabel("true density $K/n$ (log)")
        ax.set_title(fmt_ratio(r))
    np.atleast_1d(axes)[0].set_ylabel("success rate")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7)
    fig.suptitle("What happens below the promise? Success rate against the true density "
                 "($t = 0.1$, $n = 10^6$, 200 trials)")
    _save(fig, "density_success")


def fig_layout():
    df = _load("accuracy_layout.csv")
    if df is None:
        return
    df = df.assign(case=df["layout"] + "/" + df["balance"])
    cases = ["random/balanced", "random/skewed", "clustered/balanced", "clustered/skewed"]
    for z in sorted(df["z"].unique()):
        d = df[(df["z"] == z) & (df["ratio"] == 1.0) & (df["density"] == df["density"].min())]
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        w = 0.8 / len(est.VARIANTS)
        x = np.arange(len(cases))
        for i, v in enumerate(est.VARIANTS):
            vals = [d[(d["variant"] == v) & (d["case"] == c)]["rel_bias"].mean() for c in cases]
            ax.bar(x + (i - len(est.VARIANTS) / 2 + 0.5) * w, vals, w * 0.9, color=VCOL[v], label=v)
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks(x, cases)
        ax.set_ylabel(r"relative bias $E[\widehat{K}]/K - 1$")
        ax.set_title(f"Effect of data placement, $z = {z}$, $K/n = {d['density'].iloc[0]:g}$, $s = {STH}$")
        ax.legend(frameon=False, fontsize=6.5, ncol=2)
        _save(fig, f"layout_bias_z{z}")


# ----------------------------------------------------------------------------- performance
ACOL = {}


def _algo_color(a):
    if a not in ACOL:
        ACOL[a] = PALETTE[len(ACOL) % len(PALETTE)]
    return ACOL[a]


def fig_performance():
    df = _load("performance_summary.csv")
    if df is None:
        return
    for a in sorted(df["algo"].unique()):
        _algo_color(a)
    strong = df[df["experiment"] == "strong"]
    sizes = sorted(strong["n"].unique())
    for metric, ylab, name in [("total_s", "median wall time per execution (s)", "strong_time"),
                               ("speedup_total", "speedup T1/Tp (wall)", "strong_speedup"),
                               ("est_framework_share", "est. share of wall time not spent computing", "strong_framework_share"),
                               ("efficiency_total", "efficiency speedup/p", "strong_efficiency")]:
        fig, axes = plt.subplots(1, len(sizes), figsize=(3.0 * len(sizes), 3.0), sharey=metric != "total_s")
        for ax, n in zip(np.atleast_1d(axes), sizes):
            d = strong[strong["n"] == n]
            for i, a in enumerate(sorted(d["algo"].unique())):
                dd = d[d["algo"] == a].sort_values("cores")
                ax.plot(dd["cores"], dd[metric], color=_algo_color(a), marker=MARKERS[i % 8], label=a)
            if metric.startswith("speedup"):
                c = sorted(d["cores"].unique())
                ax.plot(c, c, color="#999999", ls=":", lw=0.8, label="ideal")
            if metric == "total_s":
                ax.set_yscale("log")
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(d["cores"].unique()), [str(c) for c in sorted(d["cores"].unique())])
            ax.set_title(f"$n =$ {fmt_n(n)}")
            ax.set_xlabel("Spark cores $p$")
        np.atleast_1d(axes)[0].set_ylabel(ylab)
        np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=6.5)
        _save(fig, name)

    # phase breakdown at the largest n, max cores
    nmax, cmax = strong["n"].max(), strong["cores"].max()
    d = strong[(strong["n"] == nmax) & (strong["cores"] == cmax)].sort_values("algo")
    if not d.empty:
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        y = np.arange(len(d))
        local = d["local_max_s"].to_numpy()
        coord = d["coordinator_s"].to_numpy()
        bcast = d["broadcast_s"].to_numpy()
        other = np.maximum(0, d["total_s"].to_numpy() - local - coord - bcast)
        left = np.zeros(len(d))
        for vals, lab, col in [(bcast, "broadcast (round 0)", PALETTE[6]), (local, "slowest local step", PALETTE[0]),
                               (other, "Spark scheduling + shuffle", "#bbbbbb"), (coord, "coordinator", PALETTE[1])]:
            ax.barh(y, vals, left=left, color=col, label=lab, height=0.6, edgecolor="white", linewidth=1)
            left += vals
        ax.set_yticks(y, d["algo"])
        ax.set_xlabel("median seconds per execution")
        ax.set_title(f"Where the time goes, $n =$ {fmt_n(nmax)}, $p = {cmax}$")
        ax.legend(frameon=False, fontsize=7)
        _save(fig, "phase_breakdown")

    # communication volume
    d = strong[strong["cores"] == cmax]
    if not d.empty:
        fig, ax = plt.subplots(figsize=(4.8, 3.0))
        for i, a in enumerate(sorted(d["algo"].unique())):
            dd = d[d["algo"] == a].sort_values("n")
            ax.plot(dd["n"], dd["shuffle_write_bytes"], color=_algo_color(a), marker=MARKERS[i % 8], label=a)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("input size $n$ (log)")
        ax.set_ylabel("bytes sent to coordinator (log)")
        ax.set_title("Communication per execution ($z = 8$)")
        ax.legend(frameon=False, fontsize=6.5)
        _save(fig, "communication_bytes")

    parts = df[df["experiment"] == "parts"]
    if not parts.empty:
        fig, ax = plt.subplots(figsize=(4.8, 3.0))
        for i, a in enumerate(sorted(parts["algo"].unique())):
            dd = parts[parts["algo"] == a].sort_values("z")
            ax.plot(dd["z"], dd["total_s"], color=_algo_color(a), marker=MARKERS[i % 8], label=a)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("partitions (machines) $z$ (log scale)")
        ax.set_ylabel("median wall time (s, log)")
        ax.set_title(f"Partition count, $n = 10^8$, $p = {parts['cores'].max()}$")
        ax.legend(frameon=False, fontsize=6.5)
        _save(fig, "partitions_time")

    weak = df[df["experiment"] == "weak"]
    if not weak.empty:
        fig, ax = plt.subplots(figsize=(4.8, 3.0))
        for i, a in enumerate(sorted(weak["algo"].unique())):
            dd = weak[weak["algo"] == a].sort_values("cores")
            ax.plot(dd["cores"], dd["total_s"], color=_algo_color(a), marker=MARKERS[i % 8], label=a)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("cores $p$ (25 million input bits per core)")
        ax.set_ylabel("median wall time (s, log)")
        ax.set_title("Weak scaling (flat = ideal)")
        ax.legend(frameon=False, fontsize=6.5)
        _save(fig, "weak_scaling")


def fig_data_layouts():
    """Illustration of the four input placements (small n so single bits are visible)."""
    from . import data_generator as dg
    n, z, K = 480, 8, 96
    cases = [("random", "balanced"), ("random", "skewed"), ("clustered", "balanced"), ("clustered", "skewed")]
    fig, axes = plt.subplots(len(cases), 1, figsize=(7.0, 2.9))
    for ax, (lay, bal) in zip(axes, cases):
        plan = dg.make_plan(n, K=K, z=z, layout=lay, balance=bal, data_seed=3)
        x0 = 0
        for pid, n_i, k_i, packed in dg.build_local(plan):
            bits = np.unpackbits(packed, bitorder="little")[:n_i]
            ax.bar(np.arange(x0, x0 + n_i), np.ones(n_i), width=1.0,
                   color=np.where(bits == 1, PALETTE[0], "#e8e8e8"), linewidth=0)
            ax.axvline(x0 - 0.5, color=TEXT, lw=1.2)
            x0 += n_i
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel(f"{lay}\n{bal}", rotation=0, ha="right", va="center", fontsize=7.5)
    axes[-1].set_xlabel(f"bit position (n = {n}, K = {K}, z = {z} machines; black lines = machine boundaries, blue = 1)")
    _save(fig, "data_layouts")


def main():
    for f in [fig_data_layouts, fig_main, fig_sweep, fig_machines, fig_undersampling_hist, fig_density, fig_layout, fig_performance]:
        try:
            f()
        except Exception as e:  # keep going: one missing column should not kill every figure
            print(f"  {f.__name__} failed: {e!r}")


if __name__ == "__main__":
    main()
