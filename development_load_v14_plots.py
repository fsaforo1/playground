"""Plotting companions for :mod:`development_load_v14`.

The functions in this module are deliberately diagnostic-only.  They import
and consume fitted v14 objects; they do not reproduce fitting logic or mutate
model parameters.

Main visuals
------------
1. ``plot_dwell_lift_surface``
2. ``plot_remaining_life_distribution``
3. ``plot_base_vs_integrated_by_age``
4. ``plot_emergence_stability``
5. ``plot_survivor_calibration_surface``
6. ``plot_emergence_and_calibration``
7. ``plot_signal_retention``
8. ``plot_lagged_state_hazard_effects``
9. ``plot_period_effect``
10. ``plot_vintage_backtest_matrix``

``save_diagnostic_pack`` writes the applicable figures to a directory.

Notes
-----
* All period labels are grain-agnostic.  The x-axis says "period" rather than
  month/quarter/year because v14 consumes user-supplied integer period axes.
* The plotting layer relies on v14 public diagnostics wherever possible
  (``replay_surface``, ``emergence_surface``, ``surface_summary`` and fitted
  ``period_effect_table``).  Remaining-life probabilities necessarily call the
  fitted hazard interface because no materialized remaining-life table exists
  in the core module.
* Every plotting function returns a ``matplotlib.figure.Figure`` and does not
  call ``plt.show()``.  This keeps notebook, batch-report and test usage clean.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import polars as pl

import development_load_v14 as dl


# ---------------------------------------------------------------------------
# Small plotting/data helpers
# ---------------------------------------------------------------------------


def _finish(fig: Figure, title: str | None = None) -> Figure:
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def _reference_line(ax, value: float = 1.0, *, axis: str = "y") -> None:
    if axis == "y":
        ax.axhline(value, linestyle="--", linewidth=1.0)
    else:
        ax.axvline(value, linestyle="--", linewidth=1.0)


def _pivot_matrix(
    frame: pl.DataFrame,
    *,
    row: str,
    col: str,
    value: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense sorted matrix with NaN for absent cells."""
    rows = np.sort(frame[row].unique().to_numpy())
    cols = np.sort(frame[col].unique().to_numpy())
    rmap = {v: i for i, v in enumerate(rows)}
    cmap = {v: i for i, v in enumerate(cols)}
    mat = np.full((len(rows), len(cols)), np.nan, dtype=float)
    for r, c, v in frame.select([row, col, value]).iter_rows():
        mat[rmap[r], cmap[c]] = float(v)
    return rows, cols, mat


def _aggregate_surface_ratio(surface: pl.DataFrame) -> pl.DataFrame:
    """Aggregate survivor surface across report cohorts by age and decile."""
    return (
        surface.group_by(["elapsed_age", "decile"])
        .agg(
            pl.col("predicted").sum().alias("predicted"),
            pl.col("actual").sum().alias("actual"),
            pl.col("n_rows").sum().alias("n_rows"),
        )
        .with_columns((pl.col("predicted") / pl.col("actual")).alias("pred_over_actual"))
        .sort(["decile", "elapsed_age"])
    )


def _last_context_for_claim(
    model: dl.SurvivalIntegrated,
    claim_history: pl.DataFrame,
) -> tuple[pl.DataFrame, np.ndarray, dict[str, np.ndarray], int]:
    """Score a full claim history, then retain the last valuation context."""
    if claim_history.height == 0:
        raise ValueError("claim_history is empty.")
    p = model.periods
    hist = claim_history.sort(p.age)
    base = np.asarray(model.base.predict(hist), dtype=float).reshape(-1)
    context = model.hazard_model.scoring_context(hist, base)
    last = hist.height - 1
    one_context: dict[str, np.ndarray] = {}
    for key, value in context.items():
        arr = np.asarray(value)
        if arr.ndim == 0:
            one_context[key] = arr.reshape(1)
        elif arr.shape[0] == hist.height:
            one_context[key] = arr[last : last + 1]
        else:
            # Scalar-like metadata such as effect_slope.
            one_context[key] = arr.copy()
    age = int(hist[p.age][last])
    return hist, base, one_context, age


# ---------------------------------------------------------------------------
# 1. Dwell-lift surface
# ---------------------------------------------------------------------------


def plot_dwell_lift_surface(
    model: dl.SurvivalIntegrated,
    *,
    group_value: str | None = None,
    show_frontier: bool = True,
    title: str = "Dwell-lift surface",
) -> Figure:
    """Heatmap of fitted residual lift ``L(r, w)``.

    Rows are elapsed claim age ``w`` and columns are remaining dwell ``r``.
    For an RW2 lift, the empirical support frontier is overlaid when available.
    """
    lift = model.lift_model
    d = int(lift.d_max)
    w = np.arange(1, d + 1, dtype=float)
    groups = None
    if getattr(lift, "group_col", None) is not None:
        if group_value is None:
            raise ValueError(
                f"Lift was fit with group_col={lift.group_col!r}; provide group_value=."
            )
        groups = np.repeat(str(group_value), d)
    grid = np.asarray(lift.lift_grid(w, group_values=groups), dtype=float)[:, 1 : d + 1]

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(grid, origin="lower", aspect="auto", extent=[1, d, 1, d])
    fig.colorbar(im, ax=ax, label="Residual lift L(r, w)")
    ax.set_xlabel("Remaining dwell r (periods to closure)")
    ax.set_ylabel("Elapsed age w (periods)")
    ax.set_title(title)

    frontier = getattr(lift, "support_frontier_", None)
    if show_frontier and frontier is not None:
        frontier = np.asarray(frontier)
        ww = np.arange(1, min(d, len(frontier) - 1) + 1)
        ax.plot(frontier[ww], ww, linestyle="--", linewidth=1.5, label="Support frontier")
        ax.legend()
    return _finish(fig)


# ---------------------------------------------------------------------------
# 2. Remaining-life distribution for one open claim
# ---------------------------------------------------------------------------


def remaining_life_table(
    model: dl.SurvivalIntegrated,
    claim_history: pl.DataFrame,
    *,
    max_future_periods: int | None = None,
    tail_probability: float = 1e-5,
) -> pl.DataFrame:
    """Conditional distribution of future first closure for one open claim.

    ``claim_history`` should contain the claim's history through its current
    valuation.  That matters for a lagged-state hazard.  The output contains
    future remaining dwell ``r``, absolute closure age ``k``, closure mass,
    survivor mass after the step, and the lift attached to that dwell.
    """
    hist, _, context, age = _last_context_for_claim(model, claim_history)
    lift = model.lift_model
    hazard = model.hazard_model
    ld = int(lift.d_max)
    k0 = age + 1

    # Keep the integration long enough for both hazard and lift to become flat.
    flat = int(np.max(np.asarray(hazard.flat_dwell_threshold(context), dtype=int)))
    default_max = max(flat, k0 + ld - 1, int(hazard.d_max)) + 60
    last_k = default_max if max_future_periods is None else k0 + int(max_future_periods) - 1

    w_model = np.array([min(max(age, 1), ld)], dtype=float)
    groups = None
    if getattr(lift, "group_col", None) is not None:
        vals = hist[lift.group_col].cast(pl.String).fill_null(getattr(lift, "group_missing_label", "__MISSING__"))
        groups = np.array([str(vals[-1])])
    grid = np.asarray(lift.lift_grid(w_model, group_values=groups), dtype=float)[0]

    surv = 1.0
    rows: list[tuple[int, int, float, float, float]] = []
    for k in range(k0, last_k + 1):
        h = float(np.asarray(hazard.hazard_from_context(context, k)).reshape(-1)[0])
        mass = surv * h
        r = k - k0 + 1
        lift_value = float(grid[min(max(r, 1), ld)])
        surv *= 1.0 - h
        rows.append((r, k, mass, surv, lift_value))
        if k >= flat and r >= ld and surv < tail_probability:
            break

    return pl.DataFrame(
        rows,
        schema=["remaining_dwell", "closure_age", "closure_probability", "survival_after", "lift"],
        orient="row",
    )


def plot_remaining_life_distribution(
    model: dl.SurvivalIntegrated,
    claim_history: pl.DataFrame,
    *,
    max_future_periods: int | None = None,
    title: str = "Remaining-life distribution for an open claim",
) -> Figure:
    """Closure-mass bars with the associated dwell lift on a secondary axis."""
    tbl = remaining_life_table(model, claim_history, max_future_periods=max_future_periods)
    r = tbl["remaining_dwell"].to_numpy()
    prob = tbl["closure_probability"].to_numpy()
    lift = tbl["lift"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(r, prob, alpha=0.8, label="P(R=r | open now)")
    ax.set_xlabel("Future dwell r (periods to closure)")
    ax.set_ylabel("Closure probability")
    ax.set_title(title)

    ax2 = ax.twinx()
    ax2.plot(r, lift, marker="o", markersize=3, linewidth=1.5, label="L(r, w)")
    ax2.set_ylabel("Residual lift")

    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="best")
    return _finish(fig)


# ---------------------------------------------------------------------------
# 3. Frozen base vs survival-integrated prediction by development age
# ---------------------------------------------------------------------------


def plot_base_vs_integrated_by_age(
    model: dl.SurvivalIntegrated,
    frame: pl.DataFrame,
    *,
    target_col: str | None = None,
    statistic: str = "mean",
    title: str = "Base GLM vs survival-integrated prediction by age",
) -> Figure:
    """Average or total predicted ultimate by elapsed period.

    If ``target_col`` is supplied, actual ultimate is drawn as a reference.
    """
    if statistic not in {"mean", "sum"}:
        raise ValueError("statistic must be 'mean' or 'sum'.")
    comp = model.predict_components(frame)
    p = model.periods
    data: dict[str, Any] = {
        "age": np.asarray(comp["elapsed_period_actual"], dtype=int),
        "base": comp["base"],
        "integrated": comp["prediction"],
    }
    if target_col is not None:
        data["actual"] = frame[target_col].to_numpy().astype(float)
    f = pl.DataFrame(data)
    aggs = [
        getattr(pl.col("base"), statistic)().alias("base"),
        getattr(pl.col("integrated"), statistic)().alias("integrated"),
        pl.len().alias("n_rows"),
    ]
    if target_col is not None:
        aggs.append(getattr(pl.col("actual"), statistic)().alias("actual"))
    g = f.group_by("age").agg(aggs).sort("age")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    age = g["age"].to_numpy()
    ax.plot(age, g["base"].to_numpy(), marker="o", markersize=3, label="Frozen base")
    ax.plot(age, g["integrated"].to_numpy(), marker="o", markersize=3, label="Survival-integrated")
    if target_col is not None:
        ax.plot(age, g["actual"].to_numpy(), linestyle="--", label="Actual ultimate")
    ax.set_xlabel("Development age w (periods)")
    ax.set_ylabel(f"{statistic.title()} ultimate severity")
    ax.set_title(title)
    ax.legend()
    return _finish(fig)


# ---------------------------------------------------------------------------
# 4. Full-cohort emergence / triangle stability
# ---------------------------------------------------------------------------


def plot_emergence_stability(
    model: dl.SurvivalIntegrated,
    closed_itd: pl.DataFrame,
    target_col: str,
    *,
    ages: Sequence[int] | None = None,
    require_complete: bool = True,
    max_cohorts: int | None = 12,
    title: str = "Full-cohort emergence / triangle stability",
) -> Figure:
    """Plot ``T(q,w) / ultimate(q)`` through development age for report cohorts."""
    emg = dl.emergence_surface(
        model, closed_itd, target_col, ages=ages, require_complete=require_complete
    )
    cohorts = sorted(emg["report_period"].unique().to_list())
    if max_cohorts is not None and len(cohorts) > max_cohorts:
        cohorts = cohorts[-int(max_cohorts) :]
        emg = emg.filter(pl.col("report_period").is_in(cohorts))

    fig, ax = plt.subplots(figsize=(10, 6))
    for cohort in cohorts:
        g = emg.filter(pl.col("report_period") == cohort).sort("elapsed_age")
        ax.plot(g["elapsed_age"].to_numpy(), g["emerged_over_ultimate"].to_numpy(), marker="o", markersize=2, label=str(cohort))
    _reference_line(ax, 1.0)
    ax.set_xlabel("Development age w (periods)")
    ax.set_ylabel("Emerged / cohort ultimate")
    ax.set_title(title)
    ax.legend(title="Report period", ncol=2)
    return _finish(fig)


# ---------------------------------------------------------------------------
# 5. Open-survivor calibration surface
# ---------------------------------------------------------------------------


def plot_survivor_calibration_surface(
    model: dl.SurvivalIntegrated,
    closed_itd: pl.DataFrame,
    target_col: str,
    *,
    n_deciles: int = 10,
    decile_source: str = "model",
    decile_within: str = "cohort_age",
    title: str = "Open-survivor conditional calibration",
) -> Figure:
    """Heatmap of aggregate Pred/Actual by age and severity decile."""
    surf = dl.replay_surface(
        model,
        closed_itd,
        target_col,
        n_deciles=n_deciles,
        decile_source=decile_source,
        decile_within=decile_within,
    )
    agg = _aggregate_surface_ratio(surf)
    deciles, ages, mat = _pivot_matrix(agg, row="decile", col="elapsed_age", value="pred_over_actual")

    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(mat, origin="lower", aspect="auto")
    fig.colorbar(im, ax=ax, label="Predicted / actual ultimate")
    ax.set_xticks(np.arange(len(ages)))
    ax.set_xticklabels([str(x) for x in ages], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(deciles)))
    ax.set_yticklabels([str(x) for x in deciles])
    ax.set_xlabel("Development age w (periods)")
    ax.set_ylabel(f"Severity decile ({decile_source})")
    ax.set_title(title)
    return _finish(fig)


# ---------------------------------------------------------------------------
# 6. Paired diagnostic: emergence + conditional calibration
# ---------------------------------------------------------------------------


def plot_emergence_and_calibration(
    model: dl.SurvivalIntegrated,
    closed_itd: pl.DataFrame,
    target_col: str,
    *,
    n_deciles: int = 10,
    decile_source: str = "base",
    require_complete: bool = True,
    title: str = "Emergence + conditional calibration",
) -> Figure:
    """Two-panel answer to: 'Is the reserve right?' and 'Is it right by risk?'"""
    emg = dl.emergence_surface(model, closed_itd, target_col, require_complete=require_complete)
    surf = dl.replay_surface(model, closed_itd, target_col, n_deciles=n_deciles, decile_source=decile_source)
    agg = _aggregate_surface_ratio(surf)
    deciles, ages, mat = _pivot_matrix(agg, row="decile", col="elapsed_age", value="pred_over_actual")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), gridspec_kw={"height_ratios": [1, 1.2]})
    for cohort in sorted(emg["report_period"].unique().to_list()):
        g = emg.filter(pl.col("report_period") == cohort).sort("elapsed_age")
        ax1.plot(g["elapsed_age"].to_numpy(), g["emerged_over_ultimate"].to_numpy(), linewidth=1.2)
    _reference_line(ax1, 1.0)
    ax1.set_ylabel("Emerged / ultimate")
    ax1.set_xlabel("Development age w (periods)")
    ax1.set_title("Reserve level by cohort")

    im = ax2.imshow(mat, origin="lower", aspect="auto")
    fig.colorbar(im, ax=ax2, label="Predicted / actual")
    ax2.set_xticks(np.arange(len(ages)))
    ax2.set_xticklabels([str(x) for x in ages], rotation=45, ha="right")
    ax2.set_yticks(np.arange(len(deciles)))
    ax2.set_yticklabels([str(x) for x in deciles])
    ax2.set_xlabel("Development age w (periods)")
    ax2.set_ylabel(f"Severity decile ({decile_source})")
    ax2.set_title("Conditional calibration among open survivors")
    return _finish(fig, title)


# ---------------------------------------------------------------------------
# 7. Signal retention through integration
# ---------------------------------------------------------------------------


def plot_signal_retention(
    model: dl.SurvivalIntegrated,
    closed_itd: pl.DataFrame,
    target_col: str,
    *,
    n_deciles: int = 10,
    decile_source: str = "base",
    min_rows: int = 30,
    aggregate: str = "median",
    title: str = "Signal retention through development integration",
) -> Figure:
    """Development-model top/bottom spread relative to the frozen base.

    A value around 1 means severity ordering has been retained.  Values below
    1 indicate compression; above 1 indicate added separation.
    """
    if aggregate not in {"mean", "median"}:
        raise ValueError("aggregate must be 'mean' or 'median'.")
    surf = dl.replay_surface(model, closed_itd, target_col, n_deciles=n_deciles, decile_source=decile_source)
    s = dl.surface_summary(surf).filter(pl.col("n_rows") >= int(min_rows))
    expr = pl.col("signal_retention").mean() if aggregate == "mean" else pl.col("signal_retention").median()
    g = s.group_by("elapsed_age").agg(expr.alias("signal_retention"), pl.len().alias("n_cells")).sort("elapsed_age")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(g["elapsed_age"].to_numpy(), g["signal_retention"].to_numpy(), marker="o", markersize=3)
    _reference_line(ax, 1.0)
    ax.set_xlabel("Development age w (periods)")
    ax.set_ylabel("Integrated spread / frozen-base spread")
    ax.set_title(title)
    return _finish(fig)


# ---------------------------------------------------------------------------
# 8. Lagged-state hazard effects
# ---------------------------------------------------------------------------


def plot_lagged_state_hazard_effects(
    hazard: dl.ClosureHazard,
    *,
    log_ratio_values: Sequence[float] = (-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30),
    stable_periods: Sequence[int] = (0, 1, 2, 3, 6, 9, 12),
    title: str = "Lagged-state hazard effects",
) -> Figure:
    """Isolate the fitted odds contribution of the three v14 lag features.

    Curves are relative odds contributions from the lag block, not full closure
    hazards.  Continuous lag columns are centered during fitting; the plotted
    x-values are therefore deviations on the fitted centered scale.
    """
    if not getattr(hazard, "lagged_state", False):
        raise ValueError("Hazard was not fit with lagged_state=True.")
    if hazard.feature_coef_ is None:
        raise RuntimeError("Hazard is not fitted.")

    coef = {name: float(hazard.feature_coef_[hazard.features.index(name)]) for name in dl.LAG_FEATURES}
    xr = np.asarray(log_ratio_values, dtype=float)
    xs = np.asarray(stable_periods, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].plot(xr, np.exp(coef["lag_log_base_ratio"] * xr), marker="o")
    _reference_line(axes[0], 1.0)
    axes[0].set_xlabel("Centered Δ log(base)")
    axes[0].set_ylabel("Relative closure odds")
    axes[0].set_title("Recent base movement")

    axes[1].plot(xs, np.exp(coef["lag_periods_stable"] * xs), marker="o")
    _reference_line(axes[1], 1.0)
    axes[1].set_xlabel("Centered periods stable")
    axes[1].set_title("Time since material change")

    axes[2].bar(["No prior", "Has prior"], [1.0, np.exp(coef["lag_has_prior"])])
    _reference_line(axes[2], 1.0)
    axes[2].set_ylabel("Relative closure odds")
    axes[2].set_title("Prior snapshot indicator")
    return _finish(fig, title)


# ---------------------------------------------------------------------------
# 9. Settlement speed / period effect
# ---------------------------------------------------------------------------


def plot_period_effect(
    hazard: dl.ClosureHazard,
    *,
    dwell_point: int = 6,
    title: str | None = None,
) -> Figure:
    """Plot operational-time speed or varying-shape period effect.

    Operational-time mode plots ``exp(s_period)``.  Varying-shape mode plots
    the logit shift at ``dwell_point``.
    """
    tbl = hazard.period_effect_table(dwell_points=(int(dwell_point),))
    if "effect_mode" in tbl.columns:
        raise ValueError("Stationary hazard has no report/valuation-period effect.")

    x = tbl["effect_period"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if hazard.cohort_mode == "operational_time":
        y = tbl["speed_multiplier"].to_numpy()
        ax.plot(x, y, marker="o")
        _reference_line(ax, 1.0)
        ax.set_ylabel("Relative settlement speed")
        default_title = f"Settlement speed by {hazard.effect_axis.replace('_', ' ')}"
    else:
        col = f"logit_shift_k{int(np.clip(dwell_point, 2, hazard.d_max))}"
        y = tbl[col].to_numpy()
        ax.plot(x, y, marker="o")
        _reference_line(ax, 0.0)
        ax.set_ylabel(f"Closure-logit shift at dwell {dwell_point}")
        default_title = f"Settlement shape effect by {hazard.effect_axis.replace('_', ' ')}"
    ax.set_xlabel("Effect period")
    ax.set_title(title or default_title)
    return _finish(fig)


# ---------------------------------------------------------------------------
# 10. Vintage backtest matrix
# ---------------------------------------------------------------------------


def vintage_matrix(
    results: Sequence[dl.VintageResult],
    *,
    population: str,
    metric: str = "emerged_over_ultimate",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cutoffs, ages, matrix) from vintage results.

    For ``metric='emerged_over_ultimate'`` each cell is the mean across report
    cohorts in that vintage's emergence table.  For a summary metric such as
    ``column_ratio``, ``decile_dispersion`` or ``signal_retention``, cells are
    the mean across report cohorts from ``VintageResult.summary``.
    """
    chosen = [r for r in results if r.population == population]
    if not chosen:
        raise ValueError(f"No vintage results for population={population!r}.")
    cutoffs = np.array(sorted({int(r.cutoff) for r in chosen}), dtype=int)

    rows: list[dict[str, float]] = []
    for r in chosen:
        if metric == "emerged_over_ultimate":
            if r.emergence is None:
                continue
            g = r.emergence.group_by("elapsed_age").agg(pl.col(metric).mean().alias("value"))
        else:
            if metric not in r.summary.columns:
                raise ValueError(f"metric={metric!r} is not in VintageResult.summary.")
            g = r.summary.group_by("elapsed_age").agg(pl.col(metric).mean().alias("value"))
        for age, value in g.select(["elapsed_age", "value"]).iter_rows():
            rows.append({"cutoff": float(r.cutoff), "age": float(age), "value": float(value)})
    if not rows:
        raise ValueError(f"No materialized values for metric={metric!r}.")
    f = pl.DataFrame(rows)
    return _pivot_matrix(f, row="cutoff", col="age", value="value")


def plot_vintage_backtest_matrix(
    results: Sequence[dl.VintageResult],
    *,
    population: str = "existing_book",
    metric: str = "emerged_over_ultimate",
    annotate: bool = True,
    title: str | None = None,
) -> Figure:
    """Heatmap of vintage cutoff (rows) by future development age (columns)."""
    cutoffs, ages, mat = vintage_matrix(results, population=population, metric=metric)
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(mat, origin="upper", aspect="auto")
    fig.colorbar(im, ax=ax, label=metric.replace("_", " "))
    ax.set_xticks(np.arange(len(ages)))
    ax.set_xticklabels([str(int(x)) for x in ages], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(cutoffs)))
    ax.set_yticklabels([str(int(x)) for x in cutoffs])
    ax.set_xlabel("Post-cutoff development age (periods)")
    ax.set_ylabel("Cutoff vintage")
    ax.set_title(title or f"Vintage backtest: {population.replace('_', ' ')}")
    if annotate and mat.size <= 250:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    return _finish(fig)


def plot_vintage_existing_vs_future(
    results: Sequence[dl.VintageResult],
    *,
    metric: str = "emerged_over_ultimate",
    annotate: bool = True,
    title: str = "Vintage backtest: existing book vs future cohorts",
) -> Figure:
    """Side-by-side vintage matrices for the two v14 backtest populations."""
    mats = []
    for pop in ("existing_book", "future_cohorts"):
        try:
            mats.append((pop, *vintage_matrix(results, population=pop, metric=metric)))
        except ValueError:
            mats.append((pop, None, None, None))
    available = [x for x in mats if x[1] is not None]
    if not available:
        raise ValueError("No existing_book or future_cohorts vintage matrices are available.")

    fig, axes = plt.subplots(1, len(available), figsize=(7 * len(available), 5.5), squeeze=False)
    for ax, (pop, cutoffs, ages, mat) in zip(axes.ravel(), available):
        im = ax.imshow(mat, origin="upper", aspect="auto")
        fig.colorbar(im, ax=ax, label=metric.replace("_", " "))
        ax.set_xticks(np.arange(len(ages)))
        ax.set_xticklabels([str(int(x)) for x in ages], rotation=45, ha="right")
        ax.set_yticks(np.arange(len(cutoffs)))
        ax.set_yticklabels([str(int(x)) for x in cutoffs])
        ax.set_xlabel("Development age (periods)")
        ax.set_ylabel("Cutoff vintage")
        ax.set_title(pop.replace("_", " ").title())
        if annotate and mat.size <= 250:
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    if np.isfinite(mat[i, j]):
                        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    return _finish(fig, title)


# ---------------------------------------------------------------------------
# Convenience pack writer
# ---------------------------------------------------------------------------


def save_diagnostic_pack(
    *,
    model: dl.SurvivalIntegrated,
    closed_itd: pl.DataFrame,
    target_col: str,
    output_dir: str | Path,
    representative_claim_history: pl.DataFrame | None = None,
    vintage_results: Sequence[dl.VintageResult] | None = None,
    dpi: int = 160,
    close: bool = True,
) -> dict[str, Path]:
    """Save the applicable v14 diagnostic figures as PNG files.

    Returns a mapping from diagnostic name to written path.  Optional plots are
    skipped when their prerequisite model mode/data are unavailable.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Figure] = {
        "01_dwell_lift_surface": plot_dwell_lift_surface(model),
        "03_base_vs_integrated_by_age": plot_base_vs_integrated_by_age(model, closed_itd, target_col=target_col),
        "04_emergence_stability": plot_emergence_stability(model, closed_itd, target_col),
        "05_survivor_calibration_surface": plot_survivor_calibration_surface(model, closed_itd, target_col),
        "06_emergence_and_calibration": plot_emergence_and_calibration(model, closed_itd, target_col),
        "07_signal_retention": plot_signal_retention(model, closed_itd, target_col),
    }
    if representative_claim_history is not None:
        figures["02_remaining_life_distribution"] = plot_remaining_life_distribution(model, representative_claim_history)
    hz = model.hazard_model
    if getattr(hz, "lagged_state", False):
        figures["08_lagged_state_hazard_effects"] = plot_lagged_state_hazard_effects(hz)
    if getattr(hz, "cohort_mode", "none") != "none":
        figures["09_period_effect"] = plot_period_effect(hz)
    if vintage_results:
        figures["10_vintage_backtest_matrix"] = plot_vintage_existing_vs_future(vintage_results)

    written: dict[str, Path] = {}
    for name, fig in figures.items():
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=int(dpi), bbox_inches="tight")
        written[name] = path
        if close:
            plt.close(fig)
    return written


__all__ = [
    "plot_dwell_lift_surface",
    "remaining_life_table",
    "plot_remaining_life_distribution",
    "plot_base_vs_integrated_by_age",
    "plot_emergence_stability",
    "plot_survivor_calibration_surface",
    "plot_emergence_and_calibration",
    "plot_signal_retention",
    "plot_lagged_state_hazard_effects",
    "plot_period_effect",
    "vintage_matrix",
    "plot_vintage_backtest_matrix",
    "plot_vintage_existing_vs_future",
    "save_diagnostic_pack",
]
