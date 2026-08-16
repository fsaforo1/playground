"""Joint Survival-Integrated Severity Model v1 — standalone.

A clean successor branch to Survival-Integrated Development Load v14.

Why this branch exists
----------------------
v14 treated an already-fitted severity model as a frozen log-offset and learned
only a residual development lift around it. On books where that base already
absorbs much of the available signal, the development layer can become too
conservative: it mostly reproduces the frozen base.

v1 removes that restriction. Severity level and development are estimated
jointly from the pre-first-closure snapshots of closed claims, while the
first-closure process remains a separate discrete-time hazard estimated from
the full observable risk panel (including censored/open claims).

Architecture
------------
For an open snapshot i at elapsed age w and a possible first closure after r
additional periods,

    log E[Y_i | H_i,w, D_i=w+r]
        = beta_0 + x_i' beta + f(w, r).

``f`` is an RW2-smoothed two-dimensional log-severity development surface. It
is centered after fitting, with the corresponding shift moved into beta_0, so
the surface represents development shape rather than the overall severity
level.

The first-closure hazard is

    logit h_i(k) = a_0 + z_i' a + c(log k),

where c is cubic in log closure age and becomes exactly flat after the fitted
support horizon. The hazard is fit from consecutive open-claim snapshot pairs.

At scoring, the model composes the two pieces exactly:

    Yhat_i(w) = sum_r P(D_i=w+r | D_i>w, H_i,w)
                       E[Y_i | H_i,w, D_i=w+r].

Once both the hazard and severity surface are flat, the remaining infinite tail
collapses analytically to residual survival mass times terminal severity.

Design principles retained from v14
-----------------------------------
* first-closure discrete-time hazard rather than an age factor;
* full risk-panel hazard fitting, so open/censored claims contribute;
* independent hazard and severity support horizons;
* support-frontier protection for sparse remaining-dwell cells;
* RW2 smoothing rather than a rigid polynomial surface;
* claim-balanced severity fitting by default (one ultimate per claim);
* risk-row hazard weighting by default (one Bernoulli person-period per row);
* static FNOL features can enter both hazard and severity designs;
* replay, survivor-surface, emergence-surface, and signal-retention diagnostics;
* deterministic, grain-agnostic integer period axes.

This file has no dependency on development_load_v14.py or any earlier project
version. Runtime dependencies are NumPy, Polars, SciPy and scikit-learn.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import warnings

import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

CLAIM_ID = "claim_identifier"


# =============================================================================
# Utilities
# =============================================================================

def _positive(x: np.ndarray, n: int, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float).reshape(-1)
    if len(a) != n:
        raise ValueError(f"{name}: got {len(a):,} values; expected {n:,}.")
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return a


def _numeric(df: pl.DataFrame, cols: Sequence[str]) -> np.ndarray:
    if not cols:
        return np.empty((df.height, 0), dtype=float)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    X = df.select(list(cols)).to_numpy().astype(float)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Features contain null/non-finite values: {list(cols)}")
    return X


def _integer_period(df: pl.DataFrame, col: str, name: str) -> np.ndarray:
    if col not in df.columns:
        raise KeyError(f"Required {name} column {col!r} is absent.")
    x = df[col].to_numpy().astype(float)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} column {col!r} contains non-finite values.")
    z = np.rint(x)
    if not np.allclose(x, z):
        raise ValueError(f"{name} column {col!r} must contain integer period indices.")
    return z.astype(np.int64)


def _expit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _rw2(n: int) -> np.ndarray:
    if n <= 2:
        return np.zeros((0, n), dtype=float)
    D = np.zeros((n - 2, n), dtype=float)
    for i in range(n - 2):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    return D


def _claim_weights(ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids)
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv].astype(float)
    return w / w.mean()


def _supported_max(values: np.ndarray, ids: np.ndarray, *, start: int, cap: int, min_claims: int) -> tuple[int, np.ndarray]:
    values = np.asarray(values, dtype=np.int64)
    ids = np.asarray(ids)
    counts = np.zeros(cap + 1, dtype=np.int64)
    for v in range(start, cap + 1):
        m = values == v
        if np.any(m):
            counts[v] = len(np.unique(ids[m]))
    supported = start - 1
    for v in range(start, cap + 1):
        if counts[v] < min_claims:
            break
        supported = v
    return supported, counts


def _tweedie_quasi(eta: np.ndarray, y: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quasi-likelihood value and d(value)/d(eta), constants omitted."""
    eta = np.clip(np.asarray(eta, dtype=float), -30.0, 30.0)
    y = np.asarray(y, dtype=float)
    mu = np.exp(eta)
    if abs(p - 1.0) < 1e-10:
        val = mu - y * eta
    elif abs(p - 2.0) < 1e-10:
        val = eta + y / mu
    else:
        val = mu ** (2.0 - p) / (2.0 - p) - y * mu ** (1.0 - p) / (1.0 - p)
    grad = (mu - y) * mu ** (1.0 - p)
    return val, grad, mu


@dataclass(frozen=True)
class PeriodColumns:
    age: str = "claim_age"
    report_period: str = "report_period"
    closure_age: str = "first_closure_age"
    status: str = "claim_status"
    closed_status: str = "F"


# =============================================================================
# First-closure hazard
# =============================================================================

class FirstClosureHazard:
    """Stationary discrete-time first-closure hazard with a flat supported tail.

    ``features`` can contain static FNOL variables and current snapshot state
    variables. The current feature vector is held fixed while future closure
    ages k are integrated; only the duration baseline changes with k.
    """

    def __init__(
        self,
        *,
        features: Sequence[str] = (),
        periods: PeriodColumns = PeriodColumns(),
        d_max: int | str = "auto",
        min_claims_per_age: int = 100,
        max_age_cap: int = 60,
        C: float = 1.0,
        standardize: bool = True,
        cluster_col: str = CLAIM_ID,
        require_complete_panel: bool = False,
    ) -> None:
        if d_max != "auto" and (not isinstance(d_max, (int, np.integer)) or int(d_max) < 2):
            raise ValueError("d_max must be an integer >=2 or 'auto'.")
        self.features = list(features)
        self.periods = periods
        self.d_max_requested = d_max
        self.d_max: int | None = None if d_max == "auto" else int(d_max)
        self.min_claims_per_age = int(min_claims_per_age)
        self.max_age_cap = int(max_age_cap)
        self.C = float(C)
        self.standardize = bool(standardize)
        self.cluster_col = cluster_col
        self.require_complete_panel = bool(require_complete_panel)
        self.model_: LogisticRegression | None = None
        self.constant_: float | None = None
        self.x_mean_: np.ndarray | None = None
        self.x_scale_: np.ndarray | None = None
        self.n_risk_: int = 0
        self.n_claims_: int = 0
        self.n_events_: int = 0
        self.n_gap_rows_: int = 0
        self.support_counts_: np.ndarray | None = None

    def _baseline(self, k: np.ndarray) -> np.ndarray:
        if self.d_max is None:
            raise RuntimeError("Hazard support is unresolved.")
        lk = np.log(np.clip(np.asarray(k, dtype=float), 2.0, float(self.d_max)))
        return np.column_stack([lk, lk * lk, lk * lk * lk])

    def _risk_set(self, panel: pl.DataFrame) -> pl.DataFrame:
        p = self.periods
        age = _integer_period(panel, p.age, "claim age")
        if np.any(age < 1):
            raise ValueError("Claim age must be >=1.")
        work = panel.with_columns(pl.Series("_age", age)).sort([self.cluster_col, "_age"])
        close = (
            work.filter(pl.col(p.status) == p.closed_status)
            .group_by(self.cluster_col)
            .agg(pl.col("_age").min().alias("_close_age"))
        )
        work = (
            work.join(close, on=self.cluster_col, how="left")
            .with_columns(pl.col("_age").shift(-1).over(self.cluster_col).alias("_next_age"))
        )
        source = work.filter(pl.col(p.status) != p.closed_status)
        gaps = source.filter(pl.col("_next_age").is_not_null() & (pl.col("_next_age") != pl.col("_age") + 1))
        self.n_gap_rows_ = gaps.height
        if gaps.height:
            msg = f"{gaps.height:,} open risk rows have a non-consecutive next snapshot and are excluded."
            if self.require_complete_panel:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=3)
        risk = source.filter(pl.col("_next_age") == pl.col("_age") + 1).with_columns(
            (pl.col("_close_age") == pl.col("_age") + 1).fill_null(False).cast(pl.Int8).alias("_event"),
            (pl.col("_age") + 1).cast(pl.Int64).alias("_k_raw"),
        )
        if risk.height == 0:
            raise ValueError("No consecutive first-closure risk rows are available.")
        if self.d_max is None:
            vals = risk["_k_raw"].to_numpy().astype(np.int64)
            ids = risk[self.cluster_col].to_numpy()
            d, counts = _supported_max(vals, ids, start=2, cap=self.max_age_cap, min_claims=self.min_claims_per_age)
            if d < 2:
                warnings.warn(
                    "Automatic hazard support is thin at k=2; falling back to observed support capped at max_age_cap.",
                    RuntimeWarning, stacklevel=3,
                )
                d = int(min(vals.max(), self.max_age_cap))
            self.d_max = d
            self.support_counts_ = counts
        return risk

    def _design(self, df: pl.DataFrame, k: np.ndarray) -> np.ndarray:
        X = _numeric(df, self.features)
        B = self._baseline(k)
        return np.column_stack([X, B]) if X.shape[1] else B

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if not self.standardize or self.x_mean_ is None:
            return X
        return (X - self.x_mean_) / self.x_scale_

    def fit(self, full_risk_panel: pl.DataFrame) -> "FirstClosureHazard":
        risk = self._risk_set(full_risk_panel)
        y = risk["_event"].to_numpy().astype(np.int8)
        X = self._design(risk, risk["_k_raw"].to_numpy())
        self.n_risk_ = risk.height
        self.n_claims_ = risk[self.cluster_col].n_unique()
        self.n_events_ = int(y.sum())
        self.constant_ = (self.n_events_ + 1.0) / (len(y) + 2.0)
        if np.unique(y).size < 2:
            return self
        if self.standardize:
            self.x_mean_ = X.mean(axis=0)
            sc = X.std(axis=0)
            self.x_scale_ = np.where(sc > 1e-8, sc, 1.0)
        self.model_ = LogisticRegression(C=self.C, solver="lbfgs", max_iter=2000)
        self.model_.fit(self._transform(X), y)
        return self

    def probability(self, df: pl.DataFrame, k: np.ndarray | int) -> np.ndarray:
        if self.constant_ is None:
            raise RuntimeError("FirstClosureHazard is not fitted.")
        kk = np.broadcast_to(np.asarray(k, dtype=float), (df.height,))
        X = self._design(df, kk)
        if self.model_ is None:
            return np.full(df.height, self.constant_, dtype=float)
        eta = self._transform(X) @ self.model_.coef_[0] + self.model_.intercept_[0]
        return _expit(eta)

    def closure_weights(self, df: pl.DataFrame, *, r_max: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closure probability mass for r=1..max(r_max), plus residual tail.

        Returns ``(mass, residual)`` where mass has shape (n, max_r). Rows are
        zero beyond their requested r_max. ``residual`` is survival after the
        requested horizon; because the composer only asks for a horizon after
        both components are flat, this residual can be priced analytically.
        """
        age = _integer_period(df, self.periods.age, "claim age")
        rmax = np.asarray(r_max, dtype=np.int64)
        R = int(rmax.max())
        n = df.height
        mass = np.zeros((n, R), dtype=float)
        surv = np.ones(n, dtype=float)
        for r in range(1, R + 1):
            active = r <= rmax
            if not np.any(active):
                break
            h = self.probability(df, age + r)
            m = surv * h
            mass[:, r - 1] = np.where(active, m, 0.0)
            surv = np.where(active, surv * (1.0 - h), surv)
        return mass, surv

    def summary(self) -> dict[str, Any]:
        return {
            "n_risk_rows": self.n_risk_,
            "n_claims": self.n_claims_,
            "closure_events": self.n_events_,
            "event_rate": self.n_events_ / max(self.n_risk_, 1),
            "d_max": self.d_max,
            "features": list(self.features),
            "gap_rows_excluded": self.n_gap_rows_,
        }


# =============================================================================
# Joint severity + development surface
# =============================================================================

class JointRW2Severity:
    """Jointly estimate ordinary severity coefficients and a 2D dwell surface.

    Training equation for each pre-first-closure snapshot of a closed claim:

        log E[Y | x, w, r_actual] = intercept + x' beta + f(w, r_actual).

    There is no frozen base prediction and no log(base) offset. The severity
    feature coefficients and the development surface therefore compete for the
    data in one objective.
    """

    def __init__(
        self,
        *,
        features: Sequence[str],
        periods: PeriodColumns = PeriodColumns(),
        var_power: float = 1.5,
        d_max: int | str = "auto",
        auto_min_claims_per_dwell: int = 100,
        auto_max_dwell_cap: int = 30,
        frontier_min_claims: int = 50,
        lambda_r: float = 10.0,
        lambda_w: float = 10.0,
        beta_ridge: float = 1e-6,
        surface_ridge: float = 1e-8,
        weighting: str = "claim",
        cluster_col: str = CLAIM_ID,
    ) -> None:
        if weighting not in ("claim", "snapshot"):
            raise ValueError("weighting must be 'claim' or 'snapshot'.")
        if d_max != "auto" and (not isinstance(d_max, (int, np.integer)) or int(d_max) < 2):
            raise ValueError("d_max must be an integer >=2 or 'auto'.")
        self.features = list(features)
        self.periods = periods
        self.var_power = float(var_power)
        self.d_max_requested = d_max
        self.d_max: int | None = None if d_max == "auto" else int(d_max)
        self.auto_min_claims_per_dwell = int(auto_min_claims_per_dwell)
        self.auto_max_dwell_cap = int(auto_max_dwell_cap)
        self.frontier_min_claims = int(frontier_min_claims)
        self.lambda_r = float(lambda_r)
        self.lambda_w = float(lambda_w)
        self.beta_ridge = float(beta_ridge)
        self.surface_ridge = float(surface_ridge)
        self.weighting = weighting
        self.cluster_col = cluster_col
        self.intercept_: float | None = None
        self.coef_: np.ndarray | None = None
        self.surface_: np.ndarray | None = None
        self.support_frontier_: np.ndarray | None = None
        self.cell_claims_: np.ndarray | None = None
        self.optimizer_success_: bool | None = None
        self.optimizer_message_: str | None = None
        self.n_rows_: int = 0
        self.n_claims_: int = 0
        self.training_ratio_: float | None = None
        self.conditional_training_ratio_: float | None = None
        self.integrated_refined_: bool = False
        self.x_mean_: np.ndarray | None = None
        self.x_scale_: np.ndarray | None = None

    def _prepare(self, closed_itd: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        p = self.periods
        w = _integer_period(closed_itd, p.age, "claim age")
        if np.any(w < 1):
            raise ValueError("Closed ITD snapshots must have age >=1.")
        if p.closure_age not in closed_itd.columns:
            raise KeyError(
                f"JointRW2Severity requires closure-age column {p.closure_age!r}; "
                "the model conditions severity on the observed first-closure dwell during training."
            )
        D = _integer_period(closed_itd, p.closure_age, "first closure age")
        r = D - w
        if np.any(r < 1):
            raise ValueError("Severity training expects pre-first-closure snapshots only (closure_age > age).")
        ids = closed_itd[self.cluster_col].to_numpy()
        if self.d_max is None:
            wm, _ = _supported_max(w, ids, start=1, cap=self.auto_max_dwell_cap, min_claims=self.auto_min_claims_per_dwell)
            rm, _ = _supported_max(r, ids, start=1, cap=self.auto_max_dwell_cap, min_claims=self.auto_min_claims_per_dwell)
            d = min(wm, rm)
            if d < 2:
                warnings.warn(
                    "Automatic severity support is thin; using observed support capped at auto_max_dwell_cap.",
                    RuntimeWarning, stacklevel=3,
                )
                d = min(int(max(w.max(), r.max())), self.auto_max_dwell_cap)
            self.d_max = max(int(d), 2)
        d = int(self.d_max)
        wc = np.clip(w, 1, d)
        rc = np.clip(r, 1, d)
        cell = (wc - 1) * d + (rc - 1)
        return closed_itd, wc, rc, cell

    def _penalty_matrix(self) -> np.ndarray:
        d = int(self.d_max)
        D = _rw2(d)
        Kr = np.kron(np.eye(d), D.T @ D)
        Kw = np.kron(D.T @ D, np.eye(d))
        return self.lambda_r * Kr + self.lambda_w * Kw + self.surface_ridge * np.eye(d * d)

    def _compute_frontier(self, df: pl.DataFrame, w: np.ndarray, r: np.ndarray) -> None:
        d = int(self.d_max)
        ids = df[self.cluster_col].to_numpy()
        M = np.zeros((d + 1, d + 1), dtype=np.int64)
        for ww in range(1, d + 1):
            for rr in range(1, d + 1):
                m = (w == ww) & (r == rr)
                if np.any(m):
                    M[ww, rr] = len(np.unique(ids[m]))
        frontier = np.ones(d + 1, dtype=np.int64)
        for ww in range(1, d + 1):
            best = 1
            for rr in range(1, d + 1):
                if M[ww, rr] < self.frontier_min_claims:
                    break
                best = rr
            frontier[ww] = best
        self.cell_claims_ = M
        self.support_frontier_ = frontier

    def fit(self, closed_itd: pl.DataFrame, target_col: str) -> "JointRW2Severity":
        if target_col not in closed_itd.columns:
            raise KeyError(f"Target column {target_col!r} is absent.")
        train, w, r, cell = self._prepare(closed_itd)
        y = train[target_col].to_numpy().astype(float)
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            raise ValueError("Severity target must be finite and non-negative.")
        X = _numeric(train, self.features)
        ids = train[self.cluster_col].to_numpy()
        sw = _claim_weights(ids) if self.weighting == "claim" else np.ones(train.height, dtype=float)
        sw = sw / sw.sum()
        # Standardize ordinary features only; surface is on its own penalty scale.
        if X.shape[1]:
            x_mean = np.sum(X * sw[:, None], axis=0)
            x_var = np.sum((X - x_mean) ** 2 * sw[:, None], axis=0)
            x_scale = np.where(np.sqrt(np.maximum(x_var, 0.0)) > 1e-8, np.sqrt(np.maximum(x_var, 0.0)), 1.0)
            Xs = (X - x_mean) / x_scale
        else:
            x_mean = np.zeros(0); x_scale = np.ones(0); Xs = X
        d = int(self.d_max); q = d * d; p = Xs.shape[1]
        K = self._penalty_matrix()
        # Stable starting level; all development starts at zero.
        ybar = max(float(np.sum(sw * y)), 1e-8)
        theta0 = np.zeros(1 + p + q, dtype=float)
        theta0[0] = np.log(ybar)

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            b0 = theta[0]; beta = theta[1:1+p]; f = theta[1+p:]
            eta = b0 + (Xs @ beta if p else 0.0) + f[cell]
            val, ge, _ = _tweedie_quasi(eta, y, self.var_power)
            wg = sw * ge
            obj = float(np.sum(sw * val))
            if p:
                obj += 0.5 * self.beta_ridge * float(beta @ beta)
            obj += 0.5 * float(f @ K @ f)
            grad = np.zeros_like(theta)
            grad[0] = float(wg.sum())
            if p:
                grad[1:1+p] = Xs.T @ wg + self.beta_ridge * beta
            grad[1+p:] = np.bincount(cell, weights=wg, minlength=q) + K @ f
            return obj, grad

        res = minimize(lambda t: objective(t)[0], theta0, jac=lambda t: objective(t)[1], method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-11, "gtol": 1e-7})
        if not res.success:
            warnings.warn(f"Joint severity optimizer did not fully converge: {res.message}", RuntimeWarning, stacklevel=3)
        th = np.asarray(res.x, dtype=float)
        b0_std = th[0]; beta_std = th[1:1+p]; f = th[1+p:].copy()
        # Exact post-fit identification: weighted mean surface = 0. Objective is
        # invariant to a constant shift between intercept and surface.
        cell_w = np.bincount(cell, weights=sw, minlength=q)
        f_mean = float(np.sum(cell_w * f) / max(cell_w.sum(), 1e-12))
        f -= f_mean
        b0_std += f_mean
        beta_raw = beta_std / x_scale if p else beta_std
        b0_raw = b0_std - float(beta_raw @ x_mean) if p else b0_std
        self.intercept_ = float(b0_raw)
        self.coef_ = np.asarray(beta_raw, dtype=float)
        self.x_mean_ = np.asarray(x_mean, dtype=float)
        self.x_scale_ = np.asarray(x_scale, dtype=float)
        self.surface_ = f.reshape(d, d)
        self.optimizer_success_ = bool(res.success)
        self.optimizer_message_ = str(res.message)
        self.n_rows_ = train.height
        self.n_claims_ = len(np.unique(ids))
        self._compute_frontier(train, w, r)
        mu = self.mean_at_actual_dwell(train)
        self.conditional_training_ratio_ = float(y.sum() / max(mu.sum(), 1e-12))
        self.training_ratio_ = self.conditional_training_ratio_
        return self

    def refine_integrated(
        self,
        closed_itd: pl.DataFrame,
        target_col: str,
        hazard: "FirstClosureHazard",
        *,
        maxiter: int = 250,
    ) -> "JointRW2Severity":
        """Refine beta and f against the survival-integrated prediction.

        The conditional-dwell fit supplies an identifiable, stable starting
        point using the observed closure dwell. This refinement then holds the
        separately estimated closure hazard fixed and minimizes Tweedie
        quasi-likelihood for

            mu_i = sum_r pi_i(r) exp(beta0 + x_i beta + f(w_i,r)).

        Thus severity level and development are optimized for the reserve
        quantity the composer actually returns, without contaminating the
        closure likelihood with severity error.
        """
        if self.intercept_ is None or self.coef_ is None or self.surface_ is None:
            raise RuntimeError("Run the conditional joint fit before integrated refinement.")
        if hazard.d_max is None:
            raise RuntimeError("Hazard must be fitted before integrated refinement.")
        y = closed_itd[target_col].to_numpy().astype(float)
        X = _numeric(closed_itd, self.features)
        ids = closed_itd[self.cluster_col].to_numpy()
        sw = _claim_weights(ids) if self.weighting == "claim" else np.ones(closed_itd.height, dtype=float)
        sw = sw / sw.sum()
        xm = self.x_mean_ if self.x_mean_ is not None else np.zeros(X.shape[1])
        xs = self.x_scale_ if self.x_scale_ is not None else np.ones(X.shape[1])
        Xs = (X - xm) / xs if X.shape[1] else X
        p = Xs.shape[1]; d = int(self.d_max); q = d * d
        K = self._penalty_matrix()
        age = _integer_period(closed_itd, self.periods.age, "claim age")
        wi = np.clip(age, 1, d)
        r_sev = self.terminal_remaining_dwell(closed_itd)
        r_haz = np.maximum(int(hazard.d_max) - age, 1)
        rmax = np.maximum(r_sev, r_haz)
        mass, residual = hazard.closure_weights(closed_itd, r_max=rmax)
        R = mass.shape[1]
        # Cell index for each possible remaining dwell. These are fixed over
        # optimization; only exp(f[cell]) changes.
        cells = np.empty((R, closed_itd.height), dtype=np.int32)
        for rr in range(1, R + 1):
            ri = np.minimum(np.full(closed_itd.height, rr, dtype=np.int64), self.support_frontier_[wi])
            cells[rr-1] = ((wi - 1) * d + (ri - 1)).astype(np.int32)
        term_cell = ((wi - 1) * d + (r_sev - 1)).astype(np.int32)

        beta_std0 = self.coef_ * xs if p else np.zeros(0)
        b0_std0 = self.intercept_ + (float(self.coef_ @ xm) if p else 0.0)
        theta0 = np.concatenate([[b0_std0], beta_std0, self.surface_.reshape(-1)])

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            b0 = theta[0]; beta = theta[1:1+p]; f = theta[1+p:]
            ef = np.exp(np.clip(f, -20.0, 20.0))
            A = np.zeros(closed_itd.height, dtype=float)
            for j in range(R):
                A += mass[:, j] * ef[cells[j]]
            A += residual * ef[term_cell]
            A = np.clip(A, 1e-15, None)
            eta = b0 + (Xs @ beta if p else 0.0) + np.log(A)
            val, ge, _ = _tweedie_quasi(eta, y, self.var_power)
            wg = sw * ge
            obj = float(np.sum(sw * val))
            if p:
                obj += 0.5 * self.beta_ridge * float(beta @ beta)
            obj += 0.5 * float(f @ K @ f)
            grad = np.zeros_like(theta)
            grad[0] = float(wg.sum())
            if p:
                grad[1:1+p] = Xs.T @ wg + self.beta_ridge * beta
            gf = np.zeros(q, dtype=float)
            for j in range(R):
                contrib = mass[:, j] * ef[cells[j]] / A
                gf += np.bincount(cells[j], weights=wg * contrib, minlength=q)
            tail_contrib = residual * ef[term_cell] / A
            gf += np.bincount(term_cell, weights=wg * tail_contrib, minlength=q)
            grad[1+p:] = gf + K @ f
            return obj, grad

        res = minimize(
            lambda t: objective(t)[0], theta0, jac=lambda t: objective(t)[1],
            method="L-BFGS-B", options={"maxiter": int(maxiter), "ftol": 1e-11, "gtol": 1e-7},
        )
        if not res.success:
            warnings.warn(f"Integrated severity refinement did not fully converge: {res.message}", RuntimeWarning, stacklevel=3)
        th = np.asarray(res.x, dtype=float)
        b0_std = th[0]; beta_std = th[1:1+p]; f = th[1+p:].copy()
        # Same identification convention as the conditional initializer.
        cell_w = np.zeros(q, dtype=float)
        for j in range(R):
            cell_w += np.bincount(cells[j], weights=sw * mass[:, j], minlength=q)
        cell_w += np.bincount(term_cell, weights=sw * residual, minlength=q)
        f_mean = float(np.sum(cell_w * f) / max(cell_w.sum(), 1e-12))
        f -= f_mean; b0_std += f_mean
        beta_raw = beta_std / xs if p else beta_std
        self.intercept_ = float(b0_std - (beta_raw @ xm if p else 0.0))
        self.coef_ = np.asarray(beta_raw, dtype=float)
        self.surface_ = f.reshape(d, d)
        self.optimizer_success_ = bool(res.success)
        self.optimizer_message_ = "integrated refinement: " + str(res.message)
        self.integrated_refined_ = True
        # Compute the exact integrated fitted ratio using the same fixed hazard.
        composer = JointSurvivalSeverityModel(severity=self, hazard=hazard, periods=self.periods)
        mu = composer.predict(closed_itd)
        self.training_ratio_ = float(y.sum() / max(mu.sum(), 1e-12))
        return self

    def _base_lp(self, df: pl.DataFrame) -> np.ndarray:
        if self.intercept_ is None or self.coef_ is None:
            raise RuntimeError("JointRW2Severity is not fitted.")
        X = _numeric(df, self.features)
        return self.intercept_ + (X @ self.coef_ if X.shape[1] else 0.0)

    def _surface_value(self, w: np.ndarray, r: np.ndarray) -> np.ndarray:
        if self.surface_ is None or self.support_frontier_ is None:
            raise RuntimeError("JointRW2Severity is not fitted.")
        d = int(self.d_max)
        wi = np.clip(np.asarray(w, dtype=np.int64), 1, d)
        ri = np.clip(np.asarray(r, dtype=np.int64), 1, d)
        # Sparse-tail discipline: once r exceeds the supported frontier at a
        # given elapsed age, keep severity flat at the frontier cell.
        ri = np.minimum(ri, self.support_frontier_[wi])
        return self.surface_[wi - 1, ri - 1]

    def mean(self, df: pl.DataFrame, remaining_dwell: np.ndarray | int) -> np.ndarray:
        w = _integer_period(df, self.periods.age, "claim age")
        r = np.broadcast_to(np.asarray(remaining_dwell, dtype=np.int64), (df.height,))
        return np.exp(np.clip(self._base_lp(df) + self._surface_value(w, r), -30.0, 30.0))

    def mean_at_actual_dwell(self, df: pl.DataFrame) -> np.ndarray:
        w = _integer_period(df, self.periods.age, "claim age")
        D = _integer_period(df, self.periods.closure_age, "first closure age")
        return self.mean(df, D - w)

    def terminal_remaining_dwell(self, df: pl.DataFrame) -> np.ndarray:
        if self.support_frontier_ is None:
            raise RuntimeError("JointRW2Severity is not fitted.")
        d = int(self.d_max)
        w = np.clip(_integer_period(df, self.periods.age, "claim age"), 1, d)
        return self.support_frontier_[w]

    def surface_table(self) -> pl.DataFrame:
        if self.surface_ is None:
            raise RuntimeError("JointRW2Severity is not fitted.")
        d = int(self.d_max)
        rows = []
        for w in range(1, d + 1):
            for r in range(1, d + 1):
                rows.append({
                    "elapsed_age": w,
                    "remaining_dwell": r,
                    "log_severity_effect": float(self.surface_[w-1, r-1]),
                    "severity_multiplier": float(np.exp(self.surface_[w-1, r-1])),
                    "supported_r_frontier": int(self.support_frontier_[w]),
                    "inside_support_frontier": bool(r <= self.support_frontier_[w]),
                    "training_claims": int(self.cell_claims_[w, r]),
                })
        return pl.DataFrame(rows)

    def coefficient_table(self) -> pl.DataFrame:
        if self.coef_ is None:
            raise RuntimeError("JointRW2Severity is not fitted.")
        return pl.DataFrame({"feature": ["(intercept)", *self.features], "coefficient": [self.intercept_, *self.coef_]})

    def summary(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows_, "n_claims": self.n_claims_, "d_max": self.d_max,
            "lambda_r": self.lambda_r, "lambda_w": self.lambda_w,
            "training_actual_over_fitted": self.training_ratio_,
            "conditional_actual_over_fitted": self.conditional_training_ratio_,
            "integrated_refined": self.integrated_refined_,
            "optimizer_success": self.optimizer_success_, "optimizer_message": self.optimizer_message_,
            "features": list(self.features),
        }


# =============================================================================
# Survival composer
# =============================================================================

class JointSurvivalSeverityModel:
    def __init__(self, *, severity: JointRW2Severity, hazard: FirstClosureHazard, periods: PeriodColumns) -> None:
        if severity.d_max is None or hazard.d_max is None:
            raise ValueError("Severity and hazard must be fitted before composition.")
        self.severity = severity
        self.hazard = hazard
        self.periods = periods

    def predict_components(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        n = df.height
        if n == 0:
            z = np.empty(0)
            return {"prediction": z, "severity_level": z, "expected_remaining_dwell": z, "tail_survival_mass": z}
        age = _integer_period(df, self.periods.age, "claim age")
        r_sev = self.severity.terminal_remaining_dwell(df)
        # Integrate until both mechanisms are flat: severity after its frontier,
        # hazard once absolute closure age reaches hazard.d_max.
        r_haz = np.maximum(int(self.hazard.d_max) - age, 1)
        rmax = np.maximum(r_sev, r_haz)
        mass, residual = self.hazard.closure_weights(df, r_max=rmax)
        R = mass.shape[1]
        pred = np.zeros(n, dtype=float)
        er = np.zeros(n, dtype=float)
        for r in range(1, R + 1):
            m = mass[:, r-1]
            if not np.any(m):
                continue
            sev = self.severity.mean(df, r)
            pred += m * sev
            er += m * r
        tail_sev = self.severity.mean(df, r_sev)
        pred += residual * tail_sev
        # For a flat hazard tail, expected extra time after rmax is geometric.
        k_tail = age + rmax + 1
        h_tail = self.hazard.probability(df, k_tail)
        er += residual * (rmax + 1.0 / np.clip(h_tail, 1e-12, None))
        sev_level = np.exp(np.clip(self.severity._base_lp(df), -30, 30))
        return {
            "prediction": pred,
            "severity_level": sev_level,
            "expected_remaining_dwell": er,
            "tail_survival_mass": residual,
            "integration_horizon_r": rmax.astype(np.int64),
        }

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return self.predict_components(df)["prediction"]

    def closure_distribution(self, df: pl.DataFrame, *, max_remaining: int = 24) -> pl.DataFrame:
        age = _integer_period(df, self.periods.age, "claim age")
        n = df.height
        surv = np.ones(n)
        ids = df[CLAIM_ID].to_numpy() if CLAIM_ID in df.columns else np.arange(n)
        rows: list[dict[str, Any]] = []
        for r in range(1, int(max_remaining) + 1):
            h = self.hazard.probability(df, age + r)
            m = surv * h
            for i in range(n):
                rows.append({CLAIM_ID: ids[i], "remaining_dwell": r, "closure_probability": float(m[i]), "survival_before": float(surv[i]), "hazard": float(h[i])})
            surv *= (1 - h)
        return pl.DataFrame(rows)


def fit_joint_survival_severity(
    *,
    closed_itd: pl.DataFrame,
    full_risk_panel: pl.DataFrame,
    target_col: str,
    severity_features: Sequence[str],
    hazard_features: Sequence[str],
    periods: PeriodColumns = PeriodColumns(),
    severity_model: JointRW2Severity | None = None,
    closure_hazard: FirstClosureHazard | None = None,
    integrated_refinement: bool = True,
    integrated_maxiter: int = 250,
) -> JointSurvivalSeverityModel:
    """Fit hazard separately; jointly fit severity level + development surface."""
    hazard = closure_hazard or FirstClosureHazard(features=hazard_features, periods=periods)
    severity = severity_model or JointRW2Severity(features=severity_features, periods=periods)
    hazard.fit(full_risk_panel)
    severity.fit(closed_itd, target_col)
    if integrated_refinement:
        severity.refine_integrated(closed_itd, target_col, hazard, maxiter=integrated_maxiter)
    return JointSurvivalSeverityModel(severity=severity, hazard=hazard, periods=periods)


# =============================================================================
# Evaluation retained from the v14 philosophy
# =============================================================================

def replay_surface(
    model: JointSurvivalSeverityModel,
    closed_itd: pl.DataFrame,
    target_col: str,
    *,
    n_deciles: int = 10,
    decile_within: str = "cohort_age",
) -> pl.DataFrame:
    if decile_within not in ("cohort_age", "age", "global"):
        raise ValueError("decile_within must be 'cohort_age', 'age', or 'global'.")
    comp = model.predict_components(closed_itd)
    p = model.periods
    frame = pl.DataFrame({
        "report_period": _integer_period(closed_itd, p.report_period, "report period"),
        "elapsed_age": _integer_period(closed_itd, p.age, "claim age"),
        "prediction": comp["prediction"],
        "severity_level": comp["severity_level"],
        target_col: closed_itd[target_col].to_numpy().astype(float),
    })
    key = {"cohort_age": ["report_period", "elapsed_age"], "age": ["elapsed_age"], "global": []}[decile_within]
    rank = pl.col("prediction").rank(method="ordinal")
    cnt = pl.len()
    if key:
        rank = rank.over(key); cnt = cnt.over(key)
    frame = frame.with_columns((((rank - 1) * n_deciles) // cnt + 1).cast(pl.Int64).alias("decile"))
    return (
        frame.group_by(["report_period", "elapsed_age", "decile"])
        .agg(
            pl.len().alias("n_rows"),
            pl.col(target_col).sum().alias("actual"),
            pl.col("prediction").sum().alias("predicted"),
            pl.col("prediction").mean().alias("mean_pred"),
            pl.col("severity_level").mean().alias("mean_level"),
            pl.col(target_col).mean().alias("mean_actual"),
        )
        .with_columns((pl.col("predicted") / pl.col("actual")).alias("pred_over_actual"))
        .sort(["report_period", "elapsed_age", "decile"])
    )


def surface_summary(surface: pl.DataFrame) -> pl.DataFrame:
    return (
        surface.filter(pl.col("actual") > 0)
        .group_by(["report_period", "elapsed_age"])
        .agg(
            pl.col("predicted").sum().alias("predicted"),
            pl.col("actual").sum().alias("actual"),
            pl.col("mean_pred").sort_by("decile").last().alias("_top"),
            pl.col("mean_pred").sort_by("decile").first().alias("_bot"),
            pl.col("mean_level").sort_by("decile").last().alias("_ltop"),
            pl.col("mean_level").sort_by("decile").first().alias("_lbot"),
            (pl.col("pred_over_actual").log() ** 2).mean().sqrt().alias("decile_dispersion"),
            pl.col("n_rows").sum().alias("n_rows"),
            pl.col("decile").n_unique().alias("n_deciles_present"),
        )
        .with_columns(
            (pl.col("predicted") / pl.col("actual")).alias("column_ratio"),
            (pl.col("_top") / pl.col("_bot")).alias("decile_spread"),
            (pl.col("_ltop") / pl.col("_lbot")).alias("level_spread"),
        )
        .with_columns((pl.col("decile_spread") / pl.col("level_spread")).alias("development_signal_retention"))
        .drop(["_top", "_bot", "_ltop", "_lbot"])
        .sort(["report_period", "elapsed_age"])
    )


def surface_score(surface: pl.DataFrame, *, min_rows: int = 30) -> dict[str, float]:
    s = surface_summary(surface)
    total = s.height
    s = s.filter(pl.col("n_rows") >= min_rows)
    out = {"cells_used": float(s.height), "cells_total": float(total)}
    if s.height == 0:
        out.update({"decile_dispersion": np.nan, "column_rms_log_ratio": np.nan, "mean_decile_spread": np.nan, "mean_signal_retention": np.nan})
        return out
    out.update({
        "decile_dispersion": float(s["decile_dispersion"].mean()),
        "column_rms_log_ratio": float(np.sqrt(np.mean(np.log(s["column_ratio"].to_numpy()) ** 2))),
        "mean_decile_spread": float(s["decile_spread"].mean()),
        "mean_signal_retention": float(s["development_signal_retention"].mean()),
    })
    return out


def emergence_surface(
    model: JointSurvivalSeverityModel,
    closed_itd: pl.DataFrame,
    target_col: str,
    *,
    ages: Sequence[int] | None = None,
) -> pl.DataFrame:
    """Full-cohort triangle emergence: closed actual + open predicted."""
    p = model.periods
    comp = model.predict_components(closed_itd)
    frame = pl.DataFrame({
        CLAIM_ID: closed_itd[CLAIM_ID],
        "report_period": _integer_period(closed_itd, p.report_period, "report period"),
        "age": _integer_period(closed_itd, p.age, "claim age"),
        "close_age": _integer_period(closed_itd, p.closure_age, "closure age"),
        "prediction": comp["prediction"],
        target_col: closed_itd[target_col].to_numpy().astype(float),
    })
    claims = frame.group_by([CLAIM_ID, "report_period"]).agg(
        pl.col(target_col).first().alias("ultimate"), pl.col("close_age").first().alias("close_age")
    )
    cohort_ult = claims.group_by("report_period").agg(pl.col("ultimate").sum().alias("cohort_ultimate"))
    if ages is None:
        ages = range(1, int(frame["close_age"].max()) + 1)
    parts = []
    for w in ages:
        w = int(w)
        open_w = frame.filter(pl.col("age") == w).group_by("report_period").agg(pl.len().alias("n_open"), pl.col("prediction").sum().alias("open_predicted"))
        closed_w = claims.filter(pl.col("close_age") <= w).group_by("report_period").agg(pl.len().alias("n_closed"), pl.col("ultimate").sum().alias("closed_actual"))
        parts.append(cohort_ult.join(open_w, on="report_period", how="left").join(closed_w, on="report_period", how="left").with_columns(pl.lit(w).alias("elapsed_age")))
    return (
        pl.concat(parts, how="vertical_relaxed")
        .with_columns([pl.col(c).fill_null(0) for c in ("n_open", "open_predicted", "n_closed", "closed_actual")])
        .with_columns((pl.col("open_predicted") + pl.col("closed_actual")).alias("emerged"))
        .with_columns((pl.col("emerged") / pl.col("cohort_ultimate")).alias("emerged_over_ultimate"))
        .select(["report_period", "elapsed_age", "n_open", "n_closed", "open_predicted", "closed_actual", "emerged", "cohort_ultimate", "emerged_over_ultimate"])
        .sort(["report_period", "elapsed_age"])
    )


# =============================================================================
# Synthetic smoke test
# =============================================================================

def _synthetic_panels(n_claims: int = 1200, seed: int = 17) -> tuple[pl.DataFrame, pl.DataFrame, PeriodColumns]:
    rng = np.random.default_rng(seed)
    p = PeriodColumns()
    rows: list[dict[str, Any]] = []
    last_period = 44
    for i in range(n_claims):
        report = int(rng.integers(18, 38))
        attorney = int(rng.random() < 0.35)
        injury = float(rng.normal())
        commercial = int(rng.random() < 0.25)
        # True closure mechanism.
        speed = np.exp(-0.75 * attorney - 0.20 * commercial + 0.025 * (report - 28))
        D = int(np.clip(rng.gamma(2.1, 1.8) / max(speed, 0.25), 2, 35))
        # True ultimate has ordinary severity effects AND a real dwell effect.
        ultimate = float(np.exp(8.0 + 0.85 * attorney + 0.30 * injury + 0.20 * commercial + 0.35 * np.log(D) + rng.normal(0, 0.40)))
        obs = min(D, last_period - report)
        if obs < 1:
            continue
        closed = D <= last_period - report
        for age in range(1, obs + 1):
            rows.append({
                CLAIM_ID: f"C{i:05d}", "claim_age": age, "report_period": report,
                "first_closure_age": D if closed else None,
                "claim_status": "F" if (closed and age == D) else "O",
                "attorney": float(attorney), "injury_score": injury,
                "commercial": float(commercial), "ultimate": ultimate if closed else np.nan,
            })
    risk = pl.DataFrame(rows)
    closed_itd = risk.filter(pl.col("first_closure_age").is_not_null() & (pl.col("claim_status") == "O"))
    return closed_itd, risk, p


def self_test(verbose: bool = True) -> None:
    closed, risk, periods = _synthetic_panels()
    sev = JointRW2Severity(
        features=["attorney", "injury_score", "commercial"], periods=periods,
        d_max=12, frontier_min_claims=5, lambda_r=2.0, lambda_w=5.0,
    )
    hz = FirstClosureHazard(features=["attorney", "commercial"], periods=periods, d_max=16)
    model = fit_joint_survival_severity(
        closed_itd=closed, full_risk_panel=risk, target_col="ultimate",
        severity_features=sev.features, hazard_features=hz.features,
        periods=periods, severity_model=sev, closure_hazard=hz,
    )
    score = closed.head(100)
    a = model.predict(score); b = model.predict(score)
    assert np.array_equal(a, b)
    assert np.all(np.isfinite(a)) and np.all(a > 0)
    assert sev.surface_table().height == 12 * 12
    surf = replay_surface(model, closed, "ultimate", n_deciles=5)
    sc = surface_score(surf, min_rows=10)
    emg = emergence_surface(model, closed, "ultimate")
    max_close = int(closed[periods.closure_age].max())
    done = emergence_surface(model, closed, "ultimate", ages=[max_close + 1])
    assert np.allclose(done["emerged_over_ultimate"].to_numpy(), 1.0, atol=1e-10)
    if verbose:
        print("Joint Survival-Integrated Severity Model v1")
        print(f"  severity rows: {sev.n_rows_:,}; claims: {sev.n_claims_:,}")
        print(f"  hazard rows: {hz.n_risk_:,}; events: {hz.n_events_:,}")
        print(f"  severity d_max: {sev.d_max}; hazard d_max: {hz.d_max}")
        print(f"  training actual/fitted: {sev.training_ratio_:.3f}")
        print(f"  replay cells: {int(sc['cells_used'])}/{int(sc['cells_total'])}")
        print(f"  emergence cells: {emg.height:,}")
        print("  deterministic scoring: OK")
        print("  all-closed emergence = 1: OK")
        print("all checks passed")


__all__ = [
    "CLAIM_ID", "PeriodColumns", "FirstClosureHazard", "JointRW2Severity",
    "JointSurvivalSeverityModel", "fit_joint_survival_severity",
    "replay_surface", "surface_summary", "surface_score", "emergence_surface",
    "self_test",
]

if __name__ == "__main__":
    self_test()
