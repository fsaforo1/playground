"""Version 14: transition-state hazard and cohort-surface evaluation.

Canonical, self-contained, grain-agnostic implementation. The model consumes user-supplied integer
period axes (claim age, report period, optional closure age) and contains no
month/quarter/year date arithmetic or dependencies on prior versions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable
import copy
import warnings

import numpy as np
import polars as pl
from glum import GeneralizedLinearRegressor, TweedieDistribution
from scipy.linalg import null_space
from scipy.optimize import minimize

CLAIM_ID = 'claim_identifier'
_BOOT_BASE = '_base_pred_frozen'

def _positive_vector(x: np.ndarray, n: int, name: str, floor: float | None=None) -> np.ndarray:
    """Validate a finite, strictly positive prediction vector."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(arr) != n:
        raise ValueError(f'{name} has {len(arr):,} values; expected {n:,}.')
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} contains non-finite values.')
    bad = int(np.sum(arr <= 0.0))
    if bad:
        if floor is None:
            raise ValueError(f'{name} must be strictly positive for the log offset; found {bad:,} non-positive values.')
        if floor <= 0:
            raise ValueError('floor must itself be strictly positive.')
        warnings.warn(f'{name}: clipped {bad:,} non-positive values to {floor:g}.', RuntimeWarning, stacklevel=2)
        arr = np.clip(arr, floor, None)
    return arr

def _expit(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out

def _cluster_codes(ids: np.ndarray) -> np.ndarray:
    """Dense integer cluster codes."""
    _, codes = np.unique(np.asarray(ids), return_inverse=True)
    return codes.astype(np.int64)

def _clustered_cov(X: np.ndarray, weights: np.ndarray, scores: np.ndarray, codes: np.ndarray, ridge: float=1e-10, penalty_hessian: np.ndarray | None=None) -> np.ndarray:
    """Claim-clustered sandwich covariance.

    ``penalty_hessian`` is optional and is added to the bread. It is useful for
    optionally penalized group effects.
    """
    _, k = X.shape
    bread_inv = X.T @ (X * weights[:, None])
    if penalty_hessian is not None:
        bread_inv = bread_inv + np.asarray(penalty_hessian, dtype=np.float64)
    bread_inv[np.diag_indices(k)] += ridge
    bread = np.linalg.pinv(bread_inv)
    contrib = X * scores[:, None]
    n_clusters = int(codes.max()) + 1 if len(codes) else 0
    agg = np.zeros((n_clusters, k), dtype=np.float64)
    np.add.at(agg, codes, contrib)
    meat = agg.T @ agg
    if n_clusters > 1:
        meat *= n_clusters / (n_clusters - 1.0)
    cov = bread @ meat @ bread
    return 0.5 * (cov + cov.T)

def _mvn_draw(mean: np.ndarray, cov: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw from N(mean, cov), tolerating a slightly non-PSD covariance."""
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 0.0, None)
    z = rng.standard_normal(len(mean))
    return mean + vecs @ (np.sqrt(vals) * z)

def _rw2_difference_matrix(n: int) -> np.ndarray:
    """Second-difference operator for an ordered grid."""
    n = int(n)
    if n <= 2:
        return np.zeros((0, n), dtype=np.float64)
    D = np.zeros((n - 2, n), dtype=np.float64)
    for i in range(n - 2):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    return D

def _contiguous_supported_max(values: np.ndarray, claim_ids: np.ndarray, *, min_claims: int, cap: int) -> tuple[int, np.ndarray]:
    """Largest contiguous dwell 1..d with >= min_claims unique claims."""
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    claim_ids = np.asarray(claim_ids).reshape(-1)
    cap = int(cap)
    counts = np.zeros(cap + 1, dtype=np.int64)
    for d in range(1, cap + 1):
        mask = values == d
        if np.any(mask):
            counts[d] = len(np.unique(claim_ids[mask]))
    supported = 0
    for d in range(1, cap + 1):
        if counts[d] < int(min_claims):
            break
        supported = d
    return (supported, counts)

def _tweedie_quasi_value_grad_eta(eta: np.ndarray, y: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row Tweedie quasi-likelihood objective, gradient and mean.

    The derivative with respect to eta is

        (mu - y) * mu**(1-p),

    which yields the usual log-link Tweedie estimating equations. Constants
    independent of eta are omitted.
    """
    eta = np.asarray(eta, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    eta_safe = np.clip(eta, -30.0, 30.0)
    mu = np.exp(eta_safe)
    if abs(p - 1.0) < 1e-10:
        value = mu - y * eta_safe
    elif abs(p - 2.0) < 1e-10:
        value = eta_safe + y / mu
    else:
        value = mu ** (2.0 - p) / (2.0 - p) - y * mu ** (1.0 - p) / (1.0 - p)
    grad = (mu - y) * mu ** (1.0 - p)
    return (value, grad, mu)

def _group_values(df: pl.DataFrame, group_col: str, missing_label: str) -> np.ndarray:
    """Snapshot-level string group values with nulls mapped to one level."""
    if group_col not in df.columns:
        raise KeyError(f'Group column {group_col!r} is absent from the frame.')
    return df.select(pl.col(group_col).cast(pl.String).fill_null(missing_label).alias('_group'))['_group'].to_numpy().astype(str)

def _setup_group_basis(values: np.ndarray, *, max_levels: int, row_weights: np.ndarray | None=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted-mean-zero group basis.

    Returns ``levels, row_index, Q, counts`` where group effects are ``Q @ gamma``
    and therefore have row-frequency-weighted mean zero.
    """
    values = np.asarray(values, dtype=str)
    levels, idx = np.unique(values, return_inverse=True)
    if len(levels) > int(max_levels):
        raise ValueError(f'group_col has {len(levels):,} levels; max_group_levels={max_levels:,}. This extension is intended for handling units / broad segments, not high-cardinality adjuster IDs.')
    counts = np.bincount(idx, minlength=len(levels)).astype(np.float64)
    if row_weights is None:
        constraint_counts = counts
    else:
        rw = np.asarray(row_weights, dtype=np.float64).reshape(-1)
        if len(rw) != len(values):
            raise ValueError('row_weights length does not match group values.')
        if np.any(rw < 0) or not np.all(np.isfinite(rw)):
            raise ValueError('row_weights must be finite and non-negative.')
        constraint_counts = np.bincount(idx, weights=rw, minlength=len(levels)).astype(np.float64)
    if len(levels) == 1:
        Q = np.zeros((1, 0), dtype=np.float64)
    else:
        weights = constraint_counts / constraint_counts.sum()
        Q = null_space(weights[None, :])
    return (levels.astype(str), idx.astype(np.int64), Q, counts)

def _group_effect_lookup(values: np.ndarray, levels: np.ndarray | None, effects: np.ndarray | None) -> np.ndarray:
    """Look up fitted effects; unseen groups receive the pooled effect 0."""
    values = np.asarray(values, dtype=str)
    out = np.zeros(len(values), dtype=np.float64)
    if levels is None or effects is None or len(levels) == 0:
        return out
    mapping = {str(level): float(effect) for level, effect in zip(levels, effects)}
    for i, value in enumerate(values):
        out[i] = mapping.get(str(value), 0.0)
    return out

def _joint_stratified_resample(closed: pl.DataFrame, risk: pl.DataFrame, rng: np.random.Generator, id_col: str=CLAIM_ID) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Joint bootstrap conditional on observed panel-design strata.

    ``shared`` claims are present in both estimation panels and receive the
    same bootstrap draw in both. ``lift_only`` and ``risk_only`` are resampled
    within their own observed strata. This is appropriate here because the two
    panels have different inclusion filters; it intentionally conditions on the
    observed stratum sizes rather than treating closed/open status as the only
    source of panel membership.
    """
    closed_ids = _unique_id_frame(closed, id_col)
    risk_ids = _unique_id_frame(risk, id_col)
    shared = closed_ids.join(risk_ids, on=id_col, how='semi')
    lift_only = closed_ids.join(risk_ids, on=id_col, how='anti')
    risk_only = risk_ids.join(closed_ids, on=id_col, how='anti')
    boot_start = 0
    shared_map, boot_start = _sample_id_frame(shared, rng, boot_start, id_col)
    lift_map, boot_start = _sample_id_frame(lift_only, rng, boot_start, id_col)
    risk_map, boot_start = _sample_id_frame(risk_only, rng, boot_start, id_col)
    closed_parts: list[pl.DataFrame] = []
    risk_parts: list[pl.DataFrame] = []
    x = _bootstrap_join(closed, shared_map, id_col)
    if x is not None:
        closed_parts.append(x)
    x = _bootstrap_join(risk, shared_map, id_col)
    if x is not None:
        risk_parts.append(x)
    x = _bootstrap_join(closed, lift_map, id_col)
    if x is not None:
        closed_parts.append(x)
    x = _bootstrap_join(risk, risk_map, id_col)
    if x is not None:
        risk_parts.append(x)
    if not closed_parts:
        raise RuntimeError('Bootstrap produced an empty closed-claim population.')
    if not risk_parts:
        raise RuntimeError('Bootstrap produced an empty risk population.')
    return (pl.concat(closed_parts, how='vertical_relaxed'), pl.concat(risk_parts, how='vertical_relaxed'))

@runtime_checkable
class BaseSeverity(Protocol):
    """Minimal interface required by the development module."""

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        ...

@dataclass
class ModelPredictAdapter:
    """Adapter for an already-fitted model exposing ``predict(X)``."""
    model: Any
    features: Sequence[str]
    as_numpy: bool = True
    floor: float | None = None

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        X = df.select(list(self.features))
        X_in = X.to_numpy().astype(np.float64) if self.as_numpy else X
        pred = np.asarray(self.model.predict(X_in), dtype=np.float64).reshape(-1)
        return _positive_vector(pred, df.height, 'base prediction', self.floor)

@dataclass
class PredictionColumnBase:
    """Adapter when a frozen severity prediction already exists as a column."""
    column: str
    floor: float | None = None

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        if self.column not in df.columns:
            raise KeyError(f'Base prediction column {self.column!r} is absent from this frame ({df.width} columns).')
        pred = df[self.column].to_numpy().astype(np.float64)
        return _positive_vector(pred, df.height, self.column, self.floor)

class BaseDwellLift(ABC):
    """Contract for a residual-development strategy.

    A custom lift method may use any statistical model internally.  The
    composer only requires it to (1) fit on the closed ITD panel, (2) expose
    its resolved support through ``d_max``, and (3) return a lift grid indexed
    by remaining dwell.

    Implementations should keep all method-specific tuning arguments in their
    own constructor rather than adding them to ``fit_survival_integrated``.
    """
    d_max: int | None
    cluster_col: str
    group_col: str | None

    @abstractmethod
    def fit(self, closed_itd: pl.DataFrame, target_col: str, base_pred: np.ndarray) -> 'BaseDwellLift':
        ...

    @abstractmethod
    def lift_grid(self, w: np.ndarray, group_values: np.ndarray | None=None) -> np.ndarray:
        ...

    @abstractmethod
    def draw(self, rng: np.random.Generator) -> 'BaseDwellLift':
        ...

    @abstractmethod
    def spawn_for_refit(self, *, d_max: int | None=None, suppress_diagnostics: bool=False) -> 'BaseDwellLift':
        """Fresh, unfitted strategy with the same configuration."""
        ...

class BaseClosureHazard(ABC):
    """Contract for a first-closure strategy used by the composer.

    Custom hazards may use any link, baseline or cohort construction as long
    as they provide a scoring context and a next-period closure probability.
    ``set_d_max`` is called after the lift resolves its support, which allows a
    hazard to be configured before an automatic lift support is known.
    """
    d_max: int | None
    cluster_col: str
    use_log_base: bool

    @abstractmethod
    def set_d_max(self, d_max: int) -> None:
        ...

    @abstractmethod
    def fit(self, full_risk_panel: pl.DataFrame, base_pred: np.ndarray | None=None) -> 'BaseClosureHazard':
        ...

    @abstractmethod
    def scoring_context(self, df: pl.DataFrame, base_pred: np.ndarray | None=None) -> dict[str, np.ndarray]:
        ...

    @abstractmethod
    def hazard_from_context(self, context: dict[str, np.ndarray], k: np.ndarray | int) -> np.ndarray:
        ...

    @abstractmethod
    def flat_dwell_threshold(self, context: dict[str, np.ndarray]) -> np.ndarray:
        ...

    @abstractmethod
    def draw(self, rng: np.random.Generator) -> 'BaseClosureHazard':
        ...

    @abstractmethod
    def spawn_for_refit(self, *, d_max: int | None=None, suppress_diagnostics: bool=False) -> 'BaseClosureHazard':
        ...

@dataclass(frozen=True)
class PeriodColumns:
    """User-provided integer period axes.

    ``age`` and ``report_period`` must use the same period grain. Examples:

    monthly      age=months since report; report_period=ordered month index
    periodly    age=periods since report; report_period=ordered period index
    semiannual   age=half-years since report; report_period=ordered half-year index

    ``closure_age`` is optional and is used only by DwellLift when available.
    """
    age: str = 'claim_age'
    report_period: str = 'report_period'
    closure_age: str | None = 'first_closure_age'
    status: str = 'claim_status'
    closed_status: str = 'F'

def _as_integer_period(frame: pl.DataFrame, col: str, *, name: str) -> np.ndarray:
    if col not in frame.columns:
        raise KeyError(f'Required {name} column {col!r} is absent.')
    arr = frame[col].to_numpy()
    if np.any(pl.Series(arr).is_null().to_numpy()):
        raise ValueError(f'{name} column {col!r} contains null values.')
    out = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f'{name} column {col!r} contains non-finite values.')
    rounded = np.rint(out)
    if not np.allclose(out, rounded):
        raise ValueError(f'{name} column {col!r} must contain integer period indices.')
    return rounded.astype(np.int64)

def _period_expr(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Int64)

def _clone_shell(obj: Any) -> Any:
    """Shallow same-class clone with an independent attribute dictionary."""
    out = copy.copy(obj)
    out.__dict__ = dict(obj.__dict__)
    return out

class QuadraticDwellLift(BaseDwellLift):
    """Residual severity development on top of a frozen base.

    Model::

        log E[Y | base, r, w] = log(base) + delta + f(r, w)

    ``log(base)`` is a fixed offset. The lift is therefore relative to the
    development mixture already embedded in the base and is not constrained to
    equal 1 at r=1.
    """
    BASIS_NAMES = ('dw_lr', 'dw_lr2', 'dw_lr_xlw', 'dw_lr2_xlw')

    def __init__(self, *, var_power: float, periods: PeriodColumns=PeriodColumns(), d_max: int | str=18, alpha: float=1e-08, center_basis: bool=True, weighting: str='snapshot', slope_tolerance: float=0.1, cluster_col: str=CLAIM_ID, require_closure_col: bool=False, group_col: str | None=None, group_penalty: float=0.0, group_missing_label: str='__MISSING__', max_group_levels: int=100, target_period_min: int | None=None, auto_min_claims_per_dwell: int=100, auto_max_dwell_cap: int=40, historical_tail_weight: float=0.25, historical_full_support_claims: int=100, frontier_min_claims: int | None=None) -> None:
        if weighting not in ('snapshot', 'claim'):
            raise ValueError("weighting must be 'snapshot' or 'claim'.")
        if d_max != 'auto' and (not isinstance(d_max, (int, np.integer)) or int(d_max) < 2):
            raise ValueError("d_max must be an integer >=2 or 'auto'.")
        if auto_min_claims_per_dwell < 1:
            raise ValueError('auto_min_claims_per_dwell must be >=1.')
        if auto_max_dwell_cap < 2:
            raise ValueError('auto_max_dwell_cap must be >=2.')
        if not 0.0 <= historical_tail_weight <= 1.0:
            raise ValueError('historical_tail_weight must lie in [0, 1].')
        if historical_full_support_claims < 1:
            raise ValueError('historical_full_support_claims must be >=1.')
        if group_penalty < 0:
            raise ValueError('group_penalty must be non-negative.')
        self.var_power = float(var_power)
        self.periods = periods
        self.d_max_requested = d_max
        self.d_max: int | None = None if d_max == 'auto' else int(d_max)
        self.alpha = float(alpha)
        self.center_basis = bool(center_basis)
        self.weighting = weighting
        self.slope_tolerance = float(slope_tolerance)
        self.cluster_col = cluster_col
        self.require_closure_col = bool(require_closure_col)
        self.group_col = group_col
        self.group_penalty = float(group_penalty)
        self.group_missing_label = str(group_missing_label)
        self.max_group_levels = int(max_group_levels)
        self.target_period_min = None if target_period_min is None else int(target_period_min)
        self.auto_min_claims_per_dwell = int(auto_min_claims_per_dwell)
        self.auto_max_dwell_cap = int(auto_max_dwell_cap)
        self.historical_tail_weight = float(historical_tail_weight)
        self.historical_full_support_claims = int(historical_full_support_claims)
        self.frontier_min_claims = int(frontier_min_claims) if frontier_min_claims is not None else self.auto_min_claims_per_dwell
        self.intercept_: float | None = None
        self.coef_: np.ndarray | None = None
        self.cov_: np.ndarray | None = None
        self.basis_mean_: np.ndarray | None = None
        self.n_train_: int | None = None
        self.n_claims_: int | None = None
        self.n_inferred_closure_claims_: int | None = None
        self.support_w_max_: int | None = None
        self.support_r_max_: int | None = None
        self.support_w_counts_: np.ndarray | None = None
        self.support_r_counts_: np.ndarray | None = None
        self.historical_rows_: int | None = None
        self.target_rows_: int | None = None
        self.effective_historical_weight_: float | None = None
        self.support_table_: pl.DataFrame | None = None
        self.support_frontier_: np.ndarray | None = None
        self.terminal_historical_weight_share_: float | None = None
        self.mixture_mean_lift_: float | None = None
        self.log_base_slope_: float | None = None
        self.log_base_slope_se_: float | None = None
        self.training_mean_log_base_: float | None = None
        self.raw_total_ratio_base_: float | None = None
        self.raw_total_ratio_fitted_: float | None = None
        self.weighted_total_ratio_base_: float | None = None
        self.weighted_total_ratio_fitted_: float | None = None
        self.group_levels_: np.ndarray | None = None
        self.group_counts_: np.ndarray | None = None
        self.group_claim_counts_: np.ndarray | None = None
        self.group_Q_: np.ndarray | None = None
        self.group_gamma_: np.ndarray | None = None
        self.group_effect_grid_: np.ndarray | None = None

    @staticmethod
    def _raw_basis(r: np.ndarray, w: np.ndarray) -> np.ndarray:
        r, w = np.broadcast_arrays(np.asarray(r, dtype=np.float64), np.asarray(w, dtype=np.float64))
        lr = np.log(np.clip(r, 1.0, None))
        lw = np.log(np.clip(w, 1.0, None))
        return np.column_stack([lr.ravel(), (lr ** 2).ravel(), (lr * lw).ravel(), (lr ** 2 * lw).ravel()])

    def _design(self, r: np.ndarray, w: np.ndarray) -> np.ndarray:
        if self.basis_mean_ is None:
            raise RuntimeError('DwellLift is not fitted.')
        Z = self._raw_basis(r, w)
        return Z - self.basis_mean_ if self.center_basis else Z

    def _claim_level_closure_dwell(self, train: pl.DataFrame) -> pl.DataFrame:
        inferred = train.group_by(CLAIM_ID).agg((pl.col('_w').max() + 1).alias('_D_inferred'), pl.len().alias('_n_rows'))
        closure_col = self.periods.closure_age
        have_closure = closure_col is not None and closure_col in train.columns
        if getattr(self, 'require_closure_col', False) and (not have_closure):
            raise KeyError(f'Required closure-age column {closure_col!r} is absent.')
        if not have_closure:
            self.n_inferred_closure_claims_ = int(inferred.height)
            return inferred.select(CLAIM_ID, pl.col('_D_inferred').alias('_D'), '_n_rows')
        closure = train.group_by(CLAIM_ID).agg(pl.col(closure_col).drop_nulls().n_unique().alias('_n_closure_ages'), pl.col(closure_col).drop_nulls().first().alias('_D'))
        bad0 = closure.filter(pl.col('_n_closure_ages') == 0)
        badm = closure.filter(pl.col('_n_closure_ages') > 1)
        if bad0.height or badm.height:
            raise ValueError(f'Closed ITD closure-age validation failed: {bad0.height:,} claims have no non-null {closure_col!r}; {badm.height:,} have multiple distinct values.')
        self.n_inferred_closure_claims_ = 0
        return inferred.join(closure.select([CLAIM_ID, '_D']), on=CLAIM_ID, how='inner').select([CLAIM_ID, '_D', '_n_rows'])

    def _resolve_auto_support(self, train: pl.DataFrame) -> None:
        if self.d_max is not None:
            self.support_w_max_ = int(self.d_max)
            self.support_r_max_ = int(self.d_max)
            return
        target = train
        if self.target_period_min is not None:
            target = target.filter(pl.col('_report_period') >= self.target_period_min)
        if target.height == 0:
            raise ValueError("d_max='auto' has no target-period closed ITD rows.")
        w = target['_w'].to_numpy().astype(np.int64)
        r = target['_r_raw'].to_numpy().astype(np.int64)
        ids = target[self.cluster_col].to_numpy()
        w_max, w_counts = _contiguous_supported_max(w, ids, min_claims=self.auto_min_claims_per_dwell, cap=self.auto_max_dwell_cap)
        r_max, r_counts = _contiguous_supported_max(r, ids, min_claims=self.auto_min_claims_per_dwell, cap=self.auto_max_dwell_cap)
        resolved = min(w_max, r_max, self.auto_max_dwell_cap)
        if resolved < 2:
            raise ValueError(f'Automatic lift support could not establish at least two contiguous periods with >= {self.auto_min_claims_per_dwell:,} unique target claims.')
        self.d_max = int(resolved)
        self.support_w_max_ = int(w_max)
        self.support_r_max_ = int(r_max)
        self.support_w_counts_ = w_counts
        self.support_r_counts_ = r_counts

    def _apply_historical_borrowing(self, train: pl.DataFrame) -> pl.DataFrame:
        if self.d_max is None:
            raise RuntimeError('Dwell support has not been resolved.')
        if self.target_period_min is None:
            self.target_rows_ = int(train.height)
            self.historical_rows_ = 0
            self.effective_historical_weight_ = 0.0
            self.support_table_ = None
            self.terminal_historical_weight_share_ = 0.0
            return train.with_columns(pl.lit(True).alias('_is_target'), pl.lit(1.0).alias('_history_weight'))
        d = int(self.d_max)
        train = train.with_columns(((pl.col('_w_clip').cast(pl.Int64) - 1) * d + (pl.col('_r').cast(pl.Int64) - 1)).alias('_support_cell'), (pl.col('_report_period') >= self.target_period_min).alias('_is_target'))
        target = train.filter(pl.col('_is_target'))
        if target.height == 0:
            raise ValueError(f'No DwellLift rows satisfy target_period_min={self.target_period_min}.')
        support = target.filter((pl.col('_w') <= d) & (pl.col('_r_raw') <= d)).group_by(['_support_cell', '_w_clip', '_r']).agg(pl.col(self.cluster_col).n_unique().alias('target_claims'))
        train = train.join(support.select(['_support_cell', 'target_claims']), on='_support_cell', how='left').with_columns(pl.col('target_claims').fill_null(0))
        full = float(self.historical_full_support_claims)
        hist_factor = self.historical_tail_weight * (1.0 - pl.col('target_claims').cast(pl.Float64) / full).clip(lower_bound=0.0, upper_bound=1.0)
        train = train.with_columns(pl.when(pl.col('_is_target')).then(pl.lit(1.0)).otherwise(hist_factor).alias('_history_weight'))
        self.target_rows_ = int(target.height)
        self.historical_rows_ = int(train.height - target.height)
        self.effective_historical_weight_ = float(train.filter(~pl.col('_is_target'))['_history_weight'].mean()) if self.historical_rows_ else 0.0
        self.support_table_ = train.group_by(['_w_clip', '_r']).agg(pl.col('target_claims').max().alias('target_claims_used'), pl.col(self.cluster_col).filter(pl.col('_is_target')).n_unique().alias('target_claims'), pl.col(self.cluster_col).filter(~pl.col('_is_target')).n_unique().alias('historical_claims'), pl.col('_history_weight').filter(~pl.col('_is_target')).mean().fill_null(0.0).alias('mean_historical_weight')).sort(['_w_clip', '_r'])
        terminal = train.filter(pl.col('_r') == d)
        if terminal.height:
            wt = terminal['_history_weight'].to_numpy().astype(float)
            is_hist = ~terminal['_is_target'].to_numpy().astype(bool)
            self.terminal_historical_weight_share_ = float(wt[is_hist].sum() / max(wt.sum(), 1e-12))
        else:
            self.terminal_historical_weight_share_ = 0.0
        return train

    def _training_weights(self, train: pl.DataFrame) -> np.ndarray:
        if self.weighting == 'claim':
            sw = 1.0 / train['_n_rows'].to_numpy().astype(np.float64)
            sw /= sw.mean()
        else:
            sw = np.ones(train.height, dtype=np.float64)
        if '_history_weight' in train.columns:
            sw = sw * train['_history_weight'].to_numpy().astype(np.float64)
        if not np.all(np.isfinite(sw)) or np.any(sw < 0) or float(sw.sum()) <= 0:
            raise ValueError('DwellLift training weights are invalid or sum to zero.')
        return sw

    def _prepare(self, closed_itd: pl.DataFrame, base: np.ndarray) -> pl.DataFrame:
        p = self.periods
        train = closed_itd.with_columns(pl.Series('_base_pred', base), _period_expr(p.age).alias('_w'), _period_expr(p.report_period).alias('_report_period'))
        bad_age = train.filter(pl.col('_w') < 1)
        if bad_age.height:
            raise ValueError(f'{bad_age.height:,} closed ITD rows have {p.age!r} < 1. expects the first open snapshot to have age 1.')
        closure = self._claim_level_closure_dwell(train)
        train = train.join(closure, on=CLAIM_ID, how='inner').with_columns((pl.col('_D') - pl.col('_w')).alias('_r_raw'))
        bad = train.filter(pl.col('_D') <= pl.col('_w'))
        if bad.height:
            raise ValueError(f'{bad.height:,} closed ITD rows have closure age <= current age; DwellLift expects pre-first-closure open snapshots only.')
        self._resolve_auto_support(train)
        d = int(self.d_max)
        train = train.with_columns(pl.col('_r_raw').clip(lower_bound=1, upper_bound=d).cast(pl.Float64).alias('_r'), pl.col('_w').clip(lower_bound=1, upper_bound=d).cast(pl.Float64).alias('_w_clip'))
        return self._apply_historical_borrowing(train)

    def _setup_group_effect(self, train: pl.DataFrame, row_weights: np.ndarray) -> np.ndarray:
        """Set the weighted-mean-zero group basis and return row design."""
        if self.group_col is None:
            self.group_levels_ = np.array([], dtype=str)
            self.group_counts_ = np.array([], dtype=np.float64)
            self.group_claim_counts_ = np.array([], dtype=np.float64)
            self.group_Q_ = np.zeros((0, 0), dtype=np.float64)
            self.group_gamma_ = np.array([], dtype=np.float64)
            self.group_effect_grid_ = np.array([], dtype=np.float64)
            return np.empty((train.height, 0), dtype=np.float64)
        values = _group_values(train, self.group_col, self.group_missing_label)
        levels, idx, Q, counts = _setup_group_basis(values, max_levels=self.max_group_levels, row_weights=row_weights)
        self.group_levels_ = levels
        self.group_counts_ = counts
        self.group_Q_ = Q
        pairs = train.select([self.cluster_col, self.group_col]).with_columns(pl.col(self.group_col).cast(pl.String).fill_null(self.group_missing_label).alias('_g'))
        count_map = {str(r[0]): float(r[1]) for r in pairs.group_by('_g').agg(pl.col(self.cluster_col).n_unique().alias('_n')).select(['_g', '_n']).iter_rows()}
        self.group_claim_counts_ = np.array([count_map.get(str(g), 0.0) for g in levels], dtype=np.float64)
        return Q[idx] if Q.shape[1] else np.empty((train.height, 0), dtype=np.float64)

    def group_effect_for_values(self, values: np.ndarray) -> np.ndarray:
        if self.group_col is None:
            return np.zeros(len(np.asarray(values).reshape(-1)), dtype=np.float64)
        return _group_effect_lookup(values, self.group_levels_, self.group_effect_grid_)

    def group_effect_for_frame(self, df: pl.DataFrame) -> np.ndarray:
        if self.group_col is None:
            return np.zeros(df.height, dtype=np.float64)
        values = _group_values(df, self.group_col, self.group_missing_label)
        return self.group_effect_for_values(values)

    def fit(self, closed_itd: pl.DataFrame, target_col: str, base_pred: np.ndarray) -> 'DwellLift':
        base = _positive_vector(base_pred, closed_itd.height, 'base_pred')
        train = self._prepare(closed_itd, base)
        if '_history_weight' in train.columns:
            train = train.filter(pl.col('_history_weight') > 0)
        if train.height == 0:
            raise ValueError('DwellLift has no positive-weight training rows.')
        r = train['_r'].to_numpy().astype(np.float64)
        w = train['_w_clip'].to_numpy().astype(np.float64)
        y = train[target_col].to_numpy().astype(np.float64)
        base = train['_base_pred'].to_numpy().astype(np.float64)
        if not np.all(np.isfinite(y)) or np.any(y < 0.0):
            raise ValueError('Severity target must be finite and non-negative.')
        sw = self._training_weights(train)
        Z_raw = self._raw_basis(r, w)
        self.basis_mean_ = np.average(Z_raw, axis=0, weights=sw) if self.center_basis else np.zeros(Z_raw.shape[1], dtype=np.float64)
        Z = Z_raw - self.basis_mean_
        G = self._setup_group_effect(train, sw)
        X = np.column_stack([Z, G]) if G.shape[1] else Z
        offset = np.log(base)
        family = TweedieDistribution(self.var_power)
        if G.shape[1]:
            p2 = np.concatenate([np.full(Z.shape[1], self.alpha, dtype=np.float64), np.full(G.shape[1], self.group_penalty / sw.sum(), dtype=np.float64)])
            model = GeneralizedLinearRegressor(family=family, link='log', alpha=1.0, P2=p2, fit_intercept=True)
        else:
            model = GeneralizedLinearRegressor(family=family, link='log', alpha=self.alpha, fit_intercept=True)
        model.fit(X, y, offset=offset, sample_weight=sw)
        self.intercept_ = float(model.intercept_)
        coef_all = np.asarray(model.coef_, dtype=np.float64)
        self.coef_ = coef_all[:Z.shape[1]]
        if G.shape[1]:
            self.group_gamma_ = coef_all[Z.shape[1]:]
            self.group_effect_grid_ = self.group_Q_ @ self.group_gamma_
        else:
            self.group_gamma_ = np.array([], dtype=np.float64)
            self.group_effect_grid_ = np.array([], dtype=np.float64)
        self.n_train_ = int(train.height)
        self.training_mean_log_base_ = float(np.average(offset, weights=sw))
        group_lp = G @ self.group_gamma_ if G.shape[1] else 0.0
        mu = np.exp(np.clip(offset + self.intercept_ + Z @ self.coef_ + group_lp, -30.0, 30.0))
        self.raw_total_ratio_base_ = float(y.sum() / base.sum())
        self.raw_total_ratio_fitted_ = float(y.sum() / mu.sum())
        self.weighted_total_ratio_base_ = float(np.sum(sw * y) / np.sum(sw * base))
        self.weighted_total_ratio_fitted_ = float(np.sum(sw * y) / np.sum(sw * mu))
        lift_train = np.exp(np.clip(self.intercept_ + Z @ self.coef_ + group_lp, -30.0, 30.0))
        self.mixture_mean_lift_ = float(np.average(lift_train, weights=sw))
        codes = _cluster_codes(train[self.cluster_col].to_numpy())
        self.n_claims_ = int(codes.max()) + 1
        Xd = np.column_stack([np.ones(len(y)), Z, G])
        p = self.var_power
        penalty = np.zeros((Xd.shape[1], Xd.shape[1]), dtype=np.float64)
        if Z.shape[1]:
            penalty[1:1 + Z.shape[1], 1:1 + Z.shape[1]] = self.alpha * sw.sum() * np.eye(Z.shape[1])
        if G.shape[1]:
            gs = 1 + Z.shape[1]
            penalty[gs:, gs:] = self.group_penalty * np.eye(G.shape[1])
        self.cov_ = _clustered_cov(Xd, weights=sw * np.power(mu, 2.0 - p), scores=sw * (y - mu) * np.power(mu, 1.0 - p), codes=codes, penalty_hessian=penalty)
        self._fit_slope_diagnostic(Z, G, y, offset, sw, codes, family)
        return self

    def _fit_slope_diagnostic(self, Z: np.ndarray, G: np.ndarray, y: np.ndarray, offset: np.ndarray, sw: np.ndarray, codes: np.ndarray, family: TweedieDistribution) -> None:
        lb = offset - np.average(offset, weights=sw)
        Xf = np.column_stack([lb, Z, G])
        if G.shape[1]:
            p2 = np.concatenate([np.full(1 + Z.shape[1], self.alpha, dtype=np.float64), np.full(G.shape[1], self.group_penalty / sw.sum(), dtype=np.float64)])
            model = GeneralizedLinearRegressor(family=family, link='log', alpha=1.0, P2=p2, fit_intercept=True)
        else:
            model = GeneralizedLinearRegressor(family=family, link='log', alpha=self.alpha, fit_intercept=True)
        model.fit(Xf, y, sample_weight=sw)
        coef = np.asarray(model.coef_, dtype=np.float64)
        slope = float(coef[0])
        mu = np.exp(np.clip(model.intercept_ + Xf @ coef, -30.0, 30.0))
        p = self.var_power
        Xcov = np.column_stack([np.ones(len(y)), Xf])
        penalty = np.zeros((Xcov.shape[1], Xcov.shape[1]), dtype=np.float64)
        nongroup_end = 2 + Z.shape[1]
        penalty[1:nongroup_end, 1:nongroup_end] = self.alpha * sw.sum() * np.eye(nongroup_end - 1)
        if G.shape[1]:
            penalty[nongroup_end:, nongroup_end:] = self.group_penalty * np.eye(G.shape[1])
        cov = _clustered_cov(Xcov, weights=sw * np.power(mu, 2.0 - p), scores=sw * (y - mu) * np.power(mu, 1.0 - p), codes=codes, penalty_hessian=penalty)
        se = float(np.sqrt(max(cov[1, 1], 0.0)))
        self.log_base_slope_ = slope
        self.log_base_slope_se_ = se
        lo, hi = (slope - 1.96 * se, slope + 1.96 * se)
        if abs(slope - 1.0) > self.slope_tolerance and (not lo <= 1.0 <= hi):
            warnings.warn(f'Base slope on the closed ITD panel is {slope:.3f} (95% CI {lo:.3f}-{hi:.3f}), materially and credibly different from 1. The fixed log(base) offset assumes proportionality; base-model slope error can therefore leak into f(r, w).', RuntimeWarning, stacklevel=3)

    def log_lift(self, r: np.ndarray | float, w: np.ndarray | float) -> np.ndarray:
        if self.intercept_ is None or self.coef_ is None:
            raise RuntimeError('DwellLift is not fitted.')
        r_arr, w_arr = np.broadcast_arrays(np.asarray(r, dtype=np.float64), np.asarray(w, dtype=np.float64))
        shape = r_arr.shape
        Z = self._design(np.clip(r_arr, 1.0, float(self.d_max)), np.clip(w_arr, 1.0, float(self.d_max)))
        return (self.intercept_ + Z @ self.coef_).reshape(shape)

    def lift(self, r: np.ndarray | float, w: np.ndarray | float) -> np.ndarray:
        return np.exp(np.clip(self.log_lift(r, w), -30.0, 30.0))

    def shape_lift(self, r: np.ndarray | float, w: np.ndarray | float) -> np.ndarray:
        if self.mixture_mean_lift_ is None:
            raise RuntimeError('DwellLift is not fitted.')
        return self.lift(r, w) / self.mixture_mean_lift_

    def lift_grid(self, w: np.ndarray, group_values: np.ndarray | None=None) -> np.ndarray:
        """Return (n, d_max+1), optionally including current group effect."""
        w = np.asarray(w, dtype=np.float64).reshape(-1)
        r_grid = np.arange(0, self.d_max + 1, dtype=np.float64)
        R = np.broadcast_to(r_grid, (len(w), len(r_grid)))
        W = np.repeat(w[:, None], len(r_grid), axis=1)
        grid = self.lift(R, W)
        if self.group_col is not None:
            if group_values is None:
                raise ValueError(f'group_values are required because DwellLift was fit with group_col={self.group_col!r}.')
            ge = self.group_effect_for_values(np.asarray(group_values).astype(str))
            if len(ge) != len(w):
                raise ValueError('group_values length does not match w.')
            grid = grid * np.exp(np.clip(ge, -30.0, 30.0))[:, None]
        return grid

    @property
    def params_(self) -> np.ndarray:
        if self.intercept_ is None or self.coef_ is None:
            raise RuntimeError('DwellLift is not fitted.')
        parts = [[self.intercept_], self.coef_]
        if self.group_gamma_ is not None and len(self.group_gamma_):
            parts.append(self.group_gamma_)
        return np.concatenate(parts)

    def draw(self, rng: np.random.Generator) -> 'QuadraticDwellLift':
        if self.cov_ is None:
            raise RuntimeError('DwellLift is not fitted.')
        theta = _mvn_draw(self.params_, self.cov_, rng)
        out = _clone_shell(self)
        out.intercept_ = float(theta[0])
        p = len(self.coef_)
        out.coef_ = np.asarray(theta[1:1 + p], dtype=np.float64)
        if self.group_gamma_ is not None and len(self.group_gamma_):
            out.group_gamma_ = np.asarray(theta[1 + p:], dtype=np.float64)
            out.group_effect_grid_ = out.group_Q_ @ out.group_gamma_
        return out

    def _config(self) -> dict[str, Any]:
        """Constructor kwargs that reproduce this configuration."""
        return dict(var_power=self.var_power, periods=self.periods, target_period_min=self.target_period_min, frontier_min_claims=self.frontier_min_claims, d_max=self.d_max_requested, alpha=self.alpha, center_basis=self.center_basis, weighting=self.weighting, slope_tolerance=self.slope_tolerance, cluster_col=self.cluster_col, require_closure_col=self.require_closure_col, group_col=self.group_col, group_penalty=self.group_penalty, group_missing_label=self.group_missing_label, max_group_levels=self.max_group_levels, auto_min_claims_per_dwell=self.auto_min_claims_per_dwell, auto_max_dwell_cap=self.auto_max_dwell_cap, historical_tail_weight=self.historical_tail_weight, historical_full_support_claims=self.historical_full_support_claims)

    def spawn_for_refit(self, *, d_max: int | None=None, suppress_diagnostics: bool=False) -> 'QuadraticDwellLift':
        """Unfitted clone of the same type with pinned support.

        Constructing by ``type(self)`` rather than by class name is load-bearing:
        a bootstrap replicate must refit the same model the point fit used,
        including any subclass surface, and an ``isinstance`` check against the
        subclass must hold on the clone.
        """
        cfg = self._config()
        cfg["d_max"] = int(d_max if d_max is not None else self.d_max)
        if suppress_diagnostics:
            cfg["slope_tolerance"] = np.inf
        return type(self)(**cfg)

    def summary(self) -> dict[str, Any]:
        if self.intercept_ is None:
            raise RuntimeError('DwellLift is not fitted.')
        slope = self.log_base_slope_ if self.log_base_slope_ is not None else np.nan
        se = self.log_base_slope_se_ if self.log_base_slope_se_ is not None else np.nan
        return {'lift_mode': 'quadratic', 'n_rows': float(self.n_train_ or 0), 'n_claims': float(self.n_claims_ or 0), 'claims_using_inferred_closure_dwell': float(self.n_inferred_closure_claims_ or 0), 'lift_at_mean_basis': float(np.exp(self.intercept_)), 'mixture_mean_lift': float(self.mixture_mean_lift_ if self.mixture_mean_lift_ is not None else np.nan), 'log_base_slope': float(slope), 'log_base_slope_se': float(se), 'log_base_slope_lo': float(slope - 1.96 * se), 'log_base_slope_hi': float(slope + 1.96 * se), 'raw_total_ratio_base': float(self.raw_total_ratio_base_ if self.raw_total_ratio_base_ is not None else np.nan), 'raw_total_ratio_fitted': float(self.raw_total_ratio_fitted_ if self.raw_total_ratio_fitted_ is not None else np.nan), 'weighted_total_ratio_base': float(self.weighted_total_ratio_base_ if self.weighted_total_ratio_base_ is not None else np.nan), 'weighted_total_ratio_fitted': float(self.weighted_total_ratio_fitted_ if self.weighted_total_ratio_fitted_ is not None else np.nan), 'd_max_requested': self.d_max_requested, 'd_max_resolved': float(self.d_max if self.d_max is not None else np.nan), 'age_col': self.periods.age, 'report_period_col': self.periods.report_period, 'target_period_min': self.target_period_min, 'target_rows': float(self.target_rows_ or 0), 'historical_rows': float(self.historical_rows_ or 0), 'historical_tail_weight': float(self.historical_tail_weight), 'mean_effective_historical_weight': float(self.effective_historical_weight_ if self.effective_historical_weight_ is not None else 0.0), 'terminal_historical_weight_share': float(self.terminal_historical_weight_share_ if self.terminal_historical_weight_share_ is not None else 0.0), 'group_col': self.group_col, 'group_penalty': float(self.group_penalty), 'n_group_levels': float(len(self.group_levels_) if self.group_levels_ is not None else 0), 'max_abs_group_log_lift': float(np.max(np.abs(self.group_effect_grid_)) if self.group_effect_grid_ is not None and len(self.group_effect_grid_) else 0.0)}

    def support_table(self) -> pl.DataFrame:
        """Target/historical support by fitted (elapsed, remaining) dwell cell."""
        if self.support_table_ is None:
            return pl.DataFrame({'support_mode': ['all_years']})
        return self.support_table_.clone()

    def group_effect_table(self) -> pl.DataFrame:
        """Group fixed effects on log residual severity.

        With the default ``group_penalty=0`` these are unpenalized fixed
        effects under the weighted-mean-zero identification constraint.
        """
        if self.group_col is None:
            return pl.DataFrame({'group_mode': ['none']})
        if self.group_levels_ is None or self.group_effect_grid_ is None:
            raise RuntimeError('DwellLift is not fitted.')
        return pl.DataFrame({'group': self.group_levels_, 'training_rows': self.group_counts_, 'training_claims': self.group_claim_counts_, 'log_lift_effect': self.group_effect_grid_, 'lift_multiplier': np.exp(self.group_effect_grid_)}).sort('training_rows', descending=True)

class RW2DwellLift(QuadraticDwellLift):
    """RW2-smoothed residual development surface on the discrete dwell grid.

    Instead of the four-coefficient quadratic, estimate one latent log-lift
    value for every (elapsed dwell w, remaining dwell r) cell and penalize
    second differences along both axes:

        lambda_r * ||Delta_r^2 f||^2
      + lambda_w * ||Delta_w^2 f||^2.

    The surface is represented in a weighted-mean-zero basis so the intercept
    remains the overall residual level. No hard monotonicity is imposed.
    Beyond fitted support both r and w are clamped, preserving the composer's
    flat-tail contract.
    """

    def __init__(self, *args: Any, rw2_lambda_r: float=10.0, rw2_lambda_w: float=10.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if rw2_lambda_r < 0 or rw2_lambda_w < 0:
            raise ValueError('RW2 smoothing penalties must be non-negative.')
        self.rw2_lambda_r = float(rw2_lambda_r)
        self.rw2_lambda_w = float(rw2_lambda_w)
        self.rw2_Q_: np.ndarray | None = None
        self.rw2_gamma_: np.ndarray | None = None
        self.rw2_surface_: np.ndarray | None = None
        self.rw2_penalty_gamma_: np.ndarray | None = None
        self.rw2_cell_weight_: np.ndarray | None = None
        self.optimizer_success_: bool | None = None

    def _rw2_setup(self, r: np.ndarray, w: np.ndarray, sw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.d_max is None:
            raise RuntimeError('Dwell support has not been resolved.')
        d = int(self.d_max)
        rr = np.asarray(r, dtype=np.int64) - 1
        ww = np.asarray(w, dtype=np.int64) - 1
        cell = ww * d + rr
        n_cells = d * d
        cell_weight = np.bincount(cell, weights=sw, minlength=n_cells).astype(np.float64)
        if cell_weight.sum() <= 0:
            raise ValueError('RW2 surface has zero effective fitting weight.')
        constraint = cell_weight / cell_weight.sum()
        Q = null_space(constraint[None, :])
        D = _rw2_difference_matrix(d)
        Kr = np.kron(np.eye(d), D.T @ D)
        Kw = np.kron(D.T @ D, np.eye(d))
        K = self.rw2_lambda_r * Kr + self.rw2_lambda_w * Kw
        Pgamma = Q.T @ K @ Q
        if Pgamma.shape[0]:
            Pgamma = Pgamma + self.alpha * np.eye(Pgamma.shape[0])
        self.rw2_Q_ = Q
        self.rw2_penalty_gamma_ = Pgamma
        self.rw2_cell_weight_ = cell_weight
        return (cell, Q[cell])

    def _rw2_full_penalty(self, G: np.ndarray, sw: np.ndarray) -> np.ndarray:
        if self.rw2_penalty_gamma_ is None:
            raise RuntimeError('RW2 penalty is unavailable.')
        m = self.rw2_penalty_gamma_.shape[0]
        g = G.shape[1]
        P2 = np.zeros((m + g, m + g), dtype=np.float64)
        if m:
            P2[:m, :m] = self.rw2_penalty_gamma_
        if g:
            P2[m:, m:] = self.group_penalty / max(float(sw.sum()), 1.0) * np.eye(g)
        return P2

    def _fit_rw2_core(self, closed_itd: pl.DataFrame, target_col: str, base_pred: np.ndarray) -> 'RW2DwellLift':
        base = _positive_vector(base_pred, closed_itd.height, 'base_pred')
        train = self._prepare(closed_itd, base)
        if '_history_weight' in train.columns:
            train = train.filter(pl.col('_history_weight') > 0)
        if train.height == 0:
            raise ValueError('DwellLift has no positive-weight training rows.')
        r = train['_r'].to_numpy().astype(np.int64)
        w = train['_w_clip'].to_numpy().astype(np.int64)
        y = train[target_col].to_numpy().astype(np.float64)
        base = train['_base_pred'].to_numpy().astype(np.float64)
        if not np.all(np.isfinite(y)) or np.any(y < 0.0):
            raise ValueError('Severity target must be finite and non-negative.')
        sw = self._training_weights(train)
        _, S = self._rw2_setup(r, w, sw)
        G = self._setup_group_effect(train, sw)
        X = np.column_stack([S, G]) if G.shape[1] else S
        P2 = self._rw2_full_penalty(G, sw)
        offset = np.log(base)
        family = TweedieDistribution(self.var_power)
        model = GeneralizedLinearRegressor(family=family, link='log', alpha=1.0, P2=P2, fit_intercept=True)
        model.fit(X, y, offset=offset, sample_weight=sw)
        self.intercept_ = float(model.intercept_)
        coef = np.asarray(model.coef_, dtype=np.float64)
        m = S.shape[1]
        self.rw2_gamma_ = coef[:m]
        self.rw2_surface_ = self.rw2_Q_ @ self.rw2_gamma_
        self.coef_ = np.array([], dtype=np.float64)
        self.basis_mean_ = np.array([], dtype=np.float64)
        if G.shape[1]:
            self.group_gamma_ = coef[m:]
            self.group_effect_grid_ = self.group_Q_ @ self.group_gamma_
        else:
            self.group_gamma_ = np.array([], dtype=np.float64)
            self.group_effect_grid_ = np.array([], dtype=np.float64)
        self.n_train_ = int(train.height)
        self.training_mean_log_base_ = float(np.average(offset, weights=sw))
        group_lp = G @ self.group_gamma_ if G.shape[1] else 0.0
        surface_lp = S @ self.rw2_gamma_
        mu = np.exp(np.clip(offset + self.intercept_ + surface_lp + group_lp, -30.0, 30.0))
        self.raw_total_ratio_base_ = float(y.sum() / base.sum())
        self.raw_total_ratio_fitted_ = float(y.sum() / mu.sum())
        self.weighted_total_ratio_base_ = float(np.sum(sw * y) / np.sum(sw * base))
        self.weighted_total_ratio_fitted_ = float(np.sum(sw * y) / np.sum(sw * mu))
        lift_train = np.exp(np.clip(self.intercept_ + surface_lp + group_lp, -30.0, 30.0))
        self.mixture_mean_lift_ = float(np.average(lift_train, weights=sw))
        codes = _cluster_codes(train[self.cluster_col].to_numpy())
        self.n_claims_ = int(codes.max()) + 1
        Xd = np.column_stack([np.ones(len(y)), X])
        penalty = np.zeros((Xd.shape[1], Xd.shape[1]), dtype=np.float64)
        if P2.size:
            penalty[1:, 1:] = P2 * float(sw.sum())
        p = self.var_power
        self.cov_ = _clustered_cov(Xd, weights=sw * np.power(mu, 2.0 - p), scores=sw * (y - mu) * np.power(mu, 1.0 - p), codes=codes, penalty_hessian=penalty)
        self._fit_rw2_slope_diagnostic(S, G, y, offset, sw, codes, family, P2)
        self.optimizer_success_ = True
        return self

    def _fit_rw2_slope_diagnostic(self, S: np.ndarray, G: np.ndarray, y: np.ndarray, offset: np.ndarray, sw: np.ndarray, codes: np.ndarray, family: TweedieDistribution, P2_surface_group: np.ndarray) -> None:
        lb = offset - np.average(offset, weights=sw)
        X = np.column_stack([lb, S, G])
        P2 = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
        if P2_surface_group.size:
            P2[1:, 1:] = P2_surface_group
        model = GeneralizedLinearRegressor(family=family, link='log', alpha=1.0, P2=P2, fit_intercept=True)
        model.fit(X, y, sample_weight=sw)
        coef = np.asarray(model.coef_, dtype=np.float64)
        slope = float(coef[0])
        mu = np.exp(np.clip(model.intercept_ + X @ coef, -30.0, 30.0))
        Xcov = np.column_stack([np.ones(len(y)), X])
        penalty = np.zeros((Xcov.shape[1], Xcov.shape[1]), dtype=np.float64)
        penalty[1:, 1:] = P2 * float(sw.sum())
        p = self.var_power
        cov = _clustered_cov(Xcov, weights=sw * np.power(mu, 2.0 - p), scores=sw * (y - mu) * np.power(mu, 1.0 - p), codes=codes, penalty_hessian=penalty)
        se = float(np.sqrt(max(cov[1, 1], 0.0)))
        self.log_base_slope_ = slope
        self.log_base_slope_se_ = se
        lo, hi = (slope - 1.96 * se, slope + 1.96 * se)
        if abs(slope - 1.0) > self.slope_tolerance and (not lo <= 1.0 <= hi):
            warnings.warn(f'Base slope on the closed ITD panel is {slope:.3f} (95% CI {lo:.3f}-{hi:.3f}), materially and credibly different from 1. The fixed log(base) offset assumes proportionality; base-model slope error can therefore leak into the RW2 surface.', RuntimeWarning, stacklevel=3)

    def _surface_index(self, r: np.ndarray, w: np.ndarray) -> np.ndarray:
        if self.d_max is None:
            raise RuntimeError('Dwell support is unavailable.')
        d = int(self.d_max)
        rr = np.clip(np.asarray(r, dtype=np.int64), 1, d) - 1
        ww = np.clip(np.asarray(w, dtype=np.int64), 1, d) - 1
        return ww * d + rr

    def log_lift(self, r: np.ndarray | float, w: np.ndarray | float) -> np.ndarray:
        if self.intercept_ is None or self.rw2_surface_ is None:
            raise RuntimeError('RW2DwellLift is not fitted.')
        r_arr, w_arr = np.broadcast_arrays(np.asarray(r, dtype=np.float64), np.asarray(w, dtype=np.float64))
        idx = self._surface_index(r_arr.ravel(), w_arr.ravel())
        return (self.intercept_ + self.rw2_surface_[idx]).reshape(r_arr.shape)

    @property
    def params_(self) -> np.ndarray:
        if self.intercept_ is None or self.rw2_gamma_ is None:
            raise RuntimeError('RW2DwellLift is not fitted.')
        parts: list[np.ndarray] = [np.array([self.intercept_], dtype=np.float64), self.rw2_gamma_]
        if self.group_gamma_ is not None and len(self.group_gamma_):
            parts.append(self.group_gamma_)
        return np.concatenate(parts)

    def summary(self) -> dict[str, Any]:
        out = super().summary()
        out.update({'lift_mode': 'rw2', 'rw2_lambda_r': float(self.rw2_lambda_r), 'rw2_lambda_w': float(self.rw2_lambda_w), 'n_surface_cells': float(int(self.d_max) ** 2 if self.d_max is not None else 0)})
        return out

    def _surface_table_core(self) -> pl.DataFrame:
        """Fitted RW2 log-lift surface before optional handling-group effect."""
        if self.rw2_surface_ is None or self.d_max is None:
            raise RuntimeError('RW2DwellLift is not fitted.')
        d = int(self.d_max)
        rows = []
        for w in range(1, d + 1):
            for r in range(1, d + 1):
                idx = (w - 1) * d + (r - 1)
                log_lift = float(self.intercept_ + self.rw2_surface_[idx])
                rows.append((w, r, log_lift, float(np.exp(log_lift))))
        return pl.DataFrame(rows, schema=['elapsed_dwell', 'remaining_dwell', 'log_lift', 'lift'], orient='row')

    def _compute_support_frontier(self, train: pl.DataFrame) -> None:
        """Largest contiguously supported r at each elapsed age w.

        Support starts at r=1 and stops at the first cell below
        ``frontier_min_claims``. An isolated populated cell beyond a gap cannot
        reopen the frontier. No frontier is borrowed from neighboring ages.
        """
        d = int(self.d_max)
        source = train
        if self.target_period_min is not None:
            source = source.filter(pl.col('_report_period') >= self.target_period_min)
        counts = source.select(pl.col('_w_clip').cast(pl.Int64).alias('w'), pl.col('_r').cast(pl.Int64).alias('r'), pl.col(self.cluster_col).alias('cid')).group_by(['w', 'r']).agg(pl.col('cid').n_unique().alias('n'))
        M = np.zeros((d + 1, d + 1), dtype=np.int64)
        if counts.height:
            wi = counts['w'].to_numpy().astype(np.int64)
            ri = counts['r'].to_numpy().astype(np.int64)
            ni = counts['n'].to_numpy().astype(np.int64)
            keep = (wi >= 1) & (wi <= d) & (ri >= 1) & (ri <= d)
            M[wi[keep], ri[keep]] = ni[keep]
        threshold = int(self.frontier_min_claims)
        frontier = np.ones(d + 1, dtype=np.int64)
        for w in range(1, d + 1):
            row = M[w, 1:d + 1]
            best = 1
            for r, n_claims in enumerate(row, start=1):
                if n_claims < threshold:
                    break
                best = r
            frontier[w] = best
        self.support_frontier_ = frontier
        self.support_cell_claims_ = M

    def _prepare(self, closed_itd: pl.DataFrame, base: np.ndarray) -> pl.DataFrame:
        prepared = super()._prepare(closed_itd, base)
        self._prepared_for_frontier_ = prepared
        return prepared

    def fit(self, closed_itd: pl.DataFrame, target_col: str, base_pred: np.ndarray) -> 'RW2DwellLift':
        out = self._fit_rw2_core(closed_itd, target_col, base_pred)
        prepared = getattr(self, '_prepared_for_frontier_', None)
        if prepared is None:
            raise RuntimeError('RW2 prepared frame was not captured during fit.')
        self._compute_support_frontier(prepared)
        self._prepared_for_frontier_ = None
        return out

    def lift_grid(self, w: np.ndarray, group_values: np.ndarray | None=None) -> np.ndarray:
        grid = QuadraticDwellLift.lift_grid(self, w, group_values=group_values)
        if self.support_frontier_ is None:
            return grid
        d = int(self.d_max)
        w_int = np.clip(np.rint(np.asarray(w, dtype=float)).astype(np.int64), 1, d)
        rmax = np.clip(self.support_frontier_[w_int], 1, d)
        cols = np.arange(grid.shape[1], dtype=np.int64)
        idx = np.minimum(cols[None, :], rmax[:, None])
        return np.take_along_axis(grid, idx, axis=1)

    def draw(self, rng: np.random.Generator) -> 'RW2DwellLift':
        if self.cov_ is None or self.rw2_Q_ is None or self.rw2_gamma_ is None:
            raise RuntimeError('RW2DwellLift is not fitted.')
        theta = _mvn_draw(self.params_, self.cov_, rng)
        out = _clone_shell(self)
        pos = 0
        out.intercept_ = float(theta[pos])
        pos += 1
        m = len(self.rw2_gamma_)
        out.rw2_gamma_ = np.asarray(theta[pos:pos + m], dtype=np.float64)
        pos += m
        out.rw2_surface_ = out.rw2_Q_ @ out.rw2_gamma_
        if self.group_Q_ is not None and self.group_Q_.shape[1]:
            out.group_gamma_ = np.asarray(theta[pos:], dtype=np.float64)
            out.group_effect_grid_ = out.group_Q_ @ out.group_gamma_
        return out

    def surface_table(self) -> pl.DataFrame:
        base = self._surface_table_core()
        if self.support_frontier_ is None:
            return base
        d = int(self.d_max)
        w_vals = base['elapsed_dwell'].to_numpy().astype(np.int64)
        r_vals = base['remaining_dwell'].to_numpy().astype(np.int64)
        w_idx = np.clip(w_vals, 1, d)
        front = self.support_frontier_[w_idx]
        out = base.with_columns(pl.Series('supported_r_frontier', front), pl.Series('inside_support_frontier', r_vals <= front))
        cells = getattr(self, 'support_cell_claims_', None)
        if cells is not None:
            n = cells[w_idx, np.clip(r_vals, 1, d)]
            out = out.with_columns(pl.Series('target_claims_in_cell', n))
        return out

    def _config(self) -> dict[str, Any]:
        cfg = super()._config()
        cfg.update(rw2_lambda_r=self.rw2_lambda_r, rw2_lambda_w=self.rw2_lambda_w)
        return cfg

class ClosureHazard(BaseClosureHazard):
    """Discrete-time logistic first-closure hazard.

    The stationary/default model is

        logit h_i(k) = intercept + Z_i gamma + alpha_b log(base_i) + c(k).

    ``cohort_mode`` optionally allows report cohort to change the settlement
    clock while preserving the same discrete-time logistic hazard interface.

    Modes
    -----
    ``none`` (default)
        Production-prototype stationary hazard. This path continues to use
        ``glum.GeneralizedLinearRegressor`` and therefore preserves v2 behavior.

    ``operational_time``
        Exact horizontal warp of the current cubic log-dwell baseline:

            logit h_i(k) = eta_i + c(k * exp(s_q))

        where ``s_q`` is a report-period log-speed effect. The speed curve is
        estimated at every report period between the observed minimum and
        maximum and regularized with a second-difference (RW2) penalty.
        ``exp(s_q) > 1`` means faster settlement than the weighted-average
        cohort; ``exp(s_q) < 1`` means slower settlement.

    ``varying_shape``
        Low-rank cohort-varying duration shape:

            logit h_i(k)
              = eta_i + c(k) + sum_j s_j(q) d_j(k)

        where the fixed ``d_j(k)`` span one or two orthonormal directions over
        duration and every cohort coefficient curve ``s_j(q)`` receives its
        own RW2 penalty. This allows, for example, early settlement to speed up
        while the late litigation tail remains unchanged.

    Cohort effects are constrained to have weighted mean zero over the hazard
    risk rows for identification. At scoring they are linearly interpolated
    between fitted report periods and held flat outside the fitted range.

    Notes
    -----
    The cohort extensions intentionally retain the logistic link. They modify
    only the settlement-time mechanism; ``DwellLift`` and the survival
    integration remain unchanged.
    """
    BASELINE_NAMES = ('hz_lk', 'hz_lk2', 'hz_lk3')
    COHORT_MODES = ('none', 'operational_time', 'varying_shape')

    def __init__(self, *, features: Sequence[str]=(), periods: PeriodColumns=PeriodColumns(), d_max: int | str | None=None, alpha: float=1e-08, use_log_base: bool=True, cluster_col: str=CLAIM_ID, require_complete_panel: bool=False, cohort_mode: str='none', effect_axis: str='report_period', cohort_smooth_lambda: float=10.0, cohort_shape_rank: int=2, group_col: str | None=None, group_penalty: float=0.0, group_missing_label: str='__MISSING__', max_group_levels: int=100, target_period_min: int | None=None, auto_min_claims_per_dwell: int=100, auto_max_dwell_cap: int=60, historical_tail_weight: float=0.25, historical_full_support_claims: int=100) -> None:
        aliases = {'cohort': 'report_period', 'calendar': 'valuation_period'}
        if effect_axis in aliases:
            warnings.warn(f'effect_axis={effect_axis!r} is deprecated; use {aliases[effect_axis]!r}.', DeprecationWarning, stacklevel=2)
            effect_axis = aliases[effect_axis]
        if effect_axis not in ('report_period', 'valuation_period'):
            raise ValueError("effect_axis must be 'report_period' or 'valuation_period'.")
        if cohort_mode not in self.COHORT_MODES:
            raise ValueError(f'cohort_mode must be one of {self.COHORT_MODES}; got {cohort_mode!r}.')
        if cohort_smooth_lambda < 0:
            raise ValueError('cohort_smooth_lambda must be non-negative.')
        if cohort_shape_rank not in (1, 2):
            raise ValueError('cohort_shape_rank must be 1 or 2.')
        if d_max not in (None, 'auto') and (not isinstance(d_max, (int, np.integer)) or int(d_max) < 2):
            raise ValueError("d_max must be None, 'auto', or an integer >=2.")
        if group_penalty < 0:
            raise ValueError('group_penalty must be non-negative.')
        if auto_min_claims_per_dwell < 1:
            raise ValueError('auto_min_claims_per_dwell must be >=1.')
        if auto_max_dwell_cap < 2:
            raise ValueError('auto_max_dwell_cap must be >=2.')
        if not 0.0 <= historical_tail_weight <= 1.0:
            raise ValueError('historical_tail_weight must lie in [0, 1].')
        if historical_full_support_claims < 1:
            raise ValueError('historical_full_support_claims must be >=1.')
        self.features = list(features)
        self.periods = periods
        self.d_max_requested = d_max
        self.d_max: int | None = None if d_max in (None, 'auto') else int(d_max)
        self.alpha = float(alpha)
        self.use_log_base = bool(use_log_base)
        self.cluster_col = cluster_col
        self.require_complete_panel = bool(require_complete_panel)
        self.cohort_mode = cohort_mode
        self.effect_axis = effect_axis
        self.cohort_smooth_lambda = float(cohort_smooth_lambda)
        self.cohort_shape_rank = int(cohort_shape_rank)
        self.group_col = group_col
        self.group_penalty = float(group_penalty)
        self.group_missing_label = str(group_missing_label)
        self.max_group_levels = int(max_group_levels)
        self.target_period_min = None if target_period_min is None else int(target_period_min)
        self.auto_min_claims_per_dwell = int(auto_min_claims_per_dwell)
        self.auto_max_dwell_cap = int(auto_max_dwell_cap)
        self.historical_tail_weight = float(historical_tail_weight)
        self.historical_full_support_claims = int(historical_full_support_claims)
        self.intercept_: float | None = None
        self.feature_coef_: np.ndarray | None = None
        self.log_base_coef_: float | None = None
        self.baseline_coef_: np.ndarray | None = None
        self.baseline_grid_: np.ndarray | None = None
        self.cov_: np.ndarray | None = None
        self.n_risk_: int | None = None
        self.n_claims_: int | None = None
        self.event_rate_: float | None = None
        self.n_dropped_no_next_: int | None = None
        self.n_gap_rows_: int | None = None
        self.target_risk_rows_: int | None = None
        self.historical_risk_rows_: int | None = None
        self.effective_historical_weight_: float | None = None
        self.support_table_: pl.DataFrame | None = None
        self.terminal_historical_weight_share_: float | None = None
        self.cohort_grid_: np.ndarray | None = None
        self.cohort_counts_: np.ndarray | None = None
        self.cohort_effect_grid_: np.ndarray | None = None
        self.cohort_speed_grid_: np.ndarray | None = None
        self.shape_basis_grid_: np.ndarray | None = None
        self._cohort_Q_: np.ndarray | None = None
        self._cohort_D2_: np.ndarray | None = None
        self._theta_: np.ndarray | None = None
        self.optimizer_success_: bool | None = None
        self.optimizer_message_: str | None = None
        self.n_boundary_rows_: int = 0
        self.group_levels_: np.ndarray | None = None
        self.group_counts_: np.ndarray | None = None
        self.group_claim_counts_: np.ndarray | None = None
        self.group_Q_: np.ndarray | None = None
        self.group_gamma_: np.ndarray | None = None
        self.group_effect_grid_: np.ndarray | None = None

    def set_d_max(self, d_max: int) -> None:
        """Inherit lift support only when this hazard requested ``d_max=None``.

        ``d_max='auto'`` deliberately does nothing here and is resolved later
        from the hazard's own full risk panel.
        """
        if self.intercept_ is not None:
            raise RuntimeError('Cannot change d_max after fit.')
        if self.d_max_requested is None:
            self.d_max = int(d_max)

    def _baseline_design(self, k: np.ndarray) -> np.ndarray:
        k = np.asarray(k, dtype=np.float64)
        lk = np.log(np.clip(k, 2.0, float(self.d_max)))
        return np.column_stack([lk, lk ** 2, lk ** 3])

    def _baseline_from_logk(self, lk: np.ndarray) -> np.ndarray:
        if self.baseline_coef_ is None:
            raise RuntimeError('ClosureHazard is not fitted.')
        lk = np.asarray(lk, dtype=np.float64)
        return self.baseline_coef_[0] * lk + self.baseline_coef_[1] * lk ** 2 + self.baseline_coef_[2] * lk ** 3

    def _refresh_grid(self) -> None:
        if self.baseline_coef_ is None:
            raise RuntimeError('Baseline coefficients are unavailable.')
        grid_k = np.arange(0, self.d_max + 1, dtype=np.float64)
        self.baseline_grid_ = self._baseline_design(grid_k) @ self.baseline_coef_

    @staticmethod
    def _rw2_matrix(n: int) -> np.ndarray:
        if n <= 2:
            return np.zeros((0, n), dtype=np.float64)
        D = np.zeros((n - 2, n), dtype=np.float64)
        for i in range(n - 2):
            D[i, i:i + 3] = (1.0, -2.0, 1.0)
        return D

    def _shape_basis_setup(self) -> np.ndarray:
        """Fixed low-rank duration basis, orthonormal over k=2..d_max."""
        k = np.arange(2, self.d_max + 1, dtype=np.float64)
        lk = np.log(k)
        z = (lk - lk.mean()) / max(lk.std(), 1e-12)
        raw = np.column_stack([z, z ** 2 - np.mean(z ** 2)])
        Q, _ = np.linalg.qr(raw)
        basis = Q[:, :self.cohort_shape_rank]
        grid = np.empty((self.d_max + 1, self.cohort_shape_rank), dtype=np.float64)
        grid[0:2, :] = basis[0, :]
        grid[2:, :] = basis
        self.shape_basis_grid_ = grid
        return grid

    def _shape_basis_at(self, k: np.ndarray | int) -> np.ndarray:
        if self.shape_basis_grid_ is None:
            raise RuntimeError('Varying-shape basis is unavailable.')
        idx = np.clip(np.asarray(k), 0, self.d_max).astype(np.int64)
        return self.shape_basis_grid_[idx]

    def _risk_set(self, panel: pl.DataFrame, base_pred: np.ndarray | None) -> pl.DataFrame:
        p = self.periods
        work = panel
        if self.use_log_base:
            if base_pred is None:
                raise ValueError('base_pred is required when use_log_base=True.')
            base = _positive_vector(base_pred, panel.height, 'hazard base_pred')
            work = work.with_columns(pl.Series('_base_pred', base))
        work = work.with_columns(_period_expr(p.age).alias('_age'), _period_expr(p.report_period).alias('_report_period'))
        if work.filter(pl.col('_age') < 1).height:
            raise ValueError(f'Hazard {p.age!r} must be >=1 on all snapshots.')
        if self.cohort_mode != 'none':
            work = work.with_columns(self._effect_coordinate_expr().alias('_cohort'))
        closure = work.group_by(CLAIM_ID).agg(pl.col('_age').filter(pl.col(p.status) == p.closed_status).min().alias('_cidx'))
        work = work.join(closure, on=CLAIM_ID, how='inner').sort([CLAIM_ID, '_age']).with_columns(pl.col('_age').shift(-1).over(CLAIM_ID).alias('_next_age'))
        open_rows = work.filter(pl.col('_cidx').is_null() | (pl.col('_age') < pl.col('_cidx')))
        has_next = open_rows.filter(pl.col('_next_age') == pl.col('_age') + 1)
        self.n_dropped_no_next_ = int(open_rows.height - has_next.height)
        self.n_gap_rows_ = int(open_rows.filter(pl.col('_next_age') > pl.col('_age') + 1).height)
        if self.n_gap_rows_:
            msg = f'{self.n_gap_rows_:,} at-risk rows have a gap before the next observed period.'
            if self.require_complete_panel:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=3)
        risk = has_next.with_columns((pl.col('_age') + 1).clip(lower_bound=2).cast(pl.Int64).alias('_k_raw'), (pl.col('_cidx') == pl.col('_age') + 1).fill_null(False).cast(pl.Float64).alias('_event'))
        self._resolve_hazard_support(risk)
        risk = risk.with_columns(pl.col('_k_raw').clip(lower_bound=2, upper_bound=int(self.d_max)).cast(pl.Float64).alias('_k'))
        return self._apply_historical_borrowing(risk)

    def _apply_historical_borrowing(self, risk: pl.DataFrame) -> pl.DataFrame:
        if self.target_period_min is None:
            self.target_risk_rows_ = int(risk.height)
            self.historical_risk_rows_ = 0
            self.effective_historical_weight_ = 0.0
            self.support_table_ = None
            out = risk.with_columns(pl.lit(True).alias('_is_target'), pl.lit(1.0).alias('_fit_weight'))
        else:
            out = risk.with_columns((pl.col('_report_period') >= self.target_period_min).alias('_is_target'))
            if out.filter(pl.col('_is_target')).height == 0:
                raise ValueError(f'No ClosureHazard rows satisfy target_period_min={self.target_period_min}.')
            support = out.filter(pl.col('_is_target') & (pl.col('_k_raw') <= int(self.d_max))).group_by('_k').agg(pl.col(self.cluster_col).n_unique().alias('target_claims'))
            out = out.join(support, on='_k', how='left').with_columns(pl.col('target_claims').fill_null(0))
            full = float(self.historical_full_support_claims)
            hist = self.historical_tail_weight * (1.0 - pl.col('target_claims').cast(pl.Float64) / full).clip(lower_bound=0.0, upper_bound=1.0)
            out = out.with_columns(pl.when(pl.col('_is_target')).then(1.0).otherwise(hist).alias('_fit_weight'))
            self.target_risk_rows_ = int(out.filter(pl.col('_is_target')).height)
            self.historical_risk_rows_ = int(out.height - self.target_risk_rows_)
            self.effective_historical_weight_ = float(out.filter(~pl.col('_is_target'))['_fit_weight'].mean()) if self.historical_risk_rows_ else 0.0
            self.support_table_ = out.group_by('_k').agg(pl.col('target_claims').max().alias('target_claims_used'), pl.col(self.cluster_col).filter(pl.col('_is_target')).n_unique().alias('target_claims'), pl.col(self.cluster_col).filter(~pl.col('_is_target')).n_unique().alias('historical_claims'), pl.col('_fit_weight').filter(~pl.col('_is_target')).mean().fill_null(0.0).alias('mean_historical_weight')).sort('_k')
        terminal = out.filter(pl.col('_k') == float(int(self.d_max)))
        if terminal.height:
            wt = terminal['_fit_weight'].to_numpy().astype(float)
            hist_mask = ~terminal['_is_target'].to_numpy().astype(bool)
            self.terminal_historical_weight_share_ = float(wt[hist_mask].sum() / max(wt.sum(), 1e-12))
        else:
            self.terminal_historical_weight_share_ = 0.0
        return out

    def _setup_group_effect(self, risk: pl.DataFrame) -> None:
        if self.group_col is None:
            self.group_levels_ = np.array([], dtype=str)
            self.group_counts_ = np.array([], dtype=np.float64)
            self.group_claim_counts_ = np.array([], dtype=np.float64)
            self.group_Q_ = np.zeros((0, 0), dtype=np.float64)
            self.group_gamma_ = np.array([], dtype=np.float64)
            self.group_effect_grid_ = np.array([], dtype=np.float64)
            return
        values = _group_values(risk, self.group_col, self.group_missing_label)
        row_weights = risk['_fit_weight'].to_numpy().astype(np.float64) if '_fit_weight' in risk.columns else None
        levels, _, Q, counts = _setup_group_basis(values, max_levels=self.max_group_levels, row_weights=row_weights)
        self.group_levels_ = levels
        self.group_counts_ = counts
        self.group_Q_ = Q
        pairs = risk.select([self.cluster_col, self.group_col]).with_columns(pl.col(self.group_col).cast(pl.String).fill_null(self.group_missing_label).alias('_g'))
        count_map = {str(r[0]): float(r[1]) for r in pairs.group_by('_g').agg(pl.col(self.cluster_col).n_unique().alias('_n')).select(['_g', '_n']).iter_rows()}
        self.group_claim_counts_ = np.array([count_map.get(str(g), 0.0) for g in levels], dtype=np.float64)

    def _group_design(self, frame: pl.DataFrame) -> np.ndarray:
        if self.group_col is None or self.group_Q_ is None or self.group_Q_.shape[1] == 0:
            return np.empty((frame.height, 0), dtype=np.float64)
        values = _group_values(frame, self.group_col, self.group_missing_label)
        mapping = {str(level): i for i, level in enumerate(self.group_levels_)}
        out = np.zeros((frame.height, self.group_Q_.shape[1]), dtype=np.float64)
        for row, value in enumerate(values):
            idx = mapping.get(str(value))
            if idx is not None:
                out[row] = self.group_Q_[idx]
        return out

    def group_effect_for_frame(self, df: pl.DataFrame) -> np.ndarray:
        if self.group_col is None:
            return np.zeros(df.height, dtype=np.float64)
        values = _group_values(df, self.group_col, self.group_missing_label)
        return _group_effect_lookup(values, self.group_levels_, self.group_effect_grid_)

    def _n_static_base(self) -> int:
        return len(self.features) + (1 if self.use_log_base else 0)

    def _n_group_params(self) -> int:
        return 0 if self.group_Q_ is None else int(self.group_Q_.shape[1])

    def _static_penalty_diag(self, total_weight: float) -> np.ndarray:
        """Stationary-GLM penalty on the unnormalised likelihood scale."""
        return np.concatenate([np.full(self._n_static_base(), self.alpha * total_weight, dtype=np.float64), np.full(self._n_group_params(), self.group_penalty, dtype=np.float64)])

    def _custom_static_penalty_diag(self) -> np.ndarray:
        """Penalty used by the custom cohort likelihoods.

        Non-group coefficients keep the exact v3 ``alpha`` scale; only the new
        group block receives the optional ridge penalty.
        """
        return np.concatenate([np.full(self._n_static_base(), self.alpha, dtype=np.float64), np.full(self._n_group_params(), self.group_penalty, dtype=np.float64)])

    def _static_design(self, frame: pl.DataFrame) -> np.ndarray:
        blocks: list[np.ndarray] = []
        if self.features:
            blocks.append(frame.select(self.features).to_numpy().astype(np.float64))
        if self.use_log_base:
            blocks.append(np.log(frame['_base_pred'].to_numpy().astype(np.float64))[:, None])
        G = self._group_design(frame)
        if G.shape[1]:
            blocks.append(G)
        if not blocks:
            return np.empty((frame.height, 0), dtype=np.float64)
        return np.column_stack(blocks)

    def _parse_static_coef(self, coef: np.ndarray) -> None:
        pos = 0
        p = len(self.features)
        self.feature_coef_ = np.asarray(coef[pos:pos + p], dtype=np.float64)
        pos += p
        if self.use_log_base:
            self.log_base_coef_ = float(coef[pos])
            pos += 1
        else:
            self.log_base_coef_ = 0.0
        m = self._n_group_params()
        if m:
            self.group_gamma_ = np.asarray(coef[pos:pos + m], dtype=np.float64)
            self.group_effect_grid_ = self.group_Q_ @ self.group_gamma_
        else:
            self.group_gamma_ = np.array([], dtype=np.float64)
            self.group_effect_grid_ = np.array([], dtype=np.float64)

    def _stationary_start(self, X_static: np.ndarray, k: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None=None) -> tuple[float, np.ndarray, np.ndarray]:
        X = np.column_stack([X_static, self._baseline_design(k)])
        total_weight = float(np.sum(sample_weight) if sample_weight is not None else len(y))
        if self._n_group_params():
            p2 = np.concatenate([np.full(self._n_static_base(), self.alpha, dtype=np.float64), np.full(self._n_group_params(), self.group_penalty / max(total_weight, 1.0), dtype=np.float64), np.full(3, self.alpha, dtype=np.float64)])
            model = GeneralizedLinearRegressor(family='binomial', link='logit', alpha=1.0, P2=p2, fit_intercept=True)
        else:
            model = GeneralizedLinearRegressor(family='binomial', link='logit', alpha=self.alpha, fit_intercept=True)
        model.fit(X, y, sample_weight=sample_weight)
        coef = np.asarray(model.coef_, dtype=np.float64)
        p_static = X_static.shape[1]
        return (float(model.intercept_), coef[:p_static], coef[p_static:p_static + 3])

    def _setup_cohort_smoother(self, cohort_values: np.ndarray, row_weights: np.ndarray | None=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cohort_values = np.asarray(cohort_values, dtype=np.int64)
        q_min = int(cohort_values.min())
        q_max = int(cohort_values.max())
        grid = np.arange(q_min, q_max + 1, dtype=np.int64)
        idx = cohort_values - q_min
        if row_weights is None:
            counts = np.bincount(idx, minlength=len(grid)).astype(np.float64)
        else:
            counts = np.bincount(idx, weights=np.asarray(row_weights, dtype=np.float64), minlength=len(grid)).astype(np.float64)
        if len(grid) < 2:
            raise ValueError(f'cohort_mode={self.cohort_mode!r} requires at least two report cohorts.')
        w = counts / counts.sum()
        Q = null_space(w[None, :])
        D2 = self._rw2_matrix(len(grid))
        self.cohort_grid_ = grid
        self.cohort_counts_ = counts
        self._cohort_Q_ = Q
        self._cohort_D2_ = D2
        return (grid, idx, Q, D2)

    def _penalty_matrix_gamma(self) -> np.ndarray:
        if self._cohort_Q_ is None or self._cohort_D2_ is None:
            raise RuntimeError('Cohort smoother is unavailable.')
        Q = self._cohort_Q_
        D2 = self._cohort_D2_
        if D2.shape[0] == 0:
            return np.zeros((Q.shape[1], Q.shape[1]), dtype=np.float64)
        return Q.T @ D2.T @ D2 @ Q

    @staticmethod
    def _cluster_cov_from_jacobian(J: np.ndarray, prob: np.ndarray, y: np.ndarray, codes: np.ndarray, penalty_hessian: np.ndarray, sample_weight: np.ndarray | None=None) -> np.ndarray:
        sw = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        w = sw * prob * (1.0 - prob)
        bread_inv = J.T @ (J * w[:, None]) + penalty_hessian
        bread = np.linalg.pinv(bread_inv)
        contrib = J * (sw * (y - prob))[:, None]
        n_clusters = int(codes.max()) + 1 if len(codes) else 0
        agg = np.zeros((n_clusters, J.shape[1]), dtype=np.float64)
        np.add.at(agg, codes, contrib)
        meat = agg.T @ agg
        if n_clusters > 1:
            meat *= n_clusters / (n_clusters - 1.0)
        cov = bread @ meat @ bread
        return 0.5 * (cov + cov.T)

    def _fit_none(self, risk: pl.DataFrame) -> None:
        Xs = self._static_design(risk)
        B = self._baseline_design(risk['_k'].to_numpy())
        X = np.column_stack([Xs, B])
        y = risk['_event'].to_numpy().astype(np.float64)
        sw = risk['_fit_weight'].to_numpy().astype(np.float64)
        total_weight = float(sw.sum())
        if self._n_group_params():
            p2 = np.concatenate([np.full(self._n_static_base(), self.alpha, dtype=np.float64), np.full(self._n_group_params(), self.group_penalty / max(total_weight, 1.0), dtype=np.float64), np.full(3, self.alpha, dtype=np.float64)])
            model = GeneralizedLinearRegressor(family='binomial', link='logit', alpha=1.0, P2=p2, fit_intercept=True)
        else:
            model = GeneralizedLinearRegressor(family='binomial', link='logit', alpha=self.alpha, fit_intercept=True)
        model.fit(X, y, sample_weight=sw)
        coef = np.asarray(model.coef_, dtype=np.float64)
        p_static = Xs.shape[1]
        self._parse_static_coef(coef[:p_static])
        self.baseline_coef_ = coef[p_static:p_static + 3]
        self.intercept_ = float(model.intercept_)
        self._refresh_grid()
        codes = _cluster_codes(risk[self.cluster_col].to_numpy())
        prob = _expit(model.intercept_ + X @ coef)
        Xcov = np.column_stack([np.ones(len(y)), X])
        penalty = np.zeros((Xcov.shape[1], Xcov.shape[1]), dtype=np.float64)
        static_pen = self._static_penalty_diag(total_weight)
        if len(static_pen):
            penalty[1:1 + p_static, 1:1 + p_static] = np.diag(static_pen)
        bs = 1 + p_static
        penalty[bs:bs + 3, bs:bs + 3] = self.alpha * total_weight * np.eye(3)
        self.cov_ = _clustered_cov(Xcov, weights=sw * prob * (1.0 - prob), scores=sw * (y - prob), codes=codes, penalty_hessian=penalty)
        self._theta_ = np.concatenate([[self.intercept_], coef])
        self.optimizer_success_ = True
        self.optimizer_message_ = 'glum stationary fit'

    def _fit_operational_time(self, risk: pl.DataFrame) -> None:
        """Penalized operational-time fit with clustered Gauss-Newton covariance."""
        y = risk['_event'].to_numpy().astype(np.float64)
        sw = risk['_fit_weight'].to_numpy().astype(np.float64)
        total_weight = float(sw.sum())
        k_raw = risk['_k_raw'].to_numpy().astype(np.float64)
        log_k_raw = np.log(np.maximum(k_raw, 2.0))
        Xs = self._static_design(risk)
        effect_coord = risk['_cohort'].to_numpy().astype(np.int64)
        _, effect_idx, Q, _ = self._setup_cohort_smoother(effect_coord, sw)
        Qrow = Q[effect_idx]
        Pgamma = self._penalty_matrix_gamma()
        k_start = np.clip(k_raw, 2.0, float(self.d_max))
        b0, b_static0, a0 = self._stationary_start(Xs, k_start, y, sw)
        m = Q.shape[1]
        theta0 = np.concatenate([[b0], b_static0, a0, np.zeros(m)])
        p_static = Xs.shape[1]
        sl_static = slice(1, 1 + p_static)
        sl_base = slice(1 + p_static, 1 + p_static + 3)
        sl_gamma = slice(1 + p_static + 3, None)
        log_lo, log_hi = (np.log(2.0), np.log(float(self.d_max)))
        ridge_diag = np.concatenate([self._custom_static_penalty_diag(), np.full(3, self.alpha * total_weight, dtype=np.float64), np.full(m, self.alpha, dtype=np.float64)])

        def pieces(theta: np.ndarray):
            intercept = float(theta[0])
            beta = theta[sl_static]
            a = theta[sl_base]
            gamma = theta[sl_gamma]
            speed_effect = (Q @ gamma)[effect_idx]
            lk_unclipped = log_k_raw + speed_effect
            lk_eff = np.clip(lk_unclipped, log_lo, log_hi)
            B = np.column_stack([lk_eff, lk_eff ** 2, lk_eff ** 3])
            eta = intercept + (Xs @ beta if p_static else 0.0) + B @ a
            return (a, gamma, lk_unclipped, lk_eff, B, eta)

        def objective(theta: np.ndarray):
            a, gamma, lk_unclipped, lk_eff, B, eta = pieces(theta)
            prob = _expit(eta)
            nll = float(np.sum(sw * (np.logaddexp(0.0, eta) - y * eta)))
            ridge = 0.5 * float(np.sum(ridge_diag * theta[1:] ** 2))
            smooth = 0.5 * self.cohort_smooth_lambda * float(gamma @ Pgamma @ gamma)
            resid = sw * (prob - y)
            grad = np.zeros_like(theta)
            grad[0] = resid.sum()
            if p_static:
                grad[sl_static] = Xs.T @ resid
            grad[sl_base] = B.T @ resid
            cprime = a[0] + 2.0 * a[1] * lk_eff + 3.0 * a[2] * lk_eff ** 2
            active = ((lk_unclipped > log_lo) & (lk_unclipped < log_hi)).astype(float)
            grad[sl_gamma] = Qrow.T @ (resid * cprime * active)
            grad[1:] += ridge_diag * theta[1:]
            grad[sl_gamma] += self.cohort_smooth_lambda * (Pgamma @ gamma)
            return (nll + ridge + smooth, grad)
        result = minimize(lambda t: objective(t)[0], theta0, jac=lambda t: objective(t)[1], method='L-BFGS-B')
        if not result.success:
            warnings.warn(f'Operational-time hazard optimizer did not converge: {result.message}', RuntimeWarning, stacklevel=3)
        self.optimizer_success_ = bool(result.success)
        self.optimizer_message_ = str(result.message)
        self._theta_ = np.asarray(result.x, dtype=np.float64)
        self._set_custom_theta(self._theta_)
        a, _, lk_unclipped, lk_eff, B, eta = pieces(self._theta_)
        prob = _expit(eta)
        cprime = a[0] + 2.0 * a[1] * lk_eff + 3.0 * a[2] * lk_eff ** 2
        active = ((lk_unclipped > log_lo) & (lk_unclipped < log_hi)).astype(float)
        blocks: list[np.ndarray] = [np.ones(len(y))]
        if p_static:
            blocks.append(Xs)
        blocks.append(B)
        blocks.append(Qrow * (cprime * active)[:, None])
        J = np.column_stack(blocks)
        pen = np.zeros((len(self._theta_), len(self._theta_)), dtype=np.float64)
        pen[1:, 1:] = np.diag(ridge_diag)
        pen[sl_gamma, sl_gamma] += self.cohort_smooth_lambda * Pgamma
        codes = _cluster_codes(risk[self.cluster_col].to_numpy())
        self.cov_ = self._cluster_cov_from_jacobian(J, prob, y, codes, pen, sample_weight=sw)
        self.n_boundary_rows_ = int(np.sum(active == 0.0))
        if self.n_boundary_rows_ > 0.25 * len(y):
            warnings.warn(f'{self.n_boundary_rows_:,} of {len(y):,} at-risk rows sit at the operational-time support boundary. The clipped objective is kinked there; inspect sensitivity to starting values/support.', RuntimeWarning, stacklevel=3)

    def _fit_varying_shape(self, risk: pl.DataFrame) -> None:
        y = risk['_event'].to_numpy().astype(np.float64)
        sw = risk['_fit_weight'].to_numpy().astype(np.float64)
        total_weight = float(sw.sum())
        k = risk['_k'].to_numpy().astype(np.float64)
        Xs = self._static_design(risk)
        Bbase = self._baseline_design(k)
        cohort = risk['_cohort'].to_numpy().astype(np.int64)
        _, cohort_idx, Q, _ = self._setup_cohort_smoother(cohort, sw)
        Qrow = Q[cohort_idx]
        Pgamma = self._penalty_matrix_gamma()
        self._shape_basis_setup()
        Drow = self._shape_basis_at(k)
        b0, b_static0, a0 = self._stationary_start(Xs, k, y, sw)
        p_static = Xs.shape[1]
        m = Q.shape[1]
        rank = self.cohort_shape_rank
        theta0 = np.concatenate([[b0], b_static0, a0, np.zeros(rank * m, dtype=np.float64)])
        sl_static = slice(1, 1 + p_static)
        sl_base = slice(1 + p_static, 1 + p_static + 3)
        gamma_start = 1 + p_static + 3

        def unpack_gamma(theta: np.ndarray) -> np.ndarray:
            return theta[gamma_start:].reshape(rank, m)

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            intercept = theta[0]
            beta = theta[sl_static]
            a = theta[sl_base]
            gamma = unpack_gamma(theta)
            s_grid = np.vstack([Q @ gamma[j] for j in range(rank)])
            s_row = s_grid[:, cohort_idx].T
            varying = np.sum(s_row * Drow, axis=1)
            eta = intercept + Xs @ beta + Bbase @ a + varying
            prob = _expit(eta)
            nll = float(np.sum(sw * (np.logaddexp(0.0, eta) - y * eta)))
            smooth = 0.5 * self.cohort_smooth_lambda * sum((float(g @ Pgamma @ g) for g in gamma))
            ridge_diag = np.concatenate([self._custom_static_penalty_diag(), np.full(3, self.alpha * total_weight, dtype=np.float64), np.full(rank * m, self.alpha, dtype=np.float64)])
            ridge = 0.5 * float(np.sum(ridge_diag * theta[1:] ** 2))
            value = nll + ridge + smooth
            resid = sw * (prob - y)
            grad = np.zeros_like(theta)
            grad[0] = resid.sum()
            if p_static:
                grad[sl_static] = Xs.T @ resid
            grad[sl_base] = Bbase.T @ resid
            for j in range(rank):
                sl = slice(gamma_start + j * m, gamma_start + (j + 1) * m)
                grad[sl] = Qrow.T @ (resid * Drow[:, j])
                grad[sl] += self.cohort_smooth_lambda * (Pgamma @ gamma[j])
            grad[1:] += ridge_diag * theta[1:]
            return (value, grad)
        result = minimize(fun=lambda t: objective(t)[0], x0=theta0, jac=lambda t: objective(t)[1], method='L-BFGS-B')
        if not result.success:
            warnings.warn(f'Varying-shape hazard optimizer did not fully converge: {result.message}', RuntimeWarning, stacklevel=3)
        self.optimizer_success_ = bool(result.success)
        self.optimizer_message_ = str(result.message)
        self._theta_ = np.asarray(result.x, dtype=np.float64)
        self._set_custom_theta(self._theta_)
        theta = self._theta_
        intercept = theta[0]
        beta = theta[sl_static]
        a = theta[sl_base]
        gamma = unpack_gamma(theta)
        s_grid = np.vstack([Q @ gamma[j] for j in range(rank)])
        s_row = s_grid[:, cohort_idx].T
        varying = np.sum(s_row * Drow, axis=1)
        eta = intercept + Xs @ beta + Bbase @ a + varying
        prob = _expit(eta)
        Jparts = [np.ones((len(y), 1)), Xs, Bbase]
        for j in range(rank):
            Jparts.append(Qrow * Drow[:, j][:, None])
        J = np.column_stack(Jparts)
        pen = np.zeros((len(theta), len(theta)), dtype=np.float64)
        ridge_diag = np.concatenate([self._custom_static_penalty_diag(), np.full(3, self.alpha * total_weight, dtype=np.float64), np.full(rank * m, self.alpha, dtype=np.float64)])
        pen[1:, 1:] = np.diag(ridge_diag)
        for j in range(rank):
            sl = slice(gamma_start + j * m, gamma_start + (j + 1) * m)
            pen[sl, sl] += self.cohort_smooth_lambda * Pgamma
        codes = _cluster_codes(risk[self.cluster_col].to_numpy())
        self.cov_ = self._cluster_cov_from_jacobian(J, prob, y, codes, pen, sample_weight=sw)

    def fit(self, full_risk_panel: pl.DataFrame, base_pred: np.ndarray | None=None) -> 'ClosureHazard':
        if self.d_max is None and self.d_max_requested != 'auto':
            raise RuntimeError("ClosureHazard.d_max is unresolved. Use an explicit d_max, d_max='auto', or compose it with a lift when d_max=None.")
        risk = self._risk_set(full_risk_panel, base_pred)
        risk = risk.filter(pl.col('_fit_weight') > 0)
        if risk.height == 0:
            raise ValueError('ClosureHazard risk set is empty after next-period validation / historical support weighting.')
        self.n_risk_ = int(risk.height)
        self._setup_group_effect(risk)
        y = risk['_event'].to_numpy().astype(np.float64)
        sw = risk['_fit_weight'].to_numpy().astype(np.float64)
        self.event_rate_ = float(np.average(y, weights=sw))
        codes = _cluster_codes(risk[self.cluster_col].to_numpy())
        self.n_claims_ = int(codes.max()) + 1
        if self.cohort_mode == 'none':
            self._fit_none(risk)
        elif self.cohort_mode == 'operational_time':
            self._fit_operational_time(risk)
        else:
            self._fit_varying_shape(risk)
        return self

    def _set_custom_theta(self, theta: np.ndarray) -> None:
        """Populate public coefficient/effect attributes from a custom-mode theta."""
        if self._cohort_Q_ is None:
            raise RuntimeError('Period-effect basis is unavailable.')
        p_static = self._n_static_base() + self._n_group_params()
        pos = 0
        self.intercept_ = float(theta[pos])
        pos += 1
        static = np.asarray(theta[pos:pos + p_static], dtype=np.float64)
        pos += p_static
        self._parse_static_coef(static)
        self.baseline_coef_ = np.asarray(theta[pos:pos + 3], dtype=np.float64)
        pos += 3
        self._refresh_grid()
        Q = self._cohort_Q_
        m = Q.shape[1]
        if self.cohort_mode == 'operational_time':
            gamma = np.asarray(theta[pos:pos + m], dtype=np.float64)
            effect = Q @ gamma
            self.cohort_effect_grid_ = effect
            self.cohort_speed_grid_ = np.exp(effect)
        elif self.cohort_mode == 'varying_shape':
            effects = []
            for _ in range(self.cohort_shape_rank):
                gamma = np.asarray(theta[pos:pos + m], dtype=np.float64)
                pos += m
                effects.append(Q @ gamma)
            self.cohort_effect_grid_ = np.vstack(effects)
            self.cohort_speed_grid_ = None

    def static_linear_predictor(self, df: pl.DataFrame, base_pred: np.ndarray | None=None) -> np.ndarray:
        if self.intercept_ is None or self.feature_coef_ is None:
            raise RuntimeError('ClosureHazard is not fitted.')
        eta = np.full(df.height, self.intercept_, dtype=np.float64)
        if self.features:
            X = df.select(self.features).to_numpy().astype(np.float64)
            eta += X @ self.feature_coef_
        if self.use_log_base:
            if base_pred is None:
                raise ValueError('base_pred is required when use_log_base=True.')
            base = _positive_vector(base_pred, df.height, 'hazard base_pred')
            eta += float(self.log_base_coef_) * np.log(base)
        if self.group_col is not None:
            eta += self.group_effect_for_frame(df)
        return eta

    def _interp_cohort_effects(self, cohort_values: np.ndarray) -> np.ndarray:
        if self.cohort_grid_ is None or self.cohort_effect_grid_ is None:
            raise RuntimeError('Period effects are unavailable.')
        q = np.asarray(cohort_values, dtype=np.float64)
        grid = self.cohort_grid_.astype(np.float64)
        if self.cohort_mode == 'operational_time':
            eff = np.asarray(self.cohort_effect_grid_, dtype=np.float64)
            return np.interp(q, grid, eff, left=eff[0], right=eff[-1])
        out = np.empty((len(q), self.cohort_shape_rank), dtype=np.float64)
        for j in range(self.cohort_shape_rank):
            eff = self.cohort_effect_grid_[j]
            out[:, j] = np.interp(q, grid, eff, left=eff[0], right=eff[-1])
        return out

    def scoring_context(self, df: pl.DataFrame, base_pred: np.ndarray | None=None) -> dict[str, np.ndarray]:
        context: dict[str, np.ndarray] = {'eta_static': self.static_linear_predictor(df, base_pred)}
        if self.cohort_mode == 'none':
            return context
        report = _as_integer_period(df, self.periods.report_period, name='report period').astype(np.float64)
        context['effect_report'] = report
        context['effect_slope'] = np.array([self._effect_axis_slope()])
        return context

    def baseline(self, k: np.ndarray | int) -> np.ndarray:
        """Reference/weighted-average baseline c(k), flat beyond d_max."""
        if self.baseline_grid_ is None:
            raise RuntimeError('ClosureHazard is not fitted.')
        idx = np.clip(np.asarray(k), 0, self.d_max).astype(np.int64)
        return self.baseline_grid_[idx]

    def hazard_from_context(self, context: dict[str, np.ndarray], k: np.ndarray | int) -> np.ndarray:
        eta = np.asarray(context['eta_static'], dtype=np.float64)
        if self.cohort_mode == 'none':
            return _expit(eta + self.baseline(k))
        effects = np.asarray(self._effects_at_k(context, k), dtype=np.float64)
        if self.cohort_mode == 'operational_time':
            k_arr = np.broadcast_to(np.asarray(k, dtype=np.float64), eta.shape)
            lk = np.clip(np.log(np.maximum(k_arr, 2.0)) + effects, np.log(2.0), np.log(float(self.d_max)))
            return _expit(eta + self._baseline_from_logk(lk))
        D = self._shape_basis_at(k)
        varying = effects @ D if D.ndim == 1 else np.sum(effects * D, axis=1)
        return _expit(eta + self.baseline(k) + varying)

    def hazard_from_eta(self, eta_static: np.ndarray, k: np.ndarray | int) -> np.ndarray:
        """Reference-cohort hazard; composer uses ``hazard_from_context`` in v3."""
        return _expit(np.asarray(eta_static, dtype=np.float64) + self.baseline(k))

    def flat_dwell_threshold(self, context: dict[str, np.ndarray]) -> np.ndarray:
        """Absolute k beyond which each claim's hazard is constant."""
        eta = np.asarray(context['eta_static'], dtype=np.float64)
        n = len(eta)
        d = int(self.d_max)
        if self.cohort_mode == 'none':
            return np.full(n, d, dtype=np.int64)
        report = np.asarray(context['effect_report'], dtype=np.float64)
        slope = float(np.asarray(context['effect_slope']).reshape(-1)[0])
        grid = np.asarray(self.cohort_grid_, dtype=np.float64)
        if slope == 0.0:
            effect_flat = np.full(n, 2, dtype=np.int64)
            terminal_effect = np.asarray(self._interp_cohort_effects(report), dtype=np.float64)
        else:
            effect_flat = np.maximum(np.ceil(grid[-1] - report + 1.0).astype(np.int64), 2)
            if self.cohort_mode == 'operational_time':
                terminal_effect = np.full(n, float(np.asarray(self.cohort_effect_grid_)[-1]))
            else:
                terminal_effect = np.zeros(n, dtype=np.float64)
        if self.cohort_mode == 'varying_shape':
            return np.maximum(effect_flat, d)
        speed = np.exp(terminal_effect)
        warp_flat = np.maximum(np.ceil(d / np.clip(speed, 1e-08, None)).astype(np.int64), 2)
        return np.maximum(effect_flat, warp_flat)

    @property
    def params_(self) -> np.ndarray:
        if self._theta_ is None:
            raise RuntimeError('ClosureHazard is not fitted.')
        return np.asarray(self._theta_, dtype=np.float64)

    def draw(self, rng: np.random.Generator) -> 'ClosureHazard':
        if self.cov_ is None:
            raise RuntimeError('ClosureHazard is not fitted.')
        theta = _mvn_draw(self.params_, self.cov_, rng)
        out = _clone_shell(self)
        out._theta_ = np.asarray(theta, dtype=np.float64)
        if self.cohort_mode == 'none':
            pos = 0
            out.intercept_ = float(theta[pos])
            pos += 1
            p_static = out._n_static_base() + out._n_group_params()
            out._parse_static_coef(np.asarray(theta[pos:pos + p_static]))
            pos += p_static
            out.baseline_coef_ = np.asarray(theta[pos:pos + 3], dtype=np.float64)
            out._refresh_grid()
        else:
            out._set_custom_theta(out._theta_)
        return out

    def _config(self) -> dict[str, Any]:
        """Constructor kwargs that reproduce this configuration.

        Includes ``cohort_mode`` even though the preset subclasses overwrite it
        in ``__init__``; they overwrite it with the same value, since a clone of
        an ``OperationalTimeClosureHazard`` is constructed as that type.
        """
        return dict(features=self.features, periods=self.periods, d_max=self.d_max_requested, alpha=self.alpha, use_log_base=self.use_log_base, cluster_col=self.cluster_col, require_complete_panel=self.require_complete_panel, cohort_mode=self.cohort_mode, effect_axis=self.effect_axis, cohort_smooth_lambda=self.cohort_smooth_lambda, cohort_shape_rank=self.cohort_shape_rank, group_col=self.group_col, group_penalty=self.group_penalty, group_missing_label=self.group_missing_label, max_group_levels=self.max_group_levels, target_period_min=self.target_period_min, auto_min_claims_per_dwell=self.auto_min_claims_per_dwell, auto_max_dwell_cap=self.auto_max_dwell_cap, historical_tail_weight=self.historical_tail_weight, historical_full_support_claims=self.historical_full_support_claims)

    def spawn_for_refit(self, *, d_max: int | None=None, suppress_diagnostics: bool=False) -> 'ClosureHazard':
        """Unfitted clone of the same type with pinned support."""
        cfg = self._config()
        cfg["d_max"] = int(d_max if d_max is not None else self.d_max)
        return type(self)(**cfg)

    def group_effect_table(self) -> pl.DataFrame:
        """Group fixed effects on next-period closure log-odds.

        With the default ``group_penalty=0`` these are unpenalized fixed
        effects under the weighted-mean-zero identification constraint.
        """
        if self.group_col is None:
            return pl.DataFrame({'group_mode': ['none']})
        if self.group_levels_ is None or self.group_effect_grid_ is None:
            raise RuntimeError('ClosureHazard is not fitted.')
        return pl.DataFrame({'group': self.group_levels_, 'risk_rows': self.group_counts_, 'risk_claims': self.group_claim_counts_, 'logit_effect': self.group_effect_grid_, 'closure_odds_multiplier': np.exp(self.group_effect_grid_)}).sort('risk_rows', descending=True)

    def support_table(self) -> pl.DataFrame:
        """Target/historical hazard support by modeled closure dwell."""
        if self.support_table_ is None:
            return pl.DataFrame({'support_mode': ['all_years']})
        return self.support_table_.clone()

    def summary(self) -> dict[str, Any]:
        return {'cohort_mode': self.cohort_mode, 'effect_axis': self.effect_axis, 'age_col': self.periods.age, 'report_period_col': self.periods.report_period, 'n_risk_rows': float(self.n_risk_ or 0), 'n_claims': float(self.n_claims_ or 0), 'event_rate': float(self.event_rate_ if self.event_rate_ is not None else np.nan), 'd_max_requested': self.d_max_requested, 'hazard_d_max': float(self.d_max if self.d_max is not None else np.nan), 'target_period_min': self.target_period_min, 'historical_tail_weight': float(self.historical_tail_weight), 'mean_effective_historical_weight': float(self.effective_historical_weight_ if self.effective_historical_weight_ is not None else 0.0), 'terminal_historical_weight_share': float(self.terminal_historical_weight_share_ if self.terminal_historical_weight_share_ is not None else 0.0), 'warp_boundary_rows': float(self.n_boundary_rows_ or 0), 'group_col': self.group_col, 'group_penalty': float(self.group_penalty), 'n_group_levels': float(len(self.group_levels_) if self.group_levels_ is not None else 0), 'optimizer_success': self.optimizer_success_, 'optimizer_message': self.optimizer_message_}

    def _resolve_hazard_support(self, risk_raw: pl.DataFrame) -> None:
        if self.d_max is not None:
            return
        target = risk_raw
        if self.target_period_min is not None:
            target = target.filter(pl.col('_report_period') >= self.target_period_min)
        if target.height == 0:
            raise ValueError("d_max='auto' hazard has no target-period risk rows.")
        vals = target['_k_raw'].to_numpy().astype(np.int64)
        ids = target[self.cluster_col].to_numpy()
        d, _ = _contiguous_supported_max(vals, ids, min_claims=self.auto_min_claims_per_dwell, cap=self.auto_max_dwell_cap)
        if d < 2:
            raise ValueError('Automatic hazard support could not establish two supported periods.')
        self.d_max = int(d)

    def _effect_coordinate_expr(self) -> pl.Expr:
        if self.effect_axis == 'report_period':
            return pl.col('_report_period')
        return pl.col('_report_period') + pl.col('_age')

    def _effect_axis_slope(self) -> float:
        return 0.0 if self.effect_axis == 'report_period' else 1.0

    def _effects_at_k(self, context: dict[str, np.ndarray], k: np.ndarray | int) -> np.ndarray:
        """Effect at closure dwell k.

        Risk-row convention: k_raw = age + 1, while valuation period on that
        row is report + age. Therefore valuation-period coordinate at future
        closure dwell k is report + k - 1.
        """
        report = np.asarray(context['effect_report'], dtype=np.float64)
        slope = float(np.asarray(context['effect_slope']).reshape(-1)[0])
        k_arr = np.broadcast_to(np.asarray(k, dtype=np.float64), report.shape)
        coord = report + slope * (k_arr - 1.0)
        return self._interp_cohort_effects(coord)

    def period_effect_table(self, dwell_points: Sequence[int]=(3, 6, 12, 18)) -> pl.DataFrame:
        """Fitted report-period or valuation-period effects on the configured integer axis."""
        if self.cohort_mode == 'none':
            return pl.DataFrame({'effect_mode': ['none']})
        if self.cohort_grid_ is None or self.cohort_effect_grid_ is None:
            raise RuntimeError('ClosureHazard is not fitted.')
        data: dict[str, Any] = {'effect_period': self.cohort_grid_, 'effect_axis': [self.effect_axis] * len(self.cohort_grid_), 'risk_rows': self.cohort_counts_}
        if self.cohort_mode == 'operational_time':
            data['log_speed'] = self.cohort_effect_grid_
            data['speed_multiplier'] = self.cohort_speed_grid_
        else:
            for j in range(self.cohort_shape_rank):
                data[f'shape_coef_{j + 1}'] = self.cohort_effect_grid_[j]
            effects = self.cohort_effect_grid_.T
            for k in dwell_points:
                kk = int(np.clip(k, 2, self.d_max))
                d = np.asarray(self._shape_basis_at(kk), dtype=np.float64)
                data[f'logit_shift_k{kk}'] = effects @ d
        return pl.DataFrame(data)

class StationaryClosureHazard(ClosureHazard):

    def __init__(self, **kwargs: Any) -> None:
        kwargs['cohort_mode'] = 'none'
        super().__init__(**kwargs)

class OperationalTimeClosureHazard(ClosureHazard):

    def __init__(self, **kwargs: Any) -> None:
        kwargs['cohort_mode'] = 'operational_time'
        super().__init__(**kwargs)

class CohortVaryingClosureHazard(ClosureHazard):

    def __init__(self, **kwargs: Any) -> None:
        kwargs['cohort_mode'] = 'varying_shape'
        super().__init__(**kwargs)

def current_dwell(df: pl.DataFrame, age_col: str, lift_d_max: int, *, max_elapsed_guard: int | None=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    age = _as_integer_period(df, age_col, name='claim age')
    if np.any(age < 1):
        raise ValueError(f'{age_col!r} must be >=1; first open snapshot convention is age 1.')
    if max_elapsed_guard is not None and np.any(age > int(max_elapsed_guard)):
        raise ValueError(f'{int(np.sum(age > int(max_elapsed_guard))):,} rows exceed max_elapsed_guard={int(max_elapsed_guard)} periods; max observed age={int(age.max())}.')
    w_actual = age.astype(np.int64)
    w_model = np.clip(w_actual, 1, int(lift_d_max)).astype(np.float64)
    k0 = w_actual + 1
    return (w_actual, w_model, k0.astype(np.int64))

class SurvivalIntegrated:
    """composer with independent lift and hazard support horizons."""

    def __init__(self, *, base: BaseSeverity, lift: BaseDwellLift, hazard: BaseClosureHazard, periods: PeriodColumns, tail_mode: str='extend', terminal_lift_scale: float=1.0, max_elapsed_guard: int | None=None) -> None:
        if lift.d_max is None or hazard.d_max is None:
            raise ValueError('Both strategies must resolve support before composing.')
        self.base = base
        self.lift_model = lift
        self.hazard_model = hazard
        self.periods = periods
        self.lift_d_max = int(lift.d_max)
        self.hazard_d_max = int(hazard.d_max)
        self.d_max = self.lift_d_max
        if tail_mode not in ('extend', 'terminal'):
            raise ValueError("tail_mode must be 'extend' or 'terminal'.")
        self.tail_mode = tail_mode
        self.terminal_lift_scale = float(terminal_lift_scale)
        self.max_elapsed_guard = int(max_elapsed_guard) if max_elapsed_guard is not None else 4 * max(self.lift_d_max, self.hazard_d_max)

    def integrate_multiplier(self, df, base_pred, lift=None, hazard=None):
        lift = lift or self.lift_model
        hazard = hazard or self.hazard_model
        base = _positive_vector(base_pred, df.height, 'base_pred')
        ld = int(lift.d_max)
        hd = int(hazard.d_max)
        w_actual, w_model, k0 = current_dwell(df, self.periods.age, ld, max_elapsed_guard=self.max_elapsed_guard)
        context = hazard.scoring_context(df, base)
        lift_groups = None
        if getattr(lift, 'group_col', None) is not None:
            lift_groups = _group_values(df, lift.group_col, getattr(lift, 'group_missing_label', '__MISSING__'))
        try:
            grid = lift.lift_grid(w_model, group_values=lift_groups)
        except TypeError:
            grid = lift.lift_grid(w_model)
        n = df.height
        rows = np.arange(n)
        surv = np.ones(n)
        mult = np.zeros(n)
        if self.tail_mode == 'terminal':
            k0_term = np.clip(k0, 2, hd)
            for k in range(2, hd + 1):
                alive = k >= k0_term
                h = hazard.hazard_from_context(context, k)
                r = np.clip(k - k0_term + 1, 1, ld)
                L = grid[rows, r]
                mult += np.where(alive, surv * h * L, 0.0)
                surv = np.where(alive, surv * (1.0 - h), surv)
            return mult + surv * self.terminal_lift_scale * grid[:, ld]
        hazard_flat = np.asarray(hazard.flat_dwell_threshold(context), dtype=np.int64)
        lift_flat = k0 + ld - 1
        last_k = int(max(np.max(hazard_flat), np.max(lift_flat), hd, ld))
        start_k = int(max(2, np.min(k0)))
        for k in range(start_k, last_k + 1):
            alive = k >= k0
            h = hazard.hazard_from_context(context, k)
            r_raw = k - k0 + 1
            r_idx = np.clip(r_raw, 1, ld)
            L = grid[rows, r_idx]
            L = np.where(r_raw >= ld, self.terminal_lift_scale * L, L)
            mult += np.where(alive, surv * h * L, 0.0)
            surv = np.where(alive, surv * (1.0 - h), surv)
        return mult + surv * self.terminal_lift_scale * grid[:, ld]

    def predict_components(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        base = _positive_vector(self.base.predict(df), df.height, 'base prediction')
        mult = self.integrate_multiplier(df, base)
        w_actual, w_model, k0 = current_dwell(df, self.periods.age, self.lift_d_max, max_elapsed_guard=self.max_elapsed_guard)
        return {'base': base, 'development_multiplier': mult, 'prediction': base * mult, 'elapsed_period_actual': w_actual, 'elapsed_period_lift': w_model, 'next_closure_period_age': k0}

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return self.predict_components(df)['prediction']

    def predict_asymptotic_draws(self, df: pl.DataFrame, n_draws: int=200, rng: np.random.Generator | None=None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        base = _positive_vector(self.base.predict(df), df.height, 'base prediction')
        out = np.empty((int(n_draws), df.height), dtype=np.float64)
        for i in range(int(n_draws)):
            out[i] = base * self.integrate_multiplier(df, base, lift=self.lift_model.draw(rng), hazard=self.hazard_model.draw(rng))
        return out

    def tail_sensitivity(self, df: pl.DataFrame, scales: Sequence[float]=(0.7, 0.85, 1.0, 1.15, 1.3)) -> dict[float, float]:
        base = _positive_vector(self.base.predict(df), df.height, 'base prediction')
        held = self.terminal_lift_scale
        out: dict[float, float] = {}
        try:
            for s in scales:
                self.terminal_lift_scale = float(s)
                out[float(s)] = float(np.sum(base * self.integrate_multiplier(df, base)))
        finally:
            self.terminal_lift_scale = held
        return out

    def integration_horizon(self, df: pl.DataFrame) -> dict[str, int]:
        base = _positive_vector(self.base.predict(df), df.height, 'base prediction')
        context = self.hazard_model.scoring_context(df, base)
        _, _, k0 = current_dwell(df, self.periods.age, self.lift_d_max, max_elapsed_guard=self.max_elapsed_guard)
        hazard_flat = np.asarray(self.hazard_model.flat_dwell_threshold(context), dtype=np.int64)
        lift_flat = k0 + self.lift_d_max - 1
        return {'start_k': int(max(2, np.min(k0))), 'last_k': int(max(np.max(hazard_flat), np.max(lift_flat), self.hazard_d_max, self.lift_d_max)), 'max_hazard_flat_k': int(np.max(hazard_flat)), 'max_lift_flat_k': int(np.max(lift_flat))}

    def tail_diagnostics(self) -> dict[str, float | int | str]:
        return {'lift_d_max': int(self.lift_d_max), 'hazard_d_max': int(self.hazard_d_max), 'lift_terminal_historical_share': float(getattr(self.lift_model, 'terminal_historical_weight_share_', 0.0) or 0.0), 'hazard_terminal_historical_share': float(getattr(self.hazard_model, 'terminal_historical_weight_share_', 0.0) or 0.0), 'tail_mode': self.tail_mode}

def fit_survival_integrated(*, base: BaseSeverity, closed_itd: pl.DataFrame, target_col: str, full_risk_panel: pl.DataFrame, dwell_lift: BaseDwellLift, closure_hazard: BaseClosureHazard, periods: PeriodColumns=PeriodColumns(), base_pred_closed: np.ndarray | None=None, base_pred_risk: np.ndarray | None=None, tail_mode: str='extend', terminal_lift_scale: float=1.0, max_elapsed_guard: int | None=None) -> SurvivalIntegrated:
    """Fit independent lift/hazard strategies around a frozen severity base."""
    if not isinstance(dwell_lift, BaseDwellLift):
        raise TypeError('dwell_lift must implement BaseDwellLift.')
    if not isinstance(closure_hazard, BaseClosureHazard):
        raise TypeError('closure_hazard must implement BaseClosureHazard.')
    for obj, name in ((dwell_lift, 'dwell_lift'), (closure_hazard, 'closure_hazard')):
        if hasattr(obj, 'periods') and obj.periods != periods:
            raise ValueError(f'{name}.periods must match periods=.')
    if base_pred_closed is None:
        base_pred_closed = base.predict(closed_itd)
    base_pred_closed = _positive_vector(base_pred_closed, closed_itd.height, 'base_pred_closed')
    dwell_lift.fit(closed_itd, target_col, base_pred_closed)
    if dwell_lift.d_max is None:
        raise RuntimeError('DwellLift did not resolve d_max.')
    closure_hazard.set_d_max(int(dwell_lift.d_max))
    if closure_hazard.use_log_base:
        if base_pred_risk is None:
            base_pred_risk = base.predict(full_risk_panel)
        base_pred_risk = _positive_vector(base_pred_risk, full_risk_panel.height, 'base_pred_risk')
    closure_hazard.fit(full_risk_panel, base_pred_risk)
    if closure_hazard.d_max is None:
        raise RuntimeError('ClosureHazard did not resolve d_max.')
    return SurvivalIntegrated(base=base, lift=dwell_lift, hazard=closure_hazard, periods=periods, tail_mode=tail_mode, terminal_lift_scale=terminal_lift_scale, max_elapsed_guard=max_elapsed_guard)

def operational_time_twins(*, hazard_kwargs: dict[str, Any]) -> tuple[OperationalTimeClosureHazard, OperationalTimeClosureHazard]:
    """Construct report-period and valuation-period operational-time twins."""
    return (OperationalTimeClosureHazard(effect_axis='report_period', **hazard_kwargs), OperationalTimeClosureHazard(effect_axis='valuation_period', **hazard_kwargs))

def compare_operational_time_axes(report_period_model: SurvivalIntegrated, valuation_period_model: SurvivalIntegrated, score_frame: pl.DataFrame) -> pl.DataFrame:
    """Per-claim sensitivity to report-vs-valuation-period attribution."""
    a = report_period_model.predict_components(score_frame)
    b = valuation_period_model.predict_components(score_frame)
    return score_frame.select([CLAIM_ID]).with_columns(pl.Series('base', a['base']), pl.Series('report_period_multiplier', a['development_multiplier']), pl.Series('valuation_period_multiplier', b['development_multiplier']), pl.Series('multiplier_ratio', a['development_multiplier'] / b['development_multiplier']), pl.Series('report_period_prediction', a['prediction']), pl.Series('valuation_period_prediction', b['prediction']))

def cluster_bootstrap(*, model: SurvivalIntegrated, closed_itd: pl.DataFrame, target_col: str, full_risk_panel: pl.DataFrame, score_frame: pl.DataFrame, n_boot: int=200, rng: np.random.Generator | None=None, base_pred_closed: np.ndarray | None=None, base_pred_risk: np.ndarray | None=None) -> np.ndarray:
    """Joint claim bootstrap with lift/hazard support pinned independently."""
    rng = rng or np.random.default_rng()
    base = model.base
    lift_proto = model.lift_model
    hazard_proto = model.hazard_model
    if lift_proto.cluster_col != hazard_proto.cluster_col:
        raise ValueError('Joint bootstrap requires a shared cluster_col.')
    id_col = lift_proto.cluster_col
    if base_pred_closed is None:
        base_pred_closed = base.predict(closed_itd)
    base_pred_closed = _positive_vector(base_pred_closed, closed_itd.height, 'base_pred_closed')
    if hazard_proto.use_log_base:
        if base_pred_risk is None:
            base_pred_risk = base.predict(full_risk_panel)
        base_pred_risk = _positive_vector(base_pred_risk, full_risk_panel.height, 'base_pred_risk')
    closed = closed_itd.with_columns(pl.Series(_BOOT_BASE, base_pred_closed))
    risk = full_risk_panel
    if hazard_proto.use_log_base:
        risk = risk.with_columns(pl.Series(_BOOT_BASE, base_pred_risk))
    score_base = _positive_vector(base.predict(score_frame), score_frame.height, 'score base prediction')
    out = np.empty((int(n_boot), score_frame.height), dtype=float)
    for i in range(int(n_boot)):
        b_closed, b_risk = _joint_stratified_resample(closed, risk, rng, id_col=id_col)
        lift = lift_proto.spawn_for_refit(d_max=model.lift_d_max, suppress_diagnostics=True)
        hazard = hazard_proto.spawn_for_refit(d_max=model.hazard_d_max, suppress_diagnostics=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            lift.fit(b_closed, target_col, b_closed[_BOOT_BASE].to_numpy())
            hazard.fit(b_risk, b_risk[_BOOT_BASE].to_numpy() if hazard_proto.use_log_base else None)
        composer = SurvivalIntegrated(base=base, lift=lift, hazard=hazard, periods=model.periods, tail_mode=model.tail_mode, terminal_lift_scale=model.terminal_lift_scale, max_elapsed_guard=model.max_elapsed_guard)
        out[i] = score_base * composer.integrate_multiplier(score_frame, score_base)
    return out

def replay_closed(model: SurvivalIntegrated, closed_itd: pl.DataFrame, target_col: str, by: Sequence[str]=()) -> pl.DataFrame:
    """Replay historical open snapshots under the user-provided age axis."""
    comp = model.predict_components(closed_itd)
    frame = closed_itd.select([*by, target_col]).with_columns(pl.Series('elapsed_period', comp['elapsed_period_actual']).cast(pl.Int64), pl.Series('base', comp['base']), pl.Series('multiplier', comp['development_multiplier']), pl.Series('prediction', comp['prediction']))
    return frame.group_by([*by, 'elapsed_period']).agg(pl.len().alias('n_rows'), pl.col(target_col).sum().alias('actual'), pl.col('base').sum().alias('base_total'), pl.col('prediction').sum().alias('predicted'), pl.col('multiplier').mean().alias('mean_multiplier')).with_columns((pl.col('predicted') / pl.col('actual')).alias('pred_over_actual'), (pl.col('base_total') / pl.col('actual')).alias('base_over_actual')).sort([*by, 'elapsed_period'])

def compare_tail_modes(model: SurvivalIntegrated, score_frame: pl.DataFrame, by: Sequence[str]=()) -> pl.DataFrame:
    """Compare extended-clock and compatibility terminal tails by period age."""
    common = dict(base=model.base, lift=model.lift_model, hazard=model.hazard_model, periods=model.periods, terminal_lift_scale=model.terminal_lift_scale, max_elapsed_guard=model.max_elapsed_guard)
    ext = SurvivalIntegrated(tail_mode='extend', **common)
    term = SurvivalIntegrated(tail_mode='terminal', **common)
    base = _positive_vector(model.base.predict(score_frame), score_frame.height, 'base')
    me = ext.integrate_multiplier(score_frame, base)
    mt = term.integrate_multiplier(score_frame, base)
    age = _as_integer_period(score_frame, model.periods.age, name='claim age')
    frame = score_frame.select(list(by)).with_columns(pl.Series('elapsed_period', age), pl.Series('base', base), pl.Series('mult_extend', me), pl.Series('mult_terminal', mt), pl.Series('pred_extend', base * me), pl.Series('pred_terminal', base * mt))
    return frame.group_by([*by, 'elapsed_period']).agg(pl.len().alias('n_rows'), pl.col('base').sum().alias('base_total'), pl.col('pred_extend').sum().alias('pred_extend'), pl.col('pred_terminal').sum().alias('pred_terminal'), pl.col('mult_extend').mean().alias('mean_mult_extend'), pl.col('mult_terminal').mean().alias('mean_mult_terminal')).with_columns((pl.col('pred_extend') / pl.col('pred_terminal')).alias('extend_over_terminal')).sort([*by, 'elapsed_period'])

# =============================================================================
# Version 14 transition-state extensions and evaluation
# =============================================================================

from typing import Callable
import itertools

LAG_FEATURES = ("lag_log_base_ratio", "lag_periods_stable", "lag_has_prior")


def _standardize_columns(X: np.ndarray, sw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted centering/scaling for custom likelihood paths."""
    w = sw / max(float(sw.sum()), 1e-12)
    mean = (X * w[:, None]).sum(axis=0)
    var = ((X - mean) ** 2 * w[:, None]).sum(axis=0)
    scale = np.sqrt(np.maximum(var, 0.0))
    scale = np.where(scale > 1e-8, scale, 1.0)
    return (X - mean) / scale, mean, scale


def _soft_clamp(x: np.ndarray, lo: float, hi: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Compact C1 clamp and derivative.

    For positive ``width`` the transition bands are finite and the output is
    exactly constant outside [lo, hi], preserving the composer's exact
    geometric-tail identity.  Widths large enough to make the lower and upper
    transition bands overlap are rejected.
    """
    w = float(width)
    if w <= 0.0:
        y = np.clip(x, lo, hi)
        d = ((np.asarray(x) > lo) & (np.asarray(x) < hi)).astype(np.float64)
        return y, d
    if hi <= lo:
        raise ValueError("soft-clamp upper bound must exceed lower bound.")
    if 2.0 * w > (hi - lo):
        raise ValueError(
            "warp_clamp_width is too large: lower and upper compact transition bands overlap. "
            "Require 2 * width <= hi - lo on the log-period scale."
        )
    x = np.asarray(x, dtype=np.float64)
    y = x.copy()
    d = np.ones_like(x)
    t = (x - lo) / w
    lb = (t >= 0.0) & (t <= 1.0)
    y[lb] = lo + w * (t[lb] ** 2) * (2.0 - t[lb])
    d[lb] = 4.0 * t[lb] - 3.0 * t[lb] ** 2
    low = t < 0.0
    y[low] = lo
    d[low] = 0.0
    u = (hi - x) / w
    ub = (u >= 0.0) & (u <= 1.0)
    y[ub] = hi - w * (u[ub] ** 2) * (2.0 - u[ub])
    d[ub] = 4.0 * u[ub] - 3.0 * u[ub] ** 2
    high = u < 0.0
    y[high] = hi
    d[high] = 0.0
    return y, d


def _as_int_series(df: pl.DataFrame, col: str) -> np.ndarray:
    return _as_integer_period(df, col, name=col).astype(np.int64)


def derive_lagged_state(
    frame: pl.DataFrame,
    base_pred: np.ndarray,
    *,
    age_col: str,
    claim_col: str = CLAIM_ID,
    change_tol: float = 0.05,
) -> pl.DataFrame:
    """Append transition-state features while preserving input row order.

    ``lag_periods_stable`` is measured on the supplied age axis, not by number
    of observed rows, so panel gaps count as elapsed periods.
    """
    base = _positive_vector(base_pred, frame.height, "base_pred for lag derivation")
    return (
        frame.with_row_index("_row")
        .with_columns(
            pl.Series("_lb", np.log(base)),
            _period_expr(age_col).alias("_age_lag"),
        )
        .sort([claim_col, "_age_lag"])
        .with_columns(
            (pl.col("_lb") - pl.col("_lb").shift(1).over(claim_col)).alias("_ratio_raw")
        )
        .with_columns(
            pl.col("_ratio_raw").is_not_null().cast(pl.Float64).alias("lag_has_prior"),
            pl.col("_ratio_raw").fill_null(0.0).alias("lag_log_base_ratio"),
        )
        .with_columns(
            (pl.col("lag_log_base_ratio").abs() > float(change_tol)).cast(pl.Int64).alias("_chg"),
            pl.col("_age_lag").min().over(claim_col).alias("_first_age"),
        )
        .with_columns(
            pl.when(pl.col("_chg") == 1).then(pl.col("_age_lag")).otherwise(None).alias("_chg_age")
        )
        .with_columns(pl.col("_chg_age").forward_fill().over(claim_col).alias("_last_chg_age"))
        .with_columns(
            pl.when(pl.col("lag_has_prior") == 0.0)
            .then(0.0)
            .otherwise(
                (pl.col("_age_lag") - pl.col("_last_chg_age").fill_null(pl.col("_first_age"))).cast(pl.Float64)
            )
            .alias("lag_periods_stable")
        )
        .sort("_row")
        .drop(["_row", "_lb", "_age_lag", "_ratio_raw", "_chg", "_first_age", "_chg_age", "_last_chg_age"])
    )


_CoreClosureHazard = ClosureHazard


class ClosureHazard(_CoreClosureHazard):
    """Closure hazard with optional lagged transition state and compact clock warp."""

    def __init__(
        self,
        *,
        lagged_state: bool = False,
        lag_change_tol: float = 0.05,
        lag_ridge: float = 1.0,
        warp_clamp_width: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.lagged_state = bool(lagged_state)
        self.lag_change_tol = float(lag_change_tol)
        if lag_ridge < 0:
            raise ValueError("lag_ridge must be non-negative.")
        self.lag_ridge = float(lag_ridge)
        if warp_clamp_width < 0:
            raise ValueError("warp_clamp_width must be non-negative (0 = hard clip).")
        self.warp_clamp_width = float(warp_clamp_width)
        super().__init__(**kwargs)
        if self.lagged_state:
            if not self.use_log_base:
                raise ValueError("lagged_state=True requires use_log_base=True.")
            if self.cohort_mode == "operational_time":
                warnings.warn(
                    "lagged_state=True with operational_time couples a within-claim transition clock "
                    "to the warped age clock; inspect sensitivity to the alternative hazard modes.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            for f in LAG_FEATURES:
                if f not in self.features:
                    self.features.append(f)
        self.n_first_snapshot_rows_: int | None = None
        self.scoring_first_snapshot_share_: float | None = None
        self.lag_center_: dict[str, float] | None = None

    def _with_lags(self, frame: pl.DataFrame, base_pred: np.ndarray, *, scoring: bool) -> pl.DataFrame:
        if not self.lagged_state:
            return frame
        out = derive_lagged_state(
            frame,
            base_pred,
            age_col=self.periods.age,
            claim_col=self.cluster_col,
            change_tol=self.lag_change_tol,
        )
        if scoring:
            if self.lag_center_ is None:
                raise RuntimeError("lagged_state hazard has no lag_center_; fit before scoring.")
            center = self.lag_center_
        else:
            hp = out.filter(pl.col("lag_has_prior") == 1.0)
            center = {
                "lag_log_base_ratio": float(hp["lag_log_base_ratio"].mean()) if hp.height else 0.0,
                "lag_periods_stable": float(hp["lag_periods_stable"].mean()) if hp.height else 0.0,
            }
            self.lag_center_ = center
        out = out.with_columns(
            pl.when(pl.col("lag_has_prior") == 1.0)
            .then(pl.col("lag_log_base_ratio") - center["lag_log_base_ratio"])
            .otherwise(0.0)
            .alias("lag_log_base_ratio"),
            pl.when(pl.col("lag_has_prior") == 1.0)
            .then(pl.col("lag_periods_stable") - center["lag_periods_stable"])
            .otherwise(0.0)
            .alias("lag_periods_stable"),
        )
        first_share = float(1.0 - out["lag_has_prior"].mean())
        if scoring:
            self.scoring_first_snapshot_share_ = first_share
            if first_share > 0.95 and out.height > 10:
                warnings.warn(
                    f"{first_share:.0%} of scoring rows have no prior snapshot. lagged_state hazards expect "
                    "panel-shaped scoring frames; current-only scoring reduces the lag block to its first-snapshot state.",
                    RuntimeWarning,
                    stacklevel=4,
                )
        else:
            self.n_first_snapshot_rows_ = int(round(first_share * out.height))
        return out

    def _risk_set(self, panel: pl.DataFrame, base_pred: np.ndarray | None) -> pl.DataFrame:
        if self.lagged_state:
            if base_pred is None:
                raise ValueError("base_pred is required for lagged_state derivation.")
            panel = self._with_lags(panel, base_pred, scoring=False)
        return super()._risk_set(panel, base_pred)

    def static_linear_predictor(self, df: pl.DataFrame, base_pred: np.ndarray | None = None) -> np.ndarray:
        if self.lagged_state:
            if base_pred is None:
                raise ValueError("base_pred is required for lagged_state scoring.")
            df = self._with_lags(df, base_pred, scoring=True)
        return super().static_linear_predictor(df, base_pred)

    def _config(self) -> dict[str, Any]:
        cfg = super()._config()
        cfg["features"] = [f for f in self.features if f not in LAG_FEATURES]
        cfg.update(
            lagged_state=self.lagged_state,
            lag_change_tol=self.lag_change_tol,
            lag_ridge=self.lag_ridge,
            warp_clamp_width=self.warp_clamp_width,
        )
        return cfg

    def summary(self) -> dict[str, Any]:
        out = super().summary()
        out.update(
            lagged_state=self.lagged_state,
            lag_change_tol=float(self.lag_change_tol),
            lag_ridge=float(self.lag_ridge),
            warp_clamp_width=float(self.warp_clamp_width),
            lag_center_ratio=float(self.lag_center_["lag_log_base_ratio"]) if self.lag_center_ else np.nan,
            lag_center_stable=float(self.lag_center_["lag_periods_stable"]) if self.lag_center_ else np.nan,
            training_first_snapshot_rows=float(self.n_first_snapshot_rows_ or 0),
            scoring_first_snapshot_share=float(
                self.scoring_first_snapshot_share_ if self.scoring_first_snapshot_share_ is not None else np.nan
            ),
        )
        if self.lagged_state and self.feature_coef_ is not None:
            for name in LAG_FEATURES:
                if name in self.features:
                    out[f"coef_{name}"] = float(self.feature_coef_[self.features.index(name)])
        return out

    def hazard_from_context(self, context: dict[str, np.ndarray], k: np.ndarray | int) -> np.ndarray:
        if self.cohort_mode != "operational_time" or self.warp_clamp_width <= 0.0:
            return super().hazard_from_context(context, k)
        eta = np.asarray(context["eta_static"], dtype=np.float64)
        effects = np.asarray(self._effects_at_k(context, k), dtype=np.float64)
        k_arr = np.broadcast_to(np.asarray(k, dtype=np.float64), eta.shape)
        lk, _ = _soft_clamp(
            np.log(np.maximum(k_arr, 2.0)) + effects,
            np.log(2.0),
            np.log(float(self.d_max)),
            self.warp_clamp_width,
        )
        return _expit(eta + self._baseline_from_logk(lk))


class StationaryClosureHazard(ClosureHazard):
    def __init__(self, **kwargs: Any) -> None:
        kwargs["cohort_mode"] = "none"
        super().__init__(**kwargs)


class OperationalTimeClosureHazard(ClosureHazard):
    def __init__(self, **kwargs: Any) -> None:
        kwargs["cohort_mode"] = "operational_time"
        super().__init__(**kwargs)


class CohortVaryingClosureHazard(ClosureHazard):
    def __init__(self, **kwargs: Any) -> None:
        kwargs["cohort_mode"] = "varying_shape"
        super().__init__(**kwargs)


# =============================================================================
# Cohort-surface evaluation
# =============================================================================


def replay_surface(
    model: SurvivalIntegrated,
    closed_itd: pl.DataFrame,
    target_col: str,
    *,
    n_deciles: int = 10,
    decile_within: str = "cohort_age",
    decile_source: str = "model",
    eval_mask: np.ndarray | None = None,
) -> pl.DataFrame:
    """Open-survivor calibration by cohort, age and severity stratum."""
    if decile_within not in ("cohort_age", "age", "global"):
        raise ValueError("decile_within must be 'cohort_age', 'age' or 'global'.")
    if decile_source not in ("model", "base"):
        raise ValueError("decile_source must be 'model' or 'base'.")
    comp = model.predict_components(closed_itd)
    p = model.periods
    frame = pl.DataFrame(
        {
            "report_period": _as_int_series(closed_itd, p.report_period),
            "elapsed_age": np.asarray(comp["elapsed_period_actual"], dtype=np.int64),
            "base": comp["base"],
            "prediction": comp["prediction"],
            target_col: closed_itd[target_col].to_numpy().astype(np.float64),
        }
    )
    if eval_mask is not None:
        m = np.asarray(eval_mask, dtype=bool).reshape(-1)
        if len(m) != frame.height:
            raise ValueError("eval_mask length must equal closed_itd height.")
        frame = frame.filter(pl.Series(m))
    key = {"cohort_age": ["report_period", "elapsed_age"], "age": ["elapsed_age"], "global": []}[decile_within]
    rank_col = "prediction" if decile_source == "model" else "base"
    rank_expr = pl.col(rank_col).rank(method="ordinal")
    cnt_expr = pl.len()
    if key:
        rank_expr = rank_expr.over(key)
        cnt_expr = cnt_expr.over(key)
    frame = frame.with_columns(
        ((((rank_expr - 1) * n_deciles) // cnt_expr) + 1).cast(pl.Int64).alias("decile")
    )
    return (
        frame.group_by(["report_period", "elapsed_age", "decile"])
        .agg(
            pl.len().alias("n_rows"),
            pl.col(target_col).sum().alias("actual"),
            pl.col("base").sum().alias("base_total"),
            pl.col("prediction").sum().alias("predicted"),
            pl.col("prediction").mean().alias("mean_pred"),
            pl.col("base").mean().alias("mean_base"),
            pl.col(target_col).mean().alias("mean_actual"),
        )
        .with_columns(
            (pl.col("predicted") / pl.col("actual")).alias("pred_over_actual"),
            (pl.col("base_total") / pl.col("actual")).alias("base_over_actual"),
            pl.lit(decile_source).alias("decile_source"),
        )
        .sort(["report_period", "elapsed_age", "decile"])
    )


def emergence_surface(
    model: SurvivalIntegrated,
    closed_itd: pl.DataFrame,
    target_col: str,
    *,
    ages: Sequence[int] | None = None,
    eval_report_min: int | None = None,
    eval_report_max: int | None = None,
    require_complete: bool = True,
) -> pl.DataFrame:
    """Full-cohort actuarial emergence by report cohort and age.

    T(q,w) = known ultimate for claims closed by w + predicted ultimate for
    claims still open at w.  By default an open claim must have an actual
    valuation snapshot at w.  Missing open valuations raise rather than
    silently removing a claim from the triangle column.
    """
    p = model.periods
    comp = model.predict_components(closed_itd)
    have_close = p.closure_age is not None and p.closure_age in closed_itd.columns
    if not have_close:
        warnings.warn(
            "emergence_surface: closure_age column absent; using last open age + 1.",
            RuntimeWarning,
            stacklevel=2,
        )
    frame = pl.DataFrame(
        {
            CLAIM_ID: closed_itd[CLAIM_ID],
            "report_period": _as_int_series(closed_itd, p.report_period),
            "age": np.asarray(comp["elapsed_period_actual"], dtype=np.int64),
            "prediction": comp["prediction"],
            target_col: closed_itd[target_col].to_numpy().astype(np.float64),
        }
    )
    if have_close:
        frame = frame.with_columns(pl.Series("close_age", _as_int_series(closed_itd, p.closure_age)))
    else:
        frame = frame.with_columns((pl.col("age").max().over(CLAIM_ID) + 1).alias("close_age"))
    if eval_report_min is not None:
        frame = frame.filter(pl.col("report_period") >= int(eval_report_min))
    if eval_report_max is not None:
        frame = frame.filter(pl.col("report_period") <= int(eval_report_max))
    if frame.height == 0:
        return pl.DataFrame(
            schema={
                "report_period": pl.Int64,
                "elapsed_age": pl.Int64,
                "n_open": pl.Int64,
                "n_closed": pl.Int64,
                "open_predicted": pl.Float64,
                "closed_actual": pl.Float64,
                "emerged": pl.Float64,
                "cohort_ultimate": pl.Float64,
                "emerged_over_ultimate": pl.Float64,
            }
        )
    claims = frame.group_by([CLAIM_ID, "report_period"]).agg(
        pl.col(target_col).first().alias("ultimate"),
        pl.col("close_age").first().alias("close_age"),
    )
    cohort_ult = claims.group_by("report_period").agg(pl.col("ultimate").sum().alias("cohort_ultimate"))
    if ages is None:
        ages = list(range(1, int(max(frame["age"].max(), claims["close_age"].max())) + 1))
    rows: list[pl.DataFrame] = []
    for w0 in ages:
        w = int(w0)
        observed_open = frame.filter(pl.col("age") == w).group_by("report_period").agg(
            pl.len().alias("n_open"),
            pl.col("prediction").sum().alias("open_predicted"),
        )
        expected_open = claims.filter(pl.col("close_age") > w).group_by("report_period").agg(
            pl.len().alias("n_expected_open")
        )
        completeness = (
            cohort_ult.select("report_period")
            .join(expected_open, on="report_period", how="left")
            .join(observed_open.select(["report_period", "n_open"]), on="report_period", how="left")
            .with_columns(
                pl.col("n_expected_open").fill_null(0),
                pl.col("n_open").fill_null(0),
            )
            .with_columns((pl.col("n_expected_open") - pl.col("n_open")).alias("n_missing_open"))
        )
        missing = completeness.filter(pl.col("n_missing_open") > 0)
        if missing.height:
            total_missing = int(missing["n_missing_open"].sum())
            msg = (
                f"emergence_surface age={w}: {total_missing:,} claims are expected to be open "
                "but have no valuation snapshot at that age."
            )
            if require_complete:
                raise ValueError(msg + " Set require_complete=False only for diagnostic use.")
            warnings.warn(msg + " Those claims are omitted from the open prediction term.", RuntimeWarning, stacklevel=2)
        closed_w = claims.filter(pl.col("close_age") <= w).group_by("report_period").agg(
            pl.len().alias("n_closed"),
            pl.col("ultimate").sum().alias("closed_actual"),
        )
        rows.append(
            cohort_ult.join(observed_open, on="report_period", how="left")
            .join(closed_w, on="report_period", how="left")
            .with_columns(pl.lit(w).alias("elapsed_age"))
        )
    return (
        pl.concat(rows, how="vertical_relaxed")
        .with_columns(
            [pl.col(c).fill_null(0) for c in ("n_open", "open_predicted", "n_closed", "closed_actual")]
        )
        .with_columns((pl.col("open_predicted") + pl.col("closed_actual")).alias("emerged"))
        .with_columns((pl.col("emerged") / pl.col("cohort_ultimate")).alias("emerged_over_ultimate"))
        .select(
            [
                "report_period",
                "elapsed_age",
                "n_open",
                "n_closed",
                "open_predicted",
                "closed_actual",
                "emerged",
                "cohort_ultimate",
                "emerged_over_ultimate",
            ]
        )
        .sort(["report_period", "elapsed_age"])
    )


def surface_summary(surface: pl.DataFrame) -> pl.DataFrame:
    """Paired calibration/signal summary per cohort and age."""
    return (
        surface.filter(pl.col("actual") > 0)
        .group_by(["report_period", "elapsed_age"])
        .agg(
            pl.col("predicted").sum().alias("predicted"),
            pl.col("actual").sum().alias("actual"),
            pl.col("mean_pred").sort_by("decile").last().alias("_top"),
            pl.col("mean_pred").sort_by("decile").first().alias("_bot"),
            pl.col("mean_base").sort_by("decile").last().alias("_btop"),
            pl.col("mean_base").sort_by("decile").first().alias("_bbot"),
            (pl.col("pred_over_actual").log() ** 2).mean().sqrt().alias("decile_dispersion"),
            pl.col("n_rows").sum().alias("n_rows"),
            pl.col("decile").n_unique().alias("n_deciles_present"),
            pl.col("decile_source").first().alias("decile_source"),
        )
        .with_columns(
            (pl.col("predicted") / pl.col("actual")).alias("column_ratio"),
            (pl.col("_top") / pl.col("_bot")).alias("decile_spread"),
            (pl.col("_btop") / pl.col("_bbot")).alias("base_spread"),
        )
        .with_columns((pl.col("decile_spread") / pl.col("base_spread")).alias("signal_retention"))
        .drop(["_top", "_bot", "_btop", "_bbot"])
        .sort(["report_period", "elapsed_age"])
    )


def surface_score(surface: pl.DataFrame, *, min_rows: int = 30) -> dict[str, float]:
    s = surface_summary(surface)
    total = s.height
    s = s.filter(pl.col("n_rows") >= min_rows)
    out = {"cells_used": float(s.height), "cells_total": float(total)}
    if s.height == 0:
        out.update(
            decile_dispersion=np.nan,
            column_rms_log_ratio=np.nan,
            mean_decile_spread=np.nan,
            mean_signal_retention=np.nan,
        )
        return out
    out.update(
        decile_dispersion=float(s["decile_dispersion"].mean()),
        column_rms_log_ratio=float(np.sqrt(np.mean(np.log(s["column_ratio"].to_numpy()) ** 2))),
        mean_decile_spread=float(s["decile_spread"].mean()),
        mean_signal_retention=float(s["signal_retention"].mean()),
    )
    return out


@dataclass
class VintageResult:
    cutoff: int
    population: str
    surface: pl.DataFrame
    summary: pl.DataFrame
    score: dict[str, float]
    emergence: pl.DataFrame | None
    model: SurvivalIntegrated


def vintage_backtest(
    *,
    base: BaseSeverity,
    closed_itd: pl.DataFrame,
    target_col: str,
    full_risk_panel: pl.DataFrame,
    make_lift: Callable[[], BaseDwellLift],
    make_hazard: Callable[[], BaseClosureHazard],
    cutoffs: Sequence[int],
    periods: PeriodColumns = PeriodColumns(),
    valuation_col: str | None = None,
    populations: Sequence[str] = ("existing_book", "future_cohorts"),
    min_rows: int = 30,
    with_emergence: bool = True,
    **fit_kwargs: Any,
) -> list[VintageResult]:
    """Fit as of each cutoff; score full history, evaluate only post-cutoff rows."""

    def _val(df: pl.DataFrame) -> pl.DataFrame:
        if valuation_col is not None:
            return df.with_columns(_period_expr(valuation_col).alias("_val"))
        return df.with_columns(
            (_period_expr(periods.report_period) + _period_expr(periods.age) - 1).alias("_val")
        )

    closed_v = _val(closed_itd)
    risk_v = _val(full_risk_panel)
    if periods.closure_age is not None and periods.closure_age in closed_v.columns:
        closed_v = closed_v.with_columns(
            (_period_expr(periods.report_period) + _period_expr(periods.closure_age) - 1).alias("_close_val")
        )
    else:
        closed_v = closed_v.with_columns((pl.col("_val").max().over(CLAIM_ID) + 1).alias("_close_val"))
    report = _as_int_series(closed_itd, periods.report_period)
    val = closed_v["_val"].to_numpy()
    out: list[VintageResult] = []
    for cut0 in cutoffs:
        cut = int(cut0)
        train_closed = closed_v.filter(
            (pl.col("_val") <= cut) & (pl.col("_close_val") <= cut)
        ).drop(["_val", "_close_val"])
        train_risk = risk_v.filter(pl.col("_val") <= cut).drop("_val")
        if train_closed.height == 0 or train_risk.height == 0:
            warnings.warn(f"vintage {cut}: empty training set; skipped.", RuntimeWarning, stacklevel=2)
            continue
        fitted = fit_survival_integrated(
            base=base,
            closed_itd=train_closed,
            target_col=target_col,
            full_risk_panel=train_risk,
            dwell_lift=make_lift(),
            closure_hazard=make_hazard(),
            periods=periods,
            **fit_kwargs,
        )
        post = val > cut
        masks = {
            "existing_book": post & (report <= cut),
            "future_cohorts": post & (report > cut),
        }
        for pop in populations:
            if pop not in masks:
                raise ValueError("populations must be drawn from {'existing_book', 'future_cohorts'}.")
            mask = masks[pop]
            if not mask.any():
                continue
            surf = replay_surface(fitted, closed_itd, target_col, eval_mask=mask)
            emg = None
            if with_emergence:
                if pop == "existing_book":
                    emg = emergence_surface(fitted, closed_itd, target_col, eval_report_max=cut)
                else:
                    emg = emergence_surface(fitted, closed_itd, target_col, eval_report_min=cut + 1)
            out.append(
                VintageResult(
                    cutoff=cut,
                    population=pop,
                    surface=surf,
                    summary=surface_summary(surf),
                    score=surface_score(surf, min_rows=min_rows),
                    emergence=emg,
                    model=fitted,
                )
            )
    return out


@dataclass
class SelectionResult:
    grid: pl.DataFrame
    best: dict[str, Any]
    best_score: dict[str, float]


def select_smoothing(
    *,
    base: BaseSeverity,
    closed_itd: pl.DataFrame,
    target_col: str,
    full_risk_panel: pl.DataFrame,
    make_lift: Callable[..., BaseDwellLift],
    make_hazard: Callable[..., BaseClosureHazard],
    lift_grid: dict[str, Sequence[Any]],
    hazard_grid: dict[str, Sequence[Any]],
    holdout_report_min: int,
    periods: PeriodColumns = PeriodColumns(),
    objective: str = "decile_dispersion",
    spread_floor: float | None = None,
    retention_floor: float | None = 0.95,
    decile_source: str = "base",
    min_rows: int = 30,
    **fit_kwargs: Any,
) -> SelectionResult:
    """Choose smoothing using held-out conditional calibration with signal retention."""
    train_closed = closed_itd.filter(_period_expr(periods.report_period) < holdout_report_min)
    train_risk = full_risk_panel.filter(_period_expr(periods.report_period) < holdout_report_min)
    hold_closed = closed_itd.filter(_period_expr(periods.report_period) >= holdout_report_min)
    if hold_closed.height == 0:
        raise ValueError("No held-out closed rows at or after holdout_report_min.")
    l_keys, l_vals = list(lift_grid.keys()), [list(v) for v in lift_grid.values()]
    h_keys, h_vals = list(hazard_grid.keys()), [list(v) for v in hazard_grid.values()]
    rows: list[dict[str, Any]] = []
    for lp in itertools.product(*l_vals) if l_vals else [()]:
        for hp in itertools.product(*h_vals) if h_vals else [()]:
            lk = dict(zip(l_keys, lp))
            hk = dict(zip(h_keys, hp))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    fitted = fit_survival_integrated(
                        base=base,
                        closed_itd=train_closed,
                        target_col=target_col,
                        full_risk_panel=train_risk,
                        dwell_lift=make_lift(**lk),
                        closure_hazard=make_hazard(**hk),
                        periods=periods,
                        **fit_kwargs,
                    )
                sc = surface_score(
                    replay_surface(fitted, hold_closed, target_col, decile_source=decile_source),
                    min_rows=min_rows,
                )
                ok = (
                    sc["cells_used"] > 0
                    and np.isfinite(sc[objective])
                    and (
                        spread_floor is None
                        or (np.isfinite(sc["mean_decile_spread"]) and sc["mean_decile_spread"] >= spread_floor)
                    )
                    and (
                        retention_floor is None
                        or (
                            np.isfinite(sc["mean_signal_retention"])
                            and sc["mean_signal_retention"] >= retention_floor
                        )
                    )
                )
            except Exception as exc:
                sc = {
                    "decile_dispersion": np.nan,
                    "column_rms_log_ratio": np.nan,
                    "mean_decile_spread": np.nan,
                    "mean_signal_retention": np.nan,
                    "cells_used": 0.0,
                    "cells_total": 0.0,
                }
                ok = False
                warnings.warn(f"grid point {lk} {hk} failed: {exc}", RuntimeWarning, stacklevel=2)
            rows.append(
                {
                    **{f"lift.{k}": v for k, v in lk.items()},
                    **{f"hazard.{k}": v for k, v in hk.items()},
                    **sc,
                    "admissible": ok,
                }
            )
    grid = pl.DataFrame(rows)
    adm = grid.filter(pl.col("admissible") & pl.col(objective).is_not_nan())
    if adm.height == 0:
        raise RuntimeError("No admissible grid point produced a finite score.")
    best_row = adm.sort(objective).row(0, named=True)
    best = {k: v for k, v in best_row.items() if k.startswith(("lift.", "hazard."))}
    best_score = {
        k: best_row[k]
        for k in (
            "decile_dispersion",
            "column_rms_log_ratio",
            "mean_decile_spread",
            "mean_signal_retention",
            "cells_used",
            "cells_total",
        )
    }
    return SelectionResult(grid=grid, best=best, best_score=best_score)


__all__ = [
    "PeriodColumns", "BaseSeverity", "BaseDwellLift", "BaseClosureHazard",
    "ModelPredictAdapter", "PredictionColumnBase",
    "QuadraticDwellLift", "RW2DwellLift",
    "ClosureHazard", "StationaryClosureHazard", "OperationalTimeClosureHazard",
    "CohortVaryingClosureHazard",
    "SurvivalIntegrated", "current_dwell", "fit_survival_integrated",
    "operational_time_twins", "compare_operational_time_axes",
    "cluster_bootstrap", "replay_closed", "compare_tail_modes",
    "derive_lagged_state", "LAG_FEATURES",
    "replay_surface", "emergence_surface", "surface_summary", "surface_score",
    "vintage_backtest", "VintageResult",
    "select_smoothing", "SelectionResult",
]

# Keep operational-time training and scoring on the same compact clamp.
def _fit_operational_time_v14(self: ClosureHazard, risk: pl.DataFrame) -> None:
    y = risk['_event'].to_numpy().astype(np.float64)
    sw = risk['_fit_weight'].to_numpy().astype(np.float64)
    total_weight = float(sw.sum())
    k_raw = risk['_k_raw'].to_numpy().astype(np.float64)
    log_k_raw = np.log(np.maximum(k_raw, 2.0))
    Xs = self._static_design(risk)
    effect_coord = risk['_cohort'].to_numpy().astype(np.int64)
    _, effect_idx, Q, _ = self._setup_cohort_smoother(effect_coord, sw)
    Qrow = Q[effect_idx]
    Pgamma = self._penalty_matrix_gamma()
    k_start = np.clip(k_raw, 2.0, float(self.d_max))
    b0, b_static0, a0 = self._stationary_start(Xs, k_start, y, sw)
    m = Q.shape[1]
    theta0 = np.concatenate([[b0], b_static0, a0, np.zeros(m)])
    p_static = Xs.shape[1]
    sl_static = slice(1, 1 + p_static)
    sl_base = slice(1 + p_static, 1 + p_static + 3)
    sl_gamma = slice(1 + p_static + 3, None)
    log_lo, log_hi = np.log(2.0), np.log(float(self.d_max))
    # Validate width once before optimisation, including the overlap guard.
    _soft_clamp(np.array([(log_lo + log_hi) / 2]), log_lo, log_hi, self.warp_clamp_width)
    ridge_diag = np.concatenate([
        self._custom_static_penalty_diag(),
        np.full(3, self.alpha * total_weight, dtype=np.float64),
        np.full(m, self.alpha, dtype=np.float64),
    ])

    def pieces(theta: np.ndarray):
        intercept = float(theta[0])
        beta = theta[sl_static]
        a = theta[sl_base]
        gamma = theta[sl_gamma]
        speed_effect = (Q @ gamma)[effect_idx]
        lk_unclipped = log_k_raw + speed_effect
        lk_eff, dclamp = _soft_clamp(
            lk_unclipped, log_lo, log_hi, self.warp_clamp_width
        )
        B = np.column_stack([lk_eff, lk_eff ** 2, lk_eff ** 3])
        eta = intercept + (Xs @ beta if p_static else 0.0) + B @ a
        return a, gamma, lk_unclipped, lk_eff, B, eta, dclamp

    def objective(theta: np.ndarray):
        a, gamma, _, lk_eff, B, eta, dclamp = pieces(theta)
        prob = _expit(eta)
        nll = float(np.sum(sw * (np.logaddexp(0.0, eta) - y * eta)))
        ridge = 0.5 * float(np.sum(ridge_diag * theta[1:] ** 2))
        smooth = 0.5 * self.cohort_smooth_lambda * float(gamma @ Pgamma @ gamma)
        resid = sw * (prob - y)
        grad = np.zeros_like(theta)
        grad[0] = resid.sum()
        if p_static:
            grad[sl_static] = Xs.T @ resid
        grad[sl_base] = B.T @ resid
        cprime = a[0] + 2.0 * a[1] * lk_eff + 3.0 * a[2] * lk_eff ** 2
        grad[sl_gamma] = Qrow.T @ (resid * cprime * dclamp)
        grad[1:] += ridge_diag * theta[1:]
        grad[sl_gamma] += self.cohort_smooth_lambda * (Pgamma @ gamma)
        return nll + ridge + smooth, grad

    result = minimize(
        lambda t: objective(t)[0], theta0,
        jac=lambda t: objective(t)[1], method='L-BFGS-B'
    )
    if not result.success:
        warnings.warn(
            f'Operational-time hazard optimizer did not converge: {result.message}',
            RuntimeWarning, stacklevel=3,
        )
    self.optimizer_success_ = bool(result.success)
    self.optimizer_message_ = str(result.message)
    self._theta_ = np.asarray(result.x, dtype=np.float64)
    self._set_custom_theta(self._theta_)
    a, _, lk_unclipped, lk_eff, B, eta, dclamp = pieces(self._theta_)
    prob = _expit(eta)
    cprime = a[0] + 2.0 * a[1] * lk_eff + 3.0 * a[2] * lk_eff ** 2
    blocks: list[np.ndarray] = [np.ones(len(y))]
    if p_static:
        blocks.append(Xs)
    blocks.append(B)
    blocks.append(Qrow * (cprime * dclamp)[:, None])
    J = np.column_stack(blocks)
    pen = np.zeros((len(self._theta_), len(self._theta_)), dtype=np.float64)
    pen[1:, 1:] = np.diag(ridge_diag)
    pen[sl_gamma, sl_gamma] += self.cohort_smooth_lambda * Pgamma
    codes = _cluster_codes(risk[self.cluster_col].to_numpy())
    self.cov_ = self._cluster_cov_from_jacobian(
        J, prob, y, codes, pen, sample_weight=sw
    )
    hard_boundary = (lk_unclipped <= log_lo) | (lk_unclipped >= log_hi)
    self.n_boundary_rows_ = int(np.sum(hard_boundary))
    if self.warp_clamp_width <= 0.0 and self.n_boundary_rows_ > 0.25 * len(y):
        warnings.warn(
            f'{self.n_boundary_rows_:,} of {len(y):,} at-risk rows sit at the '
            'operational-time support boundary with a hard clip; consider a small '
            'positive warp_clamp_width.',
            RuntimeWarning, stacklevel=3,
        )


ClosureHazard._fit_operational_time = _fit_operational_time_v14


# -----------------------------------------------------------------------------
# Lag-aware penalties and standardized custom likelihood paths
# -----------------------------------------------------------------------------

def _lag_ridge_std_v14(self: ClosureHazard, x_scale: np.ndarray) -> np.ndarray:
    n_static = self._n_static_base() + self._n_group_params()
    out = np.zeros(n_static, dtype=np.float64)
    if not self.lagged_state or self.lag_ridge <= 0.0:
        return out
    for name in LAG_FEATURES:
        if name in self.features:
            out[self.features.index(name)] = self.lag_ridge
    return out


def _fit_none_v14(self: ClosureHazard, risk: pl.DataFrame) -> None:
    Xs = self._static_design(risk)
    B = self._baseline_design(risk['_k'].to_numpy())
    X = np.column_stack([Xs, B])
    y = risk['_event'].to_numpy().astype(np.float64)
    sw = risk['_fit_weight'].to_numpy().astype(np.float64)
    total_weight = float(sw.sum())
    lag_p2 = np.zeros(Xs.shape[1], dtype=np.float64)
    if self.lagged_state and self.lag_ridge > 0.0 and Xs.shape[1]:
        _, _, x_scale = _standardize_columns(Xs, sw)
        lag_p2 = self._lag_ridge_std(x_scale) * (x_scale ** 2) / max(total_weight, 1.0)
    if self._n_group_params() or np.any(lag_p2 > 0.0):
        p2 = np.concatenate([
            np.full(self._n_static_base(), self.alpha, dtype=np.float64),
            np.full(self._n_group_params(), self.group_penalty / max(total_weight, 1.0), dtype=np.float64),
            np.full(3, self.alpha, dtype=np.float64),
        ])
        p2[:Xs.shape[1]] += lag_p2
        model = GeneralizedLinearRegressor(
            family='binomial', link='logit', alpha=1.0, P2=p2, fit_intercept=True
        )
    else:
        model = GeneralizedLinearRegressor(
            family='binomial', link='logit', alpha=self.alpha, fit_intercept=True
        )
    model.fit(X, y, sample_weight=sw)
    coef = np.asarray(model.coef_, dtype=np.float64)
    p_static = Xs.shape[1]
    self._parse_static_coef(coef[:p_static])
    self.baseline_coef_ = coef[p_static:p_static + 3]
    self.intercept_ = float(model.intercept_)
    self._refresh_grid()
    codes = _cluster_codes(risk[self.cluster_col].to_numpy())
    prob = _expit(model.intercept_ + X @ coef)
    Xcov = np.column_stack([np.ones(len(y)), X])
    penalty = np.zeros((Xcov.shape[1], Xcov.shape[1]), dtype=np.float64)
    static_pen = self._static_penalty_diag(total_weight) + lag_p2 * total_weight
    if len(static_pen):
        penalty[1:1 + p_static, 1:1 + p_static] = np.diag(static_pen)
    bs = 1 + p_static
    penalty[bs:bs + 3, bs:bs + 3] = self.alpha * total_weight * np.eye(3)
    self.cov_ = _clustered_cov(
        Xcov,
        weights=sw * prob * (1.0 - prob),
        scores=sw * (y - prob),
        codes=codes,
        penalty_hessian=penalty,
    )
    self._theta_ = np.concatenate([[self.intercept_], coef])
    self.optimizer_success_ = True
    self.optimizer_message_ = 'glum stationary fit'


def _fit_operational_time_v14_standardized(self: ClosureHazard, risk: pl.DataFrame) -> None:
    y = risk['_event'].to_numpy().astype(np.float64)
    sw = risk['_fit_weight'].to_numpy().astype(np.float64)
    total_weight = float(sw.sum())
    k_raw = risk['_k_raw'].to_numpy().astype(np.float64)
    log_k_raw = np.log(np.maximum(k_raw, 2.0))
    Xs_raw = self._static_design(risk)
    Xs, x_mean, x_scale = (
        _standardize_columns(Xs_raw, sw)
        if Xs_raw.shape[1]
        else (Xs_raw, np.zeros(0), np.ones(0))
    )
    effect_coord = risk['_cohort'].to_numpy().astype(np.int64)
    _, effect_idx, Q, _ = self._setup_cohort_smoother(effect_coord, sw)
    Qrow = Q[effect_idx]
    Pgamma = self._penalty_matrix_gamma()
    k_start = np.clip(k_raw, 2.0, float(self.d_max))
    b0, b_static0, a0 = self._stationary_start(Xs, k_start, y, sw)
    m = Q.shape[1]
    theta0 = np.concatenate([[b0], b_static0, a0, np.zeros(m)])
    p_static = Xs.shape[1]
    sl_static = slice(1, 1 + p_static)
    sl_base = slice(1 + p_static, 1 + p_static + 3)
    sl_gamma = slice(1 + p_static + 3, None)
    log_lo, log_hi = np.log(2.0), np.log(float(self.d_max))
    _soft_clamp(np.array([(log_lo + log_hi) / 2]), log_lo, log_hi, self.warp_clamp_width)
    static_pen = (
        self._custom_static_penalty_diag() / (x_scale ** 2) + self._lag_ridge_std(x_scale)
        if p_static else self._custom_static_penalty_diag()
    )
    ridge_diag = np.concatenate([
        static_pen,
        np.full(3, self.alpha * total_weight, dtype=np.float64),
        np.full(m, self.alpha, dtype=np.float64),
    ])

    def pieces(theta: np.ndarray):
        intercept = float(theta[0])
        beta = theta[sl_static]
        a = theta[sl_base]
        gamma = theta[sl_gamma]
        speed_effect = (Q @ gamma)[effect_idx]
        lk_unclipped = log_k_raw + speed_effect
        lk_eff, dclamp = _soft_clamp(
            lk_unclipped, log_lo, log_hi, self.warp_clamp_width
        )
        B = np.column_stack([lk_eff, lk_eff ** 2, lk_eff ** 3])
        eta = intercept + (Xs @ beta if p_static else 0.0) + B @ a
        return a, gamma, lk_unclipped, lk_eff, B, eta, dclamp

    def objective(theta: np.ndarray):
        a, gamma, _, lk_eff, B, eta, dclamp = pieces(theta)
        prob = _expit(eta)
        nll = float(np.sum(sw * (np.logaddexp(0.0, eta) - y * eta)))
        ridge = 0.5 * float(np.sum(ridge_diag * theta[1:] ** 2))
        smooth = 0.5 * self.cohort_smooth_lambda * float(gamma @ Pgamma @ gamma)
        resid = sw * (prob - y)
        grad = np.zeros_like(theta)
        grad[0] = resid.sum()
        if p_static:
            grad[sl_static] = Xs.T @ resid
        grad[sl_base] = B.T @ resid
        cprime = a[0] + 2.0 * a[1] * lk_eff + 3.0 * a[2] * lk_eff ** 2
        grad[sl_gamma] = Qrow.T @ (resid * cprime * dclamp)
        grad[1:] += ridge_diag * theta[1:]
        grad[sl_gamma] += self.cohort_smooth_lambda * (Pgamma @ gamma)
        return nll + ridge + smooth, grad

    result = minimize(
        lambda t: objective(t)[0], theta0,
        jac=lambda t: objective(t)[1], method='L-BFGS-B'
    )
    if not result.success:
        warnings.warn(
            f'Operational-time hazard optimizer did not converge: {result.message}',
            RuntimeWarning, stacklevel=3,
        )
    self.optimizer_success_ = bool(result.success)
    self.optimizer_message_ = str(result.message)
    theta_std = np.asarray(result.x, dtype=np.float64)
    a, _, lk_unclipped, lk_eff, B, eta, dclamp = pieces(theta_std)
    prob = _expit(eta)
    cprime = a[0] + 2.0 * a[1] * lk_eff + 3.0 * a[2] * lk_eff ** 2
    theta = theta_std.copy()
    if p_static:
        beta_raw = theta_std[sl_static] / x_scale
        theta[sl_static] = beta_raw
        theta[0] = theta_std[0] - float(beta_raw @ x_mean)
    self._theta_ = theta
    self._set_custom_theta(self._theta_)
    blocks: list[np.ndarray] = [np.ones(len(y))]
    if p_static:
        blocks.append(Xs_raw)
    blocks.append(B)
    blocks.append(Qrow * (cprime * dclamp)[:, None])
    J = np.column_stack(blocks)
    pen = np.zeros((len(self._theta_), len(self._theta_)), dtype=np.float64)
    static_pen_raw = self._custom_static_penalty_diag() + (
        self._lag_ridge_std(x_scale) * (x_scale ** 2) if p_static else 0.0
    )
    pen_raw = np.concatenate([
        static_pen_raw,
        np.full(3, self.alpha * total_weight, dtype=np.float64),
        np.full(m, self.alpha, dtype=np.float64),
    ])
    pen[1:, 1:] = np.diag(pen_raw)
    pen[sl_gamma, sl_gamma] += self.cohort_smooth_lambda * Pgamma
    codes = _cluster_codes(risk[self.cluster_col].to_numpy())
    self.cov_ = self._cluster_cov_from_jacobian(
        J, prob, y, codes, pen, sample_weight=sw
    )
    hard_boundary = (lk_unclipped <= log_lo) | (lk_unclipped >= log_hi)
    self.n_boundary_rows_ = int(np.sum(hard_boundary))
    if self.warp_clamp_width <= 0.0 and self.n_boundary_rows_ > 0.25 * len(y):
        warnings.warn(
            f'{self.n_boundary_rows_:,} of {len(y):,} at-risk rows sit at the '
            'operational-time support boundary with a hard clip; consider a small '
            'positive warp_clamp_width.',
            RuntimeWarning, stacklevel=3,
        )


def _fit_varying_shape_v14(self: ClosureHazard, risk: pl.DataFrame) -> None:
    y = risk['_event'].to_numpy().astype(np.float64)
    sw = risk['_fit_weight'].to_numpy().astype(np.float64)
    total_weight = float(sw.sum())
    k = risk['_k'].to_numpy().astype(np.float64)
    Xs_raw = self._static_design(risk)
    Xs, x_mean, x_scale = (
        _standardize_columns(Xs_raw, sw)
        if Xs_raw.shape[1]
        else (Xs_raw, np.zeros(0), np.ones(0))
    )
    Bbase = self._baseline_design(k)
    cohort = risk['_cohort'].to_numpy().astype(np.int64)
    _, cohort_idx, Q, _ = self._setup_cohort_smoother(cohort, sw)
    Qrow = Q[cohort_idx]
    Pgamma = self._penalty_matrix_gamma()
    self._shape_basis_setup()
    Drow = self._shape_basis_at(k)
    b0, b_static0, a0 = self._stationary_start(Xs, k, y, sw)
    p_static = Xs.shape[1]
    m = Q.shape[1]
    rank = self.cohort_shape_rank
    theta0 = np.concatenate([[b0], b_static0, a0, np.zeros(rank * m, dtype=np.float64)])
    sl_static = slice(1, 1 + p_static)
    sl_base = slice(1 + p_static, 1 + p_static + 3)
    gamma_start = 1 + p_static + 3
    static_pen = (
        self._custom_static_penalty_diag() / (x_scale ** 2) + self._lag_ridge_std(x_scale)
        if p_static else self._custom_static_penalty_diag()
    )
    ridge_diag = np.concatenate([
        static_pen,
        np.full(3, self.alpha * total_weight, dtype=np.float64),
        np.full(rank * m, self.alpha, dtype=np.float64),
    ])

    def unpack_gamma(theta: np.ndarray) -> np.ndarray:
        return theta[gamma_start:].reshape(rank, m)

    def objective(theta: np.ndarray):
        intercept = theta[0]
        beta = theta[sl_static]
        a = theta[sl_base]
        gamma = unpack_gamma(theta)
        s_grid = np.vstack([Q @ gamma[j] for j in range(rank)])
        s_row = s_grid[:, cohort_idx].T
        varying = np.sum(s_row * Drow, axis=1)
        eta = intercept + Xs @ beta + Bbase @ a + varying
        prob = _expit(eta)
        nll = float(np.sum(sw * (np.logaddexp(0.0, eta) - y * eta)))
        smooth = 0.5 * self.cohort_smooth_lambda * sum(float(g @ Pgamma @ g) for g in gamma)
        ridge = 0.5 * float(np.sum(ridge_diag * theta[1:] ** 2))
        resid = sw * (prob - y)
        grad = np.zeros_like(theta)
        grad[0] = resid.sum()
        if p_static:
            grad[sl_static] = Xs.T @ resid
        grad[sl_base] = Bbase.T @ resid
        for j in range(rank):
            sl = slice(gamma_start + j * m, gamma_start + (j + 1) * m)
            grad[sl] = Qrow.T @ (resid * Drow[:, j])
            grad[sl] += self.cohort_smooth_lambda * (Pgamma @ gamma[j])
        grad[1:] += ridge_diag * theta[1:]
        return nll + ridge + smooth, grad

    result = minimize(
        lambda t: objective(t)[0], theta0,
        jac=lambda t: objective(t)[1], method='L-BFGS-B'
    )
    if not result.success:
        warnings.warn(
            f'Varying-shape hazard optimizer did not fully converge: {result.message}',
            RuntimeWarning, stacklevel=3,
        )
    self.optimizer_success_ = bool(result.success)
    self.optimizer_message_ = str(result.message)
    theta_std = np.asarray(result.x, dtype=np.float64)
    intercept = theta_std[0]
    beta = theta_std[sl_static]
    a = theta_std[sl_base]
    gamma = unpack_gamma(theta_std)
    s_grid = np.vstack([Q @ gamma[j] for j in range(rank)])
    s_row = s_grid[:, cohort_idx].T
    varying = np.sum(s_row * Drow, axis=1)
    eta = intercept + Xs @ beta + Bbase @ a + varying
    prob = _expit(eta)
    theta = theta_std.copy()
    if p_static:
        beta_raw = theta_std[sl_static] / x_scale
        theta[sl_static] = beta_raw
        theta[0] = theta_std[0] - float(beta_raw @ x_mean)
    self._theta_ = theta
    self._set_custom_theta(self._theta_)
    Jparts = [np.ones((len(y), 1)), Xs_raw, Bbase]
    for j in range(rank):
        Jparts.append(Qrow * Drow[:, j][:, None])
    J = np.column_stack(Jparts)
    pen = np.zeros((len(theta), len(theta)), dtype=np.float64)
    static_pen_raw = self._custom_static_penalty_diag() + (
        self._lag_ridge_std(x_scale) * (x_scale ** 2) if p_static else 0.0
    )
    ridge_raw = np.concatenate([
        static_pen_raw,
        np.full(3, self.alpha * total_weight, dtype=np.float64),
        np.full(rank * m, self.alpha, dtype=np.float64),
    ])
    pen[1:, 1:] = np.diag(ridge_raw)
    for j in range(rank):
        sl = slice(gamma_start + j * m, gamma_start + (j + 1) * m)
        pen[sl, sl] += self.cohort_smooth_lambda * Pgamma
    codes = _cluster_codes(risk[self.cluster_col].to_numpy())
    self.cov_ = self._cluster_cov_from_jacobian(
        J, prob, y, codes, pen, sample_weight=sw
    )


ClosureHazard._lag_ridge_std = _lag_ridge_std_v14
ClosureHazard._fit_none = _fit_none_v14
ClosureHazard._fit_operational_time = _fit_operational_time_v14_standardized
ClosureHazard._fit_varying_shape = _fit_varying_shape_v14

