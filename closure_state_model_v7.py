"""Closure State Model v7 — standalone.

Absorbing flag activations + destination-aware first-closure hazard + abstract
terminal outcome + Rao-Blackwellized forward composition.

This file is intentionally self-contained with respect to the Closure State
Model codebase: it does not import any earlier Closure State Model version or
a separate composition engine. Runtime dependencies are only NumPy, Polars, scikit-learn, glum, and the Python standard library.

v7 design
---------
The implementation exposes one canonical simulation configuration and one
Rao-Blackwellized composition engine. History is always derived before current
rows are selected. Low-level prepared-row methods exist for replay and testing,
while ``predict_current(history)`` is the intended current-book scoring API.

The implementation keeps the statistical architecture explicit: absorbing state
transitions, activation-time history, destination-aware closure, an abstract
terminal model, adaptive Monte Carlo over flag paths, and exact conditional
integration over closure timing.

Statistical architecture
------------------------
1. Each claim state is a vector of absorbing binary ever-activated flags.
2. One 0->1 activation hazard is fit for each still-off flag.
3. First closure is destination-aware:
       P(S_{t+1}, close | H_t)
       = P(S_{t+1} | H_t) P(close | H_t, S_{t+1}).
4. Activation-time history is represented by first-observed activation ages,
   explicit left-censoring indicators, time-since-activation clocks, a recent
   activation count, and optional named order features.
5. The default terminal severity model is Tweedie/log-linear in the current
   state, static/terminal features, and future activations before closure.
6. Forward composition samples only flag paths. Closure timing is integrated
   exactly conditional on each sampled flag path (Rao-Blackwellization).
7. Path counts can adapt per claim using Monte-Carlo SE/CV targets.
8. Activation uniforms are counter-keyed by
       (global seed, claim id, path index, next claim age, flag index),
   yielding deterministic, batch-invariant, age-aligned common random numbers.
9. History-first scoring derives activation ages and sojourn from the full
   supplied claim history before selecting the current valuation row.
10. Tail diagnostics distinguish residual survival from probability mass
    explicitly assigned through the terminal tail approximation.
11. The optimized scoring cache builds repeated row/snapshot arrays once;
    optional row batching is a throughput mode, not a statistical change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence
import hashlib
import warnings

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from glum import GeneralizedLinearRegressor, TweedieDistribution

CLAIM_ID = "claim_identifier"


# =============================================================================
# Utilities
# =============================================================================

def _binary_matrix(df: pl.DataFrame, cols: Sequence[str]) -> np.ndarray:
    if not cols:
        return np.empty((df.height, 0), dtype=np.int8)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing state columns: {missing}")
    X = df.select(list(cols)).to_numpy().astype(float)
    if not np.all(np.isfinite(X)):
        raise ValueError("State columns contain null/non-finite values.")
    if not np.all((X == 0) | (X == 1)):
        raise ValueError("State columns must be binary 0/1.")
    return X.astype(np.int8)


def _numeric_matrix(df: pl.DataFrame, cols: Sequence[str]) -> np.ndarray:
    if not cols:
        return np.empty((df.height, 0), dtype=float)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    X = df.select(list(cols)).to_numpy().astype(float)
    if not np.all(np.isfinite(X)):
        raise ValueError("Feature columns contain null/non-finite values.")
    return X


def _encode_bits(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.int64)
    if X.ndim != 2:
        raise ValueError("State matrix must be 2D.")
    if X.shape[1] > 62:
        raise ValueError("At most 62 binary state flags are supported.")
    return X @ (1 << np.arange(X.shape[1], dtype=np.int64))


def _decode_bits(codes: np.ndarray, n_flags: int) -> np.ndarray:
    codes = np.asarray(codes, dtype=np.int64).reshape(-1)
    return ((codes[:, None] >> np.arange(n_flags)) & 1).astype(np.int8)


def _expit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _claim_balanced_weights(ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids)
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv].astype(float)
    return w / w.mean()


def _stable_seed(global_seed: int, claim_id: Any, age: int = 0) -> int:
    key = f"{int(global_seed)}|{claim_id}|{int(age)}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


def _supported_max(
    values: np.ndarray,
    claim_ids: np.ndarray,
    *,
    min_claims: int,
    floor: int = 0,
) -> tuple[int, pl.DataFrame, bool]:
    values = np.asarray(values, dtype=np.int64)
    if values.size == 0:
        return int(floor), pl.DataFrame({"value": [], "n_claims": []}), False
    agg = (
        pl.DataFrame({"value": values, "claim": pl.Series(np.asarray(claim_ids))})
        .group_by("value")
        .agg(pl.col("claim").n_unique().alias("n_claims"))
        .sort("value")
    )
    counts = {int(v): int(n) for v, n in agg.iter_rows()}
    floor_supported = counts.get(int(floor), 0) >= int(min_claims)
    supported = int(floor)
    if not floor_supported:
        return supported, agg, False
    for v in range(int(floor), int(values.max()) + 1):
        if counts.get(v, 0) < int(min_claims):
            break
        supported = v
    return supported, agg, True


def _validate_static_features(df: pl.DataFrame, cols: Sequence[str], claim_col: str) -> None:
    if not cols:
        return
    _numeric_matrix(df, cols)
    varying = (
        df.group_by(claim_col)
        .agg(*[pl.col(c).n_unique().alias(c) for c in cols])
        .filter(pl.any_horizontal([pl.col(c) > 1 for c in cols]))
    )
    if varying.height:
        raise ValueError(
            f"static_features must be constant within {claim_col!r}; "
            f"{varying.height:,} claims violate this contract."
        )


def _validate_feature_roles(
    df: pl.DataFrame,
    *,
    state_cols: Sequence[str],
    static_features: Sequence[str],
    transition_features: Sequence[str],
    terminal_features: Sequence[str],
    claim_col: str,
) -> None:
    roles = {
        "state_cols": list(state_cols),
        "static_features": list(static_features),
        "transition_features": list(transition_features),
        "terminal_features": list(terminal_features),
    }
    for role, cols in roles.items():
        if len(cols) != len(set(cols)):
            raise ValueError(f"{role} contains duplicate columns.")
    overlap = set(state_cols) & set(static_features)
    if overlap:
        raise ValueError(
            "Columns cannot be both state-defining and static FNOL features: "
            f"{sorted(overlap)}"
        )
    required = set(state_cols) | set(static_features) | set(transition_features) | set(terminal_features)
    missing = sorted(c for c in required if c not in df.columns)
    if missing:
        raise KeyError(f"Missing model columns: {missing}")
    _binary_matrix(df, state_cols)
    _validate_static_features(df, static_features, claim_col)
    _numeric_matrix(df, transition_features)
    _numeric_matrix(df, terminal_features)


@dataclass(frozen=True)
class PanelColumns:
    age: str = "claim_age"
    status: str = "claim_status"
    closed_status: str = "F"


@dataclass(frozen=True)
class StateSpace:
    state_cols: tuple[str, ...]
    observed_open_codes: tuple[int, ...] = ()
    observed_closure_codes: tuple[int, ...] = ()

    @property
    def n_flags(self) -> int:
        return len(self.state_cols)

    @property
    def n_states(self) -> int:
        return 1 << self.n_flags

    def all_codes(self, *, max_states: int = 131072) -> np.ndarray:
        if self.n_states > max_states:
            raise ValueError(
                f"{self.n_flags} flags imply {self.n_states:,} states; "
                f"refusing dense enumeration above max_states={max_states:,}."
            )
        return np.arange(self.n_states, dtype=np.int64)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return _decode_bits(codes, self.n_flags)

    def reachable_mask(self, current_code: int, candidate_codes: np.ndarray) -> np.ndarray:
        c = np.int64(current_code)
        s = np.asarray(candidate_codes, dtype=np.int64)
        return (s & c) == c

    def table(self, *, max_states: int = 131072) -> pl.DataFrame:
        codes = self.all_codes(max_states=max_states)
        bits = self.decode(codes)
        data: dict[str, Any] = {"state_code": codes}
        for j, c in enumerate(self.state_cols):
            data[c] = bits[:, j]
        data["observed_open"] = np.isin(codes, np.asarray(self.observed_open_codes, dtype=np.int64))
        data["observed_at_closure"] = np.isin(codes, np.asarray(self.observed_closure_codes, dtype=np.int64))
        return pl.DataFrame(data)


# =============================================================================
# Panel construction and diagnostics
# =============================================================================

def absorbing_flag_diagnostics_raw(
    panel: pl.DataFrame,
    *,
    state_cols: Sequence[str],
    columns: PanelColumns,
    claim_col: str,
) -> pl.DataFrame:
    ordered = panel.sort([claim_col, columns.age])
    rows = []
    for c in state_cols:
        tmp = ordered.select([claim_col, columns.age, c]).with_columns(
            pl.col(c).shift(1).over(claim_col).alias("_prev")
        )
        rev = tmp.filter((pl.col("_prev") == 1) & (pl.col(c) == 0))
        rows.append({
            "flag": c,
            "n_1_to_0_rows": rev.height,
            "n_claims_with_1_to_0": rev[claim_col].n_unique() if rev.height else 0,
        })
    return pl.DataFrame(rows)


def absorbing_flag_diagnostics(
    panel: pl.DataFrame,
    *,
    state_cols: Sequence[str],
    columns: PanelColumns = PanelColumns(),
    claim_col: str = CLAIM_ID,
) -> pl.DataFrame:
    return absorbing_flag_diagnostics_raw(
        panel, state_cols=state_cols, columns=columns, claim_col=claim_col
    )


def _state_history_features(
    panel: pl.DataFrame,
    *,
    state_cols: Sequence[str],
    columns: PanelColumns,
    claim_col: str,
) -> pl.DataFrame:
    """Append state code, sojourn, activation ages, and left-censor flags.

    Activation age is prefix-safe: future rows are never used to back-fill an
    earlier snapshot. If a flag is already active on the first supplied row at
    age > 1, its activation time is left-censored and represented as the first
    observed active age plus an explicit censor indicator.
    """
    ordered = panel.with_row_index("_orig_row").sort([claim_col, columns.age])
    codes = _encode_bits(_binary_matrix(ordered, state_cols))
    out = (
        ordered.with_columns(pl.Series("_state_code", codes))
        .with_columns(
            (pl.col("_state_code") != pl.col("_state_code").shift(1).over(claim_col))
            .fill_null(True).alias("_chg")
        )
        .with_columns(
            pl.when(pl.col("_chg")).then(pl.col(columns.age)).otherwise(None)
            .forward_fill().over(claim_col).alias("_entry_age")
        )
        .with_columns(
            (pl.col(columns.age) - pl.col("_entry_age")).cast(pl.Int64)
            .clip(lower_bound=0).alias("_periods_in_state")
        )
    )
    exprs: list[pl.Expr] = []
    for c in state_cols:
        first_age = pl.col(columns.age).first().over(claim_col)
        first_flag = pl.col(c).first().over(claim_col)
        first_on_prefix = (
            pl.when(pl.col(c) == 1).then(pl.col(columns.age)).otherwise(None)
            .cum_min().forward_fill().over(claim_col)
        )
        # cum_min on nulls is awkward across versions; use cumulative minimum
        # after replacing off rows by +inf, then mask inactive rows.
        tau = (
            pl.when(pl.col(c) == 1).then(pl.col(columns.age).cast(pl.Float64))
            .otherwise(float("inf")).cum_min().over(claim_col)
        )
        exprs.append(
            pl.when(pl.col(c) == 1).then(tau).otherwise(float("inf"))
            .alias(f"_tau__{c}")
        )
        exprs.append(
            ((first_age > 1) & (first_flag == 1) & (pl.col(c) == 1))
            .cast(pl.Int8).alias(f"_tau_left_censored__{c}")
        )
    return (
        out.with_columns(exprs)
        .sort("_orig_row")
        .drop(["_orig_row", "_chg", "_entry_age"])
    )


def build_transition_panel(
    panel: pl.DataFrame,
    *,
    state_cols: Sequence[str],
    columns: PanelColumns = PanelColumns(),
    claim_col: str = CLAIM_ID,
    require_complete_panel: bool = False,
    validate_absorbing: bool = True,
) -> pl.DataFrame:
    required = [claim_col, columns.age, columns.status, *state_cols]
    missing = [c for c in required if c not in panel.columns]
    if missing:
        raise KeyError(f"Missing required panel columns: {missing}")
    _binary_matrix(panel, state_cols)
    if validate_absorbing:
        bad = absorbing_flag_diagnostics_raw(
            panel, state_cols=state_cols, columns=columns, claim_col=claim_col
        ).filter(pl.col("n_1_to_0_rows") > 0)
        if bad.height:
            detail = ", ".join(
                f"{r['flag']}={r['n_1_to_0_rows']}" for r in bad.iter_rows(named=True)
            )
            raise ValueError("Absorbing-state contract violated by observed 1->0 transitions: " + detail)

    work = _state_history_features(
        panel, state_cols=state_cols, columns=columns, claim_col=claim_col
    ).sort([claim_col, columns.age])
    exprs = [
        pl.col(columns.age).shift(-1).over(claim_col).alias("_next_age"),
        pl.col(columns.status).shift(-1).over(claim_col).alias("_next_status"),
    ]
    for c in state_cols:
        exprs.append(pl.col(c).shift(-1).over(claim_col).alias(f"_next__{c}"))
    work = work.with_columns(exprs)
    source = work.filter(pl.col(columns.status) != columns.closed_status)
    gaps = source.filter(
        pl.col("_next_age").is_not_null()
        & (pl.col("_next_age") != pl.col(columns.age) + 1)
    )
    if gaps.height:
        msg = f"{gaps.height:,} open rows have a non-consecutive next snapshot and are excluded."
        if require_complete_panel:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    risk = source.filter(pl.col("_next_age") == pl.col(columns.age) + 1)
    risk = risk.with_columns(
        (pl.col("_next_status") == columns.closed_status).fill_null(False)
        .cast(pl.Int8).alias("_event_close")
    )
    for c in state_cols:
        risk = risk.with_columns(
            ((pl.col(c) == 0) & (pl.col(f"_next__{c}") == 1))
            .cast(pl.Int8).alias(f"_activate__{c}")
        )
    return risk


def build_preclosure_terminal_panel(
    panel: pl.DataFrame,
    *,
    state_cols: Sequence[str],
    columns: PanelColumns = PanelColumns(),
    claim_col: str = CLAIM_ID,
) -> pl.DataFrame:
    ordered = panel.sort([claim_col, columns.age])
    first_close = (
        ordered.filter(pl.col(columns.status) == columns.closed_status)
        .group_by(claim_col)
        .agg(pl.col(columns.age).min().alias("_first_closure_age"))
    )
    if first_close.height == 0:
        raise ValueError("No closed claims found.")
    closure_rows = (
        ordered.join(first_close, on=claim_col, how="inner")
        .filter(pl.col(columns.age) == pl.col("_first_closure_age"))
        .group_by(claim_col)
        .agg(*[pl.col(c).first().alias(c) for c in state_cols], pl.col("_first_closure_age").first())
    )
    codes = _encode_bits(_binary_matrix(closure_rows, state_cols))
    closure_rows = closure_rows.with_columns(pl.Series("_terminal_state_code", codes))
    pre = (
        ordered.join(
            closure_rows.select([claim_col, "_first_closure_age", "_terminal_state_code"]),
            on=claim_col, how="inner",
        )
        .filter(pl.col(columns.age) < pl.col("_first_closure_age"))
        .with_columns(pl.len().over(claim_col).alias("_n_preclosure_rows"))
    )
    if pre.height == 0:
        raise ValueError("No pre-first-closure snapshots found.")
    return pre


def cofiring_diagnostics(
    panel: pl.DataFrame,
    *,
    state_cols: Sequence[str],
    columns: PanelColumns = PanelColumns(),
    claim_col: str = CLAIM_ID,
) -> pl.DataFrame:
    tr = build_transition_panel(
        panel, state_cols=state_cols, columns=columns, claim_col=claim_col,
        require_complete_panel=False, validate_absorbing=True,
    )
    act = [f"_activate__{c}" for c in state_cols]
    return (
        tr.with_columns(pl.sum_horizontal(act).alias("n_flags_activated"))
        .group_by("n_flags_activated")
        .agg(
            pl.len().alias("n_transitions"),
            pl.col(claim_col).n_unique().alias("n_claims"),
            pl.col("_event_close").mean().alias("closure_rate"),
        )
        .with_columns((pl.col("n_transitions") / pl.col("n_transitions").sum()).alias("share"))
        .sort("n_flags_activated")
    )


def activation_closure_diagnostics(
    panel: pl.DataFrame,
    *,
    state_cols: Sequence[str],
    columns: PanelColumns = PanelColumns(),
    claim_col: str = CLAIM_ID,
) -> pl.DataFrame:
    tr = build_transition_panel(panel, state_cols=state_cols, columns=columns, claim_col=claim_col)
    rows: list[dict[str, Any]] = []
    def add(frame: pl.DataFrame, label: str, mcol: str) -> None:
        yes, no = frame.filter(pl.col(mcol) == 1), frame.filter(pl.col(mcol) == 0)
        py = float(yes["_event_close"].mean()) if yes.height else np.nan
        pn = float(no["_event_close"].mean()) if no.height else np.nan
        rows.append({
            "flag": label, "risk_rows": frame.height, "activation_rows": yes.height,
            "closure_rate_if_activated": py, "closure_rate_if_not_activated": pn,
            "rate_difference": py - pn if np.isfinite(py) and np.isfinite(pn) else np.nan,
        })
    for f in state_cols:
        add(tr.filter(pl.col(f) == 0), f, f"_activate__{f}")
    act = [f"_activate__{c}" for c in state_cols]
    add(tr.with_columns((pl.sum_horizontal(act) > 0).cast(pl.Int8).alias("_any")), "__ANY_ACTIVATION__", "_any")
    return pl.DataFrame(rows)


# =============================================================================
# Transition designs and hazards
# =============================================================================

class TransitionDesign:
    def __init__(
        self,
        *,
        state_cols: Sequence[str],
        static_features: Sequence[str] = (),
        features: Sequence[str] = (),
        age_col: str = "claim_age",
        include_age: bool = True,
        include_sojourn: bool = True,
        clamp_support: bool = True,
        history_mode: str = "activation_times",
        recent_window: int = 3,
        ordering_features: Sequence[Sequence[str]] = (),
    ) -> None:
        self.state_cols = list(state_cols)
        self.static_features = list(static_features)
        self.features = list(features)
        self.age_col = age_col
        self.include_age = bool(include_age)
        self.include_sojourn = bool(include_sojourn)
        self.clamp_support = bool(clamp_support)
        if history_mode not in ("none", "activation_times"):
            raise ValueError("history_mode must be 'none' or 'activation_times'.")
        self.history_mode = history_mode
        self.recent_window = int(recent_window)
        self.ordering_features = [tuple(x) for x in ordering_features]
        bad = [x for x in self.ordering_features if len(x) != 2 or any(c not in self.state_cols for c in x)]
        if bad:
            raise ValueError(f"ordering_features must be pairs of state columns: {bad}")
        self.age_support_max_: float | None = None
        self.sojourn_support_max_: float | None = None
        self.tsa_clip_: np.ndarray | None = None
        self.tsa_center_: np.ndarray | None = None
        self.age_support_table_: pl.DataFrame | None = None
        self.sojourn_support_table_: pl.DataFrame | None = None
        self.tsa_support_tables_: dict[str, pl.DataFrame] = {}

    @property
    def feature_names(self) -> list[str]:
        out = [*self.state_cols, *self.static_features, *self.features]
        if self.include_age:
            out.append("_model_age")
        if self.include_sojourn:
            out.append("_model_periods_in_state")
        if self.history_mode == "activation_times":
            out.extend(f"tsa::{c}" for c in self.state_cols)
            out.extend(f"tau_left_censored::{c}" for c in self.state_cols)
            out.append("recent_activations")
            out.extend(f"order::{a}<{b}" for a, b in self.ordering_features)
        return out

    def set_support_clips(self, age_max: float | None, sojourn_max: float | None) -> None:
        self.age_support_max_ = None if age_max is None else float(age_max)
        self.sojourn_support_max_ = None if sojourn_max is None else float(sojourn_max)

    def set_history_normalization(self, clip: np.ndarray, center: np.ndarray) -> None:
        self.tsa_clip_ = np.asarray(clip, dtype=float)
        self.tsa_center_ = np.asarray(center, dtype=float)

    def _tau_from_frame(self, df: pl.DataFrame) -> np.ndarray:
        cols = [f"_tau__{c}" for c in self.state_cols]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(
                f"history_mode='activation_times' needs {missing}; score through ClosureStateModel so history is derived."
            )
        return np.column_stack([df[c].to_numpy().astype(float) for c in cols])

    def _tau_left_censored_from_frame(self, df: pl.DataFrame) -> np.ndarray:
        cols = [f"_tau_left_censored__{c}" for c in self.state_cols]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            return np.zeros((df.height, len(self.state_cols)), dtype=np.int8)
        return np.column_stack([df[c].to_numpy().astype(np.int8) for c in cols])

    def _history_block(
        self,
        states: np.ndarray,
        tau: np.ndarray,
        ages: np.ndarray,
        tau_left_censored: np.ndarray | None = None,
    ) -> np.ndarray:
        active = states.astype(bool)
        a = ages.astype(float)[:, None]
        lc = np.zeros_like(states, dtype=np.int8) if tau_left_censored is None else np.asarray(tau_left_censored, dtype=np.int8)
        raw = np.where(active, np.maximum(a - tau, 0.0), 0.0)
        if self.clamp_support and self.tsa_clip_ is not None:
            raw = np.where(active, np.minimum(raw, self.tsa_clip_), 0.0)
        tsa = raw if self.tsa_center_ is None else np.where(active, raw - self.tsa_center_, 0.0)
        # Do not treat a left-censored first-observed activation as recent.
        recent = (active & (lc == 0) & ((a - tau) < float(self.recent_window))).sum(axis=1).astype(float)
        blocks: list[np.ndarray] = [tsa, lc.astype(float), recent[:, None]]
        if self.ordering_features:
            idx = {c: j for j, c in enumerate(self.state_cols)}
            for aa, bb in self.ordering_features:
                ja, jb = idx[aa], idx[bb]
                known = active[:, ja] & active[:, jb] & (lc[:, ja] == 0) & (lc[:, jb] == 0)
                blocks.append((known & (tau[:, ja] < tau[:, jb])).astype(float)[:, None])
        return np.column_stack(blocks)

    def matrix(self, df: pl.DataFrame) -> np.ndarray:
        blocks: list[np.ndarray] = [_binary_matrix(df, self.state_cols).astype(float)]
        for cols in (self.static_features, self.features):
            X = _numeric_matrix(df, cols)
            if X.shape[1]: blocks.append(X)
        if self.include_age:
            a = df[self.age_col].to_numpy().astype(float)
            if self.clamp_support and self.age_support_max_ is not None:
                a = np.minimum(a, self.age_support_max_)
            blocks.append(a[:, None])
        if self.include_sojourn:
            if "_periods_in_state" not in df.columns:
                raise KeyError("Transition design requires '_periods_in_state'.")
            sj = df["_periods_in_state"].to_numpy().astype(float)
            if self.clamp_support and self.sojourn_support_max_ is not None:
                sj = np.minimum(sj, self.sojourn_support_max_)
            blocks.append(sj[:, None])
        if self.history_mode == "activation_times":
            blocks.append(self._history_block(
                _binary_matrix(df, self.state_cols), self._tau_from_frame(df),
                df[self.age_col].to_numpy().astype(float), self._tau_left_censored_from_frame(df)
            ))
        return np.column_stack(blocks)

    def matrix_from_arrays(
        self,
        states: np.ndarray,
        extra_block: np.ndarray,
        ages: np.ndarray,
        sojourn: np.ndarray,
        tau_block: np.ndarray | None = None,
        tau_left_censored_block: np.ndarray | None = None,
    ) -> np.ndarray:
        blocks: list[np.ndarray] = [states.astype(float)]
        if extra_block.shape[1]: blocks.append(extra_block)
        if self.include_age:
            a = ages.astype(float)
            if self.clamp_support and self.age_support_max_ is not None:
                a = np.minimum(a, self.age_support_max_)
            blocks.append(a[:, None])
        if self.include_sojourn:
            sj = sojourn.astype(float)
            if self.clamp_support and self.sojourn_support_max_ is not None:
                sj = np.minimum(sj, self.sojourn_support_max_)
            blocks.append(sj[:, None])
        if self.history_mode == "activation_times":
            if tau_block is None:
                raise ValueError("history_mode='activation_times' requires tau_block.")
            blocks.append(self._history_block(states, tau_block, ages, tau_left_censored_block))
        return np.column_stack(blocks)


class _BinaryHazard:
    def __init__(self, *, C: float = 1.0, max_iter: int = 1000, prior_mass: float = 2.0, standardize: bool = True):
        self.C = float(C); self.max_iter = int(max_iter); self.prior_mass = float(prior_mass); self.standardize = bool(standardize)
        self.x_mean_: np.ndarray | None = None; self.x_scale_: np.ndarray | None = None
        self.model_: LogisticRegression | None = None; self.constant_: float | None = None
        self.n_rows_ = 0; self.n_events_ = 0

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if not self.standardize or self.x_mean_ is None: return X
        return (X - self.x_mean_) / self.x_scale_

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> "_BinaryHazard":
        y = np.asarray(y, dtype=np.int8).reshape(-1); w = np.asarray(sample_weight, dtype=float).reshape(-1)
        self.n_rows_ = len(y); self.n_events_ = int(y.sum())
        if len(y) == 0:
            self.constant_ = 0.0; return self
        self.constant_ = (float(np.sum(w * y)) + 0.5 * self.prior_mass) / (float(np.sum(w)) + self.prior_mass)
        if np.unique(y).size < 2: return self
        if self.standardize:
            wn = w / max(float(w.sum()), 1e-12)
            self.x_mean_ = (X * wn[:, None]).sum(axis=0)
            var = ((X - self.x_mean_) ** 2 * wn[:, None]).sum(axis=0)
            self.x_scale_ = np.where(np.sqrt(np.maximum(var, 0.0)) > 1e-8, np.sqrt(np.maximum(var, 0.0)), 1.0)
        self.model_ = LogisticRegression(C=self.C, solver="lbfgs", max_iter=self.max_iter)
        self.model_.fit(self._transform(X), y, sample_weight=w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.constant_ is None: raise RuntimeError("Hazard is not fitted.")
        if self.model_ is None: return np.full(X.shape[0], self.constant_, dtype=float)
        Xt = self._transform(X)
        return _expit(Xt @ self.model_.coef_[0] + self.model_.intercept_[0])


class AbsorbingActivationModel:
    def __init__(self, *, design: TransitionDesign, C: float = 1.0, max_iter: int = 1000, prior_mass: float = 2.0, standardize: bool = True):
        self.design = design; self.C = C; self.max_iter = max_iter; self.prior_mass = prior_mass; self.standardize = standardize
        self.hazards_: dict[str, _BinaryHazard] = {}

    @property
    def state_cols(self) -> list[str]: return self.design.state_cols

    def fit(self, transition_panel: pl.DataFrame, sample_weight: np.ndarray) -> "AbsorbingActivationModel":
        X = self.design.matrix(transition_panel); S = _binary_matrix(transition_panel, self.state_cols); sw = np.asarray(sample_weight, dtype=float)
        for j, flag in enumerate(self.state_cols):
            risk = S[:, j] == 0
            self.hazards_[flag] = _BinaryHazard(C=self.C, max_iter=self.max_iter, prior_mass=self.prior_mass, standardize=self.standardize).fit(
                X[risk], transition_panel[f"_activate__{flag}"].to_numpy()[risk], sw[risk]
            )
        return self

    def _probabilities_from_design(self, X: np.ndarray, S: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], len(self.state_cols)), dtype=float)
        for j, flag in enumerate(self.state_cols):
            out[:, j] = np.where(S[:, j] == 1, 0.0, self.hazards_[flag].predict(X))
        return out

    def predict_activation_probabilities(self, df: pl.DataFrame) -> np.ndarray:
        if not self.hazards_: raise RuntimeError("Activation model is not fitted.")
        return self._probabilities_from_design(self.design.matrix(df), _binary_matrix(df, self.state_cols))

    def summary(self) -> pl.DataFrame:
        return pl.DataFrame([{
            "flag": f, "risk_rows": h.n_rows_, "activation_events": h.n_events_,
            "fallback_constant": h.model_ is None, "smoothed_activation_rate": h.constant_
        } for f, h in self.hazards_.items()])


class FirstClosureHazard:
    def __init__(self, *, design: TransitionDesign, C: float = 1.0, max_iter: int = 1000, prior_mass: float = 2.0, standardize: bool = True):
        self.design = design
        self.hazard_ = _BinaryHazard(C=C, max_iter=max_iter, prior_mass=prior_mass, standardize=standardize)
    def fit(self, transition_panel: pl.DataFrame, sample_weight: np.ndarray) -> "FirstClosureHazard":
        self.hazard_.fit(self.design.matrix(transition_panel), transition_panel["_event_close"].to_numpy(), sample_weight); return self
    def predict_probability(self, df: pl.DataFrame) -> np.ndarray: return self.hazard_.predict(self.design.matrix(df))
    def summary(self) -> dict[str, Any]:
        return {"risk_rows": self.hazard_.n_rows_, "closure_events": self.hazard_.n_events_, "fallback_constant": self.hazard_.model_ is None, "smoothed_closure_rate": self.hazard_.constant_, "conditioning": "origin"}


class ClosureTransitionDesign:
    def __init__(self, origin_design: TransitionDesign) -> None: self.origin_design = origin_design
    @property
    def state_cols(self) -> list[str]: return self.origin_design.state_cols
    @property
    def feature_names(self) -> list[str]: return [*self.origin_design.feature_names, *[f"next::{c}" for c in self.state_cols]]
    def matrix(self, df: pl.DataFrame) -> np.ndarray:
        nxt = np.column_stack([df[f"_next__{c}"].to_numpy().astype(float) for c in self.state_cols])
        return np.column_stack([self.origin_design.matrix(df), nxt])
    def matrix_from_arrays(self, origin_states: np.ndarray, destination_states: np.ndarray, extra_block: np.ndarray, ages: np.ndarray, sojourn: np.ndarray, tau_block: np.ndarray | None = None, tau_left_censored_block: np.ndarray | None = None) -> np.ndarray:
        X0 = self.origin_design.matrix_from_arrays(origin_states, extra_block, ages, sojourn, tau_block=tau_block, tau_left_censored_block=tau_left_censored_block)
        return np.column_stack([X0, destination_states.astype(float)])


class DestinationAwareClosureHazard:
    def __init__(self, *, design: ClosureTransitionDesign, C: float = 1.0, max_iter: int = 1000, prior_mass: float = 2.0, standardize: bool = True):
        self.design = design
        self.hazard_ = _BinaryHazard(C=C, max_iter=max_iter, prior_mass=prior_mass, standardize=standardize)
    def fit(self, transition_panel: pl.DataFrame, sample_weight: np.ndarray) -> "DestinationAwareClosureHazard":
        self.hazard_.fit(self.design.matrix(transition_panel), transition_panel["_event_close"].to_numpy(), sample_weight); return self
    def predict_probability(self, df: pl.DataFrame) -> np.ndarray: return self.hazard_.predict(self.design.matrix(df))
    def summary(self) -> dict[str, Any]:
        return {"risk_rows": self.hazard_.n_rows_, "closure_events": self.hazard_.n_events_, "fallback_constant": self.hazard_.model_ is None, "smoothed_closure_rate": self.hazard_.constant_, "conditioning": "origin+destination"}


# =============================================================================
# Benchmarks and terminal models
# =============================================================================

class MultinomialStateBenchmark:
    def __init__(self, *, state_cols: Sequence[str], static_features: Sequence[str] = (), features: Sequence[str] = (), C: float = 1.0, max_iter: int = 1000):
        self.state_cols = list(state_cols); self.static_features = list(static_features); self.features = list(features); self.C = C; self.max_iter = max_iter; self.model_: LogisticRegression | None = None
    def _X(self, df: pl.DataFrame) -> np.ndarray:
        blocks = [_binary_matrix(df, self.state_cols).astype(float)]
        for cols in (self.static_features, self.features):
            X = _numeric_matrix(df, cols)
            if X.shape[1]: blocks.append(X)
        return np.column_stack(blocks)
    def fit(self, train: pl.DataFrame, terminal_state: np.ndarray, sample_weight: np.ndarray):
        y = np.asarray(terminal_state, dtype=np.int64)
        if np.unique(y).size < 2: raise ValueError("Need at least two observed terminal states.")
        self.model_ = LogisticRegression(C=self.C, solver="lbfgs", max_iter=self.max_iter)
        self.model_.fit(self._X(train), y, sample_weight=sample_weight); return self
    def predict_supported_proba(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.model_ is None: raise RuntimeError("Benchmark is not fitted.")
        return np.asarray(self.model_.classes_, dtype=np.int64), np.asarray(self.model_.predict_proba(self._X(df)), dtype=float)


class BaseTerminalModel(ABC):
    @abstractmethod
    def fit(self, train: pl.DataFrame, terminal_state: np.ndarray, target: np.ndarray, sample_weight: np.ndarray) -> "BaseTerminalModel": ...
    @abstractmethod
    def predict_by_state(self, df: pl.DataFrame, state_codes: np.ndarray) -> np.ndarray: ...


class TerminalSeverityModel(BaseTerminalModel):
    def __init__(self, *, state_cols: Sequence[str], static_features: Sequence[str] = (), features: Sequence[str] = (), terminal_interactions: Sequence[Sequence[str]] = (), var_power: float = 1.5, alpha: float = 1e-8):
        self.state_cols = list(state_cols); self.static_features = list(static_features); self.features = list(features); self.terminal_interactions = [tuple(x) for x in terminal_interactions]; self.var_power = float(var_power); self.alpha = float(alpha); self.model_: GeneralizedLinearRegressor | None = None
        bad = [x for x in self.terminal_interactions if len(x) < 2 or any(c not in self.state_cols for c in x)]
        if bad:
            raise ValueError(f"Invalid terminal interactions: {bad}")
    def _snapshot_X(self, df: pl.DataFrame) -> np.ndarray:
        blocks = [_binary_matrix(df, self.state_cols).astype(float)]
        for cols in (self.static_features, self.features):
            X = _numeric_matrix(df, cols)
            if X.shape[1]: blocks.append(X)
        return np.column_stack(blocks)
    def snapshot_matrix(self, df: pl.DataFrame) -> np.ndarray:
        """Public hook used by the scoring cache."""
        return self._snapshot_X(df)
    def predict_pairs_from_arrays(self, snapshot_rows: np.ndarray, current_state_rows: np.ndarray | None, state_codes: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Terminal model is not fitted.")
        X = np.column_stack([snapshot_rows, self._terminal_bits_X(np.asarray(state_codes, dtype=np.int64))])
        return np.asarray(self.model_.predict(X), dtype=float)
    def _terminal_bits_X(self, codes: np.ndarray) -> np.ndarray:
        bits = _decode_bits(np.asarray(codes, dtype=np.int64), len(self.state_cols)).astype(float); blocks = [bits]; idx = {c:j for j,c in enumerate(self.state_cols)}
        for inter in self.terminal_interactions: blocks.append(np.prod(bits[:, [idx[c] for c in inter]], axis=1)[:, None])
        return np.column_stack(blocks)
    @property
    def terminal_feature_names(self) -> list[str]: return [f"terminal::{c}" for c in self.state_cols] + ["terminal::" + "&".join(x) for x in self.terminal_interactions]
    def fit(self, train, terminal_state, target, sample_weight):
        y = np.asarray(target, dtype=float).reshape(-1)
        if len(y) != train.height or not np.all(np.isfinite(y)) or np.any(y <= 0): raise ValueError("Severity target must be finite, positive, and row-aligned.")
        X = np.column_stack([self._snapshot_X(train), self._terminal_bits_X(terminal_state)])
        self.model_ = GeneralizedLinearRegressor(family=TweedieDistribution(self.var_power), link="log", alpha=self.alpha, fit_intercept=True).fit(X, y, sample_weight=sample_weight); return self
    def predict_pairs(self, df: pl.DataFrame, row_idx: np.ndarray, state_codes: np.ndarray) -> np.ndarray:
        rows = np.asarray(row_idx, dtype=np.int64); codes = np.asarray(state_codes, dtype=np.int64)
        return self.predict_pairs_from_arrays(self._snapshot_X(df)[rows], None, codes)
    def predict_by_state(self, df: pl.DataFrame, state_codes: np.ndarray) -> np.ndarray:
        states = np.asarray(state_codes, dtype=np.int64); rows = np.repeat(np.arange(df.height), len(states)); codes = np.tile(states, df.height)
        return self.predict_pairs(df, rows, codes).reshape(df.height, len(states))


class FutureActivationTerminalModel(BaseTerminalModel):
    def __init__(self, *, state_cols: Sequence[str], static_features: Sequence[str] = (), features: Sequence[str] = (), future_activation_interactions: Sequence[Sequence[str]] = (), var_power: float = 1.5, alpha: float = 1e-8):
        self.state_cols = list(state_cols); self.static_features = list(static_features); self.features = list(features); self.future_activation_interactions = [tuple(x) for x in future_activation_interactions]; self.var_power = float(var_power); self.alpha = float(alpha); self.model_: GeneralizedLinearRegressor | None = None
        bad = [x for x in self.future_activation_interactions if len(x) < 2 or any(c not in self.state_cols for c in x)]
        if bad: raise ValueError(f"Invalid future activation interactions: {bad}")
    @property
    def terminal_feature_names(self) -> list[str]: return [f"future::{c}" for c in self.state_cols] + ["future::" + "&".join(x) for x in self.future_activation_interactions]
    def _snapshot_X(self, df: pl.DataFrame) -> np.ndarray:
        blocks = [_binary_matrix(df, self.state_cols).astype(float)]
        for cols in (self.static_features, self.features):
            X = _numeric_matrix(df, cols)
            if X.shape[1]: blocks.append(X)
        return np.column_stack(blocks)
    def snapshot_matrix(self, df: pl.DataFrame) -> np.ndarray:
        """Public hook used by the scoring cache."""
        return self._snapshot_X(df)
    def predict_pairs_from_arrays(self, snapshot_rows: np.ndarray, current_state_rows: np.ndarray, state_codes: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Terminal model is not fitted.")
        X = np.column_stack([snapshot_rows, self._future_X(np.asarray(current_state_rows), np.asarray(state_codes, dtype=np.int64))])
        return np.asarray(self.model_.predict(X), dtype=float)
    def _future_X(self, current: np.ndarray, terminal_codes: np.ndarray) -> np.ndarray:
        term = _decode_bits(np.asarray(terminal_codes, dtype=np.int64), len(self.state_cols))
        if term.shape != current.shape: raise ValueError("Current and terminal states must be row-aligned.")
        if np.any(term < current): raise ValueError("Terminal state violates absorbing reachability.")
        fut = (term - current).astype(float); blocks = [fut]; idx = {c:j for j,c in enumerate(self.state_cols)}
        for inter in self.future_activation_interactions: blocks.append(np.prod(fut[:, [idx[c] for c in inter]], axis=1)[:, None])
        return np.column_stack(blocks)
    def fit(self, train, terminal_state, target, sample_weight):
        y = np.asarray(target, dtype=float).reshape(-1)
        if len(y) != train.height or not np.all(np.isfinite(y)) or np.any(y <= 0): raise ValueError("Severity target must be finite, positive, and row-aligned.")
        X = np.column_stack([self._snapshot_X(train), self._future_X(_binary_matrix(train, self.state_cols), terminal_state)])
        self.model_ = GeneralizedLinearRegressor(family=TweedieDistribution(self.var_power), link="log", alpha=self.alpha, fit_intercept=True).fit(X, y, sample_weight=sample_weight); return self
    def predict_pairs(self, df: pl.DataFrame, row_idx: np.ndarray, state_codes: np.ndarray) -> np.ndarray:
        rows = np.asarray(row_idx, dtype=np.int64); codes = np.asarray(state_codes, dtype=np.int64)
        return self.predict_pairs_from_arrays(self._snapshot_X(df)[rows], _binary_matrix(df, self.state_cols)[rows], codes)
    def predict_by_state(self, df: pl.DataFrame, state_codes: np.ndarray) -> np.ndarray:
        states = np.asarray(state_codes, dtype=np.int64); rows = np.repeat(np.arange(df.height), len(states)); codes = np.tile(states, df.height)
        return self.predict_pairs(df, rows, codes).reshape(df.height, len(states))


# =============================================================================
# Rao-Blackwellized forward composer
# =============================================================================

@dataclass
class SimulationConfig:
    n_paths: int = 2000
    min_paths: int = 256
    path_block: int = 128
    max_steps: int = 240
    random_seed: int = 17
    force_close_at_horizon: bool = True
    tail_probability_tol: float | None = 1e-4
    mc_se_target: float | None = None
    mc_cv_target: float | None = 0.01
    row_block: int | None = 1000
    # False is the reproducibility reference. True stacks claims into larger
    # BLAS calls for throughput; results can differ at machine precision only.
    batch_rows: bool = False
    def __post_init__(self):
        if self.n_paths < 1: raise ValueError("n_paths must be >=1.")
        if self.min_paths < 1 or self.min_paths > self.n_paths: raise ValueError("min_paths must lie in [1, n_paths].")
        if self.path_block < 1: raise ValueError("path_block must be >=1.")
        if self.max_steps < 1: raise ValueError("max_steps must be >=1.")
        if self.tail_probability_tol is not None and not (0 < self.tail_probability_tol < 1): raise ValueError("tail_probability_tol must lie in (0,1) or be None.")
        if self.mc_se_target is not None and self.mc_se_target <= 0: raise ValueError("mc_se_target must be positive or None.")
        if self.mc_cv_target is not None and self.mc_cv_target <= 0: raise ValueError("mc_cv_target must be positive or None.")
        if self.row_block is not None and self.row_block < 1: raise ValueError("row_block must be positive or None.")

_C1 = np.uint64(0x9E3779B97F4A7C15)
_C2 = np.uint64(0xBF58476D1CE4E5B9)
_C3 = np.uint64(0x94D049BB133111EB)
_C4 = np.uint64(0xD2B74407B1CE6E93)
_TWO_NEG_53 = 1.0 / float(1 << 53)

def _splitmix64(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        z = z + _C1; z = (z ^ (z >> np.uint64(30))) * _C2; z = (z ^ (z >> np.uint64(27))) * _C3; z = z ^ (z >> np.uint64(31))
    return z

def _claim_seed(global_seed: int, claim_id: Any) -> np.uint64:
    return np.uint64(_stable_seed(global_seed, claim_id, 0))

def counter_uniform(claim_seed: np.uint64, path_index: np.ndarray, next_age: np.ndarray, stream: int) -> np.ndarray:
    p = np.asarray(path_index, dtype=np.uint64); a = np.asarray(next_age, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = np.uint64(claim_seed) ^ (p * _C1) ^ (a * _C4) ^ (np.uint64(stream + 1) * _C3)
    z = _splitmix64(x)
    return ((z >> np.uint64(11)).astype(np.float64)) * _TWO_NEG_53

@dataclass
class RBRowResult:
    path_values: np.ndarray
    closure_mass: float
    residual_survival_mass: float
    tail_priced_mass: float
    expected_terminal_flags_sum: np.ndarray
    state_mass: dict[int, float] | None

@dataclass
class RBComponents:
    prediction: np.ndarray
    mc_standard_error: np.ndarray
    mc_cv: np.ndarray
    n_paths_used: np.ndarray
    residual_survival_mass: np.ndarray
    tail_priced_mass: np.ndarray
    expected_terminal_flags: np.ndarray
    state_mass: list[dict[int, float]] | None = None


def _price_pairs(model: Any, prepared: pl.DataFrame, row_idx: np.ndarray, codes: np.ndarray) -> np.ndarray:
    if hasattr(model.terminal_model, "predict_pairs"):
        return np.asarray(model.terminal_model.predict_pairs(prepared, row_idx, codes), dtype=float)
    out = np.empty(len(codes), dtype=float)
    for r in np.unique(row_idx):
        m = row_idx == r; out[m] = model.terminal_model.predict_by_state(prepared[int(r):int(r)+1], codes[m])[0]
    return out



@dataclass
class _ScoringCache:
    """Arrays/design blocks extracted from a prepared scoring frame once."""
    S: np.ndarray
    age: np.ndarray
    soj: np.ndarray
    tau: np.ndarray | None
    lc: np.ndarray | None
    extra: np.ndarray
    cseeds: np.ndarray
    snapshot: np.ndarray | None


def _build_scoring_cache(model: Any, prepared: pl.DataFrame) -> _ScoringCache:
    design = model.activation_model.design
    history_on = design.history_mode == "activation_times"
    S = _binary_matrix(prepared, model.state_cols)
    age = prepared[model.columns.age].to_numpy().astype(np.int64)
    soj = prepared["_periods_in_state"].to_numpy().astype(np.int64)
    tau = design._tau_from_frame(prepared) if history_on else None
    lc = design._tau_left_censored_from_frame(prepared) if history_on else None
    extra = _numeric_matrix(prepared, [*model.static_features, *model.transition_features])
    ids = prepared[model.claim_col].to_list() if model.claim_col in prepared.columns else list(range(prepared.height))
    cseeds = np.array([_claim_seed(model.simulation.random_seed, cid) for cid in ids], dtype=np.uint64)
    tm = model.terminal_model
    snapshot = (
        np.asarray(tm.snapshot_matrix(prepared), dtype=float)
        if hasattr(tm, "snapshot_matrix") and hasattr(tm, "predict_pairs_from_arrays")
        else None
    )
    return _ScoringCache(S, age, soj, tau, lc, extra, cseeds, snapshot)


def _price_pairs_cached(model: Any, cache: _ScoringCache, rows: np.ndarray, codes: np.ndarray) -> np.ndarray:
    if cache.snapshot is None:
        raise RuntimeError("Cached terminal pricing is unavailable for this terminal model.")
    return np.asarray(
        model.terminal_model.predict_pairs_from_arrays(cache.snapshot[rows], cache.S[rows], codes),
        dtype=float,
    )

def _simulate_claim_block(
    model: Any,
    prepared: pl.DataFrame,
    row: int,
    path_start: int,
    path_count: int,
    *,
    collect_state_mass: bool,
    cache: _ScoringCache | None = None,
) -> RBRowResult:
    cfg: SimulationConfig = model.simulation
    p = len(model.state_cols)
    design = model.activation_model.design
    history_on = design.history_mode == "activation_times"
    if cache is None:
        cache = _build_scoring_cache(model, prepared)

    S0 = cache.S[row]
    age0 = int(cache.age[row])
    soj0 = int(cache.soj[row])
    cseed = np.uint64(cache.cseeds[row])
    tau0 = cache.tau[row] if history_on else None
    lc0 = cache.lc[row] if history_on else None
    extra0 = cache.extra[row:row+1]

    K = int(path_count)
    states = np.repeat(S0[None, :], K, axis=0)
    age = np.full(K, age0, dtype=np.int64)
    soj = np.full(K, soj0, dtype=np.int64)
    tau = np.repeat(tau0[None, :], K, axis=0) if history_on else None
    lc = np.repeat(lc0[None, :], K, axis=0) if history_on else None
    extra = np.repeat(extra0, K, axis=0) if extra0.shape[1] else np.empty((K, 0), dtype=float)

    surv = np.ones(K)
    value = np.zeros(K)
    closure_mass = np.zeros(K)
    flag_sum = np.zeros((K, p))
    active = np.ones(K, dtype=bool)
    state_mass: dict[int, float] | None = {} if collect_state_mass else None
    path_index = np.arange(path_start, path_start + K, dtype=np.int64)
    dest_aware = isinstance(model.closure_hazard, DestinationAwareClosureHazard)

    if cache.snapshot is not None:
        priced = lambda rows, codes: _price_pairs_cached(model, cache, rows, codes)
    else:
        priced = lambda rows, codes: _price_pairs(model, prepared, rows, codes)

    for _ in range(cfg.max_steps):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        old = states[idx].copy()
        tau_blk = tau[idx] if history_on else None
        lc_blk = lc[idx] if history_on else None
        X = design.matrix_from_arrays(
            old, extra[idx], age[idx], soj[idx],
            tau_block=tau_blk, tau_left_censored_block=lc_blk,
        )
        p_act = model.activation_model._probabilities_from_design(X, old)
        next_age = age[idx] + 1
        fire = np.zeros_like(old, dtype=bool)
        for j in range(p):
            fire[:, j] = counter_uniform(cseed, path_index[idx], next_age, j) < p_act[:, j]
        new = np.maximum(old, fire.astype(np.int8))
        changed = np.any(new != old, axis=1)

        if dest_aware:
            Xc = model.closure_hazard.design.matrix_from_arrays(
                old, new, extra[idx], age[idx], soj[idx],
                tau_block=tau_blk, tau_left_censored_block=lc_blk,
            )
            pc = model.closure_hazard.hazard_.predict(Xc)
        else:
            pc = model.closure_hazard.hazard_.predict(X)
        pc = np.clip(np.asarray(pc, dtype=float), 0.0, 1.0)

        mass = surv[idx] * pc
        codes = _encode_bits(new)
        prices = priced(np.full(len(idx), row, dtype=np.int64), codes)
        value[idx] += mass * prices
        closure_mass[idx] += mass
        flag_sum[idx] += mass[:, None] * new

        if state_mass is not None:
            uc, inv = np.unique(codes, return_inverse=True)
            sums = np.bincount(inv, weights=mass, minlength=len(uc))
            for c, w in zip(uc, sums):
                if w:
                    state_mass[int(c)] = state_mass.get(int(c), 0.0) + float(w)

        surv[idx] *= (1.0 - pc)
        states[idx] = new
        if history_on and np.any(fire):
            pi, pj = np.nonzero(fire)
            tau[idx[pi], pj] = next_age[pi].astype(float)
            lc[idx[pi], pj] = 0
        age[idx] += 1
        soj[idx] = np.where(changed, 0, soj[idx] + 1)

        if cfg.tail_probability_tol is not None:
            done = surv[idx] <= cfg.tail_probability_tol
            active[idx[done]] = False

    residual_before_tail = surv.copy()
    tail_priced = np.zeros(K, dtype=float)

    if cfg.force_close_at_horizon:
        tc = _encode_bits(states)
        tp = priced(np.full(K, row, dtype=np.int64), tc)
        value += surv * tp
        flag_sum += surv[:, None] * states
        closure_mass += surv
        tail_priced = surv.copy()
        if state_mass is not None:
            uc, inv = np.unique(tc, return_inverse=True)
            sums = np.bincount(inv, weights=surv, minlength=len(uc))
            for c, w in zip(uc, sums):
                if w:
                    state_mass[int(c)] = state_mass.get(int(c), 0.0) + float(w)
    else:
        good = closure_mass > 1e-15
        if np.any(~good):
            bad = ~good
            tc = _encode_bits(states[bad])
            tp = priced(np.full(int(bad.sum()), row, dtype=np.int64), tc)
            value[bad] = tp
            flag_sum[bad] = states[bad]
            closure_mass[bad] = 1.0
            tail_priced[bad] = 1.0
            warnings.warn(
                "A flag path accumulated zero closure mass; forced tail pricing applied.",
                RuntimeWarning, stacklevel=3,
            )
        value[good] /= closure_mass[good]
        flag_sum[good] /= closure_mass[good, None]
        if state_mass is not None:
            state_mass = None

    return RBRowResult(
        path_values=value,
        closure_mass=float(np.mean(closure_mass)),
        residual_survival_mass=float(np.mean(residual_before_tail)),
        tail_priced_mass=float(np.mean(tail_priced)),
        expected_terminal_flags_sum=flag_sum.sum(axis=0),
        state_mass=state_mass,
    )


def _simulate_rows_block(
    model: Any,
    cache: _ScoringCache,
    rows: np.ndarray,
    path_starts: np.ndarray,
    path_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Throughput mode: simulate one path block for several claims together."""
    cfg: SimulationConfig = model.simulation
    p = len(model.state_cols)
    design = model.activation_model.design
    history_on = design.history_mode == "activation_times"
    dest_aware = isinstance(model.closure_hazard, DestinationAwareClosureHazard)

    rows = np.asarray(rows, dtype=np.int64)
    R = len(rows)
    K = int(path_count)
    row_of = np.repeat(rows, K)
    cseed_u = cache.cseeds[row_of]
    path_index = (
        np.asarray(path_starts, dtype=np.int64)[:, None]
        + np.arange(K, dtype=np.int64)[None, :]
    ).reshape(-1)

    states = cache.S[row_of]
    age = cache.age[row_of].copy()
    soj = cache.soj[row_of].copy()
    tau = cache.tau[row_of].copy() if history_on else None
    lc = cache.lc[row_of].copy() if history_on else None
    U = R * K
    extra = cache.extra[row_of] if cache.extra.shape[1] else np.empty((U, 0), dtype=float)

    surv = np.ones(U)
    value = np.zeros(U)
    closure_mass = np.zeros(U)
    flag_sum = np.zeros((U, p))
    active = np.ones(U, dtype=bool)

    for _ in range(cfg.max_steps):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        old = states[idx].copy()
        tau_blk = tau[idx] if history_on else None
        lc_blk = lc[idx] if history_on else None
        X = design.matrix_from_arrays(
            old, extra[idx], age[idx], soj[idx],
            tau_block=tau_blk, tau_left_censored_block=lc_blk,
        )
        p_act = model.activation_model._probabilities_from_design(X, old)
        next_age = age[idx] + 1
        fire = np.zeros_like(old, dtype=bool)
        for j in range(p):
            fire[:, j] = counter_uniform(cseed_u[idx], path_index[idx], next_age, j) < p_act[:, j]
        new = np.maximum(old, fire.astype(np.int8))
        changed = np.any(new != old, axis=1)

        if dest_aware:
            Xc = model.closure_hazard.design.matrix_from_arrays(
                old, new, extra[idx], age[idx], soj[idx],
                tau_block=tau_blk, tau_left_censored_block=lc_blk,
            )
            pc = model.closure_hazard.hazard_.predict(Xc)
        else:
            pc = model.closure_hazard.hazard_.predict(X)
        pc = np.clip(np.asarray(pc, dtype=float), 0.0, 1.0)

        mass = surv[idx] * pc
        codes = _encode_bits(new)
        prices = _price_pairs_cached(model, cache, row_of[idx], codes)
        value[idx] += mass * prices
        closure_mass[idx] += mass
        flag_sum[idx] += mass[:, None] * new

        surv[idx] *= (1.0 - pc)
        states[idx] = new
        if history_on and np.any(fire):
            pi, pj = np.nonzero(fire)
            tau[idx[pi], pj] = next_age[pi].astype(float)
            lc[idx[pi], pj] = 0
        age[idx] += 1
        soj[idx] = np.where(changed, 0, soj[idx] + 1)

        if cfg.tail_probability_tol is not None:
            done = surv[idx] <= cfg.tail_probability_tol
            active[idx[done]] = False

    residual_before_tail = surv.copy()
    tail_priced = np.zeros(U, dtype=float)
    if cfg.force_close_at_horizon:
        tc = _encode_bits(states)
        tp = _price_pairs_cached(model, cache, row_of, tc)
        value += surv * tp
        flag_sum += surv[:, None] * states
        closure_mass += surv
        tail_priced = surv.copy()
    else:
        good = closure_mass > 1e-15
        if np.any(~good):
            bad = ~good
            tc = _encode_bits(states[bad])
            tp = _price_pairs_cached(model, cache, row_of[bad], tc)
            value[bad] = tp
            flag_sum[bad] = states[bad]
            closure_mass[bad] = 1.0
            tail_priced[bad] = 1.0
            warnings.warn(
                "A flag path accumulated zero closure mass; forced tail pricing applied.",
                RuntimeWarning, stacklevel=3,
            )
        value[good] /= closure_mass[good]
        flag_sum[good] /= closure_mass[good, None]

    return (
        value.reshape(R, K),
        residual_before_tail.reshape(R, K),
        tail_priced.reshape(R, K),
        flag_sum.reshape(R, K, p),
    )

def rao_blackwell_components(
    model: Any,
    df: pl.DataFrame,
    *,
    collect_state_mass: bool = False,
    prepared: bool = False,
) -> RBComponents:
    """Rao-Blackwell composition.

    If ``prepared=True``, ``df`` must already contain the history-derived
    columns produced by ``ClosureStateModel.prepare_history``. This is the
    internal hook used by history-first current scoring.
    """
    score = df if prepared else model.prepare_history(df)
    cfg: SimulationConfig = model.simulation
    n = score.height
    p = len(model.state_cols)
    cache = _build_scoring_cache(model, score)

    pred = np.zeros(n)
    se = np.full(n, np.inf)
    cv = np.full(n, np.inf)
    used = np.zeros(n, dtype=np.int64)
    residual = np.zeros(n)
    tail_mass = np.zeros(n)
    flag_mean = np.zeros((n, p))
    state_all = ([{} for _ in range(n)] if collect_state_mass else None)

    s1 = np.zeros(n)
    s2 = np.zeros(n)
    rs = np.zeros(n)
    ts = np.zeros(n)
    fs = np.zeros((n, p))
    active = np.ones(n, dtype=bool)

    batched = (
        not collect_state_mass
        and cache.snapshot is not None
        and bool(getattr(cfg, "batch_rows", False))
    )
    row_block = int(cfg.row_block) if cfg.row_block is not None else max(n, 1)

    def update_row(
        i: int,
        v: np.ndarray,
        resid_mean: float,
        tail_mean: float,
        flags_sum_row: np.ndarray,
        b: int,
    ) -> None:
        s1[i] += float(v.sum())
        s2[i] += float(v @ v)
        rs[i] += resid_mean * b
        ts[i] += tail_mean * b
        fs[i] += flags_sum_row
        used[i] += b
        k = int(used[i])
        mean = s1[i] / k
        pred[i] = mean
        if k > 1:
            var = max((s2[i] - s1[i] * s1[i] / k) / (k - 1), 0.0)
            se[i] = np.sqrt(var / k)
            cv[i] = se[i] / max(abs(mean), 1e-12)
        residual[i] = rs[i] / k
        tail_mass[i] = ts[i] / k
        flag_mean[i] = fs[i] / k

        enough = k >= cfg.min_paths
        fixed = cfg.mc_se_target is None and cfg.mc_cv_target is None
        hit_se = cfg.mc_se_target is not None and se[i] <= cfg.mc_se_target
        hit_cv = cfg.mc_cv_target is not None and cv[i] <= cfg.mc_cv_target
        if k >= cfg.n_paths or (enough and not fixed and (hit_se or hit_cv)):
            active[i] = False

    while np.any(active):
        act = np.flatnonzero(active)
        if batched:
            for start_i in range(0, len(act), row_block):
                chunk = act[start_i:start_i + row_block]
                remain = cfg.n_paths - used[chunk]
                b_each = np.minimum(cfg.path_block, remain)
                for bval in np.unique(b_each):
                    sel = chunk[b_each == bval]
                    if bval <= 0:
                        active[sel] = False
                        continue
                    V, Rsd, Tail, F = _simulate_rows_block(
                        model, cache, sel, used[sel], int(bval)
                    )
                    for t, i in enumerate(sel):
                        # Fresh contiguous copies keep reduction behavior stable.
                        v = np.array(V[t])
                        rsd = np.array(Rsd[t])
                        tail = np.array(Tail[t])
                        f = np.array(F[t])
                        update_row(
                            int(i), v, float(np.mean(rsd)), float(np.mean(tail)),
                            f.sum(axis=0), int(bval),
                        )
        else:
            for i in act:
                remain = cfg.n_paths - int(used[i])
                if remain <= 0:
                    active[i] = False
                    continue
                b = min(cfg.path_block, remain)
                rr = _simulate_claim_block(
                    model, score, int(i), int(used[i]), int(b),
                    collect_state_mass=collect_state_mass, cache=cache,
                )
                if state_all is not None and rr.state_mass is not None:
                    for code, mass in rr.state_mass.items():
                        state_all[i][code] = state_all[i].get(code, 0.0) + mass
                update_row(
                    int(i), rr.path_values, rr.residual_survival_mass,
                    rr.tail_priced_mass, rr.expected_terminal_flags_sum, b,
                )

    if state_all is not None:
        for i, d in enumerate(state_all):
            k = max(int(used[i]), 1)
            for code in list(d):
                d[code] /= k

    return RBComponents(
        pred, se, cv, used, residual, tail_mass, flag_mean, state_all
    )


# =============================================================================
# Main composer and fitting
# =============================================================================

class ClosureStateModel:
    def __init__(self, *, state_cols: Sequence[str], state_space: StateSpace, activation_model: AbsorbingActivationModel, closure_hazard: FirstClosureHazard | DestinationAwareClosureHazard, terminal_model: BaseTerminalModel, columns: PanelColumns, static_features: Sequence[str] = (), transition_features: Sequence[str] = (), terminal_features: Sequence[str] = (), claim_col: str = CLAIM_ID, simulation: SimulationConfig = SimulationConfig()):
        self.state_cols=list(state_cols); self.state_space=state_space; self.activation_model=activation_model; self.closure_hazard=closure_hazard; self.terminal_model=terminal_model; self.columns=columns; self.static_features=list(static_features); self.transition_features=list(transition_features); self.terminal_features=list(terminal_features); self.claim_col=claim_col; self.simulation=simulation

    def feature_roles(self) -> pl.DataFrame:
        rows=[]
        for role,cols in (("state_definition_absorbing",self.state_cols),("static_fnol",self.static_features),("transition_rollout",self.transition_features),("terminal_model_only",self.terminal_features)):
            rows.extend({"feature":c,"role":role} for c in cols)
        rows.extend([{"feature":self.columns.age,"role":"transition_clock"},{"feature":"_periods_in_state","role":"transition_clock"}])
        d=self.activation_model.design
        if d.history_mode=="activation_times":
            rows.extend({"feature":f"tsa::{c}","role":"activation_history_clock"} for c in self.state_cols)
            rows.extend({"feature":f"tau_left_censored::{c}","role":"activation_history_censoring"} for c in self.state_cols)
            rows.append({"feature":"recent_activations","role":"activation_history_tempo"})
            rows.extend({"feature":f"order::{a}<{b}","role":"activation_history_order"} for a,b in d.ordering_features)
        return pl.DataFrame(rows)

    def prepare_history(self, df: pl.DataFrame) -> pl.DataFrame:
        """Derive state-history features on the full supplied claim history.

        This is prefix-safe: no future row is used to reconstruct an earlier
        valuation. Use this before selecting current rows.
        """
        out = _state_history_features(
            df, state_cols=self.state_cols, columns=self.columns, claim_col=self.claim_col
        )
        if self.claim_col in out.columns and out.height > 10:
            first = (
                out.sort([self.claim_col, self.columns.age])
                .group_by(self.claim_col, maintain_order=True)
                .first()
            )
            if self.activation_model.design.history_mode == "activation_times":
                lc = first.filter(
                    (pl.col(self.columns.age) > 1)
                    & (pl.sum_horizontal([pl.col(c) for c in self.state_cols]) > 0)
                )
                share = lc.height / max(first.height, 1)
                if first.height >= 10 and share > 0.5:
                    warnings.warn(
                        f"{share:.0%} of scored claims have flags active at the "
                        "first supplied snapshot; activation ages are left-censored. "
                        "Supply earlier history where possible.",
                        RuntimeWarning, stacklevel=3,
                    )
            counts = out.group_by(self.claim_col).agg(
                pl.len().alias("_n"), pl.col(self.columns.age).max().alias("_a")
            )
            b = counts.filter(pl.col("_a") > 1)
            share = b.filter(pl.col("_n") == 1).height / max(b.height, 1)
            if b.height >= 10 and share > 0.95:
                warnings.warn(
                    f"{share:.0%} of scored claims supplied a single snapshot at "
                    "age >1; sojourn reads 0. Supply claim history for meaningful "
                    "duration-in-state.",
                    RuntimeWarning, stacklevel=3,
                )
        return out

    def current_snapshot(
        self, history: pl.DataFrame, *, exclude_closed_claims: bool = True
    ) -> pl.DataFrame:
        """Derive history first, then select one latest row per currently-open claim.

        With ``exclude_closed_claims=True`` (default), any claim with an observed
        first-closure row anywhere in the supplied history is removed before the
        latest row is selected. Set it False for retrospective replay use.
        """
        prepared = self.prepare_history(history)
        if exclude_closed_claims:
            closed_ids = (
                prepared.filter(pl.col(self.columns.status) == self.columns.closed_status)
                .select(self.claim_col)
                .unique()
            )
            if closed_ids.height:
                prepared = prepared.join(closed_ids, on=self.claim_col, how="anti")
        return (
            prepared.sort([self.claim_col, self.columns.age])
            .group_by(self.claim_col, maintain_order=True)
            .last()
        )

    def predict_components_prepared(self, prepared_current: pl.DataFrame) -> dict[str, Any]:
        """Score rows whose history features have already been derived."""
        needed = ["_periods_in_state"]
        if self.activation_model.design.history_mode == "activation_times":
            needed += [f"_tau__{c}" for c in self.state_cols]
            needed += [f"_tau_left_censored__{c}" for c in self.state_cols]
        missing = [c for c in needed if c not in prepared_current.columns]
        if missing:
            raise KeyError(
                "predict_components_prepared requires history-derived columns; "
                f"missing {missing}. Use current_snapshot(history) or "
                "predict_current(history)."
            )
        c = rao_blackwell_components(
            self, prepared_current, collect_state_mass=False, prepared=True
        )
        return {
            "prediction": c.prediction,
            "mc_standard_error": c.mc_standard_error,
            "mc_cv": c.mc_cv,
            "n_paths_used": c.n_paths_used,
            "residual_survival_mass": c.residual_survival_mass,
            "tail_priced_mass": c.tail_priced_mass,
            "expected_terminal_flags": c.expected_terminal_flags,
            "composer": "rao_blackwell_flag_paths",
        }

    def predict_prepared(self, prepared_current: pl.DataFrame) -> np.ndarray:
        return self.predict_components_prepared(prepared_current)["prediction"]

    def predict_current_components(self, history: pl.DataFrame) -> dict[str, Any]:
        """Preferred deployment API: history -> latest row -> forward composition."""
        return self.predict_components_prepared(self.current_snapshot(history))

    def predict_current(self, history: pl.DataFrame) -> np.ndarray:
        return self.predict_current_components(history)["prediction"]

    def predict_components(self, df: pl.DataFrame) -> dict[str, Any]:
        """Score supplied rows after deriving history from the supplied frame."""
        return self.predict_components_prepared(self.prepare_history(df))

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        """Score the supplied rows after deriving their available history.

        For one-row-per-claim current-book scoring, use ``predict_current``.
        """
        return self.predict_components(df)["prediction"]

    def simulation_diagnostics(self, df: pl.DataFrame) -> pl.DataFrame:
        prepared = self.prepare_history(df)
        c = rao_blackwell_components(
            self, prepared, collect_state_mass=False, prepared=True
        )
        ids = (
            prepared[self.claim_col].to_numpy()
            if self.claim_col in prepared.columns
            else np.arange(prepared.height)
        )
        return pl.DataFrame({
            self.claim_col: ids,
            "prediction": c.prediction,
            "mc_standard_error": c.mc_standard_error,
            "mc_cv": c.mc_cv,
            "n_paths_used": c.n_paths_used,
            "residual_survival_mass": c.residual_survival_mass,
            "tail_priced_mass": c.tail_priced_mass,
        })
    def state_probability_table_prepared(
        self, prepared_current: pl.DataFrame, *, min_probability: float = 0.0
    ) -> pl.DataFrame:
        """Integrated closure-state probabilities for history-prepared rows."""
        if not self.simulation.force_close_at_horizon:
            raise ValueError("state_probability_table requires force_close_at_horizon=True.")
        c = rao_blackwell_components(
            self, prepared_current, collect_state_mass=True, prepared=True
        )
        ids = (
            prepared_current[self.claim_col].to_numpy()
            if self.claim_col in prepared_current.columns else np.arange(prepared_current.height)
        )
        current = _encode_bits(_binary_matrix(prepared_current, self.state_cols))
        rows = []
        assert c.state_mass is not None
        for i, masses in enumerate(c.state_mass):
            for code, prob in sorted(masses.items(), key=lambda z: -z[1]):
                if prob < min_probability:
                    continue
                bits = _decode_bits(np.array([code]), len(self.state_cols))[0]
                rec = {
                    "_row": i,
                    self.claim_col: ids[i],
                    "current_state_code": int(current[i]),
                    "terminal_state_code": int(code),
                    "closure_probability": float(prob),
                    "residual_survival_mass": float(c.residual_survival_mass[i]),
                    "tail_priced_mass": float(c.tail_priced_mass[i]),
                    "n_paths_used": int(c.n_paths_used[i]),
                }
                rec.update({f: int(bits[j]) for j, f in enumerate(self.state_cols)})
                rows.append(rec)
        return pl.DataFrame(rows) if rows else pl.DataFrame()

    def state_probability_table(self, df: pl.DataFrame, *, min_probability: float = 0.0) -> pl.DataFrame:
        """Integrated closure-state probabilities for the supplied rows.

        History features are derived before composition. For current-book
        scoring, pass ``current_snapshot(history)`` to the prepared variant.
        """
        prepared = self.prepare_history(df)
        return self.state_probability_table_prepared(
            prepared, min_probability=min_probability
        )
    def simulate_terminal_states(self,*args:Any,**kwargs:Any):
        raise RuntimeError("Closure is integrated analytically, so there is no sampled closure endpoint per path. Use state_probability_table().")


def fit_closure_state_model(
    *,
    full_panel: pl.DataFrame,
    state_cols: Sequence[str],
    target_col: str,
    static_features: Sequence[str] = (),
    transition_features: Sequence[str] = (),
    terminal_features: Sequence[str] = (),
    terminal_interactions: Sequence[Sequence[str]] = (),
    columns: PanelColumns = PanelColumns(),
    claim_col: str = CLAIM_ID,
    require_complete_panel: bool = False,
    include_age: bool = True,
    include_sojourn: bool = True,
    activation_C: float = 1.0,
    closure_C: float = 1.0,
    hazard_prior_mass: float = 2.0,
    standardize_design: bool = True,
    clamp_support: bool = True,
    clamp_min_claims: int = 100,
    transition_weighting: str = "risk_row",
    terminal_weighting: str = "claim",
    closure_conditioning: str = "destination",
    future_activation_interactions: Sequence[Sequence[str]] = (),
    history_mode: str = "activation_times",
    recent_activation_window: int = 3,
    ordering_features: Sequence[Sequence[str]] = (),
    terminal_model: BaseTerminalModel | None = None,
    severity_var_power: float = 1.5,
    simulation: SimulationConfig = SimulationConfig(),
) -> ClosureStateModel:
    _validate_feature_roles(full_panel,state_cols=state_cols,static_features=static_features,transition_features=transition_features,terminal_features=terminal_features,claim_col=claim_col)
    bad=absorbing_flag_diagnostics_raw(full_panel,state_cols=state_cols,columns=columns,claim_col=claim_col).filter(pl.col("n_1_to_0_rows")>0)
    if bad.height: raise ValueError("Absorbing flag contract violated. Inspect absorbing_flag_diagnostics().")
    transition=build_transition_panel(full_panel,state_cols=state_cols,columns=columns,claim_col=claim_col,require_complete_panel=require_complete_panel,validate_absorbing=False)
    if transition.height==0: raise ValueError("No consecutive open-claim transition rows are available.")
    terminal_train=build_preclosure_terminal_panel(full_panel,state_cols=state_cols,columns=columns,claim_col=claim_col)
    if target_col not in terminal_train.columns: raise KeyError(f"Target column {target_col!r} is absent.")
    if transition_weighting=="risk_row": tw=np.ones(transition.height)
    elif transition_weighting=="claim": tw=_claim_balanced_weights(transition[claim_col].to_numpy())
    else: raise ValueError("transition_weighting must be 'risk_row' or 'claim'.")
    if terminal_weighting=="claim": sw=_claim_balanced_weights(terminal_train[claim_col].to_numpy())
    elif terminal_weighting=="snapshot": sw=np.ones(terminal_train.height)
    else: raise ValueError("terminal_weighting must be 'claim' or 'snapshot'.")
    design=TransitionDesign(state_cols=state_cols,static_features=static_features,features=transition_features,age_col=columns.age,include_age=include_age,include_sojourn=include_sojourn,clamp_support=clamp_support,history_mode=history_mode,recent_window=recent_activation_window,ordering_features=ordering_features)
    age_vals=transition[columns.age].to_numpy(); soj_vals=transition["_periods_in_state"].to_numpy(); ids=transition[claim_col].to_numpy()
    age_sup,age_tab,age_ok=_supported_max(age_vals,ids,min_claims=clamp_min_claims,floor=int(age_vals.min())); soj_sup,soj_tab,soj_ok=_supported_max(soj_vals,ids,min_claims=clamp_min_claims,floor=0)
    if not age_ok: warnings.warn("Age support is thin at its floor; age clamp falls back to observed maximum.",RuntimeWarning,stacklevel=2); age_sup=int(age_vals.max())
    if not soj_ok: warnings.warn("Sojourn support is thin at zero; sojourn clamp falls back to observed maximum.",RuntimeWarning,stacklevel=2); soj_sup=int(soj_vals.max())
    design.set_support_clips(float(age_sup),float(soj_sup)); design.age_support_table_=age_tab; design.sojourn_support_table_=soj_tab
    if history_mode=="activation_times":
        S=_binary_matrix(transition,state_cols); tau=design._tau_from_frame(transition); ages=age_vals.astype(float); clips=np.zeros(len(state_cols)); centers=np.zeros(len(state_cols))
        for j,c in enumerate(state_cols):
            act=S[:,j]==1
            if not act.any(): continue
            tsa=np.maximum(ages[act]-tau[act,j],0).astype(np.int64); sup,tab,ok=_supported_max(tsa,ids[act],min_claims=clamp_min_claims,floor=0)
            if not ok: warnings.warn(f"{c}: time-since-activation support is thin at zero; clamp falls back to observed maximum.",RuntimeWarning,stacklevel=2); sup=int(tsa.max())
            clips[j]=float(sup); centers[j]=float(np.minimum(tsa,sup).mean()); design.tsa_support_tables_[c]=tab
        design.set_history_normalization(clips,centers)
    activation=AbsorbingActivationModel(design=design,C=activation_C,prior_mass=hazard_prior_mass,standardize=standardize_design).fit(transition,tw)
    if closure_conditioning=="destination": closure: Any=DestinationAwareClosureHazard(design=ClosureTransitionDesign(design),C=closure_C,prior_mass=hazard_prior_mass,standardize=standardize_design).fit(transition,tw)
    elif closure_conditioning=="origin": closure=FirstClosureHazard(design=design,C=closure_C,prior_mass=hazard_prior_mass,standardize=standardize_design).fit(transition,tw)
    else: raise ValueError("closure_conditioning must be 'destination' or 'origin'.")
    if terminal_model is None:
        if terminal_interactions and not future_activation_interactions:
            warnings.warn("terminal_interactions supplied while the default terminal layer is FutureActivationTerminalModel; interpreting them as future_activation_interactions.",RuntimeWarning,stacklevel=2); future_activation_interactions=terminal_interactions
        terminal_model=FutureActivationTerminalModel(state_cols=state_cols,static_features=static_features,features=terminal_features,future_activation_interactions=future_activation_interactions,var_power=severity_var_power)
    tcodes=terminal_train["_terminal_state_code"].to_numpy().astype(np.int64); terminal_model.fit(terminal_train,tcodes,terminal_train[target_col].to_numpy().astype(float),sw)
    open_codes=_encode_bits(_binary_matrix(transition,state_cols)); space=StateSpace(tuple(state_cols),tuple(int(x) for x in np.unique(open_codes)),tuple(int(x) for x in np.unique(tcodes)))
    return ClosureStateModel(state_cols=state_cols,state_space=space,activation_model=activation,closure_hazard=closure,terminal_model=terminal_model,columns=columns,static_features=static_features,transition_features=transition_features,terminal_features=terminal_features,claim_col=claim_col,simulation=simulation)


def fit_multinomial_benchmark(*, full_panel: pl.DataFrame, state_cols: Sequence[str], static_features: Sequence[str] = (), features: Sequence[str] = (), columns: PanelColumns = PanelColumns(), claim_col: str = CLAIM_ID, claim_weighting: bool = True) -> MultinomialStateBenchmark:
    train=build_preclosure_terminal_panel(full_panel,state_cols=state_cols,columns=columns,claim_col=claim_col); w=_claim_balanced_weights(train[claim_col].to_numpy()) if claim_weighting else np.ones(train.height)
    return MultinomialStateBenchmark(state_cols=state_cols,static_features=static_features,features=features).fit(train,train["_terminal_state_code"].to_numpy(),w)


def transition_support_summary(model: ClosureStateModel) -> dict[str, Any]:
    return {"n_flags":len(model.state_cols),"logical_states":model.state_space.n_states,"observed_open_states":len(model.state_space.observed_open_codes),"observed_closure_states":len(model.state_space.observed_closure_codes),"activation_risk_rows":int(model.activation_model.summary()["risk_rows"].sum()),"closure_risk_rows":int(model.closure_hazard.summary()["risk_rows"])}


def history_gate(
    *,
    full_panel: pl.DataFrame,
    state_cols: Sequence[str],
    static_features: Sequence[str] = (),
    transition_features: Sequence[str] = (),
    columns: PanelColumns = PanelColumns(),
    claim_col: str = CLAIM_ID,
    holdout_share: float = 0.3,
    split_seed: int = 23,
    recent_activation_window: int = 3,
    ordering_features: Sequence[Sequence[str]] = (),
    clamp_min_claims: int = 100,
    C: float = 1.0,
    standardize: bool = True,
    transition_weighting: str = "risk_row",
    n_boot: int = 500,
) -> pl.DataFrame:
    """Claim-level held-out log-loss comparison: no history vs activation-time history.

    Rare hazards are explicit rather than fragile: the output reports holdout
    risk rows, events and event rate. A hazard with zero holdout risk rows is
    returned as ``evaluable=False`` with NaN losses instead of failing.
    Zero-event holdouts remain evaluable but are visible in the diagnostics.
    """
    tr = build_transition_panel(
        full_panel, state_cols=state_cols, columns=columns, claim_col=claim_col
    )
    ids = tr[claim_col].to_numpy()
    uniq = np.unique(ids)
    hold_uniq = np.array([
        u for u in uniq
        if _stable_seed(split_seed, u, 0) % 10000 < int(holdout_share * 10000)
    ])
    mask = np.isin(ids, hold_uniq)
    train = tr.filter(pl.Series(~mask))
    hold = tr.filter(pl.Series(mask))
    if train.height == 0 or hold.height == 0:
        raise ValueError("Claim split produced an empty train or holdout set.")

    def make_design(mode: str) -> TransitionDesign:
        d = TransitionDesign(
            state_cols=state_cols,
            static_features=static_features,
            features=transition_features,
            age_col=columns.age,
            history_mode=mode,
            recent_window=recent_activation_window,
            ordering_features=ordering_features if mode == "activation_times" else (),
        )
        av = train[columns.age].to_numpy()
        sv = train["_periods_in_state"].to_numpy()
        ti = train[claim_col].to_numpy()
        a, _, ok = _supported_max(
            av, ti, min_claims=clamp_min_claims, floor=int(av.min())
        )
        s, _, sok = _supported_max(
            sv, ti, min_claims=clamp_min_claims, floor=0
        )
        d.set_support_clips(
            float(a if ok else av.max()),
            float(s if sok else sv.max()),
        )
        if mode == "activation_times":
            S = _binary_matrix(train, state_cols)
            tau = d._tau_from_frame(train)
            ages = av.astype(float)
            clips = np.zeros(len(state_cols))
            centers = np.zeros(len(state_cols))
            for j in range(len(state_cols)):
                act = S[:, j] == 1
                if act.any():
                    tsa = np.maximum(ages[act] - tau[act, j], 0).astype(np.int64)
                    sup, _, ok2 = _supported_max(
                        tsa, ti[act], min_claims=clamp_min_claims, floor=0
                    )
                    sup = sup if ok2 else int(tsa.max())
                    clips[j] = sup
                    centers[j] = np.minimum(tsa, sup).mean()
            d.set_history_normalization(clips, centers)
        return d

    losses: dict[str, dict[str, Any]] = {}

    def record_unavailable(name: str, mode: str, h: pl.DataFrame) -> None:
        losses.setdefault(name, {})[mode] = {
            "loss": np.array([], dtype=float),
            "ids": h[claim_col].to_numpy() if h.height else np.array([], dtype=object),
            "events": float(h["_event_close"].sum()) if name == "closure" and h.height else 0.0,
            "risk_rows": float(h.height),
            "available": False,
        }

    for mode in ("none", "activation_times"):
        d = make_design(mode)
        dc = ClosureTransitionDesign(d)

        for flag in state_cols:
            a = train.filter(pl.col(flag) == 0)
            h = hold.filter(pl.col(flag) == 0)
            name = f"activation::{flag}"
            if a.height == 0 or h.height == 0:
                losses.setdefault(name, {})[mode] = {
                    "loss": np.array([], dtype=float),
                    "ids": h[claim_col].to_numpy() if h.height else np.array([], dtype=object),
                    "events": float(h[f"_activate__{flag}"].sum()) if h.height else 0.0,
                    "risk_rows": float(h.height),
                    "available": False,
                }
                continue
            w = (
                np.ones(a.height)
                if transition_weighting == "risk_row"
                else _claim_balanced_weights(a[claim_col].to_numpy())
            )
            hz = _BinaryHazard(C=C, standardize=standardize).fit(
                d.matrix(a), a[f"_activate__{flag}"].to_numpy(), w
            )
            p = np.clip(hz.predict(d.matrix(h)), 1e-12, 1 - 1e-12)
            y = h[f"_activate__{flag}"].to_numpy().astype(float)
            loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            losses.setdefault(name, {})[mode] = {
                "loss": loss,
                "ids": h[claim_col].to_numpy(),
                "events": float(y.sum()),
                "risk_rows": float(h.height),
                "available": True,
            }

        if train.height == 0 or hold.height == 0:
            record_unavailable("closure", mode, hold)
        else:
            w = (
                np.ones(train.height)
                if transition_weighting == "risk_row"
                else _claim_balanced_weights(train[claim_col].to_numpy())
            )
            hz = _BinaryHazard(C=C, standardize=standardize).fit(
                dc.matrix(train), train["_event_close"].to_numpy(), w
            )
            p = np.clip(hz.predict(dc.matrix(hold)), 1e-12, 1 - 1e-12)
            y = hold["_event_close"].to_numpy().astype(float)
            loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            losses.setdefault("closure", {})[mode] = {
                "loss": loss,
                "ids": hold[claim_col].to_numpy(),
                "events": float(y.sum()),
                "risk_rows": float(hold.height),
                "available": True,
            }

    def claim_means(vals: np.ndarray, cids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(vals) == 0:
            return np.array([], dtype=object), np.array([], dtype=float)
        order = np.argsort(cids, kind="stable")
        sv = vals[order]
        sc = cids[order]
        bounds = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1], True])
        ids_out = np.array([sc[s] for s in bounds[:-1]], dtype=object)
        means = np.array([sv[s:e].mean() for s, e in zip(bounds[:-1], bounds[1:])])
        return ids_out, means

    rng = np.random.default_rng(split_seed + 991)
    rows: list[dict[str, Any]] = []
    for name, r in losses.items():
        a = r["none"]
        b = r["activation_times"]
        available = bool(a["available"] and b["available"])
        risk_rows = float(a["risk_rows"])
        events = float(a["events"])
        event_rate = events / risk_rows if risk_rows > 0 else np.nan

        if not available:
            rows.append({
                "hazard": name,
                "evaluable": False,
                "holdout_risk_rows": risk_rows,
                "holdout_events": events,
                "holdout_event_rate": event_rate,
                "holdout_claims": float(len(np.unique(a["ids"]))),
                "log_loss_none": np.nan,
                "log_loss_history": np.nan,
                "claim_mean_improvement": np.nan,
                "improvement_ci_lo": np.nan,
                "improvement_ci_hi": np.nan,
            })
            continue

        ids_a, ma = claim_means(a["loss"], a["ids"])
        ids_b, mb = claim_means(b["loss"], b["ids"])
        common = np.intersect1d(ids_a, ids_b)
        map_a = {cid: val for cid, val in zip(ids_a, ma)}
        map_b = {cid: val for cid, val in zip(ids_b, mb)}
        dif = np.array([map_a[cid] - map_b[cid] for cid in common], dtype=float)
        imp = float(dif.mean()) if len(dif) else np.nan

        if n_boot > 0 and len(dif):
            boot = np.array([
                dif[rng.integers(0, len(dif), size=len(dif))].mean()
                for _ in range(n_boot)
            ])
            lo, hi = np.quantile(boot, [.025, .975])
        else:
            lo = hi = np.nan

        rows.append({
            "hazard": name,
            "evaluable": True,
            "holdout_risk_rows": risk_rows,
            "holdout_events": events,
            "holdout_event_rate": event_rate,
            "holdout_claims": float(len(common)),
            "log_loss_none": float(np.mean(a["loss"])),
            "log_loss_history": float(np.mean(b["loss"])),
            "claim_mean_improvement": imp,
            "improvement_ci_lo": float(lo),
            "improvement_ci_hi": float(hi),
        })

    return pl.DataFrame(rows).sort(
        "claim_mean_improvement", descending=True, nulls_last=True
    )


# =============================================================================
# Synthetic smoke test
# =============================================================================

def _synthetic_panel(n_claims: int = 700, seed: int = 7) -> pl.DataFrame:
    rng=np.random.default_rng(seed); rows=[]; admin_age=10
    for i in range(n_claims):
        treatment=attorney=litigation=surgery=0; fnol=float(rng.normal()); commercial=float(rng.random()<.25); ultimate=None; claim=[]
        for age in range(1,admin_age+1):
            if not treatment and rng.random()<.12+.04*max(fnol,0): treatment=1
            if treatment and not attorney and rng.random()<.08+.03*commercial: attorney=1
            if treatment and not surgery and rng.random()<.05+.02*(age>4): surgery=1
            if attorney and not litigation and rng.random()<.05: litigation=1
            cp=_expit(np.array([-3.1+.30*age-.65*attorney-.55*litigation+.25*treatment]))[0]; closed=rng.random()<cp
            claim.append({CLAIM_ID:f"C{i:05d}","claim_age":age,"claim_status":"F" if closed else "O","treatment":treatment,"attorney":attorney,"litigation":litigation,"surgery":surgery,"fnol_injury_score":fnol,"fnol_commercial":commercial})
            if closed:
                ultimate=float(np.exp(8+.35*treatment+.65*attorney+.90*litigation+.70*surgery+.25*fnol+.15*commercial+rng.normal(0,.35))); break
        for r in claim: r["ultimate"]=ultimate if ultimate is not None else np.nan
        rows.extend(claim)
    return pl.DataFrame(rows)


def self_test(verbose: bool = True) -> None:
    panel = _synthetic_panel()
    states = ["treatment", "attorney", "litigation", "surgery"]
    model = fit_closure_state_model(
        full_panel=panel,
        state_cols=states,
        target_col="ultimate",
        static_features=["fnol_injury_score", "fnol_commercial"],
        future_activation_interactions=[("attorney", "litigation")],
        simulation=SimulationConfig(
            n_paths=256, min_paths=128, path_block=64, max_steps=60,
            random_seed=19, mc_cv_target=None,
        ),
    )
    assert int(absorbing_flag_diagnostics(panel, state_cols=states)["n_1_to_0_rows"].sum()) == 0

    # Preferred scoring path: derive history before selecting current rows.
    open_history = panel.filter(pl.col("claim_status") == "O")
    current = model.current_snapshot(open_history).head(20)
    a = model.predict_prepared(current)
    b = model.predict_prepared(current)
    assert np.array_equal(a, b)

    # Prepared-row batch invariance.
    left = model.predict_prepared(current[:10])
    right = model.predict_prepared(current[10:])
    assert np.array_equal(a, np.concatenate([left, right]))

    # predict_current performs the same history-first operation.
    selected_ids = current[CLAIM_ID].to_list()
    hist20 = open_history.filter(pl.col(CLAIM_ID).is_in(selected_ids))
    pc = model.predict_current(hist20)
    assert np.array_equal(a, pc)

    probs = model.state_probability_table_prepared(current.head(3))
    for rec in probs.iter_rows(named=True):
        assert (rec["terminal_state_code"] & rec["current_state_code"]) == rec["current_state_code"]

    assert model.state_space.n_states == 16
    comp = model.predict_components_prepared(current.head(5))
    assert comp["composer"] == "rao_blackwell_flag_paths"
    assert np.all(np.isfinite(comp["prediction"]))
    assert np.all(comp["n_paths_used"] > 0)
    assert np.all(comp["tail_priced_mass"] >= 0)
    assert np.all(comp["tail_priced_mass"] <= 1)

    # Invalid terminal interactions fail immediately.
    try:
        TerminalSeverityModel(
            state_cols=states,
            terminal_interactions=[("attorney", "not_a_flag")],
        )
        raise AssertionError("invalid terminal interaction was not rejected")
    except ValueError:
        pass

    # history_gate returns support diagnostics even for rare hazards.
    gate = history_gate(
        full_panel=panel, state_cols=states,
        static_features=["fnol_injury_score", "fnol_commercial"],
        n_boot=10, clamp_min_claims=10,
    )
    assert {"evaluable", "holdout_risk_rows", "holdout_events", "holdout_event_rate"} <= set(gate.columns)

    if verbose:
        print("Closure State Model v7 — standalone")
        print(f"  logical states: {model.state_space.n_states}")
        print(f"  mean prediction: {a.mean():,.0f}")
        print("  history-first current scoring: OK")
        print("  deterministic prepared-row batch invariance: OK")
        print("  terminal interaction validation: OK")
        print("  robust history gate: OK")
        print("  tail-priced-mass diagnostics: OK")
        print("  Rao-Blackwell composer + scoring cache: OK")
        print("all checks passed")


__all__ = [
    "CLAIM_ID","PanelColumns","StateSpace","SimulationConfig",
    "TransitionDesign","ClosureTransitionDesign","AbsorbingActivationModel",
    "FirstClosureHazard","DestinationAwareClosureHazard","MultinomialStateBenchmark",
    "BaseTerminalModel","TerminalSeverityModel","FutureActivationTerminalModel",
    "ClosureStateModel","absorbing_flag_diagnostics","cofiring_diagnostics",
    "activation_closure_diagnostics","build_transition_panel",
    "build_preclosure_terminal_panel","history_gate","fit_closure_state_model",
    "fit_multinomial_benchmark","transition_support_summary","counter_uniform",
    "rao_blackwell_components","self_test",
]

if __name__ == "__main__":
    self_test()
