# Survival-Integrated Development Load
## Comprehensive Technical Reference for v14

**Canonical implementation:** `development_load_v14.py`  
**Purpose:** longitudinal ultimate-severity adjustment for still-open claims, built around a frozen base severity model, a residual severity-by-development model, and a first-closure survival model.

---

## 1. Executive technical summary

The model begins with a frozen claim-severity predictor:

\[
b_i(w)=b(X_{i,w}),
\]

where \(X_{i,w}\) is the information observable for claim \(i\) at valuation age \(w\).

The base predictor answers:

> Given what is visible on this claim now, what ultimate severity does the existing model imply?

The development layer adds a second source of information:

> The claim is still open. How much does its unresolved future development tell us about severity that may not yet be visible in the current snapshot?

v14 decomposes that second question into two modules.

1. **Closure Hazard**
   estimates the distribution of how long the claim will remain open.

2. **Dwell Lift**
   estimates how ultimate severity differs, relative to the frozen base, when a claim has a particular remaining time to first closure.

The composer integrates them:

\[
\boxed{
\hat Y_i(w)
=
b_i(w)
\sum_{r\ge1}
P(R_i=r\mid \mathcal I_{i,w},\text{open at }w)
L(r,w)
}
\]

where

- \(Y_i\) is ultimate severity;
- \(w\) is elapsed claim age in user-defined periods;
- \(R_i\) is remaining dwell until first closure;
- \(L(r,w)\) is the residual severity lift;
- \(\mathcal I_{i,w}\) is information available at valuation.

Define

\[
D_i(w)
=
\sum_r
P(R_i=r\mid\mathcal I_{i,w})
L(r,w).
\]

Then

\[
\boxed{\hat Y_i(w)=b_i(w)D_i(w).}
\]

This is the central object in the entire system.

The base prices the visible claim.  
The hazard prices the claim's unfinished life.  
The lift says what that unfinished life historically means for severity.  
The composer averages across possible futures.

---

# 2. The actuarial problem

The motivation is not simply to improve row-level severity error.

The real operational objective is to make report-cohort ultimates stable through development.

For report cohort \(q\) at development age \(w\), define the booked or emerged ultimate:

\[
T(q,w)
=
\sum_{i:D_i\le w}Y_i
+
\sum_{i:D_i>w}\hat Y_i(w),
\]

where \(D_i\) is first-closure age.

The desired property is:

\[
T(q,w)
\approx
\sum_{i\in q}Y_i
\]

throughout development.

Equivalently,

\[
\boxed{
E(q,w)
=
\frac{
\sum_{D_i\le w}Y_i+
\sum_{D_i>w}\hat Y_i(w)
}{
\sum_{i\in q}Y_i
}
\approx1.
}
\]

This is **full-cohort emergence stability**.

But aggregate flatness alone is insufficient.

A model could make every open claim look like a cohort mean and obtain a stable total while destroying claim-level risk ranking. v14 therefore treats the true objective as a joint condition:

1. **Emergence should be stable.**
2. **Within surviving open claims, conditional calibration should be good.**
3. **The development layer should retain the useful severity ordering already present in the frozen base.**

That three-part criterion drives the evaluation design in v14.

---

# 3. Architecture

The system is intentionally modular.

```text
                         ┌──────────────────────┐
                         │  Frozen Base Model   │
                         │      b(X_t)          │
                         └──────────┬───────────┘
                                    │
                    ┌───────────────┴────────────────┐
                    │                                │
          ┌─────────▼──────────┐           ┌────────▼─────────┐
          │     Dwell Lift     │           │  Closure Hazard  │
          │      L(r,w)        │           │     h_i(k)       │
          └─────────┬──────────┘           └────────┬─────────┘
                    │                                │
                    └───────────────┬────────────────┘
                                    │
                         ┌──────────▼───────────┐
                         │ SurvivalIntegrated  │
                         │   expectation over  │
                         │   future closure    │
                         └──────────┬───────────┘
                                    │
                              Ŷ_i = b_i D_i
```

The primary interfaces are:

- `BaseSeverity`
- `BaseDwellLift`
- `BaseClosureHazard`
- `SurvivalIntegrated`

Concrete strategies include:

### Severity adapters
- `ModelPredictAdapter`
- `PredictionColumnBase`

### Lift models
- `QuadraticDwellLift`
- `RW2DwellLift`

### Hazard models
- `StationaryClosureHazard`
- `OperationalTimeClosureHazard`
- `CohortVaryingClosureHazard`

The top-level fit function remains small:

```python
model = fit_survival_integrated(
    base=base,
    closed_itd=closed_itd,
    target_col="ultimate_loss",
    full_risk_panel=full_risk_panel,
    dwell_lift=lift,
    closure_hazard=hazard,
    periods=PERIODS,
)
```

Method-specific tuning belongs to the strategy constructors rather than to the composer.

---

# 4. Time is user-defined and grain-agnostic

v14 does not know what a month, quarter, half-year, or fiscal period is.

The user supplies integer coordinates:

```python
PERIODS = PeriodColumns(
    age="claim_age",
    report_period="report_period",
    closure_age="first_closure_age",
    status="claim_status",
    closed_status="F",
)
```

The same interface can represent:

```text
monthly:
    age            = months since report
    report_period  = ordered month index

quarterly:
    age            = quarters since report
    report_period  = ordered quarter index

semiannual:
    age            = half-years since report
    report_period  = ordered half-year index
```

No calendar arithmetic belongs inside the model.

## 4.1 Indexing convention

v14 assumes the first open snapshot has:

\[
w=1.
\]

For a claim currently open at age \(w\), the first possible future closure dwell is:

\[
k_0=w+1.
\]

If the claim closes at absolute dwell \(k\), then remaining dwell is:

\[
r=k-w.
\]

Thus the first possible next-period closure corresponds to:

\[
r=1.
\]

A useful identity is:

\[
D=w+r,
\]

where \(D\) is eventual first-closure age.

That identity is also why the observed \((w,r)\) domain is triangular rather than genuinely rectangular.

---

# 5. The frozen base model

The base is deliberately not refitted by the development system.

It may be:

- a GLM;
- a gradient-boosted model;
- a production scoring pipeline;
- or an already-computed prediction column.

The only requirement is a positive prediction vector.

The development layer treats:

\[
\log b(X)
\]

as an offset when estimating residual severity.

This is important.

The base model was trained on historical claims and therefore already contains some average mixture of development states. The development layer should not pretend the base represents an \(r=1\) claim or an undeveloped claim.

Instead, the lift estimates a **residual correction relative to the development mixture already embedded in the base**.

Hence:

\[
\boxed{
\log E[Y\mid b,r,w]
=
\log b+\delta+f(r,w).
}
\]

and

\[
\boxed{
L(r,w)=\exp\{\delta+f(r,w)\}.
}
\]

There is no constraint that:

\[
L(1,w)=1.
\]

A short-to-close claim can legitimately have:

\[
L(1,w)<1
\]

if the frozen base contains more development load than that claim appears to need.

---

# 6. Data architecture

The modules use different populations because they answer different statistical questions.

This is a central design principle.

## 6.1 Base severity population

The base severity model requires known ultimate severity.

In the current ITD setting, it is trained using historical open snapshots from claims whose ultimate outcomes are eventually known.

A currently unresolved claim cannot be used as an ultimate-severity target without inventing the answer.

## 6.2 Dwell Lift population

The lift asks:

> Among claims that looked like this at age \(w\), what residual severity was associated with eventually remaining open another \(r\) periods?

It therefore needs:

- pre-first-closure open snapshots;
- known ultimate \(Y\);
- known first-closure age \(D\);
- hence known retrospective remaining dwell \(r=D-w\).

Still-open censored claims cannot identify \(L(r,w)\) because their eventual \(r\) and ultimate \(Y\) are not yet known.

## 6.3 Closure Hazard population

The hazard asks:

> Conditional on being open now, what is the probability of first closure in the next period?

For this question, currently unresolved claims are highly informative.

They contribute survival information without contributing fake severity outcomes.

The hazard therefore uses the full observable risk panel:

- eventually closed claims;
- still-open claims;
- only transitions with an observable next period.

## 6.4 Governing data principle

\[
\boxed{
\text{Use an observation for the question it can answer.}
}
\]

A censored claim cannot answer ultimate severity.  
It can answer whether it survived the next observed period.

This separation lets the architecture use more of the available data without contaminating targets.

---

# 7. Dwell Lift: statistical role

The Dwell Lift maps development state into residual severity.

Its key coordinates are:

- current elapsed age \(w\);
- remaining time to first closure \(r\).

The conditional model is:

\[
E[Y_i\mid b_i,r,w]
=
b_iL(r,w).
\]

The interpretation of a cell is therefore:

> For claims already open at age \(w\), those that ultimately remained open another \(r\) periods had ultimates approximately \(L(r,w)\) times their frozen-base prediction, conditional on the fitted structure.

The model provides two lift strategies.

---

# 8. Quadratic Dwell Lift

The low-dimensional formulation is:

\[
f(r,w)
=
\beta_1\log r
+\beta_2(\log r)^2
+\gamma_1\log r\log w
+\gamma_2(\log r)^2\log w.
\]

Including the intercept:

\[
\log E[Y]
=
\log b+\delta+f(r,w).
\]

Advantages:

- small parameter count;
- smooth by construction;
- stable on moderate data;
- easy to benchmark;
- computationally inexpensive.

Limitations:

- the functional form imposes substantial global structure;
- local development irregularities may be missed;
- it is not explicitly monotonic.

The quadratic model is useful both as a production candidate and as a baseline against which the more flexible RW2 surface must justify itself.

---

# 9. RW2 Dwell Lift

The RW2 model treats the lift surface as a latent discrete grid:

\[
f_{r,w}.
\]

Instead of assuming a four-term polynomial shape, it penalizes second differences.

Along remaining dwell:

\[
\Delta_r^2f_{r,w}
=
f_{r+1,w}-2f_{r,w}+f_{r-1,w}.
\]

Along elapsed age:

\[
\Delta_w^2f_{r,w}
=
f_{r,w+1}-2f_{r,w}+f_{r,w-1}.
\]

The objective contains:

\[
\lambda_r\|\Delta_r^2f\|^2
+
\lambda_w\|\Delta_w^2f\|^2.
\]

Interpretation:

> Local curvature should change gradually unless the data contain enough evidence to justify otherwise.

This is a smoothing assumption, not a monotonicity assumption.

## 9.1 Identifiability

The surface and intercept cannot both carry an arbitrary constant.

v14 uses a weighted-mean-zero basis for the surface so the intercept remains the global residual level.

## 9.2 Efficient sufficient-statistic fit

The row-level design of an RW2 surface can be enormous.

v14 exploits the fact that the development design depends only on:

- surface cell \((w,r)\);
- optional group level.

For a Tweedie log-link model with heterogeneous frozen-base offsets, the score can be collapsed exactly into pseudo-observations.

For cell/group pair \(c\):

\[
A_c
=
\sum_i
w_i y_i b_i^{1-p},
\]

\[
B_c
=
\sum_i
w_i b_i^{2-p}.
\]

The pseudo response is:

\[
y_c^*=\frac{A_c}{B_c}
\]

with pseudo weight:

\[
w_c^*=B_c.
\]

The resulting estimating equations match the row-level Tweedie score while avoiding an \(n\times d^2\) dense design.

This is a major runtime and memory improvement for large ITD panels.

---

# 10. Lift support and automatic horizon selection

The model should not extrapolate a detailed development surface beyond where the target population provides evidence.

For automatic support, v14 counts unique target claims by elapsed and remaining dwell.

The resolved lift support is based on contiguous support:

\[
d_{\max}^{(L)}
=
\min\{
w_{\max}^{\text{supported}},
r_{\max}^{\text{supported}},
\text{cap}
\}.
\]

A period is supported only if at least:

```python
auto_min_claims_per_dwell
```

target claims contribute.

Older historical claims cannot expand the modern support horizon when `target_period_min` is used.

---

# 11. The RW2 support frontier

A single global \(d_{\max}\) is not enough.

Because

\[
D=w+r,
\]

the upper-right corner of the \((w,r)\) grid is structurally sparse.

A claim already old at \(w=15\) would need an extreme total lifespan to also have \(r=15\).

So v14 computes an age-specific support frontier:

\[
r_{\max}(w).
\]

For each elapsed age, support must be contiguous from \(r=1\).

Example:

```text
r:            1  2  3  4  5  6
target claims 90 74 51  8 27 11
threshold     20
```

The frontier is:

\[
r_{\max}(w)=3,
\]

not 5.

Support cannot reopen after the first unsupported gap.

Scoring then uses:

\[
\boxed{
L(r,w)
=
L(\min\{r,r_{\max}(w)\},w).
}
\]

This prevents the RW2 penalty null space from inventing a trend in cells that have no contiguous empirical support.

If the frontier at a mature age collapses to \(r=1\), that is intentionally conservative. v14 does not fill forward a neighboring age's frontier and pretend support exists.

---

# 12. Historical borrowing

Modern target cohorts may have insufficient long-dwell observations.

Historical data can therefore be allowed to contribute selectively.

The intended weighting pattern is:

\[
\omega_{\text{hist}}(r,w)
=
\lambda
\max\left(
0,
1-\frac{n_{\text{target}}(r,w)}
        {N_{\text{full}}}
\right).
\]

Thus:

- target rows receive weight 1;
- historical rows receive more weight where modern support is weak;
- historical influence fades toward zero where the target population is well populated.

This is preferable to either:

- dropping all historical information; or
- giving old and modern claims equal influence everywhere.

Both lift and hazard expose terminal historical-weight diagnostics.

The key interpretation is:

> How much of the fitted tail is still being learned from the old book?

---

# 13. Closure Hazard: statistical role

The closure module estimates first-closure probabilities.

Let \(K_i\) be absolute first-closure dwell.

Then:

\[
h_i(k)
=
P(K_i=k\mid K_i\ge k,\mathcal I_i).
\]

The stationary hazard is:

\[
\operatorname{logit}h_i(k)
=
\eta_i+c(k),
\]

with

\[
\eta_i
=
\alpha+X_i^\top\theta,
\]

and cubic log-dwell baseline:

\[
c(k)
=
a_1\log k+
a_2(\log k)^2+
a_3(\log k)^3.
\]

The survival probability from current \(k_0\) through \(k-1\) is:

\[
S_i(k)
=
\prod_{j=k_0}^{k-1}(1-h_i(j)).
\]

Hence:

\[
P(K_i=k\mid K_i\ge k_0)
=
S_i(k)h_i(k).
\]

Those probabilities become the weights used to average the Dwell Lift.

---

# 14. Observable next-period risk sets

The hazard should only learn from transitions whose outcome is genuinely observed.

For each open row at age \(w\), the model checks whether age \(w+1\) exists in the panel.

Only then can the row be labeled:

\[
Y^{(H)}_{i,w}
=
1\{\text{first closure occurs at }w+1\}.
\]

If the next observed row jumps from age 3 to age 5, age 3 is not silently labeled a non-closure transition to age 4.

This distinction matters.

A panel gap is missing information.  
It is not survival evidence.

`require_complete_panel=True` can make these gaps fatal. Otherwise v14 warns and excludes the ambiguous transitions.

---

# 15. Stationary Closure Hazard

`StationaryClosureHazard` assumes that, conditional on:

- claim features;
- frozen base;
- development age;
- optional handling group;

the closure mechanism is stable across report/valuation periods.

This should remain the principal benchmark.

A more elaborate hazard should only be retained if it improves held-out emergence or conditional calibration in a durable way.

---

# 16. Operational-time Closure Hazard

Claims handling may speed up or slow down over calendar/report vintages.

Rather than adding an arbitrary period intercept to closure log-odds, operational time warps the claim-development clock.

Let:

\[
s(z)
\]

be a smooth period-specific log-speed.

Define:

\[
k^*=k\exp\{s(z)\}.
\]

Then:

\[
\operatorname{logit}h_i(k)
=
\eta_i+c(k^*).
\]

Interpretation:

\[
e^{s(z)}>1
\]

means a faster settlement clock.

\[
e^{s(z)}<1
\]

means a slower settlement clock.

This is appealing because it expresses process change in the same language as claim age.

---

# 17. Report-period vs valuation-period effects

There are two distinct time-attribution assumptions.

## 17.1 Report-period effect

```python
effect_axis="report_period"
```

The settlement-speed effect belongs to the era in which the claim entered.

For a claim reported at \(q_i\):

\[
z_i(k)=q_i.
\]

It is constant along the future integration path.

Interpretation:

> Claims reported in different vintages behave differently even when handled later.

## 17.2 Valuation-period effect

```python
effect_axis="valuation_period"
```

The effect belongs to the environment in which the claim is being handled.

At future closure dwell \(k\):

\[
\boxed{
z_i(k)=q_i+k-1.
}
\]

So the period effect moves forward during integration.

Interpretation:

> The current operating environment affects settlement speed, regardless of when the claim entered.

## 17.3 Age-period-cohort limitation

Since:

\[
\text{valuation period}
=
\text{report period}
+
\text{development age},
\]

age, report period, and valuation period are not freely identifiable.

v14 does not hide this.

Instead:

```python
operational_time_twins(...)
```

fits both attribution assumptions separately.

`compare_operational_time_axes(...)` then compares their downstream multipliers.

The difference is treated as an explicit model-risk sensitivity.

---

# 18. Compact operational-time clamp

The warped clock must eventually enter a region where the hazard is exactly flat, because the composer's infinite-tail identity requires a finite constant tail.

The default is a hard clip:

\[
\log k^*
=
\operatorname{clip}
(
\log k+s,
\log2,
\log d_{\max}^{(H)}
).
\]

A hard clip is exact but creates a kink in the optimizer.

v14 optionally allows a compact \(C^1\) transition through:

```python
warp_clamp_width > 0
```

Unlike a softplus clamp, this transition becomes **exactly constant** outside a finite band.

That preserves the exact tail contract.

The bands must not overlap:

\[
2w_c
\le
\log d_{\max}^{(H)}-\log2,
\]

where \(w_c\) is `warp_clamp_width`.

If the requested width violates this condition, v14 raises.

---

# 19. Varying-shape Closure Hazard

Operational time assumes period changes can be described as horizontal stretching or compression of the development clock.

That may be too restrictive.

For example, operational improvements could accelerate early routine settlements while leaving long-litigation claims largely unchanged.

`CohortVaryingClosureHazard` allows:

\[
\operatorname{logit}h_i(k)
=
\eta_i+c(k)+
\sum_{j=1}^{J}s_j(z_i)d_j(k),
\]

where:

- \(d_j(k)\) is a low-rank duration basis;
- \(s_j(z)\) is a smooth period coefficient.

This model can change hazard shape, not only speed.

It is more flexible and therefore more difficult to identify.

It should be justified by out-of-time performance, not by in-sample likelihood alone.

---

# 20. Lagged-state hazard

v14 optionally conditions closure on **how the claim's state is changing**, not just its current level.

Enable with:

```python
lagged_state=True
```

The model derives three features from the frozen-base trajectory.

## 20.1 Recent change

\[
\Delta_{i,w}
=
\log b_{i,w}
-
\log b_{i,w^-}.
\]

Exposed as:

```text
lag_log_base_ratio
```

Interpretation:

> Has the current assessment moved materially since the previous observed valuation, and in which direction?

## 20.2 Periods stable

A material change occurs when:

\[
|\Delta_{i,w}|>\texttt{lag_change_tol}.
\]

Define:

\[
S_{i,w}
=
w-w_{i,\text{last material change}}.
\]

Exposed as:

```text
lag_periods_stable
```

This uses the actual integer age axis.

If observations occur at ages 2 and 5, the stability duration reflects three periods rather than one row-to-row transition.

## 20.3 Has prior snapshot

\[
H_{i,w}
=
1\{\text{prior snapshot exists}\}.
\]

Exposed as:

```text
lag_has_prior
```

This variable is important because:

```text
first snapshot
```

is not the same information state as:

```text
claim has been observed before and did not change.
```

Without `lag_has_prior`, both can look like zero recent change.

---

# 21. Lag centering and regularization

The continuous lag features are centered among rows with:

\[
H_{i,w}=1.
\]

Rows with no prior snapshot remain zero on the centered continuous lag features.

This makes the first-snapshot distinction reside primarily in `lag_has_prior` rather than in arbitrary zero fills.

The lag variables can be weakly identified, particularly if the frozen base changes very little within claims.

v14 therefore provides:

```python
lag_ridge
```

specified on the standardized feature scale.

This is useful because a feature such as log(base ratio) may have a standard deviation near zero. Without scale-aware regularization, a numerically huge coefficient can represent a modest actual effect.

---

# 22. Lagged-state scoring requirements

To compute transition state correctly, scoring should ideally receive each claim's history through the valuation being evaluated.

For example:

```text
claim A:
age 1
age 2
age 3  ← current valuation
```

If the scoring frame contains only:

```text
claim A:
age 3
```

then v14 cannot reconstruct the age-2 state.

Every row becomes a first snapshot:

\[
H_{i,w}=0.
\]

The model still scores, but it degrades to its first-snapshot interpretation and emits a warning when this affects most rows.

This is one reason vintage evaluation must score the full history and mask evaluation rows afterwards.

---

# 23. Group effects

Both the lift and hazard can include a broad group effect:

```python
group_col="handling_unit"
```

Examples:

- broad handling organization;
- claims segment;
- operational team;
- jurisdictional grouping.

These are intentionally not designed for very high-cardinality adjuster IDs.

The fitted effects are identified under a weighted-mean-zero constraint.

For lift:

\[
\log L_i(r,w)
=
f(r,w)+u^{(L)}_{g_i}.
\]

For hazard:

\[
\operatorname{logit}h_i(k)
=
\eta_i+c(k)+u^{(H)}_{g_i}.
\]

With:

```python
group_penalty=0
```

they are ordinary fixed effects under the identification constraint.

Unseen groups at scoring receive pooled effect zero.

A crucial data rule is that group membership should represent the state known **at that valuation**, not the claim's eventual final handling unit.

---

# 24. Independent lift and hazard support

The lift and hazard have different data.

Therefore:

\[
\boxed{
d_{\max}^{(L)}
\neq
d_{\max}^{(H)}
}
\]

is entirely legitimate.

The lift may have shorter support because it requires:

- resolved claim;
- known ultimate;
- known first closure.

The hazard may extend farther because censored open claims still supply survival information.

Configuration semantics:

### Explicit integer
Uses that support.

### Lift `d_max="auto"`
Resolves from the closed ITD population.

### Hazard `d_max="auto"`
Resolves independently from the full hazard risk panel.

### Hazard `d_max=None`
May inherit the resolved lift support when composed.

The composer keeps both horizons separately.

---

# 25. Survival integration in detail

Suppose a claim is open at age \(w\).

Then:

\[
k_0=w+1.
\]

For each possible absolute closure dwell \(k\ge k_0\):

\[
r=k-w.
\]

The closure probability is:

\[
p_i(k)
=
S_i(k)h_i(k),
\]

where:

\[
S_i(k)
=
\prod_{j=k_0}^{k-1}(1-h_i(j)).
\]

The development multiplier is:

\[
\boxed{
D_i(w)
=
\sum_{k=k_0}^{\infty}
p_i(k)
L(k-w,w).
}
\]

Final prediction:

\[
\boxed{
\hat Y_i(w)
=
b_i(w)D_i(w).
}
\]

This is not a heuristic adjustment.

It is the expected residual severity lift under the fitted distribution of future closure time.

---

# 26. Reading the lift heatmap correctly

For the RW2 model, the fitted heatmap displays:

\[
L(r,w).
\]

Axes:

- x-axis: remaining dwell \(r\);
- y-axis: current elapsed age \(w\);
- color: residual severity multiplier.

Example:

\[
L(6,4)=1.35.
\]

Interpretation:

> Among claims already open at age 4, claims that ultimately remained open another six periods had expected ultimate severity about 35% above the frozen-base prediction, conditional on the fitted model.

The support-frontier curve marks:

\[
r_{\max}(w).
\]

Cells beyond the curve are not independently estimated. They are clamped to the last contiguously supported lift.

The heatmap therefore answers:

> What is each possible future development path worth?

It does **not** by itself give the claim's final multiplier.

The hazard determines:

> How plausible is each path?

The integration combines the two.

---

# 27. Tail behavior

The `extend` mode is designed so the infinite future does not require arbitrary truncation.

Eventually:

- the lift is flat;
- hazard baseline is flat;
- future period effects are flat;
- operational-time warp is flat.

Suppose the process reaches a point \(T\) where both hazard and lift are constant.

Let:

\[
S_T
\]

be survivor probability entering the flat region, and:

\[
L_T
\]

the terminal lift.

Then:

\[
\sum_{k\ge T}
S_kh_kL_T
=
L_TS_T,
\]

assuming a positive finite terminal hazard so eventual closure probability is one.

Therefore the infinite tail is evaluated exactly.

The numerical integration horizon is only the point where the exact tail identity becomes available.

---

# 28. `extend` vs `terminal`

v14 supports two tail modes.

## 28.1 `extend`

This is the preferred model.

Absolute development time continues.

Hazard and lift remain at their terminal supported behavior once their respective supports are exhausted.

The remaining infinite mass is collapsed exactly.

## 28.2 `terminal`

This is a compatibility/sensitivity path.

It places residual survivor mass at a terminal lift after the finite hazard horizon.

This is useful for comparison but carries a different modeling assumption.

`compare_tail_modes(...)` shows how much the result depends on this choice.

---

# 29. Batch invariance

Because the tail integration is exact once the model becomes flat:

\[
\hat Y_i
\]

must not depend on which other claims happen to be scored in the same batch.

Thus:

```python
model.predict(all_claims)
```

must equal the concatenation of predictions from arbitrary claim-contiguous chunks.

This is an important invariant.

A batch-dependent integration horizon would be a modeling bug, not merely a performance detail.

---

# 30. Asymptotic uncertainty

Each fitted module estimates an approximate covariance matrix.

The model can generate parameter draws:

```python
model.predict_asymptotic_draws(...)
```

The draw contracts are important:

- same concrete runtime class;
- same period configuration;
- same support;
- RW2 retains the fitted support frontier;
- group effects remain in their correct parameter block.

The asymptotic approach is fast.

Its limitation is that lift and hazard draws are marginal; cross-module covariance is ignored.

---

# 31. Joint claim bootstrap

For portfolio or cohort uncertainty, v14 supports a joint cluster bootstrap.

Claims may appear in:

- both lift and hazard panels;
- lift only;
- hazard only.

The resampling design therefore has three strata:

```text
shared
lift_only
risk_only
```

Shared claims receive the same bootstrap draw in both module fits.

Bootstrap cluster IDs are rebuilt so duplicates are treated as separate resampled clusters.

The point-fit supports are pinned:

\[
d_{\max}^{(L)}
\]

and

\[
d_{\max}^{(H)}
\]

do not change across replicates.

This prevents bootstrap noise from redefining the model domain in each replicate.

---

# 32. Core diagnostics

A fitted model should be examined from several complementary angles.

## 32.1 Dwell Lift surface

Inspect:

```python
lift.surface_table()
```

Look for:

- interpretable gradient in \(r\);
- behavior across \(w\);
- support frontier;
- sparse mature-age rows;
- abrupt shapes driven by very few claims.

## 32.2 Hazard by age

Inspect:

\[
h_i(k)
\]

for representative claims or important segments.

Check:

- early closure;
- middle development;
- terminal behavior;
- sensitivity to major features.

## 32.3 Remaining-life distribution

For a current claim:

\[
P(R=r\mid X,w).
\]

This is often the most intuitive way to explain what the hazard contributes to the final multiplier.

## 32.4 Base vs integrated prediction by age

Compare:

- frozen-base total;
- integrated-prediction total;
- actual eventual ultimate.

The development layer should reduce systematic age bias rather than simply rescale the entire book.

## 32.5 Multiplier distribution

Inspect:

\[
D_i(w).
\]

Important questions:

- How often is \(D<1\)?
- How large are the upper-tail multipliers?
- Does \(D\) increase mechanically with age?
- Which claims receive large corrections?
- Are corrections stable across refits?

---

# 33. Full-cohort emergence

`emergence_surface()` is the principal actuarial-triangle diagnostic.

For each report cohort \(q\) and age \(w\):

\[
T(q,w)
=
\sum_{\text{closed by }w}Y_i
+
\sum_{\text{open at }w}\hat Y_i(w).
\]

Then:

\[
E(q,w)
=
\frac{T(q,w)}
{\sum_iY_i}.
\]

Ideal behavior:

\[
E(q,w)\approx1
\]

at every useful age.

At full closure:

\[
E(q,w)=1
\]

exactly.

## 33.1 Complete valuation requirement

By default, an open claim expected to appear in the triangle column must have an actual snapshot at age \(w\).

If it is known to remain open but has no row at that age, v14 raises.

This protects the accounting identity.

Otherwise the claim would silently disappear from both the open-prediction contribution and the closed-actual contribution.

---

# 34. Open-survivor calibration

`replay_surface()` answers a different question.

At age \(w\), it evaluates only claims represented by pre-first-closure open snapshots.

Define:

\[
\mathcal O_{q,w}
=
\{\text{claims still open and observed at }w\}.
\]

Then aggregate survivor calibration is:

\[
\frac{
\sum_{i\in\mathcal O_{q,w}}\hat Y_i(w)
}{
\sum_{i\in\mathcal O_{q,w}}Y_i
}.
\]

This is not the triangle column.

It isolates the population to which the unresolved-development mechanism actually applies.

A useful shorthand is:

> Emergence asks whether the reserve is right.  
> Survivor calibration asks whether the open-claim mechanism is right.

---

# 35. Conditional calibration by severity stratum

Aggregate survivor calibration can also be gamed.

v14 therefore partitions open claims into severity strata and calculates:

\[
R_{q,w,j}
=
\frac{
\sum_{i\in j}\hat Y_i(w)
}{
\sum_{i\in j}Y_i
}.
\]

A well-calibrated model should show:

\[
R_{q,w,j}\approx1
\]

across deciles.

If the total column is near 1 but high-severity deciles are low and low-severity deciles are high, dollars are merely being shuffled across claims.

That is exactly the failure conditional calibration is intended to expose.

---

# 36. Model deciles vs frozen-base deciles

`replay_surface()` supports two partitioning choices.

## 36.1 `decile_source="model"`

Rank claims by:

\[
\hat Y_i.
\]

This answers:

> Is the finished model calibrated across its own risk ordering?

Best for final model diagnostics.

## 36.2 `decile_source="base"`

Rank claims by:

\[
b_i.
\]

This creates a fixed partition across competing development candidates.

It answers:

> Relative to the original severity ranking, did the development model improve calibration without merely changing which claims fall into which groups?

This is the preferred partition for hyperparameter selection.

---

# 37. Surface summary metrics

For each `(report_period, elapsed_age)` cell, v14 computes several metrics.

## 37.1 Column ratio

\[
\text{column ratio}
=
\frac{\sum_j \hat Y_j}{\sum_j Y_j}.
\]

## 37.2 Decile dispersion

For decile calibration ratios \(R_j\):

\[
\boxed{
C
=
\sqrt{
\frac{1}{J}
\sum_j
(\log R_j)^2
}.
}
\]

Lower is better.

Using log ratios makes over- and underprediction more symmetric.

## 37.3 Model severity spread

\[
S^{(M)}
=
\frac{
\text{mean prediction in top severity stratum}
}{
\text{mean prediction in bottom severity stratum}
}.
\]

## 37.4 Base severity spread

\[
S^{(B)}
=
\frac{
\text{mean frozen-base prediction in top stratum}
}{
\text{mean frozen-base prediction in bottom stratum}
}.
\]

## 37.5 Signal retention

\[
\boxed{
\text{signal retention}
=
\frac{S^{(M)}}{S^{(B)}}.
}
\]

Interpretation:

- around 1: severity separation preserved;
- below 1: development model compresses base signal;
- above 1: development model increases separation.

When using frozen-base deciles, this is especially interpretable because numerator and denominator are evaluated on the same fixed strata.

---

# 38. The paired validation test

A model change should not be judged by one metric.

The desired move is:

\[
\boxed{
\text{lower emergence / conditional calibration error}
}
\]

while:

\[
\boxed{
\text{signal retention remains acceptably high}.
}
\]

A development layer that improves flatness but drives retention from 1.0 to 0.5 is suspicious.

It may be obtaining aggregate stability by homogenizing predictions.

Conversely, a model that preserves separation perfectly but leaves strong age drift has not solved the reserving problem.

The target is both.

---

# 39. Vintage backtesting

In-sample historical replay can look strong even when the model is exploiting information patterns that would not have been available at the time.

v14 therefore includes deployment-like vintage evaluation.

For cutoff \(c\):

### Lift fit
Use only claims whose eventual outcome was knowable by \(c\).

### Hazard fit
Use only risk rows observable by \(c\).

### Scoring
Score the full historical panel.

### Evaluation
Apply a mask for rows valued after \(c\).

This ordering is critical for lagged-state hazards.

A claim may have pre-cutoff history that should inform its first post-cutoff state.

If the scoring frame were first truncated to post-cutoff rows, that history would disappear.

---

# 40. Existing-book vs future-cohort vintages

The vintage test reports two distinct populations.

## 40.1 Existing book

Claims reported on or before cutoff:

\[
q_i\le c.
\]

Question:

> If this model had been frozen at cutoff \(c\), how would it have reserved the claims already on the books?

## 40.2 Future cohorts

Claims reported after cutoff:

\[
q_i>c.
\]

Question:

> Does the model generalize to new cohorts whose claims were not even present at the cutoff?

These should not be pooled casually.

They represent different extrapolation tasks.

---

# 41. Smoothing selection

The RW2 lift and period-effect hazard both contain smoothing hyperparameters.

v14 selects these using held-out cohort behavior rather than training deviance alone.

Typical objective:

```python
objective="decile_dispersion"
```

with:

```python
decile_source="base"
retention_floor=0.95
```

A candidate is admissible only if:

- enough evaluation cells survive;
- the objective is finite;
- optional absolute spread condition passes;
- signal retention remains above the chosen floor.

The selected model minimizes conditional calibration error among admissible candidates.

This reframes smoothing from:

> Which surface fits rows best?

to:

> Which surface produces the best held-out actuarial behavior without destroying severity discrimination?

---

# 42. Model comparison hierarchy

A practical comparison ladder is:

| Lift | Hazard |
|---|---|
| Quadratic | Stationary |
| Quadratic | Operational-time, report-period |
| Quadratic | Operational-time, valuation-period |
| Quadratic | Varying-shape |
| RW2 | Stationary |
| RW2 | Operational-time, report-period |
| RW2 | Operational-time, valuation-period |
| RW2 | Varying-shape |

Then repeat relevant hazards with:

```python
lagged_state=True
```

where transition-state information is available and useful.

The most elaborate specification should not be assumed best.

Each extra degree of freedom should earn its place through:

- emergence;
- survivor calibration;
- signal retention;
- vintage performance;
- stability;
- interpretability.

---

# 43. Recommended visual diagnostics

The companion plotting module can summarize the model with ten useful views.

## 43.1 Dwell Lift heatmap

Displays:

\[
L(r,w)
\]

with the RW2 support frontier.

Question:

> What does each possible unresolved-development path imply about severity?

## 43.2 Remaining-life distribution

Displays:

\[
P(R=r\mid X,w).
\]

Question:

> Which future closure paths does the hazard believe are plausible for this claim?

## 43.3 Frozen base vs integrated prediction by age

Question:

> Does the development layer remove systematic age bias?

## 43.4 Full-cohort emergence curves

Question:

> Does booked ultimate remain stable as claims close?

## 43.5 Survivor calibration heatmap

Axes:

- development age;
- severity decile.

Color:

\[
\text{predicted}/\text{actual}.
\]

Question:

> Is the model right across the open-claim severity spectrum?

## 43.6 Paired emergence + survivor diagnostic

Top:

- full-cohort emergence.

Bottom:

- survivor conditional calibration.

Question:

> Is the reserve right, and is it right for the right claims?

## 43.7 Signal retention

Displays:

\[
S^{(M)}/S^{(B)}.
\]

Question:

> Did improved flatness come at the cost of severity discrimination?

## 43.8 Lagged-state hazard effects

Question:

> How does closure probability change when the assessment is moving versus stable?

## 43.9 Settlement-speed effect

Displays:

\[
e^{s(z)}
\]

across report or valuation period.

Question:

> Has the claims process structurally sped up or slowed down?

## 43.10 Vintage matrix

Rows:

- cutoff vintage.

Columns:

- forward development age.

Color:

- emergence error or conditional calibration error.

Question:

> Where does the model fail out of time, and is that failure concentrated in the existing book or new cohorts?

---

# 44. Key assumptions

The model is transparent enough that its assumptions can be stated directly.

## 44.1 Base proportionality

The Dwell Lift assumes a frozen log-base offset:

\[
\log E[Y]
=
\log b+f(r,w).
\]

This implies a unit slope on \(\log b\).

v14 therefore fits a diagnostic free slope:

\[
\log E[Y]
=
a+s\log b+f(r,w)
\]

and reports whether \(s=1\) is credible.

A materially different slope means base-model error may leak into the development surface.

## 44.2 First closure is a meaningful development state

The framework assumes first-closure timing carries information about unresolved severity.

If administrative closure is noisy, inconsistent, or weakly related to claim maturation, the architecture may have little useful signal.

## 44.3 Flat tails are acceptable beyond empirical support

The model deliberately prefers:

\[
\text{flat extrapolation}
\]

to unconstrained trend continuation in unsupported regions.

That is conservative, not data-free.

It states explicitly:

> Beyond where the data support shape, retain the final supported level rather than invent new curvature.

## 44.4 Hazard link

The current hazard is discrete-time logistic.

It is not an exact continuous-time proportional-hazards model.

This is an implementation choice and should be interpreted accordingly.

## 44.5 Period-effect extrapolation

Future period effects beyond the fitted right edge remain flat.

This assumes the latest observed operating environment persists.

## 44.6 Lagged-state observability

Transition-state features require enough history at scoring.

Current-only scoring frames intentionally lose that information.

---

# 45. Important failure modes

## 45.1 Artificial flatness

Symptom:

- emergence improves;
- signal retention collapses;
- decile calibration fans.

Interpretation:

The model may be moving dollars across claims rather than learning unresolved severity.

## 45.2 RW2 unsupported corner

Symptom:

- very large terminal lifts;
- surface trend continues into sparse mature-age/high-\(r\) cells.

Protection:

- support frontier;
- clamping;
- support diagnostics.

## 45.3 Excessive historical tail dependence

Symptom:

- high terminal historical-weight share.

Interpretation:

The modern book has not yet produced enough evidence to identify its own tail.

## 45.4 Operational-time boundary saturation

Symptom:

- many rows on the warped-clock boundary.

Interpretation:

The speed parameter may be trying to push beyond identifiable baseline support.

Inspect sensitivity to:

- support horizon;
- starting values;
- clamp width;
- report vs valuation attribution.

## 45.5 APC attribution instability

Symptom:

- report-period and valuation-period twins produce materially different multipliers.

Interpretation:

The observed data do not strongly determine where the process-time effect belongs.

Treat the spread as model risk.

## 45.6 Lagged-state scoring on current-only rows

Symptom:

- almost all `lag_has_prior=0`;
- warning on scoring.

Interpretation:

The transition-state model is not receiving the history it was designed to use.

## 45.7 Incomplete emergence panel

Symptom:

- an open claim has no snapshot at a requested evaluation age.

Default behavior:

- raise.

Reason:

Silently omitting the claim breaks the triangle accounting identity.

## 45.8 Overly flexible model wins only in-sample

Symptom:

- strong replay;
- weak vintage performance.

Interpretation:

The extra flexibility is fitting historical development idiosyncrasies rather than portable structure.

---

# 46. What each public diagnostic means

## `lift.summary()`

Useful fields include:

- fitted mode;
- resolved support;
- base-slope diagnostic;
- total ratios;
- target vs historical contribution;
- terminal historical share;
- group information.

## `lift.support_table()`

Shows target/historical support across fitted cells.

## `lift.surface_table()`

For RW2:

- elapsed dwell;
- remaining dwell;
- fitted lift;
- support frontier;
- target claims in cell.

## `hazard.summary()`

Shows:

- hazard mode;
- effect axis;
- event rate;
- resolved support;
- historical borrowing;
- optimization status;
- lag coefficients and centering when enabled.

## `hazard.period_effect_table()`

For operational-time:

- log speed;
- speed multiplier.

For varying-shape:

- fitted shape coefficients;
- implied logit shifts at selected dwell points.

## `model.tail_diagnostics()`

Shows:

- lift support;
- hazard support;
- terminal historical dependence;
- tail mode.

## `model.integration_horizon(frame)`

Shows where the explicit integration becomes eligible for the exact flat-tail collapse.

---

# 47. Core helper evaluations

## `replay_closed(...)`

Basic age-level historical replay.

Useful for a quick comparison, but less demanding than the v14 surfaces.

## `replay_surface(...)`

Open-survivor conditional calibration.

## `surface_summary(...)`

Collapses survivor surfaces into:

- column ratio;
- decile dispersion;
- decile spread;
- base spread;
- signal retention.

## `surface_score(...)`

Scalar evaluation summary for tuning.

## `emergence_surface(...)`

True full-cohort actuarial emergence.

## `vintage_backtest(...)`

Deployment-like out-of-time evaluation.

## `select_smoothing(...)`

Held-out tuning against actuarial calibration rather than row-level fit alone.

## `compare_operational_time_axes(...)`

APC attribution sensitivity.

## `compare_tail_modes(...)`

Tail-assumption sensitivity.

## `cluster_bootstrap(...)`

Joint claim-level uncertainty refit.

---

# 48. Suggested production validation sequence

A disciplined model review can follow this order.

### Step 1: Validate the frozen base

Check whether the base still carries useful severity ranking and whether its log-slope diagnostic is reasonably compatible with 1.

### Step 2: Fit the simplest development architecture

Start with:

```text
QuadraticDwellLift
+
StationaryClosureHazard
```

### Step 3: Inspect learned mechanisms

Review:

- lift surface;
- hazard by age;
- remaining-life distributions;
- multiplier distribution.

### Step 4: Inspect support

Review:

- lift \(d_{\max}\);
- hazard \(d_{\max}\);
- RW2 support frontier;
- historical tail shares.

### Step 5: Evaluate actuarial behavior

Review:

- full-cohort emergence;
- open-survivor calibration;
- signal retention.

### Step 6: Run vintage backtests

Separate:

- existing book;
- future cohorts.

### Step 7: Add flexibility one feature at a time

Examples:

- RW2 lift;
- operational time;
- varying shape;
- lagged state;
- group effects.

Require each extension to improve held-out behavior.

### Step 8: Quantify model-risk sensitivities

Compare:

- report-period vs valuation-period operational time;
- extend vs terminal tail;
- smoothing settings;
- bootstrap uncertainty.

### Step 9: Freeze model and diagnostics together

A production version should freeze not only coefficients but also:

- support rules;
- frontier threshold;
- lag threshold;
- smoothing parameters;
- period-axis convention;
- tail assumptions;
- evaluation definitions.

---

# 49. Interpretation of the final multiplier

It is useful to resist treating:

\[
D_i(w)
\]

as an arbitrary "development factor."

It is a conditional expectation.

Suppose the hazard for one claim implies:

```text
remaining dwell     probability     lift
1                   0.35            0.95
2                   0.25            1.05
3                   0.18            1.18
4                   0.12            1.35
5+                  0.10            1.50
```

Then approximately:

\[
D
=
0.35(0.95)
+
0.25(1.05)
+
0.18(1.18)
+
0.12(1.35)
+
0.10(1.50).
\]

The multiplier is high only if:

1. long unresolved paths carry high residual severity; and
2. the hazard gives those paths meaningful probability.

This separation is what makes the architecture interpretable.

---

# 50. Why this is different from a traditional age factor

A simple age-development factor might estimate:

\[
g(w)
\]

and use:

\[
\hat Y=b(X)g(w).
\]

That approach says:

> Every claim of the same age gets the same adjustment.

v14 instead estimates:

\[
D(X,w)
=
\sum_r
P(R=r\mid X,w)L(r,w).
\]

So two claims at the same age can receive different development loads because their future closure distributions differ.

This is the main modeling advantage.

The model does not merely know **how old** the claim is.

It tries to infer **what kind of unfinished claim it is**.

---

# 51. Why first-closure survival is useful

Current claim features may lag latent severity.

A difficult claim may not yet show its ultimate cost explicitly, but it may already exhibit:

- prolonged unresolved status;
- unstable assessment;
- repeated revisions;
- handling patterns associated with slow closure.

Continued openness is therefore a form of information.

The survival model formalizes that information rather than hiding it inside an age factor.

The Dwell Lift then asks whether that survival state historically corresponded to larger ultimate severity after controlling for the frozen base.

---

# 52. Limits of interpretation

The model is predictive, not automatically causal.

A large lift for long remaining dwell does not mean:

> Keeping a claim open causes severity.

It means:

> Among claims with similar frozen-base predictions and modeled covariates, claims that remain unresolved longer have historically had different ultimate severity.

Similarly, a handling-group effect may capture:

- operational behavior;
- case mix;
- assignment rules;
- omitted risk characteristics.

It should not automatically be interpreted as a causal team-performance effect.

---

# 53. Governing intuition

The entire model can be summarized with two questions.

### Question 1

> Given everything observable today, how long is this claim likely to remain unresolved?

The Closure Hazard answers this.

### Question 2

> If it remains unresolved that long, what does that historically imply about severity not already priced by the frozen base?

The Dwell Lift answers this.

The composer averages the possible futures:

\[
\boxed{
\hat Y
=
\text{visible severity}
\times
\text{expected residual development load}.
}
\]

The evaluation framework then asks a third question:

> Does this mechanism make cohort ultimates stable without erasing useful claim-level severity information?

That is the central v14 standard.

---

# 54. Final conceptual map

```text
RAW LONGITUDINAL CLAIM PANEL
          │
          ├───────────────────────────────────────────────┐
          │                                               │
          ▼                                               ▼
FROZEN BASE SEVERITY                               FULL RISK PANEL
b(X_t)                                             open → next-period outcome
          │                                               │
          │                                               ▼
          │                                      CLOSURE HAZARD
          │                                      P(R=r | information)
          │                                               │
          ▼                                               │
RESOLVED CLOSED-CLAIM ITD PANEL                           │
known Y, known closure age                                │
          │                                               │
          ▼                                               │
DWELL LIFT                                                │
L(r,w)                                                    │
          │                                               │
          └──────────────────────┬────────────────────────┘
                                 ▼
                       SURVIVAL INTEGRATION
                    D(X,w)=Σ P(R=r|X,w)L(r,w)
                                 │
                                 ▼
                         FINAL ULTIMATE
                         Ŷ=b(X)D(X,w)
                                 │
                 ┌───────────────┼────────────────┐
                 ▼               ▼                ▼
          EMERGENCE       SURVIVOR SURFACE   SIGNAL RETENTION
          reserve right?  mechanism right?   signal preserved?
                                 │
                                 ▼
                         VINTAGE BACKTEST
                        deployment-like test
```

---

# 55. Bottom line

v14 is not best thought of as a second severity model.

It is a **development-state layer around a frozen severity model**.

It separates:

\[
\text{what is visible now}
\]

from:

\[
\text{what continued unresolved development implies may still be hidden}.
\]

Its core statistical structure is:

\[
\boxed{
\hat Y_i
=
b_i
\sum_r
P(R_i=r\mid\mathcal I_i)
L(r,w_i).
}
\]

Its core actuarial validation structure is:

\[
\boxed{
\text{stable emergence}
+
\text{conditional survivor calibration}
+
\text{severity signal retention}.
}
\]

And its core production discipline is:

\[
\boxed{
\text{use each data source only for the question it can answer,
make unsupported tails explicit,
and require added flexibility to survive vintage testing.}
}
