# Closure State Model
## General Explainer for v7

**Canonical implementation:** `closure_state_model_v7.py`  
**Purpose:** predict ultimate claim severity for an open claim by modeling how its observable claim state may evolve before first closure, then averaging the terminal outcome across those possible futures.

---

## 1. The idea in one sentence

The Closure State Model asks:

> Given what is known about the claim today, what important claim states are likely to appear before closure, when is the claim likely to close, and what would those possible terminal paths imply for ultimate severity?

It treats claim development as a probabilistic path through an interpretable state space rather than as a single age adjustment.

---

## 2. Why a state model?

An open claim is not merely an immature version of a closed claim.

As it develops, important events can appear:

- treatment begins;
- an attorney becomes involved;
- litigation begins;
- surgery occurs;
- other durable claim conditions become known.

These events can alter both:

1. how the claim is likely to develop from that point forward; and
2. what its eventual severity is likely to be.

A useful model should therefore distinguish **what was known at FNOL**, **what has emerged so far**, and **what may still emerge before closure**.

---

## 3. Three kinds of information

The architecture deliberately keeps three ideas separate.

### 3.1 Static FNOL information

These are facts known at or near first notice of loss and treated as constant over the claim's life.

Examples might include:

- initial injury information;
- accident characteristics;
- policy or vehicle characteristics;
- claimant characteristics available at FNOL;
- initial loss circumstances.

Call these features:

\[
X_i^{(0)}.
\]

They do **not** define the state space. They provide persistent claim context.

Crucially, they can inform both:

- the probability of future state development and closure; and
- the terminal severity model.

This preserves a direct role for FNOL information throughout the architecture.

### 3.2 Time-varying state flags

Let

\[
S_{i,t}=(S_{i,t1},\ldots,S_{i,tp})
\]

be binary claim-state flags at age \(t\).

Each flag is **absorbing**:

\[
0\rightarrow1,
\]

but never

\[
1\rightarrow0.
\]

The interpretation is therefore not necessarily "currently true." It is closer to:

> Has this development ever occurred by this valuation?

For example, once attorney involvement has occurred, the attorney flag remains part of the claim's development history even if a later snapshot no longer explicitly mentions it.

### 3.3 Other model features

The implementation also permits:

- `transition_features`: additional predictors used during state/closure rollout;
- `terminal_features`: predictors used only in the terminal outcome model.

These remain separate from the absorbing state definition.

---

## 4. The state space

With \(p\) binary flags there are logically

\[
2^p
\]

possible states.

For four flags such as

```text
treatment
attorney
litigation
surgery
```

the logical state space contains 16 combinations.

But absorbing structure sharply restricts movement.

If the current state is

```text
treatment = 1
attorney  = 1
litigation = 0
surgery   = 0
```

a future state may add litigation or surgery, but it cannot remove treatment or attorney involvement.

Thus the process moves only upward through the partial ordering of activated flags.

---

## 5. The one-period development mechanism

Suppose the claim is open at age \(t\) with history \(H_t\).

The model performs two conceptual steps for the next period.

### Step A: evolve the state

For every flag that is still zero, estimate its probability of activating:

\[
P(S_{j,t+1}=1\mid S_{j,t}=0,H_t).
\]

Each flag has its own activation hazard.

This produces a possible next state:

\[
S_{t+1}.
\]

### Step B: determine closure

The preferred v7 closure model is **destination-aware**:

\[
P(S_{t+1},C_{t+1}=1\mid H_t)
=
P(S_{t+1}\mid H_t)
P(C_{t+1}=1\mid H_t,S_{t+1}).
\]

So closure depends not only on where the claim started the period, but also on what happened during the transition.

This matters because a claim that activates litigation during the next period may have a different closure probability from an otherwise similar claim that does not.

---

## 6. History matters beyond the current flags

Two claims can occupy the same current state and still have different histories.

For example:

```text
Claim A: attorney activated one period ago
Claim B: attorney activated eight periods ago
```

The current binary state is identical. The development history is not.

v7 can therefore use:

- age of first observed activation;
- time since each activation;
- whether activation time is left-censored;
- number of recent activations;
- time spent in the current state;
- optional ordering relationships between activations.

This allows the model to distinguish **state** from **path into the state**.

---

## 7. The abstract terminal outcome

The model does not require every state to have a separately estimated severity mean.

Instead it defines an abstract terminal outcome model.

For a current snapshot \(X_t\) and possible terminal state \(S_C\), let

\[
m(X_t,S_C)
=
E[Y\mid X_t,S_C],
\]

where \(Y\) is ultimate severity.

The default v7 terminal model is a Tweedie GLM with log link.

Its predictors can include:

- current state;
- static FNOL features;
- terminal-model-only features;
- flags that activate between the current valuation and closure;
- selected interactions among those future activations.

The default formulation emphasizes **future activations**:

\[
F=S_C-S_t.
\]

Thus it asks:

> Given what is already known today, what additional severity information is carried by the developments that may still emerge before closure?

This avoids forcing the terminal layer to relearn the distinction between what is already present and what is genuinely future development.

---

## 8. The final prediction

Conceptually, the model predicts

\[
\boxed{
\hat Y_t
=
E\left[m(X_t,S_C)\mid H_t,\text{open at }t\right].
}
\]

Equivalently,

\[
\hat Y_t
=
\sum_s
P(S_C=s\mid H_t,\text{open at }t)
\,m(X_t,s).
\]

This is the central object in the system.

The transition model determines which future states are plausible.  
The closure model determines when those paths terminate.  
The terminal model determines what each terminal path is worth.  
The composer averages across the possible futures.

---

## 9. Why v7 does not simply simulate closure

A naive simulation could sample both:

- future flag activations; and
- a random closure event.

v7 does something more efficient.

It samples only the uncertain **flag paths**.

Conditional on a sampled flag path, it integrates closure probability exactly over time.

If \(W_t\) is surviving probability entering a period and \(h_t\) is the modeled closure hazard, then

\[
m_t=W_t h_t
\]

is closure probability mass in that period, and

\[
W_{t+1}=W_t(1-h_t).
\]

The path value is therefore a probability-weighted sum of terminal values across possible closure times.

This is a Rao-Blackwellized composition.

The practical benefit is important:

> Monte Carlo error comes from uncertainty in future state paths, not from unnecessarily sampling closure timing as well.

---

## 10. What a prediction means

Suppose two open claims have similar current severity information.

Claim A has a high modeled probability of remaining in a simple state and closing soon.

Claim B has meaningful probability of future attorney involvement, litigation, or surgery before closure.

The Closure State Model can assign Claim B a higher ultimate prediction even before those developments are observed, but only in proportion to their modeled probability.

It does not assert that litigation will occur.

It says:

> Litigation and other future developments remain plausible enough, and consequential enough, that they should contribute to the expected ultimate today.

---

## 11. Why static FNOL features remain important

The model is not intended to replace FNOL severity information with development states.

A useful decomposition is:

```text
STATIC CLAIM CONTEXT
        +
CURRENT DEVELOPMENT STATE
        +
DEVELOPMENT HISTORY
        ↓
FUTURE STATE + CLOSURE DISTRIBUTION
        ↓
TERMINAL OUTCOME
```

Static FNOL variables answer:

> What kind of claim was this from the beginning?

State variables answer:

> What has emerged so far?

The transition system asks:

> What may emerge next?

The terminal model asks:

> What would those possible futures imply for ultimate severity?

These are complementary roles, not competing ones.

---

## 12. Why first closure is useful

First closure provides a natural absorbing endpoint for claim development.

Before first closure, the model observes a sequence of open-claim states.

At first closure, it observes the state reached by the claim and the eventual severity target available for model fitting.

The resulting architecture separates:

1. **development dynamics** — how claims move while open;
2. **closure dynamics** — when an open path terminates;
3. **terminal severity** — what that completed path implies for ultimate cost.

---

## 13. Current-book scoring

The intended deployment workflow is history-first.

For each claim:

1. supply its observed history through the current valuation;
2. reconstruct state-entry and activation-history features;
3. select the latest currently open snapshot;
4. roll the claim forward probabilistically;
5. integrate terminal severity across possible futures.

The canonical API is:

```python
model.predict_current(history)
```

This order matters.

Selecting only the latest row first would discard information needed to reconstruct activation ages and time spent in state.

---

## 14. Diagnostics exposed by the model

Beyond the final severity prediction, v7 can expose:

- expected terminal flags;
- integrated closure-state probabilities;
- number of Monte Carlo paths used;
- Monte Carlo standard error;
- Monte Carlo coefficient of variation;
- residual survival probability at the numerical horizon;
- probability mass explicitly priced by the tail rule.

These diagnostics make the composition auditable.

---

## 15. The governing intuition

The model can be summarized with four questions.

### Question 1

> What kind of claim is this based on information known from the beginning?

Static FNOL features answer this.

### Question 2

> What durable developments have occurred so far, and how did the claim arrive here?

The current state and activation history answer this.

### Question 3

> From here, what states might still emerge and when might the claim close?

The activation and closure hazards answer this.

### Question 4

> If each of those possible futures occurred, what would it imply for ultimate severity?

The terminal model answers this.

The composer averages the answers over the future distribution:

\[
\boxed{
\text{ultimate prediction}
=
\text{expected terminal severity across plausible claim-development paths}.
}
\]

---

## 16. Final conceptual map

```text
LONGITUDINAL CLAIM HISTORY
          │
          ├──────────── STATIC FNOL FEATURES ───────────────────────┐
          │                                                         │
          ▼                                                         │
CURRENT ABSORBING STATE                                             │
+ activation history                                               │
+ claim age / time in state                                        │
          │                                                         │
          ▼                                                         │
PER-FLAG ACTIVATION HAZARDS                                         │
P(flag activates next period | history)                             │
          │                                                         │
          ▼                                                         │
POSSIBLE NEXT STATE                                                 │
          │                                                         │
          ▼                                                         │
DESTINATION-AWARE CLOSURE HAZARD                                    │
P(close next period | history, next state)                          │
          │                                                         │
          ├──────── survive ───────► repeat forward                 │
          │                                                         │
          └──────── closure probability mass                        │
                              │                                     │
                              ▼                                     ▼
                     POSSIBLE TERMINAL STATE ─────────► TERMINAL OUTCOME MODEL
                                                        severity conditional on
                                                        current information and
                                                        future activations
                                                                  │
                                                                  ▼
                                                   PROBABILITY-WEIGHTED AVERAGE
                                                                  │
                                                                  ▼
                                                        PREDICTED ULTIMATE
```

The essential idea is simple:

> Do not guess one future for an open claim. Model the plausible ways it can develop, price each possible endpoint, and average them according to their probability.
