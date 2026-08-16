# Survival-Integrated Development Load
## Recognizing ultimate severity before the claim has fully revealed itself

### The problem

A standard claim severity GLM answers a useful question:

> Given what I can see about this claim today, what ultimate loss should I expect?

For a closed claim, that question is often enough. Most of the important information has already arrived. The injury picture is clearer. Attorneys, treatment, litigation, reserves, payments, and handling decisions have had time to emerge.

For an open claim, the same feature vector can be incomplete in a systematic way.

A claim that is still open after several periods is not merely an older version of an otherwise identical claim. Its continued survival is itself information. Some claims remain open because there is still severity left to reveal: treatment continues, litigation develops, negotiations remain unresolved, or the claim has entered a longer and more expensive handling path.

The base GLM does not naturally know how much significance to assign to that fact.

That creates a familiar pattern: **open claims can be persistently underpredicted, especially early in development, even when the underlying GLM is otherwise well calibrated.**

The survival-integrated development model is designed to address exactly that gap.

---

## The core idea

The model separates two questions that a single severity GLM tends to blur together.

1. **What does the claim look like now?**
2. **How much unresolved development is still likely to remain?**

The first question belongs to the base severity model.

The second belongs to the development model.

The final prediction is therefore not a replacement for the base GLM. It is the base GLM plus an explicit estimate of unresolved development:

\[
\boxed{
\hat Y
=
\text{Base Severity}
\times
\text{Expected Development Multiplier}
}
\]

or, more compactly,

\[
\boxed{
\hat Y=b(X)D
}
\]

where:

- \(b(X)\) is the frozen base-model prediction using information available today;
- \(D\) is the expected remaining development load implied by the claim's current age and its probability of staying open longer.

The base remains responsible for **claim-specific severity**. The development model is responsible for **what the current snapshot may not yet have had time to reveal**.

---

## Why survival matters

Suppose two open claims look identical today according to the base GLM.

Both receive a base prediction of $25,000.

But the first claim looks likely to close next period. The second looks likely to remain open for another year.

Those two claims should not necessarily receive the same ultimate estimate.

The model therefore asks:

> If this claim eventually closes soon, what does that usually imply for residual severity? If it remains open much longer, what does that usually imply instead?

It learns two things separately:

### 1. How long the claim is likely to remain open

A closure-hazard model estimates the probability of closure at each future development period.

This produces a distribution over possible remaining lifetimes.

### 2. What each remaining lifetime means for severity

A development-lift model learns how ultimate severity differs from the base prediction when a claim has a particular amount of development still remaining.

Longer remaining development may imply more unresolved severity. Short remaining development may imply that much of the claim is already visible.

The final model averages those possible severity states using their survival probabilities.

So instead of saying:

> This claim is open, therefore add 20%.

it says:

> There is a 35% chance it closes soon, a 30% chance it remains open several more periods, and a smaller probability of a long tail. Each of those futures carries a different expected residual severity. Average them.

That is the central idea.

---

## What the model is not doing

It is not creating a second independent severity model and blending the two.

It is not replacing the GLM coefficients.

It is not assuming every open claim deserves an upward load.

The base model has already learned some average development implicitly from its training population. The new model therefore learns a **residual correction relative to that existing base**.

That distinction matters.

The development multiplier can be:

\[
D>1,
\]

when the claim appears more development-heavy than the average claim embedded in the base;

\[
D\approx1,
\]

when the base already appears appropriately loaded;

or even

\[
D<1,
\]

when the claim is likely to close quickly and therefore appears less development-heavy than the mixture the base was trained on.

This is not an automatic open-claim surcharge. It is a conditional reallocation of development load.

---

## A useful way to think about it

The base GLM looks **across claims**.

It asks which observable characteristics distinguish expensive claims from inexpensive ones.

The development layer looks **through time**.

It asks what the fact that a claim has survived to its current age, and may survive longer, tells us about severity that has not yet become visible.

Those are related questions, but they are not the same question.

A good severity model can still miss development structure. A good survival model can still know very little about ultimate dollars. The new architecture lets each do the job it is best suited to do.

---

## Three pieces, one prediction

The production architecture has three modeling pieces.

### Base Severity

Any frozen model capable of scoring the claim using current information:

- GLM;
- GBM;
- neural network;
- an existing production severity score;
- or another approved severity model.

The development system does not need to know how that model was built.

### Dwell Lift

Learns how much residual severity is associated with different combinations of:

- current claim age;
- remaining development until first closure.

This can be deliberately simple, such as a quadratic surface, or more flexible, such as a smoothed RW2 surface.

### Closure Hazard

Learns the probability that the claim closes in each future period, conditional on still being open.

It can be stationary, or it can allow the development clock to change across report periods or valuation periods.

The composer integrates the two development pieces and applies the resulting multiplier to the frozen base.

---

## Time grain is deliberately left to the user

The model does not assume that development occurs quarterly.

The user supplies precomputed period axes, such as:

- claim age;
- report period;
- first-closure age when known.

A period may therefore mean:

- one month;
- one quarter;
- six months;
- one year;
- or a custom fiscal or operational period.

The model only requires that the axes use the same ordered grain.

This keeps the statistical model focused on development rather than date engineering.

---

## Report-period versus valuation-period effects

Claims operations can change over time, but there are two very different stories one might tell.

### Report-period effect

Claims reported in different eras may enter different handling regimes.

A claim reported after a workflow redesign, for example, may move through its entire life differently.

The effect stays attached to the claim's report period.

### Valuation-period effect

Alternatively, the claims operation itself may speed up or slow down during a particular calendar period because of staffing, litigation conditions, settlement authority, backlog, or other operational changes.

That effect belongs to the period in which the claim is being handled and therefore changes as the claim moves forward through time.

These two explanations are not fully identifiable from development age alone. Rather than pretending otherwise, the framework allows both models to be fitted separately and compared as a sensitivity test.

If their resulting development multipliers are similar, the distinction is not important in practice. If they diverge, the attribution assumption matters and should be treated explicitly.

---

## Why separate support matters

The severity and survival pieces do not learn from exactly the same information.

The Dwell Lift needs claims whose eventual closure and ultimate severity are known. Its reliable support therefore ends where closed-claim evidence becomes thin.

The Closure Hazard can continue learning from still-open claims because censoring is valid survival information.

So the model deliberately permits:

\[
d_{\max}^{\text{hazard}}
>
d_{\max}^{\text{lift}}.
\]

The hazard can know something about closure behavior farther into the tail even when the severity surface no longer has enough resolved claims to estimate a new lift.

Beyond supported regions, the model becomes deliberately conservative: learned functions flatten rather than inventing increasingly large tail behavior.

---

## What success should look like

The purpose of the model is not simply to improve in-sample fit.

The meaningful question is:

> Does the model recognize ultimate severity earlier, on claims it did not train on, without introducing unstable tail behavior?

Useful evaluation therefore focuses on things such as:

- prediction-to-actual by elapsed age;
- emergence of ultimate loss by report cohort;
- large-loss recognition at early maturities;
- closure and survival calibration;
- stability of development multipliers;
- comparison against the frozen base GLM;
- sensitivity to tail assumptions;
- sensitivity to report-period versus valuation-period attribution.

A successful model should make development less surprising.

The best outcome is not a more complicated score. It is a base severity model whose remaining systematic age bias has been made explicit, measurable, and testable.

---

## The model in one sentence

**The base GLM prices what the claim has revealed; the survival-integrated development layer prices what its continued life suggests may still be hidden.**
