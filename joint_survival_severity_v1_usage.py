"""Minimal usage sketch for joint_survival_severity_v1.py."""

from joint_survival_severity_v1 import (
    PeriodColumns,
    FirstClosureHazard,
    JointRW2Severity,
    fit_joint_survival_severity,
    replay_surface,
    surface_score,
    emergence_surface,
)

periods = PeriodColumns(
    age="claim_age",
    report_period="report_period",
    closure_age="first_closure_age",
    status="claim_status",
    closed_status="F",
)

severity = JointRW2Severity(
    features=[
        # static FNOL features,
        # current snapshot severity features,
    ],
    periods=periods,
    d_max="auto",
    lambda_r=10.0,
    lambda_w=10.0,
    weighting="claim",
)

hazard = FirstClosureHazard(
    features=[
        # static FNOL features,
        # current state / closure-process features,
    ],
    periods=periods,
    d_max="auto",
)

model = fit_joint_survival_severity(
    closed_itd=closed_itd,          # pre-first-closure rows of closed claims
    full_risk_panel=full_risk_panel, # full longitudinal panel, including censored claims
    target_col="ultimate",
    severity_features=severity.features,
    hazard_features=hazard.features,
    periods=periods,
    severity_model=severity,
    closure_hazard=hazard,
    integrated_refinement=True,
)

pred = model.predict(score_frame)
components = model.predict_components(score_frame)

# Key learned objects
severity_coefficients = model.severity.coefficient_table()
dwell_surface = model.severity.surface_table()
hazard_summary = model.hazard.summary()

# v14-style diagnostics retained in the new branch
surface = replay_surface(model, closed_itd, "ultimate")
score = surface_score(surface)
emergence = emergence_surface(model, closed_itd, "ultimate")
