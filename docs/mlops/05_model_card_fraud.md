# 05 Model card: fraud model

**Model.** LightGBM tuned with Optuna (40 TPE trials, 5-fold CV PR-AUC), class weight `(n0/n1)^p` with tuned
`p`, isotonic calibration on validation, threshold minimising `5000·FN + 300·FP` on validation.

**Intended use.** Prioritise claims for SIU review inside ClaimSense. A referral is a request to verify, never an
automated decline (PAP-2026 §7.1).

**Data.** 15,419 cleaned historical claims (1994-1996), 6% fraud, stratified 60/20/20 split.

**Metrics.** PR-AUC, ROC-AUC, KS, Brier, ECE before/after calibration, recall/precision/referral rate at the
operating threshold, expected cost vs baselines - `reports/metrics/fraud_eval.json`.

**Explanations.** Exact TreeSHAP contributions per claim (top 4 shown to the adjuster in plain language).

**Fairness.** False-positive-rate gaps by sex and age band at the operating threshold and an unawareness ablation
are in `reports/metrics/fairness.json`; gaps above 5 pp must be investigated before release (GOV-AI-2026 §3.2).

**Limitations.** Old data from one market; binned features; label = fraud *found*, so undetected fraud is labelled
honest; the cost ratio (17:1) produces a high referral rate that real SIU capacity may not absorb - a capacity
constraint would change the threshold.
