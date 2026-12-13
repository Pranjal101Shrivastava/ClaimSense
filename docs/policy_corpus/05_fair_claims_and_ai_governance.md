# Cobalt Ridge Mutual - Fair Claims and AI Governance Standard

Document ID: GOV-AI-2026

Synthetic governance standard for the ClaimSense course project.

## 1.1 Scope
This standard applies to every model and AI assistant used in claims handling, including ClaimSense's damage classifier, fraud model, retrieval system and language-model agents.

## 2.1 Human in the loop
AI systems recommend; people decide. No claim may be declined, reduced or referred for investigation solely by an automated system. A licensed adjuster confirms every recommendation.

## 2.2 Override and feedback
Adjusters may override any recommendation. Overrides and their reasons are logged and reviewed monthly as feedback for model improvement.

## 3.1 Protected characteristics
Models must not use protected characteristics such as sex, marital status, age bands used as proxies, ethnicity or religion as decision factors unless a documented actuarial justification exists. Fraud referral reasons must never cite them.

## 3.2 Fairness monitoring
For each model that refers claims, the false-positive rate (honest claims referred) is compared across sex and age bands every quarter. A gap larger than 5 percentage points between any two groups must be investigated and documented before the next release.

## 4.1 Explanations
Every model-driven recommendation shows the main factors behind it in plain language, such as the top contributing features of the fraud score or the image regions behind a damage prediction.

## 4.2 Citations
Every coverage statement written by an AI assistant must cite the policy section it relies on. Statements without a supporting retrieved clause must not be shown to customers.

## 5.1 Promotion gate
A new model version may replace the production version only if it meets the minimum quality floors and is at least as good as the current champion on the held-out evaluation set. The decision and metrics are recorded in the model registry.

## 5.2 Monitoring
Production inputs and predictions are monitored with the population stability index. A PSI above 0.25 on the prediction distribution, three or more features above 0.25, or a change of more than 10 percentage points in the referral rate triggers a retraining review.

## 5.3 Retraining
Retraining uses the versioned pipeline, is evaluated on a fresh held-out set and passes the promotion gate before deployment. Emergency rollback to the previous champion is always available.

## 6.1 Data protection
Customer data is used only for claims handling and model development. Photos and claim details sent to external AI services must be covered by a data-processing agreement, and public demos use only public or synthetic data.

## 7.1 Grounding of language models
Language-model agents must answer from retrieved policy text and tool outputs, not from general knowledge. Business rules such as routing thresholds and payout arithmetic are computed by tested code, not by the language model.

## 7.2 Automatic evaluation of language models
Agent outputs are evaluated automatically before release with a golden set of scenarios, a rubric-based judge model and deterministic checks. Results, latency and token use are logged for every release.

## 7.3 Incident handling
If an AI output is found to be wrong, misleading or inappropriate, the case is logged, the output is corrected by an adjuster, and the scenario is added to the golden evaluation set.
