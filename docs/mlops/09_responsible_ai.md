# 09 Responsible AI

* **Human oversight.** Every recommendation is confirmed by an adjuster; SIU referrals by an investigator.
* **Fairness.** `evaluation/fairness.py` compares false-positive rates (honest customers wrongly referred) and
  recall across sex and age bands at the operating threshold, and retrains without sex and marital status to
  measure their contribution. Results and the 5 pp governance limit: `reports/metrics/fairness.json`,
  `reports/figures/fraud_fairness.png`. Gaps above the limit are reported as open issues, not hidden.
* **Explanations.** SHAP factors for the fraud score, Grad-CAM for the photo, clause citations for coverage.
* **Customer protection.** A deterministic check blocks any customer message mentioning fraud, suspicion or
  investigations (SOP-TRIAGE-2026 §5.1); the fraud-indicator rules never use protected characteristics.
* **Grounding.** Agents may cite only retrieved clause ids; invalid citations are removed and counted.
* **Privacy.** Only public or synthetic data; no customer data leaves the system in the demo.
