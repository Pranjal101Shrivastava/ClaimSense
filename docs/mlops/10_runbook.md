# 10 Runbook

| Situation | Action |
|---|---|
| Retrain | Actions -> `train` -> Run workflow (CPU, ~1.5-2 h) or run the Colab notebook on a T4 GPU |
| New model worse than champion | gate keeps the old champion; inspect `reports/metrics/gate.json` and the MLflow runs |
| Roll back | revert the CT commit (`git revert <sha>`) and run `deploy`; or move the MLflow `champion` alias back |
| Drift alert | check `drift_report.json`; if the trigger fired, run `train`; review fairness after retraining |
| Gemini quota exhausted (HTTP 429) | the wrapper moves to the next model in `params.agents.models`, then to rule-based fallbacks; no charges |
| Gemini key leaked | delete it in Google AI Studio, create a new one, update the Colab secret / repo secret / `.env` |
| Bad AI output reported | log it, correct it by hand, add the case to the golden scenarios (GOV-AI-2026 §7.3) |
| Space down | check the Space build log; rebuild with `deploy`; the app also runs locally with Docker |
