# MLOps & AgentOps artifacts

Mapped to the practices in Ben Wilson, *Machine Learning Engineering in Action* (Manning, 2022): scope before
building, track every experiment, make data and code reproducible, test at every layer, gate deployment on
evidence, monitor in production and plan retraining.

| # | Artifact | What it contains | Where it lives in code |
|---|---|---|---|
| 01 | [Project scoping](01_project_scoping.md) | problem, users, success metrics, risks, alternatives considered | - |
| 02 | [Data management](02_data_management.md) | sources, licences, versioning, leakage control, contracts | `data/`, `dvc.yaml` |
| 03 | [Experiment tracking](03_experiment_tracking.md) | MLflow, TensorBoard, params.yaml, how to compare runs | `mlflow.db`, `runs/` |
| 04 | [Model card: damage classifier](04_model_card_vision.md) | intended use, data, metrics, limits | `vision/` |
| 05 | [Model card: fraud model](05_model_card_fraud.md) | intended use, cost-based threshold, fairness | `fraud/` |
| 06 | [Testing strategy](06_testing_strategy.md) | unit, data, model-quality, agent tests, CI smoke run | `tests/`, `ci.yml` |
| 07 | [Deployment & serving](07_deployment_and_serving.md) | Streamlit Community Cloud, Docker, promotion gate, rollback | `Dockerfile`, `deploy.yml` |
| 08 | [Monitoring & retraining](08_monitoring_and_retraining.md) | PSI, prediction drift, triggers, CT workflow | `monitoring/`, `train.yml` |
| 09 | [Responsible AI](09_responsible_ai.md) | fairness audit, explanations, human oversight | `evaluation/fairness.py` |
| 10 | [Runbook](10_runbook.md) | how to retrain, roll back, rotate keys, handle incidents | - |
| 11 | [Agent system card](11_agent_system_card.md) | agents, tools, guardrails, auto-evaluation, telemetry | `agents/`, `evaluation/agent_eval.py` |
| - | [Results snapshot](results_snapshot.md) | latest metrics, regenerated from `reports/metrics/*.json` | `report/build_report.py` |
