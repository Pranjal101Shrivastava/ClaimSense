# 08 Monitoring and retraining

**Signals** (`monitoring/drift.py`): PSI for every fraud feature (quantile bins for numeric, category shares
for nominal), PSI and KS of the predicted fraud probability, and the referral rate.

**Thresholds** (GOV-AI-2026 §5.2): PSI < 0.10 stable, 0.10-0.25 warn, > 0.25 alert. **Retraining is triggered**
when prediction PSI > 0.25, or 3+ features alert, or the referral rate moves by more than 10 percentage points.

**Validation of the monitor.** The untouched test split must raise no retraining trigger; a simulated batch from
a new online channel (more own-fault all-perils claims, late reporting, recent address changes) must raise it.
Both results are in `reports/metrics/drift_report.json` and `reports/figures/monitoring_drift.png`.

**Agent monitoring.** Every LLM call is logged with agent, model, latency, tokens and status
(`reports/agent_traces.jsonl`); the agent evaluation reports fallback rate, revision rate and judge pass rate.

**Retraining.** `train.yml` (manual or monthly) re-runs the full pipeline on a fresh download, evaluates, applies
the promotion gate and commits the new artifacts; `deploy.yml` then ships them.
