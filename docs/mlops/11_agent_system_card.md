# 11 Agent system card

**Workflow.** LangGraph state machine: intake -> damage -> fraud -> policy -> router -> (investigator) ->
adjuster -> judge -> (one revision) -> end. See `agents/graph.py`.

| Agent | Kind | Inputs | Output | Fallback without LLM |
|---|---|---|---|---|
| Intake | Gemini, multimodal | photo + description | claimed vs photographed location/severity, consistency | keyword parser |
| Damage | CNN + tool | photo, claim form | class, confidence, Grad-CAM, repair estimate, mismatch check | - (no LLM) |
| Fraud | LightGBM + IF + rules | claim form | calibrated probability, SHAP factors, red flags | - (no LLM) |
| Policy | hybrid RAG + Gemini | claim, damage, retrieved clauses | covered?, coverage part, cited reasoning | rule on base policy |
| Router | code | all findings | route + rule + SOP citations | - (deterministic) |
| Investigator | Gemini | red flags, model factors, FIG clauses | verification plan for SIU | template |
| Adjuster | Gemini | all findings, allowed clauses, judge feedback | rationale, customer message, actions, citations | template |
| Judge | Gemini + checks | draft + findings | 5 rubric scores, 4 deterministic checks, feedback | heuristic scores |

**Guardrails.** Route and payout are computed in code and cannot be changed by the LLM; citations are filtered to
retrieved ids; customer messages are checked for fraud language and must stay provisional (no approval, decline or promised payment before an adjuster confirms, SOP-TRIAGE-2026 §6.1); protected attributes are excluded from
indicators; temperature 0.2 and JSON-schema constrained outputs.

**Models and cost.** Gemini API free tier: `gemini-3.5-flash-lite`, then `gemini-2.5-flash`, `gemini-2.5-flash-lite` and `gemma-3-27b-it` (retired names are skipped and currently offered Flash models discovered automatically)
on quota exhaustion; client-side limit of 8 requests/min; responses cached on disk so re-runs cost no quota.

**Automatic evaluation** (`evaluation/agent_eval.py`). 24 golden scenarios (8 types x 3 test photos) with expected
routes. Metrics: route accuracy (overall, per type, confusion matrix), LLM-judge scores and pass rate,
deterministic checks, revision rate, intake photo-location accuracy (multimodal check), coverage agreement with
the rule, latency (mean, p95), LLM calls, tokens, fallback rate. Results: `reports/metrics/agent_eval_*.json`.

**Known limitations.** The judge is the same model family as the adjuster (self-preference bias), mitigated by
deterministic checks; free-tier quotas limit live evaluation to a subset of scenarios; route errors mostly come
from the photo model.
