# 15-minute demo video plan (Zoom, all three members on camera)

Record in Zoom with screen sharing (Zoom's free plan limits *meetings* with 3+ people to 40 minutes, which is
enough). Upload the recording to YouTube (unlisted) or Google Drive (anyone with the link) and put the link in the
README and the submission spreadsheet.

| Time | Speaker | Content | Show |
|---|---|---|---|
| 0:00-1:30 | Member A | Problem, users, the adjuster scenario, what ClaimSense outputs | slides 1-2 |
| 1:30-3:00 | Member C | Architecture: 8 agents, why rules in code, alternatives considered | slide 3 |
| 3:00-4:00 | Member A | Data: sources, dHash leakage control, contracts | slide 4, notebook Part 1 |
| 4:00-6:00 | Member A | Damage classifier: backbone ablation, recipe (loss, activations, normalisation, augmentation), results, Grad-CAM, failure modes | slides 5-6, TensorBoard |
| 6:00-8:00 | Member B | Fraud model: PR-AUC, ladder, Optuna, calibration, cost threshold, SHAP, fairness | slides 7-8 |
| 8:00-9:00 | Member C | RAG: chunking, BM25 vs dense vs hybrid, golden set | slide 9 |
| 9:00-11:00 | Member C | **Evaluation methodology for agents**: golden scenarios, judge, deterministic checks, telemetry, results and misses | slide 10, Agent evaluation tab |
| 11:00-13:00 | Member B | Live demo: fast-track claim, photo-mismatch claim (SIU), liability-only claim | Streamlit app |
| 13:00-14:15 | Member B | MLOps: params/DVC, MLflow registry + gate, CI/CT/CD in GitHub Actions, drift monitoring, AWS mapping | slide 11, GitHub Actions page |
| 14:15-15:00 | all | Lessons, limitations, future work, contributions | slides 13-14 |

**Checklist before recording:** run the Colab notebook (or the `train` workflow) so all figures exist; open the
Streamlit app with a Gemini key so the demo runs live; have TensorBoard and MLflow open; close notifications.
