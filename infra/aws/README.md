# AWS reference architecture (designed, not deployed)

To keep the project at **zero cost**, ClaimSense runs on free services: Google Colab (GPU training notebook),
GitHub Actions (CI and CPU continuous training), Streamlit Community Cloud (serving) and the Gemini API free tier
(LLM agents). This folder shows how each piece maps to AWS for a production deployment.

| ClaimSense (free stack) | AWS equivalent | File |
|---|---|---|
| `python -m claimsense.pipeline` / DVC stages | SageMaker Pipelines: Processing -> Training -> Processing -> Condition -> RegisterModel | `sagemaker_pipeline.py` |
| Colab T4 / Actions CPU training | SageMaker Training job on `ml.g4dn.xlarge` (spot) | `sagemaker_pipeline.py` |
| MLflow registry + `champion` alias, `registry.py` gate | SageMaker Model Registry, model package group, ConditionStep gate | `sagemaker_pipeline.py` |
| Gemini via `google-genai` | Amazon Bedrock Converse API (multimodal model of choice) | `bedrock_llm.py` |
| Policy corpus + MiniLM/BM25 index | Bedrock Knowledge Bases (S3 + OpenSearch Serverless), or the same index in a container | - |
| LLM-as-judge in `agent_eval.py` | Bedrock model evaluation jobs (LLM-as-a-judge) + the same golden set | - |
| Streamlit Community Cloud / Docker image | ECS Fargate / App Runner behind ALB, image in ECR | `../../Dockerfile` |
| `monitoring/drift.py` PSI report | SageMaker Model Monitor (data quality + model quality) | - |
| GitHub Actions `train.yml` schedule | EventBridge rule -> start pipeline execution | - |
| Guardrail: no fraud language to customers | Bedrock Guardrails denied topics + our deterministic check | - |

Running `sagemaker_pipeline.py --upsert` or `BedrockLLM` would create billable resources in your AWS account,
so they are intentionally never executed by this repository's workflows.
