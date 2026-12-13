# ClaimSense 🚗 Multimodal, multi-agent auto-insurance claim triage

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Pranjal101Shrivastava/ClaimSense/blob/main/notebooks/ClaimSense_End_to_End.ipynb)
[![ci](https://github.com/Pranjal101Shrivastava/ClaimSense/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranjal101Shrivastava/ClaimSense/actions/workflows/ci.yml)
[![train](https://github.com/Pranjal101Shrivastava/ClaimSense/actions/workflows/train.yml/badge.svg)](https://github.com/Pranjal101Shrivastava/ClaimSense/actions/workflows/train.yml)

**Team:** Pranjal Shrivastava · Pratham Rajesh · Venkata Rama Gowri Preetam Gunisetty (course final project, group of 3)

| Deliverable | Link |
|---|---|
| Executable notebook (Colab, GPU) | [`notebooks/ClaimSense_End_to_End.ipynb`](notebooks/ClaimSense_End_to_End.ipynb) |
| Live demo (Streamlit) | [https://claimsense-insuranceclaim-aiassistant.streamlit.app](https://claimsense-insuranceclaim-aiassistant.streamlit.app) |
| Report (PDF / Word) | [`report/`](report/) |
| Slide deck | [`presentation/`](presentation/) |
| Demo video (15 min) | _link added after recording_ |
| MLOps artifacts | [`docs/mlops/`](docs/mlops/README.md) |

## The scenario

An adjuster at **Cobalt Ridge Mutual** (a fictional insurer) receives a first notice of loss: one photo of the damage, the
customer's description and the claim form. Today every claim waits for a person. **ClaimSense** reads all three inputs,
runs a multi-step agent workflow and returns, in seconds, a **recommended route** - fast track, standard review,
investigation (SIU) referral or not covered - with a cited rationale, a customer message, the evidence behind it
(damage class with Grad-CAM, fraud probability with SHAP reasons, policy clauses) and an **automatic quality score**.
A human always makes the final decision.

## How it works

```mermaid
flowchart LR
  IN[photo + description + claim form] --> I[Intake agent<br/>Gemini multimodal]
  I --> D[Damage agent<br/>fine-tuned CNN + cost tool]
  D --> F[Fraud agent<br/>LightGBM + Isolation Forest + SHAP + rules]
  F --> P[Policy agent<br/>hybrid RAG + Gemini]
  P --> R{SOP router<br/>deterministic code}
  R -- SIU --> V[Investigator<br/>Gemini]
  R --> A[Adjuster<br/>Gemini]
  V --> A
  A --> J[Judge<br/>LLM-as-judge + checks]
  J -- fails: revise once --> A
  J --> OUT[recommendation for a human]
```

| Component | State-of-the-art technique | Alternatives compared |
|---|---|---|
| Damage classifier (vision) | transfer learning with timm, linear-probe screening, fine-tuning with label smoothing, AdamW, warm-up + cosine, TTA, Grad-CAM | ResNet-50, EfficientNet-B0, ConvNeXt-T, ViT-S/16; augmentation on/off |
| Fraud model (tabular, imbalanced) | LightGBM + Optuna TPE, class-weight exponent, isotonic calibration, cost-optimal threshold, TreeSHAP | prior, Isolation Forest (anomaly detection), logistic regression, random forest, XGBoost; 3 ablations |
| Retrieval (RAG) | BM25 + MiniLM dense embeddings + reciprocal-rank fusion over 81 citable policy clauses | BM25 only, dense only |
| Agents | LangGraph 8-node workflow, Gemini multimodal with JSON schemas, deterministic SOP router, LLM-as-judge + revision loop | offline rule-based agents (ablation) |
| Auto-evaluation | 24 golden scenarios, rubric judge, deterministic checks, telemetry (latency, tokens, fallbacks) | - |
| MLOps / AgentOps | DVC, params.yaml, MLflow tracking + registry, TensorBoard, promotion gate, PSI drift monitoring, GitHub Actions CI/CT/CD, Docker, Streamlit Community Cloud; AWS SageMaker/Bedrock mapping | - |

## Results

<!-- RESULTS:START -->
| component | model | metric | value |
|---|---|---|---|
| Damage classifier | convnext_tiny.fb_in22k_ft_in1k | test macro-F1 | 0.845 |
| Damage classifier |  | front/rear accuracy | 1.000 |
| Damage classifier |  | ECE | 0.075 |
| Fraud model | LightGBM + Optuna + isotonic | test PR-AUC (no-skill 0.060) | 0.245 |
| Fraud model |  | recall / precision @ cost threshold | 0.919 / 0.150 |
| Fraud model |  | expected cost vs pay-all (test) | $364,500 vs $925,000 |
| Retrieval | hybrid BM25 + MiniLM (RRF) | Recall@4 / MRR | 0.733 / 0.671 |
| Agents | live: gemini-3.1-flash-lite, gemini-3.5-flash-lite | route accuracy | 0.750 |
| Agents |  | judge mean (1-5) / pass rate | 4.92 / 1.00 |
| Fairness |  | FPR gap sex / age (pp) | 3.9 / 18.1 |
<!-- RESULTS:END -->

Numbers are regenerated from `reports/metrics/*.json` by `report/build_report.py`; see the
[results snapshot](docs/mlops/results_snapshot.md) after the first training run.

## Run it (all free)

**Colab (recommended, GPU):** open the badge above -> `Runtime -> Change runtime type -> T4 GPU` -> `Run all`.
Free tier only - never accept a paid Colab offer.

**GitHub Actions (CPU, no setup):** `Actions -> train -> Run workflow` re-runs the whole pipeline (~2 h) and commits
models, metrics, figures, TensorBoard logs and the MLflow store back to the repository.

**Locally** (needs ~3 GB disk):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .
python -m claimsense.pipeline            # or: dvc repro
streamlit run app/streamlit_app.py
```

**Gemini (optional).** Create a free key at <https://aistudio.google.com/apikey> in a project **without billing**,
so it can only use the free tier. Put it in Colab Secrets / a `.env` file (`GEMINI_API_KEY=...`, never committed) /
the repository secret `GEMINI_API_KEY`. Without a key every agent uses its rule-based fallback. When a free quota
runs out the code switches to the next model (`gemini-3.5-flash-lite -> gemini-2.5-flash -> gemini-2.5-flash-lite -> gemma-3-27b-it`, plus any Flash model the key is offered if those are retired) and then
to the fallbacks - it never incurs charges.

## Repository map

```
src/claimsense/
  data/         download (HF + CSV, SHA-256 manifest), prepare (dHash dedupe, group split), validate (Pandera)
  vision/       data + augmentation, model (Grad-CAM, TTA), train, ablation (linear probe), select, evaluate
  fraud/        features, anomaly (Isolation Forest), train (ladder + Optuna + calibration), scorer (SHAP), evaluate
  rag/          retriever (chunking, BM25, dense, RRF)
  agents/       llm (Gemini wrapper, free-tier aware), tools (SOP rules), graph (LangGraph workflow)
  evaluation/   rag_eval, agent_eval (golden scenarios, LLM-as-judge), fairness, golden_retrieval.yaml
  monitoring/   drift (PSI, prediction drift, retrain trigger)
  registry.py   promotion gate + MLflow model registry;  pipeline.py  stage runner
app/            Streamlit demo        notebooks/   Colab notebook (+ builder)
docs/           policy corpus, architecture, MLOps artifacts        infra/aws/   SageMaker + Bedrock reference
report/         report source + builder        presentation/   deck builder + video script
tests/          unit, data, RAG/agent and end-to-end tests        .github/workflows/   ci, train, deploy
```

## Data and licences

Car-damage photos: Hugging Face `DrBimmer/comprehensive-car-damage` (MIT). Claims: public `fraud_oracle.csv`
vehicle-insurance dataset. Policy documents, golden sets and the insurer are synthetic, written for this project.
Code: MIT licence.
