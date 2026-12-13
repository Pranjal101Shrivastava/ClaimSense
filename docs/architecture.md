# Architecture

```mermaid
flowchart LR
  subgraph Inputs
    P[Photo] --- D[Description] --- F[Claim form]
  end
  Inputs --> I[Intake agent<br/>Gemini multimodal]
  I --> DM[Damage agent<br/>fine-tuned CNN + cost tool]
  DM --> FR[Fraud agent<br/>LightGBM + IF + SHAP + rules]
  FR --> PO[Policy agent<br/>hybrid RAG + Gemini]
  PO --> R{SOP router<br/>code}
  R -- SIU --> INV[Investigator<br/>Gemini]
  R -- other --> ADJ[Adjuster<br/>Gemini]
  INV --> ADJ
  ADJ --> J[Judge<br/>LLM rubric + checks]
  J -- fail, once --> ADJ
  J -- pass --> OUT[Recommendation<br/>for human adjuster]
```

```mermaid
flowchart LR
  subgraph Build["Training & evaluation (Colab GPU / GitHub Actions CPU)"]
    A[download] --> B[prepare + dedupe] --> C[validate] --> V1[backbone ablation] --> V2[fine-tune + select] --> V3[evaluate vision]
    C --> F1[train fraud + Optuna] --> F2[evaluate + fairness]
    K[build RAG index] --> K2[retrieval eval]
    V3 & F2 & K2 --> AG[agent eval] --> MON[drift monitor] --> G{promotion gate}
  end
  G -- pass --> REG[(MLflow registry<br/>champion)] --> DEP[Streamlit Community Cloud<br/>redeploys on push]
  TB[(TensorBoard runs/)] -.-> Build
  ML[(MLflow mlflow.db)] -.-> Build
```
