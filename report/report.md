---
title: "ClaimSense: Multimodal, Multi-Agent Auto-Insurance Claim Triage with Retrieval-Augmented Generation and Automatic Evaluation"
author: "Pranjal Shrivastava, Pratham Rajesh, Venkata Rama Gowri Preetam Gunisetty"
date: "December 2026"
---

# Abstract {.unnumbered}

Insurers triage every first notice of loss (FNOL) by hand: an adjuster inspects photos, reads the claimant's account,
checks coverage and decides whether a claim can be paid quickly or needs investigation. We present **ClaimSense**, a
decision-support system that combines three learned components with a multi-step agent workflow. A ConvNet
fine-tuned from ImageNet classifies damage location and type from a single photo; a gradient-boosted fraud model,
tuned with Optuna, calibrated with isotonic regression and operated at a cost-optimal threshold, scores claim risk;
and a hybrid BM25/dense retriever grounds a multimodal large language model (Gemini) in policy wording. Eight
LangGraph nodes (intake, damage, fraud, policy, a deterministic SOP router, an investigator, an adjuster and an
LLM-as-judge) produce a cited recommendation that is automatically graded and revised before a human sees it. On
held-out data the damage classifier reaches a macro-F1 of 0.845 (front/rear accuracy
1.000); the fraud model reaches a PR-AUC of 0.245 against a no-skill rate of
0.060, catching 92% of fraud and cutting expected cost by
61% relative to paying every claim. Hybrid retrieval achieves Recall@4 of 0.73 on a
30-question golden set, and the full agent pipeline routes 75% of 8 golden
scenarios correctly with a mean judge score of 4.92/5. The project is packaged as a
reproducible MLOps pipeline (DVC, MLflow, TensorBoard, a promotion gate, CI/CD, drift monitoring) running entirely on
free infrastructure, and deployed as a Streamlit application. A fairness audit of investigation referrals is
reported, including the gaps that exceed our governance limit.

# Introduction

Auto insurance claims arrive as a mix of unstructured and structured evidence: photos of the damage, a free-text
description of what happened, and policy and incident fields. Most claims are simple, but every one waits for an
adjuster, while fraud, about 6% of claims in our data, is expensive both to miss and to investigate. Triage is a
natural target for machine learning: speed up the easy cases, focus human attention on the risky ones, and make the
reasoning auditable.

Triage is not a single prediction problem. *What does the photo show?* is a vision task; *is the claim risky?* is
imbalanced tabular classification; *what does the policy say?* is retrieval; and *what should happen next?* requires
combining all of these under business rules and communicating the outcome. Recent multimodal LLMs can attempt all of
it in one prompt, but their outputs are hard to measure, are not calibrated and apply numeric thresholds
inconsistently. We therefore give each sub-problem to the component that can be evaluated best and let an agent
workflow orchestrate them:

* **learned perception and risk models** with standard, measurable metrics (macro-F1, PR-AUC, calibration);
* **retrieval-augmented generation**, so every coverage statement cites a policy clause;
* **deterministic code** for routing rules, repair estimates and payouts;
* **LLM agents** that read the photo and text, interpret coverage and write explanations, followed by an
  **LLM-as-judge** with deterministic checks that grades every draft and triggers a revision when needed.

Our contributions are: (1) an end-to-end, reproducible system spanning vision, tabular learning, anomaly detection,
RAG and multi-agent LLMs; (2) a systematic comparison of alternatives for every learned component (four backbones, six
fraud models, three retrievers) with ablations; (3) an evaluation methodology for the agent layer (golden scenarios,
rubric-based LLM judging, deterministic checks, multimodal and coverage-agreement checks, latency and token
telemetry); and (4) a full MLOps and AgentOps lifecycle following *Machine Learning Engineering in Action*
[@wilson2022], including a fairness audit and drift monitoring, built at zero cost.

# Related Work

**Vehicle damage recognition.** Patil et al. [@patil2017] showed that transfer learning from ImageNet CNNs outperforms
training from scratch for car-damage classification on small datasets, and CarDD [@wang2023cardd] introduced a larger
benchmark for damage detection and segmentation. We follow the transfer-learning line but compare modern backbones -
EfficientNet [@tan2019], ConvNeXt [@liu2022] and ViT [@dosovitskiy2021] - against ResNet [@he2016], screen them with
the linear-probe protocol of Kornblith et al. [@kornblith2019], and add calibration analysis [@guo2017] and Grad-CAM
explanations [@selvaraju2017], which are rarely reported in this application.

**Insurance fraud and imbalanced learning.** The claims table we use is the vehicle-insurance data studied by Phua et
al. [@phua2004], who framed fraud detection as cost-sensitive classification of skewed data. Gradient-boosted trees
(XGBoost [@chen2016], LightGBM [@ke2017]) remain the state of the art on tabular data [@grinsztajn2022;
@shwartz2022]. For rare positives, precision-recall analysis is more informative than ROC [@saito2015]; oversampling
such as SMOTE [@chawla2002] is common, but class weighting suits mostly categorical data better. Isolation Forest
[@liu2008] is a standard unsupervised anomaly detector, and SHAP [@lundberg2017; @lundberg2020] explains individual
predictions. Unlike most work on this dataset we calibrate probabilities [@zadrozny2002] and derive the operating
point from explicit business costs.

**Retrieval-augmented generation and agents.** RAG [@lewis2020] grounds generation in retrieved text. We compare
lexical BM25 [@robertson2009], dense sentence embeddings [@reimers2019; @wang2020minilm] and their reciprocal-rank
fusion [@cormack2009]. Tool-using agents such as ReAct [@yao2023] interleave reasoning and actions; we use a fixed
LangGraph state machine instead because the claim workflow is regulated and must be auditable. LLM-as-a-judge
[@zheng2023] and self-refinement [@madaan2023] inspire our judge-and-revise loop, and RAGAS [@es2024] motivates
evaluating retrieval and generation separately.

**MLOps.** Sculley et al. [@sculley2015] describe the hidden technical debt of ML systems, and the ML Test Score
[@breck2017] lists production-readiness tests. We follow Wilson's engineering practices [@wilson2022], document models
with model cards [@mitchell2019] and assess group error rates in the spirit of equality of opportunity [@hardt2016].

# Data

**Damage photos.** 2300 images from the Hugging Face dataset *comprehensive-car-damage* (MIT
licence) in six classes: front or rear × breakage, crushed or no damage. Each image is shrunk to 320 px on its long
side. A 64-bit difference hash found **172 near-duplicate images** in
83 groups (Hamming distance ≤ 4); each group is assigned to a single split to prevent
leakage. The group-aware stratified split yields 1,642 / 329 / 329 images for train / validation / test.

**Claims.** 15,420 vehicle insurance claims from 1994–1996 with 33 columns and a binary fraud label
[@phua2004], from a public mirror of the Oracle/Kaggle release. Most columns are categorical or binned numbers stored
as text ("15 to 30" days). We drop the identifiers `PolicyNumber` and `RepNumber`, recode an impossible `Age = 0` as
missing, remove a record with an invalid claim date, and split 60/20/20 stratified by label (9,251 / 3,084 / 3,084 rows;
fraud rate 6.0% in every split).

**Policy corpus and golden sets.** Five synthetic documents written by the team for a fictional insurer - policy
wording, triage SOP, repair-cost guide, fraud-indicator guide and AI-governance standard. Chunking by numbered heading
yields 81 citable clauses (e.g. *PAP-2026 §4.6 Liability-only policies*). We also wrote a golden
retrieval set of 30 questions with relevant clause ids (half paraphrased) and 24 golden claim scenarios (§5.5).

**Validation.** Pandera schemas check types, categories, ranges and a fraud-prevalence band; image checks verify that
every file decodes, all classes are present and no duplicate group spans two splits. All checks pass; otherwise the
pipeline stops.

# Methods

## System overview

Figure 1 shows the workflow. The intake agent (Gemini, multimodal) reads the photo and description and reports, as
two independent readings, what the claimant says and what the photo shows. The damage agent runs our classifier and a
repair-cost tool and cross-checks the claimed and photographed location. The fraud agent computes a calibrated fraud
probability with SHAP reasons, an Isolation Forest score and rule-based indicators from the fraud guide. The policy
agent retrieves clauses and asks Gemini for a coverage decision that may cite only retrieved ids. A deterministic
router implements the triage SOP; SIU referrals pass through an investigator agent that drafts a verification plan.
The adjuster agent writes the rationale, customer message and next actions while the route and payout stay those
computed by code. The judge scores the draft on five rubric dimensions and runs four deterministic checks; a failing
draft is revised once with the judge's feedback. Every LLM node has a rule-based fallback, so the system degrades
gracefully without network access or quota.

![ClaimSense workflow. Blue: learned components and LLM agents; dark: deterministic SOP code; orange: conditional SIU branch; green: automatic evaluation loop.](../reports/figures/architecture.png){width=95%}

## Damage classifier

**Backbone screening.** Four ImageNet backbones (ResNet-50, EfficientNet-B0, ConvNeXt-Tiny with 22k pre-training,
ViT-S/16) are frozen and their pooled features feed a logistic regression whose regularisation is tuned on validation
(linear probe). The candidates in `params.yaml` are then fully fine-tuned and the better one by **validation**
macro-F1 is kept. **Recipe:** softmax cross-entropy with label smoothing 0.1, because crush/breakage labels are
ambiguous and smoothing improves calibration [@muller2019]; AdamW with weight decay 0.05; discriminative learning
rates (head 10⁻³, backbone 10⁻⁴); one head-only epoch, then linear warm-up and cosine decay; gradient clipping at 1.0;
mixed precision; early stopping on validation macro-F1. Inputs use each backbone's ImageNet statistics, and the
backbone's own activations and normalisation are kept (GELU/LayerNorm for ConvNeXt, SiLU/BatchNorm for EfficientNet).
**Augmentation** mirrors real photo variation: random resized crops (scale 0.6–1), horizontal flips, ±10° rotation,
colour jitter and random erasing; vertical flips are excluded as unrealistic. At inference we average the logits of
the image and its mirror (test-time augmentation).

## Fraud model

**Features.** Binned columns are mapped to ordinal ranks; nominal columns stay categorical (native splits in
LightGBM/XGBoost, one-hot for the linear model). Engineered features encode adjuster red flags: reporting delay in
weeks, weekend accident and claim, policy holder at fault, and *no police report and no witness*. **Model ladder**
(5-fold stratified CV PR-AUC on train): prior, Isolation Forest alone, logistic regression, random forest, XGBoost and
LightGBM. **Tuning:** Optuna TPE [@akiba2019] with 40 trials over learning rate, leaves, minimum child samples,
row/column subsampling, L2, minimum split gain, number of trees and the exponent *p* of the class weight
*w = (n₀/n₁)ᵖ*. **Calibration:** isotonic regression on validation predictions. **Operating point:** the threshold *t*
minimising expected validation cost *5000·FN(t) + 300·FP(t)*.

## Retrieval and agents

Clauses are indexed with BM25 and with normalised all-MiniLM-L6-v2 embeddings; hybrid ranking uses weighted
reciprocal-rank fusion (*k* = 60, equal weights). Agents use Gemini 2.5 Flash (falling back to Flash-Lite and Gemma 3
when free quotas run out) at temperature 0.2 with JSON-schema constrained outputs; responses are cached so evaluation
re-runs cost no quota. Business rules (routing table, cost multipliers, deductible arithmetic) live in unit-tested
Python. The judge scores groundedness, policy compliance, citation quality, completeness and customer tone (1–5) and
adds four deterministic checks: the draft's route equals the SOP result, all citations come from the allowed set, the
customer message contains no fraud language, and the rationale has at least three points.

## MLOps and AgentOps

A DVC pipeline (download → prepare → validate → train → evaluate → gate) is driven by a single `params.yaml`. MLflow
records parameters, metrics, figures and models and hosts a Model Registry with a `champion` alias; TensorBoard
records training curves, learning rates, per-epoch confusion matrices and augmented batches. A promotion gate
registers a candidate only if it clears absolute floors and is not worse than the champion. GitHub Actions run CI
(lint, unit tests, a full quick-mode pipeline run, a retrieval floor and an end-to-end agent test), continuous training
on a free CPU runner that commits the new artifacts, and deployment of the app to Streamlit Community Cloud (which redeploys on every push) with a Docker image for other hosts; the
Colab notebook re-runs the same pipeline on a free GPU. Monitoring computes per-feature population stability indices,
a prediction-drift PSI and the referral rate, with a retraining trigger. Every LLM call is logged with agent, model,
latency, tokens and status. An AWS mapping (SageMaker Pipelines, Model Registry, Bedrock) is provided but not run.

# Experiments and Results

## Damage classifier

**Backbone ablation.** Table 1 lists linear-probe results. On validation, convnext_tiny gives the most transferable frozen features (macro-F1 0.763) and resnet50 the weakest (0.697), so parameter count alone does not predict transfer quality.

Table: Linear-probe backbone ablation (frozen features + logistic regression).

| backbone | params (M) | feature dim | val macro-F1 | test macro-F1 | ms / image |
|---|---|---|---|---|---|
| resnet50.a1_in1k | 23.5 | 2048 | 0.697 | 0.658 | 32.8 |
| efficientnet_b0.ra_in1k | 4.0 | 1280 | 0.712 | 0.687 | 14.2 |
| convnext_tiny.fb_in22k_ft_in1k | 27.8 | 768 | 0.763 | 0.760 | 39.0 |
| vit_small_patch16_224.augreg_in21k_ft_in1k | 21.7 | 384 | 0.732 | 0.728 | 28.7 |

**Fine-tuning.** Fine-tuned candidates (best validation macro-F1): efficientnet_b0 0.644 (best epoch 12 of 15); convnext_tiny 0.861 (best epoch 11 of 15). We select **convnext_tiny**. Fine-tuning does not improve efficientnet_b0 over its linear probe (-0.068). Fine-tuning improves convnext_tiny over its linear probe (+0.098).

![Fine-tuning curves of the selected model: label-smoothed loss, accuracy and validation macro-F1, and the two learning-rate schedules.](../reports/figures/vision_training_curves_main.png){width=100%}

**Test results.** The selected model reaches macro-F1 **0.845**, accuracy 0.854,
macro one-vs-rest ROC-AUC 0.971 and an expected calibration error of 0.075.
Front-versus-rear accuracy is 1.000 and damage-type accuracy 0.854;
damaged-versus-undamaged AUC is 0.962. Test-time flip averaging changes macro-F1 from
0.831 to 0.845. Table 2 gives per-class results.

Table: Per-class test metrics of the damage classifier.

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| F_Breakage | 0.938 | 0.859 | 0.897 | 71 |
| F_Crushed | 0.810 | 0.825 | 0.817 | 57 |
| F_Normal | 0.883 | 0.944 | 0.913 | 72 |
| R_Breakage | 0.895 | 0.791 | 0.840 | 43 |
| R_Crushed | 0.783 | 0.837 | 0.809 | 43 |
| R_Normal | 0.778 | 0.814 | 0.795 | 43 |

![Damage classifier on the test split: confusion matrix (counts and row-normalised).](../reports/figures/vision_confusion_matrix.png){width=95%}

Front-versus-rear errors are rare (location accuracy 1.000); most mistakes are between damage types, and the weakest class is R_Normal (F1 0.795). Wrong predictions carry lower confidence (0.71 vs 0.84 for correct ones). At the SOP confidence floor of 0.70, ClaimSense handles 83% of photos
automatically with accuracy 0.908, and routes the rest to a human (Figure 4).

![Left: confidence of correct vs wrong predictions. Right: accuracy of auto-handled photos and coverage as the confidence threshold rises.](../reports/figures/vision_selective_prediction.png){width=85%}

![Grad-CAM for one random test image per class plus the most confident mistakes (red titles).](../reports/figures/vision_gradcam.png){width=100%}

**Failure modes.** The most confident mistakes (repository figure `vision_misclassified.png`) fall into four groups:
mild crush mistaken for breakage and vice versa, oblique viewpoints where front and rear are ambiguous, dark or
occluded photos, and a few questionable labels. Grad-CAM (Figure 5) concentrates on lamps, bumpers and deformed
panels for correct predictions and often on background for errors.

## Fraud model

Table 3 compares the model ladder. Gradient-boosted trees beat the linear model and the random forest, and tuning adds
a further gain. The Isolation Forest alone is close to the no-skill level: fraud in this data is not a statistical
outlier, which argues against relying on unsupervised detection alone.

Table: Fraud model comparison, 5-fold CV PR-AUC on the training split (no-skill = 0.060).

| model | CV PR-AUC | std |
|---|---|---|
| Prior (no skill) | 0.0598 | 0.0000 |
| Isolation Forest (unsupervised) | 0.0652 | 0.0053 |
| Logistic regression | 0.1549 | 0.0106 |
| Random forest | 0.2330 | 0.0305 |
| XGBoost | 0.2494 | 0.0254 |
| LightGBM (default) | 0.2483 | 0.0329 |
| LightGBM (Optuna-tuned) | 0.2802 |  |

**Ablations** (tuned LightGBM, CV PR-AUC): tuned (final features) 0.2802 (+0.0000); + anomaly score feature 0.2786 (-0.0016); - engineered features 0.2451 (-0.0352); - class weighting 0.2792 (-0.0011). Adding the Isolation Forest score as a feature does not help, so the final model excludes it and the score is shown to adjusters as an independent signal.

**Test results.** PR-AUC **0.245** (no-skill 0.060), ROC-AUC 0.853,
KS 0.586. Isotonic calibration changes ECE from 0.051 to 0.004 and
the Brier score from 0.0526 to 0.0492. At the cost-optimal threshold
(0.057) the model catches 91.9% of fraud with precision
15.0% and refers 36.8% of claims. Expected cost on the test split is
**$364,500** with ClaimSense, against $925,000 for paying every claim and $869,700 for investigating every claim; the default 0.5 threshold would cost $905,000, which shows that the operating point matters as much as the model.

![Fraud model on the test split: ROC and precision-recall curves of the calibrated LightGBM vs the Isolation Forest alone.](../reports/figures/fraud_roc_pr.png){width=90%}

![Expected cost as a function of the threshold, cumulative gains, and score distributions of honest vs fraudulent claims.](../reports/figures/fraud_cost_gains.png){width=100%}

![SHAP summary: the factors that drive the fraud score.](../reports/figures/fraud_shap_importance.png){width=62%}

The strongest SHAP drivers are who was at fault, base policy type, policy holder at fault, accident month, reporting delay, consistent with the fraud-indicator guide.

**Fairness.** At the operating threshold the false-positive-rate gap is 3.9 percentage points
between sexes and 18.1 pp across age bands, against a 5 pp governance limit. Removing sex and
marital status changes test PR-AUC from 0.245 to 0.275.
The gap for age band exceeds the limit; under GOV-AI-2026 §3.2 this must be investigated before production use (for example group-aware thresholds, or removing proxy features such as the age-band field). Part of the disparity follows different base fraud rates across groups.

## Retrieval

Table: Retrieval evaluation on 30 golden questions.

| retriever | Recall@1 | Recall@4 | Recall@8 | MRR | nDCG@4 | Recall@4 (paraphrased) |
|---|---|---|---|---|---|---|
| BM25 | 0.317 | 0.700 | 0.783 | 0.556 | 0.563 | 0.533 |
| Dense (MiniLM) | 0.450 | 0.700 | 0.900 | 0.678 | 0.636 | 0.567 |
| Hybrid (RRF) | 0.467 | 0.733 | 0.833 | 0.671 | 0.657 | 0.600 |

Hybrid (RRF) retrieves best overall (Recall@4 0.73). BM25 is weakest on paraphrased questions (Recall@4 0.53) because claimants rarely use the policy's wording, while dense retrieval handles them (0.57). We keep hybrid fusion for robustness to exact terms (section numbers, amounts) and because the policy agent always adds the base-policy clause. Raising *k* from 4 to 8 lifts hybrid recall to 0.83.

## Monitoring

On the untouched test split 0 features exceed the PSI alert level (prediction PSI 0.0012;
retraining triggered: False). On a simulated batch from a new sales channel (more own-fault
all-perils claims, late reporting, address changes), 5 features raise alerts, prediction PSI is
0.176 and the referral rate moves from 35% to 53%;
retraining triggered: True.

![Population stability index per feature for the test split and a simulated drifted batch, and the resulting shift in fraud scores.](../reports/figures/monitoring_drift.png){width=100%}

## End-to-end agent evaluation

We evaluate the full workflow on golden scenarios of eight types: fast-track breakage (front, rear), crushed damage
requiring standard review (front, rear), no visible damage, a liability-only policy, a photo contradicting the story,
and several fraud indicators. Each uses a held-out test photo. In the **live Gemini** run (gemini-3.1-flash-lite, gemini-3.5-flash-lite; 8 scenarios) route accuracy is 75%, the judge's mean score is 4.92/5 with a pass rate of 100%, 12% of drafts were revised after judge feedback, and a claim takes 40.9 s on average (p95 84.3 s) with 4.5 LLM calls and 4,317 tokens; the intake LLM identified front vs rear from the photo alone in 100% of cases and the coverage agent agreed with the coverage rule in 100%. The photo model was right on 50% of scenario photos. In the **offline rule-based** run (rule-based; 24 scenarios) route accuracy is 92%, the judge's mean score is 4.20/5 with a pass rate of 100%, 0% of drafts were revised after judge feedback, and a claim takes 0.2 s on average (p95 0.2 s) with 4.2 LLM calls and 0 tokens. The photo model was right on 62% of scenario photos.

Table: Agent route accuracy by scenario type.

| scenario type | live | offline |
|---|---|---|
| fast track front breakage | 0% | 67% |
| fast track rear breakage | 0% | 67% |
| liability only | 100% | 100% |
| no damage photo | 100% | 100% |
| photo mismatch | 100% | 100% |
| red flags | 100% | 100% |
| standard front crushed | 100% | 100% |
| standard rear crushed | 100% | 100% |

Table: LLM-as-judge scores (1-5) and deterministic check pass rates.

| dimension | live | offline |
|---|---|---|
| groundedness | 4.75 | 4.00 |
| policy compliance | 5.00 | 5.00 |
| citation quality | 4.88 | 4.00 |
| completeness | 5.00 | 4.00 |
| customer tone | 5.00 | 4.00 |
| check: route matches sop | 100% | 100% |
| check: citations valid | 100% | 100% |
| check: no fraud language to customer | 100% | 100% |
| check: rationale min points | 100% | 100% |

**Failure analysis.** *fast_track_front_breakage_1*: expected FAST_TRACK, got STANDARD_REVIEW (photo F_Breakage, CNN said F_Crushed; rule: photo confidence 0.67 < 0.7; estimate $5,000 >= $3,500). *fast_track_rear_breakage_1*: expected FAST_TRACK, got STANDARD_REVIEW (photo R_Breakage, CNN said R_Breakage; rule: photo confidence 0.48 < 0.7). Because routing is deterministic, every routing error traces back to an input signal - most often the photo model's damage type or confidence - rather than to the language model.

## Discussion

The experiments support the central design choice. The learned components are individually measurable and
calibrated; the LLM adds what they cannot do - reading the claimant's story and the photo together, interpreting
policy text, writing explanations - and code keeps the critical path deterministic. The main limitations are the photo
model's crush-versus-breakage confusion, which propagates into cost estimates and routes; the high referral rate
implied by the 17:1 cost ratio; the fairness gaps reported above; the self-preference risk of judging an LLM with the
same model family (mitigated by deterministic checks); and the use of historical claims and dataset photos that are
cleaner than real FNOL data.

# Conclusion

ClaimSense shows that a practical claim-triage assistant can be built from public data with transfer learning,
gradient-boosted trees and a grounded, self-checking agent workflow, at zero infrastructure cost. Key lessons:
(1) decompose the task so that each part can be evaluated with the right metric; (2) for rare events, PR-AUC,
calibration and a cost-derived threshold matter more than accuracy; (3) architecture and normalisation choices matter
on small datasets; (4) LLM agents become trustworthy when rules live in code, outputs must cite retrieved sources, and
a judge plus deterministic checks grades every answer; and (5) MLOps - versioned data, tracked experiments, gated
promotion, monitoring - is what makes retraining safe. Future work: multi-photo claims and damage segmentation,
active learning on low-confidence photos, fairness-constrained thresholds, a capacity-aware referral policy, and
deployment on Amazon Bedrock with guardrails.

# Supplementary material {.unnumbered}

Source code, the executed Colab notebook, MLOps artifacts (DVC pipeline, MLflow store, TensorBoard logs, model cards,
runbook, CI/CD workflows), the slide deck and the demo video are in the public repository: https://github.com/Pranjal101Shrivastava/ClaimSense.
Live demo: https://claimsense-insuranceclaim-aiassistant.streamlit.app.

# References {.unnumbered}
