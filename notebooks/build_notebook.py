"""Generate notebooks/ClaimSense_End_to_End.ipynb (stdlib only). Edit the cells here, then run:
    python notebooks/build_notebook.py
"""
import json
from pathlib import Path

REPO = "Pranjal101Shrivastava/ClaimSense"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(f"""
# ClaimSense: multimodal, multi-agent auto-insurance claim triage

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO}/blob/main/notebooks/ClaimSense_End_to_End.ipynb)

This notebook **re-trains and evaluates every model of ClaimSense from scratch and runs the agents end to end**.
It is the executable companion of the report: every number and figure in the report is produced here (or by the
identical pipeline in GitHub Actions).

**What ClaimSense does.** An adjuster receives a first notice of loss: a damage photo, the customer's description and
a claim form. ClaimSense returns a recommended route (fast track, standard review, investigation referral, not
covered) with a cited rationale, a customer message and an automatic quality score, for a human to confirm.

| Part | Technique | Input | Output | Key metric |
|---|---|---|---|---|
| 1 Data | dHash near-duplicate grouping, stratified group split, Pandera contracts | raw photos + claims CSV | clean splits | 0 leaked duplicate groups |
| 2 Damage classifier | transfer learning (timm), linear-probe screening, fine-tuning | 224x224 RGB photo | 6-class probabilities + Grad-CAM | macro-F1, ECE |
| 3 Fraud model | LightGBM + Optuna, isotonic calibration, cost threshold, SHAP | 30 claim fields | calibrated fraud probability + reasons | PR-AUC, expected cost |
| 4 Retrieval | BM25 + MiniLM dense + reciprocal-rank fusion | question | top-k policy clauses | Recall@4, MRR, nDCG |
| 5 Agents | LangGraph workflow with Gemini (multimodal), SOP router, LLM-as-judge | photo + text + form | route, rationale, message, judge scores | route accuracy, judge score |
| 6 MLOps | MLflow, TensorBoard, drift (PSI), promotion gate | metrics | dashboards, gate decision | PSI, gate pass |

**How to run (free).** `Runtime -> Change runtime type -> T4 GPU`, then `Runtime -> Run all` (about 35-45 min).
Use only the free tier: never accept a Colab Pro / pay-as-you-go offer. The Gemini key is optional (see Part 5).

**Turnitin note.** All code in `src/claimsense` was written for this project; this notebook calls it and explains it.
""")

md("## 0. Setup\nClone the public repository, install the libraries Colab does not already have, and check the GPU.")
code(f"""
import os, sys, subprocess
REPO_URL = "https://github.com/{REPO}.git"
if not os.path.exists("/content/ClaimSense") and os.path.exists("/content"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/ClaimSense"], check=True)
if os.path.exists("/content/ClaimSense"):
    os.chdir("/content/ClaimSense")
print("working directory:", os.getcwd())
""")
code("""
# torch, torchvision, timm, lightgbm, xgboost, shap, sentence-transformers, google-genai are preinstalled on Colab
!pip -q install -r requirements.txt
!pip -q install --no-deps -e .
sys.path.insert(0, os.path.abspath("src"))   # make the package importable without a runtime restart
import torch
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")
""")
code("""
# Optional speed switch: CLAIMSENSE_QUICK=1 runs a tiny version of every step (2 epochs, 20 photos/class, 3 trials).
os.environ.setdefault("CLAIMSENSE_QUICK", "0")
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
from IPython.display import Image as Show, Markdown, display
import json, pandas as pd, matplotlib.pyplot as plt
from claimsense.config import FIGURES, METRICS, params, read_json
P = params()
def show(name, width=900):
    display(Show(filename=str(FIGURES / f"{name}.png"), width=width))
print(json.dumps({k: P[k] for k in ("seed", "vision", "fraud")}, indent=1)[:1500])
""")

md("""
## 1. Data

### 1.1 Sources
* **Damage photos**: 2,300 images (MIT licence) in six classes - front or rear x breakage, crushed, no damage.
  Each image is shrunk to 320 px on its long side so loading is fast.
* **Claims**: 15,420 historical vehicle-insurance claims, 33 columns, binary label `FraudFound_P` (6% positive).
* **Policy corpus**: five synthetic documents we wrote for a fictional insurer (Part 4).

A SHA-256 manifest of every downloaded file is written to `data/raw/manifest.json` so a changed upstream file is detected.
""")
code("""
from claimsense.data import download, prepare, validate
download.main()
""")
md("""
### 1.2 Cleaning and leakage-free splits
The photo set contains **near-duplicates** (the same car photographed twice, or re-saved copies). A random split would
put one copy in training and the other in test, inflating test scores. We compute a 64-bit *difference hash* (dHash)
for every photo, link photos whose hashes differ in at most 4 bits, and assign whole groups to one split
(`StratifiedGroupKFold`, stratified by class) - about 70/15/15.

For the claims table we drop identifiers (`PolicyNumber`, `RepNumber` - they can leak the label through ordering),
recode the impossible `Age = 0` as missing, remove one record with an invalid claim date, and split 60/20/20
stratified by the label so each split keeps the 6% fraud rate.
""")
code("""
prepare.main()
summary = read_json(METRICS / "data_summary.json")
imgs = pd.read_csv("data/processed/images.csv")
display(pd.crosstab(imgs.label, imgs.split, margins=True))
print("near-duplicate photos grouped:", summary["images"]["near_duplicate_images_grouped"],
      "| claims rows:", summary["claims"]["rows"], "| fraud rate:", {k: round(v, 4) for k, v in summary["claims"]["fraud_rate"].items()})
""")
code("""
# One example photo per class, and one near-duplicate group (if any)
from PIL import Image
fig, axes = plt.subplots(1, 6, figsize=(18, 3.2))
for ax, (lab, g) in zip(axes, imgs.groupby("label")):
    ax.imshow(Image.open("data/raw/" + g.iloc[0].path)); ax.set_title(lab); ax.axis("off")
plt.suptitle("One training photo per class"); plt.show()
dups = imgs.groupby("group").filter(lambda g: len(g) > 1)
if len(dups):
    g = dups.groupby("group").head(3).groupby("group").filter(lambda g: len(g) > 1)
    first = g[g.group == g.group.iloc[0]]
    fig, axes = plt.subplots(1, len(first), figsize=(4 * len(first), 3.2))
    for ax, (_, r) in zip(list(axes) if len(first) > 1 else [axes], first.iterrows()):
        ax.imshow(Image.open("data/raw/" + r.path)); ax.set_title(f"{r.label} / {r.split}\\n{r.dhash}", fontsize=8); ax.axis("off")
    plt.suptitle("A near-duplicate group: always kept inside one split"); plt.show()
""")
md("""
### 1.3 Data contracts
Pandera checks types, allowed categories, value ranges and that fraud prevalence stays in a plausible band; image checks
confirm every file decodes, all six classes exist and no duplicate group spans two splits. **The pipeline stops if any
check fails** (in GitHub Actions this fails the run).
""")
code("validate.main()\ndisplay(read_json(METRICS / 'data_validation.json')['images'])")
code("""
# Exploratory view of the claims table: class imbalance and two strong signals
claims = pd.read_parquet("data/processed/claims_train.parquet")
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
claims.FraudFound_P.value_counts().plot.bar(ax=axes[0], color=["#2a6fdb", "#c4384b"]); axes[0].set_title("Label balance (train)")
claims.groupby("Fault").FraudFound_P.mean().plot.bar(ax=axes[1], color="#e8703a"); axes[1].set_title("Fraud rate by fault")
claims.groupby("BasePolicy").FraudFound_P.mean().plot.bar(ax=axes[2], color="#22a884"); axes[2].set_title("Fraud rate by base policy")
for a in axes: a.tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.show()
""")

md("""
## 2. Damage classifier

### 2.1 Augmentation - and why each transform
Augmentation is applied **only to training images, on the fly** (each epoch sees new variants; nothing is written to disk):

| Transform | Setting | Why |
|---|---|---|
| RandomResizedCrop | scale 0.6-1.0 | claim photos are framed differently (close-up vs whole car); teaches scale invariance |
| RandomHorizontalFlip | p = 0.5 | a mirrored front is still a front; doubles viewpoints |
| RandomRotation | ±10° | hand-held phone photos are slightly tilted |
| ColorJitter | brightness/contrast 0.3, saturation 0.25, hue 0.03 | daylight, shade, street lights, different cameras |
| RandomErasing | p = 0.25, 2-12% of the image | occlusions (people, poles, other cars); forces use of several cues |
| *not used:* vertical flip | - | an upside-down car never appears and would blur the front/rear cue |

Validation and test images get a deterministic resize + centre crop. Inputs are normalised with each backbone's own
ImageNet mean/std, because pretrained filters expect that input distribution.
""")
code("""
from claimsense.vision.data import build_transforms
import timm, numpy as np
cfg = timm.data.resolve_data_config({}, model=timm.create_model(P["vision"]["backbone"], pretrained=False))
tf = build_transforms(224, cfg["mean"], cfg["std"], train=True)
img = Image.open("data/raw/" + imgs[imgs.split == "train"].iloc[3].path)
fig, axes = plt.subplots(1, 7, figsize=(20, 3))
axes[0].imshow(img); axes[0].set_title("original")
for ax in axes[1:]:
    x = tf(img).permute(1, 2, 0).numpy() * np.array(cfg["std"]) + np.array(cfg["mean"])
    ax.imshow(x.clip(0, 1)); ax.set_title("augmented")
for a in axes: a.axis("off")
plt.show()
""")
md("""
### 2.2 Alternatives explored: which pretrained backbone?
With only ~1,600 training photos, training from scratch would overfit, so we **transfer** ImageNet features. We screen
four architecture families with a **linear probe**: freeze the backbone, extract pooled features, train a logistic
regression (C tuned on validation). Same data, same classifier - so the ranking reflects feature quality only.

* **ResNet-50** - classic residual CNN, BatchNorm + ReLU.
* **EfficientNet-B0** - compound-scaled mobile CNN, BatchNorm + SiLU, very small (4 M parameters).
* **ConvNeXt-Tiny (ImageNet-22k pre-training)** - modernised CNN with LayerNorm + GELU and large kernels.
* **ViT-S/16** - vision transformer, LayerNorm + GELU, global self-attention.
""")
code("""
from claimsense.vision import ablation
ablation.main()
display(pd.DataFrame(read_json(METRICS / "vision_backbone_ablation.json")))
show("vision_backbone_ablation", 750)
""")
md("""
### 2.3 Fine-tuning recipe - loss, activations, normalisation, optimiser, schedule
We fully fine-tune the two candidates in `params.vision.finetune_candidates` and keep the better one **by validation
macro-F1** (test data is never used for choices).

* **Loss - cross-entropy with label smoothing 0.1.** Six mutually exclusive classes -> softmax cross-entropy. Crushed vs
  breakage is a subjective boundary; smoothing replaces the hard 1/0 target with 0.9/0.02, which discourages over-confident
  logits on ambiguous photos and improves calibration (Müller et al., 2019).
* **Output activation - softmax**, so the six scores are probabilities we can threshold (SOP: confidence < 0.70 -> human).
* **Hidden activations and normalisation - kept from the backbone** (GELU + LayerNorm for ConvNeXt, SiLU + BatchNorm for
  EfficientNet). Replacing them would invalidate the pretrained weights. This matters at small batch sizes: BatchNorm
  estimates statistics per batch, so with few images per batch they are noisy; LayerNorm normalises each sample and is
  batch-size independent.
* **Head** - one new linear layer (timm `num_classes=6`).
* **Optimiser - AdamW, weight decay 0.05**: decoupled weight decay is the standard for ConvNeXt/ViT-style models.
* **Discriminative learning rates** - head 1e-3, backbone 1e-4: pretrained layers need only gentle updates.
* **Head-only first epoch**: a random head produces large, random gradients that could damage pretrained features.
* **Schedule** - linear warm-up for 1 epoch, then cosine decay to 0. **Gradient clipping** at norm 1.0.
* **Early stopping** on validation macro-F1 (patience 4) - macro-F1 weights the smaller rear classes equally.
* **Mixed precision** (fp16 autocast) on the GPU for speed.

Every epoch is logged to TensorBoard (`runs/`) and MLflow.
""")
code("""
from claimsense.vision.train import train
from claimsense.vision import select
results = {tag: train(tag=tag, backbone=bb) for tag, bb in P["vision"]["finetune_candidates"].items()}
select.main()
sel = read_json(METRICS / "vision_selection.json"); print(json.dumps(sel, indent=1))
for tag in results: show(f"vision_training_curves_{tag}")
""")
md("""
### 2.4 Ablation: does augmentation help?
Same backbone and recipe, augmentation switched off. Without augmentation the network sees identical images every
epoch, so training accuracy rises faster while validation stalls (overfitting).
""")
code("""
noaug = train(augment=False, tag="no_aug", backbone=sel["selected_backbone"], save_model=False)
main = read_json(METRICS / "vision_train_main.json")
plt.figure(figsize=(7, 4))
for h, lab in ((main["history"], "with augmentation"), (noaug["history"], "no augmentation")):
    plt.plot([r["epoch"] for r in h], [r["val_macro_f1"] for r in h], "o-", label=lab + " - val")
    plt.plot([r["epoch"] for r in h], [r["train_acc"] for r in h], "--", alpha=0.6, label=lab + " - train acc")
plt.xlabel("epoch"); plt.title("Augmentation ablation"); plt.legend(); plt.show()
print(f"best val macro-F1: with {main['best_val_macro_f1']:.3f} | without {noaug['best_val_macro_f1']:.3f}")
""")
md("""
### 2.5 Held-out test evaluation
Metrics: macro-F1 (primary), accuracy, one-vs-rest ROC-AUC, front/rear accuracy, damage-type accuracy,
damaged-vs-undamaged AUC, **expected calibration error** (are 80%-confidence predictions right 80% of the time?),
and a **selective-prediction** curve (accuracy of the photos ClaimSense handles automatically vs the share it hands
to a human). Grad-CAM shows which pixels drove each prediction; t-SNE shows how classes separate in feature space.
""")
code("""
from claimsense.vision import evaluate as veval
veval.main()
v = read_json(METRICS / "vision_eval.json")
display(pd.Series({k: v[k] for k in ("test_macro_f1", "test_macro_f1_no_tta", "test_accuracy", "test_roc_auc_ovr_macro",
                                     "location_accuracy", "damage_type_accuracy", "damaged_vs_not_auc", "ece",
                                     "auto_share_at_0_70", "accuracy_at_0_70", "passes_gate")}).to_frame("value"))
display(pd.DataFrame(v["per_class"]).T.round(3))
for f in ("vision_confusion_matrix", "vision_per_class", "vision_roc_pr", "vision_reliability",
          "vision_selective_prediction", "vision_tsne", "vision_misclassified", "vision_gradcam"):
    show(f)
""")

md("""
## 3. Fraud model

### 3.1 Features
Most columns are binned numbers stored as text ("15 to 30" days); we map them to **ordered ranks** so trees can split on
order. True categories stay categorical (LightGBM/XGBoost split on them natively; the linear baseline gets one-hot +
standard scaling). Engineered features encode investigator red flags: reporting delay in weeks, weekend accident/claim,
policy holder at fault, *no police report and no witness*, accident month.

### 3.2 Why PR-AUC, class weighting and a cost threshold
* Only 6% of claims are fraud: a model that never refers anyone is 94% accurate. **PR-AUC** measures what the
  investigation team experiences - the share of referrals that are real fraud at each recall level. No-skill PR-AUC = 0.06.
* **Class weighting, not SMOTE**: features are mostly categorical, where synthetic interpolated rows are meaningless.
  The weight is `(n_honest/n_fraud)^p`; Optuna tunes `p` between no and full re-weighting.
* **Isotonic calibration** on validation turns scores into probabilities an adjuster can read.
* **Threshold from costs**: a missed fraud costs ~$5,000, an unnecessary review ~$300, so we pick the threshold minimising
  `5000·FN + 300·FP` on validation instead of using 0.5.

### 3.3 Alternatives explored
Prior (no skill), Isolation Forest (unsupervised anomaly detection), logistic regression, random forest, XGBoost,
LightGBM default, LightGBM tuned with **Optuna TPE (40 trials, 5-fold CV)**, then ablations.
""")
code("""
from claimsense.fraud.train import train as train_fraud
ft = train_fraud()
display(pd.DataFrame(ft["comparison"]).round(4)); display(pd.DataFrame(ft["ablation"]).round(4))
print("best hyper-parameters:", ft["best_params"])
show("fraud_model_comparison", 750); show("fraud_tuning_ablation")
""")
code("""
from claimsense.fraud import evaluate as feval
from claimsense.evaluation import fairness
feval.main(); fairness.main()
fe = read_json(METRICS / "fraud_eval.json")
display(pd.Series({k: fe[k] for k in ("test_pr_auc", "test_roc_auc", "isolation_forest_pr_auc", "threshold", "recall_at_threshold",
                                      "precision_at_threshold", "referral_rate", "ece_raw", "ece_calibrated", "brier_raw",
                                      "brier_calibrated", "ks_statistic", "passes_gate")}).to_frame("value"))
display(pd.Series(fe["expected_cost"]).to_frame("expected cost on test ($)"))
for f in ("fraud_roc_pr", "fraud_calibration", "fraud_cost_gains", "fraud_confusion_matrix", "fraud_shap_beeswarm",
          "fraud_shap_importance", "fraud_fairness"):
    show(f)
fa = read_json(METRICS / "fairness.json")
print(f"FPR gap: sex {fa['fpr_gap_sex_pp']:.1f} pp, age {fa['fpr_gap_age_pp']:.1f} pp (limit {fa['max_gap_pp']} pp); "
      f"PR-AUC without protected attributes {fa['test_pr_auc_without_protected']:.3f}")
""")

md("""
## 4. Retrieval over the policy documents (RAG)
Each numbered heading of a policy document is one citable clause (e.g. `PAP-2026:4.6` = "Liability-only policies").
We compare **BM25** (lexical; great for exact terms like section numbers and amounts), **dense** retrieval with
`all-MiniLM-L6-v2` sentence embeddings (semantic; handles paraphrases), and **hybrid** reciprocal-rank fusion of both.
The golden set has 30 questions (half paraphrased) with the clause ids that answer them.
""")
code("""
from claimsense.rag.retriever import build_index
from claimsense.evaluation import rag_eval
r = build_index()
q = "I only have the cheapest cover that protects other drivers. Will you repair my dented boot?"
for m in ("bm25", "dense", "hybrid"):
    print(f"{m:7s}", [c.citation for c in r.search(q, method=m)])
rag_eval.main()
display(pd.DataFrame(read_json(METRICS / "rag_eval.json")["methods"]).T.round(3))
show("rag_retrieval_eval")
""")

md("""
## 5. Multi-agent workflow and automatic evaluation

**Gemini API key (optional, free).** Create a key at https://aistudio.google.com/apikey in a Google Cloud project
**without billing** (then it can only use the free tier and can never be charged). In Colab click the 🔑 *Secrets*
icon in the left bar, add `GEMINI_API_KEY`, and enable notebook access. Never paste the key into a cell.
Without a key every agent uses its rule-based fallback and the run is labelled *offline*.

**Workflow** (LangGraph): intake (Gemini reads photo + story) -> damage (our CNN + repair-cost tool + photo/story
consistency check) -> fraud (LightGBM + Isolation Forest + rule indicators) -> policy (hybrid RAG + Gemini coverage
decision with citations) -> SOP router (code) -> investigator (Gemini, only for SIU) -> adjuster (Gemini writes the
recommendation) -> judge (Gemini rubric + 4 deterministic checks; one revision if it fails).
""")
code("""
try:
    from google.colab import userdata
    os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
    print("Gemini key loaded from Colab secrets -> live agents")
except Exception as e:
    print("No Gemini key (", type(e).__name__, ") -> offline agents with rule-based fallbacks")
""")
code("""
from claimsense.agents.graph import run_claim
from claimsense.fraud.features import DEFAULT_CLAIM
photo = Image.open("app/samples/front_crushed.jpg")
st = run_claim(photo, "Someone drove into the back of my car; the rear bumper and boot are smashed.", DEFAULT_CLAIM)
print("ROUTE:", st["routing"]["route"], "-", st["routing"]["rule"])
print("trace:", " -> ".join(f"{t['node']} ({t['seconds']}s)" for t in st["trace"]))
print("intake:", {k: st["intake"].get(k) for k in ("claimed_location", "photo_location", "consistency_note")})
print("decision:", json.dumps({k: st["decision"].get(k) for k in ("rationale", "customer_message", "citations")}, indent=1))
print("judge:", {k: st["judge"][k] for k in ("overall", "passed", "checks", "feedback")})
print("telemetry:", st["telemetry"])
""")
md("""
**Evaluation methodology.** 24 golden scenarios (8 types x 3 held-out test photos), each with the route the SOP
requires: fast-track breakage (front, rear), crushed -> standard review (front, rear), no visible damage,
liability-only policy, photo contradicting the story, several fraud indicators. We measure route accuracy, the judge's
rubric scores and pass rate, deterministic checks, revision rate, the intake LLM's photo-location accuracy (a pure
multimodal check), coverage agreement with the rule, latency, LLM calls, tokens and fallback rate.
The offline run uses all 24; the live run uses one scenario per type (8) to stay within free daily quotas.
""")
code("""
from claimsense.evaluation import agent_eval
off = agent_eval.run(mode="offline")
show("agent_eval_offline_summary"); show("agent_eval_offline_route_confusion", 600)
if os.environ.get("GEMINI_API_KEY"):
    live = agent_eval.run()
    show("agent_eval_live_summary"); show("agent_eval_live_route_confusion", 600)
    display(pd.read_csv(METRICS / "agent_eval_live.csv")[["id", "expected", "predicted", "judge_overall",
                                                         "intake_photo_location", "latency_s", "models"]])
""")

md("""
## 6. MLOps: dashboards, monitoring, promotion gate
* **TensorBoard** - per-epoch loss/accuracy/macro-F1, learning rates, augmented batches, validation confusion matrices.
* **MLflow** - every run's parameters, metrics and artifacts; Model Registry with a `champion` alias.
* **Drift monitoring** - population stability index per feature and on the predictions, on the test split (should be
  stable) and on a simulated batch from a new sales channel (should trigger retraining).
* **Promotion gate** - a model is registered as champion only if it clears the floors in `params.gate` and is not worse
  than the current champion.
""")
code("""
%load_ext tensorboard
%tensorboard --logdir runs
""")
code("""
import mlflow
runs = mlflow.search_runs(search_all_experiments=True)
cols = [c for c in ("tags.mlflow.runName", "metrics.best_val_macro_f1", "metrics.test_macro_f1", "metrics.cv_pr_auc",
                    "metrics.test_pr_auc", "metrics.route_accuracy") if c in runs]
display(runs[cols].head(20))
""")
code("""
from claimsense.monitoring import drift
from claimsense import registry
drift.main(); show("monitoring_drift")
registry.main(); print(json.dumps(read_json(METRICS / "gate.json"), indent=1))
""")

md("## 7. Summary of results")
code("""
v, fe, rg = read_json(METRICS / "vision_eval.json"), read_json(METRICS / "fraud_eval.json"), read_json(METRICS / "rag_eval.json")
ag = read_json(METRICS / ("agent_eval_live.json" if (METRICS / "agent_eval_live.json").exists() else "agent_eval_offline.json"))
display(pd.DataFrame([
    ["Damage classifier", sel["selected_backbone"], "test macro-F1", round(v["test_macro_f1"], 3)],
    ["Damage classifier", "", "front/rear accuracy", round(v["location_accuracy"], 3)],
    ["Fraud model", "LightGBM + Optuna + isotonic", "test PR-AUC (no-skill 0.06)", round(fe["test_pr_auc"], 3)],
    ["Fraud model", "", "fraud recall @ cost threshold", round(fe["recall_at_threshold"], 3)],
    ["Fraud model", "", "expected cost saving vs pay-all ($)", fe["savings_vs_investigate_none"]],
    ["Retrieval", "hybrid BM25 + MiniLM", "Recall@4", round(rg["methods"]["Hybrid (RRF)"]["recall@4"], 3)],
    ["Agents", ag["mode"] + " " + ",".join(ag["models"]), "route accuracy", round(ag["route_accuracy"], 3)],
    ["Agents", "", "judge mean (1-5)", round(ag["judge_overall_mean"], 2)],
], columns=["component", "model", "metric", "value"]))
""")
md(f"""
## 8. Save the results
**Executed notebook:** `File -> Save a copy in GitHub` -> repository `{REPO}`, path `notebooks/ClaimSense_End_to_End.ipynb`.

**Trained models and metrics (optional):** to commit them from Colab, add a GitHub fine-grained token with *Contents:
read and write* on this repository as the Colab secret `GH_TOKEN`, then run the next cell. Otherwise run the `train`
workflow in GitHub Actions, which produces the same artifacts on a free CPU runner.
""")
code(f"""
import subprocess
try:
    from google.colab import userdata
    token = userdata.get("GH_TOKEN")
except Exception:
    token = None
paths = ["models/damage_classifier.pt", "models/damage_classifier.json", "models/fraud_model.joblib", "models/rag_index.pkl",
         "reports/metrics", "reports/figures", "app/samples", "runs", "mlflow.db", "data/raw/manifest.json"]
if token:
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True)
    git("config", "user.email", "colab@users.noreply.github.com"); git("config", "user.name", "colab-run")
    git("add", "-f", *paths)
    git("commit", "-q", "-m", "Colab GPU run: models and evaluation artifacts")
    r = git("push", "-q", f"https://x-access-token:{{token}}@github.com/{REPO}.git", "HEAD:main")
    print("pushed to GitHub" if r.returncode == 0 else r.stderr.replace(token, "***"))
else:
    subprocess.run(["zip", "-qr", "claimsense_results.zip", *[p for p in paths if os.path.exists(p)]])
    print("No GH_TOKEN secret - results zipped to claimsense_results.zip (Files panel).")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("ClaimSense_End_to_End.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, "cells:", len(cells))
