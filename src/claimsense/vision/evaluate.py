"""Held-out test evaluation of the selected damage classifier, with every figure the report uses.

Outputs: confusion matrices, per-class bars, ROC/PR curves, reliability diagram + ECE, confidence
histogram and selective-prediction curve, t-SNE of embeddings, misclassified gallery, Grad-CAM gallery,
and vision_eval.json (also checked against the promotion gate). Also copies one test photo per class to
app/samples for the demo.
"""
from __future__ import annotations

import shutil

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, f1_score, roc_auc_score

from claimsense.config import DATA_RAW, METRICS, MODELS, SAMPLES, device, params, seed_everything, write_json
from claimsense.viz import plots
from claimsense.vision.data import CLASS_TO_IDX, CLASSES, PRETTY, load_split_frames
from claimsense.vision.model import DamagePredictor

SAMPLE_NAMES = {"F_Breakage": "front_breakage", "F_Crushed": "front_crushed", "F_Normal": "front_normal",
                "R_Breakage": "rear_breakage", "R_Crushed": "rear_crushed", "R_Normal": "rear_normal"}


@torch.no_grad()
def embed(pred: DamagePredictor, img):
    x = pred.tf(img.convert("RGB")).unsqueeze(0).to(pred.device)
    return pred.net.forward_head(pred.net.forward_features(x), pre_logits=True)[0].float().cpu().numpy()


def main():
    seed_everything()
    dev = str(device())
    pred = DamagePredictor(MODELS / "damage_classifier.pt", device=dev)
    test = load_split_frames()["test"].reset_index(drop=True)
    imgs = [Image.open(DATA_RAW / p).convert("RGB") for p in test["path"]]
    y = np.array([CLASS_TO_IDX[c] for c in test["label"]])
    P = np.stack([pred.probs(im, tta=True) for im in imgs])
    P0 = np.stack([pred.probs(im, tta=False) for im in imgs])
    yhat, conf = P.argmax(1), P.max(1)
    correct = yhat == y

    rep = classification_report(y, yhat, target_names=CLASSES, output_dict=True, zero_division=0)
    loc_true = np.array([c.startswith("F") for c in test["label"]])
    loc_pred = np.array([CLASSES[k].startswith("F") for k in yhat])
    typ = lambda arr: np.array([CLASSES[k].split("_")[1] for k in arr])  # noqa: E731
    damaged_true = np.array([not c.endswith("Normal") for c in test["label"]]).astype(int)
    p_damaged = P[:, [i for i, c in enumerate(CLASSES) if not c.endswith("Normal")]].sum(1)
    ece = plots.expected_calibration_error(conf, correct)

    thresholds = np.linspace(0.3, 0.95, 14)
    selective = [{"threshold": float(t), "coverage": float((conf >= t).mean()),
                  "accuracy": float(correct[conf >= t].mean()) if (conf >= t).any() else None} for t in thresholds]

    names = [PRETTY[c] for c in CLASSES]
    plots.confusion(y, yhat, list(range(6)), names, "vision_confusion_matrix", title="Test")
    plots.per_class_bars({PRETTY[c]: rep[c] for c in CLASSES}, names, "vision_per_class",
                         title="Damage classifier - per-class test metrics")
    plots.roc_pr_multiclass(y, P, names, "vision_roc_pr")
    plots.reliability(conf, correct, "vision_reliability", title=f"Reliability (ECE {ece:.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(conf[correct], bins=20, alpha=0.75, label="correct", color=plots.PALETTE[2])
    axes[0].hist(conf[~correct], bins=20, alpha=0.75, label="wrong", color=plots.PALETTE[3])
    axes[0].axvline(0.70, ls="--", color="k", lw=1, label="SOP confidence floor 0.70")
    axes[0].set(title="Confidence of correct vs wrong predictions", xlabel="max softmax probability")
    axes[0].legend()
    ok = [s for s in selective if s["accuracy"] is not None]
    axes[1].plot([s["threshold"] for s in ok], [s["accuracy"] for s in ok], "o-", label="accuracy (auto-handled)",
                 color=plots.PALETTE[0])
    axes[1].plot([s["threshold"] for s in ok], [s["coverage"] for s in ok], "s-", label="coverage",
                 color=plots.PALETTE[1])
    axes[1].set(title="Selective prediction", xlabel="confidence threshold")
    axes[1].legend()
    plots.save(fig, "vision_selective_prediction")

    E = np.stack([embed(pred, im) for im in imgs])
    Z = TSNE(n_components=2, perplexity=min(30, len(E) - 1), random_state=params()["seed"], init="pca").fit_transform(E)
    fig, ax = plt.subplots(figsize=(7, 6))
    for k, c in enumerate(CLASSES):
        m = y == k
        ax.scatter(Z[m, 0], Z[m, 1], s=14, color=plots.PALETTE[k], label=PRETTY[c], alpha=0.8)
    ax.scatter(Z[~correct, 0], Z[~correct, 1], s=40, facecolors="none", edgecolors="k", lw=0.8, label="misclassified")
    ax.set_title("t-SNE of test-image embeddings")
    ax.legend(fontsize=8)
    ax.grid(False)
    plots.save(fig, "vision_tsne")

    wrong = np.argsort(-(conf * (~correct)))[: min(12, int((~correct).sum()))]
    if len(wrong):
        cols = 6
        rows = int(np.ceil(len(wrong) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, i in zip(axes.flat, wrong):
            ax.imshow(imgs[i])
            ax.set_title(f"true {CLASSES[y[i]]}\npred {CLASSES[yhat[i]]} ({conf[i]:.2f})", fontsize=8, color="#c4384b")
        fig.suptitle("Most confident mistakes on the test split")
        plots.save(fig, "vision_misclassified")

    rng = np.random.default_rng(0)
    picks = [int(rng.choice(np.nonzero(y == k)[0])) for k in range(6) if (y == k).any()]
    picks += list(wrong[:2])
    fig, axes = plt.subplots(2, len(picks), figsize=(2.4 * len(picks), 5.2), squeeze=False)
    for j, i in enumerate(picks):
        base = pred.display_image(imgs[i])
        cam = pred.gradcam(imgs[i])
        axes[0, j].imshow(base)
        axes[1, j].imshow(base)
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        color = "black" if correct[i] else "#c4384b"
        axes[0, j].set_title(f"true {CLASSES[y[i]]}\npred {CLASSES[yhat[i]]}", fontsize=8, color=color)
        for r in (0, 1):
            axes[r, j].axis("off")
    fig.suptitle("Grad-CAM: regions that drove the prediction (red titles = mistakes)")
    plots.save(fig, "vision_gradcam")

    SAMPLES.mkdir(parents=True, exist_ok=True)
    for k, c in enumerate(CLASSES):
        idx = [i for i in np.nonzero((y == k) & correct)[0]] or list(np.nonzero(y == k)[0])
        if idx:
            shutil.copy(DATA_RAW / test.loc[idx[0], "path"], SAMPLES / f"{SAMPLE_NAMES[c]}.jpg")

    gate = params()["gate"]["vision_min_macro_f1"]
    out = {
        "backbone": pred.backbone, "n_test": int(len(y)),
        "test_macro_f1": float(f1_score(y, yhat, average="macro")),
        "test_macro_f1_no_tta": float(f1_score(y, P0.argmax(1), average="macro")),
        "test_accuracy": float(correct.mean()),
        "test_roc_auc_ovr_macro": float(roc_auc_score(y, P, multi_class="ovr", average="macro")),
        "location_accuracy": float((loc_true == loc_pred).mean()),
        "damage_type_accuracy": float((typ(y) == typ(yhat)).mean()),
        "damaged_vs_not_auc": float(roc_auc_score(damaged_true, p_damaged)),
        "ece": ece, "mean_confidence_correct": float(conf[correct].mean()),
        "mean_confidence_wrong": float(conf[~correct].mean()) if (~correct).any() else None,
        "auto_share_at_0_70": float((conf >= 0.7).mean()),
        "accuracy_at_0_70": float(correct[conf >= 0.7].mean()) if (conf >= 0.7).any() else None,
        "selective_prediction": selective,
        "per_class": {c: rep[c] for c in CLASSES},
        "gate_min_macro_f1": gate,
    }
    out["passes_gate"] = out["test_macro_f1"] >= gate
    write_json(METRICS / "vision_eval.json", out)
    mlflow.set_experiment("claimsense-vision")
    with mlflow.start_run(run_name="evaluate-test"):
        mlflow.log_metrics({k: v for k, v in out.items() if isinstance(v, float)})
    print({k: round(v, 4) for k, v in out.items() if isinstance(v, float)}, "passes gate:", out["passes_gate"])


if __name__ == "__main__":
    main()
