"""Shared, consistently styled figures. Every plot is saved to reports/figures as PNG."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from claimsense.config import FIGURES  # noqa: E402

PALETTE = ["#2a6fdb", "#e8703a", "#22a884", "#c4384b", "#7d5ba6", "#8c8c8c"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10, "axes.titleweight": "bold"})


def save(fig, name: str) -> str:
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def confusion(y_true, y_pred, labels, names, name, title="Confusion matrix") -> str:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mat, fmt, sub in ((axes[0], cm, "d", "counts"), (axes[1], norm, ".2f", "row-normalised (recall)")):
        ax.imshow(mat, cmap="Blues")
        ax.grid(False)
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = mat[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center",
                        color="white" if v > mat.max() * 0.6 else "black", fontsize=9)
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{title} - {sub}")
    return save(fig, name)


def roc_pr_multiclass(y_true, probs, names, name) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for k, n in enumerate(names):
        yk = (np.asarray(y_true) == k).astype(int)
        fpr, tpr, _ = roc_curve(yk, probs[:, k])
        prec, rec, _ = precision_recall_curve(yk, probs[:, k])
        c = PALETTE[k % len(PALETTE)]
        axes[0].plot(fpr, tpr, color=c, label=f"{n} (AUC {auc(fpr, tpr):.3f})")
        axes[1].plot(rec, prec, color=c, label=f"{n} (AP {average_precision_score(yk, probs[:, k]):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC, one-vs-rest")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall, one-vs-rest")
    for ax in axes:
        ax.legend(fontsize=8)
    return save(fig, name)


def expected_calibration_error(conf, correct, n_bins=15) -> float:
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability(conf, correct, name, title="Reliability diagram", n_bins=10) -> str:
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    mids, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            mids.append(conf[m].mean())
            accs.append(correct[m].mean())
            counts.append(m.sum())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect calibration")
    axes[0].plot(mids, accs, "o-", color=PALETTE[0], label="model")
    axes[0].set(xlabel="mean predicted confidence", ylabel="observed accuracy / frequency", title=title)
    axes[0].legend()
    axes[1].bar(range(len(counts)), counts, color=PALETTE[0])
    axes[1].set(xlabel="confidence bin", ylabel="count", title="Samples per bin")
    return save(fig, name)


def per_class_bars(report: dict, names, name, title="Per-class metrics") -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(names))
    for i, m in enumerate(["precision", "recall", "f1-score"]):
        ax.bar(x + (i - 1) * 0.27, [report[n][m] for n in names], 0.27, label=m, color=PALETTE[i])
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(ncol=3)
    return save(fig, name)


def training_curves(history: list[dict], name, title="Training curves") -> str:
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], "o-", label="train", color=PALETTE[0])
    axes[0].plot(ep, [h["val_loss"] for h in history], "o-", label="val", color=PALETTE[1])
    axes[0].set(title="Loss (label-smoothed CE)", xlabel="epoch")
    axes[1].plot(ep, [h["train_acc"] for h in history], "o-", label="train acc", color=PALETTE[0])
    axes[1].plot(ep, [h["val_acc"] for h in history], "o-", label="val acc", color=PALETTE[1])
    axes[1].plot(ep, [h["val_macro_f1"] for h in history], "s-", label="val macro-F1", color=PALETTE[2])
    axes[1].set(title="Accuracy / macro-F1", xlabel="epoch")
    axes[2].plot(ep, [h["lr_backbone"] for h in history], "o-", label="backbone", color=PALETTE[3])
    axes[2].plot(ep, [h["lr_head"] for h in history], "o-", label="head", color=PALETTE[4])
    axes[2].set(title="Learning rate (warm-up + cosine)", xlabel="epoch", yscale="log")
    for ax in axes:
        ax.legend()
    fig.suptitle(title)
    return save(fig, name)


def binary_curves(y, scores: dict, name) -> str:
    """ROC + PR for several binary scorers on the same labels."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    base = float(np.mean(y))
    for i, (label, s) in enumerate(scores.items()):
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        axes[0].plot(fpr, tpr, color=PALETTE[i], label=f"{label} (ROC-AUC {auc(fpr, tpr):.3f})")
        axes[1].plot(rec, prec, color=PALETTE[i], label=f"{label} (PR-AUC {average_precision_score(y, s):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[1].axhline(base, ls="--", color="grey", lw=1, label=f"no skill ({base:.3f})")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall")
    for ax in axes:
        ax.legend(fontsize=8)
    return save(fig, name)
