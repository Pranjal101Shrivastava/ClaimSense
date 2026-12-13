"""Test-split evaluation of the fraud model: discrimination, calibration, business cost, explanations."""
from __future__ import annotations

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from claimsense.config import DATA_PROCESSED, METRICS, params, write_json
from claimsense.fraud.scorer import READABLE, FraudScorer
from claimsense.viz import plots


def main():
    fp = params()["fraud"]
    sc = FraudScorer()
    test = pd.read_parquet(DATA_PROCESSED / "claims_test.parquet")
    y = test[fp["target"]].to_numpy()
    Xm, anom = sc._frames(test)
    raw = sc.model.predict_proba(Xm)[:, 1]
    cal = sc.calibrator.predict(raw)
    t = sc.threshold
    yhat = (cal >= t).astype(int)
    c_fn, c_fp = fp["cost_false_negative"], fp["cost_false_positive"]

    def cost(pred):
        return int(c_fn * ((pred == 0) & (y == 1)).sum() + c_fp * ((pred == 1) & (y == 0)).sum())

    costs = {"investigate none": cost(np.zeros_like(y)), "investigate all": cost(np.ones_like(y)),
             "ClaimSense @ 0.5": cost((cal >= 0.5).astype(int)), "ClaimSense @ cost-optimal": cost(yhat)}
    conf_raw, conf_cal = np.where(raw >= 0.5, raw, 1 - raw), np.where(cal >= 0.5, cal, 1 - cal)
    ece_raw = plots.expected_calibration_error(conf_raw, (raw >= 0.5) == y)
    ece_cal = plots.expected_calibration_error(conf_cal, (cal >= 0.5) == y)
    tn, fp_, fn, tp = confusion_matrix(y, yhat).ravel()

    out = {
        "n_test": int(len(y)), "n_fraud": int(y.sum()), "prevalence": float(y.mean()),
        "test_pr_auc": float(average_precision_score(y, cal)), "test_roc_auc": float(roc_auc_score(y, cal)),
        "test_pr_auc_raw": float(average_precision_score(y, raw)),
        "isolation_forest_pr_auc": float(average_precision_score(y, anom)),
        "isolation_forest_roc_auc": float(roc_auc_score(y, anom)),
        "threshold": float(t), "recall_at_threshold": float(recall_score(y, yhat)),
        "precision_at_threshold": float(precision_score(y, yhat, zero_division=0)),
        "f1_at_threshold": float(f1_score(y, yhat)), "referral_rate": float(yhat.mean()),
        "confusion": {"tn": int(tn), "fp": int(fp_), "fn": int(fn), "tp": int(tp)},
        "brier_raw": float(brier_score_loss(y, raw)), "brier_calibrated": float(brier_score_loss(y, cal)),
        "ece_raw": ece_raw, "ece_calibrated": ece_cal,
        "ks_statistic": float(ks_2samp(cal[y == 1], cal[y == 0]).statistic),
        "expected_cost": costs,
        "savings_vs_investigate_none": costs["investigate none"] - costs["ClaimSense @ cost-optimal"],
        "gate_min_pr_auc": params()["gate"]["fraud_min_pr_auc"],
    }
    out["passes_gate"] = out["test_pr_auc"] >= out["gate_min_pr_auc"]

    plots.binary_curves(y, {"LightGBM (calibrated)": cal, "Isolation Forest only": anom}, "fraud_roc_pr")

    # calibration before/after isotonic
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, p, c in (("raw LightGBM", raw, plots.PALETTE[1]), ("isotonic-calibrated", cal, plots.PALETTE[0])):
        idx = np.clip(np.digitize(p, np.unique(np.quantile(p, np.linspace(0, 1, 11)))[1:-1]), 0, 9)
        keep = [b for b in range(10) if (idx == b).any()]  # isotonic outputs have ties, so some deciles merge
        ax.plot([p[idx == b].mean() for b in keep], [y[idx == b].mean() for b in keep], "o-", color=c, label=label)
    lim = max(raw.max(), 0.5)
    ax.plot([0, lim], [0, lim], "--", color="grey", lw=1)
    ax.set(xlabel="predicted fraud probability (decile mean)", ylabel="observed fraud rate",
           title=f"Calibration (ECE {ece_raw:.3f} -> {ece_cal:.3f})")
    ax.legend()
    plots.save(fig, "fraud_calibration")

    # cost vs threshold, gains curve, score distributions
    grid = np.linspace(0.005, 0.6, 120)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].plot(grid, [cost((cal >= g).astype(int)) / 1000 for g in grid], color=plots.PALETTE[0])
    axes[0].axvline(t, ls="--", color=plots.PALETTE[1], label=f"chosen threshold {t:.3f}")
    axes[0].axhline(costs["investigate none"] / 1000, ls=":", color="grey", label="pay everything")
    axes[0].set(title="Expected cost on test ($k)", xlabel="threshold", ylabel="$ thousands")
    axes[0].legend()
    order = np.argsort(-cal)
    frac = np.arange(1, len(y) + 1) / len(y)
    axes[1].plot(frac, np.cumsum(y[order]) / y.sum(), color=plots.PALETTE[0], label="model")
    axes[1].plot([0, 1], [0, 1], "--", color="grey", label="random")
    axes[1].axvline(out["referral_rate"], ls=":", color=plots.PALETTE[1], label="referral rate")
    axes[1].set(title="Cumulative gains", xlabel="share of claims reviewed", ylabel="share of fraud caught")
    axes[1].legend()
    axes[2].hist(cal[y == 0], bins=40, alpha=0.6, density=True, label="honest", color=plots.PALETTE[0])
    axes[2].hist(cal[y == 1], bins=40, alpha=0.6, density=True, label="fraud", color=plots.PALETTE[3])
    axes[2].axvline(t, ls="--", color="k", lw=1)
    axes[2].set(title=f"Score distributions (KS {out['ks_statistic']:.2f})", xlabel="calibrated probability")
    axes[2].legend()
    plots.save(fig, "fraud_cost_gains")

    names = ["honest", "fraud"]
    plots.confusion(y, yhat, [0, 1], names, "fraud_confusion_matrix", title=f"Test @ threshold {t:.3f}")

    # SHAP: global importance + beeswarm-style summary
    sv = sc.explain_frame(Xm)
    imp = pd.Series(np.abs(sv).mean(0), index=sc.cols).sort_values(ascending=True).tail(15)
    try:
        import shap

        Xnum = Xm.copy()
        for c in Xnum.columns:
            if isinstance(Xnum[c].dtype, pd.CategoricalDtype):
                Xnum[c] = Xnum[c].cat.codes.replace(-1, np.nan)
        shap.summary_plot(sv, Xnum.astype(float), feature_names=[READABLE.get(c, c) for c in sc.cols],
                          max_display=15, show=False, plot_size=(9, 6))
        plt.title("SHAP summary (test split)")
        plots.save(plt.gcf(), "fraud_shap_beeswarm")
    except Exception as e:  # noqa: BLE001 - the bar chart below is the fallback
        print("shap beeswarm skipped:", e)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh([READABLE.get(c, c) for c in imp.index], imp.values, color=plots.PALETTE[0])
    ax.set(title="Mean |SHAP| (log-odds), top 15", xlabel="mean absolute contribution")
    plots.save(fig, "fraud_shap_importance")
    out["top_features"] = list(imp.index[::-1][:10])

    write_json(METRICS / "fraud_eval.json", out)
    mlflow.set_experiment("claimsense-fraud")
    with mlflow.start_run(run_name="evaluate-test"):
        mlflow.log_metrics({k: v for k, v in out.items() if isinstance(v, float)})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()
           if k in ("test_pr_auc", "test_roc_auc", "recall_at_threshold", "precision_at_threshold", "referral_rate",
                    "expected_cost", "passes_gate")})


if __name__ == "__main__":
    main()
