"""Group fairness audit of the fraud model at its operating threshold.

We compare false-positive rates (honest customers wrongly referred to SIU) and recall across sex and
age bands, in the spirit of equality of opportunity (Hardt et al., 2016), and retrain without the
protected attributes ("fairness through unawareness") to measure what they contribute.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from claimsense.config import DATA_PROCESSED, METRICS, params, quick_mode, write_json
from claimsense.fraud.features import align_categories, build_features, feature_names, fit_categories
from claimsense.fraud.scorer import FraudScorer
from claimsense.fraud.train import lgbm
from claimsense.viz import plots

MAX_GAP_PP = 5.0  # governance limit (GOV-AI-2026 §3.2)


def age_band(age):
    return pd.cut(age, [0, 25, 40, 60, 120], labels=["<=25", "26-40", "41-60", "61+"])


def group_rates(df, y, yhat, col):
    rows = []
    for g, idx in df.groupby(col, observed=True).groups.items():
        m = df.index.isin(idx)
        neg, pos = (y[m] == 0), (y[m] == 1)
        rows.append({"group": str(g), "n": int(m.sum()), "fraud_rate": float(y[m].mean()),
                     "referral_rate": float(yhat[m].mean()),
                     "fpr": float(yhat[m][neg].mean()) if neg.any() else np.nan,
                     "recall": float(yhat[m][pos].mean()) if pos.any() else np.nan})
    return rows


def main():
    P = params()
    t = P["fraud"]["target"]
    sc = FraudScorer()
    test = pd.read_parquet(DATA_PROCESSED / "claims_test.parquet").reset_index(drop=True)
    y = test[t].to_numpy()
    p = sc.score_frame(test)
    yhat = (p >= sc.threshold).astype(int)
    test["age_band"] = age_band(test["Age"].fillna(test["Age"].median()))
    by_sex = group_rates(test, y, yhat, "Sex")
    by_age = [r for r in group_rates(test, y, yhat, "age_band") if r["n"] >= 30]
    gap = lambda rows: 100 * (np.nanmax([r["fpr"] for r in rows]) - np.nanmin([r["fpr"] for r in rows]))  # noqa: E731

    # unawareness ablation: same tuned hyper-parameters, protected attributes removed
    tr = pd.read_parquet(DATA_PROCESSED / "claims_train.parquet")
    Xtr = build_features(tr)
    cats = fit_categories(Xtr)
    cols = feature_names(protected=False)
    hp = {k: v for k, v in sc.model.get_params().items()
          if k in ("learning_rate", "num_leaves", "min_child_samples", "subsample", "subsample_freq",
                   "colsample_bytree", "reg_lambda", "min_split_gain", "n_estimators")}
    if quick_mode():
        hp["n_estimators"] = min(hp.get("n_estimators", 100), 100)
    m2 = lgbm(hp, sc.model.get_params()["scale_pos_weight"], P["seed"])
    m2.fit(align_categories(Xtr, cats)[cols], tr[t])
    p2 = m2.predict_proba(align_categories(build_features(test), cats)[cols])[:, 1]

    out = {"threshold": sc.threshold, "by_sex": by_sex, "by_age_band": by_age,
           "fpr_gap_sex_pp": float(gap(by_sex)), "fpr_gap_age_pp": float(gap(by_age)), "max_gap_pp": MAX_GAP_PP,
           "test_pr_auc_with_protected": float(average_precision_score(y, p)),
           "test_pr_auc_without_protected": float(average_precision_score(y, p2))}
    out["sex_within_limit"] = out["fpr_gap_sex_pp"] <= MAX_GAP_PP
    out["age_within_limit"] = out["fpr_gap_age_pp"] <= MAX_GAP_PP
    write_json(METRICS / "fairness.json", out)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, rows, title in ((axes[0], by_sex, "sex"), (axes[1], by_age, "age band")):
        x = np.arange(len(rows))
        ax.bar(x - 0.27, [r["fpr"] for r in rows], 0.27, label="false-positive rate", color=plots.PALETTE[3])
        ax.bar(x, [r["recall"] for r in rows], 0.27, label="recall", color=plots.PALETTE[2])
        ax.bar(x + 0.27, [r["fraud_rate"] for r in rows], 0.27, label="base fraud rate", color=plots.PALETTE[5])
        ax.set_xticks(x, [f"{r['group']}\n(n={r['n']})" for r in rows])
        ax.set_title(f"By {title}: FPR gap {gap(rows):.1f} pp")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    plots.save(fig, "fraud_fairness")
    print("FPR gap sex %.1f pp, age %.1f pp; PR-AUC with/without protected %.4f / %.4f" % (
        out["fpr_gap_sex_pp"], out["fpr_gap_age_pp"], out["test_pr_auc_with_protected"],
        out["test_pr_auc_without_protected"]))


if __name__ == "__main__":
    main()
