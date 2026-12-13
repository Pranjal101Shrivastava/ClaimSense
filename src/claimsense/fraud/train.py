"""Fraud model: baseline ladder -> Optuna-tuned LightGBM -> ablations -> isotonic calibration -> cost threshold.

Why PR-AUC: only ~6% of claims are fraud, so ROC-AUC looks good even for weak models; precision-recall
measures what the SIU team experiences (how many referrals are real fraud) at each recall level.
Why class weighting instead of SMOTE: most features are categorical, where synthetic interpolated rows
are meaningless; re-weighting keeps real rows and the exponent p lets Optuna choose how much to re-weight.
"""
from __future__ import annotations

import argparse

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from claimsense.config import DATA_PROCESSED, METRICS, MODELS, params, quick_mode, seed_everything, write_json
from claimsense.fraud.anomaly import AnomalyScorer
from claimsense.fraud.features import align_categories, build_features, feature_names, fit_categories, one_hot
from claimsense.viz import plots


def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED / f"claims_{name}.parquet")


def prepare(target: str):
    tr, va, te = (load_split(s) for s in ("train", "val", "test"))
    Xtr = build_features(tr)
    cats = fit_categories(Xtr)
    out = {}
    for name, df in (("train", tr), ("val", va), ("test", te)):
        out[name] = (align_categories(build_features(df), cats), df[target].to_numpy())
    return out, cats


def lgbm(params_: dict, pos_weight: float, seed: int):
    return lgb.LGBMClassifier(objective="binary", scale_pos_weight=pos_weight, random_state=seed, verbose=-1,
                              n_jobs=-1, **params_)


def cv_pr_auc(make, X, y, folds, seed, fit_transform=None) -> tuple[float, float]:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = []
    for tr, va in skf.split(X, y):
        Xa, Xb = X.iloc[tr], X.iloc[va]
        if fit_transform is not None:  # e.g. an anomaly score must be fit on the training fold only
            Xa, Xb = fit_transform(Xa, Xb)
        m = make()
        m.fit(Xa, y[tr])
        scores.append(average_precision_score(y[va], m.predict_proba(Xb)[:, 1]))
    return float(np.mean(scores)), float(np.std(scores))


def with_anomaly(contamination, seed):
    def f(Xa, Xb):
        a = AnomalyScorer(contamination, seed).fit(Xa)
        return Xa.assign(anomaly_score=a.score(Xa)), Xb.assign(anomaly_score=a.score(Xb))
    return f


def cost_threshold(y, p, c_fn, c_fp) -> tuple[float, float]:
    grid = np.unique(np.concatenate([np.linspace(0.005, 0.6, 240), p]))
    costs = [c_fn * ((p < t) & (y == 1)).sum() + c_fp * ((p >= t) & (y == 0)).sum() for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def train(n_trials: int | None = None, save: bool = True, tag: str = "") -> dict:
    P = params()
    fp, seed = P["fraud"], P["seed"]
    seed_everything(seed)
    folds = 3 if quick_mode() else fp["cv_folds"]
    n_trials = n_trials if n_trials is not None else (3 if quick_mode() else fp["optuna_trials"])
    data, cats = prepare(fp["target"])
    Xtr_all, ytr = data["train"]
    cols = feature_names()
    X = Xtr_all[cols]
    ratio = (ytr == 0).sum() / (ytr == 1).sum()
    Xoh = one_hot(X)

    # ---------- 1. model ladder (5-fold CV PR-AUC on train) ----------
    ladder = []
    prior = float(ytr.mean())
    ladder.append({"model": "Prior (no skill)", "cv_pr_auc": prior, "cv_pr_auc_std": 0.0})
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    if_scores = []
    for a, b in skf.split(X, ytr):
        s = AnomalyScorer(fp["isolation_forest_contamination"], seed).fit(X.iloc[a]).score(X.iloc[b])
        if_scores.append(average_precision_score(ytr[b], s))
    ladder.append({"model": "Isolation Forest (unsupervised)", "cv_pr_auc": float(np.mean(if_scores)),
                   "cv_pr_auc_std": float(np.std(if_scores))})
    candidates = {
        "Logistic regression": (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                      LogisticRegression(class_weight="balanced", max_iter=3000, C=0.3)),
                                Xoh),
        "Random forest": (lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=100 if quick_mode() else 500, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1)), Xoh),
        "XGBoost": (lambda: XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.9,
                                          colsample_bytree=0.8, scale_pos_weight=ratio, enable_categorical=True,
                                          tree_method="hist", random_state=seed, n_jobs=-1, eval_metric="aucpr"), X),
        "LightGBM (default)": (lambda: lgbm({"n_estimators": 400, "learning_rate": 0.05}, ratio, seed), X),
    }
    for name, (make, data_) in candidates.items():
        m, s = cv_pr_auc(make, data_, ytr, folds, seed)
        ladder.append({"model": name, "cv_pr_auc": m, "cv_pr_auc_std": s})
        print(f"{name:32s} CV PR-AUC {m:.4f} +/- {s:.4f}", flush=True)

    # ---------- 2. Optuna TPE search over LightGBM ----------
    def space(trial):
        hp = {"learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
              "num_leaves": trial.suggest_int("num_leaves", 8, 96, log=True),
              "min_child_samples": trial.suggest_int("min_child_samples", 5, 120, log=True),
              "subsample": trial.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
              "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
              "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
              "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
              "n_estimators": trial.suggest_int("n_estimators", 100, 1500, step=100)}
        power = trial.suggest_float("pos_weight_power", 0.0, 1.0)
        return hp, power

    def objective(trial):
        hp, power = space(trial)
        return cv_pr_auc(lambda: lgbm(hp, ratio ** power, seed), X, ytr, folds, seed)[0]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_hp, power = space(optuna.trial.FixedTrial(study.best_params))
    ladder.append({"model": "LightGBM (Optuna-tuned)", "cv_pr_auc": float(study.best_value), "cv_pr_auc_std": None})
    print("tuned LightGBM CV PR-AUC", round(study.best_value, 4), study.best_params, flush=True)

    # ---------- 3. ablations on the tuned configuration ----------
    tuned = lambda w=ratio ** power: lgbm(best_hp, w, seed)  # noqa: E731
    eng_off = feature_names(engineered=False)
    ablation = [
        {"variant": "tuned (final features)", "cv_pr_auc": float(study.best_value)},
        {"variant": "+ anomaly score feature", "cv_pr_auc": cv_pr_auc(
            tuned, X, ytr, folds, seed, with_anomaly(fp["isolation_forest_contamination"], seed))[0]},
        {"variant": "- engineered features", "cv_pr_auc": cv_pr_auc(tuned, Xtr_all[eng_off], ytr, folds, seed)[0]},
        {"variant": "- class weighting", "cv_pr_auc": cv_pr_auc(lambda: tuned(1.0), X, ytr, folds, seed)[0]},
    ]
    for r in ablation:
        print(f"ablation {r['variant']:28s} {r['cv_pr_auc']:.4f}")

    # ---------- 4. final fit, calibration and operating threshold ----------
    anomaly = AnomalyScorer(fp["isolation_forest_contamination"], seed).fit(X)
    use_anom = bool(fp["use_anomaly_feature"])
    final_cols = cols + (["anomaly_score"] if use_anom else [])

    def frame(Xs):
        Xs = Xs[cols]
        return Xs.assign(anomaly_score=anomaly.score(Xs))[final_cols] if use_anom else Xs

    model = tuned()
    model.fit(frame(X), ytr)
    Xva, yva = data["val"]
    p_val_raw = model.predict_proba(frame(Xva))[:, 1]
    calib = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_val_raw, yva)
    p_val = calib.predict(p_val_raw)
    thr, val_cost = cost_threshold(yva, p_val, fp["cost_false_negative"], fp["cost_false_positive"])
    print(f"cost-optimal threshold {thr:.4f} (val expected cost ${val_cost:,.0f})")

    bundle = {"model": model, "calibrator": calib, "threshold": thr, "categories": cats, "cols": final_cols,
              "base_cols": cols, "anomaly": anomaly, "use_anomaly_feature": use_anom,
              "best_params": study.best_params, "pos_weight": float(ratio ** power)}
    out = {"comparison": ladder, "ablation": ablation, "best_params": study.best_params,
           "cv_best_pr_auc": float(study.best_value), "threshold": thr, "val_expected_cost": val_cost,
           "val_pr_auc_calibrated": float(average_precision_score(yva, p_val)), "n_trials": n_trials,
           "features": final_cols}

    # ---------- figures ----------
    fig, ax = plt.subplots(figsize=(9, 4))
    names = [r["model"] for r in ladder]
    vals = [r["cv_pr_auc"] for r in ladder]
    errs = [r["cv_pr_auc_std"] or 0 for r in ladder]
    ax.barh(names, vals, xerr=errs, color=[plots.PALETTE[5]] * 2 + [plots.PALETTE[0]] * (len(names) - 3)
            + [plots.PALETTE[2]])
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set(xlabel=f"{folds}-fold CV PR-AUC (train split)", title="Fraud model ladder")
    plots.save(fig, f"fraud_model_comparison{tag}")

    trials = study.trials_dataframe()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(trials["number"], trials["value"], "o", alpha=0.5, color=plots.PALETTE[0], label="trial")
    axes[0].plot(trials["number"], trials["value"].cummax(), "-", color=plots.PALETTE[1], label="best so far")
    axes[0].set(title="Optuna TPE search", xlabel="trial", ylabel="CV PR-AUC")
    axes[0].legend()
    axes[1].barh([r["variant"] for r in ablation], [r["cv_pr_auc"] for r in ablation], color=plots.PALETTE[2])
    lo = min(r["cv_pr_auc"] for r in ablation)
    axes[1].set_xlim(lo * 0.9, max(r["cv_pr_auc"] for r in ablation) * 1.03)
    axes[1].set(title="Ablations (tuned LightGBM)", xlabel="CV PR-AUC")
    plots.save(fig, f"fraud_tuning_ablation{tag}")

    mlflow.set_experiment("claimsense-fraud")
    with mlflow.start_run(run_name=f"lightgbm-tuned{tag}"):
        mlflow.log_params({**study.best_params, "threshold": thr, "use_anomaly_feature": use_anom})
        mlflow.log_metrics({"cv_pr_auc": study.best_value, "val_pr_auc_calibrated": out["val_pr_auc_calibrated"],
                            "val_expected_cost": val_cost})
        for r in ladder:
            mlflow.log_metric("ladder_" + "".join(ch for ch in r["model"] if ch.isalnum()), r["cv_pr_auc"])
    if save:
        joblib.dump(bundle, MODELS / f"fraud_model{tag}.joblib", compress=3)
    write_json(METRICS / f"fraud_train{tag}.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=None)
    a = ap.parse_args()
    train(n_trials=a.trials)


if __name__ == "__main__":
    main()
