"""Production monitoring: population stability index (PSI) per feature, prediction drift and referral rate.

PSI = sum((cur - ref) * ln(cur / ref)) over bins. Rule of thumb: < 0.10 stable, 0.10-0.25 warn, > 0.25 alert.
Two batches are checked: the untouched test split (should be stable) and a simulated batch from a new
sales channel (should trigger the retraining rule in docs/mlops/08_monitoring_and_retraining.md).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from claimsense.config import DATA_PROCESSED, METRICS, params, write_json
from claimsense.fraud.features import NOMINAL, NUMERIC, ORDINAL, build_features
from claimsense.fraud.scorer import FraudScorer
from claimsense.viz import plots

WARN, ALERT = 0.10, 0.25


def psi(ref, cur, bins=10, categorical=False) -> float:
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    if categorical:
        levels = sorted(set(ref.astype(str)) | set(cur.astype(str)))
        r = ref.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
        c = cur.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return psi(ref, cur, categorical=True)
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def simulate_drift(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """A new online channel: more own-fault all-perils claims, later reporting, recent address changes."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    n = len(d)
    m = rng.random(n) < 0.35
    d.loc[m, "Fault"] = "Policy Holder"
    d.loc[m, "BasePolicy"] = "All Perils"
    d.loc[m, "PolicyType"] = "Sedan - All Perils"
    late = rng.random(n) < 0.30
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    d.loc[late, "MonthClaimed"] = [months[(months.index(x) + 2) % 12] for x in d.loc[late, "Month"]]
    addr = rng.random(n) < 0.15
    d.loc[addr, "AddressChange_Claim"] = "under 6 months"
    d.loc[rng.random(n) < 0.25, "AgentType"] = "Internal"
    return d


def check(ref: pd.DataFrame, cur: pd.DataFrame, sc: FraudScorer, name: str) -> dict:
    Fr, Fc = build_features(ref), build_features(cur)
    feats = {}
    for col in list(ORDINAL) + NUMERIC + ["claim_delay_weeks"]:
        feats[col] = psi(Fr[col], Fc[col])
    for col in NOMINAL:
        feats[col] = psi(Fr[col], Fc[col], categorical=True)
    pr, pc = sc.score_frame(ref), sc.score_frame(cur)
    pred_psi = psi(pr, pc)
    status = {k: ("alert" if v > ALERT else "warn" if v > WARN else "ok") for k, v in feats.items()}
    ref_rate, cur_rate = float((pr >= sc.threshold).mean()), float((pc >= sc.threshold).mean())
    retrain = pred_psi > ALERT or sum(s == "alert" for s in status.values()) >= 3 or abs(cur_rate - ref_rate) > 0.10
    return {"batch": name, "n": len(cur), "feature_psi": feats, "status": status,
            "n_warn": sum(s == "warn" for s in status.values()), "n_alert": sum(s == "alert" for s in status.values()),
            "prediction_psi": round(pred_psi, 4), "prediction_ks": float(ks_2samp(pr, pc).statistic),
            "referral_rate_ref": ref_rate, "referral_rate_cur": cur_rate, "retrain_triggered": bool(retrain),
            "_scores": (pr, pc)}


def main():
    sc = FraudScorer()
    ref = pd.read_parquet(DATA_PROCESSED / "claims_train.parquet")
    test = pd.read_parquet(DATA_PROCESSED / "claims_test.parquet")
    batches = [check(ref, test, sc, "test split (no drift expected)"),
               check(ref, simulate_drift(test, params()["seed"]), sc, "simulated new channel")]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, b in zip(axes[:2], batches):
        s = pd.Series(b["feature_psi"]).sort_values().tail(14)
        colors = [plots.PALETTE[3] if v > ALERT else plots.PALETTE[1] if v > WARN else plots.PALETTE[2] for v in s]
        ax.barh(s.index, s.values, color=colors)
        ax.axvline(WARN, ls="--", color=plots.PALETTE[1], lw=1)
        ax.axvline(ALERT, ls="--", color=plots.PALETTE[3], lw=1)
        ax.set(title=f"{b['batch']}\n{b['n_alert']} alerts, prediction PSI {b['prediction_psi']}", xlabel="PSI")
    pr, pc = batches[1]["_scores"]
    axes[2].hist(pr, bins=40, alpha=0.6, density=True, label="reference (train)", color=plots.PALETTE[0])
    axes[2].hist(pc, bins=40, alpha=0.6, density=True, label="simulated batch", color=plots.PALETTE[3])
    axes[2].axvline(sc.threshold, ls="--", color="k", lw=1)
    axes[2].set(title="Fraud-score drift", xlabel="calibrated probability")
    axes[2].legend()
    plots.save(fig, "monitoring_drift")

    for b in batches:
        b.pop("_scores")
    write_json(METRICS / "drift_report.json", {"warn": WARN, "alert": ALERT, "batches": batches})
    for b in batches:
        print(b["batch"], "| alerts", b["n_alert"], "| pred PSI", b["prediction_psi"], "| referral %.3f -> %.3f" % (
            b["referral_rate_ref"], b["referral_rate_cur"]), "| retrain", b["retrain_triggered"])


if __name__ == "__main__":
    main()
