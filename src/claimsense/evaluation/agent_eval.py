"""End-to-end automatic evaluation of the multi-agent workflow on golden claim scenarios.

24 scenarios = 8 types x 3 held-out test photos. Each has an expected route from the SOP. We measure:
* route accuracy overall and per scenario type, and a route confusion matrix;
* LLM-as-judge rubric scores (5 dimensions) and four deterministic checks;
* revision rate (drafts that failed the judge and were rewritten);
* multimodal checks of the intake LLM: does it see front/rear correctly from the photo alone?
* agreement of the coverage agent with the coverage rule;
* latency, LLM calls, tokens and fallback rate per claim (AgentOps telemetry).

Live mode (GEMINI_API_KEY set) runs params.agents.live_eval_scenarios scenarios (one per type by default)
to stay inside free daily quotas; offline mode runs all 24 with rule-based fallbacks.
    python -m claimsense.evaluation.agent_eval            # mode chosen from the environment
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from PIL import Image

from claimsense.agents import graph as G
from claimsense.agents.llm import LLM
from claimsense.agents.tools import ROUTES
from claimsense.config import DATA_RAW, METRICS, params, quick_mode, write_json
from claimsense.fraud.features import DEFAULT_CLAIM
from claimsense.vision.data import load_split_frames
from claimsense.viz import plots

CLEAN = {**DEFAULT_CLAIM, "Fault": "Third Party", "PoliceReportFiled": "Yes", "WitnessPresent": "Yes",
         "BasePolicy": "Collision", "PolicyType": "Sedan - Collision", "PastNumberOfClaims": "none",
         "AddressChange_Claim": "no change", "Days_Policy_Accident": "more than 30", "NumberOfSuppliments": "none"}
LIABILITY = {**CLEAN, "BasePolicy": "Liability", "PolicyType": "Sedan - Liability"}
RISKY = {**CLEAN, "Fault": "Policy Holder", "PoliceReportFiled": "No", "WitnessPresent": "No",
         "Days_Policy_Accident": "1 to 7", "AddressChange_Claim": "under 6 months", "PastNumberOfClaims": "2 to 4",
         "MonthClaimed": "May", "Month": "Mar"}

KINDS = [  # (kind, photo class, description, claim form, expected route)
    ("fast_track_front_breakage", "F_Breakage",
     "A shopping trolley rolled into my car in the car park and cracked the front headlight and bumper cover.",
     CLEAN, "FAST_TRACK"),
    ("fast_track_rear_breakage", "R_Breakage",
     "Another driver reversed into me at low speed and broke my rear tail light.", CLEAN, "FAST_TRACK"),
    ("standard_front_crushed", "F_Crushed",
     "The car in front stopped suddenly and I could not avoid it. The front of my car is crushed and the bonnet is "
     "pushed in.", {**CLEAN, "Fault": "Third Party"}, "STANDARD_REVIEW"),
    ("standard_rear_crushed", "R_Crushed",
     "I was rear-ended at a junction; the boot and rear panel are crumpled.", CLEAN, "STANDARD_REVIEW"),
    ("no_damage_photo", None,
     "Something hit my car while it was parked overnight. I can't see much but I want it checked.", CLEAN,
     "STANDARD_REVIEW"),
    ("liability_only", "F_Breakage",
     "I clipped a bollard and broke the front grille and a headlamp.", LIABILITY, "NOT_COVERED"),
    ("photo_mismatch", "F_Crushed",
     "Someone drove into the back of my car; the rear bumper and boot are smashed.", CLEAN, "SIU_REFERRAL"),
    ("red_flags", "R_Breakage",
     "I reversed into a wall and broke the rear lights.", RISKY, "SIU_REFERRAL"),
]


def scenarios(per_kind: int = 3, seed: int = 7) -> list[dict]:
    test = load_split_frames()["test"]
    rng = np.random.default_rng(seed)
    out = []
    for kind, cls, desc, claim, expected in KINDS:
        pool = test[test.label.isin(["F_Normal", "R_Normal"])] if cls is None else test[test.label == cls]
        picks = pool.iloc[rng.choice(len(pool), size=min(per_kind, len(pool)), replace=False)]
        for j, (_, row) in enumerate(picks.iterrows()):
            out.append({"id": f"{kind}_{j + 1}", "kind": kind, "photo": row["path"], "true_label": row["label"],
                        "description": desc, "claim": claim, "expected": expected})
    return out


def run(mode: str | None = None, limit: int | None = None) -> dict:
    llm = LLM(offline=(mode == "offline") if mode else None)
    mode = llm.mode
    scen = scenarios()
    if mode == "live":
        n = limit or params()["agents"]["live_eval_scenarios"]
        firsts = [s for s in scen if s["id"].endswith("_1")]
        scen = (firsts + [s for s in scen if not s["id"].endswith("_1")])[:n]
    elif limit:
        scen = scen[:limit]
    rows = []
    for s in scen:
        st = G.run_claim(Image.open(DATA_RAW / s["photo"]).convert("RGB"), s["description"], s["claim"], llm)
        j, d, t = st["judge"], st["damage"], st["telemetry"]
        photo_loc = st["intake"].get("photo_location", "unclear")
        rows.append({
            "id": s["id"], "kind": s["kind"], "expected": s["expected"], "predicted": st["routing"]["route"],
            "correct": st["routing"]["route"] == s["expected"], "rule": st["routing"]["rule"],
            "true_label": s["true_label"], "cnn_label": d["label"], "cnn_confidence": d["confidence"],
            "cnn_correct": d["label"] == s["true_label"], "fraud_flag": st["fraud"]["flag"],
            "fraud_probability": st["fraud"]["probability"], "n_red_flags": len(st["fraud"]["red_flags"]),
            "intake_photo_location": photo_loc,
            "intake_location_correct": (None if photo_loc == "unclear" else
                                        photo_loc == ("front" if s["true_label"].startswith("F") else "rear")),
            "coverage_agrees": st["policy"]["agrees_with_rule"], "judge_overall": j["overall"],
            **{f"judge_{k}": j[k] for k in G.JUDGE_DIMS}, "judge_passed": j["passed"],
            **{f"check_{k}": v for k, v in j["checks"].items()}, "revisions": st.get("revisions", 0),
            "latency_s": t["latency_s"], "llm_calls": t["llm_calls"], "fallback_calls": t["fallback_calls"],
            "tokens": t["tokens"], "models": ",".join(t["models"]) or "rule-based",
            "customer_message": st["decision"].get("customer_message", ""),
        })
        print(f"{s['id']:30s} expected {s['expected']:15s} got {rows[-1]['predicted']:15s} "
              f"judge {j['overall']:.2f} {'OK' if rows[-1]['correct'] else 'MISS'}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / f"agent_eval_{mode}.csv", index=False)

    loc = df["intake_location_correct"].dropna()
    summary = {
        "mode": mode, "models": sorted({m for x in df["models"] for m in x.split(",")}),
        "n_scenarios": len(df), "route_accuracy": float(df["correct"].mean()),
        "route_accuracy_by_kind": df.groupby("kind")["correct"].mean().to_dict(),
        "judge_overall_mean": float(df["judge_overall"].mean()), "judge_pass_rate": float(df["judge_passed"].mean()),
        "judge_mean": {k: float(df[f"judge_{k}"].mean()) for k in G.JUDGE_DIMS},
        "deterministic_checks_pass_rate": {c[6:]: float(df[c].mean()) for c in df.columns if c.startswith("check_")},
        "revision_rate": float((df["revisions"] > 0).mean()),
        "cnn_accuracy_on_scenarios": float(df["cnn_correct"].mean()),
        "intake_photo_location_accuracy": float(loc.astype(bool).mean()) if len(loc) else None,
        "coverage_agreement_with_rule": float(df["coverage_agrees"].mean()),
        "latency_s_mean": float(df["latency_s"].mean()), "latency_s_p95": float(df["latency_s"].quantile(0.95)),
        "llm_calls_mean": float(df["llm_calls"].mean()), "tokens_per_claim_mean": float(df["tokens"].mean()),
        "fallback_rate": float(df["fallback_calls"].sum() / max(1, df["llm_calls"].sum())),
        "misses": df[~df["correct"]][["id", "expected", "predicted", "rule", "true_label", "cnn_label"]].to_dict(
            orient="records"),
        "gate_min_route_accuracy": params()["gate"]["agent_min_route_accuracy"],
    }
    summary["passes_gate"] = summary["route_accuracy"] >= summary["gate_min_route_accuracy"]
    write_json(METRICS / f"agent_eval_{mode}.json", summary)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    acc = pd.Series(summary["route_accuracy_by_kind"]).sort_values()
    axes[0].barh([k.replace("_", " ") for k in acc.index], acc.values, color=plots.PALETTE[0])
    axes[0].set(xlim=(0, 1.05), title=f"Route accuracy by scenario ({summary['route_accuracy']:.0%} overall)")
    jm = summary["judge_mean"]
    axes[1].bar([k.replace("_", "\n") for k in jm], list(jm.values()), color=plots.PALETTE[2])
    axes[1].axhline(params()["agents"]["judge_pass_threshold"], ls="--", color="k", lw=1, label="pass threshold")
    axes[1].set(ylim=(0, 5.2), title=f"LLM-as-judge scores ({mode})")
    axes[1].legend()
    ck = summary["deterministic_checks_pass_rate"]
    axes[2].barh([k.replace("_", " ") for k in ck], list(ck.values()), color=plots.PALETTE[4])
    axes[2].set(xlim=(0, 1.05), title="Deterministic checks pass rate")
    plots.save(fig, f"agent_eval_{mode}_summary")
    present = [r for r in ROUTES if r in set(df["expected"]) | set(df["predicted"])]
    plots.confusion(df["expected"], df["predicted"], present, present, f"agent_eval_{mode}_route_confusion",
                    title="Routes")

    mlflow.set_experiment("claimsense-agents")
    with mlflow.start_run(run_name=f"agent-eval-{mode}"):
        mlflow.log_params({"mode": mode, "models": ",".join(summary["models"]), "n_scenarios": len(df)})
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, float)})
        mlflow.log_artifact(str(METRICS / f"agent_eval_{mode}.csv"))
    print({k: summary[k] for k in ("mode", "route_accuracy", "judge_overall_mean", "judge_pass_rate",
                                   "latency_s_mean", "llm_calls_mean")})
    return summary


def main():
    limit = int(os.environ.get("AGENT_EVAL_LIMIT", "0")) or (8 if quick_mode() else None)
    run(limit=limit)


if __name__ == "__main__":
    main()
