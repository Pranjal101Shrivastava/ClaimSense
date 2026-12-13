"""ClaimSense demo: an adjuster's triage assistant for auto own-damage claims.

Scenario: a claims adjuster at the (fictional) insurer Cobalt Ridge Mutual receives a first notice of
loss with a photo, the customer's description and the claim form. ClaimSense runs the multi-agent
workflow and returns a cited, self-checked recommendation that the adjuster confirms or overrides.
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from claimsense.config import FIGURES, METRICS, MODELS, SAMPLES  # noqa: E402
from claimsense.fraud.features import DEFAULT_CLAIM, ORDINAL  # noqa: E402

st.set_page_config(page_title="ClaimSense - claim triage assistant", page_icon="🚗", layout="wide")

PRESETS = {
    "Front breakage, clean claim (expect fast track)": (
        "front_breakage.jpg", "A shopping trolley rolled into my car and cracked the front headlight.", {}),
    "Rear crushed, high estimate (expect standard review)": (
        "rear_crushed.jpg", "I was rear-ended at a junction; the boot is crumpled.", {}),
    "Liability-only policy (expect not covered)": (
        "front_breakage.jpg", "I clipped a bollard and broke the front grille.",
        {"BasePolicy": "Liability", "PolicyType": "Sedan - Liability"}),
    "Photo contradicts story (expect SIU referral)": (
        "front_crushed.jpg", "Someone drove into the back of my car; the rear bumper and boot are smashed.", {}),
    "Several fraud indicators (expect SIU referral)": (
        "rear_breakage.jpg", "I reversed into a wall and broke the rear lights.",
        {"Fault": "Policy Holder", "PoliceReportFiled": "No", "WitnessPresent": "No", "Days_Policy_Accident": "1 to 7",
         "AddressChange_Claim": "under 6 months", "PastNumberOfClaims": "2 to 4", "MonthClaimed": "May"}),
    "No visible damage (expect standard review)": (
        "rear_normal.jpg", "Something hit my car overnight, I can't see much but want it checked.", {}),
}
ROUTE_STYLE = {"FAST_TRACK": ("✅", "green"), "STANDARD_REVIEW": ("📝", "orange"),
               "SIU_REFERRAL": ("🔎", "red"), "NOT_COVERED": ("⛔", "gray")}


def load_json(name):
    p = METRICS / name
    return json.loads(p.read_text()) if p.exists() else None


def fig(name, caption=None):
    p = FIGURES / f"{name}.png"
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)
    else:
        st.caption(f"({name} not generated yet - run the pipeline or the Colab notebook)")


models_ready = (MODELS / "damage_classifier.pt").exists() and (MODELS / "fraud_model.joblib").exists()

with st.sidebar:
    st.title("🚗 ClaimSense")
    st.caption("Multimodal, multi-agent claim triage with RAG and automatic evaluation")
    key = st.text_input("Gemini API key (optional)", type="password",
                        help="Free key from Google AI Studio. Used only for this browser session, never stored. "
                             "Without a key the agents use rule-based fallbacks.")
    if key:
        os.environ["GEMINI_API_KEY"] = key
        os.environ.pop("CLAIMSENSE_OFFLINE", None)
    live = bool(os.environ.get("GEMINI_API_KEY")) and os.environ.get("CLAIMSENSE_OFFLINE") != "1"
    st.markdown(f"**Agent mode:** {'🟢 live Gemini' if live else '⚪ offline (rule-based fallbacks)'}")
    st.divider()
    st.caption("All data is public or synthetic. Cobalt Ridge Mutual is a fictional insurer. "
               "Recommendations are decision support for a human adjuster, never final decisions.")

tab_triage, tab_metrics, tab_agents, tab_monitor, tab_how = st.tabs(
    ["Triage a claim", "Model metrics", "Agent evaluation", "Monitoring", "How it works"])

with tab_triage:
    if not models_ready:
        st.warning("Trained models not found in models/. Run the Colab notebook or `python -m claimsense.pipeline`.")
    c1, c2 = st.columns([1, 1.3])
    with c1:
        preset = st.selectbox("Example claim", list(PRESETS) + ["Upload my own photo"])
        if preset == "Upload my own photo":
            up = st.file_uploader("Damage photo", type=["jpg", "jpeg", "png"])
            image = Image.open(up).convert("RGB") if up else None
            desc_default, overrides = "", {}
        else:
            fname, desc_default, overrides = PRESETS[preset]
            image = Image.open(SAMPLES / fname).convert("RGB") if (SAMPLES / fname).exists() else None
        if image is not None:
            st.image(image, caption="claim photo", use_container_width=True)
        description = st.text_area("Customer's description", desc_default, height=90)
    with c2:
        claim = {**DEFAULT_CLAIM, **overrides}
        with st.expander("Claim form", expanded=False):
            cols = st.columns(2)
            claim["BasePolicy"] = cols[0].selectbox("Base policy", ["Collision", "All Perils", "Liability"],
                                                    index=["Collision", "All Perils", "Liability"].index(claim["BasePolicy"]))
            claim["Fault"] = cols[1].selectbox("Fault", ["Third Party", "Policy Holder"],
                                               index=["Third Party", "Policy Holder"].index(claim["Fault"]))
            claim["VehiclePrice"] = cols[0].selectbox("Vehicle price", ORDINAL["VehiclePrice"],
                                                      index=ORDINAL["VehiclePrice"].index(claim["VehiclePrice"]))
            claim["VehicleCategory"] = cols[1].selectbox("Vehicle category", ["Sedan", "Sport", "Utility"],
                                                         index=["Sedan", "Sport", "Utility"].index(claim["VehicleCategory"]))
            claim["Deductible"] = cols[0].selectbox("Deductible", [300, 400, 500, 700],
                                                    index=[300, 400, 500, 700].index(claim["Deductible"]))
            for col, field in zip([cols[1], cols[0], cols[1], cols[0]],
                                  ["Days_Policy_Accident", "PastNumberOfClaims", "AddressChange_Claim",
                                   "NumberOfSuppliments"]):
                claim[field] = col.selectbox(field, ORDINAL[field], index=ORDINAL[field].index(claim[field]))
            claim["PoliceReportFiled"] = cols[1].selectbox("Police report", ["Yes", "No"],
                                                           index=["Yes", "No"].index(claim["PoliceReportFiled"]))
            claim["WitnessPresent"] = cols[0].selectbox("Witness", ["Yes", "No"],
                                                        index=["Yes", "No"].index(claim["WitnessPresent"]))
            months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            claim["Month"] = cols[1].selectbox("Accident month", months, index=months.index(claim["Month"]))
            claim["MonthClaimed"] = cols[0].selectbox("Claim month", months, index=months.index(claim["MonthClaimed"]))
        claim["PolicyType"] = f"{claim['VehicleCategory']} - {claim['BasePolicy']}"
        run = st.button("Run ClaimSense", type="primary", disabled=not (models_ready and image is not None))

    if run:
        from claimsense.agents.graph import damage_model, run_claim
        from claimsense.agents.llm import LLM

        with st.spinner("Agents working: intake → damage → fraud → policy → router → adjuster → judge"):
            state = run_claim(image, description, claim, LLM())
        rt = state["routing"]
        icon, color = ROUTE_STYLE[rt["route"]]
        st.markdown(f"## {icon} :{color}[{rt['route'].replace('_', ' ')}]")
        st.caption(f"SOP rule: {rt['rule']} · cites {', '.join(rt['citations'])}")

        d, f, p, dec, j = state["damage"], state["fraud"], state["policy"], state["decision"], state["judge"]
        a, b, c = st.columns(3)
        with a:
            st.subheader("📷 Damage")
            st.metric("Prediction", d["pretty"], f"confidence {d['confidence']:.0%}")
            st.write(f"Estimate **${d['estimate']['estimate']:,.0f}** "
                     f"(range ${d['estimate']['low']:,.0f}-${d['estimate']['high']:,.0f})")
            if d["mismatch"]:
                st.error(d["mismatch"])
            dm = damage_model()
            base, cam = dm.display_image(image), dm.gradcam(image)
            import matplotlib.cm as cm

            overlay = np.clip(0.55 * base + 0.45 * cm.jet(cam)[..., :3], 0, 1)
            st.image(overlay, caption="Grad-CAM: regions behind the prediction", use_container_width=True)
        with b:
            st.subheader("🛡️ Fraud risk")
            st.metric("Calibrated probability", f"{f['probability']:.1%}", f"{f['flag']} (threshold {f['threshold']:.1%})",
                      delta_color="inverse" if f["flag"] == "REFER" else "normal")
            st.dataframe(pd.DataFrame(f["top_factors"])[["readable", "value", "direction", "shap"]],
                         hide_index=True, use_container_width=True)
            st.write("**Red flags:** " + (", ".join(x["description"] for x in f["red_flags"]) or "none"))
            st.caption(f"Isolation Forest anomaly score {f['anomaly_score']:.3f}")
        with c:
            st.subheader("📜 Coverage")
            st.write(("✅ covered" if p.get("covered") else "⛔ not covered") + f" - {p.get('reasoning', '')}")
            st.caption("Citations: " + ", ".join(p.get("citations", [])))
            st.caption("Retrieved: " + ", ".join(p["retrieved"]))

        st.subheader("🧑‍💼 Recommendation for the adjuster")
        for r in dec.get("rationale", []):
            st.markdown(f"- {r}")
        st.info("**Message to customer:** " + dec.get("customer_message", ""))
        st.write("**Next actions:** " + "; ".join(dec.get("next_actions", [])))
        if state.get("investigation"):
            with st.expander("SIU hand-off note"):
                st.json(state["investigation"])

        st.subheader("⚖️ Automatic evaluation (LLM-as-judge + checks)")
        jj = st.columns(6)
        for col, k in zip(jj, ["groundedness", "policy_compliance", "citation_quality", "completeness",
                               "customer_tone", "overall"]):
            col.metric(k.replace("_", " "), f"{j[k]:.1f}/5")
        st.write(" · ".join(("✅ " if v else "❌ ") + k.replace("_", " ") for k, v in j["checks"].items()))
        st.caption(f"Judge feedback: {j['feedback']} · revisions: {state.get('revisions', 0)}")
        t = state["telemetry"]
        st.caption(f"Telemetry: {t['mode']} · {t['latency_s']} s · {t['llm_calls']} LLM calls · {t['tokens']} tokens · "
                   f"models {', '.join(t['models']) or 'rule-based'} · trace "
                   + " → ".join(f"{x['node']} {x['seconds']}s" for x in state["trace"]))

with tab_metrics:
    v, fr, rg = load_json("vision_eval.json"), load_json("fraud_eval.json"), load_json("rag_eval.json")
    m = st.columns(5)
    if v:
        m[0].metric("Damage macro-F1 (test)", f"{v['test_macro_f1']:.3f}")
        m[1].metric("Front/rear accuracy", f"{v['location_accuracy']:.3f}")
    if fr:
        m[2].metric("Fraud PR-AUC (test)", f"{fr['test_pr_auc']:.3f}", f"no-skill {fr['prevalence']:.3f}")
        m[3].metric("Fraud recall @ threshold", f"{fr['recall_at_threshold']:.1%}")
    if rg:
        m[4].metric("Hybrid Recall@4", f"{rg['methods']['Hybrid (RRF)']['recall@4']:.2f}")
    st.markdown("### Damage classifier")
    c1, c2 = st.columns(2)
    with c1:
        fig("vision_backbone_ablation", "Linear-probe backbone screening")
        fig("vision_confusion_matrix", "Test confusion matrix")
        fig("vision_reliability", "Calibration")
    with c2:
        fig("vision_training_curves_main", "Fine-tuning curves")
        fig("vision_per_class", "Per-class metrics")
        fig("vision_gradcam", "Grad-CAM")
    st.markdown("### Fraud model")
    c1, c2 = st.columns(2)
    with c1:
        fig("fraud_model_comparison", "Model ladder")
        fig("fraud_roc_pr", "ROC and PR")
        fig("fraud_shap_beeswarm", "SHAP")
    with c2:
        fig("fraud_tuning_ablation", "Optuna and ablations")
        fig("fraud_cost_gains", "Business cost, gains, score distributions")
        fig("fraud_fairness", "Fairness audit")
    st.markdown("### Retrieval")
    fig("rag_retrieval_eval")

with tab_agents:
    for mode in ("live", "offline"):
        s = load_json(f"agent_eval_{mode}.json")
        if not s:
            continue
        st.markdown(f"### {mode.title()} run ({', '.join(s['models'])}, {s['n_scenarios']} scenarios)")
        m = st.columns(5)
        m[0].metric("Route accuracy", f"{s['route_accuracy']:.0%}")
        m[1].metric("Judge mean", f"{s['judge_overall_mean']:.2f}/5")
        m[2].metric("Judge pass rate", f"{s['judge_pass_rate']:.0%}")
        m[3].metric("Latency / claim", f"{s['latency_s_mean']:.1f}s")
        m[4].metric("LLM calls / claim", f"{s['llm_calls_mean']:.1f}")
        fig(f"agent_eval_{mode}_summary")
        c1, c2 = st.columns([1, 1.4])
        with c1:
            fig(f"agent_eval_{mode}_route_confusion")
        with c2:
            csv = METRICS / f"agent_eval_{mode}.csv"
            if csv.exists():
                st.dataframe(pd.read_csv(csv)[["id", "expected", "predicted", "correct", "cnn_label",
                                               "judge_overall", "latency_s"]], hide_index=True)

with tab_monitor:
    dr = load_json("drift_report.json")
    fig("monitoring_drift", "Population stability index and score drift")
    if dr:
        st.dataframe(pd.DataFrame([{k: b[k] for k in ("batch", "n_alert", "n_warn", "prediction_psi",
                                                      "referral_rate_ref", "referral_rate_cur", "retrain_triggered")}
                                   for b in dr["batches"]]), hide_index=True)
    g = load_json("gate.json")
    if g:
        st.markdown("### Promotion gate")
        st.json(g)

with tab_how:
    fig("architecture", "Workflow")
    st.markdown("""
**Agents.** *Intake* (Gemini, multimodal) reads the photo and story · *Damage* runs the fine-tuned CNN and the
repair-cost guide · *Fraud* combines a calibrated LightGBM model, an Isolation Forest score, SHAP reasons and
rule-based indicators · *Policy* retrieves clauses with hybrid BM25 + MiniLM search and lets Gemini decide coverage
with citations · *Router* applies the triage SOP in code · *Investigator* drafts an SIU plan · *Adjuster* writes the
recommendation · *Judge* scores it and triggers one revision if needed.

**Why this split?** Learned models are measured with standard metrics; rules and money are computed by tested code;
LLMs handle language, images and explanations and are graded automatically on every claim.
""")
