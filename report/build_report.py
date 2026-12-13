"""Fill the report template from reports/metrics/*.json and render HTML, PDF (headless Chrome) and DOCX (pandoc).
Also writes docs/mlops/results_snapshot.md and the results table in README.md, so no number is typed by hand.

    python report/build_report.py --team "A, B, C" --repo URL --app URL
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MET, FIG, REP = ROOT / "reports" / "metrics", ROOT / "reports" / "figures", ROOT / "report"


def load(name):
    p = MET / name
    return json.loads(p.read_text()) if p.exists() else {}


class NS(SimpleNamespace):
    def __getitem__(self, k):
        return getattr(self, k)


def ns(d):
    return NS(**d)


def architecture_figure():
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, t, s, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=c, ec=c))
        ax.text(x + w / 2, y + h * 0.64, t, ha="center", va="center", color="white", fontsize=11, weight="bold")
        ax.text(x + w / 2, y + h * 0.28, s, ha="center", va="center", color="white", fontsize=8)

    def arr(x1, y1, x2, y2, c="#5b6770"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color=c, lw=1.6))

    blue, navy, orange, green = "#2a6fdb", "#1b263b", "#e8703a", "#22a884"
    ax.text(0.05, 3.9, "photo + description + claim form", fontsize=9, color="#5b6770", va="center")
    steps = [("Intake", "Gemini multimodal"), ("Damage", "fine-tuned CNN\n+ cost tool"),
             ("Fraud", "LightGBM · IF\n· SHAP · rules"), ("Policy", "hybrid RAG\n+ Gemini"), ("SOP router", "deterministic")]
    for i, (t, s) in enumerate(steps):
        x = 0.1 + i * 2.05
        box(x, 2.0, 1.75, 1.15, t, s, navy if t == "SOP router" else blue)
        if i:
            arr(x - 0.28, 2.58, x, 2.58)
    arr(0.6, 3.7, 0.9, 3.15)
    box(10.6, 3.15, 2.1, 0.95, "Investigator", "SIU branch, RAG", orange)
    box(10.6, 1.65, 2.1, 0.95, "Adjuster", "Gemini draft", blue)
    box(10.6, 0.15, 2.1, 0.95, "Judge", "LLM-as-judge + checks", green)
    arr(9.95, 2.85, 10.6, 3.5)
    arr(9.95, 2.35, 10.6, 2.1)
    arr(11.65, 3.15, 11.65, 2.6)
    arr(11.65, 1.65, 11.65, 1.1)
    arr(10.6, 0.45, 9.6, 0.45, green)
    ax.text(9.5, 0.45, "score < 3.5 or failed check -> revise once", ha="right", va="center", fontsize=9, color=green)
    fig.savefig(FIG / "architecture.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def md_table(rows, header, caption=None):
    out = ([f"Table: {caption}", ""] if caption else [])
    out += ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def build(team: str, repo: str, app: str, render: bool = True):
    architecture_figure()
    V, FR, RAG, FA, DS = (load(n) for n in ("vision_eval.json", "fraud_eval.json", "rag_eval.json", "fairness.json",
                                            "data_summary.json"))
    ABL, FT, SEL, DR = (load(n) for n in ("vision_backbone_ablation.json", "fraud_train.json", "vision_selection.json",
                                          "drift_report.json"))
    AG_LIVE, AG_OFF = load("agent_eval_live.json"), load("agent_eval_offline.json")
    AG = AG_LIVE or AG_OFF
    NOAUG, MAIN = load("vision_train_no_aug.json"), load("vision_train_main.json")

    # ---- vision narrative ----
    best_lp = max(ABL, key=lambda r: r["val_macro_f1"])
    worst_lp = min(ABL, key=lambda r: r["val_macro_f1"])
    abl_text = (f"On validation, {best_lp['backbone'].split('.')[0]} gives the most transferable frozen features "
                f"(macro-F1 {best_lp['val_macro_f1']:.3f}) and {worst_lp['backbone'].split('.')[0]} the weakest "
                f"({worst_lp['val_macro_f1']:.3f}), so parameter count alone does not predict transfer quality.")
    abl_table = md_table([(r["backbone"], r["params_m"], r["feat_dim"], f"{r['val_macro_f1']:.3f}",
                           f"{r['test_macro_f1']:.3f}", r["ms_per_img"]) for r in ABL],
                         ["backbone", "params (M)", "feature dim", "val macro-F1", "test macro-F1", "ms / image"],
                         "Linear-probe backbone ablation (frozen features + logistic regression).")
    cands = SEL.get("candidates", {})
    ft_text = ("Fine-tuned candidates (best validation macro-F1): " + "; ".join(
        f"{c['backbone'].split('.')[0]} {c['best_val_macro_f1']:.3f} (best epoch {c['best_epoch']} of {c['epochs_run']})"
        for c in cands.values()) + f". We select **{SEL.get('selected_backbone', '').split('.')[0]}**.")
    for c in cands.values():
        lp = next((r for r in ABL if r["backbone"] == c["backbone"]), None)
        if lp:
            delta = c["best_val_macro_f1"] - lp["val_macro_f1"]
            ft_text += (f" Fine-tuning {'improves' if delta > 0 else 'does not improve'} "
                        f"{c['backbone'].split('.')[0]} over its linear probe ({delta:+.3f}).")
    if NOAUG and MAIN:
        ft_text += (f" **Augmentation ablation:** the same recipe without augmentation reaches validation macro-F1 "
                    f"{NOAUG['best_val_macro_f1']:.3f} versus {MAIN['best_val_macro_f1']:.3f} with augmentation.")
    pc = V.get("per_class", {})
    perclass = md_table([(k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1-score']:.3f}", int(v["support"]))
                         for k, v in pc.items()], ["class", "precision", "recall", "F1", "support"],
                        "Per-class test metrics of the damage classifier.")
    worst = min(pc, key=lambda k: pc[k]["f1-score"]) if pc else "n/a"
    conf_text = (f"Front-versus-rear errors are rare (location accuracy {V.get('location_accuracy', 0):.3f}); most "
                 f"mistakes are between damage types, and the weakest class is {worst} "
                 f"(F1 {pc.get(worst, {}).get('f1-score', 0):.3f}). Wrong predictions carry lower confidence "
                 f"({V.get('mean_confidence_wrong') or 0:.2f} vs {V.get('mean_confidence_correct', 0):.2f} for correct ones).")

    # ---- fraud narrative ----
    fraud_table = md_table([(r["model"], f"{r['cv_pr_auc']:.4f}", "" if r.get("cv_pr_auc_std") is None
                             else f"{r['cv_pr_auc_std']:.4f}") for r in FT["comparison"]], ["model", "CV PR-AUC", "std"],
                           f"Fraud model comparison, 5-fold CV PR-AUC on the training split (no-skill = {FR['prevalence']:.3f}).")
    abl = {r["variant"]: r["cv_pr_auc"] for r in FT["ablation"]}
    base = abl["tuned (final features)"]
    fraud_abl = "; ".join(f"{k} {v:.4f} ({v - base:+.4f})" for k, v in abl.items()) + ". " + (
        "Adding the Isolation Forest score as a feature does not help, so the final model excludes it and the score is "
        "shown to adjusters as an independent signal." if abl["+ anomaly score feature"] <= base else
        "The anomaly score adds a small gain in CV.")
    ec = FR["expected_cost"]
    save_pct = FR["savings_vs_investigate_none"] / ec["investigate none"]
    cost_text = (f"**${ec['ClaimSense @ cost-optimal']:,}** with ClaimSense, against ${ec['investigate none']:,} for "
                 f"paying every claim and ${ec['investigate all']:,} for investigating every claim; the default 0.5 "
                 f"threshold would cost ${ec['ClaimSense @ 0.5']:,}, which shows that the operating point matters as "
                 f"much as the model.")
    from claimsense.fraud.scorer import READABLE  # no torch import, only pandas/joblib

    top = ", ".join(READABLE.get(f, f) for f in FR.get("top_features", [])[:5])
    over = [n for n, g in (("sex", FA["fpr_gap_sex_pp"]), ("age band", FA["fpr_gap_age_pp"])) if g > FA["max_gap_pp"]]
    fair_text = ("Both gaps are within the limit." if not over else
                 f"The gap for {' and '.join(over)} exceeds the limit; under GOV-AI-2026 §3.2 this must be investigated "
                 "before production use (for example group-aware thresholds, or removing proxy features such as the "
                 "age-band field). Part of the disparity follows different base fraud rates across groups.")

    # ---- retrieval ----
    rag_table = md_table([(k, f"{v['recall@1']:.3f}", f"{v['recall@4']:.3f}", f"{v['recall@8']:.3f}", f"{v['mrr']:.3f}",
                           f"{v['ndcg@4']:.3f}", f"{v['recall@4_para']:.3f}") for k, v in RAG["methods"].items()],
                         ["retriever", "Recall@1", "Recall@4", "Recall@8", "MRR", "nDCG@4", "Recall@4 (paraphrased)"],
                         "Retrieval evaluation on 30 golden questions.")
    m = RAG["methods"]
    best = max(m, key=lambda k: m[k]["recall@4"])
    rag_text = (f"{best} retrieves best overall (Recall@4 {m[best]['recall@4']:.2f}). BM25 is weakest on paraphrased "
                f"questions (Recall@4 {m['BM25']['recall@4_para']:.2f}) because claimants rarely use the policy's wording, "
                f"while dense retrieval handles them ({m['Dense (MiniLM)']['recall@4_para']:.2f}). We keep hybrid fusion "
                f"for robustness to exact terms (section numbers, amounts) and because the policy agent always adds the "
                f"base-policy clause. Raising *k* from 4 to 8 lifts hybrid recall to {m['Hybrid (RRF)']['recall@8']:.2f}.")

    # ---- agents ----
    def ag_sentence(a, label):
        return (f"In the **{label}** run ({', '.join(a['models'])}; {a['n_scenarios']} scenarios) route accuracy is "
                f"{a['route_accuracy']:.0%}, the judge's mean score is {a['judge_overall_mean']:.2f}/5 with a pass rate "
                f"of {a['judge_pass_rate']:.0%}, {a['revision_rate']:.0%} of drafts were revised after judge feedback, "
                f"and a claim takes {a['latency_s_mean']:.1f} s on average (p95 {a['latency_s_p95']:.1f} s) with "
                f"{a['llm_calls_mean']:.1f} LLM calls and {a['tokens_per_claim_mean']:,.0f} tokens"
                + (f"; the intake LLM identified front vs rear from the photo alone in "
                   f"{pct(a['intake_photo_location_accuracy'])} of cases and the coverage agent agreed with the coverage "
                   f"rule in {pct(a['coverage_agreement_with_rule'])}" if a.get("intake_photo_location_accuracy") is not None
                   else "") + f". The photo model was right on {a['cnn_accuracy_on_scenarios']:.0%} of scenario photos.")

    ag_text = " ".join(ag_sentence(a, lab) for a, lab in ((AG_LIVE, "live Gemini"), (AG_OFF, "offline rule-based"))
                       if a)
    if not AG_LIVE:
        ag_text += " The live Gemini run is reported in the repository once executed with a key."
    kinds = sorted(AG["route_accuracy_by_kind"])
    head = ["scenario type"] + [lab for a, lab in ((AG_LIVE, "live"), (AG_OFF, "offline")) if a]
    rows = [[k.replace("_", " ")] + [pct(a["route_accuracy_by_kind"].get(k)) for a in (AG_LIVE, AG_OFF) if a]
            for k in kinds]
    ag_table = md_table(rows, head, "Agent route accuracy by scenario type.")
    jrows = [[k.replace("_", " ")] + [f"{a['judge_mean'][k]:.2f}" for a in (AG_LIVE, AG_OFF) if a] for k in AG["judge_mean"]]
    jrows += [[f"check: {k.replace('_', ' ')}"] + [pct(a["deterministic_checks_pass_rate"][k]) for a in (AG_LIVE, AG_OFF)
                                                   if a] for k in AG["deterministic_checks_pass_rate"]]
    ag_table += "\n\n" + md_table(jrows, ["dimension"] + head[1:],
                                  "LLM-as-judge scores (1-5) and deterministic check pass rates.")
    misses = AG.get("misses", [])
    ag_misses = ("**Failure analysis.** " + " ".join(
        f"*{x['id']}*: expected {x['expected']}, got {x['predicted']} (photo {x['true_label']}, CNN said "
        f"{x['cnn_label']}; rule: {x['rule']})." for x in misses[:6])
        + " Because routing is deterministic, every routing error traces back to an input signal - most often the "
          "photo model's damage type or confidence - rather than to the language model.") if misses else \
        "All scenarios were routed as expected."

    ctx = {"V": ns(V), "FR": ns(FR), "FA": ns(FA), "AG": ns(AG), "DS": DS, "RAG": ns(RAG),
           "HY": RAG["methods"]["Hybrid (RRF)"], "DR0": ns(DR["batches"][0]), "DR1": ns(DR["batches"][1])}
    sc = DS["images"]["split_counts"]
    cr = DS["claims"]["rows"]
    repl = {"TEAM": team, "ABL_TEXT": abl_text, "ABL_TABLE": abl_table, "FT_TEXT": ft_text, "PERCLASS_TABLE": perclass,
            "CONF_TEXT": conf_text, "ACC70": f"{V['accuracy_at_0_70']:.3f}" if V.get("accuracy_at_0_70") else "n/a",
            "FRAUD_TABLE": fraud_table, "FRAUD_ABL": fraud_abl, "COST_TEXT": cost_text, "SAVE_PCT": f"{save_pct:.0%}",
            "TOP_FEATURES": top, "FAIR_TEXT": fair_text, "RAG_TABLE": rag_table, "RAG_TEXT": rag_text,
            "AG_TEXT": ag_text, "AG_TABLE": ag_table, "AG_MISSES": ag_misses, "REPO_URL": repo, "APP_URL": app,
            "SPLITS": f"{sc.get('train', 0):,} / {sc.get('val', 0):,} / {sc.get('test', 0):,}",
            "CLAIM_SPLITS": f"{cr['train']:,} / {cr['val']:,} / {cr['test']:,}"}
    text = (REP / "report_template.md").read_text()
    for k, v in repl.items():
        text = text.replace("{{" + k + "}}", v)

    def sub(mo):
        expr = mo.group(1)
        e, fmt = (expr.rsplit(":", 1) if re.search(r":[^\]\[']*$", expr) else (expr, ""))
        return format(eval(e, {}, ctx), fmt)  # noqa: S307 - trusted local template

    text = re.sub(r"\{\{(.+?)\}\}", sub, text)
    (REP / "report.md").write_text(text)
    abstract = text.split("# Abstract {.unnumbered}")[1].split("\n# ")[0]
    n_words = len(re.sub(r"[#*|`]", " ", abstract).split())
    print("abstract words:", n_words)
    assert n_words <= 300, "abstract exceeds 300 words"

    snapshot = md_table([
        ("Damage classifier", SEL.get("selected_backbone", ""), "test macro-F1", f"{V['test_macro_f1']:.3f}"),
        ("Damage classifier", "", "front/rear accuracy", f"{V['location_accuracy']:.3f}"),
        ("Damage classifier", "", "ECE", f"{V['ece']:.3f}"),
        ("Fraud model", "LightGBM + Optuna + isotonic", "test PR-AUC (no-skill %.3f)" % FR["prevalence"],
         f"{FR['test_pr_auc']:.3f}"),
        ("Fraud model", "", "recall / precision @ cost threshold",
         f"{FR['recall_at_threshold']:.3f} / {FR['precision_at_threshold']:.3f}"),
        ("Fraud model", "", "expected cost vs pay-all (test)",
         f"${ec['ClaimSense @ cost-optimal']:,} vs ${ec['investigate none']:,}"),
        ("Retrieval", "hybrid BM25 + MiniLM (RRF)", "Recall@4 / MRR", f"{m['Hybrid (RRF)']['recall@4']:.3f} / "
                                                                     f"{m['Hybrid (RRF)']['mrr']:.3f}"),
        ("Agents", f"{AG['mode']}: {', '.join(AG['models'])}", "route accuracy", f"{AG['route_accuracy']:.3f}"),
        ("Agents", "", "judge mean (1-5) / pass rate", f"{AG['judge_overall_mean']:.2f} / {AG['judge_pass_rate']:.2f}"),
        ("Fairness", "", "FPR gap sex / age (pp)", f"{FA['fpr_gap_sex_pp']:.1f} / {FA['fpr_gap_age_pp']:.1f}"),
    ], ["component", "model", "metric", "value"])
    (ROOT / "docs" / "mlops" / "results_snapshot.md").write_text(
        "# Results snapshot\n\nGenerated by `report/build_report.py` from `reports/metrics/*.json`.\n\n" + snapshot + "\n")
    readme = (ROOT / "README.md").read_text()
    block = "<!-- RESULTS:START -->\n" + snapshot + "\n<!-- RESULTS:END -->"
    if "<!-- RESULTS:START -->" in readme:
        readme = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, readme, flags=re.S)
    else:
        readme = readme.replace("## Results\n", "## Results\n\n" + block + "\n", 1)
    (ROOT / "README.md").write_text(readme)

    if not render:
        return
    html = REP / "report.html"
    common = ["pandoc", "report.md", "--citeproc", "--bibliography=references.bib", "--number-sections",
              "--resource-path", str(REP)]
    subprocess.run(common + ["-s", "--embed-resources", "--css=style.css", "-o", str(html)], check=True, cwd=REP)
    subprocess.run(common + ["-o", "ClaimSense_Report.docx"], check=True, cwd=REP)
    chrome = (shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
              or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={REP / 'ClaimSense_Report.pdf'}", html.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote report.md, ClaimSense_Report.pdf, ClaimSense_Report.docx")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="Pranjal Shrivastava, Pratham Rajesh, Venkata Rama Gowri Preetam Gunisetty")
    ap.add_argument("--repo", default="https://github.com/Pranjal101Shrivastava/ClaimSense")
    ap.add_argument("--app", default="https://claimsense-insuranceclaim-aiassistant.streamlit.app")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    build(a.team, a.repo, a.app, render=not a.no_render)
