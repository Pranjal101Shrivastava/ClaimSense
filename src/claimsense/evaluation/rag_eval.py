"""Retrieval evaluation on the golden set: Recall@k, MRR and nDCG@4 for BM25, dense and hybrid."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import yaml

from claimsense.config import METRICS, params, write_json
from claimsense.rag.retriever import PolicyRetriever
from claimsense.viz import plots

GOLDEN = Path(__file__).with_name("golden_retrieval.yaml")
METHODS = {"BM25": "bm25", "Dense (MiniLM)": "dense", "Hybrid (RRF)": "hybrid"}


def ranked_ids(r: PolicyRetriever, q: str, method: str, k: int = 10) -> list[str]:
    return [c.id for c in r.search(q, k=k, method=method)]


def metrics_for(ids: list[str], relevant: set[str]) -> dict:
    out = {f"recall@{k}": len(set(ids[:k]) & relevant) / len(relevant) for k in (1, 4, 8)}
    first = next((i for i, x in enumerate(ids) if x in relevant), None)
    out["mrr"] = 0.0 if first is None else 1 / (first + 1)
    dcg = sum(1 / np.log2(i + 2) for i, x in enumerate(ids[:4]) if x in relevant)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(4, len(relevant))))
    out["ndcg@4"] = dcg / idcg
    return out


def main():
    golden = yaml.safe_load(GOLDEN.read_text())
    r = PolicyRetriever.load()
    known = {c.id for c in r.chunks}
    missing = {x for g in golden for x in g["relevant"]} - known
    assert not missing, f"golden set references unknown clauses: {missing}"
    res, per_query = {}, []
    for name, m in METHODS.items():
        rows = []
        for g in golden:
            ids = ranked_ids(r, g["q"], m)
            row = metrics_for(ids, set(g["relevant"]))
            rows.append(row)
            per_query.append({"method": name, "q": g["q"], "style": g["style"], "top4": ids[:4], **row})
        res[name] = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
        for style in ("lexical", "para"):
            sub = [x for x, g in zip(rows, golden) if g["style"] == style]
            res[name][f"recall@4_{style}"] = float(np.mean([x["recall@4"] for x in sub]))
    floor = params()["gate"]["rag_min_recall_at_4"]
    out = {"n_queries": len(golden), "n_chunks": len(r.chunks), "methods": res, "per_query": per_query,
           "gate_min_recall_at_4": floor, "passes_gate": res["Hybrid (RRF)"]["recall@4"] >= floor}
    write_json(METRICS / "rag_eval.json", out)

    keys = ["recall@1", "recall@4", "recall@8", "mrr", "ndcg@4"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    x = np.arange(len(keys))
    for i, name in enumerate(METHODS):
        axes[0].bar(x + (i - 1) * 0.27, [res[name][k] for k in keys], 0.27, label=name, color=plots.PALETTE[i])
    axes[0].set_xticks(x, keys)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"Retrieval quality on {len(golden)} golden questions")
    axes[0].legend()
    x2 = np.arange(2)
    for i, name in enumerate(METHODS):
        axes[1].bar(x2 + (i - 1) * 0.27, [res[name]["recall@4_lexical"], res[name]["recall@4_para"]], 0.27,
                    label=name, color=plots.PALETTE[i])
    axes[1].set_xticks(x2, ["lexical questions", "paraphrased questions"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Recall@4 by question style")
    plots.save(fig, "rag_retrieval_eval")

    mlflow.set_experiment("claimsense-rag")
    with mlflow.start_run(run_name="golden-retrieval"):
        for name, mm in res.items():
            short = name.split()[0].lower()
            mlflow.log_metrics({f"{short}_{k.replace('@', '_at_')}": v for k, v in mm.items()})
    for name, mm in res.items():
        print(f"{name:16s} " + "  ".join(f"{k} {mm[k]:.3f}" for k in keys))


if __name__ == "__main__":
    main()
