"""Promotion gate + MLflow Model Registry (Wilson: never ship a model that is worse than production).

A candidate is promoted to the `champion` alias only if (1) every metric clears its absolute floor in
params.gate and (2) it is at least as good as the current champion's recorded metrics.
"""
from __future__ import annotations

import sys

import mlflow
from mlflow.tracking import MlflowClient

from claimsense.config import METRICS, MODELS, params, read_json, write_json

MODELS_TO_GATE = {
    "claimsense-damage-classifier": ("vision_eval.json", "test_macro_f1", "vision_min_macro_f1",
                                     MODELS / "damage_classifier.pt"),
    "claimsense-fraud-model": ("fraud_eval.json", "test_pr_auc", "fraud_min_pr_auc", MODELS / "fraud_model.joblib"),
}


def champion_metric(client: MlflowClient, name: str, key: str):
    try:
        v = client.get_model_version_by_alias(name, "champion")
        return float(client.get_run(v.run_id).data.metrics.get(key)), v.version
    except Exception:  # noqa: BLE001 - no champion yet
        return None, None


def main(strict: bool = False):
    floors = params()["gate"]
    client = MlflowClient()
    mlflow.set_experiment("claimsense-registry")
    report = {}
    for name, (file, key, floor_key, artifact) in MODELS_TO_GATE.items():
        f = METRICS / file
        if not f.exists():
            report[name] = {"status": "skipped (no evaluation found)"}
            continue
        value = float(read_json(f)[key])
        floor = floors[floor_key]
        champ, champ_version = champion_metric(client, name, key)
        ok = value >= floor and (champ is None or value >= champ - 1e-9)
        entry = {"metric": key, "candidate": value, "floor": floor, "champion": champ,
                 "champion_version": champ_version, "promoted": ok}
        if ok:
            with mlflow.start_run(run_name=f"promote-{name}") as run:
                mlflow.log_metric(key, value)
                mlflow.log_artifact(str(artifact), artifact_path="model")
                if artifact.with_suffix(".json").exists():
                    mlflow.log_artifact(str(artifact.with_suffix(".json")), artifact_path="model")
            try:
                # Plain files (not mlflow.<flavor>.log_model), so register the artifact folder directly:
                # works on MLflow 2 and 3 (MLflow 3's register_model only resolves "logged models").
                try:
                    client.create_registered_model(name)
                except Exception:  # noqa: BLE001 - already exists
                    pass
                mv = client.create_model_version(name, source=f"{run.info.artifact_uri}/model", run_id=run.info.run_id)
                client.set_registered_model_alias(name, "champion", mv.version)
                entry["new_version"] = mv.version
            except Exception as e:  # noqa: BLE001 - never let registry plumbing break the pipeline
                entry["registry_error"] = str(e)[:200]
                print("registry warning:", entry["registry_error"])
        report[name] = entry
        print(name, entry)
    for file, key, floor_key in (("rag_eval.json", None, "rag_min_recall_at_4"),
                                 ("agent_eval_offline.json", "route_accuracy", "agent_min_route_accuracy")):
        f = METRICS / file
        if f.exists():
            d = read_json(f)
            v = d["methods"]["Hybrid (RRF)"]["recall@4"] if key is None else d[key]
            report[file.split(".")[0]] = {"value": v, "floor": floors[floor_key], "passed": v >= floors[floor_key]}
    write_json(METRICS / "gate.json", report)
    if strict and not all(r.get("promoted", r.get("passed", True)) for r in report.values()):
        sys.exit(1)


if __name__ == "__main__":
    main(strict="--strict" in sys.argv)
