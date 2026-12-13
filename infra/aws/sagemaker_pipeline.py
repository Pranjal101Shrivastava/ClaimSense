"""Amazon SageMaker Pipelines definition of the ClaimSense training pipeline (reference design).

NOT executed in this project (we use free GitHub Actions + Colab to guarantee zero cloud cost). It shows how
the same stages map onto AWS: Processing jobs for data, a Training job on a GPU instance, a Processing job for
evaluation, a ConditionStep implementing the promotion gate and RegisterModel into the SageMaker Model Registry.

    pip install sagemaker && python infra/aws/sagemaker_pipeline.py --role <execution-role-arn> --bucket <s3-bucket>
"""
from __future__ import annotations

import argparse


def build(role: str, bucket: str, image_uri: str | None = None):
    from sagemaker.processing import ProcessingOutput, ScriptProcessor
    from sagemaker.pytorch import PyTorch
    from sagemaker.workflow.condition_step import ConditionStep
    from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
    from sagemaker.workflow.functions import JsonGet
    from sagemaker.workflow.parameters import ParameterFloat, ParameterString
    from sagemaker.workflow.pipeline import Pipeline
    from sagemaker.workflow.properties import PropertyFile
    from sagemaker.workflow.step_collections import RegisterModel
    from sagemaker.workflow.steps import ProcessingStep, TrainingStep

    prefix = f"s3://{bucket}/claimsense"
    instance = ParameterString("TrainInstance", default_value="ml.g4dn.xlarge")
    min_f1 = ParameterFloat("MinMacroF1", default_value=0.75)
    image = image_uri or "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.3-gpu-py311"

    proc = ScriptProcessor(image_uri=image, command=["python3"], role=role, instance_type="ml.m5.xlarge",
                           instance_count=1)
    data = ProcessingStep(
        name="DownloadPrepareValidate", processor=proc, code="infra/aws/steps/data_step.py",
        outputs=[ProcessingOutput(output_name="processed", source="/opt/ml/processing/processed",
                                  destination=f"{prefix}/processed")])
    est = PyTorch(entry_point="train_entry.py", source_dir="infra/aws/steps", role=role, instance_count=1,
                  instance_type=instance, framework_version="2.3", py_version="py311",
                  hyperparameters={"candidates": True}, output_path=f"{prefix}/models",
                  metric_definitions=[{"Name": "val_macro_f1", "Regex": r"f1 ([0-9.]+)"}])
    train = TrainingStep(name="FineTuneDamageClassifier", estimator=est,
                         inputs={"processed": data.properties.ProcessingOutputConfig.Outputs["processed"].S3Output.S3Uri})
    report = PropertyFile(name="VisionEval", output_name="metrics", path="vision_eval.json")
    evaluate = ProcessingStep(
        name="EvaluateOnTest", processor=proc, code="infra/aws/steps/eval_step.py",
        outputs=[ProcessingOutput(output_name="metrics", source="/opt/ml/processing/metrics")],
        property_files=[report], depends_on=[train])
    register = RegisterModel(name="RegisterDamageClassifier", estimator=est,
                             model_data=train.properties.ModelArtifacts.S3ModelArtifacts,
                             content_types=["image/jpeg"], response_types=["application/json"],
                             inference_instances=["ml.m5.large"], transform_instances=["ml.m5.large"],
                             model_package_group_name="claimsense-damage-classifier", approval_status="PendingManualApproval")
    gate = ConditionStep(
        name="PromotionGate",
        conditions=[ConditionGreaterThanOrEqualTo(left=JsonGet(step_name=evaluate.name, property_file=report,
                                                               json_path="test_macro_f1"), right=min_f1)],
        if_steps=[register], else_steps=[])
    return Pipeline(name="claimsense-training", parameters=[instance, min_f1], steps=[data, train, evaluate, gate])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--upsert", action="store_true", help="create/update the pipeline in your AWS account")
    a = ap.parse_args()
    p = build(a.role, a.bucket)
    print(p.definition()[:2000])
    if a.upsert:
        p.upsert(role_arn=a.role)
