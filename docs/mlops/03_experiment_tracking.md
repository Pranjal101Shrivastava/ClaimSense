# 03 Experiment tracking

* **params.yaml** is the single source of every hyper-parameter; code never hard-codes them.
* **MLflow** (`mlflow.db`, SQLite backend) has one experiment per component: `claimsense-vision`,
  `claimsense-fraud`, `claimsense-rag`, `claimsense-agents`, `claimsense-registry`. Each run logs params,
  per-epoch metrics, figures and the model. Browse locally with `mlflow ui --backend-store-uri sqlite:///mlflow.db`
  or in the notebook with `mlflow.search_runs()`.
* **TensorBoard** (`runs/`) has per-epoch train/val loss, accuracy, macro-F1, both learning rates, a grid of
  augmented training images and the validation confusion matrix every 3 epochs. Open with
  `tensorboard --logdir runs` (the notebook embeds it).
* **Comparisons recorded:** 4 backbones (linear probe), 2 fine-tuned candidates, augmentation on/off, 6 fraud
  models, 40 Optuna trials, 4 fraud ablations, 3 retrievers, offline vs live agents.
* **Selection rule:** always on validation (or CV on train); test metrics are computed once, after selection.
