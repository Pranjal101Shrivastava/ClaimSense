# 02 Data management

| Dataset | Source | Licence | Size | Use |
|---|---|---|---|---|
| Car damage photos | Hugging Face `DrBimmer/comprehensive-car-damage` | MIT | 2,300 images, 6 classes | damage classifier |
| Vehicle insurance claims | public mirror of the Oracle/Kaggle `fraud_oracle.csv` | public | 15,420 rows x 33 cols | fraud model, monitoring |
| Policy corpus | written by the team (fictional insurer) | MIT (this repo) | 5 documents, 81 clauses | RAG |
| Golden sets | written by the team | MIT | 30 retrieval questions, 24 claim scenarios | evaluation |

**Versioning.** Raw files are re-downloadable; `data/raw/manifest.json` stores a SHA-256 per file and a dataset
hash, committed by every CT run, so any change upstream is visible. `dvc.yaml` declares every stage's inputs,
parameters and outputs; `dvc repro` re-runs only stale stages.

**Leakage control.** Near-duplicate photos (64-bit dHash, Hamming <= 4, union-find grouping) are kept in a
single split; validation asserts no group spans two splits. Claims identifiers (`PolicyNumber`, `RepNumber`) are
dropped. Splits are stratified; the test split is never used for model selection.

**Data contracts.** `data/validate.py` (Pandera) checks types, allowed categories, ranges and the fraud
prevalence band; images must decode, all classes must be present and the smallest training class must have at
least 150 photos. A failed check stops the pipeline.

**Augmentation** happens on the fly in the data loader (never written to disk) and only on the training split.
