# 04 Model card: damage classifier

**Model.** timm backbone fine-tuned to 6 classes (front/rear x breakage/crushed/no damage). The backbone is chosen
by `vision/select.py` from the fine-tuned candidates (`params.vision.finetune_candidates`) on validation macro-F1;
the selected backbone and its scores are in `reports/metrics/vision_selection.json`.

**Intended use.** Decision support inside ClaimSense: read one claim photo, return location, damage type,
confidence and a Grad-CAM map. Not for total-loss decisions, injury assessment or photos of non-cars.

**Training data.** 2,300 public photos, near-duplicate-aware 70/15/15 split. Augmentation: random resized crop,
horizontal flip, ±10° rotation, colour jitter, random erasing.

**Metrics.** Test macro-F1, accuracy, one-vs-rest ROC-AUC, front/rear accuracy, damage-type accuracy, ECE and
selective-prediction curve - see `reports/metrics/vision_eval.json` and [results snapshot](results_snapshot.md).

**Operating rule.** Predictions with confidence < 0.70 are routed to a human (SOP-TRIAGE-2026 §4.2).

**Limitations.** Crushed vs breakage is subjective and is the main confusion; oblique views can confuse front vs
rear; the dataset contains mostly clean, well-lit photos, so real FNOL photos (night, rain, close-ups) will be
harder; one photo per claim; no side-impact or roof classes.

**Ethical considerations.** Photos may show number plates or people; the demo uses public dataset images only.
