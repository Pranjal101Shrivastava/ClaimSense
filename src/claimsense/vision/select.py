"""Pick the fine-tuned candidate with the best *validation* macro-F1 (test is never used to choose)."""
from __future__ import annotations

import shutil

from claimsense.config import FIGURES, METRICS, MODELS, params, read_json, write_json


def main():
    cands = {}
    for tag in params()["vision"]["finetune_candidates"]:
        f = METRICS / f"vision_train_{tag}.json"
        # only candidates trained here: committed metrics from an earlier run can outlive their weights
        if f.exists() and (MODELS / f"damage_classifier_{tag}.pt").exists():
            m = read_json(f)
            cands[tag] = {"backbone": m["backbone"], "best_val_macro_f1": m["best_val_macro_f1"],
                          "epochs_run": m["epochs_run"], "best_epoch": m["best_epoch"]}
    if not cands:
        raise SystemExit("no fine-tuned candidates found; run `python -m claimsense.vision.train --candidates`")
    tag = max(cands, key=lambda t: cands[t]["best_val_macro_f1"])
    shutil.copy(MODELS / f"damage_classifier_{tag}.pt", MODELS / "damage_classifier.pt")
    shutil.copy(MODELS / f"damage_classifier_{tag}.json", MODELS / "damage_classifier.json")
    m = read_json(METRICS / f"vision_train_{tag}.json")
    write_json(METRICS / "vision_train_main.json", {**m, "selected_from": tag})
    src = FIGURES / f"vision_training_curves_{tag}.png"
    if src.exists():
        shutil.copy(src, FIGURES / "vision_training_curves_main.png")
    out = {"selected_tag": tag, "selected_backbone": cands[tag]["backbone"], "candidates": cands}
    write_json(METRICS / "vision_selection.json", out)
    print("selected:", tag, cands[tag])


if __name__ == "__main__":
    main()
