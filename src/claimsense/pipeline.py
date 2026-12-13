"""Run pipeline stages in order without DVC (Colab, GitHub Actions). DVC users run `dvc repro` instead.

    python -m claimsense.pipeline                 # everything
    python -m claimsense.pipeline --from train_fraud --to monitor
    CLAIMSENSE_QUICK=1 python -m claimsense.pipeline   # tiny smoke run (CI)
"""
from __future__ import annotations

import argparse
import importlib
import time

STAGES = [
    ("download", "claimsense.data.download", "main"),
    ("prepare", "claimsense.data.prepare", "main"),
    ("validate", "claimsense.data.validate", "main"),
    ("vision_ablation", "claimsense.vision.ablation", "main"),
    ("train_vision", "claimsense.pipeline", "_train_vision"),
    ("evaluate_vision", "claimsense.vision.evaluate", "main"),
    ("train_fraud", "claimsense.fraud.train", "main_default"),
    ("evaluate_fraud", "claimsense.fraud.evaluate", "main"),
    ("fairness", "claimsense.evaluation.fairness", "main"),
    ("build_index", "claimsense.rag.retriever", "build_index"),
    ("evaluate_rag", "claimsense.evaluation.rag_eval", "main"),
    ("evaluate_agents", "claimsense.evaluation.agent_eval", "main"),
    ("monitor", "claimsense.monitoring.drift", "main"),
    ("gate", "claimsense.registry", "main"),
]


def _train_vision():
    from claimsense.config import params, quick_mode
    from claimsense.vision import select
    from claimsense.vision.train import train

    cands = params()["vision"]["finetune_candidates"]
    if quick_mode():
        cands = dict(list(cands.items())[:1])
    for tag, bb in cands.items():
        train(tag=tag, backbone=bb)
    select.main()


def main():
    ap = argparse.ArgumentParser()
    names = [s[0] for s in STAGES]
    ap.add_argument("--from", dest="start", default=names[0], choices=names)
    ap.add_argument("--to", dest="end", default=names[-1], choices=names)
    ap.add_argument("--skip", nargs="*", default=[], choices=names)
    a = ap.parse_args()
    for name, mod, fn in STAGES[names.index(a.start): names.index(a.end) + 1]:
        if name in a.skip:
            continue
        print(f"\n===== {name} =====", flush=True)
        t0 = time.time()
        m = importlib.import_module(mod)
        if fn == "main_default":
            m.train()
        else:
            getattr(m, fn)()
        print(f"----- {name} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
