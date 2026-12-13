"""Backbone screening with a linear probe (Kornblith et al., 2019).

Each pretrained backbone is frozen; its pooled features feed a logistic regression whose C is chosen
on validation. This ranks how transferable each backbone's features are, cheaply and fairly (same
classifier, same data), before we spend GPU time fully fine-tuning the best two.
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from claimsense.config import METRICS, device, params, quick_mode, seed_everything, write_json
from claimsense.viz import plots
from claimsense.vision.data import CLASS_TO_IDX, DamageDataset, build_transforms, load_split_frames


@torch.no_grad()
def features(net, frame, tf, dev):
    dl = DataLoader(DamageDataset(frame, tf), batch_size=64, shuffle=False)
    out, ys = [], []
    for x, y in dl:
        out.append(net(x.to(dev)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def probe(backbone: str, frames, dev) -> dict:
    net = timm.create_model(backbone, pretrained=True, num_classes=0).eval().to(dev)  # num_classes=0 -> pooled
    cfg = timm.data.resolve_data_config({}, model=net)
    tf = build_transforms(224, cfg["mean"], cfg["std"], train=False)
    feats = {s: features(net, f, tf, dev) for s, f in frames.items()}
    t0 = time.time()
    with torch.no_grad():
        net(torch.randn(16, 3, 224, 224, device=dev))
    ms = (time.time() - t0) / 16 * 1000
    sc = StandardScaler().fit(feats["train"][0])
    best = (-1, None, None)
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(feats["train"][0]), feats["train"][1])
        f1 = f1_score(feats["val"][1], clf.predict(sc.transform(feats["val"][0])), average="macro")
        if f1 > best[0]:
            best = (f1, C, clf)
    test_f1 = f1_score(feats["test"][1], best[2].predict(sc.transform(feats["test"][0])), average="macro")
    res = {"backbone": backbone, "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 1),
           "feat_dim": int(feats["train"][0].shape[1]), "best_C": best[1], "val_macro_f1": round(float(best[0]), 4),
           "test_macro_f1": round(float(test_f1), 4), "ms_per_img": round(ms, 1)}
    print(res, flush=True)
    del net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    seed_everything()
    frames = load_split_frames()
    assert set(frames["train"]["label"]) <= set(CLASS_TO_IDX)
    dev = device()
    bbs = params()["vision"]["ablation_backbones"]
    if quick_mode():
        bbs = bbs[1:2]
    rows = [probe(b, frames, dev) for b in bbs]
    write_json(METRICS / "vision_backbone_ablation.json", rows)

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["val_macro_f1"] for r in rows], 0.4, label="val macro-F1", color=plots.PALETTE[0])
    ax.bar(x + 0.2, [r["test_macro_f1"] for r in rows], 0.4, label="test macro-F1", color=plots.PALETTE[1])
    for i, r in enumerate(rows):
        ax.text(i, max(r["val_macro_f1"], r["test_macro_f1"]) + 0.01, f"{r['params_m']}M", ha="center", fontsize=8)
    ax.set_xticks(x, [r["backbone"].split(".")[0] for r in rows])
    ax.set_ylim(0, 1)
    ax.set_title("Linear-probe backbone ablation (frozen ImageNet features)")
    ax.legend()
    plots.save(fig, "vision_backbone_ablation")


if __name__ == "__main__":
    main()
