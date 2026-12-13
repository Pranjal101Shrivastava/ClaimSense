"""Fine-tune an ImageNet backbone on the six damage classes.

Design choices (each is explained in the notebook):
* Cross-entropy with label smoothing 0.1 - crush vs breakage labels are subjective; smoothing stops the
  network from becoming over-confident on ambiguous photos and improves calibration.
* AdamW + weight decay 0.05 - decoupled decay is the standard for ConvNeXt/ViT style models.
* Discriminative learning rates - the new head learns 10x faster than pretrained layers, which only
  need gentle adjustment; one head-only epoch first so random head gradients cannot damage features.
* Linear warm-up then cosine decay; gradient clipping at 1.0; early stopping on validation macro-F1
  (classes are imbalanced, so accuracy alone would hide weak rear classes).
* Mixed precision on CUDA for speed; optional gradient checkpointing for low-memory machines.
"""
from __future__ import annotations

import argparse
import math
import time

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.tensorboard import SummaryWriter

from claimsense.config import METRICS, MODELS, TB_LOGS, device, params, quick_mode, seed_everything, write_json
from claimsense.viz import plots
from claimsense.vision import model as M
from claimsense.vision.data import CLASSES, make_loaders


def warmup_cosine(total_steps: int, warmup_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return f


def split_params(net):
    """New classifier layer vs pretrained body, so each gets its own learning rate."""
    head_ids = {id(p) for p in net.get_classifier().parameters()}
    head = [p for p in net.parameters() if id(p) in head_ids]
    body = [p for p in net.parameters() if id(p) not in head_ids]
    return head, body


@torch.no_grad()
def evaluate(net, loader, dev, criterion):
    net.eval()
    losses, preds, ys = [], [], []
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = net(x)
        losses.append(criterion(out, y).item() * len(y))
        preds.append(out.argmax(1).cpu())
        ys.append(y.cpu())
    p, t = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return {"loss": sum(losses) / len(t), "acc": float((p == t).mean()),
            "macro_f1": float(f1_score(t, p, average="macro")), "preds": p, "targets": t}


def train(augment: bool = True, tag: str = "main", backbone: str | None = None, epochs: int | None = None,
          save_model: bool = True) -> dict:
    p = params()
    vp = p["vision"]
    seed_everything(p["seed"])
    backbone = backbone or vp["backbone"]
    epochs = epochs or (2 if quick_mode() else vp["epochs"])
    dev = device()

    net = M.create(backbone)
    if vp.get("grad_checkpointing"):
        net.set_grad_checkpointing(True)
    mean, std, _ = M.norm_stats(net)
    loaders, _ = make_loaders(mean, std, augment=augment)
    net.to(dev)

    head, body = split_params(net)
    opt = torch.optim.AdamW([{"params": body, "lr": vp["lr_backbone"]}, {"params": head, "lr": vp["lr_head"]}],
                            weight_decay=vp["weight_decay"])
    steps_per_epoch = len(loaders["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(epochs * steps_per_epoch,
                                                                 vp["warmup_epochs"] * steps_per_epoch))
    criterion = nn.CrossEntropyLoss(label_smoothing=vp["label_smoothing"])
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    writer = SummaryWriter(TB_LOGS / f"vision_{tag}")
    xb, _ = next(iter(loaders["train"]))
    grid = xb[:16] * torch.tensor(std).view(1, 3, 1, 1) + torch.tensor(mean).view(1, 3, 1, 1)
    writer.add_images("augmented_train_batch", grid.clamp(0, 1), 0)

    mlflow.set_experiment("claimsense-vision")
    history, best, best_state, bad_epochs = [], -1.0, None, 0
    with mlflow.start_run(run_name=f"{tag}-{backbone.split('.')[0]}"):
        mlflow.log_params({"backbone": backbone, "augment": augment, "epochs": epochs, "tag": tag,
                           **{k: v for k, v in vp.items() if not isinstance(v, (list, dict))}})
        for ep in range(1, epochs + 1):
            frozen = ep <= vp["freeze_backbone_epochs"]
            for prm in body:
                prm.requires_grad_(not frozen)
            net.train()
            t0, tl, tc, n = time.time(), 0.0, 0, 0
            for x, y in loaders["train"]:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out = net(x)
                    loss = criterion(out, y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tl += loss.item() * len(y)
                tc += (out.argmax(1) == y).sum().item()
                n += len(y)
            val = evaluate(net, loaders["val"], dev, criterion)
            rec = {"epoch": ep, "train_loss": tl / n, "train_acc": tc / n, "val_loss": val["loss"],
                   "val_acc": val["acc"], "val_macro_f1": val["macro_f1"], "lr_backbone": opt.param_groups[0]["lr"],
                   "lr_head": opt.param_groups[1]["lr"], "seconds": round(time.time() - t0, 1), "frozen": frozen}
            history.append(rec)
            for k in ("train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "lr_backbone", "lr_head"):
                writer.add_scalar(k.replace("_", "/", 1), rec[k], ep)
                mlflow.log_metric(k, rec[k], step=ep)
            if ep % 3 == 0 or ep == epochs:
                fig_path = plots.confusion(val["targets"], val["preds"], list(range(len(CLASSES))), CLASSES,
                                           f"_tb_confusion_{tag}", title=f"val epoch {ep}")
                import matplotlib.image as mpimg

                writer.add_image("val_confusion", mpimg.imread(fig_path)[..., :3], ep, dataformats="HWC")
            print(f"[{tag}] ep {ep:2d} train loss {rec['train_loss']:.3f} acc {rec['train_acc']:.3f} | "
                  f"val loss {val['loss']:.3f} acc {val['acc']:.3f} f1 {val['macro_f1']:.3f} | {rec['seconds']}s",
                  flush=True)
            if val["macro_f1"] > best:
                best, bad_epochs = val["macro_f1"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= vp["patience"]:
                    print(f"early stopping at epoch {ep}")
                    break
        net.load_state_dict(best_state)
        summary = {"tag": tag, "backbone": backbone, "augment": augment, "best_val_macro_f1": best,
                   "epochs_run": len(history), "best_epoch": int(np.argmax([h["val_macro_f1"] for h in history]) + 1),
                   "history": history}
        mlflow.log_metric("best_val_macro_f1", best)
        curve = plots.training_curves(history, f"vision_training_curves_{tag}",
                                      title=f"{backbone.split('.')[0]} ({'with' if augment else 'no'} augmentation)")
        mlflow.log_artifact(curve)
        if save_model:
            out = MODELS / ("damage_classifier.pt" if tag == "main" else f"damage_classifier_{tag}.pt")
            M.save(net, backbone, out, {"best_val_macro_f1": best, "tag": tag})
            summary["model_path"] = str(out.name)
    writer.close()
    write_json(METRICS / f"vision_train_{tag}.json", summary)
    print(f"[{tag}] best val macro-F1 {best:.4f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--candidates", action="store_true", help="fine-tune every params.vision.finetune_candidates")
    a = ap.parse_args()
    if a.candidates:
        for tag, bb in params()["vision"]["finetune_candidates"].items():
            train(tag=tag, backbone=bb, epochs=a.epochs)
    else:
        train(augment=not a.no_augment, tag=a.tag, backbone=a.backbone, epochs=a.epochs)


if __name__ == "__main__":
    main()
