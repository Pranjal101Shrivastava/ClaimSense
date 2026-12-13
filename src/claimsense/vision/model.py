"""Model factory, compact checkpoints and the inference wrapper used by agents and the app."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

from claimsense.config import MODELS
from claimsense.vision.data import CLASSES, PRETTY, build_transforms


def create(backbone: str, pretrained: bool = True) -> torch.nn.Module:
    # timm swaps in a fresh 6-way linear head; the backbone keeps its own activations/normalisation
    return timm.create_model(backbone, pretrained=pretrained, num_classes=len(CLASSES))


def norm_stats(net) -> tuple[list, list, int]:
    cfg = timm.data.resolve_data_config({}, model=net)
    return list(cfg["mean"]), list(cfg["std"]), int(cfg["input_size"][-1])


def save(net, backbone: str, path: Path, extra: dict | None = None) -> None:
    """fp16 weights halve the file (ConvNeXt-T ~56 MB) so it fits in Git and the Docker image."""
    state = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    torch.save(state, path)
    meta = {"backbone": backbone, "classes": CLASSES, **(extra or {})}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


class DamagePredictor:
    def __init__(self, path: Path = MODELS / "damage_classifier.pt", device: str = "cpu"):
        meta = json.loads(Path(path).with_suffix(".json").read_text())
        self.backbone = meta["backbone"]
        self.device = torch.device(device)
        self.net = create(self.backbone, pretrained=False)
        state = torch.load(path, map_location="cpu")
        self.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        self.net.eval().to(self.device)
        mean, std, size = norm_stats(self.net)
        self.size = size
        self.tf = build_transforms(size, mean, std, train=False)

    @torch.no_grad()
    def probs(self, img: Image.Image, tta: bool = True) -> np.ndarray:
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        logits = self.net(x)
        if tta:  # average with the mirror image: cheap, and front/rear is flip-invariant
            logits = (logits + self.net(torch.flip(x, dims=[3]))) / 2
        return F.softmax(logits, dim=1)[0].cpu().numpy()

    def predict(self, img: Image.Image, tta: bool = True) -> dict:
        p = self.probs(img, tta)
        k = int(p.argmax())
        label = CLASSES[k]
        p_damaged = float(sum(p[i] for i, c in enumerate(CLASSES) if not c.endswith("Normal")))
        return {"label": label, "pretty": PRETTY[label], "confidence": float(p[k]),
                "location": "front" if label.startswith("F") else "rear",
                "damage_type": label.split("_")[1].lower(), "p_damaged": p_damaged,
                "probs": {c: float(v) for c, v in zip(CLASSES, p)}}

    def gradcam(self, img: Image.Image, target: int | None = None) -> np.ndarray:
        """Grad-CAM on the last feature map: which regions pushed the predicted class up."""
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        self.net.zero_grad()
        feats = self.net.forward_features(x)
        if feats.ndim != 4:  # token-based backbones (ViT) have no spatial map for classic Grad-CAM
            return np.full((self.size, self.size), 0.5, dtype=np.float32)
        feats.retain_grad()
        logits = self.net.forward_head(feats)
        k = int(logits.argmax()) if target is None else target
        logits[0, k].backward()
        w = feats.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * feats).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(self.size, self.size), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    def display_image(self, img: Image.Image) -> np.ndarray:
        """The exact crop the network sees, as an RGB array in [0, 1] (for overlays)."""
        from torchvision import transforms as T

        t = T.Compose([T.Resize(int(self.size * 1.14)), T.CenterCrop(self.size)])
        return np.asarray(t(img.convert("RGB"))) / 255.0
