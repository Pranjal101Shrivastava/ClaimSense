"""Image datasets, transforms and loaders for the damage classifier.

Augmentations imitate how claim photos really vary (framing, lighting, small tilts, partial
occlusion). Vertical flips are deliberately excluded: an upside-down car never appears in a claim
and flipping would teach nothing useful. Horizontal flips are safe because front/rear is preserved.
"""
from __future__ import annotations

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from claimsense.config import DATA_PROCESSED, DATA_RAW, params, quick_mode

CLASSES = ["F_Breakage", "F_Crushed", "F_Normal", "R_Breakage", "R_Crushed", "R_Normal"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
PRETTY = {"F_Breakage": "Front - breakage", "F_Crushed": "Front - crushed", "F_Normal": "Front - no damage",
          "R_Breakage": "Rear - breakage", "R_Crushed": "Rear - crushed", "R_Normal": "Rear - no damage"}


def build_transforms(size: int, mean, std, train: bool, augment: bool = True):
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    if train and augment:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.03),
            *norm,
            T.RandomErasing(p=0.25, scale=(0.02, 0.12)),
        ])
    return T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), *norm])


class DamageDataset(Dataset):
    """Pre-loads the (small, 320 px) photos once so each epoch only pays for augmentation."""

    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.images = [Image.open(DATA_RAW / p).convert("RGB") for p in self.frame["path"]]
        self.targets = [CLASS_TO_IDX[c] for c in self.frame["label"]]

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.targets[i]


def load_split_frames() -> dict[str, pd.DataFrame]:
    df = pd.read_csv(DATA_PROCESSED / "images.csv")
    return {s: df[df.split == s] for s in ("train", "val", "test")}


def make_loaders(mean, std, augment: bool = True, batch_size: int | None = None):
    vp = params()["vision"]
    bs = batch_size or vp["batch_size"]
    frames = load_split_frames()
    size = vp["image_size"]
    pin = torch.cuda.is_available()
    workers = 0 if quick_mode() else vp["num_workers"]
    ds = {s: DamageDataset(f, build_transforms(size, mean, std, train=(s == "train"), augment=augment))
          for s, f in frames.items()}
    return {s: DataLoader(d, batch_size=bs, shuffle=(s == "train"), num_workers=workers, pin_memory=pin,
                          drop_last=(s == "train" and len(d) > bs), persistent_workers=workers > 0)
            for s, d in ds.items()}, frames
