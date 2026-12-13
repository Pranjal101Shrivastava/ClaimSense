"""Stage 2: clean both datasets and make leakage-free, stratified splits.

Images: the same car is often photographed twice, so a random split would put near-copies in
train and test and inflate scores. We hash every photo with a 64-bit difference hash, link
photos whose hashes differ by <= 4 bits (union-find), and split whole groups, stratified by class.
Claims: drop identifiers, fix impossible values, remove exact duplicates, stratify on the label.
"""
from __future__ import annotations

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from claimsense.config import DATA_PROCESSED, DATA_RAW, METRICS, params, write_json
from claimsense.data.download import CLASSES


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def dhash(path) -> imagehash.ImageHash:
    return imagehash.dhash(Image.open(path).convert("L"), hash_size=8)


def group_near_duplicates(hashes: list, max_dist: int) -> np.ndarray:
    """Return a group id per image; images within max_dist bits share a group (transitively)."""
    bits = np.array([h.hash.flatten() for h in hashes], dtype=np.uint8)
    uf = UnionFind(len(hashes))
    for i in range(len(hashes)):
        d = (bits[i + 1:] != bits[i]).sum(axis=1)
        for j in np.nonzero(d <= max_dist)[0]:
            uf.union(i, i + 1 + j)
    return np.array([uf.find(i) for i in range(len(hashes))])


def split_groups(df: pd.DataFrame, seed: int, frac: dict) -> pd.Series:
    """Group-aware stratified split: carve test, then val, out of whole duplicate groups."""
    split = pd.Series("train", index=df.index)

    def carve(sub, share):
        k = max(2, round(1 / share))
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        _, idx = next(sgkf.split(sub, sub["label"], sub["group"]))
        return sub.index[idx]

    test_idx = carve(df, frac["test"])
    split[test_idx] = "test"
    rest = df[split == "train"]
    val_idx = carve(rest, frac["val"] / (1 - frac["test"]))
    split[val_idx] = "val"
    return split


def prepare_images(p) -> dict:
    rows = [{"path": str(f.relative_to(DATA_RAW)), "label": c}
            for c in CLASSES for f in sorted((DATA_RAW / "images" / c).glob("*.jpg"))]
    df = pd.DataFrame(rows)
    hashes = [dhash(DATA_RAW / x) for x in df["path"]]
    df["dhash"] = [str(h) for h in hashes]
    df["group"] = group_near_duplicates(hashes, p["data"]["near_duplicate_hamming"])
    df["split"] = split_groups(df, p["seed"], p["data"]["split"])
    df.to_csv(DATA_PROCESSED / "images.csv", index=False)
    sizes = df.groupby("group").size()
    return {
        "n_images": len(df),
        "near_duplicate_images_grouped": int(sizes[sizes > 1].sum()),
        "duplicate_groups": int((sizes > 1).sum()),
        "split_counts": df["split"].value_counts().to_dict(),
        "class_by_split": df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(orient="index"),
    }


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def clean_claims(raw: pd.DataFrame, p) -> pd.DataFrame:
    df = raw.drop(columns=[c for c in p["fraud"]["drop_cols"] if c in raw.columns]).copy()
    # one record has "0" for the claim month/day: not a valid date, cannot be repaired
    bad = ~df["MonthClaimed"].isin(MONTHS) | ~df["DayOfWeekClaimed"].isin(DAYS)
    df = df[~bad]
    df["Age"] = df["Age"].replace(0, np.nan)  # age 0 for a policy holder is a data-entry placeholder
    return df.drop_duplicates().reset_index(drop=True)


def prepare_claims(p) -> dict:
    raw = pd.read_csv(DATA_RAW / "fraud_oracle.csv")
    df = clean_claims(raw, p)
    y = df[p["fraud"]["target"]]
    rest, test = train_test_split(df, test_size=p["fraud"]["test_size"], stratify=y, random_state=p["seed"])
    val_share = p["fraud"]["val_size"] / (1 - p["fraud"]["test_size"])
    train, val = train_test_split(rest, test_size=val_share, stratify=rest[p["fraud"]["target"]],
                                  random_state=p["seed"])
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_parquet(DATA_PROCESSED / f"claims_{name}.parquet", index=False)
    t = p["fraud"]["target"]
    return {"n_raw": len(raw), "n_clean": len(df),
            "rows": {"train": len(train), "val": len(val), "test": len(test)},
            "fraud_rate": {"train": float(train[t].mean()), "val": float(val[t].mean()), "test": float(test[t].mean())}}


def main():
    p = params()
    summary = {"images": prepare_images(p), "claims": prepare_claims(p)}
    write_json(METRICS / "data_summary.json", summary)
    print(summary["images"]["split_counts"], summary["claims"]["rows"],
          "near-duplicates grouped:", summary["images"]["near_duplicate_images_grouped"])


if __name__ == "__main__":
    main()
