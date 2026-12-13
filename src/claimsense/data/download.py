"""Stage 1: fetch the two public datasets and record a SHA-256 manifest.

Images: Hugging Face dataset with one folder per class (F_/R_ x Breakage/Crushed/Normal).
Every photo is shrunk to 320 px on its long side so the copy is small and decoding is fast.
Claims: the vehicle-insurance fraud table (15,420 rows) from a public GitHub mirror.
"""
from __future__ import annotations

import hashlib
import io
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from claimsense.config import DATA_RAW, params, quick_mode, write_json

CLASSES = ["F_Breakage", "F_Crushed", "F_Normal", "R_Breakage", "R_Crushed", "R_Normal"]
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _shrink(src: Path, dst: Path, long_side: int) -> None:
    img = Image.open(src).convert("RGB")
    img.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "JPEG", quality=90)


def download_images() -> dict:
    from huggingface_hub import snapshot_download

    p = params()["data"]
    out = DATA_RAW / "images"
    if out.exists() and sum(1 for _ in out.rglob("*.jpg")) >= (120 if quick_mode() else 2000):
        print("images already present")
        return {c: len(list((out / c).glob("*.jpg"))) for c in CLASSES}

    cache = Path(snapshot_download(repo_id=p["image_dataset"], repo_type="dataset",
                                   allow_patterns=[f"{c}/*" for c in CLASSES]))
    jobs = []
    for c in CLASSES:
        files = sorted(f for f in (cache / c).rglob("*") if f.suffix.lower() in IMG_EXT)
        if quick_mode():
            files = files[:20]
        jobs += [(f, out / c / (f.stem + ".jpg")) for f in files]

    def work(job):
        for attempt in range(3):
            try:
                _shrink(*job, p["image_size_on_disk"])
                return True
            except OSError:
                time.sleep(0.5 * (attempt + 1))
        return False

    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(work, jobs))
    print(f"images: {sum(ok)}/{len(jobs)} saved")
    return {c: len(list((out / c).glob("*.jpg"))) for c in CLASSES}


def download_claims() -> int:
    dst = DATA_RAW / "fraud_oracle.csv"
    if not dst.exists():
        for attempt in range(4):
            try:
                with urllib.request.urlopen(params()["data"]["fraud_csv_url"], timeout=60) as r:
                    dst.write_bytes(r.read())
                break
            except OSError:
                time.sleep(2 ** attempt)
    import pandas as pd

    return len(pd.read_csv(io.BytesIO(dst.read_bytes())))


def manifest() -> dict:
    files = sorted(f for f in DATA_RAW.rglob("*") if f.is_file() and f.name != "manifest.json")
    hashes = {str(f.relative_to(DATA_RAW)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    total = hashlib.sha256("".join(hashes.values()).encode()).hexdigest()
    return {"n_files": len(hashes), "dataset_sha256": total, "files": hashes}


def main():
    counts = download_images()
    n_claims = download_claims()
    m = manifest()
    write_json(DATA_RAW / "manifest.json", m)
    print("class counts:", counts, "| claims rows:", n_claims, "| files hashed:", m["n_files"])


if __name__ == "__main__":
    main()
