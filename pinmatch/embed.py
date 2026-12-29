"""Turn every cover image into a CLIP ViT-B/32 embedding and save the result.

    python -m pinmatch.embed

Images are read straight from the zip, in small batches, to fit in 8 GB of RAM.
Progress is saved as it goes, so it can be stopped and restarted.
"""

import io
import time
import zipfile
from pathlib import PurePosixPath

import numpy as np
import open_clip
import torch
from PIL import Image

from pinmatch.config import CACHE_DIR, RAW_DIR
from pinmatch.data import load_interactions

MODEL, WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"
BATCH = 32
SAVE_EVERY = 20
COVERS = RAW_DIR / "MicroLens-50k_covers.zip"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def load_clip():
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS)
    return model.eval(), preprocess


def cover_names(archive):
    """Map original item id -> file name inside the zip."""
    names = {}
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.suffix.lower() in IMAGE_TYPES and path.stem.isdigit():
            names[int(path.stem)] = name
    return names


@torch.inference_mode()
def encode_images(model, preprocess, images):
    vectors = model.encode_image(torch.stack([preprocess(image) for image in images]))
    return torch.nn.functional.normalize(vectors, dim=-1).numpy().astype(np.float32)


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _, item_ids = load_interactions()
    partial = CACHE_DIR / "clip_partial.npz"
    vectors = np.zeros((len(item_ids), 512), dtype=np.float32)
    start = 0
    if partial.exists():
        saved = np.load(partial)
        vectors, start = saved["vectors"], int(saved["next"])

    model, preprocess = load_clip()
    began = time.time()
    with zipfile.ZipFile(COVERS) as archive:
        names = cover_names(archive)
        missing = [i for i in item_ids if i not in names]
        print(f"{len(item_ids)} items, {len(missing)} without a cover")
        for step, first in enumerate(range(start, len(item_ids), BATCH), start=1):
            rows, images = [], []
            for row in range(first, min(first + BATCH, len(item_ids))):
                name = names.get(int(item_ids[row]))
                if name is None:
                    continue
                try:
                    images.append(Image.open(io.BytesIO(archive.read(name))).convert("RGB"))
                    rows.append(row)
                except OSError as error:
                    print(f"skipping unreadable {name}: {error}")
            if images:
                vectors[rows] = encode_images(model, preprocess, images)
            if step % SAVE_EVERY == 0:
                np.savez(partial, vectors=vectors, next=first + BATCH)
                print(f"{first + BATCH}/{len(item_ids)} after {time.time() - began:.0f}s", flush=True)
    np.save(CACHE_DIR / "clip.npy", vectors)
    np.save(CACHE_DIR / "item_ids.npy", item_ids)
    partial.unlink(missing_ok=True)
    print("items without an embedding:", int((np.abs(vectors).sum(axis=1) == 0).sum()))


if __name__ == "__main__":
    main()
