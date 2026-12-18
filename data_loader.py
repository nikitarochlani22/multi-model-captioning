"""
data_loader.py
Loads Flickr8k captions, cleans them, and creates train/val/test splits.
"""
import os
import re
import json
import random
from collections import defaultdict

import pandas as pd

# ---------- Paths ----------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "flickr8k")
IMAGES_DIR = os.path.join(DATA_DIR, "Images")
CAPTIONS_FILE = os.path.join(DATA_DIR, "captions.txt")
SPLITS_FILE = os.path.join(PROJECT_DIR, "outputs", "splits.json")


def clean_caption(text):
    """Lowercase, remove punctuation, collapse extra spaces."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # keep letters, numbers, spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_captions(captions_file=CAPTIONS_FILE):
    """Return a dict: {image_name: [caption1, ..., caption5]} with cleaned captions."""
    df = pd.read_csv(captions_file)
    captions = defaultdict(list)
    for img, cap in zip(df["image"], df["caption"]):
        captions[img].append(clean_caption(str(cap)))
    return dict(captions)


def make_splits(image_ids, n_val=1000, n_test=1000, seed=42):
    """Shuffle image names with a fixed seed and split into train/val/test."""
    ids = sorted(image_ids)            # sort first so the result never depends on file order
    random.Random(seed).shuffle(ids)
    test = ids[:n_test]
    val = ids[n_test:n_test + n_val]
    train = ids[n_test + n_val:]
    return {"train": train, "val": val, "test": test}


def save_splits(splits, path=SPLITS_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f, indent=2)


def load_splits(path=SPLITS_FILE):
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    captions = load_captions()

    # Check that every image listed in captions.txt actually exists
    missing = [img for img in captions if not os.path.exists(os.path.join(IMAGES_DIR, img))]

    splits = make_splits(captions.keys())
    save_splits(splits)

    print("Images with captions :", len(captions))
    print("Total captions       :", sum(len(c) for c in captions.values()))
    print("Missing image files  :", len(missing))
    print("Train / Val / Test   :", len(splits["train"]), "/", len(splits["val"]), "/", len(splits["test"]))
    print("Splits saved to      :", SPLITS_FILE)

    sample = splits["test"][0]
    print("\nSample test image:", sample)
    for c in captions[sample]:
        print(" -", c)