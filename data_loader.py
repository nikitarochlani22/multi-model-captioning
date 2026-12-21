"""
data_loader.py
Preprocessing for Flickr8k, based on EDA decisions:
  1. Clean captions: lowercase, remove apostrophes (no space), other punctuation -> space,
     grey -> gray, collapse spaces
  2. Remove captions with fewer than 2 words
  3. Split images: 6,091 train / 1,000 val / 1,000 test (fixed seed 42)
Outputs:
  outputs/captions_clean.json  {image_name: [clean captions]}
  outputs/splits.json          {"train": [...], "val": [...], "test": [...]}
"""
import os
import re
import json
import random
from collections import defaultdict

import pandas as pd

# ---------- Paths ----------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def find_data_dir():
    """
    Find the Flickr8k folder (the one containing Images/ and captions.txt):
      1. the FLICKR8K_DIR environment variable, if set
      2. Kaggle: /kaggle/input/flickr8k (or any /kaggle/input/* folder that contains captions.txt)
      3. laptop: <project>/data/flickr8k
    """
    env = os.environ.get("FLICKR8K_DIR")
    if env:
        return env
    kaggle_root = "/kaggle/input"
    if os.path.isdir(kaggle_root):
        preferred = os.path.join(kaggle_root, "flickr8k")
        if os.path.exists(os.path.join(preferred, "captions.txt")):
            return preferred
        for root, _, files in os.walk(kaggle_root):
            if "captions.txt" in files and os.path.isdir(os.path.join(root, "Images")):
                return root
    return os.path.join(PROJECT_DIR, "data", "flickr8k")


DATA_DIR = find_data_dir()
IMAGES_DIR = os.path.join(DATA_DIR, "Images")
CAPTIONS_FILE = os.path.join(DATA_DIR, "captions.txt")
OUTPUT_DIR = os.environ.get("CAPTION_OUTPUT_DIR", os.path.join(PROJECT_DIR, "outputs"))
CLEAN_CAPTIONS_FILE = os.path.join(OUTPUT_DIR, "captions_clean.json")
SPLITS_FILE = os.path.join(OUTPUT_DIR, "splits.json")

# ---------- Settings (from EDA) ----------
MIN_CAPTION_WORDS = 2
SPELLING_MAP = {"grey": "gray"}


def clean_caption(text):
    """Clean one caption using the rules decided in the EDA."""
    text = str(text).lower()
    text = text.replace("'", "")                       # man's -> mans (no space)
    text = re.sub(r"[^a-z0-9\s]", " ", text)          # other punctuation -> space
    words = [SPELLING_MAP.get(w, w) for w in text.split()]   # grey -> gray, collapse spaces
    return " ".join(words)


def load_captions(captions_file=CAPTIONS_FILE, min_words=MIN_CAPTION_WORDS):
    """Return ({image: [clean captions]}, list of removed raw captions)."""
    df = pd.read_csv(captions_file)
    captions = defaultdict(list)
    removed = []
    for img, cap in zip(df["image"], df["caption"]):
        clean = clean_caption(cap)
        if len(clean.split()) < min_words:
            removed.append((img, cap))
            continue
        captions[img].append(clean)
    return dict(captions), removed


def make_splits(image_ids, n_val=1000, n_test=1000, seed=42):
    """Shuffle image names with a fixed seed and split into train/val/test."""
    ids = sorted(image_ids)            # sort first so the result never depends on file order
    random.Random(seed).shuffle(ids)
    test = ids[:n_test]
    val = ids[n_test:n_test + n_val]
    train = ids[n_test + n_val:]
    return {"train": train, "val": val, "test": test}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_splits(path=SPLITS_FILE):
    return load_json(path)


def load_clean_captions(path=CLEAN_CAPTIONS_FILE):
    return load_json(path)


if __name__ == "__main__":
    captions, removed = load_captions()
    splits = make_splits(captions.keys())

    save_json(captions, CLEAN_CAPTIONS_FILE)
    save_json(splits, SPLITS_FILE)

    missing = [img for img in captions if not os.path.exists(os.path.join(IMAGES_DIR, img))]
    n_caps = sum(len(c) for c in captions.values())
    per_image = pd.Series({k: len(v) for k, v in captions.items()}).value_counts().sort_index()
    all_text = " ".join(c for caps in captions.values() for c in caps)

    print("========== Preprocessing summary ==========")
    print("Images                 :", len(captions))
    print("Captions kept          :", n_caps)
    print("Captions removed (<2 w):", len(removed), removed)
    print("Missing image files    :", len(missing))
    print("Captions per image     :", dict(per_image))
    print("'grey' left after clean:", len(re.findall(r"\bgrey\b", all_text)))
    print("Apostrophes left       :", all_text.count("'"))
    print("Train / Val / Test     :", len(splits["train"]), "/", len(splits["val"]), "/", len(splits["test"]))
    print("Saved                  :", CLEAN_CAPTIONS_FILE)
    print("                         ", SPLITS_FILE)

    examples = [
        "A man's dog, running!",
        "A Grey cat sits on a sofa .",
        "An African-American man holds up 2 dollar bills .",
    ]
    print("\nCleaning examples:")
    for e in examples:
        print(f"  {e!r:55} -> {clean_caption(e)!r}")