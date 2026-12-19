"""
models/cnn_lstm/features.py
Runs the frozen ImageNet ResNet50 once per image and saves the features.

Usage (from the project folder):
  python -m models.cnn_lstm.features --split train --limit 200 --flip --grid
  python -m models.cnn_lstm.features --split val --limit 50 --grid
Output: outputs/features/resnet50_<split>[_n<limit>][_flip].pt
"""
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from data_loader import IMAGES_DIR, OUTPUT_DIR, load_splits
from models.common import get_device, to_rgb

FEATURE_DIR = os.path.join(OUTPUT_DIR, "features")

# Shorter side -> 224, aspect ratio kept (no squash, no crop); ImageNet normalization
TRANSFORM = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ImageList(Dataset):
    def __init__(self, names, flip=False):
        self.names, self.flip = names, flip

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img = to_rgb(Image.open(os.path.join(IMAGES_DIR, self.names[i])))
        if self.flip:
            img = TF.hflip(img)
        return TRANSFORM(img)


def load_encoder(device):
    """ResNet50 with the ImageNet classifier removed: all 4 blocks, frozen."""
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    encoder = nn.Sequential(*list(resnet.children())[:-2])   # drop avgpool + fc
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder.to(device).eval()


@torch.no_grad()
def extract(names, encoder, device, flip=False, grid=False, workers=0):
    # batch size 1: images keep their own shape (different sizes can't be stacked)
    loader = DataLoader(ImageList(names, flip), batch_size=1, num_workers=workers)
    pooled, grids = [], []
    for x in tqdm(loader, desc="flipped" if flip else "normal"):
        fmap = encoder(x.to(device))                          # [1, 2048, h, w]
        pooled.append(fmap.mean(dim=(2, 3)).half().cpu())     # [1, 2048]
        if grid:
            g = F.adaptive_avg_pool2d(fmap, 7)                # [1, 2048, 7, 7]
            grids.append(g.flatten(2).transpose(1, 2).half().cpu())   # [1, 49, 2048]
    out = {"names": list(names), "pooled": torch.cat(pooled)}
    if grid:
        out["grid"] = torch.cat(grids)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--flip", action="store_true", help="also save flipped features (train only)")
    parser.add_argument("--grid", action="store_true", help="also save the 7x7 grid (for attention)")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    args = parser.parse_args()

    names = load_splits()[args.split][:args.limit]
    os.makedirs(FEATURE_DIR, exist_ok=True)
    device = get_device()
    print(f"{len(names)} {args.split} images on {device}")
    encoder = load_encoder(device)

    suffix = f"_n{args.limit}" if args.limit else ""
    versions = [False, True] if (args.flip and args.split == "train") else [False]
    for flip in versions:
        path = os.path.join(FEATURE_DIR, f"resnet50_{args.split}{suffix}{'_flip' if flip else ''}.pt")
        if os.path.exists(path):
            print("Exists, skipping:", path)
            continue
        out = extract(names, encoder, device, flip, args.grid, args.workers)
        torch.save(out, path)
        print("Saved", path, "| pooled", tuple(out["pooled"].shape),
              "| grid", tuple(out["grid"].shape) if args.grid else "-")


if __name__ == "__main__":
    main()