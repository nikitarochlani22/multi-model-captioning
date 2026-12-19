"""
generate_captions.py
Run the pretrained captioning models on a data split and save the captions (resumable).

Examples:
  python generate_captions.py --split test --limit 20          # quick laptop test
  python generate_captions.py --split test                     # full test set (Kaggle GPU)
  python generate_captions.py --split val                      # validation set (for tuning)
  python generate_captions.py --split val --pad                # padding experiment
  python generate_captions.py --split test --models blip git   # only some models

Output:
  outputs/captions_<split>[_n<limit>][_pad].json       {image: {model_name: caption}}
  outputs/captions_<split>[_n<limit>][_pad]_meta.json  settings, device, timing
"""
import os
import gc
import json
import time
import argparse
import importlib

import torch
from PIL import Image
from tqdm import tqdm

from data_loader import load_splits, IMAGES_DIR, OUTPUT_DIR
from models.common import get_device, NUM_BEAMS, MAX_NEW_TOKENS

# key used on the command line -> (module, class name, display name used in the JSON)
MODELS = {
    "blip":     ("models.blip_model",     "BLIPCaptioner",     "BLIP"),
    "vitgpt2":  ("models.vitgpt2_model",  "ViTGPT2Captioner",  "ViT-GPT2"),
    "git":      ("models.git_model",      "GITCaptioner",      "GIT"),
    "florence": ("models.florence_model", "FlorenceCaptioner", "Florence-2"),
}

def save_json_safely(obj, path):
    """Write to a temporary file first, then replace, so an interruption can't corrupt the file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_json_if_exists(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def load_image(name):
    with Image.open(os.path.join(IMAGES_DIR, name)) as img:
        return img.convert("RGB")


def free_memory(device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Generate captions with multiple models.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images (for testing)")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--batch-size", type=int, default=None, help="default: 16 on GPU, 4 on CPU")
    parser.add_argument("--pad", action="store_true", help="pad images to square (padding experiment)")
    parser.add_argument("--save-every", type=int, default=10, help="save progress every N batches")
    args = parser.parse_args()

    device = get_device()
    batch_size = args.batch_size or (16 if device == "cuda" else 4)

    images = load_splits()[args.split]
    if args.limit:
        images = images[:args.limit]

    name = f"captions_{args.split}"
    if args.limit:
        name += f"_n{args.limit}"
    if args.pad:
        name += "_pad"
    out_path = os.path.join(OUTPUT_DIR, name + ".json")
    meta_path = os.path.join(OUTPUT_DIR, name + "_meta.json")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = load_json_if_exists(out_path)
    meta = load_json_if_exists(meta_path)
    meta.update({
        "split": args.split, "num_images": len(images), "device": device,
        "batch_size": batch_size, "pad": args.pad,
        "num_beams": NUM_BEAMS, "max_new_tokens": MAX_NEW_TOKENS,
    })
    meta.setdefault("seconds_per_model", {})

    print(f"Split: {args.split} | images: {len(images)} | device: {device} | "
          f"batch size: {batch_size} | pad: {args.pad}")
    print(f"Output: {out_path}\n")

    for key in args.models:
        module_name, class_name, display = MODELS[key]
        todo = [img for img in images if display not in results.get(img, {})]
        if not todo:
            print(f"[{display}] already done for all {len(images)} images, skipping.")
            continue

        print(f"[{display}] loading model ...")
        captioner_class = getattr(importlib.import_module(module_name), class_name)
        captioner = captioner_class(device=device, pad=args.pad)

        start = time.time()
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        for b, batch in enumerate(tqdm(batches, desc=display), start=1):
            captions = captioner.generate([load_image(n) for n in batch])
            for img_name, cap in zip(batch, captions):
                results.setdefault(img_name, {})[display] = cap
            if b % args.save_every == 0:
                save_json_safely(results, out_path)
        save_json_safely(results, out_path)

        elapsed = time.time() - start
        meta["seconds_per_model"][display] = round(elapsed, 1)
        save_json_safely(meta, meta_path)
        print(f"[{display}] done: {len(todo)} images in {elapsed:.1f} s "
              f"({elapsed / len(todo):.2f} s per image)\n")

        del captioner
        free_memory(device)

    # ---------- Summary ----------
    complete = sum(1 for img in images if all(MODELS[k][2] in results.get(img, {}) for k in args.models))
    print(f"Images with captions from all selected models: {complete} / {len(images)}")
    print("\nExamples:")
    for img in images[:3]:
        print(f"\n{img}")
        for model_name, cap in results.get(img, {}).items():
            print(f"  {model_name:9}: {cap}")


if __name__ == "__main__":
    main()