"""
detect_objects.py
Run the DETR object detector on a data split and save the objects found (resumable).

Examples:
  python detect_objects.py --split val
  python detect_objects.py --split test --limit 20
Output:
  outputs/detections_<split>[_n<limit>]_t<threshold>.json   {image: {object: confidence}}
"""
import os
import json
import argparse

from PIL import Image
from tqdm import tqdm

from data_loader import load_splits, IMAGES_DIR, OUTPUT_DIR
from aggregation.object_checker import ObjectChecker, DETECTOR


def save_json_safely(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="Detect objects with DETR.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--save-every", type=int, default=50, help="save every N images")
    args = parser.parse_args()

    images = load_splits()[args.split]
    if args.limit:
        images = images[:args.limit]

    name = f"detections_{args.split}"
    if args.limit:
        name += f"_n{args.limit}"
    out_path = os.path.join(OUTPUT_DIR, f"{name}_t{args.threshold}.json")

    detections = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            detections = json.load(f)

    todo = [i for i in images if i not in detections]
    print(f"Detector: {DETECTOR} | threshold: {args.threshold} | "
          f"images: {len(images)} | to do: {len(todo)}")
    print(f"Output: {out_path}")

    if todo:
        checker = ObjectChecker(threshold=args.threshold)
        for k, img in enumerate(tqdm(todo, desc="DETR"), start=1):
            detections[img] = checker.detect(Image.open(os.path.join(IMAGES_DIR, img)))
            if k % args.save_every == 0:
                save_json_safely(detections, out_path)
        save_json_safely(detections, out_path)

    print(f"Done: {sum(i in detections for i in images)} / {len(images)} images")
    for img in images[:3]:
        print(f"  {img}: {detections[img]}")


if __name__ == "__main__":
    main()