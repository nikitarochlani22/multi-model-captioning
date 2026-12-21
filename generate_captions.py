"""
generate_captions.py
Run the pretrained captioning models on a data split and save the captions (resumable).
Optionally also save sampled candidate captions for CLIP/detector reranking.

Examples:
  python generate_captions.py --split test --limit 20                    # quick laptop test
  python generate_captions.py --split val --candidates 5                 # val + 5 sampled drafts
  python generate_captions.py --split val --models vitgpt2 --candidates 5 --temperature 0.7
  python generate_captions.py --split val --pad                          # padding experiment

Output:
  outputs/captions_<split>[_n<limit>][_pad].json                     {image: {model: caption}}
  outputs/captions_<split>[_n<limit>][_pad]_cands_t<T>.json          {image: {model: [drafts]}}
  outputs/captions_<split>[_n<limit>][_pad]_meta.json                settings, device, timing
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


def image_seed(name, base_seed):
    """A fixed seed per image, so drafts are identical even after a resumed run."""
    return base_seed + int(name.split(".")[0].split("_")[0]) % 1_000_000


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
    parser.add_argument("--candidates", type=int, default=0, help="number of sampled drafts per image (0 = none)")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature for drafts")
    parser.add_argument("--top-p", type=float, default=0.9, help="nucleus sampling top-p for drafts")
    parser.add_argument("--seed", type=int, default=42, help="base seed for repeatable drafts")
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
    cand_path = os.path.join(OUTPUT_DIR, f"{name}_cands_t{args.temperature}.json")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = load_json_if_exists(out_path)
    cands = load_json_if_exists(cand_path) if args.candidates else {}
    meta = load_json_if_exists(meta_path)
    meta.update({
        "split": args.split, "num_images": len(images), "device": device,
        "batch_size": batch_size, "pad": args.pad,
        "num_beams": NUM_BEAMS, "max_new_tokens": MAX_NEW_TOKENS,
    })
    if args.candidates:
        meta[f"candidates_t{args.temperature}"] = {
            "n": args.candidates, "temperature": args.temperature,
            "top_p": args.top_p, "seed": args.seed,
        }
    meta.setdefault("seconds_per_model", {})

    print(f"Split: {args.split} | images: {len(images)} | device: {device} | "
          f"batch size: {batch_size} | pad: {args.pad} | candidates: {args.candidates} "
          f"(T={args.temperature})")
    print(f"Captions  : {out_path}")
    if args.candidates:
        print(f"Candidates: {cand_path}")
    print()

    for key in args.models:
        module_name, class_name, display = MODELS[key]

        def needs_work(img):
            need_caption = display not in results.get(img, {})
            need_cands = args.candidates and display not in cands.get(img, {})
            return need_caption or need_cands

        todo = [img for img in images if needs_work(img)]
        if not todo:
            print(f"[{display}] already done for all {len(images)} images, skipping.")
            continue

        print(f"[{display}] loading model ...")
        captioner_class = getattr(importlib.import_module(module_name), class_name)
        captioner = captioner_class(device=device, pad=args.pad)

        start = time.time()
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        for b, batch in enumerate(tqdm(batches, desc=display), start=1):
            pil_batch = [load_image(n) for n in batch]

            # 1. normal beam-search caption
            need = [k for k, n in enumerate(batch) if display not in results.get(n, {})]
            if need:
                captions = captioner.generate([pil_batch[k] for k in need])
                for k, cap in zip(need, captions):
                    results.setdefault(batch[k], {})[display] = cap

            # 2. sampled drafts (one image at a time, each with its own fixed seed)
            if args.candidates:
                for img_name, pil in zip(batch, pil_batch):
                    if display in cands.get(img_name, {}):
                        continue
                    torch.manual_seed(image_seed(img_name, args.seed))
                    drafts = captioner.generate(
                        [pil], num_candidates=args.candidates, sample=True,
                        top_p=args.top_p, temperature=args.temperature)[0]
                    cands.setdefault(img_name, {})[display] = drafts

            if b % args.save_every == 0:
                save_json_safely(results, out_path)
                if args.candidates:
                    save_json_safely(cands, cand_path)

        save_json_safely(results, out_path)
        if args.candidates:
            save_json_safely(cands, cand_path)

        elapsed = time.time() - start
        meta["seconds_per_model"][display] = round(elapsed, 1)
        save_json_safely(meta, meta_path)
        print(f"[{display}] done: {len(todo)} images in {elapsed:.1f} s "
              f"({elapsed / len(todo):.2f} s per image)\n")

        del captioner
        free_memory(device)

    # ---------- Summary ----------
    def complete(img):
        ok = all(MODELS[k][2] in results.get(img, {}) for k in args.models)
        if args.candidates:
            ok = ok and all(MODELS[k][2] in cands.get(img, {}) for k in args.models)
        return ok

    print(f"Images complete for all selected models: {sum(complete(i) for i in images)} / {len(images)}")
    print("\nExamples:")
    for img in images[:2]:
        print(f"\n{img}")
        for model_name, cap in results.get(img, {}).items():
            print(f"  {model_name:10}: {cap}")
            for d in cands.get(img, {}).get(model_name, [])[:2]:
                print(f"      draft: {d}")


if __name__ == "__main__":
    main()