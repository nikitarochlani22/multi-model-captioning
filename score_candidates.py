"""
score_candidates.py
CLIP-scores every candidate caption (beam caption + drafts at each temperature, + optional extra
caption files) for every image of a split. Computed once, reused by all selection rules.

Usage:  python score_candidates.py --split val [--clip chooser|judge] [--limit N] [--extra file.json ...]
Output: outputs/clip_scores_<split>[_n<limit>]_<clip>.json   {image: {caption: cosine}}
"""
import argparse
import json
import os

import torch
from PIL import Image
from tqdm import tqdm

from aggregation.clip_scorer import CHOOSER_CLIP, JUDGE_CLIP, ClipScorer
from data_loader import IMAGES_DIR, OUTPUT_DIR
from models.common import to_rgb

TEMPS = ["0.7", "1.0"]


def load(path):
    with open(path) as f:
        return json.load(f)


def save_json_safely(data, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def candidate_texts(img, beam, cands, extras):
    """All unique candidate captions for one image (all models, all temperatures, extras)."""
    texts = set()
    for model, caption in beam[img].items():
        texts.add(caption)
        for drafts in cands.values():
            texts.update(drafts[img][model])
    for extra in extras:
        if img in extra:
            texts.add(extra[img])
    return sorted(texts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--clip", default="chooser", choices=["chooser", "judge"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--extra", nargs="*", default=[], help="json files {image: caption} to score as well")
    args = p.parse_args()

    beam = load(os.path.join(OUTPUT_DIR, f"captions_{args.split}.json"))
    cands = {}
    for t in TEMPS:
        path = os.path.join(OUTPUT_DIR, f"captions_{args.split}_cands_t{t}.json")
        if os.path.exists(path):
            cands[t] = load(path)
    extras = [load(x) for x in args.extra]
    names = list(beam)[:args.limit]
    print(f"Temperatures found: {list(cands)} | extra caption files: {len(extras)}")

    suffix = f"_n{args.limit}" if args.limit else ""
    out_path = os.path.join(OUTPUT_DIR, f"clip_scores_{args.split}{suffix}_{args.clip}.json")
    scores = load(out_path) if os.path.exists(out_path) else {}
    print(f"{len(names)} images | already scored: {len(scores)} | output: {out_path}")

    scorer = ClipScorer(CHOOSER_CLIP if args.clip == "chooser" else JUDGE_CLIP)
    for i, img in enumerate(tqdm(names)):
        if img in scores:
            continue
        texts = candidate_texts(img, beam, cands, extras)
        image = to_rgb(Image.open(os.path.join(IMAGES_DIR, img)))
        sims = torch.as_tensor(scorer.score(image, texts)).flatten().tolist()
        scores[img] = {t: round(float(s), 5) for t, s in zip(texts, sims)}
        if (i + 1) % args.save_every == 0:
            save_json_safely(scores, out_path)

    save_json_safely(scores, out_path)
    n_texts = sum(len(v) for v in scores.values()) / max(len(scores), 1)
    print(f"Done: {len(scores)} images, {n_texts:.1f} unique candidates per image on average")


if __name__ == "__main__":
    main()