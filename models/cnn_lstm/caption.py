"""
models/cnn_lstm/caption.py
Generate captions with a trained CNN+LSTM (pooled or attention) from precomputed ResNet50 features.

Usage:
  python -m models.cnn_lstm.caption --arch attention --weights outputs/cnn_lstm/attn_t5_s1/best_cider.pt
      --vocab outputs/vocab_t5.json --features outputs/features/resnet50_test.pt --out outputs/captions_test_cnnlstm.json
"""
import argparse
import json

import torch

from models.cnn_lstm.model import CaptionModel
from models.cnn_lstm.model_attention import AttentionCaptionModel
from models.cnn_lstm.vocab import Vocabulary
from models.common import get_device


def load_captioner(arch, weights, vocab, device, bn=False):
    if arch == "attention":
        model = AttentionCaptionModel(len(vocab), pad_id=vocab.pad_id)
    else:
        model = CaptionModel(len(vocab), pad_id=vocab.pad_id, use_bn=bn)
    model.load_state_dict(torch.load(weights, map_location=device))
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="attention", choices=["pooled", "attention"])
    p.add_argument("--weights", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bn", action="store_true")
    p.add_argument("--beam", type=int, default=3)
    args = p.parse_args()

    device = get_device()
    vocab = Vocabulary.load(args.vocab)
    model = load_captioner(args.arch, args.weights, vocab, device, args.bn)
    d = torch.load(args.features)
    key = "grid" if args.arch == "attention" else "pooled"
    preds = model.generate(d[key].to(device), vocab, beam_size=args.beam)
    with open(args.out, "w") as f:
        json.dump(dict(zip(d["names"], preds)), f, indent=1)
    print(f"Saved {len(preds)} captions to {args.out}")


if __name__ == "__main__":
    main()