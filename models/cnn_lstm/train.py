"""
models/cnn_lstm/train.py
Trains the CNN+LSTM (pooled features) or the attention model (7x7 grid features).

Each epoch: train loss -> val loss -> val BLEU-4 / CIDEr (quick greedy captions).
Saves best_loss.pt and best_cider.pt; stops when neither val loss nor val CIDEr
has improved for `patience` epochs. Final captions use best_cider.pt with beam 3.
"""
import argparse
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from torch.utils.data import DataLoader

from data_loader import OUTPUT_DIR, load_clean_captions
from models.cnn_lstm.dataset import CaptionDataset, make_collate
from models.cnn_lstm.model import CaptionModel
from models.cnn_lstm.model_attention import AttentionCaptionModel
from models.cnn_lstm.vocab import Vocabulary
from models.common import get_device


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, pad_id, optimizer=None):
    """One pass over the data. With an optimizer: training; without: validation.
    Returns the caption loss (the attention penalty is added only for training)."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for feats, caps, _ in loader:
            feats, caps = feats.to(device), caps.to(device)
            logits = model(feats, caps)
            targets = caps[:, 1:]
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if training:
                full_loss = loss + (model.aux_loss() if hasattr(model, "aux_loss") else 0.0)
                optimizer.zero_grad()
                full_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            n = (targets != pad_id).sum().item()
            total += loss.item() * n
            count += n
    return total / count


def caption_scores(model, feats, names, refs, vocab, device, beam):
    """Generate captions for the val images and score them (BLEU-4, CIDEr)."""
    preds = model.generate(feats.to(device), vocab, beam_size=beam)
    gts = {n: refs[n] for n in names}
    res = {n: [p if p else "a"] for n, p in zip(names, preds)}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, _ = Cider().compute_score(gts, res)
    return bleu[3], cider, preds


def plot_history(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", label="train loss")
    ax1.plot(ep, [h["val_loss"] for h in history], "o-", label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_cider"] for h in history], "s--", color="tab:green", label="val CIDEr")
    ax2.set_ylabel("val CIDEr")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-features", required=True)
    p.add_argument("--val-features", required=True)
    p.add_argument("--flip-features", default=None)
    p.add_argument("--vocab", default=os.path.join(OUTPUT_DIR, "vocab_t5.json"))
    p.add_argument("--run-name", default="run")
    p.add_argument("--arch", default="pooled", choices=["pooled", "attention"])
    p.add_argument("--alpha-c", type=float, default=1.0, help="attention penalty weight")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--bn", action="store_true", help="BatchNorm on the image projection (pooled only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-beam", type=int, default=1, help="beam size for the per-epoch val check")
    p.add_argument("--generate", nargs="*", default=[], help="feature files to caption at the end")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    vocab = Vocabulary.load(args.vocab)
    refs = load_clean_captions()
    key = "grid" if args.arch == "attention" else "pooled"

    tr = torch.load(args.train_features)
    va = torch.load(args.val_features)
    flip = None
    if args.flip_features:
        fl = torch.load(args.flip_features)
        assert fl["names"] == tr["names"], "flipped features are in a different order"
        flip = fl[key]

    collate = make_collate(vocab.pad_id)
    train_data = CaptionDataset(tr["names"], refs, vocab, tr[key], tr["names"], flip)
    val_data = CaptionDataset(va["names"], refs, vocab, va[key], va["names"])
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, collate_fn=collate)

    if args.arch == "attention":
        model = AttentionCaptionModel(len(vocab), dropout=args.dropout, pad_id=vocab.pad_id,
                                      alpha_c=args.alpha_c).to(device)
    else:
        model = CaptionModel(len(vocab), dropout=args.dropout, pad_id=vocab.pad_id,
                             use_bn=args.bn).to(device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    run_dir = os.path.join(OUTPUT_DIR, "cnn_lstm", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    loss_path = os.path.join(run_dir, "best_loss.pt")
    cider_path = os.path.join(run_dir, "best_cider.pt")
    config = dict(vars(args), vocab_size=len(vocab), train_examples=len(train_data),
                  val_images=len(va["names"]), device=str(device),
                  parameters=sum(q.numel() for q in model.parameters()))
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"Device {device} | arch {args.arch} | vocab {len(vocab)} | train examples {len(train_data)} "
          f"| val images {len(va['names'])} | parameters {config['parameters']:,}")

    history, best_loss, best_cider, best_epoch, waited = [], float("inf"), -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, loss_fn, device, vocab.pad_id, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, device, vocab.pad_id)
        bleu4, cider, preds = caption_scores(model, va[key], va["names"], refs,
                                             vocab, device, args.eval_beam)
        improved = []
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), loss_path)
            improved.append("loss")
        if cider > best_cider:
            best_cider, best_epoch = cider, epoch
            torch.save(model.state_dict(), cider_path)
            improved.append("CIDEr")
        waited = 0 if improved else waited + 1

        secs = time.time() - t0
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                            val_bleu4=bleu4, val_cider=cider, seconds=secs))
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        print(f"Epoch {epoch:2d} | train {train_loss:.3f} | val {val_loss:.3f} | "
              f"BLEU-4 {bleu4:.3f} | CIDEr {cider:.3f} | {secs:.0f}s | "
              f"best: {', '.join(improved) or '-'} | e.g. \"{preds[0]}\"")
        if waited >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs")
            break

    plot_history(history, os.path.join(run_dir, "loss_curve.png"))
    print(f"Best val CIDEr {best_cider:.3f} at epoch {best_epoch} | best val loss {best_loss:.3f}")

    if args.generate:
        model.load_state_dict(torch.load(cider_path, map_location=device))
        for path in args.generate:
            d = torch.load(path)
            preds = model.generate(d[key].to(device), vocab, beam_size=3)
            name = os.path.basename(path).replace("resnet50_", "").replace(".pt", "")
            out = os.path.join(run_dir, f"captions_{name}.json")
            with open(out, "w") as f:
                json.dump(dict(zip(d["names"], preds)), f, indent=2)
            print("Saved", out)


if __name__ == "__main__":
    main()