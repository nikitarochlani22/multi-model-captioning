"""
models/cnn_lstm/dataset.py
(image features, caption IDs) pairs for training the CNN+LSTM.
Features are precomputed by the frozen ResNet50 (one row per image).
"""
import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

SWAP = {"left": "right", "right": "left"}


def swap_left_right(caption):
    """For flipped images: 'dog on the left' -> 'dog on the right'."""
    return " ".join(SWAP.get(w, w) for w in caption.split())


class CaptionDataset(Dataset):
    """
    image_names:      images in this split
    captions:         {image name: [5 cleaned captions]}
    vocab:            Vocabulary
    features:         tensor [num_images, ...] (pooled 2048 now, 49x2048 grid for attention later)
    feature_names:    image name for each row of `features`
    flipped_features: same shape, from flipped images (training only) or None
    """

    def __init__(self, image_names, captions, vocab, features, feature_names,
                 flipped_features=None, max_len=25):
        self.features = features
        self.flipped = flipped_features
        row = {name: i for i, name in enumerate(feature_names)}

        self.items = []  # (feature row, caption IDs, swapped caption IDs)
        for img in image_names:
            for cap in captions[img]:
                ids = vocab.encode(cap, max_len)
                flip_ids = vocab.encode(swap_left_right(cap), max_len)
                self.items.append((row[img], ids, flip_ids))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r, ids, flip_ids = self.items[i]
        if self.flipped is not None and random.random() < 0.5:
            return self.flipped[r].float(), torch.tensor(flip_ids)
        return self.features[r].float(), torch.tensor(ids)


def make_collate(pad_id):
    """Stacks features and pads captions to the longest one in the batch."""
    def collate(batch):
        feats, caps = zip(*batch)
        feats = torch.stack(feats)
        lengths = torch.tensor([len(c) for c in caps])
        caps = pad_sequence(caps, batch_first=True, padding_value=pad_id)
        return feats, caps, lengths
    return collate