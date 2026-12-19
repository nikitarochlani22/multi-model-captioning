"""
models/cnn_lstm/vocab.py
Vocabulary for the CNN+LSTM: maps words <-> integer IDs.
Built from TRAINING captions only (no test information leaks into the model).
"""
import json
from collections import Counter

PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"
SPECIAL_TOKENS = [PAD, START, END, UNK]          # IDs 0, 1, 2, 3


class Vocabulary:
    def __init__(self, min_count=5):
        self.min_count = min_count
        self.word2id = {}
        self.id2word = []

    def build(self, captions):
        """captions: list of cleaned caption strings (training only)."""
        counts = Counter(w for c in captions for w in c.split())
        words = sorted(w for w, n in counts.items() if n >= self.min_count)
        self.id2word = SPECIAL_TOKENS + words
        self.word2id = {w: i for i, w in enumerate(self.id2word)}
        return self

    def __len__(self):
        return len(self.id2word)

    @property
    def pad_id(self):
        return self.word2id[PAD]

    @property
    def start_id(self):
        return self.word2id[START]

    @property
    def end_id(self):
        return self.word2id[END]

    @property
    def unk_id(self):
        return self.word2id[UNK]

    def encode(self, caption, max_len=25):
        """'a dog runs' -> [<start>, a, dog, runs, <end>] as IDs (caption words cut to max_len)."""
        words = caption.split()[:max_len]
        ids = [self.word2id.get(w, self.unk_id) for w in words]
        return [self.start_id] + ids + [self.end_id]

    def decode(self, ids):
        """IDs -> caption string (stops at <end>, skips special tokens)."""
        words = []
        for i in ids:
            word = self.id2word[i]
            if word == END:
                break
            if word not in SPECIAL_TOKENS:
                words.append(word)
        return " ".join(words)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"min_count": self.min_count, "id2word": self.id2word}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        vocab = cls(min_count=data["min_count"])
        vocab.id2word = data["id2word"]
        vocab.word2id = {w: i for i, w in enumerate(vocab.id2word)}
        return vocab