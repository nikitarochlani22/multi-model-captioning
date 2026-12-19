"""
aggregation/ensemble.py
Level 2: choose ONE final caption per image from the models' level-1 captions.
"""

SBERT = "sentence-transformers/all-MiniLM-L6-v2"


def consensus_scores(captions, models, sbert):
    """captions {img: {model: caption}} -> {img: {model: mean cosine similarity
    of this model's caption to the OTHER models' captions}} (Sentence-BERT)."""
    imgs = list(captions)
    texts = [captions[i][m] for i in imgs for m in models]
    emb = sbert.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    emb = emb.reshape(len(imgs), len(models), -1)
    n = len(models)
    out = {}
    for k, img in enumerate(imgs):
        sim = emb[k] @ emb[k].T                         # n x n cosine similarities
        mean_other = (sim.sum(axis=1) - 1.0) / (n - 1)  # exclude self-similarity (1.0)
        out[img] = {m: float(mean_other[j]) for j, m in enumerate(models)}
    return out


def pick(scores):
    """{img: {model: score}} -> {img: winning model}"""
    return {img: max(s, key=s.get) for img, s in scores.items()}



# ---------- Step 5b.2: hybrid ----------
import numpy as np

from aggregation.level1 import hallucinated, unconfirmed_sensitive
from data_loader import clean_caption


def is_generic(caption):
    words = clean_caption(caption).split()
    text = " ".join(words)
    return ("next to each other" in text
            or (len(words) <= 5 and words[:1] == ["the"])
            or len(words) <= 3)


def minmax(x):
    """Rescale each row (one image) to 0..1; rows with all-equal values -> 0."""
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    return np.where(hi > lo, (x - lo) / np.maximum(hi - lo, 1e-9), 0.0)


def build_features(captions, models, clip_scores, cons, detections, prior):
    """-> (image list, {feature: array [n_images, n_models]})"""
    imgs = list(captions)
    keys = ["clip", "cons", "prior", "generic", "object", "sensitive"]
    F = {k: np.zeros((len(imgs), len(models))) for k in keys}
    for a, img in enumerate(imgs):
        caps = captions[img]
        for b, m in enumerate(models):
            c = caps[m]
            others = [caps[o] for o in models if o != m]
            F["clip"][a, b] = clip_scores[img][c]
            F["cons"][a, b] = cons[img][m]
            F["prior"][a, b] = prior[m]
            F["generic"][a, b] = is_generic(c)
            F["object"][a, b] = bool(hallucinated(c, detections.get(img, {}), others))
            F["sensitive"][a, b] = bool(unconfirmed_sensitive(c, others))
    F["clip"], F["cons"] = minmax(F["clip"]), minmax(F["cons"])
    return imgs, F


def hybrid_pick(F, alpha, w_prior, w_generic, w_object=1.0, w_sensitive=1.0):
    """-> index of the winning model for each image."""
    s = (alpha * F["clip"] + (1 - alpha) * F["cons"] + w_prior * F["prior"]
         - w_generic * F["generic"] - w_object * F["object"] - w_sensitive * F["sensitive"])
    return s.argmax(axis=1)