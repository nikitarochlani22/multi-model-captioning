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



# ---------- Idea A: CIDEr-consensus (MBR) ----------
from pycocoevalcap.cider.cider import Cider


def candidate_pool(img, level1, beam, cands, models):
    """Level-1 captions of all models + beam and drafts of the pretrained models
    (duplicates kept: they count as extra votes)."""
    pool = [level1[img][m] for m in models]
    for m in beam[img]:
        pool.append(beam[img][m])
        pool.extend(cands[img][m])
    return pool


def mbr_scores(pools):
    """pools {img: [captions, with duplicates]} -> {img: [score of each UNIQUE caption]}
    score = CIDEr of the caption against all the other captions in its pool."""
    gts, res, keys = {}, {}, []
    for img, pool in pools.items():
        cleaned = [clean_caption(c) or "a" for c in pool]
        uniq = list(dict.fromkeys(pool))
        for j, u in enumerate(uniq):
            refs = list(cleaned)
            refs.remove(clean_caption(u) or "a")      # remove ONE copy of itself
            key = f"{img}|{j}"
            gts[key], res[key] = refs or ["a"], [clean_caption(u) or "a"]
            keys.append((img, j))
    _, s = Cider().compute_score(gts, res)
    out = {img: [0.0] * len(dict.fromkeys(p)) for img, p in pools.items()}
    for (img, j), v in zip(keys, s):
        out[img][j] = float(v)
    return out


def mbr_pick(pools, scores, allowed=None):
    """Pick the highest-scoring unique caption that passes `allowed(img, caption)`."""
    out = {}
    for img, pool in pools.items():
        uniq = list(dict.fromkeys(pool))
        ok = [k for k, u in enumerate(uniq) if allowed is None or allowed(img, u)]
        best = max(ok or range(len(uniq)), key=lambda k: scores[img][k])
        out[img] = uniq[best]
    return out



# ---------- Idea B: nearest-neighbour pseudo-references ----------
def knn_pseudo_refs(query_emb, query_names, train_emb, train_names, train_caps, k=5):
    """For each query image: the human captions of its k most similar TRAINING images."""
    sims = query_emb @ train_emb.T
    top = np.argsort(-sims, axis=1)[:, :k]
    return {q: [c for j in row for c in train_caps[train_names[j]]]
            for q, row in zip(query_names, top)}


def ref_scores(pools, pseudo):
    """CIDEr of each unique candidate against the pseudo-references (same format as mbr_scores)."""
    gts, res, keys = {}, {}, []
    for img, pool in pools.items():
        refs = [clean_caption(c) or "a" for c in pseudo[img]]
        for j, u in enumerate(dict.fromkeys(pool)):
            key = f"{img}|{j}"
            gts[key], res[key] = refs, [clean_caption(u) or "a"]
            keys.append((img, j))
    _, s = Cider().compute_score(gts, res)
    out = {img: [0.0] * len(dict.fromkeys(p)) for img, p in pools.items()}
    for (img, j), v in zip(keys, s):
        out[img][j] = float(v)
    return out



# ---------- Idea C: learned selector features ----------
FEATURE_NAMES = None  # filled by selector_features


def selector_features(captions, models, clip_scores, cons, mbr, knn, sbert, detections):
    """One row per (image, model) candidate. mbr/knn: score lists aligned with the
    unique captions of [captions[img][m] for m in models]. -> X, [(img, model)]"""
    global FEATURE_NAMES
    imgs = list(captions)
    texts = [captions[i][m] for i in imgs for m in models]
    emb = sbert.encode(texts, batch_size=256, normalize_embeddings=True,
                       convert_to_numpy=True).reshape(len(imgs), len(models), -1)
    fi = models.index("Florence-2")
    FEATURE_NAMES = [f"is_{m}" for m in models] + [
        "clip", "clip_gap_flor", "clip_gap_best", "cons", "cons_gap_flor",
        "mbr", "mbr_gap_flor", "knn", "knn_gap_flor", "sim_to_flor",
        "length", "generic", "object", "sensitive"]
    rows, index = [], []
    for a, img in enumerate(imgs):
        caps = captions[img]
        uniq = list(dict.fromkeys(caps[m] for m in models))
        clip = np.array([clip_scores[img][caps[m]] for m in models])
        cs = np.array([cons[img][m] for m in models])
        mb = np.array([mbr[img][uniq.index(caps[m])] for m in models])
        kn = np.array([knn[img][uniq.index(caps[m])] for m in models])
        sim_f = emb[a] @ emb[a, fi]
        for b, m in enumerate(models):
            c = caps[m]
            others = [caps[o] for o in models if o != m]
            rows.append([float(b == k) for k in range(len(models))] + [
                clip[b], clip[b] - clip[fi], clip[b] - clip.max(),
                cs[b], cs[b] - cs[fi], mb[b], mb[b] - mb[fi], kn[b], kn[b] - kn[fi],
                float(sim_f[b]), len(clean_caption(c).split()), float(is_generic(c)),
                float(bool(hallucinated(c, detections.get(img, {}), others))),
                float(bool(unconfirmed_sensitive(c, others)))])
            index.append((img, m))
    return np.array(rows), index