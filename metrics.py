"""
metrics.py
Caption metrics against the cleaned human references.
BLEU-4 and CIDEr are fast (pure Python); METEOR needs Java and is slower, so it's optional.
"""
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor

from data_loader import clean_caption


def score_captions(preds, refs, meteor=False):
    """preds {img: caption}, refs {img: [5 clean human captions]} -> {metric: value}"""
    gts = {img: refs[img] for img in preds}
    res = {img: [clean_caption(c) or "a"] for img, c in preds.items()}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, _ = Cider().compute_score(gts, res)
    out = {"BLEU-4": bleu[3], "CIDEr": cider}
    if meteor:
        out["METEOR"], _ = Meteor().compute_score(gts, res)
    out["length"] = sum(len(r[0].split()) for r in res.values()) / len(res)
    return out


def per_image_cider(preds, refs):
    """{img: caption} -> {img: CIDEr of that single caption} (used for the Oracle)."""
    gts = {img: refs[img] for img in preds}
    res = {img: [clean_caption(c) or "a"] for img, c in preds.items()}
    _, scores = Cider().compute_score(gts, res)
    return dict(zip(gts.keys(), scores))



def full_scores(preds, refs):
    """All standard caption metrics + diversity, for the final results table."""
    from pycocoevalcap.rouge.rouge import Rouge
    gts = {img: refs[img] for img in preds}
    res = {img: [clean_caption(c) or "a"] for img, c in preds.items()}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    out = {f"BLEU-{k + 1}": bleu[k] for k in range(4)}
    out["METEOR"], _ = Meteor().compute_score(gts, res)
    out["ROUGE-L"], _ = Rouge().compute_score(gts, res)
    out["CIDEr"], _ = Cider().compute_score(gts, res)
    caps = [r[0] for r in res.values()]
    out["length"] = sum(len(c.split()) for c in caps) / len(caps)
    out["unique %"] = 100 * len(set(caps)) / len(caps)
    out["vocab"] = len({w for c in caps for w in c.split()})
    return out