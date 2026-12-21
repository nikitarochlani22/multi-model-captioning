"""
aggregation/level1.py
Level 1: improve each model's caption using its own drafts.
Rule: keep the beam caption unless a draft beats it by more than delta
on the chooser CLIP score (the DETR correction is added in step 5a.3).
"""


def margin_select(beam_cap, drafts, scores, delta):
    """scores: {caption text: CLIP score} for this image."""
    if not drafts:
        return beam_cap
    best = max(drafts, key=lambda c: scores[c])
    if scores[best] - scores[beam_cap] > delta:
        return best
    return beam_cap


def select_split(beam, cands, scores, model, delta):
    """beam {img: {model: caption}}, cands {img: {model: [drafts]}}, scores {img: {text: score}}
    -> {img: chosen caption} for one model."""
    return {img: margin_select(beam[img][model], cands[img][model], scores[img], delta)
            for img in beam}



# ---------- Step 5a.3: DETR targeted correction ----------
from aggregation.object_checker import mentioned_objects, unsupported


def hallucinated(caption, found, other_captions, min_votes=2):
    """Objects in `caption` that DETR did not find AND fewer than `min_votes`
    other models mention (consensus override for objects DETR misses)."""
    bad = []
    for obj in unsupported(caption, found):
        votes = sum(obj in mentioned_objects(c) for c in other_captions)
        if votes < min_votes:
            bad.append(obj)
    return bad


def detector_correct(chosen, beam_cap, drafts, scores, found, other_captions):
    """If `chosen` has a hallucinated object, switch to the best-CLIP candidate without one."""
    if not hallucinated(chosen, found, other_captions):
        return chosen
    clean = [c for c in [beam_cap] + list(drafts)
             if not hallucinated(c, found, other_captions)]
    if not clean:
        return chosen
    return max(clean, key=lambda c: scores[c])


def level1_split(beam, cands, scores, detections, model, delta,
                 use_detector=True, use_sensitive=False):
    """Full level-1 rule for one model: margin rule -> DETR correction -> sensitive-word check."""
    out = {}
    for img in beam:
        b, d = beam[img][model], cands[img][model]
        others = [c for m, c in beam[img].items() if m != model]
        found = detections.get(img, {})
        chosen = margin_select(b, d, scores[img], delta)
        if use_detector:
            chosen = detector_correct(chosen, b, d, scores[img], found, others)
        if use_sensitive:
            chosen = sensitive_correct(chosen, b, d, scores[img], found, others)
        out[img] = chosen
    return out


# ---------- Step 5a.4: sensitive-word check ----------
from data_loader import clean_caption

SENSITIVE = {
    "naked", "nude", "topless", "undressed",        # nudity
    "blood", "bloody", "dead", "corpse", "injured", "severed", "decapitated",  # injury / death
    "gun", "guns", "rifle", "pistol", "weapon", "knife",  # weapons
    "drunk",
}


def sensitive_words(caption):
    return sorted(set(clean_caption(caption).split()) & SENSITIVE)


def unconfirmed_sensitive(caption, other_captions, min_votes=1):
    """Sensitive words that no other model (fewer than min_votes) also uses."""
    return [w for w in sensitive_words(caption)
            if sum(w in sensitive_words(c) for c in other_captions) < min_votes]


def sensitive_correct(chosen, beam_cap, drafts, scores, found, other_captions):
    """If `chosen` has an unconfirmed sensitive word, switch to the best-CLIP
    candidate with no unconfirmed sensitive word and no hallucinated object."""
    if not unconfirmed_sensitive(chosen, other_captions):
        return chosen
    clean = [c for c in [beam_cap] + list(drafts)
             if not unconfirmed_sensitive(c, other_captions)
             and not hallucinated(c, found, other_captions)]
    if not clean:
        return chosen
    return max(clean, key=lambda c: scores[c])


# ---------- Person-word check (age / gender), idea from the manual check ----------
PERSON_GROUPS = {
    "adult male": {"man", "men", "guy", "guys"},
    "adult female": {"woman", "women", "lady", "ladies"},
    "child": {"boy", "boys", "girl", "girls", "child", "children", "kid", "kids", "baby", "toddler"},
}


def person_groups(caption):
    words = set(clean_caption(caption).split())
    return {g for g, ws in PERSON_GROUPS.items() if words & ws}


def unconfirmed_person(caption, other_captions, min_votes=2):
    """Person groups in `caption` that fewer than `min_votes` other models also use."""
    return [g for g in person_groups(caption)
            if sum(g in person_groups(c) for c in other_captions) < min_votes]