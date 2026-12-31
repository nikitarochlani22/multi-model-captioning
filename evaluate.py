"""
evaluate.py
One-command evaluation of the final system from saved files (no notebook, no images, no GPU):
level 1 for the 4 pretrained models -> CNN+LSTM captions -> 19 selector features -> saved Ridge
selector + hard rule -> confidence -> full metrics + paired bootstrap CI against Florence-2.

Flickr8k test (default):
    python evaluate.py
Flickr30k (files from the flickr30k-run Kaggle notebook):
    python evaluate.py --dir outputs/flickr30k/f30k_outputs --refs outputs/flickr30k/f30k_outputs/captions_clean.json ^
                       --cnn-lstm outputs/flickr30k/f30k_outputs/cnn_lstm_attn_test.json --name flickr30k
"""
import argparse
import json
import os
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd

import aggregation.ensemble as ens
import aggregation.level1 as l1
import metrics as mt
from data_loader import OUTPUT_DIR, load_clean_captions, load_splits

MODELS = ["BLIP", "ViT-GPT2", "GIT", "Florence-2"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description="Evaluate the final captioning ensemble from saved files.")
    p.add_argument("--split", default="test")
    p.add_argument("--dir", default=OUTPUT_DIR, help="folder with captions, drafts, CLIP scores, detections, embeddings")
    p.add_argument("--refs", default=None, help="human captions json (default: Flickr8k captions_clean.json)")
    p.add_argument("--cnn-lstm", default=None, help="CNN+LSTM captions json (default: outputs/cnn_lstm/<run>/captions_<split>.json)")
    p.add_argument("--models-dir", default=os.path.join(OUTPUT_DIR, "models"), help="saved selector + confidence settings")
    p.add_argument("--name", default="flickr8k", help="label used in the output file names")
    p.add_argument("--boot", type=int, default=2000, help="bootstrap resamples for the CI")
    args = p.parse_args()
    t0 = time.time()
    D, S = args.dir, args.split

    # ---------- saved settings (all chosen on Flickr8k validation) ----------
    saved = joblib.load(os.path.join(args.models_dir, "selector_ridge.joblib"))
    conf_cfg = load(os.path.join(args.models_dir, "confidence.json"))
    MODELS5 = saved["models"]
    T, DELTA = saved["level1"]["T"], saved["level1"]["delta"]
    print(f"Settings: level 1 T={T}, delta={DELTA} | selector on {len(saved['features'])} features | "
          f"confidence threshold {conf_cfg['threshold_low']:.3f}")

    # ---------- inputs ----------
    refs = load(args.refs) if args.refs else load_clean_captions()
    beam = load(os.path.join(D, f"captions_{S}.json"))
    cands = load(os.path.join(D, f"captions_{S}_cands_t{T}.json"))
    clip = load(os.path.join(D, f"clip_scores_{S}_chooser.json"))
    det = load(os.path.join(D, f"detections_{S}_t0.3.json"))
    lstm_path = args.cnn_lstm or os.path.join(OUTPUT_DIR, "cnn_lstm", saved["cnn_lstm_run"], f"captions_{S}.json")
    lstm = load(lstm_path)
    judge_path = os.path.join(D, f"clip_scores_{S}_judge.json")
    judge = load(judge_path) if os.path.exists(judge_path) else None

    # ---------- 1. level 1 + CNN+LSTM ----------
    level1 = {img: {} for img in beam}
    for m in MODELS:
        for img, c in l1.level1_split(beam, cands, clip, det, m, DELTA, use_sensitive=True).items():
            level1[img][m] = c
    for img in beam:
        level1[img]["CNN+LSTM"] = lstm[img]
    missing = [i for i in beam if lstm[i] not in clip[i]]
    if missing:
        raise SystemExit(f"{len(missing)} CNN+LSTM captions have no CLIP score: run score_candidates.py with --extra {lstm_path}")
    imgs = list(level1)
    n, nm = len(imgs), len(MODELS5)
    print(f"Level 1 done for {n} images ({time.time() - t0:.0f} s)")

    # ---------- 2. clues for every candidate ----------
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer(ens.SBERT)
    cons = ens.consensus_scores(level1, MODELS5, sbert)
    pools = {i: [level1[i][m] for m in MODELS5] for i in imgs}
    mbr = ens.mbr_scores(pools)
    emb = np.load(os.path.join(D, f"clip_img_{S}.npy"))
    names_path = os.path.join(D, f"clip_img_{S}_names.json")
    if os.path.exists(names_path):                               # row order saved with the embeddings
        names = load(names_path)
        emb = emb[[names.index(i) for i in imgs]]
    emb_train = np.load(os.path.join(OUTPUT_DIR, "clip_img_train.npy"))
    train_names, refs8 = load_splits()["train"], load_clean_captions()   # kNN always uses Flickr8k train captions
    knn = ens.ref_scores(pools, ens.knn_pseudo_refs(emb, imgs, emb_train, train_names, refs8, k=saved["knn_k"]))
    X, _ = ens.selector_features(level1, MODELS5, clip, cons, mbr, knn, sbert, det)
    fn = ens.FEATURE_NAMES
    assert fn == saved["features"], "feature mismatch with the saved selector"
    print(f"Features built ({time.time() - t0:.0f} s)")

    # ---------- 3. saved selector + hard rule + confidence ----------
    pred = saved["model"].predict(X).reshape(n, nm)
    flags = (X[:, fn.index("object")] + X[:, fn.index("sensitive")]).reshape(n, nm) > 0
    pred[flags & ~flags.all(axis=1, keepdims=True)] = -np.inf
    pick = pred.argmax(axis=1)
    final = {}
    for k, img in enumerate(imgs):
        m = MODELS5[pick[k]]
        conf = cons[img][m]
        final[img] = {"caption": level1[img][m], "model": m, "confidence": round(float(conf), 3),
                      "low_confidence": bool(conf < conf_cfg["threshold_low"])}

    saved_final = os.path.join(D, f"captions_{S}_final.json")
    if os.path.exists(saved_final):                              # self-check against the earlier run
        old = load(saved_final)
        same = np.mean([old[i]["caption"] == final[i]["caption"] for i in imgs if i in old])
        print(f"Self-check: {100 * same:.1f}% of final captions identical to {os.path.basename(saved_final)}")
    os.makedirs(os.path.join(OUTPUT_DIR, "metrics"), exist_ok=True)
    with open(os.path.join(D, f"captions_{S}_final_eval.json"), "w") as f:
        json.dump(final, f, indent=1)

    # ---------- 4. metrics ----------
    def halluc(caps):
        return 100 * np.mean([bool(l1.hallucinated(c, det.get(i, {}), [x for x in level1[i].values() if x != c]))
                              for i, c in caps.items()])

    def judge_score(caps):
        if judge is None:
            return np.nan
        vals = [2.5 * max(judge[i][c], 0) for i, c in caps.items() if c in judge[i]]
        return float(np.mean(vals)) if vals else np.nan

    pic = {m: mt.per_image_cider({i: level1[i][m] for i in imgs}, refs) for m in MODELS5}
    P = np.array([[pic[m][i] for m in MODELS5] for i in imgs])
    systems = {}
    for m in MODELS:
        systems[f"{m} (beam)"] = {i: beam[i][m] for i in imgs}
        systems[f"{m} (level 1)"] = {i: level1[i][m] for i in imgs}
    systems["CNN+LSTM + attention"] = {i: level1[i]["CNN+LSTM"] for i in imgs}
    systems["ENSEMBLE: learned selector + hard rule"] = {i: final[i]["caption"] for i in imgs}
    systems["Oracle (uses the answers)"] = {i: level1[i][MODELS5[k]] for i, k in zip(imgs, P.argmax(axis=1))}

    rows = []
    for name, caps in systems.items():
        rows.append(dict(system=name, **mt.full_scores(caps, refs), unsupported_obj_pct=halluc(caps),
                         judge_CLIPScore=judge_score(caps)))
        print(f"  scored: {name}")
    table = pd.DataFrame(rows)
    out_csv = os.path.join(OUTPUT_DIR, "metrics", f"eval_{args.name}_{S}.csv")
    table.to_csv(out_csv, index=False)

    fi = MODELS5.index("Florence-2")
    chosen, flo = P[np.arange(n), pick], P[:, fi]
    diff = chosen - flo
    rng = np.random.default_rng(1)
    boots = [rng.choice(diff, n).mean() for _ in range(args.boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    low = np.array([final[i]["low_confidence"] for i in imgs])

    pd.set_option("display.width", 250)
    print("\n" + table.round(3).to_string(index=False))
    print(f"\nEnsemble vs Florence-2 (level 1): {diff.mean():+.3f} CIDEr (95% CI {lo:+.3f} to {hi:+.3f})")
    print("Picks:", dict(Counter(final[i]["model"] for i in imgs).most_common()))
    print(f"Low confidence: {100 * low.mean():.0f}% of images | mean CIDEr high {chosen[~low].mean():.3f} "
          f"vs low {chosen[low].mean():.3f}")
    print(f"\nSaved: {out_csv}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
