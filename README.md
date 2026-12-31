# Multi-Model Image Captioning with a Learned Ensemble (Flickr8k)

Four pretrained captioners and my own CNN + LSTM describe each image. A per-model refinement step removes
captions that mention objects a detector cannot find, a learned **selector** picks one caption, and a
**confidence score** warns when the models disagree.

**Main result (Flickr8k test, 1,000 images):** the ensemble beats the strongest single model on automatic
metrics, **CIDEr 1.006 vs 0.971** for Florence-2 with the same refinement (+0.034, 95% CI +0.006 to +0.062),
with **0.0% detector-unsupported objects**. A blind human check found the two **about equally good**: most of the
metric gain comes from matching Flickr8k's wording (details below).

![Models vs ensemble](outputs/figures/fig_models_cider.png)

---

## Why an ensemble?

An analysis of the four pretrained models showed that each fails in its own way, and none says when it is unsure:

- **BLIP** sometimes describes only the background ("the sky is cloudy", missing the person).
- **ViT-GPT2** invents objects (21% of its test captions name an object the detector cannot find, often a frisbee).
- **GIT** falls back on generic templates ("a group of people standing next to each other").
- **Florence-2** is the strongest, but still makes errors without any warning.

An oracle that picks the best of the five captions per image reaches CIDEr 1.29 vs 0.97 for the best single model,
so choosing well per image has real headroom.

## How it works

```
image ──► BLIP ─────────┐
      ──► ViT-GPT2 ─────┤   Level 1 (per model)              Level 2 (ensemble)
      ──► GIT ──────────┼─► beam caption + 5 drafts (T 0.7) ─► learned selector (Ridge, 19 features)
      ──► Florence-2 ───┤   CLIP margin rule (δ = 0.03)       + hard rule (no flagged captions)
      ──► CNN+LSTM ─────┘   DETR object check                 ──► final caption + confidence score
          (own model)        sensitive-word check
```

**Level 1 (inside each pretrained model)**
1. **Drafts:** beam search (3 beams) plus 5 sampled drafts at temperature 0.7.
2. **CLIP margin rule:** keep the beam caption unless a draft beats it by more than 0.03 CLIP score (ViT-B/32).
3. **DETR object check:** a caption naming a COCO object that DETR does not detect (threshold 0.3) is replaced,
   unless at least 2 other models mention that object too.
4. **Sensitive-word check:** words such as *blood*, *gun* or *knife* are replaced when no other model uses them.

**Own model: CNN + LSTM with soft attention** (Show, Attend and Tell style)
- Frozen ImageNet ResNet50 CNN encoder (7×7×2048 grid features, transfer learning); soft attention with a gate and a
  1-layer LSTM decoder (512) trained on the 6,091 Flickr8k training images.
- Vocabulary 2,578 words (threshold 5); dropout 0.5, label smoothing 0.1, weight decay 1e-5, flip augmentation with
  left↔right swap, early stopping, beam 3. 6.7 M trainable parameters.
- Val CIDEr: 0.530 (simple) → 0.551 (+ BatchNorm) → **0.632 (attention)**.

**Level 2 (ensemble)**
- 19 features per candidate: model identity, CLIP score, SBERT agreement, MBR (CIDEr against the other candidates),
  kNN pseudo-references (captions of the 10 most similar training images), similarity to Florence-2's caption,
  length, genericness, object / sensitive flags.
- A Ridge regression (trained on the 1,000 validation images) predicts each caption's CIDEr gain over Florence-2;
  the highest prediction wins.
- **Hard rule:** a flagged caption cannot be chosen unless all five are flagged.
- **Confidence:** agreement (SBERT) of the chosen caption with the other four; below 0.47 → "low confidence"
  (the lowest 20% on validation).

---

## Results: Flickr8k test (1,000 images)

| System | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Unsupported objects¹ | Judge CLIPScore² |
|---|---|---|---|---|---|---|---|
| BLIP (beam / level 1) | 0.653 / 0.670 | 0.262 / 0.267 | 0.212 / 0.227 | 0.480 / 0.508 | 0.677 / 0.736 | 2.8% / 0.0% | – / 0.612 |
| ViT-GPT2 (beam / level 1) | 0.628 / 0.640 | 0.185 / 0.182 | 0.205 / 0.212 | 0.464 / 0.470 | 0.500 / 0.551 | 21.2% / 2.9% | – / 0.589 |
| GIT (beam / level 1) | 0.692 / 0.696 | 0.254 / 0.256 | 0.242 / 0.249 | 0.508 / 0.517 | 0.771 / 0.798 | 5.6% / 1.0% | – / 0.666 |
| Florence-2 (beam / level 1) | 0.732 / 0.742 | 0.298 / 0.300 | 0.275 / 0.280 | 0.552 / 0.562 | 0.943 / 0.971 | 3.0% / 1.0% | 0.654 / 0.680 |
| CNN + LSTM, simple (+ BatchNorm) | 0.618 | 0.214 | 0.210 | 0.461 | 0.539 | – | – |
| CNN + LSTM + attention (own) | 0.631 | 0.226 | 0.223 | 0.480 | 0.604 | – | 0.557 |
| **Ensemble (selector + hard rule)** | **0.763** | **0.321** | **0.280** | **0.569** | **1.006** | **0.0%** | 0.675 |
| Oracle (uses the answers) | 0.827 | 0.416 | 0.312 | 0.625 | 1.287 | – | – |
| Human (1 caption vs the other 4) | 0.643 | 0.218 | 0.252 | 0.497 | 0.819 | – | 0.672 |

¹ Captions naming a COCO object that DETR does not detect (same detector as level 1, so partly by construction).
A manual spot-check confirmed 9 of 10 ViT-GPT2 flags but only 4 of 9 Florence-2 flags (the rest were detector misses).
² CLIPScore with a larger, separate CLIP (ViT-L/14), 2.5·max(cos, 0).

Full tables: `outputs/metrics/test_full_results.csv`, `test_judge_clip.csv`, `ablation_level1_test.csv`.

| | |
|---|---|
| ![Hallucination](outputs/figures/fig_hallucination.png) | ![Confidence](outputs/figures/fig_confidence.png) |
| ![Ablation](outputs/figures/fig_ablation.png) | ![Training](outputs/figures/fig_cnn_lstm_training.png) |

### Main findings
- **The ensemble is the best system on automatic metrics.** Against Florence-2 with the same level-1 refinement:
  +0.034 CIDEr (95% CI +0.006 to +0.062); against the off-the-shelf Florence-2: +0.063.
- **Level 1 helps every model:** CIDEr +3% to +10%; captions with unsupported objects drop sharply
  (ViT-GPT2 21.2% → 2.9%).
- **Confidence works:** flagged captions (20%) score CIDEr 0.715, the rest 1.077.
- **The own CNN + LSTM matters most in the ensemble** (ablation: −0.014 CIDEr without it), mainly through its
  Flickr8k-style wording.
- **SHAP** (exact for the linear selector): decisions are driven by how a candidate differs from Florence-2's caption
  (similarity, CLIP, kNN and MBR gaps) and by a learned model prior.
- **Padding** images to a square helps BLIP (+16% CIDEr on val) but hurts GIT and ViT-GPT2 (reported as a finding).

| | |
|---|---|
| ![SHAP](outputs/figures/fig_shap_importance.png) | ![Examples](outputs/figures/fig_examples.png) |

Qualitative examples (right): "better", "same" and "worse" were chosen for clarity among pairs where both blind
judges agreed; the level-1 example is a manually confirmed invented object.

### Blind human check
45 real switches (cases where the ensemble chose a different caption than Florence-2), captions normalised,
A/B order randomised, judged against the image only, by the author and independently by an AI model (Claude) as a
second rater (agreement 82%, Cohen's κ = 0.73).

| Judge | Ensemble better | Same | Florence-2 better | Sign test |
|---|---|---|---|---|
| Author | 12 | 15 | 18 | p = 0.36 |
| AI second rater | 14 | 16 | 15 | p = 1.00 |

No significant difference in visible quality: the CIDEr gain mostly reflects closer matching of Flickr8k's wording.
Switches to GIT were mostly judged better or equal; switches to the CNN + LSTM mostly worse.

### Generalization: Flickr30k (1,000 images, no Flickr8k overlap)

| System | CIDEr | vs Florence-2 L1 (95% CI) | Unsupported objects |
|---|---|---|---|
| Florence-2 (level 1) | 0.718 | – | 0.5% |
| Ensemble, Flickr8k selector (no retuning) | 0.707 | −0.011 (−0.027 to +0.004) | 0.0% |
| Ensemble, selector re-trained on Flickr30k (5-fold CV) | 0.713 | −0.005 (−0.018 to +0.007) | 0.0% |

- Level 1 still improves every model (e.g. Florence-2 0.687 → 0.718).
- The ensemble ties Florence-2: its Flickr8k gain depends on Flickr8k-specific clues (the Flickr8k-trained CNN + LSTM
  and kNN captions). Re-training the selector makes it keep Florence-2 more often (83%) but finds no reliable gain.
- The confidence signal transfers once its threshold is re-calibrated (flagged 20%: CIDEr 0.500 vs 0.766).

---

## Project structure

```
data_loader.py            dataset paths, caption cleaning, splits (FLICKR8K_DIR / CAPTION_OUTPUT_DIR env vars)
generate_captions.py      4 pretrained models: beam captions + sampled drafts
detect_objects.py         DETR detections
score_candidates.py       CLIP scores (chooser B/32, judge L/14)
metrics.py                BLEU, METEOR, ROUGE-L, CIDEr, per-image CIDEr, diversity
evaluate.py               one-command final evaluation from the saved files
aggregation/              level1.py (margin rule, DETR and sensitive checks), ensemble.py (features, MBR, kNN),
                          clip_scorer.py, object_checker.py
models/                   wrappers for BLIP, ViT-GPT2, GIT, Florence-2; cnn_lstm/ (vocab, dataset, model,
                          model_attention, features, train, caption)
notebooks/                01_eda.ipynb, test.ipynb (validation + test analysis), flickr30k.ipynb
outputs/                  splits, captions, metrics, figures, saved selector (models/selector_ridge.joblib)
```

## How to run

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

METEOR (pycocoevalcap) needs Java. Dataset: Flickr8k from Kaggle in `data/flickr8k/` (`Images/` + `captions.txt`),
or set `FLICKR8K_DIR`. The split (6,091 / 1,000 / 1,000, seed 42) is in `outputs/splits.json`.

### Reproduce the final evaluation (CPU, a few minutes)
All captions, drafts, CLIP scores, detections and embeddings are saved in `outputs/`, so the final results can be
recomputed with one command, without images or a GPU:

```bash
python evaluate.py                       # Flickr8k test: full table, CI vs Florence-2, picks, confidence
python evaluate.py --dir outputs/flickr30k/f30k_outputs --refs outputs/flickr30k/f30k_outputs/captions_clean.json \
       --cnn-lstm outputs/flickr30k/f30k_outputs/cnn_lstm_attn_test.json --name flickr30k
```

It prints a self-check (share of final captions identical to the saved run) and writes
`outputs/metrics/eval_<name>_<split>.csv`. Development, validation tuning and the extra analyses
(blind check, SHAP, ablations, figures) are in `notebooks/test.ipynb` and `notebooks/flickr30k.ipynb`.

### Regenerate the inputs (GPU recommended)
These steps ran on Kaggle T4 GPUs in the notebooks `multi-model-captioning-run` (captions, drafts, DETR),
`cnn-lstm-run` and `cnn-lstm-attention-run` (CNN + LSTM features and training) and `flickr30k-run` (Flickr30k).

```bash
# pretrained models
python generate_captions.py --split test --candidates 5 --temperature 0.7
python detect_objects.py --split test
python score_candidates.py --split test

# CNN + LSTM with attention
python -m models.cnn_lstm.features --split train --grid
python -m models.cnn_lstm.train --arch attention
python -m models.cnn_lstm.caption --arch attention --weights outputs/cnn_lstm/attn_t5_s1/best_cider.pt \
       --vocab outputs/vocab_t5.json --features outputs/features/resnet50_test.pt --out outputs/cnn_lstm_attn_test.json
```

Model weights (`*.pt`) are not in the repository because of their size.

## Limitations
- The metric gain over Florence-2 is mostly about Flickr8k wording; humans saw no clear quality difference.
- The unsupported-object rate uses the same detector as the correction step and covers COCO classes only;
  wrong non-COCO details (e.g. a newspaper called a flag) are not caught.
- The human check is small (45 pairs) with one human judge; the second rater is an AI model.
- The selector's gain does not transfer to Flickr30k.

## Future work
Fine-tuning Florence-2 on the target dataset; a style model (CNN + LSTM) trained on the target dataset; padded BLIP
inside the ensemble; restricting low-quality switches; LLM-based caption fusion; open-vocabulary detectors
(OWLv2, Grounding DINO).

## Data and acknowledgements
Flickr8k and Flickr30k are used for research and education only, under their original terms. No dataset images are
redistributed in this repository (the example figure shows a few test images for illustration); cleaned caption files
and model outputs are included so the evaluation can be reproduced. Pretrained models from Hugging Face: Salesforce BLIP, nlpconnect ViT-GPT2,
Microsoft GIT and Florence-2, OpenAI CLIP, Facebook DETR, Sentence-Transformers all-MiniLM-L6-v2;
pycocoevalcap for metrics.
