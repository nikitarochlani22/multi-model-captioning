"""
aggregation/clip_scorer.py
Scores how well captions match an image using CLIP.
Used for (1) choosing the best candidate caption within a model, and
(2) later, choosing the best caption across models (ensemble).
Usage:
    scorer = ClipScorer()                       # ViT-B/32 = the "chooser"
    best, scores = scorer.pick_best(image, ["caption 1", "caption 2"])
"""
import torch
from transformers import CLIPModel, CLIPProcessor

from models.common import get_device, to_rgb

CHOOSER_CLIP = "openai/clip-vit-base-patch32"     # used to pick captions
JUDGE_CLIP = "openai/clip-vit-large-patch14"      # different model, used only to evaluate (CLIPScore)


class ClipScorer:
    def __init__(self, model_id=CHOOSER_CLIP, device=None):
        self.device = device or get_device()
        self.model_id = model_id
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def score(self, image, texts):
        """Cosine similarity between ONE image and each text (higher = better match)."""
        inputs = self.processor(text=texts, images=[to_rgb(image)], return_tensors="pt",
                                padding=True, truncation=True).to(self.device)
        out = self.model(**inputs)
        cos = (out.text_embeds @ out.image_embeds.T).squeeze(-1)   # embeddings are already normalized
        return cos.tolist()

    def pick_best(self, image, texts):
        """Return (best text, list of scores)."""
        scores = self.score(image, texts)
        best_index = max(range(len(texts)), key=lambda k: scores[k])
        return texts[best_index], scores