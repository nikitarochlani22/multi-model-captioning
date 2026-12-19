"""
models/git_model.py
Wrapper for GIT (microsoft/git-base-coco).
Usage:
    captioner = GITCaptioner()
    captions = captioner.generate([pil_image1, pil_image2])
"""
import torch
from transformers import AutoProcessor, AutoModelForCausalLM

from models.common import get_device, to_rgb, pad_to_square, NUM_BEAMS, MAX_NEW_TOKENS


class GITCaptioner:
    name = "GIT"
    model_id = "microsoft/git-base-coco"

    def __init__(self, device=None, pad=False):
        """
        device: "cuda", "xpu" or "cpu" (auto-detected if None)
        pad:    True = pad images to square first (optional padding experiment)
        """
        self.device = device or get_device()
        self.pad = pad
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, images, num_candidates=1, sample=False, top_p=0.9, temperature=1.0):
        """
        Caption a list of PIL images.
        num_candidates=1 -> list of strings (one caption per image, same as before)
        num_candidates=k -> list of lists (k captions per image)
        sample=False     -> beam search (top-k beams, similar to each other)
        sample=True      -> nucleus sampling (k more varied captions; set a seed to repeat results)
        """
        images = [to_rgb(img) for img in images]
        if self.pad:
            images = [pad_to_square(img) for img in images]

        pixel_values = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        if sample:
            gen_args = dict(do_sample=True, top_p=top_p, temperature=temperature, num_beams=1)
        else:
            gen_args = dict(num_beams=max(NUM_BEAMS, num_candidates))
        output_ids = self.model.generate(
            pixel_values=pixel_values,
            num_return_sequences=num_candidates,
            max_new_tokens=MAX_NEW_TOKENS,
            **gen_args,
        )
        captions = [c.strip() for c in self.processor.batch_decode(output_ids, skip_special_tokens=True)]
        if num_candidates == 1:
            return captions
        return [captions[i:i + num_candidates] for i in range(0, len(captions), num_candidates)]

# ---------- Quick test: python -m models.git_model ----------
if __name__ == "__main__":
    import os
    import time
    from PIL import Image
    from data_loader import load_splits, load_clean_captions, IMAGES_DIR

    splits = load_splits()
    refs = load_clean_captions()
    test_images = splits["test"][:3]          # same 3 images as BLIP and ViT-GPT2

    captioner = GITCaptioner()
    ip = captioner.processor.image_processor
    print("Device:", captioner.device)
    print("Image preprocessing:", ip.__class__.__name__)
    print("  resize:", ip.size)
    print("  centre crop:", getattr(ip, "do_center_crop", None), getattr(ip, "crop_size", None))

    images = [Image.open(os.path.join(IMAGES_DIR, name)) for name in test_images]
    start = time.time()
    captions = captioner.generate(images)
    elapsed = time.time() - start

    for name, cap in zip(test_images, captions):
        print(f"\n{name}")
        print("  GIT      :", cap)
        print("  Human #1 :", refs[name][0])
    print(f"\nTime for {len(images)} images: {elapsed:.1f} s ({elapsed / len(images):.1f} s per image)")