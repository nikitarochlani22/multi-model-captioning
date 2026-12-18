"""
models/common.py
Shared settings and helpers for all caption-generation wrappers.
"""
import torch
from PIL import Image

# ---------- Generation settings (same for every model -> fair comparison) ----------
NUM_BEAMS = 3          # beam search width
MAX_NEW_TOKENS = 30    # EDA: >99% of human captions are <= 23 words


def get_device():
    """Use the GPU if available (Kaggle), otherwise the CPU (your laptop)."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def to_rgb(image):
    """Make sure an image is RGB (handles grayscale or transparent PNGs, e.g. from the demo)."""
    return image.convert("RGB") if image.mode != "RGB" else image


def pad_to_square(image, fill=(124, 116, 104)):
    """
    Add borders so the image becomes square without distortion.
    fill = average ImageNet colour, so the border is close to 'nothing' after normalization.
    Used only for the optional padding experiment.
    """
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas