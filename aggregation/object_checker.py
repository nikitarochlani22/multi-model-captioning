"""
aggregation/object_checker.py
Object hallucination check with an object detector (DETR, trained on COCO).
1. detect(image)            -> set of COCO objects found in the image
2. mentioned_objects(text)  -> set of COCO objects a caption mentions
3. unsupported(text, found) -> objects the caption mentions but the detector did not find
"""
import re
import torch
from transformers import DetrImageProcessor, DetrForObjectDetection

from models.common import get_device, to_rgb

DETECTOR = "facebook/detr-resnet-50"

# Caption words -> COCO object names (only objects that are easy to check; people are not penalised)
# Multi-word phrases are checked first, so "dirt bike" becomes motorcycle, not bicycle.
PHRASES = {
    "dirt bike": "motorcycle", "dirt bikes": "motorcycle",
    "soccer ball": "sports ball", "tennis ball": "sports ball",
    "teddy bear": "teddy bear", "hot dog": "hot dog",
    # places/activities that contain an object word but are not the object (ignored)
    "ski slope": None, "ski slopes": None, "ski lift": None, "ski resort": None,
    "ski run": None, "skate park": None, "skatepark": None, "bike path": None,
    "bike trail": None, "dog park": None, "ball field": None, "ballpark": None,
}
WORDS = {
    "dog": "dog", "dogs": "dog", "puppy": "dog", "puppies": "dog",
    "cat": "cat", "cats": "cat", "kitten": "cat",
    "horse": "horse", "horses": "horse", "pony": "horse",
    "bird": "bird", "birds": "bird", "duck": "bird", "ducks": "bird",
    "cow": "cow", "cows": "cow", "sheep": "sheep",
    "frisbee": "frisbee", "frisbees": "frisbee",
    "ball": "sports ball", "balls": "sports ball",
    "kite": "kite", "kites": "kite",
    "skateboard": "skateboard", "skateboards": "skateboard",
    "bike": "bicycle", "bikes": "bicycle", "bicycle": "bicycle", "bicycles": "bicycle",
    "motorcycle": "motorcycle", "motorcycles": "motorcycle", "motorbike": "motorcycle",
    "surfboard": "surfboard", "surfboards": "surfboard",
    "ski": "skis", "skis": "skis", "snowboard": "snowboard",
    "car": "car", "cars": "car", "truck": "truck", "bus": "bus",
    "boat": "boat", "boats": "boat",
    "umbrella": "umbrella", "umbrellas": "umbrella",
    "bench": "bench", "benches": "bench", "backpack": "backpack",
    "bottle": "bottle", "chair": "chair", "chairs": "chair",
}


class ObjectChecker:
    def __init__(self, model_id=DETECTOR, threshold=0.5, device=None):
        """threshold: minimum detector confidence. Kept fairly low so faint objects still count as found."""
        self.device = device or get_device()
        self.threshold = threshold
        # revision="no_timm" avoids needing the extra 'timm' library
        self.processor = DetrImageProcessor.from_pretrained(model_id, revision="no_timm")
        self.model = DetrForObjectDetection.from_pretrained(model_id, revision="no_timm")
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def detect(self, image):
        """Return {object_name: highest confidence} for one image."""
        image = to_rgb(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        size = torch.tensor([image.size[::-1]])           # (height, width)
        result = self.processor.post_process_object_detection(
            outputs, target_sizes=size, threshold=self.threshold)[0]
        found = {}
        for score, label in zip(result["scores"], result["labels"]):
            name = self.model.config.id2label[label.item()]
            found[name] = max(found.get(name, 0.0), round(score.item(), 3))
        return found


def mentioned_objects(text):
    """COCO objects mentioned in a caption."""
    text = text.lower()
    objects = set()
    for phrase, obj in PHRASES.items():
        if phrase in text:
            if obj is not None:          # None = ignore this phrase completely
                objects.add(obj)
            text = text.replace(phrase, " ")
    for word in re.findall(r"[a-z]+", text):
        if word in WORDS:
            objects.add(WORDS[word])
    return objects


def unsupported(text, found):
    """Objects the caption mentions that the detector did not find."""
    return mentioned_objects(text) - set(found)