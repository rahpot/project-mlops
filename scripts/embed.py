import os

import torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor


class CLIPEncoder:
    def __init__(self):
        model_path = os.environ["CLIP_MODEL_DIR"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = CLIPModel.from_pretrained(model_path, local_files_only=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def encode(self, paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        pixels = self.processor(images=images, return_tensors="pt").pixel_values
        features = self.model.get_image_features(pixel_values=pixels.to(self.device))
        return torch.nn.functional.normalize(features.float(), dim=1).cpu().numpy()
