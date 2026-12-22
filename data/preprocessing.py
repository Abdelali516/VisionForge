from pathlib import Path
import json
from PIL import Image
import torch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG = ROOT_DIR / "config.json"

with open (CONFIG, "r") as f:
    config=json.load(f)

IMAGE_SIZE=config["IMAGE_SIZE"]

class VOCPreprocessor:
    def __init__(self, image_size=IMAGE_SIZE):

        self.image_size=image_size

    def __call__(self, image, target):

        original_width, original_height = image.size

        scale=min(
            self.image_size / original_width,
            self.image_size / original_height
        )

        new_width = int( original_width * scale)
        new_height = int( original_height * scale)

        image=image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        pad_x = (self.image_size - new_width) // 2
        pad_y = (self.image_size - new_height) // 2

        canvas=Image.new(
            "RGB",
            (self.image_size, self.image_size),
            (114, 114, 114)
        )

        canvas.paste(image, (pad_x, pad_y))

        boxes=torch.tensor(
            target["boxes"],
            dtype=torch.float32
        ).reshape(-1, 4)

        boxes[:, (0,2)] = boxes[:, (0,2)] * scale + pad_x
        boxes[:, (1,3)] = boxes[:, (1,3)] * scale + pad_y

        image_array=np.array(canvas, dtype=np.float32) / 255.0

        image_tensor=torch.from_numpy(image_array).permute(2,0,1)

        target=target.copy()
        target["boxes"]=boxes

        return image_tensor, target


