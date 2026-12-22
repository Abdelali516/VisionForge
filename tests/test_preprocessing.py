import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from data.dataloader import VOCDataset
from data.preprocessing import VOCPreprocessor


# Initialize dataset and preprocessor
dataset = VOCDataset(split="train")
preprocessor = VOCPreprocessor()

# Load one sample
image, target = dataset[0]

# Apply preprocessing
image, target = preprocessor(image, target)


# Test image shape
assert image.shape == (3, 640, 640), \
    f"Unexpected image shape: {image.shape}"

# Test image values
assert image.min() >= 0.0 and image.max() <= 1.0, \
    "Image values are outside the [0, 1] range"

# Test bounding box shape
assert target["boxes"].shape[1] == 4, \
    f"Unexpected bounding box shape: {target['boxes'].shape}"

# Test bounding box boundaries
boxes = target["boxes"]

assert torch.all(boxes[:, 0] >= 0), "xmin is outside the image"
assert torch.all(boxes[:, 1] >= 0), "ymin is outside the image"
assert torch.all(boxes[:, 2] <= 640), "xmax is outside the image"
assert torch.all(boxes[:, 3] <= 640), "ymax is outside the image"

print("All preprocessing tests passed!")
