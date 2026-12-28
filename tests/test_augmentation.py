import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import random
import torch
from PIL import Image
from data.augmentation import VOCAugmentation


# --------------------------------------------------
# Helper: Create a synthetic image and target
# --------------------------------------------------

def create_sample():

    image = Image.new(
        "RGB",
        (640, 640),
        (100, 100, 100)
    )

    target = {
        "boxes": torch.tensor(
            [[100, 100, 200, 200]],
            dtype=torch.float32
        ),
        "labels": torch.tensor([1]),
        "difficult": torch.tensor([0]),
        "truncated": torch.tensor([0])
    }

    return image, target


# --------------------------------------------------
# Test 1: Horizontal Flip
# --------------------------------------------------

def test_horizontal_flip():

    image, target = create_sample()

    augmentation = VOCAugmentation(
        horizontal_flip_prob=1.0,
        vertical_flip_prob=0.0,
        crop_prob=0.0,
        scale_range=(1.0, 1.0),
        translation_prob=0.0,
        color_jitter_prob=0.0
    )

    image, target = augmentation(image, target)

    expected = torch.tensor(
        [[440, 100, 540, 200]],
        dtype=torch.float32
    )

    assert torch.equal(target["boxes"], expected)

    print("Horizontal flip: PASSED")


# --------------------------------------------------
# Test 2: Vertical Flip
# --------------------------------------------------

def test_vertical_flip():

    image, target = create_sample()

    augmentation = VOCAugmentation(
        horizontal_flip_prob=0.0,
        vertical_flip_prob=1.0,
        crop_prob=0.0,
        scale_range=(1.0, 1.0),
        translation_prob=0.0,
        color_jitter_prob=0.0
    )

    image, target = augmentation(image, target)

    expected = torch.tensor(
        [[100, 440, 200, 540]],
        dtype=torch.float32
    )

    assert torch.equal(target["boxes"], expected)

    print("Vertical flip: PASSED")


# --------------------------------------------------
# Test 3: Cropping
# --------------------------------------------------

def test_cropping():

    image, target = create_sample()

    augmentation = VOCAugmentation(
        horizontal_flip_prob=0.0,
        vertical_flip_prob=0.0,
        crop_prob=1.0,
        crop_scale_range=(0.8, 0.8),
        min_crop_visibility=0.25,
        scale_range=(1.0, 1.0),
        translation_prob=0.0,
        color_jitter_prob=0.0
    )

    # Make the crop deterministic.
    original_randint = random.randint

    def fixed_randint(a, b):
        return 0

    random.randint = fixed_randint

    try:
        image, target = augmentation(image, target)
    finally:
        random.randint = original_randint

    assert image.size == (640, 640)

    assert target["boxes"].shape[1] == 4

    assert len(target["boxes"]) == len(target["labels"])

    print("Cropping: PASSED")


# --------------------------------------------------
# Test 4: Scaling
# --------------------------------------------------

# --------------------------------------------------
# Test 4: Scaling
# --------------------------------------------------

def test_scaling():

    image, target = create_sample()

    augmentation = VOCAugmentation(
        horizontal_flip_prob=0.0,
        vertical_flip_prob=0.0,
        crop_prob=0.0,
        scale_range=(1.2, 1.2),
        translation_prob=0.0,
        color_jitter_prob=0.0
    )

    image, target = augmentation(image, target)

    expected = torch.tensor(
        [[56, 56, 176, 176]],
        dtype=torch.float32
    )

    assert image.size == (640, 640)

    assert torch.equal(target["boxes"], expected)

    print("Scaling: PASSED")

# --------------------------------------------------
# Test 5: Translation
# --------------------------------------------------

def test_translation():

    image, target = create_sample()

    augmentation = VOCAugmentation(
        horizontal_flip_prob=0.0,
        vertical_flip_prob=0.0,
        crop_prob=0.0,
        scale_range=(1.0, 1.0),
        translation_prob=1.0,
        translation_range=0.1,
        color_jitter_prob=0.0
    )

    # Force dx = 10 and dy = 20.
    original_randint = random.randint

    def fixed_randint(a, b):
        if a == -64:
            return 10
        if a == -64 and b == 64:
            return 20
        return 10

    random.randint = fixed_randint

    try:
        image, target = augmentation(image, target)
    finally:
        random.randint = original_randint

    expected = torch.tensor(
        [[110, 110, 210, 210]],
        dtype=torch.float32
    )

    assert torch.equal(target["boxes"], expected)

    print("Translation: PASSED")


# --------------------------------------------------
# Test 6: Color Jitter
# --------------------------------------------------

def test_color_jitter():

    image, target = create_sample()

    original_boxes = target["boxes"].clone()

    augmentation = VOCAugmentation(
        horizontal_flip_prob=0.0,
        vertical_flip_prob=0.0,
        crop_prob=0.0,
        scale_range=(1.0, 1.0),
        translation_prob=0.0,
        color_jitter_prob=1.0,
        brightness=0.5,
        contrast=0.5,
        saturation=0.5
    )

    image, target = augmentation(image, target)

    assert image.size == (640, 640)

    assert torch.equal(target["boxes"], original_boxes)

    print("Color jitter: PASSED")


# --------------------------------------------------
# Test 7: Metadata Synchronization
# --------------------------------------------------

def test_metadata_synchronization():

    image, target = create_sample()

    target["boxes"] = torch.tensor(
        [
            [100, 100, 200, 200],
            [300, 300, 400, 400]
        ],
        dtype=torch.float32
    )

    target["labels"] = torch.tensor([1, 2])
    target["difficult"] = torch.tensor([0, 1])
    target["truncated"] = torch.tensor([0, 1])

    augmentation = VOCAugmentation(
        horizontal_flip_prob=0.0,
        vertical_flip_prob=0.0,
        crop_prob=0.0,
        scale_range=(1.0, 1.0),
        translation_prob=0.0,
        color_jitter_prob=0.0
    )

    image, target = augmentation(image, target)

    assert len(target["boxes"]) == 2
    assert len(target["labels"]) == 2
    assert len(target["difficult"]) == 2
    assert len(target["truncated"]) == 2

    assert torch.equal(
        target["labels"],
        torch.tensor([1, 2])
    )

    print("Metadata synchronization: PASSED")


# --------------------------------------------------
# Test 8: Empty Bounding Boxes
# --------------------------------------------------

def test_empty_boxes():

    image, target = create_sample()

    target["boxes"] = torch.empty((0, 4))
    target["labels"] = torch.empty((0,), dtype=torch.long)
    target["difficult"] = torch.empty((0,), dtype=torch.long)
    target["truncated"] = torch.empty((0,), dtype=torch.long)

    augmentation = VOCAugmentation()

    image, target = augmentation(image, target)

    assert target["boxes"].shape == (0, 4)

    assert len(target["labels"]) == 0

    assert image.size == (640, 640)

    print("Empty boxes: PASSED")


# --------------------------------------------------
# Test 9: Combined Augmentations
# --------------------------------------------------

def test_combined_augmentations():

    image, target = create_sample()

    augmentation = VOCAugmentation(
        horizontal_flip_prob=1.0,
        vertical_flip_prob=0.0,
        crop_prob=0.0,
        scale_range=(1.1, 1.1),
        translation_prob=1.0,
        translation_range=0.1,
        color_jitter_prob=1.0
    )

    image, target = augmentation(image, target)

    width, height = image.size

    boxes = target["boxes"]

    assert image.size == (640, 640)

    assert torch.all(boxes[:, 0] >= 0)
    assert torch.all(boxes[:, 1] >= 0)
    assert torch.all(boxes[:, 2] <= width)
    assert torch.all(boxes[:, 3] <= height)

    assert torch.all(boxes[:, 2] > boxes[:, 0])
    assert torch.all(boxes[:, 3] > boxes[:, 1])

    assert len(target["boxes"]) == len(target["labels"])

    print("Combined augmentations: PASSED")


# --------------------------------------------------
# Run All Tests
# --------------------------------------------------

if __name__ == "__main__":

    test_horizontal_flip()
    test_vertical_flip()
    test_cropping()
    test_scaling()
    test_translation()
    test_color_jitter()
    test_metadata_synchronization()
    test_empty_boxes()
    test_combined_augmentations()

    print("\nAll augmentation tests completed!")
