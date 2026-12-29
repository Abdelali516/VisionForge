import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from model.backbone import Backbone


def test_output_shapes():
    model = Backbone()
    x = torch.randn(1, 3, 640, 640)

    features = model(x)

    expected_shapes = [
        (1, 64, 160, 160),
        (1, 128, 80, 80),
        (1, 256, 40, 40),
        (1, 512, 20, 20)
    ]

    for feature, expected in zip(features, expected_shapes):
        assert feature.shape == expected, (
            f"Expected {expected}, got {feature.shape}"
        )

    print("Output shapes: PASSED")


def test_batch_size():
    model = Backbone()
    x = torch.randn(2, 3, 640, 640)

    features = model(x)

    assert features[0].shape[0] == 2
    assert features[1].shape[0] == 2
    assert features[2].shape[0] == 2
    assert features[3].shape[0] == 2

    print("Batch size: PASSED")


def test_invalid_input_channels():
    model = Backbone()
    x = torch.randn(1, 1, 640, 640)

    try:
        model(x)
    except RuntimeError:
        print("Invalid input channels: PASSED")
    else:
        raise AssertionError("Backbone should reject non-RGB input")


def test_gradient_flow():
    model = Backbone()
    x = torch.randn(1, 3, 640, 640, requires_grad=True)

    features = model(x)

    loss = sum(feature.mean() for feature in features)
    loss.backward()

    assert x.grad is not None
    assert model.stem.conv.weight.grad is not None

    print("Gradient flow: PASSED")


if __name__ == "__main__":
    test_output_shapes()
    test_batch_size()
    test_invalid_input_channels()
    test_gradient_flow()

    print("\nAll backbone tests completed!")
