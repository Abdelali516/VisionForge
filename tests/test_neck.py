import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from model.neck import Neck


def test_output_shapes():
    model = Neck()

    # Simulate backbone feature outputs
    features = (
        torch.randn(2, 64, 160, 160),
        torch.randn(2, 128, 80, 80),
        torch.randn(2, 256, 40, 40),
        torch.randn(2, 512, 20, 20)
    )

    outputs = model(features)

    expected_shapes = [
        (2, 256, 160, 160),
        (2, 256, 80, 80),
        (2, 256, 40, 40),
        (2, 256, 20, 20)
    ]

    for output, expected in zip(outputs, expected_shapes):
        assert output.shape == expected, (
            f"Expected {expected}, got {output.shape}"
        )

    print("Output shapes: PASSED")


def test_batch_size():
    model = Neck()

    features = (
        torch.randn(1, 64, 160, 160),
        torch.randn(1, 128, 80, 80),
        torch.randn(1, 256, 40, 40),
        torch.randn(1, 512, 20, 20)
    )

    outputs = model(features)

    for output in outputs:
        assert output.shape[0] == 1

    print("Batch size: PASSED")


def test_gradient_flow():
    model = Neck()

    features = (
        torch.randn(1, 64, 160, 160, requires_grad=True),
        torch.randn(1, 128, 80, 80, requires_grad=True),
        torch.randn(1, 256, 40, 40, requires_grad=True),
        torch.randn(1, 512, 20, 20, requires_grad=True)
    )

    outputs = model(features)

    loss = sum(output.mean() for output in outputs)
    loss.backward()

    for feature in features:
        assert feature.grad is not None

    print("Gradient flow: PASSED")


def test_invalid_input_channels():
    model = Neck()

    features = (
        torch.randn(1, 3, 160, 160),  # Incorrect channels
        torch.randn(1, 128, 80, 80),
        torch.randn(1, 256, 40, 40),
        torch.randn(1, 512, 20, 20)
    )

    try:
        model(features)
    except RuntimeError:
        print("Invalid input channels: PASSED")
    else:
        raise AssertionError(
            "Neck should reject incorrect input channels"
        )


if __name__ == "__main__":
    test_output_shapes()
    test_batch_size()
    test_gradient_flow()
    test_invalid_input_channels()

    print("\nAll neck tests completed!")
