# VisionForge

**Building an Object Detection System from Scratch with PyTorch**

VisionForge is a computer vision project focused on developing an object detection system from the ground up using PyTorch.

The goal is to understand and implement the core components of modern object detection architectures rather than relying on ready-made detection frameworks.

## Project Goals

- Build a custom CNN backbone for visual feature extraction.
- Implement a neck for multi-scale feature fusion.
- Develop a detection head for bounding-box prediction and object classification.
- Implement bounding-box regression and classification losses.
- Explore Non-Maximum Suppression (NMS) and object detection evaluation metrics.
- Train and evaluate the detector on a real-world object detection dataset.

## Planned Architecture

The detector will be developed using the following main components:

1. **Backbone:** Extracts visual features from input images using convolutional neural networks.
2. **Neck:** Combines features from different spatial scales to improve object detection.
3. **Detection Head:** Predicts object locations and class probabilities.
4. **Post-processing:** Filters predictions and removes duplicate detections using confidence thresholds and NMS.

## Technology Stack

- Python 3.12
- PyTorch
- Torchvision
- NumPy
- Pillow
- Matplotlib
- NVIDIA CUDA

## Development Approach

VisionForge is being developed incrementally. Each component will be implemented, tested, and evaluated independently before being integrated into the complete detection pipeline.

The main objective is not only to build a working detector, but also to gain a deeper understanding of the mathematics, architecture, and engineering behind object detection.

## Status

🚧 **Currently in development.**

More details, experiments, and results will be added as the project progresses.