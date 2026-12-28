# VisionForge

### Building an Object Detection System from Scratch with PyTorch

VisionForge is a computer vision project focused on designing and implementing an object detection system using PyTorch.

The main objective is to understand how modern object detection systems work by implementing their core components step by step, from dataset loading and image preprocessing to feature extraction, detection, training, and inference.

Rather than depending entirely on high-level detection frameworks, VisionForge aims to build a deeper understanding of the underlying architecture, mathematical concepts, and engineering decisions behind object detection.

---

## Project Pipeline

The development process follows a modular pipeline, with each stage responsible for a specific part of the object detection system.

```text
VisionForge Pipeline
│
├── 📁 Dataset
│   └── Pascal VOC 2007
│
├── 📁 data/                         ✅ Completed
│   ├── dataloader.py                ✅ Implemented and tested
│   ├── preprocessing.py             ✅ Implemented and tested
│   └── augmentation.py              ✅ Implemented and tested
│
├── 📁 models/                       🚧 Upcoming
│   ├── backbone.py
│   ├── neck.py
│   └── detection_head.py
│
├── 📁 training/                     🚧 Upcoming
│   ├── loss.py
│   ├── optimizer.py
│   └── trainer.py
│
├── 📁 evaluation/                   🚧 Upcoming
│   └── evaluator.py
│
├── 📁 inference/                    🚧 Upcoming
│   └── predict.py
│
├── 📁 tests/
│   ├── test_dataloader.py           ✅ Initial tests passed
│   ├── test_preprocessing.py        ✅ Initial tests passed
│   └── test_augmentation.py         ✅ Initial tests passed
│
├── config.json
├── README.md
└── .gitignore
```

### Pipeline Overview

```text
Dataset
   │
   ▼
data/
   ├── dataloader.py
   ├── preprocessing.py
   └── augmentation.py
          │
          ▼
models/
   ├── backbone.py
   ├── neck.py
   └── detection_head.py
          │
          ▼
training/
   ├── loss.py
   ├── optimizer.py
   └── trainer.py
          │
          ▼
evaluation/
   └── evaluator.py
          │
          ▼
inference/
   └── predict.py
          │
          ▼
    Object Detection
```

---

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| CUDA | GPU acceleration |
| NumPy | Image array manipulation |
| Pillow (PIL) | Image loading and processing |
| XML ElementTree | Parsing Pascal VOC annotations |
| Pascal VOC 2007 | Object detection dataset |

---

## Dataset

VisionForge currently uses the **Pascal VOC 2007** dataset.

The dataset contains images with XML annotations describing the objects present in each image.

Each annotation provides:
- Object class labels.
- Bounding box coordinates.
- Difficult object flags.
- Truncated object flags.

The dataset is organized into three splits:

| Split | Number of images |
|---|---:|
| Training | 2,501 |
| Validation | 2,510 |
| Train + Validation | 5,011 |

The dataset is stored locally and excluded from Git tracking.

---

## Development Progress

### Phase 1 — Dataset Preparation and Loading

<badge color="success">Completed</badge>

- [x] Project initialization and GitHub repository setup.
- [x] Python virtual environment configuration.
- [x] PyTorch installation.
- [x] CUDA availability verification.
- [x] Pascal VOC 2007 dataset download and organization.
- [x] Custom PyTorch `VOCDataset` implementation.
- [x] Image loading and RGB conversion.
- [x] XML annotation parsing.
- [x] Bounding box extraction.
- [x] Class label extraction.
- [x] Difficult and truncated flag extraction.
- [x] Initial dataloader testing.

### Phase 2 — Image Preprocessing and Augmentation

<badge color="success">Implemented and initially tested</badge>

**Image preprocessing**
- [x] Image resizing while preserving aspect ratio.
- [x] Letterbox padding to produce fixed-size images.
- [x] Bounding box coordinate adjustment after resizing and padding.
- [x] Conversion of images into PyTorch tensors.
- [x] Pixel value scaling to the [0, 1] range.
- [x] Initial preprocessing pipeline testing.

**Data augmentation**
- [x] Random horizontal flipping.
- [x] Random vertical flipping (configurable, disabled by default).
- [x] Random cropping with bounding box clipping.
- [x] Object visibility thresholding after cropping.
- [x] Random scaling with padding.
- [x] Random translation with bounding box adjustment.
- [x] Color jitter (brightness, contrast, and saturation).
- [x] Synchronization of bounding boxes, labels, and annotation flags.
- [x] Initial augmentation pipeline testing.
- [x] Combined augmentation testing.
- [ ] Additional edge-case validation.

### Phase 3 — Model Architecture

🚧 **Upcoming**

- [ ] Backbone implementation.
- [ ] Feature extraction.
- [ ] Neck implementation.
- [ ] Multi-scale feature aggregation.
- [ ] Detection head implementation.
- [ ] Bounding box and class prediction.

### Phase 4 — Training

🚧 **Upcoming**

- [ ] Loss function implementation.
- [ ] Optimizer configuration.
- [ ] Training loop implementation.
- [ ] Checkpoint saving.
- [ ] Training monitoring.

### Phase 5 — Evaluation

🚧 **Upcoming**

- [ ] Validation pipeline.
- [ ] Mean Average Precision (mAP).
- [ ] Intersection over Union (IoU).
- [ ] Model performance analysis.

### Phase 6 — Inference

🚧 **Upcoming**

- [ ] Load trained model checkpoints.
- [ ] Perform object detection on new images.
- [ ] Apply confidence thresholding.
- [ ] Non-Maximum Suppression (NMS).
- [ ] Visualize predicted bounding boxes and class labels.

---

## Current Status

**The dataset loading, image preprocessing, and data augmentation modules have been implemented and have passed their initial tests.**

The custom PyTorch dataloader successfully loads Pascal VOC 2007 images and parses their corresponding XML annotations, extracting bounding boxes, class labels, and annotation flags.

The preprocessing pipeline handles:

- Resizing images while preserving their aspect ratio.
- Adding padding to produce fixed-size 640 × 640 images.
- Adjusting bounding box coordinates to match image transformations.
- Converting images into PyTorch tensors.
- Scaling pixel values to the [0, 1] range.

The augmentation module supports:

- Horizontal and configurable vertical flipping.
- Random cropping and object visibility filtering.
- Random scaling and translation.
- Brightness, contrast, and saturation adjustments.
- Synchronization of bounding boxes and object metadata after geometric transformations.

Initial tests for the dataloader, preprocessing, and augmentation modules have passed. The augmentation tests cover individual transformations, metadata synchronization, empty bounding boxes, and combined augmentation operations.

The data preparation pipeline is now ready for the next development stage: implementing the model architecture.

---

## Project Goal

The long-term goal of VisionForge is to develop a functional object detection system while gaining a practical understanding of the architecture and mathematics behind each component.

The project is being developed incrementally, with each component implemented, tested, and documented before moving to the next stage.

**One component at a time. One step closer to understanding object detection from the ground up.**