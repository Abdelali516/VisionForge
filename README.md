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
├── 📁 data/                         ✅ Partially Completed
│   ├── dataloader.py                ✅ Completed
│   └── preprocessing.py             🚧 Upcoming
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
│   └── test_dataloader.py           ✅ Initial test passed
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
   └── preprocessing.py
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

<text> <badge color="success">Completed</badge> </text>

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

### Phase 2 — Image Preprocessing

<badge color="warning">Upcoming</badge>

- [ ] Image resizing.
- [ ] Bounding box coordinate adjustment.
- [ ] Image normalization.
- [ ] Data augmentation.
- [ ] Preprocessing pipeline testing.

### Phase 3 — Model Architecture

<badge color="secondary">Upcoming</badge>

- [ ] Backbone implementation.
- [ ] Feature extraction.
- [ ] Neck implementation.
- [ ] Multi-scale feature aggregation.
- [ ] Detection head implementation.
- [ ] Bounding box and class prediction.

### Phase 4 — Training

<badge color="secondary">Upcoming</badge>

- [ ] Loss function implementation.
- [ ] Optimizer configuration.
- [ ] Training loop implementation.
- [ ] Checkpoint saving.
- [ ] Training monitoring.

### Phase 5 — Evaluation

<badge color="secondary">Upcoming</badge>

- [ ] Validation pipeline.
- [ ] Mean Average Precision (mAP).
- [ ] Intersection over Union (IoU).
- [ ] Model performance analysis.

### Phase 6 — Inference

<badge color="secondary">Upcoming</badge>

- [ ] Load trained model checkpoints.
- [ ] Perform object detection on new images.
- [ ] Apply confidence thresholding.
- [ ] Non-Maximum Suppression (NMS).
- [ ] Visualize predicted bounding boxes and class labels.

---

## Current Status

**The first milestone has been completed: a custom PyTorch dataloader for Pascal VOC 2007.**

The dataloader successfully loads images, parses their corresponding XML annotations, and extracts object information, including bounding boxes, class labels, and annotation flags.

Initial testing confirmed that the data loading and annotation extraction pipeline works correctly.

The next milestone is implementing the image preprocessing pipeline.

---

## Project Goal

The long-term goal of VisionForge is to develop a functional object detection system while gaining a practical understanding of the architecture and mathematics behind each component.

The project is being developed incrementally, with each component implemented, tested, and documented before moving to the next stage.

**One component at a time. One step closer to understanding object detection from the ground up.**