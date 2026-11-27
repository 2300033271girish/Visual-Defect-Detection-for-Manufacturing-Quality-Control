# AIML-26 System Architecture Specification

## Overview

**AIML-26** is a modular, production-ready visual inspection system engineered for industrial manufacturing quality control using the **MVTec Anomaly Detection (MVTec AD)** benchmark standard across 15 product categories.

```
                   ┌──────────────────────────────────────────────┐
                   │             Inspector Frontend               │
                   │           React + Vite UI (5173)             │
                   └──────────────────────┬───────────────────────┘
                                          │ POST /predict
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │            FastAPI Backend (8000)            │
                   │  routes_health | routes_predict | routes_cat │
                   └──────────────────────┬───────────────────────┘
                                          │
                   ┌──────────────────────┴───────────────────────┐
                   │                 ModelManager                 │
                   │      Preloaded Memory Bank Registry          │
                   └──────┬───────────────────────────────┬───────┘
                          │                               │
                          ▼                               ▼
               ┌─────────────────────┐        ┌──────────────────────┐
               │    CP1 Anomaly      │        │    CP2 Localization  │
               │   PatchCore Engine  │        │   Continuous Map &   │
               │  ResNet50 L2+L3 NN  │        │   Mask Segmentation  │
               └─────────────────────┘        └──────────────────────┘
```

## System Components

### 1. CP1 — Feature-Memory Anomaly Detector (PatchCore)
- **Backbone**: Pretrained ResNet50 (ImageNet weights).
- **Target Spatial Grid**: $28 \times 28$ ($784$ spatial patches per $224 \times 224$ input image).
- **Feature Extraction**: Intermediate activations captured from `layer2` ($512$ channels, $28 \times 28$) and `layer3` ($1024$ channels, $14 \times 14$). `layer3` is spatially interpolated via bilinear alignment to match $28 \times 28$.
- **Concatenation & Normalization**: Concatenated along channel dimension to form $1536$-dimensional patch feature vectors. L2 normalization is applied per patch embedding vector across channels.
- **Unsupervised Memory Bank**: Formed strictly from normal/good reference images during training/ingestion. Stored as reusable binary array artifacts (`memory_bank.npy`) and structured metadata (`metadata.json`).
- **Nearest-Neighbor Search**: Euclidean distance minimum between input query patch embeddings and category memory bank embeddings.
- **Image Score Aggregation**: Top-k patch anomaly score averaging (default $k=9$).

### 2. CP2 — Defect Localization & Segmentation Module
- **Continuous 2D Anomaly Map**: $1\text{D}$ patch scores reshaped to $28 \times 28$ grid, interpolated bilinearly to original image resolution $(H, W)$, smoothed via Gaussian filter ($\sigma=4.0$), and min-max normalized to $[0, 1]$.
- **Thresholding Strategies**:
  - `validation_optimized`: Per-category threshold values configured in `configs/thresholds.yaml`.
  - `otsu`: Adaptive Otsu thresholding on continuous intensity map.
  - `fixed`: Global static threshold value.
- **Morphological Cleanup**: Morphological opening ($3 \times 3$ kernel) to remove isolated pixel noise followed by closing ($5 \times 5$ kernel) to bridge component gaps.
- **Contour & Bounding Box Extraction**: Identifies connected component contours and extracts coordinates `[x, y, w, h]` and area pixel sizes.
- **Composite Image Rendering**: Renders JET colormap heatmaps, binary defect masks, and blended overlay images with red defect outlines and green bounding boxes.

### 3. Model & Artifact Management
- Memory banks loaded into RAM once at startup by `ModelManager`.
- Lazy reloading support and graceful degraded fallback mode if model memory bank is missing.

### 4. Extensibility for Future Accuracy Experiments
The architecture cleanly decouples feature extraction, memory bank search, continuous map interpolation, and UI rendering:
- **CoreSet Sampling**: Can be added inside `memory_bank.py` without modifying API or UI.
- **Alternative Backbones**: ResNet18, WideResNet50, or Vision Transformers can be substituted in `feature_extractor.py`.
- **Threshold Optimization**: Category validation thresholds can be updated in `configs/thresholds.yaml` without touching application code.
