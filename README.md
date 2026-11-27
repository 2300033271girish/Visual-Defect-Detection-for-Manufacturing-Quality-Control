# AIML-26 — Visual Defect Detection for Manufacturing Quality Control

**Capstone Project AIML-26 | Visual Intelligence Domain**  
A complete, modular, reproducible line-side visual inspection system for manufacturing quality control using the **MVTec AD** benchmark.

---

## Key Features

- **CP1 Anomaly Detection Engine**: Unsupervised PatchCore feature-memory anomaly detector utilizing pretrained ResNet50 intermediate feature maps (`layer2` + `layer3`), spatial alignment, $1536$-dim patch embedding concatenation, L2 normalization, and nearest-neighbor memory search.
- **CP2 Defect Localization & Segmentation**: Continuous 2D anomaly map reconstruction, Gaussian smoothing ($\sigma=4.0$), configurable thresholding (Otsu, Validation-optimized, Fixed), morphological opening/closing cleanup, binary defect mask generation, connected component contour bounding boxes `[x, y, w, h]`, JET colormap heatmaps, and composite overlay images.
- **Production FastAPI Backend**: Microservice architecture with endpoints for health monitoring (`/health`), category management (`/categories`), real-time inference (`/predict`), and telemetry (`/metrics`).
- **Inspector UI (React + Vite + Tailwind)**: Line-side visual inspection dashboard with category selection across 15 MVTec AD categories, drag-and-drop image upload, dual viewer with overlay/heatmap/mask toggles, anomaly score gauge, and latency breakdown waterfall.
- **Evaluation & Negative Testing Framework**: Metric evaluation suite computing Image AUROC, Pixel AUROC on continuous maps vs ground truth masks, Mean IoU, Mean Dice, latency percentiles (p50, p95, p99), and degraded mode failure handling.

---

## Project Structure

```
AIML-26/
├── backend/
│   ├── app/
│   │   ├── api/          # FastAPI routes (/health, /categories, /predict, /metrics)
│   │   ├── config/       # Application settings & YAML loader
│   │   ├── evaluation/   # AUROC, IoU, Dice, Latency metrics engine
│   │   ├── inference/    # FeatureExtractor, MemoryBank, PatchCore, AnomalyMap, Localization
│   │   ├── schemas/      # Pydantic request & response schemas
│   │   ├── utils/        # Image processing & JSON logging utilities
│   │   └── main.py       # FastAPI application entry point
│   ├── configs/          # YAML configuration files (model, thresholds, categories, deployment)
│   ├── models/           # Category memory bank model artifacts (.npy & metadata.json)
│   ├── static/           # Heatmaps, overlays, and binary masks static output
│   ├── tests/            # PyTest suite (12 unit & integration tests)
│   └── requirements.txt
│
├── frontend/             # React + Vite Inspector UI
│   ├── src/
│   │   ├── api/          # API HTTP client
│   │   ├── components/   # StatusHeader, CategorySelector, ImageUploader, InspectionViewer, TelemetryPanel, DegradedBanner
│   │   ├── App.jsx
│   │   └── main.jsx
│   └── package.json
│
├── experiments/          # Preserved experiment outputs and benchmarks
│   ├── CP1_baseline/
│   ├── CP2_localization/
│   ├── CP2_threshold_validation/
│   └── final_evaluation/
│
├── evaluation/
│   └── run_evaluation.py # Dataset evaluation CLI script
│
├── scripts/
│   ├── build_memory_banks.py  # Memory bank artifact builder
│   └── runbook_verify.py      # Automated system verification audit
│
├── docs/                      # Architectural, API, evaluation, and deployment docs
└── README.md
```

---

## Quick Start Commands

### 1. Build Memory Banks
```bash
python scripts/build_memory_banks.py --force_synthetic
```

### 2. Run Automated Verification & Test Suite
```bash
# Run backend unit tests
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; python -m pytest -v backend/tests

# Run end-to-end system audit
python scripts/runbook_verify.py
```

### 3. Start Backend Server
```bash
python backend/app/main.py
```
*API runs at `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`).*

### 4. Start Frontend Inspector UI
```bash
cd frontend
npm run dev
```
*Inspector UI runs at `http://localhost:5173`.*

---

## 15 Supported MVTec AD Categories

1. `bottle`
2. `cable`
3. `capsule`
4. `carpet`
5. `grid`
6. `hazelnut`
7. `leather`
8. `metal_nut`
9. `pill`
10. `screw`
11. `tile`
12. `toothbrush`
13. `transistor`
14. `wood`
15. `zipper`
