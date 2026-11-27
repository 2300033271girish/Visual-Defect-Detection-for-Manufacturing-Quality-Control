# AIML-26 FastAPI Backend Specification

## Endpoints

### 1. `GET /health`
Returns system health, model loading status, version tag, and list of loaded categories.

**Response (200 OK)**:
```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "patchcore_v1_cp2",
  "loaded_categories": ["bottle", "cable", "capsule", ...]
}
```

---

### 2. `GET /categories`
Returns metadata for all 15 supported MVTec AD product categories.

**Response (200 OK)**:
```json
{
  "categories": [
    {
      "id": "bottle",
      "name": "Bottle",
      "type": "object",
      "description": "Industrial bottle inspection...",
      "memory_bank_loaded": true,
      "reference_count": 15
    }
  ]
}
```

---

### 3. `POST /predict`
Executes end-to-end CP1 PatchCore anomaly detection and CP2 defect localization.

**Content-Type**: `multipart/form-data`

**Parameters**:
- `file` (UploadFile, Required): Image file (PNG, JPG, BMP).
- `category` (string, Required): Category ID (e.g. `bottle`, `cable`).
- `image_threshold` (float, Optional): Override image anomaly decision threshold.
- `pixel_threshold` (float, Optional): Override pixel segmentation threshold.

**Response (200 OK)**:
```json
{
  "request_id": "c9a28401-...",
  "category": "bottle",
  "prediction": "DEFECT",
  "anomaly_score": 0.8245,
  "threshold": 0.42,
  "pixel_threshold": 0.40,
  "processing_time_ms": 124.5,
  "heatmap_url": "/static/c9a28401-.../heatmap.png",
  "mask_url": "/static/c9a28401-.../mask.png",
  "overlay_url": "/static/c9a28401-.../overlay.png",
  "bounding_boxes": [
    {
      "x": 45,
      "y": 80,
      "width": 30,
      "height": 42,
      "area": 1260
    }
  ],
  "model_version": "patchcore_v1_cp2",
  "latency_breakdown": {
    "preprocessing_ms": 12.1,
    "feature_extraction_ms": 45.2,
    "nearest_neighbor_ms": 38.4,
    "localization_ms": 28.8,
    "total_inference_ms": 124.5
  },
  "degraded_mode": false,
  "status_message": "OK"
}
```

---

### 4. `GET /metrics`
Returns system performance statistics, scoring parameters, and historical benchmark baselines.
