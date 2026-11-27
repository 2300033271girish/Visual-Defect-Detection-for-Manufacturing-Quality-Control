from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any

class BoundingBox(BaseModel):
    x: int = Field(..., description="Top-left x coordinate")
    y: int = Field(..., description="Top-left y coordinate")
    width: int = Field(..., description="Bounding box width")
    height: int = Field(..., description="Bounding box height")
    area: int = Field(..., description="Contour area in pixels")

class LatencyBreakdown(BaseModel):
    preprocessing_ms: float = Field(..., description="Image preprocessing and normalization time")
    feature_extraction_ms: float = Field(..., description="ResNet50 backbone forward pass time")
    nearest_neighbor_ms: float = Field(..., description="Patch memory bank search time")
    localization_ms: float = Field(..., description="2D anomaly map, smoothing, mask & heatmap generation time")
    total_inference_ms: float = Field(..., description="Total end-to-end model inference time")

class DebugTelemetry(BaseModel):
    category: str
    filename: Optional[str] = None
    image_anomaly_score: float
    localization_threshold: float
    threshold_scale: str
    number_of_boxes: int
    inference_latency_ms: float
    preprocessing_ms: float
    feature_extraction_ms: float
    nearest_neighbor_ms: float
    localization_ms: float
    anomaly_map_min: float
    anomaly_map_max: float
    anomaly_map_mean: float
    anomaly_map_std: float
    binary_mask_foreground_ratio: float
    largest_component_area: int
    component_count_before_filter: int
    component_count_after_filter: int
    stages: Optional[Dict[str, str]] = None

class PredictResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    request_id: str = Field(..., description="Unique request identifier")
    category: str = Field(..., description="Inspected product category")
    prediction: str = Field(..., description="'PASS' or 'DEFECT'")
    anomaly_score: float = Field(..., description="Aggregated image anomaly score")
    image_threshold: float = Field(..., description="Decision threshold applied for PASS/DEFECT")
    threshold: float = Field(..., description="Backward compatible alias for image threshold")
    pixel_threshold: float = Field(..., description="CP2 localization threshold applied")
    localization_threshold: float = Field(..., description="Explicit localization threshold value")
    threshold_scale: str = Field("0-255", description="Scale of the localization threshold (e.g. 0-255)")
    processing_time_ms: float = Field(..., description="Total backend processing time in milliseconds")
    heatmap_url: Optional[str] = Field(None, description="URL to rendered JET anomaly heatmap image")
    mask_url: Optional[str] = Field(None, description="URL to rendered binary defect mask image")
    overlay_url: Optional[str] = Field(None, description="URL to original image overlay with defect contours")
    bounding_boxes: List[BoundingBox] = Field(default_factory=list, description="List of detected defect bounding boxes")
    model_version: str = Field(..., description="PatchCore model version tag")
    latency_breakdown: LatencyBreakdown = Field(..., description="Detailed timing per execution phase")
    degraded_mode: bool = Field(False, description="True if system operated in degraded/fallback state")
    status_message: str = Field("OK", description="Status message or error explanation")
    debug: Optional[DebugTelemetry] = Field(None, description="In-depth diagnostic telemetry for root-cause analysis")

class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str = Field(..., description="'ok' or 'degraded'")
    model_loaded: bool = Field(..., description="Whether models/memory banks are loaded into memory")
    version: str = Field(..., description="Application version")
    loaded_categories: List[str] = Field(..., description="List of currently loaded category memory banks")

class CategoryInfo(BaseModel):
    id: str
    name: str
    type: str
    description: str
    memory_bank_loaded: bool
    reference_count: int
    image_threshold: Optional[float] = None
    pixel_threshold: Optional[float] = None
    benchmark_metrics: Optional[Dict[str, Any]] = None

class CategoryListResponse(BaseModel):
    categories: List[CategoryInfo]
