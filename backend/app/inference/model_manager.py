import time
import os
import uuid
import base64
import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from typing import Dict, Any, Optional

from app.config.settings import settings
from app.inference.feature_extractor import FeatureExtractor
from app.inference.memory_bank import MemoryBank
from app.inference.patchcore import PatchCoreDetector
from app.inference.anomaly_map import get_anomaly_map_from_patch_scores
from app.inference.localization import create_colab_localization
from app.utils.image_utils import load_image_bytes, save_static_image, pil_to_cv2
from app.utils.logging_utils import log_prediction, logger

def array_to_base64_png(bgr_array: np.ndarray) -> str:
    """Encodes OpenCV BGR image array into base64 PNG data URL."""
    if len(bgr_array.shape) == 2:
        bgr_array = cv2.cvtColor(bgr_array, cv2.COLOR_GRAY2BGR)
    success, encoded = cv2.imencode(".png", bgr_array)
    if not success:
        return ""
    b64_str = base64.b64encode(encoded).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"

class ModelManager:
    """
    Central service orchestrator matching the exact Colab PatchCore-style
    and CP2 localization pipeline.
    """
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing ModelManager on device: {self.device}")

        self.feature_extractor = FeatureExtractor(device=self.device)
        self.patchcore_detector = PatchCoreDetector(self.feature_extractor)

        self.memory_banks: Dict[str, MemoryBank] = {}
        self.models_dir = settings.models_dir
        self.static_dir = settings.static_dir

        self.load_all_categories()

    def load_all_categories(self) -> None:
        """Attempts to load memory banks for all 15 MVTec AD categories."""
        for category in settings.categories:
            self.load_category(category)

    def load_category(self, category: str) -> bool:
        """Loads a single category memory bank if available on disk."""
        cat_dir = self.models_dir / category
        mb = MemoryBank(category=category)
        if mb.load(cat_dir):
            self.memory_banks[category] = mb
            logger.info(f"Loaded memory bank for '{category}' ({mb.features.shape[0]} embeddings).")
            return True
        else:
            logger.warning(f"Memory bank for '{category}' not found at {cat_dir}.")
            return False

    def is_category_loaded(self, category: str) -> bool:
        return category in self.memory_banks and self.memory_banks[category].is_loaded

    def get_loaded_categories(self) -> list:
        return [cat for cat, mb in self.memory_banks.items() if mb.is_loaded]

    def get_model_metadata(self, category: str) -> Dict[str, Any]:
        if self.is_category_loaded(category):
            return self.memory_banks[category].metadata
        return {
            "category": category,
            "status": "unloaded",
            "model_version": settings.model_version
        }

    def predict(
        self,
        category: str,
        image_bytes: bytes,
        filename: Optional[str] = None,
        override_img_thresh: Optional[float] = None,
        override_pix_thresh: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Inference Pipeline matching Colab Notebook:
        1. Preprocess & extract ResNet50 layer2 + layer3 features
        2. L2 normalize patch embeddings
        3. Nearest neighbor search against normal train/good memory bank
        4. Dynamic square anomaly map reshape: h = int(sqrt(N)), w = h
        5. Anomaly score = max patch distance
        6. Separate Image Threshold (PASS/DEFECT) and Localization Threshold (180 on 0-255 scale)
        7. CP2 Localization: cubic resize, Gaussian blur (7,7), 0-255 normalization,
           thresholding (180 for bottle / Otsu), morphology (5,5 open then close),
           bounding boxes from connected components with area filter
        """
        request_id = str(uuid.uuid4())
        start_time = time.perf_counter()

        if category not in settings.categories:
            raise ValueError(f"Unsupported category: '{category}'. Allowed: {settings.categories}")

        # Decode image
        try:
            pil_img = load_image_bytes(image_bytes)
        except Exception as e:
            raise ValueError(f"Invalid image format: {str(e)}")

        orig_w, orig_h = pil_img.size
        orig_bgr = pil_to_cv2(pil_img)

        # Category configuration
        cat_config = settings.get_category_config(category)
        
        # Image decision threshold — always from thresholds.yaml via settings (authoritative)
        default_img_thresh = float(cat_config.get("image_threshold", 0.78 if category == "bottle" else 0.50))
        img_threshold = override_img_thresh if override_img_thresh is not None else default_img_thresh

        # Localization threshold (scale 0-255) — pixel_threshold key is canonical
        thresh_method = cat_config.get("threshold_method", "fixed" if category == "bottle" else "otsu")
        # Support both key names; pixel_threshold takes priority
        default_pix_thresh = float(
            cat_config.get("pixel_threshold",
            cat_config.get("optimal_pixel_threshold", 180 if category == "bottle" else 128))
        )
        if override_pix_thresh is not None:
            thresh_val = int(override_pix_thresh) if override_pix_thresh > 1.0 else int(override_pix_thresh * 255.0)
            thresh_method = "fixed"
        else:
            thresh_val = int(default_pix_thresh)

        # Degraded Mode Check
        if not self.is_category_loaded(category):
            if not self.load_category(category):
                total_ms = (time.perf_counter() - start_time) * 1000.0
                latency_bk = {
                    "preprocessing_ms": 0.0,
                    "feature_extraction_ms": 0.0,
                    "nearest_neighbor_ms": 0.0,
                    "localization_ms": 0.0,
                    "total_inference_ms": round(total_ms, 2)
                }
                log_prediction(
                    request_id=request_id,
                    category=category,
                    model_version=settings.model_version,
                    img_dimensions=(orig_w, orig_h),
                    processing_time_ms=total_ms,
                    prediction="DEGRADED",
                    anomaly_score=0.0,
                    threshold=img_threshold,
                    latency_breakdown=latency_bk,
                    error=f"Memory bank missing for category '{category}'"
                )
                return {
                    "request_id": request_id,
                    "category": category,
                    "prediction": "DEGRADED",
                    "anomaly_score": 0.0,
                    "image_threshold": img_threshold,
                    "threshold": img_threshold,
                    "pixel_threshold": float(thresh_val),
                    "localization_threshold": float(thresh_val),
                    "threshold_scale": "0-255",
                    "processing_time_ms": round(total_ms, 2),
                    "heatmap_url": None,
                    "mask_url": None,
                    "overlay_url": None,
                    "bounding_boxes": [],
                    "model_version": settings.model_version,
                    "latency_breakdown": latency_bk,
                    "degraded_mode": True,
                    "status_message": f"Degraded Mode: Memory bank artifact for category '{category}' is missing.",
                    "debug": None
                }

        mb = self.memory_banks[category]

        # --- CP1 Execution: Feature Extraction & Nearest-Neighbor Search ---
        cp1_result = self.patchcore_detector.predict(
            pil_img=pil_img,
            memory_bank=mb,
            threshold=img_threshold
        )

        patch_scores = cp1_result["patch_scores"].numpy()
        cp1_latency = cp1_result["latency"]

        # --- Dynamic Anomaly Map Reshape (Matches Notebook get_anomaly_map) ---
        anomaly_map_2d, image_score = get_anomaly_map_from_patch_scores(patch_scores)

        # PASS / DEFECT Decision based on real model output
        prediction = "DEFECT" if image_score >= img_threshold else "PASS"
        is_defect = (prediction == "DEFECT")

        # --- CP2 Localization Execution (Matches Notebook create_localization) ---
        loc_t0 = time.perf_counter()

        gaussian_kernel = tuple(cat_config.get("gaussian_blur_kernel", [7, 7]))
        morph_kernel_size = tuple(cat_config.get("morphology_kernel_size", [5, 5]))
        min_box_area = int(cat_config.get("min_box_area", 500 if category == "bottle" else 150))

        loc_result = create_colab_localization(
            image=orig_bgr,
            anomaly_map=anomaly_map_2d,
            is_defect=is_defect,
            threshold_method=thresh_method,
            threshold_value=thresh_val,
            gaussian_kernel=gaussian_kernel,
            morph_kernel_size=morph_kernel_size,
            min_box_area=min_box_area
        )

        loc_t1 = time.perf_counter()
        localization_ms = round((loc_t1 - loc_t0) * 1000.0, 2)

        # Persist static output images
        req_dir = self.static_dir / request_id
        os.makedirs(req_dir, exist_ok=True)
        save_static_image(loc_result["mask_bgr"], str(req_dir / "mask.png"))
        save_static_image(loc_result["heatmap_bgr"], str(req_dir / "heatmap.png"))
        save_static_image(loc_result["overlay_bgr"], str(req_dir / "overlay.png"))

        # Base64 data URLs
        heatmap_data_url = array_to_base64_png(loc_result["heatmap_bgr"])
        mask_data_url = array_to_base64_png(loc_result["mask_bgr"])
        overlay_data_url = array_to_base64_png(loc_result["overlay_bgr"])

        total_inference_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        latency_breakdown = {
            "preprocessing_ms": cp1_latency["preprocessing_ms"],
            "feature_extraction_ms": cp1_latency["feature_extraction_ms"],
            "nearest_neighbor_ms": cp1_latency["nearest_neighbor_ms"],
            "localization_ms": localization_ms,
            "total_inference_ms": total_inference_ms
        }

        stats = loc_result["stats"]
        debug_telemetry = {
            "category": category,
            "filename": filename,
            "image_anomaly_score": round(float(image_score), 4),
            "localization_threshold": float(thresh_val),
            "threshold_scale": "0-255",
            "number_of_boxes": len(loc_result["bounding_boxes"]),
            "inference_latency_ms": total_inference_ms,
            "preprocessing_ms": cp1_latency["preprocessing_ms"],
            "feature_extraction_ms": cp1_latency["feature_extraction_ms"],
            "nearest_neighbor_ms": cp1_latency["nearest_neighbor_ms"],
            "localization_ms": localization_ms,
            "anomaly_map_min": stats["anomaly_map_min"],
            "anomaly_map_max": stats["anomaly_map_max"],
            "anomaly_map_mean": stats["anomaly_map_mean"],
            "anomaly_map_std": stats["anomaly_map_std"],
            "binary_mask_foreground_ratio": stats["binary_mask_foreground_ratio"],
            "largest_component_area": stats["largest_component_area"],
            "component_count_before_filter": stats["component_count_before_filter"],
            "component_count_after_filter": stats["component_count_after_filter"],
            "stages": loc_result["stages"]
        }

        log_prediction(
            request_id=request_id,
            category=category,
            model_version=settings.model_version,
            img_dimensions=(orig_w, orig_h),
            processing_time_ms=total_inference_ms,
            prediction=prediction,
            anomaly_score=image_score,
            threshold=img_threshold,
            latency_breakdown=latency_breakdown
        )

        return {
            "request_id": request_id,
            "category": category,
            "prediction": prediction,
            "anomaly_score": round(float(image_score), 4),
            "image_threshold": round(float(img_threshold), 4),
            "threshold": round(float(img_threshold), 4),
            "pixel_threshold": round(float(loc_result["effective_threshold"]), 2),
            "localization_threshold": round(float(thresh_val), 2),
            "threshold_scale": "0-255",
            "processing_time_ms": total_inference_ms,
            "heatmap_url": heatmap_data_url,
            "mask_url": mask_data_url,
            "overlay_url": overlay_data_url,
            "bounding_boxes": loc_result["bounding_boxes"],
            "model_version": settings.model_version,
            "latency_breakdown": latency_breakdown,
            "degraded_mode": False,
            "status_message": "OK",
            "debug": debug_telemetry
        }

# Singleton instance
model_manager = ModelManager()
