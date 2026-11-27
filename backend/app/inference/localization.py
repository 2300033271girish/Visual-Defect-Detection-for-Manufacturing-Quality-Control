import cv2
import numpy as np
import base64
from PIL import Image
from typing import Dict, Any, List, Optional
from app.schemas.response import BoundingBox
from app.utils.image_utils import pil_to_cv2

def array_to_b64(bgr_array: np.ndarray) -> str:
    """Encodes OpenCV array into base64 PNG data URL."""
    if len(bgr_array.shape) == 2:
        bgr_array = cv2.cvtColor(bgr_array, cv2.COLOR_GRAY2BGR)
    success, encoded = cv2.imencode(".png", bgr_array)
    if not success:
        return ""
    return f"data:image/png;base64,{base64.b64encode(encoded).decode('utf-8')}"

def create_colab_localization(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    is_defect: bool = True,
    threshold_method: str = "fixed",
    threshold_value: int = 180,
    gaussian_kernel: tuple = (7, 7),
    morph_kernel_size: tuple = (5, 5),
    min_box_area: int = 500
) -> Dict[str, Any]:
    """
    CP2 Defect Localization Module strictly reproducing Colab notebook Cells 60 & 61:
    
    1. Cubic interpolation to original image geometry
    2. Gaussian smoothing (7, 7)
    3. Normalization to 0-255 uint8
    4. Thresholding: Fixed (180 for bottle) or Otsu
    5. Morphological cleanup with 5x5 kernel (MORPH_OPEN then MORPH_CLOSE)
    6. Connected component filtering
    7. False-positive protection: If image decision is PASS, no defect boxes are emitted.
    """
    height, width = image.shape[:2]

    # Continuous raw anomaly map stats before normalization
    amap_min = float(np.min(anomaly_map))
    amap_max = float(np.max(anomaly_map))
    amap_mean = float(np.mean(anomaly_map))
    amap_std = float(np.std(anomaly_map))

    # Resize anomaly map to original image size
    anomaly_map_resized = cv2.resize(
        anomaly_map,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    # Gaussian smoothing (7, 7)
    anomaly_map_smoothed = cv2.GaussianBlur(
        anomaly_map_resized,
        gaussian_kernel,
        0
    )

    # Normalize to 0-255 uint8
    normalized = cv2.normalize(
        anomaly_map_smoothed,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Raw mask before morphology
    if threshold_method == "otsu":
        otsu_val, mask_raw = cv2.threshold(
            normalized,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        effective_threshold = float(otsu_val)
    else:
        mask_raw = (normalized >= threshold_value).astype(np.uint8) * 255
        effective_threshold = float(threshold_value)

    # Morphological cleanup (5, 5 kernel: OPEN then CLOSE)
    kernel = np.ones(morph_kernel_size, np.uint8)
    mask_opened = cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, kernel)
    mask_cleaned = cv2.morphologyEx(mask_opened, cv2.MORPH_CLOSE, kernel)

    # If the image is PASS, enforce clean output (0 false positive defect boxes)
    if not is_defect:
        mask_final = np.zeros_like(mask_cleaned)
    else:
        mask_final = mask_cleaned

    # Contours & Component Stats
    contours_raw, _ = cv2.findContours(mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_final, _ = cv2.findContours(mask_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count_before = len(contours_raw)

    bounding_boxes: List[BoundingBox] = []
    largest_area = 0
    overlay = image.copy()

    # JET Heatmap
    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

    # Blended overlay
    blended = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
    overlay = blended.copy()

    for cnt in contours_final:
        area = int(cv2.contourArea(cnt))
        if area > largest_area:
            largest_area = area
        if area < min_box_area:
            continue

        x, y, box_w, box_h = cv2.boundingRect(cnt)
        # Avoid tiny border single-line artifacts
        if box_w < 5 or box_h < 5:
            continue

        bounding_boxes.append(BoundingBox(
            x=int(x),
            y=int(y),
            width=int(box_w),
            height=int(box_h),
            area=area
        ))

        # Render red contour outline and green bounding box
        cv2.drawContours(overlay, [cnt], -1, (0, 0, 255), 2)
        cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)

    count_after = len(bounding_boxes)
    fg_ratio = float(np.sum(mask_final > 0) / (height * width))

    mask_bgr = cv2.cvtColor(mask_final, cv2.COLOR_GRAY2BGR)

    # Diagnostic visual stages for debug mode
    stages = {
        "original": array_to_b64(image),
        "continuous_raw": array_to_b64(cv2.applyColorMap((cv2.normalize(anomaly_map, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)),
        "smoothed": array_to_b64(anomaly_map_smoothed),
        "normalized_255": array_to_b64(normalized),
        "mask_pre_morphology": array_to_b64(mask_raw),
        "mask_post_morphology": array_to_b64(mask_final),
        "final_overlay": array_to_b64(overlay)
    }

    return {
        "mask_bgr": mask_bgr,
        "heatmap_bgr": heatmap,
        "overlay_bgr": overlay,
        "bounding_boxes": bounding_boxes,
        "effective_threshold": effective_threshold,
        "stats": {
            "anomaly_map_min": round(amap_min, 4),
            "anomaly_map_max": round(amap_max, 4),
            "anomaly_map_mean": round(amap_mean, 4),
            "anomaly_map_std": round(amap_std, 4),
            "binary_mask_foreground_ratio": round(fg_ratio, 4),
            "largest_component_area": largest_area,
            "component_count_before_filter": count_before,
            "component_count_after_filter": count_after,
        },
        "stages": stages
    }

def process_localization(
    continuous_map: np.ndarray,
    orig_pil_img: Image.Image,
    pixel_threshold: float = 180,
    threshold_method: str = "fixed",
    min_box_area: int = 500
) -> Dict[str, Any]:
    image_bgr = pil_to_cv2(orig_pil_img)
    thresh_val = int(pixel_threshold) if pixel_threshold > 1.0 else int(pixel_threshold * 255.0)
    return create_colab_localization(
        image=image_bgr,
        anomaly_map=continuous_map,
        is_defect=True,
        threshold_method=threshold_method,
        threshold_value=thresh_val,
        min_box_area=min_box_area
    )
