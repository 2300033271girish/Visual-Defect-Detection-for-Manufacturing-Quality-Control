import torch
import numpy as np
from PIL import Image
from app.inference.anomaly_map import generate_anomaly_map
from app.inference.localization import process_localization

def test_anomaly_map_and_localization():
    patch_scores = torch.rand(784)
    spatial_grid = (28, 28)
    target_size = (100, 100)

    continuous_map = generate_anomaly_map(patch_scores, spatial_grid, target_size, sigma=2.0)
    assert continuous_map.shape == (100, 100)
    assert continuous_map.dtype == np.float32
    assert continuous_map.min() >= 0.0
    assert continuous_map.max() <= 1.0

    orig_img = Image.new("RGB", (100, 100), color=(100, 150, 200))
    loc_result = process_localization(
        continuous_map=continuous_map,
        orig_pil_img=orig_img,
        pixel_threshold=0.50,
        threshold_method="fixed"
    )

    assert "mask_bgr" in loc_result
    assert "heatmap_bgr" in loc_result
    assert "overlay_bgr" in loc_result
    assert "bounding_boxes" in loc_result
    assert loc_result["mask_bgr"].shape == (100, 100, 3)
    assert loc_result["heatmap_bgr"].shape == (100, 100, 3)
    assert loc_result["overlay_bgr"].shape == (100, 100, 3)
