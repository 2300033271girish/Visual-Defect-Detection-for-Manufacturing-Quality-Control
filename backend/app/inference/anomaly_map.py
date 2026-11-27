import numpy as np
import torch
from typing import Tuple

def get_anomaly_map_from_patch_scores(
    patch_scores: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Exact implementation from Colab notebook Cell 61 (get_anomaly_map):
    Dynamically determines patch map size (sqrt of num_patches),
    reshapes to (h, w), and computes image-level anomaly score as max patch score.
    """
    if isinstance(patch_scores, torch.Tensor):
        patch_scores = patch_scores.cpu().numpy()

    patch_scores = np.asarray(patch_scores, dtype=np.float32).ravel()
    num_patches = len(patch_scores)
    h = int(np.sqrt(num_patches))
    w = h

    if h * w != num_patches:
        raise ValueError(f"Cannot reshape {num_patches} patches into square map.")

    anomaly_map = patch_scores.reshape(h, w)
    image_score = float(np.max(patch_scores))

    return anomaly_map, image_score

# Backward compatibility alias
def generate_anomaly_map(
    patch_scores: torch.Tensor,
    spatial_grid: Tuple[int, int],
    target_size: Tuple[int, int],
    sigma: float = 4.0
) -> np.ndarray:
    """Returns continuous float32 map resized to target_size."""
    import cv2
    anomaly_map, _ = get_anomaly_map_from_patch_scores(patch_scores)
    target_h, target_w = target_size
    resized = cv2.resize(anomaly_map, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    if sigma > 0:
        ksize = int(sigma * 2) | 1
        resized = cv2.GaussianBlur(resized, (ksize, ksize), 0)
    # Continuous min-max normalization to [0, 1]
    norm_map = cv2.normalize(resized, None, 0.0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return norm_map
