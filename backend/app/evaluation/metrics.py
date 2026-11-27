import numpy as np
from typing import List, Dict, Any, Tuple

def compute_roc_auc_pure_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Computes exact Area Under the Receiver Operating Characteristic Curve (ROC AUROC)
    using pure NumPy trapezoidal integration. Independent of NumPy 1.x / 2.x API changes.
    """
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Sort scores in descending order
    desc_indices = np.argsort(-y_score)
    y_true_sorted = y_true[desc_indices]

    tps = np.cumsum(y_true_sorted == 1)
    fps = np.cumsum(y_true_sorted == 0)

    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])

    # Direct trapezoidal integration: sum((y_i + y_{i+1})/2 * (x_{i+1} - x_i))
    dx = fpr[1:] - fpr[:-1]
    y_avg = (tpr[1:] + tpr[:-1]) / 2.0
    auc = np.sum(dx * y_avg)

    return float(auc)

def compute_image_auroc(image_scores: List[float], image_labels: List[int]) -> float:
    """Computes Image-level AUROC score."""
    scores_arr = np.array(image_scores, dtype=np.float64)
    labels_arr = np.array(image_labels, dtype=np.int32)
    return compute_roc_auc_pure_numpy(labels_arr, scores_arr)

def compute_pixel_auroc(
    continuous_maps: List[np.ndarray],
    gt_masks: List[np.ndarray]
) -> float:
    """
    Computes Pixel-level AUROC score.
    
    CRITICAL REQUIREMENT:
    Calculates AUROC strictly from the CONTINUOUS 2D ANOMALY MAPS against ground-truth binary masks.
    Does NOT use RGB heatmap channels.
    """
    flattened_scores = []
    flattened_labels = []

    for cmap, mask in zip(continuous_maps, gt_masks):
        if cmap.shape != mask.shape:
            raise ValueError(f"Shape mismatch: continuous map {cmap.shape} vs mask {mask.shape}")
        
        flattened_scores.append(cmap.ravel())
        flattened_labels.append((mask.ravel() > 0).astype(np.int32))

    all_scores = np.concatenate(flattened_scores)
    all_labels = np.concatenate(flattened_labels)

    return compute_roc_auc_pure_numpy(all_labels, all_scores)

def compute_iou_and_dice(
    binary_pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray]
) -> Tuple[float, float]:
    """Computes Mean Intersection over Union (IoU) and Mean Dice coefficient."""
    ious = []
    dices = []

    for pred, gt in zip(binary_pred_masks, gt_masks):
        p_bool = (pred > 0)
        g_bool = (gt > 0)

        intersection = np.logical_and(p_bool, g_bool).sum()
        union = np.logical_or(p_bool, g_bool).sum()
        pred_sum = p_bool.sum()
        gt_sum = g_bool.sum()

        if union == 0:
            iou = 1.0
        else:
            iou = intersection / union
        ious.append(iou)

        if pred_sum + gt_sum == 0:
            dice = 1.0
        else:
            dice = (2.0 * intersection) / (pred_sum + gt_sum)
        dices.append(dice)

    return float(np.mean(ious)), float(np.mean(dices))

def compute_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    """Computes latency statistics over warmed-up trials: p50, p95, p99, mean, count."""
    if not latencies_ms:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "count": 0}

    arr = np.array(latencies_ms)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
        "count": len(latencies_ms)
    }
