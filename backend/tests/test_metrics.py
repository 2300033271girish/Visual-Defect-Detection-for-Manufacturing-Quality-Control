import numpy as np
from app.evaluation.metrics import (
    compute_image_auroc,
    compute_pixel_auroc,
    compute_iou_and_dice,
    compute_latency_stats
)

def test_evaluation_metrics():
    # Test Image AUROC
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [0, 0, 1, 1]
    img_auroc = compute_image_auroc(scores, labels)
    assert img_auroc == 1.0

    # Test Pixel AUROC on continuous map vs GT mask
    cmap1 = np.array([[0.1, 0.9], [0.1, 0.8]], dtype=np.float32)
    gt1 = np.array([[0, 1], [0, 1]], dtype=np.uint8)

    pix_auroc = compute_pixel_auroc([cmap1], [gt1])
    assert pix_auroc == 1.0

    # Test IoU and Dice
    pred_mask = np.array([[0, 1], [0, 1]], dtype=np.uint8)
    gt_mask = np.array([[0, 1], [0, 1]], dtype=np.uint8)
    iou, dice = compute_iou_and_dice([pred_mask], [gt_mask])
    assert iou == 1.0
    assert dice == 1.0

    # Test Latency stats
    latencies = [10.0, 20.0, 30.0, 40.0, 50.0]
    stats = compute_latency_stats(latencies)
    assert stats["p50"] == 30.0
    assert stats["count"] == 5
