import time
import torch
from PIL import Image
from typing import Dict, Any, Tuple
from app.inference.feature_extractor import FeatureExtractor
from app.inference.memory_bank import MemoryBank
from app.config.settings import settings

class PatchCoreDetector:
    """
    CP1: PatchCore-style Unsupervised Feature-Memory Anomaly Detector.
    Matches exact Colab notebook pipeline:
    extract_patch_features -> L2 normalize -> nearest neighbor distance -> max patch anomaly score.
    """
    def __init__(self, feature_extractor: FeatureExtractor):
        self.extractor = feature_extractor
        self.scoring_strategy = getattr(settings, "scoring_strategy", "max")
        self.top_k = getattr(settings, "top_k_patches", 9)

    def predict(
        self,
        pil_img: Image.Image,
        memory_bank: MemoryBank,
        threshold: float
    ) -> Dict[str, Any]:
        """
        Executes CP1 prediction pipeline.
        
        Returns dict with:
            anomaly_score: float (max patch distance, matching Colab notebook)
            prediction: 'PASS' or 'DEFECT'
            patch_scores: torch.Tensor [num_patches]
            spatial_grid: (h, w)
            latency: timing dict in ms
        """
        t0 = time.perf_counter()

        # Step 1: Preprocessing (Resize 224x224, Normalize ImageNet)
        input_tensor = self.extractor.preprocess(pil_img)
        t1 = time.perf_counter()

        # Step 2: ResNet50 intermediate feature extraction (layer2 + layer3 spatially aligned)
        patch_embeddings, spatial_grid = self.extractor.extract_features(input_tensor)
        t2 = time.perf_counter()

        # Step 3: Nearest-Neighbor Distance Search against Category Memory Bank
        patch_distances, _ = memory_bank.find_nearest_neighbors(patch_embeddings)
        t3 = time.perf_counter()

        # Step 4: Compute Image Anomaly Score (matches notebook: max patch score)
        if self.scoring_strategy == "max":
            image_score = float(torch.max(patch_distances).item())
        else:
            k_val = min(self.top_k, patch_distances.numel())
            topk_vals, _ = torch.topk(patch_distances, k_val)
            image_score = float(torch.mean(topk_vals).item())

        prediction = "DEFECT" if image_score >= threshold else "PASS"

        latency = {
            "preprocessing_ms": round((t1 - t0) * 1000.0, 2),
            "feature_extraction_ms": round((t2 - t1) * 1000.0, 2),
            "nearest_neighbor_ms": round((t3 - t2) * 1000.0, 2),
        }

        return {
            "anomaly_score": image_score,
            "prediction": prediction,
            "patch_scores": patch_distances.cpu(),
            "spatial_grid": spatial_grid,
            "latency": latency
        }
