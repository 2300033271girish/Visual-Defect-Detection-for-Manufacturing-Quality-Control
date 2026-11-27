import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

class MemoryBank:
    """
    Manages loading, storing, and searching nearest-neighbor patch embeddings
    for a specific MVTec AD category.
    """
    def __init__(self, category: str, memory_bank_dir: Optional[Path] = None):
        self.category = category
        self.memory_bank_dir = memory_bank_dir
        self.features: Optional[np.ndarray] = None # Shape: [M, C]
        self.tensor_features: Optional[torch.Tensor] = None
        self.metadata: Dict[str, Any] = {}
        self.is_loaded = False

        if memory_bank_dir:
            self.load(memory_bank_dir)

    def load(self, category_dir: Path) -> bool:
        """Loads memory_bank.npy and metadata.json from category model directory."""
        npy_path = category_dir / "memory_bank.npy"
        meta_path = category_dir / "metadata.json"

        if not npy_path.exists():
            return False

        self.features = np.load(str(npy_path))
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {"category": self.category, "reference_image_count": 0}

        # Normalize features if not already L2 normalized
        norms = np.linalg.norm(self.features, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        self.features = self.features / norms

        self.tensor_features = torch.from_numpy(self.features).float()
        self.is_loaded = True
        return True

    def save(self, category_dir: Path, features: np.ndarray, metadata: Dict[str, Any]) -> None:
        """Saves patch embedding numpy matrix and metadata JSON artifact."""
        os.makedirs(category_dir, exist_ok=True)
        npy_path = category_dir / "memory_bank.npy"
        meta_path = category_dir / "metadata.json"

        np.save(str(npy_path), features)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        self.features = features
        self.metadata = metadata
        self.tensor_features = torch.from_numpy(features).float()
        self.is_loaded = True

    def find_nearest_neighbors(self, query_patches: torch.Tensor, k: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes minimum Euclidean distances between query patches and memory bank embeddings.
        
        Args:
            query_patches: Tensor [N, C] of query patch embeddings.
            k: Number of nearest neighbors.
            
        Returns:
            min_distances: Tensor [N] of nearest patch anomaly distances.
            indices: Tensor [N] of matched memory bank index.
        """
        if not self.is_loaded or self.tensor_features is None:
            raise RuntimeError(f"Memory bank for category '{self.category}' is not loaded.")

        # Ensure query patches are on same device and normalized
        query_patches = F.normalize(query_patches, p=2, dim=1)
        device = query_patches.device
        bank_tensor = self.tensor_features.to(device)

        # Vectorized Euclidean Distance calculation: ||a - b||^2 = ||a||^2 + ||b||^2 - 2<a,b>
        # Since vectors are L2 normalized, ||a||^2 = 1 and ||b||^2 = 1 -> dist^2 = 2 - 2 * cosine_sim
        similarity = torch.mm(query_patches, bank_tensor.T) # [N, M]
        distances = torch.sqrt(torch.clamp(2.0 - 2.0 * similarity, min=0.0)) # [N, M]

        min_distances, indices = torch.min(distances, dim=1)
        return min_distances, indices
