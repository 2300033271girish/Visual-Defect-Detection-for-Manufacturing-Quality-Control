import torch
import numpy as np
from app.inference.memory_bank import MemoryBank

def test_memory_bank_search():
    mb = MemoryBank(category="test")
    # Generate 100 sample features of dimension 1536
    raw_feats = np.random.randn(100, 1536).astype(np.float32)
    norms = np.linalg.norm(raw_feats, axis=1, keepdims=True)
    normalized_feats = raw_feats / norms

    metadata = {"category": "test", "reference_image_count": 5}
    mb.features = normalized_feats
    mb.metadata = metadata
    mb.tensor_features = torch.from_numpy(normalized_feats).float()
    mb.is_loaded = True

    # Query with one patch identical to first memory bank patch
    query = torch.from_numpy(normalized_feats[:1]).float()
    distances, indices = mb.find_nearest_neighbors(query, k=1)

    assert distances.shape == (1,)
    assert indices.shape == (1,)
    assert indices[0].item() == 0
    assert torch.isclose(distances[0], torch.tensor(0.0), atol=1e-4)
