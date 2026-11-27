import torch
from PIL import Image
from app.inference.feature_extractor import FeatureExtractor

def test_feature_extractor():
    extractor = FeatureExtractor(device="cpu")
    dummy_img = Image.new("RGB", (300, 300), color=(128, 128, 128))
    tensor = extractor.preprocess(dummy_img)
    assert tensor.shape == (1, 3, 224, 224)

    patches, (gh, gw) = extractor.extract_features(tensor)
    assert (gh, gw) == (28, 28)
    assert patches.shape == (784, 1536)

    # Check L2 normalization
    norms = torch.norm(patches, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
