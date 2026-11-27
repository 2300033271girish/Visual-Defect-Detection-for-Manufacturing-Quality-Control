from PIL import Image
from app.inference.feature_extractor import FeatureExtractor
from app.inference.memory_bank import MemoryBank
from app.inference.patchcore import PatchCoreDetector
from app.config.settings import settings

def test_patchcore_predict(tmp_path):
    extractor = FeatureExtractor(device="cpu")
    detector = PatchCoreDetector(extractor)

    mb = MemoryBank(category="bottle")
    mb.load(settings.models_dir / "bottle")

    dummy_img = Image.new("RGB", (224, 224), color=(200, 200, 200))
    result = detector.predict(dummy_img, mb, threshold=0.50)

    assert "anomaly_score" in result
    assert "prediction" in result
    assert result["prediction"] in ["PASS", "DEFECT"]
    assert result["patch_scores"].shape == (784,)
    assert result["spatial_grid"] == (28, 28)
