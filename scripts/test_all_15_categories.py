import io
import sys
import time
from pathlib import Path
from PIL import Image

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from app.inference.model_manager import model_manager
from app.config.settings import settings

def test_all_categories():
    print("=" * 65)
    print(f"Testing All {len(settings.categories)} MVTec Categories End-to-End")
    print("=" * 65)

    # Simple 224x224 test image
    img = Image.new("RGB", (224, 224), color=(180, 180, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    passed_cats = []
    for idx, cat in enumerate(settings.categories, 1):
        t0 = time.perf_counter()
        res = model_manager.predict(category=cat, image_bytes=img_bytes)
        dur = (time.perf_counter() - t0) * 1000.0

        assert res["category"] == cat
        assert res["prediction"] in ["PASS", "DEFECT"]
        assert res["anomaly_score"] > 0
        assert res["heatmap_url"].startswith("data:image/png;base64,")
        assert res["mask_url"].startswith("data:image/png;base64,")
        assert res["overlay_url"].startswith("data:image/png;base64,")

        print(f"[{idx:02d}/15] {cat:<12} | {res['prediction']} | Score: {res['anomaly_score']:.4f} | Thresh: {res['threshold']:.2f} | PixThresh: {res['pixel_threshold']} | Latency: {dur:.1f}ms")
        passed_cats.append(cat)

    print("=" * 65)
    print(f"ALL {len(passed_cats)}/{len(settings.categories)} CATEGORIES PASSED END-TO-END TEST SUCCESSFULLY!")
    print("=" * 65)

if __name__ == "__main__":
    test_all_categories()
