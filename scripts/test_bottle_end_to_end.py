import io
import sys
import time
from pathlib import Path
from PIL import Image

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from app.inference.model_manager import model_manager

def test_bottle_inference():
    print("=" * 60)
    print("Executing End-to-End Test for Category: BOTTLE")
    print("=" * 60)

    # Create a realistic test image with a synthetic defect spot
    img = Image.new("RGB", (224, 224), color=(200, 200, 200))
    # Draw a defect spot in center
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    draw.rectangle([90, 90, 134, 134], fill=(20, 20, 20)) # dark contamination defect

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    print(f"Test image prepared: {len(img_bytes)} bytes")
    t0 = time.time()
    result = model_manager.predict(
        category="bottle",
        image_bytes=img_bytes
    )
    total_time = time.time() - t0

    print(f"\n[Result Verification]")
    print(f"  Category:         {result['category']}")
    print(f"  Prediction:       {result['prediction']}")
    print(f"  Anomaly Score:    {result['anomaly_score']:.4f}")
    print(f"  Threshold:        {result['threshold']:.4f}")
    print(f"  Pixel Threshold:  {result['pixel_threshold']}")
    print(f"  Total Latency:    {result['processing_time_ms']} ms")
    print(f"  Latency Breakdown:")
    for k, v in result['latency_breakdown'].items():
        print(f"    - {k}: {v} ms")
    print(f"  Bounding Boxes:   {len(result['bounding_boxes'])} detected")
    for idx, b in enumerate(result['bounding_boxes']):
        print(f"    Box #{idx+1}: [{b.x}, {b.y}, {b.width}, {b.height}], Area: {b.area}px")
    print(f"  Heatmap Data URL: {result['heatmap_url'][:40]}... (base64 PNG)")
    print(f"  Mask Data URL:    {result['mask_url'][:40]}... (base64 PNG)")
    print(f"  Overlay Data URL: {result['overlay_url'][:40]}... (base64 PNG)")

    assert result['category'] == 'bottle'
    assert result['prediction'] in ['PASS', 'DEFECT']
    assert result['anomaly_score'] > 0
    assert result['processing_time_ms'] > 0
    assert len(result['heatmap_url']) > 100
    assert len(result['overlay_url']) > 100

    print("\n[SUCCESS] End-to-End Test for 'bottle' passed completely!")

if __name__ == "__main__":
    test_bottle_inference()
