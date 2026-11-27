import io
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_api_predict_valid():
    # Create sample RGB image in memory
    img = Image.new("RGB", (224, 224), color=(150, 150, 150))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/predict",
        data={"category": "bottle"},
        files={"file": ("test_bottle.png", buf, "image/png")}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["category"] == "bottle"
    assert data["prediction"] in ["PASS", "DEFECT"]
    assert "anomaly_score" in data
    assert "processing_time_ms" in data
    assert "latency_breakdown" in data
    assert data["heatmap_url"] is not None
    assert data["mask_url"] is not None
    assert data["overlay_url"] is not None
