import io
from PIL import Image
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app
from app.inference.model_manager import model_manager

client = TestClient(app)

def test_negative_invalid_category():
    img = Image.new("RGB", (100, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/predict",
        data={"category": "invalid_category_xyz"},
        files={"file": ("test.png", buf, "image/png")}
    )
    assert response.status_code == 400
    assert "Unsupported category" in response.json()["detail"]

def test_negative_empty_file():
    response = client.post(
        "/predict",
        data={"category": "bottle"},
        files={"file": ("empty.png", io.BytesIO(b""), "image/png")}
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()

def test_negative_corrupted_file():
    corrupted_bytes = b"NOT_AN_IMAGE_FILE_HEADER_DATA"
    response = client.post(
        "/predict",
        data={"category": "bottle"},
        files={"file": ("corrupt.png", io.BytesIO(corrupted_bytes), "image/png")}
    )
    assert response.status_code == 400
    assert "Invalid image format" in response.json()["detail"]

def test_negative_degraded_mode_missing_model():
    # Remove toothbrush from memory dictionary and mock load_category to return False
    saved_mb = model_manager.memory_banks.pop("toothbrush", None)
    with patch.object(model_manager, "load_category", return_value=False):
        try:
            img = Image.new("RGB", (100, 100))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)

            response = client.post(
                "/predict",
                data={"category": "toothbrush"},
                files={"file": ("toothbrush.png", buf, "image/png")}
            )
            assert response.status_code == 200
            data = response.json()
            assert data["degraded_mode"] is True
            assert data["prediction"] == "DEGRADED"
            assert "Degraded Mode" in data["status_message"]
        finally:
            if saved_mb:
                model_manager.memory_banks["toothbrush"] = saved_mb
