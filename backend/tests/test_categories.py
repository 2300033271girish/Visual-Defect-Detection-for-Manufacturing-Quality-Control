from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_categories_endpoint():
    response = client.get("/categories")
    assert response.status_code == 200
    data = response.json()
    assert "categories" in data
    cats = data["categories"]
    assert len(cats) == 15
    cat_ids = [c["id"] for c in cats]
    assert "bottle" in cat_ids
    assert "cable" in cat_ids
    assert "zipper" in cat_ids
