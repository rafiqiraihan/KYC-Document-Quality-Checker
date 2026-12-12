
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def create_test_image():
    """Create a valid in-memory image for API testing."""
    image = Image.new("RGB", (640, 400), color="white")

    image_buffer = io.BytesIO()
    image.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    return image_buffer


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_valid_image(client):
    image_buffer = create_test_image()

    response = client.post(
        "/predict",
        files={
            "file": ("test.png", image_buffer, "image/png")
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_class"] in {
        "good", "blur", "low_light", "glare"
    }
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_invalid_image(client):
    response = client.post(
        "/predict",
        files={
            "file": ("invalid.txt", b"not an image", "text/plain")
        }
    )

    assert response.status_code == 400


def test_predict_empty_image(client):
    response = client.post(
        "/predict",
        files={
            "file": ("empty.png", b"", "image/png")
        }
    )

    assert response.status_code == 400
