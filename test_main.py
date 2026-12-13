import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture
def client():
    """Фикстура: TestClient внутри контекстного менеджера lifespan."""
    with TestClient(app) as test_client:
        yield test_client


def test_predict_happy_path(client):
    """Позитивный тест: корректный JSON → 200 OK."""
    payload = {
        "f0": 0.5, "f1": -1.2, "f2": 0.3, "f3": 1.1, "f4": -0.4,
        "f5": 0.8, "f6": -0.9, "f7": 0.2, "f8": 1.5, "f9": -0.1,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_class" in data
    assert "probabilities" in data
    assert "model_status" in data
    assert isinstance(data["probabilities"], list)
    assert len(data["probabilities"]) == 2


def test_predict_validation_error(client):
    """Негативный тест: отсутствует поле f0 → 422."""
    payload = {
        "f1": -1.2, "f2": 0.3, "f3": 1.1, "f4": -0.4,
        "f5": 0.8, "f6": -0.9, "f7": 0.2, "f8": 1.5, "f9": -0.1,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422