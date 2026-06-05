import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from api.main import app

client = TestClient(app)

def test_health_endpoint():
    """
    Test GET /health.
    """
    with patch("api.services.model_service.ModelManager.get_status") as mock_status:
        mock_status.return_value = {
            "gpu_available": False,
            "gpu_name": None,
            "isolation_forest_loaded": True,
            "autoencoder_loaded": False,
            "active_model_type": "isolation_forest"
        }
        
        response = client.get("/health")
        assert response.status_code == 200
        json_data = response.json()
        assert json_data["status"] == "healthy"
        assert json_data["isolation_forest_loaded"] is True
        assert json_data["autoencoder_loaded"] is False

def test_predict_single_endpoint():
    """
    Test POST /predict/single with mocked model prediction.
    """
    # Create fake transaction payload
    payload = {
        "Time": 120.0,
        "Amount": 45.0,
        **{f"V{i}": 0.5 for i in range(1, 29)}
    }
    
    with patch("api.services.model_service.ModelManager.predict") as mock_predict:
        mock_predict.return_value = {
            "predictions": [0],
            "scores": [0.15],
            "raw_scores": [0.05],
            "model_type": "isolation_forest",
            "elapsed_time_sec": 0.001
        }
        
        response = client.post("/predict/single?model_type=isolation_forest", json=payload)
        
        assert response.status_code == 200
        json_data = response.json()
        assert json_data["is_anomaly"] == 0
        assert json_data["anomaly_score"] == 0.15
        assert json_data["raw_score"] == 0.05

def test_predict_batch_endpoint():
    """
    Test POST /predict/batch with mocked model prediction.
    """
    tx = {
        "Time": 120.0,
        "Amount": 45.0,
        **{f"V{i}": 0.5 for i in range(1, 29)}
    }
    payload = {"transactions": [tx, tx]}
    
    with patch("api.services.model_service.ModelManager.predict") as mock_predict:
        mock_predict.return_value = {
            "predictions": [0, 1],
            "scores": [0.15, 0.75],
            "raw_scores": [0.05, -0.15],
            "model_type": "isolation_forest",
            "elapsed_time_sec": 0.002
        }
        
        response = client.post("/predict/batch?model_type=isolation_forest", json=payload)
        
        assert response.status_code == 200
        json_data = response.json()
        assert json_data["model_type"] == "isolation_forest"
        assert len(json_data["predictions"]) == 2
        assert json_data["predictions"][0]["is_anomaly"] == 0
        assert json_data["predictions"][1]["is_anomaly"] == 1
