import pytest
import numpy as np
# pyrefly: ignore [missing-import]
import torch
from src.train_model import train_isolation_forest, train_autoencoder, Autoencoder

def test_isolation_forest_fit():
    """
    Test fitting of Isolation Forest on mock data.
    """
    # 100 sample transactions with 30 features
    X = np.random.normal(0, 1, (100, 30))
    clf = train_isolation_forest(X)
    
    predictions = clf.predict(X)
    
    # Isolation Forest predicts 1 for normal, -1 for anomalies
    assert set(predictions).issubset({1, -1})

def test_autoencoder_architecture():
    """
    Test Autoencoder architecture forward pass shape.
    """
    input_dim = 30
    hidden_dims = [20, 10, 5, 10, 20]
    
    model = Autoencoder(input_dim, hidden_dims)
    
    # Batch of 8 samples
    x = torch.randn(8, input_dim)
    reconstructed = model(x)
    
    # Output should have exact same shape as input
    assert reconstructed.shape == (8, 30)


def test_autoencoder_training():
    """
    Test that the autoencoder can complete a short training loop on mock data.
    """
    # 100 samples of normal data
    X = np.random.normal(0, 1, (200, 30))
    
    # Fit short training
    # Modify config dynamically for speed in testing
    from src.utils import load_config
    config = load_config()
    config["models"]["autoencoder"]["epochs"] = 1
    config["models"]["autoencoder"]["batch_size"] = 64
    
    model, threshold = train_autoencoder(X, input_dim=30)
    
    assert model is not None
    assert threshold > 0.0
