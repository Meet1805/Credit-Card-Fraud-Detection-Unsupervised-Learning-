import os
import joblib
import pandas as pd
import numpy as np
import torch
from pathlib import Path

from src.utils import load_config, setup_logger
from src.preprocessing import TransactionPreprocessor
from src.feature_engineering import TransactionFeatureEngineer
from src.train_model import Autoencoder, get_device

# Load configuration and setup logging
config = load_config()
logger = setup_logger("predict", config["logging"]["app_log"], config["logging"]["level"])

class AnomalyPredictor:
    """
    Predictor class that loads models and scaler dynamically to predict
    anomalies in raw transaction data.
    """
    def __init__(self, model_type: str = "isolation_forest", model_dir: str = None):
        self.model_type = model_type.lower()
        self.model_dir = Path(model_dir) if model_dir else Path(config["paths"]["model_dir"])
        
        self.preprocessor = None
        self.feature_engineer = TransactionFeatureEngineer()
        self.model = None
        self.ae_threshold = None
        self.ae_input_dim = None
        
        self._load_pipeline()
        
    def _load_pipeline(self):
        """
        Loads the fitted scaler and target model.
        """
        # Load scaler
        scaler_path = self.model_dir / "scaler.pkl"
        self.preprocessor = TransactionPreprocessor(scaler_path=scaler_path)
        self.preprocessor.load()
        
        # Load model
        if self.model_type == "isolation_forest":
            if_path = self.model_dir / "isolation_forest.pkl"
            if not if_path.exists():
                raise FileNotFoundError(f"Isolation Forest model not found at: {if_path}")
            self.model = joblib.load(if_path)
            logger.info("Loaded Isolation Forest model successfully.")
            
        elif self.model_type == "autoencoder":
            ae_weights_path = self.model_dir / "autoencoder.pth"
            ae_thresh_path = self.model_dir / "autoencoder_threshold.pkl"
            
            if not ae_weights_path.exists() or not ae_thresh_path.exists():
                raise FileNotFoundError("Autoencoder weights or threshold config not found in model directory.")
                
            # Load threshold and input dim
            ae_config = joblib.load(ae_thresh_path)
            self.ae_threshold = ae_config["threshold"]
            self.ae_input_dim = ae_config["input_dim"]
            
            # Initialize model architecture
            hidden_dims = config["models"]["autoencoder"]["hidden_dims"]
            self.device = get_device()
            
            self.model = Autoencoder(self.ae_input_dim, hidden_dims)
            self.model.load_state_dict(torch.load(ae_weights_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            logger.info("Loaded PyTorch Autoencoder model successfully.")
            
        else:
            raise ValueError(f"Unknown model type: {self.model_type}. Select 'isolation_forest' or 'autoencoder'.")

    def predict(self, df: pd.DataFrame) -> dict:
        """
        Accepts a raw Pandas DataFrame and returns a dictionary with:
        - 'predictions': Array of 0 (Normal) and 1 (Anomaly)
        - 'scores': Array of normalized anomaly scores [0, 1] (scores > 0.5 are anomalies)
        - 'raw_scores': Underlying algorithm's scores
        """
        # Ensure only the required columns are kept and they are in the correct order
        required_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise KeyError(f"Required columns {missing_cols} are missing from the input DataFrame.")
            
        df_clean = df[required_cols].copy()
        
        # 1. Feature Engineering
        df_fe = self.feature_engineer.transform(df_clean)
        
        # 2. Scaling
        df_scaled = self.preprocessor.transform(df_fe)
        X = df_scaled.values
        
        if self.model_type == "isolation_forest":
            # predict() returns 1 for inliers and -1 for outliers
            raw_predictions = self.model.predict(X)
            predictions = np.where(raw_predictions == -1, 1, 0)
            
            # decision_function() returns the anomaly score.
            # Lower score means more anomalous (negative for outliers, positive for inliers).
            decision_scores = self.model.decision_function(X)
            
            # Normalize decision score to [0, 1] where > 0.5 represents anomaly.
            # When decision_score is negative, normalized_score is > 0.5
            # We map decision_scores from [-0.5, 0.5] range to [1.0, 0.0]
            scores = 1.0 / (1.0 + np.exp(decision_scores * 8)) # scale factor 8 to spread values
            
            return {
                "predictions": predictions.tolist(),
                "scores": scores.tolist(),
                "raw_scores": decision_scores.tolist()
            }
            
        elif self.model_type == "autoencoder":
            tensor_x = torch.tensor(X, dtype=torch.float32).to(self.device)
            
            with torch.no_grad():
                reconstructed = self.model(tensor_x)
                # MSE loss per transaction
                mse = torch.mean((tensor_x - reconstructed) ** 2, dim=1).cpu().numpy()
                
            # Predictions: 1 if reconstruction error > threshold, else 0
            predictions = (mse > self.ae_threshold).astype(int)
            
            # Normalize score: error / (error + threshold)
            # When error == threshold, score is exactly 0.5
            # As error -> infinity, score -> 1.0
            # When error == 0, score -> 0.0
            scores = mse / (mse + self.ae_threshold)
            
            return {
                "predictions": predictions.tolist(),
                "scores": scores.tolist(),
                "raw_scores": mse.tolist()
            }
            
        return {}
