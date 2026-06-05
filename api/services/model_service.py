import time
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
import torch

from src.utils import load_config, setup_logger
from src.predict import AnomalyPredictor
from src.anomaly_detector import AnomalyDetectorSystem

# Load configuration and setup logging
config = load_config()
logger = setup_logger("model_service", config["logging"]["api_log"], config["logging"]["level"])

class ModelManager:
    """
    Singleton service manager that caches fitted model instances in memory
    for low-latency prediction and dynamic hot-swapping.
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(ModelManager, cls).__new__(cls, *args, **kwargs)
            cls._instance._initialized = False
        return cls._instance
        
    def __init__(self):
        if self._initialized:
            return
            
        self.active_model_type = "isolation_forest"
        self.predictors: Dict[str, Optional[AnomalyPredictor]] = {
            "isolation_forest": None,
            "autoencoder": None
        }
        
        self.model_dir = Path(config["paths"]["model_dir"])
        self.preprocessor_loaded = (self.model_dir / "scaler.pkl").exists()
        
        # Proactively load default model if files exist
        self.load_model("isolation_forest")
        
        self._initialized = True
        
    def load_model(self, model_type: str) -> bool:
        """
        Loads the specified model type into memory cache.
        """
        m_type = model_type.lower()
        if m_type not in self.predictors:
            logger.error(f"Cannot load unknown model type: {model_type}")
            return False
            
        try:
            logger.info(f"Caching model weights for: {m_type}...")
            self.predictors[m_type] = AnomalyPredictor(model_type=m_type, model_dir=str(self.model_dir))
            logger.info(f"Model {m_type} loaded into memory cache successfully.")
            return True
        except Exception as e:
            logger.warning(f"Could not load model {m_type}: {str(e)}")
            self.predictors[m_type] = None
            return False
            
    def get_predictor(self, model_type: str = None) -> AnomalyPredictor:
        """
        Returns the loaded predictor, caching it if not already loaded.
        """
        m_type = (model_type or self.active_model_type).lower()
        if m_type not in self.predictors:
            raise ValueError(f"Unknown model type: {model_type}")
            
        if self.predictors[m_type] is None:
            success = self.load_model(m_type)
            if not success:
                raise RuntimeError(f"Failed to load requested model: {m_type}. Please run training first.")
                
        return self.predictors[m_type]
        
    def predict(self, df: pd.DataFrame, model_type: str = None) -> dict:
        """
        Executes prediction on DataFrame using the cached predictor.
        """
        predictor = self.get_predictor(model_type)
        start_time = time.time()
        results = predictor.predict(df)
        elapsed = time.time() - start_time
        results["elapsed_time_sec"] = elapsed
        results["model_type"] = predictor.model_type
        return results

    def get_status(self) -> dict:
        """
        Returns memory cache load status and GPU information.
        """
        gpu_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
        
        return {
            "gpu_available": gpu_available,
            "gpu_name": gpu_name,
            "isolation_forest_loaded": self.predictors["isolation_forest"] is not None,
            "autoencoder_loaded": self.predictors["autoencoder"] is not None,
            "active_model_type": self.active_model_type
        }
