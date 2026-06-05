import os
import joblib
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from src.utils import load_config, setup_logger

# Load configuration and initialize logging
config = load_config()
logger = setup_logger("preprocessing", config["logging"]["app_log"], config["logging"]["level"])

class TransactionPreprocessor:
    """
    Preprocessor class that standardizes specific features (e.g., Time and Amount)
    using StandardScaler and saves the state to a pkl file.
    """
    def __init__(self, scaler_path: str = None):
        if scaler_path:
            self.scaler_path = Path(scaler_path)
        else:
            self.scaler_path = Path(config["paths"]["model_dir"]) / "scaler.pkl"
            
        self.scaler = None
        self.features_to_scale = config["preprocessing"]["features_to_scale"]
        
    def fit(self, df: pd.DataFrame) -> 'TransactionPreprocessor':
        """
        Fits the StandardScaler on the target columns of the dataframe.
        """
        logger.info(f"Fitting StandardScaler on features: {self.features_to_scale}")
        # Validate columns exist
        missing_cols = [col for col in self.features_to_scale if col not in df.columns]
        if missing_cols:
            raise KeyError(f"Expected columns {missing_cols} are missing from the input dataframe.")
            
        self.scaler = StandardScaler()
        self.scaler.fit(df[self.features_to_scale])
        return self
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms the dataframe by scaling the configured features.
        """
        if self.scaler is None:
            raise ValueError("Preprocessor has not been fitted yet or loaded from scaler.pkl.")
            
        df_copy = df.copy()
        
        # Scale the target columns
        df_copy[self.features_to_scale] = self.scaler.transform(df_copy[self.features_to_scale])
        return df_copy
        
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fits and transforms the dataframe in a single step.
        """
        return self.fit(df).transform(df)
        
    def save(self, path: str = None) -> None:
        """
        Saves the fitted scaler object using joblib.
        """
        save_path = Path(path) if path else self.scaler_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        if self.scaler is None:
            raise ValueError("Cannot save an unfitted scaler.")
            
        joblib.dump(self.scaler, save_path)
        logger.info(f"Saved preprocessor scaler to: {save_path}")
        
    def load(self, path: str = None) -> 'TransactionPreprocessor':
        """
        Loads a pre-fitted scaler object using joblib.
        """
        load_path = Path(path) if path else self.scaler_path
        
        if not load_path.exists():
            raise FileNotFoundError(f"Scaler file not found at: {load_path}")
            
        self.scaler = joblib.load(load_path)
        logger.info(f"Loaded preprocessor scaler from: {load_path}")
        return self
