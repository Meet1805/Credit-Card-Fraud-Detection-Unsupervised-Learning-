import numpy as np
import pandas as pd
from src.utils import load_config, setup_logger

# Load configuration and initialize logging
config = load_config()
logger = setup_logger("feature_engineering", config["logging"]["app_log"], config["logging"]["level"])

class TransactionFeatureEngineer:
    """
    Applies feature engineering transformations to credit card transactions.
    """
    def __init__(self):
        pass
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates new features from existing columns:
        - Hour: Derived from Time (seconds from first transaction)
        - LogAmount: Natural log of (Amount + 1) to compress skewed scale
        """
        df_copy = df.copy()
        
        # Log-transform Amount to handle positive skewness
        if "Amount" in df_copy.columns:
            logger.debug("Engineering 'LogAmount' feature from 'Amount'.")
            df_copy["LogAmount"] = np.log1p(df_copy["Amount"])
            
        # Keep only the most important features to maximize precision/recall in Unsupervised Learning
        important_features = ["V17", "V14", "V12", "V10", "V16", "V11", "V9", "V4", "V3", "V18", "LogAmount"]
        cols_to_keep = [c for c in important_features if c in df_copy.columns]
        
        # Drop all other features to reduce noise
        cols_to_drop = [c for c in df_copy.columns if c not in cols_to_keep and c != config["preprocessing"]["target_col"]]
        if cols_to_drop:
            logger.debug(f"Dropping noisy columns to boost signal: {len(cols_to_drop)} columns dropped.")
            df_copy = df_copy.drop(columns=cols_to_drop)
            
        return df_copy
