import os
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
from src.utils import load_config, setup_logger

# Load configuration and initialize logging
config = load_config()
logger = setup_logger("data_loader", config["logging"]["app_log"], config["logging"]["level"])

def load_raw_data(file_path: str = None) -> pd.DataFrame:
    """
    Loads raw CSV transaction data.
    """
    if not file_path:
        file_path = config["paths"]["raw_data_path"]
        
    logger.info(f"Loading raw data from: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raw data file not found at: {file_path}")
        
    df = pd.read_csv(file_path)
    logger.info(f"Loaded dataset containing {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw data by removing missing values and duplicate records.
    """
    initial_rows = df.shape[0]
    
    # Handle missing values (if any)
    if df.isnull().any().any():
        null_count = df.isnull().sum().sum()
        logger.warning(f"Found {null_count} missing values in dataset. Dropping null values...")
        df = df.dropna()
        
    # Drop id column if it exists
    if "id" in df.columns:
        logger.info("Dropping 'id' column from dataset.")
        df = df.drop(columns=["id"])
        
    # Handle duplicates if configured
    if config["preprocessing"]["remove_duplicates"]:
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.info(f"Found {duplicates} duplicate records. Removing them...")
            df = df.drop_duplicates()
            logger.info(f"Removed duplicates. Rows remaining: {df.shape[0]} (removed {initial_rows - df.shape[0]} rows).")
            
    return df

def save_sample_transactions(df: pd.DataFrame, num_normal: int = 100, num_fraud: int = 15) -> None:
    """
    Saves a small set of sample transactions (both normal and fraud) for testing API/dashboard uploads.
    """
    sample_path = Path(config["paths"]["sample_data_path"])
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Filter classes
    normal_df = df[df[config["preprocessing"]["target_col"]] == 0]
    fraud_df = df[df[config["preprocessing"]["target_col"]] == 1]
    
    # Take sample
    normal_sample = normal_df.sample(n=min(num_normal, len(normal_df)), random_state=42)
    fraud_sample = fraud_df.sample(n=min(num_fraud, len(fraud_df)), random_state=42)
    
    # Combine and shuffle
    sample_df = pd.concat([normal_sample, fraud_sample]).sample(frac=1.0, random_state=42)
    
    sample_df.to_csv(sample_path, index=False)
    logger.info(f"Saved {sample_df.shape[0]} sample transactions to: {sample_path}")

def split_data(df: pd.DataFrame):
    """
    Splits the cleaned dataset into training and testing datasets.
    """
    target_col = config["preprocessing"]["target_col"]
    test_size = config["preprocessing"]["test_size"]
    random_state = config["preprocessing"]["random_state"]
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Split data with test size of {test_size}:")
    logger.info(f"Train size: {X_train.shape[0]} (Fraud: {(y_train == 1).sum()})")
    logger.info(f"Test size:  {X_test.shape[0]} (Fraud: {(y_test == 1).sum()})")
    
    return X_train, X_test, y_train, y_test

def get_train_test_data():
    """
    High-level orchestrator to load, clean, sample, and split data.
    """
    df = load_raw_data()
    df = clean_data(df)
    
    # Save test samples
    save_sample_transactions(df)
    
    # Save cleaned data to processed folder
    processed_dir = Path(config["paths"]["processed_data_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_dir / "cleaned_data.csv", index=False)
    logger.info("Saved cleaned dataset to processed directory.")
    
    return split_data(df)
