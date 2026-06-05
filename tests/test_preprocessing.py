import pytest
import pandas as pd
import numpy as np
from src.preprocessing import TransactionPreprocessor
from src.data_loader import clean_data

def test_clean_data():
    """
    Test that cleaning correctly drops duplicates.
    """
    # Create fake dataframe with a duplicate
    data = {
        "Time": [0.0, 10.0, 0.0],
        "V1": [1.0, 2.0, 1.0],
        "Amount": [100.0, 50.0, 100.0],
        "Class": [0, 0, 0]
    }
    df = pd.DataFrame(data)
    
    cleaned_df = clean_data(df)
    
    # Duplicate should be dropped
    assert len(cleaned_df) == 2
    assert cleaned_df.duplicated().sum() == 0

def test_preprocessor_scaling():
    """
    Test that scaling scales Time and Amount, but leaves other columns untouched.
    """
    data = {
        "Time": [0.0, 86400.0],
        "V1": [-1.0, 1.5],
        "Amount": [10.0, 110.0],
        "Class": [0, 0]
    }
    df = pd.DataFrame(data)
    
    preprocessor = TransactionPreprocessor()
    scaled_df = preprocessor.fit_transform(df)
    
    # Time and Amount should be scaled (mean=0, std=1 approximately, but with 2 values they will be -1 and 1)
    assert scaled_df["Time"].values[0] < 0
    assert scaled_df["Time"].values[1] > 0
    assert scaled_df["Amount"].values[0] < 0
    assert scaled_df["Amount"].values[1] > 0
    
    # V1 (a PCA component) should NOT be scaled
    assert scaled_df["V1"].values[0] == -1.0
    assert scaled_df["V1"].values[1] == 1.5

def test_predictor_with_extra_columns():
    """
    Test that AnomalyPredictor.predict successfully handles input DataFrames
    containing extra columns (e.g. 'Class' or index columns).
    """
    from src.predict import AnomalyPredictor
    
    # Create a mock dataframe with all 30 required columns plus 'Class' and an extra metadata column
    required_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    data = {col: [0.0] for col in required_cols}
    data["Class"] = [0]
    data["ExtraColumn"] = ["Some value"]
    
    df = pd.DataFrame(data)
    
    # Initialize predictor (loads default models from 'models/' folder)
    predictor = AnomalyPredictor(model_type="isolation_forest")
    
    # Run prediction
    results = predictor.predict(df)
    
    # Check that predictions are returned successfully
    assert "predictions" in results
    assert "scores" in results
    assert len(results["predictions"]) == 1

