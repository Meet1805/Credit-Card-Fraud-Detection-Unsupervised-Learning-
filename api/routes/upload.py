import io
import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from typing import List, Dict, Any

from api.schemas.response_schema import UploadResponse
from api.services.model_service import ModelManager

router = APIRouter(
    prefix="/upload",
    tags=["CSV Upload"]
)

# Initialize ModelManager singleton
model_manager = ModelManager()

REQUIRED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

@router.post("", response_model=UploadResponse)
async def upload_csv(
    file: UploadFile = File(..., description="CSV file containing credit card transactions with schema (Time, V1-V28, Amount)"),
    model_type: str = Query("isolation_forest", description="Model type: 'isolation_forest' or 'autoencoder'")
):
    """
    Upload a CSV of transactions, run anomaly detection, and return detailed fraud logs.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
        
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {str(e)}")
        
    # Check column coverage
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=400, 
            detail=f"Uploaded CSV is missing required transaction columns: {missing_cols}"
        )
        
    try:
        # Save a copy of raw rows to return fraudulent details
        # Remove target Class if present in uploaded file to prevent leakage
        df_predict = df[REQUIRED_COLUMNS].copy()
        
        # Predict
        results = model_manager.predict(df_predict, model_type=model_type)
        
        predictions = results["predictions"]
        scores = results["scores"]
        
        # Identify anomalies
        anomaly_indices = [i for i, val in enumerate(predictions) if val == 1]
        
        # Pull original rows for anomalies and add score metadata
        anomalies_list: List[Dict[str, Any]] = []
        for idx in anomaly_indices:
            row_dict = df.iloc[idx].to_dict()
            row_dict["anomaly_score"] = scores[idx]
            # Convert class from float/int if present to keep output clean
            if "Class" in row_dict:
                row_dict["Class"] = int(row_dict["Class"])
            anomalies_list.append(row_dict)
            
        return UploadResponse(
            message="CSV processed successfully.",
            total_transactions=len(df),
            anomalies_detected=len(anomaly_indices),
            model_type=results["model_type"],
            anomalous_transactions=anomalies_list
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error running batch processing: {str(e)}")
