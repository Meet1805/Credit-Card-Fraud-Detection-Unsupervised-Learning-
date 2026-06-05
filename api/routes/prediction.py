import time
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from typing import List

from api.schemas.request_schema import TransactionInput, BatchPredictionInput
from api.schemas.response_schema import PredictionResult, PredictionResponse
from api.services.model_service import ModelManager

router = APIRouter(
    prefix="/predict",
    tags=["Prediction"]
)

# Initialize ModelManager singleton
model_manager = ModelManager()

@router.post("/single", response_model=PredictionResult)
async def predict_single(
    transaction: TransactionInput,
    model_type: str = Query("isolation_forest", description="Model type: 'isolation_forest' or 'autoencoder'")
):
    """
    Predict anomaly for a single transaction.
    """
    try:
        # Convert Pydantic request model to Pandas DataFrame
        df = pd.DataFrame([transaction.model_dump()])
        
        # Predict
        results = model_manager.predict(df, model_type=model_type)
        
        return PredictionResult(
            is_anomaly=results["predictions"][0],
            anomaly_score=results["scores"][0],
            raw_score=results["raw_scores"][0]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@router.post("/batch", response_model=PredictionResponse)
async def predict_batch(
    payload: BatchPredictionInput,
    model_type: str = Query("isolation_forest", description="Model type: 'isolation_forest' or 'autoencoder'")
):
    """
    Predict anomaly for a batch of transactions.
    """
    try:
        # Convert list of Pydantic models to Pandas DataFrame
        data_list = [tx.model_dump() for tx in payload.transactions]
        if not data_list:
            raise HTTPException(status_code=400, detail="Transaction list cannot be empty.")
            
        df = pd.DataFrame(data_list)
        
        # Predict
        results = model_manager.predict(df, model_type=model_type)
        
        predictions_out = []
        for i in range(len(results["predictions"])):
            predictions_out.append(
                PredictionResult(
                    is_anomaly=results["predictions"][i],
                    anomaly_score=results["scores"][i],
                    raw_score=results["raw_scores"][i]
                )
            )
            
        return PredictionResponse(
            model_type=results["model_type"],
            predictions=predictions_out,
            elapsed_time_sec=results["elapsed_time_sec"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
