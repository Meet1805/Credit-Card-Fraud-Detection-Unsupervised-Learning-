from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class PredictionResult(BaseModel):
    """
    Holds prediction output for a single transaction.
    """
    is_anomaly: int = Field(..., description="0 for normal transaction, 1 for suspected fraud")
    anomaly_score: float = Field(..., description="Normalized anomaly score in range [0, 1]. Scores > 0.5 are anomalies.")
    raw_score: float = Field(..., description="Unscaled, raw decision score or reconstruction error from the model.")

class PredictionResponse(BaseModel):
    """
    Model wrapper for transaction predictions.
    """
    model_type: str = Field(..., description="The model configuration type used (e.g. isolation_forest or autoencoder)")
    predictions: List[PredictionResult]
    elapsed_time_sec: float = Field(..., description="Inference latency in seconds")

class UploadResponse(BaseModel):
    """
    Summary response after uploading a CSV transaction log.
    """
    message: str = Field(..., description="Success or error status explanation")
    total_transactions: int = Field(..., description="Count of parsed transactions")
    anomalies_detected: int = Field(..., description="Number of fraudulent anomalies identified")
    model_type: str = Field(..., description="Model type used for batch prediction")
    anomalous_transactions: List[Dict[str, Any]] = Field(..., description="List of transaction records predicted as fraudulent")

class HealthResponse(BaseModel):
    """
    System status details.
    """
    status: str = Field(..., description="App status, typically 'healthy'")
    gpu_available: bool = Field(..., description="Whether PyTorch detected a CUDA GPU")
    gpu_name: Optional[str] = Field(None, description="Active GPU device name if available")
    isolation_forest_loaded: bool = Field(..., description="Whether Isolation Forest binary is loaded")
    autoencoder_loaded: bool = Field(..., description="Whether Autoencoder weights are loaded")

class MetricsResponse(BaseModel):
    """
    Model validation metrics on test partition.
    """
    model_type: str = Field(..., description="Model configuration evaluated")
    precision: float = Field(..., description="Precision score")
    recall: float = Field(..., description="Recall / Fraud Detection Rate score")
    f1_score: float = Field(..., description="F1-score")
    roc_auc: float = Field(..., description="Receiver Operating Characteristic AUC")
    pr_auc: float = Field(..., description="Precision-Recall Area Under Curve")
    false_positive_rate: float = Field(..., description="False Positive Rate (FPR)")
    confusion_matrix: Dict[str, int] = Field(..., description="Confusion matrix elements: tn, fp, fn, tp")
