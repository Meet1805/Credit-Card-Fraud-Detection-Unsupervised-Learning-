from fastapi import APIRouter, HTTPException, Query
from api.schemas.response_schema import MetricsResponse
from src.anomaly_detector import AnomalyDetectorSystem
from src.utils import load_config, setup_logger

# Load configuration and setup logging
config = load_config()
logger = setup_logger("metrics_route", config["logging"]["api_log"], config["logging"]["level"])

router = APIRouter(
    prefix="/metrics",
    tags=["Model Metrics"]
)

@router.get("", response_model=MetricsResponse)
async def get_metrics(
    model_type: str = Query("isolation_forest", description="Model type: 'isolation_forest' or 'autoencoder'")
):
    """
    Runs model evaluation on the test split and returns current metrics.
    Useful for checking how the model handles class imbalance.
    """
    m_type = model_type.lower()
    if m_type not in ["isolation_forest", "autoencoder"]:
        raise HTTPException(status_code=400, detail="Invalid model type. Choose 'isolation_forest' or 'autoencoder'.")
        
    try:
        logger.info(f"Received metrics request for {m_type}. Running test evaluation...")
        system = AnomalyDetectorSystem(model_type=m_type)
        metrics = system.evaluate_system()
        
        return MetricsResponse(
            model_type=m_type,
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1_score=metrics["f1_score"],
            roc_auc=metrics["roc_auc"],
            pr_auc=metrics["pr_auc"],
            false_positive_rate=metrics["false_positive_rate"],
            confusion_matrix=metrics["confusion_matrix"]
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404, 
            detail=f"Model files not found for {m_type}. Please run training first. Error: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Error compiling metrics for {m_type}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Metrics retrieval error: {str(e)}")
