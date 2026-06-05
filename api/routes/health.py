from fastapi import APIRouter
from api.schemas.response_schema import HealthResponse
from api.services.model_service import ModelManager

router = APIRouter(
    prefix="/health",
    tags=["System Health"]
)

model_manager = ModelManager()

@router.get("", response_model=HealthResponse)
async def check_health():
    """
    Get API status, active models, and CUDA GPU details.
    """
    status = model_manager.get_status()
    
    return HealthResponse(
        status="healthy",
        gpu_available=status["gpu_available"],
        gpu_name=status["gpu_name"],
        isolation_forest_loaded=status["isolation_forest_loaded"],
        autoencoder_loaded=status["autoencoder_loaded"]
    )
