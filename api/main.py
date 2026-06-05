import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.utils import load_config, setup_logger
from api.routes import prediction, upload, health, metrics
from api.services.model_service import ModelManager

# Load configuration and setup logging
config = load_config()
logger = setup_logger("api_main", config["logging"]["api_log"], config["logging"]["level"])

# Initialize FastAPI App
app = FastAPI(
    title=config["api"]["title"],
    description="Production-ready real-time financial transaction anomaly and fraud detection system.",
    version=config["api"]["version"],
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict to Streamlit's domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom Request Logging Middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    logger.info(
        f"Method: {request.method} | Path: {request.url.path} | "
        f"Status: {response.status_code} | Latency: {duration:.4f}s"
    )
    return response

# General Exception Handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global unhandled exception on {request.url.path}: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please contact the administrator."}
    )

# Include Routers
app.include_router(prediction.router)
app.include_router(upload.router)
app.include_router(health.router)
app.include_router(metrics.router)

@app.on_event("startup")
def startup_event():
    logger.info("Initializing API application...")
    # Initialize ModelManager to pre-load default model
    manager = ModelManager()
    status = manager.get_status()
    logger.info(
        f"API initialized. Loaded models: "
        f"IForest={status['isolation_forest_loaded']}, Autoencoder={status['autoencoder_loaded']}"
    )
    if not status["isolation_forest_loaded"] and not status["autoencoder_loaded"]:
        logger.warning(
            "CRITICAL: No trained models found in cache! "
            "Please train the system models before making predictions."
        )

@app.on_event("shutdown")
def shutdown_event():
    logger.info("API application shutting down...")
