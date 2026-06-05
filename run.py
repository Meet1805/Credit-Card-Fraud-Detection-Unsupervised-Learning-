import os
import sys
import argparse
import subprocess
from pathlib import Path

# Add project directory to Python path
sys.path.append(str(Path(__file__).resolve().parent))

from src.utils import load_config, setup_logger
from src.anomaly_detector import AnomalyDetectorSystem

config = load_config()
logger = setup_logger("run_cli", config["logging"]["app_log"], config["logging"]["level"])

def run_train(model_type: str = "all"):
    """
    Triggers the training pipeline for specified model types.
    """
    logger.info(f"Initializing system training for {model_type} via CLI...")
    system = AnomalyDetectorSystem()
    system.train_system(model_type=model_type)
    logger.info("CLI training finished. Saved model artifacts.")

def run_evaluate(model_type: str):
    """
    Runs the evaluation module on the test set and generates visualizations.
    """
    logger.info(f"Initializing system evaluation for {model_type} via CLI...")
    
    models_to_evaluate = ["isolation_forest", "autoencoder"] if model_type == "all" else [model_type]
    
    for m in models_to_evaluate:
        logger.info(f"--- Evaluating {m.upper()} ---")
        system = AnomalyDetectorSystem(model_type=m)
        metrics = system.evaluate_system()
        
    logger.info("CLI evaluation finished. Generated metrics and visualizations.")

def start_api():
    """
    Starts the FastAPI production server using Uvicorn.
    """
    logger.info("Starting FastAPI server...")
    port = config["api"]["port"]
    host = config["api"]["host"]
    try:
        # Import uvicorn locally
        import uvicorn
        # Execute uvicorn app:
        # We point it to api.main:app
        uvicorn.run("api.main:app", host=host, port=port, reload=True)
    except Exception as e:
        logger.error(f"Failed to start FastAPI server: {str(e)}")
        sys.exit(1)

def start_ui():
    """
    Starts the Streamlit dashboard.
    """
    logger.info("Starting Streamlit Web Dashboard...")
    app_path = Path(__file__).resolve().parent / "app" / "streamlit_app.py"
    
    # We call Streamlit as a subprocess
    try:
        cmd = ["streamlit", "run", str(app_path)]
        logger.info(f"Running command: {' '.join(cmd)}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
        subprocess.run(cmd, env=env, check=True)
    except KeyboardInterrupt:
        logger.info("Streamlit dashboard terminated.")
    except Exception as e:
        logger.error(f"Failed to start Streamlit: {str(e)}")
        sys.exit(1)

def run_tests():
    """
    Executes unit and integration tests using pytest.
    """
    logger.info("Starting Pytest test suite...")
    test_path = Path(__file__).resolve().parent / "tests"
    try:
        cmd = ["pytest", str(test_path), "-v"]
        logger.info(f"Running command: {' '.join(cmd)}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
        subprocess.run(cmd, env=env, check=True)
    except Exception as e:
        logger.error(f"Test suite execution failed or returned errors: {str(e)}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="🛡️ AI-Powered Anomaly Detection System CLI Controller",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        "action",
        choices=["train", "evaluate", "api", "ui", "test"],
        help="Action to execute:\n"
             "  train    : Train Isolation Forest and PyTorch Autoencoder\n"
             "  evaluate : Evaluate a model and generate charts in visualizations/\n"
             "  api      : Start FastAPI backend web service\n"
             "  ui       : Start Streamlit user dashboard\n"
             "  test     : Run the pytest suite"
    )
    
    parser.add_argument(
        "--model",
        choices=["isolation_forest", "autoencoder", "all"],
        default=None,
        help="Specify target model ('isolation_forest', 'autoencoder', or 'all')"
    )
    
    args = parser.parse_args()
    
    if args.action == "train":
        run_train(args.model or "all")
    elif args.action == "evaluate":
        run_evaluate(args.model or "isolation_forest")
    elif args.action == "api":
        start_api()
    elif args.action == "ui":
        start_ui()
    elif args.action == "test":
        run_tests()

if __name__ == "__main__":
    main()
