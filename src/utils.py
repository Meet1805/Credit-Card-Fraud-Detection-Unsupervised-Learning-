import os
import logging
import yaml
from pathlib import Path
from dotenv import load_dotenv

# Load environmental variables from .env
load_dotenv()

def get_project_root() -> Path:
    """
    Returns the absolute path to the root of the project (AI_Anomaly_Detection_System folder).
    """
    # This file is in src/, so project root is its parent
    return Path(__file__).resolve().parent.parent

def load_config(config_path: str = None) -> dict:
    """
    Loads project configuration from YAML file.
    """
    root = get_project_root()
    if not config_path:
        config_path = os.getenv("CONFIG_PATH", "config/config.yaml")
        
    full_config_path = root / config_path
    
    if not full_config_path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {full_config_path}")
        
    with open(full_config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    # Resolve relative paths in config to absolute paths based on project root
    for key, path_val in config.get("paths", {}).items():
        config["paths"][key] = str(root / path_val)
        
    for key, path_val in config.get("logging", {}).items():
        if key.endswith("_log"):
            config["logging"][key] = str(root / path_val)
            
    return config

def setup_logger(name: str, log_file: str, level: str = "INFO") -> logging.Logger:
    """
    Sets up a logger with a specific name, destination file, and level.
    """
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Get logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    
    # Avoid duplicate handlers if setup_logger is called multiple times
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # File handler
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
    return logger
