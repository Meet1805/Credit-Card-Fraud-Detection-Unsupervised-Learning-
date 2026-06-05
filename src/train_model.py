import os
import time
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.utils import load_config, setup_logger
from src.preprocessing import TransactionPreprocessor
from src.feature_engineering import TransactionFeatureEngineer

# Load configuration and setup logging
config = load_config()
logger = setup_logger("train_model", config["logging"]["app_log"], config["logging"]["level"])

# Define PyTorch Autoencoder Architecture
class Autoencoder(nn.Module):
    """
    Symmetric PyTorch Autoencoder for Anomaly Detection.
    Compresses inputs into a bottleneck representation and reconstructs them.
    """
    def __init__(self, input_dim: int, hidden_dims: list):
        super(Autoencoder, self).__init__()
        
        # Encoder Layers
        encoder_layers = []
        last_dim = input_dim
        for h_dim in hidden_dims[:len(hidden_dims)//2 + 1]:
            encoder_layers.append(nn.Linear(last_dim, h_dim))
            encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(nn.ReLU())
            last_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder Layers
        decoder_layers = []
        for h_dim in hidden_dims[len(hidden_dims)//2 + 1:]:
            decoder_layers.append(nn.Linear(last_dim, h_dim))
            decoder_layers.append(nn.BatchNorm1d(h_dim))
            decoder_layers.append(nn.ReLU())
            last_dim = h_dim
        # Final layer to reconstruct input
        decoder_layers.append(nn.Linear(last_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def get_device() -> torch.device:
    """
    Determines whether GPU (CUDA) is available and should be used.
    """
    force_device = os.getenv("FORCE_DEVICE", "cuda").lower()
    if force_device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        logger.info(f"Using GPU for PyTorch Autoencoder training: {device_name}")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU for PyTorch Autoencoder training.")
    return device

def train_autoencoder(X_train: np.ndarray, input_dim: int) -> tuple:
    """
    Trains the PyTorch Autoencoder on the provided numpy array (normal data).
    Returns the trained model and the reconstruction threshold (based on contamination).
    """
    device = get_device()
    
    # Hyperparameters
    epochs = int(config["models"]["autoencoder"]["epochs"])
    batch_size = int(config["models"]["autoencoder"]["batch_size"])
    lr = float(config["models"]["autoencoder"]["learning_rate"])
    wd = float(config["models"]["autoencoder"]["weight_decay"])
    hidden_dims = config["models"]["autoencoder"]["hidden_dims"]
    
    # Set up PyTorch dataset & loader
    tensor_x = torch.tensor(X_train, dtype=torch.float32)
    dataset = TensorDataset(tensor_x)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Initialize model, loss, and optimizer
    model = Autoencoder(input_dim, hidden_dims).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    
    logger.info("Starting Autoencoder training...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        start_time = time.time()
        for batch in dataloader:
            inputs = batch[0].to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * inputs.size(0)
            
        epoch_loss /= len(dataloader.dataset)
        elapsed = time.time() - start_time
        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.6f} | Time: {elapsed:.2f}s")
            
    # Calculate reconstruction threshold on the training set
    model.eval()
    logger.info("Calculating Autoencoder anomaly reconstruction threshold...")
    with torch.no_grad():
        inputs_all = tensor_x.to(device)
        reconstructed = model(inputs_all)
        # Calculate MSE per sample
        mse = torch.mean((inputs_all - reconstructed) ** 2, dim=1).cpu().numpy()
        
    contamination_percentile = config["models"]["autoencoder"]["contamination_percentile"]
    threshold = np.percentile(mse, contamination_percentile)
    logger.info(f"Autoencoder Reconstruction Threshold (at {contamination_percentile} percentile): {threshold:.6f}")
    
    return model, threshold

def train_isolation_forest(X_train: np.ndarray) -> IsolationForest:
    """
    Trains Scikit-Learn Isolation Forest model.
    """
    params = config["models"]["isolation_forest"]
    logger.info(f"Training Isolation Forest with contamination={params['contamination']}, n_estimators={params['n_estimators']}")
    
    clf = IsolationForest(
        n_estimators=params["n_estimators"],
        contamination=params["contamination"],
        random_state=params["random_state"],
        n_jobs=-1
    )
    
    start_time = time.time()
    clf.fit(X_train)
    logger.info(f"Isolation Forest trained in {time.time() - start_time:.2f}s.")
    return clf

def run_training(X_train_df: pd.DataFrame, y_train: pd.Series, model_type: str = "all"):
    """
    Orchestrates the training pipeline:
    - Filters to only normal transactions (Class 0)
    - Feature Engineering
    - Preprocessing scaling (and saves scaler.pkl)
    - Trains Isolation Forest (if model_type is 'all' or 'isolation_forest')
    - Trains Autoencoder (if model_type is 'all' or 'autoencoder')
    """
    model_dir = Path(config["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Filter normal data for training
    # For anomaly detection, we want to train the models strictly on Normal Transactions.
    logger.info("Filtering training data to include normal transactions (Class 0) only.")
    normal_idx = y_train == 0
    X_train_normal = X_train_df[normal_idx]
    
    # 2. Feature Engineering
    logger.info("Applying feature engineering on training data...")
    fe = TransactionFeatureEngineer()
    X_train_fe = fe.transform(X_train_normal)
    
    # 3. Scaling
    logger.info("Applying standard scaling on training data...")
    preprocessor = TransactionPreprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train_fe)
    preprocessor.save()
    
    # Convert engineered and scaled features to numpy
    X_train_np = X_train_scaled.values
    input_dim = X_train_np.shape[1]
    logger.info(f"Final training input dimension: {input_dim}")
    
    # 4. Train Isolation Forest
    if model_type.lower() in ["all", "isolation_forest"]:
        if_model = train_isolation_forest(X_train_np)
        if_path = model_dir / "isolation_forest.pkl"
        joblib.dump(if_model, if_path)
        logger.info(f"Saved Isolation Forest model to: {if_path}")
    else:
        logger.info("Skipping Isolation Forest training.")
    
    # 5. Train PyTorch Autoencoder (utilizing GPU if available)
    if model_type.lower() in ["all", "autoencoder"]:
        try:
            ae_model, ae_threshold = train_autoencoder(X_train_np, input_dim)
            
            # Save Autoencoder model and threshold
            ae_path = model_dir / "autoencoder.pth"
            torch.save(ae_model.state_dict(), ae_path)
            logger.info(f"Saved Autoencoder model weights to: {ae_path}")
            
            ae_thresh_path = model_dir / "autoencoder_threshold.pkl"
            joblib.dump({"threshold": ae_threshold, "input_dim": input_dim}, ae_thresh_path)
            logger.info(f"Saved Autoencoder threshold config to: {ae_thresh_path}")
        except Exception as e:
            logger.error(f"Error during Autoencoder GPU/CPU training: {str(e)}", exc_info=True)
            logger.warning("Autoencoder training failed.")
    else:
        logger.info("Skipping Autoencoder training.")
        
    logger.info("Model training pipeline finished successfully.")
