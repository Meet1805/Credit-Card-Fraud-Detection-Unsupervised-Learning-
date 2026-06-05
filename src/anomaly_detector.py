import os
import pandas as pd
from pathlib import Path
from src.utils import load_config, setup_logger
from src.data_loader import get_train_test_data
from src.train_model import run_training
from src.predict import AnomalyPredictor
from src.evaluate import evaluate_model
from src.visualization import (
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_pca_2d,
    plot_anomaly_score_distribution,
    plot_amount_analysis,
    plot_confusion_matrix,
    plot_roc_pr_curves
)

# Load configuration and setup logging
config = load_config()
logger = setup_logger("anomaly_detector", config["logging"]["anomaly_log"], config["logging"]["level"])

class AnomalyDetectorSystem:
    """
    Main system interface that orchestrates loading data, training models,
    generating predictions, running evaluations, and producing visualizations.
    """
    def __init__(self, model_type: str = "isolation_forest"):
        self.model_type = model_type.lower()
        self.model_dir = Path(config["paths"]["model_dir"])
        self.visualization_dir = Path(config["paths"]["visualization_dir"])
        
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.visualization_dir.mkdir(parents=True, exist_ok=True)
        
        self.predictor = None
        
    def train_system(self, model_type: str = "all") -> None:
        """
        Runs the training pipeline for specified model types.
        """
        logger.info(f"Initializing system training pipeline for: {model_type}...")
        # Get train/test splits
        X_train, X_test, y_train, y_test = get_train_test_data()
        
        # Train and save models
        run_training(X_train, y_train, model_type=model_type)
        logger.info("System training pipeline completed successfully!")
        
    def evaluate_system(self) -> dict:
        """
        Loads the trained model, runs inference on the test split,
        calculates metrics, and generates all 8 required visualizations.
        """
        logger.info(f"Evaluating system with model type: {self.model_type}")
        
        # Load raw and split it (split_data is deterministic due to random_state)
        # This gives us the exact same test dataset that the training run generated.
        X_train, X_test, y_train, y_test = get_train_test_data()
        
        # 1. Initialize predictor
        self.predictor = AnomalyPredictor(model_type=self.model_type)
        
        # 2. Predict on test set
        predictions = self.predictor.predict(X_test)
        
        # 3. Calculate metrics
        metrics = evaluate_model(y_test, predictions, self.model_type)
        
        # 4. Generate all required visualizations
        logger.info("Generating evaluation visualizations...")
        
        # Load the whole cleaned data for general stats (class dist, corr heatmap, amount boxplot)
        cleaned_df_path = Path(config["paths"]["processed_data_dir"]) / "cleaned_data.csv"
        if cleaned_df_path.exists():
            cleaned_df = pd.read_csv(cleaned_df_path)
            plot_class_distribution(cleaned_df, self.visualization_dir)
            plot_correlation_heatmap(cleaned_df, self.visualization_dir)
            plot_amount_analysis(cleaned_df, self.visualization_dir)
        else:
            logger.warning("Cleaned data file not found. Skipping dataset charts.")
            
        # Scaled PCA viz
        # Scale test features to match train domain
        scaled_X_test = self.predictor.preprocessor.transform(
            self.predictor.feature_engineer.transform(X_test)
        ).values
        plot_pca_2d(scaled_X_test, y_test.values, self.visualization_dir)
        
        # Anomaly distributions, CM and ROC Curves
        plot_anomaly_score_distribution(
            np_scores:=np_array(predictions["scores"]), y_test.values, self.visualization_dir
        )
        plot_confusion_matrix(metrics["confusion_matrix"], self.visualization_dir)
        plot_roc_pr_curves(y_test.values, np_scores, self.visualization_dir)
        
        logger.info("Visualizations generated successfully!")
        return metrics

    def predict_transactions(self, df: pd.DataFrame) -> dict:
        """
        Predicts whether incoming transactions are fraudulent.
        """
        if self.predictor is None:
            self.predictor = AnomalyPredictor(model_type=self.model_type)
            
        return self.predictor.predict(df)

# Helper function to avoid np reference issues
def np_array(lst):
    import numpy as np
    return np.array(lst)
