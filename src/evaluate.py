import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, precision_recall_curve, auc, 
    confusion_matrix
)
from src.utils import load_config, setup_logger

# Load configuration and setup logging
config = load_config()
logger = setup_logger("evaluate", config["logging"]["app_log"], config["logging"]["level"])

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_scores: np.ndarray) -> dict:
    """
    Calculates various evaluation metrics suitable for highly imbalanced datasets.
    """
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Standard classification metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0) # Also known as Fraud Detection Rate
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Area under ROC curve
    try:
        roc_auc = roc_auc_score(y_true, y_scores)
    except Exception:
        roc_auc = 0.5
        
    # Area under Precision-Recall curve (highly recommended for imbalanced datasets)
    precisions, recalls, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recalls, precisions)
    
    # Rates
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fraud_detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0 # Same as recall
    
    metrics = {
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "false_positive_rate": float(false_positive_rate),
        "fraud_detection_rate": float(fraud_detection_rate)
    }
    
    return metrics

def print_evaluation_report(metrics: dict, model_name: str = "Model") -> None:
    """
    Prints a beautiful text report of the calculated evaluation metrics.
    """
    cm = metrics["confusion_matrix"]
    
    report = f"""
==================================================
        EVALUATION REPORT: {model_name.upper()}
==================================================
CONFUSION MATRIX:
  Predicted Normal (0)   Predicted Fraud (1)
Actual Normal (0):  {cm['tn']:<12} {cm['fp']:<12}
Actual Fraud (1):   {cm['fn']:<12} {cm['tp']:<12}

METRICS:
--------------------------------------------------
Precision (PPV):             {metrics['precision'] * 100:.4f}%
Recall / FDR (Sensitivity):  {metrics['recall'] * 100:.4f}%
F1-Score:                    {metrics['f1_score']:.6f}
ROC-AUC Score:               {metrics['roc_auc']:.6f}
PR-AUC (Avg Precision):      {metrics['pr_auc']:.6f}
False Positive Rate (FPR):   {metrics['false_positive_rate'] * 100:.4f}%
Fraud Detection Rate (FDR):  {metrics['fraud_detection_rate'] * 100:.4f}%
==================================================
"""
    logger.info(report)
    print(report)

def evaluate_model(y_true: pd.Series, predictions_dict: dict, model_name: str = "Model") -> dict:
    """
    Wrapper function to calculate and print metrics from prediction results.
    """
    y_true_np = y_true.values
    y_pred_np = np.array(predictions_dict["predictions"])
    y_scores_np = np.array(predictions_dict["scores"])
    
    metrics = calculate_metrics(y_true_np, y_pred_np, y_scores_np)
    print_evaluation_report(metrics, model_name)
    return metrics
