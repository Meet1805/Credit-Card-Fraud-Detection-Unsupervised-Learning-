import matplotlib
matplotlib.use('Agg') # Non-interactive backend for file saving
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from src.utils import load_config, setup_logger

# Load configuration and setup logging
config = load_config()
logger = setup_logger("visualization", config["logging"]["app_log"], config["logging"]["level"])

# Custom styling for premium aesthetic
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.titlesize': 18
})

# Sleek Color Palette
PRIMARY_COLOR = "#0D6EFD"   # Modern Blue
SECONDARY_COLOR = "#DC3545" # Crimson Red for Fraud
NEUTRAL_DARK = "#212529"    # Charcoal Black
NEUTRAL_LIGHT = "#F8F9FA"   # Cool Gray/Off-White
PALETTE = [PRIMARY_COLOR, SECONDARY_COLOR]

def plot_class_distribution(df: pd.DataFrame, save_dir: Path) -> str:
    """
    Plots the Class distribution showing normal vs fraudulent transactions.
    """
    plt.figure()
    target_col = config["preprocessing"]["target_col"]
    counts = df[target_col].value_counts()
    
    # Use log scale because class imbalance is massive (284k vs 492)
    ax = sns.barplot(x=counts.index, y=counts.values, palette=PALETTE)
    plt.title("Transaction Class Distribution (Log Scale)")
    plt.xlabel("Class (0: Normal, 1: Fraud)")
    plt.ylabel("Number of Transactions (Log)")
    plt.yscale("log")
    
    # Annotate counts
    for i, count in enumerate(counts.values):
        ax.text(i, count + (count * 0.05), f"{count:,}\n({count/len(df)*100:.3f}%)", 
                ha="center", va="bottom", color=NEUTRAL_DARK, fontweight="bold")
        
    plt.tight_layout()
    save_path = save_dir / "fraud_vs_normal.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved class distribution plot to {save_path}")
    return str(save_path)

def plot_correlation_heatmap(df: pd.DataFrame, save_dir: Path) -> str:
    """
    Plots a correlation heatmap for all features in the dataset.
    """
    plt.figure(figsize=(12, 10))
    # Subsample if dataframe is too large to speed up calculation
    if len(df) > 50000:
        # Include all fraud and sample normal transactions
        fraud_df = df[df[config["preprocessing"]["target_col"]] == 1]
        normal_df = df[df[config["preprocessing"]["target_col"]] == 0].sample(n=40000, random_state=42)
        sample_df = pd.concat([normal_df, fraud_df])
    else:
        sample_df = df
        
    corr = sample_df.corr()
    
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, fmt=".2f", 
                linewidths=0.05, cbar_kws={"shrink": 0.8})
    plt.title("Feature Correlation Heatmap", pad=20)
    plt.tight_layout()
    
    save_path = save_dir / "correlation_heatmap.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved correlation heatmap to {save_path}")
    return str(save_path)

def plot_pca_2d(X_scaled: np.ndarray, y: np.ndarray, save_dir: Path) -> str:
    """
    Projects the high-dimensional transaction features down to 2D using PCA
    and displays the separation boundary.
    """
    plt.figure()
    
    # Subsample to keep visualization clean and fast
    normal_idx = np.where(y == 0)[0]
    fraud_idx = np.where(y == 1)[0]
    
    # Sample up to 5000 normal and keep all fraud
    np.random.seed(42)
    sampled_normal_idx = np.random.choice(normal_idx, size=min(5000, len(normal_idx)), replace=False)
    final_indices = np.concatenate([sampled_normal_idx, fraud_idx])
    
    X_sub = X_scaled[final_indices]
    y_sub = y[final_indices]
    
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_sub)
    
    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    pca_df["Class"] = y_sub
    
    # Plot normal then fraud on top
    sns.scatterplot(
        x="PC1", y="PC2", hue="Class", data=pca_df, 
        palette=PALETTE, alpha=0.6, edgecolor=None, size="Class", sizes={0: 20, 1: 40}
    )
    
    plt.title("PCA 2D Projection of Transactions")
    plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.2f}%)")
    plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.2f}%)")
    plt.legend(title="Class", labels=["Normal", "Fraud"])
    plt.tight_layout()
    
    save_path = save_dir / "pca_2d_visualization.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved PCA 2D plot to {save_path}")
    return str(save_path)

def plot_anomaly_score_distribution(scores: np.ndarray, y_true: np.ndarray, save_dir: Path) -> str:
    """
    Plots the density distribution of predictions/scores grouped by normal vs fraud.
    """
    plt.figure()
    
    scores_df = pd.DataFrame({
        "Score": scores,
        "Class": y_true
    })
    
    # Density plot
    sns.kdeplot(data=scores_df[scores_df["Class"] == 0], x="Score", fill=True, label="Normal (Class 0)", color=PRIMARY_COLOR, alpha=0.5)
    sns.kdeplot(data=scores_df[scores_df["Class"] == 1], x="Score", fill=True, label="Fraud (Class 1)", color=SECONDARY_COLOR, alpha=0.5)
    
    # Threshold divider
    plt.axvline(x=0.5, color=NEUTRAL_DARK, linestyle="--", linewidth=1.5, label="Anomaly Threshold (0.5)")
    
    plt.title("Distribution of Anomaly Scores")
    plt.xlabel("Normalized Anomaly Score")
    plt.ylabel("Density")
    plt.legend()
    plt.xlim(0.0, 1.0)
    plt.tight_layout()
    
    save_path = save_dir / "anomaly_distribution.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved anomaly score distribution to {save_path}")
    return str(save_path)

def plot_amount_analysis(df: pd.DataFrame, save_dir: Path) -> str:
    """
    Compares the transaction amounts of normal and fraudulent transactions.
    """
    plt.figure(figsize=(10, 5))
    target_col = config["preprocessing"]["target_col"]
    
    # Use log scaling for Amount visualization since Amounts have a long tail
    df_copy = df.copy()
    df_copy["LogAmount"] = np.log1p(df_copy["Amount"])
    
    sns.boxplot(x=target_col, y="LogAmount", data=df_copy, palette=PALETTE)
    plt.title("Transaction Amount Log-Scale Boxplot")
    plt.xlabel("Class (0: Normal, 1: Fraud)")
    plt.ylabel("Log(Amount + 1)")
    plt.xticks([0, 1], ["Normal", "Fraud"])
    plt.tight_layout()
    
    save_path = save_dir / "transaction_amount_analysis.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved transaction amount analysis boxplot to {save_path}")
    return str(save_path)

def plot_confusion_matrix(cm: dict, save_dir: Path) -> str:
    """
    Plots the confusion matrix as an elegant heatmap.
    """
    plt.figure(figsize=(8, 6))
    
    cm_arr = np.array([
        [cm["tn"], cm["fp"]],
        [cm["fn"], cm["tp"]]
    ])
    
    # Create Labels
    labels = np.array([
        [f"True Normal\n{cm['tn']:,}", f"False Fraud\n{cm['fp']:,}"],
        [f"False Normal\n{cm['fn']:,}", f"True Fraud\n{cm['tp']:,}"]
    ])
    
    sns.heatmap(cm_arr, annot=labels, fmt="", cmap="Blues", cbar=False,
                xticklabels=["Normal (0)", "Fraud (1)"],
                yticklabels=["Normal (0)", "Fraud (1)"],
                annot_kws={"size": 14, "weight": "bold"})
    
    plt.title("Confusion Matrix Heatmap", pad=20)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    
    save_path = save_dir / "confusion_matrix.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved confusion matrix heatmap to {save_path}")
    return str(save_path)

def plot_roc_pr_curves(y_true: np.ndarray, scores: np.ndarray, save_dir: Path) -> str:
    """
    Plots ROC curve and Precision-Recall curve side by side.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    
    ax1.plot(fpr, tpr, color=PRIMARY_COLOR, lw=2.5, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--")
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle=":", alpha=0.6)
    
    # 2. Precision-Recall Curve (Highly informative for imbalanced data)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    pr_auc = auc(recall, precision)
    
    ax2.plot(recall, precision, color=SECONDARY_COLOR, lw=2.5, label=f"PR curve (AUC = {pr_auc:.4f})")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("Recall (Fraud Detection Rate)")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall (PR) Curve")
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle=":", alpha=0.6)
    
    plt.suptitle("Model Evaluation Curves")
    plt.tight_layout()
    
    save_path = save_dir / "roc_curve.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved ROC/PR curves to {save_path}")
    return str(save_path)
