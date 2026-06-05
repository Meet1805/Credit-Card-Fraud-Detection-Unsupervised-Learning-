import streamlit as st
import pandas as pd
import requests
from pathlib import Path
from src.utils import load_config
from api.services.model_service import ModelManager
from src.anomaly_detector import AnomalyDetectorSystem

config = load_config()

def get_metrics_data(model_type: str, api_url: str):
    """
    Retrieves performance metrics, falling back to local computation if API is offline.
    """
    api_online = False
    try:
        resp = requests.get(f"{api_url}/health", timeout=1.0)
        if resp.status_code == 200:
            api_online = True
    except Exception:
        pass
        
    if api_online:
        try:
            response = requests.get(f"{api_url}/metrics", params={"model_type": model_type}, timeout=5.0)
            if response.status_code == 200:
                return response.json(), "API Backend (Cached)"
        except Exception:
            pass
            
    # Local fallback
    try:
        detector = AnomalyDetectorSystem(model_type=model_type)
        metrics = detector.evaluate_system()
        return metrics, "Local Evaluation Engine"
    except Exception as e:
        return None, str(e)

def show_page():
    st.markdown('<h1 class="main-title">Model Evaluation & Analytics</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Deep-dive into performance scores and visual decision boundaries.</p>', unsafe_allow_html=True)
    
    model_choice = st.session_state["model_choice"]
    api_url = st.session_state["api_url"]
    
    st.markdown("### Model Metrics Summary")
    
    # Retrieve metrics
    with st.spinner("Compiling model metrics..."):
        metrics_pkg = get_metrics_data(model_choice, api_url)
        metrics = metrics_pkg[0]
        source = metrics_pkg[1]
        
    if metrics is None:
        st.warning("⚠️ **Model Weights or Data Missing**: No fitted model files detected. "
                   "Please run model training first before accessing analytics.\n\n"
                   "You can trigger training by running:\n"
                   "`python run.py train` in your terminal.")
        return
        
    # Render Metrics grid
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Precision (PPV)", f"{metrics['precision'] * 100:.2f}%", help="Proportion of flagged alerts that were actual fraud. Focuses on minimizing False Positives.")
    with col2:
        st.metric("Recall / FDR", f"{metrics['recall'] * 100:.2f}%", help="Proportion of actual fraud correctly caught. Focuses on catching all fraud.")
    with col3:
        st.metric("ROC-AUC Score", f"{metrics['roc_auc']:.4f}", help="Area Under Receiver Operating Characteristic. Higher is better.")
    with col4:
        st.metric("PR-AUC Score", f"{metrics['pr_auc']:.4f}", help="Area Under Precision-Recall Curve. Highly informative for imbalanced datasets.")
        
    st.markdown(f"<span style='color: #6C757D; font-size: 0.8rem;'>Metrics computed via: <b>{source}</b></span>", unsafe_allow_html=True)
    st.markdown("<hr style='margin: 1.5rem 0; opacity: 0.1;'>", unsafe_allow_html=True)
    
    # Render Visualizations from directory
    st.markdown("### Statistical Visualizations")
    
    # Grid of charts
    viz_dir = Path(config["paths"]["visualization_dir"])
    
    tabs = st.tabs(["Confusion Matrix & ROC", "Class & Amount Distribution", "PCA 2D Projection", "Anomaly Distribution & Correlations"])
    
    with tabs[0]:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            cm_path = viz_dir / "confusion_matrix.png"
            if cm_path.exists():
                st.image(str(cm_path), caption="Confusion Matrix: True/False predictions vs Actual Classes", use_container_width=True)
            else:
                st.info("Confusion matrix plot file not found. Run evaluation to generate it.")
        with col_t2:
            roc_path = viz_dir / "roc_curve.png"
            if roc_path.exists():
                st.image(str(roc_path), caption="ROC & Precision-Recall Curves", use_container_width=True)
            else:
                st.info("ROC curves plot file not found. Run evaluation to generate it.")
                
    with tabs[1]:
        col_t3, col_t4 = st.columns(2)
        with col_t3:
            dist_path = viz_dir / "fraud_vs_normal.png"
            if dist_path.exists():
                st.image(str(dist_path), caption="Dataset Class Imbalance Distribution", use_container_width=True)
            else:
                st.info("Class distribution plot file not found.")
        with col_t4:
            amt_path = viz_dir / "transaction_amount_analysis.png"
            if amt_path.exists():
                st.image(str(amt_path), caption="Log-Scaled Boxplot of Transaction Amounts", use_container_width=True)
            else:
                st.info("Amount analysis plot file not found.")
                
    with tabs[2]:
        pca_path = viz_dir / "pca_2d_visualization.png"
        if pca_path.exists():
            st.image(str(pca_path), caption="PCA 2D Projection showing normal vs anomalous clusters", use_container_width=True)
        else:
            st.info("PCA 2D plot file not found.")
            
    with tabs[3]:
        col_t5, col_t6 = st.columns(2)
        with col_t5:
            score_path = viz_dir / "anomaly_distribution.png"
            if score_path.exists():
                st.image(str(score_path), caption="Anomaly Scores density overlap (Normal vs Fraud)", use_container_width=True)
            else:
                st.info("Anomaly score distribution plot file not found.")
        with col_t6:
            corr_path = viz_dir / "correlation_heatmap.png"
            if corr_path.exists():
                st.image(str(corr_path), caption="Feature Pearson Correlation Heatmap", use_container_width=True)
            else:
                st.info("Correlation heatmap file not found.")
