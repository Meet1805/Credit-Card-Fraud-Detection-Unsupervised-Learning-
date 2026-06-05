import streamlit as st
from app.dashboard import render_kpi_card
import pandas as pd
from pathlib import Path
from src.utils import load_config

config = load_config()

def show_page():
    st.markdown('<h1 class="main-title">AI-Powered Anomaly Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Real-time credit card fraud detection for balanced transactional datasets.</p>', unsafe_allow_html=True)
    
    # KPI metrics row (Dataset statistics)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Total Transactions", "568,630", "Raw dataset transaction count", "primary")
    with col2:
        render_kpi_card("Normal Transactions", "284,315", "Class 0 - Inliers", "success")
    with col3:
        render_kpi_card("Fraud Transactions", "284,315", "Class 1 - Outliers", "danger")
    with col4:
        render_kpi_card("Fraud Percentage", "50.0%", "Balanced dataset ratio", "warning")
        
    st.markdown("### System Architecture")
    st.markdown("""
    This system implements a production-grade anomaly detection pipeline to isolate fraudulent financial transactions. 
    It trains **primarily on Normal (Class 0)** transactions, learning a clean boundary of standard patterns 
    and flagging any deviation as a suspected outlier.
    """)
    
    # Render layout columns
    col_left, col_right = st.columns([3, 2])
    
    with col_left:
        st.info("💡 **Pipeline Workflow**\n\n"
                "1. **Ingestion**: Raw transaction CSV is ingested, cleaned, and split into train/test subsets.\n"
                "2. **Feature Engineering**: Filters to the top 10 most impactful PCA variables and log-scales the amounts to reduce noise.\n"
                "3. **Standardization**: Feeds 'LogAmount' through a `StandardScaler` (saved to `scaler.pkl`).\n"
                "4. **Model Training**:\n"
                "   - *Isolation Forest*: Recursively partitions features. Anomalous events isolate quickly (short path length).\n"
                "   - *Autoencoder (PyTorch)*: Tabular compression network trained on 11 selected features. High reconstruction error flags fraud.\n"
                "5. **FastAPI & UI**: Services exposes prediction and metrics routes. Streamlit delivers interactive analysis.")
        
    with col_right:
        st.markdown("#### Model Configurations")
        st.markdown(f"""
        **Isolation Forest (Primary)**
        - Estimators: `{config['models']['isolation_forest']['n_estimators']}`
        - Contamination Rate: `{config['models']['isolation_forest']['contamination']}`
        - Random State: `{config['models']['isolation_forest']['random_state']}`
        
        **PyTorch Autoencoder (Optional/GPU)**
        - Network Dimensions: `[11, 8, 4, 2, 4, 8, 11]`
        - Target Percentile: `{config['models']['autoencoder']['contamination_percentile']}%`
        - Optimizer: `Adam (lr={config['models']['autoencoder']['learning_rate']})`
        - Weight Decay: `{config['models']['autoencoder']['weight_decay']}`
        """)
        
    st.markdown("### Getting Started")
    st.markdown("""
    Use the sidebar to navigate to the other modules:
    - **CSV Batch Detection**: Upload your own transaction files to scan them for fraud.
    - **Single Transaction Inspector**: Enter specific transaction variables to evaluate transaction risk.
    - **Model Analytics**: Review confusion matrices, ROC/PR curves, and PCA projections.
    - **Live Transaction Monitor**: Simulate an active stream of credit card charges.
    """)
