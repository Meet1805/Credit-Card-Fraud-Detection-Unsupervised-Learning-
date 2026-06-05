import time
import requests
import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path

# Increase Pandas Styler maximum elements rendering limit globally
pd.set_option("styler.render.max_elements", 99999999)

from src.utils import load_config
from api.services.model_service import ModelManager

config = load_config()

def highlight_fraud(row):
    """
    Highlights fraudulent rows with a subtle red background.
    """
    if row["Fraud Prediction"] == 1:
        return ["background-color: rgba(220, 53, 69, 0.25)"] * len(row)
    return [""] * len(row)

def show_page():
    st.markdown('<h1 class="main-title">CSV Batch Fraud Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Upload credit card transaction CSV logs to perform batch inference.</p>', unsafe_allow_html=True)
    
    model_choice = st.session_state["model_choice"]
    api_url = st.session_state["api_url"]
    
    # Information Alert
    sample_file_path = Path(config["paths"]["sample_data_path"])
    st.info(f"💡 **Demo Data Available**: You can find a generated sample CSV file for testing at:\n"
            f"`{sample_file_path}`. It contains 100 normal and 15 fraudulent transactions.")
            
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Load raw df to show preview
            df_raw = pd.read_csv(uploaded_file)
            st.markdown(f"**Uploaded File Preview** ({df_raw.shape[0]} transactions, {df_raw.shape[1]} columns)")
            st.dataframe(df_raw.head(5), use_container_width=True)
            
            run_detection = st.button("🚀 Run Anomaly Detection Engine")
            
            if run_detection:
                with st.spinner("Processing transaction batch..."):
                    # Check if API is online
                    api_online = False
                    try:
                        resp = requests.get(f"{api_url}/health", timeout=1.0)
                        if resp.status_code == 200:
                            api_online = True
                    except Exception:
                        pass
                        
                    if api_online:
                        # Send file to API /upload endpoint
                        uploaded_file.seek(0)
                        files = {"file": (uploaded_file.name, uploaded_file.read(), "text/csv")}
                        params = {"model_type": model_choice}
                        
                        start_time = time.time()
                        response = requests.post(f"{api_url}/upload", files=files, params=params)
                        elapsed = time.time() - start_time
                        
                        if response.status_code == 200:
                            res_json = response.json()
                            total_tx = res_json["total_transactions"]
                            anomalies_cnt = res_json["anomalies_detected"]
                            
                            st.success(f"Successfully processed {total_tx} transactions using {model_choice.upper()} in {elapsed:.4f}s.")
                            
                            # Parse results
                            # We can re-predict locally or rebuild predictions list
                            # For displaying in a table, we run local manager or merge scores back
                            # Let's use local model manager to run prediction for table display
                            manager = ModelManager()
                            results = manager.predict(df_raw, model_type=model_choice)
                            predictions = results["predictions"]
                            scores = results["scores"]
                        else:
                            st.error(f"API Error: {response.json().get('detail', 'Unknown error')}")
                            return
                    else:
                        # API offline, run locally
                        st.warning("API backend offline. Running anomaly detection locally...")
                        start_time = time.time()
                        manager = ModelManager()
                        results = manager.predict(df_raw, model_type=model_choice)
                        predictions = results["predictions"]
                        scores = results["scores"]
                        elapsed = time.time() - start_time
                        
                        total_tx = len(df_raw)
                        anomalies_cnt = sum(predictions)
                        st.success(f"Successfully processed {total_tx} transactions locally in {elapsed:.4f}s.")
                        
                    # Build results dataframe
                    df_results = df_raw.copy()
                    df_results["Fraud Prediction"] = predictions
                    df_results["Anomaly Score"] = scores
                    
                    # Columns ordering - put prediction columns first for visibility
                    cols = ["Fraud Prediction", "Anomaly Score", "id", "Amount"] + [c for c in df_results.columns if c not in ["Fraud Prediction", "Anomaly Score", "id", "Amount"]]
                    df_results = df_results[cols]
                    
                    # Save results to session state for rendering outside the run button block
                    st.session_state["last_upload_results"] = df_results
                    st.session_state["last_upload_elapsed"] = elapsed
                    st.session_state["last_upload_local"] = not api_online
                    st.session_state["last_upload_model"] = model_choice
                    
            # Render results if they exist in session state
            if "last_upload_results" in st.session_state:
                df_results = st.session_state["last_upload_results"]
                elapsed = st.session_state.get("last_upload_elapsed", 0.0)
                is_local = st.session_state.get("last_upload_local", False)
                model_used = st.session_state.get("last_upload_model", "model")
                
                total_tx = len(df_results)
                anomalies_cnt = int(df_results["Fraud Prediction"].sum())
                
                if is_local:
                    st.warning("API backend offline. Running anomaly detection locally...")
                    st.success(f"Successfully processed {total_tx:,} transactions locally in {elapsed:.4f}s.")
                else:
                    st.success(f"Successfully processed {total_tx:,} transactions using {model_used.upper()} in {elapsed:.4f}s.")
                
                # Dashboard Summary Cards
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Ingested", f"{total_tx:,}")
                with col2:
                    st.metric("Flagged Outliers (Fraud)", f"{anomalies_cnt:,}")
                with col3:
                    fraud_rate = (anomalies_cnt / total_tx) * 100 if total_tx > 0 else 0
                    st.metric("Detected Anomaly Rate", f"{fraud_rate:.3f}%")
                    
                # Highlights in UI
                st.markdown("### Scan Results")
                
                filter_choice = st.radio(
                    "Display Filter",
                    ["Show Flagged Anomalies Only", "Show All Transactions (Preview first 1,000 rows)"],
                    horizontal=True
                )
                
                df_display = df_results.copy()
                if filter_choice == "Show Flagged Anomalies Only":
                    df_display = df_display[df_display["Fraud Prediction"] == 1]
                    total_found = len(df_display)
                    df_display = df_display.head(1000)
                    if total_found > 1000:
                        st.info(f"💡 Showing first 1,000 flagged anomalies out of {total_found:,} total flagged.")
                    else:
                        st.markdown(f"Showing {total_found:,} flagged anomalies:")
                else:
                    total_found = len(df_display)
                    df_display = df_display.head(1000)
                    if total_found > 1000:
                        st.info(f"💡 Showing first 1,000 transactions as preview out of {total_found:,} total.")
                    else:
                        st.markdown(f"Showing {total_found:,} transactions:")
                
                # Format scores & style
                df_styled = df_display.style.apply(highlight_fraud, axis=1).format({
                    "Anomaly Score": "{:.4f}",
                    "Amount": "${:,.2f}"
                })
                
                st.dataframe(df_styled, height=400, use_container_width=True)
                
                st.markdown("### Batch Analytics Charts")
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    # Anomaly Score vs Amount scatter plot
                    fig = px.scatter(
                        df_results, 
                        x="Amount", 
                        y="Anomaly Score", 
                        color="Fraud Prediction",
                        color_continuous_scale=[[0, "#0D6EFD"], [1, "#DC3545"]],
                        title="Transaction Amount vs Anomaly Score",
                        labels={"Fraud Prediction": "Is Fraud?"},
                        hover_data=["id"] if "id" in df_results.columns else None
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                with col_chart2:
                    # Distribution of scores histogram
                    fig2 = px.histogram(
                        df_results, 
                        x="Anomaly Score", 
                        color="Fraud Prediction",
                        color_discrete_map={0: "#0D6EFD", 1: "#DC3545"},
                        title="Distribution of Scan Anomaly Scores",
                        barmode="overlay",
                        opacity=0.75
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                    
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            st.exception(e)
