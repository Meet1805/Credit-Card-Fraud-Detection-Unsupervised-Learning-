import streamlit as st
import pandas as pd
import requests
from src.utils import load_config
from api.services.model_service import ModelManager

config = load_config()

# Template examples (from actual creditcard.csv data)
TEMPLATES = {
    "Normal Transaction (Standard)": {
        "id": 1,
        "Amount": 15.00,
        "V1": 1.254, "V2": 0.320, "V3": 0.450, "V4": 0.730, "V5": -0.220, "V6": -0.740, "V7": 0.080, "V8": -0.160,
        "V9": 0.120, "V10": -0.280, "V11": 0.850, "V12": 0.430, "V13": -0.520, "V14": 0.180, "V15": 0.960, "V16": 0.350,
        "V17": -0.550, "V18": 0.020, "V19": -0.140, "V20": -0.090, "V21": -0.280, "V22": -0.820, "V23": 0.130, "V24": 0.380,
        "V25": 0.220, "V26": 0.090, "V27": -0.020, "V28": 0.020
    },
    "Fraudulent Transaction (Anomalous)": {
        "id": 2,
        "Amount": 0.00,
        "V1": -2.312, "V2": 1.951, "V3": -1.609, "V4": 3.997, "V5": -0.522, "V6": -1.426, "V7": -2.537, "V8": 1.391,
        "V9": -2.770, "V10": -2.772, "V11": 3.202, "V12": -2.899, "V13": -0.595, "V14": -4.289, "V15": 0.389, "V16": -1.140,
        "V17": -2.830, "V18": -0.016, "V19": 0.416, "V20": 0.126, "V21": 0.517, "V22": -0.035, "V23": -0.465, "V24": 0.320,
        "V25": 0.045, "V26": 0.177, "V27": 0.261, "V28": -0.143
    }
}

def show_page():
    st.markdown('<h1 class="main-title">Single Transaction Inspector</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Evaluate fraud probability for individual credit card transactions.</p>', unsafe_allow_html=True)
    
    model_choice = st.session_state["model_choice"]
    api_url = st.session_state["api_url"]
    
    st.markdown("### Transaction Inputs")
    st.markdown("Choose a pre-defined template to populate fields instantly, or manually customize the parameters:")
    
    # Template Selector
    template_name = st.selectbox(
        "Load Transaction Template",
        ["Select template...", "Normal Transaction (Standard)", "Fraudulent Transaction (Anomalous)"]
    )
    
    # Initialize session state for input fields
    if "tx_inputs" not in st.session_state or template_name != "Select template...":
        if template_name in TEMPLATES:
            st.session_state["tx_inputs"] = TEMPLATES[template_name].copy()
        else:
            # Default empty/zero state
            st.session_state["tx_inputs"] = {
                "id": 1, "Amount": 10.0,
                **{f"V{i}": 0.0 for i in range(1, 29)}
            }
            
    # Form Layout
    inputs = {}
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        inputs["id"] = st.number_input("Transaction ID (Optional)", value=int(st.session_state["tx_inputs"].get("id", 1)))
    with col_t2:
        inputs["Amount"] = st.number_input("Amount ($)", value=float(st.session_state["tx_inputs"]["Amount"]))
        
    st.markdown("#### PCA Anomaly Signatures (V1-V28)")
    
    # V1-V28 features split into 4 columns
    v_cols = st.columns(4)
    for idx in range(1, 29):
        col_idx = (idx - 1) % 4
        v_name = f"V{idx}"
        with v_cols[col_idx]:
            inputs[v_name] = st.number_input(
                v_name, 
                value=float(st.session_state["tx_inputs"].get(v_name, 0.0)),
                format="%.4f",
                key=f"input_{v_name}"
            )
            
    submit = st.button("🛡️ Inspect Transaction Risk")
    
    if submit:
        with st.spinner("Analyzing risk profile..."):
            # Prepare df
            df = pd.DataFrame([inputs])
            
            # Predict
            api_online = False
            try:
                resp = requests.get(f"{api_url}/health", timeout=1.0)
                if resp.status_code == 200:
                    api_online = True
            except Exception:
                pass
                
            try:
                if api_online:
                    # Request single endpoint
                    payload = inputs
                    params = {"model_type": model_choice}
                    response = requests.post(f"{api_url}/predict/single", json=payload, params=params)
                    if response.status_code == 200:
                        res = response.json()
                        is_anomaly = res["is_anomaly"]
                        score = res["anomaly_score"]
                    else:
                        st.error(f"API Prediction failed: {response.text}")
                        return
                else:
                    # Run locally
                    manager = ModelManager()
                    results = manager.predict(df, model_type=model_choice)
                    is_anomaly = results["predictions"][0]
                    score = results["scores"][0]
                    
                # Display Results
                st.markdown("<hr style='margin: 2rem 0; opacity: 0.15;'>", unsafe_allow_html=True)
                st.markdown("### Risk Analysis Report")
                
                col_res1, col_res2 = st.columns([1, 2])
                
                with col_res1:
                    if is_anomaly == 1:
                        st.markdown("""
                            <div style="background-color: rgba(220, 53, 69, 0.15); border: 2px solid #DC3545; border-radius: 8px; padding: 20px; text-align: center;">
                                <h1 style="color: #DC3545; font-size: 4rem; margin: 0;">🛑</h1>
                                <h3 style="color: #DC3545; margin-top: 10px; margin-bottom: 0;">HIGH RISK</h3>
                                <p style="color: #6C757D; font-size: 0.85rem; margin-top: 5px;">Fraud Anomaly Flagged</p>
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                            <div style="background-color: rgba(25, 135, 84, 0.15); border: 2px solid #198754; border-radius: 8px; padding: 20px; text-align: center;">
                                <h1 style="color: #198754; font-size: 4rem; margin: 0;">✅</h1>
                                <h3 style="color: #198754; margin-top: 10px; margin-bottom: 0;">LOW RISK</h3>
                                <p style="color: #6C757D; font-size: 0.85rem; margin-top: 5px;">Transaction Verified Normal</p>
                            </div>
                        """, unsafe_allow_html=True)
                        
                with col_res2:
                    st.markdown(f"**Detector Model**: `{model_choice.upper()}`")
                    st.markdown(f"**Evaluated Amount**: `${inputs['Amount']:,.2f}`")
                    
                    # Risk score gauge
                    st.markdown(f"**Anomaly Score Confidence**: `{score * 100:.2f}%`")
                    bar_color = "red" if is_anomaly == 1 else "blue"
                    st.progress(score)
                    
                    st.markdown("""
                    **Risk Explanation:**
                    - The anomaly score measures how quickly this transaction isolates from regular spending patterns (Isolation Forest) or how much its reconstruction differs from learned boundaries (Autoencoder).
                    - A score above **50%** triggers an automated fraud alarm, indicating that the features match known signatures of outlier events.
                    """)
                    
            except Exception as e:
                st.error(f"Error during inspection: {str(e)}")
