import os
import sys
import requests
import streamlit as st
from pathlib import Path

# Add project root to python path for modular imports
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(root_dir / "app") not in sys.path:
    sys.path.append(str(root_dir / "app"))

from app.dashboard import apply_custom_style
from src.utils import load_config

# Set up page configurations
st.set_page_config(
    page_title="AI Anomaly Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load config
config = load_config()

# Set up session state
if "model_choice" not in st.session_state:
    st.session_state["model_choice"] = "isolation_forest"
if "api_url" not in st.session_state:
    st.session_state["api_url"] = os.getenv("API_URL", f"http://localhost:{config['api']['port']}")

def check_api_health():
    """
    Pings the FastAPI health endpoint to check backend status.
    """
    try:
        response = requests.get(f"{st.session_state['api_url']}/health", timeout=1.5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None

def main():
    apply_custom_style()
    
    # Sidebar Logo and Navigation
    st.sidebar.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <h1 style="font-size: 2.2rem; font-weight: 800; background: linear-gradient(135deg, #0D6EFD, #00C9FF); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0px;">🛡️ SENTINEL</h1>
            <p style="color: #6C757D; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 2px;">Anomaly Engine</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Page selector
    page = st.sidebar.radio(
        "Navigation",
        ["Home Overview", "CSV Batch Detection", "Single Transaction Inspector", "Model Analytics", "Live Transaction Monitor"],
        index=0
    )
    
    st.sidebar.markdown("<hr style='margin: 1.5rem 0; opacity: 0.1;'>", unsafe_allow_html=True)
    
    # Model configuration
    st.sidebar.subheader("Model Configuration")
    model_choice = st.sidebar.selectbox(
        "Detection Model",
        ["Isolation Forest (CPU)", "PyTorch Autoencoder (GPU)"],
        index=0
    )
    
    # Map friendly selection to model strings
    mapped_model = "isolation_forest" if "Isolation Forest" in model_choice else "autoencoder"
    if st.session_state["model_choice"] != mapped_model:
        st.session_state["model_choice"] = mapped_model
        st.toast(f"Switched model to {model_choice}!", icon="🔄")
        
    st.sidebar.markdown("<hr style='margin: 1.5rem 0; opacity: 0.1;'>", unsafe_allow_html=True)
    
    # API Backend connection status indicator
    health_data = check_api_health()
    if health_data:
        gpu_suffix = " (Active)" if health_data.get("gpu_available") else " (None)"
        st.sidebar.markdown(f"""
            <div style="background-color: rgba(25, 135, 84, 0.15); border-left: 4px solid #198754; padding: 10px; border-radius: 4px;">
                <span style="color: #198754; font-weight: bold; font-size: 0.85rem;">● API Backend Online</span><br/>
                <span style="font-size: 0.75rem; color: #A1A8B0;">CUDA GPU: {health_data.get('gpu_name') or 'N/A'}{gpu_suffix}</span>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.sidebar.markdown("""
            <div style="background-color: rgba(220, 53, 69, 0.15); border-left: 4px solid #DC3545; padding: 10px; border-radius: 4px;">
                <span style="color: #DC3545; font-weight: bold; font-size: 0.85rem;">● Backend API Offline</span><br/>
                <span style="font-size: 0.75rem; color: #A1A8B0;">Please run `python run.py api` to start backend.</span>
            </div>
        """, unsafe_allow_html=True)
        
    # Route to sub-pages
    # We dynamically import views to prevent circular reference and load cleanly
    from app.views import home, upload_csv, anomaly_detection, analytics, fraud_monitor
    
    if page == "Home Overview":
        home.show_page()
    elif page == "CSV Batch Detection":
        upload_csv.show_page()
    elif page == "Single Transaction Inspector":
        anomaly_detection.show_page()
    elif page == "Model Analytics":
        analytics.show_page()
    elif page == "Live Transaction Monitor":
        fraud_monitor.show_page()

if __name__ == "__main__":
    main()
